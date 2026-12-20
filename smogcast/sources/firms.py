"""NASA FIRMS: satellite-detected fires (crop-residue burning) across Punjab (free MAP_KEY needed).

Smoke from burning rice stubble (Oct-Nov) and wheat stubble (Apr-May) is a major smog source.
We count fires east and west of Lahore because which side matters depends on the wind.
Key: https://firms.modaps.eosdis.nasa.gov/api/map_key/
"""
from __future__ import annotations

import io
import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .http import FetchError, get

log = logging.getLogger(__name__)
BASE = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
MAX_DAYS_PER_CALL = 5


def _fetch(key: str, source: str, bbox: list[float], start: date, days: int) -> pd.DataFrame:
    area = ",".join(str(x) for x in bbox)
    url = f"{BASE}/{key}/{source}/{area}/{days}/{start.isoformat()}"
    text = get(url, as_text=True, secrets=[key])
    head = text.lstrip()[:200].lower()
    if not head.startswith("latitude"):
        if not head.strip():
            return pd.DataFrame()
        raise FetchError(f"FIRMS said: {text.strip()[:150]}")
    return pd.read_csv(io.StringIO(text))


def _chunk_frame(key: str, cfg: dict, start: date, days: int, today: date) -> pd.DataFrame:
    archive = (today - start).days > cfg["archive_lag_days"]
    order = [cfg["source_archive"], cfg["source_recent"]] if archive else [cfg["source_recent"], cfg["source_archive"]]
    last_err = None
    for source in order:
        try:
            df = _fetch(key, source, cfg["bbox"], start, days)
            if not df.empty or source == order[-1]:
                return df
        except FetchError as e:
            last_err = e
    if last_err:
        raise last_err
    return pd.DataFrame()


def _summarise(raw: pd.DataFrame, cfg: dict, tz_offset_hours: int = 5) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame(columns=["date", "fires_total", "fires_east", "fires_west", "fires_frp"])
    df = raw.copy()
    if cfg.get("drop_low_confidence") and "confidence" in df:
        df = df[df["confidence"].astype(str).str.lower().str[0] != "l"]
    # acquisition time is UTC (HHMM); convert to Pakistan local date
    t = df["acq_time"].astype(int).astype(str).str.zfill(4)
    utc = pd.to_datetime(df["acq_date"] + " " + t.str[:2] + ":" + t.str[2:])
    df["date"] = (utc + pd.Timedelta(hours=tz_offset_hours)).dt.normalize()
    df["east"] = df["longitude"] >= cfg["east_split_lon"]
    g = df.groupby("date")
    return pd.DataFrame({
        "fires_total": g.size(),
        "fires_east": g["east"].sum(),
        "fires_west": g.size() - g["east"].sum(),
        "fires_frp": g["frp"].sum() if "frp" in df else 0.0,
    }).reset_index()


def daily_fires(key: str, cfg: dict, start: date, end: date, today: date,
                cache_dir: Path | None = None) -> pd.DataFrame:
    """Daily fire counts from start to end (inclusive). Days with no fires get 0."""
    frames = []
    cur = start
    while cur <= end:
        days = min(MAX_DAYS_PER_CALL, (end - cur).days + 1)
        cache = cache_dir / f"firms_{cur.isoformat()}_{days}.csv" if cache_dir else None
        final = (today - (cur + timedelta(days=days))).days > cfg["archive_lag_days"] + 7
        if cache and cache.exists():
            raw = pd.read_csv(cache)
        else:
            raw = _chunk_frame(key, cfg, cur, days, today)
            if cache and final:  # only cache data that will not change any more
                cache.parent.mkdir(parents=True, exist_ok=True)
                raw.to_csv(cache, index=False)
        frames.append(raw)
        cur += timedelta(days=days)

    raw_all = pd.concat([f for f in frames if not f.empty], ignore_index=True) if any(
        not f.empty for f in frames) else pd.DataFrame()
    daily = _summarise(raw_all, cfg)
    full = pd.DataFrame({"date": pd.date_range(start, end, freq="D")})
    out = full.merge(daily, on="date", how="left").fillna(0)
    log.info("FIRMS: %d fire detections over %d days", int(out["fires_total"].sum()), len(out))
    return out
