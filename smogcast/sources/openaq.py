"""OpenAQ v3: real PM2.5 readings from ground sensors in and around Lahore (free API key needed).

These readings are the "truth" the model learns to predict.
Docs: https://docs.openaq.org  - key: https://explore.openaq.org (account settings)
"""
from __future__ import annotations

import logging
import time
from datetime import date

import pandas as pd

from .http import get

log = logging.getLogger(__name__)
BASE = "https://api.openaq.org/v3"
PAGE_LIMIT = 1000
_last_call = 0.0


def _call(path: str, params: dict, key: str) -> dict:
    """Free tier is 60 requests/minute, so space calls about 1 second apart."""
    global _last_call
    wait = 1.05 - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.time()
    return get(BASE + path, params, headers={"X-API-Key": key}, secrets=[key])


def _pages(path: str, params: dict, key: str, max_pages: int = 50):
    for page in range(1, max_pages + 1):
        js = _call(path, {**params, "limit": PAGE_LIMIT, "page": page}, key)
        results = js.get("results", [])
        yield from results
        if len(results) < PAGE_LIMIT:
            break


def find_pm25_sensors(lat: float, lon: float, radius_m: int, key: str, parameter_id: int = 2) -> pd.DataFrame:
    rows = []
    for loc in _pages("/locations", {"coordinates": f"{lat},{lon}", "radius": radius_m,
                                     "parameters_id": parameter_id}, key):
        coords = loc.get("coordinates") or {}
        for s in loc.get("sensors") or []:
            param = s.get("parameter") or {}
            if param.get("name") != "pm25" and param.get("id") != parameter_id:
                continue
            rows.append({
                "site": f"s{s['id']}",
                "sensor_id": s["id"],
                "location_id": loc.get("id"),
                "name": loc.get("name") or f"Sensor {s['id']}",
                "lat": coords.get("latitude"),
                "lon": coords.get("longitude"),
                "provider": (loc.get("provider") or {}).get("name"),
                "last_seen": ((loc.get("datetimeLast") or {}).get("utc")),
            })
    df = pd.DataFrame(rows).drop_duplicates("sensor_id") if rows else pd.DataFrame(
        columns=["site", "sensor_id", "location_id", "name", "lat", "lon", "provider", "last_seen"])
    log.info("OpenAQ: found %d PM2.5 sensors within %d km", len(df), radius_m // 1000)
    return df


def sensor_daily(sensor_id: int, start: date, end: date, key: str) -> pd.DataFrame:
    """Daily mean PM2.5 for one sensor (OpenAQ's precomputed daily averages)."""
    params = {
        # the API docs show both styles across endpoints; unknown parameters are ignored
        "date_from": start.isoformat(), "date_to": end.isoformat(),
        "datetime_from": f"{start.isoformat()}T00:00:00Z", "datetime_to": f"{end.isoformat()}T23:59:59Z",
    }
    rows = []
    for r in _pages(f"/sensors/{sensor_id}/days", params, key):
        period = r.get("period") or {}
        start_info = period.get("datetimeFrom") or {}
        stamp = start_info.get("local") or start_info.get("utc")
        if not stamp or r.get("value") is None:
            continue
        cov = r.get("coverage") or {}
        rows.append({
            "date": pd.Timestamp(stamp[:10]),
            "pm25": float(r["value"]),
            "coverage": cov.get("percentComplete", cov.get("percentCoverage")),
        })
    return pd.DataFrame(rows, columns=["date", "pm25", "coverage"])


def clean_daily(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Quality control: drop impossible values and days with too few hourly readings."""
    lo, hi = cfg["value_range"]
    out = df[(df["pm25"] >= lo) & (df["pm25"] <= hi)]
    if "coverage" in out:
        cov = pd.to_numeric(out["coverage"], errors="coerce")
        out = out[cov.isna() | (cov >= cfg["min_coverage_pct"])]
    return out


def load_observations(lat: float, lon: float, start: date, end: date, key: str, cfg: dict,
                      sites: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (observations [site, date, pm25], sites table).

    When `sites` is given (daily forecast run) only those sensors are fetched.
    Otherwise sensors are discovered and the best `max_sites` are kept.
    """
    discover = sites is None
    if discover:
        sites = find_pm25_sensors(lat, lon, cfg["radius_m"], key, cfg["pm25_parameter_id"])
    frames = []
    for _, s in sites.iterrows():
        try:
            d = clean_daily(sensor_daily(int(s["sensor_id"]), start, end, key), cfg)
        except Exception as e:  # one broken sensor should not stop the run
            log.warning("sensor %s skipped: %s", s["sensor_id"], e)
            continue
        if d.empty:
            continue
        d = d.groupby("date", as_index=False)["pm25"].mean()
        d["site"] = s["site"]
        frames.append(d)
    obs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["site", "date", "pm25"])

    if discover and not obs.empty:
        counts = obs.groupby("site").size()
        keep = counts[counts >= cfg["min_valid_days"]].sort_values(ascending=False).head(cfg["max_sites"])
        obs = obs[obs["site"].isin(keep.index)]
        sites = sites[sites["site"].isin(keep.index)].copy()
        sites["valid_days"] = sites["site"].map(keep).astype(int)
        log.info("OpenAQ: kept %d sites with >= %d clean days", len(sites), cfg["min_valid_days"])
    return obs[["site", "date", "pm25"]], sites.reset_index(drop=True)
