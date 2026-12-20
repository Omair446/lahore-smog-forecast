"""Collects all inputs for training (long history) or for today's forecast (recent window + forecasts)."""
from __future__ import annotations

import logging
from datetime import date, timedelta

import pandas as pd

from .config import CACHE_DIR, Keys
from .simulate import simulate
from .sources import firms, openaq, openmeteo

log = logging.getLogger(__name__)
RECENT_DAYS = 21
FORECAST_DAYS = 5


def _cut(df: pd.DataFrame | None, start=None, end=None) -> pd.DataFrame | None:
    if df is None:
        return None
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= df["date"] >= pd.Timestamp(start)
    if end is not None:
        m &= df["date"] <= pd.Timestamp(end)
    return df[m].reset_index(drop=True)


def _sim(cfg: dict, today: date) -> dict:
    # always simulate the same full span so history and "recent" data are one continuous story
    return simulate(date.fromisoformat(cfg["history_start"]), today - timedelta(days=1),
                    today + timedelta(days=FORECAST_DAYS - 1), seed=cfg["model"]["seed"])


def _fires(cfg: dict, keys: Keys, start: date, end: date, today: date) -> pd.DataFrame | None:
    if not keys.firms:
        log.warning("FIRMS_MAP_KEY not set - fire features will be left out")
        return None
    try:
        return firms.daily_fires(keys.firms, cfg["firms"], start, end, today, cache_dir=CACHE_DIR)
    except Exception as e:
        log.warning("FIRMS failed (%s) - fire features will be left out", e)
        return None


def load_history(cfg: dict, keys: Keys, today: date, offline: bool = False) -> dict:
    start = date.fromisoformat(cfg["history_start"])
    end = today - timedelta(days=1)
    if offline:
        d = _sim(cfg, today)
        d["cams"], d["wx"] = _cut(d["cams"], end=end), _cut(d["wx"], end=end)
        return d

    if not keys.openaq:
        raise SystemExit(
            "OPENAQ_API_KEY is missing. Training needs real ground-sensor data.\n"
            "Get a free key at https://explore.openaq.org and add it as a GitHub Actions secret.")
    c = cfg["city"]
    obs, sites = openaq.load_observations(c["lat"], c["lon"], start, end, keys.openaq, cfg["openaq"])
    if obs.empty:
        raise SystemExit("OpenAQ returned no usable PM2.5 data near the city - check radius / key.")
    cams = openmeteo.daily_air(openmeteo.air_quality_history(c["lat"], c["lon"], start, end, c["timezone"]))
    wx = openmeteo.daily_weather(openmeteo.weather_history(c["lat"], c["lon"], start, end, c["timezone"],
                                                           cfg["weather"]["history_source"]))
    fires = _fires(cfg, keys, start, end, today)
    return {"obs": obs, "sites": sites, "cams": cams, "wx": wx, "fires": fires, "simulated": False}


def load_recent(cfg: dict, keys: Keys, today: date, sites: pd.DataFrame | None,
                offline: bool = False) -> dict:
    start = today - timedelta(days=RECENT_DAYS)
    yesterday = today - timedelta(days=1)
    if offline:
        d = _sim(cfg, today)
        return {"obs": _cut(d["obs"], start), "sites": d["sites"], "cams": _cut(d["cams"], start),
                "wx": _cut(d["wx"], start), "fires": _cut(d["fires"], start), "simulated": True}

    c = cfg["city"]
    obs = pd.DataFrame(columns=["site", "date", "pm25"])
    if keys.openaq and sites is not None and len(sites):
        try:
            obs, _ = openaq.load_observations(c["lat"], c["lon"], start, yesterday, keys.openaq,
                                              cfg["openaq"], sites=sites)
        except Exception as e:
            log.warning("OpenAQ recent data failed (%s) - forecasting without latest readings", e)
    elif not keys.openaq:
        log.warning("OPENAQ_API_KEY not set - forecasting without latest readings")

    cams = openmeteo.daily_air(openmeteo.air_quality_recent(c["lat"], c["lon"], c["timezone"],
                                                            RECENT_DAYS, FORECAST_DAYS))
    wx = openmeteo.daily_weather(openmeteo.weather_recent(c["lat"], c["lon"], c["timezone"],
                                                          RECENT_DAYS, FORECAST_DAYS))
    fires = _fires(cfg, keys, start, yesterday, today)
    return {"obs": obs, "sites": sites, "cams": cams, "wx": wx, "fires": fires, "simulated": False}
