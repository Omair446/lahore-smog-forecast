"""Open-Meteo: free, no API key.

- Air quality: Copernicus CAMS global model (PM2.5, PM10, dust, aerosol optical depth), ~45 km grid.
  CAMS is a physics model on a coarse grid. It usually gets the *pattern* right but can miss the
  size of Lahore's worst smog. Our ML model learns to correct it using real ground sensors.
- Weather: wind, humidity, temperature, rain and boundary-layer height (how high pollution can mix).

Data: Open-Meteo.com (CC BY 4.0), contains modified Copernicus Atmosphere Monitoring Service information.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .http import FetchError, get

log = logging.getLogger(__name__)

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HIST_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

AQ_VARS = ["pm2_5", "pm10", "dust", "aerosol_optical_depth"]
WX_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
           "wind_direction_10m", "precipitation", "boundary_layer_height"]


def _hourly_frame(js: dict) -> pd.DataFrame:
    df = pd.DataFrame(js["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    # a variable with no data for a period comes back as all nulls (object dtype) - force numbers
    for col in df.columns.drop("time"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _chunks(start: date, end: date, days: int = 366):
    cur = start
    while cur <= end:
        stop = min(end, cur + timedelta(days=days - 1))
        yield cur, stop
        cur = stop + timedelta(days=1)


# ---------------------------------------------------------------- air quality (CAMS)

def air_quality_history(lat: float, lon: float, start: date, end: date, tz: str) -> pd.DataFrame:
    frames = []
    for a, b in _chunks(start, end):
        js = get(AQ_URL, {
            "latitude": lat, "longitude": lon, "hourly": ",".join(AQ_VARS),
            "start_date": a.isoformat(), "end_date": b.isoformat(),
            "timezone": tz, "domains": "cams_global",
        })
        frames.append(_hourly_frame(js))
    return pd.concat(frames, ignore_index=True)


def air_quality_recent(lat: float, lon: float, tz: str, past_days: int = 21, forecast_days: int = 5) -> pd.DataFrame:
    js = get(AQ_URL, {
        "latitude": lat, "longitude": lon, "hourly": ",".join(AQ_VARS),
        "past_days": past_days, "forecast_days": forecast_days,
        "timezone": tz, "domains": "cams_global",
    })
    return _hourly_frame(js)


def daily_air(hourly: pd.DataFrame) -> pd.DataFrame:
    """Hourly CAMS -> one row per local day."""
    df = hourly.copy()
    df["date"] = df["time"].dt.normalize()
    g = df.groupby("date")
    out = pd.DataFrame({
        "cams_pm25": g["pm2_5"].mean(),
        "cams_pm25_max": g["pm2_5"].max(),
        "cams_pm10": g["pm10"].mean(),
        "cams_dust": g["dust"].mean(),
        "cams_aod": g["aerosol_optical_depth"].mean(),
        "_n": g["pm2_5"].count(),
    })
    out.loc[out["_n"] < 12, :] = np.nan  # need at least half a day of data
    return out.drop(columns="_n").reset_index()


# ---------------------------------------------------------------- weather

def _weather_call(url: str, params: dict) -> pd.DataFrame:
    params = {**params, "wind_speed_unit": "ms", "hourly": ",".join(WX_VARS)}
    try:
        return _hourly_frame(get(url, params))
    except FetchError as e:
        # some weather models/archives do not provide boundary-layer height
        if "boundary_layer_height" not in str(e):
            raise
        log.warning("boundary_layer_height not available here, continuing without it")
        params["hourly"] = ",".join(v for v in WX_VARS if v != "boundary_layer_height")
        return _hourly_frame(get(url, params))


def weather_history(lat: float, lon: float, start: date, end: date, tz: str,
                    source: str = "historical_forecast") -> pd.DataFrame:
    urls = [HIST_FORECAST_URL, ARCHIVE_URL] if source == "historical_forecast" else [ARCHIVE_URL]
    last_err = None
    for url in urls:
        try:
            frames = [_weather_call(url, {"latitude": lat, "longitude": lon, "timezone": tz,
                                          "start_date": a.isoformat(), "end_date": b.isoformat()})
                      for a, b in _chunks(start, end)]
            log.info("weather history from %s", url.split("/")[2])
            return pd.concat(frames, ignore_index=True)
        except FetchError as e:
            last_err = e
            log.warning("weather history failed at %s: %s", url.split("/")[2], e)
    raise last_err  # type: ignore[misc]


def weather_recent(lat: float, lon: float, tz: str, past_days: int = 21, forecast_days: int = 5) -> pd.DataFrame:
    return _weather_call(FORECAST_URL, {"latitude": lat, "longitude": lon, "timezone": tz,
                                        "past_days": past_days, "forecast_days": forecast_days})


def daily_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    df = hourly.copy()
    df["date"] = df["time"].dt.normalize()
    rad = np.deg2rad(df["wind_direction_10m"])
    # wind vector (direction = where wind comes FROM): u > 0 means wind blowing toward the east
    df["u"] = -df["wind_speed_10m"] * np.sin(rad)
    df["v"] = -df["wind_speed_10m"] * np.cos(rad)
    g = df.groupby("date")
    out = pd.DataFrame({
        "t2m": g["temperature_2m"].mean(),
        "rh": g["relative_humidity_2m"].mean(),
        "ws": g["wind_speed_10m"].mean(),
        "ws_min": g["wind_speed_10m"].min(),
        "u": g["u"].mean(),
        "v": g["v"].mean(),
        "precip": g["precipitation"].sum(min_count=1),
        "_n": g["temperature_2m"].count(),
    })
    if "boundary_layer_height" in df:
        out["blh_mean"] = g["boundary_layer_height"].mean()
        out["blh_min"] = g["boundary_layer_height"].min()
    else:
        out["blh_mean"] = np.nan
        out["blh_min"] = np.nan
    out.loc[out["_n"] < 12, :] = np.nan
    return out.drop(columns="_n").reset_index()
