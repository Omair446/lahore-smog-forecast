"""Turns daily data into training examples.

One example = (station, issue day T, horizon h). The model predicts the station's mean PM2.5 on
day T+h using only what is known on the morning of day T:
  - station readings up to yesterday (T-1)          -> obs_* features
  - CAMS model forecast for the target day          -> cams_*_t
  - weather forecast for the target day             -> *_t  (wind, mixing height, rain ...)
  - fires detected up to yesterday                  -> fires_*
  - season (day of year)

Every station feature is shifted by at least one day, so the model never sees the answer.
The same function builds training rows and today's forecast rows, so training and live code match.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OBS_FEATURES = ["obs_lag1", "obs_lag2", "obs_lag3", "obs_mean7", "obs_max7", "obs_n7", "cams_bias7"]
CAMS_FEATURES = ["cams_pm25_t", "cams_pm25_max_t", "cams_pm10_t", "cams_dust_t", "cams_aod_t", "cams_lag1"]
WX_FEATURES = ["t2m_t", "rh_t", "ws_t", "ws_min_t", "u_t", "v_t", "precip_t", "blh_mean_t", "blh_min_t",
               "precip_lag1"]
FIRE_FEATURES = ["fires_total_lag1", "fires_east_lag1", "fires_west_lag1", "fires_frp_lag1", "fires_total_3d"]
CAL_FEATURES = ["doy_sin", "doy_cos", "site_code"]

# human-friendly names for the dashboard's "why" panel
LABELS = {
    "obs_lag1": "Yesterday's smog level", "obs_lag2": "Smog 2 days ago", "obs_lag3": "Smog 3 days ago",
    "obs_mean7": "Last week's average smog", "obs_max7": "Last week's worst day",
    "obs_n7": "Sensor data available", "cams_bias7": "Recent CAMS error at this station",
    "cams_pm25_t": "CAMS air-quality model forecast", "cams_pm25_max_t": "CAMS worst-hour forecast",
    "cams_pm10_t": "Coarse dust (PM10) forecast", "cams_dust_t": "Desert dust forecast",
    "cams_aod_t": "Haze in the air column (AOD)", "cams_lag1": "CAMS level yesterday",
    "t2m_t": "Temperature", "rh_t": "Humidity", "ws_t": "Wind speed", "ws_min_t": "Calmest hour wind",
    "u_t": "East-west wind", "v_t": "North-south wind", "precip_t": "Rain on the day",
    "blh_mean_t": "Mixing height (how high smog can spread)", "blh_min_t": "Lowest mixing height",
    "precip_lag1": "Rain yesterday", "fires_total_lag1": "Crop fires in Punjab yesterday",
    "fires_east_lag1": "Fires east of Lahore", "fires_west_lag1": "Fires west of Lahore",
    "fires_frp_lag1": "Fire intensity yesterday", "fires_total_3d": "Fires in the last 3 days",
    "doy_sin": "Season", "doy_cos": "Season", "site_code": "Station location",
}
LABELS_UR = {
    "obs_lag1": "کل کی اسموگ", "obs_lag2": "دو دن پہلے کی اسموگ", "obs_lag3": "تین دن پہلے کی اسموگ",
    "obs_mean7": "پچھلے ہفتے کی اوسط اسموگ", "obs_max7": "پچھلے ہفتے کا بدترین دن", "obs_n7": "سینسر ڈیٹا کی دستیابی",
    "cams_pm25_t": "فضائی معیار کے ماڈل کی پیشگوئی", "cams_pm25_max_t": "ماڈل کے مطابق بدترین گھنٹہ",
    "cams_pm10_t": "موٹی دھول (PM10) کی پیشگوئی", "cams_dust_t": "صحرائی دھول", "cams_aod_t": "فضا میں دھند (AOD)",
    "cams_lag1": "کل ماڈل کی سطح", "fires_frp_lag1": "کل آگ کی شدت",
    "ws_t": "ہوا کی رفتار", "ws_min_t": "سب سے پرسکون ہوا",
    "blh_mean_t": "ہوا کے پھیلاؤ کی اونچائی", "blh_min_t": "ہوا کے پھیلاؤ کی کم ترین اونچائی",
    "precip_t": "بارش", "precip_lag1": "کل کی بارش", "rh_t": "نمی", "t2m_t": "درجہ حرارت",
    "fires_total_lag1": "پنجاب میں فصلوں کی آگ", "fires_east_lag1": "لاہور کے مشرق میں آگ",
    "fires_west_lag1": "لاہور کے مغرب میں آگ", "fires_total_3d": "پچھلے تین دن کی آگ",
    "doy_sin": "موسم", "doy_cos": "موسم", "cams_bias7": "اسٹیشن پر ماڈل کی حالیہ غلطی",
    "site_code": "اسٹیشن کا مقام", "u_t": "مشرق مغرب ہوا", "v_t": "شمال جنوب ہوا",
}


def feature_columns(with_fires: bool) -> list[str]:
    cols = OBS_FEATURES + CAMS_FEATURES + WX_FEATURES + CAL_FEATURES
    return cols + FIRE_FEATURES if with_fires else cols


def _melt(wide: pd.DataFrame, name: str) -> pd.DataFrame:
    out = wide.copy()
    out.index.name = "date"
    out.columns.name = None
    return out.reset_index().melt(id_vars="date", var_name="site", value_name=name)


def make_examples(obs: pd.DataFrame, cams: pd.DataFrame, wx: pd.DataFrame, fires: pd.DataFrame | None,
                  horizons: list[int], site_codes: dict[str, int], sites: list[str] | None = None,
                  issue_dates: list | None = None) -> pd.DataFrame:
    frames = [cams["date"], wx["date"], obs["date"]] + ([fires["date"]] if fires is not None else [])
    all_dates = pd.concat(frames)
    dates = pd.date_range(all_dates.min(), all_dates.max(), freq="D")

    if len(obs):
        wide = obs.pivot_table(index="date", columns="site", values="pm25").reindex(dates)
    else:
        wide = pd.DataFrame(index=dates, dtype=float)
    for s in sites or []:  # make sure every requested station has a column, even with no readings
        if s not in wide:
            wide[s] = np.nan
    c = cams.set_index("date").reindex(dates)
    w = wx.set_index("date").reindex(dates)

    station_feats = {
        "obs_lag1": wide.shift(1), "obs_lag2": wide.shift(2), "obs_lag3": wide.shift(3),
        "obs_mean7": wide.shift(1).rolling(7, min_periods=3).mean(),
        "obs_max7": wide.shift(1).rolling(7, min_periods=3).max(),
        "obs_n7": wide.shift(1).rolling(7, min_periods=1).count(),
        "cams_bias7": wide.sub(c["cams_pm25"], axis=0).shift(1).rolling(7, min_periods=3).mean(),
    }
    base = None
    for name, frame in station_feats.items():
        m = _melt(frame, name)
        base = m if base is None else base.merge(m, on=["date", "site"])

    common = pd.DataFrame(index=dates)
    common["cams_lag1"] = c["cams_pm25"].shift(1)
    common["precip_lag1"] = w["precip"].shift(1)
    if fires is not None:
        f = fires.set_index("date").reindex(dates)
        for col in ["fires_total", "fires_east", "fires_west", "fires_frp"]:
            common[f"{col}_lag1"] = f[col].shift(1)
        common["fires_total_3d"] = f["fires_total"].shift(1).rolling(3, min_periods=1).sum()

    out = []
    for h in horizons:
        tgt = pd.DataFrame(index=dates)
        for col in ["cams_pm25", "cams_pm25_max", "cams_pm10", "cams_dust", "cams_aod"]:
            tgt[f"{col}_t"] = c[col].shift(-h)
        for col in ["t2m", "rh", "ws", "ws_min", "u", "v", "precip", "blh_mean", "blh_min"]:
            tgt[f"{col}_t"] = w[col].shift(-h)
        doy = (dates + pd.Timedelta(days=h)).dayofyear.to_numpy()
        tgt["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        tgt["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        day = common.join(tgt)
        day.index.name = "date"
        rows = base.merge(day.reset_index(), on="date", how="left")
        rows = rows.merge(_melt(wide.shift(-h), "y"), on=["date", "site"], how="left")
        rows["h"] = h
        rows["target_date"] = rows["date"] + pd.Timedelta(days=h)
        out.append(rows)

    ex = pd.concat(out, ignore_index=True).rename(columns={"date": "issue_date"})
    ex["site_code"] = ex["site"].map(site_codes).astype(float)
    if sites is not None:
        ex = ex[ex["site"].isin(sites)]
    if issue_dates is not None:
        ex = ex[ex["issue_date"].isin(pd.to_datetime(list(issue_dates)))]
    for col in FIRE_FEATURES:
        if col not in ex:
            ex[col] = np.nan
    return ex.reset_index(drop=True)
