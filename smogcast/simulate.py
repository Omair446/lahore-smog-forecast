"""Simulated Lahore data for offline testing (used by `--offline` and the test suite).

It is NOT real data. It mimics the real patterns so the whole pipeline can be tested without
internet or API keys: smog peaks in Nov-Jan, calm winds and a low mixing height trap pollution,
crop fires add smoke, rain cleans the air, and the CAMS model underestimates the worst days.
Everything produced from it is labelled "simulated" so it can never be mistaken for a real forecast.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

SIM_SITES = pd.DataFrame([
    {"site": "sim1", "sensor_id": 1, "name": "Gulberg (simulated)", "lat": 31.5100, "lon": 74.3450, "offset": 0.00},
    {"site": "sim2", "sensor_id": 2, "name": "Johar Town (simulated)", "lat": 31.4690, "lon": 74.2720, "offset": 0.10},
    {"site": "sim3", "sensor_id": 3, "name": "Shahdara (simulated)", "lat": 31.6200, "lon": 74.2850, "offset": 0.22},
    {"site": "sim4", "sensor_id": 4, "name": "DHA (simulated)", "lat": 31.4730, "lon": 74.4050, "offset": -0.08},
])


def simulate(start: date, last_obs_day: date, last_forecast_day: date, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, last_forecast_day, freq="D")
    n = len(dates)
    doy = dates.dayofyear.to_numpy()
    winter = np.cos(2 * np.pi * (doy - 349) / 365.25)  # +1 mid-December, -1 mid-June

    ws = np.clip(2.7 - 0.9 * winter + 0.7 * rng.normal(size=n), 0.3, None)
    blh = np.clip(950 - 480 * winter + 170 * rng.normal(size=n), 90, None)
    t2m = 25 - 11 * winter + 1.5 * rng.normal(size=n)
    rh = np.clip(55 + 15 * winter + 8 * rng.normal(size=n), 15, 100)
    rain_p = 0.04 + 0.35 * np.exp(-((doy - 215) / 25) ** 2) + 0.05 * np.exp(-((doy - 40) / 20) ** 2)
    precip = np.where(rng.random(n) < rain_p, rng.exponential(8, n), 0.0)
    wdir = rng.uniform(0, 360, n)
    wx = pd.DataFrame({
        "date": dates, "t2m": t2m, "rh": rh, "ws": ws, "ws_min": ws * 0.4,
        "u": -ws * np.sin(np.deg2rad(wdir)), "v": -ws * np.cos(np.deg2rad(wdir)),
        "precip": precip, "blh_mean": blh, "blh_min": blh * 0.25,
    })

    lam = (25 + 2400 * np.exp(-((doy - 305) / 12) ** 2) + 900 * np.exp(-((doy - 125) / 14) ** 2))
    fires_total = rng.poisson(lam * rng.lognormal(0, 0.4, n))
    fires_east = rng.binomial(fires_total, 0.7)
    fires = pd.DataFrame({
        "date": dates, "fires_total": fires_total, "fires_east": fires_east,
        "fires_west": fires_total - fires_east, "fires_frp": fires_total * rng.gamma(2.0, 6.0, n),
    })

    fires_lag1 = np.r_[fires_total[0], fires_total[:-1]]
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.6 * ar[i - 1] + 0.18 * rng.normal()
    log_true = (4.0 + 0.9 * winter + 0.35 * np.log1p(fires_lag1 / 100)
                - 0.45 * np.log(ws / 2.5) - 0.30 * np.log(blh / 700) - 0.25 * (precip > 2) + ar)
    true = np.exp(log_true)

    cams = np.exp(0.85 * log_true + 0.1 + 0.2 * rng.normal(size=n))
    air = pd.DataFrame({
        "date": dates, "cams_pm25": cams, "cams_pm25_max": cams * 1.6, "cams_pm10": cams * 1.8,
        "cams_dust": np.clip(15 - 10 * winter + 5 * rng.normal(size=n), 0, None), "cams_aod": cams / 150,
    })

    obs_frames = []
    obs_mask = dates <= pd.Timestamp(last_obs_day)
    for _, s in SIM_SITES.iterrows():
        vals = true * np.exp(s["offset"] + 0.08 * rng.normal(size=n))
        keep = obs_mask & (rng.random(n) > 0.08)
        gap = rng.integers(0, max(1, n - 30))  # one 3-week outage per site
        keep[gap:gap + 21] = False
        obs_frames.append(pd.DataFrame({"site": s["site"], "date": dates[keep], "pm25": vals[keep]}))
    obs = pd.concat(obs_frames, ignore_index=True)

    sites = SIM_SITES.drop(columns="offset").copy()
    sites["valid_days"] = sites["site"].map(obs.groupby("site").size()).astype(int)
    hist_mask = dates <= pd.Timestamp(last_obs_day)
    return {
        "obs": obs, "sites": sites,
        "cams": air, "wx": wx,
        "fires": fires[hist_mask].reset_index(drop=True),  # no fires known for the future
        "simulated": True,
    }
