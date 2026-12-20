"""The most important test: the model must never see the future (no data leakage)."""
from datetime import date

import numpy as np
import pandas as pd

from smogcast.features import OBS_FEATURES, make_examples
from smogcast.simulate import simulate


def _data():
    return simulate(date(2024, 1, 1), date(2024, 3, 31), date(2024, 4, 4), seed=1)


def _examples(d):
    codes = {s: i for i, s in enumerate(d["sites"]["site"])}
    return make_examples(d["obs"], d["cams"], d["wx"], d["fires"], [0, 1, 2], codes, sites=list(codes))


def test_station_features_ignore_today_and_future():
    d = _data()
    issue = pd.Timestamp("2024-03-10")
    before = _examples(d)
    # wreck every reading from the issue day onwards
    d2 = {**d, "obs": d["obs"].copy()}
    d2["obs"].loc[d2["obs"]["date"] >= issue, "pm25"] = 9999.0
    after = _examples(d2)
    cols = OBS_FEATURES
    a = before[before["issue_date"] == issue].sort_values(["site", "h"])[cols].to_numpy()
    b = after[after["issue_date"] == issue].sort_values(["site", "h"])[cols].to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_target_is_the_reading_h_days_ahead():
    d = _data()
    ex = _examples(d)
    obs = d["obs"].set_index(["site", "date"])["pm25"]
    sample = ex.dropna(subset=["y"]).sample(50, random_state=0)
    for r in sample.itertuples():
        assert np.isclose(r.y, obs[(r.site, r.issue_date + pd.Timedelta(days=r.h))])
        assert r.target_date == r.issue_date + pd.Timedelta(days=r.h)


def test_lag1_is_yesterday():
    d = _data()
    ex = _examples(d)
    obs = d["obs"].set_index(["site", "date"])["pm25"]
    for r in ex.dropna(subset=["obs_lag1"]).sample(50, random_state=1).itertuples():
        assert np.isclose(r.obs_lag1, obs[(r.site, r.issue_date - pd.Timedelta(days=1))])


def test_cams_and_weather_come_from_the_target_day():
    d = _data()
    ex = _examples(d)
    cams = d["cams"].set_index("date")["cams_pm25"]
    for r in ex.sample(30, random_state=2).itertuples():
        if np.isfinite(r.cams_pm25_t):
            assert np.isclose(r.cams_pm25_t, cams[r.target_date])
