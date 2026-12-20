"""Parsers for each API, tested with sample responses shaped like the real ones (no internet needed)."""
import numpy as np
import pandas as pd

from smogcast.sources import firms, openaq, openmeteo


def _hourly(n_days=2, **cols):
    times = pd.date_range("2026-12-01", periods=24 * n_days, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    return {"hourly": {"time": times, **{k: [v] * len(times) for k, v in cols.items()}}}


def test_daily_weather_from_open_meteo_json():
    js = _hourly(temperature_2m=12.0, relative_humidity_2m=80, wind_speed_10m=2.0, wind_direction_10m=90.0,
                 precipitation=0.5, boundary_layer_height=300.0)
    d = openmeteo.daily_weather(openmeteo._hourly_frame(js))
    assert len(d) == 2
    r = d.iloc[0]
    assert r.precip == 12.0 and r.blh_min == 300.0 and r.ws == 2.0
    # wind FROM the east (90°) blows toward the west -> u negative, v ~ 0
    assert np.isclose(r.u, -2.0) and abs(r.v) < 1e-9


def test_daily_weather_without_boundary_layer():
    js = _hourly(temperature_2m=12.0, relative_humidity_2m=80, wind_speed_10m=2.0, wind_direction_10m=0.0,
                 precipitation=0.0)
    d = openmeteo.daily_weather(openmeteo._hourly_frame(js))
    assert d["blh_mean"].isna().all()


def test_daily_air_needs_half_a_day():
    js = _hourly(pm2_5=100.0, pm10=150.0, dust=5.0, aerosol_optical_depth=0.5)
    js["hourly"]["pm2_5"][24:24 + 20] = [None] * 20  # day 2 has only 4 hours
    d = openmeteo.daily_air(openmeteo._hourly_frame(js))
    assert d["cams_pm25"].iloc[0] == 100.0 and np.isnan(d["cams_pm25"].iloc[1])


def test_all_null_variable_becomes_numeric():
    js = _hourly(pm2_5=100.0, pm10=150.0, dust=None, aerosol_optical_depth=None)
    df = openmeteo._hourly_frame(js)
    assert df["dust"].dtype == "float64"
    d = openmeteo.daily_air(df)
    assert d["cams_dust"].dtype == "float64" and d["cams_dust"].isna().all()


def test_openaq_parsing(monkeypatch):
    locations = {"results": [
        {"id": 10, "name": "Lahore - Gulberg", "coordinates": {"latitude": 31.51, "longitude": 74.34},
         "provider": {"name": "AirGradient"}, "datetimeLast": {"utc": "2026-12-19T23:00:00Z"},
         "sensors": [{"id": 101, "parameter": {"id": 2, "name": "pm25"}},
                     {"id": 102, "parameter": {"id": 1, "name": "pm10"}}]}]}
    days = {"results": [
        {"value": 180.5, "period": {"datetimeFrom": {"utc": "2026-12-17T19:00:00Z", "local": "2026-12-18T00:00:00+05:00"}},
         "coverage": {"percentComplete": 95.8}},
        {"value": 2000.0, "period": {"datetimeFrom": {"local": "2026-12-19T00:00:00+05:00"}},
         "coverage": {"percentComplete": 100}},
        {"value": 150.0, "period": {"datetimeFrom": {"local": "2026-12-20T00:00:00+05:00"}},
         "coverage": {"percentComplete": 20}},
    ]}

    def fake_call(path, params, key):
        return locations if path == "/locations" else days

    monkeypatch.setattr(openaq, "_call", fake_call)
    sites = openaq.find_pm25_sensors(31.52, 74.36, 25000, "k")
    assert list(sites["sensor_id"]) == [101] and sites.iloc[0]["provider"] == "AirGradient"
    cfg = {"value_range": [1, 1500], "min_coverage_pct": 50, "min_valid_days": 1, "max_sites": 5,
           "radius_m": 25000, "pm25_parameter_id": 2}
    obs, kept = openaq.load_observations(31.52, 74.36, pd.Timestamp("2026-12-01").date(),
                                         pd.Timestamp("2026-12-20").date(), "k", cfg)
    # local date is used; the 2000 value (sensor error) and the 20%-coverage day are dropped
    assert obs["date"].tolist() == [pd.Timestamp("2026-12-18")]
    assert obs["pm25"].tolist() == [180.5] and kept.iloc[0]["valid_days"] == 1


def test_firms_summary_converts_to_pakistan_date_and_splits_sides():
    raw = pd.DataFrame({
        "latitude": [31.0, 30.9, 31.2, 31.1],
        "longitude": [75.5, 75.6, 73.8, 75.0],
        "acq_date": ["2026-11-01", "2026-11-01", "2026-11-01", "2026-11-01"],
        "acq_time": [830, 2015, 845, 900],  # 20:15 UTC = 01:15 next day in Pakistan
        "confidence": ["n", "h", "n", "l"],
        "frp": [10.0, 20.0, 5.0, 99.0],
    })
    cfg = {"east_split_lon": 74.5, "drop_low_confidence": True}
    d = firms._summarise(raw, cfg).set_index("date")
    assert d.loc["2026-11-01", "fires_total"] == 2      # low-confidence fire dropped, one moved to next day
    assert d.loc["2026-11-01", "fires_east"] == 1 and d.loc["2026-11-01", "fires_west"] == 1
    assert d.loc["2026-11-02", "fires_total"] == 1


def test_firms_error_text_is_detected(monkeypatch):
    monkeypatch.setattr(firms, "get", lambda *a, **k: "Invalid MAP_KEY.")
    try:
        firms._fetch("bad", "VIIRS_NOAA20_NRT", [72, 29, 77.5, 33], pd.Timestamp("2026-12-01").date(), 1)
    except firms.FetchError as e:
        assert "Invalid" in str(e)
    else:
        raise AssertionError("expected FetchError")
