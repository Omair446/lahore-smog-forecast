"""End-to-end run on simulated data: train -> forecast -> files the website reads."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(module: str, out: Path) -> None:
    env = {**os.environ, "SMOGCAST_OUT": str(out)}
    for k in ("OPENAQ_API_KEY", "FIRMS_MAP_KEY", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        env.pop(k, None)
    subprocess.run([sys.executable, "-m", module, "--offline"], cwd=ROOT, env=env, check=True)


def test_offline_train_and_forecast(tmp_path):
    _run("smogcast.train", tmp_path)
    metrics = json.loads((tmp_path / "docs/data/metrics.json").read_text())
    assert metrics["simulated"] is True
    for h, r in metrics["horizons"].items():
        # on simulated data the model must beat every simple baseline
        assert r["model"]["mae"] < r["cams_bias"]["mae"] < r["cams_raw"]["mae"]
        assert r["model"]["mae"] < r["persistence"]["mae"]
        assert 0.7 <= r["interval_coverage"] <= 0.9

    _run("smogcast.forecast", tmp_path)
    fc = json.loads((tmp_path / "docs/data/forecast.json").read_text(encoding="utf-8"))
    assert fc["mode"] == "ml" and fc["simulated"] is True
    assert [d["h"] for d in fc["days"]] == [0, 1, 2]
    for d in fc["days"]:
        assert d["pm25_low"] <= d["pm25"] <= d["pm25_high"]
        assert d["category_ur"] and d["advice_ur"]
    assert fc["drivers"]["0"] and fc["sites"]
    assert fc["alert"]["sent"] is False  # never alerts on simulated data
    assert (tmp_path / "docs/data/history.json").exists()


def test_live_scorecard_checks_old_forecasts():
    import pandas as pd

    from smogcast.forecast import update_history

    history = [{"issued": "2026-12-01", "target": "2026-12-02", "h": 1, "pm25": 200.0, "low": 150, "high": 260,
                "mode": "ml", "simulated": False, "actual": None}]
    forecast = {"issued_for": "2026-12-05", "mode": "ml", "days": [
        {"h": 0, "date": "2026-12-05", "pm25": 180.0, "pm25_low": 140.0, "pm25_high": 230.0}]}
    obs = pd.Series({pd.Timestamp("2026-12-02"): 220.0})
    hist, score = update_history(history, forecast, obs, simulated=False)
    assert hist[0]["actual"] == 220.0
    assert score["1"]["mae"] == 20.0 and score["1"]["n"] == 1
