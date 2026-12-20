"""Make today's 3-day forecast and publish it for the dashboard.

    python -m smogcast.forecast             # real data (run daily by GitHub Actions)
    python -m smogcast.forecast --offline   # simulated data, for testing

Writes docs/data/forecast.json (read by the website) and keeps docs/data/history.json, a log of every
forecast. When real readings arrive later, old forecasts are checked against them, so the site shows a
live accuracy score - not just the score from training.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from . import aqi
from .alerts import DAY_EN, DAY_UR, build_alert, send_telegram
from .config import DOCS_DATA_DIR, MODELS_DIR, ensure_dirs, load_config, load_keys, local_today
from .data import load_recent
from .features import LABELS, LABELS_UR, make_examples
from .model import load, model_name, predict_pm25, to_numeric

log = logging.getLogger("smogcast.forecast")

UNITS = {
    "ws_t": "{:.1f} m/s", "ws_min_t": "{:.1f} m/s", "u_t": "{:+.1f} m/s", "v_t": "{:+.1f} m/s",
    "blh_mean_t": "{:.0f} m", "blh_min_t": "{:.0f} m", "precip_t": "{:.1f} mm", "precip_lag1": "{:.1f} mm",
    "rh_t": "{:.0f}%", "t2m_t": "{:.1f} °C", "fires_total_lag1": "{:.0f} fires", "fires_east_lag1": "{:.0f} fires",
    "fires_west_lag1": "{:.0f} fires", "fires_total_3d": "{:.0f} fires", "fires_frp_lag1": "{:.0f} MW",
    "cams_aod_t": "{:.2f}", "obs_n7": "{:.0f} of 7 days",
}
HIDDEN_DRIVERS = {"site_code"}  # station identity is not an explanation for the public


def _value_text(feat: str, value: float) -> str | None:
    if value is None or not np.isfinite(value):
        return None
    if feat in UNITS:
        return UNITS[feat].format(value)
    if feat.startswith(("obs_", "cams_")):
        return f"{value:.0f} µg/m³"
    return None


def explain(booster, X: pd.DataFrame, feats: list[str], top: int = 4) -> list[dict]:
    """SHAP contributions (log space) averaged over stations -> the biggest reasons for the forecast."""
    contrib = booster.predict(to_numeric(X[feats]), pred_contrib=True)[:, :-1].mean(axis=0)
    s = pd.Series(contrib, index=feats)
    s = s.groupby(lambda f: "season" if f in ("doy_sin", "doy_cos") else f).sum()
    s = s.drop(labels=[f for f in HIDDEN_DRIVERS if f in s.index])
    total = s.abs().sum() or 1.0
    out = []
    for feat in s.abs().sort_values(ascending=False).index[:top]:
        val = None if feat == "season" else float(X[feat].median())
        out.append({
            "feature": feat,
            "label_en": "Time of year" if feat == "season" else LABELS.get(feat, feat),
            "label_ur": "موسم" if feat == "season" else LABELS_UR.get(feat, LABELS.get(feat, feat)),
            "direction": "up" if s[feat] > 0 else "down",
            "share_pct": round(float(100 * abs(s[feat]) / total), 1),
            "value_text": None if val is None else _value_text(feat, val),
        })
    return out


def _day_entry(h: int, today, pm25: float, low: float | None, high: float | None, cams: float | None) -> dict:
    d = {"h": h, "date": (today + timedelta(days=h)).isoformat(), "label_en": DAY_EN[h], "label_ur": DAY_UR[h]}
    d.update(aqi.describe(pm25))
    d["pm25_low"] = None if low is None else round(float(low), 1)
    d["pm25_high"] = None if high is None else round(float(high), 1)
    d["cams_pm25"] = None if cams is None or not np.isfinite(cams) else round(float(cams), 1)
    return d


def _city_obs(obs: pd.DataFrame) -> pd.Series:
    if obs is None or obs.empty:
        return pd.Series(dtype=float)
    return obs.groupby("date")["pm25"].median()


def update_history(history: list[dict], forecast: dict, city_obs: pd.Series, simulated: bool) -> tuple[list, dict]:
    issued = forecast["issued_for"]
    history = [e for e in history if e["issued"] != issued]  # re-runs replace the same day
    for d in forecast["days"]:
        history.append({"issued": issued, "target": d["date"], "h": d["h"], "pm25": d["pm25"],
                        "low": d["pm25_low"], "high": d["pm25_high"], "mode": forecast["mode"],
                        "simulated": simulated, "actual": None})
    obs_by_day = {k.strftime("%Y-%m-%d"): float(v) for k, v in city_obs.items()}
    for e in history:
        if e.get("actual") is None and e["target"] in obs_by_day:
            e["actual"] = round(obs_by_day[e["target"]], 1)
    cutoff = (pd.Timestamp(issued) - pd.Timedelta(days=400)).strftime("%Y-%m-%d")
    history = [e for e in history if e["issued"] >= cutoff]

    recent_cut = (pd.Timestamp(issued) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    score = {}
    for h in sorted({e["h"] for e in history}):
        done = [e for e in history if e["h"] == h and e["actual"] is not None and e["pm25"] is not None
                and e["target"] >= recent_cut and e.get("simulated") == simulated]
        if not done:
            continue
        err = np.array([e["pm25"] - e["actual"] for e in done])
        hits = np.mean([aqi.category_key(e["pm25"]) == aqi.category_key(e["actual"]) for e in done])
        score[str(h)] = {"n": len(done), "mae": round(float(np.mean(np.abs(err))), 1),
                         "bias": round(float(np.mean(err)), 1), "category_hits": round(float(hits), 3)}
    return history, score


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use simulated data (no internet)")
    ap.add_argument("--no-alerts", action="store_true", help="never send Telegram messages")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg, keys = load_config(), load_keys()
    ensure_dirs()
    today = local_today(cfg)
    models, meta = load(MODELS_DIR)
    if meta and bool(meta.get("simulated")) != args.offline:
        log.warning("saved models were trained on %s data - not using them for a %s forecast",
                    "simulated" if meta.get("simulated") else "real", "simulated" if args.offline else "real")
        models, meta = None, None
    sites = pd.DataFrame(meta["sites"]) if meta else None
    recent = load_recent(cfg, keys, today, sites, offline=args.offline)
    if sites is None and args.offline:
        sites = recent["sites"]
    horizons = cfg["horizons"]

    cams = recent["cams"].set_index("date")["cams_pm25"]
    days, site_rows, drivers = [], [], {}
    if models:
        mode = "ml"
        feats, site_codes = meta["features"], meta["site_codes"]
        ex = make_examples(recent["obs"], recent["cams"], recent["wx"],
                           recent["fires"] if meta["with_fires"] else None, horizons, site_codes,
                           sites=list(site_codes), issue_dates=[today])
        ex = ex[ex["cams_pm25_t"].notna()]
        q_lo, q_hi = meta["quantiles"]
        per_site = {}
        for h in horizons:
            rows = ex[ex["h"] == h]
            if rows.empty:
                continue
            X = rows[feats]
            widen = float(meta.get("interval_widen_log", {}).get(str(h), 0.0))
            point = predict_pm25(models[model_name(h, None)], X)
            lo = np.clip(np.expm1(models[model_name(h, q_lo)].predict(to_numeric(X)) - widen), 0, None)
            hi = np.clip(np.expm1(models[model_name(h, q_hi)].predict(to_numeric(X)) + widen), 0, None)
            lo, hi = np.minimum(lo, point), np.maximum(hi, point)
            active = (rows["obs_n7"].fillna(0) > 0).to_numpy()
            use = active if active.any() else np.ones(len(rows), bool)  # city = stations reporting this week
            days.append(_day_entry(h, today, float(np.median(point[use])), float(np.median(lo[use])),
                                   float(np.median(hi[use])), float(rows["cams_pm25_t"].iloc[0])))
            drivers[str(h)] = explain(models[model_name(h, None)], rows[use], feats)
            for site, p, a in zip(rows["site"], point, active):
                per_site.setdefault(site, []).append({"h": h, "active": bool(a), **{
                    k: v for k, v in aqi.describe(float(p)).items() if k in ("pm25", "aqi", "category", "color")}})
        last_obs = recent["obs"].sort_values("date").groupby("site").tail(1).set_index("site") \
            if len(recent["obs"]) else pd.DataFrame()
        for s in meta["sites"]:
            if s["site"] not in per_site:
                continue
            lo_row = last_obs.loc[s["site"]] if s["site"] in last_obs.index else None
            site_rows.append({
                "site": s["site"], "name": s["name"], "lat": s.get("lat"), "lon": s.get("lon"),
                "provider": s.get("provider"), "days": per_site[s["site"]],
                "last_reading": None if lo_row is None else {
                    "date": lo_row["date"].strftime("%Y-%m-%d"), "pm25": round(float(lo_row["pm25"]), 1)},
            })
    else:
        mode = "cams_raw"
        log.warning("no trained models - publishing the raw CAMS forecast (run the training workflow)")
        for h in horizons:
            t = pd.Timestamp(today + timedelta(days=h))
            if t in cams.index and np.isfinite(cams[t]):
                days.append(_day_entry(h, today, float(cams[t]), None, None, float(cams[t])))

    city_obs = _city_obs(recent["obs"])
    recent_series = []
    for d in pd.date_range(today - timedelta(days=21), today - timedelta(days=1)):
        recent_series.append({"date": d.strftime("%Y-%m-%d"),
                              "obs": None if d not in city_obs.index else round(float(city_obs[d]), 1),
                              "cams": None if d not in cams.index or not np.isfinite(cams[d]) else round(float(cams[d]), 1)})

    wx = recent["wx"].set_index("date")
    weather = []
    for h in horizons:
        t = pd.Timestamp(today + timedelta(days=h))
        if t in wx.index:
            r = wx.loc[t]
            weather.append({"h": h, "wind_ms": _r(r["ws"], 1), "mixing_height_m": _r(r["blh_mean"], 0),
                            "rain_mm": _r(r["precip"], 1), "humidity_pct": _r(r["rh"], 0), "temp_c": _r(r["t2m"], 1)})
    fires_yday = None
    if recent["fires"] is not None and len(recent["fires"]):
        f = recent["fires"].set_index("date")
        y = pd.Timestamp(today - timedelta(days=1))
        if y in f.index:
            fires_yday = {"total": int(f.loc[y, "fires_total"]), "east": int(f.loc[y, "fires_east"]),
                          "west": int(f.loc[y, "fires_west"])}

    simulated = bool(recent.get("simulated"))
    forecast = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "issued_for": today.isoformat(),
        "mode": mode,
        "simulated": simulated,
        "city": {k: cfg["city"][k] for k in ("name", "name_ur", "lat", "lon", "timezone")},
        "model_trained_at": meta.get("trained_at") if meta else None,
        "days": days,
        "drivers": drivers,
        "weather": weather,
        "fires_yesterday": fires_yday,
        "sites": site_rows,
        "recent": recent_series,
        "sources": [
            "Ground sensors: OpenAQ (openaq.org) - data owners as listed by OpenAQ",
            "Air-quality model: Copernicus Atmosphere Monitoring Service via Open-Meteo.com (CC BY 4.0)",
            "Weather: Open-Meteo.com (CC BY 4.0)",
            "Fires: NASA FIRMS (VIIRS)",
        ],
    }

    hist_path = DOCS_DATA_DIR / "history.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    history, live = update_history(history, forecast, city_obs, simulated)
    forecast["live_scorecard"] = live

    # alert (once per day; never for simulated data)
    alert = build_alert(forecast, cfg)
    prev_path = DOCS_DATA_DIR / "forecast.json"
    prev = json.loads(prev_path.read_text(encoding="utf-8")) if prev_path.exists() else {}
    already = prev.get("issued_for") == forecast["issued_for"] and (prev.get("alert") or {}).get("sent")
    alert["sent"] = bool(already)
    if alert["should_send"] and not already and not simulated and not args.no_alerts:
        if keys.telegram_token and keys.telegram_chat:
            alert["sent"] = send_telegram(keys.telegram_token, keys.telegram_chat, alert["text"])
        else:
            log.info("alert level %s reached (Telegram not configured)", alert["level"])
    forecast["alert"] = {k: alert.get(k) for k in ("level", "should_send", "sent", "message_en", "message_ur")}

    prev_path.write_text(json.dumps(forecast, indent=2, ensure_ascii=False), encoding="utf-8")
    hist_path.write_text(json.dumps(history, indent=1, ensure_ascii=False), encoding="utf-8")
    for d in days:
        log.info("%s %s: PM2.5 %.0f (%s-%s) -> AQI %s %s", d["label_en"], d["date"], d["pm25"],
                 d["pm25_low"], d["pm25_high"], d["aqi"], d["category_en"])
    return forecast


def _r(v, nd):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


if __name__ == "__main__":
    main()
