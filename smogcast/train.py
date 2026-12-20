"""Train the forecast models and measure how good they are.

    python -m smogcast.train            # real data (needs OPENAQ_API_KEY; FIRMS_MAP_KEY optional)
    python -m smogcast.train --offline  # simulated data, no internet needed (for testing)

Steps
1. Download ~4 years of station readings, CAMS forecasts, weather and fires.
2. Build examples (station x day x horizon) - see features.py.
3. Hold out the most recent 12 months as a test set (never used for training).
4. Train on the rest; compare on the test set against three simple baselines:
     persistence   - "tomorrow will be like yesterday"
     cams_raw      - the CAMS physics model as it is
     cams_bias     - CAMS plus its average error at the station over the last 7 days
   A model is only worth using if it beats all three.
5. Retrain on all data and save the final models + a metrics report for the dashboard.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import aqi
from .config import DOCS_DATA_DIR, MODELS_DIR, REPORTS_DIR, ensure_dirs, load_config, load_keys, local_today
from .data import load_history
from .features import LABELS, feature_columns, make_examples
from .model import augment, base_params, fit, model_name, objective_params, predict_pm25, save, to_numeric

log = logging.getLogger("smogcast.train")

UNHEALTHY = 55.5        # start of "Unhealthy"
VERY_UNHEALTHY = 125.5  # start of "Very Unhealthy"


# ------------------------------------------------------------------ metrics

def _detect(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    tp = int(((y >= thr) & (p >= thr)).sum())
    fp = int(((y < thr) & (p >= thr)).sum())
    fn = int(((y >= thr) & (p < thr)).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    r = lambda v: None if v is None else round(v, 3)  # noqa: E731
    return {"precision": r(prec), "recall": r(rec), "f1": r(f1), "events": int((y >= thr).sum())}


def score(y: np.ndarray, p: np.ndarray, months: np.ndarray) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    winter = np.isin(months, [11, 12, 1])
    cat = lambda arr: np.array([aqi.category_key(v) for v in arr])  # noqa: E731
    return {
        "n": int(len(y)),
        "mae": round(float(np.mean(np.abs(err))), 2),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "bias": round(float(np.mean(err)), 2),
        "winter_mae": round(float(np.mean(np.abs(err[winter]))), 2) if winter.any() else None,
        "category_accuracy": round(float(np.mean(cat(y) == cat(p))), 3),
        "detect_unhealthy": _detect(y, p, UNHEALTHY),
        "detect_very_unhealthy": _detect(y, p, VERY_UNHEALTHY),
    }


def baselines(df: pd.DataFrame) -> dict[str, np.ndarray]:
    cams = df["cams_pm25_t"].to_numpy()
    persist = df["obs_lag1"].fillna(df["obs_mean7"]).fillna(df["cams_pm25_t"]).to_numpy()
    corrected = np.clip((df["cams_pm25_t"] + df["cams_bias7"].fillna(0)).to_numpy(), 1, None)
    return {"persistence": persist, "cams_raw": cams, "cams_bias": corrected}


# ------------------------------------------------------------------ training

def _split_by_date(df: pd.DataFrame, cutoff: pd.Timestamp):
    return df[df["target_date"] < cutoff], df[df["target_date"] >= cutoff]


def train_horizon(df: pd.DataFrame, feats: list[str], cfg: dict, h: int, test_start: pd.Timestamp,
                  rng: np.random.Generator):
    mcfg = cfg["model"]
    params = base_params(mcfg["seed"])
    quantiles = [None] + list(mcfg["quantiles"])

    train, test = _split_by_date(df, test_start)
    # validation = last 15% of the training period, for early stopping only
    val_start = train["target_date"].quantile(0.85)
    fit_part, val_part = train[train["target_date"] < val_start], train[train["target_date"] >= val_start]

    X_fit = augment(fit_part[feats], rng, mcfg["feature_dropout"], mcfg["site_dropout"])
    eval_models, best_iters = {}, {}
    for q in quantiles:
        b = fit(X_fit, np.log1p(fit_part["y"]), {**params, **objective_params(q)}, 3000,
                val_part[feats], np.log1p(val_part["y"]))
        eval_models[q] = b
        best_iters[model_name(h, q)] = max(50, b.best_iteration or 300)

    # ---- conformal calibration: widen the 10-90% range until it really holds 80% of validation days
    target_cov = mcfg["quantiles"][1] - mcfg["quantiles"][0]
    v_lo = eval_models[quantiles[1]].predict(to_numeric(val_part[feats]))
    v_hi = eval_models[quantiles[2]].predict(to_numeric(val_part[feats]))
    v_y = np.log1p(val_part["y"].to_numpy())
    conformity = np.maximum(v_lo - v_y, v_y - v_hi)
    n = len(conformity)
    level = min(1.0, np.ceil((n + 1) * target_cov) / n)
    widen = float(np.quantile(conformity, level))

    # ---- score on the untouched test year
    report = {}
    if len(test):
        months = test["target_date"].dt.month.to_numpy()
        y = test["y"].to_numpy()
        pred = predict_pm25(eval_models[None], test[feats])
        lo = widen_range(eval_models[quantiles[1]].predict(to_numeric(test[feats])), -widen)
        hi = widen_range(eval_models[quantiles[2]].predict(to_numeric(test[feats])), widen)
        report["interval_coverage_uncalibrated"] = round(float(np.mean(
            (y >= predict_pm25(eval_models[quantiles[1]], test[feats]))
            & (y <= predict_pm25(eval_models[quantiles[2]], test[feats])))), 3)
        report["interval_widen_log"] = round(widen, 4)
        report["model"] = score(y, pred, months)
        for name, p in baselines(test).items():
            report[name] = score(y, p, months)
        report["interval_coverage"] = round(float(np.mean((y >= lo) & (y <= hi))), 3)
        for name in ("persistence", "cams_raw", "cams_bias"):
            report[f"skill_vs_{name}"] = round(1 - report["model"]["mae"] / report[name]["mae"], 3)
        bt = test.assign(pred=pred, lo=lo, hi=hi)
    else:
        bt = None

    # ---- final models: retrain on ALL data with the tuned number of rounds
    X_all = augment(df[feats], rng, mcfg["feature_dropout"], mcfg["site_dropout"])
    final = {}
    for q in quantiles:
        name = model_name(h, q)
        final[name] = fit(X_all, np.log1p(df["y"]), {**params, **objective_params(q)},
                          int(best_iters[name] * 1.1))
    best_iters[f"h{h}_widen"] = widen
    return final, report, bt, best_iters


def widen_range(log_pred: np.ndarray, amount: float) -> np.ndarray:
    """Shift a quantile prediction (in log space) outwards by the conformal amount, back to µg/m³."""
    return np.clip(np.expm1(log_pred + amount), 0, None)


def city_backtest(bt: pd.DataFrame) -> list[dict]:
    """City-wide daily median across stations: what the dashboard's accuracy chart shows."""
    g = bt.groupby("target_date")
    daily = pd.DataFrame({"actual": g["y"].median(), "model": g["pred"].median(), "low": g["lo"].median(),
                          "high": g["hi"].median(), "cams": g["cams_pm25_t"].median()}).reset_index()
    return [{"date": r.target_date.strftime("%Y-%m-%d"), **{k: round(float(getattr(r, k)), 1)
            for k in ("actual", "model", "low", "high", "cams")}} for r in daily.itertuples()]


def write_model_card(metrics: dict, path) -> None:
    lines = [
        "# Model card - SmogCast Lahore", "",
        f"Trained: {metrics['trained_at']}  ",
        f"Data: {metrics['data']['start']} to {metrics['data']['end']}, {metrics['data']['n_sites']} stations, "
        f"{metrics['data']['n_rows']} examples  ",
        f"Test period (never used for training): {metrics['test_period']['start']} to {metrics['test_period']['end']}",
    ]
    if metrics["simulated"]:
        lines += ["", "> **SIMULATED DATA** - these numbers only prove the code runs. Train on real data for real results."]
    lines += ["", "## Accuracy on the test year (PM2.5, µg/m³ - lower MAE is better)", "",
              "| Day | Model MAE | Persistence | CAMS raw | CAMS + bias fix | Winter MAE | Category acc. | 80% range hit rate |",
              "|---|---|---|---|---|---|---|---|"]
    names = {"0": "Today", "1": "Tomorrow", "2": "Day after"}
    for h, r in metrics["horizons"].items():
        if "model" not in r:
            continue
        lines.append(f"| {names.get(h, h)} | **{r['model']['mae']}** | {r['persistence']['mae']} | {r['cams_raw']['mae']} | "
                     f"{r['cams_bias']['mae']} | {r['model']['winter_mae']} | {r['model']['category_accuracy']:.0%} | "
                     f"{r['interval_coverage']:.0%} |")
    lines += ["", "## Most important inputs (tomorrow's model)", ""]
    lines += [f"{i + 1}. {f['label']} - {f['gain_pct']}%" for i, f in enumerate(metrics["importance"][:10])]
    lines += ["", "## Known limits", "",
              "- Ground sensors in OpenAQ are a mix of reference monitors and low-cost sensors; low-cost sensors can read high in humid air.",
              "- Historical CAMS values are short-range forecasts, so the CAMS input is slightly better in training than 2-3 days ahead live.",
              "- Fire smoke on the target day itself is unknown at forecast time; the model uses fires up to yesterday.",
              "- Not a medical or official warning. Follow Punjab EPD / government advisories."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="use simulated data (no internet)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg, keys = load_config(), load_keys()
    ensure_dirs()
    today = local_today(cfg)
    data = load_history(cfg, keys, today, offline=args.offline)
    with_fires = data["fires"] is not None
    feats = feature_columns(with_fires)
    sites = data["sites"]
    site_codes = {s: i for i, s in enumerate(sites["site"])}

    ex = make_examples(data["obs"], data["cams"], data["wx"], data["fires"], cfg["horizons"],
                       site_codes, sites=list(site_codes))
    ex = ex.dropna(subset=["y", "cams_pm25_t"])
    max_date = ex["target_date"].max()
    test_start = max_date - pd.Timedelta(days=cfg["model"]["test_days"] - 1)
    log.info("%d examples, %d stations, fires=%s, test from %s", len(ex), len(site_codes), with_fires,
             test_start.date())

    rng = np.random.default_rng(cfg["model"]["seed"])
    all_models, reports, best_iters, backtest = {}, {}, {}, []
    for h in cfg["horizons"]:
        df = ex[ex["h"] == h]
        models, report, bt, iters = train_horizon(df, feats, cfg, h, test_start, rng)
        all_models.update(models)
        best_iters.update(iters)
        reports[str(h)] = report
        if bt is not None and h == 1:
            backtest = city_backtest(bt)
        if report:
            log.info("h=%d  MAE model %.1f | persistence %.1f | CAMS %.1f | CAMS+bias %.1f", h,
                     report["model"]["mae"], report["persistence"]["mae"], report["cams_raw"]["mae"],
                     report["cams_bias"]["mae"])

    imp_model = all_models[model_name(1 if 1 in cfg["horizons"] else cfg["horizons"][0], None)]
    gain = pd.Series(imp_model.feature_importance("gain"), index=imp_model.feature_name())
    gain = gain.groupby(lambda f: "season" if f in ("doy_sin", "doy_cos") else f).sum()
    gain = (100 * gain / gain.sum()).sort_values(ascending=False)
    importance = [{"feature": f, "label": "Season" if f == "season" else LABELS.get(f, f),
                   "gain_pct": round(float(v), 1)} for f, v in gain.items() if v > 0]

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metrics = {
        "trained_at": trained_at,
        "simulated": bool(data.get("simulated")),
        "data": {"start": ex["target_date"].min().strftime("%Y-%m-%d"), "end": max_date.strftime("%Y-%m-%d"),
                 "n_sites": len(site_codes), "n_rows": int(len(ex)), "with_fires": with_fires},
        "test_period": {"start": test_start.strftime("%Y-%m-%d"), "end": max_date.strftime("%Y-%m-%d")},
        "horizons": reports,
        "importance": importance,
    }
    meta = {
        "trained_at": trained_at, "simulated": metrics["simulated"], "features": feats,
        "with_fires": with_fires, "horizons": cfg["horizons"], "quantiles": cfg["model"]["quantiles"],
        "site_codes": site_codes, "sites": sites.to_dict(orient="records"),
        "best_iterations": {k: v for k, v in best_iters.items() if not k.endswith("_widen")},
        "interval_widen_log": {k.split("_")[0][1:]: v for k, v in best_iters.items() if k.endswith("_widen")},
    }
    save(all_models, meta, MODELS_DIR)
    (DOCS_DATA_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (DOCS_DATA_DIR / "backtest.json").write_text(
        json.dumps({"horizon": 1, "simulated": metrics["simulated"], "series": backtest}), encoding="utf-8")
    write_model_card(metrics, REPORTS_DIR / "model_card.md")
    log.info("saved %d models to %s", len(all_models), MODELS_DIR)
    return metrics


if __name__ == "__main__":
    main()
