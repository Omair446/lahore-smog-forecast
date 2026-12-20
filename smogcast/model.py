"""LightGBM models: one per forecast day, each with a central forecast and an 80% range (10th-90th percentile).

Why LightGBM? With a few thousand rows of mixed tabular data (weather, fire counts, lags) gradient-boosted
trees are fast, accurate, handle missing values natively (sensors go offline often) and can explain each
prediction with SHAP values (`pred_contrib=True`), which the dashboard uses for its "why" panel.
PM2.5 is right-skewed, so models learn log(1 + PM2.5) and predictions are transformed back.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import OBS_FEATURES


def base_params(seed: int) -> dict:
    return {
        "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 20,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
        "lambda_l2": 1.0, "verbose": -1, "seed": seed, "num_threads": 2,
    }


def objective_params(quantile: float | None) -> dict:
    if quantile is None:
        return {"objective": "regression", "metric": "l2"}
    return {"objective": "quantile", "alpha": quantile, "metric": "quantile"}


def model_name(h: int, quantile: float | None) -> str:
    return f"h{h}_{'point' if quantile is None else f'q{int(round(quantile * 100)):02d}'}"


def augment(X: pd.DataFrame, rng: np.random.Generator, p_lag1: float, p_site: float) -> pd.DataFrame:
    """Hide recent readings at random so the model still works when sensors report late or go offline."""
    X = X.copy()
    hide_lag1 = rng.random(len(X)) < p_lag1
    X.loc[hide_lag1, "obs_lag1"] = np.nan
    hide_all = rng.random(len(X)) < p_site
    X.loc[hide_all, OBS_FEATURES] = np.nan
    X.loc[hide_all, "obs_n7"] = 0
    return X


def fit(X: pd.DataFrame, y_log: pd.Series, params: dict, num_rounds: int,
        X_val: pd.DataFrame | None = None, y_val_log: pd.Series | None = None) -> lgb.Booster:
    X = to_numeric(X)
    train = lgb.Dataset(X, y_log, categorical_feature=["site_code"], free_raw_data=False)
    if X_val is None:
        return lgb.train(params, train, num_boost_round=num_rounds)
    val = lgb.Dataset(to_numeric(X_val), y_val_log, reference=train, categorical_feature=["site_code"])
    return lgb.train(params, train, num_boost_round=num_rounds, valid_sets=[val],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def to_numeric(X: pd.DataFrame) -> pd.DataFrame:
    """LightGBM needs plain numbers; anything that is not becomes NaN (treated as missing)."""
    return X.apply(pd.to_numeric, errors="coerce").astype("float64")


def predict_pm25(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return np.clip(np.expm1(booster.predict(to_numeric(X))), 0, None)


def save(models: dict[str, lgb.Booster], meta: dict, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("h*_*.txt"):
        old.unlink()
    for name, booster in models.items():
        booster.save_model(str(folder / f"{name}.txt"))
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


def load(folder: Path) -> tuple[dict[str, lgb.Booster], dict] | tuple[None, None]:
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        return None, None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    models = {p.stem: lgb.Booster(model_file=str(p)) for p in folder.glob("h*_*.txt")}
    return models, meta
