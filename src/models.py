"""Stage 3 - Candidate models. All sklearn-compatible, so MLflow logs and loads them the same way.

Small, fixed settings from configs/base.yaml (never tuned on test data). Seed 42 and a fixed
thread count make reruns bit-identical (parallel float sums can change with the thread count).

    ridge          linear model: impute 0 (= "average stock" for ranked features) -> scale -> Ridge
    lightgbm       gradient-boosted trees (leaf-wise), small trees, many rows per leaf
    xgboost        gradient-boosted trees (depth-wise, histogram method)
    random_forest  averaged deep-ish trees; impute 0 first
    momentum       NAIVE BASELINE, no learning: forecast = 12-1 momentum rank. Reference only:
                   a model that cannot beat this has learned nothing useful.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import Config

BASELINE = "momentum"


class MomentumBaseline(RegressorMixin, BaseEstimator):
    """forecast = the stock's 12-1 momentum rank. fit() learns nothing."""

    def __init__(self, feature: str = "mom_12_1"):
        self.feature = feature

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(X[self.feature], dtype="float64")


class ThreadSafeForest(RandomForestRegressor):
    """Random forest that predicts with ONE thread.

    sklearn sums the trees' outputs from parallel threads in whatever order they finish, so
    the last bits of a prediction can differ between two identical calls. Training stays
    parallel (each tree has its own seed, so the fitted forest is identical); prediction is
    cheap, so one thread costs nothing and makes it bit-reproducible.
    """

    def predict(self, X):
        n_jobs = self.n_jobs
        self.n_jobs = 1
        try:
            return super().predict(X)
        finally:
            self.n_jobs = n_jobs


def _impute() -> SimpleImputer:
    return SimpleImputer(strategy="constant", fill_value=0.0, keep_empty_features=True)


def model_params(name: str, cfg: Config) -> dict:
    """The settings logged to MLflow for each model."""
    if name == BASELINE:
        return {"feature": cfg.models.baseline_feature}
    return getattr(cfg.models, name).model_dump()


def build_model(name: str, cfg: Config):
    seed, m = cfg.seed, cfg.models
    if name == "ridge":
        return make_pipeline(_impute(), StandardScaler(), Ridge(alpha=m.ridge.alpha))
    if name == "lightgbm":
        p = m.lightgbm
        return LGBMRegressor(
            n_estimators=p.num_boost_round, learning_rate=p.learning_rate, num_leaves=p.num_leaves,
            min_child_samples=p.min_data_in_leaf, colsample_bytree=p.feature_fraction,
            subsample=p.bagging_fraction, subsample_freq=p.bagging_freq, reg_lambda=p.lambda_l2,
            n_jobs=p.num_threads, random_state=seed, deterministic=True, force_row_wise=True, verbose=-1)
    if name == "xgboost":
        p = m.xgboost
        return XGBRegressor(
            n_estimators=p.n_estimators, max_depth=p.max_depth, learning_rate=p.learning_rate,
            subsample=p.subsample, colsample_bytree=p.colsample_bytree, n_jobs=p.n_jobs,
            random_state=seed, tree_method="hist")
    if name == "random_forest":
        p = m.random_forest
        return make_pipeline(_impute(), ThreadSafeForest(
            n_estimators=p.n_estimators, max_depth=p.max_depth, min_samples_leaf=p.min_samples_leaf,
            n_jobs=p.n_jobs, random_state=seed))
    if name == BASELINE:
        return MomentumBaseline(cfg.models.baseline_feature)
    raise ValueError(f"unknown model {name}")
