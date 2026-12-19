"""Typed configuration: configs/base.yaml checked by pydantic.

Why pydantic and not a plain dict?
  * A typo like `embargo_monts` is an ERROR at start-up (extra="forbid"), not a silent default.
  * Types are checked: `embargo_months: "one"` fails instead of crashing deep inside a fold.
  * Rules that link two settings (PSI moderate < major, enough history before the replay)
    are checked once, here, instead of being assumed everywhere.

config_hash() fingerprints the validated settings. Every MLflow run logs it, so any result
can be traced back to the exact settings that produced it.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Project root = the folder that contains src/. Paths resolve from here, not from the
# current working directory, so commands work wherever they are launched.
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "base.yaml"

CheckName = Literal["required_columns", "no_duplicates", "prices_positive", "no_long_gaps",
                    "no_stale_prices", "macro_in_range", "enough_stocks"]
ModelName = Literal["ridge", "lightgbm", "xgboost", "random_forest"]


class Strict(BaseModel):
    """Base class: unknown keys are rejected; objects are read-only after validation."""
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
class DataConfig(Strict):
    start: str
    end: str | None = None
    refresh: bool = False
    raw_dir: str
    snapshot_dir: str
    features_dir: str
    benchmark: str
    macro_lag_days: int = Field(ge=0)
    fred_series: dict[str, str]
    tickers: list[str] = Field(min_length=1)

    @field_validator("start", "end")
    @classmethod
    def _is_date(cls, v: str | None) -> str | None:
        if v is not None:
            pd.Timestamp(v)  # raises if it is not a date
        return v

    @field_validator("tickers")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        dupes = sorted({t for t in v if v.count(t) > 1})
        if dupes:
            raise ValueError(f"duplicate tickers: {dupes}")
        return v


class DataChecksConfig(Strict):
    max_gap_days: int = Field(ge=1)
    stale_run_days: int = Field(ge=2)
    min_stocks_per_date: int = Field(ge=1)
    macro_ranges: dict[str, tuple[float, float]]
    severity: dict[CheckName, Literal["critical", "warning"]]

    @field_validator("macro_ranges")
    @classmethod
    def _low_below_high(cls, v: dict[str, tuple[float, float]]) -> dict:
        for name, (lo, hi) in v.items():
            if lo >= hi:
                raise ValueError(f"macro range for {name}: low {lo} must be < high {hi}")
        return v


class FeaturesConfig(Strict):
    days_per_month: int = Field(ge=15, le=25)
    min_history_months: int = Field(ge=1)
    technical: list[str] = Field(min_length=1)
    macro: list[str]

    @model_validator(mode="after")
    def _no_overlap(self) -> FeaturesConfig:
        all_f = self.technical + self.macro
        if len(all_f) != len(set(all_f)):
            raise ValueError("a feature is listed twice")
        return self

    @property
    def all(self) -> list[str]:
        return self.technical + self.macro


class SplitsConfig(Strict):
    horizon_months: int = Field(ge=1)
    embargo_months: int = Field(ge=0)
    validation_months: int = Field(ge=1)
    min_train_months: int = Field(ge=12)
    window: Literal["expanding"] = "expanding"


class RidgeParams(Strict):
    alpha: float = Field(gt=0)


class LightGBMParams(Strict):
    num_boost_round: int = Field(ge=1)
    learning_rate: float = Field(gt=0, le=1)
    num_leaves: int = Field(ge=2)
    min_data_in_leaf: int = Field(ge=1)
    feature_fraction: float = Field(gt=0, le=1)
    bagging_fraction: float = Field(gt=0, le=1)
    bagging_freq: int = Field(ge=0)
    lambda_l2: float = Field(ge=0)
    num_threads: int = Field(ge=1)


class XGBoostParams(Strict):
    n_estimators: int = Field(ge=1)
    max_depth: int = Field(ge=1)
    learning_rate: float = Field(gt=0, le=1)
    subsample: float = Field(gt=0, le=1)
    colsample_bytree: float = Field(gt=0, le=1)
    n_jobs: int = Field(ge=1)


class RandomForestParams(Strict):
    n_estimators: int = Field(ge=1)
    max_depth: int = Field(ge=1)
    min_samples_leaf: int = Field(ge=1)
    n_jobs: int = Field(ge=1)


class ModelsConfig(Strict):
    candidates: list[ModelName] = Field(min_length=1)
    baseline: Literal["momentum"] = "momentum"
    baseline_feature: str
    ridge: RidgeParams
    lightgbm: LightGBMParams
    xgboost: XGBoostParams
    random_forest: RandomForestParams


class MonitoringConfig(Strict):
    psi_bins: int = Field(ge=2)
    psi_moderate: float = Field(gt=0)
    psi_major: float = Field(gt=0)
    ks_alpha: float = Field(gt=0, lt=1)
    ic_windows: list[int] = Field(min_length=1)
    macro_window_months: int = Field(ge=2)
    macro_z_major: float = Field(gt=0)
    max_missing_increase: float = Field(ge=0, le=1)
    pred_ref_months: int = Field(ge=1)
    macro_stale_bdays: int = Field(ge=0)

    @model_validator(mode="after")
    def _bands_ordered(self) -> MonitoringConfig:
        if not self.psi_moderate < self.psi_major:
            raise ValueError(f"psi_moderate ({self.psi_moderate}) must be < psi_major ({self.psi_major})")
        return self


class RetrainConfig(Strict):
    schedule_months: int = Field(ge=1)
    drift_min_features: int = Field(ge=1)
    ic_window: int = Field(ge=1)
    ic_threshold: float
    ic_breach_months: int = Field(ge=1)
    cooldown_months: int = Field(ge=0)


class PromotionConfig(Strict):
    eval_months: int = Field(ge=1)
    min_eval_months: int = Field(ge=1)
    min_ic_margin: float = Field(ge=0)


class ReplayConfig(Strict):
    first_month: str
    last_month: str | None = None

    @field_validator("first_month", "last_month")
    @classmethod
    def _is_month(cls, v: str | None) -> str | None:
        if v is not None:
            pd.Period(v, freq="M")
        return v


class CostsConfig(Strict):
    bps_per_side: float = Field(ge=0)
    n_buckets: int = Field(ge=2)


class MlflowConfig(Strict):
    tracking_uri: str
    experiment: str
    registered_model: str
    champion_alias: str
    challenger_alias: str


class ServingConfig(Strict):
    host: str
    port: int = Field(ge=1, le=65535)
    top_features: int = Field(ge=1)
    forecasts_dir: str
    bundle_dir: str


# ---------------------------------------------------------------------------
# Whole config + cross-section rules
# ---------------------------------------------------------------------------
class Config(Strict):
    seed: int
    data: DataConfig
    data_checks: DataChecksConfig
    features: FeaturesConfig
    splits: SplitsConfig
    models: ModelsConfig
    monitoring: MonitoringConfig
    retrain: RetrainConfig
    promotion: PromotionConfig
    replay: ReplayConfig
    costs: CostsConfig
    mlflow: MlflowConfig
    serving: ServingConfig

    @model_validator(mode="after")
    def _cross_checks(self) -> Config:
        macro_names = set(self.data.fred_series.values())
        if set(self.data_checks.macro_ranges) != macro_names:
            raise ValueError(f"data_checks.macro_ranges keys {sorted(self.data_checks.macro_ranges)} "
                             f"must equal the FRED column names {sorted(macro_names)}")
        if self.models.baseline_feature not in self.features.technical:
            raise ValueError(f"baseline_feature {self.models.baseline_feature} is not a technical feature")
        if self.retrain.ic_window not in self.monitoring.ic_windows:
            raise ValueError(f"retrain.ic_window {self.retrain.ic_window} must be one of "
                             f"monitoring.ic_windows {self.monitoring.ic_windows}")
        if self.promotion.eval_months > self.splits.validation_months:
            raise ValueError("promotion.eval_months cannot exceed splits.validation_months")
        # Before the first replay month we need: 12 months of feature warm-up (12-1 momentum),
        # the minimum training window, the validation window, and two embargo+horizon gaps.
        s = self.splits
        gap = s.embargo_months + s.horizon_months
        need = 12 + s.min_train_months + s.validation_months + 2 * gap
        have = (pd.Period(self.replay.first_month, freq="M") - pd.Period(self.data.start, freq="M")).n
        if have < need:
            raise ValueError(f"replay.first_month {self.replay.first_month} is only {have} months after "
                             f"data.start; need at least {need} (warm-up + train + validation + gaps)")
        if self.replay.last_month and pd.Period(self.replay.last_month, freq="M") < pd.Period(
                self.replay.first_month, freq="M"):
            raise ValueError("replay.last_month is before replay.first_month")
        return self


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """Read a YAML file, apply optional nested overrides (used by tests), validate."""
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if overrides:
        raw = _deep_merge(raw, overrides)
    return Config.model_validate(raw)


def _deep_merge(base: dict, upd: dict) -> dict:
    out = dict(base)
    for k, v in upd.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def config_hash(cfg: Config) -> str:
    """SHA-256 of the validated config written as canonical JSON (sorted keys).

    Canonical = same settings always give the same text, whatever the YAML key order,
    comments or spacing. So the hash changes only when a real setting changes.
    """
    text = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve(path: str | Path) -> Path:
    """Turn a config-relative path like 'data/raw' into an absolute Path."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def set_seeds(seed: int) -> None:
    """Fix every random number generator we use, so reruns give identical results."""
    random.seed(seed)
    np.random.seed(seed)


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("yfinance", "urllib3", "peewee", "alembic", "mlflow"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
