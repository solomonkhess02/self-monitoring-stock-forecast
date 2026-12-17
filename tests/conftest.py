"""Shared fixtures. Tests never need the internet, real data, or an MLflow server."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import Config, _deep_merge, load_config
from src.synthetic import generate_market, write_raw

SYNTH_TICKERS = [f"T{i:02d}" for i in range(12)]


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The real configs/base.yaml, validated."""
    return load_config()


@pytest.fixture(scope="session")
def market() -> dict:
    """A small synthetic market (12 stocks + SPY, 8 years, seed 42). Do not mutate it."""
    return generate_market()


def synth_env(tmp_path: Path, market: dict, overrides: dict | None = None) -> Config:
    """Write `market` as a raw cache under tmp_path and return a config pointing at it.

    Everything (raw cache, snapshots, features) lives in tmp_path, so tests never touch
    the project's data/ folder. Download is impossible: all files exist.
    """
    raw_dir = write_raw(market, tmp_path / "raw")
    base = {
        "data": {"start": "2012-01-02", "tickers": SYNTH_TICKERS, "raw_dir": str(raw_dir),
                 "snapshot_dir": str(tmp_path / "snapshots"), "features_dir": str(tmp_path / "features")},
        "data_checks": {"min_stocks_per_date": 10},  # 12 synthetic stocks (11 before T00 lists)
    }
    return load_config(overrides=_deep_merge(base, overrides or {}))


# Small models so training tests run in seconds (same code path as production).
SMALL_MODELS = {"models": {"lightgbm": {"num_boost_round": 20, "min_data_in_leaf": 20},
                           "xgboost": {"n_estimators": 20},
                           "random_forest": {"n_estimators": 20, "min_samples_leaf": 20}}}


def synth_store(tmp_path: Path, market: dict, overrides: dict | None = None) -> Config:
    """synth_env + one snapshot (last complete month) + feature-store backfill + a temp MLflow db."""
    from src.feature_store import backfill
    from src.ingest import run_ingest

    mlflow_uri = "sqlite:///" + (tmp_path / "mlflow.db").as_posix()
    cfg = synth_env(tmp_path, market, _deep_merge(_deep_merge(SMALL_MODELS, {"mlflow": {"tracking_uri": mlflow_uri}}),
                                                  overrides or {}))
    run_ingest(cfg, verbose=False)
    backfill(cfg)
    return cfg
