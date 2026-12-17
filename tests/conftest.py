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
