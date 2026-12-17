"""Stage 0: the config is validated, typos and impossible values are rejected, the hash is stable."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import Config, config_hash, load_config


def test_config_loads(cfg: Config) -> None:
    assert cfg.seed == 42
    assert len(cfg.data.tickers) == 102
    assert len(cfg.features.technical) == 11 and len(cfg.features.macro) == 6
    assert cfg.splits.embargo_months == 1
    assert cfg.models.lightgbm.num_threads == 4
    assert cfg.mlflow.tracking_uri == "sqlite:///mlflow.db"


def test_config_rejects_typo() -> None:
    with pytest.raises(ValidationError, match="embargo_monts"):
        load_config(overrides={"splits": {"embargo_monts": 1}})


@pytest.mark.parametrize("overrides, message", [
    ({"monitoring": {"psi_moderate": 0.30}}, "psi_moderate"),               # bands in wrong order
    ({"splits": {"embargo_months": -1}}, "embargo_months"),                 # negative embargo
    ({"replay": {"first_month": "2012-01"}}, "replay.first_month"),         # too little history
    ({"data_checks": {"macro_ranges": {"vix": [50, 10]}}}, "low"),          # low above high
    ({"data_checks": {"severity": {"made_up_rule": "critical"}}}, "made_up_rule"),
    ({"models": {"candidates": ["ridge", "deep_net"]}}, "deep_net"),        # unknown model
    ({"data": {"tickers": ["AAPL", "AAPL"]}}, "duplicate"),
])
def test_config_rejects_bad_values(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        load_config(overrides=overrides)


def test_config_hash_stable_and_sensitive(cfg: Config) -> None:
    h = config_hash(cfg)
    assert len(h) == 64
    assert config_hash(load_config()) == h                                  # same file -> same hash
    assert config_hash(Config.model_validate(cfg.model_dump())) == h       # round trip -> same hash
    assert config_hash(load_config(overrides={"seed": 43})) != h           # one change -> new hash
    assert config_hash(load_config(overrides={"promotion": {"min_ic_margin": 0.02}})) != h
