"""Stage 3: every candidate fits and predicts, deterministically; the baseline is pure momentum."""
from __future__ import annotations

import numpy as np
import pytest

from src.dataset import from_tables
from src.feature_store import MODEL_FEATURES, compute, months_to_build
from src.ingest import load_raw
from src.models import BASELINE, build_model
from tests.conftest import SMALL_MODELS, synth_env


@pytest.fixture(scope="module")
def data(tmp_path_factory, market):
    cfg = synth_env(tmp_path_factory.mktemp("models"), market, SMALL_MODELS)
    raw = load_raw(cfg, download=False)
    ds = from_tables(raw.prices, raw.macro, cfg)
    feats, labels = compute(ds, cfg, months_to_build(ds, cfg))
    return cfg, feats.merge(labels[["date", "ticker", "label"]], on=["date", "ticker"])


@pytest.mark.parametrize("name", ["ridge", "lightgbm", "xgboost", "random_forest", BASELINE])
def test_models_fit_predict_deterministic(data, name: str) -> None:
    cfg, df = data
    X, y = df[MODEL_FEATURES], df["label"]
    p1 = build_model(name, cfg).fit(X, y).predict(X)
    p2 = build_model(name, cfg).fit(X, y).predict(X)
    assert p1.shape == (len(df),) and np.isfinite(p1).all()
    assert np.array_equal(p1, p2)                                    # seed 42 + fixed threads: bit-identical
    if name == BASELINE:
        assert np.array_equal(p1, df["mom_12_1"].to_numpy())
    else:
        assert np.std(p1) > 0                                        # it learned something non-constant
