"""Stage 3: selection never sees test labels; MLflow lineage; registry aliases. MLflow = temp sqlite file."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.feature_store import MODEL_FEATURES
from src.models import BASELINE
from src.train import live, load_store, train_round, walkforward
from tests.conftest import synth_store

T = pd.Timestamp("2018-06-29")
NEXT = pd.Timestamp("2019-01-31")


@pytest.fixture(scope="module")
def store(tmp_path_factory, market):
    cfg = synth_store(tmp_path_factory.mktemp("train"), market)
    feats, labels = load_store(cfg)
    return cfg, feats, labels


def test_selection_ignores_test_labels(store) -> None:
    cfg, feats, labels = store
    a = train_round(cfg, T, feats, labels, NEXT, log=False)
    scrambled = labels.copy()
    in_test = scrambled["date"].isin(a.split.test)
    scrambled.loc[in_test, "label"] = np.random.default_rng(0).normal(0, 1, in_test.sum())
    b = train_round(cfg, T, feats, scrambled, NEXT, log=False)
    val_cols = [c for c in a.table.columns if c.startswith("val_")]
    assert a.selected == b.selected and a.runner_up == b.runner_up
    pd.testing.assert_frame_equal(a.table[val_cols], b.table[val_cols])     # validation identical
    assert not a.table["test_rank_ic"].equals(b.table["test_rank_ic"])     # the test labels DID change
    assert a.selected != BASELINE                                          # baseline is reference only


def test_mlflow_lineage(store) -> None:
    import mlflow
    from mlflow import MlflowClient

    cfg, feats, labels = store
    res = train_round(cfg, T, feats, labels, NEXT, log=True)
    client = MlflowClient()
    run = client.get_run(res.run_id)
    for tag in ("config_hash", "git_commit", "train_data_hash", "snapshot_hash", "feature_version", "selected_model"):
        assert run.data.tags.get(tag), f"missing tag {tag}"
    assert run.data.tags["selected_model"] == res.selected
    assert len(run.data.tags["train_data_hash"]) == 64
    children = client.search_runs([run.info.experiment_id], f"tags.mlflow.parentRunId = '{res.run_id}'")
    assert sorted(c.data.tags["model_type"] for c in children) == sorted(res.table.index)
    assert all("val_rank_ic" in c.data.metrics for c in children)
    loaded = mlflow.sklearn.load_model(res.model_uris[res.selected])
    X = feats[MODEL_FEATURES].head(50)
    assert np.array_equal(loaded.predict(X), res.models[res.selected].predict(X))   # artifact = the model


def test_registry_aliases(tmp_path: Path, market) -> None:
    from src.registry import get_alias_version, load_by_alias

    cfg = synth_store(tmp_path, market)
    feats, labels = load_store(cfg)
    res1, set1 = live(cfg, feats, labels)
    champ1 = get_alias_version(cfg, "champion")
    chall1 = get_alias_version(cfg, "challenger")
    assert champ1 is not None and chall1 is not None and champ1.version != chall1.version
    assert champ1.tags["model_type"] == res1.selected and chall1.tags["model_type"] == res1.runner_up
    assert champ1.tags["decision_date"] == str(feats["date"].max().date())

    res2, set2 = live(cfg, feats, labels)                                   # second live round
    assert list(set2) == ["challenger"]
    assert get_alias_version(cfg, "champion").version == champ1.version    # champion NOT replaced here
    assert int(get_alias_version(cfg, "challenger").version) > int(chall1.version)
    model = load_by_alias(cfg, "champion")
    assert model.predict(feats[MODEL_FEATURES].head(10)).shape == (10,)


def test_walkforward_summary(store) -> None:
    cfg, feats, labels = store
    results, summary = walkforward(cfg, feats, labels, log=False)
    assert [str(r.split.decision_date.date()) for r in results] == ["2018-01-31", "2019-01-31"]
    assert "selected (by validation)" in summary.index and BASELINE in summary.index
    n_test = sum(int(r.table.loc[r.selected, "test_n_months"]) for r in results)
    assert summary.loc["selected (by validation)", "n"] == n_test == 19  # 2018-01..2019-07
