"""Stage 4: monitoring on a synthetic market with a planted macro regime shift (2018-10-01)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import MACRO, TECHNICAL
from src.monitor import (
    build_reference,
    data_quality,
    from_round,
    load_walkforward,
    log_to_mlflow,
    monitor_month,
    monitor_range,
    retrain_signals,
    write_outputs,
)
from src.synthetic import generate_market
from src.train import load_store, train_round
from tests.conftest import synth_store

DECISION = pd.Timestamp("2018-01-31")
SHIFT = pd.Timestamp("2018-10-01")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    market = generate_market(regime_shift_at=str(SHIFT.date()))
    cfg = synth_store(tmp_path_factory.mktemp("monitor"), market)
    feats, labels = load_store(cfg)
    res = train_round(cfg, DECISION, feats, labels, log=False)
    dep = from_round(res)
    mon = monitor_range(cfg, dep, feats, labels)
    return cfg, feats, labels, res, dep, mon


def _same_row(a: dict, b: dict) -> None:
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], float) and np.isnan(a[k]):
            assert isinstance(b[k], float) and np.isnan(b[k]), k
        else:
            assert a[k] == b[k], k


def test_drift_trigger_after_regime_shift(env) -> None:
    cfg, _, _, _, _, mon = env
    h = mon.history
    before, after = h[h["date"] < SHIFT], h[h["date"] >= SHIFT + pd.DateOffset(months=6)]
    assert len(before) >= 6 and len(after) >= 3
    assert not before["drift_trigger"].any()                  # no false alarm in the calm period
    assert after["drift_trigger"].all()                       # fires once the window holds the new regime
    assert (after["n_macro_major"] >= cfg.retrain.drift_min_features).all()
    assert (mon.alerts.query("type == 'input_drift' and level == 'warning'")["date"] >= SHIFT).all()


def test_ranked_inputs_never_drift(env) -> None:
    """The model's technical inputs are ranks: every month is the same evenly spaced grid."""
    _, feats, _, _, _, mon = env
    after = feats[feats["date"] > SHIFT]
    for _, g in after.groupby("date"):
        for c in TECHNICAL:
            v = g[c].dropna().to_numpy()
            if len(v) > 1 and len(np.unique(v)) == len(v):
                assert np.allclose(np.sort(v), np.linspace(-0.5, 0.5, len(v)))
    late = mon.detail[(mon.detail["date"] > SHIFT + pd.DateOffset(months=6)) & (mon.detail["layer"] == "macro input")]
    assert set(late.loc[late["band"] == "major", "feature"]) >= {"dgs10", "vix", "credit_spread"}
    assert set(late["feature"]) == set(MACRO)


def test_monitor_month_is_point_in_time(env) -> None:
    """Leak test: garbage in every feature after t and every label not yet known at t -> same row."""
    cfg, feats, labels, _, dep, mon = env
    ref = build_reference(dep, feats, cfg)
    t = sorted(feats.loc[feats["date"] > DECISION, "date"].unique())[8]
    row_a, det_a, _ = monitor_month(t, dep, ref, feats, labels, cfg)
    assert row_a["n_ic_months"] == row_a["months_live"] == 9 and not np.isnan(row_a["ic_6"])

    rng = np.random.default_rng(0)
    f2, l2 = feats.copy(), labels.copy()
    fut = f2["date"] > t
    num = [c for c in f2.columns if pd.api.types.is_float_dtype(f2[c])]
    f2.loc[fut, num] = rng.normal(0, 100, (fut.sum(), len(num)))
    unknown = l2["label_known_at"] > t
    l2.loc[unknown, "label"] = rng.normal(0, 100, unknown.sum())
    row_b, det_b, _ = monitor_month(t, dep, ref, f2, l2, cfg)
    _same_row(row_a, row_b)
    pd.testing.assert_frame_equal(pd.DataFrame(det_a), pd.DataFrame(det_b))

    # the cached path used by monitor_range gives the same row
    cached = mon.history.set_index("date").loc[t]
    for k in ("n_ic_months", "ic_6", "ic_12", "pred_psi", "n_macro_major", "max_raw_psi"):
        a, b = row_a[k], cached[k]
        assert (np.isnan(a) and np.isnan(b)) if isinstance(a, float) and np.isnan(a) else a == pytest.approx(b), k

    # control: the label of month t-1 IS known at t, so changing it must change the IC
    l3 = labels.copy()
    last_known = l3.loc[l3["label_known_at"] <= t, "date"].max()
    m = l3["date"] == last_known
    l3.loc[m, "label"] = -l3.loc[m, "label"]
    row_c, _, _ = monitor_month(t, dep, ref, feats, l3, cfg)
    assert row_c["ic_last"] != row_a["ic_last"]


def test_ic_warmup_and_trigger(env, cfg) -> None:
    _, _, _, _, _, mon = env
    h = mon.history
    assert (h["n_ic_months"] == h["months_live"]).all()          # at t: labels of live months <= t-1 only
    assert h.loc[h["n_ic_months"] < 6, "ic_6"].isna().all()       # warming up
    assert h.loc[h["n_ic_months"] >= 6, "ic_6"].notna().all()
    assert h.loc[h["n_ic_months"] < 12, "ic_12"].isna().all()

    fake = pd.DataFrame({"date": pd.date_range("2020-01-31", periods=9, freq="ME"),
                         "ic_6": [np.nan, -0.1, -0.1, 0.05, -0.1, -0.1, -0.1, -0.2, 0.1],
                         "n_macro_major": [0, 1, 2, 0, 0, 0, 0, 0, 3]})
    s = retrain_signals(fake, cfg)
    assert s["ic_streak"].tolist() == [0, 1, 2, 0, 1, 2, 3, 4, 0]
    assert s["ic_trigger"].tolist() == [False] * 6 + [True, True, False]
    assert s["drift_trigger"].tolist() == [False, False, True] + [False] * 5 + [True]
    assert s["retrain_signal"].tolist() == [False, False, True, False, False, False, True, True, True]


def test_data_quality_rules(env) -> None:
    cfg, feats, _, _, dep, _ = env
    ref = build_reference(dep, feats, cfg)
    t = sorted(feats.loc[feats["date"] > DECISION, "date"].unique())[3]
    cur = feats[feats["date"] == t]
    status = lambda chk: {c.rule: c.status for c in chk}  # noqa: E731

    ok = status(data_quality(t, cur, ref, dep, cfg))
    assert all(ok[r] == "PASS" for r in ("features_present", "feature_version_match", "enough_stocks",
                                         "missing_share", "macro_fresh"))
    assert ok["snapshot_status"] == "WARN"           # the synthetic store only has the latest snapshot

    wrong = cur.assign(feature_version="other")
    assert status(data_quality(t, wrong, ref, dep, cfg))["feature_version_match"] == "FAIL"
    assert status(data_quality(t, cur.head(5), ref, dep, cfg))["enough_stocks"] == "FAIL"
    assert status(data_quality(t, cur.iloc[:0], ref, dep, cfg))["features_present"] == "FAIL"
    assert status(data_quality(t, cur.assign(mom_1m=np.nan), ref, dep, cfg))["missing_share"] == "WARN"
    stale = cur.assign(macro_asof=t - pd.Timedelta(days=30))
    assert status(data_quality(t, stale, ref, dep, cfg))["macro_fresh"] == "WARN"


def test_outputs_mlflow_and_load_walkforward(env, tmp_path) -> None:
    from mlflow import MlflowClient

    from src.feature_store import MODEL_FEATURES
    cfg, feats, labels, _, _, _ = env
    res = train_round(cfg, DECISION, feats, labels, kind="walkforward", log=True)   # logs the round to MLflow
    dep = load_walkforward(cfg, DECISION)                                           # ...and reads it back
    X = feats[MODEL_FEATURES].head(40)
    assert dep.model_type == res.selected
    assert np.array_equal(dep.model.predict(X), res.models[res.selected].predict(X))
    assert dep.train_end == res.split.final_fit.max() and dep.feature_version == res.lineage["feature_version"]

    mon = monitor_range(cfg, dep, feats, labels)
    out = write_outputs(mon, tmp_path / "mon", cfg)
    for f in ("history.csv", "drift_detail.csv", "data_quality.csv", "alerts.csv", "meta.json", "monitor.png"):
        assert (out / f).exists() and (out / f).stat().st_size > 0, f
    run_id = log_to_mlflow(mon, cfg)
    c = MlflowClient()
    run = c.get_run(run_id)
    assert run.data.tags["kind"] == "monitor"
    assert len(c.get_metric_history(run_id, "n_macro_major")) == len(mon.history)
    assert "monitoring/history.csv" in [a.path for a in c.list_artifacts(run_id, "monitoring")]
