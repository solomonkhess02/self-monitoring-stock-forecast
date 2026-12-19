"""Stage 5: replay of retraining policies on a synthetic market with a macro regime shift (2018-10-01)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.promotion import promotion_compare
from src.replay import (
    decile_weights,
    default_policies,
    log_to_mlflow,
    paired_t,
    portfolio_month,
    run_replay,
    write_outputs,
)
from src.synthetic import generate_market
from src.train import load_store
from tests.conftest import synth_store

SHIFT = pd.Timestamp("2018-10-01")
# 12 synthetic stocks: 4 buckets of 3 instead of deciles
OVERRIDES = {"costs": {"n_buckets": 4}}
OUTCOME = ["ic", "gross", "net"]          # known one month later: results, never inputs


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    cfg = synth_store(tmp_path_factory.mktemp("replay"), generate_market(regime_shift_at=str(SHIFT.date())), OVERRIDES)
    feats, labels = load_store(cfg)
    return cfg, feats, labels, run_replay(cfg, feats, labels)


def _policy(res, name: str) -> pd.DataFrame:
    return res.months[res.months["policy"] == name].reset_index(drop=True)


def test_portfolio_math() -> None:
    tickers = [f"S{i:02d}" for i in range(20)]
    fc = pd.DataFrame({"ticker": tickers, "pred": np.arange(20.0)})
    w = decile_weights(fc, 10)
    assert w[w > 0].to_dict() == {"S18": 0.5, "S19": 0.5} and w[w < 0].to_dict() == {"S00": -0.5, "S01": -0.5}
    label = pd.Series(np.arange(20.0) / 100, index=tickers)
    first = portfolio_month(w, pd.Series(dtype=float), label, 10)
    assert first["gross"] == pytest.approx(0.185 - 0.005)                 # mean(top 2) - mean(bottom 2)
    assert first["turnover"] == pytest.approx(2) and first["cost"] == pytest.approx(0.0020)   # open: 20 bps
    assert first["net"] == pytest.approx(first["gross"] - first["cost"])
    assert portfolio_month(w, w, label, 10)["cost"] == 0                  # unchanged book
    assert portfolio_month(-w, w, label, 10)["cost"] == pytest.approx(0.0040)                 # full flip: 40 bps


def test_promotion_rule(cfg) -> None:
    months = pd.date_range("2019-01-31", periods=12, freq="ME")
    champ = pd.Series(0.02, index=months)
    before = months[0] - pd.Timedelta(days=31)
    m = cfg.promotion.min_ic_margin
    assert promotion_compare(champ + m, champ, before, cfg)["promote"]                        # exactly at the margin
    assert not promotion_compare(champ + m - 1e-4, champ, before, cfg)["promote"]             # just below
    # months inside the champion's training window are dropped, even if the challenger shines there
    ch = champ - 0.05
    ch.iloc[:5] = 1.0
    r = promotion_compare(ch, champ, months[4], cfg)
    assert r["n_compared"] == 7 and not r["promote"] and r["challenger_ic"] == pytest.approx(-0.03)
    few = promotion_compare(champ + 1, champ, months[6], cfg)                                 # 5 months left < 6
    assert few["n_compared"] == 5 and not few["promote"] and "too few" in few["note"]


def test_policy_schedules(env) -> None:
    cfg, _, _, res = env
    dec = res.decisions
    assert (dec["policy"] != "A").all() and _policy(res, "A")["champion_since"].nunique() == 1
    assert [d.strftime("%Y-%m") for d in dec.loc[dec["policy"] == "B", "date"]] == ["2019-01"]
    c = dec[dec["policy"] == "C"]
    assert len(c) and (c["months_since_last"] >= cfg.retrain.cooldown_months).all()
    cm = _policy(res, "C").set_index("date")
    assert cm.loc[c["date"], "signal"].all()                              # never retrains without a signal
    drift = c[c["reason"].str.contains("drift")]
    assert len(drift) and (drift["date"] >= SHIFT).all()                  # reacts to the planted shift, not before
    star = dec[dec["policy"] == "B*"]
    assert star["promoted"].all()                                         # no gate: always switches
    gated = dec[dec["policy"] != "B*"]
    assert (gated["promoted"] == gated["rule_says_promote"]).all()


def test_replay_is_point_in_time(env) -> None:
    """Leak test: garbage in all features after t and all labels unknown at t -> same decisions, same books."""
    cfg, feats, labels, full = env
    t = sorted(full.months["date"].unique())[-4]
    assert (full.decisions["date"] <= t).any()                            # there are decisions to protect
    rng = np.random.default_rng(0)
    f2, l2 = feats.copy(), labels.copy()
    fut = f2["date"] > t
    num = [c for c in f2.columns if pd.api.types.is_float_dtype(f2[c])]
    f2.loc[fut, num] = rng.normal(0, 100, (int(fut.sum()), len(num)))
    unknown = l2["label_known_at"] > t
    l2.loc[unknown, "label"] = rng.normal(0, 100, int(unknown.sum()))
    cut = run_replay(cfg, f2, l2, through=t)

    a = full.months[full.months["date"] <= t].reset_index(drop=True)
    pd.testing.assert_frame_equal(a.drop(columns=OUTCOME), cut.months.drop(columns=OUTCOME))
    known = a["date"] < t                                                 # outcomes of months <= t-1 are known at t
    pd.testing.assert_frame_equal(a.loc[known, OUTCOME], cut.months.loc[known, OUTCOME])
    d = full.decisions[full.decisions["date"] <= t].reset_index(drop=True)
    pd.testing.assert_frame_equal(d, cut.decisions)


def test_rounds_shared_and_reproducible(env) -> None:
    cfg, feats, labels, res = env
    dates = set(res.decisions["date"]) | {res.months["date"].min()}
    assert res.n_rounds == len(dates)                                     # one training round per date, not per policy
    b, star = (res.decisions[res.decisions["policy"] == p].reset_index(drop=True) for p in ("B", "B*"))
    assert b.loc[0, "challenger"] == star.loc[0, "challenger"]
    assert b.loc[0, "challenger_ic"] == star.loc[0, "challenger_ic"]
    again = run_replay(cfg, feats, labels)
    pd.testing.assert_frame_equal(res.months, again.months)
    pd.testing.assert_frame_equal(res.decisions, again.decisions)


def test_paired_tstat() -> None:
    x, y = pd.Series([0.03, 0.01, 0.02, np.nan]), pd.Series([0.01, 0.01, 0.01, 0.5])
    r = paired_t(x, y)                                                    # d = 0.02, 0.00, 0.01 -> mean 0.01, sd 0.01
    assert r["n"] == 3 and r["mean_diff"] == pytest.approx(0.01) and r["t"] == pytest.approx(np.sqrt(3))
    assert np.isnan(paired_t(x, x)["t"])                                  # identical policies: no t-stat


def test_mlflow_replay_run(env, tmp_path) -> None:
    from mlflow import MlflowClient

    from src.registry import get_alias_version
    cfg, _, _, res = env
    out = write_outputs(res, tmp_path / "replay", cfg)
    for f in ("months.csv", "decisions.csv", "summary.csv", "paired.csv", "meta.json", "replay.png"):
        assert (out / f).stat().st_size > 0, f
    run_id = log_to_mlflow(res, cfg)
    c = MlflowClient()
    run = c.get_run(run_id)
    assert run.data.tags["kind"] == "replay"
    kids = c.search_runs([run.info.experiment_id], f"tags.mlflow.parentRunId = '{run_id}'")
    assert sorted(k.data.tags["policy"] for k in kids) == sorted(p.name for p in default_policies(cfg))
    assert all(len(c.get_metric_history(k.info.run_id, "turnover")) == res.months["date"].nunique() for k in kids)
    assert get_alias_version(cfg, cfg.mlflow.champion_alias) is None      # a simulation never touches the registry
