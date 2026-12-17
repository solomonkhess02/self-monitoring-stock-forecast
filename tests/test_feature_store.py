"""Stage 2: point-in-time guarantees of the feature store.

The truncation test is the key one: delete every row after t, rebuild, and the features at
t must be EXACTLY equal. If any feature peeked at the future, deleting the future would change it.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pandas.tseries.offsets import BDay

from src.dataset import from_tables
from src.feature_store import (
    backfill,
    build_live,
    compute,
    data_hash,
    months_to_build,
    read_features,
    read_labels,
    verify,
)
from src.ingest import load_raw, run_ingest
from src.synthetic import generate_market
from tests.conftest import synth_env

TRUNCATION_MONTHS = ["2013-01-31",   # first buildable month
                     "2013-11-29",   # T00 one month before it is seasoned
                     "2013-12-31",   # T00 enters the universe
                     "2016-01-29",   # first month after the macro regime shift
                     "2019-08-30"]   # last complete month


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    market = generate_market(regime_shift_at="2016-01-04")
    cfg = synth_env(tmp_path_factory.mktemp("trunc"), market)
    raw = load_raw(cfg, download=False)
    ds = from_tables(raw.prices, raw.macro, cfg)
    feats, labels = compute(ds, cfg, months_to_build(ds, cfg))
    return cfg, raw, feats, labels


def _features_at(cfg, prices, macro, t) -> pd.DataFrame:
    feats, _ = compute(from_tables(prices, macro, cfg), cfg, [pd.Timestamp(t)])
    return feats


@pytest.mark.parametrize("t", TRUNCATION_MONTHS)
def test_truncation(full, t: str) -> None:
    cfg, raw, feats, _ = full
    t = pd.Timestamp(t)
    p_cut = raw.prices[raw.prices["date"] <= t]          # delete ALL data after t
    m_cut = raw.macro[raw.macro["date"] <= t]
    rebuilt = _features_at(cfg, p_cut, m_cut, t)
    stored = feats[feats["date"] == t].reset_index(drop=True)
    assert len(rebuilt) > 0
    pd.testing.assert_frame_equal(rebuilt, stored, check_exact=True)   # exactly equal, not "close"
    assert data_hash(rebuilt) == data_hash(stored)


def test_future_shock_canary(full) -> None:
    """Wreck everything after t: features at t must not move. Change data AT t: they must move
    (otherwise the truncation test could pass simply because nothing is compared)."""
    cfg, raw, feats, _ = full
    t = pd.Timestamp("2016-06-30")
    base = feats[feats["date"] == t].reset_index(drop=True)

    p, m = raw.prices.copy(), raw.macro.copy()
    p.loc[p["date"] > t, "close"] *= 10
    p.loc[p["date"] > t, "volume"] *= 50
    m.loc[m["date"] >= t, "value"] += 40                  # includes the macro print dated t (published t+1)
    pd.testing.assert_frame_equal(_features_at(cfg, p, m, t), base, check_exact=True)

    p2 = raw.prices.copy()
    p2.loc[(p2["date"] == t) & (p2["ticker"] == "T05"), "close"] *= 1.2
    moved = _features_at(cfg, p2, raw.macro, t).set_index("ticker")
    assert moved.loc["T05", "raw_mom_1m"] != pytest.approx(base.set_index("ticker").loc["T05", "raw_mom_1m"])


def test_macro_publication_lag(full) -> None:
    cfg, raw, feats, _ = full
    t = pd.Timestamp("2016-06-30")
    row = feats[feats["date"] == t].iloc[0]
    vix = raw.macro[raw.macro["series"] == "vix"].set_index("date")["value"]
    assert row["macro_asof"] < t                               # newest FRED date used is before t
    assert row["vix"] == vix[vix.index <= t - BDay(1)].iloc[-1]  # = the last print published by t


def test_labels_only_when_known(full) -> None:
    cfg, raw, _, _ = full
    t = pd.Timestamp("2016-06-30")
    _, labels = compute(from_tables(raw.prices[raw.prices["date"] <= t], raw.macro, cfg), cfg,
                        [pd.Timestamp("2016-05-31"), t])
    assert labels["date"].max() == pd.Timestamp("2016-05-31")   # label for t needs t+1: not there
    assert (labels["label_known_at"] <= t).all()


def test_store_backfill_live_verify(tmp_path: Path, market: dict) -> None:
    """End to end on synthetic snapshots: backfill, live build and verification agree."""
    cfg = synth_env(tmp_path, market)
    run_ingest(cfg, as_of="2018-06-29", verbose=False)
    run_ingest(cfg, verbose=False)                                    # last complete month-end
    r = backfill(cfg)
    store = Path(cfg.data.features_dir)
    n_months = r["feats"]["date"].nunique()
    assert len(list((store / "features").glob("*.parquet"))) == n_months
    assert len(list((store / "labels").glob("*.parquet"))) == n_months - 1   # newest month: no label yet

    v = verify(cfg, ["2018-06-29", r["as_of"]])
    assert v["identical"].all() and (v["max_abs_diff"] == 0).all(), v

    idx_before = pd.read_csv(store / "index.csv").set_index(["kind", "date"])["content_hash"]
    live = build_live(cfg, "2018-06-29")                              # rebuild one month from ITS snapshot
    assert live["label_month"] == pd.Timestamp("2018-05-31")
    idx_after = pd.read_csv(store / "index.csv").set_index(["kind", "date"])["content_hash"]
    assert idx_after.equals(idx_before)                               # same data, same hashes

    f = read_features(store, start="2018-06-29", end="2018-06-29")
    assert f["as_of"].eq(pd.Timestamp("2018-06-29")).all()
    assert f["snapshot_as_of"].eq(pd.Timestamp("2018-06-29")).all()   # provenance: built from its own snapshot
    known = read_labels(store, known_by="2018-06-29")
    assert known["date"].max() == pd.Timestamp("2018-05-31")
    assert (known["label_known_at"] <= pd.Timestamp("2018-06-29")).all()
