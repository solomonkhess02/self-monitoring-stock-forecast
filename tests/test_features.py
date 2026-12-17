"""Stage 2: feature and label definitions (ranges, formulas, eligibility)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.dataset import from_tables
from src.feature_store import compute, months_to_build
from src.features import MACRO, TECHNICAL
from src.ingest import load_raw
from tests.conftest import synth_env


@pytest.fixture(scope="module")
def built(tmp_path_factory, market):
    cfg = synth_env(tmp_path_factory.mktemp("feat"), market)
    raw = load_raw(cfg, download=False)
    ds = from_tables(raw.prices, raw.macro, cfg)
    feats, labels = compute(ds, cfg, months_to_build(ds, cfg))
    return cfg, ds, feats, labels


def test_rank_range_and_macro_constant(built) -> None:
    _, _, feats, _ = built
    assert feats[TECHNICAL].min().min() >= -0.5 and feats[TECHNICAL].max().max() <= 0.5
    med = feats.groupby("date")[TECHNICAL].median()
    assert med.abs().max().max() < 0.05                              # centred at 0 each month
    assert (feats.groupby("date")[MACRO].nunique(dropna=False) == 1).all().all()   # same for every stock
    assert feats["raw_rsi_14"].between(0, 100).all()
    assert (feats["as_of"] == feats["date"]).all() and (feats["macro_asof"] < feats["date"]).all()


def test_label_formula(built, market) -> None:
    _, ds, _, labels = built
    t, t1 = pd.Timestamp("2016-06-30"), pd.Timestamp("2016-07-29")
    p, spy = market["prices"]["T05"]["close"], market["prices"]["SPY"]["close"]
    expected = (p[t1] / p[t] - 1) - (spy[t1] / spy[t] - 1)
    row = labels[(labels["date"] == t) & (labels["ticker"] == "T05")].iloc[0]
    assert row["label"] == pytest.approx(expected, rel=1e-12)
    assert row["label_known_at"] == t1 and row["label_start"] == pd.Timestamp("2016-07-01")


def test_eligibility_point_in_time(built) -> None:
    cfg, ds, feats, _ = built
    first = ds.prices["T00"].first_valid_index()                      # T00 lists a year late
    seasoned = first + pd.DateOffset(months=cfg.features.min_history_months)
    me = months_to_build(ds, cfg)
    before, after = me[me < seasoned][-1], me[me >= seasoned][0]
    tickers = lambda d: set(feats.loc[feats["date"] == d, "ticker"])  # noqa: E731
    assert "T00" not in tickers(before) and "T00" in tickers(after)
    assert len(tickers(before)) == 11 and len(tickers(after)) == 12
    # With 12 months of history every feature can be computed: almost no NaNs.
    assert feats[TECHNICAL + MACRO].isna().to_numpy().mean() < 0.01


def test_first_month_respects_min_history(built) -> None:
    cfg, ds, feats, _ = built
    assert feats["date"].min() >= ds.calendar[0] + pd.DateOffset(months=cfg.features.min_history_months)


def test_feature_version_tracks_definition(tmp_path: Path, market) -> None:
    from src.feature_store import feature_version
    a = feature_version(synth_env(tmp_path / "a", market))
    assert a == feature_version(synth_env(tmp_path / "b", market))
    assert a != feature_version(synth_env(tmp_path / "c", market, {"features": {"min_history_months": 13}}))
