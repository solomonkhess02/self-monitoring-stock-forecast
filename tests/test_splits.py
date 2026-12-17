"""Stage 3: the timing rules of a training round (embargo, validation before test, no future labels)."""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import load_config
from src.splits import RoundSplit, check_round, make_round, walkforward_dates

MONTHS = pd.date_range("2013-01-01", "2019-08-31", freq="BME")      # synthetic feature month-ends
LABEL_MONTHS = MONTHS[:-1]                                           # newest month has no label yet


@pytest.fixture(scope="module")
def cfg():
    return load_config(overrides={"data": {"start": "2012-01-02"}})


def test_round_windows_exact(cfg) -> None:
    r = make_round("2018-06-29", LABEL_MONTHS, MONTHS, cfg, next_t="2019-01-31")
    d = lambda ix: (str(ix.min().date()), str(ix.max().date()), len(ix))  # noqa: E731
    assert d(r.sel_fit) == ("2013-01-31", "2017-03-31", 51)          # ends 2 months before validation starts
    assert d(r.val) == ("2017-05-31", "2018-04-30", 12)              # 12 months, ends at t-2
    assert d(r.final_fit) == ("2013-01-31", "2018-04-30", 64)        # train + validation, ends at t-2
    assert d(r.test) == ("2018-06-29", "2018-12-31", 7)              # from t until the next round
    assert r.val.max() < r.test.min()                                 # validation strictly before test


def test_round_never_uses_unknown_labels(cfg) -> None:
    t = pd.Timestamp("2018-06-29")
    r = make_round(t, LABEL_MONTHS, MONTHS, cfg)                     # store offers labels up to 2019-07
    for ix in (r.sel_fit, r.val, r.final_fit):
        assert (ix.to_period("M") + 1 <= t.to_period("M")).all()     # every label ended by t
    assert r.final_fit.max() == pd.Timestamp("2018-04-30")           # and the embargo month 2018-05 is dropped
    assert list(r.test) == [t]                                       # live round: forecast t only


def test_check_round_rejects_bad_split(cfg) -> None:
    good = make_round("2018-06-29", LABEL_MONTHS, MONTHS, cfg)
    no_gap = RoundSplit(good.decision_date, MONTHS[(MONTHS >= "2013-01-31") & (MONTHS <= "2017-04-28")],
                        good.val, good.final_fit, good.test)
    with pytest.raises(ValueError, match="embargo violated between selection fit and validation"):
        check_round(no_gap, cfg)
    leaky = RoundSplit(good.decision_date, good.sel_fit, good.val, MONTHS[MONTHS <= "2018-05-31"], good.test)
    with pytest.raises(ValueError, match="final fit must end where validation ends"):
        check_round(leaky, cfg)
    overlap = RoundSplit(good.decision_date, good.sel_fit, good.val, good.final_fit,
                         pd.DatetimeIndex([pd.Timestamp("2018-04-30")]))
    with pytest.raises(ValueError, match="test months"):
        check_round(overlap, cfg)
    big = load_config(overrides={"data": {"start": "2010-01-04"}, "splits": {"min_train_months": 60}})
    with pytest.raises(ValueError, match="min_train_months"):
        make_round("2018-06-29", LABEL_MONTHS, MONTHS, big)


def test_walkforward_dates(cfg) -> None:
    got = walkforward_dates(MONTHS, LABEL_MONTHS.max(), cfg)
    assert got == [pd.Timestamp("2018-01-31"), pd.Timestamp("2019-01-31")]
