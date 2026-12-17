"""Stage 3: rank IC, its t-stat and MAE."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import ic_summary, mae, rank_ic_by_month


def _month(date: str, pred, label) -> pd.DataFrame:
    return pd.DataFrame({"date": pd.Timestamp(date), "pred": pred, "label": label})


def test_rank_ic_basics() -> None:
    x = np.arange(10.0)
    df = pd.concat([_month("2020-01-31", x, x ** 3),             # same order (non-linear) -> +1
                    _month("2020-02-28", x, -x),                 # reversed -> -1
                    _month("2020-03-31", [1.0, 2.0], [3.0, 1.0])])  # only 2 stocks -> skipped
    ic = rank_ic_by_month(df)
    assert list(ic.index) == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-28")]
    assert ic.iloc[0] == pytest.approx(1.0) and ic.iloc[1] == pytest.approx(-1.0)


def test_ic_summary_tstat() -> None:
    ic = pd.Series([0.02, 0.05, -0.01, 0.04, 0.03])
    s = ic_summary(ic)
    assert s["mean"] == pytest.approx(0.026)
    assert s["tstat"] == pytest.approx(0.026 / (ic.std(ddof=1) / np.sqrt(5)))
    assert s["n"] == 5 and s["hit_rate"] == pytest.approx(0.8)


def test_mae_ignores_nan() -> None:
    assert mae([1.0, 2.0, np.nan], [2.0, 4.0, 1.0]) == pytest.approx(1.5)
