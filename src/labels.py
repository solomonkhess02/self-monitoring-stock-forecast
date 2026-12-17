"""Stage 2 - Labels: what we try to predict (adapted from the earlier project's src/labels.py).

    label(stock, t) = stock return from month-end t to month-end t+1
                      minus SPY's return over exactly the same window

Excess return (not raw return): most of a stock's monthly move is "the market moved",
which is the same for every stock. Subtracting SPY leaves the stock-specific part, which
is what a stock-SELECTION model ranks.

label_known_at = month-end t+1: the first moment the label exists. The feature store keeps
labels apart from features, and monitoring/retraining at month t may only use labels with
label_known_at <= t, i.e. labels for months up to t-1.
"""
from __future__ import annotations

import pandas as pd


def build_labels(prices: pd.DataFrame, spy: pd.Series, month_ends: pd.DatetimeIndex,
                 horizon: int = 1) -> pd.DataFrame:
    """Long [date, ticker, fwd_ret, spy_fwd_ret, label, label_start, label_known_at]; rows with no label dropped."""
    month_ends = pd.DatetimeIndex(month_ends)
    p = prices.reindex(month_ends)
    b = spy.reindex(month_ends)
    # The ONLY negative shift in the project: a label is supposed to describe the future.
    fwd_ret = p.shift(-horizon) / p - 1
    spy_fwd = b.shift(-horizon) / b - 1
    label = fwd_ret.sub(spy_fwd, axis=0)

    cal = prices.index
    nxt = cal.searchsorted(month_ends, side="right")     # first trading day whose move counts
    label_start = pd.Series([cal[i] if i < len(cal) else pd.NaT for i in nxt], index=month_ends)
    known_at = pd.Series(month_ends, index=month_ends).shift(-horizon)

    out = pd.concat({"fwd_ret": fwd_ret.stack(future_stack=True),
                     "label": label.stack(future_stack=True)}, axis=1)
    out.index.names = ["date", "ticker"]
    out = out.reset_index()
    out["spy_fwd_ret"] = out["date"].map(spy_fwd)
    out["label_start"] = out["date"].map(label_start)
    out["label_known_at"] = out["date"].map(known_at)
    out = out.dropna(subset=["label"])
    cols = ["date", "ticker", "fwd_ret", "spy_fwd_ret", "label", "label_start", "label_known_at"]
    return out[cols].sort_values(["date", "ticker"]).reset_index(drop=True)
