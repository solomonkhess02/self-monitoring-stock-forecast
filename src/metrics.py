"""Stage 3 - Evaluation metrics.

rank IC (information coefficient) for one month
    = Spearman correlation between the forecasts and the realised labels across stocks
    = Pearson correlation of their RANKS.
    +1: the model ordered every stock perfectly; 0: no skill; -1: perfectly backwards.
    A stock-selection model only needs the ORDER right (buy the top, sell the bottom), so
    rank IC is the headline metric. In equities, a mean monthly rank IC of 0.02-0.05 is
    already considered useful; most months are noisy.

t-stat of the mean IC = mean / (std / sqrt(n_months)). Roughly |t| > 2 means the mean is
unlikely to be zero by luck. Monthly labels do not overlap, so months are treated as independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_STOCKS = 3  # a rank correlation over fewer stocks is meaningless


def rank_ic_by_month(df: pd.DataFrame, pred_col: str = "pred", label_col: str = "label",
                     date_col: str = "date") -> pd.Series:
    """One rank IC per month (months with fewer than MIN_STOCKS usable rows are skipped)."""
    d = df[[date_col, pred_col, label_col]].dropna()
    out = {}
    for date, g in d.groupby(date_col, sort=True):
        if len(g) < MIN_STOCKS or g[pred_col].nunique() < 2 or g[label_col].nunique() < 2:
            continue
        out[date] = float(np.corrcoef(g[pred_col].rank().to_numpy(), g[label_col].rank().to_numpy())[0, 1])
    return pd.Series(out, name="rank_ic", dtype="float64").rename_axis(date_col)


def ic_summary(ic: pd.Series) -> dict:
    """mean, std, t-stat, number of months and share of months with IC > 0."""
    ic = ic.dropna()
    n = len(ic)
    mean = float(ic.mean()) if n else float("nan")
    std = float(ic.std(ddof=1)) if n > 1 else float("nan")
    tstat = mean / (std / np.sqrt(n)) if n > 1 and std > 0 else float("nan")
    return {"mean": mean, "std": std, "tstat": float(tstat), "n": n,
            "hit_rate": float((ic > 0).mean()) if n else float("nan")}


def mae(pred, label) -> float:
    p, y = np.asarray(pred, float), np.asarray(label, float)
    ok = ~(np.isnan(p) | np.isnan(y))
    return float(np.abs(p[ok] - y[ok]).mean()) if ok.any() else float("nan")
