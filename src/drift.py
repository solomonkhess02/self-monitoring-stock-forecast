"""Stage 4 - Drift statistics: "is today's data distributed like the data the model learned from?"

PSI (Population Stability Index), bins = the REFERENCE's deciles:
    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%)        (shares floored at 1e-4)
    < 0.10 stable | 0.10 - 0.25 moderate | > 0.25 major
    Noise floor: two samples from the SAME distribution still give PSI ~ (bins - 1) / n_cur.
    With n = 100 stocks that is ~0.09 (usable); with n = 12 monthly values it is ~0.75, so
    PSI is NOT used for the macro inputs (one value per month).

KS (two-sample Kolmogorov-Smirnov): the largest gap between the two cumulative
distributions; p < ks_alpha -> "the distributions differ". Works for small samples, but it
assumes independent draws. Monthly macro values are autocorrelated, so the p-values are
over-confident (it will call drift more often than a fair test would).

Macro rule: KS on the last `macro_window_months` month-end values vs the training months'
values; p < ks_alpha -> MAJOR. z = (recent mean - ref mean) / ref std says which way and how far.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from src.config import Config

EPS = 1e-4


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a[~np.isnan(a)]


def psi_from_shares(ref_share, cur_share) -> float:
    """The PSI formula on two vectors of bin shares (each sums to 1)."""
    r = np.maximum(np.asarray(ref_share, float), EPS)
    c = np.maximum(np.asarray(cur_share, float), EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def psi(ref, cur, bins: int = 10) -> float:
    """PSI of `cur` against `ref`, with bin edges at the reference's quantiles."""
    ref, cur = _clean(ref), _clean(cur)
    if len(ref) < 2 or len(cur) < 1:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])   # interior edges
    k = len(edges) + 1
    ref_share = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=k) / len(ref)
    cur_share = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=k) / len(cur)
    return psi_from_shares(ref_share, cur_share)


def psi_band(value: float, cfg: Config) -> str:
    if value is None or np.isnan(value):
        return "n/a"
    if value > cfg.monitoring.psi_major:
        return "major"
    return "moderate" if value >= cfg.monitoring.psi_moderate else "stable"


def ks(ref, cur) -> tuple[float, float]:
    """(KS statistic, p-value); NaN when either sample has fewer than 2 values."""
    ref, cur = _clean(ref), _clean(cur)
    if len(ref) < 2 or len(cur) < 2:
        return float("nan"), float("nan")
    r = stats.ks_2samp(ref, cur)
    return float(r.statistic), float(r.pvalue)


def numeric_drift(ref, cur, cfg: Config) -> dict:
    """PSI + KS for a sample of ~100+ values (a cross-section of stocks, or forecasts)."""
    v = psi(ref, cur, cfg.monitoring.psi_bins)
    stat, p = ks(ref, cur)
    return {"psi": v, "band": psi_band(v, cfg), "ks_stat": stat, "ks_p": p,
            "ks_changed": bool(p < cfg.monitoring.ks_alpha) if not np.isnan(p) else False}


def macro_drift(ref, cur, cfg: Config) -> dict:
    """KS-based rule for one-value-per-month inputs. MAJOR if p < ks_alpha."""
    ref, cur = _clean(ref), _clean(cur)
    stat, p = ks(ref, cur)
    sd = ref.std(ddof=1) if len(ref) > 1 else float("nan")
    z = float((cur.mean() - ref.mean()) / sd) if len(cur) and sd and sd > 0 else float("nan")
    major = bool(p < cfg.monitoring.ks_alpha) if not np.isnan(p) else False
    return {"psi": float("nan"), "band": "major" if major else ("n/a" if np.isnan(p) else "stable"),
            "ks_stat": stat, "ks_p": p, "ks_changed": major, "z": z}
