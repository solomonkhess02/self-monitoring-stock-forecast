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

Macro rule (z band): z = (mean of the last `macro_window_months` month-end values - training mean)
/ training std; |z| > macro_z_major (2) -> MAJOR, i.e. the inputs now sit far outside what the model
was trained on. KS is still computed and reported, but no longer decides the band.
History: Stage 4 first used "KS p < ks_alpha -> MAJOR". On real data it fired in 107 of 107 months,
even for a model trained 2 months earlier: rates and spreads are LEVELS that wander for years, so a
12-month slice never looks like a multi-year pool, and KS is over-confident on autocorrelated data.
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
    """Rule for one-value-per-month inputs: MAJOR if |z| > macro_z_major. KS reported alongside."""
    ref, cur = _clean(ref), _clean(cur)
    stat, p = ks(ref, cur)
    sd = ref.std(ddof=1) if len(ref) > 1 else float("nan")
    z = float((cur.mean() - ref.mean()) / sd) if len(cur) and sd and sd > 0 else float("nan")
    if np.isnan(z):
        band = "n/a"
    else:
        band = "major" if abs(z) > cfg.monitoring.macro_z_major else "stable"
    return {"psi": float("nan"), "band": band, "ks_stat": stat, "ks_p": p,
            "ks_changed": bool(p < cfg.monitoring.ks_alpha) if not np.isnan(p) else False, "z": z}
