"""Stage 2 - Features: what the model sees at each month-end t.

Adapted from the earlier project's src/features.py. THE rule: a feature at t may use data
up to and including t, never after. Every window looks BACKWARD (.rolling, .shift(+k),
.ewm). The truncation test proves it by deleting all data after t and rebuilding.

Two families:
  technical - from each stock's own price/volume history, RANKED within the month to [-0.5, 0.5]
  macro     - market-wide FRED conditions, identical for every stock on a date, kept in raw units

Change vs the earlier project: universe eligibility is now point-in-time. A stock is in
the universe at t only if it has >= features.min_history_months of prices UP TO t. (The
old rule used the stock's total history length, which peeks at the future.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.dataset import Dataset

TECHNICAL = ["mom_1m", "mom_3m", "mom_6m", "mom_12_1", "vol_1m", "vol_3m", "max_drawdown_6m",
             "rsi_14", "dist_from_200d_ma", "beta_1y", "volume_zscore_3m"]
MACRO = ["dgs10", "dgs10_chg_3m", "term_spread", "vix", "vix_chg_1m", "credit_spread"]
RAW_TECHNICAL = [f"raw_{c}" for c in TECHNICAL]
PROVENANCE = ["as_of", "macro_asof", "feature_asof"]


def check_feature_config(cfg: Config) -> None:
    if cfg.features.technical != TECHNICAL or cfg.features.macro != MACRO:
        raise ValueError("configs/base.yaml feature lists do not match the features implemented in src/features.py")


# ---------------------------------------------------------------------------
# Technical indicators on daily wide tables (date x ticker)
# ---------------------------------------------------------------------------
def _rsi(prices: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Wilder's RSI = 100 - 100 / (1 + avg gain / avg loss); Wilder smoothing = EWM with alpha 1/n.
    adjust=False makes it a pure recursion over the past."""
    delta = prices.diff()
    gain, loss = delta.clip(lower=0), -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + avg_gain / avg_loss)


def _rolling_beta(ret: pd.DataFrame, mkt: pd.Series, window: int, min_obs: int) -> pd.DataFrame:
    """beta = cov(stock, market) / var(market) over the trailing window, on the SAME days
    (the market return is hidden on days the stock has no return)."""
    m = pd.DataFrame(np.repeat(mkt.to_numpy()[:, None], ret.shape[1], axis=1),
                     index=ret.index, columns=ret.columns).where(ret.notna())
    roll = dict(window=window, min_periods=min_obs)
    cov = (ret * m).rolling(**roll).mean() - ret.rolling(**roll).mean() * m.rolling(**roll).mean()
    var = (m * m).rolling(**roll).mean() - m.rolling(**roll).mean() ** 2
    return cov / var


def _max_drawdown_at(prices: pd.DataFrame, dates: pd.DatetimeIndex, window: int) -> pd.DataFrame:
    """Worst peak-to-trough fall within the trailing window, at each date (needs 80% of the window)."""
    rows = {}
    for t in dates:
        w = prices.loc[:t].iloc[-window:]     # data up to t only
        dd = (w / w.cummax() - 1).min()
        rows[t] = dd.where(w.notna().sum() >= int(0.8 * window))
    return pd.DataFrame(rows).T


def eligible(prices: pd.DataFrame, month_ends: pd.DatetimeIndex, min_months: int) -> pd.DataFrame:
    """True where the stock has a price at t AND its first price is >= min_months before t.

    The first price date is in the past for every eligible stock, so this needs no future data.
    """
    first = pd.to_datetime(prices.apply(lambda c: c.first_valid_index()))
    has_price = prices.reindex(month_ends).notna()
    seasoned = pd.DataFrame([(first <= t - pd.DateOffset(months=min_months)).to_numpy() for t in month_ends],
                            index=month_ends, columns=prices.columns)
    return has_price & seasoned


def compute_raw_features(ds: Dataset, month_ends: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """All 17 features at each month-end BEFORE ranking. Long: one row per eligible (date, ticker)."""
    P, V, spy = ds.prices, ds.volume, ds.spy
    dpm = cfg.features.days_per_month
    m1, m3, m6, m12 = (dpm * k for k in (1, 3, 6, 12))
    ret = P.pct_change(fill_method=None)       # never a return across a silently filled gap
    spy_ret = spy.pct_change(fill_method=None)
    ann = np.sqrt(252)
    logv = np.log(V.where(V > 0))              # log volume: one huge day cannot dominate; 0 -> missing

    daily = {
        "mom_1m": P / P.shift(m1) - 1,
        "mom_3m": P / P.shift(m3) - 1,
        "mom_6m": P / P.shift(m6) - 1,
        # 12-1 momentum skips the latest month (1-month returns tend to reverse).
        "mom_12_1": P.shift(m1) / P.shift(m12) - 1,
        "vol_1m": ret.rolling(m1, min_periods=15).std() * ann,
        "vol_3m": ret.rolling(m3, min_periods=45).std() * ann,
        "rsi_14": _rsi(P, 14),
        "dist_from_200d_ma": P / P.rolling(200, min_periods=200).mean() - 1,
        "beta_1y": _rolling_beta(ret, spy_ret, m12, min_obs=200),
        "volume_zscore_3m": (logv.rolling(m1, min_periods=15).mean() - logv.rolling(m3, min_periods=45).mean())
                            / logv.rolling(m3, min_periods=45).std(),
    }
    sampled = {k: v.reindex(month_ends) for k, v in daily.items()}
    sampled["max_drawdown_6m"] = _max_drawdown_at(P, month_ends, m6)

    tech = pd.concat({k: sampled[k].stack(future_stack=True) for k in TECHNICAL}, axis=1)
    tech.index.names = ["date", "ticker"]
    ok = eligible(P, month_ends, cfg.features.min_history_months).stack(future_stack=True)
    ok.index.names = ["date", "ticker"]
    tech = tech[ok.reindex(tech.index, fill_value=False)].reset_index()

    mac = ds.macro
    macro_m = pd.DataFrame({
        "dgs10": mac["dgs10"],
        "dgs10_chg_3m": mac["dgs10"] - mac["dgs10"].shift(m3),
        "term_spread": mac["term_spread"],
        "vix": mac["vix"],
        "vix_chg_1m": mac["vix"] - mac["vix"].shift(m1),
        "credit_spread": mac["credit_spread"],
    }).reindex(month_ends)
    # Provenance: the newest original FRED observation date behind any macro value at t.
    macro_m["macro_asof"] = ds.macro_asof.reindex(month_ends).max(axis=1)
    macro_m.index.name = "date"

    out = tech.merge(macro_m.reset_index(), on="date", how="left")
    out["as_of"] = out["date"]                                        # the forecast date this row belongs to
    out["feature_asof"] = out[["date", "macro_asof"]].max(axis=1)     # newest data date any feature touched
    return out


def cross_sectional_rank(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Within each date: (rank - 1) / (n - 1) - 0.5 -> lowest -0.5, median 0, highest +0.5.

    Ranks are regime-proof (a VIX-80 month and a VIX-12 month give the same distribution),
    outlier-proof, and centred, so a missing value filled with 0 means "average stock".
    """
    out = df.copy()
    g = df.groupby("date")[cols]
    r = g.rank(method="average")
    n = g.transform("count")
    out[cols] = ((r - 1) / (n - 1) - 0.5).where(n > 1)
    return out


def build_features(ds: Dataset, month_ends: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """Raw features -> keep raw_* copies (for human-readable explanations) -> rank technicals."""
    check_feature_config(cfg)
    raw = compute_raw_features(ds, pd.DatetimeIndex(month_ends), cfg)
    for c in TECHNICAL:
        raw[f"raw_{c}"] = raw[c]
    out = cross_sectional_rank(raw, TECHNICAL)
    cols = ["date", "ticker"] + TECHNICAL + MACRO + RAW_TECHNICAL + PROVENANCE
    return out[cols].sort_values(["date", "ticker"]).reset_index(drop=True)
