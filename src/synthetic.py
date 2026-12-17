"""A small, fake, fully offline stock market for tests and CI.

It writes data in EXACTLY the raw schema of the real cache, so every stage of the real
pipeline can run on it without the internet:
    prices[ticker] : DataFrame indexed by `date`, columns close (float64), volume (int64)
    fred[series_id]: DataFrame with columns date (datetime64), value (float64; NaN on "holidays")

What is planted in it (so later tests have something to detect):
  * A weak, persistent per-stock drift. Stocks that went up keep going up a little, so a
    momentum-like signal exists and a model can learn a small positive rank IC.
  * Optional regime shift: after `regime_shift_at`, macro levels jump (rates up, VIX up...).
    Monitoring tests use this to check that drift alerts fire.
  * inject_defects(): break the data on purpose (duplicates, negative price, long gap,
    frozen prices, crazy VIX, missing column) to check each validation rule catches it.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

# FRED id -> (mean level, daily noise, size of the jump at the regime shift)
FRED_SPEC: dict[str, tuple[float, float, float]] = {
    "DGS10": (2.5, 0.03, 2.0),     # 10y yield, %
    "T10Y2Y": (1.0, 0.02, -1.5),   # term spread, %
    "VIXCLS": (18.0, 0.40, 12.0),  # VIX, index points
    "BAA10Y": (2.0, 0.015, 1.5),   # credit spread, %
}
DEFECTS = ("duplicate_rows", "negative_price", "long_gap", "stale_prices",
           "macro_out_of_range", "missing_column")


def generate_market(n_tickers: int = 12, start: str = "2012-01-02", n_years: int = 8,
                    seed: int = 42, signal_strength: float = 0.01,
                    regime_shift_at: str | None = None, benchmark: str = "SPY",
                    late_lister: bool = True) -> dict:
    """Return {"prices": {ticker: df, ..., benchmark: df}, "fred": {series_id: df}}.

    signal_strength = monthly std of each stock's hidden drift (0.01 = 1% a month).
    Idiosyncratic noise is ~7% a month, so the signal is weak, like in real markets.
    """
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range(start, periods=int(n_years * 252), name="date")
    n = len(cal)
    tickers = [f"T{i:02d}" for i in range(n_tickers)]

    # Market factor (what SPY follows) and stock betas.
    mkt = rng.normal(0.0003, 0.010, n)
    betas = rng.uniform(0.7, 1.3, n_tickers)

    # Hidden drift: one value per stock per month, persistent (AR(1) with phi = 0.9).
    months = cal.to_period("M")
    month_codes, month_index = pd.factorize(months)
    phi = 0.9
    alpha = np.zeros((len(month_index), n_tickers))
    alpha[0] = rng.normal(0, signal_strength, n_tickers)
    for m in range(1, len(month_index)):
        alpha[m] = phi * alpha[m - 1] + rng.normal(0, signal_strength * np.sqrt(1 - phi**2), n_tickers)
    daily_alpha = alpha[month_codes] / 21.0

    idio = rng.normal(0, 0.015, (n, n_tickers))
    rets = mkt[:, None] * betas[None, :] + daily_alpha + idio
    closes = 100 * np.exp(np.cumsum(rets, axis=0))
    vols = np.round(rng.lognormal(15, 0.4, (n, n_tickers))).astype("int64")

    prices: dict[str, pd.DataFrame] = {}
    for j, t in enumerate(tickers):
        df = pd.DataFrame({"close": closes[:, j], "volume": vols[:, j]}, index=cal)
        if late_lister and j == 0:
            df = df.iloc[252:]  # T00 lists one year late, like a real IPO
        prices[t] = df
    spy_vol = np.round(rng.lognormal(18, 0.3, n)).astype("int64")
    prices[benchmark] = pd.DataFrame({"close": 100 * np.exp(np.cumsum(mkt)), "volume": spy_vol}, index=cal)

    # Macro: mean-reverting series (they wander but stay in a realistic band).
    shift_mask = cal >= pd.Timestamp(regime_shift_at) if regime_shift_at else np.zeros(n, bool)
    fred: dict[str, pd.DataFrame] = {}
    for sid, (mu, sigma, jump) in FRED_SPEC.items():
        x = np.empty(n)
        x[0] = mu
        level = np.where(shift_mask, mu + jump, mu)
        for i in range(1, n):
            # Step jump at the shift date: move straight to the new level, then wander.
            prev = level[i] if shift_mask[i] and not shift_mask[i - 1] else x[i - 1]
            x[i] = prev + 0.02 * (level[i] - prev) + rng.normal(0, sigma)
        vals = pd.Series(x)
        vals[rng.random(n) < 0.01] = np.nan  # ~1% "." holidays, like real FRED files
        fred[sid] = pd.DataFrame({"date": cal.values, "value": vals.values})
    return {"prices": prices, "fred": fred}


def inject_defects(market: dict, defects: list[str] | tuple[str, ...], ticker: str = "T01") -> dict:
    """Return a COPY of the market with the named defects planted in it."""
    unknown = set(defects) - set(DEFECTS)
    if unknown:
        raise ValueError(f"unknown defects {sorted(unknown)}; choose from {DEFECTS}")
    m = copy.deepcopy(market)
    df = m["prices"][ticker]
    mid = len(df) // 2
    for d in defects:
        if d == "duplicate_rows":       # the same (date, ticker) appears twice
            df = pd.concat([df, df.iloc[mid:mid + 3]]).sort_index()
        elif d == "negative_price":     # impossible adjusted close
            df.iloc[mid + 10, df.columns.get_loc("close")] = -1.0
        elif d == "long_gap":           # 10 trading days missing in the middle of the history
            df = df.drop(df.index[mid + 50: mid + 60])
        elif d == "stale_prices":       # frozen feed: the same close 8 days running
            c = df.columns.get_loc("close")
            df.iloc[mid + 100: mid + 108, c] = df.iloc[mid + 100, c]
        elif d == "macro_out_of_range": # VIX of 250 is not a real reading
            m["fred"]["VIXCLS"].loc[mid, "value"] = 250.0
        elif d == "missing_column":     # the volume column vanished from the feed
            df = df.drop(columns=["volume"])
    m["prices"][ticker] = df
    return m


def write_raw(market: dict, raw_dir: str | Path) -> Path:
    """Write the market using the real cache file names: {ticker}.parquet, fred_{id}.parquet."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for t, df in market["prices"].items():
        df.to_parquet(raw_dir / f"{t}.parquet")
    for sid, df in market["fred"].items():
        df.to_parquet(raw_dir / f"fred_{sid}.parquet")
    return raw_dir
