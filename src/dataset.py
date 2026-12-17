"""Stage 2 - From a snapshot's long tables to wide daily tables the features are computed on.

Adapted from the earlier project's src/data.py (_clean_and_filter, align_macro).

    prices     wide (date x ticker) adjusted close on the benchmark calendar, gaps <= 5 days filled
    volume     wide (date x ticker) daily volume (never filled)
    spy        benchmark close
    macro      wide (date x series) macro values as KNOWN on each trading day (lagged + forward-filled)
    macro_asof wide (date x series) the ORIGINAL FRED observation date behind each macro value

Everything here only ever looks backward (forward-fill, lag), so building from data cut
at t gives the same tables up to t as building from all the data. The truncation test
in tests/test_feature_store.py proves it.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pandas.tseries.offsets import BDay

from src.config import Config
from src.snapshot import Snapshot

PRICE_FFILL_LIMIT = 5  # a short trading halt; longer gaps stay NaN (inventing a flat price is fake data)


@dataclass
class Dataset:
    prices: pd.DataFrame
    volume: pd.DataFrame
    spy: pd.Series
    macro: pd.DataFrame
    macro_asof: pd.DataFrame
    calendar: pd.DatetimeIndex
    as_of: pd.Timestamp | None = None
    snapshot_hash: str | None = None


def align_macro(series: pd.Series, calendar: pd.DatetimeIndex, lag_days: int) -> tuple[pd.Series, pd.Series]:
    """Put a macro series on the trading calendar WITHOUT looking into the future.

    1. Lag: a value observed on day D is usable only from D + lag business days
       (FRED publishes after the close or the next day).
    2. Forward-fill only: on a day without a new print, reuse the latest KNOWN value.
       Never backfill - that would copy a future value into the past.
    Also returns the original observation date behind each value (provenance).
    """
    series = series.sort_index()
    available_on = series.index + BDay(lag_days)
    s = pd.Series(series.values, index=available_on)
    d = pd.Series(series.index.values, index=available_on)
    full_idx = s.index.union(calendar)
    s = s[~s.index.duplicated(keep="last")].reindex(full_idx).ffill().reindex(calendar)
    d = d[~d.index.duplicated(keep="last")].reindex(full_idx).ffill().reindex(calendar)
    return s, d


def from_tables(prices_long: pd.DataFrame, macro_long: pd.DataFrame, cfg: Config,
                as_of=None, snapshot_hash: str | None = None) -> Dataset:
    """Long tables [date, ticker, close, volume] / [date, series, value] -> Dataset."""
    bench = cfg.data.benchmark
    spy_rows = prices_long[prices_long["ticker"] == bench]
    calendar = pd.DatetimeIndex(sorted(spy_rows["date"].unique()), name="date")
    spy = spy_rows.set_index("date")["close"].sort_index().reindex(calendar)

    stocks = prices_long[prices_long["ticker"].isin(cfg.data.tickers)]
    close = stocks.pivot(index="date", columns="ticker", values="close")
    vol = stocks.pivot(index="date", columns="ticker", values="volume")
    # Reindex onto the benchmark calendar; days before a stock lists stay NaN (not in the universe yet).
    prices = close.reindex(calendar).ffill(limit=PRICE_FFILL_LIMIT).sort_index(axis=1)
    volume = vol.reindex(calendar).astype("float64").sort_index(axis=1)
    prices.columns.name = volume.columns.name = "ticker"

    macro, macro_asof = {}, {}
    for name in cfg.data.fred_series.values():
        s = macro_long[macro_long["series"] == name].set_index("date")["value"]
        macro[name], macro_asof[name] = align_macro(s, calendar, cfg.data.macro_lag_days)
    return Dataset(prices, volume, spy, pd.DataFrame(macro, index=calendar),
                   pd.DataFrame(macro_asof, index=calendar), calendar,
                   pd.Timestamp(as_of) if as_of is not None else None, snapshot_hash)


def from_snapshot(snap: Snapshot, cfg: Config) -> Dataset:
    return from_tables(snap.prices, snap.macro, cfg, snap.as_of, snap.manifest["content_hash"])
