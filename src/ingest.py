"""Stage 1 - Ingestion: raw files -> validated, versioned, point-in-time snapshots.

    raw cache (data/raw)  ->  load long tables  ->  cut at as_of t  ->  7 checks  ->  snapshot

Raw cache = the "landing zone". It may change (a refresh re-downloads history, and Yahoo
re-adjusts old prices for dividends). Snapshots never change: every later stage reads a
snapshot, so any result can be traced to the exact data it saw.

CLI:
    python -m src.ingest                      snapshot for the last complete month-end
    python -m src.ingest --as-of 2024-06-28   snapshot for a chosen date
    python -m src.ingest --all-months         one snapshot per month-end from replay.first_month
    python -m src.ingest --seed-cache PATH    first copy cached raw files from PATH (read-only there)
"""
from __future__ import annotations

import argparse
import io
import logging
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from pandas.tseries.offsets import BDay

from src.config import Config, config_hash, load_config, resolve, setup_logging
from src.data_checks import DataValidationError, enforce, overall_status, report_table, run_checks
from src.snapshot import SnapshotExistsError, snapshot_index, write_snapshot

log = logging.getLogger(__name__)

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"
PRICE_COLS = ["close", "volume"]
FRED_COLS = ["date", "value"]


@dataclass
class RawData:
    """Everything loaded from the raw cache, in long format.

    prices   : [date, ticker, close, volume]  (the benchmark is just another ticker)
    macro    : [date, series, value]          (series = our name, e.g. "vix"; date = FRED observation date)
    calendar : the benchmark's trading days (the market calendar)
    problems : schema problems found while loading (missing files / columns), for `required_columns`
    stats    : counts worth reporting (FRED blank rows dropped, ...)
    """
    prices: pd.DataFrame
    macro: pd.DataFrame
    calendar: pd.DatetimeIndex
    benchmark: str
    problems: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 1. Seed the cache from the earlier project (copy only, never write to the source)
# ---------------------------------------------------------------------------
def raw_file_names(cfg: Config) -> list[str]:
    """The files the pipeline needs: one per ticker, the benchmark, one per FRED series."""
    return ([f"{t}.parquet" for t in cfg.data.tickers + [cfg.data.benchmark]]
            + [f"fred_{sid}.parquet" for sid in cfg.data.fred_series])


def seed_cache(src_dir: Path, raw_dir: Path, names: list[str]) -> pd.DataFrame:
    """Copy the named files from src_dir to raw_dir. Never overwrites, never touches src_dir.

    Returns a table: file, status (copied / already present / not in source), bytes.
    """
    src_dir, raw_dir = Path(src_dir).resolve(), Path(raw_dir).resolve()
    if src_dir == raw_dir:
        raise ValueError("seed source and raw_dir are the same folder")
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in names:
        src, dst = src_dir / n, raw_dir / n
        if dst.exists():
            status = "already present"
        elif not src.exists():
            status = "not in source"
        else:
            shutil.copy2(src, dst)  # reads src, writes dst only
            status = "copied"
        rows.append({"file": n, "status": status, "bytes": dst.stat().st_size if dst.exists() else 0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Downloads (adapted from the earlier project's src/data.py). Only used for missing files.
# ---------------------------------------------------------------------------
def _download_batch(tickers: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
    """One yfinance request. auto_adjust=True: split- and dividend-adjusted closes, so a
    return computed from them is the total return an investor actually earned."""
    import yfinance as yf  # imported here so offline runs and tests never need it

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, group_by="ticker",
                      progress=False, threads=True)
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        df = raw[t][["Close", "Volume"]].rename(columns=str.lower).dropna(subset=["close"])
        if not df.empty:
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "date"
            out[t] = df
    return out


def download_prices(tickers: list[str], start: str, end: str | None, raw_dir: Path,
                    batch_size: int = 25) -> list[str]:
    """Download tickers in batches of 25 (gentler on Yahoo) into raw_dir. Returns failures."""
    failed = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        got = _download_batch(batch, start, end)
        for t, df in got.items():
            df.to_parquet(raw_dir / f"{t}.parquet")
        failed += sorted(set(batch) - set(got))
    return failed


def _fetch_fred_csv(series_id: str, start: str, retries: int = 3) -> pd.DataFrame:
    """FRED's public CSV endpoint (no API key). '.' marks a day with no value."""
    url = FRED_URL.format(sid=series_id, start=start)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                text = r.read().decode("utf-8")
            df = pd.read_csv(io.StringIO(text), na_values=".")
            df = df.rename(columns={df.columns[0]: "date", df.columns[1]: "value"})
            df["date"] = pd.to_datetime(df["date"])
            return df[FRED_COLS]
        except Exception as e:  # network errors, timeouts, malformed responses
            last_err = e
            log.warning("FRED %s attempt %d/%d failed: %r", series_id, attempt, retries, e)
            time.sleep(5 * attempt)
    raise RuntimeError(f"Could not download FRED series {series_id}") from last_err


def fetch_missing(cfg: Config, raw_dir: Path) -> dict[str, list[str]]:
    """Download only what is not in the cache (everything if data.refresh is true)."""
    refresh = cfg.data.refresh
    tickers = [t for t in cfg.data.tickers + [cfg.data.benchmark]
               if refresh or not (raw_dir / f"{t}.parquet").exists()]
    fred = [s for s in cfg.data.fred_series if refresh or not (raw_dir / f"fred_{s}.parquet").exists()]
    if not tickers and not fred:
        return {"prices": [], "fred": []}
    log.info("Downloading %d price files and %d FRED series", len(tickers), len(fred))
    raw_dir.mkdir(parents=True, exist_ok=True)
    if tickers:
        download_prices(tickers, cfg.data.start, cfg.data.end, raw_dir)
    fred_start = (pd.Timestamp(cfg.data.start) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    for sid in fred:
        _fetch_fred_csv(sid, fred_start).to_parquet(raw_dir / f"fred_{sid}.parquet")
    return {"prices": tickers, "fred": fred}


# ---------------------------------------------------------------------------
# 3. Load the cache into long tables (problems are RECORDED here, judged by the checks)
# ---------------------------------------------------------------------------
def load_raw(cfg: Config, raw_dir: Path | None = None, download: bool = True) -> RawData:
    raw_dir = resolve(raw_dir or cfg.data.raw_dir)
    if download:
        fetch_missing(cfg, raw_dir)
    bench = cfg.data.benchmark
    problems: list[str] = []

    frames = []
    for t in cfg.data.tickers + [bench]:
        p = raw_dir / f"{t}.parquet"
        if not p.exists():
            problems.append(f"{t}: price file missing")
            continue
        df = pd.read_parquet(p)
        for c in PRICE_COLS:
            if c not in df.columns:
                problems.append(f"{t}: column '{c}' missing")
                df[c] = float("nan")
        df = df[PRICE_COLS].reset_index()
        df = df.rename(columns={df.columns[0]: "date"})
        df.insert(1, "ticker", t)
        frames.append(df)
    prices = (pd.concat(frames, ignore_index=True) if frames
              else pd.DataFrame(columns=["date", "ticker"] + PRICE_COLS))
    prices["date"] = pd.to_datetime(prices["date"])

    mframes, blank = [], {}
    for sid, name in cfg.data.fred_series.items():
        p = raw_dir / f"fred_{sid}.parquet"
        if not p.exists():
            problems.append(f"FRED {sid}: file missing")
            continue
        df = pd.read_parquet(p)
        missing = [c for c in FRED_COLS if c not in df.columns]
        if missing:
            problems.append(f"FRED {sid}: columns {missing} missing")
            continue
        blank[name] = int(df["value"].isna().sum())
        df = df.dropna(subset=["value"])  # FRED "." = no observation that day
        mframes.append(pd.DataFrame({"date": pd.to_datetime(df["date"]).values, "series": name,
                                     "value": df["value"].astype("float64").values}))
    macro = (pd.concat(mframes, ignore_index=True) if mframes
             else pd.DataFrame({"date": pd.Series(dtype="datetime64[ns]"), "series": pd.Series(dtype=object),
                                "value": pd.Series(dtype="float64")}))

    calendar = pd.DatetimeIndex(sorted(prices.loc[prices["ticker"] == bench, "date"].unique()), name="date")
    return RawData(prices, macro, calendar, bench, problems,
                   {"fred_blank_rows_dropped": blank, "raw_dir": str(raw_dir)})


# ---------------------------------------------------------------------------
# 4. Month-ends and the point-in-time cut
# ---------------------------------------------------------------------------
def month_end_dates(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each COMPLETE month (from the earlier project's features.py).

    If the data ends on Dec 14, "the last trading day of December so far" is not a
    month-end, so an incomplete final month is dropped.
    """
    cal = pd.DatetimeIndex(calendar).sort_values()
    if len(cal) == 0:
        return pd.DatetimeIndex([], name="date")
    me = pd.Series(cal, index=cal).groupby(cal.to_period("M")).max()
    last = cal[-1]
    if last < last + pd.offsets.BMonthEnd(0):  # BMonthEnd(0) = this month's last business day
        me = me.iloc[:-1]
    return pd.DatetimeIndex(me.values, name="date")


def last_complete_month_end(calendar: pd.DatetimeIndex) -> pd.Timestamp:
    me = month_end_dates(calendar)
    if len(me) == 0:
        raise ValueError("no complete month in the data")
    return me[-1]


def cut_as_of(raw: RawData, as_of: pd.Timestamp, macro_lag_days: int) -> RawData:
    """Keep only what was knowable at the close of day as_of.

    prices: date <= as_of (the close of as_of is known at as_of)
    macro : obs_date + lag business days <= as_of (FRED publishes the next business day,
            so the value dated as_of itself is NOT yet public at as_of)
    """
    as_of = pd.Timestamp(as_of)
    p = raw.prices[raw.prices["date"] <= as_of].reset_index(drop=True)
    available = raw.macro["date"] + BDay(macro_lag_days)
    m = raw.macro[available <= as_of].reset_index(drop=True)
    return RawData(p, m, raw.calendar[raw.calendar <= as_of], raw.benchmark, list(raw.problems),
                   dict(raw.stats))


# ---------------------------------------------------------------------------
# 5. One ingest run
# ---------------------------------------------------------------------------
def snapshot_one(raw: RawData, cfg: Config, as_of: pd.Timestamp, snapshot_dir: Path,
                 force: bool = False) -> dict:
    """cut -> validate -> (stop on critical failure) -> snapshot. Returns the manifest."""
    cut = cut_as_of(raw, as_of, cfg.data.macro_lag_days)
    checks = run_checks(cut, cfg)
    try:
        enforce(checks)  # raises DataValidationError: nothing is written
    except DataValidationError as e:
        e.checks = checks
        raise
    return write_snapshot(cut, as_of, snapshot_dir, checks, overall_status(checks), config_hash(cfg),
                          force=force)


def target_dates(raw: RawData, cfg: Config, as_of: str | None, all_months: bool) -> list[pd.Timestamp]:
    if all_months:
        me = month_end_dates(raw.calendar)
        first = pd.Period(cfg.replay.first_month, freq="M")
        return [d for d in me if d.to_period("M") >= first]
    if as_of:
        return [pd.Timestamp(as_of)]
    return [last_complete_month_end(raw.calendar)]


def run_ingest(cfg: Config, as_of: str | None = None, all_months: bool = False,
               force: bool = False, verbose: bool = True) -> list[dict]:
    """Python entry point (the CLI and the tests both call this)."""
    snapshot_dir = resolve(cfg.data.snapshot_dir)
    raw = load_raw(cfg)
    dates = target_dates(raw, cfg, as_of, all_months)
    if verbose:
        _print_raw_summary(raw)
    manifests = []
    for i, d in enumerate(dates):
        m = snapshot_one(raw, cfg, d, snapshot_dir, force=force)
        manifests.append(m)
        if verbose and not all_months:
            print(f"\n=== Validation report (as_of {d.date()}) ===")
            print(report_table_from_manifest(m))
            _print_manifest(m)
        elif verbose and (i % 12 == 0 or i == len(dates) - 1):
            print(f"  {m['as_of']}  status={m['status']:<4}  new objects={m['objects_written']:>3}  "
                  f"hash={m['content_hash'][:16]}...")
    snapshot_index(snapshot_dir)
    return manifests


def report_table_from_manifest(m: dict) -> str:
    from src.data_checks import CheckResult
    return report_table([CheckResult(**c) for c in m["checks"]])


def _print_raw_summary(raw: RawData) -> None:
    p = raw.prices
    print("=== Raw cache ===")
    print(f"folder          : {raw.stats['raw_dir']}")
    print(f"price rows      : {len(p):,} ({p['ticker'].nunique()} tickers incl. {raw.benchmark}), "
          f"{p['date'].min().date()} -> {p['date'].max().date()}")
    print(f"macro rows      : {len(raw.macro):,} ({raw.macro['series'].nunique()} series)")
    print(f"FRED blank rows dropped: {raw.stats['fred_blank_rows_dropped']}")
    print(f"schema problems : {raw.problems or 'none'}")


def _print_manifest(m: dict) -> None:
    t = m["tables"]
    print("\n=== Snapshot ===")
    print(f"as_of          : {m['as_of']}   status: {m['status']}")
    print(f"prices         : {t['prices']['rows']:,} rows, {t['prices']['n_keys']} tickers, "
          f"{t['prices']['date_min']} -> {t['prices']['date_max']}")
    print(f"macro          : {t['macro']['rows']:,} rows, {t['macro']['n_keys']} series, "
          f"{t['macro']['date_min']} -> {t['macro']['date_max']}")
    print(f"partitions     : {len(m['partitions'])} (objects written this run: {m['objects_written']})")
    print(f"content_hash   : {m['content_hash']}")
    print(f"config_hash    : {m['config_hash']}")
    print(f"manifest       : {m['path']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 1: ingest, validate and snapshot data")
    ap.add_argument("--config", default=None)
    ap.add_argument("--as-of", default=None, help="YYYY-MM-DD (default: last complete month-end)")
    ap.add_argument("--all-months", action="store_true", help="one snapshot per month-end from replay start")
    ap.add_argument("--seed-cache", default=None, help="copy cached raw files from this folder first")
    ap.add_argument("--force", action="store_true", help="replace an existing snapshot whose content changed")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    t0 = time.time()

    if args.seed_cache:
        res = seed_cache(Path(args.seed_cache), resolve(cfg.data.raw_dir), raw_file_names(cfg))
        print(f"=== Seed cache from {args.seed_cache} ===")
        print(res["status"].value_counts().to_string())
        print("files:", ", ".join(res["file"]))
        print()

    try:
        ms = run_ingest(cfg, args.as_of, args.all_months, args.force)
    except DataValidationError as e:
        print("\n=== Validation report ===")
        print(report_table(e.checks))
        print(f"\n{e}")
        return 1
    except SnapshotExistsError as e:
        print(f"\nSTOPPED: {e}")
        return 1
    if args.all_months:
        idx = pd.read_csv(resolve(cfg.data.snapshot_dir) / "index.csv")
        print(f"\nSnapshots: {len(ms)} written/verified; index has {len(idx)} rows; status counts "
              f"{idx['status'].value_counts().to_dict()}")
    print(f"\nFinished in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
