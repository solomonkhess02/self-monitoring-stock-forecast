"""Stage 1 - Data validation: 7 named rules, each with a pass/fail result.

Why named rules instead of a few asserts?
  * The report says WHICH rule failed and shows examples, so the on-call person knows
    where to look ("T01 2016-01-20 close=-1.0"), not just "data bad".
  * Each rule has a severity from the config:
        critical -> the pipeline STOPS (training on broken data is worse than not training)
        warning  -> logged in the snapshot manifest, the pipeline continues
  * The results are saved inside every snapshot, so Stage 4 can report data quality per month.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from src.config import Config

if TYPE_CHECKING:
    from src.ingest import RawData

MAX_EXAMPLES = 5


@dataclass
class CheckResult:
    rule: str
    severity: str           # "critical" | "warning"
    passed: bool
    n_bad: int
    detail: str
    examples: list[str] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.passed:
            return "PASS"
        return "FAIL" if self.severity == "critical" else "WARN"

    def to_dict(self) -> dict:
        return asdict(self)


class DataValidationError(RuntimeError):
    """A critical check failed: the pipeline must stop. .checks holds the full report."""

    def __init__(self, message: str, checks: list[CheckResult] | None = None):
        super().__init__(message)
        self.checks = checks or []


def _d(x) -> str:
    return str(pd.Timestamp(x).date())


# ---------------------------------------------------------------------------
# The rules. Each takes the (already cut) RawData and the config; returns (passed, n_bad, detail, examples).
# ---------------------------------------------------------------------------
def required_columns(raw: RawData, cfg: Config):
    probs = list(raw.problems)
    if len(raw.calendar) == 0:
        probs.append(f"benchmark {raw.benchmark} has no prices")
    found = set(raw.macro["series"].unique())
    for sid, name in cfg.data.fred_series.items():
        already = any(p.startswith(f"FRED {sid}:") for p in probs)
        if name not in found and not already:
            probs.append(f"FRED {sid}: no observations")
    return (not probs, len(probs),
            "all files and columns present" if not probs else f"{len(probs)} schema problem(s)", probs)


def no_duplicates(raw: RawData, cfg: Config):
    dp = raw.prices[raw.prices.duplicated(["date", "ticker"], keep="first")]
    dm = raw.macro[raw.macro.duplicated(["date", "series"], keep="first")]
    ex = [f"{r.ticker} {_d(r.date)}" for r in dp.head(MAX_EXAMPLES).itertuples()]
    ex += [f"{r.series} {_d(r.date)}" for r in dm.head(MAX_EXAMPLES - len(ex)).itertuples()]
    n = len(dp) + len(dm)
    return n == 0, n, f"{len(dp)} duplicate (date, ticker) and {len(dm)} duplicate (date, series) rows", ex


def prices_positive(raw: RawData, cfg: Config):
    p = raw.prices
    bad_close = p["close"].isna() | (p["close"] <= 0)
    bad_vol = p["volume"] < 0
    bad = p[bad_close | bad_vol]
    zero_vol = int((p["volume"] == 0).sum())
    ex = [f"{r.ticker} {_d(r.date)} close={r.close} volume={r.volume}"
          for r in bad.head(MAX_EXAMPLES).itertuples()]
    detail = (f"{int(bad_close.sum())} close <= 0 or missing, {int(bad_vol.sum())} volume < 0 "
              f"(zero-volume days, allowed: {zero_vol})")
    return len(bad) == 0, len(bad), detail, ex


def no_long_gaps(raw: RawData, cfg: Config):
    """Missing trading days in a row, measured on the benchmark calendar, inside each
    stock's own history (before its first price it simply was not listed), plus the
    days between its last price and the end of the calendar (a feed that stopped)."""
    limit = cfg.data_checks.max_gap_days
    cal = raw.calendar
    if len(cal) == 0:
        return False, 0, "no benchmark calendar to measure gaps on", []
    p = raw.prices[raw.prices["ticker"] != raw.benchmark][["ticker", "date"]].drop_duplicates()
    p = p.assign(pos=cal.get_indexer(p["date"])).query("pos >= 0").sort_values(["ticker", "pos"])
    gap_before = p.groupby("ticker")["pos"].diff() - 1           # missing days before this row
    p = p.assign(gap=gap_before)
    internal = p[p["gap"] > limit]
    last = p.groupby("ticker").agg(last_pos=("pos", "max"), last_date=("date", "max"))
    last["tail_gap"] = len(cal) - 1 - last["last_pos"]
    stopped = last[last["tail_gap"] > limit]
    ex = [f"{r.ticker}: {int(r.gap)} trading days missing before {_d(r.date)}"
          for r in internal.head(MAX_EXAMPLES).itertuples()]
    ex += [f"{t}: no price for the last {int(r.tail_gap)} trading days (last {_d(r.last_date)})"
           for t, r in stopped.head(MAX_EXAMPLES - len(ex)).iterrows()]
    worst = int(max(p["gap"].max() if len(p) else 0, last["tail_gap"].max() if len(last) else 0) or 0)
    n = len(internal) + len(stopped)
    return n == 0, n, f"{n} gap(s) longer than {limit} trading days (longest {worst})", ex


def no_stale_prices(raw: RawData, cfg: Config):
    """Runs of identical closes. A real large-cap stock almost never closes at exactly the
    same price 5 days in a row; a run like that usually means a frozen data feed."""
    limit = cfg.data_checks.stale_run_days
    p = raw.prices[["ticker", "date", "close"]].sort_values(["ticker", "date"])
    same = (p["close"] == p["close"].shift()) & (p["ticker"] == p["ticker"].shift())
    run_id = (~same).cumsum()                                   # a new id whenever the close changes
    runs = p.assign(run=run_id).groupby("run").agg(
        ticker=("ticker", "first"), start=("date", "first"), close=("close", "first"),
        length=("close", "size"))
    bad = runs[runs["length"] >= limit].sort_values("length", ascending=False)
    ex = [f"{r.ticker}: {r.length} days at {r.close:.4f} from {_d(r.start)}"
          for r in bad.head(MAX_EXAMPLES).itertuples()]
    longest = int(runs["length"].max()) if len(runs) else 0
    return (len(bad) == 0, len(bad),
            f"{len(bad)} run(s) of {limit}+ identical closes (longest run {longest})", ex)


def macro_in_range(raw: RawData, cfg: Config):
    m = raw.macro
    bad_parts = []
    for name, (lo, hi) in cfg.data_checks.macro_ranges.items():
        s = m[m["series"] == name]
        bad_parts.append(s[(s["value"] < lo) | (s["value"] > hi)])
    bad = pd.concat(bad_parts) if bad_parts else m.iloc[0:0]
    ex = [f"{r.series} {_d(r.date)} = {r.value}" for r in bad.head(MAX_EXAMPLES).itertuples()]
    ranges = ", ".join(f"{k} {v[0]}..{v[1]}" for k, v in cfg.data_checks.macro_ranges.items())
    return len(bad) == 0, len(bad), f"{len(bad)} value(s) outside [{ranges}]", ex


def enough_stocks(raw: RawData, cfg: Config):
    need = cfg.data_checks.min_stocks_per_date
    cal = raw.calendar[raw.calendar >= pd.Timestamp(cfg.data.start)]
    if len(cal) == 0:
        return False, 0, "no benchmark calendar", []
    p = raw.prices[(raw.prices["ticker"] != raw.benchmark) & raw.prices["close"].notna()]
    counts = p.drop_duplicates(["date", "ticker"]).groupby("date")["ticker"].size().reindex(cal, fill_value=0)
    bad = counts[counts < need]
    ex = [f"{_d(d)}: {n} stocks" for d, n in bad.head(MAX_EXAMPLES).items()]
    return (len(bad) == 0, len(bad),
            f"stocks per trading day: min {int(counts.min())} ({_d(counts.idxmin())}), "
            f"max {int(counts.max())}; need >= {need}", ex)


RULES: dict[str, Callable] = {
    "required_columns": required_columns,
    "no_duplicates": no_duplicates,
    "prices_positive": prices_positive,
    "no_long_gaps": no_long_gaps,
    "no_stale_prices": no_stale_prices,
    "macro_in_range": macro_in_range,
    "enough_stocks": enough_stocks,
}


# ---------------------------------------------------------------------------
# Running, reporting, enforcing
# ---------------------------------------------------------------------------
def run_checks(raw: RawData, cfg: Config) -> list[CheckResult]:
    out = []
    for name, fn in RULES.items():
        passed, n_bad, detail, ex = fn(raw, cfg)
        out.append(CheckResult(name, cfg.data_checks.severity[name], bool(passed), int(n_bad), detail,
                               [str(e) for e in ex[:MAX_EXAMPLES]]))
    return out


def overall_status(checks: list[CheckResult]) -> str:
    if any(c.status == "FAIL" for c in checks):
        return "fail"
    return "warn" if any(c.status == "WARN" for c in checks) else "pass"


def enforce(checks: list[CheckResult]) -> None:
    """Raise DataValidationError if any CRITICAL rule failed."""
    failed = [c for c in checks if c.status == "FAIL"]
    if failed:
        lines = [f"PIPELINE STOPPED: critical check '{c.rule}' failed: {c.n_bad} bad, {c.detail}"
                 + (f"; e.g. {c.examples[0]}" if c.examples else "") for c in failed]
        raise DataValidationError("\n".join(lines), checks)


def report_table(checks: list[CheckResult]) -> str:
    """Plain-text table: rule | severity | status | bad | detail (+ first example)."""
    rows = [(c.rule, c.severity, c.status, str(c.n_bad),
             c.detail + (f"  e.g. {c.examples[0]}" if c.examples and not c.passed else ""))
            for c in checks]
    head = ("rule", "severity", "status", "bad", "detail")
    w = [max(len(r[i]) for r in rows + [head]) for i in range(4)]
    fmt = lambda r: " | ".join(r[i].ljust(w[i]) for i in range(4)) + " | " + r[4]  # noqa: E731
    sep = "-+-".join("-" * x for x in w) + "-+-" + "-" * 40
    n_ok = sum(c.passed for c in checks)
    summary = f"Overall: {overall_status(checks).upper()}  ({n_ok}/{len(checks)} rules passed)"
    return "\n".join([fmt(head), sep] + [fmt(r) for r in rows]) + "\n\n" + summary
