"""Stage 6 - Batch scoring: one CSV of forecasts for one month, from the current champion.

    python -m src.score [--date 2026-11-30]        default: the newest feature month

Writes reports/forecasts/<date>_v<version>.csv and a .json with the lineage. A stored forecast is a record
of what the model said, so it is never silently replaced: the same content is left alone, different content
(for example after a feature rebuild) needs --force.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.config import load_config, resolve, setup_logging
from src.data_checks import report_table
from src.serving import MonthForecast, Serving, ServingError, default_serving


class ForecastExists(RuntimeError):
    pass


def write_forecast(f: MonthForecast, out_dir: Path, force: bool = False) -> tuple[Path, bool]:
    """Returns (csv path, written?)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{f.month.date()}_v{f.loaded.version}.csv"
    tab = f.table.sort_values(["rank", "ticker"]).assign(date=str(f.month.date()), period=f.period,
                                                         model_version=f.loaded.version)
    text = tab[["date", "ticker", "forecast", "rank", "bucket", "period", "model_version"]].to_csv(
        index=False, lineterminator="\n")
    if path.exists() and not force:
        if path.read_text(encoding="utf-8") == text:
            return path, False
        raise ForecastExists(f"{path.name} already holds DIFFERENT forecasts; use --force to replace them")
    path.write_bytes(text.encode("utf-8"))
    t = f.loaded.tags
    meta = {"date": str(f.month.date()), "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "period": f.period, "n_stocks": len(f.table), "model_version": f.loaded.version,
            "model_type": f.loaded.dep.model_type, "decision_date": str(f.loaded.dep.decision_date.date()),
            **{k: t.get(k) for k in ("train_window", "train_data_hash", "config_hash", "git_commit")},
            "feature_version": f.loaded.dep.feature_version,
            "feature_snapshot_hash": sorted(f.rows["snapshot_hash"].astype(str).unique()),
            "data_quality": f.dq_status, "checks": [{"rule": c.rule, "status": c.status, "detail": c.detail}
                                                    for c in f.checks]}
    path.with_suffix(".json").write_bytes(json.dumps(meta, indent=1).encode("utf-8"))
    return path, True


def main(argv: list[str] | None = None, serving: Serving | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6: batch scoring with the champion")
    ap.add_argument("--config", default=None)
    ap.add_argument("--date", default=None, help="month-end YYYY-MM-DD or month YYYY-MM (default: newest)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", help="replace a stored forecast that differs")
    args = ap.parse_args(argv)
    setup_logging()
    try:
        serving = serving or (Serving(load_config(args.config)) if args.config else default_serving())
        f = serving.forecast(args.date)
        path, written = write_forecast(f, Path(args.out) if args.out else resolve(serving.cfg.serving.forecasts_dir),
                                       args.force)
    except (ServingError, ForecastExists) as e:
        print(f"NOT SCORED: {e}")
        return 1
    d = f.loaded.dep
    print(f"champion: {d.name} | month {f.month.date()} | {len(f.table)} stocks | period: {f.period}")
    if f.period != "live":
        print(f"NOTE: {f.period} month, not a genuine forecast (trained to {d.train_end.date()}, "
              f"deployed {d.decision_date.date()})")
    tab = f.table.sort_values(["rank", "ticker"])
    for side in ("long", "short"):
        s = tab[tab["bucket"] == side]
        print(f"{side:<5}: " + ", ".join(f"{r.ticker} {r.forecast:+.4f}" for r in s.itertuples()))
    print("\n" + report_table(f.checks))
    print(f"\n{'wrote' if written else 'unchanged'}: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
