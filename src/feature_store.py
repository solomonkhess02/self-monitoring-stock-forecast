"""Stage 2 - Point-in-time feature store: one parquet per month-end for features, and
separately for labels.

    data/features/
      features/<t>.parquet   rows (date=t, ticker): 17 features, raw_* copies, as_of, provenance
      labels/<t>.parquet     rows (date=t, ticker): fwd_ret, spy_fwd_ret, label, label_known_at (= t+1)
      index.csv              one row per file: rows, tickers, NaN share, content hash, source snapshot

Why features and labels live apart: the features for t exist at t, the label for t only
exists one month later. Readers ask read_labels(known_by=t) and can never get a label that
was not yet known at t.

Modes:
  backfill    all months from the LATEST snapshot in one vectorised pass (fast)
  live t      month t from SNAPSHOT t only, plus the label of the previous month (now known)
  verify      rebuild sample months from their OWN snapshot and compare with the stored files.
              Identical results prove the fast backfill is point-in-time correct.

CLI:  python -m src.feature_store [--backfill] [--as-of YYYY-MM-DD] [--no-verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, Config, load_config, resolve, setup_logging
from src.dataset import Dataset, from_snapshot
from src.features import MACRO, RAW_TECHNICAL, TECHNICAL, build_features
from src.ingest import month_end_dates
from src.labels import build_labels
from src.snapshot import content_hash, load_snapshot

META = ["snapshot_as_of", "snapshot_hash", "feature_version"]
MODEL_FEATURES = TECHNICAL + MACRO
KINDS = ("features", "labels")


# ---------------------------------------------------------------------------
# Versioning helpers
# ---------------------------------------------------------------------------
def feature_version(cfg: Config) -> str:
    """SHA-256 of the feature code + the settings that shape it. Changes when the definition changes."""
    code = "".join((ROOT / "src" / f).read_text(encoding="utf-8").replace("\r\n", "\n")
                   for f in ("dataset.py", "features.py", "labels.py"))
    settings = {"features": cfg.features.model_dump(mode="json"), "tickers": cfg.data.tickers,
                "benchmark": cfg.data.benchmark, "fred_series": cfg.data.fred_series,
                "macro_lag_days": cfg.data.macro_lag_days, "horizon": cfg.splits.horizon_months}
    return hashlib.sha256((code + json.dumps(settings, sort_keys=True)).encode()).hexdigest()


def data_hash(df: pd.DataFrame) -> str:
    """Content hash of the data columns only (not of where they came from)."""
    return content_hash(df.drop(columns=[c for c in META if c in df.columns]))


# ---------------------------------------------------------------------------
# Computing
# ---------------------------------------------------------------------------
def dataset_month_ends(ds: Dataset) -> pd.DatetimeIndex:
    """Month-ends available in a dataset. A snapshot's as_of IS a month-end even when the
    month's last business day was a market holiday (e.g. 2024-03-28 before Good Friday)."""
    me = month_end_dates(ds.calendar)
    if ds.as_of is not None and len(ds.calendar) and ds.calendar[-1] == ds.as_of and ds.as_of not in me:
        me = me.append(pd.DatetimeIndex([ds.as_of])).rename("date")
    return me


def months_to_build(ds: Dataset, cfg: Config) -> pd.DatetimeIndex:
    """From the first month a stock can be seasoned (data start + min history) to the dataset's end."""
    first = ds.calendar[0] + pd.DateOffset(months=cfg.features.min_history_months)
    me = dataset_month_ends(ds)
    return me[me >= first]


def compute(ds: Dataset, cfg: Config, months) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features for `months`, and the labels of those months that the dataset already knows."""
    months = pd.DatetimeIndex(months)
    feats = build_features(ds, months, cfg)
    labels = build_labels(ds.prices, ds.spy, dataset_month_ends(ds), cfg.splits.horizon_months)
    labels = labels.merge(feats[["date", "ticker"]], on=["date", "ticker"])  # universe rows only
    return feats, labels


# ---------------------------------------------------------------------------
# Writing / reading
# ---------------------------------------------------------------------------
def _path(store: Path, kind: str, date) -> Path:
    return store / kind / f"{pd.Timestamp(date).date()}.parquet"


def write_month(store: Path, kind: str, df: pd.DataFrame, ds: Dataset, version: str) -> dict:
    df = df.copy()
    df["snapshot_as_of"] = ds.as_of
    df["snapshot_hash"] = ds.snapshot_hash
    df["feature_version"] = version
    date = df["date"].iloc[0]
    path = _path(store, kind, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    row = {"kind": kind, "date": str(pd.Timestamp(date).date()), "rows": len(df),
           "tickers": int(df["ticker"].nunique()), "content_hash": data_hash(df),
           "snapshot_as_of": str(pd.Timestamp(ds.as_of).date()) if ds.as_of is not None else "",
           "feature_version": version}
    if kind == "features":
        row["nan_share"] = round(float(df[MODEL_FEATURES].isna().to_numpy().mean()), 5)
    return row


def write_frames(store: Path, feats: pd.DataFrame, labels: pd.DataFrame, ds: Dataset, cfg: Config,
                 feature_months=None, label_months=None) -> list[dict]:
    version = feature_version(cfg)
    rows = []
    for kind, df, keep in (("features", feats, feature_months), ("labels", labels, label_months)):
        for d, part in df.groupby("date", sort=True):
            if keep is None or d in set(pd.DatetimeIndex(keep)):
                rows.append(write_month(store, kind, part.reset_index(drop=True), ds, version))
    _update_index(store, rows)
    return rows


def _update_index(store: Path, rows: list[dict]) -> None:
    p = store / "index.csv"
    new = pd.DataFrame(rows)
    if p.exists() and len(new):
        old = pd.read_csv(p)
        keys = set(zip(new["kind"], new["date"], strict=True))
        old = old[[(k, d) not in keys for k, d in zip(old["kind"], old["date"], strict=True)]]
        new = pd.concat([old, new], ignore_index=True)
    if len(new):
        new.sort_values(["kind", "date"]).to_csv(p, index=False)


def read_features(store: Path, start=None, end=None) -> pd.DataFrame:
    files = sorted((Path(store) / "features").glob("*.parquet"))
    keep = [f for f in files if (start is None or pd.Timestamp(f.stem) >= pd.Timestamp(start))
            and (end is None or pd.Timestamp(f.stem) <= pd.Timestamp(end))]
    return pd.concat([pd.read_parquet(f) for f in keep], ignore_index=True) if keep else pd.DataFrame()


def read_labels(store: Path, known_by=None) -> pd.DataFrame:
    """Labels known by `known_by` (label_known_at <= known_by). known_by=None returns all."""
    files = sorted((Path(store) / "labels").glob("*.parquet"))
    if known_by is not None:  # a label for month d is known at the next month-end > d, so skip d >= known_by
        files = [f for f in files if pd.Timestamp(f.stem) < pd.Timestamp(known_by)]
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    if known_by is not None and len(df):
        df = df[df["label_known_at"] <= pd.Timestamp(known_by)].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# The three modes
# ---------------------------------------------------------------------------
def latest_snapshot(snapshot_dir: Path) -> pd.Timestamp:
    found = sorted(p.parent.name for p in Path(snapshot_dir).glob("*/manifest.json"))
    if not found:
        raise FileNotFoundError(f"no snapshots in {snapshot_dir}; run `python tasks.py ingest` first")
    return pd.Timestamp(found[-1])


def backfill(cfg: Config, as_of=None) -> dict:
    snap_dir, store = resolve(cfg.data.snapshot_dir), resolve(cfg.data.features_dir)
    as_of = pd.Timestamp(as_of) if as_of else latest_snapshot(snap_dir)
    ds = from_snapshot(load_snapshot(as_of, snap_dir), cfg)
    months = months_to_build(ds, cfg)
    feats, labels = compute(ds, cfg, months)
    rows = write_frames(store, feats, labels, ds, cfg)
    return {"as_of": as_of, "feats": feats, "labels": labels, "rows": rows}


def build_live(cfg: Config, as_of) -> dict:
    """The monthly production job: features for t and the label for t-1, from snapshot t only."""
    snap_dir, store = resolve(cfg.data.snapshot_dir), resolve(cfg.data.features_dir)
    ds = from_snapshot(load_snapshot(as_of, snap_dir), cfg)
    me = dataset_month_ends(ds)
    t = pd.Timestamp(as_of)
    prev = me[me < t][-1]
    feats, labels = compute(ds, cfg, [prev, t])
    rows = write_frames(store, feats, labels, ds, cfg, feature_months=[t], label_months=[prev])
    return {"as_of": t, "label_month": prev, "feats": feats[feats["date"] == t],
            "labels": labels[labels["date"] == prev], "rows": rows}


def verify(cfg: Config, months) -> pd.DataFrame:
    """Rebuild each month from its OWN snapshot and compare with the stored files."""
    snap_dir, store = resolve(cfg.data.snapshot_dir), resolve(cfg.data.features_dir)
    out = []
    for t in pd.DatetimeIndex(months):
        ds = from_snapshot(load_snapshot(t, snap_dir), cfg)
        me = dataset_month_ends(ds)
        prev = me[me < t][-1]
        feats, labels = compute(ds, cfg, [prev, t])
        for kind, mine, d in (("features", feats[feats["date"] == t], t),
                              ("labels", labels[labels["date"] == prev], prev)):
            stored = pd.read_parquet(_path(store, kind, d)).drop(columns=META)
            mine = mine.reset_index(drop=True)
            num = [c for c in mine.columns if pd.api.types.is_float_dtype(mine[c])]
            same_shape = mine.shape == stored.shape and (mine["ticker"].values == stored["ticker"].values).all()
            diff = (float(np.nanmax(np.abs(mine[num].to_numpy() - stored[num].to_numpy()), initial=0.0))
                    if same_shape else float("inf"))
            out.append({"snapshot": str(t.date()), "file": f"{kind}/{pd.Timestamp(d).date()}",
                        "rows": len(mine), "max_abs_diff": diff,
                        "identical": same_shape and data_hash(mine) == data_hash(stored)})
    return pd.DataFrame(out)


def default_verify_months(snapshot_dir: Path) -> list[pd.Timestamp]:
    """Every January snapshot, March 2020 (COVID crash), and the last two snapshots."""
    snaps = sorted(pd.Timestamp(p.parent.name) for p in Path(snapshot_dir).glob("*/manifest.json"))
    pick = {s for s in snaps if s.month == 1} | {s for s in snaps if s.to_period("M") == pd.Period("2020-03")}
    return sorted(pick | set(snaps[-2:]))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _summary(feats: pd.DataFrame, labels: pd.DataFrame) -> None:
    per = feats.groupby("date")["ticker"].size()
    print("=== Feature store (backfill) ===")
    print(f"feature months : {feats['date'].nunique()} ({feats['date'].min().date()} -> {feats['date'].max().date()})")
    lo, hi = labels["date"].min().date(), labels["date"].max().date()
    print(f"label months   : {labels['date'].nunique()} ({lo} -> {hi})")
    print(f"rows           : {len(feats):,} feature rows, {len(labels):,} label rows")
    print(f"stocks / month : min {per.min()} ({per.idxmin().date()}), max {per.max()} ({per.idxmax().date()})")
    print("\nNaN share per model feature (all months):")
    nan = feats[MODEL_FEATURES].isna().mean()
    print("  " + ", ".join(f"{k} {v:.3f}" for k, v in nan.items()))
    print(f"\nranked technicals range: {feats[TECHNICAL].min().min():.3f} .. {feats[TECHNICAL].max().max():.3f}")
    d = labels["label"].describe(percentiles=[0.1, 0.5, 0.9])
    print("label = next-month return minus SPY's: "
          f"mean {d['mean']:+.4f}, std {d['std']:.4f}, p10 {d['10%']:+.4f}, p50 {d['50%']:+.4f}, p90 {d['90%']:+.4f}")
    print(f"provenance: max(feature_asof - as_of) = {(feats['feature_asof'] - feats['as_of']).max()}, "
          f"max(macro_asof) < as_of on every row: {(feats['macro_asof'] < feats['as_of']).all()}")
    raw_ok = all(c in feats.columns for c in RAW_TECHNICAL)
    print(f"raw_* copies kept for explanations: {raw_ok}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 2: point-in-time feature store")
    ap.add_argument("--config", default=None)
    ap.add_argument("--as-of", default=None, help="live mode: build month t from snapshot t")
    ap.add_argument("--backfill", action="store_true", help="build every month from the latest snapshot")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    t0 = time.time()

    if args.as_of and not args.backfill:
        r = build_live(cfg, args.as_of)
        f, lab = r["feats"], r["labels"]
        print(f"=== Live build from snapshot {r['as_of'].date()} ===")
        print(f"features/{r['as_of'].date()}.parquet : {len(f)} stocks, NaN share "
              f"{f[MODEL_FEATURES].isna().to_numpy().mean():.4f}")
        print(f"labels/{r['label_month'].date()}.parquet   : {len(lab)} labels (known at "
              f"{lab['label_known_at'].max().date()}), mean label {lab['label'].mean():+.4f}")
        print(f"no label yet for {r['as_of'].date()}: it becomes known at the next month-end")
    else:
        r = backfill(cfg, args.as_of)
        _summary(r["feats"], r["labels"])
        print(f"\nbackfill built from snapshot {r['as_of'].date()} in {time.time() - t0:.1f}s")
        if not args.no_verify:
            t1 = time.time()
            v = verify(cfg, default_verify_months(resolve(cfg.data.snapshot_dir)))
            print("\n=== Truncation check on REAL snapshots: rebuild from each month's own snapshot ===")
            print(v.to_string(index=False))
            print(f"\nall identical: {bool(v['identical'].all())}  ({len(v)} files, {time.time() - t1:.1f}s)")
            if not v["identical"].all():
                return 1
    print(f"\nFinished in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
