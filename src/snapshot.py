"""Stage 1 - Snapshot versioning with a content-addressed store (git / DVC in miniature).

    data/snapshots/
      objects/<sha256>.parquet   one per (table, month); the file NAME is the hash of its DATA
      2026-11-30/manifest.json   a snapshot = the list of objects it is made of + one content_hash
      index.csv                  one row per snapshot

Why content-addressed?
  * Dedup: January 2018's prices are identical in every snapshot after January 2018,
    so they are stored once. ~107 monthly snapshots cost about as much disk as one.
  * Immutability: an object is never edited. If a re-download changes old prices (Yahoo
    re-adjusts history for dividends), the changed months become NEW objects; old
    snapshots still point at the old ones and stay exactly reproducible.
  * Integrity: reading an object re-computes its hash. An edited or corrupted file no
    longer matches its own name, and load_snapshot() refuses it.

Two hashes:
  partition hash = SHA-256 of the DATA (rows sorted, fixed column order, raw values),
                   not of the parquet bytes, so a pyarrow upgrade cannot change it.
  content_hash   = SHA-256 of the sorted lines "table|month|partition_hash".
                   Same data -> same hash. One changed price anywhere -> a new hash.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.data_checks import CheckResult
    from src.ingest import RawData

SCHEMA_VERSION = 1
TABLES = {
    "prices": {"columns": ["date", "ticker", "close", "volume"], "key": "ticker"},
    "macro": {"columns": ["date", "series", "value"], "key": "series"},
}


class SnapshotIntegrityError(RuntimeError):
    """An object is missing or its data no longer matches its hash."""


class SnapshotExistsError(RuntimeError):
    """A snapshot for this as_of already exists with DIFFERENT content (snapshots are immutable)."""


@dataclass
class Snapshot:
    as_of: pd.Timestamp
    prices: pd.DataFrame
    macro: pd.DataFrame
    manifest: dict


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------
def content_hash(df: pd.DataFrame) -> str:
    """SHA-256 of a DataFrame's DATA: independent of row order and of the file format."""
    cols = list(df.columns)
    d = df.sort_values(cols, kind="mergesort", na_position="last").reset_index(drop=True)
    h = hashlib.sha256()
    for c in cols:
        s = d[c]
        h.update(f"{c}|{s.dtype}|".encode())
        if pd.api.types.is_datetime64_any_dtype(s):
            h.update(s.to_numpy("datetime64[ns]").view("<i8").tobytes())
        elif pd.api.types.is_float_dtype(s):
            a = s.to_numpy("float64", copy=True)
            a[np.isnan(a)] = np.nan          # one canonical NaN bit pattern
            h.update(a.astype("<f8").tobytes())
        elif pd.api.types.is_integer_dtype(s):
            h.update(s.to_numpy("int64").astype("<i8").tobytes())
        else:                                 # strings: unit-separator joined
            h.update("\x1f".join(map(str, s.tolist())).encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def _combine(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)  # a crash can never leave a half-written file under the real name


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------
def _partitions(df: pd.DataFrame, table: str) -> list[tuple[str, pd.DataFrame]]:
    cols = TABLES[table]["columns"]
    df = df[cols]
    month = df["date"].dt.to_period("M").astype(str)
    return [(m, part.reset_index(drop=True)) for m, part in df.groupby(month, sort=True)]


def write_snapshot(cut: RawData, as_of, snapshot_dir: Path, checks: list[CheckResult], status: str,
                   cfg_hash: str, force: bool = False) -> dict:
    """Store the cut data as objects + manifest. Returns the manifest (plus a few run fields)."""
    as_of = pd.Timestamp(as_of)
    snapshot_dir = Path(snapshot_dir)
    obj_dir = snapshot_dir / "objects"
    obj_dir.mkdir(parents=True, exist_ok=True)

    partitions, lines, new_objects, tables = [], [], [], {}
    for table, spec in TABLES.items():
        df = getattr(cut, table)
        for month, part in _partitions(df, table):
            sha = content_hash(part)
            path = obj_dir / f"{sha}.parquet"
            if not path.exists():
                new_objects.append((path, part))
            partitions.append({"table": table, "month": month, "rows": len(part), "sha256": sha,
                               "date_min": str(part["date"].min().date()),
                               "date_max": str(part["date"].max().date())})
            lines.append(f"{table}|{month}|{sha}")
        tables[table] = {"rows": len(df), "n_keys": int(df[spec["key"]].nunique()),
                         "date_min": str(df["date"].min().date()) if len(df) else None,
                         "date_max": str(df["date"].max().date()) if len(df) else None}
    chash = _combine(lines)

    snap_dir = snapshot_dir / str(as_of.date())
    man_path = snap_dir / "manifest.json"
    if man_path.exists():
        old = json.loads(man_path.read_text(encoding="utf-8"))
        if old["content_hash"] == chash:
            # Same as_of, same data: nothing to do. This is the "same input -> same hash" case.
            old.update(objects_written=0, path=str(man_path), reused=True)
            return old
        if not force:
            raise SnapshotExistsError(
                f"snapshot {as_of.date()} exists with content_hash {old['content_hash'][:16]}... but the "
                f"data now hashes to {chash[:16]}... (raw data changed). Snapshots are immutable; "
                f"use --force to replace it.")

    for path, part in new_objects:
        part.to_parquet(path.with_suffix(".parquet.tmp"), index=False)
        os.replace(path.with_suffix(".parquet.tmp"), path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "as_of": str(as_of.date()),
        "content_hash": chash,
        "config_hash": cfg_hash,
        "status": status,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),  # informational, not hashed
        "tables": tables,
        "checks": [c.to_dict() for c in checks],
        "stats": cut.stats,
        "objects_written": len(new_objects),
        "partitions": partitions,
    }
    snap_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(man_path, json.dumps(manifest, indent=1).encode("utf-8"))
    manifest.update(path=str(man_path), reused=False)
    return manifest


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------
def read_manifest(as_of, snapshot_dir: Path) -> dict:
    p = Path(snapshot_dir) / str(pd.Timestamp(as_of).date()) / "manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"no snapshot for {pd.Timestamp(as_of).date()} in {snapshot_dir}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_snapshot(as_of, snapshot_dir: Path, verify: bool = True) -> Snapshot:
    """Rebuild a snapshot's tables from its objects. verify=True re-hashes every object."""
    snapshot_dir = Path(snapshot_dir)
    man = read_manifest(as_of, snapshot_dir)
    parts: dict[str, list[pd.DataFrame]] = {t: [] for t in TABLES}
    lines = []
    for p in man["partitions"]:
        path = snapshot_dir / "objects" / f"{p['sha256']}.parquet"
        if not path.exists():
            raise SnapshotIntegrityError(f"object missing: {path.name} ({p['table']} {p['month']})")
        df = pd.read_parquet(path)
        if verify and content_hash(df) != p["sha256"]:
            raise SnapshotIntegrityError(
                f"object {path.name} ({p['table']} {p['month']}) does not match its hash: it was modified")
        parts[p["table"]].append(df)
        lines.append(f"{p['table']}|{p['month']}|{p['sha256']}")
    if verify and _combine(lines) != man["content_hash"]:
        raise SnapshotIntegrityError("manifest partitions do not match its content_hash")

    out = {}
    for t, spec in TABLES.items():
        cols = spec["columns"]
        df = pd.concat(parts[t], ignore_index=True) if parts[t] else pd.DataFrame(columns=cols)
        out[t] = df.sort_values(["date", spec["key"]], kind="mergesort").reset_index(drop=True)
    return Snapshot(pd.Timestamp(man["as_of"]), out["prices"], out["macro"], man)


def snapshot_index(snapshot_dir: Path) -> pd.DataFrame:
    """Rebuild data/snapshots/index.csv from every manifest (one row per snapshot)."""
    snapshot_dir = Path(snapshot_dir)
    rows = []
    for p in sorted(snapshot_dir.glob("*/manifest.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"as_of": m["as_of"], "status": m["status"], "content_hash": m["content_hash"],
                     "prices_rows": m["tables"]["prices"]["rows"], "tickers": m["tables"]["prices"]["n_keys"],
                     "macro_rows": m["tables"]["macro"]["rows"], "partitions": len(m["partitions"]),
                     "warnings": ",".join(c["rule"] for c in m["checks"] if not c["passed"]),
                     "objects_written": m["objects_written"]})
    idx = pd.DataFrame(rows)
    if len(idx):
        idx.to_csv(snapshot_dir / "index.csv", index=False)
    return idx
