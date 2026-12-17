"""Stage 1: snapshot hashes are stable and sensitive; objects are deduplicated and tamper-proof."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_checks import overall_status, run_checks
from src.ingest import RawData, cut_as_of, load_raw, month_end_dates, run_ingest
from src.snapshot import (
    SnapshotExistsError,
    SnapshotIntegrityError,
    content_hash,
    load_snapshot,
    write_snapshot,
)
from tests.conftest import synth_env

AS_OF = pd.Timestamp("2018-06-29")


@pytest.fixture()
def env(tmp_path: Path, market: dict):
    cfg = synth_env(tmp_path, market)
    raw = load_raw(cfg, download=False)
    return cfg, raw, cut_as_of(raw, AS_OF, cfg.data.macro_lag_days)


def _write(cut: RawData, cfg, folder: Path, as_of=AS_OF, **kw) -> dict:
    checks = run_checks(cut, cfg)
    return write_snapshot(cut, as_of, folder, checks, overall_status(checks), "cfg", **kw)


def test_snapshot_hash_stable(env, tmp_path: Path) -> None:
    cfg, _, cut = env
    a = _write(cut, cfg, tmp_path / "A")
    b = _write(cut, cfg, tmp_path / "B")
    shuffled = RawData(cut.prices.sample(frac=1, random_state=1), cut.macro.sample(frac=1, random_state=2),
                       cut.calendar, cut.benchmark, [], dict(cut.stats))
    c = _write(shuffled, cfg, tmp_path / "C")
    assert a["content_hash"] == b["content_hash"] == c["content_hash"]
    assert len(a["content_hash"]) == 64
    again = _write(cut, cfg, tmp_path / "A")                         # same folder, same data
    assert again["content_hash"] == a["content_hash"] and again["objects_written"] == 0


def test_snapshot_hash_sensitive(env, tmp_path: Path) -> None:
    cfg, _, cut = env
    h = _write(cut, cfg, tmp_path / "A")["content_hash"]
    prices = cut.prices.copy()
    prices.loc[prices.index[100], "close"] *= 1.0001                 # one price, 0.01% different
    changed = RawData(prices, cut.macro, cut.calendar, cut.benchmark, [], dict(cut.stats))
    assert _write(changed, cfg, tmp_path / "B")["content_hash"] != h
    assert content_hash(prices) != content_hash(cut.prices)


def test_manifest_and_roundtrip(env, tmp_path: Path) -> None:
    cfg, _, cut = env
    m = _write(cut, cfg, tmp_path / "S")
    assert m["as_of"] == "2018-06-29" and m["status"] == "pass"
    assert m["tables"]["prices"]["rows"] == len(cut.prices)
    assert m["tables"]["prices"]["n_keys"] == 13 and m["tables"]["macro"]["n_keys"] == 4
    assert m["tables"]["prices"]["date_max"] == "2018-06-29"
    assert sum(p["rows"] for p in m["partitions"]) == len(cut.prices) + len(cut.macro)
    assert {c["rule"] for c in m["checks"]} >= {"required_columns", "enough_stocks"}

    snap = load_snapshot(AS_OF, tmp_path / "S")
    exp_p = cut.prices.sort_values(["date", "ticker"]).reset_index(drop=True)
    exp_m = cut.macro.sort_values(["date", "series"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(snap.prices, exp_p)
    pd.testing.assert_frame_equal(snap.macro, exp_m)


def test_objects_deduplicated(env, tmp_path: Path) -> None:
    cfg, raw, cut = env
    july = month_end_dates(raw.calendar)[month_end_dates(raw.calendar) > AS_OF][0]
    m1 = _write(cut, cfg, tmp_path / "S")
    m2 = _write(cut_as_of(raw, july, 1), cfg, tmp_path / "S", as_of=july)
    shas = lambda m, t: {p["sha256"] for p in m["partitions"] if p["table"] == t}  # noqa: E731
    assert len(shas(m2, "prices") - shas(m1, "prices")) == 1         # only July's prices are new
    # macro: June becomes complete (its last day is now public) + July's partial month
    assert len(shas(m2, "macro") - shas(m1, "macro")) == 2
    assert m2["objects_written"] == 3
    assert len(list((tmp_path / "S" / "objects").glob("*.parquet"))) == m1["objects_written"] + 3


def test_tampered_object_detected(env, tmp_path: Path) -> None:
    cfg, _, cut = env
    m = _write(cut, cfg, tmp_path / "S")
    target = next(p for p in m["partitions"] if p["table"] == "prices" and p["month"] == "2017-03")
    path = tmp_path / "S" / "objects" / f"{target['sha256']}.parquet"
    df = pd.read_parquet(path)
    df.loc[0, "close"] = df.loc[0, "close"] * 2                      # someone edits a past price
    df.to_parquet(path, index=False)
    with pytest.raises(SnapshotIntegrityError, match="2017-03"):
        load_snapshot(AS_OF, tmp_path / "S")
    path.unlink()
    with pytest.raises(SnapshotIntegrityError, match="object missing"):
        load_snapshot(AS_OF, tmp_path / "S")


def test_snapshot_immutable(env, tmp_path: Path) -> None:
    cfg, _, cut = env
    _write(cut, cfg, tmp_path / "S")
    prices = cut.prices.copy()
    prices.loc[prices.index[5], "close"] += 1
    changed = RawData(prices, cut.macro, cut.calendar, cut.benchmark, [], dict(cut.stats))
    with pytest.raises(SnapshotExistsError, match="immutable"):
        _write(changed, cfg, tmp_path / "S")
    assert _write(changed, cfg, tmp_path / "S", force=True)["content_hash"] != content_hash(cut.prices)


def test_all_months_end_to_end(tmp_path: Path, market: dict) -> None:
    cfg = synth_env(tmp_path, market)
    ms = run_ingest(cfg, all_months=True, verbose=False)
    idx = pd.read_csv(Path(cfg.data.snapshot_dir) / "index.csv")
    assert len(ms) == len(idx) > 12
    assert idx["as_of"].iloc[0] == "2018-01-31" and (idx["status"] == "pass").all()
    assert idx["content_hash"].is_unique                             # every month adds data
