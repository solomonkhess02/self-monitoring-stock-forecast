"""Stage 1: seeding the cache, loading, month-ends and the point-in-time cut."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest
from pandas.tseries.offsets import BDay

import src.ingest as ingest
from src.ingest import cut_as_of, last_complete_month_end, load_raw, run_ingest, seed_cache
from tests.conftest import synth_env


def _digest(folder: Path) -> dict[str, tuple[str, int]]:
    return {p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
            for p in sorted(folder.iterdir())}


def test_seed_cache_copies_only_named_files(tmp_path: Path, market: dict) -> None:
    from src.synthetic import write_raw
    src = write_raw(market, tmp_path / "old_project_raw")
    (src / "unrelated.txt").write_text("not ours")
    before = _digest(src)

    dst = tmp_path / "raw"
    dst.mkdir()
    (dst / "T01.parquet").write_bytes(b"existing file")           # must not be overwritten
    names = ["T00.parquet", "T01.parquet", "SPY.parquet", "fred_VIXCLS.parquet", "NOPE.parquet"]
    res = seed_cache(src, dst, names).set_index("file")["status"]

    assert res.to_dict() == {"T00.parquet": "copied", "T01.parquet": "already present",
                             "SPY.parquet": "copied", "fred_VIXCLS.parquet": "copied",
                             "NOPE.parquet": "not in source"}
    assert sorted(p.name for p in dst.iterdir()) == ["SPY.parquet", "T00.parquet", "T01.parquet",
                                                    "fred_VIXCLS.parquet"]
    assert (dst / "T01.parquet").read_bytes() == b"existing file"
    assert _digest(src) == before                                   # source byte-identical, untouched


def test_no_download_when_cached(tmp_path: Path, market: dict, monkeypatch) -> None:
    cfg = synth_env(tmp_path, market)

    def boom(*a, **k):
        raise AssertionError("tried to use the internet")
    monkeypatch.setattr(ingest, "_download_batch", boom)
    monkeypatch.setattr(ingest, "_fetch_fred_csv", boom)
    manifests = run_ingest(cfg, verbose=False)
    assert len(manifests) == 1 and manifests[0]["status"] == "pass"


def test_load_raw_schema(tmp_path: Path, market: dict) -> None:
    raw = load_raw(synth_env(tmp_path, market), download=False)
    assert list(raw.prices.columns) == ["date", "ticker", "close", "volume"]
    assert {c: str(t) for c, t in raw.prices.dtypes.items()} == {
        "date": "datetime64[ns]", "ticker": "object", "close": "float64", "volume": "int64"}
    assert list(raw.macro.columns) == ["date", "series", "value"]
    assert set(raw.macro["series"]) == {"dgs10", "term_spread", "vix", "credit_spread"}
    assert raw.macro["value"].notna().all()                        # FRED blank rows dropped...
    blank = raw.stats["fred_blank_rows_dropped"]
    assert sum(blank.values()) == sum(int(df["value"].isna().sum()) for df in market["fred"].values())
    assert raw.problems == []
    assert raw.calendar.equals(pd.DatetimeIndex(market["prices"]["SPY"].index, name="date"))


@pytest.mark.parametrize("end, expected", [
    ("2020-03-13", "2020-02-28"),   # data stops mid-March -> March is incomplete
    ("2020-03-31", "2020-03-31"),   # data ends on March's last business day -> March counts
])
def test_last_complete_month_end(end: str, expected: str) -> None:
    cal = pd.bdate_range("2020-01-01", end)
    assert last_complete_month_end(cal) == pd.Timestamp(expected)


def test_cut_as_of_point_in_time(tmp_path: Path, market: dict) -> None:
    cfg = synth_env(tmp_path, market)
    raw = load_raw(cfg, download=False)
    t = pd.Timestamp("2016-06-30")
    cut = cut_as_of(raw, t, macro_lag_days=1)
    assert cut.prices["date"].max() == t                            # the close of t is known at t
    assert (cut.prices["date"] <= t).all() and cut.calendar.max() == t
    # FRED value dated t is published on t + 1 business day -> NOT in the snapshot at t.
    assert cut.macro["date"].max() <= t - BDay(1)
    assert not (cut.macro["date"] == t).any()
    assert (raw.macro["date"] == t).any()                           # ...although it exists in the raw cache
