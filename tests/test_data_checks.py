"""Stage 1: each validation rule catches its defect; critical failures stop the pipeline."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.data_checks import RULES, DataValidationError, run_checks
from src.ingest import cut_as_of, last_complete_month_end, load_raw, run_ingest
from src.synthetic import inject_defects
from tests.conftest import synth_env

DEFECT_TO_RULE = {
    "missing_column": "required_columns",
    "duplicate_rows": "no_duplicates",
    "negative_price": "prices_positive",
    "long_gap": "no_long_gaps",
    "stale_prices": "no_stale_prices",
    "macro_out_of_range": "macro_in_range",
}


def _checks(tmp_path: Path, market: dict, overrides: dict | None = None) -> dict:
    cfg = synth_env(tmp_path, market, overrides)
    raw = load_raw(cfg, download=False)
    cut = cut_as_of(raw, last_complete_month_end(raw.calendar), cfg.data.macro_lag_days)
    return {c.rule: c for c in run_checks(cut, cfg)}


def test_clean_data_passes_all_rules(tmp_path: Path, market: dict) -> None:
    res = _checks(tmp_path, market)
    assert set(res) == set(RULES) and len(res) == 7
    assert all(c.passed for c in res.values()), {r: c.detail for r, c in res.items() if not c.passed}


@pytest.mark.parametrize("defect, rule", DEFECT_TO_RULE.items())
def test_each_defect_caught(tmp_path: Path, market: dict, defect: str, rule: str) -> None:
    res = _checks(tmp_path, inject_defects(market, [defect], ticker="T01"))
    failed = {r for r, c in res.items() if not c.passed}
    assert failed == {rule}, f"{defect}: expected only {rule} to fail, got {failed}"
    assert res[rule].n_bad >= 1 and res[rule].examples


def test_enough_stocks_caught(tmp_path: Path, market: dict) -> None:
    # T00 lists a year late, so the first year has 11 stocks: a minimum of 12 must fail.
    res = _checks(tmp_path, market, {"data_checks": {"min_stocks_per_date": 12}})
    assert not res["enough_stocks"].passed and res["enough_stocks"].n_bad > 200
    assert all(c.passed for r, c in res.items() if r != "enough_stocks")


def test_critical_failure_stops_pipeline(tmp_path: Path, market: dict) -> None:
    cfg = synth_env(tmp_path, inject_defects(market, ["negative_price"]))
    with pytest.raises(DataValidationError, match="PIPELINE STOPPED: critical check 'prices_positive'"):
        run_ingest(cfg, verbose=False)
    snap_dir = Path(cfg.data.snapshot_dir)
    assert not list(snap_dir.glob("*/manifest.json"))               # nothing written


def test_warning_does_not_stop(tmp_path: Path, market: dict) -> None:
    cfg = synth_env(tmp_path, inject_defects(market, ["stale_prices"]))
    (m,) = run_ingest(cfg, verbose=False)
    assert m["status"] == "warn"
    assert [c["rule"] for c in m["checks"] if not c["passed"]] == ["no_stale_prices"]
    assert Path(m["path"]).exists()


def test_stopped_ticker_flagged(tmp_path: Path, market: dict) -> None:
    m = dict(market, prices=dict(market["prices"]))
    m["prices"]["T03"] = market["prices"]["T03"].iloc[:-30]        # feed stopped 30 days early
    res = _checks(tmp_path, m)
    assert not res["no_long_gaps"].passed
    assert any("T03: no price for the last" in e for e in res["no_long_gaps"].examples)
