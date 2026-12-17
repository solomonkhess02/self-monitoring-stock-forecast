"""Stage 0: the synthetic market is deterministic, matches the cache schema, and defects really appear."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import ROOT
from src.synthetic import DEFECTS, generate_market, inject_defects, write_raw

# The schema of the real cached files (checked against data/raw/AAPL.parquet and
# data/raw/fred_VIXCLS.parquet). Hard-coded so the test also runs in CI with no real data.
PRICE_COLUMNS = {"close": "float64", "volume": "int64"}
FRED_COLUMNS = {"date": "datetime64[ns]", "value": "float64"}


def _schema(df: pd.DataFrame) -> dict[str, str]:
    return {c: str(t) for c, t in df.dtypes.items()}


def test_synthetic_deterministic(market: dict) -> None:
    again = generate_market()
    for t, df in market["prices"].items():
        pd.testing.assert_frame_equal(df, again["prices"][t])
    for sid, df in market["fred"].items():
        pd.testing.assert_frame_equal(df, again["fred"][sid])
    other = generate_market(seed=7)
    assert not market["prices"]["T05"]["close"].equals(other["prices"]["T05"]["close"])


def test_synthetic_schema_matches_cache(market: dict, tmp_path: Path) -> None:
    write_raw(market, tmp_path)
    p = pd.read_parquet(tmp_path / "T03.parquet")
    f = pd.read_parquet(tmp_path / "fred_VIXCLS.parquet")
    assert _schema(p) == PRICE_COLUMNS
    assert p.index.name == "date" and str(p.index.dtype) == "datetime64[ns]"
    assert _schema(f) == FRED_COLUMNS
    assert (tmp_path / "SPY.parquet").exists()

    # If the real cache is present (on the laptop, not in CI), compare with it directly.
    real_p, real_f = ROOT / "data/raw/AAPL.parquet", ROOT / "data/raw/fred_VIXCLS.parquet"
    if real_p.exists() and real_f.exists():
        rp, rf = pd.read_parquet(real_p), pd.read_parquet(real_f)
        assert _schema(rp) == _schema(p) and rp.index.name == p.index.name
        assert _schema(rf) == _schema(f)


def test_synthetic_basic_shape(market: dict) -> None:
    prices = market["prices"]
    assert len(prices) == 13                                   # 12 stocks + SPY
    assert all((df["close"] > 0).all() for df in prices.values())
    assert prices["T00"].index.min() > prices["T01"].index.min()   # T00 lists late
    assert set(market["fred"]) == {"DGS10", "T10Y2Y", "VIXCLS", "BAA10Y"}


def test_regime_shift_moves_macro() -> None:
    m = generate_market(regime_shift_at="2016-01-01")
    vix = m["fred"]["VIXCLS"].set_index("date")["value"]
    assert vix["2016-03":].mean() - vix[:"2015-12"].mean() > 8   # planted jump is +12


@pytest.mark.parametrize("defect", DEFECTS)
def test_inject_defects(market: dict, defect: str) -> None:
    bad = inject_defects(market, [defect], ticker="T01")
    clean_df, bad_df = market["prices"]["T01"], bad["prices"]["T01"]
    if defect == "duplicate_rows":
        assert bad_df.index.duplicated().sum() == 3
    elif defect == "negative_price":
        assert (bad_df["close"] <= 0).sum() == 1
    elif defect == "long_gap":
        assert len(clean_df) - len(bad_df) == 10
    elif defect == "stale_prices":
        runs = bad_df["close"].diff().eq(0).astype(int)
        assert runs.groupby((runs == 0).cumsum()).sum().max() >= 7   # 8 equal closes = 7 zero diffs
    elif defect == "macro_out_of_range":
        assert bad["fred"]["VIXCLS"]["value"].max() == 250.0
    elif defect == "missing_column":
        assert "volume" not in bad_df.columns
    # The original must be untouched (inject_defects works on a copy).
    assert not clean_df.index.duplicated().any() and (clean_df["close"] > 0).all()
    assert "volume" in clean_df.columns and len(clean_df) == len(market["prices"]["T02"])
    assert market["fred"]["VIXCLS"]["value"].max() < 100


def test_inject_unknown_defect_raises(market: dict) -> None:
    with pytest.raises(ValueError, match="unknown defects"):
        inject_defects(market, ["alien_invasion"])
