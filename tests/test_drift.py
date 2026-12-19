"""Stage 4: drift statistics (pure functions, no data needed)."""
from __future__ import annotations

import numpy as np

from src.drift import ks, macro_drift, numeric_drift, psi, psi_band, psi_from_shares


def test_psi_basics(cfg) -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 20_000)
    assert psi(ref, ref) < 1e-9                                          # identical -> 0
    assert psi(ref, rng.normal(0, 1, 20_000)) < 0.01                     # same distribution, big sample
    shifted = psi(ref, rng.normal(1, 1, 2_000))
    assert shifted > cfg.monitoring.psi_major and psi_band(shifted, cfg) == "major"   # 1-std shift
    # hand-computed on 3 bins: (0.5-0.2)ln(0.5/0.2) + (0.3-0.3)ln1 + (0.2-0.5)ln(0.2/0.5)
    expected = 0.3 * np.log(2.5) + (-0.3) * np.log(0.4)
    assert abs(psi_from_shares([0.2, 0.3, 0.5], [0.5, 0.3, 0.2]) - expected) < 1e-12
    # an empty current bin is floored at 1e-4, so PSI stays finite
    v = psi_from_shares([0.5, 0.5], [1.0, 0.0])
    assert np.isfinite(v) and v > 1
    assert np.isnan(psi([], [1.0, 2.0])) and psi_band(float("nan"), cfg) == "n/a"


def test_psi_noise_floor_depends_on_sample_size() -> None:
    """Why macro (12 values) uses KS, not PSI: same distribution, small sample -> PSI looks like drift."""
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 5_000)
    small = np.mean([psi(ref, rng.normal(0, 1, 12)) for _ in range(200)])
    large = np.mean([psi(ref, rng.normal(0, 1, 100)) for _ in range(200)])
    assert small > 0.25           # n = 12: "major" with no drift at all
    assert large < 0.15           # n = 100: near (bins - 1) / n ~ 0.09


def test_ks_and_macro_rule(cfg) -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 80)
    stat, p = ks(ref, ref + 0.0)
    assert stat == 0 and p == 1
    moved = macro_drift(ref, rng.normal(3, 1, 12), cfg)
    assert moved["band"] == "major" and moved["ks_p"] < cfg.monitoring.ks_alpha and moved["z"] > 2
    same = macro_drift(ref, ref[:12], cfg)
    assert same["band"] == "stable"
    assert macro_drift([1.0], ref[:12], cfg)["band"] == "n/a"           # no training spread to compare with
    # A level that has wandered (12 similar values) but stays inside the training range:
    # KS calls it different (the 12 values bunch together), the z rule does not -> stable.
    parked = macro_drift(ref, np.full(12, 1.5) + rng.normal(0, 0.05, 12), cfg)
    assert parked["ks_changed"] and parked["band"] == "stable" and 1 < parked["z"] < 2
    d = numeric_drift(ref, rng.normal(3, 1, 100), cfg)
    assert d["band"] == "major" and d["ks_changed"]
