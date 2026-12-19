"""Stage 6: live promotion. The rule advises, a person confirms. Temporary registry."""
from __future__ import annotations

import pytest

from src.promotion import main as promote_main
from src.promotion import promote
from src.registry import get_alias_version, get_version, set_alias, set_version_tags
from src.train import live, load_store
from tests.conftest import synth_store


@pytest.fixture(scope="module")
def cfg_live(tmp_path_factory, market):
    cfg = synth_store(tmp_path_factory.mktemp("promotion"), market)
    feats, labels = load_store(cfg)
    live(cfg, feats, labels)                    # v1 champion, v2 challenger (no verdict)
    live(cfg, feats, labels)                    # v3 challenger, judged against v1
    return cfg


@pytest.fixture
def cfg(cfg_live):
    """Aliases reset before each test."""
    set_alias(cfg_live, "champion", "1")
    set_alias(cfg_live, "challenger", "3")
    return cfg_live


def _champion(cfg) -> str:
    return str(get_alias_version(cfg, "champion").version)


def _verdict(cfg, verdict: str, vs: str = "1") -> None:
    set_version_tags(cfg, "3", {"verdict": verdict, "verdict_vs_version": vs, "verdict_note": "test",
                                "verdict_months": "m"})


def test_live_round_stores_the_verdict(cfg) -> None:
    t = get_version(cfg, "3").tags
    assert t["verdict_vs_version"] == "1"
    # same decision date: the champion was trained on every validation month, so nothing is comparable
    assert t["verdict"] == "keep" and "too few comparable months (0" in t["verdict_note"]
    assert "verdict" not in get_version(cfg, "2").tags


def test_promote_needs_confirmation_and_swaps_aliases(cfg) -> None:
    _verdict(cfg, "promote")
    r = promote(cfg)
    assert r["allowed"] and not r["moved"] and _champion(cfg) == "1"           # only shown
    r = promote(cfg, yes=True)
    assert r["moved"] and _champion(cfg) == "3"
    assert str(get_alias_version(cfg, "challenger").version) == "1"            # the old champion is kept at hand
    t = get_version(cfg, "3").tags
    assert t["promotion_kind"] == "rule" and t["promotion_replaced_version"] == "1"


def test_promote_refusals(cfg) -> None:
    _verdict(cfg, "keep")
    assert "keep the champion" in promote(cfg, yes=True)["reason"]
    _verdict(cfg, "promote", vs="99")
    assert "outdated" in promote(cfg, yes=True)["reason"]
    set_alias(cfg, "challenger", "2")
    assert "no verdict" in promote(cfg, yes=True)["reason"]
    assert "already the champion" in promote(cfg, version="1", yes=True)["reason"]
    assert "does not exist" in promote(cfg, version="77", yes=True)["reason"]
    assert _champion(cfg) == "1"


def test_manual_override_is_recorded(cfg) -> None:
    _verdict(cfg, "keep")
    assert not promote(cfg, version="2")["moved"] and _champion(cfg) == "1"
    assert promote(cfg, version="2", yes=True)["moved"] and _champion(cfg) == "2"
    assert get_version(cfg, "2").tags["promotion_kind"] == "manual"
    assert promote(cfg, version="1", yes=True)["moved"] and _champion(cfg) == "1"      # rollback


def test_cli_exit_code(cfg, monkeypatch, capsys) -> None:
    monkeypatch.setattr("src.promotion.load_config", lambda _: cfg)
    _verdict(cfg, "keep")
    assert promote_main([]) == 0 and promote_main(["--yes"]) == 1
    assert "Nothing changed" in capsys.readouterr().out and _champion(cfg) == "1"
