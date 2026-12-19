"""Stage 5/6 - Promotion: when may a challenger replace the champion?

THE RULE (one implementation, used by the Stage 5 replay and by live training):
    on recent months where BOTH models are out-of-sample,
    promote if  mean rank IC(challenger) - mean rank IC(champion) >= promotion.min_ic_margin
    fewer than promotion.min_eval_months such months -> keep the champion

LIVE (Stage 6): the rule advises, a person confirms.
    `tasks.py train --live`   registers a new @challenger and stores the rule's verdict on it as tags
    `tasks.py promote`        shows the verdict; nothing moves
    `tasks.py promote --yes`  moves @champion. Refused when the verdict is "keep", missing, or was made
                              against a champion that has since been replaced
    `tasks.py promote --version N --yes`   manual override or rollback, recorded as manual
"""
from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from src.config import Config, load_config, setup_logging
from src.feature_store import MODEL_FEATURES
from src.metrics import rank_ic_by_month

if TYPE_CHECKING:
    from src.monitor import Deployed
    from src.train import RoundResult


# ---------------------------------------------------------------------------
# The rule
# ---------------------------------------------------------------------------
def promotion_compare(challenger_ic: pd.Series, champion_ic: pd.Series, champion_train_end, cfg: Config) -> dict:
    """Compare monthly ICs on months where BOTH are out-of-sample (after the champion's training end)."""
    p = cfg.promotion
    common = sorted(set(challenger_ic.dropna().index) & set(champion_ic.dropna().index))
    months = [m for m in common if m > pd.Timestamp(champion_train_end)][-p.eval_months:]
    out = {"n_compared": len(months), "months": f"{months[0].date()}..{months[-1].date()}" if months else ""}
    if len(months) < p.min_eval_months:
        return {**out, "challenger_ic": np.nan, "champion_ic": np.nan, "diff": np.nan, "promote": False,
                "note": f"too few comparable months ({len(months)} < {p.min_eval_months})"}
    ch, cp = float(challenger_ic.loc[months].mean()), float(champion_ic.loc[months].mean())
    diff = ch - cp
    promote = bool(diff >= p.min_ic_margin - 1e-12)
    return {**out, "challenger_ic": ch, "champion_ic": cp, "diff": diff, "promote": promote,
            "note": f"diff {diff:+.4f} {'>=' if promote else '<'} margin {p.min_ic_margin}"}


def promotion_decision(champ: Deployed, rnd: RoundResult, feats: pd.DataFrame, known: pd.DataFrame,
                       cfg: Config) -> dict:
    """Challenger = the round's selected model, judged by its selection-fit forecasts on validation
    (out-of-sample); the champion is scored on the same months with the labels known at t."""
    vp = rnd.val_preds[rnd.selected]
    ch_ic = rank_ic_by_month(vp)
    months = list(ch_ic.index)
    x = feats[feats["date"].isin(months)]
    cp = x[["date", "ticker"]].assign(pred=champ.model.predict(x[MODEL_FEATURES]) if len(x) else [])
    cp_ic = rank_ic_by_month(cp.merge(known[["date", "ticker", "label"]], on=["date", "ticker"]))
    return promotion_compare(ch_ic, cp_ic, champ.train_end, cfg)


def verdict_tags(decision: dict, champion_version: str) -> dict:
    """The rule's verdict as registry tags on the challenger version."""
    return {"verdict": "promote" if decision["promote"] else "keep", "verdict_vs_version": str(champion_version),
            "verdict_note": decision["note"], "verdict_months": decision["months"],
            "verdict_n_months": str(decision["n_compared"])}


# ---------------------------------------------------------------------------
# Live promotion: a person confirms
# ---------------------------------------------------------------------------
def promote(cfg: Config, version: str | None = None, yes: bool = False) -> dict:
    """Show (yes=False) or perform (yes=True) a promotion. Returns {allowed, moved, reason, ...}."""
    from src.registry import get_alias_version, get_version, set_alias, set_version_tags
    from src.tracking import setup_mlflow
    setup_mlflow(cfg)
    champ = get_alias_version(cfg, cfg.mlflow.champion_alias)
    chall = get_alias_version(cfg, cfg.mlflow.challenger_alias)
    out = {"champion": champ.version if champ else None, "target": None, "kind": "manual" if version else "rule",
           "allowed": False, "moved": False}
    if champ is None:
        return {**out, "reason": "there is no champion yet; run `python tasks.py train --live`"}
    target = get_version(cfg, version) if version else chall
    if target is None:
        return {**out, "reason": f"version {version} does not exist" if version else "there is no challenger"}
    out["target"] = target.version
    if str(target.version) == str(champ.version):
        return {**out, "reason": f"version {target.version} is already the champion"}
    if not version:
        t = target.tags
        if "verdict" not in t:
            return {**out, "reason": f"version {target.version} has no verdict from the promotion rule"}
        if t["verdict_vs_version"] != str(champ.version):
            return {**out, "reason": f"outdated verdict: version {target.version} was judged against version "
                                     f"{t['verdict_vs_version']}, but the champion is now version {champ.version}"}
        if t["verdict"] != "promote":
            return {**out, "reason": f"the rule says keep the champion: {t['verdict_note']}"}
        out["reason"] = f"the rule says promote: {t['verdict_note']} over {t['verdict_months']}"
    else:
        out["reason"] = "manual override: the promotion rule was not applied"
    out["allowed"] = True
    if yes:
        set_version_tags(cfg, target.version, {
            "promotion_kind": out["kind"], "promotion_replaced_version": champ.version,
            "promotion_at": datetime.now(UTC).isoformat(timespec="seconds")})
        set_alias(cfg, cfg.mlflow.champion_alias, target.version)
        if chall is not None and str(chall.version) == str(target.version):
            set_alias(cfg, cfg.mlflow.challenger_alias, champ.version)       # the old champion stays one step away
        out["moved"] = True
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6: promote the challenger (the rule advises, you confirm)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--version", default=None, help="manual override or rollback: make this version the champion")
    ap.add_argument("--yes", action="store_true", help="actually move the alias")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    r = promote(cfg, args.version, args.yes)
    from src.registry import alias_table
    print(f"champion: version {r['champion']} | target: version {r['target']} ({r['kind']})")
    print(f"verdict : {r['reason']}")
    if r["moved"]:
        print(f"DONE: @{cfg.mlflow.champion_alias} now points to version {r['target']}. A running API uses it from the "
              "next request; a Docker bundle needs `python tasks.py export`.")
    elif r["allowed"]:
        print("Nothing changed. Add --yes to promote.")
    else:
        print("Nothing changed: not allowed.")
    print(alias_table(cfg).to_string(index=False))
    return 0 if r["allowed"] or not args.yes else 1


if __name__ == "__main__":
    sys.exit(main())
