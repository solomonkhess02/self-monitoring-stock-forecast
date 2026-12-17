"""Stage 3 - Which months a training round may learn from, select on, and be graded on.

Adapted from the earlier project's make_fold / check_folds (src/validation.py).

At decision date t (a month-end) the pipeline trains and then forecasts the months from t
until the next retrain. All arithmetic is on monthly periods (integers), never day counts.

    labels known at t : label months q with q + horizon <= t        (months <= t-1)
    final fit         : q <= t - embargo - horizon                   (months <= t-2)
    validation        : the `validation_months` months ending at the final-fit end
    selection fit     : q <= validation_start - embargo - horizon    (a gap before validation)
    test              : feature months in [t, next_t)                (reporting only)

Why an embargo? The training row dated q carries the return of month q+1 as its LABEL,
while the row dated q+1 carries that same return inside its FEATURE mom_1m. Dropping one
month between sets keeps the same piece of information from sitting on both sides.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.config import Config


@dataclass(frozen=True, eq=False)
class RoundSplit:
    decision_date: pd.Timestamp
    sel_fit: pd.DatetimeIndex      # fit used only to score candidates on validation
    val: pd.DatetimeIndex          # model selection window (before the test period)
    final_fit: pd.DatetimeIndex    # train + validation: the model that is actually used
    test: pd.DatetimeIndex         # feature months forecast by this round (graded later)

    def describe(self) -> dict:
        r = lambda ix: f"{ix.min().date()}..{ix.max().date()} ({len(ix)}m)" if len(ix) else "none"  # noqa: E731
        return {"decision_date": str(self.decision_date.date()), "sel_fit": r(self.sel_fit),
                "val": r(self.val), "final_fit": r(self.final_fit), "test": r(self.test)}


def _p(x) -> pd.Period:
    return pd.Timestamp(x).to_period("M")


def make_round(t, label_months, feature_months, cfg: Config, next_t=None) -> RoundSplit:
    """Build the split for decision date t from the label months available in the store."""
    s = cfg.splits
    t = pd.Timestamp(t)
    tp = _p(t)
    lab = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(label_months))))
    lp = lab.to_period("M")
    known = lab[lp + s.horizon_months <= tp]                    # never a label from the future
    kp = known.to_period("M")

    final_last = tp - s.embargo_months - s.horizon_months
    final_fit = known[kp <= final_last]
    val_first = final_last - s.validation_months + 1
    val = known[(kp >= val_first) & (kp <= final_last)]
    sel_last = val_first - s.embargo_months - s.horizon_months
    sel_fit = known[kp <= sel_last]

    fm = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(feature_months))))
    fp = fm.to_period("M")
    end = _p(next_t) if next_t is not None else tp + 1
    test = fm[(fp >= tp) & (fp < end)]

    r = RoundSplit(t, sel_fit, val, final_fit, test)
    check_round(r, cfg)
    return r


def check_round(r: RoundSplit, cfg: Config) -> None:
    """Raise ValueError if the split breaks any timing rule. Runs on every round, not only in tests."""
    s = cfg.splits
    gap = s.embargo_months + s.horizon_months
    tp = _p(r.decision_date)
    name = f"round {r.decision_date.date()}"
    if len(r.sel_fit) < s.min_train_months:
        raise ValueError(f"{name}: selection fit has {len(r.sel_fit)} months < min_train_months {s.min_train_months}")
    if len(r.val) != s.validation_months:
        raise ValueError(f"{name}: validation has {len(r.val)} months, expected {s.validation_months}")
    if (_p(r.val.min()) - _p(r.sel_fit.max())).n < gap:
        raise ValueError(f"{name}: embargo violated between selection fit and validation")
    if set(r.sel_fit) & set(r.val):
        raise ValueError(f"{name}: selection fit and validation overlap")
    if r.final_fit.max() != r.val.max():
        raise ValueError(f"{name}: final fit must end where validation ends")
    if (tp - _p(r.final_fit.max())).n < gap:
        raise ValueError(f"{name}: embargo violated between final fit and the decision date")
    for part, ix in (("selection fit", r.sel_fit), ("validation", r.val), ("final fit", r.final_fit)):
        if len(ix) and (_p(ix.max()) + s.horizon_months > tp):
            raise ValueError(f"{name}: {part} uses a label not yet known at the decision date")
    if len(r.test) and (r.test.min() < r.decision_date or set(r.test) & set(r.final_fit)):
        raise ValueError(f"{name}: test months must start at the decision date and not overlap training")


def walkforward_dates(feature_months, last_label_month, cfg: Config) -> list[pd.Timestamp]:
    """Decision dates: the first feature month >= replay.first_month, then every
    retrain.schedule_months months, as long as at least one test month has a known label."""
    fm = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(feature_months))))
    first = pd.Period(cfg.replay.first_month, freq="M")
    step = cfg.retrain.schedule_months
    by_period = {d.to_period("M"): d for d in fm}
    out, p = [], first
    while p <= _p(last_label_month):
        if p in by_period:
            out.append(by_period[p])
        p += step
    return out
