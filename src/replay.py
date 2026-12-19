"""Stage 5 - Replay: does WHEN you retrain matter?

The months 2018-01 .. 2026-11 are replayed one month-end t at a time, as if live, under each policy:
    A   never retrain                      the first model runs for the whole period
    B   retrain every 12 months            (retrain.schedule_months)
    C   retrain when the monitor signals   drift trigger or IC trigger, at most once per cooldown
    B*  every 12 months, ALWAYS switch     reference: no promotion gate (= the Stage 3 walk-forward)

One month t, for one policy (everything uses information known at t only):
    1. monitor the current champion at t                    (Stage 4 monitor_month)
    2. decide whether to retrain                            (policy rule)
    3. if so, train a challenger at t (Stage 3 train_round on labels known at t) and apply the
       PROMOTION RULE: on the challenger's validation months where BOTH models are out-of-sample,
       promote if  mean IC(challenger) - mean IC(champion) >= promotion.min_ic_margin
    4. score month t with the champion -> long the top decile, short the bottom decile
       net return = gross - turnover * bps_per_side

The P&L and IC of month t use the label of month t, which only becomes known at t+1: they are the
OUTCOME of the month's decisions, never an input to them.

CLI:  python -m src.replay [--through YYYY-MM-DD] [--no-mlflow] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, Config, config_hash, load_config, setup_logging
from src.feature_store import MODEL_FEATURES
from src.metrics import ic_summary, rank_ic_by_month
from src.monitor import (
    Deployed,
    Reference,
    build_reference,
    from_round,
    ic_table,
    monitor_month,
    predict,
    retrain_signals,
)
from src.train import RoundResult, load_store, train_round

REPORT_DIR = ROOT / "reports" / "replay"


@dataclass(frozen=True)
class Policy:
    name: str
    label: str
    rule: str            # "never" | "schedule" | "triggered"
    gate: bool = True    # apply the promotion rule (False = always switch to the challenger)


def default_policies(cfg: Config) -> list[Policy]:
    r = cfg.retrain
    return [Policy("A", "never retrain", "never"),
            Policy("B", f"every {r.schedule_months} months", "schedule"),
            Policy("C", f"on monitor signal, cooldown {r.cooldown_months}m", "triggered"),
            Policy("B*", f"every {r.schedule_months} months, always switch (reference)", "schedule", gate=False)]


# ---------------------------------------------------------------------------
# Shared caches: a training round at t, or a champion's forecasts, do not depend on the policy
# ---------------------------------------------------------------------------
@dataclass
class Champion:
    dep: Deployed
    ref: Reference
    preds: pd.DataFrame          # forecasts for every month from its decision date (row-wise point-in-time)
    ics: pd.DataFrame            # monthly IC + known_at (monitor_month only reads known_at <= t)
    rows: dict = field(default_factory=dict)   # t -> (monitor row, checks)


class Cache:
    def __init__(self, cfg: Config, feats: pd.DataFrame, labels: pd.DataFrame, end: pd.Timestamp):
        self.cfg, self.feats, self.labels, self.end = cfg, feats, labels, end
        self.rounds: dict[pd.Timestamp, RoundResult] = {}
        self.champions: dict[pd.Timestamp, Champion] = {}
        self.train_seconds = 0.0

    def round(self, t: pd.Timestamp) -> RoundResult:
        if t not in self.rounds:
            t0 = time.time()
            known = self.labels[self.labels["label_known_at"] <= t]           # labels known at t only
            self.rounds[t] = train_round(self.cfg, t, self.feats[self.feats["date"] <= t], known, None,
                                         kind="replay", log=False)
            self.train_seconds += time.time() - t0
        return self.rounds[t]

    def champion(self, t: pd.Timestamp) -> Champion:
        if t not in self.champions:
            dep = from_round(self.round(t))
            preds = predict(dep, self.feats, self.end)
            self.champions[t] = Champion(dep, build_reference(dep, self.feats, self.cfg), preds,
                                         ic_table(preds, self.labels))
        return self.champions[t]

    def monitor(self, ch: Champion, t: pd.Timestamp) -> tuple[dict, list]:
        if t not in ch.rows:
            row, _, checks = monitor_month(t, ch.dep, ch.ref, self.feats, self.labels, self.cfg, ch.preds, ch.ics)
            ch.rows[t] = (row, checks)
        return ch.rows[t]


# ---------------------------------------------------------------------------
# Promotion rule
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


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------
def decile_weights(fc: pd.DataFrame, n_buckets: int) -> pd.Series:
    """Equal-weight long the top bucket (+1 in total), short the bottom bucket (-1 in total)."""
    f = fc.dropna(subset=["pred"]).sort_values("ticker")
    if len(f) < n_buckets:
        return pd.Series(dtype=float)
    b = pd.qcut(f["pred"].rank(method="first"), n_buckets, labels=False).to_numpy()
    long, short = f["ticker"].to_numpy()[b == n_buckets - 1], f["ticker"].to_numpy()[b == 0]
    return pd.concat([pd.Series(1 / len(long), index=long), pd.Series(-1 / len(short), index=short)]).sort_index()


def portfolio_month(w: pd.Series, w_prev: pd.Series, label: pd.Series, bps: float) -> dict:
    """Gross = mean label of the longs - mean label of the shorts; cost = turnover * bps."""
    idx = w.index.union(w_prev.index)
    turnover = float((w.reindex(idx, fill_value=0) - w_prev.reindex(idx, fill_value=0)).abs().sum())
    lab = label.reindex(w.index)
    longs, shorts = lab[w > 0].dropna(), lab[w < 0].dropna()
    gross = float(longs.mean() - shorts.mean()) if len(longs) and len(shorts) else np.nan
    cost = turnover * bps / 1e4
    return {"n_long": int((w > 0).sum()), "n_short": int((w < 0).sum()), "gross": gross, "turnover": turnover,
            "cost": cost, "net": gross - cost if not np.isnan(gross) else np.nan}


# ---------------------------------------------------------------------------
# The replay
# ---------------------------------------------------------------------------
def _months_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    return (b.to_period("M") - a.to_period("M")).n


def replay_policy(pol: Policy, months: list[pd.Timestamp], cache: Cache) -> tuple[pd.DataFrame, pd.DataFrame]:
    cfg, feats, labels = cache.cfg, cache.feats, cache.labels
    t0 = months[0]
    champ = cache.champion(t0)
    hist = [cache.monitor(champ, t0)[0]]          # monitor rows since this champion was deployed
    last_attempt, w_prev = t0, pd.Series(dtype=float)
    rows, decisions = [], []
    lab_by_month = {d: g.set_index("ticker")["label"] for d, g in labels.groupby("date")}
    for t in months:
        retrained = promoted = False
        reason = ""
        if t != t0:
            row, _ = cache.monitor(champ, t)
            hist.append(row)
        sig = retrain_signals(pd.DataFrame(hist), cfg).iloc[-1]
        since = _months_between(last_attempt, t)
        if t != t0:
            if pol.rule == "schedule" and since >= cfg.retrain.schedule_months:
                reason = "schedule"
            elif pol.rule == "triggered" and bool(sig["retrain_signal"]) and since >= cfg.retrain.cooldown_months:
                reason = "+".join(n for n, f in (("drift", sig["drift_trigger"]), ("ic", sig["ic_trigger"])) if f)
        if reason:
            retrained, last_attempt = True, t
            rnd = cache.round(t)
            dec = promotion_decision(champ.dep, rnd, feats, labels[labels["label_known_at"] <= t], cfg)
            promoted = dec["promote"] if pol.gate else True
            decisions.append({"policy": pol.name, "date": t, "reason": reason, "months_since_last": since,
                              "champion": champ.dep.model_type, "champion_since": champ.dep.decision_date,
                              "challenger": rnd.selected, **{k: v for k, v in dec.items() if k != "promote"},
                              "rule_says_promote": dec["promote"], "promoted": promoted})
            if promoted:
                champ = cache.champion(t)
                hist = [cache.monitor(champ, t)[0]]
        cur_row, checks = cache.monitor(champ, t)
        critical = cur_row["dq_status"] == "critical"
        if critical:
            w, ic = w_prev, np.nan                  # do not score: hold last month's book
        else:
            fc = champ.preds[champ.preds["date"] == t]
            w = decile_weights(fc, cfg.costs.n_buckets)
            ic_s = rank_ic_by_month(fc.merge(labels[["date", "ticker", "label"]], on=["date", "ticker"]))
            ic = float(ic_s.iloc[0]) if len(ic_s) else np.nan
        pnl = portfolio_month(w, w_prev, lab_by_month.get(t, pd.Series(dtype=float)), cfg.costs.bps_per_side)
        rows.append({"policy": pol.name, "date": t, "champion": champ.dep.model_type,
                     "champion_since": champ.dep.decision_date, "retrained": retrained, "promoted": promoted,
                     "reason": reason, "n_macro_major": int(sig["n_macro_major"]),
                     f"ic_{cfg.retrain.ic_window}": sig[f"ic_{cfg.retrain.ic_window}"],
                     "drift_trigger": bool(sig["drift_trigger"]), "ic_trigger": bool(sig["ic_trigger"]),
                     "signal": bool(sig["retrain_signal"]), "dq_status": cur_row["dq_status"], "ic": ic,
                     "long": ",".join(w[w > 0].index), "short": ",".join(w[w < 0].index), **pnl})
        w_prev = w
    return pd.DataFrame(rows), pd.DataFrame(decisions)


@dataclass
class ReplayResult:
    months: pd.DataFrame
    decisions: pd.DataFrame
    summary: pd.DataFrame
    paired: pd.DataFrame
    policies: list[Policy]
    n_rounds: int
    train_seconds: float
    out_dir: Path | None = None
    run_id: str | None = None


def run_replay(cfg: Config, feats: pd.DataFrame, labels: pd.DataFrame, policies: list[Policy] | None = None,
               through=None) -> ReplayResult:
    policies = policies or default_policies(cfg)
    end = pd.Timestamp(through) if through is not None else feats["date"].max()
    if cfg.replay.last_month and through is None:
        end = min(end, pd.Period(cfg.replay.last_month, freq="M").to_timestamp(how="end").normalize())
    first = pd.Period(cfg.replay.first_month, freq="M")
    months = sorted(d for d in feats["date"].unique() if d.to_period("M") >= first and d <= end)
    cache = Cache(cfg, feats, labels, pd.Timestamp(months[-1]))
    out_m, out_d = [], []
    for pol in policies:
        m, d = replay_policy(pol, months, cache)
        out_m.append(m)
        out_d.append(d)
    months_df = pd.concat(out_m, ignore_index=True)
    dec = pd.concat([d for d in out_d if len(d)], ignore_index=True) if any(len(d) for d in out_d) else pd.DataFrame()
    return ReplayResult(months_df, dec, summarize(months_df, dec, policies, cache), paired_tests(months_df, policies),
                        policies, len(cache.rounds), cache.train_seconds)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def paired_t(x: pd.Series, y: pd.Series) -> dict:
    """Paired test on aligned monthly values: d = x - y, t = mean(d) / (std(d) / sqrt(n))."""
    d = (x - y).dropna()
    n = len(d)
    mean = float(d.mean()) if n else np.nan
    std = float(d.std(ddof=1)) if n > 1 else np.nan
    t = mean / (std / np.sqrt(n)) if n > 1 and std > 0 else np.nan
    return {"mean_diff": mean, "std_diff": std, "t": float(t), "n": n,
            "share_x_better": float((d > 0).mean()) if n else np.nan}


PAIRS = [("C", "B"), ("C", "A"), ("B", "A"), ("B", "B*")]


def paired_tests(months: pd.DataFrame, policies: list[Policy]) -> pd.DataFrame:
    names = {p.name for p in policies}
    rows = []
    for a, b in PAIRS:
        if a in names and b in names:
            x = months[months["policy"] == a].set_index("date")
            y = months[months["policy"] == b].set_index("date")
            for metric in ("net", "ic"):
                rows.append({"pair": f"{a} - {b}", "metric": metric, **paired_t(x[metric], y[metric])})
    return pd.DataFrame(rows)


def max_drawdown(cum: pd.Series) -> float:
    return float((cum - cum.cummax()).min()) if len(cum) else np.nan


def summarize(months: pd.DataFrame, decisions: pd.DataFrame, policies: list[Policy], cache: Cache) -> pd.DataFrame:
    rows = []
    for p in policies:
        m = months[(months["policy"] == p.name)]
        pnl = m.dropna(subset=["net"])
        ic = ic_summary(m.set_index("date")["ic"])
        d = decisions[decisions["policy"] == p.name] if len(decisions) else decisions
        ann, vol = 12 * pnl["net"].mean(), np.sqrt(12) * pnl["net"].std(ddof=1)
        rows.append({"policy": p.name, "rule": p.label, "pnl_months": len(pnl), "mean_ic": ic["mean"],
                     "ic_tstat": ic["tstat"], "gross_mo": pnl["gross"].mean(), "net_mo": pnl["net"].mean(),
                     "net_tstat": ic_summary(pnl["net"])["tstat"], "best_mo": pnl["net"].max(),
                     "net_ann": ann, "vol_ann": vol, "sharpe": ann / vol if vol > 0 else np.nan,
                     "max_dd": max_drawdown(pnl["net"].cumsum()), "turnover_mo": pnl["turnover"].mean(),
                     "cost_ann": 12 * pnl["cost"].mean(), "retrains": len(d),
                     "promotions": int(d["promoted"].sum()) if len(d) else 0,
                     "rounds_trained": 1 + len(d)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "B*": "#8c8c8c"}


def plot(res: ReplayResult, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, s) = plt.subplots(2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.1],
                                                                                    "hspace": 0.12})
    for ax in (a, s):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9)
    a.grid(axis="y", color=GRID, linewidth=0.8)
    a.set_axisbelow(True)
    a.axhline(0, color=AXIS, linewidth=1)
    names = [p.name for p in res.policies]
    for p in res.policies:
        m = res.months[(res.months["policy"] == p.name)].dropna(subset=["net"])
        cum = 100 * m["net"].cumsum()
        ref = p.name == "B*"
        a.plot(m["date"], cum, color=COLORS.get(p.name, INK2), linewidth=1.5 if ref else 2,
               linestyle="--" if ref else "-", label=f"{p.name}: {p.label}")
        a.annotate(f"{p.name} {cum.iloc[-1]:+.1f}%", xy=(m["date"].iloc[-1], cum.iloc[-1]), xytext=(6, 0),
                   textcoords="offset points", fontsize=9, color=INK, va="center")
    a.set_ylabel("cumulative net return, % (sum of months)", fontsize=9, color=INK2)
    a.set_title("Long-short top vs bottom decile, after 10 bps per side", loc="left", fontsize=10, color=INK)
    a.legend(loc="upper left", fontsize=8, frameon=False, labelcolor=INK2)

    for i, n in enumerate(names):
        d = res.decisions[res.decisions["policy"] == n] if len(res.decisions) else res.decisions
        y = len(names) - 1 - i
        s.axhline(y, color=GRID, linewidth=0.8, zorder=0)
        if len(d):
            kept, prom = d[~d["promoted"]], d[d["promoted"]]
            s.scatter(kept["date"], np.full(len(kept), y), s=50, facecolors="white",
                      edgecolors=COLORS.get(n, INK2), linewidths=1.8, zorder=3)
            s.scatter(prom["date"], np.full(len(prom), y), s=50, color=COLORS.get(n, INK2),
                      edgecolors="white", linewidths=1.5, zorder=4)
    s.set_yticks(range(len(names)))
    s.set_yticklabels(list(reversed(names)))
    s.set_ylim(-0.7, len(names) - 0.3)
    s.set_title("Retrains: ○ challenger rejected  ● promoted", loc="left", fontsize=10, color=INK)
    fig.suptitle("Replay 2018-2026: when to retrain", x=0.065, ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_outputs(res: ReplayResult, out_dir: Path, cfg: Config) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = lambda df: df.assign(**{c: df[c].dt.date for c in df.columns  # noqa: E731
                                  if pd.api.types.is_datetime64_any_dtype(df[c])})
    fmt(res.months).to_csv(out_dir / "months.csv", index=False, float_format="%.6g")
    fmt(res.decisions).to_csv(out_dir / "decisions.csv", index=False, float_format="%.6g")
    res.summary.to_csv(out_dir / "summary.csv", index=False, float_format="%.6g")
    res.paired.to_csv(out_dir / "paired.csv", index=False, float_format="%.6g")
    m = res.months
    meta = {"months": f"{m['date'].min().date()}..{m['date'].max().date()}",
            "pnl_months": int(m.dropna(subset=["net"]).groupby("policy").size().max()),
            "policies": {p.name: p.label for p in res.policies}, "training_rounds": res.n_rounds,
            "config_hash": config_hash(cfg), "retrain": cfg.retrain.model_dump(),
            "promotion": cfg.promotion.model_dump(), "costs": cfg.costs.model_dump(),
            "macro_z_major": cfg.monitoring.macro_z_major}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    plot(res, out_dir / "replay.png")
    res.out_dir = out_dir
    return out_dir


def log_to_mlflow(res: ReplayResult, cfg: Config) -> str:
    """Parent run (kind=replay) + one child per policy with per-month metrics. The registry is NOT touched."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.entities import Metric

    from src.tracking import git_commit, setup_mlflow
    setup_mlflow(cfg)
    m = res.months
    span = f"{m['date'].min().date()}..{m['date'].max().date()}"
    client = MlflowClient()
    with mlflow.start_run(run_name=f"replay {span}") as parent:
        mlflow.set_tags({"kind": "replay", "config_hash": config_hash(cfg), **git_commit()})
        mlflow.log_params({"months": span, "schedule_months": cfg.retrain.schedule_months,
                           "cooldown_months": cfg.retrain.cooldown_months, "min_ic_margin": cfg.promotion.min_ic_margin,
                           "bps_per_side": cfg.costs.bps_per_side, "macro_z_major": cfg.monitoring.macro_z_major,
                           "training_rounds": res.n_rounds})
        for p in res.policies:
            with mlflow.start_run(run_name=f"policy {p.name}: {p.label}", nested=True) as child:
                mlflow.set_tags({"kind": "replay_policy", "policy": p.name, "rule": p.rule, "gate": str(p.gate)})
                pm = m[m["policy"] == p.name].reset_index(drop=True)
                cum = pm["net"].fillna(0).cumsum()
                batch = []
                for i, r in pm.iterrows():
                    ts = int(pd.Timestamp(r["date"]).timestamp() * 1000)
                    for k, v in (("net", r["net"]), ("cum_net", cum[i]), ("ic", r["ic"]),
                                 ("turnover", r["turnover"]), ("retrained", float(r["retrained"]))):
                        if pd.notna(v):
                            batch.append(Metric(k, float(v), ts, int(i)))
                for j in range(0, len(batch), 900):
                    client.log_batch(child.info.run_id, metrics=batch[j:j + 900])
                srow = res.summary[res.summary["policy"] == p.name].iloc[0]
                keys = ("mean_ic", "ic_tstat", "net_ann", "net_tstat", "sharpe", "max_dd", "turnover_mo", "retrains",
                        "promotions")
                mlflow.log_metrics({k: float(srow[k]) for k in keys if pd.notna(srow[k])})
        for _, r in res.paired.iterrows():
            key = f"t_{r['pair'].replace(' - ', '_minus_').replace('*', 'star')}_{r['metric']}"
            if pd.notna(r["t"]):
                mlflow.log_metric(key, float(r["t"]))
        if res.out_dir is not None:
            mlflow.log_artifacts(str(res.out_dir), artifact_path="replay")
        res.run_id = parent.info.run_id
    return res.run_id


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def print_report(res: ReplayResult) -> None:
    s = res.summary.copy()
    pct = ["gross_mo", "net_mo", "best_mo", "net_ann", "vol_ann", "max_dd", "cost_ann"]
    for c in pct:
        s[c] = s[c].map(lambda v: f"{100 * v:+.2f}%")
    s["mean_ic"] = s["mean_ic"].map(lambda v: f"{v:+.4f}")
    for c in ("ic_tstat", "net_tstat", "sharpe"):
        s[c] = s[c].map(lambda v: f"{v:+.2f}")
    s["turnover_mo"] = s["turnover_mo"].map(lambda v: f"{v:.2f}")
    print(f"\n=== Summary ({int(res.summary['pnl_months'].max())} months with known outcomes) ===")
    print(s.drop(columns=["pnl_months"]).to_string(index=False))
    p = res.paired.copy()
    for c in ("mean_diff", "std_diff"):
        p[c] = [f"{100 * v:+.3f}%" if m == "net" else f"{v:+.4f}" for v, m in zip(p[c], p["metric"], strict=True)]
    p["t"] = p["t"].map(lambda v: f"{v:+.2f}")
    p["share_x_better"] = p["share_x_better"].map(lambda v: f"{v:.0%}")
    print("\n=== Paired tests (monthly differences; |t| > 2 ~ unlikely to be luck) ===")
    print(p.to_string(index=False))
    if len(res.decisions):
        d = res.decisions.copy()
        d["date"] = d["date"].dt.date
        d["champion_since"] = d["champion_since"].dt.date
        for c in ("challenger_ic", "champion_ic", "diff"):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:+.4f}")
        print("\n=== Retrain decisions ===")
        print(d[["policy", "date", "reason", "champion", "champion_since", "challenger", "n_compared",
                 "challenger_ic", "champion_ic", "diff", "promoted"]].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 5: replay retraining policies A / B / C")
    ap.add_argument("--config", default=None)
    ap.add_argument("--through", default=None, help="last month to replay (default: newest feature month)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    t0 = time.time()
    feats, labels = load_store(cfg)
    res = run_replay(cfg, feats, labels, through=args.through)
    write_outputs(res, Path(args.out) if args.out else REPORT_DIR, cfg)
    if not args.no_mlflow:
        log_to_mlflow(res, cfg)
    print_report(res)
    print(f"\ntraining rounds: {res.n_rounds} ({res.train_seconds:.0f}s, shared by all policies)")
    print(f"files: {res.out_dir}")
    if res.run_id:
        print(f"MLflow run {res.run_id} (kind=replay, one child per policy)")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
