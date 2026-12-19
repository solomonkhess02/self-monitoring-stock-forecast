"""Stage 4 - Monitoring a deployed model, one month-end t at a time.

At month t the monitor answers four questions, using ONLY what is known at t:
  1. inputs    - are the model's inputs still distributed like its training data?
                 macro inputs (raw units): |z| of the last 12 month-ends vs training months > 2
                 technical inputs are RANKED each month, so their spread cannot drift; the
                 raw (unranked) values are checked as context only
  2. forecasts - are the forecasts at t distributed like the forecasts on training data? (PSI/KS)
  3. accuracy  - rolling rank IC over the model's live months whose labels are KNOWN at t
                 (label_known_at <= t, i.e. feature months <= t-1). Never a label from the future.
  4. data      - named data-quality rules (critical = do not score this month)

It turns the answers into alerts and two RETRAIN SIGNALS (the cooldown and schedule are Stage 5's job):
  drift trigger: >= retrain.drift_min_features macro inputs with MAJOR drift
  IC trigger   : rolling IC (retrain.ic_window months) < retrain.ic_threshold for
                 retrain.ic_breach_months months in a row

CLI:
    python -m src.monitor --decision 2018-01-31 [--through 2026-11-30]   a walk-forward model, month by month
    python -m src.monitor --alias champion [--as-of 2026-11-30]          the registered champion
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

from src.config import ROOT, Config, config_hash, load_config, resolve, setup_logging
from src.data_checks import CheckResult, overall_status, report_table
from src.drift import macro_drift, numeric_drift
from src.feature_store import MODEL_FEATURES, read_features, read_labels
from src.features import MACRO, RAW_TECHNICAL
from src.metrics import ic_summary, rank_ic_by_month

DQ_SEVERITY = {"features_present": "critical", "feature_version_match": "critical", "enough_stocks": "critical",
               "missing_share": "warning", "macro_fresh": "warning", "snapshot_status": "warning"}
DQ_LEVEL = {"pass": "ok", "warn": "warn", "fail": "critical"}
DQ_CODE = {"ok": 0, "warn": 1, "critical": 2}
REPORT_DIR = ROOT / "reports" / "monitoring"


# ---------------------------------------------------------------------------
# What is being monitored, and what it is compared against
# ---------------------------------------------------------------------------
@dataclass
class Deployed:
    """A model as deployed: the estimator plus when and on what it was trained."""
    name: str                     # human label, e.g. "lightgbm @ 2018-01-31 (walk-forward)"
    slug: str                     # folder-safe label
    model: object
    model_type: str
    decision_date: pd.Timestamp
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    feature_version: str
    source: dict = field(default_factory=dict)   # run ids / registry version, for lineage


@dataclass
class Reference:
    """The training-time picture the monitor compares against (all months <= decision - 2)."""
    months: pd.DatetimeIndex
    macro: pd.DataFrame            # one row per training month: month-end macro values
    raw: pd.DataFrame              # raw technicals, pooled over all training rows
    missing: pd.Series             # NaN share of every model input during training
    preds: np.ndarray              # forecasts on the last pred_ref_months training months


def build_reference(dep: Deployed, feats: pd.DataFrame, cfg: Config) -> Reference:
    if dep.train_end >= dep.decision_date:
        raise ValueError(f"training window ends {dep.train_end.date()}, not before the decision date "
                         f"{dep.decision_date.date()}")
    tr = feats[(feats["date"] >= dep.train_start) & (feats["date"] <= dep.train_end)]
    if tr.empty:
        raise ValueError(f"no feature rows in the training window {dep.train_start.date()}..{dep.train_end.date()}")
    months = pd.DatetimeIndex(sorted(tr["date"].unique()))
    last = tr[tr["date"].isin(months[-cfg.monitoring.pred_ref_months:])]
    return Reference(months=months, macro=tr.groupby("date")[MACRO].first(),
                     raw=tr[RAW_TECHNICAL].reset_index(drop=True), missing=tr[MODEL_FEATURES].isna().mean(),
                     preds=np.asarray(dep.model.predict(last[MODEL_FEATURES]), dtype=float))


def predict(dep: Deployed, feats: pd.DataFrame, end=None) -> pd.DataFrame:
    """Forecasts for every live month (decision date .. end). Each month uses only its own features."""
    live = feats[(feats["date"] >= dep.decision_date) & ((feats["date"] <= pd.Timestamp(end)) if end is not None
                                                          else True)]
    out = live[["date", "ticker"]].copy()
    out["pred"] = dep.model.predict(live[MODEL_FEATURES]) if len(live) else []
    return out.reset_index(drop=True)


def ic_table(preds: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Monthly rank IC of the live forecasts, with the date each month's label became known."""
    m = preds.merge(labels[["date", "ticker", "label"]], on=["date", "ticker"])
    ic = rank_ic_by_month(m)
    known = labels.groupby("date")["label_known_at"].max()
    return pd.DataFrame({"ic": ic, "known_at": known.reindex(ic.index)}).rename_axis("date")


# ---------------------------------------------------------------------------
# Data quality (named rules, same CheckResult as Stage 1)
# ---------------------------------------------------------------------------
def _check(rule: str, passed: bool, n_bad: int, detail: str, examples=()) -> CheckResult:
    return CheckResult(rule, DQ_SEVERITY[rule], bool(passed), int(n_bad), detail, [str(e) for e in examples][:5])


def data_quality(t, cur: pd.DataFrame, ref: Reference, dep: Deployed, cfg: Config,
                 snapshot_dir: Path | None = None) -> list[CheckResult]:
    t = pd.Timestamp(t)
    n = int(cur["ticker"].nunique()) if len(cur) else 0
    out = [_check("features_present", n > 0, 0 if n else 1,
                  f"{n} stocks in the feature file" if n else f"no feature file for {t.date()}")]
    bad_v = sorted({str(v) for v in cur["feature_version"]} - {dep.feature_version}) if n else []
    out.append(_check("feature_version_match", not bad_v, len(bad_v),
                      f"model expects {dep.feature_version[:12]}"
                      + (f", file has {', '.join(v[:12] for v in bad_v)}" if bad_v else ", file matches")))
    need = cfg.data_checks.min_stocks_per_date
    out.append(_check("enough_stocks", n >= need, max(need - n, 0), f"{n} stocks (need >= {need})"))
    if n:
        inc = cur[MODEL_FEATURES].isna().mean() - ref.missing
        bad = inc[inc > cfg.monitoring.max_missing_increase]
        out.append(_check("missing_share", bad.empty, len(bad),
                          f"NaN share vs training, allowed rise {cfg.monitoring.max_missing_increase:.0%}",
                          [f"{c}: {ref.missing[c]:.0%} -> {ref.missing[c] + bad[c]:.0%}" for c in bad.index]))
        asof = pd.to_datetime(cur["macro_asof"]).max()
        gap = len(pd.bdate_range(asof, t)) - 1 if pd.notna(asof) else 10**6
        k = cfg.monitoring.macro_stale_bdays
        out.append(_check("macro_fresh", gap <= k, int(gap > k),
                          f"newest macro value {asof.date() if pd.notna(asof) else 'none'} "
                          f"({gap} business days before t, allowed {k})"))
    else:
        out.append(_check("missing_share", False, 1, "no rows"))
        out.append(_check("macro_fresh", False, 1, "no rows"))
    snap = Path(snapshot_dir or resolve(cfg.data.snapshot_dir)) / str(t.date()) / "manifest.json"
    if not snap.exists():
        out.append(_check("snapshot_status", False, 1, f"no snapshot manifest for {t.date()}"))
    else:
        m = json.loads(snap.read_text(encoding="utf-8"))
        failed = [c["rule"] for c in m["checks"] if not c["passed"]]
        out.append(_check("snapshot_status", m["status"] == "pass", len(failed),
                          f"snapshot {t.date()} status {m['status']}" + (f": {', '.join(failed)}" if failed else "")))
    return out


# ---------------------------------------------------------------------------
# One month
# ---------------------------------------------------------------------------
def monitor_month(t, dep: Deployed, ref: Reference, feats: pd.DataFrame, labels: pd.DataFrame, cfg: Config,
                  preds: pd.DataFrame | None = None, ics: pd.DataFrame | None = None,
                  snapshot_dir: Path | None = None) -> tuple[dict, list[dict], list[CheckResult]]:
    """Everything the monitor knows at month-end t. Uses features dated <= t and labels known <= t only.

    `preds` / `ics` are optional caches from monitor_range (computed from the same rules); without them
    everything is recomputed here from data <= t, which is what the leak test checks.
    """
    t = pd.Timestamp(t)
    mon = cfg.monitoring
    feats = feats[feats["date"] <= t]                                      # nothing after t
    known = labels[labels["label_known_at"] <= t]                          # labels known at t (months <= t-1)
    cur = feats[feats["date"] == t]
    row = {"date": t, "months_live": (t.to_period("M") - dep.decision_date.to_period("M")).n,
           "n_stocks": int(cur["ticker"].nunique()) if len(cur) else 0}
    detail = []

    # 1. inputs: macro (counts for the trigger) and raw technicals (context)
    window = sorted(feats["date"].unique())[-mon.macro_window_months:]
    recent = feats[feats["date"].isin(window)].groupby("date")[MACRO].first()
    majors = []
    for c in MACRO:
        d = macro_drift(ref.macro[c], recent[c], cfg)
        detail.append({"date": t, "layer": "macro input", "feature": c, **d,
                       "ref_mean": float(ref.macro[c].mean()), "cur_mean": float(recent[c].mean())})
        if d["band"] == "major":
            majors.append(c)
    raw_major, raw_psi = [], []
    for c in RAW_TECHNICAL:
        d = numeric_drift(ref.raw[c], cur[c] if len(cur) else [], cfg)
        detail.append({"date": t, "layer": "raw context", "feature": c, **d, "z": float("nan"),
                       "ref_mean": float(ref.raw[c].mean()), "cur_mean": float(cur[c].mean()) if len(cur) else np.nan})
        raw_psi.append(d["psi"])
        if d["band"] == "major":
            raw_major.append(c)
    row.update({"n_macro_major": len(majors), "macro_major": ",".join(majors),
                "n_raw_major": len(raw_major), "raw_major": ",".join(raw_major),
                "max_raw_psi": float(np.nanmax(raw_psi)) if not np.all(np.isnan(raw_psi)) else np.nan})

    # 2. forecasts
    if preds is None:
        preds = predict(dep, feats, t)
    p_t = preds.loc[preds["date"] == t, "pred"].to_numpy()
    d = numeric_drift(ref.preds, p_t, cfg)
    detail.append({"date": t, "layer": "forecast", "feature": "pred", **d, "z": float("nan"),
                   "ref_mean": float(ref.preds.mean()), "cur_mean": float(p_t.mean()) if len(p_t) else np.nan})
    row.update({"pred_psi": d["psi"], "pred_band": d["band"], "pred_ks_p": d["ks_p"],
                "pred_std": float(p_t.std(ddof=1)) if len(p_t) > 1 else np.nan,
                "ref_pred_std": float(ref.preds.std(ddof=1))})

    # 3. accuracy: rolling rank IC on live months whose label is known at t
    if ics is None:
        ics = ic_table(preds[preds["date"] <= t], known)
    avail = ics.loc[ics["known_at"] <= t, "ic"].sort_index()
    row["n_ic_months"] = len(avail)
    row["ic_last"] = float(avail.iloc[-1]) if len(avail) else np.nan
    row["ic_last_month"] = avail.index[-1] if len(avail) else pd.NaT
    for w in mon.ic_windows:
        s = ic_summary(avail.iloc[-w:]) if len(avail) >= w else {"mean": np.nan, "tstat": np.nan}
        row[f"ic_{w}"], row[f"ic_{w}_tstat"] = s["mean"], s["tstat"]

    # 4. data quality
    checks = data_quality(t, cur, ref, dep, cfg, snapshot_dir)
    row["dq_status"] = DQ_LEVEL[overall_status(checks)]
    row["dq_failed"] = ",".join(c.rule for c in checks if not c.passed)
    return row, detail, checks


# ---------------------------------------------------------------------------
# Signals and alerts
# ---------------------------------------------------------------------------
def breach_streak(breach: pd.Series) -> pd.Series:
    """Length of the current run of consecutive True values (0 where False)."""
    b = breach.fillna(False).astype(bool).to_numpy()
    out, run = np.zeros(len(b), dtype=int), 0
    for i, x in enumerate(b):
        run = run + 1 if x else 0
        out[i] = run
    return pd.Series(out, index=breach.index)


def retrain_signals(history: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add drift_trigger / ic_trigger / retrain_signal. Signals only: no cooldown or schedule here."""
    r = cfg.retrain
    h = history.sort_values("date").copy()
    h["drift_trigger"] = h["n_macro_major"] >= r.drift_min_features
    ic = h[f"ic_{r.ic_window}"]
    h["ic_breach"] = ic.notna() & (ic < r.ic_threshold)
    h["ic_streak"] = breach_streak(h["ic_breach"])
    h["ic_trigger"] = h["ic_streak"] >= r.ic_breach_months
    h["retrain_signal"] = h["drift_trigger"] | h["ic_trigger"]
    return h


def alerts(history: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    w, rows = cfg.retrain.ic_window, []
    for _, h in history.iterrows():
        d = h["date"]
        if h["drift_trigger"]:
            rows.append((d, "input_drift", "warning", f"{h['n_macro_major']} macro inputs with major drift "
                         f"({h['macro_major']}) >= {cfg.retrain.drift_min_features} -> DRIFT RETRAIN TRIGGER"))
        elif h["n_macro_major"] > 0:
            rows.append((d, "input_drift", "info", f"1 macro input with major drift ({h['macro_major']})"))
        if h["n_raw_major"] > 0:
            rows.append((d, "context_drift", "info", f"raw technicals with PSI > {cfg.monitoring.psi_major}: "
                         f"{h['raw_major']} (model sees ranks, not these values)"))
        if h["pred_band"] == "major":
            rows.append((d, "prediction_drift", "warning", f"forecast PSI {h['pred_psi']:.3f} > "
                         f"{cfg.monitoring.psi_major} (forecast std {h['pred_std']:.4f} vs {h['ref_pred_std']:.4f})"))
        if h["ic_breach"]:
            msg = f"IC{w} {h[f'ic_{w}']:+.4f} < {cfg.retrain.ic_threshold} ({h['ic_streak']} month(s) in a row)"
            if h["ic_trigger"]:
                msg += " -> IC RETRAIN TRIGGER"
            rows.append((d, "ic_decay", "warning", msg))
        if h["dq_status"] != "ok":
            rows.append((d, "data_quality", "critical" if h["dq_status"] == "critical" else "warning",
                         f"data quality {h['dq_status']}: {h['dq_failed']}"))
    return pd.DataFrame(rows, columns=["date", "type", "level", "message"])


# ---------------------------------------------------------------------------
# Many months
# ---------------------------------------------------------------------------
@dataclass
class MonitorResult:
    dep: Deployed
    ref: Reference
    history: pd.DataFrame
    detail: pd.DataFrame
    checks: pd.DataFrame
    alerts: pd.DataFrame
    last_checks: list[CheckResult]
    out_dir: Path | None = None
    run_id: str | None = None


def monitor_range(cfg: Config, dep: Deployed, feats: pd.DataFrame, labels: pd.DataFrame, months=None,
                  snapshot_dir: Path | None = None) -> MonitorResult:
    """Monitor every month in `months` (default: the decision date .. the newest feature month)."""
    ref = build_reference(dep, feats, cfg)
    if months is None:
        months = sorted(d for d in feats["date"].unique() if d >= dep.decision_date)
    months = pd.DatetimeIndex(months)
    preds = predict(dep, feats, months.max())          # row-wise: month m's forecast uses month m's features only
    ics = ic_table(preds, labels)                      # filtered by known_at <= t inside monitor_month
    rows, detail, checks, last = [], [], [], []
    for t in months:
        row, det, chk = monitor_month(t, dep, ref, feats, labels, cfg, preds, ics, snapshot_dir)
        rows.append(row)
        detail += det
        checks += [{"date": t, **c.to_dict()} for c in chk]
        last = chk
    hist = retrain_signals(pd.DataFrame(rows), cfg)
    return MonitorResult(dep, ref, hist, pd.DataFrame(detail), pd.DataFrame(checks), alerts(hist, cfg), last)


# ---------------------------------------------------------------------------
# Loading deployed models
# ---------------------------------------------------------------------------
def _window(s: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    a, b = s.split(" ")[0].split("..")
    return pd.Timestamp(a), pd.Timestamp(b)


def load_walkforward(cfg: Config, decision) -> Deployed:
    """The SELECTED model of the newest walk-forward round logged at `decision`."""
    import mlflow
    from mlflow import MlflowClient

    from src.tracking import setup_mlflow
    exp = setup_mlflow(cfg)
    c = MlflowClient()
    d = str(pd.Timestamp(decision).date())
    runs = c.search_runs([exp], f"tags.kind = 'walkforward' and tags.decision_date = '{d}'",
                         order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise LookupError(f"no walk-forward round logged for {d}; run `python tasks.py train --walkforward`")
    parent = runs[0]
    sel = parent.data.tags["selected_model"]
    child = c.search_runs([exp], f"tags.mlflow.parentRunId = '{parent.info.run_id}' and tags.model_type = '{sel}'")
    lm = mlflow.search_logged_models(experiment_ids=[exp], filter_string=f"source_run_id = '{child[0].info.run_id}'",
                                     output_format="list")
    model = mlflow.sklearn.load_model(f"models:/{lm[0].model_id}")
    a, b = _window(parent.data.params["window_final_fit"])
    return Deployed(f"{sel} @ {d} (walk-forward)", f"walkforward_{d}_{sel}", model, sel, pd.Timestamp(d), a, b,
                    parent.data.tags["feature_version"],
                    {"round_run_id": parent.info.run_id, "model_run_id": child[0].info.run_id,
                     "model_id": lm[0].model_id})


def from_round(res, which: str | None = None) -> Deployed:
    """A Deployed from an in-memory training round (src.train.RoundResult); default = its selected model."""
    name = which or res.selected
    d = str(res.split.decision_date.date())
    return Deployed(f"{name} @ {d} ({res.kind})", f"{res.kind}_{d}_{name}", res.models[name], name,
                    res.split.decision_date, res.split.final_fit.min(), res.split.final_fit.max(),
                    res.lineage["feature_version"], {"round_run_id": res.run_id or ""})


def from_tags(t: dict, version: str, alias: str, registered_model: str, model) -> Deployed:
    """A Deployed from a registry version's tags (also used by the serving bundle)."""
    a, b = _window(t["train_window"])
    return Deployed(f"{t['model_type']} v{version} @{alias} (trained {t['decision_date']})",
                    f"{alias}_v{version}_{t['decision_date']}", model, t["model_type"],
                    pd.Timestamp(t["decision_date"]), a, b, t["feature_version"],
                    {"registered_model": registered_model, "version": str(version), "alias": alias,
                     "source_run_id": t.get("source_run_id", "")})


def load_alias(cfg: Config, alias: str) -> Deployed:
    """The model behind an alias. The version is looked up once, so tags and model always match."""
    import mlflow.sklearn

    from src.registry import get_alias_version
    from src.tracking import setup_mlflow
    setup_mlflow(cfg)
    mv = get_alias_version(cfg, alias)
    if mv is None:
        raise LookupError(f"no @{alias} in {cfg.mlflow.registered_model}; run `python tasks.py train --live`")
    name = cfg.mlflow.registered_model
    model = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
    return from_tags(mv.tags, mv.version, alias, name, model)


# ---------------------------------------------------------------------------
# Outputs: files, chart, MLflow
# ---------------------------------------------------------------------------
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
S1, S2, CRIT = "#257de0", "#f47230", "#dc3c3d"


def plot(res: MonitorResult, path: Path, cfg: Config) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = res.history
    x = pd.to_datetime(h["date"])
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"hspace": 0.35})
    for ax in axes:
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9)

    def mark(ax, flag, y, label):
        if flag.any():
            ax.scatter(x[flag], np.full(flag.sum(), y), s=40, color=CRIT, marker="v", zorder=5,
                       edgecolors="white", linewidths=1.5, label=label)

    a = axes[0]
    w1, w2 = cfg.monitoring.ic_windows[0], cfg.monitoring.ic_windows[-1]
    a.axhline(0, color=AXIS, linewidth=1)
    a.plot(x, h[f"ic_{w1}"], color=S1, linewidth=2, label=f"IC {w1}-month")
    if w2 != w1:
        a.plot(x, h[f"ic_{w2}"], color=S2, linewidth=2, label=f"IC {w2}-month")
    lo = np.nanmin(h[[f"ic_{w1}", f"ic_{w2}"]].to_numpy()) if h[f"ic_{w1}"].notna().any() else -0.1
    mark(a, h["ic_trigger"].to_numpy(), lo - 0.02, "IC retrain trigger")
    a.set_title("Rolling rank IC (labels known at each month only)", loc="left", fontsize=10, color=INK)
    a.legend(loc="upper left", fontsize=8, frameon=False, ncol=3, labelcolor=INK2)

    def right_label(ax, y, text):          # threshold labels sit in the right margin, clear of the data
        ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, color=INK2, va="center")

    a = axes[1]
    a.bar(x, h["n_macro_major"], width=20, color=S1)
    thr = cfg.retrain.drift_min_features
    a.axhline(thr - 0.5, color=INK2, linewidth=1, linestyle="--")
    right_label(a, thr - 0.5, f"trigger\nat >= {thr}")
    mark(a, h["drift_trigger"].to_numpy(), len(MACRO) + 0.6, "drift retrain trigger")
    right_label(a, len(MACRO) + 0.6, "drift\ntrigger")
    a.set_ylim(0, len(MACRO) + 1.2)
    a.set_yticks(range(0, len(MACRO) + 1))
    a.set_title(f"Macro inputs with major drift, of {len(MACRO)} (|z| > {cfg.monitoring.macro_z_major}, last "
                f"{cfg.monitoring.macro_window_months} month-ends vs training)", loc="left", fontsize=10, color=INK)

    a = axes[2]
    a.plot(x, h["pred_psi"], color=S1, linewidth=2)
    a.axhline(cfg.monitoring.psi_major, color=INK2, linewidth=1, linestyle="--")
    right_label(a, cfg.monitoring.psi_major, f"major\n> {cfg.monitoring.psi_major}")
    a.set_ylim(0, max(float(np.nanmax(h["pred_psi"])) * 1.1, cfg.monitoring.psi_major * 2))
    a.set_title("Forecast drift: PSI of this month's forecasts vs forecasts on training data",
                loc="left", fontsize=10, color=INK)

    fig.suptitle(f"Monitor: {res.dep.name}", x=0.065, ha="left", fontsize=12, color=INK)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_outputs(res: MonitorResult, out_dir: Path, cfg: Config) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fmt = lambda df: df.assign(**{c: df[c].dt.date for c in df.columns  # noqa: E731
                                  if pd.api.types.is_datetime64_any_dtype(df[c])})
    fmt(res.history).to_csv(out_dir / "history.csv", index=False, float_format="%.6g")
    fmt(res.detail).to_csv(out_dir / "drift_detail.csv", index=False, float_format="%.6g")
    fmt(res.checks).to_csv(out_dir / "data_quality.csv", index=False)
    fmt(res.alerts).to_csv(out_dir / "alerts.csv", index=False)
    meta = {"model": res.dep.name, "model_type": res.dep.model_type, "decision_date": str(res.dep.decision_date.date()),
            "train_window": f"{res.dep.train_start.date()}..{res.dep.train_end.date()}",
            "reference_months": len(res.ref.months), "feature_version": res.dep.feature_version,
            "config_hash": config_hash(cfg), **res.dep.source,
            "months": f"{res.history['date'].min().date()}..{res.history['date'].max().date()}"}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    plot(res, out_dir / "monitor.png", cfg)
    res.out_dir = out_dir
    return out_dir


STEP_METRICS = ["n_macro_major", "n_raw_major", "max_raw_psi", "pred_psi", "n_ic_months"]


def log_to_mlflow(res: MonitorResult, cfg: Config) -> str:
    """One MLflow run per monitor job: per-month metrics (step = months since the decision) + the files."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.entities import Metric

    from src.tracking import git_commit, setup_mlflow
    setup_mlflow(cfg)
    h = res.history
    names = STEP_METRICS + [f"ic_{w}" for w in cfg.monitoring.ic_windows]
    span = f"{h['date'].min().date()}..{h['date'].max().date()}"
    with mlflow.start_run(run_name=f"monitor {res.dep.slug} {span}") as run:
        mlflow.set_tags({"kind": "monitor", "model_type": res.dep.model_type,
                         "decision_date": str(res.dep.decision_date.date()), "feature_version": res.dep.feature_version,
                         "config_hash": config_hash(cfg), **git_commit(),
                         **{f"source_{k}": v for k, v in res.dep.source.items()}})
        mlflow.log_params({"train_window": f"{res.dep.train_start.date()}..{res.dep.train_end.date()}",
                           "months": span, "n_months": len(h), "psi_major": cfg.monitoring.psi_major,
                           "ks_alpha": cfg.monitoring.ks_alpha, "drift_min_features": cfg.retrain.drift_min_features,
                           "ic_window": cfg.retrain.ic_window, "ic_breach_months": cfg.retrain.ic_breach_months})
        batch = []
        for _, r in h.iterrows():
            ts, step = int(pd.Timestamp(r["date"]).timestamp() * 1000), int(r["months_live"])
            vals = {n: r[n] for n in names}
            vals.update({"drift_trigger": float(r["drift_trigger"]), "ic_trigger": float(r["ic_trigger"]),
                         "dq_level": float(DQ_CODE[r["dq_status"]])})
            batch += [Metric(k, float(v), ts, step) for k, v in vals.items() if pd.notna(v)]
        client = MlflowClient()
        for i in range(0, len(batch), 900):
            client.log_batch(run.info.run_id, metrics=batch[i:i + 900])
        mlflow.log_metrics({"months_drift_trigger": float(h["drift_trigger"].sum()),
                            "months_ic_trigger": float(h["ic_trigger"].sum()),
                            "alerts_warning": float((res.alerts["level"] == "warning").sum()),
                            "alerts_critical": float((res.alerts["level"] == "critical").sum())})
        if res.out_dir is not None:
            mlflow.log_artifacts(str(res.out_dir), artifact_path="monitoring")
        res.run_id = run.info.run_id
    return res.run_id


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _f(x, spec="+.4f") -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, spec)


def _first(h: pd.DataFrame, col: str) -> str:
    s = h.loc[h[col], "date"]
    return str(s.iloc[0].date()) if len(s) else "never"


def print_report(res: MonitorResult, cfg: Config) -> None:
    h, dep, w = res.history, res.dep, cfg.retrain.ic_window
    print(f"\n=== Monitor: {dep.name} ===")
    print(f"trained on {dep.train_start.date()}..{dep.train_end.date()} ({len(res.ref.months)} months = the reference) "
          f"| monitored {h['date'].min().date()}..{h['date'].max().date()} ({len(h)} months)")
    if len(h) > 1:
        y = h.assign(year=h["date"].dt.year).groupby("year")
        tab = pd.DataFrame({
            "months": y.size(),
            f"mean IC{w}": y[f"ic_{w}"].mean(),
            f"IC{w}<0": y["ic_breach"].sum(),
            "IC trig": y["ic_trigger"].sum(),
            "drift trig": y["drift_trigger"].sum(),
            "macro major (avg)": y["n_macro_major"].mean(),
            "raw ctx": y["n_raw_major"].apply(lambda s: int((s > 0).sum())),
            "pred drift": y["pred_band"].apply(lambda s: int((s == "major").sum())),
            "DQ warn": y["dq_status"].apply(lambda s: int((s == "warn").sum())),
            "DQ crit": y["dq_status"].apply(lambda s: int((s == "critical").sum())),
        })
        tab[f"mean IC{w}"] = tab[f"mean IC{w}"].map(lambda v: f"{v:+.4f}" if pd.notna(v) else "")
        tab["macro major (avg)"] = tab["macro major (avg)"].map(lambda v: f"{v:.1f}")
        print("\nBy year (counts are months):")
        print(tab.to_string())
        n = len(h)
        print(f"\nTotals over {n} months: drift trigger {int(h['drift_trigger'].sum())}, IC trigger "
              f"{int(h['ic_trigger'].sum())}, any retrain signal {int(h['retrain_signal'].sum())}")
        print(f"First drift trigger: {_first(h, 'drift_trigger')} | first IC trigger: {_first(h, 'ic_trigger')}")
        per = res.detail[res.detail["layer"] == "macro input"].groupby("feature")["band"].apply(
            lambda s: int((s == "major").sum()))
        print("Months each macro input was MAJOR: " + ", ".join(f"{k} {v}" for k, v in per.items()))
        print(f"Forecast PSI in month 1 (baseline for this model): {_f(h['pred_psi'].iloc[0], '.3f')}; "
              f"median {_f(float(h['pred_psi'].median()), '.3f')}")
        if len(res.alerts):
            print("\nAlerts (count of months):")
            print(pd.crosstab(res.alerts["type"], res.alerts["level"]).to_string())
    last = h.iloc[-1]
    t = last["date"]
    print(f"\n--- Latest month {t.date()} ---")
    d = res.detail[res.detail["date"] == t]
    m = d[d["layer"] == "macro input"][["feature", "ref_mean", "cur_mean", "z", "ks_p", "band"]]
    print(f"Macro inputs (last {cfg.monitoring.macro_window_months} month-ends vs "
          f"{len(res.ref.months)} training months):")
    print(m.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    r = d[d["layer"] != "macro input"][["layer", "feature", "psi", "ks_p", "band", "ref_mean", "cur_mean"]]
    print("\nRaw technicals (context) and forecasts (PSI vs training):")
    print(r.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if pd.isna(last[f"ic_{w}"]):
        print(f"\nAccuracy: IC{w} warming up ({int(last['n_ic_months'])} labeled live months, need {w})")
    else:
        print("\nAccuracy: " + ", ".join(f"IC{x} {_f(last[f'ic_{x}'])} (t {_f(last[f'ic_{x}_tstat'], '+.2f')})"
                                         for x in cfg.monitoring.ic_windows)
              + f" over labeled live months up to {last['ic_last_month'].date()}")
    print(f"Signals: drift trigger {bool(last['drift_trigger'])}, IC trigger {bool(last['ic_trigger'])}")
    print("\nData quality:")
    print(report_table(res.last_checks))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 4: monitor a deployed model")
    ap.add_argument("--config", default=None)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--decision", help="monitor the walk-forward model trained at this date (YYYY-MM-DD)")
    g.add_argument("--alias", help="monitor a registered alias, e.g. champion")
    ap.add_argument("--through", "--as-of", dest="through", default=None, help="last month to monitor (default newest)")
    ap.add_argument("--out", default=None, help="output folder (default reports/monitoring/<model>)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    t0 = time.time()
    dep = load_alias(cfg, args.alias) if args.alias else load_walkforward(cfg, args.decision or "2018-01-31")
    store = resolve(cfg.data.features_dir)
    feats, labels = read_features(store), read_labels(store)
    end = pd.Timestamp(args.through) if args.through else feats["date"].max()
    months = sorted(d for d in feats["date"].unique() if dep.decision_date <= d <= end)
    if not months:
        print(f"no feature months between {dep.decision_date.date()} and {end.date()}")
        return 1
    res = monitor_range(cfg, dep, feats, labels, months)
    write_outputs(res, Path(args.out) if args.out else REPORT_DIR / dep.slug, cfg)
    if not args.no_mlflow:
        log_to_mlflow(res, cfg)
    print_report(res, cfg)
    print(f"\nfiles: {res.out_dir}")
    if res.run_id:
        print(f"MLflow run {res.run_id} (kind=monitor); UI: .venv\\Scripts\\python.exe tasks.py mlflow-ui")
    print(f"done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
