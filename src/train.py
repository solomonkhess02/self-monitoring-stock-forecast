"""Stage 3 - Training rounds, MLflow tracking and the registry.

One TRAINING ROUND at decision date t (the unit Stage 5 re-uses at every retrain):
  1. fit every candidate on the SELECTION-FIT months, score on the VALIDATION months
  2. pick the best candidate by validation mean rank IC    (test months are not touched yet)
  3. refit every candidate on the FINAL-FIT months (= selection fit + gap + validation)
  4. score the refit models on the TEST months             (reporting only, never for choosing)
  5. log everything to MLflow: one parent run per round, one child run per model

CLI:
    python -m src.train --walkforward   9 yearly rounds 2018..2026, honest out-of-sample table
    python -m src.train --live          train at the newest month, register champion/challenger
    python -m src.train --all           both (default)
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

import pandas as pd

from src.config import ROOT, Config, config_hash, load_config, resolve, set_seeds, setup_logging
from src.feature_store import MODEL_FEATURES, feature_version, read_features, read_labels
from src.metrics import ic_summary, mae, rank_ic_by_month
from src.models import BASELINE, build_model, model_params
from src.splits import RoundSplit, make_round, walkforward_dates
from src.tracking import git_commit, setup_mlflow, train_data_hash

PIP_REQUIREMENTS = ["numpy==1.26.4", "pandas==2.2.3", "scikit-learn==1.5.2", "lightgbm==4.5.0", "xgboost==3.2.0"]


@dataclass
class RoundResult:
    kind: str
    split: RoundSplit
    table: pd.DataFrame                    # one row per model: validation + test metrics
    selected: str                          # best candidate on validation
    runner_up: str                         # second best candidate on validation
    beats_baseline: bool                   # selected val IC > baseline val IC
    test_preds: dict[str, pd.DataFrame]    # model -> [date, ticker, pred, label] on test months
    models: dict[str, object]              # model -> final-fit estimator
    lineage: dict = field(default_factory=dict)
    run_id: str | None = None
    model_uris: dict[str, str] = field(default_factory=dict)
    val_preds: dict[str, pd.DataFrame] = field(default_factory=dict)   # selection-fit forecasts on validation

    def version_tags(self, name: str) -> dict:
        r = self.table.loc[name]
        return {"model_type": name, "decision_date": str(self.split.decision_date.date()),
                "val_rank_ic": f"{r['val_rank_ic']:.5f}", "val_ic_tstat": f"{r['val_ic_tstat']:.3f}",
                "train_window": f"{self.split.final_fit.min().date()}..{self.split.final_fit.max().date()}",
                "source_run_id": self.run_id or "", **self.lineage}


def load_store(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    store = resolve(cfg.data.features_dir)
    feats, labels = read_features(store), read_labels(store)
    if feats.empty or labels.empty:
        raise FileNotFoundError("feature store is empty; run `python tasks.py features --backfill` first")
    return feats, labels


def _score(model, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    out = df[["date", "ticker", "label"]].copy()
    out["pred"] = model.predict(df[MODEL_FEATURES])
    lab = out.dropna(subset=["label"])
    s = ic_summary(rank_ic_by_month(lab))
    return out, {"rank_ic": s["mean"], "ic_tstat": s["tstat"], "n_months": s["n"],
                 "mae": mae(lab["pred"], lab["label"])}


def train_round(cfg: Config, t, feats: pd.DataFrame, labels: pd.DataFrame, next_t=None,
                kind: str = "walkforward", log: bool = True) -> RoundResult:
    set_seeds(cfg.seed)
    t = pd.Timestamp(t)
    known = labels[labels["label_known_at"] <= t]                  # never a label from the future
    split = make_round(t, known["date"].unique(), feats["date"].unique(), cfg, next_t)
    data = feats.merge(known[["date", "ticker", "label"]], on=["date", "ticker"])
    sel = data[data["date"].isin(split.sel_fit)]
    val = data[data["date"].isin(split.val)]
    final = data[data["date"].isin(split.final_fit)]
    names = list(cfg.models.candidates) + [BASELINE]

    # 1-2. selection on validation. Test labels are not even loaded until a choice is made.
    rows, val_preds = {}, {}
    for n in names:
        m = build_model(n, cfg).fit(sel[MODEL_FEATURES], sel["label"])
        val_preds[n], v = _score(m, val)                      # out-of-sample: Stage 5 promotion uses these
        rows[n] = {f"val_{k}": x for k, x in v.items()}
    vt = pd.DataFrame(rows).T
    ranked = vt.loc[list(cfg.models.candidates), "val_rank_ic"].sort_values(ascending=False, kind="mergesort")
    selected, runner_up = ranked.index[0], ranked.index[1] if len(ranked) > 1 else ranked.index[0]
    beats = bool(vt.loc[selected, "val_rank_ic"] > vt.loc[BASELINE, "val_rank_ic"])

    # 3-4. refit on train + validation, then grade on the test months (reporting only).
    test_df = feats[feats["date"].isin(split.test)].merge(
        labels[["date", "ticker", "label"]], on=["date", "ticker"], how="left")
    models, preds = {}, {}
    for n in names:
        models[n] = build_model(n, cfg).fit(final[MODEL_FEATURES], final["label"])
        if len(test_df):
            preds[n], te = _score(models[n], test_df)
        else:
            te = {"rank_ic": float("nan"), "ic_tstat": float("nan"), "n_months": 0, "mae": float("nan")}
        rows[n].update({f"test_{k}": x for k, x in te.items()})
    table = pd.DataFrame(rows).T.loc[names]
    table.loc[BASELINE, ["val_mae", "test_mae"]] = float("nan")   # a rank is not a return: MAE meaningless
    table.index.name = "model"

    res = RoundResult(kind, split, table, selected, runner_up, beats, preds, models, val_preds=val_preds)
    store = resolve(cfg.data.features_dir)
    snaps = final["snapshot_hash"].unique()
    res.lineage = {
        "config_hash": config_hash(cfg), **git_commit(), "feature_version": feature_version(cfg),
        "train_data_hash": train_data_hash(store, split.final_fit, split.final_fit),
        "snapshot_as_of": ",".join(sorted({str(pd.Timestamp(x).date()) for x in final["snapshot_as_of"].unique()})),
        "snapshot_hash": ",".join(sorted(snaps)),
    }
    if log:
        _log_round(cfg, res, final)
    return res


def _log_round(cfg: Config, res: RoundResult, final: pd.DataFrame) -> None:
    import mlflow
    import mlflow.sklearn

    setup_mlflow(cfg)
    sp = res.split.describe()
    with mlflow.start_run(run_name=f"round {sp['decision_date']} [{res.kind}]") as parent:
        res.run_id = parent.info.run_id
        mlflow.set_tags({"kind": res.kind, "decision_date": sp["decision_date"], "selected_model": res.selected,
                         "runner_up": res.runner_up, "beats_baseline": str(res.beats_baseline), **res.lineage})
        mlflow.log_params({f"window_{k}": v for k, v in sp.items() if k != "decision_date"})
        sel = res.table.loc[res.selected]
        mlflow.log_metrics({k: float(sel[k]) for k in ("val_rank_ic", "val_ic_tstat", "test_rank_ic", "test_ic_tstat")
                            if pd.notna(sel[k])})
        mlflow.log_text(res.table.to_csv(), "round_table.csv")
        example = final[MODEL_FEATURES].head(5)
        for name, row in res.table.iterrows():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tags({"model_type": name, "role": "baseline" if name == BASELINE else "candidate",
                                 "selected": str(name == res.selected), **res.lineage})
                mlflow.log_params({**model_params(name, cfg), "n_final_fit_rows": len(final),
                                   "features": ",".join(MODEL_FEATURES)})
                mlflow.log_metrics({k: float(v) for k, v in row.items() if pd.notna(v)})
                if name != BASELINE:
                    # cloudpickle: MLflow 3's default (skops) refuses to reload numpy dtypes inside the models
                    info = mlflow.sklearn.log_model(
                        res.models[name], name="model", input_example=example, pip_requirements=PIP_REQUIREMENTS,
                        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
                        code_paths=[str(ROOT / "src")])
                    res.model_uris[name] = info.model_uri


# ---------------------------------------------------------------------------
# Walk-forward and live
# ---------------------------------------------------------------------------
def walkforward(cfg: Config, feats=None, labels=None, log: bool = True) -> tuple[list[RoundResult], pd.DataFrame]:
    if feats is None:
        feats, labels = load_store(cfg)
    last_label = labels["date"].max()
    dates = walkforward_dates(feats["date"].unique(), last_label, cfg)
    end = (last_label.to_period("M") + 1).to_timestamp(how="end").normalize()   # exclusive bound after the last label
    results = []
    for i, t in enumerate(dates):
        nxt = dates[i + 1] if i + 1 < len(dates) else end
        results.append(train_round(cfg, t, feats, labels, nxt, "walkforward", log))
    return results, summarize(results)


def summarize(results: list[RoundResult]) -> pd.DataFrame:
    """Mean monthly test rank IC over all rounds: validation-selected vs each fixed model."""
    names = list(results[0].table.index)
    series = {n: pd.concat([rank_ic_by_month(r.test_preds[n].dropna(subset=["label"])) for r in results])
              for n in names}
    series["selected (by validation)"] = pd.concat(
        [rank_ic_by_month(r.test_preds[r.selected].dropna(subset=["label"])) for r in results])
    rows = {n: ic_summary(s) for n, s in series.items()}
    return pd.DataFrame(rows).T[["mean", "std", "tstat", "n", "hit_rate"]]


def live(cfg: Config, feats=None, labels=None) -> tuple[RoundResult, dict]:
    from src.registry import register_live_round
    if feats is None:
        feats, labels = load_store(cfg)
    t = feats["date"].max()
    res = train_round(cfg, t, feats, labels, None, "live", log=True)
    return res, register_live_round(cfg, res, feats, labels)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _fmt(x) -> str:
    return "" if pd.isna(x) else f"{x:+.4f}"


def print_walkforward(results: list[RoundResult], summary: pd.DataFrame) -> None:
    names = list(results[0].table.index)
    rows = []
    for r in results:
        row = {"decision": str(r.split.decision_date.date()),
               "test months": int(r.table.loc[r.selected, "test_n_months"])}
        row.update({f"val {n}": _fmt(r.table.loc[n, "val_rank_ic"]) for n in names})
        row.update({"selected": r.selected, "beats baseline (val)": "yes" if r.beats_baseline else "NO",
                    "test IC selected": _fmt(r.table.loc[r.selected, "test_rank_ic"])})
        rows.append(row)
    print("=== Walk-forward: validation rank IC per model -> selected model -> its TEST rank IC ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== Out-of-sample summary: monthly TEST rank IC over all walk-forward months ===")
    s = summary.copy()
    s["n"] = s["n"].astype(int)
    print(s.to_string(float_format=lambda v: f"{v:+.4f}"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3: training rounds, MLflow, registry")
    ap.add_argument("--config", default=None)
    ap.add_argument("--walkforward", action="store_true")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(args.config)
    do_wf = args.walkforward or args.all or not (args.walkforward or args.live)
    do_live = args.live or args.all or not (args.walkforward or args.live)
    feats, labels = load_store(cfg)
    t0 = time.time()
    if do_wf:
        results, summary = walkforward(cfg, feats, labels)
        print_walkforward(results, summary)
        print(f"\nwalk-forward: {len(results)} rounds in {time.time() - t0:.0f}s")
    if do_live:
        t1 = time.time()
        res, aliases = live(cfg, feats, labels)
        from src.registry import alias_table
        print(f"\n=== Live round {res.split.decision_date.date()} ===")
        for k, v in res.split.describe().items():
            print(f"  {k:<13}: {v}")
        print(res.table[["val_rank_ic", "val_ic_tstat", "val_mae"]].to_string(float_format=lambda v: f"{v:+.4f}"))
        print(f"selected: {res.selected} | runner-up: {res.runner_up} | beats baseline on validation: "
              f"{res.beats_baseline}")
        print(f"aliases set this run: {aliases}")
        print("\n=== Registry: " + cfg.mlflow.registered_model + " ===")
        print(alias_table(cfg).to_string(index=False))
        print("promotion: `python tasks.py promote` shows the rule's verdict on the challenger")
        print(f"lineage: config_hash {res.lineage['config_hash'][:12]}, git {res.lineage['git_commit'][:12]} "
              f"(dirty={res.lineage['git_dirty']}), train_data_hash {res.lineage['train_data_hash'][:12]}, "
              f"snapshot {res.lineage['snapshot_as_of']}")
        print(f"live round in {time.time() - t1:.0f}s")
    print("\nOpen the MLflow UI:  .venv\\Scripts\\python.exe tasks.py mlflow-ui   ->  http://127.0.0.1:5000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
