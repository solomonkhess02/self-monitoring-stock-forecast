"""Stage 6 - The serving core, shared by the batch CLI (src/score.py) and the API (src/api.py).

One code path, so the CSV and the API can never disagree:
  1. find the champion BY ALIAS. Every call checks which version the alias points to and reloads the
     model only when it changed, so a promotion needs no code change and no restart
  2. read that month's rows from the FEATURE STORE. Features are never recomputed here, so training and
     serving cannot disagree on what a feature means
  3. run the Stage 4 data-quality rules; a CRITICAL failure blocks the forecast
  4. forecast, rank, and label the month honestly (in_sample / gap / live)

Two places the champion can come from:
  RegistrySource  the MLflow registry (default)
  BundleSource    a portable folder written by `tasks.py export` (Docker: the registry stores Windows paths
                  that do not exist inside a Linux container)
"""
from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, load_config, resolve
from src.data_checks import CheckResult, overall_status
from src.feature_store import MODEL_FEATURES, read_features
from src.monitor import DQ_LEVEL, Deployed, Reference, build_reference, data_quality, from_tags, load_alias
from src.replay import decile_weights

BUNDLE_ENV = "SERVE_BUNDLE"


class ServingError(Exception):
    """Base class; `status` is the HTTP status the API answers with."""
    status = 503


class NotReady(ServingError):
    """No champion or no features yet."""


class DataQualityBlocked(ServingError):
    """A critical data-quality rule failed: refusing to forecast is safer than a wrong forecast."""


class NotFound(ServingError):
    status = 404


class BadRequest(ServingError):
    status = 422


# ---------------------------------------------------------------------------
# Where the champion comes from
# ---------------------------------------------------------------------------
class RegistrySource:
    """The @champion alias in the MLflow registry."""
    name = "registry"

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.features_dir, self.snapshot_dir = resolve(cfg.data.features_dir), resolve(cfg.data.snapshot_dir)

    def _champion(self):
        from src.registry import get_alias_version
        from src.tracking import setup_mlflow
        setup_mlflow(self.cfg)
        return get_alias_version(self.cfg, self.cfg.mlflow.champion_alias)

    def version(self) -> str | None:
        mv = self._champion()
        return None if mv is None else str(mv.version)

    def load(self) -> tuple[Deployed, dict]:
        from src.registry import get_version
        dep = load_alias(self.cfg, self.cfg.mlflow.champion_alias)
        return dep, dict(get_version(self.cfg, dep.source["version"]).tags)


class BundleSource:
    """A folder written by src/export.py. champion.json is replaced last, so it always names complete files."""
    name = "bundle"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.features_dir, self.snapshot_dir = self.path / "features", self.path / "snapshots"

    def _info(self) -> dict | None:
        p = self.path / "champion.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def version(self) -> str | None:
        info = self._info()
        return None if info is None else str(info["version"])

    def load(self) -> tuple[Deployed, dict]:
        import mlflow.sklearn
        info = self._info()
        model = mlflow.sklearn.load_model(str(self.path / info["model_path"]))
        return from_tags(info["tags"], info["version"], info["alias"], info["registered_model"], model), info["tags"]


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------
def period_of(month: pd.Timestamp, dep: Deployed) -> str:
    """in_sample: the model trained on this month's answers. gap: not trained on, but before the model
    existed. live: a genuine forecast."""
    if month <= dep.train_end:
        return "in_sample"
    return "live" if month >= dep.decision_date else "gap"


def parse_month(text: str | None, months: list[pd.Timestamp]) -> pd.Timestamp:
    """A month-end in the store ('2026-11-30') or a month ('2026-11'). None = the newest month."""
    if not months:
        raise NotReady("the feature store is empty; run `python tasks.py features --backfill`")
    if text is None:
        return months[-1]
    if not re.fullmatch(r"\d{4}-\d{2}(-\d{2})?", text):
        raise BadRequest(f"date '{text}' must look like YYYY-MM-DD or YYYY-MM")
    try:
        t = pd.Timestamp(text)
    except ValueError as e:
        raise BadRequest(f"date '{text}' is not a real date") from e
    match = [m for m in months if m.to_period("M") == t.to_period("M")]
    if match and (len(text) == 7 or match[0] == t):
        return match[0]
    hint = f"the month-end for that month is {match[0].date()}" if match else \
        f"available months: {months[0].date()} to {months[-1].date()}"
    raise NotFound(f"no features dated {text}; {hint}")


def top_features(model, row: pd.DataFrame, baseline: pd.Series, k: int) -> list[dict]:
    """What moved this forecast most: replace one input at a time with its TRAINING AVERAGE and
    measure the change. Works for any model. Effects need not add up to the forecast (interactions)."""
    x = row[MODEL_FEATURES].astype(float)
    swapped = pd.concat([x] * (len(MODEL_FEATURES) + 1), ignore_index=True)
    for i, c in enumerate(MODEL_FEATURES):
        swapped.loc[i + 1, c] = baseline[c]
    p = np.asarray(model.predict(swapped), dtype=float)
    effect = p[0] - p[1:]
    order = np.argsort(-np.abs(effect), kind="stable")[:k]
    out = []
    for i in order:
        c = MODEL_FEATURES[i]
        raw = row[f"raw_{c}"].iloc[0] if f"raw_{c}" in row.columns else None
        out.append({"feature": c, "value": _num(x[c].iloc[0]), "raw_value": _num(raw),
                    "training_average": _num(baseline[c]), "effect": float(effect[i])})
    return out


def _num(v) -> float | None:
    return None if v is None or pd.isna(v) else float(v)


# ---------------------------------------------------------------------------
# The service
# ---------------------------------------------------------------------------
@dataclass
class Loaded:
    version: str
    dep: Deployed
    tags: dict
    ref: Reference
    baseline: pd.Series        # training average of every model input


@dataclass
class MonthForecast:
    loaded: Loaded
    month: pd.Timestamp
    period: str
    table: pd.DataFrame        # ticker, forecast, rank (1 = best), bucket
    rows: pd.DataFrame         # the feature rows behind the forecasts
    checks: list[CheckResult]

    @property
    def dq_status(self) -> str:
        return DQ_LEVEL[overall_status(self.checks)]


class Serving:
    def __init__(self, cfg: Config, source=None):
        self.cfg = cfg
        self.source = source or RegistrySource(cfg)
        self._loaded: Loaded | None = None
        self._lock = threading.Lock()       # API requests run in threads: load each version once

    def months(self) -> list[pd.Timestamp]:
        return sorted(pd.Timestamp(p.stem) for p in (self.source.features_dir / "features").glob("*.parquet"))

    def champion(self) -> Loaded:
        with self._lock:
            v = self.source.version()
            if v is None:
                raise NotReady("there is no champion model; run `python tasks.py train --live`")
            if self._loaded is None or self._loaded.version != v:
                dep, tags = self.source.load()
                train = read_features(self.source.features_dir, dep.train_start, dep.train_end)
                if train.empty:
                    raise NotReady("the feature store has no rows for the champion's training window")
                self._loaded = Loaded(dep.source["version"], dep, tags, build_reference(dep, train, self.cfg),
                                      train[MODEL_FEATURES].mean())
            return self._loaded

    def forecast(self, date: str | None = None) -> MonthForecast:
        """Forecasts for every stock in one month, or a ServingError."""
        loaded = self.champion()
        t = parse_month(date, self.months())
        rows = read_features(self.source.features_dir, t, t).sort_values("ticker").reset_index(drop=True)
        checks = data_quality(t, rows, loaded.ref, loaded.dep, self.cfg, self.source.snapshot_dir)
        failed = [c for c in checks if c.status == "FAIL"]
        if failed:
            raise DataQualityBlocked(f"critical data-quality failure for {t.date()}, no forecast made: "
                                     + "; ".join(f"{c.rule} ({c.detail})" for c in failed))
        pred = np.asarray(loaded.dep.model.predict(rows[MODEL_FEATURES]), dtype=float)
        w = decile_weights(pd.DataFrame({"ticker": rows["ticker"], "pred": pred}), self.cfg.costs.n_buckets)
        side = np.sign(w.reindex(rows["ticker"]).fillna(0).to_numpy())
        table = pd.DataFrame({"ticker": rows["ticker"], "forecast": pred,
                              "rank": pd.Series(pred).rank(ascending=False, method="min").astype(int),
                              "bucket": np.select([side > 0, side < 0], ["long", "short"], "none")})
        return MonthForecast(loaded, t, period_of(t, loaded.dep), table, rows, checks)

    def predict_one(self, ticker: str, date: str | None = None) -> dict:
        f = self.forecast(date)
        tk = ticker.strip().upper()
        hit = f.table.index[f.table["ticker"] == tk]
        if not len(hit):
            raise NotFound(f"ticker '{tk}' is not in the stock list for {f.month.date()} ({len(f.table)} stocks)")
        r, ld = f.table.loc[hit[0]], f.loaded
        return {"ticker": tk, "date": str(f.month.date()), "forecast": float(r["forecast"]), "rank": int(r["rank"]),
                "n_stocks": len(f.table), "bucket": r["bucket"], "period": f.period,
                "model_version": ld.version, "model_type": ld.dep.model_type, "data_quality": f.dq_status,
                "top_features": top_features(ld.dep.model, f.rows.loc[[hit[0]]], ld.baseline,
                                             self.cfg.serving.top_features)}

    def model_info(self) -> dict:
        ld = self.champion()
        t, d = ld.tags, ld.dep
        return {"registered_model": d.source["registered_model"], "alias": d.source["alias"], "version": ld.version,
                "model_type": d.model_type, "decision_date": str(d.decision_date.date()),
                "train_start": str(d.train_start.date()), "train_end": str(d.train_end.date()),
                "train_data_hash": t.get("train_data_hash"), "snapshot_hash": t.get("snapshot_hash"),
                "config_hash": t.get("config_hash"), "feature_version": d.feature_version,
                "git_commit": t.get("git_commit"), "git_dirty": t.get("git_dirty"),
                "val_rank_ic": _num(t.get("val_rank_ic") and float(t["val_rank_ic"])),
                "val_ic_tstat": _num(t.get("val_ic_tstat") and float(t["val_ic_tstat"])), "source": self.source.name}

    def health(self) -> dict:
        ld, months = self.champion(), self.months()
        return {"status": "ok", "model_version": ld.version, "model_type": ld.dep.model_type,
                "newest_feature_month": str(parse_month(None, months).date()), "source": self.source.name}


def default_serving(config: str | None = None) -> Serving:
    """The registry, or the folder named by SERVE_BUNDLE (which carries its own config)."""
    bundle = os.environ.get(BUNDLE_ENV)
    if bundle:
        path = Path(bundle) / "config.json"
        if not path.exists():
            raise SystemExit(f"{BUNDLE_ENV}={bundle} is not a bundle (no config.json); run `python tasks.py export`")
        return Serving(load_config(path), BundleSource(bundle))
    return Serving(load_config(config))
