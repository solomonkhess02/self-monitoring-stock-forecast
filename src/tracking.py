"""Stage 3 - MLflow setup and lineage.

Every training run records WHERE it came from, so any model can be traced and reproduced:
    code    -> git commit (or "no commit yet")
    config  -> config_hash (Stage 0)
    data    -> train_data_hash: SHA-256 over the content hashes of the exact feature and
               label files used, plus the snapshot those files were built from (Stage 1/2)

Tracking store: a local SQLite file (sqlite:///mlflow.db), which also gives a working Model
Registry on Windows without any server. Artifacts (model files) go to mlruns/ next to it.
"""
from __future__ import annotations

import hashlib
import logging
import os
import subprocess
from pathlib import Path

import pandas as pd

from src.config import ROOT, Config

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


class _DropPickleNotice(logging.Filter):
    """MLflow warns on EVERY cloudpickle save that pickle can run code when loaded. That is
    true, and acceptable here: we only ever load models this pipeline wrote to its own local
    store. (MLflow 3's safer default, skops, refuses numpy dtypes inside these models.)
    The trade-off is documented once, here, instead of 40 times per training run."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "pickle or cloudpickle format" not in record.getMessage()


logging.getLogger("mlflow.sklearn").addFilter(_DropPickleNotice())


def tracking_uri(cfg: Config) -> str:
    """Make a relative sqlite path absolute (relative to the project root), forward slashes."""
    uri = cfg.mlflow.tracking_uri
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        p = Path(uri[len(prefix):])
        if not p.is_absolute():
            p = ROOT / p
        return prefix + p.resolve().as_posix()
    return uri


def artifact_root(cfg: Config) -> Path:
    """mlruns/ in the same folder as the sqlite database."""
    uri = tracking_uri(cfg)
    if uri.startswith("sqlite:///"):
        return Path(uri[len("sqlite:///"):]).parent / "mlruns"
    return ROOT / "mlruns"


def setup_mlflow(cfg: Config) -> str:
    """Point MLflow at our store and return the experiment id (created on first use)."""
    import mlflow

    uri = tracking_uri(cfg)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    exp = mlflow.get_experiment_by_name(cfg.mlflow.experiment)
    if exp is None:
        loc = artifact_root(cfg)
        loc.mkdir(parents=True, exist_ok=True)
        exp_id = mlflow.create_experiment(cfg.mlflow.experiment, artifact_location=loc.as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def git_commit() -> dict:
    """Current commit and whether the working tree has uncommitted changes."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"git_commit": "no commit yet", "git_dirty": "unknown"}
    try:
        dirty = "true" if git("status", "--porcelain", "--untracked-files=no") else "false"
    except subprocess.CalledProcessError:
        dirty = "unknown"
    return {"git_commit": commit, "git_dirty": dirty}


def train_data_hash(store: Path, feature_months, label_months) -> str:
    """SHA-256 over the stored content hashes of the exact files a model was trained on."""
    idx = pd.read_csv(Path(store) / "index.csv")
    want = {("features", str(pd.Timestamp(d).date())) for d in feature_months} | \
           {("labels", str(pd.Timestamp(d).date())) for d in label_months}
    rows = idx[[(k, d) in want for k, d in zip(idx["kind"], idx["date"], strict=True)]]
    if len(rows) != len(want):
        raise ValueError(f"feature store index is missing {len(want) - len(rows)} of the files used for training")
    lines = sorted(f"{k}|{d}|{h}" for k, d, h in zip(rows["kind"], rows["date"], rows["content_hash"], strict=True))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
