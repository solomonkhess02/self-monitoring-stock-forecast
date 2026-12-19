"""Stage 3 - MLflow Model Registry: versions and the champion / challenger aliases.

    registered model "stock_excess_return"
        version 1  <- @champion   the model the pipeline serves (Stage 6 loads it BY ALIAS)
        version 2  <- @challenger the best alternative, waiting to prove itself

Alias rule in live training:
    no champion yet  -> best by validation = @champion, runner-up = @challenger
    champion exists  -> new best = @challenger, tagged with the promotion rule's verdict against the
                        champion. The champion is NOT replaced here: see src/promotion.py.
Serving code asks for "models:/stock_excess_return@champion", so moving the alias to another
version changes what is served without any code change or redeploy.
"""
from __future__ import annotations

import pandas as pd

from src.config import Config


def _client():
    from mlflow import MlflowClient
    return MlflowClient()


def get_alias_version(cfg: Config, alias: str):
    """The ModelVersion behind an alias, or None if the alias (or the model) does not exist."""
    from mlflow.exceptions import MlflowException
    try:
        return _client().get_model_version_by_alias(cfg.mlflow.registered_model, alias)
    except MlflowException:
        return None


def register(cfg: Config, model_uri: str, tags: dict) -> str:
    import mlflow
    mv = mlflow.register_model(model_uri, cfg.mlflow.registered_model,
                               tags={k: str(v) for k, v in tags.items()})
    return str(mv.version)


def get_version(cfg: Config, version: str):
    """A ModelVersion by number, or None if it does not exist."""
    from mlflow.exceptions import MlflowException
    try:
        return _client().get_model_version(cfg.mlflow.registered_model, str(version))
    except MlflowException:
        return None


def set_version_tags(cfg: Config, version: str, tags: dict) -> None:
    for k, v in tags.items():
        _client().set_model_version_tag(cfg.mlflow.registered_model, str(version), k, str(v))


def set_alias(cfg: Config, alias: str, version: str) -> None:
    _client().set_registered_model_alias(cfg.mlflow.registered_model, alias, version)


def register_live_round(cfg: Config, res, feats: pd.DataFrame, labels: pd.DataFrame) -> dict:
    """Apply the alias rule to a live training round. Returns {alias: version}."""
    name = cfg.mlflow.registered_model
    champ = get_alias_version(cfg, cfg.mlflow.champion_alias)
    out = {}
    if champ is None:
        out[cfg.mlflow.champion_alias] = register(cfg, res.model_uris[res.selected], res.version_tags(res.selected))
        out[cfg.mlflow.challenger_alias] = register(cfg, res.model_uris[res.runner_up],
                                                    res.version_tags(res.runner_up))
    else:
        from src.monitor import load_alias
        from src.promotion import promotion_decision, verdict_tags
        known = labels[labels["label_known_at"] <= res.split.decision_date]
        dec = promotion_decision(load_alias(cfg, cfg.mlflow.champion_alias), res, feats, known, cfg)
        out[cfg.mlflow.challenger_alias] = register(
            cfg, res.model_uris[res.selected], {**res.version_tags(res.selected), **verdict_tags(dec, champ.version)})
    for alias, version in out.items():
        set_alias(cfg, alias, version)
    _client().update_registered_model(
        name, description="Forecasts next-month return minus SPY's for ~100 large US stocks. "
                          "@champion is served; @challenger is the best alternative.")
    return out


def alias_table(cfg: Config) -> pd.DataFrame:
    rows = []
    for alias in (cfg.mlflow.champion_alias, cfg.mlflow.challenger_alias):
        mv = get_alias_version(cfg, alias)
        if mv is not None:
            t = mv.tags
            rows.append({"alias": alias, "version": mv.version, "model": t.get("model_type"),
                         "decision_date": t.get("decision_date"), "val_rank_ic": t.get("val_rank_ic"),
                         "train_window": t.get("train_window"), "train_data_hash": t.get("train_data_hash", "")[:12]})
    return pd.DataFrame(rows)


def load_by_alias(cfg: Config, alias: str):
    import mlflow.sklearn
    return mlflow.sklearn.load_model(f"models:/{cfg.mlflow.registered_model}@{alias}")
