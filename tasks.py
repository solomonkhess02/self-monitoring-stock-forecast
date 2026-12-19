"""Task runner: one entry point for every pipeline command.

Usage (from the project folder, with the venv's Python):
    .venv\\Scripts\\python.exe tasks.py <command>

Plain Python instead of a Makefile or a PowerShell script, so the exact same commands
work on Windows, on Linux, and inside GitHub Actions.
"""
from __future__ import annotations

import subprocess
import sys

from src.config import ROOT, config_hash, load_config

PY = sys.executable


def run(*args: str) -> int:
    """Run a command in the project folder and return its exit code."""
    return subprocess.call(list(args), cwd=ROOT)


def cmd_lint(*extra: str) -> int:
    return run(PY, "-m", "ruff", "check", "src", "tests", "scripts", "tasks.py", *extra)


def cmd_test(*extra: str) -> int:
    return run(PY, "-m", "pytest", *extra)


def cmd_ingest(*extra: str) -> int:
    """Stage 1: python tasks.py ingest [--as-of YYYY-MM-DD] [--all-months] [--seed-cache PATH]"""
    return run(PY, "-m", "src.ingest", *extra)


def cmd_features(*extra: str) -> int:
    """Stage 2: python tasks.py features [--backfill] [--as-of YYYY-MM-DD] [--no-verify]"""
    return run(PY, "-m", "src.feature_store", *extra)


def cmd_train(*extra: str) -> int:
    """Stage 3: python tasks.py train [--walkforward | --live | --all]"""
    return run(PY, "-m", "src.train", *extra)


def cmd_monitor(*extra: str) -> int:
    """Stage 4: python tasks.py monitor [--decision YYYY-MM-DD [--through YYYY-MM-DD] | --alias champion]"""
    return run(PY, "-m", "src.monitor", *extra)


def cmd_replay(*extra: str) -> int:
    """Stage 5: python tasks.py replay [--through YYYY-MM-DD] [--no-mlflow]"""
    return run(PY, "-m", "src.replay", *extra)


def cmd_score(*extra: str) -> int:
    """Stage 6: python tasks.py score [--date YYYY-MM-DD] [--force]"""
    return run(PY, "-m", "src.score", *extra)


def cmd_serve(*extra: str) -> int:
    """Stage 6: the forecast API on http://127.0.0.1:8000 (Ctrl+C to stop)."""
    return run(PY, "-m", "src.api", *extra)


def cmd_promote(*extra: str) -> int:
    """Stage 6: python tasks.py promote [--yes] [--version N]   (shows the verdict; --yes moves the alias)"""
    return run(PY, "-m", "src.promotion", *extra)


def cmd_export(*extra: str) -> int:
    """Stage 6: write the champion to models/bundle/ for Docker."""
    return run(PY, "-m", "src.export", *extra)


def cmd_model_card(*extra: str) -> int:
    """Stage 6: generate models/MODEL_CARD.md from the registry."""
    return run(PY, "-m", "src.model_card", *extra)


def cmd_mlflow_ui(*extra: str) -> int:
    """Stage 3: open the MLflow UI on http://127.0.0.1:5000 (Ctrl+C to stop)."""
    from src.tracking import tracking_uri
    uri = tracking_uri(load_config())
    print(f"MLflow UI: http://127.0.0.1:5000   (backend {uri})")
    return run(PY, "-m", "mlflow", "ui", "--backend-store-uri", uri, "--port", "5000", *extra)


def cmd_config(*_: str) -> int:
    cfg = load_config()
    rows = [
        ("seed", cfg.seed),
        ("data", f"{cfg.data.start} -> {cfg.data.end or 'latest'}, {len(cfg.data.tickers)} tickers "
                 f"+ {cfg.data.benchmark}, {len(cfg.data.fred_series)} FRED series, "
                 f"macro lag {cfg.data.macro_lag_days} bday"),
        ("data_checks", f"max gap {cfg.data_checks.max_gap_days}d, "
                        f"stale run {cfg.data_checks.stale_run_days}d, "
                        f"min stocks {cfg.data_checks.min_stocks_per_date}, "
                        f"{sum(v == 'critical' for v in cfg.data_checks.severity.values())} critical / "
                        f"{sum(v == 'warning' for v in cfg.data_checks.severity.values())} warning rules"),
        ("features", f"{len(cfg.features.technical)} technical + {len(cfg.features.macro)} macro"),
        ("splits", f"horizon {cfg.splits.horizon_months}m, embargo {cfg.splits.embargo_months}m, "
                   f"validation {cfg.splits.validation_months}m, min train {cfg.splits.min_train_months}m, "
                   f"{cfg.splits.window}"),
        ("models", f"{', '.join(cfg.models.candidates)} + baseline {cfg.models.baseline} "
                   f"({cfg.models.baseline_feature})"),
        ("monitoring", f"PSI bins {cfg.monitoring.psi_bins}, bands {cfg.monitoring.psi_moderate}/"
                       f"{cfg.monitoring.psi_major}, KS alpha {cfg.monitoring.ks_alpha}, "
                       f"IC windows {cfg.monitoring.ic_windows}, macro window "
                       f"{cfg.monitoring.macro_window_months}m"),
        ("retrain", f"B every {cfg.retrain.schedule_months}m; C if >= {cfg.retrain.drift_min_features} "
                    f"major-drift features or IC{cfg.retrain.ic_window} < {cfg.retrain.ic_threshold} "
                    f"for {cfg.retrain.ic_breach_months}m; cooldown {cfg.retrain.cooldown_months}m"),
        ("promotion", f"last {cfg.promotion.eval_months}m, margin {cfg.promotion.min_ic_margin} rank IC"),
        ("replay", f"{cfg.replay.first_month} -> {cfg.replay.last_month or 'latest labeled month'}"),
        ("costs", f"{cfg.costs.bps_per_side} bps per side, {cfg.costs.n_buckets} buckets"),
        ("mlflow", f"{cfg.mlflow.tracking_uri}, experiment '{cfg.mlflow.experiment}', model "
                   f"'{cfg.mlflow.registered_model}', aliases {cfg.mlflow.champion_alias}/"
                   f"{cfg.mlflow.challenger_alias}"),
    ]
    print("Config OK: configs/base.yaml passed validation\n")
    w = max(len(k) for k, _ in rows)
    print(f"{'section'.ljust(w)} | settings")
    print(f"{'-' * w}-|-{'-' * 60}")
    for k, v in rows:
        print(f"{k.ljust(w)} | {v}")
    print(f"\nconfig hash (SHA-256): {config_hash(cfg)}")
    return 0


def not_built(stage: int):
    def _f(*_: str) -> int:
        print(f"Not built yet (Stage {stage}).")
        return 1
    return _f


COMMANDS = {
    "lint": cmd_lint,
    "test": cmd_test,
    "config": cmd_config,
    "ingest": cmd_ingest,
    "features": cmd_features,
    "train": cmd_train,
    "mlflow-ui": cmd_mlflow_ui,
    "monitor": cmd_monitor,
    "replay": cmd_replay,
    "score": cmd_score,
    "serve": cmd_serve,
    "promote": cmd_promote,
    "export": cmd_export,
    "model-card": cmd_model_card,
    "report": not_built(7),
}


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python tasks.py <command> [options]\ncommands: " + ", ".join(COMMANDS))
        return 2
    return COMMANDS[sys.argv[1]](*sys.argv[2:])


if __name__ == "__main__":
    sys.exit(main())
