"""Stage 6 - Export the champion as a portable folder (used by Docker; nothing else needs it).

Why: the MLflow database stores absolute artifact paths (file:///D:/...), which do not exist inside a Linux
container. The bundle holds only relative paths:

    models/bundle/
      champion.json      version, tags, model_path        <- replaced LAST, in one step
      config.json        the validated settings
      models/v<N>/       the MLflow model folder
      features/          the feature files (features/*.parquet)
      snapshots/<date>/manifest.json   for the data-quality check

Run it again after a promotion; a running container notices the new version by itself.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from src.config import Config, load_config, resolve, setup_logging


def _replace(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def _sync(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def export_bundle(cfg: Config, out: Path | None = None) -> Path:
    import mlflow

    from src.registry import get_alias_version
    from src.tracking import setup_mlflow
    setup_mlflow(cfg)
    alias, name = cfg.mlflow.champion_alias, cfg.mlflow.registered_model
    mv = get_alias_version(cfg, alias)
    if mv is None:
        raise LookupError(f"no @{alias} in {name}; run `python tasks.py train --live`")
    out = Path(out) if out else resolve(cfg.serving.bundle_dir)
    rel = f"models/v{mv.version}"
    model_dir, part = out / rel, out / f"{rel}.part"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(f"models:/{name}/{mv.version}", dst_path=str(part))
    shutil.rmtree(model_dir, ignore_errors=True)
    os.replace(part, model_dir)
    for p in (resolve(cfg.data.features_dir) / "features").glob("*.parquet"):
        _sync(p, out / "features" / "features" / p.name)
    for p in resolve(cfg.data.snapshot_dir).glob("*/manifest.json"):
        _sync(p, out / "snapshots" / p.parent.name / "manifest.json")
    _replace(out / "config.json", json.dumps(cfg.model_dump(mode="json"), indent=1))
    _replace(out / "champion.json", json.dumps({"registered_model": name, "alias": alias, "version": str(mv.version),
                                                "model_path": rel, "tags": dict(mv.tags)}, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 6: export the champion for Docker")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    out = export_bundle(load_config(args.config), args.out)
    files = [p for p in out.rglob("*") if p.is_file()]
    v = json.loads((out / "champion.json").read_text(encoding="utf-8"))["version"]
    print(f"champion version {v} -> {out}  ({len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
