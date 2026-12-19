"""Build a small serving bundle from SYNTHETIC data (used by the CI Docker test; no real data, no internet).

    python scripts/make_demo_bundle.py demo_bundle
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.export import export_bundle  # noqa: E402
from src.synthetic import generate_market  # noqa: E402
from src.train import live  # noqa: E402
from tests.conftest import synth_store  # noqa: E402


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo_bundle").resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cfg = synth_store(Path(tmp), generate_market())
        live(cfg)
        export_bundle(cfg, out)
    print(f"demo bundle: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
