#!/usr/bin/env python3
"""Render a MicroDuck policy ONNX to an mp4 preview.

Thin wrapper over `md_sim.cli`; the logic lives in the package so the console
script `render-policy` and this file are the same program.

    python scripts/render_policy.py --run-dir logs/rsl_rl/<exp>/<run> --out clip.mp4
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
