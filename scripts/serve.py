#!/usr/bin/env python3
"""Run the simulator's HTTP service.

Thin wrapper over `md_sim.serve_cli`; the console script is `microduck-sim-serve`.

    python scripts/serve.py --root /var/lib/microduck-policies --port 8791
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.serve_cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
