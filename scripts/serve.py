#!/usr/bin/env python3
"""Run the simulator's HTTP service.

    python scripts/serve.py --root /var/lib/microduck-policies --port 8791

The policy root holds one folder per policy, each with a `policy.onnx` and (usually) a
`manifest.json`. The service reads the manifest for the install class and the phase
period, and the run's `params/env.yaml` for the period the policy was trained at.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.render import RenderOptions  # noqa: E402
from md_sim.service import serve  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the policy root directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--camera", default="front")
    args = parser.parse_args(argv)

    options = RenderOptions(
        fps=args.fps, width=args.width, height=args.height, camera=args.camera
    )
    serve(args.root, host=args.host, port=args.port, cache_dir=args.cache_dir, options=options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
