"""The service's command line."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .render import RenderOptions
from .service import RENDER_MODES, serve


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Serve the MicroDuck policy simulator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, required=True, help="the policy root directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--camera", default="front")
    parser.add_argument("--render-mode", choices=RENDER_MODES,
                        default=os.environ.get("RENDER_MODE", "on-demand"),
                        help="on-demand renders a policy that has no published clip; "
                             "published-only serves only what was published")
    parser.add_argument("--slow-fps", type=int, default=8,
                        help="the frame rate of the slow-motion clip (default 8)")
    args = parser.parse_args(argv)

    options = RenderOptions(
        fps=args.fps, width=args.width, height=args.height, camera=args.camera
    )
    serve(args.root, host=args.host, port=args.port, cache_dir=args.cache_dir,
          options=options, render_mode=args.render_mode, slow_fps=args.slow_fps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
