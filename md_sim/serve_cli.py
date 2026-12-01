"""The service's command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from .render import RenderOptions
from .service import serve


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
    args = parser.parse_args(argv)

    options = RenderOptions(
        fps=args.fps, width=args.width, height=args.height, camera=args.camera
    )
    serve(args.root, host=args.host, port=args.port, cache_dir=args.cache_dir, options=options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
