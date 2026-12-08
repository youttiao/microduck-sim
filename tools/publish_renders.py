#!/usr/bin/env python3
"""Copy a renders root to the server that serves it.

The renders are gigabytes of video, images and pose buffers. They do not belong
in the website's repository -- git is the wrong place for them and the deploy
would carry them on every release -- so they live in their own directory on the
server and nginx serves them as static files.

The link to the server is not fast, so this is an rsync: it resumes, it only
sends what changed, and a second run costs nothing.

    python tools/publish_renders.py --out /path/to/renders
    python tools/publish_renders.py --out /path/to/renders --dry-run

It also checks the one thing that has to be true on the server for the pages
to show anything at all: nginx has to serve that directory under /renders/.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

DEFAULT_REMOTE_ROOT = "/var/lib/microduck-renders"


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="the renders root to copy")
    parser.add_argument("--host", default="dedirock18", help="where to copy it")
    parser.add_argument("--remote-root", default=DEFAULT_REMOTE_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not args.out.is_dir():
        print(f"no such directory: {args.out}", file=sys.stderr)
        return 1

    total = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file())
    count = sum(1 for p in args.out.rglob("*") if p.is_file())
    print(f"[publish] {count} files, {total / 1e6:.0f} MB -> {args.host}:{args.remote_root}")

    cmd = ["rsync", "-az", "--partial", "--info=progress2", "--human-readable"]
    # The same escape hatch the deploy scripts use: from a machine that cannot
    # reach the origin directly, the route goes through the other VPS.
    opts = os.environ.get("MICRODUCK_SSH_OPTS", "").strip()
    if opts:
        cmd += ["-e", f"ssh {opts}"]
    cmd += [str(args.out).rstrip("/") + "/", f"{args.host}:{args.remote_root}/"]
    if args.dry_run:
        cmd.insert(1, "--dry-run")
    print(" ".join(cmd), flush=True)
    result = run(cmd)
    if result.returncode != 0:
        print(f"[publish] rsync failed ({result.returncode})", file=sys.stderr)
        return result.returncode

    if args.dry_run:
        return 0

    # The one thing that has to be true for any of this to be visible.
    check = run(["ssh", *([os.environ["MICRODUCK_SSH_OPTS"]] if os.environ.get("MICRODUCK_SSH_OPTS") else []), args.host,
                 f"grep -c 'location /renders/' /etc/nginx/sites-available/microduck || true"],
                capture_output=True, text=True)
    found = check.stdout.strip()
    if found != "1":
        print(f"[publish] WARNING: nginx has no /renders/ location ({found!r}) — "
              f"the pages will show nothing", file=sys.stderr)
        return 1
    print("[publish] nginx serves /renders/ — done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
