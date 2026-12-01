"""Which renderer produced a report.

A published report is a **snapshot**: it was made by whatever renderer was
current when the policy was published, and it does not refresh itself when the
renderer is fixed. The 2026-12-01 gravity fix is the case in point — every
report published before it describes a duck that fell over, and nothing in the
report says so.

So the report says which renderer made it. The site can then tell a stale
snapshot from a fresh one, instead of showing numbers it cannot vouch for.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

#: Bumped by hand whenever the renderer's OUTPUT changes — what the policy is
#: fed, what counts as a fall, what the report says. The commit says which code
#: produced it; this says whether two reports can be compared at all.
RENDERER_VERSION = "2"


def renderer_version() -> str:
    """The renderer's version — the part two reports can be compared by.

    Deliberately plain, and deliberately the same wherever the code runs: the
    server gets a tarball and has no `.git`, so a stamp that carried the commit
    would read `"2"` there and `"2@42f4768"` on the training box. The same
    renderer, two strings — and a site comparing the whole string would call
    every published snapshot stale and re-render in a loop.
    """
    return RENDERER_VERSION


def renderer_commit() -> str | None:
    """The short commit of the checkout this package sits in, if there is one.

    A fingerprint of the exact build, not a version: use it to answer "which
    build made this?", never "is this current?".
    """
    return _commit()


def renderer_stamp() -> str:
    """Version and commit together, for a human reading a log."""
    commit = _commit()
    return f"{RENDERER_VERSION}" if not commit else f"{RENDERER_VERSION}@{commit}"


def _commit() -> str | None:
    """The short commit of the checkout this package sits in, if there is one.

    The server gets the code as a tarball, so there is no `.git` there and the
    stamp falls back to the version alone. The training box, where a policy is
    actually rendered and published, is a checkout — so that is where the commit
    comes from, and that is the snapshot the site has to reason about.
    """
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None
