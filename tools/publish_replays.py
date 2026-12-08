#!/usr/bin/env python3
"""Record the replays the website is missing, verify them, and say what to commit.

The whole flow in one command:

  1. work out which published policies should have a replay -- `--from-site` asks
     the live site, otherwise the committed target list is used as it is;
  2. record the ones that have none, from the same rollout that made their clip;
  3. verify everything now on disk;
  4. say exactly what changed in the website's repository, and how to commit it.

It never pushes. Pushing the website's `main` deploys it, so that stays a
deliberate act.

    $env:HF_TOKEN = (Get-Content "$env:USERPROFILE\\.cache\\huggingface\\token" -Raw).Trim()
    python tools/publish_replays.py --from-site https://microduck.20231114.xyz
    python tools/publish_replays.py                 # use the committed target list
    python tools/publish_replays.py --all           # re-record everything
    python tools/publish_replays.py --commit        # also commit the website repository
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_replays  # noqa: E402
import verify_replays  # noqa: E402
from replay_common import PLATFORM, REPLAY_DIR, TARGETS  # noqa: E402

#: The fields `tools/list_replay_targets.py` writes, in the order it writes them,
#: so the file does not churn when the two producers are used interchangeably.
TARGET_FIELDS = ("slug", "repo_id", "name", "klass", "preview_url", "task_id")

#: What the site does NOT know: how a policy has to be driven. A slot policy
#: whose command channel is not a velocity (the flamingo's twist slots carry
#: [flag, side, 0]) has to be recorded with its own command, and only this
#: repository knows what that command is. These fields are therefore carried
#: over from the committed target list when the list is refreshed from the site
#: -- a refresh that dropped them would silently re-record those policies with
#: the default gait command, which is a command they never saw.
LOCAL_FIELDS = ("twist", "duration_s", "note")


def local_overrides() -> dict[str, dict]:
    """The per-policy settings the committed target list already carries."""
    try:
        payload = json.loads(TARGETS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(payload, list):
        return {}
    return {
        t.get("slug"): {k: t[k] for k in LOCAL_FIELDS if k in t}
        for t in payload
        if isinstance(t, dict) and t.get("slug")
    }


def targets_from_site(site: str) -> list[dict]:
    """The policies the live site says are ours, in the shape the exporter reads."""
    url = site.rstrip("/") + "/api/catalogue"
    request = urllib.request.Request(url, headers={"User-Agent": "microduck-replay-export"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise SystemExit(f"cannot read {url} ({exc})")
    except ValueError as exc:
        raise SystemExit(f"{url} did not answer with JSON ({exc})")

    policies = payload.get("policies")
    if not isinstance(policies, list):
        raise SystemExit(f"{url} has no `policies` list")
    ours = [p for p in policies if p.get("ours")]
    if not ours:
        raise SystemExit(f"{url} lists no policy as ours -- is `ours` in the API yet?")

    keep = local_overrides()
    targets = []
    for p in ours:
        target = {
            "slug": p.get("slug"),
            "repo_id": p.get("repo"),
            "name": p.get("name"),
            "klass": p.get("class"),
            "preview_url": p.get("preview_url"),
            "task_id": p.get("task_id"),
        }
        target.update(keep.get(target["slug"] or "", {}))
        targets.append(target)
    return sorted(targets, key=lambda t: t["slug"] or "")


def _git(*args: str) -> tuple[int, str]:
    try:
        done = subprocess.run(
            ["git", "-C", str(PLATFORM), *args],
            capture_output=True, text=True, check=False,
        )
    except OSError as exc:
        return 1, f"cannot run git ({exc})"
    return done.returncode, (done.stdout or done.stderr).strip()


def report_website_changes(commit: bool) -> int:
    """What the recording changed in the website's repository, and what to do with it."""
    code, status = _git("status", "--porcelain")
    if code != 0:
        print(f"\n{PLATFORM} is not a git checkout I can read ({status}); "
              "the data is written, but nothing was committed")
        return 0
    if not status:
        print(f"\n{PLATFORM} is unchanged -- there was nothing to record")
        return 0

    print(f"\nchanged in {PLATFORM}:")
    for line in status.splitlines():
        print(f"  {line}")
    _, stat = _git("diff", "--stat")
    if stat:
        print("\n" + stat)

    if not commit:
        print("\ncommit it with:")
        print(f"  git -C {PLATFORM} add app/static/replay")
        print(f"  git -C {PLATFORM} commit -F <message>")
        print("pushing main deploys the site, so that part is left to you")
        return 0

    message = "三维回放：按当前导出器重新录制\n\n" + stat.replace("\n", "\n  ").strip()
    _git("add", "app/static/replay")
    code, output = _git("commit", "-m", message)
    print("\n" + (output or "(nothing to commit)"))
    if code != 0:
        return 1
    print("committed; pushing main deploys the site, so that part is left to you")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-site", default=None, metavar="URL",
                    help="ask the live site's /api/catalogue which policies are ours, "
                         "and write that list to the target file")
    ap.add_argument("--all", action="store_true", help="re-record every target")
    ap.add_argument("--only", default=None, help="re-record just this slug")
    ap.add_argument("--allow-gaps", action="store_true",
                    help="do not fail when a target still has no replay afterwards")
    ap.add_argument("--commit", action="store_true",
                    help="commit the website's replay directory (never pushes)")
    args = ap.parse_args(argv)

    if not os.environ.get("HF_TOKEN"):
        print("warning: HF_TOKEN is not set -- the Hub will rate-limit by IP and the "
              "download may fail", file=sys.stderr)

    if args.from_site:
        targets = targets_from_site(args.from_site)
        TARGETS.write_text(json.dumps(targets, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{len(targets)} target(s) from {args.from_site} -> {TARGETS}")

    export_argv = ["--out", str(REPLAY_DIR), "--targets", str(TARGETS)]
    if args.all:
        export_argv.append("--all")
    if args.only:
        export_argv += ["--only", args.only]

    print("\n=== recording")
    code = export_replays.main(export_argv)
    if code != 0:
        print("\nthe recording failed; nothing was verified or committed")
        return code

    print("\n=== verifying")
    verify_argv = ["--replay-dir", str(REPLAY_DIR), "--targets", str(TARGETS)]
    if not args.allow_gaps:
        verify_argv.append("--require-all")
    code = verify_replays.main(verify_argv)
    if code != 0:
        print("\nthe data on disk did not pass; nothing was committed")
        return code

    return report_website_changes(args.commit)


if __name__ == "__main__":
    raise SystemExit(main())
