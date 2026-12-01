"""Pull published policies from the Hub into a policy root.

The simulator reads a **policy root**: one folder per policy, each holding
`policy.onnx`, the published `manifest.json`, and (when there is one) the
`media/preview.mp4` the publisher rendered. This script builds that root from
the Hub, so the server can serve a policy it did not train.

    uv run python tools/sync_from_hub.py --root /var/lib/microduck-policies

It is idempotent: a policy that is already there is left alone unless
`--force` is given. It never deletes anything — a policy that disappears from
the Hub stays on disk, because the catalogue and the simulator would then
disagree about what exists.

The Hub rate-limits anonymous callers by IP, so set `HF_TOKEN` for anything
beyond a handful of repos.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://huggingface.co"

#: The files a published policy is made of. `preview.mp4` is optional.
WANTED = ("policy.onnx", "manifest.json", "media/preview.mp4")


def _get(url: str, token: str | None, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return resp.read()


def _get_json(url: str, token: str | None, timeout: float = 60.0):
    raw = _get(url, token, timeout)
    return json.loads(raw.decode("utf-8"))


def list_repos(owner: str, tag: str, token: str | None) -> list[dict]:
    """Every model repo under an owner that carries the tag."""
    url = f"{API}/api/models?author={owner}&full=true&limit=200"
    repos = _get_json(url, token)
    out = []
    for repo in repos if isinstance(repos, list) else []:
        tags = repo.get("tags") or repo.get("_tags") or []
        if tag in tags:
            out.append(repo)
    return out


def list_files(repo_id: str, token: str | None) -> list[str]:
    """The file paths in a repo's main branch."""
    url = f"{API}/api/models/{repo_id}/tree/main?recursive=true"
    entries = _get_json(url, token)
    out = []
    for entry in entries if isinstance(entries, list) else []:
        if entry.get("type") == "file" and entry.get("path"):
            out.append(entry["path"])
    return out


def policy_name(repo_id: str, manifest: dict | None) -> str:
    """The name a policy is known by.

    The same rule the website uses: the manifest's own name, else the repo's
    last segment without the `microduck-` prefix. The two have to agree, or the
    site asks the simulator about a policy it cannot find.
    """
    if isinstance(manifest, dict):
        stated = manifest.get("name")
        if isinstance(stated, str) and stated.strip():
            return stated.strip()
    return repo_id.rsplit("/", 1)[-1].removeprefix("microduck-")


def sync_repo(repo_id: str, root: Path, token: str | None, force: bool) -> tuple[str, str]:
    """Copy one published policy into the root. Returns (name, what happened)."""
    files = list_files(repo_id, token)
    if "policy.onnx" not in files:
        return repo_id, "skipped (no policy.onnx)"

    manifest: dict | None = None
    if "manifest.json" in files:
        try:
            manifest = json.loads(_get(f"{API}/{repo_id}/raw/main/manifest.json", token).decode("utf-8"))
        except (urllib.error.URLError, ValueError):
            manifest = None

    name = policy_name(repo_id, manifest)
    folder = root / name
    target = folder / "policy.onnx"

    if target.is_file() and not force:
        return name, "already there"

    folder.mkdir(parents=True, exist_ok=True)
    wanted = [f for f in WANTED if f in files]
    for relative in wanted:
        destination = folder / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = _get(f"{API}/{repo_id}/resolve/main/{relative}", token)
        destination.write_bytes(data)
    return name, "synced (" + ", ".join(wanted) + ")"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the policy root to fill")
    parser.add_argument("--owner", default=os.environ.get("HF_OWNER", "youttiao"))
    parser.add_argument("--tag", default=os.environ.get("HF_TAG", "microduck"))
    parser.add_argument("--force", action="store_true", help="re-download what is already there")
    parser.add_argument("--repo", action="append", default=None,
                        help="sync just this repo id (repeatable); skips the listing")
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN") or None
    args.root.mkdir(parents=True, exist_ok=True)

    repo_ids = args.repo
    if not repo_ids:
        try:
            repo_ids = [r.get("id") or r.get("modelId") for r in list_repos(args.owner, args.tag, token)]
        except urllib.error.URLError as exc:
            print(f"[sync] the Hub did not answer: {exc}", file=sys.stderr)
            return 2
        repo_ids = [r for r in repo_ids if r]
        print(f"[sync] {len(repo_ids)} repos tagged {args.tag} under {args.owner}")

    failures = 0
    for repo_id in repo_ids:
        try:
            name, what = sync_repo(repo_id, args.root, token, args.force)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"[sync] {repo_id}: FAILED — {exc}", file=sys.stderr)
            failures += 1
            continue
        print(f"[sync] {repo_id} -> {name}: {what}")
        time.sleep(0.2)  # the Hub is happier when you are not in a hurry

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
