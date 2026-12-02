"""Pull published policies from the Hub into a policy root.

The simulator reads a **policy root**: one folder per policy, each holding the
published `manifest.json` and (when it is there) the `media/preview.mp4` the
publisher rendered. This script builds that root from the Hub, so the server
can serve a policy it did not train.

    uv run python tools/sync_from_hub.py --root /var/lib/microduck-policies

It is idempotent: a policy that is already there is left alone unless
`--force` is given. It never deletes anything — a policy that disappears from
the Hub stays on disk, because the catalogue and the simulator would then
disagree about what exists.

**The discovery has to be the same discovery the website uses.** The site asks
the simulator about a policy by name; if the simulator has never heard of that
name, it answers 404 and the page shows no simulator preview. The site finds a
policy by looking at its own account *and* at the whole Hub by tag, and admits
a repo only when it carries both `policy.onnx` and `manifest.json` — so this
does the same, rather than only looking under one owner (which finds nothing
at all while the site shows a thousand policies).

The Hub rate-limits anonymous callers by IP, so set `HF_TOKEN` for anything
beyond a handful of repos.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://huggingface.co"

#: The files a published policy is made of. `preview.mp4` is optional.
WANTED = ("policy.onnx", "manifest.json", "media/preview.mp4")

#: The file a policy is admitted by: both of these, or it is not a policy.
REQUIRED = ("policy.onnx", "manifest.json")

#: Where the preview clip can live in a published repo, best first.
CLIP_PATHS = ("media/preview.mp4", "preview.mp4", "replay.mp4")

#: A sidecar saying which repo a policy came from. Small, and it is what lets
#: the simulator fetch a policy's clip later without listing the Hub again.
REPO_SIDECAR = "hub.json"

#: The sync's own cache: what it already knows about each repo, so a second run
#: does not have to fetch a thousand manifests to learn their names again.
SYNC_INDEX = ".hub-sync-index.json"


def load_sync_index(root: Path) -> dict[str, dict]:
    try:
        payload = json.loads((root / SYNC_INDEX).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def save_sync_index(root: Path, index: dict[str, dict]) -> None:
    path = root / SYNC_INDEX
    try:
        temporary = path.with_name(path.name + ".part")
        temporary.write_text(json.dumps(index, indent=1, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    except OSError:
        pass

_NEXT_LINK = re.compile(r'<([^>]+)>;\s*rel="next"')


def _get(url: str, token: str | None, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        return resp.read()


def _get_json(url: str, token: str | None, timeout: float = 60.0):
    raw = _get(url, token, timeout)
    return json.loads(raw.decode("utf-8"))


def _list_pages(
    url: str,
    params: dict[str, str],
    token: str | None,
    max_pages: int = 50,
) -> list[dict]:
    """Every item a listing returns, following the Hub's cursor pages.

    The Hub paginates with a cursor and hands the next page back in the `Link`
    header. Ignoring it means silently dropping everything past the first page
    -- which is how a catalogue of a thousand policies turns into a catalogue
    of five hundred, with nothing in the logs to say so.
    """
    items: list[dict] = []
    next_url: str | None = url
    next_params: dict[str, str] | None = dict(params)
    pages = 0
    while next_url and pages < max_pages:
        query = "&".join(f"{k}={v}" for k, v in (next_params or {}).items())
        full = f"{next_url}?{query}" if query else next_url
        request = urllib.request.Request(full)
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=60.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            link = resp.headers.get("link") or resp.headers.get("Link") or ""
        if isinstance(payload, list):
            items.extend(item for item in payload if isinstance(item, dict))
        match = _NEXT_LINK.search(link)
        next_url = match.group(1) if match else None
        # The next page's URL already carries the cursor, so the original
        # parameters must not be sent again.
        next_params = None
        pages += 1
    return items


def _repo_files(item: dict) -> list[str]:
    """The file paths in a repo, as the listing reports them."""
    out = []
    for sibling in item.get("siblings") or []:
        name = sibling.get("rfilename") if isinstance(sibling, dict) else sibling
        if name:
            out.append(name)
    return out


def list_repos(
    owner: str | None,
    tags: tuple[str, ...],
    token: str | None,
    kinds: tuple[str, ...] = ("models", "spaces"),
) -> list[dict]:
    """Every repo worth looking at: our own account, plus the whole Hub by tag.

    Tag-independent on purpose: whether a repo is a policy is decided by its
    files, not by whether somebody remembered to tag it. The tags are the
    *discovery* scope -- how we find a stranger's repo at all -- and the file
    rule is the admission criterion. This is the website's rule, and the two
    have to agree.
    """
    repos: dict[str, dict] = {}

    def absorb(items: list[dict]) -> None:
        for item in items:
            repo_id = item.get("id") or item.get("modelId")
            if not repo_id or not isinstance(repo_id, str):
                continue
            files = _repo_files(item)
            existing = repos.get(repo_id)
            if existing is None or (not existing.get("files") and files):
                repos[repo_id] = {"id": repo_id, "files": files}

    if owner:
        for kind in kinds:
            absorb(_list_pages(
                f"{API}/api/{kind}",
                {"author": owner, "full": "true", "limit": "200"},
                token,
            ))

    for tag in tags:
        for kind in kinds:
            absorb(_list_pages(
                f"{API}/api/{kind}",
                {"filter": tag, "full": "true", "limit": "200"},
                token,
            ))

    return list(repos.values())


def is_policy(files: list[str]) -> bool:
    """A repo is a policy when it carries both of the files a policy needs."""
    return all(any(f == required for f in files) for required in REQUIRED)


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


def sync_repo(
    repo_id: str,
    root: Path,
    token: str | None,
    force: bool,
    files: list[str] | None = None,
    with_onnx: bool = True,
    with_clip: bool = True,
    cached: dict | None = None,
) -> tuple[str, str]:
    """Copy one published policy into the root. Returns (name, what happened).

    What gets copied is a choice with a cost: a published clip runs from a
    quarter of a megabyte to eleven, so copying all of them for a catalogue of
    a thousand policies is several gigabytes. The manifest is four kilobytes
    and carries the publisher's own render report — which is what the site
    asks about.

    `cached` is what a previous run already worked out about this repo. With
    it, a policy that is already on disk costs nothing: no fetch, no name to
    re-derive. That is what keeps a second sync of a thousand policies fast.
    """
    if cached and not force:
        name = cached.get("name") or policy_name(repo_id, cached.get("manifest"))
        if (root / name / "manifest.json").is_file():
            return name, "already there"

    known = files if files is not None else list_files(repo_id, token)
    if "manifest.json" not in known:
        return repo_id, "skipped (no manifest.json)"

    manifest: dict | None = None
    try:
        manifest = json.loads(_get(f"{API}/{repo_id}/raw/main/manifest.json", token).decode("utf-8"))
    except (urllib.error.URLError, ValueError):
        manifest = None

    name = policy_name(repo_id, manifest)
    folder = root / name
    target = folder / "manifest.json"

    if target.is_file() and not force:
        return name, "already there"

    folder.mkdir(parents=True, exist_ok=True)
    wanted = [f for f in WANTED if f in known]
    if not with_onnx:
        wanted = [f for f in wanted if f != "policy.onnx"]
    if not with_clip:
        wanted = [f for f in wanted if not f.startswith("media/")]
    for relative in wanted:
        destination = folder / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = _get(f"{API}/{repo_id}/resolve/main/{relative}", token)
        # Write it aside and move it into place: the service reads this root
        # while the sync writes it, and a half-written manifest is a policy
        # that answers with nonsense.
        temporary = destination.with_name(destination.name + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)

    sidecar = folder / REPO_SIDECAR
    temporary = sidecar.with_name(sidecar.name + ".part")
    temporary.write_text(json.dumps({"repo_id": repo_id, "files": known}, indent=2), encoding="utf-8")
    temporary.replace(sidecar)
    return name, "synced (" + ", ".join(wanted) + ")"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True, help="the policy root to fill")
    parser.add_argument("--owner", default=os.environ.get("HF_OWNER", "youttiao"),
                        help="our own account, listed in full (default: %(default)s)")
    parser.add_argument("--no-owner", action="store_true",
                        help="skip our own account and find the Hub by tag only")
    parser.add_argument("--tags", default=os.environ.get("HF_DISCOVER_TAGS", "microduck,microduck-policy"),
                        help="comma-separated discovery tags; the website uses the same list "
                             "(default: %(default)s)")
    parser.add_argument("--kinds", default="models,spaces",
                        help="comma-separated repo kinds to look at (default: %(default)s)")
    parser.add_argument("--no-onnx", action="store_true",
                        help="do not download the weights, only the manifest and the clip")
    parser.add_argument("--manifest-only", action="store_true",
                        help="download only the manifest: four kilobytes a policy, against "
                             "megabytes for the clip")
    parser.add_argument("--limit", type=int, default=0,
                        help="stop after this many repos (0 = no limit)")
    parser.add_argument("--force", action="store_true", help="re-download what is already there")
    parser.add_argument("--repo", action="append", default=None,
                        help="sync just this repo id (repeatable); skips the listing")
    args = parser.parse_args(argv)

    token = os.environ.get("HF_TOKEN") or None
    args.root.mkdir(parents=True, exist_ok=True)

    tags = tuple(t.strip() for t in args.tags.split(",") if t.strip())
    kinds = tuple(k.strip() for k in args.kinds.split(",") if k.strip())

    repo_ids = args.repo
    files_by_repo: dict[str, list[str]] = {}
    if not repo_ids:
        try:
            repos = list_repos(None if args.no_owner else args.owner, tags, token, kinds)
        except urllib.error.URLError as exc:
            print(f"[sync] the Hub did not answer: {exc}", file=sys.stderr)
            return 2
        policies = [r for r in repos if is_policy(r.get("files") or [])]
        print(f"[sync] {len(policies)} of {len(repos)} repos carry a policy "
              f"(owner={args.owner if not args.no_owner else 'none'}, tags={','.join(tags)})")
        if args.limit:
            policies = policies[: args.limit]
        repo_ids = [r["id"] for r in policies]
        files_by_repo = {r["id"]: r.get("files") or [] for r in policies}

    failures = 0
    index = load_sync_index(args.root)
    for repo_id in repo_ids:
        try:
            name, what = sync_repo(
                repo_id, args.root, token, args.force,
                files=files_by_repo.get(repo_id),
                with_onnx=not args.no_onnx,
                with_clip=not args.manifest_only,
                cached=index.get(repo_id),
            )
        except (urllib.error.URLError, OSError, ValueError) as exc:
            print(f"[sync] {repo_id}: FAILED — {exc}", file=sys.stderr)
            failures += 1
            continue
        index[repo_id] = {
            "name": name,
            "files": files_by_repo.get(repo_id, []),
            "manifest": _read_manifest_if_there(args.root, name),
        }
        print(f"[sync] {repo_id} -> {name}: {what}")
        time.sleep(0.2)  # the Hub is happier when you are not in a hurry

    save_sync_index(args.root, index)
    print(f"[sync] the index holds {len(index)} repos")

    return 1 if failures else 0


def _read_manifest_if_there(root: Path, name: str) -> dict:
    """The manifest we just wrote, for the index."""
    try:
        payload = json.loads((root / name / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


if __name__ == "__main__":
    raise SystemExit(main())
