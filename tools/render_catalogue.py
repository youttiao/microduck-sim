#!/usr/bin/env python3
"""Render the whole catalogue on a machine that can afford it.

The website shows a preview for a policy in two ways: the clip the publisher
uploaded with the policy, or -- when there is none -- a clip the simulator
renders on demand. The second one is what is missing for most of the catalogue,
and it is missing for a reason: the simulator runs on the website's own box,
which has one core, no GPU and about a gigabyte of RAM. A render there takes
minutes and 600 MB, so that box is configured to refuse (`RENDER_MODE=published-only`)
and the site says so honestly instead of hanging.

That refusal is right for a box with one core and wrong for a workstation. So
the rendering moves here: this tool downloads every policy in the catalogue,
runs it in the same simulator the website uses, and writes the results where
the simulator can serve them as if they had been published with the policy.

What it writes, under `--out`:

    clips/<policy_id>.mp4        the preview clip
    thumbs/<policy_id>.jpg       a poster frame, for the catalogue grid
    replay/<policy_id>.bin       the body poses, for the 3D view
    replay/<policy_id>.json      the replay document
    replay/<policy_id>.camera.bin the point the camera looked at, per frame
    meta/<policy_id>.json        the render report
    index.json                   what rendered, what failed, and why

Nothing here talks to the website. It is a batch job: it renders, it records
what happened, and it can be run again to fill the gaps -- a policy whose
output already exists is skipped, so an interrupted run continues where it
stopped.

    python tools/render_catalogue.py --out /var/lib/microduck-renders --workers 6
    python tools/render_catalogue.py --out ... --limit 20      # a trial run
    python tools/render_catalogue.py --out ... --only backflip  # one policy
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
SIM = HERE.parent
sys.path.insert(0, str(SIM))

HF = "https://huggingface.co"
DEFAULT_CATALOGUE = "https://microduck.20231114.xyz/api/catalogue?limit=0"

#: Where the downloaded policies are kept between runs. A re-run after a
#: failure should not download the world again.
DEFAULT_CACHE = Path(os.environ.get("MICRODUCK_RENDER_CACHE")
                     or SIM.parent.parent / "share" / "render_cache")

#: The camera the catalogue is rendered with. The default ("front") is flat and
#: hides the feet behind the body, which is the one thing a gait preview has to
#: show; "iso" is a three-quarter view from 30 degrees above.
DEFAULT_CAMERA = "iso"

#: How long to wait for one file from the Hub.
HTTP_TIMEOUT_S = 180


# --------------------------------------------------------------------------------------
# the catalogue


def fetch_catalogue(url: str) -> list[dict]:
    """The policies the site lists, as the site itself sees them."""
    req = Request(url, headers={"User-Agent": "microduck-render-catalogue"})
    with urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    return list(data.get("policies") or [])


def fetch_file(repo_id: str, path: str, dest: Path, token: str | None = None) -> None:
    """One file from a Hub repo, into a file."""
    url = f"{HF}/{repo_id}/resolve/main/{path}"
    req = Request(url, headers={"User-Agent": "microduck-render-catalogue"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urlopen(req, timeout=HTTP_TIMEOUT_S) as r:
        with tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
    tmp.replace(dest)


# --------------------------------------------------------------------------------------
# one policy


def _policy_id(repo_id: str, manifest: dict) -> str:
    """The id the simulator knows this policy by.

    The same rule the simulator's own sync uses, and the same rule the website
    uses when it asks the simulator for a clip: the manifest's name, or the
    repository's name with the `microduck-` prefix removed.
    """
    name = manifest.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    return repo_id.rsplit("/", 1)[-1].removeprefix("microduck-")


def _write_replay(directory: Path, slug: str, repo_id: str, result, meta: dict,
                  onnx: Path) -> None:
    """Write one rollout's poses in the format the website's replay viewer reads.

    The layout is the website's own, unchanged: `frames x bodies x 7` float32,
    body-major, `[x, y, z, qw, qx, qy, qz]`, plus a separate file holding the
    point the camera looked at in each frame. The viewer rebuilds the duck from
    these and the scene's meshes, which is why a 3D view costs a few hundred
    kilobytes instead of a video.
    """
    import hashlib

    import numpy as np

    poses = np.asarray(result.poses, dtype="<f4")
    frames, bodies = int(poses.shape[0]), int(poses.shape[1])
    pose_file = f"{slug}.bin"
    (directory / pose_file).write_bytes(poses.tobytes())

    camera_file = f"{slug}.camera.bin"
    lookats = np.asarray(result.cameras, dtype="<f4")[:, 0:3]
    (directory / camera_file).write_bytes(lookats.tobytes())

    # The camera is a fixed angle around a point that follows the duck, so the
    # first frame's offset and direction are the camera's.
    first = np.asarray(result.cameras[0], dtype="<f4")
    offset = [round(float(v), 6) for v in first[3:6]]
    forward = [round(float(v), 6) for v in first[6:9]]
    distance = float(np.linalg.norm(first[3:6]))

    digest = hashlib.sha256(onnx.read_bytes()).hexdigest()
    doc = {
        "slug": slug,
        "repo_id": repo_id,
        "name": meta.get("policy_id") or slug,
        "klass": (meta.get("install_class") or "").upper() or None,
        "scene": meta.get("scene") or "walk",
        "frames": frames,
        "bodies": bodies,
        "hz": 25,
        "camera": {
            "offset": offset,
            "forward": forward,
            "distance": distance,
            "fovy": 45.0,
            "lookat_z": 0.12,
            "file": camera_file,
            "bytes": frames * 3 * 4,
        },
        "duration_s": meta.get("duration_s"),
        "duck_time_s": meta.get("duck_time_s"),
        "fell_over": meta.get("fell_over"),
        "fell_at_frame": meta.get("fell_at_frame"),
        "min_up_z": meta.get("min_up_z"),
        "min_trunk_z": meta.get("min_trunk_z"),
        "handed_back": meta.get("handed_back"),
        "handed_back_at_phi": meta.get("handed_back_at_phi"),
        "period_used_s": meta.get("period_used_s"),
        "period_trained_s": meta.get("period_trained_s"),
        "motion_completes_at_phi": meta.get("motion_completes_at_phi"),
        "command": meta.get("command") or {},
        "notes": meta.get("notes") or [],
        "renderer_version": "2",
        "renderer_commit": _renderer_commit(),
        "onnx_sha256": digest,
        "poseFile": pose_file,
        "poseBytes": frames * bodies * 7 * 4,
        "recorded": meta.get("rendered_on"),
    }
    (directory / f"{slug}.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")


def _renderer_commit() -> str | None:
    """The commit the renderer was at, so a recording can be traced."""
    import subprocess

    try:
        out = subprocess.run(["git", "-C", str(SIM), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def render_one(job: dict) -> dict:
    """Render one policy and write everything the website can show.

    Runs in a worker process. Returns a record of what happened; it never
    raises, because one policy that cannot be rendered must not stop the batch.
    """
    from md_sim.policy import load_spec
    from md_sim.render import RenderOptions, render
    from md_sim.video import write_mp4

    repo_id = job["repo"]
    out = Path(job["out"])
    cache = Path(job["cache"])
    camera = job["camera"]
    want_video = job["video"]
    slug = job["slug"]

    record: dict = {"repo": repo_id, "slug": slug, "name": job.get("name"),
                    "task_id": job.get("task_id"), "servos": job.get("servos")}

    pid = None
    try:
        folder = cache / repo_id.replace("/", "__")
        folder.mkdir(parents=True, exist_ok=True)
        onnx = folder / "policy.onnx"
        manifest_path = folder / "manifest.json"
        token = job.get("token")
        if not onnx.is_file():
            fetch_file(repo_id, "policy.onnx", onnx, token)
        if not manifest_path.is_file():
            fetch_file(repo_id, "manifest.json", manifest_path, token)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        pid = _policy_id(repo_id, manifest)
        record["policy_id"] = pid
        record["site_name"] = job.get("name")

        # Everything is filed under the site's own slug: it is unique (two
        # policies by different people can share a name), and it is what the
        # website addresses a policy by, so the URL needs no mapping.
        clip = out / "clips" / f"{slug}.mp4"
        thumb = out / "thumbs" / f"{slug}.jpg"
        meta_path = out / "meta" / f"{slug}.json"
        replay_dir = out / "replay"
        replay_doc = replay_dir / f"{slug}.json"
        if (clip.is_file() and thumb.is_file() and replay_doc.is_file()
                and not job.get("force")):
            record["status"] = "skipped"
            return record

        spec = load_spec(pid, onnx, folder)
        options = RenderOptions(
            fps=25,
            width=job.get("width", 480),
            height=job.get("height", 360),
            camera=camera,
            record_poses=True,
        )
        t0 = time.perf_counter()
        result = render(spec, options)
        wall = time.perf_counter() - t0

        clip.parent.mkdir(parents=True, exist_ok=True)
        thumb.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        if want_video and result.frames:
            write_mp4(clip, result.frames, fps=options.fps)
        elif clip.exists():
            clip.unlink()

        # The poster frame: the middle of the clip, where the duck is doing
        # something rather than standing still at the start.
        if result.frames:
            from PIL import Image

            idx = len(result.frames) // 2
            Image.fromarray(result.frames[idx]).save(thumb, quality=82)

        meta = dict(result.meta)
        meta["repo_id"] = repo_id
        meta["slug"] = slug
        meta["policy_id"] = pid
        meta["source"] = "catalogue-render"
        meta["camera"] = camera
        meta["rendered_on"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

        # The 3D replay: the same rollout's body poses, in the format the
        # website's replay viewer already reads. It costs nothing here -- the
        # poses are already in memory -- and it is the part that cannot be
        # produced later without rendering the policy again.
        if result.poses:
            replay_dir.mkdir(parents=True, exist_ok=True)
            _write_replay(replay_dir, slug, repo_id, result, meta, onnx)

        record["status"] = "ok"
        record["wall_s"] = round(wall, 2)
        record["frames"] = len(result.frames)
        record["fell_over"] = meta.get("fell_over")
        record["duration_s"] = meta.get("duration_s")
        record["clip_bytes"] = clip.stat().st_size if clip.is_file() else 0
        return record

    except (HTTPError, URLError, OSError, ValueError, KeyError, RuntimeError) as exc:
        record["status"] = "failed"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["policy_id"] = pid
        return record
    except Exception:  # noqa: BLE001 -- one bad policy must not stop the batch
        record["status"] = "failed"
        record["error"] = traceback.format_exc(limit=4)
        record["policy_id"] = pid
        return record


# --------------------------------------------------------------------------------------
# the batch


def plan_jobs(policies: list[dict], args: argparse.Namespace) -> list[dict]:
    jobs = []
    for p in policies:
        if args.only and p.get("slug") not in args.only and p.get("name") not in args.only:
            continue
        if not args.include_has_preview and p.get("preview_url"):
            # It already has a clip of its own. Ours would be a second opinion on
            # a picture that is already there.
            continue
        jobs.append({
            "repo": p["repo"],
            "slug": p.get("slug"),
            "name": p.get("name"),
            "task_id": p.get("task_id"),
            "servos": p.get("servos"),
            "out": str(args.out),
            "cache": str(args.cache),
            "camera": args.camera,
            "video": not args.no_video,
            "force": args.force,
            "token": args.token,
        })
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True, help="the renders root")
    parser.add_argument("--catalogue", default=DEFAULT_CATALOGUE,
                        help="where to read the catalogue from")
    parser.add_argument("--workers", type=int, default=6, help="parallel renders")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many")
    parser.add_argument("--only", action="append", default=[],
                        help="render only this slug or name (repeatable)")
    parser.add_argument("--camera", default=DEFAULT_CAMERA)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--force", action="store_true", help="re-render what exists")
    parser.add_argument("--no-video", action="store_true", help="posters and poses only")
    parser.add_argument("--include-has-preview", action="store_true",
                        help="also render policies that already have a clip")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"),
                        help="a Hub token, for the rate limit")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    args.cache.mkdir(parents=True, exist_ok=True)

    policies = fetch_catalogue(args.catalogue)
    jobs = plan_jobs(policies, args)
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"[catalogue] {len(policies)} policies, {len(jobs)} to render "
          f"({args.workers} workers, camera={args.camera})", flush=True)

    records: list[dict] = []
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(render_one, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                rec = future.result()
            except Exception as exc:  # noqa: BLE001
                rec = {"repo": job["repo"], "status": "failed",
                       "error": f"{type(exc).__name__}: {exc}"}
            records.append(rec)
            done += 1
            if rec.get("status") == "ok":
                print(f"[{done}/{len(jobs)}] {rec.get('policy_id') or rec['repo']} "
                      f"{rec.get('wall_s')}s {rec.get('frames')}f "
                      f"fell={rec.get('fell_over')}", flush=True)
            elif rec.get("status") == "skipped":
                print(f"[{done}/{len(jobs)}] {rec.get('policy_id')} (already done)", flush=True)
            else:
                print(f"[{done}/{len(jobs)}] {rec.get('policy_id') or rec['repo']} FAILED: "
                      f"{str(rec.get('error'))[:200]}", flush=True)

    ok = sum(1 for r in records if r.get("status") == "ok")
    skipped = sum(1 for r in records if r.get("status") == "skipped")
    failed = [r for r in records if r.get("status") == "failed"]
    index = {
        "rendered": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "camera": args.camera,
        "ok": ok,
        "skipped": skipped,
        "failed": len(failed),
        "wall_s": round(time.time() - t0, 1),
        "policies": {r["slug"]: {"repo": r["repo"], "policy_id": r.get("policy_id"),
                                "name": r.get("name"), "task_id": r.get("task_id"),
                                "servos": r.get("servos"),
                                "fell_over": r.get("fell_over"),
                                "duration_s": r.get("duration_s")}
                     for r in records if r.get("slug")},
        "failures": failed,
    }
    (args.out / "index.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[done] {ok} rendered, {skipped} already there, {len(failed)} failed "
          f"in {index['wall_s']}s -> {args.out/'index.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
