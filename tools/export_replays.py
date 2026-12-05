#!/usr/bin/env python3
"""Record each published policy's rollout so the website can replay it in 3D.

The site already shows a clip per policy. A clip is a flat picture of one camera
angle: you cannot see what the legs are doing from the side, or how far the duck
actually travelled, or whether the feet leave the floor. This records the *same*
simulation in a form a browser can rebuild in three dimensions and turn around.

**Same rollout, not a second one.** The poses come out of `md_sim.render`, at the
same instants the pixels are rendered, from the same run. A replay that came from
a second rollout would be free to disagree with the clip beside it, and the two
disagreeing on the same page is worse than having no 3D view at all.

**The weights are the published ones.** Each policy is pulled from the Hub and its
sha256 recorded, so a replay can never be traced to a local run directory that
happens to have the same name.

**The meshes are an adaptation of Pollen Robotics' model files**, which are
CC BY-NC-SA 4.0 (non-commercial, share-alike). They are decimated here, so the
adaptation carries the same licence and needs the attribution written next to it.

    $env:HF_TOKEN = (Get-Content "$env:USERPROFILE\\.cache\\huggingface\\token" -Raw).Trim()
    python D:\\duck\\repos\\microduck-sim\\tools\\export_replays.py --only expressive-cmu43t01walk
    python D:\\duck\\repos\\microduck-sim\\tools\\export_replays.py

Writes into the website's static directory:

    scene-<scene>.json / .bin   the robot: bodies, geoms, decimated meshes
    <slug>.json / .bin          one policy's body poses, frame by frame
    index.json                  which slugs have a replay
    LICENSE-MODELS.txt          the attribution the mesh licence requires
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"
PLATFORM = DUCK / "repos" / "microduck-platform"
#: Which policies to record, and under which slug the site addresses them. Written
#: by the website's own `tools/list_replay_targets.py`; committed here so a
#: recording can be reproduced from what is in version control.
TARGETS = SIM / "tools" / "replay_targets.json"
OUT = PLATFORM / "app" / "static" / "replay"

sys.path.insert(0, str(SIM))

import mujoco  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import RenderOptions, _build_model, render  # noqa: E402

#: How much of each mesh survives decimation. The source meshes are CAD exports
#: at about ten thousand vertices a part -- far more than a 25 cm duck on a
#: phone needs. This keeps the silhouette and the visible edges and takes the
#: whole robot from 431k triangles to something a browser can load at once.
KEEP_RATIO = 0.12
#: Never decimate a part below this; a small part that lost its shape is worse
#: than a small part that cost a few kilobytes.
MIN_FACES = 200
#: How far a decimated part may move the part's outline, in metres. A part that
#: sticks out further than this is a spike rather than a simplification, and the
#: 3D view would show a duck that is not the one in the clip: measured, three
#: parts did exactly that at the ratio above -- one grew by 21 mm.
OUTLINE_TOLERANCE = 0.002
#: What to try, in order, when the first ratio breaks the outline.
KEEP_RATIOS = (KEEP_RATIO, 0.25, 0.5)
#: Faces are written as 16-bit indices, which is half the bytes of 32-bit ones.
#: Every part has to stay under this many vertices for that to be legal.
UINT16_LIMIT = 65535

LICENCE_NOTE = """3D model files — attribution and licence
=========================================

The meshes in this directory are a DECIMATED ADAPTATION of the MicroDuck 3D model
files from Pollen Robotics:

    https://github.com/pollen-robotics/microduck_rl
    src/mjlab_microduck/robot/microduck/assets/*.stl

Original files: Copyright Pollen Robotics, licensed under
Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0).

    Summary:     https://creativecommons.org/licenses/by-nc-sa/4.0/
    Legal code:  https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode

Changes made: the meshes were decimated (roughly one triangle in six kept) and
converted from STL into a flat vertex/index buffer for the browser. Geometry and
proportions are otherwise unchanged.

This adaptation is distributed under the same licence, CC BY-NC-SA 4.0.
Non-commercial use only.
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round(values, digits: int = 6) -> list[float]:
    return [round(float(v), digits) for v in np.asarray(values).ravel()]


def _outline_error(before: np.ndarray, after: np.ndarray) -> float:
    """How far `after` moves the outline of `before`, in metres.

    Both directions count: a part that grew has a spike on it, and a part that
    shrank has lost part of its surface.
    """
    lo_b, hi_b = before.min(axis=0), before.max(axis=0)
    lo_a, hi_a = after.min(axis=0), after.max(axis=0)
    return float(max(np.maximum(lo_b - lo_a, hi_a - hi_b).max(),
                     np.maximum(lo_a - lo_b, hi_b - hi_a).max(), 0.0))


def _decimate(verts: np.ndarray, faces: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, bool]:
    """One mesh, fewer triangles. Falls back to the original if it cannot be done.

    Returns (vertices, faces, simplified) so the caller can report the parts that
    would not simplify instead of quietly shipping them at full size. A ratio that
    moves the part's outline further than `OUTLINE_TOLERANCE` is not a
    simplification, so a gentler one is tried, and the original is kept if none
    of them holds the outline.
    """
    if faces.shape[0] <= MIN_FACES:
        return verts, faces, False
    try:
        import fast_simplification
    except ImportError as exc:  # a part that will not simplify is still a part
        print(f"    ! {name}: no decimator ({exc}); keeping {faces.shape[0]} faces")
        return verts, faces, False

    for ratio in KEEP_RATIOS:
        target = max(MIN_FACES, int(faces.shape[0] * ratio))
        if target >= faces.shape[0]:
            break
        try:
            points, triangles = fast_simplification.simplify(
                np.ascontiguousarray(verts, dtype=np.float64),
                np.ascontiguousarray(faces, dtype=np.int32),
                target_count=target,
                # The default aggressiveness (7) stalls on parts made of many small
                # disconnected shells -- the battery and the motor barely lose a
                # triangle. 10 pushes through them.
                agg=10,
            )
        except Exception as exc:
            print(f"    ! {name}: decimation failed ({exc}); keeping {faces.shape[0]} faces")
            return verts, faces, False
        if points.shape[0] < 3 or triangles.shape[0] < 1:
            continue
        error = _outline_error(verts, points)
        if error <= OUTLINE_TOLERANCE:
            if ratio != KEEP_RATIO:
                print(f"    ~ {name}: kept {ratio:.0%} of the faces to hold the outline "
                      f"({error * 1000:.1f} mm at {KEEP_RATIO:.0%})")
            return points.astype(np.float32), triangles.astype(np.int32), True
        print(f"    ! {name}: {ratio:.0%} moved the outline by {error * 1000:.1f} mm")

    print(f"    ! {name}: no ratio held the outline; keeping {faces.shape[0]} faces")
    return verts, faces, False


def export_scene(model, scene_name: str, out_dir: Path) -> dict:
    """The robot, once: which body each geom hangs off, and the meshes themselves.

    Bodies carry no parent links or local offsets on purpose. The replay gives the
    browser each body's WORLD pose per frame, so the tree would only be a second
    way to compute the same thing -- and a second way to get it wrong.
    """
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body{b}"
              for b in range(model.nbody)]

    geoms: list[dict] = []
    meshes: list[dict] = []
    vertex_blocks: list[np.ndarray] = []
    face_blocks: list[np.ndarray] = []
    vertex_count = 0
    face_count = 0
    floor = None
    unsupported: list[str] = []

    # One mesh may be used by several geoms; decimate each mesh once.
    decimated: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    mesh_slot: dict[int, int] = {}

    for g in range(model.ngeom):
        gtype = int(model.geom_type[g])
        body = int(model.geom_bodyid[g])
        matid = int(model.geom_matid[g])
        rgba = model.mat_rgba[matid] if matid >= 0 else model.geom_rgba[g]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        record = {
            "name": name,
            "body": body,
            "pos": _round(model.geom_pos[g]),
            "quat": _round(model.geom_quat[g]),
            "rgba": _round(rgba, 4),
        }

        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[g])
            if mesh_id not in decimated:
                vadr = int(model.mesh_vertadr[mesh_id])
                vnum = int(model.mesh_vertnum[mesh_id])
                fadr = int(model.mesh_faceadr[mesh_id])
                fnum = int(model.mesh_facenum[mesh_id])
                verts = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=np.float32)
                faces = np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=np.int32)
                mname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or f"mesh{mesh_id}"
                before = int(faces.shape[0])
                verts, faces, simplified = _decimate(verts, faces, mname)
                if verts.shape[0] > UINT16_LIMIT:
                    raise SystemExit(
                        f"{mname} has {verts.shape[0]} vertices; 16-bit indices cannot address it"
                    )
                if simplified and faces.shape[0] > before * 0.5:
                    print(f"    ~ {mname}: only {before} -> {faces.shape[0]} faces")
                decimated[mesh_id] = (verts, faces)
                mesh_slot[mesh_id] = len(meshes)
                meshes.append({
                    "name": mname,
                    "vertexOffset": vertex_count,
                    "vertexCount": int(verts.shape[0]),
                    "faceOffset": face_count,
                    "faceCount": int(faces.shape[0]),
                })
                vertex_blocks.append(verts)
                face_blocks.append(faces)
                vertex_count += int(verts.shape[0])
                face_count += int(faces.shape[0])
            record["mesh"] = mesh_slot[mesh_id]
        elif gtype == mujoco.mjtGeom.mjGEOM_PLANE:
            # The floor is drawn by the viewer from this, not from a mesh.
            floor = {
                "name": name,
                "size": _round(model.geom_size[g]),
                "rgba": _round(rgba, 4),
                "pos": _round(model.geom_pos[g]),
            }
            continue
        else:
            unsupported.append(f"{name} (type {gtype})")
            continue

        geoms.append(record)

    if unsupported:
        # Silently dropping geometry would make the 3D duck quietly wrong.
        raise SystemExit(
            "this scene has primitive geoms the exporter does not handle: "
            + ", ".join(unsupported)
        )

    vertices = np.concatenate(vertex_blocks).astype("<f4") if vertex_blocks else np.zeros((0, 3), "<f4")
    faces = np.concatenate(face_blocks).astype("<u2") if face_blocks else np.zeros((0, 3), "<u2")

    bin_name = f"scene-{scene_name}.bin"
    with (out_dir / bin_name).open("wb") as handle:
        handle.write(vertices.tobytes())
        handle.write(faces.tobytes())

    doc = {
        "scene": scene_name,
        "bodies": bodies,
        "geoms": geoms,
        "meshes": meshes,
        "floor": floor,
        "meshFile": bin_name,
        "vertexBytes": int(vertices.nbytes),
        "faceBytes": int(faces.nbytes),
        "vertexCount": vertex_count,
        "faceCount": face_count,
        "faceIndexBytes": 2,
        "mujoco": mujoco.__version__,
        # The source meshes are CC BY-NC-SA 4.0; the decimated ones are too.
        "licence": "CC BY-NC-SA 4.0",
        "attribution": "Pollen Robotics — https://github.com/pollen-robotics/microduck_rl",
        "modified": "decimated and converted from STL",
    }
    (out_dir / f"scene-{scene_name}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"  scene {scene_name}: {len(geoms)} geoms · {len(meshes)} meshes · "
          f"{vertex_count} verts · {face_count} faces · "
          f"{(vertices.nbytes + faces.nbytes) / 1024:.0f} KB")
    return doc


def record_one(target: dict, out_dir: Path, fps: int) -> dict:
    slug = target["slug"]
    repo = target["repo_id"]
    work = DUCK / "share" / "replay_work" / slug
    work.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=repo,
        repo_type="model",
        local_dir=str(work),
        allow_patterns=["policy.onnx", "manifest.json"],
    )
    onnx = work / "policy.onnx"
    if not onnx.is_file():
        raise SystemExit(f"{repo}: no policy.onnx on the Hub")
    digest = sha256(onnx)

    spec = load_spec(slug, onnx, work)
    print(f"  {slug}: class={spec.install_class} period={spec.period_s} "
          f"trained={spec.trained_period_s} T={spec.duration_s} scene={spec.scene}")

    started = time.perf_counter()
    result = render(spec, RenderOptions(record_poses=True, fps=fps))
    poses = result.body_poses()
    if poses.size == 0:
        raise SystemExit(f"{slug}: the render recorded no poses")
    if poses.shape[0] != len(result.frames):
        raise SystemExit(
            f"{slug}: {poses.shape[0]} poses for {len(result.frames)} frames — "
            "the 3D view and the clip would not line up"
        )

    # The clip's camera. It only follows the duck, so the offset and the direction
    # serve every frame -- but check that rather than assume it, because the 3D
    # view's default viewpoint is built from this and a drifting camera would
    # quietly disagree with the clip. The lookat point does move, and is written
    # out frame by frame.
    cameras = result.camera_poses()
    if cameras.shape[0] != poses.shape[0]:
        raise SystemExit(f"{slug}: {cameras.shape[0]} camera samples for {poses.shape[0]} frames")
    drift = float(np.abs(cameras[:, 3:9] - cameras[0, 3:9]).max())
    if drift > 1e-5:
        raise SystemExit(
            f"{slug}: the clip's camera moved {drift:.2e} m relative to the duck; "
            "one recorded viewpoint cannot stand in for all of it"
        )

    camera_bin = f"{slug}.camera.bin"
    lookats = cameras[:, 0:3].astype("<f4")
    (out_dir / camera_bin).write_bytes(lookats.tobytes())

    bin_name = f"{slug}.bin"
    (out_dir / bin_name).write_bytes(poses.astype("<f4").tobytes())

    meta = result.meta
    doc = {
        "slug": slug,
        "repo_id": repo,
        "name": target.get("name"),
        "klass": target.get("klass"),
        "scene": spec.scene,
        "frames": int(poses.shape[0]),
        "bodies": int(poses.shape[1]),
        "hz": fps,
        "camera": {
            # MuJoCo's own reading of which way the camera looked and how far away
            # it was; the point it looked at moves with the duck and is in the
            # binary next to the poses.
            "offset": _round(cameras[0][3:6]),
            "forward": _round(cameras[0][6:9]),
            "distance": meta.get("camera_distance"),
            "fovy": meta.get("camera_fovy"),
            "lookat_z": meta.get("camera_lookat_z"),
            "file": camera_bin,
            "bytes": int(lookats.nbytes),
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
        "command": meta.get("command"),
        "notes": meta.get("notes") or [],
        "renderer_version": meta.get("renderer_version"),
        "renderer_commit": meta.get("renderer_commit"),
        "onnx_sha256": digest,
        "poseFile": bin_name,
        "poseBytes": int(poses.nbytes),
        "recorded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / f"{slug}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"  {slug}: {doc['frames']} frames @ {fps} Hz · {doc['poseBytes'] / 1024:.0f} KB · "
          f"fell_over={doc['fell_over']} · {time.perf_counter() - started:.1f}s wall")
    return doc


def write_index(out_dir: Path) -> dict:
    """What the website reads to know which policies have a replay."""
    policies = {}
    for path in sorted(out_dir.glob("*.json")):
        if path.name == "index.json" or path.name.startswith("scene-"):
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        policies[doc["slug"]] = {
            "file": path.name,
            "bin": doc["poseFile"],
            "scene": doc["scene"],
            "frames": doc["frames"],
            "hz": doc["hz"],
            "bodies": doc["bodies"],
            "bytes": doc["poseBytes"],
            "fell_over": doc["fell_over"],
            "duration_s": doc["duration_s"],
            "duck_time_s": doc["duck_time_s"],
        }
    scenes = sorted({
        json.loads(p.read_text(encoding="utf-8"))["scene"]
        for p in out_dir.glob("scene-*.json")
    })
    index = {"policies": policies, "scenes": scenes}
    (out_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="only this slug")
    ap.add_argument("--fps", type=int, default=25, help="frames per second of duck time")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--scene-only", action="store_true", help="export the robot, record nothing")
    args = ap.parse_args(argv)

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LICENSE-MODELS.txt").write_text(LICENCE_NOTE, encoding="utf-8")

    targets = json.loads(TARGETS.read_text(encoding="utf-8"))
    if args.only:
        targets = [t for t in targets if t["slug"] == args.only]
        if not targets:
            raise SystemExit(f"no target named {args.only!r}")

    exported_scenes: set[str] = set()
    for target in targets:
        print(f"\n=== {target['slug']}  <-  {target['repo_id']}", flush=True)
        if args.scene_only:
            spec = load_spec(target["slug"], Path("missing.onnx"), None)
            model, _data, _bam = _build_model(spec)
            export_scene(model, spec.scene, out_dir)
            exported_scenes.add(spec.scene)
            continue
        doc = record_one(target, out_dir, args.fps)
        if doc["scene"] not in exported_scenes:
            model, _data, _bam = _build_model(spec_of(target))
            export_scene(model, doc["scene"], out_dir)
            exported_scenes.add(doc["scene"])

    index = write_index(out_dir)
    total = sum(p["bytes"] for p in index["policies"].values())
    print(f"\n{len(index['policies'])} replay(s) · {total / 1024:.0f} KB of poses · "
          f"scenes: {', '.join(index['scenes']) or '-'}")
    print(f"index -> {out_dir / 'index.json'}")
    return 0


def spec_of(target: dict):
    """The spec again, for the scene export after a recording."""
    work = DUCK / "share" / "replay_work" / target["slug"]
    return load_spec(target["slug"], work / "policy.onnx", work)


if __name__ == "__main__":
    raise SystemExit(main())
