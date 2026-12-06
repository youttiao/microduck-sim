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

**The meshes are Pollen Robotics' own model files.** The robot's STL assets come
from the training checkout and are shipped as they are -- the 3D view has to
show the same duck the clip shows, so its geometry is not a simplification of
it. Decimation exists as an opt-in (`--decimate`) for a smaller file, and when
it is used it has to hold each part's shape, not just its bounding box. The
model files are CC BY-NC-SA 4.0 (non-commercial, share-alike), so the
attribution travels with them (`LICENSE-MODELS.txt`, written next to the
meshes).

    $env:HF_TOKEN = (Get-Content "$env:USERPROFILE\\.cache\\huggingface\\token" -Raw).Trim()
    python tools/export_replays.py --list                       # what is missing
    python tools/export_replays.py                             # record what is missing
    python tools/export_replays.py --only expressive-cmu43t01walk
    python tools/export_replays.py --all                       # re-record everything
    python tools/export_replays.py --scene-only                # the robot, no recording

Paths default to the two repositories side by side and can be overridden with
MICRODUCK_PLATFORM, MICRODUCK_REPLAY_TARGETS, MICRODUCK_REPLAY_OUT and
MICRODUCK_REPLAY_WORK. The whole flow -- refresh the target list, record what is
missing, verify, and say what to commit -- is `tools/publish_replays.py`.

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

# `replay_common` is standard library only, so it can be imported before MuJoCo
# is on the path -- and it has to be, because the paths come from it.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_common import (  # noqa: E402
    EXPORT_FORMAT,
    OUTLINE_TOLERANCE,
    PLATFORM,
    REPLAY_DIR as OUT,
    SIM,
    TARGETS,
    UINT16_LIMIT,
    VOLUME_TOLERANCE,
    WORK,
    slugs_with_replay,
)

sys.path.insert(0, str(SIM))

import mujoco  # noqa: E402

from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import RenderOptions, _build_model, render  # noqa: E402

#: The robot's model files are shipped whole. They are CAD exports at about ten
#: thousand vertices a part -- a lot for a 25 cm duck on a phone, but the clip
#: beside the 3D view is drawn from exactly these meshes, and a 3D view of a
#: different-looking duck is worse than no 3D view. `--decimate` trades the
#: fidelity for a smaller file, and the trade is checked part by part.
DECIMATE_BY_DEFAULT = False
#: What to try, in order, when the first ratio breaks a part's shape. A part that
#: cannot be simplified without losing its shape is kept whole.
KEEP_RATIOS = (0.12, 0.25, 0.5, 0.75)
#: Never decimate a part below this; a small part that lost its shape is worse
#: than a small part that cost a few kilobytes.
MIN_FACES = 200

LICENCE_NOTE = """3D model files — attribution and licence
=========================================

The meshes in this directory are the MicroDuck 3D model files from Pollen
Robotics:

    https://github.com/pollen-robotics/microduck_rl
    src/mjlab_microduck/robot/microduck/assets/*.stl

Original files: Copyright Pollen Robotics, licensed under
Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0).

    Summary:     https://creativecommons.org/licenses/by-nc-sa/4.0/
    Legal code:  https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode

Changes made: the meshes were converted from STL into a flat vertex/index
buffer for the browser. Geometry, proportions and part placement are
unchanged -- this is the same model the preview clips are rendered from.

This work is distributed under the same licence, CC BY-NC-SA 4.0.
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


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """The volume a closed surface encloses, in cubic metres.

    A thin shell's volume is its wall thickness times its area, so this is what
    says whether the shell is still a shell. A bounding box cannot: a cover
    whose walls have folded inward keeps the box it started with.
    """
    a = verts[faces[:, 0]].astype(np.float64)
    b = verts[faces[:, 1]].astype(np.float64)
    c = verts[faces[:, 2]].astype(np.float64)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _decimate(
    verts: np.ndarray, faces: np.ndarray, name: str, keep_ratio: float | None
) -> tuple[np.ndarray, np.ndarray, bool, float, float]:
    """One mesh, fewer triangles -- if it can be done without changing the part.

    Returns (vertices, faces, simplified, outline_m, volume_ratio) so the caller
    can report the parts that would not simplify instead of quietly shipping them
    at full size, and so the shape the part ended up with reaches the exported
    scene document, where the verifier reads it back without needing MuJoCo.

    Two things have to hold for a simplification to be one. The part's outline
    must not move (a spike is not a simplification), and the volume it encloses
    must not change (a crushed shell is not a simplification either). A ratio
    that breaks either one is not used, and a gentler one is tried.
    """
    volume_before = _signed_volume(verts, faces)
    if keep_ratio is None or faces.shape[0] <= MIN_FACES:
        return verts, faces, False, 0.0, 1.0

    try:
        import fast_simplification
    except ImportError as exc:  # a part that will not simplify is still a part
        print(f"    ! {name}: no decimator ({exc}); keeping {faces.shape[0]} faces")
        return verts, faces, False, 0.0, 1.0

    for ratio in KEEP_RATIOS:
        if ratio < keep_ratio:
            continue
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
            return verts, faces, False, 0.0, 1.0
        if points.shape[0] < 3 or triangles.shape[0] < 1:
            continue
        error = _outline_error(verts, points)
        volume_after = _signed_volume(points, triangles)
        volume_ratio = (volume_after / volume_before) if abs(volume_before) > 1e-12 else 1.0
        if error > OUTLINE_TOLERANCE:
            print(f"    ! {name}: {ratio:.0%} moved the outline by {error * 1000:.1f} mm")
            continue
        if abs(volume_ratio - 1.0) > VOLUME_TOLERANCE:
            print(f"    ! {name}: {ratio:.0%} changed the volume by "
                  f"{abs(volume_ratio - 1.0) * 100:.0f}% "
                  f"(the part was crushed, not simplified)")
            continue
        if ratio != keep_ratio:
            print(f"    ~ {name}: kept {ratio:.0%} of the faces to hold the shape "
                  f"(outline {error * 1000:.1f} mm, volume {volume_ratio * 100:.0f}%)")
        return points.astype(np.float32), triangles.astype(np.int32), True, error, volume_ratio

    print(f"    ! {name}: no ratio held the shape; keeping {faces.shape[0]} faces")
    return verts, faces, False, 0.0, 1.0


def source_fingerprint(model) -> str:
    """A hash of the robot's source meshes, before anything is decimated.

    Written into the scene document so a later run can tell "this scene was
    exported from this robot" from "this scene is here". Without it, recording a
    new policy would either re-export the robot every time -- churning a 1.4 MB
    file in the website's repository for nothing -- or reuse a scene that came
    from a different MJCF, and quietly show the wrong machine.
    """
    digest = hashlib.sha256()
    for mesh_id in range(int(model.nmesh)):
        vadr = int(model.mesh_vertadr[mesh_id])
        vnum = int(model.mesh_vertnum[mesh_id])
        fadr = int(model.mesh_faceadr[mesh_id])
        fnum = int(model.mesh_facenum[mesh_id])
        digest.update(np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype="<f4").tobytes())
        digest.update(np.asarray(model.mesh_face[fadr:fadr + fnum], dtype="<i4").tobytes())
    return digest.hexdigest()[:16]


def export_scene(model, scene_name: str, out_dir: Path,
                 keep_ratio: float | None = None) -> dict:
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
    worst_outline = 0.0
    worst_volume = 1.0

    # One mesh may be used by several geoms; decimate each mesh once.
    decimated: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    mesh_slot: dict[int, int] = {}

    # The same part is often declared twice: once as what you see and once as
    # what the robot bumps into. Both carry the same mesh at the same place, so
    # drawing both would draw the surface twice and let the two copies fight
    # over which one is in front. The 3D view only needs it once.
    drawn: dict[tuple, str] = {}

    for g in range(model.ngeom):
        gtype = int(model.geom_type[g])
        body = int(model.geom_bodyid[g])
        matid = int(model.geom_matid[g])
        rgba = model.mat_rgba[matid] if matid >= 0 else model.geom_rgba[g]
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"

        if gtype == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = int(model.geom_dataid[g])
            key = (body, mesh_id,
                   tuple(np.round(model.geom_pos[g], 7)),
                   tuple(np.round(model.geom_quat[g], 7)))
            if key in drawn:
                print(f"    · {name}: same mesh as {drawn[key]}, drawn once")
                continue
            drawn[key] = name

        record = {
            "name": name,
            # Which geom of the MJCF this is. The browser does not need it, but
            # it is how a reader of the exported scene can go back to the model
            # and check the placement -- and the exporter drops the duplicate
            # declarations, so the order alone would not be enough.
            "mjcfIndex": g,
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
                before_faces = int(faces.shape[0])
                before_verts = int(verts.shape[0])
                verts, faces, simplified, outline, volume_ratio = _decimate(
                    verts, faces, mname, keep_ratio)
                worst_outline = max(worst_outline, outline)
                # The worst volume is the one furthest from the original, in
                # either direction: a shell that was crushed and one that was
                # inflated are both a part that is not the part.
                if abs(volume_ratio - 1.0) > abs(worst_volume - 1.0):
                    worst_volume = volume_ratio
                if verts.shape[0] > UINT16_LIMIT:
                    raise SystemExit(
                        f"{mname} has {verts.shape[0]} vertices; 16-bit indices cannot address it"
                    )
                if simplified and faces.shape[0] > before_faces * 0.5:
                    print(f"    ~ {mname}: only {before_faces} -> {faces.shape[0]} faces")
                decimated[mesh_id] = (verts, faces)
                mesh_slot[mesh_id] = len(meshes)
                meshes.append({
                    "name": mname,
                    "vertexOffset": vertex_count,
                    "vertexCount": int(verts.shape[0]),
                    "faceOffset": face_count,
                    "faceCount": int(faces.shape[0]),
                    # Kept so the verifier can check what was done to the part
                    # without rebuilding the robot from the MJCF.
                    "sourceVertices": before_verts,
                    "sourceFaces": before_faces,
                    "decimated": simplified,
                    "outlineM": round(outline, 6),
                    "volumeRatio": round(volume_ratio, 6),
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
        "sourceSha256": source_fingerprint(model),
        "worstOutlineM": round(worst_outline, 6),
        "worstVolumeRatio": round(worst_volume, 6),
        # Bumped whenever the meaning of these files changes, so an older
        # export is re-done rather than reused by a reader with other rules.
        "exportFormat": EXPORT_FORMAT,
        # None means the meshes are the model's own, whole.
        "decimate": keep_ratio,
        "mujoco": mujoco.__version__,
        # The source meshes are CC BY-NC-SA 4.0; this copy carries the same one.
        "licence": "CC BY-NC-SA 4.0",
        "attribution": "Pollen Robotics — https://github.com/pollen-robotics/microduck_rl",
        "modified": "converted from STL into a flat vertex/index buffer",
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
    work = WORK / slug
    work.mkdir(parents=True, exist_ok=True)

    # Imported here, not at module level: the verifier and the tests import this
    # module for its constants and helpers, and they run where neither the Hub
    # client nor the decimator is installed.
    from huggingface_hub import snapshot_download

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
    options = RenderOptions(record_poses=True, fps=fps)
    # A target may say how the policy has to be driven. A slot policy whose command
    # channel is not a velocity (the flamingo's twist slots carry [flag, side, 0])
    # would otherwise be previewed with the default 0.5 m/s gait command, which is
    # not a command it ever saw.
    if target.get("twist"):
        options.twist = tuple(float(v) for v in target["twist"])
    if target.get("duration_s"):
        options.duration_s = float(target["duration_s"])
    result = render(spec, options)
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
    # The renderer's own note about the default gait command does not apply when the
    # target says how the policy is driven; the target's note explains it instead.
    if target.get("twist"):
        doc["notes"] = [n for n in doc["notes"] if "前进指令" not in n]
    if target.get("note"):
        doc["notes"].append(str(target["note"]))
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


def _scene_is_current(out_dir: Path, scene_name: str, model,
                      keep_ratio: float | None = None) -> bool:
    """Is the robot on disk the one this model would export?

    Compares the fingerprint of the model's source meshes with the one recorded
    in the scene document. A scene that came from a different MJCF is re-exported
    rather than reused: a 3D view of the wrong machine is worse than a slow one.

    The format and the decimation setting are part of the question. The meshes
    are the same ones either way -- a scene exported whole and a scene exported
    decimated share a source fingerprint -- so without these two the exporter
    would happily reuse a scene that was built the other way.
    """
    try:
        doc = json.loads((out_dir / f"scene-{scene_name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if doc.get("exportFormat") != EXPORT_FORMAT:
        return False
    if doc.get("decimate") != keep_ratio:
        return False
    return doc.get("sourceSha256") == source_fingerprint(model)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=None, help="re-record just this slug")
    ap.add_argument("--all", action="store_true",
                    help="re-record every target, not only the ones with no replay yet")
    ap.add_argument("--list", action="store_true",
                    help="say which targets have no replay, and stop")
    ap.add_argument("--fps", type=int, default=25, help="frames per second of duck time")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--targets", type=Path, default=TARGETS)
    ap.add_argument("--scene-only", action="store_true", help="export the robot, record nothing")
    ap.add_argument("--force-scene", action="store_true",
                    help="re-export the robot even when the scene on disk came from this "
                         "model; on its own it redoes the robot and records nothing")
    ap.add_argument("--decimate", type=float, default=None, metavar="RATIO",
                    help="keep this fraction of each part's faces (0.12, 0.25, ...) instead "
                         "of shipping the model's own meshes whole. A part that cannot be "
                         "simplified without changing its shape is kept whole; --decimate 0 "
                         "and no flag both mean the whole model")
    args = ap.parse_args(argv)

    keep_ratio = args.decimate
    if keep_ratio is not None and keep_ratio <= 0:
        keep_ratio = None
    if keep_ratio is not None and not 0 < keep_ratio <= 1:
        raise SystemExit("--decimate takes a fraction between 0 and 1")

    out_dir: Path = args.out
    targets = json.loads(args.targets.read_text(encoding="utf-8"))
    have = slugs_with_replay(out_dir)
    missing = [t["slug"] for t in targets if t["slug"] not in have]

    if args.list:
        # Read-only: no directory is created and no file is rewritten, so asking
        # what is missing cannot itself dirty the website's repository.
        print(f"{len(targets)} target(s) · {len(targets) - len(missing)} with a replay")
        for slug in missing:
            print(f"  missing  {slug}")
        if not missing:
            print("  nothing is missing")
        return 0

    # `--force-scene` on its own is a request to redo the robot, not to record
    # anything, so it must survive the "nothing is missing" return below.
    scene_only = args.scene_only or (args.force_scene and not args.only and not args.all)

    if args.only:
        selected = [t for t in targets if t["slug"] == args.only]
        if not selected:
            raise SystemExit(f"no target named {args.only!r}")
    elif args.all or scene_only:
        selected = targets
    else:
        selected = [t for t in targets if t["slug"] not in have]
        if not selected:
            print(f"all {len(targets)} target(s) already have a replay; nothing to record "
                  "(--all re-records them, --only <slug> re-records one, "
                  "--force-scene redoes the robot)")
            return 0

    # Only now, with something to record: a run with nothing to do must not
    # touch a single file in the website's repository.
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "LICENSE-MODELS.txt").write_text(LICENCE_NOTE, encoding="utf-8")

    exported_scenes: set[str] = set()
    for target in selected:
        print(f"\n=== {target['slug']}  <-  {target['repo_id']}", flush=True)
        if scene_only:
            spec = load_spec(target["slug"], Path("missing.onnx"), None)
            if spec.scene in exported_scenes:
                continue
            model, _data, _bam = _build_model(spec)
            export_scene(model, spec.scene, out_dir, keep_ratio)
            exported_scenes.add(spec.scene)
            continue
        doc = record_one(target, out_dir, args.fps)
        if doc["scene"] in exported_scenes:
            continue
        model, _data, _bam = _build_model(spec_of(target))
        if args.force_scene or not _scene_is_current(out_dir, doc["scene"], model, keep_ratio):
            export_scene(model, doc["scene"], out_dir, keep_ratio)
        else:
            print(f"  scene {doc['scene']}: already exported from this robot "
                  "(--force-scene to redo it)")
        exported_scenes.add(doc["scene"])

    index = write_index(out_dir)
    total = sum(p["bytes"] for p in index["policies"].values())
    print(f"\n{len(index['policies'])} replay(s) · {total / 1024:.0f} KB of poses · "
          f"scenes: {', '.join(index['scenes']) or '-'}")
    print(f"index -> {out_dir / 'index.json'}")
    return 0


def spec_of(target: dict):
    """The spec again, for the scene export after a recording."""
    work = WORK / target["slug"]
    return load_spec(target["slug"], work / "policy.onnx", work)


if __name__ == "__main__":
    raise SystemExit(main())
