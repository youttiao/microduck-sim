#!/usr/bin/env python3
"""Is the 7 mm between the clip and the 3D view the decimation's doing?

The 3D view draws the decimated meshes; the clip was drawn from the originals.
Projects both at one frame with the recorded camera and compares the top of the
silhouette against the pixels of MuJoCo's own frame.

    python D:\\duck\\repos\\microduck-sim\\tools\\probe_decimation_silhouette.py <slug> <frame>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"
REPLAY = DUCK / "repos" / "microduck-platform" / "app" / "static" / "replay"
SHOTS = DUCK / "share" / "replay_shots"

sys.path.insert(0, str(SIM))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402

from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import _build_model  # noqa: E402
from probe_browser_projection import quat_to_mat  # noqa: E402


def main() -> int:
    slug, frame = sys.argv[1], int(sys.argv[2])
    doc = json.loads((REPLAY / f"{slug}.json").read_text(encoding="utf-8"))
    scene = json.loads((REPLAY / "scene-walk.json").read_text(encoding="utf-8"))
    poses = np.fromfile(REPLAY / doc["poseFile"], dtype="<f4").reshape(
        doc["frames"], doc["bodies"], 7
    )
    cam = doc["camera"]
    forward = np.asarray(cam["forward"], dtype=np.float64)
    lookat = np.fromfile(REPLAY / cam["file"], dtype="<f4").reshape(-1, 3)[frame].astype(np.float64)
    position = lookat - forward * float(cam["distance"])

    image = Image.open(SHOTS / f"mujoco-{slug}-{frame:03d}.png").convert("RGB")
    width, height = image.size
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    true_up = np.cross(right, forward)
    focal = (height / 2) / np.tan(np.radians(cam["fovy"]) / 2)

    def project(points: np.ndarray) -> np.ndarray:
        rel = points - position
        depth = rel @ forward
        return height / 2 - (rel @ true_up) / depth * focal

    # The original meshes, placed with the same recorded body poses.
    spec = load_spec(slug, DUCK / "share" / "replay_work" / slug / "policy.onnx",
                     DUCK / "share" / "replay_work" / slug)
    model, _data, _bam = _build_model(spec)
    mesh_ids = [g for g in range(model.ngeom)
                if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)]
    original = []
    for geom, gid in zip(scene["geoms"], mesh_ids):
        mid = int(model.geom_dataid[gid])
        vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=np.float64)
        body_pos = poses[frame, geom["body"], 0:3].astype(np.float64)
        body_mat = quat_to_mat(poses[frame, geom["body"], 3:7])
        geom_mat = quat_to_mat(np.asarray(geom["quat"], dtype=np.float64))
        geom_pos = np.asarray(geom["pos"], dtype=np.float64)
        original.append(body_pos + (verts @ geom_mat.T + geom_pos) @ body_mat.T)
    original_points = np.concatenate(original)

    decimated = np.fromfile(REPLAY / scene["meshFile"], dtype="<f4",
                            count=scene["vertexCount"] * 3).reshape(-1, 3)
    world = []
    for geom in scene["geoms"]:
        mesh = scene["meshes"][geom["mesh"]]
        verts = decimated[mesh["vertexOffset"]:mesh["vertexOffset"] + mesh["vertexCount"]]
        body_pos = poses[frame, geom["body"], 0:3].astype(np.float64)
        body_mat = quat_to_mat(poses[frame, geom["body"], 3:7])
        geom_mat = quat_to_mat(np.asarray(geom["quat"], dtype=np.float64))
        geom_pos = np.asarray(geom["pos"], dtype=np.float64)
        world.append(body_pos + (verts @ geom_mat.T + geom_pos) @ body_mat.T)
    decimated_points = np.concatenate(world)

    a = np.asarray(image).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    duck = (np.maximum(np.maximum(r, g), b) > 60) & ~((b > r + 15) & (b > g + 10))
    ys, xs = np.nonzero(duck)

    print(f"frame {frame}, image {width}x{height}")
    print(f"  original meshes   top y {project(original_points).min():7.1f}"
          f"   ({len(original_points)} vertices)")
    print(f"  decimated meshes  top y {project(decimated_points).min():7.1f}"
          f"   ({len(decimated_points)} vertices)")
    print(f"  in MuJoCo's frame top y {ys.min():7.1f}")
    mm = (project(decimated_points).min() - project(original_points).min()) / height * 0.6213 * 1000
    print(f"  decimation moved the top by {mm:+.1f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
