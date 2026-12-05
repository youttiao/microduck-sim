#!/usr/bin/env python3
"""Does the browser's 3D view put the duck where the recorded data says?

Projects the orange parts (beak, feet -- the only orange in the scene) with the
same camera the viewer builds, and compares the predicted pixel box against the
orange pixels in a screenshot of the view. If those agree, the viewer's geometry
and camera are right, and any remaining difference from the clip is shading or
the clip floor's reflection rather than a wrong pose.

    python D:\\duck\\repos\\microduck-sim\\tools\\probe_browser_projection.py <slug> <frame> <screenshot.png>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPLAY = Path("D:/duck/repos/microduck-platform/app/static/replay")


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def main() -> int:
    slug, frame = sys.argv[1], int(sys.argv[2])
    shot = Image.open(Path(sys.argv[3])).convert("RGB")

    scene = json.loads((REPLAY / "scene-walk.json").read_text(encoding="utf-8"))
    poses_doc = json.loads((REPLAY / f"{slug}.json").read_text(encoding="utf-8"))
    poses = np.fromfile(REPLAY / poses_doc["poseFile"], dtype="<f4").reshape(
        poses_doc["frames"], poses_doc["bodies"], 7
    )
    vertices = np.fromfile(REPLAY / scene["meshFile"], dtype="<f4",
                           count=scene["vertexCount"] * 3).reshape(-1, 3)

    # Every mesh vertex, in MuJoCo's world frame, exactly as the browser places it.
    world = []
    orange_flags = []
    for geom in scene["geoms"]:
        mesh = scene["meshes"][geom["mesh"]]
        verts = vertices[mesh["vertexOffset"]:mesh["vertexOffset"] + mesh["vertexCount"]]
        body_pos = poses[frame, geom["body"], 0:3].astype(np.float64)
        body_mat = quat_to_mat(poses[frame, geom["body"], 3:7])
        geom_mat = quat_to_mat(np.asarray(geom["quat"], dtype=np.float64))
        geom_pos = np.asarray(geom["pos"], dtype=np.float64)
        world.append(body_pos + (verts @ geom_mat.T + geom_pos) @ body_mat.T)
        rgba = geom["rgba"]
        orange_flags.append(np.full(len(verts), rgba[0] > 0.8 and rgba[1] < 0.6 and rgba[2] < 0.3))
    points = np.concatenate(world)
    is_orange = np.concatenate(orange_flags)

    cam = poses_doc["camera"]
    forward = np.asarray(cam["forward"], dtype=np.float64)
    if cam.get("file"):
        lookats = np.fromfile(REPLAY / cam["file"], dtype="<f4").reshape(-1, 3)
        lookat = lookats[frame].astype(np.float64)
    else:
        lookat = np.array([poses[frame, 1, 0], poses[frame, 1, 1], cam["lookat_z"]], dtype=np.float64)
    position = lookat - forward * float(cam["distance"])

    width, height = shot.size
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    true_up = np.cross(right, forward)
    rel = points - position
    depth = rel @ forward
    focal = (height / 2) / np.tan(np.radians(cam["fovy"]) / 2)
    px = width / 2 + (rel @ right) / depth * focal
    py = height / 2 - (rel @ true_up) / depth * focal

    a = np.asarray(shot).astype(int)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    orange = (r > 150) & (g > 60) & (g < 170) & (b < 90)
    duck = (np.maximum(np.maximum(r, g), b) > 60) & ~((b > r + 15) & (b > g + 10))

    print(f"image {width}x{height}, frame {frame}, {len(points)} mesh vertices")
    for name, mask, keep in (
        ("orange parts", orange, is_orange),
        ("whole duck ", duck, np.ones(len(points), dtype=bool)),
    ):
        ys, xs = np.nonzero(mask)
        print(f"  {name} predicted x {px[keep].min():7.1f} - {px[keep].max():7.1f}"
              f"   y {py[keep].min():7.1f} - {py[keep].max():7.1f}")
        print(f"  {name} in image  x {xs.min():7.1f} - {xs.max():7.1f}"
              f"   y {ys.min():7.1f} - {ys.max():7.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
