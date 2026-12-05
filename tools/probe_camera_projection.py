#!/usr/bin/env python3
"""Which camera did the pixels come from?

`scene.camera[0].pos` puts the camera 3.4 cm to the -x side of
`lookat - forward * distance`. The orange parts (beak, feet) are the only orange
thing in the scene, so projecting their vertices with each candidate camera and
comparing the predicted x range against the rendered pixels settles which one the
renderer actually used.

    python D:\\duck\\repos\\microduck-sim\\tools\\probe_camera_projection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"
sys.path.insert(0, str(SIM))

import mujoco  # noqa: E402

from md_sim import upstream  # noqa: E402
from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import _build_model, _make_camera, _place_home  # noqa: E402

W, H = 480, 360


def project(points: np.ndarray, pos: np.ndarray, forward: np.ndarray, up: np.ndarray,
            fovy_deg: float) -> tuple[np.ndarray, np.ndarray]:
    right = np.cross(forward, up)
    true_up = np.cross(right, forward)
    rel = points - pos
    depth = rel @ forward
    focal = (H / 2) / np.tan(np.radians(fovy_deg) / 2)
    return (W / 2 + (rel @ right) / depth * focal,
            H / 2 - (rel @ true_up) / depth * focal)


def main() -> int:
    work = DUCK / "share" / "replay_work" / "expressive-cmu43t01walk"
    spec = load_spec("expressive-cmu43t01walk", work / "policy.onnx", work)
    model, data, bam = _build_model(spec)
    ip = upstream.infer_policy()
    policy = ip.PolicyInference(model=model, data=data, action_scale=1.0, bam_ctrl=bam,
                                new_cmd_obs=True, use_projected_gravity=True,
                                walking_onnx_path=str(work / "policy.onnx"))
    _place_home(model, data, policy, bam)

    renderer = mujoco.Renderer(model, H, W)
    cam = _make_camera("front")
    cam.lookat[:] = [0.0, 0.0, 0.12]
    renderer.update_scene(data, camera=cam)
    frame = renderer.render().copy()
    gl = renderer.scene.camera[0]

    r, g, b = (frame[..., i].astype(int) for i in range(3))
    orange = (r > 150) & (g > 60) & (g < 170) & (b < 90)
    ys, xs = np.nonzero(orange)
    print(f"rendered orange pixels: {len(xs)}  x {xs.min()}-{xs.max()}  y {ys.min()}-{ys.max()}")
    # Every vertex of every orange geom, in the world.
    world_points = []
    for gid in range(model.ngeom):
        if int(model.geom_type[gid]) != int(mujoco.mjtGeom.mjGEOM_MESH):
            continue
        mat = int(model.geom_matid[gid])
        rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[gid]
        if not (rgba[0] > 0.8 and rgba[1] < 0.6 and rgba[2] < 0.3):
            continue
        mid = int(model.geom_dataid[gid])
        vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=np.float64)
        xmat = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        world_points.append(data.geom_xpos[gid] + verts @ xmat.T)
    points = np.concatenate(world_points)
    print(f"orange vertices: {len(points)}")

    forward = np.asarray(gl.forward, dtype=np.float64)
    up = np.asarray(gl.up, dtype=np.float64)
    lookat = np.asarray(cam.lookat, dtype=np.float64)
    reported = np.asarray(gl.pos, dtype=np.float64)
    ideal = lookat - forward * float(cam.distance)

    for name, pos in (("reported (scene.camera[0].pos)", reported),
                      ("ideal (lookat - forward * distance)", ideal)):
        px, py = project(points, pos, forward, up, 45.0)
        print(f"{name:<38} predicted orange x {px.min():.1f}-{px.max():.1f}"
              f"  y {py.min():.1f}-{py.max():.1f}")

    renderer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
