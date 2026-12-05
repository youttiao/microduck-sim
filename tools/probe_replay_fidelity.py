#!/usr/bin/env python3
"""Check that what the browser assembles is what MuJoCo actually simulated.

The website rebuilds each frame from two things: the recorded body poses and the
exported scene (each geom's offset inside its body). This re-runs the rollout and
compares, at every recorded frame, the world position/orientation the browser
would compute for every geom against MuJoCo's own `geom_xpos` / `geom_xmat`.

It also writes a few of MuJoCo's own frames as PNG, so the 3D view can be compared
against the clip's source pixels rather than against a guess.

    python D:\\duck\\repos\\microduck-sim\\tools\\probe_replay_fidelity.py expressive-cmu43t01walk
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"
OUT = DUCK / "repos" / "microduck-platform" / "app" / "static" / "replay"
SHOTS = DUCK / "share" / "replay_shots"

sys.path.insert(0, str(SIM))

import mujoco  # noqa: E402

from md_sim import render as R  # noqa: E402
from md_sim.policy import load_spec  # noqa: E402


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """MuJoCo (w, x, y, z) -> 3x3 rotation."""
    w, x, y, z = [float(v) for v in q]
    n = (w * w + x * x + y * y + z * z) ** 0.5
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def main() -> int:
    slug = sys.argv[1] if len(sys.argv) > 1 else "expressive-cmu43t01walk"
    work = DUCK / "share" / "replay_work" / slug
    spec = load_spec(slug, work / "policy.onnx", work)

    # Record MuJoCo's own geom world transforms at exactly the instants the poses
    # are recorded, by wrapping the function the renderer already calls.
    geom_world: list[tuple[np.ndarray, np.ndarray]] = []
    original = R._body_poses

    def patched(data):
        geom_world.append((data.geom_xpos.copy(), data.geom_xmat.copy()))
        return original(data)

    R._body_poses = patched
    try:
        result = R.render(spec, R.RenderOptions(record_poses=True, fps=25))
    finally:
        R._body_poses = original

    poses = result.body_poses()
    print(f"frames={poses.shape[0]} bodies={poses.shape[1]} geom_samples={len(geom_world)}")

    scene = json.loads((OUT / f"scene-{spec.scene}.json").read_text(encoding="utf-8"))
    exported = np.fromfile(OUT / f"{slug}.bin", dtype="<f4").reshape(poses.shape)
    print(f"exported poses identical to this re-run: {np.allclose(exported, poses, atol=1e-6)} "
          f"(max |diff| {float(np.abs(exported - poses).max()):.2e})")

    # The exporter walked model.geom in order and kept the mesh geoms; redo that
    # mapping so each exported geom can be matched to its MuJoCo id.
    model, _data, _bam = R._build_model(spec)
    mesh_geom_ids = [
        g for g in range(model.ngeom)
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    ]
    assert len(mesh_geom_ids) == len(scene["geoms"]), (len(mesh_geom_ids), len(scene["geoms"]))

    worst_pos = 0.0
    worst_rot = 0.0
    worst_at = None
    for f in range(min(len(geom_world), poses.shape[0])):
        gxpos, gxmat = geom_world[f]
        for i, geom in enumerate(scene["geoms"]):
            b = geom["body"]
            body_pos = poses[f, b, 0:3].astype(np.float64)
            body_mat = quat_to_mat(poses[f, b, 3:7])
            pos = body_pos + body_mat @ np.asarray(geom["pos"], dtype=np.float64)
            mat = body_mat @ quat_to_mat(np.asarray(geom["quat"], dtype=np.float64))
            gid = mesh_geom_ids[i]
            dp = float(np.abs(pos - gxpos[gid]).max())
            dr = float(np.abs(mat - gxmat[gid].reshape(3, 3)).max())
            if dp > worst_pos:
                worst_pos = dp
                worst_at = (f, geom["name"], gid)
            worst_rot = max(worst_rot, dr)

    print(f"browser-computed geom position vs MuJoCo: max |diff| {worst_pos:.2e} m"
          f"  (worst at frame/geom {worst_at})")
    print(f"browser-computed geom rotation vs MuJoCo: max |diff| {worst_rot:.2e}")

    # Where each geom ends up, so the layout can be read off.
    f = min(120, poses.shape[0] - 1)
    print(f"\ngeom world positions at frame {f} (body, name, x y z):")
    for i, geom in enumerate(scene["geoms"]):
        b = geom["body"]
        body_pos = poses[f, b, 0:3].astype(np.float64)
        body_mat = quat_to_mat(poses[f, b, 3:7])
        pos = body_pos + body_mat @ np.asarray(geom["pos"], dtype=np.float64)
        print(f"  {scene['bodies'][b]:<18} {geom['name']:<28} "
              f"{pos[0]:+.3f} {pos[1]:+.3f} {pos[2]:+.3f}")

    SHOTS.mkdir(parents=True, exist_ok=True)
    for index in (0, 60, 120, 195):
        if index < len(result.frames):
            Image.fromarray(result.frames[index]).save(SHOTS / f"mujoco-{slug}-{index:03d}.png")
            print(f"wrote {SHOTS / f'mujoco-{slug}-{index:03d}.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
