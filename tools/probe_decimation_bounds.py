#!/usr/bin/env python3
"""How far does decimation move each part's outline?

    python D:\\duck\\repos\\microduck-sim\\tools\\probe_decimation_bounds.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DUCK = Path("D:/duck")
SIM = DUCK / "repos" / "microduck-sim"
REPLAY = DUCK / "repos" / "microduck-platform" / "app" / "static" / "replay"

sys.path.insert(0, str(SIM))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mujoco  # noqa: E402

from export_replays import KEEP_RATIO, MIN_FACES, _decimate  # noqa: E402
from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import _build_model  # noqa: E402


def main() -> int:
    spec = load_spec("expressive-cmu43t01walk",
                     DUCK / "share" / "replay_work" / "expressive-cmu43t01walk" / "policy.onnx",
                     DUCK / "share" / "replay_work" / "expressive-cmu43t01walk")
    model, _data, _bam = _build_model(spec)

    worst = []
    for mid in range(model.nmesh):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mid) or f"mesh{mid}"
        vadr, vnum = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        fadr, fnum = int(model.mesh_faceadr[mid]), int(model.mesh_facenum[mid])
        verts = np.asarray(model.mesh_vert[vadr:vadr + vnum], dtype=np.float32)
        faces = np.asarray(model.mesh_face[fadr:fadr + fnum], dtype=np.int32)
        out, _out_faces, simplified = _decimate(verts, faces, name)
        before = verts.min(axis=0), verts.max(axis=0)
        after = out.min(axis=0), out.max(axis=0)
        grown = float(np.maximum(after[0] - before[0], before[1] - after[1]).max()) * 1000
        shrunk = float(np.maximum(before[0] - after[0], after[1] - before[1]).max()) * 1000
        worst.append((max(grown, shrunk), grown, shrunk, name, len(faces), len(out), simplified))

    worst.sort(reverse=True)
    print(f"keep ratio {KEEP_RATIO}, minimum faces {MIN_FACES}")
    print(f"{'mesh':<24} {'faces':>8} {'->':>8} {'grew mm':>9} {'shrank mm':>10}")
    for _dev, grown, shrunk, name, before, after, simplified in worst:
        flag = "" if simplified else "  (not simplified)"
        print(f"{name:<24} {before:>8} {after:>8} {grown:>9.1f} {shrunk:>10.1f}{flag}")
    print(f"\nworst outline change: {worst[0][0]:.1f} mm on {worst[0][3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
