"""What the replay exporter, its verifier and its driver have to agree on.

Standard library only, on purpose. The verifier and the driver are meant to run
anywhere the exported data can be read -- including the website's own
environment and a CI job that has no MuJoCo and no GPU -- so they must not drag
in the exporter, which imports MuJoCo at module level.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

#: How far a decimated part may move the part's outline, in metres. A part that
#: sticks out further than this is a spike rather than a simplification, and the
#: 3D view would show a duck that is not the one in the clip: measured, three
#: parts did exactly that at the first ratio tried -- one grew by 21 mm.
OUTLINE_TOLERANCE = 0.002

#: How far a part's ENCLOSED VOLUME may move when it is decimated, as a
#: fraction of the original. The outline tolerance above only compares
#: bounding boxes, so it cannot see a part that has been crushed: a thin shell
#: whose walls fold inward keeps its bounding box and loses its volume. At the
#: ratio the exporter used to ship, the head cover kept 20% of its volume and
#: the 3D view showed a crumpled bucket where the clip shows a head.
VOLUME_TOLERANCE = 0.05

#: The version of the exported scene format. Bumped whenever the meaning of the
#: files changes, so a scene written by an older exporter is never reused: the
#: browser would read it with the wrong rules. The exporter records it in the
#: scene document and the verifier insists on it.
EXPORT_FORMAT = 2

#: Faces are written as 16-bit indices, which is half the bytes of 32-bit ones.
#: Every part has to stay under this many vertices for that to be legal.
UINT16_LIMIT = 65535

FLOAT32_BYTES = 4
UINT16_BYTES = 2

#: Where the exported data lives inside the website repository.
REPLAY_SUBDIR = Path("app") / "static" / "replay"

#: Where the replay pipeline works, derived from where this file is rather than
#: from one machine's layout. Each can be overridden so the same flow runs on a
#: laptop, in CI, or against a copy of the data.
TOOLS = Path(__file__).resolve().parent
#: The simulator repository, which owns these tools.
SIM = TOOLS.parent
#: The website repository, which owns the directory the data is written into.
PLATFORM = Path(os.environ.get("MICRODUCK_PLATFORM") or SIM.parent / "microduck-platform")
#: Which policies to record, and under which slug the site addresses them.
TARGETS = Path(os.environ.get("MICRODUCK_REPLAY_TARGETS") or TOOLS / "replay_targets.json")
#: The exported data: the directory the website serves as `/assets/replay/`.
REPLAY_DIR = Path(os.environ.get("MICRODUCK_REPLAY_OUT") or PLATFORM / REPLAY_SUBDIR)
#: Where the published weights are downloaded to. A scratch directory: a
#: recording is reproducible from the Hub, so this never has to be kept.
WORK = Path(os.environ.get("MICRODUCK_REPLAY_WORK")
            or SIM.parent.parent / "share" / "replay_work")


def pose_bytes(frames: int, bodies: int) -> int:
    """`<slug>.bin`: a position and a quaternion per body, per frame."""
    return frames * bodies * 7 * FLOAT32_BYTES


def camera_bytes(frames: int) -> int:
    """`<slug>.camera.bin`: the point the clip's camera looked at, per frame."""
    return frames * 3 * FLOAT32_BYTES


def scene_vertex_bytes(vertices: int) -> int:
    return vertices * 3 * FLOAT32_BYTES


def scene_face_bytes(faces: int) -> int:
    return faces * 3 * UINT16_BYTES


def slugs_with_replay(replay_dir: Path) -> set[str]:
    """The slugs the website will find a replay for, from its index.

    The index is the website's own source of truth, so this is the question the
    website would answer -- not "is there a file with this name".
    """
    try:
        index = json.loads((replay_dir / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return set((index.get("policies") or {}).keys())
