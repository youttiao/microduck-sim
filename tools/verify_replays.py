#!/usr/bin/env python3
"""Check the exported replay data before it is committed or deployed.

Every check here is something that would go wrong silently: a buffer whose size
does not match its document, a face index pointing outside its part, a decimated
part that grew a spike, a recording whose body count is not the robot's, an
index that forgot a file, a recording nobody indexed. A replay that is wrong
still loads -- it just shows a duck that is not the one in the clip.

Standard library only, plus `replay_common`, so this runs in the website's
environment, in CI, or on a laptop with no MuJoCo and no GPU.

    python tools/verify_replays.py
    python tools/verify_replays.py --require-all     # fail when a target has no replay
    python tools/verify_replays.py --replay-dir <dir>
"""

from __future__ import annotations

import argparse
import array
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from replay_common import (  # noqa: E402
    EXPORT_FORMAT,
    FLOAT32_BYTES,
    OUTLINE_TOLERANCE,
    REPLAY_DIR,
    TARGETS,
    UINT16_BYTES,
    UINT16_LIMIT,
    VOLUME_TOLERANCE,
    camera_bytes,
    pose_bytes,
    scene_face_bytes,
    scene_vertex_bytes,
)

HEX = set("0123456789abcdef")

if array.array("f").itemsize != FLOAT32_BYTES or array.array("H").itemsize != UINT16_BYTES:
    raise SystemExit("this platform's array types are not 4 and 2 bytes wide")


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)


def _load(path: Path, report: Report, label: str) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        report.error(f"{label}: cannot read {path.name} ({exc})")
    except ValueError as exc:
        report.error(f"{label}: {path.name} is not JSON ({exc})")
    return None


def _little_endian(values: array.array) -> array.array:
    # The buffers are written little-endian whatever the machine wrote them on.
    if sys.byteorder != "little":
        values.byteswap()
    return values


def check_scene(path: Path, out_dir: Path, report: Report) -> dict | None:
    """One robot: its documents, its buffers, and what the decimation did."""
    doc = _load(path, report, path.name)
    if doc is None:
        return None
    label = f"scene {doc.get('scene') or path.stem}"

    required = (
        "meshFile", "vertexBytes", "faceBytes", "vertexCount", "faceCount",
        "faceIndexBytes", "bodies", "geoms", "meshes", "sourceSha256", "worstOutlineM",
        "worstVolumeRatio", "exportFormat",
    )
    missing = [key for key in required if key not in doc]
    if missing:
        report.error(f"{label}: no {', '.join(missing)}")
        # Still handed back, so the recordings that use this scene are checked
        # against it rather than each reporting the same root cause again.
        return doc

    if doc["exportFormat"] != EXPORT_FORMAT:
        report.error(f"{label}: exportFormat is {doc['exportFormat']}, this verifier "
                     f"reads {EXPORT_FORMAT} -- the file means something else now")

    if doc["faceIndexBytes"] != UINT16_BYTES:
        report.error(f"{label}: faceIndexBytes is {doc['faceIndexBytes']}, "
                     f"this verifier only reads {UINT16_BYTES}")

    if doc["vertexBytes"] != scene_vertex_bytes(doc["vertexCount"]):
        report.error(f"{label}: {doc['vertexCount']} vertices should be "
                     f"{scene_vertex_bytes(doc['vertexCount'])} bytes, "
                     f"the document says {doc['vertexBytes']}")
    if doc["faceBytes"] != scene_face_bytes(doc["faceCount"]):
        report.error(f"{label}: {doc['faceCount']} faces should be "
                     f"{scene_face_bytes(doc['faceCount'])} bytes, "
                     f"the document says {doc['faceBytes']}")

    try:
        blob = (out_dir / doc["meshFile"]).read_bytes()
    except OSError as exc:
        report.error(f"{label}: cannot read {doc['meshFile']} ({exc})")
        return doc
    if len(blob) != doc["vertexBytes"] + doc["faceBytes"]:
        report.error(f"{label}: {doc['meshFile']} is {len(blob)} bytes, the document says "
                     f"{doc['vertexBytes'] + doc['faceBytes']}")
        return doc

    vertices = _little_endian(array.array("f"))
    vertices.frombytes(blob[: doc["vertexBytes"]])
    faces = _little_endian(array.array("H"))
    faces.frombytes(blob[doc["vertexBytes"]:])

    if len(vertices) != doc["vertexCount"] * 3:
        report.error(f"{label}: {len(vertices)} floats for {doc['vertexCount']} vertices")
    if len(faces) != doc["faceCount"] * 3:
        report.error(f"{label}: {len(faces)} indices for {doc['faceCount']} faces")

    not_finite = [i for i, value in enumerate(vertices) if not math.isfinite(value)]
    if not_finite:
        report.error(f"{label}: {len(not_finite)} vertex floats are not finite "
                     f"(the first at index {not_finite[0]})")

    bodies = doc["bodies"]
    meshes = doc["meshes"]
    for mesh in meshes:
        part = mesh.get("name") or "?"
        count = mesh["vertexCount"]
        if count > UINT16_LIMIT:
            report.error(f"{label}: part {part} has {count} vertices; "
                         f"{UINT16_LIMIT} is as many as {UINT16_BYTES}-byte indices can address")
        if mesh["vertexOffset"] + count > doc["vertexCount"]:
            report.error(f"{label}: part {part} runs past the end of the vertex buffer")
        if mesh["faceOffset"] + mesh["faceCount"] > doc["faceCount"]:
            report.error(f"{label}: part {part} runs past the end of the index buffer")

        outline = mesh.get("outlineM")
        if outline is None:
            report.error(f"{label}: part {part} has no outlineM, so what the decimation "
                         "did to it cannot be checked")
        elif outline > OUTLINE_TOLERANCE:
            report.error(f"{label}: part {part} moved its outline by {outline * 1000:.1f} mm, "
                         f"more than the {OUTLINE_TOLERANCE * 1000:.0f} mm allowed")

        # The volume a part encloses. The outline check above only compares
        # bounding boxes, so a part that has been crushed -- a thin shell whose
        # walls folded inward -- passes it with its shape gone. The head cover
        # kept 20% of its volume that way, and the 3D view showed a crumpled
        # bucket where the clip shows a head.
        volume = mesh.get("volumeRatio")
        decimated = mesh.get("decimated")
        if volume is None:
            report.error(f"{label}: part {part} has no volumeRatio, so whether it was "
                         "crushed cannot be checked")
        elif abs(volume - 1.0) > VOLUME_TOLERANCE:
            report.error(f"{label}: part {part} encloses {volume * 100:.0f}% of the volume "
                         f"it had, more than the {VOLUME_TOLERANCE * 100:.0f}% allowed "
                         "-- the part was crushed or inflated, not simplified")
        if decimated is None:
            report.error(f"{label}: part {part} does not say whether it was decimated")
        elif not decimated:
            # A part that claims it was not decimated has to be the model's own
            # mesh, triangle for triangle.
            source_faces = mesh.get("sourceFaces")
            source_verts = mesh.get("sourceVertices")
            if source_faces is not None and mesh["faceCount"] != source_faces:
                report.error(f"{label}: part {part} was not decimated but has "
                             f"{mesh['faceCount']} faces instead of the model's "
                             f"{source_faces}")
            if source_verts is not None and mesh["vertexCount"] != source_verts:
                report.error(f"{label}: part {part} was not decimated but has "
                             f"{mesh['vertexCount']} vertices instead of the model's "
                             f"{source_verts}")

        # Face indices are local to the part, which is how the viewer reads them:
        # it slices that part's own vertices and that part's own indices.
        start = mesh["faceOffset"] * 3
        block = faces[start:start + mesh["faceCount"] * 3]
        if block and max(block) >= count:
            report.error(f"{label}: part {part} indexes vertex {max(block)} "
                         f"but only has {count}")

    drawn: dict[tuple, str] = {}
    indices: set[int] = set()
    for geom in doc["geoms"]:
        gname = geom.get("name") or "?"
        if not 0 <= geom.get("mesh", -1) < len(meshes):
            report.error(f"{label}: geom {gname} points at mesh {geom.get('mesh')}, "
                         f"there are {len(meshes)}")
        if not 0 <= geom.get("body", -1) < len(bodies):
            report.error(f"{label}: geom {gname} points at body {geom.get('body')}, "
                         f"there are {len(bodies)}")
        # Which geom of the MJCF this is. The exporter drops the duplicate
        # declarations, so the order alone would not be enough to find it.
        mjcf = geom.get("mjcfIndex")
        if not isinstance(mjcf, int) or mjcf < 0:
            report.error(f"{label}: geom {gname} has no mjcfIndex, so it cannot be "
                         "checked against the model it came from")
        elif mjcf in indices:
            report.error(f"{label}: geom {gname} and another one both claim to be "
                         f"geom {mjcf} of the model")
        else:
            indices.add(mjcf)
        # The same part is often declared twice -- once as what you see and once
        # as what the robot bumps into -- with the same mesh in the same place.
        # Drawn twice, the two copies fight over which one is in front and the
        # surface breaks up. Drawn once, it is the part.
        key = (geom.get("body"), geom.get("mesh"),
               tuple(geom.get("pos") or ()), tuple(geom.get("quat") or ()))
        if key in drawn:
            report.error(f"{label}: geom {gname} draws the same mesh in the same place as "
                         f"{drawn[key]} -- the surface is drawn twice")
        else:
            drawn[key] = gname

    if doc["worstOutlineM"] > OUTLINE_TOLERANCE:
        report.error(f"{label}: the worst outline change is "
                     f"{doc['worstOutlineM'] * 1000:.1f} mm, more than the "
                     f"{OUTLINE_TOLERANCE * 1000:.0f} mm allowed")

    worst_volume = doc["worstVolumeRatio"]
    if abs(worst_volume - 1.0) > VOLUME_TOLERANCE:
        report.error(f"{label}: the worst part encloses {worst_volume * 100:.0f}% of the "
                     f"volume it had, more than the {VOLUME_TOLERANCE * 100:.0f}% allowed")

    return doc


def check_policy(slug: str, entry: dict, out_dir: Path,
                 scenes: dict[str, dict], report: Report) -> None:
    """One recording: its buffers, its camera, its weights, and its index entry."""
    label = f"replay {slug}"
    filename = entry.get("file")
    if not filename:
        report.error(f"{label}: the index has no file for it")
        return
    doc = _load(out_dir / str(filename), report, label)
    if doc is None:
        return

    if doc.get("slug") != slug:
        report.error(f"{label}: its document says slug {doc.get('slug')!r}")

    frames = doc.get("frames")
    bodies = doc.get("bodies")
    if not isinstance(frames, int) or not isinstance(bodies, int) or frames < 1 or bodies < 1:
        report.error(f"{label}: frames={frames!r} bodies={bodies!r}")
        return

    pose_file = doc.get("poseFile")
    if not pose_file:
        report.error(f"{label}: no poseFile")
    else:
        try:
            size = (out_dir / str(pose_file)).stat().st_size
        except OSError as exc:
            report.error(f"{label}: cannot read {pose_file} ({exc})")
        else:
            if size != pose_bytes(frames, bodies):
                report.error(f"{label}: {pose_file} is {size} bytes; {frames} frames x "
                             f"{bodies} bodies should be {pose_bytes(frames, bodies)}")

    camera = doc.get("camera") or {}
    camera_file = camera.get("file")
    if not camera_file:
        report.error(f"{label}: no camera file, so the 3D view cannot start from the "
                     "clip's own viewpoint")
    else:
        try:
            size = (out_dir / str(camera_file)).stat().st_size
        except OSError as exc:
            report.error(f"{label}: cannot read {camera_file} ({exc})")
        else:
            if size != camera_bytes(frames):
                report.error(f"{label}: {camera_file} is {size} bytes; {frames} frames "
                             f"should be {camera_bytes(frames)}")

    digest = str(doc.get("onnx_sha256") or "")
    if len(digest) != 64 or not set(digest) <= HEX:
        report.error(f"{label}: onnx_sha256 is {digest!r}, not a sha256 -- the recording "
                     "cannot be traced back to a weight file")

    scene = scenes.get(doc.get("scene"))
    if scene is None:
        report.error(f"{label}: scene {doc.get('scene')!r} has not been exported")
    elif len(scene["bodies"]) != bodies:
        report.error(f"{label}: {bodies} bodies of poses, but the scene has "
                     f"{len(scene['bodies'])}")

    # The index is what the website reads; it has to agree with the document.
    for key, document_key in (
        ("bin", "poseFile"), ("scene", "scene"), ("frames", "frames"),
        ("hz", "hz"), ("bodies", "bodies"), ("bytes", "poseBytes"),
    ):
        if entry.get(key) != doc.get(document_key):
            report.error(f"{label}: the index says {key}={entry.get(key)!r}, "
                         f"the document says {doc.get(document_key)!r}")


def _finish(report: Report, replays: int, scenes: int, gaps: list[str]) -> int:
    print(f"{replays} replay(s) · {scenes} scene(s)")
    for slug in gaps:
        print(f"  no replay yet: {slug}")
    for message in report.warnings:
        print(f"  warning: {message}")
    for message in report.errors:
        print(f"  ERROR: {message}")
    if report.errors:
        print(f"\n{len(report.errors)} problem(s) -- do not commit or deploy this data")
        return 1
    print("  nothing wrong found")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay-dir", type=Path, default=REPLAY_DIR)
    ap.add_argument("--targets", type=Path, default=TARGETS)
    ap.add_argument("--require-all", action="store_true",
                    help="fail when a target has no replay, instead of only reporting it")
    args = ap.parse_args(argv)

    out_dir: Path = args.replay_dir
    report = Report()

    if not (out_dir / "LICENSE-MODELS.txt").is_file():
        report.error("LICENSE-MODELS.txt is missing: the mesh licence requires the "
                     "attribution to travel with the meshes")

    index = _load(out_dir / "index.json", report, "index")
    if index is None:
        return _finish(report, 0, 0, [])
    policies = index.get("policies") or {}

    scenes: dict[str, dict] = {}
    for path in sorted(out_dir.glob("scene-*.json")):
        doc = check_scene(path, out_dir, report)
        if doc is not None:
            scenes[doc.get("scene") or path.stem] = doc

    for slug, entry in sorted(policies.items()):
        check_policy(slug, entry, out_dir, scenes, report)

    # A recording nobody indexed is a recording the website will never show.
    for path in sorted(out_dir.glob("*.json")):
        if path.name == "index.json" or path.name.startswith("scene-"):
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            report.error(f"{path.name} is in the replay directory but is not readable JSON ({exc})")
            continue
        if not isinstance(document, dict):
            report.error(f"{path.name} is in the replay directory but is not a recording")
            continue
        slug = document.get("slug")
        if slug not in policies:
            report.error(f"{path.name} records {slug!r}, which index.json does not list")

    # Targets with no replay yet. Reported rather than failed by default: a policy
    # published this morning legitimately has none, and the website says so on its
    # page. `--require-all` is for the moment before a deploy.
    gaps: list[str] = []
    try:
        targets = json.loads(args.targets.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report.warn(f"cannot read {args.targets} ({exc}); not checking for gaps")
        targets = []
    for target in targets:
        slug = target.get("slug")
        if slug and slug not in policies:
            gaps.append(slug)
    if gaps and args.require_all:
        for slug in gaps:
            report.error(f"target {slug} has no replay")

    return _finish(report, len(policies), len(scenes), gaps)


if __name__ == "__main__":
    raise SystemExit(main())
