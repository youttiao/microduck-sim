"""The replay tools: what the verifier catches, and what the exporter decides.

The verifier is the thing standing between a recording and the website, so it
gets tested against the failures it exists for rather than against a happy path
only. Everything here builds a small synthetic export in `tmp_path`; nothing
records a rollout, so the suite stays fast.
"""

from __future__ import annotations

import contextlib
import io
import json
import struct
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(TOOLS))

import export_replays  # noqa: E402
import replay_common  # noqa: E402
import verify_replays  # noqa: E402

SHA = "a" * 64

MESH_XML = """
<mujoco>
  <asset>
    <mesh name="m" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 1 2  0 1 3  0 2 3  1 2 3"/>
  </asset>
  <worldbody>
    <geom type="mesh" mesh="m"/>
  </worldbody>
</mujoco>
"""

OTHER_MESH_XML = MESH_XML.replace("0 0 1", "0 0 2")


def _model(xml: str = MESH_XML):
    import mujoco

    return mujoco.MjModel.from_xml_string(xml)


def _out(tmp_path: Path) -> Path:
    """The replay directory, kept apart from the target list beside it."""
    out = tmp_path / "replay"
    out.mkdir()
    return out


def _targets(tmp_path: Path, slugs: tuple[str, ...] = ("demo",)) -> Path:
    path = tmp_path / "targets.json"
    path.write_text(json.dumps([{"slug": slug} for slug in slugs]), encoding="utf-8")
    return path


def _licence(out: Path) -> None:
    (out / "LICENSE-MODELS.txt").write_text("attribution", encoding="utf-8")


def _write_scene(out: Path, *, vertices: int = 3, face_indices: tuple[int, ...] = (0, 1, 2),
                 outline: float = 0.0, fingerprint: str = "fingerprint",
                 volume: float = 1.0, decimated: bool = False,
                 export_format: int | None = replay_common.EXPORT_FORMAT,
                 decimate: float | None = None, duplicate_geom: bool = False) -> None:
    """A one-part robot whose buffers agree with its document."""
    vertex_bytes = replay_common.scene_vertex_bytes(vertices)
    face_bytes = replay_common.scene_face_bytes(1)
    (out / "scene-walk.bin").write_bytes(
        b"\x00" * vertex_bytes + struct.pack("<3H", *face_indices)
    )
    geom = {"name": "g", "mjcfIndex": 0, "body": 1, "mesh": 0, "pos": [0, 0, 0],
            "quat": [1, 0, 0, 0], "rgba": [1, 1, 1, 1]}
    geoms = [geom]
    if duplicate_geom:
        # The same part again in the same place: what a model that declares a
        # part as both "what you see" and "what it bumps into" produces.
        geoms.append({**geom, "name": "g_again", "mjcfIndex": 1})
    doc = {
        "scene": "walk",
        "bodies": ["world", "body1"],
        "geoms": geoms,
        "meshes": [{"name": "m", "vertexOffset": 0, "vertexCount": vertices,
                    "faceOffset": 0, "faceCount": 1,
                    "sourceVertices": vertices, "sourceFaces": 1,
                    "decimated": decimated, "outlineM": outline,
                    "volumeRatio": volume}],
        "floor": None,
        "meshFile": "scene-walk.bin",
        "vertexBytes": vertex_bytes,
        "faceBytes": face_bytes,
        "vertexCount": vertices,
        "faceCount": 1,
        "faceIndexBytes": 2,
        "sourceSha256": fingerprint,
        "worstOutlineM": outline,
        "worstVolumeRatio": volume,
        "exportFormat": export_format,
        "decimate": decimate,
        "mujoco": "3.10.0",
        "licence": "CC BY-NC-SA 4.0",
    }
    (out / "scene-walk.json").write_text(json.dumps(doc), encoding="utf-8")


def _write_policy(out: Path, slug: str = "demo", *, frames: int = 2, bodies: int = 2,
                  pose_bytes: int | None = None, digest: str = SHA,
                  index: bool = True) -> None:
    """One recording, and the index entry the website would read for it."""
    expected = replay_common.pose_bytes(frames, bodies)
    (out / f"{slug}.bin").write_bytes(b"\x00" * (expected if pose_bytes is None else pose_bytes))
    (out / f"{slug}.camera.bin").write_bytes(b"\x00" * replay_common.camera_bytes(frames))
    doc = {
        "slug": slug,
        "repo_id": f"owner/{slug}",
        "scene": "walk",
        "frames": frames,
        "bodies": bodies,
        "hz": 25,
        "camera": {"file": f"{slug}.camera.bin", "distance": 0.75, "fovy": 45.0},
        "fell_over": False,
        "duration_s": 2.0,
        "duck_time_s": 2.0,
        "onnx_sha256": digest,
        "poseFile": f"{slug}.bin",
        "poseBytes": expected,
    }
    (out / f"{slug}.json").write_text(json.dumps(doc), encoding="utf-8")
    if index:
        _write_index(out, {slug: {
            "file": f"{slug}.json", "bin": f"{slug}.bin", "scene": "walk",
            "frames": frames, "hz": 25, "bodies": bodies, "bytes": expected,
            "fell_over": False,
        }})


def _write_index(out: Path, policies: dict) -> None:
    (out / "index.json").write_text(
        json.dumps({"policies": policies, "scenes": ["walk"]}), encoding="utf-8"
    )


def _good(out: Path) -> None:
    """The smallest export that should pass: one robot, one recording."""
    _licence(out)
    _write_scene(out)
    _write_policy(out)


def _verify(out: Path, targets: Path, *extra: str) -> tuple[int, str]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = verify_replays.main(
            ["--replay-dir", str(out), "--targets", str(targets), *extra]
        )
    return code, buffer.getvalue()


# -- the shared numbers ------------------------------------------------------


def test_the_buffer_sizes_are_what_the_viewer_reads() -> None:
    # One position and one quaternion per body per frame, and a lookat per frame.
    assert replay_common.pose_bytes(2, 16) == 2 * 16 * 7 * 4
    assert replay_common.camera_bytes(673) == 673 * 3 * 4
    # 16-bit indices, three per face: the reason a part must stay under 65536.
    assert replay_common.scene_face_bytes(120198) == 120198 * 6
    assert replay_common.scene_vertex_bytes(59626) == 59626 * 12


def test_a_missing_or_broken_index_means_no_replays(tmp_path: Path) -> None:
    assert replay_common.slugs_with_replay(tmp_path) == set()
    (tmp_path / "index.json").write_text("{not json", encoding="utf-8")
    assert replay_common.slugs_with_replay(tmp_path) == set()
    _write_index(tmp_path, {"demo": {}})
    assert replay_common.slugs_with_replay(tmp_path) == {"demo"}


# -- the decimation ---------------------------------------------------------


def test_outline_error_counts_growth_and_shrinkage() -> None:
    import numpy as np

    before = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    grew = np.array([[-0.002, 0.0, 0.0], [1.0, 1.0, 1.0]])
    shrank = np.array([[0.0, 0.0, 0.0], [0.998, 1.0, 1.0]])
    assert export_replays._outline_error(before, before) == 0.0
    assert export_replays._outline_error(before, grew) == pytest.approx(0.002)
    assert export_replays._outline_error(before, shrank) == pytest.approx(0.002)
    assert export_replays._outline_error(grew, before) == pytest.approx(0.002)


def test_the_fingerprint_follows_the_robots_meshes() -> None:
    assert export_replays.source_fingerprint(_model()) == \
        export_replays.source_fingerprint(_model())
    assert export_replays.source_fingerprint(_model()) != \
        export_replays.source_fingerprint(_model(OTHER_MESH_XML))


def test_the_volume_of_a_part_is_what_a_crushed_shell_loses() -> None:
    import numpy as np

    # A unit cube: six faces, each 0.5 m^2, enclosing 1 m^3.
    lo, hi = 0.0, 0.5
    verts = np.array([[lo, lo, lo], [hi, lo, lo], [hi, hi, lo], [lo, hi, lo],
                      [lo, lo, hi], [hi, lo, hi], [hi, hi, hi], [lo, hi, hi]])
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                      [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                      [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    assert export_replays._signed_volume(verts, faces) == pytest.approx(0.125)

    # The same cube with its top face pushed in: it is still a closed shape,
    # but it encloses less, and that is what the gate reads.
    crushed = verts.copy()
    crushed[4:8] = np.array([[0.1, 0.1, 0.5], [0.4, 0.1, 0.5], [0.4, 0.4, 0.5], [0.1, 0.4, 0.5]])
    assert export_replays._signed_volume(crushed, faces) < 0.125


def test_a_scene_from_a_different_robot_is_not_reused(tmp_path: Path) -> None:
    out = _out(tmp_path)
    model = _model()
    fingerprint = export_replays.source_fingerprint(model)

    assert export_replays._scene_is_current(out, "walk", model) is False
    _write_scene(out, fingerprint="something else")
    assert export_replays._scene_is_current(out, "walk", model) is False
    _write_scene(out, fingerprint=fingerprint)
    assert export_replays._scene_is_current(out, "walk", model) is True


def test_a_scene_without_the_evidence_the_gate_needs_is_not_current(tmp_path: Path) -> None:
    # An export from before the outline evidence existed is re-done rather than
    # reused, so the gate is never left checking nothing.
    out = _out(tmp_path)
    _write_scene(out, fingerprint="anything")
    doc = json.loads((out / "scene-walk.json").read_text(encoding="utf-8"))
    del doc["worstOutlineM"]
    del doc["sourceSha256"]
    (out / "scene-walk.json").write_text(json.dumps(doc), encoding="utf-8")

    assert export_replays._scene_is_current(out, "walk", _model()) is False


# -- the gate ----------------------------------------------------------------


def test_a_consistent_export_passes(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)

    code, output = _verify(out, _targets(tmp_path), "--require-all")

    assert code == 0, output
    assert "nothing wrong found" in output


def test_a_truncated_pose_buffer_is_caught(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out)
    _write_policy(out, pose_bytes=8)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "demo.bin is 8 bytes" in output


def test_a_face_index_outside_its_part_is_caught(tmp_path: Path) -> None:
    # Indices are local to a part, so 5 is out of range for a three-vertex part.
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out, vertices=3, face_indices=(0, 1, 5))
    _write_policy(out)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "indexes vertex 5" in output


def test_a_part_too_big_for_16_bit_indices_is_caught(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out, vertices=70000, face_indices=(0, 1, 2))
    _write_policy(out)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "70000 vertices" in output


def test_a_decimated_part_that_grew_a_spike_is_caught(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out, outline=0.021)
    _write_policy(out)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "outline" in output
    assert "21.0 mm" in output


def test_a_part_that_was_crushed_is_caught(tmp_path: Path) -> None:
    # The outline check only compares bounding boxes, so a thin shell whose
    # walls folded inward passes it with its shape gone. The head cover kept
    # 20% of its volume that way, and the 3D view showed a crumpled bucket.
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out, volume=0.2, decimated=True)
    _write_policy(out)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "20% of the volume" in output


def test_a_part_drawn_twice_is_caught(tmp_path: Path) -> None:
    # A model that declares the same part as both "what you see" and "what it
    # bumps into" draws that surface twice, and the two copies fight over
    # which one is in front.
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out, duplicate_geom=True)
    _write_policy(out)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "drawn twice" in output


def test_a_scene_from_an_older_exporter_is_not_reused(tmp_path: Path) -> None:
    # The files mean something else now, so the scene is re-done rather than
    # reused by a reader with other rules.
    out = _out(tmp_path)
    _write_scene(out, fingerprint=export_replays.source_fingerprint(_model()),
                 export_format=1)

    assert export_replays._scene_is_current(out, "walk", _model()) is False


def test_a_scene_exported_with_another_decimation_is_not_reused(tmp_path: Path) -> None:
    # The meshes are the same ones either way, so the fingerprint alone cannot
    # tell a whole robot from a decimated one.
    out = _out(tmp_path)
    _write_scene(out, fingerprint=export_replays.source_fingerprint(_model()),
                 decimate=0.12)

    assert export_replays._scene_is_current(out, "walk", _model()) is False
    assert export_replays._scene_is_current(out, "walk", _model(), 0.12) is True


def test_a_recording_nobody_indexed_is_caught(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)
    # A second recording on disk that index.json does not mention: the website
    # would never show it, and nothing else would ever notice.
    _write_policy(out, slug="orphan", index=False)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "which index.json does not list" in output


def test_a_stray_json_file_does_not_crash_the_gate(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)
    (out / "notes.json").write_text('["not", "a", "recording"]', encoding="utf-8")

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "is not a recording" in output


def test_a_recording_without_a_traceable_weight_file_is_caught(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out)
    _write_policy(out, digest="not-a-sha")

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "not a sha256" in output


def test_a_recording_whose_bodies_are_not_the_robots_is_caught(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _licence(out)
    _write_scene(out)
    _write_policy(out, bodies=3)

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "3 bodies of poses, but the scene has 2" in output


def test_the_index_has_to_agree_with_the_document(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    index["policies"]["demo"]["frames"] = 99
    _write_index(out, index["policies"])

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "the index says frames=99" in output


def test_the_mesh_licence_has_to_travel_with_the_meshes(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)
    (out / "LICENSE-MODELS.txt").unlink()

    code, output = _verify(out, _targets(tmp_path))

    assert code == 1
    assert "LICENSE-MODELS.txt is missing" in output


def test_a_target_with_no_replay_is_reported_and_only_fails_on_demand(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)
    targets = _targets(tmp_path, ("demo", "brand-new"))

    code, output = _verify(out, targets)
    assert code == 0, output
    assert "no replay yet: brand-new" in output

    code, output = _verify(out, targets, "--require-all")
    assert code == 1
    assert "target brand-new has no replay" in output


# -- the exporter's own decisions -------------------------------------------


def test_listing_what_is_missing_touches_nothing(tmp_path: Path) -> None:
    targets = _targets(tmp_path)
    out = tmp_path / "replay"

    assert export_replays.main(["--list", "--out", str(out), "--targets", str(targets)]) == 0

    # Not even the directory: asking what is missing must not dirty anything.
    assert not out.exists()


def test_a_target_list_with_nothing_missing_records_nothing(tmp_path: Path) -> None:
    out = _out(tmp_path)
    _good(out)
    before = {path.name: path.stat().st_mtime_ns for path in out.iterdir()}

    code = export_replays.main(
        ["--out", str(out), "--targets", str(_targets(tmp_path))]
    )

    assert code == 0
    assert {path.name: path.stat().st_mtime_ns for path in out.iterdir()} == before


def _repo_targets(tmp_path: Path, slugs: tuple[str, ...] = ("demo",)) -> Path:
    """Targets with the repo id the exporter prints and records from."""
    path = tmp_path / "targets.json"
    path.write_text(
        json.dumps([{"slug": slug, "repo_id": f"owner/{slug}"} for slug in slugs]),
        encoding="utf-8",
    )
    return path


def test_nothing_missing_does_not_even_build_the_robot(tmp_path: Path, monkeypatch) -> None:
    # The no-op has to stay cheap: no model, no rollout, no file touched. That is
    # what makes "run it before every deploy" a safe thing to do.
    out = _out(tmp_path)
    _good(out)

    def _never(*args, **kwargs):
        raise AssertionError("a run with nothing to record must not build the robot")

    monkeypatch.setattr(export_replays, "load_spec", _never)
    monkeypatch.setattr(export_replays, "_build_model", _never)

    assert export_replays.main(
        ["--out", str(out), "--targets", str(_repo_targets(tmp_path))]
    ) == 0


def test_force_scene_redoes_the_robot_when_nothing_is_missing(
    tmp_path: Path, monkeypatch
) -> None:
    # The one flag that fixes a scene left behind by an older exporter used to be
    # swallowed by the "nothing to record" return -- which is precisely when the
    # gate complains about that scene.
    out = _out(tmp_path)
    _good(out)
    exported: list[str] = []

    class _Spec:
        scene = "walk"

    monkeypatch.setattr(export_replays, "load_spec", lambda *args, **kwargs: _Spec())
    monkeypatch.setattr(export_replays, "_build_model", lambda spec: (object(), None, None))
    monkeypatch.setattr(
        export_replays, "export_scene",
        lambda model, scene, out_dir, keep_ratio=None: exported.append(scene),
    )

    code = export_replays.main(
        ["--out", str(out), "--targets", str(_repo_targets(tmp_path)), "--force-scene"]
    )

    assert code == 0
    assert exported == ["walk"]
