"""The command line's vocabulary, which has to match the publisher's.

The publisher names things `--encoding constant|phase|posture_flag` and
`--install-class a|b|c|s`. If the two spell them differently, somebody ends up
translating by hand, and a translation is where a wrong period gets in.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.cli import build_parser, main  # noqa: E402


def test_the_publishers_flag_names_are_all_accepted() -> None:
    parser = build_parser()
    args = parser.parse_args([
        "policy.onnx",
        "--encoding", "phase",
        "--install-class", "c",
        "--period-s", "13.457143",
        "--end-phase", "0.7",
        "--duration-s", "9.42",
        "--out", "clip.mp4",
    ])
    assert args.encoding == "phase"
    assert args.install_class == "c"
    assert args.period_s == 13.457143
    assert args.end_phase == 0.7
    assert args.duration_s == 9.42
    assert args.out == Path("clip.mp4")


def test_the_onnx_can_be_positional_or_flagged() -> None:
    parser = build_parser()
    assert parser.parse_args(["a.onnx", "--out", "x.mp4"]).onnx_positional == Path("a.onnx")
    assert parser.parse_args(["--onnx", "b.onnx", "--out", "x.mp4"]).onnx == Path("b.onnx")


def test_a_policy_is_required() -> None:
    with pytest.raises(SystemExit):
        main(["--out", "x.mp4"])


def test_the_run_dir_path_honours_the_overrides(tmp_path: Path) -> None:
    """`--run-dir` used to ignore `--period-s`, so a mistrained move previewed as
    if it completed instead of showing itself truncated at 70%."""
    from md_sim import cli
    from test_policy import ENV_YAML

    run = tmp_path / "run"
    (run / "params").mkdir(parents=True)
    (run / "policy.onnx").write_bytes(b"")
    (run / "params" / "env.yaml").write_text(ENV_YAML, encoding="utf-8")

    args = build_parser().parse_args([
        "--run-dir", str(run), "--out", str(tmp_path / "x.mp4"),
        "--period-s", "13.457143", "--install-class", "c", "--duration-s", "9.42",
    ])
    spec = cli._spec_from_run_dir(run, args)

    assert spec.period_s == 13.457143      # what the robot will be configured with
    assert spec.trained_period_s == 9.42    # what the policy was trained at
    assert spec.install_class == "c"
    assert spec.duration_s == 9.42
    # 9.42 of motion in a phase that ends at 0.7 of 13.457143: the move does not fit.
    assert spec.motion_completes_at_phi == pytest.approx(9.42 / 9.42)


def test_a_published_policy_folder_is_read_as_a_whole(tmp_path: Path) -> None:
    """A published policy is a FOLDER: policy.onnx + manifest.json + params/env.yaml.

    The manifest carries the class and the ROBOT's period; env.yaml carries the period
    the policy was TRAINED at. Reading the folder is what gets all three in one run.
    """
    from md_sim import cli
    from test_policy import ENV_YAML

    folder = tmp_path / "cmu43-walk"
    (folder / "params").mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "params" / "env.yaml").write_text(ENV_YAML, encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "kind": "episodic",
        "duration_s": 9.42,
        "command": {"encoding": "phase", "period_s": 13.457143, "end_phase": 0.7},
        "eval": {"install_class": "c"},
    }), encoding="utf-8")

    args = build_parser().parse_args(["--onnx", str(folder / "policy.onnx"), "--out", "x.mp4"])
    spec = cli._spec_from_onnx(folder / "policy.onnx", args)

    assert spec.policy_id == "cmu43-walk"   # the folder's name, not the file's stem
    assert spec.install_class == "c"
    assert spec.period_s == 13.457143
    assert spec.trained_period_s == 9.42
    assert spec.duration_s == 9.42
    assert spec.motion_completes_at_phi == pytest.approx(1.0)


def test_the_report_carries_the_three_things_a_publisher_needs(tmp_path: Path, monkeypatch) -> None:
    """The mp4 path, the install class, and — for a class-c policy — the period and duration."""
    from md_sim import cli

    class FakeSpec:
        policy_id = "p"
        install_class = "c"
        period_s = 13.457143
        trained_period_s = 9.42
        duration_s = 9.42
        motion_completes_at_phi = 1.0
        scene = "walk"

        def notes(self) -> list[str]:
            return ["a note"]

    class FakeResult:
        frames = [[[0]]]
        # `render` merges the spec's notes into the report's own.
        meta = {"install_class": "c", "period_used_s": 13.457143, "duration_s": 9.42,
                "notes": ["a note"]}

    monkeypatch.setattr(cli, "_spec_from_onnx", lambda *a, **k: FakeSpec())
    monkeypatch.setattr(cli, "render", lambda *a, **k: FakeResult())
    monkeypatch.setattr(cli, "write_mp4", lambda *a, **k: Path("clip.mp4"))

    out = tmp_path / "clip.mp4"
    assert main(["policy.onnx", "--out", str(out), "--print-json", "--quiet"]) == 0

    report = json.loads((tmp_path / "clip.json").read_text(encoding="utf-8"))
    assert report["install_class"] == "c"
    assert report["period_used_s"] == 13.457143
    assert report["duration_s"] == 9.42
    assert "a note" in report["notes"]
