"""Tests for the policy spec: the class, the periods, and the phase arithmetic.

These are the parts a wrong preview would come from, so they are tested without
rendering anything — the render is slow and needs the upstream checkout.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.policy import (  # noqa: E402
    END_PHASE,
    PolicySpec,
    _class_from_env_yaml,
    _trained_period_from_env_yaml,
    load_spec,
)


ENV_YAML = """\
commands:
  twist:
    resampling_time_range: !!python/tuple
    - 3.0
    - 8.0
    ranges:
      lin_vel_x: !!python/tuple
      - -1.0
      - 1.0
      lin_vel_y: !!python/tuple
      - -1.0
      - 1.0
      ang_vel_z: !!python/tuple
      - -0.5
      - 0.5
    viz:
      z_offset: 0.2
      scale: 0.5
    class_type: !!python/name:mjlab_microduck.tasks.mdp.GroundPickPhaseCommand ''
    period: 9.42
    randomize_phase: false
curriculum:
  action_rate_weight:
    func: !!python/name:mjlab_microduck.tasks.mdp.reward_weight ''
"""


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "env.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_reads_the_trained_period(tmp_path: Path) -> None:
    """The period is under `commands.twist`, past a `viz:` key that used to end the scan."""
    assert _trained_period_from_env_yaml(_write(tmp_path, ENV_YAML)) == 9.42


def test_reads_the_command_class(tmp_path: Path) -> None:
    """A phase command means a phase policy, whatever the manifest says."""
    assert _class_from_env_yaml(_write(tmp_path, ENV_YAML)) == "c"


def test_a_velocity_command_is_a_gait(tmp_path: Path) -> None:
    text = ENV_YAML.replace(
        "mjlab_microduck.tasks.mdp.GroundPickPhaseCommand",
        "mjlab.envs.mdp.velocity_command.UniformVelocityCommand",
    )
    assert _class_from_env_yaml(_write(tmp_path, text)) == "b"


def test_a_zero_velocity_command_is_a_one_shot(tmp_path: Path) -> None:
    text = ENV_YAML.replace(
        """      lin_vel_x: !!python/tuple
      - -1.0
      - 1.0""",
        """      lin_vel_x: !!python/tuple
      - -0.01
      - 0.01""",
    ).replace(
        "mjlab_microduck.tasks.mdp.GroundPickPhaseCommand",
        "mjlab.envs.mdp.velocity_command.UniformVelocityCommand",
    )
    assert _class_from_env_yaml(_write(tmp_path, text)) == "a"


def _spec(**kwargs) -> PolicySpec:
    base = dict(
        policy_id="p",
        onnx=Path("/nonexistent.onnx"),
        install_class="c",
        period_s=13.457143,
        trained_period_s=9.42,
        duration_s=9.42,
    )
    base.update(kwargs)
    return PolicySpec(**base)


def test_the_move_is_cut_off_when_it_finishes_late() -> None:
    """A motion that needs phi = 1.0 does not fit in the daemon's 0.7 window."""
    spec = _spec()
    assert spec.motion_completes_at_phi == pytest.approx(1.0)
    notes = " ".join(spec.notes())
    assert "掐断" in notes
    assert "13.457143" in notes


def test_a_correctly_trained_policy_is_not_cut_off() -> None:
    """Trained at T/0.7, the motion finishes exactly on the hand-back."""
    spec = _spec(period_s=9.42 / 0.7, trained_period_s=9.42 / 0.7)
    assert spec.motion_completes_at_phi == pytest.approx(END_PHASE)
    notes = " ".join(spec.notes())
    assert "掐断" not in notes
    assert "对得上" in notes


def test_two_periods_mean_the_action_runs_at_another_speed() -> None:
    """Two different periods is not just two numbers to compare.

    The robot advances the phase at 1/period, and the policy was trained with
    its own period as the time axis. So a policy trained at 9.42 and installed
    at 13.457143 runs its motion at 9.42/13.457143 = 70% of the speed it was
    trained at: the whole move would take 13.46 s, and the robot takes the
    control back after 9.42 s — so only 70% of it ever plays.
    """
    notes = " ".join(_spec().notes())
    assert "70% 的速度" in notes
    assert "13.46 秒" in notes
    assert "9.42 秒" in notes
    assert "只演到 70%" in notes


def test_matching_periods_do_not_mention_a_speed() -> None:
    """No mismatch, no speed to report."""
    notes = " ".join(_spec(period_s=9.42, trained_period_s=9.42).notes())
    assert "的速度" not in notes


def test_the_manifest_states_the_class(tmp_path: Path) -> None:
    """The publisher writes `eval.install_class`; the site should not have to re-derive it."""
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "kind": "episodic",
        "duration_s": 9.42,
        "command": {"encoding": "phase", "period_s": 13.457143, "end_phase": 0.7},
        "eval": {"install_class": "c"},
    }), encoding="utf-8")
    spec = load_spec("p", folder / "policy.onnx", folder)
    assert spec.install_class == "c"
    assert spec.period_s == 13.457143
    assert spec.duration_s == 9.42


def test_a_policy_from_the_hub_still_knows_its_trained_period(tmp_path: Path) -> None:
    """A published repo has no `params/env.yaml` — that is a local training artifact.

    But the publisher writes the render report into the manifest's `eval.render`,
    and that report carries the period the policy was TRAINED at. Without this the
    simulator would silently lose the ability to say the move gets cut off — which
    is the one thing a preview is for.
    """
    folder = tmp_path / "p"
    folder.mkdir()
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "kind": "episodic",
        "duration_s": 9.42,
        "command": {"encoding": "phase", "period_s": 13.457143, "end_phase": 0.7},
        "eval": {
            "install_class": "c",
            "render": {"period_used_s": 13.457143, "period_trained_s": 9.42},
        },
    }), encoding="utf-8")

    spec = load_spec("p", folder / "policy.onnx", folder)
    assert spec.trained_period_s == 9.42
    assert spec.motion_completes_at_phi == pytest.approx(1.0)
    assert "掐断" in " ".join(spec.notes())


def test_the_training_config_beats_the_manifests_render_report(tmp_path: Path) -> None:
    """`params/env.yaml` is the training config itself, so it wins when both are there."""
    folder = tmp_path / "p"
    (folder / "params").mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "params" / "env.yaml").write_text(ENV_YAML, encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "kind": "episodic",
        "command": {"encoding": "phase", "period_s": 13.457143},
        "eval": {"render": {"period_trained_s": 99.0}},
    }), encoding="utf-8")

    spec = load_spec("p", folder / "policy.onnx", folder)
    assert spec.trained_period_s == 9.42



def test_a_manifest_whose_command_is_a_list_does_not_take_the_library_down(tmp_path: Path) -> None:
    """A stranger's manifest can have `command` as an ARRAY.

    One repository on the Hub has it that way, and it took the whole policy
    library with it: the truthy list went past `or {}`, the `.get` after it
    raised, and every endpoint that reads the library stopped answering --
    while the service itself still looked perfectly alive.
    """
    folder = tmp_path / "p"
    folder.mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "kind": "episodic",
        "command": ["not", "an", "object"],
    }), encoding="utf-8")

    spec = load_spec("p", folder / "policy.onnx", folder)
    # No usable command block -> a constant command -> a one-shot skill, which is
    # what the website derives from the same manifest.
    assert spec.install_class == "a"
    assert spec.trained_period_s is None


def test_the_other_manifest_blocks_are_guarded_too(tmp_path: Path) -> None:
    """`kind`, `eval` and `training` can be the wrong type as well."""
    folder = tmp_path / "p"
    folder.mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "kind": ["also", "not", "a", "string"],
        "command": {"encoding": "phase", "period_s": 13.457143},
        "eval": ["nope"],
        "training": ["nope"],
    }), encoding="utf-8")

    spec = load_spec("p", folder / "policy.onnx", folder)
    assert spec.install_class == "c"          # the encoding still says phase
    assert spec.trained_period_s is None      # but there is no render report to read
