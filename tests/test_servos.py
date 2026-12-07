"""The servo a policy was trained against is part of the preview.

The duck body is the same for the XL330 and the Feetech HD-1910, so the MJCF
does not change — but the PLANT does (firmware stiffness, voltage floor, the
whole BAM motor parameter set), and a preview rendered with the wrong servo
shows a behaviour the robot cannot produce. This is the CPU half of
microduck-sim issue #1.

Two things are checked here:

* the HD-1910 branch builds the Feetech controller from its JSON parameter set
  (the XL330 has no such profile in BAM, so loading it by name would silently
  give an XL330);
* the Feetech controller's slewed-goal field exists after seeding, so the
  first ``update()`` does not raise ``AttributeError`` — the crash the issue
  reports — and it is re-seeded on every reset.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim import upstream  # noqa: E402
from md_sim.policy import PolicySpec, normalise_servos  # noqa: E402
from md_sim.policy import _apply_manifest  # noqa: E402
from md_sim.render import (  # noqa: E402
    SERVO_PROFILES,
    SERVOS,
    _build_model,
    _seed_goal_history,
    _servo_profile,
)

RL_ROOT = Path(os.environ.get("MICRODUCK_RL", upstream.DEFAULT_RL_ROOT))

pytestmark = pytest.mark.skipif(
    not (RL_ROOT / "scripts" / "infer_policy.py").is_file(),
    reason=f"the upstream training checkout is not at {RL_ROOT}",
)


def _spec(servos: str) -> PolicySpec:
    return PolicySpec(policy_id=f"t-{servos}", onnx=Path("nope.onnx"), servos=servos)


def _actuator(bam_ctrl):
    """The actuator object — NOT ``bam_ctrl.actuator``, which is the joint names."""
    return getattr(getattr(bam_ctrl, "model", None), "actuator", None)


def test_an_unknown_servo_is_refused() -> None:
    with pytest.raises(ValueError):
        _servo_profile("xl-330")


def test_the_spellings_are_the_site_spellings() -> None:
    """The site and the simulator have to agree on what a servo is called.

    If they disagree, the site shows a policy as HD-1910 and the preview
    refuses to render it — which reads as a broken preview, not as a typo in
    somebody's manifest.
    """
    assert normalise_servos("xl330") == "xl330"
    assert normalise_servos("HD1910") == "hd1910"
    assert normalise_servos("HD-1910") == "hd1910"
    assert normalise_servos("hd-1910") == "hd1910"
    assert normalise_servos("XL-330") == "xl330"
    assert normalise_servos("xl-1910") is None
    assert normalise_servos("") is None
    assert normalise_servos(None) is None
    # Every servo the site knows has a plant here.
    assert set(SERVO_PROFILES) == set(SERVOS)


def _spec_from_manifest(manifest: dict) -> PolicySpec:
    spec = PolicySpec(policy_id="t", onnx=Path("nope.onnx"))
    _apply_manifest(spec, manifest)
    return spec


def test_the_manifest_is_read_the_same_way_the_site_reads_it() -> None:
    spec = _spec_from_manifest({"robot": {"servos": "HD-1910"}})
    assert spec.servos == "hd1910"
    assert spec.servo_warning == ""

    # A manifest that says nothing is the servo the duck ships with.
    assert _spec_from_manifest({}).servos == "xl330"

    # A servo nobody has: the preview falls back, and says so.
    spec = _spec_from_manifest({"robot": {"servos": "xl-1910"}})
    assert spec.servos == "xl330"
    assert "xl-1910" in spec.servo_warning
    assert any("xl-1910" in note for note in spec.notes())


def test_the_hd1910_profile_points_at_a_real_parameter_file() -> None:
    json_path = upstream.resolve_scene(SERVO_PROFILES["hd1910"]["json_path"])
    assert json_path.is_file(), f"{json_path} is missing"
    # The two servos must not be the same plant.
    assert SERVO_PROFILES["hd1910"]["kp_fw"] != SERVO_PROFILES["xl330"]["kp_fw"]
    assert SERVO_PROFILES["hd1910"]["vin_min"] != SERVO_PROFILES["xl330"]["vin_min"]


def test_the_hd1910_branch_builds_the_feetech_controller() -> None:
    model, data, bam_ctrl = _build_model(_spec("hd1910"))
    actuator = _actuator(bam_ctrl)
    assert type(actuator).__name__ == "STS3215Actuator"
    # The JSON's numbers, not the XL330's.
    assert actuator.model.kt.value == pytest.approx(0.6237611235393989)
    assert actuator.model.R.value == pytest.approx(4.910191564179625)
    assert actuator.kp == 5.0
    assert bam_ctrl.vin_min == 7.0


def test_the_goal_history_is_created_seeded_and_re_seeded() -> None:
    """The field BAM only creates when it reads an identification log.

    Without it the first update raises ``AttributeError`` — the crash the
    issue reports.
    """
    model, data, bam_ctrl = _build_model(_spec("hd1910"))
    actuator = _actuator(bam_ctrl)

    assert not hasattr(actuator, "q_target_smooth"), "BAM would not have created it"

    _seed_goal_history(bam_ctrl, data)
    goal = getattr(actuator, "q_target_smooth", None)
    assert goal is not None
    assert goal.shape == (len(bam_ctrl.qpos_indexes),)
    # Seeded from the pose, not from zero.
    assert np.allclose(goal, data.qpos[bam_ctrl.qpos_indexes])

    # The call that used to raise.
    bam_ctrl.update()

    # A reset has to re-seed: the duck is placed at home before every run.
    data.qpos[bam_ctrl.qpos_indexes] += 0.05
    bam_ctrl.reset(data.qpos)
    _seed_goal_history(bam_ctrl, data)
    assert np.allclose(actuator.q_target_smooth, data.qpos[bam_ctrl.qpos_indexes])
    bam_ctrl.update()


def test_the_xl330_is_untouched() -> None:
    """The XL330 has no goal limiter, so seeding must be a no-op for it."""
    model, data, bam_ctrl = _build_model(_spec("xl330"))
    actuator = _actuator(bam_ctrl)
    assert type(actuator).__name__ == "XL330Actuator"
    assert not hasattr(actuator, "q_target_smooth")
    _seed_goal_history(bam_ctrl, data)
    assert not hasattr(actuator, "q_target_smooth")
    bam_ctrl.update()
