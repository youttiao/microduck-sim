"""A real render, end to end.

Slow — it steps the physics and renders frames — so it is skipped unless the upstream
training checkout is there to render from.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim import upstream  # noqa: E402
from md_sim.policy import load_spec  # noqa: E402
from md_sim.render import RenderOptions, render  # noqa: E402

RL_ROOT = Path(os.environ.get("MICRODUCK_RL", upstream.DEFAULT_RL_ROOT))

pytestmark = pytest.mark.skipif(
    not (RL_ROOT / "scripts" / "infer_policy.py").is_file(),
    reason=f"the upstream training checkout is not at {RL_ROOT}",
)


def _smoke_run() -> Path | None:
    """Any completed run with an exported ONNX."""
    logs = RL_ROOT / "logs" / "rsl_rl"
    if not logs.is_dir():
        return None
    for run in sorted(logs.glob("*/*/")):
        if list(run.glob("*.onnx")):
            return run
    return None


def test_renders_a_policy_and_reports_honestly() -> None:
    run = _smoke_run()
    if run is None:
        pytest.skip("no training run with an exported ONNX")

    onnx = max(run.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    spec = load_spec(run.name, onnx, run)

    result = render(spec, RenderOptions(duration_s=1.0, fps=10, width=160, height=120))

    assert result.frames, "no frames were rendered"
    assert result.frames[0].shape == (120, 160, 3)
    meta = result.meta
    assert meta["frames"] == len(result.frames)
    assert meta["realtime_factor"] is not None
    # The duck starts on its feet; a fall is reported, not hidden.
    assert isinstance(meta["fell_over"], bool)
    assert meta["min_trunk_z"] <= 0.125
    # The observation is 61-D for every MicroDuck policy; a wrong one would raise.
    assert meta["period_used_s"] in (None,) or meta["period_used_s"] > 0
    # A published report is a snapshot and does not refresh itself when the
    # renderer is fixed, so it says which renderer made it.
    assert meta["renderer_version"]


def test_the_report_stamps_the_renderer() -> None:
    """Which renderer produced a report.

    The 2026-12-01 gravity fix is the case in point: every report published
    before it describes a duck that fell over, and nothing in the report said
    so. The site needs to be able to tell a stale snapshot from a fresh one.
    """
    from md_sim.version import RENDERER_VERSION, renderer_commit, renderer_version

    assert renderer_version() == RENDERER_VERSION
    # a checkout carries its commit; a tarball has none
    commit = renderer_commit()
    assert commit is None or (len(commit) >= 7 and "\n" not in commit)


def test_the_version_is_the_same_wherever_the_code_runs(monkeypatch) -> None:
    """The server gets a tarball and has no `.git`; the training box is a checkout.

    A stamp that carried the commit would read `2` on the server and `2@42f4768`
    on the training box — the same renderer, two strings — and a site comparing
    the whole string would call every published snapshot stale and re-render in
    a loop. So the version is plain, and the commit is a separate key.
    """
    from md_sim import version

    monkeypatch.setattr(version, "_commit", lambda: "42f4768")
    with_commit = version.renderer_version()
    # the build is still identified, just not through the version
    assert version.renderer_stamp().endswith("@42f4768")

    monkeypatch.setattr(version, "_commit", lambda: None)
    assert version.renderer_version() == with_commit
    assert version.renderer_commit() is None


def _policy_and_command(spec):
    """Build the session the way the renderer does, without stepping the physics."""
    from md_sim.render import _build_model, _build_policy

    ip = upstream.infer_policy()
    model, data, bam_ctrl = _build_model(spec)
    return _build_policy(spec, RenderOptions(), ip, model, data, bam_ctrl)


def test_the_observation_uses_the_projected_gravity() -> None:
    """The upstream constructor defaults to the RAW accelerometer; every policy in
    this family was trained on the PROJECTED gravity, and upstream's own rehearsal
    passes `use_projected_gravity=True`.

    The two agree at rest and diverge the moment the duck moves, which showed up
    as a duck that tipped over in every preview — including upstream's own
    reference sprint policy.
    """
    run = _smoke_run()
    if run is None:
        pytest.skip("no training run with an exported ONNX")

    onnx = max(run.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    spec = load_spec(run.name, onnx, run)

    policy, _command = _policy_and_command(spec)
    assert policy.use_projected_gravity is True


def test_a_gait_is_previewed_with_a_command() -> None:
    """A gait driven at zero does not walk, it stands there — and a policy that
    cannot stand still falls over, which would be a false verdict on a policy
    that walks fine. The Arena races at 0.20 - 1.20 m/s, so 0.5 is inside the
    range every gait was trained for."""
    run = _smoke_run()
    if run is None:
        pytest.skip("no training run with an exported ONNX")

    onnx = max(run.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    spec = load_spec(run.name, onnx, run)
    spec.install_class = "b"

    _policy, command = _policy_and_command(spec)
    assert command["twist"] == [0.5, 0.0, 0.0]
    assert command["twist_is_default"] is True


def test_a_posture_flag_policy_gets_the_flag() -> None:
    """The posture flag rides in the twist's vx slot, and the sitstand network is
    the only one that reads it. Loaded as the walking policy the flag never
    arrives, and the duck is always previewed standing."""
    run = _smoke_run()
    if run is None:
        pytest.skip("no training run with an exported ONNX")

    onnx = max(run.glob("*.onnx"), key=lambda p: p.stat().st_mtime)
    spec = load_spec(run.name, onnx, run)
    spec.install_class = "s"

    policy, command = _policy_and_command(spec)
    assert policy.is_sitstand is True
    assert command["posture_flag"] == 0.0
    assert policy.command[0] == 0.0


#: The policy set a duck ships with, if the workspace has it.
OFFICIAL_SET = Path(__file__).resolve().parents[2] / "data" / "hf" / "microduck-policies"


def test_a_duck_that_sits_down_has_not_fallen() -> None:
    """A sit is low and upright; a fall is a tip over.

    The old rule judged a fall by the trunk's HEIGHT, and the official sitstand
    policy settles at 0.06 m — below the standing 0.115 m — so a duck sitting
    perfectly upright was reported as having fallen over.
    """
    onnx = OFFICIAL_SET / "alpha_sitstand.onnx"
    if not onnx.is_file():
        pytest.skip(f"the official policy set is not at {OFFICIAL_SET}")

    spec = load_spec("sitstand", onnx, None)
    spec.install_class = "s"
    result = render(spec, RenderOptions(duration_s=4.0, fps=5, width=160, height=120,
                                         posture_flag=1.0))
    meta = result.meta
    assert meta["fell_over"] is False
    # it really did sit — the trunk came down, and it stayed upright
    assert meta["min_trunk_z"] < 0.09
    assert meta["min_up_z"] > 0.5
