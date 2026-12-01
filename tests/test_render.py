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
