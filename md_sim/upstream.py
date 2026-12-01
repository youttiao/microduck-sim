"""Locating the upstream training checkout and loading its modules.

The simulator deliberately does NOT reimplement the 61-D observation layout or the
phase rules. Both live upstream and both are load-bearing:

* `scripts/infer_policy.py` — the deployment rehearsal. Its `PolicyInference` class
  builds the observation the policy actually sees, drives the 50 Hz loop and the
  BAM actuator. Getting the observation layout wrong is the kind of bug that still
  produces plausible-looking frames.
* `scripts/phase_recipe.py` — the phase arithmetic (`T / 0.7`, the 0.7 window,
  the `settle_from` correction).

Both are scripts rather than package modules, so they are loaded with importlib.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

#: The upstream checkout. Override with ``MICRODUCK_RL``.
DEFAULT_RL_ROOT = Path(__file__).resolve().parents[2] / "microduck_rl"


def rl_root() -> Path:
    """Where the upstream training checkout lives."""
    env = os.environ.get("MICRODUCK_RL")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_RL_ROOT


def _load(name: str, path: Path) -> ModuleType:
    """Load a script as a module, once, and register it so imports inside it work."""
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Set MICRODUCK_RL to the microduck_rl checkout "
            f"(looked in {rl_root()})."
        )
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def infer_policy() -> ModuleType:
    """Upstream's deployment rehearsal script."""
    return _load("md_sim_infer_policy", rl_root() / "scripts" / "infer_policy.py")


def phase_recipe() -> ModuleType:
    """Upstream's phase arithmetic script."""
    return _load("md_sim_phase_recipe", rl_root() / "scripts" / "phase_recipe.py")


def resolve_scene(relative: str) -> Path:
    """Resolve a scene path the way upstream means it.

    `infer_policy.py` names its scenes relative to the training checkout
    ("src/mjlab_microduck/robot/microduck/scene.xml"), so they only resolve when the
    process's working directory is that checkout. Resolve them against `rl_root()`
    instead, so the simulator works from any directory.
    """
    p = Path(relative)
    return p if p.is_absolute() else (rl_root() / p)


def scene_xml() -> Path:
    """The scene the walking policies are trained against."""
    return resolve_scene("src/mjlab_microduck/robot/microduck/scene.xml")


def roller_scene_xml() -> Path:
    return resolve_scene("src/mjlab_microduck/robot/microduck/scene_rollers.xml")


def ball_scene_xml() -> Path:
    return resolve_scene("src/mjlab_microduck/robot/microduck/scene_ball.xml")
