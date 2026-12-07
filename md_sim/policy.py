"""What a policy is, and where the simulator finds it.

A "policy" is one ONNX plus whatever we know about how a robot will run it. The
simulator needs four things out of that: the network, the install class (which decides
how the command channel is driven), the period (a phase policy's rate) and the
duration.

Everything is optional except the network. A folder with just `policy.onnx` in it
renders fine; it just has to be told the class and the period.

Layout under a policy root — one folder per policy::

    <root>/cmu43-walk/policy.onnx
    <root>/cmu43-walk/manifest.json          # optional, schema 2
    <root>/cmu43-walk/params/env.yaml         # optional, the training config

    <root>/walk-gait.onnx                     # a bare file also works

A folder's `manifest.json` is the best source, because the publisher writes the class
and the period into it. `params/env.yaml` is the fallback: it carries the period the
policy was TRAINED at, which is a different number from the one the manifest tells the
user to configure, and the difference is exactly what a preview must be honest about.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: The four install classes, as the publisher writes them (`eval.install_class`).
CLASSES = ("a", "b", "c", "s")

#: A class-`c` policy is driven by a phase the daemon generates; the window is fixed.
END_PHASE = 0.7

#: The servos a MicroDuck policy can be trained against.
SERVOS = ("xl330", "hd1910")

#: The servo a duck ships with, and therefore the one a manifest that says
#: nothing is read as.
DEFAULT_SERVOS = "xl330"


def normalise_servos(value: Any) -> str | None:
    """The servo a manifest names, or None when it names one we do not have.

    The same rule the policy site uses, deliberately: `HD-1910`, `hd-1910`
    and `hd1910` are one servo, and a manifest that names a servo nobody has
    is read as the one the duck ships with. If the site and the simulator
    disagreed about the spelling, the site would show a policy as HD-1910
    and the preview would refuse to render it -- which reads as a broken
    preview, not as a typo in somebody's manifest.
    """
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    if not text:
        return None
    if text in SERVOS:
        return text
    squashed = text.replace("-", "").replace("_", "").replace(" ", "")
    for servo in SERVOS:
        if squashed == servo.replace("-", ""):
            return servo
    return None


@dataclass
class PolicySpec:
    """One policy, as the simulator sees it."""

    policy_id: str
    onnx: Path
    manifest: dict[str, Any] = field(default_factory=dict)
    install_class: str = "a"
    period_s: float | None = None
    """The phase period to drive at — what the ROBOT will be configured with."""
    trained_period_s: float | None = None
    """The period the policy was trained at, when we can find it."""
    duration_s: float | None = None
    scene: str = "walk"
    """`walk`, `rollers` or `ball` — which scene the policy needs."""
    chain: bool = False
    """The daemon hands back to the standing policy when this one ends.

    The preview cannot reproduce that: the standing policy is not in the policy
    folder. The report says so rather than showing a duck that stops in a pose
    it would not be left in.
    """
    name: str | None = None
    description: str = ""
    source: str = ""
    servos: str = DEFAULT_SERVOS
    """Which servo the policy was trained against.

    The duck body is the same for both, so the MJCF does not change — but the
    plant does, and the simulator has to model the plant the policy was trained
    against or the preview shows a behaviour the robot cannot produce. It comes
    from the manifest's ``robot.servos``; a manifest that does not say is read
    as the XL330 the duck shipped with.
    """

    servo_warning: str = ""
    """What the manifest's servo field said, when it did not name a servo.

    The preview falls back to the default servo rather than refusing to
    render, but it says so: a preview of the wrong plant is worse than no
    preview, and the reader has to know which one they are looking at.
    """

    # -- derived ------------------------------------------------------------------

    @property
    def is_phase(self) -> bool:
        return self.install_class == "c"

    @property
    def motion_completes_at_phi(self) -> float | None:
        """Where in the phase the motion finishes, if we know both periods.

        The reference is sampled as `phi * motion.period / dt`, so a motion of duration
        T completes at `phi = T / trained_period`. The daemon hands back at 0.7, so a
        value below 0.7 means the move is cut short.
        """
        if self.trained_period_s is None or self.trained_period_s <= 0:
            return None
        return self.duration_s / self.trained_period_s if self.duration_s else None

    @property
    def correct_period_s(self) -> float | None:
        """The period a phase policy must be TRAINED at for the robot to play it to the end.

        The motion has to fill 70% of the phase, so the period is `T / 0.7`. This is the
        number the upstream `phase_recipe` prints and the number the install
        instructions tell the user to configure.
        """
        if not self.is_phase or not self.duration_s:
            return None
        return self.duration_s / END_PHASE

    def notes(self) -> list[str]:
        """Plain-language notes the catalogue can show beside the video."""
        out: list[str] = []
        if self.servo_warning:
            out.append(self.servo_warning)
        if self.is_phase:
            completes = self.motion_completes_at_phi
            if completes is not None and completes > END_PHASE + 1e-6:
                correct = self.correct_period_s
                advice = (
                    f"用周期 {correct:.6f}s 重新训练才能装。"
                    if correct is not None
                    else "重新训练到动作只占相位的 70% 才能装。"
                )
                out.append(
                    f"这条策略训练时的周期是 {self.trained_period_s:.3f}s，动作要到相位 "
                    f"{completes:.2f} 才播完，而真机在 0.70 就交还控制权 —— "
                    f"动作会被掐断。{advice}"
                )
            elif completes is not None:
                out.append(
                    f"动作在相位 {completes:.2f} 播完，真机在 0.70 交还控制权 —— 对得上。"
                )
            if self.period_s is not None:
                if (
                    self.trained_period_s is not None
                    and abs(self.trained_period_s - self.period_s) > 1e-6
                ):
                    out.append(
                        f"预览按周期 {self.period_s:.6f}s 播放（也就是安装时要填进 "
                        f"robotd.toml 的那个数），但策略是按 {self.trained_period_s:.6f}s 训练的。"
                    )
                    # The two periods are not just two numbers to compare: the
                    # robot advances the phase at 1/period, so a policy trained
                    # with a shorter period runs its motion at that ratio of the
                    # speed it was trained at. The preview therefore shows the
                    # action in slow motion, and it is cut short by the
                    # hand-back at the same place.
                    speed = self.trained_period_s / self.period_s
                    if abs(speed - 1.0) > 1e-6:
                        shown = END_PHASE / completes if completes else END_PHASE
                        out.append(
                            f"所以在真机上这个动作只以 {speed:.0%} 的速度走："
                            f"完整走完要 {self.period_s:.2f} 秒，"
                            f"而机器人在 {END_PHASE * self.period_s:.2f} 秒"
                            f"（相位 {END_PHASE:.2f}）就把控制权收回了 —— "
                            f"动作只演到 {shown:.0%}。"
                        )
                else:
                    out.append(
                        f"预览按周期 {self.period_s:.6f}s 播放，也就是安装时要填进 "
                        f"robotd.toml 的那个数。"
                    )
        return out


# -- discovery --------------------------------------------------------------------


def manifest_block(manifest: dict[str, Any], key: str) -> dict[str, Any]:
    """A named block of a manifest, when it is one.

    A manifest is somebody else's file. `command` can be an object, or `null`,
    or -- as one repository on the Hub has it -- a **list**. `x or {}` only
    rescues the `null` case: a list is truthy, so the `.get` that follows
    raises, and that takes the whole policy library down with it -- every
    endpoint that reads the library stops answering, while the service itself
    looks perfectly alive.

    The website already treats a non-object `command` as "this manifest has no
    command block" (`app/policy.py::_command_of`); this is the same rule, one
    library over.
    """
    value = manifest.get(key)
    return value if isinstance(value, dict) else {}


def _manifest_class(manifest: dict[str, Any]) -> str | None:
    """The install class, if the manifest states one."""
    eval_block = manifest_block(manifest, "eval")
    stated = eval_block.get("install_class")
    if isinstance(stated, str) and stated.lower() in CLASSES:
        return stated.lower()
    # Otherwise derive it the way the daemon reads it.
    encoding = manifest_block(manifest, "command").get("encoding")
    encoding = encoding.lower() if isinstance(encoding, str) else "constant"
    kind = manifest.get("kind")
    kind = kind.lower() if isinstance(kind, str) else "episodic"
    if encoding == "phase":
        return "c"
    if encoding == "posture_flag":
        return "s"
    return "a" if kind == "episodic" else "b"


def _manifest_trained_period(manifest: dict[str, Any]) -> float | None:
    """The period the policy was TRAINED at, as the publisher's render recorded it.

    The manifest's own `command.period_s` is the period the ROBOT is configured
    with — a different number. The trained period is the one that says whether the
    motion fits inside the daemon's 70% window, so it is what a preview needs.
    """
    render = manifest_block(manifest_block(manifest, "eval"), "render")
    value = render.get("period_trained_s")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    return None


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _yaml_block(text: str, key: str, indent: int = 0) -> list[str]:
    """The lines of a YAML mapping key's block, found by indentation.

    mjlab dumps its config as YAML with python-specific tags, so this is a textual
    scan rather than a parse — a real YAML round-trip would need a loader that
    understands `!!python/name:` tags. The block of `key` runs until the next line
    that is indented no further than the key itself.
    """
    lines = text.splitlines()
    out: list[str] = []
    inside = False
    for line in lines:
        if not inside:
            if line.strip() == f"{key}:" and len(line) - len(line.lstrip()) == indent:
                inside = True
            continue
        if line.strip() == "":
            out.append(line)
            continue
        if len(line) - len(line.lstrip()) <= indent:
            break
        out.append(line)
    return out


def _trained_period_from_env_yaml(path: Path) -> float | None:
    """The `commands.twist.period` the policy was trained at, from a run's env.yaml."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    commands = _yaml_block(text, "commands")
    if not commands:
        return None
    twist = _yaml_block("\n".join(commands), "twist", indent=2)
    for line in twist:
        stripped = line.strip()
        if stripped.startswith("period:"):
            try:
                return float(stripped.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def _class_from_env_yaml(path: Path) -> str | None:
    """The install class the training config implies, from the command it was trained on.

    The manifest states the class; a raw run directory does not. But the command class
    is right there in the dumped config: a `GroundPickPhaseCommand` is a phase policy,
    a `SitStandCommand` is posture-flag, and a velocity command with a real range is a
    gait. That is the same rule the daemon's own reading of the manifest comes from.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    commands = _yaml_block(text, "commands")
    if not commands:
        return None
    twist = _yaml_block("\n".join(commands), "twist", indent=2)
    class_type = ""
    lin_x: list[float] = []
    for i, line in enumerate(twist):
        stripped = line.strip()
        if stripped.startswith("class_type:"):
            class_type = stripped
        elif stripped.startswith("lin_vel_x:"):
            lin_x = _tuple_after(twist, i)
    if "PhaseCommand" in class_type:
        return "c"
    if "SitStandCommand" in class_type:
        return "s"
    if class_type:
        # A velocity command with a real range is a gait; with a range so small it is
        # effectively constant it is a one-shot skill.
        if len(lin_x) >= 2 and abs(lin_x[1] - lin_x[0]) > 0.2:
            return "b"
        return "a"
    return None


def _tuple_after(lines: list[str], index: int) -> list[float]:
    """The numbers of a YAML tuple that starts on `lines[index]`.

    mjlab dumps tuples as `key: !!python/tuple` followed by one `- value` line per
    element, so the numbers live on the following lines.
    """
    import re

    out: list[float] = []
    inline = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", lines[index].split(":", 1)[1])
    if inline:
        try:
            return [float(x) for x in inline]
        except ValueError:
            return []
    for line in lines[index + 1:]:
        stripped = line.strip()
        if not stripped.startswith("-"):
            break
        try:
            # Drop the YAML sequence marker only — `lstrip("- ")` would also eat the
            # minus sign of a negative number.
            out.append(float(stripped[1:].strip()))
        except ValueError:
            break
    return out


def _motion_duration_for_task(task_id: str) -> float | None:
    """The motion's own duration T, from the training checkout's registry.

    Upstream's `phase_recipe` knows where every motion lives and how long it is; reuse
    it rather than re-deriving the registry.
    """
    try:
        from . import upstream

        recipe_mod = upstream.phase_recipe()
        recipe = recipe_mod.recipe_for_task(task_id)
        return float(recipe.motion_duration_s) if recipe is not None else None
    except Exception:
        return None


def _onnx_metadata(path: Path) -> dict[str, str]:
    """The ONNX's metadata props, if it has any."""
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        return {p.key: p.value for p in model.metadata_props}
    except Exception:
        return {}


def _apply_manifest(spec: PolicySpec, manifest: dict[str, Any]) -> None:
    """Take everything the manifest says about a policy.

    Split out of `load_spec` because a policy the simulator has only *heard of*
    — an index entry, a manifest with no weights behind it — has to be read the
    same way as one it has on disk.
    """
    spec.install_class = _manifest_class(manifest) or "a"
    spec.name = manifest.get("name")
    spec.description = manifest.get("description") or ""
    robot_block = manifest_block(manifest, "robot")
    servos = robot_block.get("servos")
    if isinstance(servos, str) and servos.strip():
        named = normalise_servos(servos)
        if named:
            spec.servos = named
        else:
            # A servo nobody has. The preview falls back to the default plant
            # rather than refusing to render, and says which one it used.
            spec.servos = DEFAULT_SERVOS
            spec.servo_warning = (
                f"manifest 写的舵机 `{servos.strip()}` 不认识，预览按 "
                f"{DEFAULT_SERVOS} 渲染 —— 这条策略是给哪种舵机训的说清楚了。"
            )
    cmd = manifest_block(manifest, "command")
    period = cmd.get("period_s")
    if isinstance(period, (int, float)):
        spec.period_s = float(period)
    duration = manifest.get("duration_s")
    if isinstance(duration, (int, float)):
        spec.duration_s = float(duration)
    slot = manifest.get("slot")
    if slot == "roller":
        spec.scene = "rollers"
    spec.chain = bool(manifest.get("chain"))


def load_spec(
    policy_id: str,
    onnx: Path,
    folder: Path | None = None,
    task_id: str | None = None,
) -> PolicySpec:
    """Build a spec for one policy.

    `task_id` is the training task, when we know it. A published policy's manifest
    carries it; a raw run directory does not, so the caller can supply it.
    """
    spec = PolicySpec(policy_id=policy_id, onnx=onnx)
    # The ONNX carries metadata of its own, but a published policy's manifest
    # is the better source and a policy synced without its weights has no ONNX
    # to read. So this is a bonus, never a requirement.
    metadata = _onnx_metadata(onnx) if onnx.is_file() else {}

    if folder is not None:
        manifest_path = folder / "manifest.json"
        if manifest_path.is_file():
            spec.manifest = _read_manifest(manifest_path)
            _apply_manifest(spec, spec.manifest)

        env_yaml = folder / "params" / "env.yaml"
        if env_yaml.is_file():
            trained = _trained_period_from_env_yaml(env_yaml)
            if trained is not None:
                spec.trained_period_s = trained
            if not spec.manifest:
                derived = _class_from_env_yaml(env_yaml)
                if derived:
                    spec.install_class = derived

        if spec.trained_period_s is None:
            # A policy pulled from the Hub has no training config — `params/env.yaml`
            # is a local training artifact and is never published. But the publisher
            # writes the render's report into the manifest's `eval.render`, and that
            # report carries the period the policy was TRAINED at. Without it the
            # simulator cannot say whether the move will be cut off at 70%.
            trained = _manifest_trained_period(spec.manifest)
            if trained is not None:
                spec.trained_period_s = trained

    if spec.trained_period_s is not None and spec.period_s is None:
        # Nothing said otherwise: the period the robot will use is the one it was
        # trained at. A mistrained policy then previews exactly as it will behave.
        spec.period_s = spec.trained_period_s

    if spec.duration_s is None and spec.is_phase:
        # The motion's own duration, which is what the phase must be sized against.
        task_id = (
            task_id
            or manifest_block(spec.manifest, "training").get("task_id")
            or metadata.get("task_id")
        )
        if task_id:
            duration = _motion_duration_for_task(str(task_id))
            if duration:
                spec.duration_s = duration

    spec.source = str(onnx)
    return spec


def discover(root: Path) -> dict[str, PolicySpec]:
    """Every policy under a root, keyed by policy id.

    A folder counts as a policy when it holds a manifest, whether or not the
    weights are there: the published policy's own render report is in the
    manifest, and that is what answers the question the site asks. A server
    that serves published clips has no reason to keep 800 KB of ONNX per
    policy in the catalogue.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        return {}
    out: dict[str, PolicySpec] = {}
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            onnx = entry / "policy.onnx"
            manifest = entry / "manifest.json"
            if onnx.is_file() or manifest.is_file():
                out[entry.name] = load_spec(entry.name, onnx, entry)
        elif entry.suffix == ".onnx":
            out[entry.stem] = load_spec(entry.stem, entry, None)
    return out


def resolve(root: Path, policy_id: str) -> PolicySpec | None:
    """One policy by id, or None."""
    return discover(root).get(policy_id)
