"""Render a MicroDuck policy ONNX to frames, the way the robot would run it.

This is the simulator the policy website shows visitors. It answers one question:
*given this ONNX and the way a robot will be configured to run it, what does the duck
actually do?*

Two rules make the answer honest.

**The command channel is driven the way the daemon drives it.** A phase policy is not
run with a constant twist: the daemon generates the phase itself, writes
`[cos 2*pi*phi, sin 2*pi*phi, 0]` into the twist's first two slots, and hands the policy
back at phi = 0.7. Upstream's own rehearsal script implements that, so the renderer uses
its `update_ground_pick_phase` rather than writing a phase of its own. A preview that
played the whole phase, or played at a different rate, would show the user something the
robot will never do.

**The period is the robot's, not the manifest's.** The community decoder parses
`command.period_s` and then drops it, so the robot takes the period from its own config.
The renderer therefore drives the phase at the period the robot will be configured with —
which is what the install instructions tell the user to type — and separately reports the
period the policy was TRAINED at, because the two disagreeing is precisely the failure
that makes a class-`c` policy get cut off mid-move.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import mujoco
import numpy as np

from . import upstream
from .policy import END_PHASE, SERVOS, PolicySpec
from .version import renderer_commit, renderer_version

#: The control loop's decimation. mjlab trains at 50 Hz with a 0.002 s timestep.
DECIMATION = 4

#: Where the trunk starts, and how low it has to get before we call it a fall.
HOME_TRUNK_Z = 0.125
FALL_UP_Z = 0.5
"""The trunk has tipped past this — this is what "fell over" means.

The HEIGHT of the trunk is not the test. A duck that is supposed to sit is
low (the official sitstand policy settles at 0.06 m, below the standing
0.115 m), and a duck that reaches for the ground is lower still, and neither
has fallen over. Measured across the official policy set and our own runs:

    sprint reference   min_z 0.114   min_up_z +0.99   upright
    sitstand, sitting min_z 0.060   min_up_z +0.99   low, upright
    ground pick        min_z 0.087   min_up_z +0.84   leaning, upright
    ball kick          min_z 0.111   min_up_z +1.00   upright
    roulade            min_z 0.087   min_up_z -1.00   rolled onto its back
    cmu43 walk         min_z 0.041   min_up_z -0.06   face-planted

The up-axis separates those cleanly; the height does not.
"""

SINK_Z = 0.02
"""The trunk below this is through the floor — physics broke, not a pose."""

#: The height the preview camera looks at. It follows the duck's x and y and stays
#: at this height, so the floor is what moves in the frame.
CAMERA_LOOKAT_Z = 0.12

#: How long a run may take in wall-clock seconds before we give up on it.
WALL_CLOCK_CAP_S = 120.0

#: The command a gait is previewed with when the caller names none.
#:
#: The Arena races the MicroDuck at forward commands from 0.20 to 1.20 m/s
#: (`microduck-challenges`), so a gentle walk is inside the range every gait
#: policy was trained for. Zero is not: a gait driven at zero stands still, and
#: the policy that cannot stand still falls over — a false verdict on a policy
#: that walks fine.
DEFAULT_GAIT_TWIST = (0.5, 0.0, 0.0)

#: The BAM actuator's load-dependent voltage sag, as upstream's rehearsal uses it.
VIN_DROP_GAIN = 0.1

#: The BAM parameters for each servo.
#:
#: The duck body is the same for both, so the MJCF does not change — but the
#: PLANT does, and a preview rendered with the wrong servo shows a policy
#: behaving in a way it cannot behave on the robot it is aimed at. The XL330 is
#: the original (firmware stiffness 200, floor 6.0 V); the HD-1910 is the
#: Feetech (firmware stiffness 5, floor 7.0 V) and its parameter set is a JSON
#: file, because BAM ships the Feetech controller but no 1910 profile.
#:
#: The names live in `policy.SERVOS`, so the simulator and the policy site
#: agree on which servos exist and on how they are spelled.
SERVO_PROFILES: dict[str, dict] = {
    "xl330": {
        "kp_fw": 200.0,
        "vin": 7.4,
        "vin_min": 6.0,
        "json_path": None,
    },
    "hd1910": {
        "kp_fw": 5.0,
        "vin": 7.4,
        "vin_min": 7.0,
        "json_path": "src/mjlab_microduck/robot/hd1910/1910_m6.json",
    },
}


def _servo_profile(servos: str) -> dict:
    """The BAM parameters for one servo, or a refusal that says which ones exist."""
    profile = SERVO_PROFILES.get((servos or "").strip().lower())
    if profile is None:
        raise ValueError(
            f"servo {servos!r} is not one of {tuple(SERVOS)}. A policy previewed with "
            f"the wrong servo shows a behaviour the robot cannot produce."
        )
    return profile


@dataclass
class RenderOptions:
    """Everything about how to render, none of it about which policy."""

    duration_s: float | None = None
    """Duck time to run. `None` takes it from the policy (a phase policy runs to the
    daemon's hand-back; a one-shot runs for its `duration_s`)."""
    fps: int = 25
    width: int = 480
    height: int = 360
    settle_s: float = 0.5
    """Duck time to keep simulating after the policy stops, so the duck visibly settles."""
    camera: str = "front"
    max_wall_s: float = WALL_CLOCK_CAP_S
    posture_flag: float = 0.0
    """For a posture-flag policy: 0 = stand, 1 = sit."""
    twist: tuple[float, float, float] | None = None
    """The command a gait is driven with, as `[vx, vy, yaw]`.

    `None` takes the default for the class: a gait walks at
    `DEFAULT_GAIT_TWIST`, everything else runs at zero. A gait driven at zero
    is not a gait — it stands there, and a policy that cannot stand still
    falls over, which would be a false verdict on a policy that is fine.
    """

    record_poses: bool = False
    """Also record where every body is, at every frame that gets rendered.

    The website's 3D replay is built from this. It is deliberately recorded at
    the same instants as the pixels, out of the same rollout, so the 3D view and
    the clip are the same simulation rather than two runs that happen to agree.
    """


@dataclass
class RenderResult:
    frames: list[np.ndarray] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
    poses: list[np.ndarray] = field(default_factory=list)
    """One `(nbody, 7)` array per rendered frame — `[x, y, z, qw, qx, qy, qz]`
    for every body, in MuJoCo's world frame. Empty unless `record_poses`."""
    cameras: list[np.ndarray] = field(default_factory=list)
    """One `[lookat x, y, z, offset x, y, z, forward x, y, z]` per rendered frame —
    the point the clip's camera looked at, where the camera was relative to it,
    and which way it looked. Empty unless `record_poses`."""

    def body_poses(self) -> np.ndarray:
        """The recorded poses as one `(frames, nbody, 7)` array."""
        if not self.poses:
            return np.zeros((0, 0, 7), dtype=np.float32)
        return np.stack(self.poses).astype(np.float32)

    def camera_poses(self) -> np.ndarray:
        """The recorded cameras as one `(frames, 9)` array."""
        if not self.cameras:
            return np.zeros((0, 9), dtype=np.float32)
        return np.stack(self.cameras).astype(np.float32)


# -- cameras ------------------------------------------------------------------------

_CAMERAS = {
    # name -> (azimuth, elevation, distance)
    "front": (90.0, -10.0, 0.75),
    "side": (0.0, -8.0, 0.70),
    "three-quarter": (140.0, -14.0, 0.80),
    "close": (100.0, -6.0, 0.50),
    # A three-quarter view from well above: 45 degrees around from the front and
    # 30 degrees of elevation, so the duck's feet, its side and its top are all
    # visible at once. The shallow angles above hide the feet behind the body,
    # which is exactly what a gait's preview has to show.
    "iso": (45.0, -30.0, 0.45),
    "iso-left": (135.0, -30.0, 0.45),
}


def _make_camera(name: str) -> mujoco.MjvCamera:
    azimuth, elevation, distance = _CAMERAS.get(name, _CAMERAS["front"])
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [0.0, 0.0, HOME_TRUNK_Z]
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


# -- the scene ---------------------------------------------------------------------

_SCENES = {
    "walk": "src/mjlab_microduck/robot/microduck/scene.xml",
    "rollers": "src/mjlab_microduck/robot/microduck/scene_rollers.xml",
    "ball": "src/mjlab_microduck/robot/microduck/scene_ball.xml",
}


def _build_model(spec: PolicySpec) -> tuple[Any, Any, Any]:
    """The MuJoCo model with the BAM actuator the policies were trained against.

    Which actuator depends on WHICH SERVO the policy was trained against (see
    ``SERVO_PROFILES``): the HD-1910's parameter set is a JSON file, because BAM ships
    the Feetech controller but no 1910 profile, and its firmware gain (5) and
    voltage floor (7.0 V) are nothing like the XL330's (200 / 6.0 V).
    """
    ip = upstream.infer_policy()
    xml = upstream.resolve_scene(_SCENES.get(spec.scene, _SCENES["walk"]))
    profile = _servo_profile(spec.servos)
    if profile["json_path"]:
        json_path = upstream.resolve_scene(profile["json_path"])
        bam_model = ip.load_bam_model_from_json(
            json_path, profile["kp_fw"], profile["vin"], 0.0
        )
    else:
        bam_model = ip.load_bam_model(profile["kp_fw"], profile["vin"], 0.0)
    # The voltage sag gain: upstream's rehearsal default, and the middle of the
    # range the policies were trained over (0.0 - 0.2, per `BAM_VIN_DROP_GAIN_RANGE`).
    # With no sag at all the actuator is stronger than the policy ever saw.
    model, data, bam_ctrl, _names = ip.load_mujoco_with_bam(
        str(xml), bam_model, 0.005, VIN_DROP_GAIN, profile["vin_min"]
    )
    return model, data, bam_ctrl


def _seed_goal_history(bam_ctrl, data) -> None:
    """Give the Feetech controller its goal history, at the current pose.

    BAM's ``STS3215Actuator`` — the controller behind the Feetech HD-1910 —
    keeps the firmware's *slewed* goal in ``q_target_smooth``: each step the
    internal target may move by at most ``max_velocity * dt`` toward the
    commanded position. BAM creates that field only in ``load_log()``, the
    path taken when reading an identification log, and this simulator never
    takes it — so the first update raises ``AttributeError: 'STS3215Actuator'
    object has no attribute 'q_target_smooth'``. That is the crash
    microduck-sim issue #1 reports.

    So the field has to be CREATED here, and then seeded from the CURRENT
    joint positions: seeding starts the limiter where the robot actually is,
    instead of ramping toward it across the first steps. It has to happen on
    every reset: the preview places the duck at home before every run, and a
    partially-seeded history would carry the old goal into the new pose.

    The XL330 has no such field, so nothing happens for it.
    """
    if bam_ctrl is None:
        return
    # The controller holds the BAM *model*, and the model holds the actuator
    # that has the goal field. (`bam_ctrl.actuator` is the joint-name list,
    # not the actuator object.)
    model = getattr(bam_ctrl, "model", None)
    if model is None:
        return
    actuator = getattr(model, "actuator", None)
    if actuator is None:
        return
    qpos_indexes = getattr(bam_ctrl, "qpos_indexes", None)
    if qpos_indexes is None:
        return
    # The XL330 (and any actuator without the limiter) has no goal history:
    # the limiter lives on the actuator's parameter model, as `max_velocity`.
    params = getattr(actuator, "model", None)
    if params is None or not hasattr(params, "max_velocity"):
        return
    q = np.array(data.qpos[qpos_indexes], dtype=np.float64)
    if not hasattr(actuator, "q_target_smooth"):
        actuator.q_target_smooth = np.zeros_like(q)
    actuator.q_target_smooth = q.copy()


def _place_home(model, data, policy, bam_ctrl=None) -> None:
    """Put the duck on its feet, upright, at the home pose.

    A placement, not a keyframe — the keyframes are poses and this is where the duck
    starts.

    The last three lines are upstream's own setup, copied because they matter: the
    BAM controller keeps a voltage-drop state and a target from the last step, and
    the policy's actions are offsets from the target. Without the reset the very
    first action is computed against the wrong reference, and the duck lurches.
    """
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    adr = model.jnt_qposadr[fj]
    data.qpos[adr + 0] = 0.0
    data.qpos[adr + 1] = 0.0
    data.qpos[adr + 2] = HOME_TRUNK_Z
    data.qpos[adr + 3:adr + 7] = [1, 0, 0, 0]
    for i, q in enumerate(policy.joint_qpos_indices):
        data.qpos[q] = policy.default_pose[i]
    if bam_ctrl is not None:
        bam_ctrl.reset(data.qpos)   # clears voltage-drop state, q_target = current qpos
        # The Feetech controller's slewed goal has to exist before the first
        # update, and it has to start from the pose the duck is in (see
        # `_seed_goal_history`).
        _seed_goal_history(bam_ctrl, data)
    policy.set_position_targets(policy.default_pose)
    mujoco.mj_forward(model, data)


def _trunk_up_z(data, trunk_body_id: int) -> float:
    """How much of the trunk's up axis still points at the sky. 1.0 = upright."""
    xmat = data.xmat[trunk_body_id]
    return float(xmat[8])


def _body_poses(data) -> np.ndarray:
    """Every body's world pose, as `[x, y, z, qw, qx, qy, qz]` rows.

    MuJoCo's own forward kinematics, not a re-derivation: whatever the renderer
    just drew is what gets recorded. Note that `mj_step` leaves `xpos`/`xquat`
    describing the state it stepped *from* — the same one-frame lag the pixels
    have — and recording here rather than after a `mj_forward` keeps the 3D view
    frame-identical to the clip instead of one control step ahead of it.
    """
    return np.concatenate([data.xpos, data.xquat], axis=1).astype(np.float32)


def _camera_pose(renderer, cam) -> np.ndarray:
    """Where the camera was, as `[lookat point, offset from it, look direction]`.

    The lookat is the duck's *current* joint position, not the recorded body
    position: `mj_step` leaves `xpos` one control step behind `qpos` (see
    `_body_poses`), and the frame is drawn from that lagged geometry with the
    camera already pointing at the newer position. A 3D view that wants the clip's
    camera has to follow the same point, or a walking duck sits a centimetre off
    centre.

    The offset is `lookat - forward * distance`, from MuJoCo's own `forward` and
    `distance`. It is NOT `scene.camera[0].pos - lookat`: that field sits 3.4 cm
    to the -x side of where the frame is actually drawn from, which
    `tools/probe_camera_projection.py` checks by projecting the orange parts with
    both and comparing against the rendered pixels.
    """
    gl = renderer.scene.camera[0]
    forward = np.asarray(gl.forward, dtype=np.float64)
    offset = -forward * float(cam.distance)
    lookat = np.asarray(cam.lookat, dtype=np.float64)
    return np.concatenate([lookat, offset, forward]).astype(np.float32)


def _camera_fovy(renderer, cam) -> float:
    """The vertical field of view the frame was drawn with, from the frustum."""
    gl = renderer.scene.camera[0]
    height = float(gl.frustum_top) - float(gl.frustum_bottom)
    return float(2.0 * np.degrees(np.arctan(height / 2.0 / float(gl.frustum_near))))


# -- rendering ---------------------------------------------------------------------

def _class_duration(spec: PolicySpec, options: RenderOptions) -> float:
    """How much duck time to run."""
    if options.duration_s is not None:
        return float(options.duration_s)
    if spec.is_phase:
        # The daemon hands back at phi = 0.7, so the phase occupies 0.7 of the period.
        # A policy whose manifest says otherwise is still run for what the ROBOT will do.
        if spec.period_s:
            return END_PHASE * spec.period_s
        return 4.0 * END_PHASE
    if spec.duration_s:
        return float(spec.duration_s)
    return 3.0


def _build_policy(
    spec: PolicySpec,
    options: RenderOptions,
    ip: Any,
    model: Any,
    data: Any,
    bam_ctrl: Any,
) -> tuple[Any, dict[str, Any]]:
    """The inference session, wired the way the install class demands.

    Returns the policy and the command it was driven with. Both render paths
    (the clip and the live stream) go through here, because a command that is
    right in one and wrong in the other is exactly the kind of drift that makes
    a preview lie.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "data": data,
        "action_scale": 1.0,
        "bam_ctrl": bam_ctrl,
        "new_cmd_obs": True,
        # The upstream constructor defaults this to False — the RAW accelerometer.
        # Every policy in this family was trained on the PROJECTED gravity, and
        # upstream's own rehearsal passes True. The two agree at rest and diverge
        # the moment the duck moves, which is exactly the kind of mismatch that
        # shows up as a duck that wobbles and then falls over.
        "use_projected_gravity": True,
    }
    if spec.is_phase:
        # The same network serves as the "walking" policy (the class requires one) and
        # as the ground-pick policy the daemon drives with the phase.
        kwargs["walking_onnx_path"] = str(spec.onnx)
        kwargs["ground_pick_onnx_path"] = str(spec.onnx)
        kwargs["ground_pick_period"] = spec.period_s or 4.0
    elif spec.install_class == "s":
        # A posture-flag policy is the sitstand network: the SAME policy sits, holds
        # the sit, and stands back up, and the posture flag rides in the twist's vx
        # slot. Loaded as the walking policy it would get a different command
        # entirely — and the flag would never arrive.
        kwargs["sitstand_onnx_path"] = str(spec.onnx)
    else:
        kwargs["walking_onnx_path"] = str(spec.onnx)

    policy = ip.PolicyInference(**kwargs)
    _place_home(model, data, policy, bam_ctrl)

    command: dict[str, Any] = {"twist": [0.0, 0.0, 0.0], "posture_flag": None,
                               "twist_is_default": False}

    if spec.is_phase:
        policy.trigger_ground_pick()
        # The session swap does not refresh the input/output names.
        policy.input_name = policy.ort_session.get_inputs()[0].name
        policy.output_name = policy.ort_session.get_outputs()[0].name
    elif spec.install_class == "s":
        flag = 1.0 if options.posture_flag >= 0.5 else 0.0
        if flag >= 0.5:
            # Upstream's own switch: it flips the flag AND keeps the sitstand
            # session active, which is what lets the duck stand back up.
            policy.toggle_sit()
        else:
            policy._update_command()
        command["posture_flag"] = flag
    else:
        twist = options.twist
        if twist is None:
            twist = DEFAULT_GAIT_TWIST if spec.install_class == "b" else (0.0, 0.0, 0.0)
            command["twist_is_default"] = spec.install_class == "b"
        policy.set_vel_cmd(*twist)
        command["twist"] = [round(float(v), 4) for v in twist]

    return policy, command


def render(spec: PolicySpec, options: RenderOptions | None = None) -> RenderResult:
    """Render one policy to frames and a meta block."""
    options = options or RenderOptions()
    ip = upstream.infer_policy()

    model, data, bam_ctrl = _build_model(spec)

    # Wire the sessions the way the class demands.
    policy, command = _build_policy(spec, options, ip, model, data, bam_ctrl)

    obs = policy.get_observations()
    if obs.shape[0] != 61:
        raise RuntimeError(f"observation is {obs.shape[0]}D; every MicroDuck policy takes 61")

    # MuJoCo's Renderer takes (height, width), not (width, height).
    renderer = mujoco.Renderer(model, options.height, options.width)
    cam = _make_camera(options.camera)

    dt = DECIMATION * model.opt.timestep  # 0.02 s = 50 Hz
    duration = _class_duration(spec, options)
    run_steps = max(1, int(round(duration / dt)))
    if spec.is_phase:
        # The hand-back is the point of a phase policy, and it lands exactly on
        # `0.7 * period` — which the period's own rounding can put a hair UNDER 0.7,
        # so the cutoff would never fire and the run would end without handing back.
        # A couple of extra steps make sure it does.
        run_steps += 2
    settle_steps = max(0, int(round(options.settle_s / dt)))
    render_every = max(1, round(1.0 / (options.fps * dt)))

    frames: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    cameras: list[np.ndarray] = []
    min_z = HOME_TRUNK_Z
    min_up_z = 1.0
    fell_over = False
    fell_at_step: int | None = None
    handed_back = False
    handed_back_at_phi: float | None = None
    last_phi = 0.0

    wall_start = time.perf_counter()

    def _physics() -> None:
        nonlocal min_z, fell_over, fell_at_step
        for _ in range(DECIMATION):
            if bam_ctrl is not None:
                bam_ctrl.update()
            mujoco.mj_step(model, data)

    def _sample() -> None:
        nonlocal min_z, min_up_z, fell_over, fell_at_step
        adr = model.jnt_qposadr[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        ]
        z = float(data.qpos[adr + 2])
        up_z = _trunk_up_z(data, policy.trunk_base_id)
        min_z = min(min_z, z)
        min_up_z = min(min_up_z, up_z)
        # Tipped over, or through the floor. The HEIGHT is not the test — see
        # FALL_UP_Z: a duck that sits or reaches is low and perfectly upright.
        if not fell_over and (up_z < FALL_UP_Z or z < SINK_Z):
            fell_over = True
            fell_at_step = len(frames)

    step = 0
    truncated = False
    for step in range(run_steps):
        if spec.is_phase:
            was_running = policy.ground_pick_mode
            policy.update_ground_pick_phase(dt)
            if was_running and not policy.ground_pick_mode:
                handed_back = True
                handed_back_at_phi = last_phi
                # The daemon hands back to the gait here. Hold the last target rather
                # than letting the same network run on a zero twist.
                break
            last_phi = policy.ground_pick_phase
        action = policy.infer()
        policy.apply_action(action)
        _physics()
        if step % render_every == 0:
            adr = model.jnt_qposadr[
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
            ]
            cam.lookat[0] = float(data.qpos[adr + 0])
            cam.lookat[1] = float(data.qpos[adr + 1])
            cam.lookat[2] = CAMERA_LOOKAT_Z
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
            if options.record_poses:
                poses.append(_body_poses(data))
                cameras.append(_camera_pose(renderer, cam))
            _sample()
        if time.perf_counter() - wall_start > options.max_wall_s:
            truncated = True
            break

    # Let the duck settle with the motors holding their last target.
    for _ in range(settle_steps):
        _physics()
        if len(frames) and len(frames) % max(1, render_every) == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
            if options.record_poses:
                poses.append(_body_poses(data))
                cameras.append(_camera_pose(renderer, cam))
        if time.perf_counter() - wall_start > options.max_wall_s:
            truncated = True
            break

    wall = time.perf_counter() - wall_start
    # Only read back when it will be used: an ordinary render must not do extra
    # work, or fail, on a path that never asked for a camera record.
    camera_fovy = _camera_fovy(renderer, cam) if options.record_poses else None
    renderer.close()

    duck_time = (step + 1) * dt
    adr = model.jnt_qposadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
    ]
    final_z = float(data.qpos[adr + 2])

    notes = list(spec.notes())
    if spec.install_class == "b":
        vx = float(command["twist"][0])
        if command.get("twist_is_default"):
            notes.append(
                f"这个步态按默认的 {vx:.2f} m/s 前进指令预览 —— 步态策略需要一个指令，"
                f"零速的话它只是站着。要换速度用 --twist。"
            )
        else:
            notes.append(f"这个步态按 {vx:.2f} m/s 的前进指令预览。")
    if spec.install_class == "s" and command.get("posture_flag"):
        notes.append("预览的是坐下（姿态标志 = 1）。")
    if truncated:
        notes.append(
            f"这台机器太慢，预览在 {options.max_wall_s:.0f} 秒的时间上限处被截断了"
            f"（只跑了 {duck_time:.1f} 秒的鸭子时间，完整的是 {duration:.1f} 秒）—— "
            f"这是机器慢，不是渲染出错。"
        )
    if spec.chain:
        notes.append(
            "这条策略带 chain：真机做完之后会切回站立的策略，预览里没有那一段。"
        )
    if fell_over:
        notes.append(
            "这只鸭子摔倒了 —— 预览如实反映了训练结果，不是渲染出错。"
        )
    if handed_back:
        notes.append(
            f"动作在相位 {handed_back_at_phi:.3f} 结束，机器人在 0.700 交还控制权。"
            if handed_back_at_phi is not None
            else "动作在真机的交还点结束。"
        )

    meta: dict[str, Any] = {
        "policy_id": spec.policy_id,
        "install_class": spec.install_class,
        "duration_s": round(duration, 3),
        "duck_time_s": round(duck_time, 3),
        "frames": len(frames),
        "fps": options.fps,
        "width": options.width,
        "height": options.height,
        "wall_s": round(wall, 3),
        "realtime_factor": round(duck_time / wall, 2) if wall > 0 else None,
        "fell_over": fell_over,
        "fell_at_frame": fell_at_step,
        "min_trunk_z": round(min_z, 4),
        "min_up_z": round(min_up_z, 4),
        "final_trunk_z": round(final_z, 4),
        "handed_back": handed_back,
        "handed_back_at_phi": round(handed_back_at_phi, 4) if handed_back_at_phi is not None else None,
        "period_used_s": spec.period_s,
        "period_trained_s": spec.trained_period_s,
        "motion_completes_at_phi": (
            round(spec.motion_completes_at_phi, 4)
            if spec.motion_completes_at_phi is not None
            else None
        ),
        "end_phase": END_PHASE,
        "scene": spec.scene,
        "servos": spec.servos,
        "command": command,
        "truncated": truncated,
        # Which renderer made this report. A published report is a snapshot and
        # does not refresh itself when the renderer is fixed. The version is the
        # comparable half and reads the same wherever the code runs; the commit
        # is a fingerprint of the exact build, never a version.
        "renderer_version": renderer_version(),
        "renderer_commit": renderer_commit(),
        "notes": notes,
    }
    if options.record_poses:
        # Only when asked, so an existing caller's report -- and the manifest a
        # publisher writes from it -- is byte-for-byte what it was.
        meta["poses"] = len(poses)
        meta["pose_hz"] = options.fps
        meta["pose_bodies"] = int(poses[0].shape[0]) if poses else 0
        # The camera the frames were drawn with, so a 3D view can start from the
        # clip's own viewpoint instead of a re-derived copy of it.
        meta["camera_fovy"] = round(camera_fovy, 4)
        meta["camera_distance"] = round(float(cam.distance), 6)
        meta["camera_lookat_z"] = CAMERA_LOOKAT_Z
    return RenderResult(frames=frames, meta=meta, poses=poses, cameras=cameras)


def render_stream(
    spec: PolicySpec,
    options: RenderOptions | None = None,
    realtime: bool = True,
) -> Iterator[np.ndarray]:
    """Yield frames as they are produced, for a live stream.

    `realtime` paces the loop to wall-clock time so a viewer sees the duck move at
    the speed it moves, rather than as fast as the machine can render.
    """
    options = options or RenderOptions()
    ip = upstream.infer_policy()
    model, data, bam_ctrl = _build_model(spec)

    policy, _command = _build_policy(spec, options, ip, model, data, bam_ctrl)

    # MuJoCo's Renderer takes (height, width), not (width, height).
    renderer = mujoco.Renderer(model, options.height, options.width)
    cam = _make_camera(options.camera)
    dt = DECIMATION * model.opt.timestep
    duration = _class_duration(spec, options)
    run_steps = max(1, int(round(duration / dt)))
    render_every = max(1, round(1.0 / (options.fps * dt)))

    start = time.perf_counter()
    for step in range(run_steps):
        if spec.is_phase:
            was_running = policy.ground_pick_mode
            policy.update_ground_pick_phase(dt)
            if was_running and not policy.ground_pick_mode:
                break
        action = policy.infer()
        policy.apply_action(action)
        for _ in range(DECIMATION):
            if bam_ctrl is not None:
                bam_ctrl.update()
            mujoco.mj_step(model, data)
        if step % render_every == 0:
            renderer.update_scene(data, camera=cam)
            frame = renderer.render().copy()
            if realtime:
                target = start + (step + 1) * dt
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            yield frame
    renderer.close()
