"""The command line: render a policy ONNX to a preview clip.

The flag vocabulary matches the publisher's (`uv run publish --encoding ...
--period-s ... --end-phase ... --install-class ...`), so the two never have to be
translated by hand. The publisher computes the install class and the phase period
itself; passing the same numbers here is what keeps the clip and the manifest talking
about the same motion.

    # a run directory: the class and the period are read out of the training config
    render-policy --run-dir logs/rsl_rl/<exp>/<run> --out clip.mp4

    # a single ONNX, with the publisher's own numbers
    render-policy policy.onnx --encoding phase --period-s 13.457143 --end-phase 0.7 \
        --install-class c --duration-s 9.42 --out clip.mp4

    # what the publisher needs to know about a render
    render-policy policy.onnx --out clip.mp4 --print-json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .policy import PolicySpec, load_spec
from .render import SERVOS, RenderOptions, render
from .video import write_mp4

#: The publisher's encodings, and the install class each one implies.
_ENCODING_TO_CLASS = {
    "constant": "a",
    "phase": "c",
    "posture_flag": "s",
}


def _apply_overrides(spec: PolicySpec, args: argparse.Namespace) -> PolicySpec:
    """The caller's numbers win over what the policy's own files say.

    Applied on BOTH paths. It used to be applied only to `--onnx`, which meant a
    `--run-dir` render always previewed at the period the policy was TRAINED at —
    and so showed a mistrained move as if it completed, instead of showing it
    truncated at 70% the way the robot will.
    """
    if args.install_class:
        spec.install_class = args.install_class.lower()
    elif args.encoding:
        spec.install_class = _ENCODING_TO_CLASS.get(args.encoding, spec.install_class)
    if args.period_s is not None:
        spec.period_s = args.period_s
    if args.duration_s is not None:
        spec.duration_s = args.duration_s
    if args.scene:
        spec.scene = args.scene
    if args.servos:
        spec.servos = args.servos
    return spec


def _spec_from_run_dir(run_dir: Path, args: argparse.Namespace) -> PolicySpec:
    onnx_candidates = sorted(run_dir.glob("*.onnx"))
    if not onnx_candidates:
        raise SystemExit(f"no .onnx in {run_dir}")
    # The newest export is the one the run finished with.
    onnx = max(onnx_candidates, key=lambda p: p.stat().st_mtime)
    spec = load_spec(run_dir.name, onnx, run_dir, task_id=args.task_id)
    return _apply_overrides(spec, args)


def _spec_from_onnx(path: Path, args: argparse.Namespace) -> PolicySpec:
    # A published policy is a FOLDER: policy.onnx + manifest.json + (when it came
    # from a run) params/env.yaml. The manifest carries the class and the period
    # the ROBOT will be configured with; env.yaml carries the period the policy was
    # TRAINED at. Reading the folder is what gets all three numbers into one run.
    folder = path.parent if (path.parent / "manifest.json").is_file() else None
    # The canonical repo layout names the network policy.onnx, so the folder is the
    # better name for the policy than the file's stem.
    policy_id = folder.name if folder is not None and path.stem == "policy" else path.stem
    spec = load_spec(policy_id, path, folder, task_id=args.task_id)
    return _apply_overrides(spec, args)


def _parse_twist(text: str | None) -> tuple[float, float, float] | None:
    """`VX,VY,YAW` as a triple of floats."""
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise SystemExit(f"--twist wants three numbers, VX,VY,YAW — got {text!r}")
    try:
        return tuple(float(p) for p in parts)  # type: ignore[return-value]
    except ValueError:
        raise SystemExit(f"--twist wants three numbers, VX,VY,YAW — got {text!r}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render a MicroDuck policy ONNX to a preview clip.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("onnx_positional", nargs="?", type=Path, default=None,
                        help="a policy ONNX (same as --onnx)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run-dir", type=Path, help="a training run directory")
    source.add_argument("--onnx", type=Path, help="a single policy ONNX")
    parser.add_argument("--out", type=Path, required=True, help="where to write the mp4")
    parser.add_argument("--meta-out", type=Path, default=None,
                        help="where to write the report (default: beside the mp4)")
    parser.add_argument("--task-id", type=str, default=None,
                        help="the training task, when it is not in the manifest")
    parser.add_argument("--encoding", choices=["constant", "phase", "posture_flag"], default=None,
                        help="the command encoding, as the publisher names it")
    parser.add_argument("--install-class", choices=["a", "b", "c", "s"], default=None,
                        help="the install class, as the publisher names it")
    parser.add_argument("--period-s", type=float, default=None,
                        help="the phase period to drive at — what the robot will be configured with")
    parser.add_argument("--end-phase", type=float, default=None,
                        help="where in the cycle the move hands back (the daemon uses 0.7)")
    parser.add_argument("--duration-s", type=float, default=None, help="how many seconds of duck time to run")
    parser.add_argument("--scene", choices=["walk", "rollers", "ball"], default=None)
    parser.add_argument("--servos", choices=sorted(SERVOS), default=None,
                        help="which servo the policy was trained against (default: the "
                             "manifest's robot.servos, or xl330). The plant differs, so a "
                             "preview rendered with the wrong servo shows a behaviour the "
                             "robot cannot produce.")
    parser.add_argument("--twist", type=str, default=None,
                        help="the command a gait is driven with, as VX,VY,YAW (default 0.5,0,0 for a gait)")
    parser.add_argument("--posture-flag", type=float, default=0.0,
                        help="for a posture-flag policy: 0 = stand, 1 = sit")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--camera", default="front", help="front | side | three-quarter | close")
    parser.add_argument("--settle-s", type=float, default=0.5)
    parser.add_argument("--print-json", action="store_true",
                        help="print the report as JSON on stdout, for a caller to read")
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    onnx = args.onnx or args.onnx_positional
    if not args.run_dir and not onnx:
        parser.error("give a policy: --run-dir, --onnx, or a positional path")

    if args.run_dir:
        spec = _spec_from_run_dir(args.run_dir, args)
    else:
        spec = _spec_from_onnx(onnx, args)

    extra_notes: list[str] = []
    if args.end_phase is not None and abs(args.end_phase - 0.7) > 1e-9:
        # The daemon has no config key for the hand-back point: it is 0.7, always.
        # Say so rather than quietly rendering a longer move than the robot will play.
        extra_notes.append(
            f"注意：真机没有交还点的配置键，它永远是相位 0.700 —— "
            f"这里给的 {args.end_phase:.3f} 只影响本预览的时长。"
        )

    options = RenderOptions(
        duration_s=args.duration_s,
        fps=args.fps,
        width=args.width,
        height=args.height,
        camera=args.camera,
        settle_s=args.settle_s,
        twist=_parse_twist(args.twist),
        posture_flag=args.posture_flag,
    )

    if not args.quiet:
        print(f"[render] {spec.policy_id}  class={spec.install_class}  "
              f"period={spec.period_s}  trained={spec.trained_period_s}  "
              f"T={spec.duration_s}  completes_at_phi={spec.motion_completes_at_phi}")

    result = render(spec, options)
    write_mp4(args.out, result.frames, fps=options.fps)

    # `render` already merges the spec's notes with the run's own.
    meta = dict(result.meta)
    if extra_notes:
        meta["notes"] = list(meta.get("notes", [])) + extra_notes
    meta_path = args.meta_out or args.out.with_suffix(".json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.print_json:
        print(json.dumps(meta, indent=2, ensure_ascii=False))
    elif not args.quiet:
        print(f"[render] {len(result.frames)} frames -> {args.out}  ({meta['wall_s']}s wall, "
              f"{meta['realtime_factor']}x realtime)")
        print(f"[render] fell_over={meta['fell_over']}  handed_back={meta['handed_back']}")
        for note in meta["notes"]:
            print(f"[render]   - {note}")
        print(f"[render] meta -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
