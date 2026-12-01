#!/usr/bin/env python3
"""Render a MicroDuck policy ONNX to an mp4 preview.

This is how the publishing pipeline produces `media/preview.mp4` for a policy repo —
the file `robotctl policy search` looks for first, and the clip the website shows.

    # a run directory: the class and the period are read out of the training config
    python scripts/render_policy.py --run-dir logs/rsl_rl/<exp>/<run> \
        --out publish-<name>/media/preview.mp4

    # a single ONNX, with the phase period stated
    python scripts/render_policy.py --onnx policy.onnx --class c --period-s 13.457143 \
        --duration-s 9.42 --out preview.mp4

The class decides how the command channel is driven, and the period decides how fast a
phase policy's phase runs. Getting either wrong shows the user something the robot will
never do, so both are stated explicitly rather than guessed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.policy import PolicySpec, load_spec  # noqa: E402
from md_sim.render import RenderOptions, render  # noqa: E402
from md_sim.video import write_mp4  # noqa: E402


def _spec_from_run_dir(run_dir: Path, args: argparse.Namespace) -> PolicySpec:
    onnx_candidates = sorted(run_dir.glob("*.onnx"))
    if not onnx_candidates:
        raise SystemExit(f"no .onnx in {run_dir}")
    # The newest export is the one the run finished with.
    onnx = max(onnx_candidates, key=lambda p: p.stat().st_mtime)
    spec = load_spec(run_dir.name, onnx, run_dir, task_id=args.task_id)
    return spec


def _spec_from_onnx(path: Path, args: argparse.Namespace) -> PolicySpec:
    folder = path.parent if (path.parent / "manifest.json").is_file() else None
    spec = load_spec(path.stem, path, folder, task_id=args.task_id)
    if args.install_class:
        spec.install_class = args.install_class.lower()
    if args.period_s is not None:
        spec.period_s = args.period_s
    if args.duration_s is not None:
        spec.duration_s = args.duration_s
    if args.scene:
        spec.scene = args.scene
    return spec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="a training run directory")
    source.add_argument("--onnx", type=Path, help="a single policy ONNX")
    parser.add_argument("--out", type=Path, required=True, help="where to write the mp4")
    parser.add_argument("--meta-out", type=Path, default=None, help="where to write the report (default: beside the mp4)")
    parser.add_argument("--task-id", type=str, default=None, help="the training task, when it is not in the manifest")
    parser.add_argument("--class", dest="install_class", choices=["a", "b", "c", "s"], default=None,
                        help="the install class; decides how the command channel is driven")
    parser.add_argument("--period-s", type=float, default=None,
                        help="the phase period to drive at — what the robot will be configured with")
    parser.add_argument("--duration-s", type=float, default=None, help="how many seconds of duck time to run")
    parser.add_argument("--scene", choices=["walk", "rollers", "ball"], default=None)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--camera", default="front", help="front | side | three-quarter | close")
    parser.add_argument("--settle-s", type=float, default=0.5)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.run_dir:
        spec = _spec_from_run_dir(args.run_dir, args)
    else:
        spec = _spec_from_onnx(args.onnx, args)

    options = RenderOptions(
        duration_s=args.duration_s,
        fps=args.fps,
        width=args.width,
        height=args.height,
        camera=args.camera,
        settle_s=args.settle_s,
    )

    if not args.quiet:
        print(f"[render] {spec.policy_id}  class={spec.install_class}  "
              f"period={spec.period_s}  trained={spec.trained_period_s}  "
              f"T={spec.duration_s}  completes_at_phi={spec.motion_completes_at_phi}")

    result = render(spec, options)
    write_mp4(args.out, result.frames, fps=options.fps)

    # `render` already merges the spec's notes with the run's own.
    meta = dict(result.meta)
    meta_path = args.meta_out or args.out.with_suffix(".json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.quiet:
        print(f"[render] {len(result.frames)} frames -> {args.out}  ({meta['wall_s']}s wall, "
              f"{meta['realtime_factor']}x realtime)")
        print(f"[render] fell_over={meta['fell_over']}  handed_back={meta['handed_back']}")
        for note in meta["notes"]:
            print(f"[render]   - {note}")
        print(f"[render] meta -> {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
