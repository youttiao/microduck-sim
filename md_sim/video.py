"""Turning frames into an mp4, and into JPEG bytes for a live stream."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def write_mp4(path: str | Path, frames: list[np.ndarray], fps: int = 25) -> Path:
    """Write frames to an mp4.

    H.264 in an mp4 container, because that is what a browser plays without asking,
    and what `robotctl policy search` and the Hub's replay widget expect.
    """
    if not frames:
        raise ValueError("no frames to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v3 as iio

    iio.imwrite(
        str(path),
        np.stack(frames),
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
    )
    return path


def jpeg_bytes(frame: np.ndarray, quality: int = 80) -> bytes:
    """One frame as JPEG, for the multipart stream."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def slow_motion(source: str | Path, destination: str | Path, fps: int = 8) -> Path:
    """Re-encode a clip at a lower frame rate, keeping its duration.

    A 25 fps clip re-encoded at 8 fps still lasts the same number of seconds but
    moves a third as fast: played at normal speed it reads as slow motion. That
    is what a gait needs to be legible — at full speed you cannot see where the
    foot lands.

    It re-encodes an existing clip; it does not render anything. That is the
    whole point: on a box with one core, re-encoding a 30-second clip costs a
    second or two, while rendering one costs minutes.
    """
    import subprocess

    import imageio_ffmpeg

    source = Path(source)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(source),
            "-vf", f"fps={fps}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
            "-pix_fmt", "yuv420p",
            str(destination),
        ],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not destination.is_file():
        raise RuntimeError(f"re-encoding failed: {result.stderr.strip()[:400]}")
    return destination
