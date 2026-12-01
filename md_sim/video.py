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
