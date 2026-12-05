#!/usr/bin/env python3
"""Overlay MuJoCo's own frame on the website's 3D view of the same frame.

Both frames are 45 degrees of vertical field of view at 0.75 m, so the same
physical window can be cut from each: centred on the frame, sized in metres.
Blending them shows whether the two views agree -- a single sharp duck means they
do, a double image means they do not.

    python D:\\duck\\repos\\microduck-sim\\tools\\compare_replay_frame.py <slug> <frame> <browser.png>
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SHOTS = Path("D:/duck/share/replay_shots")

FOVY_DEG = 45.0
DISTANCE_M = 0.75
WINDOW_M = (0.30, 0.37)   # the physical window cut from both frames
VISIBLE_HEIGHT_M = 2 * DISTANCE_M * np.tan(np.radians(FOVY_DEG) / 2)


def window_crop(image: Image.Image) -> Image.Image:
    """The same physical window out of a frame, whatever its size or aspect."""
    width, height = image.size
    visible_width = VISIBLE_HEIGHT_M * width / height
    w = WINDOW_M[0] / visible_width * width
    h = WINDOW_M[1] / VISIBLE_HEIGHT_M * height
    cx, cy = width / 2, height / 2
    return image.crop((int(round(cx - w / 2)), int(round(cy - h / 2)),
                       int(round(cx + w / 2)), int(round(cy + h / 2))))


def main() -> int:
    slug, frame, browser = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    mujoco = Image.open(SHOTS / f"mujoco-{slug}-{frame:03d}.png").convert("RGB")
    web = Image.open(browser).convert("RGB")

    m_crop = window_crop(mujoco)
    w_crop = window_crop(web)
    m_fit = m_crop.resize(w_crop.size, Image.LANCZOS)

    blend = Image.blend(m_fit, w_crop, 0.5)
    out = SHOTS / f"overlay-{slug}-{frame:03d}.png"
    blend.save(out)

    # The duck's silhouette in each, measured in millimetres inside the window.
    def box(image: Image.Image, mask) -> tuple[float, float, float, float]:
        a = np.asarray(image).astype(int)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        ys, xs = np.nonzero(mask(r, g, b))
        h, w = r.shape
        return (xs.min() / w * WINDOW_M[0] * 1000, ys.min() / h * WINDOW_M[1] * 1000,
                xs.max() / w * WINDOW_M[0] * 1000, ys.max() / h * WINDOW_M[1] * 1000)

    white = lambda r, g, b: (np.minimum(np.minimum(r, g), b) > 150)  # noqa: E731
    em, ew = box(m_fit, white), box(w_crop, white)
    print(f"window {WINDOW_M[0] * 1000:.0f} x {WINDOW_M[1] * 1000:.0f} mm, "
          f"white parts (left, top, right, bottom) in mm")
    print(f"  MuJoCo  {tuple(round(v) for v in em)}")
    print(f"  website {tuple(round(v) for v in ew)}")
    print(f"  worst difference {max(abs(a - b) for a, b in zip(em, ew)):.0f} mm")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
