"""The service's HTTP contract, and the two ways it can answer.

These are cheap: nothing here renders. The published-only mode exists so that a
machine which cannot afford a render (one core, no GPU, minutes per clip) can
say so instead of trying.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from md_sim.policy import PolicySpec  # noqa: E402
from md_sim.service import (  # noqa: E402
    NoPublishedPreview,
    RENDER_MODES,
    Simulator,
    serve,
)

MANIFEST = {
    "schema_version": 2,
    "name": "p",
    "kind": "episodic",
    "duration_s": 2.8,
    "command": {"encoding": "phase", "period_s": 4.0, "end_phase": 0.7},
    "eval": {
        "install_class": "c",
        "render": {"fell_over": False, "motion_completes_at_phi": 0.7},
    },
}


def _root(tmp_path: Path, *, with_clip: bool) -> Path:
    folder = tmp_path / "p"
    folder.mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    if with_clip:
        (folder / "media").mkdir()
        (folder / "media" / "preview.mp4").write_bytes(b"not really a video")
    return tmp_path


def _spec(root: Path) -> PolicySpec:
    return Simulator(root).spec("p")


def test_the_two_modes() -> None:
    assert RENDER_MODES == ("on-demand", "published-only")


def test_a_published_clip_is_served_in_either_mode(tmp_path: Path) -> None:
    root = _root(tmp_path, with_clip=True)
    for mode in RENDER_MODES:
        sim = Simulator(root, render_mode=mode)
        clip, meta = sim.render_cached(sim.spec("p"))
        assert clip.name == "preview.mp4"
        assert meta["source"] == "published"


def test_published_only_refuses_to_render(tmp_path: Path) -> None:
    """The point of the mode: a machine that cannot afford a render says so."""
    root = _root(tmp_path, with_clip=False)
    sim = Simulator(root, render_mode="published-only")
    with pytest.raises(NoPublishedPreview):
        sim.render_cached(sim.spec("p"))


def test_on_demand_still_renders(tmp_path: Path) -> None:
    """The capability is a mode, not a missing feature."""
    root = _root(tmp_path, with_clip=False)
    sim = Simulator(root, render_mode="on-demand")
    assert sim.may_render is True


def test_the_meta_says_whether_there_is_a_preview(tmp_path: Path) -> None:
    """The site puts a `<video src>` in the page, so a browser that gets a 503
    shows a black box. These two keys let the page say what is missing."""
    root = _root(tmp_path, with_clip=False)
    sim = Simulator(root, render_mode="published-only")
    meta = sim.meta_for(sim.spec("p"))
    assert meta["preview_available"] is False
    assert meta["preview_source"] == "none"

    root2 = _root(tmp_path / "with", with_clip=True)
    sim2 = Simulator(root2, render_mode="published-only")
    meta2 = sim2.meta_for(sim2.spec("p"))
    assert meta2["preview_available"] is True
    assert meta2["preview_source"] == "published"
    # and the published report still comes through
    assert meta2["fell_over"] is False
    assert meta2["source"] == "manifest"


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_the_refusal_is_a_503_with_a_reason(tmp_path: Path) -> None:
    root = _root(tmp_path, with_clip=False)
    port = _free_port()
    thread = threading.Thread(
        target=serve, args=(root,), kwargs={"host": "127.0.0.1", "port": port,
                                            "render_mode": "published-only"},
        daemon=True,
    )
    thread.start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            urllib.request.urlopen(f"{base}/healthz", timeout=2).read()
            break
        except Exception:
            time.sleep(0.1)

    health = json.loads(urllib.request.urlopen(f"{base}/healthz", timeout=5).read())
    assert health["render_mode"] == "published-only"

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(f"{base}/render/p.mp4", timeout=5)
    assert excinfo.value.code == 503
    body = json.loads(excinfo.value.read())
    assert body["policy_id"] == "p"
    assert body["why"]
    assert body["render_mode"] == "published-only"

    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(f"{base}/live/p.mjpg", timeout=5)
    assert excinfo.value.code == 503
