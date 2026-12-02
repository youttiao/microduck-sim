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


def test_the_catalogue_catches_up_when_a_sync_lands(tmp_path: Path) -> None:
    """The policies arrive by being synced in, so the service has to look again.

    A sync drops them in one at a time, so the re-read is throttled: the
    catalogue catches up a moment later rather than on every request.
    """
    root = _root(tmp_path, with_clip=False)
    sim = Simulator(root, render_mode="published-only")
    assert sim.spec("p") is not None

    # a second policy lands
    folder = root / "q"
    folder.mkdir()
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")

    # not yet: the re-read is throttled
    assert sim.spec("q") is None

    # and once the throttle lets it
    sim._last_read = None  # noqa: SLF001 — the throttle is the thing under test
    assert sim.spec("q") is not None


def test_a_policy_without_its_weights_is_still_a_policy(tmp_path: Path) -> None:
    """A manifest is enough to answer about a policy.

    A published clip runs from a quarter of a megabyte to eleven, so a server
    that serves the catalogue does not keep the weights for a thousand
    policies. What it keeps is the manifest: four kilobytes, and the
    publisher's own render report is in it.
    """
    folder = tmp_path / "p"
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    assert not (folder / "policy.onnx").exists()

    sim = Simulator(tmp_path, render_mode="published-only")
    spec = sim.spec("p")
    assert spec is not None
    assert spec.install_class == "c"
    meta = sim.meta_for(spec)
    assert meta["fell_over"] is False
    assert meta["source"] == "manifest"
    # and there is no clip to serve, so it says so rather than guessing
    assert meta["preview_available"] is False

    # a machine that would render cannot either — there are no weights
    sim2 = Simulator(tmp_path, render_mode="on-demand")
    with pytest.raises(NoPublishedPreview):
        sim2.render_cached(sim2.spec("p"))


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


def _real_clip(path: Path, frames: int = 20, fps: int = 25) -> None:
    """A tiny real clip — the slow-motion route re-encodes it, so it has to be one."""
    import numpy as np

    from md_sim.video import write_mp4

    write_mp4(path, [np.full((48, 64, 3), i * 10 % 255, dtype=np.uint8) for i in range(frames)],
              fps=fps)


def test_the_slow_clip_is_the_published_one_in_slow_motion(tmp_path: Path) -> None:
    """Re-encode, not render.

    A 25 fps clip re-encoded at 8 fps lasts the same seconds and moves a third
    as fast, so it reads as slow motion — and a gait is legible that way. It
    costs a fraction of a second, which is what makes it possible on a machine
    that refuses to render at all.
    """
    import numpy as np

    from md_sim.video import write_mp4

    root = tmp_path / "p"
    (root / "media").mkdir(parents=True)
    (root / "policy.onnx").write_bytes(b"")
    write_mp4(root / "media" / "preview.mp4",
              [np.full((48, 64, 3), i * 10 % 255, dtype=np.uint8) for i in range(25)], fps=25)

    # the policy root holds a folder per policy — here one folder, "p"
    sim = Simulator(tmp_path, render_mode="published-only")
    slow, meta = sim.slow_clip(sim.spec("p"))
    assert slow.is_file()
    assert meta["slow"] is True
    assert meta["fps"] == 8
    # it is a different file from the published one
    assert slow.read_bytes() != (root / "media" / "preview.mp4").read_bytes()
    # and it is cached, so the second request is free
    first = slow.stat().st_mtime_ns
    again, _ = sim.slow_clip(sim.spec("p"))
    assert again == slow
    assert again.stat().st_mtime_ns == first


def test_the_slow_clip_refuses_when_there_is_no_published_clip(tmp_path: Path) -> None:
    root = _root(tmp_path, with_clip=False)
    sim = Simulator(root, render_mode="published-only")
    with pytest.raises(NoPublishedPreview):
        sim.slow_clip(sim.spec("p"))


def test_the_server_survives_a_client_that_hangs_up(tmp_path: Path) -> None:
    """A browser that closes a video tab, or a probe that stops at the first
    chunk to see whether there is a file there, both close the connection
    early. That is normal traffic — the server must not fall over on it, and
    must not fill the journal with tracebacks."""
    import socket

    root = _root(tmp_path, with_clip=True)
    port = _free_port()
    threading.Thread(
        target=serve, args=(root,), kwargs={"host": "127.0.0.1", "port": port},
        daemon=True,
    ).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            urllib.request.urlopen(f"{base}/healthz", timeout=2).read()
            break
        except Exception:
            time.sleep(0.1)

    # ask for the clip and hang up after the first chunk, hard
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(b"GET /render/p.mp4 HTTP/1.1\r\nHost: x\r\n\r\n")
        sock.recv(64)
        # a reset, not a clean close: this is what a browser that gives up on
        # a video looks like to the server
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                        __import__("struct").pack("ii", 1, 0))
    time.sleep(0.5)

    # and the next request is still answered
    health = json.loads(urllib.request.urlopen(f"{base}/healthz", timeout=5).read())
    assert health["ok"] is True


def test_a_head_says_whether_there_is_a_clip_without_sending_one(tmp_path: Path) -> None:
    """A HEAD is a GET without the body: the same status, the same length, nothing else.

    The site asks "is there a clip here?" before it puts a player on the page.
    Before this existed the answer came from opening a GET and hanging up after
    the first chunk — the body had to start arriving before the server would
    say yes, which is a race the site should not have to win.
    """
    root = _root(tmp_path, with_clip=True)
    port = _free_port()
    threading.Thread(
        target=serve,
        args=(root,),
        kwargs={"host": "127.0.0.1", "port": port, "render_mode": "published-only"},
        daemon=True,
    ).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            urllib.request.urlopen(f"{base}/healthz", timeout=2).read()
            break
        except Exception:
            time.sleep(0.1)

    request = urllib.request.Request(f"{base}/render/p.mp4", method="HEAD")
    with urllib.request.urlopen(request, timeout=5) as resp:
        assert resp.status == 200
        assert resp.headers["Content-Type"] == "video/mp4"
        length = int(resp.headers["Content-Length"])
        assert length == len((root / "p" / "media" / "preview.mp4").read_bytes())
        assert resp.read() == b""

    # a policy with no published clip still says so, with the reason
    empty = tmp_path / "empty"
    folder = empty / "p"
    folder.mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"")
    (folder / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    port2 = _free_port()
    threading.Thread(
        target=serve,
        args=(empty,),
        kwargs={"host": "127.0.0.1", "port": port2, "render_mode": "published-only"},
        daemon=True,
    ).start()
    for _ in range(50):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port2}/healthz", timeout=2).read()
            break
        except Exception:
            time.sleep(0.1)
    request = urllib.request.Request(f"http://127.0.0.1:{port2}/render/p.mp4", method="HEAD")
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(request, timeout=5)
    assert excinfo.value.code == 503
