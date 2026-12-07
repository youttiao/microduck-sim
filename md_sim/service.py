"""The simulator's HTTP service.

Four endpoints, and the website calls them across a process boundary, so they are a
contract and are documented as one.

    GET /healthz                     -> {"ok": true, "policies": N, ...}
    GET /policies.json               -> [{policy_id, install_class, ...}, ...]
    GET /meta/<policy_id>.json       -> the render report
    GET /render/<policy_id>.mp4      -> the preview clip, rendered on demand and cached
    GET /live/<policy_id>.mjpg       -> a live multipart/x-mixed-replace stream

The server is the standard library's `http.server`, deliberately: the target machine has
one vCPU and a gigabyte of RAM, and this has to sit next to the website without a
framework's worth of memory. The MJPEG endpoint needs no JavaScript on the other end —
every browser renders `multipart/x-mixed-replace` natively.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from . import policy as policy_mod
from .version import renderer_commit, renderer_version
from .render import RenderOptions, render, render_stream
from .video import jpeg_bytes, slow_motion, write_mp4

#: The multipart boundary of the live stream.
BOUNDARY = "mdframe"

#: How long a rendered clip is cached on disk.
CACHE_TTL_S = 24 * 3600

#: The two ways this service can answer.
#:
#: `on-demand` renders a policy that has no published clip. It is the default,
#: because on a machine that can afford it, that is the useful behaviour.
#:
#: `published-only` never renders: it serves the clip that was published with
#: the policy and says so plainly when there is none. It is a MODE, not a
#: missing feature — the box this runs on has one core and no GPU, and a render
#: there takes minutes and 600 MB, which is enough to take the website down
#: with it. The decision lives in the deployment file, so it is visible there.
#: How long the service waits before re-reading a policy root that changed.
#: A sync drops a thousand policies in one at a time; re-reading a thousand
#: manifests on every request while that happens costs more than it is worth.
RESCAN_INTERVAL_S = 5.0

RENDER_MODES = ("on-demand", "published-only")

#: Why published-only refuses, in the words the site will show.
PUBLISHED_ONLY_WHY = (
    "这台服务器不现场渲染：它只发策略自带的已发布片段。"
    "在这里渲一条要好几分钟、600 MB 内存，而站点和模拟器共用这一台机器。"
)


class NoPublishedPreview(Exception):
    """This machine will not render, and the policy has no published clip."""

    def __init__(self, policy_id: str):
        super().__init__(policy_id)
        self.policy_id = policy_id


class Simulator:
    """The policy root, the render cache, and the render itself."""

    def __init__(self, root: Path, cache_dir: Path | None = None,
                 options: RenderOptions | None = None, render_mode: str = "on-demand",
                 slow_fps: int = 8):
        if render_mode not in RENDER_MODES:
            raise ValueError(f"render_mode must be one of {RENDER_MODES}, got {render_mode!r}")
        self.render_mode = render_mode
        self.slow_fps = slow_fps
        self.root = Path(root).expanduser()
        self.cache_dir = Path(cache_dir or (self.root / ".sim-cache")).expanduser()
        self.options = options or RenderOptions()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._policies: dict[str, policy_mod.PolicySpec] = {}
        self._root_mtime: float | None = None
        self._last_read: float | None = None
        self.started_at = time.time()

    # -- policies ------------------------------------------------------------------

    def refresh(self) -> None:
        with self._lock:
            self._policies = policy_mod.discover(self.root)
            self._root_mtime = self._mtime()

    def _mtime(self) -> float | None:
        """The policy root's own mtime, which changes when a sync lands."""
        try:
            return self.root.stat().st_mtime
        except OSError:
            return None

    def policies(self) -> dict[str, policy_mod.PolicySpec]:
        with self._lock:
            # Re-read the root when it has changed: the policies arrive by being
            # synced in, and a service that only looked once would serve an empty
            # catalogue until someone restarted it.
            #
            # But a sync drops a thousand policies into the root one at a time,
            # and re-reading a thousand manifests on every request while that
            # happens would cost more than it is worth. So a re-read is at most
            # once every few seconds: the catalogue catches up a moment later,
            # and a burst of changes is one re-read instead of a thousand.
            mtime = self._mtime()
            now = time.monotonic()
            due = self._last_read is None or (now - self._last_read) >= RESCAN_INTERVAL_S
            if (not self._policies or mtime != self._root_mtime) and due:
                self._policies = policy_mod.discover(self.root)
                self._root_mtime = mtime
                self._last_read = now
            return dict(self._policies)

    def spec(self, policy_id: str) -> policy_mod.PolicySpec | None:
        return self.policies().get(policy_id)

    @property
    def may_render(self) -> bool:
        """Whether this service is allowed to render a policy."""
        return self.render_mode == "on-demand"

    # -- rendering -----------------------------------------------------------------

    def _cache_key(self, spec: policy_mod.PolicySpec, options: RenderOptions) -> str:
        if not spec.onnx.is_file():
            # A policy the simulator has heard of but has not downloaded: its
            # manifest is here (so its published report can be answered), but
            # there are no weights to render. That is "no preview to serve",
            # not a crash.
            raise NoPublishedPreview(spec.policy_id)
        stat = spec.onnx.stat()
        # The servo is part of the key: the plant differs, so the same weights
        # rendered against the XL330 and against the HD-1910 are two different
        # clips and must not share a cache entry.
        return (f"{spec.policy_id}-{stat.st_mtime_ns:x}-{stat.st_size:x}-{options.fps}-"
                f"{options.width}x{options.height}-{options.camera}-{spec.servos}")

    def meta_for(self, spec: policy_mod.PolicySpec, options: RenderOptions | None = None) -> dict[str, Any]:
        """The render report for a policy.

        A published policy carries its own report: the publisher rendered it on the
        training box and wrote the result into the manifest's `eval.render`. Reading
        that is instant, and it is the report of the artifact that was actually
        published. Only a policy that was never published has to be rendered here —
        and on a one-core box that takes tens of seconds, which is longer than the
        website's own timeout for asking.
        """
        published = policy_mod.manifest_block(spec.manifest, "eval").get("render")
        if isinstance(published, dict) and published:
            meta = dict(published)
            meta.setdefault("policy_id", spec.policy_id)
            meta.setdefault("install_class", spec.install_class)
            meta.setdefault("period_used_s", spec.period_s)
            meta.setdefault("period_trained_s", spec.trained_period_s)
            meta.setdefault("motion_completes_at_phi", spec.motion_completes_at_phi)
            meta["source"] = "manifest"
            meta.update(self._preview_facts(spec))
            return meta

        if not self.may_render:
            # No published report and this machine will not render one. Say what
            # is known rather than nothing, and say that the rest is missing.
            return {
                "policy_id": spec.policy_id,
                "install_class": spec.install_class,
                "period_used_s": spec.period_s,
                "period_trained_s": spec.trained_period_s,
                "motion_completes_at_phi": spec.motion_completes_at_phi,
                "source": "spec",
                "notes": [PUBLISHED_ONLY_WHY],
                **self._preview_facts(spec),
            }

        options = options or self.options
        result = render(spec, options)
        # `render` already merges the spec's notes with the run's own.
        meta = dict(result.meta)
        meta["source"] = "render"
        meta.update(self._preview_facts(spec))
        return meta

    def _preview_facts(self, spec: policy_mod.PolicySpec) -> dict[str, Any]:
        """Whether there is a preview to show, and where it came from.

        The site puts a `<video src>` straight into the page, so a browser that
        gets a 503 shows a black box rather than a sentence. These two keys let
        the page say "this preview was never published" instead.
        """
        if self.published_clip(spec) is not None:
            return {"preview_available": True, "preview_source": "published"}
        return {"preview_available": False, "preview_source": "none"}

    def published_clip(self, spec: policy_mod.PolicySpec) -> Path | None:
        """The preview clip that was published with this policy, if it has one.

        `media/preview.mp4` is the path the robot itself looks for first, and the
        publisher renders it with this same simulator. Serving it beats rendering
        again: it is instant, and it is byte for byte the clip the robot will play.
        """
        folder = spec.onnx.parent
        for relative in ("media/preview.mp4", "preview.mp4", "replay.mp4"):
            candidate = folder / relative
            if candidate.is_file():
                return candidate
        return None

    def slow_clip(self, spec: policy_mod.PolicySpec) -> tuple[Path, dict[str, Any]]:
        """The published clip, re-encoded so that it reads as slow motion.

        A 25 fps clip re-encoded at 8 fps lasts the same number of seconds but
        moves a third as fast, so played at normal speed it is slow motion — and
        a gait is legible that way, because at full speed you cannot see where
        the foot lands.

        It re-encodes an existing clip; it never renders. On a one-core box that
        is the difference between a second and a minute, and it is why this can
        exist on a machine that refuses to render at all.
        """
        published = self.published_clip(spec)
        if published is None:
            raise NoPublishedPreview(spec.policy_id)
        stat = published.stat()
        key = f"{spec.policy_id}-{stat.st_mtime_ns:x}-slow{self.slow_fps}"
        out = self.cache_dir / f"{key}.mp4"
        if not out.is_file():
            slow_motion(published, out, fps=self.slow_fps)
        return out, {"source": "published", "slow": True, "fps": self.slow_fps}

    def render_cached(self, spec: policy_mod.PolicySpec, options: RenderOptions | None = None) -> tuple[Path, dict[str, Any]]:
        """Render to mp4, reusing a cached clip when there is one."""
        options = options or self.options

        published = self.published_clip(spec)
        if published is not None:
            return published, {"source": "published", "cached": True}

        if not self.may_render:
            raise NoPublishedPreview(spec.policy_id)

        key = self._cache_key(spec, options)
        mp4 = self.cache_dir / f"{key}.mp4"
        meta_path = self.cache_dir / f"{key}.json"

        if mp4.is_file() and meta_path.is_file() and (time.time() - mp4.stat().st_mtime) < CACHE_TTL_S:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta["cached"] = True
                return mp4, meta
            except ValueError:
                pass

        result = render(spec, options)
        write_mp4(mp4, result.frames, fps=options.fps)
        meta = dict(result.meta)
        meta["cached"] = False
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return mp4, meta


class _Server(ThreadingHTTPServer):
    """A server that does not shout about clients that hang up.

    A browser that closes a video tab, or a probe that stops at the first
    chunk to see whether there is a file there, resets the connection — and the
    default handler prints a traceback for every one of them, which fills the
    journal with noise about something entirely routine.
    """

    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def _handler_factory(sim: Simulator):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "microduck-sim"

        # Whether this request should get a body. Set per request by _route;
        # the default is for any path that answers without going through it.
        _with_body = True

        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
            # The default logger writes to stderr on every request; the service runs
            # under systemd and that is noise.
            pass

        # -- helpers ---------------------------------------------------------------

        def _send_bytes(self, body: bytes, content_type: str) -> None:
            """Send a body, and survive a client that hangs up mid-download.

            A browser that closes a video tab, or a probe that stops at the
            first chunk to see whether there is a file there, both close the
            connection early. That is normal traffic, not an error — without
            this the server dumps a traceback into the journal every time.
            """
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not self._with_body:
                return
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _json(self, payload: Any, status: int = 200) -> None:
            body = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not self._with_body:
                return
            self.wfile.write(body)

        def _not_found(self, message: str) -> None:
            self._json({"error": message}, status=404)

        # -- routes ----------------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            self._route(with_body=True)

        def do_HEAD(self) -> None:  # noqa: N802
            # A HEAD is a GET without the body: the same status and the same
            # Content-Length, nothing after the headers.
            #
            # The site asks "is there a clip here?" before it puts a player on
            # the page. Before this existed, the answer came from opening a
            # GET and hanging up after the first chunk — the body had to start
            # arriving before the server would say yes. A HEAD says it outright.
            self._route(with_body=False)

        def _route(self, with_body: bool) -> None:
            # Set per request: the handler instance is per connection, and a
            # keep-alive connection serves many requests in a row.
            self._with_body = with_body
            path = unquote(urlparse(self.path).path)

            if path == "/healthz":
                self._json({
                    "ok": True,
                    "service": "microduck-sim",
                    # Which renderer this service is running. A published report
                    # carries the version of the renderer that made it, so the site
                    # can tell a stale snapshot from a fresh one. The version
                    # reads the same wherever the code runs — the server has no
                    # `.git`, so a stamp carrying the commit would differ from the
                    # training box's for the same renderer.
                    "renderer_version": renderer_version(),
                    "renderer_commit": renderer_commit(),
                    "render_mode": sim.render_mode,
                    "policy_root": str(sim.root),
                    "policies": len(sim.policies()),
                    "uptime_s": round(time.time() - sim.started_at, 1),
                })
                return

            if path == "/policies.json":
                out = []
                for spec in sorted(sim.policies().values(), key=lambda s: s.policy_id):
                    out.append({
                        "policy_id": spec.policy_id,
                        "name": spec.name,
                        "description": spec.description,
                        "install_class": spec.install_class,
                        "period_s": spec.period_s,
                        "period_trained_s": spec.trained_period_s,
                        "duration_s": spec.duration_s,
                        "motion_completes_at_phi": spec.motion_completes_at_phi,
                        "notes": spec.notes(),
                    })
                self._json(out)
                return

            if path.startswith("/meta/") and path.endswith(".json"):
                policy_id = path[len("/meta/"):-len(".json")]
                spec = sim.spec(policy_id)
                if spec is None:
                    self._not_found(f"no policy called {policy_id!r}")
                    return
                self._json(sim.meta_for(spec))
                return

            if path.startswith("/render/") and path.endswith(".mp4"):
                policy_id = path[len("/render/"):-len(".mp4")]
                spec = sim.spec(policy_id)
                if spec is None:
                    self._not_found(f"no policy called {policy_id!r}")
                    return
                try:
                    mp4, _meta = sim.render_cached(spec)
                except NoPublishedPreview:
                    self._no_preview(spec)
                    return
                self._send_bytes(mp4.read_bytes(), "video/mp4")
                return

            if path.startswith("/slow/") and path.endswith(".mp4"):
                policy_id = path[len("/slow/"):-len(".mp4")]
                spec = sim.spec(policy_id)
                if spec is None:
                    self._not_found(f"no policy called {policy_id!r}")
                    return
                try:
                    clip, _meta = sim.slow_clip(spec)
                except NoPublishedPreview:
                    self._no_preview(spec)
                    return
                self._send_bytes(clip.read_bytes(), "video/mp4")
                return

            if path.startswith("/live/") and path.endswith(".mjpg"):
                policy_id = path[len("/live/"):-len(".mjpg")]
                spec = sim.spec(policy_id)
                if spec is None:
                    self._not_found(f"no policy called {policy_id!r}")
                    return
                if not sim.may_render:
                    # A live stream is a render, by definition. On this box it
                    # would also be a crawl: software rasterisation is about
                    # 0.4 frames a second here.
                    self._no_preview(spec, live=True)
                    return
                self._stream(spec)
                return

            self._not_found(f"no route for {path}")

        def _no_preview(self, spec: policy_mod.PolicySpec, live: bool = False) -> None:
            """There is nothing to show, and here is why.

            503 rather than 404: "not here right now" is retryable, and if this
            machine is ever given a GPU, a client that retries is right. The body
            says which policy and where to look instead, so a person reading the
            log knows what to do.
            """
            self._json({
                "error": "no preview to serve",
                "policy_id": spec.policy_id,
                "why": PUBLISHED_ONLY_WHY,
                "looked_for": "media/preview.mp4",
                "render_mode": sim.render_mode,
                "live": live,
                "renderer_version": renderer_version(),
            }, status=503)

        def _stream(self, spec: policy_mod.PolicySpec) -> None:
            """A multipart/x-mixed-replace MJPEG stream of the policy running."""
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not self._with_body:
                # A HEAD on a stream: the headers say there is one. Streaming a
                # body anyway would hang the client until the first frame.
                return
            try:
                for frame in render_stream(spec, sim.options, realtime=True):
                    payload = jpeg_bytes(frame)
                    self.wfile.write(
                        f"--{BOUNDARY}\r\n"
                        f"Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(payload)
                    self.wfile.write(b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                # The viewer closed the tab. That is normal, not an error.
                pass

    return Handler


def serve(root: Path, host: str = "127.0.0.1", port: int = 8791,
          cache_dir: Path | None = None, options: RenderOptions | None = None,
          render_mode: str = "on-demand", slow_fps: int = 8) -> None:
    """Run the service until interrupted."""
    sim = Simulator(root, cache_dir=cache_dir, options=options,
                    render_mode=render_mode, slow_fps=slow_fps)
    sim.started_at = time.time()
    sim.refresh()
    server = _Server((host, port), _handler_factory(sim))
    print(f"microduck-sim on http://{host}:{port} — {len(sim.policies())} policies under {root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
