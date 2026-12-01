# Deploying the simulator to `dedirock18`

The service is a separate process from the website, on its own port, with its own
systemd unit. The website reaches it through `SIM_URL` (nginx proxies `/sim/` to it)
or, for the server-side JSON, through `http://127.0.0.1:8791`.

```
/opt/microduck-sim/
├── .venv/          # CPython 3.12, built by uv
├── md_sim/         # this package
├── upstream/       # three paths of the upstream checkout (see below)
└── .cache/         # rendered clips, writable by www-data

/var/lib/microduck-policies/   # the policy root, one folder per policy
```

## The four things the box has to have

**Python 3.12 — not optional.** The pinned actuator (`better-actuator-models`, the
BAM model the policies were trained against) declares `requires-python =
">=3.12,<3.13"`, and `dedirock18` (Ubuntu 26.04) has only Python 3.14, so pip and uv
both refuse to install it. `uv` can fetch a standalone CPython 3.12 without touching
the system python, and mujoco 3.10 and onnxruntime both ship cp312 wheels:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install 3.12
uv venv --python 3.12 /opt/microduck-sim/.venv
```

**git** — only because the BAM dependency is a git URL. `apt install git` is enough
(the box's apt works). If you would rather not install git, install the same commit
from its tarball instead: `https://codeload.github.com/Rhoban/bam/tar.gz/62bd8ce12154340be97e06f7f41a0ca8f116d967`.

**`MICRODUCK_RL`** — the upstream checkout. **Not the whole repository**: it is 1.3 GB
(most of it a training venv), and the simulator reads three paths:

```
scripts/infer_policy.py            92 KB   the inference session
scripts/phase_recipe.py            16 KB   the phase arithmetic
src/mjlab_microduck/robot/microduck/   23 MB   the MJCF and its 86 assets
```

No LFS, no checkpoints, no logs. `youttiao/microduck_rl` is public and its default
branch is **`develop`**:

```bash
git clone --depth 1 -b develop https://github.com/youttiao/microduck_rl.git /opt/microduck-sim/upstream
```

**A GL backend — `MUJOCO_GL=egl`.** The box has no GPU and no X. On Linux MuJoCo
picks GLFW when `MUJOCO_GL` is unset, and GLFW needs a display, so the first render
dies with a GL error. `egl` is Mesa's llvmpipe (software rendering, no GPU needed);
`osmesa` is the fallback. The unit sets `egl`, and `deploy/setup.sh` renders one
policy as a smoke test — if `egl` fails it retries with `osmesa` and rewrites the
unit to match.

**The policy root** — `/var/lib/microduck-policies`, filled by
`tools/sync_from_hub.py`. It needs `HF_TOKEN`: the Hub rate-limits anonymous callers
by IP, and an anonymous list of a few dozen repos is enough to trip it.

```bash
HF_TOKEN=… uv run python tools/sync_from_hub.py --root /var/lib/microduck-policies
```

The service re-reads the policy root when it changes, so a sync that lands does not
need a restart.

## The unit

`deploy/systemd/microduck-sim.service` listens on `127.0.0.1:8791` and writes its
render cache to `/opt/microduck-sim/.cache` (the only path it may write under
`ProtectSystem=strict`). The policy root is read-only to it.

## What it costs on that box

One vCPU, no GPU: a 9.4 s preview takes roughly 20–30 s of wall clock there. That is
why `/meta` answers from the published report in the manifest instead of rendering,
and why `/render` serves the published `media/preview.mp4` when the policy has one.

## Licence

The robot's mesh files are **CC BY-NC-SA 4.0 — non-commercial**. The service renders
with those meshes, so it must credit the licence and must not be presented as a
commercial product. Upstream's *code* is Apache-2.0.
