# microduck-sim

A server-side simulator for MicroDuck policies: it takes a trained policy's ONNX and
renders what the duck actually does, so a policy website can show a visitor the move
before they install it.

It exists because the alternative is a video somebody shot once, which goes stale the
moment the policy is retrained, and because the interesting failure in a MicroDuck
policy is not visible in a loss curve — it is the duck falling over at second one, or
the move being cut off at 70% because the phase was mistrained. Both are visible here.

---

## What it is, and what it is not

**It is** a physics preview: the real MuJoCo model, the real BAM XL330 actuator model,
the real 61-D observation, the real 50 Hz control loop, the real daemon's phase rules.
Given the same ONNX and the same configuration a robot would be running under, it shows
what the duck does.

**It is not** the robot. It does not prove sim2real. A policy that previews beautifully
can still fail on hardware, and the upstream project's own rule is the one to keep:
*"sim metrics can pass while the video fails the human eye."* What the preview buys is
that a person can watch the move and judge it — and that the catalogue can say, honestly,
whether the duck stayed on its feet.

The `meta` endpoint is the part the catalogue should show beside the video: whether the
duck fell, whether the move completed before the daemon handed control back, and which
period the preview ran at.

---

## The one thing that makes a preview wrong

A phase-driven policy (the expressive tricks, the ground pick) is not run with a
constant twist. **The daemon generates the phase itself**, writes
`[cos 2*pi*phi, sin 2*pi*phi, 0]` into the twist's first two slots, and hands the
policy back at **phi = 0.7**. That 0.7 is a hard constant in three independent places:

* `robotd-params`' `DEFAULT_GROUND_PICK_END_PHASE`
* upstream's own rehearsal script, `scripts/infer_policy.py` (`if new_phase >= 0.7`)
* the official policy set, where `alpha_ground_pick` has `period_s 4.0` and
  `duration_s 2.8` — a 2.8 s move inside a 4 s phase, exactly 70%

So the simulator **reuses upstream's `update_ground_pick_phase`** rather than writing a
phase of its own. A preview that played the whole phase, or played it at a different
rate, would show the user something the robot will never do.

The second half of the same trap: **the period is the robot's, not the manifest's.** The
community manifest decoder parses `command.period_s` and then discards it, so the robot
takes the period from its own `[policy] ground_pick_period`. The simulator therefore
drives the phase at **the period the robot will be configured with** — which is what the
install instructions tell the user to type — and separately reports **the period the
policy was trained at**, because the two disagreeing is exactly the failure that makes a
class-`c` policy get cut off mid-move.

The motion has to fill 70% of the phase, so a phase policy must be *trained* at
`period = T / 0.7`, where `T` is the motion's own duration. Upstream's
`scripts/phase_recipe.py` computes this; the simulator reuses it.

### The three things that made every preview wrong

Found by rendering a **real published policy** — upstream's own reference sprint,
`pollen-robotics/microduck-sprint-2m-reference` — and watching the duck tip backwards
and fall over. Each of the three is the kind of thing that looks fine until you look
at the video, so they are worth writing down.

**The observation was the raw accelerometer, not the projected gravity.**
`PolicyInference.__init__` defaults `use_projected_gravity=False`. Every policy in this
family is trained on the **projected gravity**, and upstream's own rehearsal passes
`True`. The two agree at rest and diverge the moment the duck moves.

**A gait was previewed at a zero command.** The velocity command defaults to zero, so
the policy stood there — and a policy that cannot stand still falls over, which is a
false verdict on a policy that walks fine. A gait is now driven at **0.5 m/s forward**
(the Arena races at 0.20–1.20 m/s); `--twist` overrides it, and the report says which
command was used and whether it was the default.

**The posture flag never arrived.** A class-`s` policy is the *sitstand* network, and
its flag rides in the twist's vx slot. It was being loaded as the walking policy, so
`_update_command()` overwrote the flag with the velocity command and every sit/stand
preview was a stand.

A fourth thing, in the same family: **a fall is a tilt, not a height.** The old rule
called any trunk below 0.07 m a fall, but the official sitstand policy settles at
0.06 m — so a duck sitting perfectly upright was reported as "这只鸭子摔倒了". The
trunk's up-axis is the test now (below 0.5 it has tipped), and the report carries
`min_up_z` so the number is there.

And because a **published report is a snapshot** — it does not refresh itself when the
renderer is fixed — the report carries `renderer_version`: a hand-bumped number for
"the output changed", plus the short commit when the code is a checkout. `/healthz`
reports the same stamp, so a site can tell a stale snapshot from a fresh one.

### One correction to a sentence that is still floating around

Upstream's own `microduck_rl` README used to say that only **constant-command**
policies can be published, and that phase-driven ones are out of reach for a community
repo. **That was true of upstream's publisher and it is not true of ours.** Our fork's
publisher builds phase policies (`--encoding phase --period-s <s>`) and posture-flag
ones, and the manifest it writes is checked against the daemon's own decoding rules
before anything is uploaded.

So the simulator renders all of them, and the site can offer them. What the daemon
still does not read is the manifest's `period_s` — the robot takes the period from its
own `[policy] ground_pick_period` — which is why the period is the one number a
reader has to be told, and why this simulator reports it so prominently.

When the two periods disagree, the preview says so in plain language:

> 这条策略训练时的周期是 9.420s，动作要到相位 1.00 才播完，而真机在 0.70 就交还控制权
> —— 动作会被掐断。用周期 13.457143s 重新训练才能装。

---

## HTTP API

The website calls this across a process boundary, so these four routes are a contract.

| Route | What it returns |
|---|---|
| `GET /healthz` | `{"ok": true, "policies": N, "policy_root": "...", "uptime_s": ...}` |
| `GET /policies.json` | every policy: id, class, periods, the phase completion point, and its notes |
| `GET /meta/<policy_id>.json` | the render report — see below |
| `GET /render/<policy_id>.mp4` | the preview clip: the published one if the policy has it, otherwise rendered on demand and cached on disk |
| `GET /slow/<policy_id>.mp4` | the published clip re-encoded to read as slow motion |
| `GET /live/<policy_id>.mjpg` | a live `multipart/x-mixed-replace` stream of the duck running |

`/slow` **re-encodes, it never renders**: a 25 fps clip at 8 fps lasts the same
seconds and moves a third as fast, so played at normal speed it reads as slow
motion — and a gait is legible that way, because at full speed you cannot see
where the foot lands. It costs a fraction of a second, which is what makes it
possible on a machine that refuses to render at all.

### Two ways to answer: `RENDER_MODE`

`on-demand` (the default) renders a policy that has no published clip.
`published-only` never does: it serves the clip that was published with the
policy and says so plainly when there is none.

It is a **mode, not a missing feature** — the machine this runs on has one core
and no GPU, and a render there costs minutes and 600 MB, enough to take the
website down with it. The decision lives in the deployment file
(`Environment=RENDER_MODE=published-only` in the unit), so it is visible where
it is made.

In `published-only` mode:

* `/render/<id>.mp4` with no published clip answers **503** immediately, with a
  JSON body saying which policy, why, and where a preview would have been.
  503 rather than 404: "not here right now" is retryable, and a client that
  retries is right if the machine is ever given a GPU.
* `/live/<id>.mjpg` refuses the same way — a live stream is a render by
  definition, and on that box it would be about 0.4 frames a second.
* `/meta/<id>.json` still answers, and carries `preview_available` and
  `preview_source` so the **page** can say "this preview was never published"
  rather than showing a black video box.

On-demand mode keeps a wall-clock cap of 120 seconds, and a render that hits it
says so (`truncated: true` plus a note) — a truncated preview must not be
mistaken for a complete one.

The MJPEG route needs no JavaScript on the other end — every browser renders
`multipart/x-mixed-replace` natively, so a policy page can be:

```html
<img src="http://127.0.0.1:8791/live/cmu43-walk.mjpg" alt="cmu43-walk">
```

`meta` is the report the catalogue should show beside the video:

```json
{
  "policy_id": "cmu43-walk",
  "install_class": "c",
  "duration_s": 9.42,
  "frames": 237,
  "fps": 20,
  "realtime_factor": 1.29,
  "fell_over": true,
  "fell_at_frame": 14,
  "min_trunk_z": 0.0407,
  "final_trunk_z": 0.0411,
  "handed_back": true,
  "handed_back_at_phi": 0.7,
  "period_used_s": 13.457143,
  "period_trained_s": 9.42,
  "motion_completes_at_phi": 1.0,
  "end_phase": 0.7,
  "preview_available": true,
  "preview_source": "published",
  "renderer_version": "2",
  "renderer_commit": "097b465",
  "truncated": false,
  "notes": ["…"]
}
```

`fell_over` is the honest one. An untrained policy falls over, the preview shows it
falling over, and the catalogue says so. A simulator that hid that would be worse than
no simulator.

---

## The policy root

One folder per policy:

```
<root>/cmu43-walk/policy.onnx        # exactly one, fixed name
<root>/cmu43-walk/manifest.json       # optional, schema 2
<root>/cmu43-walk/params/env.yaml     # optional, the training config
```

A bare `<root>/walk-gait.onnx` also works.

The manifest is the best source: the publisher writes `eval.install_class` and
`command.period_s` into it. `params/env.yaml` carries the period the policy was
**trained** at — a different number, and the one the preview needs in order to say
whether the move will be cut off.

---

## Running it

```bash
uv sync                                  # or: pip install -r requirements.txt
export MICRODUCK_RL=/path/to/microduck_rl     # the upstream training checkout
uv run microduck-sim-serve --root /var/lib/microduck-policies --port 8791
```

`MICRODUCK_RL` is where the MJCF assets and the upstream scripts live. The simulator
reads from that checkout and never writes to it.

### Rendering a clip

This is how the publishing pipeline produces `media/preview.mp4`, the file
`robotctl policy search` looks for first. The flags use the publisher's own vocabulary
— `--encoding`, `--period-s`, `--end-phase`, `--install-class`, `--duration-s` — so the
two never have to be translated by hand.

```bash
# a run directory: the class and the period are read out of the training config
uv run render-policy \
    --run-dir logs/rsl_rl/<experiment>/<run> \
    --out publish-<name>/media/preview.mp4

# a single ONNX, with the numbers the publisher computed
uv run render-policy policy.onnx \
    --encoding phase --install-class c \
    --period-s 13.457143 --end-phase 0.7 --duration-s 9.42 \
    --out media/preview.mp4

# what the publisher needs to know about a render
uv run render-policy policy.onnx --out clip.mp4 --print-json
```

From the training checkout, the same thing with the simulator as the project:

```bash
uv run --project ../microduck-sim render-policy --onnx policy.onnx --out clip.mp4
```

The clip then goes into the repo with the publisher's `--video` flag:

```bash
uv run publish --onnx policy.onnx --repo <owner>/microduck-<name> \
    --kind episodic --duration-s 4.0 --video media/preview.mp4
```

`--end-phase` is accepted for symmetry with the publisher, but note what it can and
cannot do: **the daemon has no config key for the hand-back point** — it is 0.7,
always — so a different value only changes this preview's length, and the renderer says
so in the notes rather than quietly showing a longer move than the robot will play.

`--print-json` writes the report to stdout as well as to a `.json` file beside the mp4.
The report carries the three things a publisher needs from a render: the mp4 path, the
install class (`install_class`) and — for a class-`c` policy — the phase period
(`period_used_s`) and the duration (`duration_s`).

---

## Measured

On an M3 Pro (2026-12-01), one duck from
`microduck_rl/src/mjlab_microduck/robot/microduck/scene.xml`:

| | |
|---|---|
| model | nq 21, nv 20, nu 14, timestep 0.002 |
| physics | 31,558 steps/s on one core = 7,890 control steps/s at 50 Hz = **157× realtime** |
| offscreen render | 38 fps at 320×240 (26.2 ms/frame) |
| full preview | **~1.3× realtime** — 6.6 s of duck time in ~5 s of wall clock, 165 frames |

The server it is sized for has **1 vCPU and ~1 GB of RAM, no GPU**. A single core there
is roughly 2.5–4× slower than an M3 Pro's, so expect **0.3–0.5× realtime**: a 9.4 s
CMU preview takes roughly 20–30 s of wall clock. That is why `/render` caches to disk —
the second request for the same policy is instant.

---

## Licensing

The robot's mesh files (`microduck_rl/src/mjlab_microduck/robot/microduck/assets/*.stl`)
are **CC BY-NC-SA 4.0 — non-commercial**. Upstream's *code* is Apache-2.0. This service
renders with those meshes on a free, non-commercial site, which is compatible, but:

* the service must **credit the licence** and must not be presented as a commercial
  product;
* the rendered output inherits the share-alike obligation of the assets.

---

## What it does not do

* **It does not drive a real robot.** Nothing here touches hardware; the renderer is a
  simulation of the robot's body, not the robot.
* **It does not run the real daemon.** Upstream's `mjlab_microduck.sim.body_server`
  serves a MuJoCo body to the actual `robotd` over TCP, which would mean replaying a
  candidate policy through the real 50 Hz loop, the real safety checks and the real
  fall detection. That is the strongest possible pre-publish gate and it is worth doing,
  but it needs the Rust daemon built — see the note in the hand-over.
* **It does not judge whether a policy is good.** It shows the move and reports whether
  the duck stayed up. Whether the move is *worth* having is the user's call, and the
  catalogue should ask them rather than score it.
