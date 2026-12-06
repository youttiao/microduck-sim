# 3D replays: the flow

The site shows a clip per policy. A clip is one camera angle of one rollout: you
cannot see what the legs are doing from the side, how far the duck travelled, or
whether the feet leave the floor. A replay is the *same* rollout recorded as body
poses, which the browser rebuilds in three dimensions and lets a visitor turn
around. This directory holds the tools that record, check and publish them.

## The rules the flow exists to keep

These are the things that would make a replay worse than no replay at all.

1. **The same rollout, not a second one.** The poses come out of `md_sim.render`
   at the instants the pixels are rendered, from the same run. Two rollouts are
   free to disagree, and a 3D view disagreeing with the clip beside it is worse
   than having no 3D view.
2. **The published weights.** Each policy is pulled from the Hub and its sha256
   written into the recording, so a replay can never be traced to a local run
   directory that happens to have the same name.
3. **The meshes are the model's own files.** The robot's model files are Pollen Robotics'
   under CC BY-NC-SA 4.0 (non-commercial, share-alike). The replay serves those files
   as they are -- only the container changes (STL becomes a flat vertex/index buffer)
   -- because the clip beside the 3D view is drawn from exactly these meshes. A 3D
   view of a simplified duck is a different duck. The attribution has to travel with
   the meshes (`LICENSE-MODELS.txt`, written next to them).
4. **Every asset URL carries a version.** nginx and Cloudflare serve `/assets/`
   as immutable for 30 days, so an unversioned file stays stale for a month. The
   scene carries its own version and each recording carries its own.
5. **Nothing is published unverified.** `tools/verify_replays.py` runs before
   anything is committed; see below for what it checks.

## The one command

```powershell
uv sync --group tools          # once: the Hub client and the decimator
$env:HF_TOKEN = (Get-Content "$env:USERPROFILE\.cache\huggingface\token" -Raw).Trim()
python tools/publish_replays.py --from-site https://microduck.20231114.xyz
```

That records what is missing, verifies everything on disk, and prints exactly
what changed in the website's repository. It never pushes: pushing the website's
`main` deploys the site.

| Flag | What it does |
| --- | --- |
| *(none)* | Record the targets that have no replay yet, from the committed target list |
| `--from-site URL` | Ask the live site's `/api/catalogue` which policies are ours, and write that to `replay_targets.json` |
| `--all` | Re-record every target |
| `--only <slug>` | Re-record one target |
| `--allow-gaps` | Do not fail when a target still has no replay afterwards |
| `--commit` | Commit the website's `app/static/replay` (never pushes) |

The pieces can also be run on their own:

```powershell
python tools/export_replays.py --list          # what is missing, read-only
python tools/export_replays.py --scene-only    # the robot, no recording
python tools/export_replays.py --force-scene   # redo the robot; on its own it records nothing
python tools/export_replays.py --decimate 0.5 # a smaller robot, if a smaller file is wanted
python tools/verify_replays.py --require-all   # the gate on its own
```

`--force-scene` on its own is the fix for a scene left behind by an older
exporter: the gate refuses data it cannot check, and that is the flag that
redoes the robot without recording anything. (It used to be swallowed by the
"nothing is missing" return, which is exactly when it is needed.)

`--decimate` is the one thing that trades fidelity away, so it is never the
default: the robot is shipped whole, because the clip beside the 3D view is
drawn from exactly these meshes. When it is used, a part that cannot be
simplified without changing its shape is kept whole rather than shipped
crushed.

## What each step does

1. **Targets.** `replay_targets.json` says which policies to record and under
   which slug the site addresses them. It is committed, so a recording can be
   reproduced from what is in version control. `--from-site` refreshes it from
   the live catalogue; `microduck-platform/tools/list_replay_targets.py` does the
   same thing from the website's own environment.
2. **Record what is missing.** Only targets with no entry in `index.json` are
   recorded, because a full run rewrites `recorded` and `renderer_commit` in
   every file and turns a one-policy change into a ten-policy diff. The robot is
   re-exported only when the fingerprint of the model's source meshes differs
   from the one in the scene document -- or when the format or the decimation
   setting changed -- so recording a new policy does not churn a 4.9 MB file.
3. **Verify.** See below.
4. **Report.** `git status` in the website's repository, plus the commit command.

## What the gate checks

`tools/verify_replays.py` is standard library only, so it runs anywhere the data
can be read -- the website's environment, CI, a laptop with no MuJoCo and no GPU.

- every buffer's size matches its document (`frames x bodies x 7 x 4` for poses,
  `frames x 3 x 4` for the camera, `vertexCount x 12` plus `faceCount x 6` for the
  robot), and no vertex float is NaN or infinite;
- every part's vertex and index ranges stay inside the buffers, and no part has
  more vertices than 16-bit indices can address;
- every face index is inside its own part -- indices are local to a part, which is
  how the viewer slices them;
- every geom points at a mesh and a body that exist;
- no part was crushed: every part encloses the volume it had, within 5%. The
  outline check alone cannot see this -- it compares bounding boxes, and a thin
  shell whose walls folded inward keeps its box. At the ratio this flow used to
  ship, twenty of the thirty-eight parts were outside that bound, the head cover
  kept 20% of its volume, and the 3D view showed a crumpled bucket where the
  clip shows a head;
- every recording names the scene it needs, has as many bodies as that scene has,
  and carries a real sha256 for the weights it was made from;
- every part's mesh is drawn once: a model that declares the same part as both
  "what you see" and "what it bumps into" would otherwise draw that surface
  twice, and the two copies fight over which one is in front;
- `index.json` agrees with every document, and no recording on disk is missing
  from it -- a recording nobody indexed is one the website will never show;
- `LICENSE-MODELS.txt` is there.

It also reports targets with no replay yet, and fails on them with
`--require-all` (which `publish_replays.py` passes unless `--allow-gaps` is given).

## Where it runs

Recording needs MuJoCo, the BAM actuator, the Hub client and the decimator, plus
a GL context. It runs on a workstation or in CI (`uv sync --group tools`); it does
not run on the production server, which has one vCPU, about 1 GB of RAM and
software rendering at 2.7 s per frame.

`.github/workflows/replays.yml` runs the same flow on a schedule and on demand,
and opens a pull request against the website's repository rather than pushing to
`main`, because pushing `main` deploys.

## When a new policy is published

1. Run `publish_replays.py --from-site <the site>`.
2. Read the verification output. If it fails, fix the cause; do not commit.
   A scene with no `sourceSha256`/`worstOutlineM` came from an older exporter:
   `export_replays.py --force-scene` redoes the robot and records nothing, and
   the next run of the gate passes.
3. Commit and push the website's repository.

Until that happens the site marks the policy as having no 3D replay, on its page
and on its card in the catalogue, so a gap is visible rather than silent.

## Things that have gone wrong

Kept here because each one is a rule above, and each was found the hard way.

- **Decimation grew spikes.** At a 12% keep ratio three parts moved their outline
  by up to 21.3 mm, so the 3D view showed a duck that was not the one in the
  clip. Ratios that break the outline are now rejected and a gentler one tried;
  the worst case is 1.8 mm.
- **Decimation crushed the thin shells.** The outline check only compares
  bounding boxes, so it could not see it: a cover whose walls folded inward
  keeps the box it started with and loses its volume. Twenty of the thirty-eight
  parts came out of that export outside a 5% volume bound -- the head cover kept
  20% of its volume, the trunk base 11% -- and the 3D view showed a crumpled
  bucket where the clip shows a head. The volume is now measured and gated, and
  the robot is shipped whole.
- **The mesh's cache key followed the policy.** The viewer fetched the robot with
  the recording's version, so a scene that changed while every recording stayed
  the same would have been served from a 30-day immutable cache. The scene now
  carries its own version.
- **`renderer_commit` pointed at a commit that was not public.** The data records
  the commit it was exported at; if that commit is not pushed, the reference
  dangles. Recording at the current commit and pushing this repository together
  keeps it meaningful.
- **The speed selector never worked.** The viewer read `.replay__speed`, which is
  the `<label>` around the `<select>`, so the value was always `undefined`. A
  wrapper element is an easy way to read nothing and never notice.
- **A full re-export churned the website's repository.** Every file's `recorded`
  and `renderer_commit` changed even when the poses were byte-identical. Only
  what is missing is recorded now.
