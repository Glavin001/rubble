# First-load peaks in Chrome (2026-12-01)

The owner's target (AGENTS.md): one physics step of 1/60 s costs at most 8 ms of GPU at its
**peak**, in WebGPU in Chrome, with self-collision on. The peak a visitor feels includes the
first seconds after the page loads. The Chrome peak gate (`tools/webgpu-profile/peak-gate.sh`,
`profiling-webgpu.md`) reports the first 8 s apart as the "first-load peak"; this note
attributes that window, removes what is plain scheduling, and says what remains.

M3 Max, system Chrome headless, release web build (`RUBBLE_WEB_PARTS="kernels world"`),
generated sedan from `vehicle_gen_rig sedan`, branch `claude/first-load-peaks` (from
`claude/vehicle-architecture` 5ed95918). "Before" is that commit's build; "after" adds the
warm-up below. Both were served from frozen copies of the page folder (`SITE=`), so one
build was measured while the other was built.

## Summary

- **Attribution:** no first-load peak in these runs was a pipeline compile. The worst steps
  of the first 8 s are physics heavier at the start (the ring settling, the cars' first
  contacts and impacts) and, on the ring, one 0.55 s step at step 1: the browser planned it
  from zeroed counters (the solve loop over 110k bodies in one workgroup). **Fixed** (same
  results, hashed): the ring's first-load peak is now 23–24 ms. Catch-up does not raise a
  step's GPU time.
- **Fix (a), on by default:** the pages compile every kernel their settings can reach before
  the first step (vehicle modules that used to compile in the background and switch paths
  mid-run, and the World's own kernels that used to be created inside the first steps), with
  the loading card showing it; a UI control turns it off (`warmup=0`). Proven bit for bit on
  a frame-locked run. After it, no World kernel is created after the first step. Cost: about
  +0.4–0.7 s to the first step's result on the lab, none measurable on the ring.
- **First-load peak, before → after** (three runs each): ring 551–562 → 560–576 ms (the step-1
  rigid step), lab8 26.9–28.3 → 26.1–26.7, lab20 40.1–40.8 → 39.8–40.9, derby8 18.2–19.7 →
  18.3–21.5: unchanged, as the attribution predicts, on a machine whose Metal compiler cache
  already held every kernel.
- **Gate:** configuration read from the page's World (self-collision verified on for every
  row; the car by fingerprint), pipelines after the first step, the first-load table,
  frame-locked late rows, `--repeat`, `--warm-cache`, one lock hold per scenario, and run
  hygiene (orphaned browsers killed, contaminated rows marked invalid).
- **Command cost (lab8):** Chrome's GPU-process main thread decodes about 1,210 dispatches a
  step (4.1 ms a frame) and is 97 % busy, mostly blocked on the swap; it delays steps in
  wall time, not their GPU ms. Redundant state sets are 1.8 % of the calls: no lossless
  host-side cut is measurable, none built.
- **Not built:** a pre-settled ring (needs a World file format; proposed below); a stricter
  catch-up clamp (the pacer already prevents bursts).

## How the first-load window was attributed

Measurement only (nothing the page does changes):

- `tools/webgpu-profile/pipeline-log.js`, preloaded into every gate run: every
  `createComputePipeline` / `createRenderPipeline` / `createShaderModule` and their async
  forms, with the time of the call and how long it took (an async one: until its promise
  settled).
- `profiler.mjs` logs every step call (its index, when, host ms) and the steps taken in each
  display frame, so a step's GPU time joins with the frame that took it and with any
  pipeline created in that frame.
- `peak-report.mjs` takes the worst 20 steps of the first 8 s and gives each its primary
  cause: **a** a synchronous pipeline creation in its frame (Chrome compiles it on the GPU
  process's main thread), **b** physics heavier at the start (a phase over 1.25 × its median
  after the window), **a'** an async compile in flight, **d** none of these (the steady
  cost). Catch-up is a column: see below why it is not a cause.

Tables from the before build's first run of each scenario (`out/chrome-peak/before3`; the
other runs agree, see the repeat table). The `a?` mark these tables gave the ring's steps 0
and 1 turned out wrong and was removed from the report: the 550–575 ms step was a plan from
zeroed counters (see "The ring's 0.55 s step" below), fixed.

**ring-sedan-sleep** (before build, run 1; first-load peak 561.51 ms, 131 of 413 steps over 8 ms; median after the window 6.88 ms). Primary causes of the worst 20: a? 2, a 1, b 17.

| Step | Sim s | GPU ms | Steps that frame | Phases over their later median (ms, median) | Cause |
|---:|---:|---:|---:|---|---|
| 1 | 0.02 | 561.51 | — | step 556.38 (1.95); cpl_plan 2.67 (0.18) | a? b |
| 0 | 0.00 | 22.47 | — | step 17.21 (1.95); cpl_plan 2.75 (0.18) | a? b |
| 18 | 0.30 | 14.26 | 1 | step 10.56 (1.95); cpl_emit 0.81 (0.07) | b |
| 20 | 0.33 | 14.05 | 1 | step 11.06 (1.95) | b |
| 21 | 0.35 | 14.01 | 1 | step 10.90 (1.95) | b |
| 27 | 0.45 | 13.96 | 1 | step 11.01 (1.95) | b |
| 26 | 0.43 | 13.91 | 1 | step 10.18 (1.95); cpl_emit 0.78 (0.07) | b |
| 28 | 0.47 | 13.78 | 1 | step 10.59 (1.95) | b |
| 4 | 0.07 | 13.67 | 2 | step 10.68 (1.95); cpl_plan 0.55 (0.18) | b a' |
| 2 | 0.03 | 13.59 | 2 | step 10.09 (1.95); cpl_plan 0.52 (0.18) | a b a' |
| 17 | 0.28 | 13.50 | 1 | step 10.54 (1.95) | b |
| 12 | 0.20 | 13.40 | 1 | step 10.49 (1.95) | b |
| 6 | 0.10 | 13.38 | 1 | step 10.46 (1.95) | b a' |
| 24 | 0.40 | 13.35 | 1 | step 10.43 (1.95) | b |
| 22 | 0.37 | 13.24 | 1 | step 10.31 (1.95) | b |
| 11 | 0.18 | 13.19 | 1 | step 10.21 (1.95) | b a' |
| 15 | 0.25 | 13.18 | 1 | step 10.32 (1.95) | b |
| 14 | 0.23 | 13.07 | 1 | step 10.11 (1.95) | b |
| 25 | 0.42 | 13.06 | 1 | step 10.16 (1.95) | b |
| 19 | 0.32 | 12.97 | 1 | step 10.09 (1.95) | b |

**lab8-gen** (before build, run 1; first-load peak 28.29 ms, 320 of 320 steps over 8 ms; median after the window 13.59 ms). Primary causes of the worst 20: b 20.

| Step | Sim s | GPU ms | Steps that frame | Phases over their later median (ms, median) | Cause |
|---:|---:|---:|---:|---|---|
| 16 | 0.27 | 28.29 | 1 | explicit_frame 27.09 (12.76); step 0.92 (0.31) | b a' |
| 14 | 0.23 | 26.65 | 2 | explicit_frame 23.20 (12.76); step 3.06 (0.31) | b a' |
| 224 | 3.73 | 25.83 | 2 | explicit_frame 24.41 (12.76); step 0.72 (0.31) | b |
| 13 | 0.22 | 25.09 | 1 | explicit_frame 20.87 (12.76); step 3.55 (0.31) | b a' |
| 223 | 3.72 | 25.01 | 1 | explicit_frame 23.21 (12.76); step 1.57 (0.31) | b |
| 233 | 3.88 | 24.16 | 2 | explicit_frame 22.64 (12.76); step 1.30 (0.31) | b |
| 17 | 0.28 | 23.96 | 2 | explicit_frame 18.98 (12.76); step 4.02 (0.31) | b a' |
| 227 | 3.78 | 23.07 | 2 | explicit_frame 21.67 (12.76); step 1.09 (0.31) | b |
| 236 | 3.93 | 22.90 | 0 | explicit_frame 20.96 (12.76); step 1.64 (0.31) | b |
| 232 | 3.87 | 22.47 | 1 | explicit_frame 21.30 (12.76); step 0.80 (0.31) | b |
| 225 | 3.75 | 22.05 | 2 | explicit_frame 21.65 (12.76) | b |
| 222 | 3.70 | 21.72 | 1 | explicit_frame 21.33 (12.76) | b |
| 226 | 3.77 | 21.50 | 1 | explicit_frame 21.11 (12.76) | b |
| 229 | 3.82 | 21.03 | 1 | explicit_frame 19.35 (12.76); step 1.52 (0.31) | b |
| 28 | 0.47 | 20.74 | 1 | step 3.83 (0.31); cpl_emit 0.35 (0.02) | b a' |
| 10 | 0.17 | 20.59 | 1 | explicit_frame 16.89 (12.76); step 2.71 (0.31) | b a' |
| 221 | 3.68 | 20.32 | 1 | explicit_frame 19.91 (12.76) | b |
| 25 | 0.42 | 20.31 | 1 | explicit_frame 16.13 (12.76); step 2.97 (0.31) | b a' |
| 217 | 3.62 | 20.14 | 1 | explicit_frame 18.45 (12.76); step 0.97 (0.31); cpl_share 0.36 (0.01) | b |
| 230 | 3.83 | 20.02 | 2 | explicit_frame 19.61 (12.76) | b |

**lab20-gen** (before build, run 1; first-load peak 40.75 ms, 173 of 173 steps over 8 ms; median after the window 26.44 ms). Primary causes of the worst 20: b 15, d 5.

| Step | Sim s | GPU ms | Steps that frame | Phases over their later median (ms, median) | Cause |
|---:|---:|---:|---:|---|---|
| 37 | 0.62 | 40.75 | 0 | explicit_frame 37.94 (25.27); step 1.95 (0.52) | b |
| 30 | 0.50 | 39.59 | 0 | explicit_frame 32.99 (25.27); step 5.66 (0.52); cpl_plan 0.62 (0.26) | b |
| 25 | 0.42 | 39.43 | 2 | explicit_frame 31.85 (25.27); step 6.83 (0.52) | b |
| 27 | 0.45 | 39.27 | 1 | explicit_frame 31.88 (25.27); step 6.39 (0.52); cpl_emit 0.63 (0.02) | b |
| 36 | 0.60 | 38.79 | 1 | explicit_frame 36.80 (25.27); step 1.12 (0.52); cpl_plan 0.74 (0.26) | b |
| 39 | 0.65 | 37.98 | 1 | explicit_frame 36.24 (25.27); step 1.09 (0.52) | b |
| 40 | 0.67 | 37.94 | 2 | explicit_frame 35.38 (25.27); step 1.42 (0.52); cpl_plan 0.96 (0.26) | b |
| 34 | 0.57 | 37.66 | 0 | explicit_frame 35.82 (25.27); cpl_plan 1.01 (0.26) | b |
| 33 | 0.55 | 37.27 | 1 | explicit_frame 35.47 (25.27); cpl_plan 0.92 (0.26) | b |
| 19 | 0.32 | 36.85 | 2 | step 4.22 (0.52); cpl_plan 1.26 (0.26) | b a' |
| 12 | 0.20 | 36.00 | 1 | step 4.20 (0.52); cpl_plan 0.88 (0.26) | b a' |
| 43 | 0.72 | 35.10 | 2 | explicit_frame 31.67 (25.27); step 2.51 (0.52); cpl_plan 0.58 (0.26) | b |
| 16 | 0.27 | 35.08 | 2 | step 6.09 (0.52); cpl_plan 0.83 (0.26); cpl_emit 0.39 (0.02) | b a' |
| 15 | 0.25 | 33.78 | 1 | step 4.56 (0.52); cpl_plan 0.81 (0.26) | b a' |
| 35 | 0.58 | 31.06 | 0 | top: explicit_frame 30.66; step 0.31 | d |
| 45 | 0.75 | 31.00 | 1 | step 1.60 (0.52) | b |
| 26 | 0.43 | 30.93 | 2 | top: explicit_frame 30.53; step 0.31 | d |
| 32 | 0.53 | 30.68 | 2 | top: explicit_frame 30.28; step 0.31 | d |
| 38 | 0.63 | 30.57 | 0 | top: explicit_frame 30.17; step 0.31 | d |
| 29 | 0.48 | 30.18 | 2 | top: explicit_frame 29.79; step 0.31 | d |

**derby8-gen.r2** (before build, run 1; first-load peak 19.65 ms, 382 of 382 steps over 8 ms; median after the window 16.51 ms). Primary causes of the worst 20: a? 1, b 7, d 12.

| Step | Sim s | GPU ms | Steps that frame | Phases over their later median (ms, median) | Cause |
|---:|---:|---:|---:|---|---|
| 12 | 0.20 | 19.65 | 1 | step 3.16 (0.70) | b a' |
| 29 | 0.48 | 18.14 | 1 | step 3.99 (0.70) | b a' |
| 20 | 0.33 | 18.09 | 1 | step 3.17 (0.70) | b a' |
| 362 | 6.03 | 16.70 | 1 | top: explicit_frame 16.07; step 0.55 | d |
| 368 | 6.13 | 16.58 | 1 | step 1.13 (0.70) | b |
| 371 | 6.18 | 16.49 | 1 | step 1.26 (0.70) | b |
| 365 | 6.08 | 16.47 | 1 | top: explicit_frame 15.60; step 0.80 | d |
| 0 | 0.00 | 16.29 | — | step 3.99 (0.70) | a? b |
| 359 | 5.98 | 16.27 | 1 | top: explicit_frame 15.27; step 0.93 | d |
| 302 | 5.03 | 16.26 | 1 | step 1.13 (0.70) | b |
| 329 | 5.48 | 16.18 | 1 | top: explicit_frame 15.55; step 0.55 | d |
| 330 | 5.50 | 16.17 | 1 | step 1.27 (0.70) | b |
| 363 | 6.05 | 16.13 | 1 | top: explicit_frame 15.51; step 0.54 | d |
| 327 | 5.45 | 16.11 | 1 | top: explicit_frame 15.13; step 0.90 | d |
| 361 | 6.02 | 16.10 | 1 | top: explicit_frame 15.46; step 0.56 | d |
| 370 | 6.17 | 16.05 | 1 | top: explicit_frame 15.03; step 0.95 | d |
| 364 | 6.07 | 16.04 | 1 | top: explicit_frame 15.41; step 0.55 | d |
| 366 | 6.10 | 16.02 | 1 | top: explicit_frame 15.39; step 0.55 | d |
| 373 | 6.22 | 15.98 | 1 | top: explicit_frame 14.92; step 0.92 | d |
| 356 | 5.93 | 15.94 | 1 | top: explicit_frame 15.31; step 0.54 | d |



## (a) Pipelines compiled after the simulation started: the warm-up

**How pipelines were requested.** Two routes, both still there:

1. **The vehicles' modules** (`ExplicitBeamsGpu::compute_specs_for`): the host lists them
   for the browser, which compiles each with `createComputePipelineAsync` before the World is
   built (`warm_pipelines`, one at a time, smallest first). Modules marked `deferred` were
   compiled in the background once the page started stepping (`RUNNING`), and the paths
   that need them were gated (`pipeline_ready`): until each finished, the frames took the
   path it replaces, then switched mid-run. Deferred were the self-collision split's
   modules, the fleet's wide list, parts of the split group path, and the fallbacks.
2. **The World's own kernels** (rigid bodies, the coupling: `WgpuSim`'s `LazyKernel`s,
   about 128 on these pages) were created synchronously **at their first dispatch**: most
   in the first step, the rest in whichever step first needed them. In Chrome a synchronous
   creation returns at once to JavaScript, but its compile runs on the GPU process's main
   thread, so every command after it waits: the step's wall time stalls (and a long one
   trips the GPU watchdog in a windowed Chrome: `compute_spec.rs`, known-bugs F10).

**The fix (on by default; a UI control turns it off).** Before the first step:

- `ExplicitBeamsGpu::ahead_reachable` (a small accessor beside `prefer_self_split`; the
  planner is not touched) moves every deferred vehicle module the scene's settings can reach
  ahead of the first step. Left in the background, as before: the paths the schedule takes
  only when a faster one is off or not ready, which the warm-up makes ready from the first
  frame (the contact groups', solo and larger groups' workgroup frames, the groups' kernel
  with every pass, the split group path's member step, the fleet's plain frame, and the self
  split's own modules when self split is off).
- `warm_world` compiles the World's own kernels not built yet
  (`WgpuSim::unbuilt_specs`: the kernels in no feature group, the descriptor
  `LazyKernel::build` creates) with `createComputePipelineAsync`, four at a time, then
  creates them synchronously (`prewarm_specs`: cache hits).
- The loading card shows both stages; nothing steps meanwhile (the page's World does not
  exist to the page until they are done).
- Controls: `vehicle-lab.html` *compile every kernel before starting* (Simulation panel,
  rebuilds in place; URL `warmup=0`), `brick-ring-drive.html` the same checkbox (reloads;
  URL `warmup=0`).

What a run still creates after its first step is the gate's "pipelines created after the
first step" column.

**Before and after, `--repeat 3` each, the GPU lock held per scenario** (`out/chrome-peak/before3`,
`after3`; a contaminated run is left out of the spread: derby8 before, run 1):

| Scenario | First-load peak, before | after | Steps over 8 ms in the first 8 s, before | after | Max after the window, before | after | Median, before | after |
|---|---|---|---|---|---|---|---|---|
| ring-sedan-sleep | 551–562 ms | 560–576 ms | 125–131 | 132–144 | 7.87–10.21 | 8.22–10.04 | 6.50–6.97 | 6.22–7.05 |
| lab8-gen | 26.9–28.3 | 26.1–26.7 | 315–320 | 306–318 | 20.16–20.56 | 19.78–20.38 | 13.59–13.64 | 13.54–13.63 |
| lab20-gen | 40.1–40.8 | 39.8–40.9 | 165–173 | 167–178 | 51.6–53.1 | 52.3–53.1 | 25.2–26.4 | 25.9–26.2 |
| derby8-gen | 18.2–19.7 | 18.3–21.5 | 369–382 | 376–385 | 22.1–25.4 | 21.4–25.3 | 15.8–16.5 | 17.1–19.6 |

**The warm-up did not move the first-load peaks**, because in these runs no first-load peak
was a compile: the attribution above finds no step paying for a synchronous creation except
the ring's first steps, and the after build shows those were not compiles either. What
it did change:

- **Pipelines created after the first step:** before, 3–4 World kernels a run in the first
  steps (ring, lab8), 74 on the 20-car mountain (its first step created them); after, 0,
  except 10 explicit pipelines in two 20-car runs, created in the first 0.1 s as cache hits
  of modules compiled ahead (0.0 ms each on the page; their `OnceLock`s fill at first use).
- **No path switches mid-run:** before, the vehicles' deferred modules finished compiling
  0.3–1.7 s after the first step and the frames switched to the paths that need them then;
  after, they are ready from the first frame. The fallbacks still compile in the background
  (3–4 async compiles in flight after the first step, about 0.3–0.7 s each, on Chrome's
  compile threads); no worst step was attributed to them (`a'` 0 everywhere).
- **Why no peak moved:** on this machine the Metal compiler's own cache (system-wide, kept
  between Chrome profiles) already held every kernel, so the synchronous creations before
  were 0.0 ms on the page and cheap on the GPU process. A visitor without that cache pays
  the full compiles; there the warm-up moves them off the GPU process's main thread and out
  of the steps (and away from the windowed Chrome's watchdog). That case was not measured
  here: clearing the system's Metal cache would slow every other session on the machine.

**Time to the first step's result** (navigation to the first GPU time polled, per run):

| Scenario | Before (fresh Chrome profile) | After | Before, Chrome's shader cache warm | After, warm |
|---|---|---|---|---|
| ring-sedan-sleep | 17.4, 17.6, 17.5 s | 17.9, 17.3, 17.2 s | 17.6, 16.7 s | 17.4, 16.7 s |
| lab8-gen | 11.3, 11.3, 11.3 | 11.7, 11.9, 12.0 | 11.0 | 11.4, 11.4 |
| lab20-gen | 13.2, 13.1, 13.1 | 13.5, 13.8, 13.5 | | |
| derby8-gen | 11.2, 11.2 | 11.9, 11.9, 11.7 | | |

The warm-up's own stages: the World's 128 kernels in 0.4–0.6 s with a fresh Chrome profile
(0.0–0.1 s with Chrome's cache), the vehicles' modules moved ahead about 0.3–0.5 s. So
about +0.4–0.7 s to the first result on the lab, and none measurable on the ring (its
15 s of building the authored car's body in Rust dominates; known, not this task's). That
is inside the owner's "a second or two". The first ring load of the day, with Chrome's
cache and part of the Metal cache cold, took 4.4 s for the World's kernels (one run,
`warm-attr`, contaminated by an orphaned browser: not used for any other number).

The warm set: the World's kernels are every kernel in no feature group (128 on these
pages). In the before runs only about 76–92 of them were ever created in 28 s; the others
are solver and broadphase variants the step chooses by size and state (`broadphase_grid`,
`solve_primal_one*`, `solve_primal_sparse_tail*`, `narrowphase`, ...) and the features these
pages never use (joints, convex hulls, archives). Their compile is 3.4–7.8 s summed on
Chrome's threads (four at a time) when not cached. The variants are reachable (the rigid
step switches to them as the scene changes) and were kept in the warm set; narrowing it to
"what this World's settings can dispatch" needs the rigid planner to list them, which is
the rigid solver's code (not touched here): a follow-up.

## Identical physics

**Proven bit for bit (2026-12-01).** `tools/webgpu-profile/warmup-bitcmp.sh` runs the
8-car mountain with the generated sedan in Chrome, frame-locked (`record=1`: each step's
readback awaited, so the run does not depend on the GPU's speed), at the pages' default
arithmetic (`bitExact=0`), three times: warm-up on, off, off again. It saves the vehicles'
state at t = 2, 4 and 6 s (`vehicle-lab-record.mjs --probe --locked --ab 0 --abSaveAll`).
The saved files are not comparable byte for byte (about 1.5 MB of 20 MB differ even
between the two runs without the warm-up: scratch regions whose order is free), so they
were compared natively with `vehicle_lab --from-fixture A --compare-fixture B` (every state
word, the verdict's masking of scratch, the host state as bytes):

| t | on vs off | off vs off2 | on vs off2 |
|---|---|---|---|
| 2 s | bit for bit, host state the same | bit for bit, the same | bit for bit, the same |
| 4 s | bit for bit, the same | bit for bit, the same | bit for bit, the same |
| 6 s | bit for bit, the same | bit for bit, the same | bit for bit, the same |

So the warm-up changes when pipelines are compiled, never the results (on this scene, to
6 s: it covers the first contacts at about 3.7 s). Without the warm-up the faster paths
switch on mid-run as their modules finish compiling; that those switches are bit for bit is
the schedule's own claim, and this run agrees with it.

## (b) Physics heavier at the start

**The ring settles.** In the ring as shipped (`ring-sedan-sleep`), every one of the worst
first-load steps after the first two is the rigid `step` phase at 10–15 ms against a median
of about 2 ms: 110,440 bricks placed at rest still settle onto each other and the ground for
their first 2–3 s, with every brick awake until sleep takes them (0.5 s still). The car's
coupling (`cpl_plan`, `cpl_emit`) adds up to 1 ms in the same steps. This is the physics of
the scene as authored, not scheduling.

**The cars' first contacts.** In the lab rows the worst first-load steps are the vehicles'
frame (`explicit_frame`) at about 1.5–2 × its later median, clustered at simulated
t ≈ 3.6–4.0 s on the mountain (the cars meeting the first ledge and each other) and through
the derby's first impacts. Again the physics of the moment, the same as the later peaks'
cause.

**A pre-settled ring (proposed, not built).** The owner suggested shipping the ring already
settled. The brief allows it only as a saved state produced by the engine itself, so that the
run equals one that settled live. What it needs, and why it was not built in this task:

- The World's save is in GPU memory only (`World::save_state` → `SimSnapshot`: copies of
  every GPU buffer plus host bookkeeping). There is no file format for a whole World; one
  would be needed (every rigid buffer, the contact and warm-start state, sleep counters,
  and the vehicle's state), and for 110k bricks it is tens of MB to ship.
- Equality: the page's scripted run starts the throttle at 0.3 s, so a state saved after the
  bricks settled (2–3 s) is not a moment of the page's own run. The equal run would be "the
  ring settles with the car held, then the script starts", which changes the content (a new
  start time), so the comparison has to be against that run, saved and replayed by the engine
  (`restore_state` then the same steps, compared word for word).
- It removes cause (b) for the ring only. Recommendation: a World file format for saved
  states is worth building for this and for the late-moment rows (replaying saved late states
  instead of stepping to them); until then the first 2–3 s of the ring are the scene's
  settling, reported as such by the gate.

## The ring's 0.55 s step: found and fixed

Every ring run had one step of 550–576 ms at World step 1 (the second): a half-second freeze
right after load, before and after the warm-up, with sleep on or off.

**Cause.** The browser's World is pipelined: it plans step 1 before step 0's counters
(awake bodies, contacts, colours) have come back, and until any arrive `WgpuSim`'s
`last_counters` are all zeros. The rigid plan reads zeros as "nothing awake, no contacts,
no colours", so for step 1 it chose the **solve loop** (`solve_primal_sparse_loop*`: every
solver iteration in ONE workgroup, meant for at most 256 awake bodies and 128 contacts,
`rigid_plan::solve_loop`) and colour headrooms counted from zero. On the ring that solved
110,440 bodies in one workgroup:

- Chrome, `timing=phases` (`out/ring-phases`): step 1 558.4 ms, of it `primal` 550.2 ms,
  and no `coloring` or `dual` segment (the loop runs the duals inside its one dispatch);
  step 0 25.0 ms, step 2 12.7 ms.
- Native (`brick_ring_drive_probe`, `BR_CAR=showcase BR_SLEEP=1`): the host drains every
  step's counters before the next, so step 1 is planned from real counters. No step after
  the first takes over 250 ms of wall time, and the kernel replay of step 1
  (`RUBBLE_KERNEL_REPLAY_AT=1`, `out/ring-replay-step1.json`) is 11.2 ms in 107 dispatches,
  `solve_primal_color_compact` per colour plus the duals.
- Ruled out earlier: a compile (unchanged with the warm-up) and the browser's lazy buffer
  zero-fill (reading every World buffer first changed nothing).

**Fix (a bug fix, behind nothing; `gpu.rs`, 3de48824e).** Until some counters or plan hints
have reached the host (`counters_seen`), `WgpuSim::step_modes` plans as step 0 does: no
solve loop, no colour headrooms.

**Same results:** `tools/webgpu-profile/stale-plan-hash.js` (harness `--eval`, the ring
frame-locked, sleep off) takes the first two steps back to back, as the real-time loop does,
then hashes the World's body records and the car's nodes after step 1 and after step 60.
Before (the merged tree without the fix) and after, twice each: the same hashes, body
`f7c5e900e6383003` and car `93bcfe066449924f` after step 1, body `98a3aa364e852c47` and car
`b6543d5643bce32a` after step 60 (`out/logs/hashrun2.log`). Step 1's GPU time: 553.5 and
556.8 ms before, 13.41 and 13.49 ms after.

**The gate, before and after** (`ring-sedan-sleep`, `--repeat 3`, one hold each, no other
GPU users seen; `out/chrome-peak/ringfix-before`, `ringfix-after`):

| | First-load peak (3 runs) | First-load steps over 8 ms | Max after the window | Median | First step result |
|---|---|---|---|---|---|
| before | 549.0–553.0 ms | 116, 116, 131 | 7.76–10.50 | 6.56–6.91 | 18.3, 18.3, 18.4 s |
| after | **23.0–24.1 ms** | 124, 131, 133 | 7.78–8.70 | 6.10–7.03 | 17.9, 17.8, 17.6 s |

The ring's first-load peak is now its settling (b); step 1 is 13.6 ms.

**Still true:** in the browser `last_counters.awake_count` is refreshed only when a step's
counters are drained (`World` drains when nothing is in flight); otherwise only the contact
and colour hints are updated. The solve loop's gate therefore reads an awake count that can
be old. It no longer matters at load; whether it picks the loop wrongly later (after an
impact wakes many bodies while the counted awake count is still small) was not seen here and
was not checked: a follow-up for the rigid plan's owners.

## (c) Catch-up

**Not a cause of a step's GPU peak; no change made.** The pages already pace with
`FramePacer` (Rust): a frame takes at most the steps its wall time owes, capped (at most 4,
and at most twice a target frame's share), and a step the World is not ready for (2 in
flight) is not owed later. So there is no catch-up burst after load:

- In the first 8 s, frames taking 2 or more steps were 1–2 of about 425 on the ring, 10–17
  of about 418 on lab8, 4–9 of about 445 on the derby; only the 20-car mountain, which runs
  behind real time from the start, had 37–58 of about 220 (at most 3 steps in a frame).
- A step's GPU ms is its own passes' timestamps. In frames that took 2 or more steps the
  first step measured no cheaper than the later ones (before build: lab8 first 16.7–19.8 ms
  median, later 14.5–15.9; lab20 22.0–25.5 against 15.5–24.4; derby 19.4–19.6 against
  19.1–19.5): the second step of a frame is not made slower by sharing the frame.
- "Clamp to real time from the first measured frame" is what `FramePacer` does already
  (the first frame's dt is 0, and `MAX_DT` caps a long frame at 0.1 s). A stricter clamp
  would only make the 20-car page run further behind real time, without changing any
  step's GPU time, so it was not built.

## Chrome's per-frame command cost (lab8)

Measured on the after build, `vehicle-lab.html?mode=mountain&terrain=ledges&car=gen&cars=8`
(self-collision on), steady state (from 12 s after ready, 10 s). Counts:
`tools/webgpu-profile/command-count.js` preloaded (`out/cmdcost/lab8-cmd`); thread times: a
4 s Chrome trace without the counter (`out/cmdcost/lab8-trace`).

- **Per World step** (454 steps in 10 s, 45 steps a second: the page runs behind real time):
  about 1,200 `setPipeline`, 1,184 `setBindGroup`, 1,066 indirect and 145 direct dispatches,
  20 compute passes, 58 buffer copies, 28 `writeBuffer`, 10 `submit`, 11 `createBindGroup`.
- **Chrome's GPU process main thread (CrGpuMain) is busy 967 ms of every second.** Of it:
  - decoding the page's WebGPU commands (`WebGPUDecoderImpl::HandleDawnCommands`):
    246 ms/s, 4.1 ms a display frame, about 5.4 ms a World step;
  - `Queue::Submit`: 41 ms/s (0.7 ms a frame);
  - waiting in `SwapBuffers` → `IOSurfaceImageBacking::WaitForCommandsToBeScheduled`:
    694 ms/s, a blocking wait for the GPU before the frame is presented.
- **Does it delay the step?** Not in the step's GPU time: the timestamps are written on
  the GPU around the passes, and the decode runs before them. In wall time, yes, by
  inference: the one thread that decodes the next step's commands is the thread blocked in
  the swap wait, so decode, submit and that wait run in series on CrGpuMain, which is
  saturated (97 %), while the GPU's own work is about 630 ms a second (45 × 14 ms) plus the
  drawing. Cutting decode work shortens that serial chain; it cannot lower a step's GPU ms.
  The page's own JS stays small (world.step about 0.4 ms a frame).
- **What a lossless cut would remove:** at about 3.3 µs of decode per command (246 ms/s over
  about 74,000 calls a second), each 1,000 calls a frame left out is about 3.3 ms a second.
  - **Redundant state sets are rare:** of about 1,199 `setPipeline` calls a step, 19.5 set
    the pipeline the pass already had; of 1,183 `setBindGroup`, 2.2 repeat the bind group
    already at that index (`out/cmdcost/lab8-cmd2`, 460 steps). Leaving them out would save
    about 22 calls a step, about 0.07 ms of decode.
  - **Bind groups made per step:** 11 `createBindGroup` a step (about 8 a frame). Caching
    them saves at most their decode, by the per-call figure about 0.04 ms a step (even at
    ten times a plain command's cost, under 0.4 ms a frame).
  - **Verdict: no lossless cut on the host's encode path is measurable (> 0.3 ms a frame),
    so none was built.** The decode cost is the number of distinct dispatches: each of the
    ~1,210 a step has its own pipeline and bind group. Fewer, larger dispatches (the
    schedule's business: `explicit_plan`, other sessions' work) is what would cut it.

### Command decode across scenarios (follow-up, 2026-12-01)

Each row: command counts over 10 s of steady state (`command-count.js`) and a 4 s Chrome trace
from a second run, both from 12 s after ready, one GPU-lock hold per scenario
(`out/cmdcost/<row>-cmd`, `-trace`; after build; self-collision on).

| Row | Steps/s | Frames/s | Dispatches a step (indirect) | `setPipeline` a step | Decode, ms a step | Decode, ms a frame | CrGpuMain busy | Swap wait | GPU ms a step (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ring, 1 authored sedan | 32 | 41 | 188 (122) | 185 | 1.9 | 1.0 | 46 % | 379 ms/s | 15.0 |
| lab, 8 generated | 46 | 60 | 1,210 (1,066) | 1,198 | 5.4 | 4.1 | 97 % | 694 ms/s | 13.9 |
| lab, 20 generated | 23 | 29 | 686 (542) | 665 | 6.3 | 5.3 | 98 % | 824 ms/s | 24.8 |
| lab, 32 generated | 16 | 22 | 686 (512) | 659 | 7.2 | 4.6 | 99 % | 867 ms/s | 32.2 |

(The ring's window includes the car's impact; its GPU median is not the gate's 6.9 ms.)

- **Decode does not follow the dispatch count alone.** At 20 and 32 cars there are fewer
  dispatches a step than at 8 (the fleet-wide passes take more cars a dispatch) but more
  decode a step: the frame also carries the drawing of more cars and larger readbacks, and
  decode is per command, not per dispatch. Per dispatch the decode works out at 4.4 µs (lab8)
  to 10 µs (ring, lab32) when all of it is charged to the dispatches: an upper bound.
- **What fewer launches would buy in wall time:** at most about 4.4 µs of GPU-process decode
  each (lab8), so 1,000 fewer launches a step is at most about 4.4 ms a step of decode, on a
  thread that is 97–99 % busy on the lab rows. Most of that thread's time is the swap wait
  (blocked on the GPU), so the lab pages are GPU-bound; decode then overlaps the GPU's work
  and its saving shows in wall time only where the GPU waits for commands. Inference, not
  measured: an A/B of a schedule with fewer launches in Chrome, read from the trace's frame
  times, would settle it.

## The gate's coverage

Owned for this task: `tools/webgpu-profile/peak-gate.sh`, `peak-report.mjs`, and the
harness pieces they use. What a gate run now reports, all on by default:

- **Configuration from the page's World** (`WebWorld.runConfig`, read-only), per row: every
  car's self-collision candidates (nodes) and collision triangles, surface contact, vehicle
  sleep, rigid sleep, bit-exact, the perf flags, whether the last frame ran self-collision's
  split passes. A row whose cars have no self-collision is `FAIL: SELF-COLLISION OFF` and the
  gate exits 4.
  - **Verified (Chrome, this branch):** every scenario's cars have self-collision on. The
    ring's authored sedan (`showcaseCar` sedan, a `.truck`): 306 self-collision nodes, 608
    triangles (a truck without a `contacters` section makes every collision node a contacter,
    `truck.rs`; `ExplicitBeams::finish` takes the contacters as self-collision candidates).
    The generated sedan (JBeam, `selfCollision` per node): 426 nodes, 574 triangles, every
    car of every lab and derby row. The upload uses exactly these lists
    (`explicit_plan.rs` vehicle records), and nothing on these pages clears them.
  - The self-collision tests run in the frame kernel or, with self-collision across the GPU
    (the lab's default), in the split passes: `self split running` on the lab rows.
- **Pipelines created after the first step** (preloaded `pipeline-log.js`).
- **The first-load window's worst 20 steps and their causes** (above).
- **Time to the first step's result** (navigation to the first GPU time polled) and the time
  to ready, per run.
- **Late moments, frame-locked:** `lab20-late` (t = 25–30 s) and `lab32-late` (15–20 s).
  The harness opens the page with `record=1` (one 1/60 s frame a call, each readback
  awaited), steps it unrecorded to the start, then times every step to the end.
- **`--repeat N`** with the spread of medians and maxes; **`--warm-cache`** for loads with
  Chrome's shader cache; **one GPU-lock hold per scenario** (with its repeats, about ten
  minutes at most: other sessions' jobs run between scenarios); `SITE=` to measure a frozen
  copy of another build.
- **The car each row ran, from its World:** nodes, beams and a structural fingerprint per
  vehicle (`runConfig.cars`); rows declaring one car must run one fingerprint and rows
  declaring different cars must not share one, else the table leads with `CAR MISMATCH`.
  The ring rows run the authored sedan (987 nodes, 6,865 beams, `#d7f9d75d`); generated-sedan
  ring rows are being added on `claude/rigid-awake-cost`.
- **Run hygiene** (found during this work): a harness Chrome whose node was killed by a time
  cap lived on outside the GPU lock and skewed later runs. The harnesses now run Chrome in a
  process group of their own and kill it on every exit path; the gate gives each run its own
  profile folder, kills that run's browser by its path after the job, sweeps stale harness
  browsers before each run, and records other headless Chromes seen during each run (a row
  with any is invalid: `contaminated`). Every number in this note comes from runs after that
  fix, with none seen.

## What remains, and why

**The late moments today** (after build, frame-locked, every step timed;
`out/chrome-peak/after-rows`):

| Row | Simulated window | Steps | Median | p99 | Max | Stepping there |
|---|---|---:|---:|---:|---:|---|
| `lab20-late` | 25.0–30.0 s | 300 | 30.25 ms | 32.93 | 36.44 | 127 s to reach 25 s, 18 s to record |
| `lab32-late` | 15.0–20.0 s | 300 | 54.03 | 59.23 | 60.17 | 80 s, 30 s |

Natively the 20-car mountain has 270–300 ms steps from t ≈ 25 s (`claude/mountain20-spikes`
is fixing the cause); in Chrome's frame-locked run of this branch none appeared between 25 and
30 s. The frame-locked run follows the same simulated inputs as the real-time page but takes
its readbacks at fixed steps, so a moment that depends on readback timing can differ.

**Every row, configuration verified from the World** (after build, `out/chrome-peak/after-rows`
and the runs above): self-collision on for every car of every row (authored sedan 306 nodes,
608 triangles; generated sedan 426 nodes, 574 triangles); surface contact off; vehicle sleep
off; rigid sleep on except `ring-sedan` (off by its query); bit-exact off. `ring-sedan`
(every brick awake) still ends with `capacity overflow (flags 0x100)` at step 925, as in the
2026-11-30 baseline.

**What remains, and why:**

1. **Physics at the start (b)** is the first-load peak of every row: the ring's settling
   (10–15 ms rigid steps for its first 2–3 s), the lab's first contacts (27 ms at 8 cars,
   40 ms at 20, against later medians of 13.6 and 26), the derby's first impacts. These are
   the same costs as the rows' later peaks; they need the solver work other sessions own (or,
   for the ring, a pre-settled state: proposed above, needs a World file format).
2. **The ring's 0.55 s step** is fixed (above); the solve loop's gate can still read an old
   awake count in the browser later in a run (not seen; a follow-up).
3. **A visitor without the system's Metal cache** pays the full compiles; the warm-up now
   pays them on Chrome's compile threads before the first step instead of on the GPU
   process's main thread inside the first steps. Not measured (it needs the machine's Metal
   cache cleared, which would slow every other session).
4. **The warm set for the World's kernels** is every kernel in no feature group (128), of
   which 76–92 were used in 28 s; narrowing it needs the rigid planner to list what a World
   can dispatch (the rigid solver's code: a follow-up for its owners).
5. **Steady-state cost**: every row still fails 8 ms on its median except the ring as shipped
   (6.2–7.1 ms median, max 7.8–10.2 ms over six runs: on the line).

## Device loss on the ring with the self split on (2026-12-01/02)

**Verdict: the two device losses were not the self split's synchronous pipeline creation, and
the evidence does not blame the self split at all; each started seconds after another job's
replay of a stale fixture (`cars2_side`, a one-car state offered to a two-car run) was killed
at its GPU-lock limit, leaving its kernel running on Metal.** Every ring run after about 22:50
that night is invalid. The fixes made: a host-side layout check that refuses such a fixture
before any GPU write, and a guard that turns a cold synchronous creation after the first step
into an error. The self split's default stays off until the Chrome rows are re-run on a clear
GPU (the table below).

**What was seen.** On `f1d3` (self split on by default) the ring's `ring-sedan-sleep` and
`ring-gen-sleep` rows ran clean at 22:46 and 22:49, lost the device at 22:59 and 23:16 ("A
valid external Instance reference no longer exists", at sim 10.98 s and 6.83 s), and never
finished loading at 23:27 and 23:42.

**The pipeline log rules out the creation** (`out/chrome-peak/fu-ring-*/…/peaklog.json`,
`pipeLog`). All four runs, clean and lost, have the same sequence after the first step: the
deferred self-split modules' async compiles start at t = 0.09 s and finish by 0.37 s (warm
Metal cache, 0.24 s), the host marks them compiled, and the synchronous creations of
`explicit_beams_selfsplit_{step,walk,pairs}_wide` follow at 0.42 s and take 0.0–0.2 ms each:
cache hits of descriptors already compiled. The readiness gate held. Nothing was created
after 0.42 s. The losses came 7–11 s later.

**What the loss looked like.** In both lost runs the step timestamps stop at about the car's
impact, the page's `requestAnimationFrame` stops for 4,966 ms, and then the device is lost.
Chrome's crash dumps for those minutes (`Crashpad/completed`, GPU process, the ring's URL)
carry `dawn-error: [Device] is lost. While calling [Device].CreateBuffer`: Metal lost the GPU
process's whole device, the shape of a GPU that stopped completing work, not of the GPU
watchdog killing a compile.

**What was on the GPU then** (the hoist session's own logs, `agent-a3b92…/engine/out`):
- `mac_job2.sh`: `fast-check.sh hoist` over that session's fixtures: `cars20_t7` panicked on
  the host (the old layout assert), `cars2_headon` passed, and `cars2_side` was killed at its
  300 s limit; the log holding that kill was written at 22:58:27. The sedan run started
  about 22:58:30 and lost its device at 22:59:02.
- `mac_job3.sh`: `fast-check hoist cars2_side`, killed at its 600 s limit; its log was written
  at 23:15:28. The generated car's run lost its device at 23:15:55.
- `mac_side.sh` (23:33): `side.fx` with `--cars 2`, killed at 150 s; the two loads that never
  finished and a later one (23:58) followed. At 00:08 a `levels_once_offsets_gpu` test sat
  12 minutes in `Device::poll` and the next job its whole 120 s limit: the GPU itself stayed
  degraded.
On Metal, killing a process does not abort the kernel it left on the GPU. The gate's check for
other GPU users lists processes, and those were dead. (`ioreg`'s "Device Utilization %" was
tried as an idle signal: on this machine it reads 100 with nothing of ours running, so it is
not one.)

**Why the stale fixture reached the GPU.** `side.fx` holds one car; it was replayed with
`--cars 2`. `vehicle_lab --from-fixture` accepted a fixture of at most the run's car count,
and `snapshot_from_bytes` accepted any buffer no longer than this build's (meant for the
indirect arguments alone): a one-car state fits inside two-car buffers, so it was copied in
and the kernels ran on records at the wrong offsets. Now (`explicit_snapshot_check.rs`,
`snapshot_layout_error_for`, a pure host function with its test): every state buffer must be
exactly this fleet's size, only the indirect arguments may be shorter, the buffer count must
match and every word must be accounted for; `vehicle_lab` (and so fast-check and the scenario
matrix) checks the car count (equal) and the layout before it writes the fixture's labels,
retired nodes or state; every other loader goes through `snapshot_from_bytes`, which panics on
the host before creating a buffer. Portable fixtures (`explicit_replay`, CUDA) carry their
layout, version and every binding's length, and are unchanged.

**When a lone car on the ring takes the self split** (task 1, from the code). A World car is
added with the rigid coupling on, and `set_coupling_on(true)` turns its wide passes off: every
frame is the per-vehicle frame kernel (`Kernel::Frame`). `schedule::self_split_on` then takes
the self-split frame (step, walk, pairs: `explicit_beams_selfsplit_{step,walk,pairs}{tag}`)
whenever the self split is on, there is no vehicle contact (one car: never), no surface
contact (the ring ships with it off), and the three modules are ready; wheels seeing bodies
and vehicle or rigid sleep do not change it (they decide fused aux work, which only the wide
passes have, and the awake-indexed dispatch). So the ring's car takes it from the first frame
after its modules compile, for the whole run, and the ring's old warm-up comment ("a lone car
on the wide passes never takes the split") was wrong; it is corrected in `ring_drive.rs`. On
the ring page (`ahead_reachable(specs, false)`) those modules stay deferred: compiled in the
background once the page steps, the frames gated on `pipeline_ready` meanwhile, running the
frame kernel (the same results bit for bit). Warming them ahead would add the step module's
cold compile (about 30 s predicted) to the load for a car that gains little from it (car
`explicit_frame` median on the ring: 4.45 ms split, 3.9–4.8 unsplit), so they stay deferred.

Every way a deferred module could be created synchronously after the first step: the frame
kinds' gates (`self_split_on`, `self_split_vv_on`, `group_split_on`, `wide_list_on`,
`fleet_flags`' front and levels, `group_entries_apart`, the surface pipes, edge contact) all
ask `Switches::ready`, which the browser host wires to `pipeline_ready`; the pipelines are made
lazily (`OnceLock`) when a frame first takes a path, so a path is only taken once its modules'
async compiles have finished, and the creation is then a cache hit. Several cars: without
contact a fleet's specs hold only the contact self-split set (`self_split_modules(…, vv =
true)`), so a several-car page never takes the solo self split (its modules are never marked)
rather than creating them cold; with contact the vv set and the split groups' modules are
gated the same way. No hole was found; the guard makes one loud if a later change opens it.

**The guard.** `engine_webgpu::note_pipeline_creation`, called from `explicit_shader_module`
(every explicit pipeline's module): on a gated host after the first step, a creation of a
registered spec's module whose async compile has not finished panics in debug builds and is
counted in release (`cold_pipeline_creations`). The pages report the count in
`runConfig.coldPipelines`; the peak gate prints it in "Pipelines created after the first step"
(the other synchronous creations listed there are cache hits) and marks a row with any cold
creation invalid.

**Also found while waiting** (the harness): a load that does not start within its limit now
reports the page's text and its last pipelines with their durations (`profile-webgpu.mjs`), so
a stuck load says whether it was compiling.

**Timeline** (local time, 2026-12-01; Chrome GPU-process dumps from `Crashpad/completed`):

| Time | Ring run (f1d3, self split on) | Other GPU work just before |
|---|---|---|
| 22:46 | `ring-sedan-sleep` 1: clean (median 6.75, p90 7.18, max 8.36 ms) | none killed |
| 22:49 | `ring-gen-sleep` 1: clean (7.38, 8.13, 10.48 ms) | `cars20_t7` replay: a host-side panic (no kernel) |
| 22:58:27 | | `fast-check hoist`'s `cars2_side` replay killed at its 300 s limit |
| 22:59:02 | `ring-sedan-sleep` 2: device lost at sim 10.98 s; GPU-process dump, `[Device] is lost` | |
| 23:15:28 | | `fast-check hoist cars2_side` killed at its 600 s limit |
| 23:15:55 | `ring-gen-sleep` 2: device lost at sim 6.83 s; GPU-process dump, `[Device] is lost` | |
| 23:18–23:20 | (the owner's own Chrome: three GPU-process dumps, the watchdog during GPU init) | |
| 23:27, 23:42 | runs 3: never finished loading | `side.fx --cars 2` replays (from 23:33, killed at 150 s) |
| 23:58 | a re-run (this session): never started | |
| 00:08 | | `levels_once_offsets_gpu` 12 min in `Device::poll`; the next job its whole 120 s limit; at 00:14 `explicit_loop_cap`'s first test did not finish: the GPU stays wedged until a reboot |

**What now prevents a repeat.** A stale fixture fails on the host with the buffer and sizes
named (`… buffer 0 is 52608 bytes, this fleet's is …: remake the fixture`) before anything of
it reaches the GPU, so no replay of another layout can leave a runaway kernel. A schedule that
creates a deferred module cold after the first step fails a debug build and invalidates a gate
row. Neither can see a GPU already wedged by a kernel some earlier, killed process left: until
there is a reliable idle signal (the utilisation counter is not one here), read the lock
holders' logs before trusting a run that loses its device.

**Runs still owed** (once the GPU is back; one scenario per lock hold, from `engine/`; frozen
sites under `out/sites/`: `head-f1d3` the self split on at f1d300e01, `head-4060` off at
4060a92af, `head-on` this branch with the default turned back on, `out/logs/self-split-on.patch`):

```
SITE=$PWD/../out/sites/head-4060 tools/webgpu-profile/peak-gate.sh --tag dl-off-sedan ring-sedan-sleep
SITE=$PWD/../out/sites/head-4060 tools/webgpu-profile/peak-gate.sh --tag dl-off-gen ring-gen-sleep
SITE=$PWD/../out/sites/head-on tools/webgpu-profile/peak-gate.sh --tag dl-on-sedan --repeat 2 ring-sedan-sleep
SITE=$PWD/../out/sites/head-on tools/webgpu-profile/peak-gate.sh --tag dl-on-gen --repeat 2 ring-gen-sleep
SITE=$PWD/../out/sites/head-on EXTRA_QUERY=n=2 tools/webgpu-profile/peak-gate.sh --tag dl-on-two ring-gen-sleep
```

Each to report median / p90 / p99 / max, the car's `explicit_frame` median, the rigid
(`step`) median, slow or fast (p90 near 9.5 ms with hundreds of steps over 8, or not), the
cold count (must be 0) and any device loss with its time against the impact
(`out/logs/dl-summ.py TAG` prints all of it). Of the earlier clean runs, the self split on
(f1d3) and off (da01, `wl-on-*`) give the car's `explicit_frame` median 4.45 (sedan) and 5.33
(gen) on, 3.9–4.8 (sedan) off; slow runs (p90 9.4, 280 steps over 8: `wl-on-3`) occur with the
split off too, and in that run the step's rigid and car medians match the fast runs'
(rigid 2.07 against 1.97–2.03, car 4.66 against 3.94–4.77), so the slow group's excess is in
the tail, not in either median. Then the default goes back on (the patch above), with
`cargo test -p engine-exec --lib` and the World's `explicit_vehicles` suite on the Mac.
