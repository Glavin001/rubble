# Profiling WebGPU: where a browser frame's milliseconds go

Use the Vehicle Kit midsize sedan for current vehicle rows. Measurements under the old procedural and authored names below remain historical controls. Rebuild each fixture before comparing results.

One command answers "where does every millisecond of a browser frame go": the host WASM
(Rust), the page's JS, submit, the GPU per step and per phase, each kernel alone, readback
and drawing. The same Rust runs natively on wgpu-on-Metal, so a browser number has a native
twin. This page is the how-to, the baseline numbers from an M3 Max, and the ranked list of
lossless optimisation opportunities they point to.

Sibling: `docs/profiling-metal.md` (the `metal-profiling` session: engine-metal, Xcode and
Instruments). This page covers `engine-webgpu` (wgpu, browser and native), the WASM
bindings and the pages.

## Baseline (M3 Max, 2026-11-22)

`main` at d5a1d480 plus this branch. Release builds. Chrome is the system Chrome,
headless, visible, rAF 60 Hz, `crossOriginIsolated`. Runs are in `out/webgpu-profile/`
(`tools/webgpu-profile/baseline.sh`).

| Run | GPU per step | Host per frame | Notes |
|---|---|---|---|
| Ring110k, browser (`b-ring`, sedan, `sleep=0`) | 14.8 ms (rigid 11.6, car frame 2.5, coupling plan 0.56) | JS 3.0 ms, of which `world.poll` 2.37 | GPU-bound at 60 Hz |
| Ring110k, native wgpu (`n-ring110k`, no car) | 13.28 ms (replay whole step 13.19) | — | 110,440 awake |
| 8-car lab, browser (`b-lab8`, mountain, ledges) | 16.3 ms (car frame 15.5, rigid 0.31) | JS 0.57 ms | GPU-bound: the vehicle frame |
| 8-car lab, native wgpu (`n-lab8`) | 15.8 ms | — | rigid replay whole step 0.55 ms |

**Ring110k by kernel** (native replay at step 60, in-sequence medians, 13.19 ms whole step):

| Kernel | Dispatches | ms | Share |
|---|---|---|---|
| `solve_primal_color_compact` | 40 | 6.20 | 47 % |
| `solve_dual_compact` | 4 | 1.89 | 14 % |
| `narrowphase_fresh_copy_persistent` | 1 | 1.45 | 11 % |
| `persist_list_copy_persistent` | 1 | 0.94 | 7 % |
| `broadphase_query` | 1 | 0.81 | 6 % |
| `solve_primal_sparse_compact` | 4 (4 workgroups each) | 0.59 | 4.5 % |
| `narrowphase_defer_copy_persistent` | 1 | 0.55 | 4 % |
| everything else (40 dispatches) | | ~1.3 | ~10 % |

### Re-run 2026-11-30 (`main` e7741257 plus this branch)

| Run | 2026-11-22 | 2026-11-30 |
|---|---|---|
| Ring110k, native wgpu, replay whole step | 13.19 ms | 12.44 ms (primal colour solve still 47 %) |
| Ring110k, Chrome, GPU per step | 14.8 ms | 14.7 ms; `world.poll` still 2.35 of 3.0 ms JS a frame |
| 8-car lab, native wgpu, GPU per step | 15.8 ms | 15.2 ms (vehicle frame 12.9 ms; one 443 ms step at t 7.9 s) |
| 8-car lab, Chrome, GPU per step | 16.3 ms | 14.8 ms (vehicle frame 14.3 ms) |

### The same vehicle states on three backends (2026-11-30)

`tools/scenario-matrix/run.sh` with `PROFILE_SPLIT=1` replays one saved state per row, so
these are the same work on each backend (rows `drive`, `pile8`, `bricks`; generated sedan,
bit-exact on). GPU ms per 60 Hz frame (34 solver steps):

| Row | Mac (wgpu on Metal) | CUDA (Modal T4) | Where the time goes |
|---|---|---|---|
| drive: one car, flat, 60 km/h | 3.34 | 3.89 | Mac: one wide kernel, 175 dispatches a frame. CUDA: self-collision list 26 %, wide step 17 %, self pairs 14 % |
| bricks: one car into 60 bricks | 3.79 | 4.45 | the same shape as drive |
| pile8: 8 cars piling up | 13.64 | 21.57 | **the cars' own step dominates on both**: Mac `explicit self step` 42 % (each car's whole step in the self-collision split mode, not the self-collision tests), self-collision tests 24 % (members' hits, pairs, walk), car-against-car tests 19 %; CUDA `selfsplit_member_vv` (the same car step) 58 % (12.6 ms) |

How to run it: `--make ROW`, then `matrix.py --make-portable ROW` (without the GPU-lock
wrapper: `vehicle_lab` takes the lock itself), then `PROFILE_SPLIT=1 run.sh --cuda perf=0
ROW` (Modal, about 6 minutes with the local nvcc build and $0.0015) and `PROFILE_SPLIT=1
run.sh perf=0 ROW` (Mac). Both use the stock Vehicle Kit midsize sedan. From `engine/` run
`cargo run --release -p engine-softbody-lab --example vehicle_gen_rig -- kit_midsize --out "$PWD/out/gen/kit_midsize_new"`.

Leads from this table:
- **Self-collision is the pile-up's cost on every backend** (55–60 % of the frame). It is
  the first place to look for the 100-car derby.
- **One car costs 3.3–3.9 ms a frame here**, against 0.68 ms for `metal_profile`'s
  procedural car (367 nodes, no self-collision). The generated sedan is larger (548 nodes,
  4,251 beams) and runs self-collision every step. Compare like for like before reading
  this as a backend gap.

## Opportunities (ranked by evidence, none adopted)

These are leads with their evidence. Each still needs a shader-profiler capture to name its
limiter, and the scenario matrix to admit any change.

1. **The primal colour solve is half the rigid step**: 6.2 ms of 13.2 on ring110k, in 40
   dispatches (about 10 colours × 4 iterations). It is the same picture on native Metal at
   9k–32k bodies (42–57 %, `profiling-metal.md`). Each dispatch writes at 4–10 GB/s, far
   below the memory system, so it is likely latency-, barrier- or occupancy-bound rather
   than bandwidth-bound. Next step: a capture of the colour passes for limiter and occupancy.
2. **`world.poll` takes 2.4 ms per browser frame on the ring** (80 % of the frame's JS),
   against 0.03 ms on the 8-car lab. `world.poll.device` is 0, so it is host work that grows
   with body count, not a GPU wait. Split and fixed 2026-12-01
   (`docs/measurements/world-poll-cost.md`): it is the host turning 110k pose records into move
   events the page never reads; the page now asks for none (JS 2.8 to 2.0-2.3 ms a frame). The
   `capacity overflow (flags 0x100)` is the warm-start hash running out of slots, sized from
   contacts rather than manifolds (same document).
3. **`solve_primal_sparse_compact` runs 4 workgroups on a 40-core GPU**: 0.15 ms per
   iteration, 0.6 ms per step. This is a near-serial tail of the colouring.
4. **Empty and tiny dispatches in small rigid steps.** On the 8-car lab's rigid step (0.55
   ms), the isolated work sums to 0.16 ms while in sequence it takes 0.51 ms. 42 dispatches
   had zero workgroups and still cost a launch and a barrier each.
5. **Chrome's GPU process** (Chrome trace, 2026-11-19): wire decode about 1.9 ms per ring
   step, `Queue::Submit` 30 ms/s, presentation blocked 255 ms/s behind queued compute, and
   one Tint → MSL compile (18 ms) in the middle of the run (a stutter: warm the pipelines).
6. **The vehicle frame dominates vehicle scenes** (15.5 of 16.3 ms for 8 cars on the
   mountain). The explicit plan is timed per segment by `timing=phases`. The rigid replay
   does not cover it.


## The tools

| Tool | What it answers | Where |
|---|---|---|
| Plan labels | Captures (Chrome GPU traces, Xcode, Instruments) name every pass `step:<phase>` and every dispatch `phase/kernel` | `WgpuSim::set_debug_labels`, `RUBBLE_GPU_LABELS=1`, the panel's *labels* box, harness `--labels` |
| Host spans | The host's own time per frame: `world.step` and its parts, `sim.encode_dispatches`, `world.poll` | `engine_webgpu::host_profile`; `RUBBLE_HOST_PROFILE=1` natively, `setHostProfile` in the browser |
| GPU per step / phase | The step's GPU time from timestamps (World `gpuTiming` `step` or `phases`) | existing; read by the panel and the harness |
| Kernel replay | Every dispatch of one step timed **alone**, from its own real input, plus the whole step in three shapes from the same state | `WgpuSim::kernel_replay`; the panel's *Kernel replay* button; harness `--replay N`; native `RUBBLE_KERNEL_REPLAY_AT=N` |
| Browser harness | Headless Chrome on this machine's GPU: visibility and rAF asserted, spans, GPU times, CDP trace, replay → `summary.json`, `table.txt`, `trace.json` | `tools/webgpu-profile/run.sh` |
| Profiler panel | The same breakdown live on the page (a UI toggle, never a URL flag) | `profiler.mjs`, the *Profiler* button on `vehicle-lab.html` (next to *Copy perf report*) and `brick-ring-drive.html` (in the controls) |
| Diff | Before/after of two runs, with the scenario matrix's noise threshold; a verdict | `tools/webgpu-profile/diff.mjs` |
| Baseline | The scenario set below, browser and native, under one GPU-lock acquisition | `tools/webgpu-profile/baseline.sh` |

### The Chrome peak gate

The goal is the **peak** physics step at most 8 ms (120 FPS) in WebGPU in Chrome. Medians
hide the spikes a player feels, and nothing else reports a per-scenario maximum.

```bash
cd engine && tools/webgpu-profile/peak-gate.sh [--tag TAG] [--compare OLD_TAG] [--repeat N] [--warm-cache] [SCENARIO...]
```

It runs a fixed scenario list through the browser harness above (headless system Chrome,
cross-origin isolated, visible, rAF asserted). Each scenario, with its repeats, runs under
**one hold** of the GPU lock (`gpu-run.sh`), so other sessions' jobs get the GPU between
scenarios (a hold stays near ten minutes); each run has its own alarm (300 s; 600 s for a
frame-locked late row) and the wait for the lock is bounded apart (`LOCK_WAIT`, 3600 s). The
report is written once at the end.
It writes `out/chrome-peak/TAG/summary.json` and `table.md` (plus each run's harness output).
`WARM`, `SECS` and `BUDGET` set the first-load window (8 s), the measured window (20 s) and
the budget (8 ms); `SITE` serves another copy of the page folder (a second build measured
while this tree rebuilds).

- **`--repeat N`** runs each scenario N times (folders `NAME`, `NAME.r2`, …) and adds a
  table of the spread: each run's median and max, the median of the maxes, steps over, and
  the first-load peak per run. A single run's max is noisy; judge the verdict over three.
- **`--warm-cache`** keeps one Chrome profile per tag, so loads after the first hit Chrome's
  shader cache (the default is a fresh profile each run: a cold load).
- **Configuration from the page, not the URL.** Each row prints what its World ran
  (`WebWorld.runConfig`): the car (nodes, beams and a structural fingerprint; rows that
  declare one car must run one fingerprint, else `CAR MISMATCH`), per car the
  self-collision candidates (nodes) and triangles,
  surface contact, vehicle sleep, rigid sleep, bit-exact and the perf flags. A row whose
  cars have no self-collision is `FAIL: SELF-COLLISION OFF` and the gate exits 4: the
  target holds with self-collision on (AGENTS.md).
- **Pipelines created after the first step** (`pipeline-log.js`, preloaded into every run):
  the synchronous creations after the simulation's first step (each compiles on Chrome's
  GPU-process main thread) and the async compiles still in flight. The page's warm-up
  (`first-load-peaks.md`) should leave this at 0 synchronous.
- **The first-load window's worst 20 steps** and what each paid for: its simulated time,
  the frame that took it (steps that frame: catch-up), its host ms, synchronous pipelines
  in its frame, async compiles in flight, and the phases over their later median.
- **Late rows** (`lab20-late`, `lab32-late`; only when named or with `LATE=1`): the harness's
  `--locked FROM,TO` opens the page frame-locked (`record=1`: one 1/60 s frame a call, each
  step's readback awaited), steps it unrecorded to FROM s of simulated time, then times
  every step to TO s. A real-time run never gets there inside its window (a 28 s window
  reaches about 11 s of simulated time at 20 cars).

| Scenario | Page and query | Car |
|---|---|---|
| `ring-kit`, `ring-kit-sleep` | `brick-ring-drive.html?car=kit_midsize&auto=1&timing=step` (add `sleep=0` for the first row) | Kit midsize |
| `lab8-kit`, `lab20-kit`, `lab32-kit` | `vehicle-lab.html?mode=mountain&terrain=ledges&car=kit_midsize&cars=N` | Kit midsize |
| `derby8-kit`, `derby32-kit` | `vehicle-lab.html?mode=derby&car=kit_midsize&derbyCars=N` | Kit midsize |
| `lab20-late`, `lab32-late` | Mountain at 25–30 s and 15–20 s respectively | Kit midsize |
| `ring-sedan`, `ring-sedan-sleep`, `lab8-sedan` | Explicit legacy controls with `car=sedan` | Hand-authored sedan |

How it measures: `profile-webgpu.mjs --peak` starts the profiler the moment the page is
ready (no warm-up sleep) and `profiler.mjs` `recording()` returns every timed step
(`t`, `step`, GPU ms, per-segment ms) and every frame (JS ms, its top spans), unbounded by
the panel's 600-frame window. `peak-report.mjs` splits it at `WARM` seconds: steps before
are the **first-load peak** (pipeline compiles, first frames: reported, kept out of the
verdict, never dropped), the rest are the measured steps. Per scenario it reports median,
p90, p99, max, steps over 8 ms, the worst step's time and phase split (with each phase's
median beside it), the five worst steps, JS ms per frame (median, max, the worst frame's
spans, the top span) and a verdict: `PASS` (max at most 8 ms), `FAIL: peak only` (p99 fine),
`FAIL: p99`, `FAIL: median`, or `invalid` (not cross-origin isolated, not visible, 100 steps
or fewer, page errors, statistics out of order). `--compare OLD_TAG` adds a before/now table.

**Every picture timed.** The lab and the ring time the drawing's passes on the GPU: the skin,
the shadow map and the picture. Their "Time the drawing" control (URL `drawTimer`) has three
settings:
- `all`: every picture, with four query sets. This is the default and the gate's measurement.
- `one`: only while no reading is out. This was the lab before 2026-12-02, and it leaves about
  every other picture untimed.
- `off`: never, as on a player's page.

The configuration table prints the setting each row ran, and "The step against the drawing"
sets the steps against the timed pictures on the GPU clock (the window test).

**Why the gate times every picture.** With a picture untimed, the next frame's first rigid
`step` takes in part of that picture. Rigid steps over 2 ms after the 8 s first-load window
(2026-12-02, M3 Max, one run each):

| Run | Drawing timed | lab8-gen | lab20-gen | derby8-gen |
|---|---|---:|---:|---:|
| `spikes-main-ctl` | main's pages (`one`) | 27 of 1,137 | 79 of 579 | 14 of 1,360 |
| `fence-off` | `all` | 0 of 998 | 0 | 0 |
| `timer-all` | `all` | 0 of 653 (max 0.35 ms) | 0 of 312 (max 0.35 ms) | — |
| `timer-one` | `one` | 1 of 842 (p99 1.41, max 2.20) | 34 of 399 (p99 3.80, max 3.93) | — |
| `timer-off` | `off` | 2 of 971 (max 3.27) | 45 of 457 (max 3.97) | — |

These counts are a frame's first steps. Later steps of a frame never went over: 0 of 26 to 125
per run, and 0 of 1,543 on `main-061d29a`. With every picture timed, the rigid step is the same
for first and later steps (max 0.35 ms, its median 0.3 ms). Natively (wgpu on Metal,
`vehicle_lab --measure mountain-perf`, 8 cars) it never spikes either (max 0.77 ms).

On Apple GPUs a pass's begin tick can be taken before the GPU really starts it ("Timestamps on
Apple GPUs"). After an untimed picture, the next frame's first rigid pass is stamped while that
picture is still finishing. Where the window test can decide this (`timer-one`, lab8), the
spiking step still fits between the pictures around it. So the GPU does no extra work: the
picture's time is charged to `step`.

The limit, stated plainly: a player's page times nothing, and with `drawTimer=off` the same
spikes appear in `step`. So timing every picture does not make a player's frame faster. Its
total GPU time is the same; only the split between drawing and step is right. The gate's
`step` is the physics step's own work. The drawing's cost is reported apart ("Drawing GPU ms"
in "The step against the drawing").

Lab-row `step` peaks from runs with the pages before 2026-12-02 overstate the step by up to
about 4–10 ms on first steps. All these runs were on a loaded machine (load 20–30), so their
absolute ms are directional. The evidence is the first-step/later-step asymmetry and its
dependence on the drawing timer.

`draw=0` (the "draw the picture" control on both pages) draws nothing while the World steps.
The readbacks are kept, so the physics and its inputs are the same: the ring with it had the
same impact time (6.7414 s) and final car. It measures the World alone on the GPU.

The rAF assertion differs from a normal run: `--peak` refuses a page that is hidden or
under 5 Hz (throttled, about 1 Hz) but measures a visible page that is merely slow (a
32-car scene runs rAF at 17 to 30 Hz because it is GPU-bound), and the table prints the rAF
rate. A page error (for example `capacity overflow (flags 0x100)`) is shown beside the
verdict, not hidden.

First run (2026-12-01, M3 Max, Chrome, release web build, `--tag 20261201-release2`, GPU ms
per step after an 8 s first-load window, 20 s measured):

| Scenario (car) | Steps | Median | p99 | Max | Worst step |
|---|---:|---:|---:|---:|---|
| `ring-sedan` (authored) | 467 | 17.20 | 18.27 | 18.61 | rigid `step` 12.57 of it; a `capacity overflow (flags 0x100)` page error at step 924 |
| `lab8-sedan` (authored) | 826 | 14.63 | 17.24 | 18.12 | `explicit_frame` 16.21 |
| `lab8-gen` (generated) | 910 | 13.65 | 18.83 | 20.10 | `explicit_frame` 19.01 |
| `lab20-gen` | 453 | 25.99 | 47.43 | 50.35 | `explicit_frame` 47.01 |
| `lab32-gen` | 330 | 33.61 | 64.94 | 67.85 | `explicit_frame` 64.74 |
| `derby8-gen` | 812 | 16.42 | 22.01 | 22.94 | `explicit_frame` 21.95 |
| `derby32-gen` | 392 | 27.87 | 33.65 | 34.86 | `explicit_frame` 30.43 |

Every row fails the 8 ms gate on its median, so the peak is not the first problem yet. The
vehicle frame (`explicit_frame`) is the worst step's cost in every vehicle row. Two runs of
the same page differ in their worst step (`lab8-sedan` 24.78 then 18.12 ms): one outlier
spike, so judge the peak over repeated runs. `timing=step` does not split `explicit_frame`;
use `timing=phases` for that.

Limits to know: a step's GPU time arrives when the page polls, so its time index is the
frame that received it (a frame or two late). `timing=step` times the whole step as passes
per phase group; the phase split is whatever segments the World reports in that mode.
The following historical ring runs used the hand-authored sedan.

**The ring as it ships (`ring-sedan-sleep`, sleep on), 2026-12-01.** Eight runs on two
builds, GPU ms per step:

| Runs | Median | Max | Steps over 8 ms |
|---|---|---|---|
| Three, earlier in the day | 6.20–6.35 | 7.83–7.96 | 0 |
| Five, hours later (two builds, same spread on both) | 6.23–7.07 | 7.78–8.49 | 0, 0, 2, 5, 6 |

- The row sits on the line: some runs pass and some fail by a few steps. Other sessions' GPU
  jobs were queued on the machine during all eight (the gate holds the GPU lock while it
  runs, but the machine was busy), so a run on an idle machine is still owed.
- What moves is the car's frame (its median was 3.96–4.77 ms on one build); the rigid step
  held at 1.99–2.04 ms.
- So judge this row over at least three runs on a GPU nothing else is using, and compare two
  builds back to back, never against a number from another hour.
- `ring-sedan` forces every brick awake (`sleep=0`): 17 ms median. It is the worst case, not
  the page a visitor runs.

### Build

```bash
cd engine
cargo run --release -p engine-webgpu --no-default-features --bin wgsl_export
wasm-pack build crates/engine-world-wasm --release --target web --out-dir ../engine-webgpu/generated/world-wasm --no-typescript
cargo build --release -p engine-world-lab --example vehicle_lab --example brick_ring_drive_probe
cargo test --release -p engine-world --test kernel_replay --no-run
```

### One browser run

```bash
engine/tools/webgpu-profile/run.sh --page vehicle-lab.html --query 'mode=mountain&car=sedan&res=low&cars=8&terrain=ledges&timing=step' --name lab8 --replay 15
```

It takes the machine's GPU lock (`gpu-run.sh`: the flock `~/.rubble/gpu.lock` through
`scripts/with-gpu-lock.py`, which every session's GPU jobs queue on, and which kills the
whole process group after the limit), starts the system Chrome headless with unquantised
timestamps (`--enable-webgpu-developer-features`, Dawn's `timestamp_quantization` off,
`allow_unsafe_apis`; none of these changes the page's work), opens the page, and:

1. **asserts** the page is `visible` with rAF at 30 Hz or more (a hidden or throttled page
   runs rAF at about 1 Hz and every number would be wrong);
2. lets it run `--warm` seconds, then records `--secs` seconds of frames: the rAF
   callbacks' JS, the Rust host spans (also as `performance.measure`, so the trace shows
   them under User Timing), the page's named spans (`page.draw`) and the steps' GPU times;
3. records the last `--trace` seconds as a Chrome trace (CDP `Tracing`: `gpu`, `dawn`,
   `v8`, `blink.user_timing`, `toplevel`, `devtools.timeline` and the disabled-by-default
   Dawn and timeline categories) and tabulates each process's busiest threads;
4. with `--replay N`, holds the page's frame loop and runs the kernel replay;
5. writes `out/webgpu-profile/<name>/summary.json` (every number), `table.txt` and
   `trace.json` (open it in `ui.perfetto.dev` or `chrome://tracing`).

Options: `--page`, `--query`, `--name`, `--secs` (10), `--warm` (5), `--trace` (3; 0 off),
`--replay` (0 off), `--labels`, `--size WxH`, `--out`, `--startLimit`.

The harness is the repo's raw-CDP pattern (as `vehicle-lab-record.mjs`) on the system
Chrome, not Playwright's bundled Chromium: the bundled build's headless WebGPU is not this
machine's Metal GPU path, and the numbers must be the ones a user's Chrome gives.

### JSPI and double counting

The World's host work runs inside wasm exports. Some waits (a blocking readback, the kernel
replay) suspend the wasm stack to the event loop through JSPI (`engine-gpu-wait`). A span
that suspended includes event-loop time that is not its own work: the span records the
number of suspensions (`engine_gpu_wait::YIELDS` across it) and the profiler files it under
`<name> (suspended)` and `suspended in GPU waits`, never inside the frame's JS. The old
`stress_phases()` double counted for exactly this reason. In the real-time loops measured
here no step or poll suspends (they never wait), so the suspended rows are empty.

### Kernel replay

`WgpuSim::kernel_replay(KernelReplayOptions { reps, .. })`, between steps, outside the
simulation loop:

1. copies every buffer of the step aside (the state to restore at the end);
2. makes the next step's host writes and plan exactly as `step_encode` would, and copies the
   state again (the step's input);
3. from that input, `reps` times each: the whole plan in **one pass** (the shipped shape), a
   **pass per phase** (`GpuTiming::Phases`' shape), a **pass per dispatch** in plan order;
4. **isolated**: for each dispatch `k`, the buffers it binds are restored to the state just
   before it and it runs alone in a timed pass, `reps` times; its last run's output becomes
   dispatch `k + 1`'s input, so each kernel sees exactly the input the real step gives it,
   indirect workgroup counts included (read back as they were before it ran);
5. an **empty pass** (a one-workgroup no-op), the floor every single-pass time includes;
6. restores every buffer. No host bookkeeping moved; the next real step runs as if the
   replay never happened. `tests/kernel_replay.rs` checks this: every buffer's digest
   before and after is the same.

Every timed pass runs alone in its own submission after the restore has finished (see
*Timestamps on Apple GPUs* below). The report: per dispatch its phase, kernel, workgroups,
isolated median/p90/min, in-sequence time, share of the whole step; and the step's shapes.
It is the rigid step's plan (`rigid_plan`); the explicit vehicles' kernels are already
timed one dispatch per segment by `GpuTiming::Phases` (`explicit_vehicles.rs`).

In the browser the same Rust runs: `WebWorld.kernelReplayRun` is called through
`WebAssembly.promising` (it waits on the GPU with `engine_gpu_wait::until`), with the
page's rAF loop held by `profiler.mjs` so nothing else borrows the World.

### Timestamps on Apple GPUs

Pass timestamps on Metal (wgpu natively, Dawn in Chrome) have three traps. The replay
works around each:

- **A pass's begin tick is taken when Metal starts the pass,** which can be before the work
  encoded ahead of it in the same command buffer has finished. A restore blit followed by a
  timed pass in one submission would charge part of the blit to the kernel. So every restore
  is submitted and waited on alone, and the timed pass follows in a submission of its own.
- **A resolve can read samples before they land,** in the same command buffer and also in a
  later submission that is queued straight behind a long pass. The timed submission is waited
  on before the resolve is encoded. Without that wait, a 13 ms whole-step pass read 0 on most
  reps and `tests/kernel_replay.rs` failed. Earlier reports of the per-phase span (18.7 ms
  against 13.3 ms for the ring) were this race, not real idle time.
- **Some passes write no timestamp at all.** A reused query slot would then keep an older
  pass's tick and stretch every span computed over it. This happened on the ring: a 16.7 ms
  pass-per-phase span over 11.3 ms of passes with no gaps. Slots are never reused (a fresh
  query set when one is full), zero ticks are skipped, and the report counts them as
  `timed passes that wrote no timestamp`. A non-zero count means some rows have fewer
  samples than `reps`.

With timestamps read correctly, splitting a step costs little. On ring110k natively:
13.19 ms in one pass, a 13.86 ms span with a pass per phase (0.01 ms idle between phase
passes), and 15.74 ms with a pass per dispatch. In Chrome: 11.63 / 11.67 / 11.82 ms. Take the
total from the single pass and attribution from the replay's rows.

### Native twin

```bash
cd engine
RUBBLE_HOST_PROFILE=1 RUBBLE_KERNEL_REPLAY_AT=360 RUBBLE_KERNEL_REPLAY_OUT=../out/n-lab8.json \
  tools/webgpu-profile/gpu-run.sh -- target/release/examples/vehicle_lab --mode gpu --measure mountain-perf --cars 8 --terrain ledges --timing step --secs 10
```

`RUBBLE_KERNEL_REPLAY_AT=N` runs the replay once at step `N` (`engine_webgpu::replay::env_hook`,
called by `vehicle_lab --measure mountain-perf` and `brick_ring_drive_probe` between steps),
prints its table and writes the JSON with the host spans' medians.

### Diff

```bash
node engine/tools/webgpu-profile/diff.mjs out/webgpu-profile/A/summary.json out/webgpu-profile/B/summary.json
```

Every median of both runs (frame JS, each host span, GPU step and segments, each replayed
kernel by `phase/kernel#n`), the delta, and `faster` / `slower` / `same` per row with the
scenario matrix's threshold (5 % **and** 0.05 ms). The verdict is `slower` if any row is
slower. `--json` for agents. A lossless change still has to pass the scenario matrix and
the bit-for-bit ladder (`AGENTS.md`); the diff is the evidence of *where* it saved time.
