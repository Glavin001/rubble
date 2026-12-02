# The rigid step with many bodies awake: bounds, what was built, what was not

2026-12-01, branch `claude/rigid-awake-cost` (on `claude/vehicle-architecture` with the
warm-hash fix and the two rigid studies merged). Owner's target: one 1/60 s step at most
8 ms of GPU at its peak in Chrome; scale target 10,000+ active bodies.

## Result

- **Built and on by default: the sleep island gate's quiet rounds** (`gate_quiet_rounds`,
  candidate E/D7; opt-out `ENGINE_GATE=all`, `EngineFeatures::gate_quiet_rounds = false`,
  the ring page's *Sleep gate* control). Lossless: the same flags by construction, proven
  on the same state bit for bit, and `rigid_gate` with it diverges exactly where the
  reference diverges from itself. Small: -0.4 % to -3.5 % of the step on CUDA with sleep on,
  0 to -0.1 ms on WgpuSim (Vulkan T4) at 38-68k awake.
- **Colouring (D) is the only candidate with a large bound, and neither built variant is
  recommended.** The incremental colouring drifts to 14 colours on ring110k where a
  from-scratch colouring of the same graph needs 9 (largest degree first 8, smallest-last
  and DSatur 6). Degree-first priority inside the incremental colouring gives 10 colours and
  -1 to -2.6 % on five scenes (-23 % on Sphere Pile 10k) but **fails `gables_hold`** (3 runs
  of 3). Colouring from scratch passes every hold test, but its extra Jones-Plassmann rounds
  cost more than the colours save on every big scene. Owner decision; recommendation: keep
  the hash order. Both switches were removed before the merge; the removed code is kept as a
  patch, `engine/tools/rigid-awake-cost/colouring-switches.diff` (below), so the measurement
  can be repeated.
- **A, B, C and the rest of E were bounded and stopped.** A (contact rows in place): even
  skipping the reused rows' copy outright (a lossy upper bound) saves 4.4-4.8 % on the brick
  rings and 0.3 % on Box Pile; a store updated in place must still read, refresh and write
  the 64-byte hot row, so it saves at most the 32-byte cold record's share, about a third
  (~1.5 %, ~0.15 ms of Chrome's 10.6). B (Chrome's `narrowphase_fresh`, +0.47 ms): Tint's and
  naga's MSL for the module are alike (158 index clamps each, the same loop guards); no
  construct found that a reshape could remove. C (the primal's code shape for Tint): the
  three `workgroupUniformLoad`s are there, but their bound is about 0.1 ms. The remaining
  bookkeeping passes are 0.04-0.35 ms each on the T4 at 38-68k awake, under the stop line.
- **The 8 ms line with every brick awake is not reached by any lossless change found
  here.** The ring's all-awake rigid step stays near 10.6 ms in Chrome; the remaining lever
  with a millisecond in it is the colour count, which is a results change and needs a
  colouring that is both drift-free and cheap to build.

## Tools added (measurement only; no engine behaviour change)

- **`engine-cuda/examples/rigid_replay.rs`** with `engine-cuda/src/replay_tools.rs`: a scene of
  `engine-scenes` stepped to a moment on `CudaSim`, its bindings and step state saved on the
  device, then the next step replayed from that one input per variant of `StepModes`
  (interleaved rounds): whole-step GPU ms, the bodies' hash after each run, and with
  `--kernels` each launch timed by an event pair. Built and run on Modal, no Mac GPU, no lock:
  ```bash
  engine/tools/modal/gpu_run.sh --build modal --cpus 1 --mem 4 -- -p engine-cuda \
    --example rigid_replay -- --scene "Brick Ring (110k)" --scene "Box Pile (32k)" \
    --warm 120 [--sleep on] --variant off: --variant quiet:gate_quiet_rounds=1 --kernels
  ```
  About 13 s of container (half a cent) for two scenes, two variants, 27 runs each; a Rust
  or kernel edit rebuilds remotely in 1-5 minutes. `gpu_run --variant NAME:ENGINE_X=..`
  gives a variant that needs the switch from step 0 (a different trajectory).
- **`engine-world-lab/examples/rigid_awake_probe.rs`** (WgpuSim through `World`, `ENGINE_*`
  applied): `PROBE_GRAPH=1` reads the CSR the colouring saw and colours the same graph on
  the CPU in other orders (with a primal cost model); `PROBE_AB=off,quiet,..` whole-step
  replays per switch; `RUBBLE_KERNEL_REPLAY_AT=PROBE_AT` the per-kernel table. Runs on the
  Mac or on Modal's Vulkan (`gpu_run.sh --build modal --allow-cold-compile --no-warm -- -p
  engine-world-lab --example rigid_awake_probe`; the rigid kernels compile cold in about a
  minute).
- `rigid_gate` `GATE_ENV=1` applies `ENGINE_*` switches (one build's switch A/B).
- `wgsl_to_msl` (engine-webgpu-lab): `NAGA_CHECKS=1` clamps as wgpu's checked modules.
  Tint's MSL comes from Dawn in Node (`dump_shaders`, the npm `webgpu` package).

**Which host runs what.** `CudaSim` and `MetalSim` share `rigid_plan` with `WgpuSim` but
hard-code the resting-pair carry, no archive and no awake broadphase. With every body awake
there are no sleepers, so for A, C and D the CUDA step runs the same kernels and modes as
the product path (persistent compact contacts, reuse copy, split narrowphase, listed
persist, local repair, split grid, headroom 4/2), except WgpuSim's `awake_body_passes` and
`solve_loop`, neutral all awake. B is a Tint-only question (Chrome on Metal). E is about
WgpuSim's sleep-on passes: measured on WgpuSim (Modal Vulkan); the gate kernel itself is
shared, so CUDA timed it too.

## Bounds (measured before building)

Stop rule: stop a candidate whose bound is under 0.3 ms on ring110k all awake **and** under
5 % on the 10k-30k scenes.

| | candidate | bound | how measured | effort | verdict |
|---|---|---|---|---|---|
| A | contact rows in place for persisting pairs | upper bound 4.4 % (ring110k), 4.8 % (28k), 0.3 % (Box Pile 32k); realistic ~1.5 % (~0.15 ms in Chrome) | CUDA same input, the reused copy skipped outright (lossy, measurement only, not committed): ring110k 34.23 -> 32.70 ms (`narrowphase_defer` 2.16 -> 0.88), 28k 9.15 -> 8.71, Box Pile 7.76 -> 7.73. In place still reads, refreshes and writes the 64-B hot row; it saves the 32-B cold record, a third of the copy's bytes | XL | stopped |
| B | Chrome's `narrowphase_fresh` (1.04 vs 0.57 ms native) | 0.47 ms in Chrome (rigid-backend-gap.md, one state) | static: Tint's MSL (Dawn `dump_shaders`) against naga's (`NAGA_CHECKS=1`) for the same browser WGSL: 158 / 158 `min()` index clamps, the same `while(true)` loop guards, three Tint polyfills (`tint_f32_to_u32`, packed-vec3 struct loads), AIR 115 KB vs 100 KB | high, cause unknown | not built |
| C | the primal's code shape for Tint | ~0.1 ms | the browser WGSL of `solve_primal_color_compact` has three `workgroupUniformLoad(&gsUniformLanes)` (Slang put `lanes` into each use); the backend-gap micro-benchmark puts the extra barriers at 0.003 ms per 2,765-group dispatch, ~0.1 ms over 40 dispatches | S | stopped |
| D | colouring quality | model 0.5-0.75 ms in Chrome (ring110k); measured -1 to -2.6 % (degree, CUDA), -23 % on Sphere Pile | CPU colourings of the GPU's own graph; CUDA runs from step 0 per variant (below) | S-M | owner decision; not recommended |
| E | bookkeeping over every body (S1-S5) and the gate's rounds (D7) | each 0.04-0.35 ms (T4, 38-68k awake); D7 0.0-0.3 ms | WgpuSim kernel replay, Modal Vulkan, ring110k sleep on, steps 150 / 240 / 400 (49k / 38k / 68k awake): `sleep_island_gate` 8 rounds 0.84 / 0.67 / 1.32 ms | S each | D7 built; the rest stopped |

## D: the colouring

**The graph and what other orders give** (`rigid_awake_probe PROBE_GRAPH=1`, WgpuSim on the
Mac, ring110k, sleep off, step 120: 109,563 vertices, 238,536 dynamic edges, max degree 14;
the GPU's colouring is proper on the read graph). Model: per iteration each colour costs the
larger of one body's latency (Chrome 31 us, naga 41 us) and its bodies' throughput
(0.142 / 0.19 ms per 1,000 workgroups of 16 bodies); 4 iterations:

| order | colours | sizes | primal model Chrome / native |
|---|---|---|---|
| GPU, incremental JP (as run) | 14 | 35613, 34323, 20981, 10720, 4225, 2215, 987, 368, 109, 18, 2, 1, 0, 1 | 4.87 / 6.50 ms |
| JP, hash priority, from scratch | 9 | 38624, 36737, 21094, 9661, 2716, 617, 88, 22, 4 | 4.39 / 5.86 |
| JP, largest degree first | 8 | 37780, 38056, 21619, 9371, 2317, 383, 35, 2 | 4.29 / 5.73 |
| greedy smallest-last | 6 | 47836, 45957, 11646, 3599, 506, 19 | 4.12 / 5.51 |
| DSatur | 6 | 47419, 46605, 11102, 4143, 287, 7 | 4.13 / 5.52 |

JP with fixed priorities equals greedy colouring in priority order, so the CPU rows are what
the GPU would give from scratch. Most of the excess is the incremental scheme's drift (14
against 9 on the same graph), not the priority.

**Built behind switches for the measurement, then removed:** `StepModes::colour_degree_first`
(host word 30 bit 12: `jpPriority` puts the body's CSR degree, capped at 255, in the top
byte) and `colour_from_scratch` (host word 26 = 0: JP over the awake list every step, rounds
on slot 67), with `ENGINE_COLOUR=degree|scratch|scratch,degree`, `WgpuSim::set_colour_*`,
the World features `colourDegreeFirst` / `colourFromScratch` and the ring page's
*Colouring* control (`?colouring=`). They are not on the branch as merged. To repeat the
measurement, apply the patch on the commit that last wrote it (`git log -1 --format=%H --
engine/tools/rigid-awake-cost/colouring-switches.diff`: the merge with
`claude/vehicle-architecture`, or a later tree where it still applies):
`git apply engine/tools/rigid-awake-cost/colouring-switches.diff`, then run
`rigid_replay` with `--variant degree:colour_degree_first=1` /
`--variant scratch:colour_from_scratch=1` or `ENGINE_COLOUR=..` (both from step 0).

**CUDA, each variant from step 0** (T4, sleep off, the 121st step replayed 27 times from one
input; the trajectories differ, so the contacts differ slightly; "JP" is the colouring
rounds' time):

| scene | hash (today) | degree | scratch | scratch + degree |
|---|---|---|---|---|
| Brick Ring 110k | 32.81 ms, 12 colours | 32.46 (-1.1 %), 10 | 33.58 (+2.3 %), 9; JP 1.11 ms | 34.77 (+6.0 %), 7; JP 2.78 ms |
| Box Pile 32k | 7.32, 8 | 7.22 (-1.4 %), 7 | 7.54 (+3.0 %), 6 | 7.51 (+2.6 %), 5 |
| Brick Ring 28k | 8.92, 10 | 8.74 (-2.0 %), 9 | 9.15 (+2.6 %), 9 | 9.24 (+3.6 %), 7 |
| Brick Ring 9k | 3.26, 11 | 3.19 (-2.4 %), 10 | 3.11 (-4.7 %), 7 | 3.12 (-4.4 %), 6 |
| Sphere Pile 10k | 1.98, 3 | 1.53 (-23 %), 2 | 1.73 (-13 %), 3 | 1.75 (-12 %), 3 |
| 100k Grid | 27.20, 3 | 26.48 (-2.6 %), 2 | 27.98 (+2.9 %), 3 | 28.81 (+5.9 %), 3 |

**Hold tests** (Modal T4, Vulkan, WgpuSim): `ring_hold` and `columns_hold` pass with every
variant; `gables_hold` passes with hash, scratch and scratch+degree and **fails with
degree**, identically in 3 of 3 runs: at step 240 four unhit bricks of column 7 (row 9,
courses 23-25, beside the smashed column 6, debris 2.2-3.6 m away) have fallen up to 11.6 m;
the unhit mean drift, 0.118 m, equals the pinned reference. On gables the colour count also
rises with degree (7 to 10, 213-247 bodies recoloured a step): degree-first priority does
not stop the incremental scheme's drift there.

**Recommendation (owner's decision): keep the hash order; enable neither switch.** Degree
first fails a hold gate; from scratch costs more JP rounds than its colours save. What could
change it: a colouring that is drift-free and cheap, for example the incremental scheme with
a recompaction that lets every body (not only local priority maxima) drop to its smallest
free colour. Not built. There is therefore no enabling commit for D on the branch.

## E: the island gate's quiet rounds (built, on by default)

`sleep_island_gate` runs `sleep_island_rounds` (8) dispatches over the manifolds whenever any
body is a sleep candidate. In place, each round reads the flags the round before it left;
a round that changes no flag leaves the next round the same input, so the next round changes
nothing either. With `gate_quiet_rounds` each round's pass is its index from 1, a revocation
that changes a flag writes its round into `gCounters._pad5` (ABI byte 76, zeroed by the step's
counter upload), and a round after one that changed nothing returns after one load. A write of
0 over 0 is skipped (flags only go from candidate to 0 during the gate), so "changed" means
changed.

Proof:
- **Same state, bit for bit:** `ccd_wake_colliders.rs`
  `quiet_island_gate_rounds_sleep_the_same_bodies`: steps 20-259 of the scene (a wall that
  settles and sleeps, compound sleepers, two CCD strikes), each from one saved state with the
  rounds full / quiet / full up to the sleep pass, every body record compared whole (the
  gate's outcome included): 239 steps compared (one skipped: the full rounds differed from
  themselves), 166 with a revocation, 46 where rounds were skipped after a quiet one.
- **`rigid_gate` hash mode**, 11 scenes, 300 steps, 12 checkpoints, two runs each way (Modal
  T4, Vulkan, `GATE_ENV=1`): sleep off, every hash equal (the gate is not scheduled); sleep
  on, the quiet runs first differ from the full runs at exactly the checkpoint where the full
  runs differ from each other (rings 28k/110k and Pyramid 30 at step 30, Brick Walls 50, Wall
  Smash and Sphere Pile 100, 100k Grid 75/100; Chain Mail, Box Pile, Ragdoll Pile and Hinge
  Chains equal throughout).
- **CUDA, same input, sleep on, step 151:** Box Pile 32k and Brick Ring 9k end with one hash
  over 27 runs each way, the same both ways; the rings' in-place gate gives a different hash
  every run with either setting (as before).
- **Suites:** `ring_hold`, `columns_hold`, `gables_hold`, `awake_broadphase` pass with it off
  and on (Modal T4). With the new default (Modal T4): `ring_hold`, `columns_hold`, `gables_hold`,
  `awake_broadphase`, `ccd_wake_colliders` (all five, twice), engine-world
  `awake_broadphase_scenes`, `ccd_wake_unsorted`, `ccd_wake_city` pass; `unsupported_sleepers`
  passes 4 of 5 there, the fifth reads a repo file the Modal container lacks (it runs on the
  Mac: queued under the GPU lock, not yet returned). Every deterministic scene above (CUDA) ends with one hash both ways.
- **`metalsim`** (engine-metal) with `ENGINE_GATE=all` and `quiet`: queued under the Mac's GPU lock, not yet
  returned when this was written (MetalSim reads the same host word and kernel).
- **Chrome's WGSL rules:** Tint (Dawn in Node) validates every module of the browser WGSL, 598
  with the fast variants: no errors. `compile_cost.py --check`: the same 66 explicit-vehicle
  modules over the cap as before (none rigid). `check.py`: ok.

Timing (whole step from one input, median; CUDA 27 runs; WgpuSim 3 rounds of 9):

| scene, state | full rounds | quiet rounds |
|---|---|---|
| CUDA Box Pile 32k, sleep on, step 151 | 7.95 ms | 7.67 (-3.5 %) |
| CUDA Brick Ring 9k, step 151 | 3.32 | 3.28 (-1.1 %) |
| CUDA ring110k, step 151 (54k awake) | 28.15 | 27.99 (-0.6 %) |
| CUDA Brick Ring 28k, step 151 (12.5k awake) | 7.19 | 7.17 (-0.4 %) |
| CUDA, step 91: ring110k (70.5k awake) / 28k (12.9k) | 30.25 / 7.67 | 30.03 (-0.7 %) / 7.68 (+0.1 %) |
| CUDA, step 91: Box Pile 32k / Brick Ring 9k | 5.01 / 4.32 | 5.03 (+0.3 %, 0.016 ms) / 4.28 (-0.9 %) |
| CUDA, step 91: Sphere Pile 10k / 100k Grid | 2.20 / 29.20 | 2.20 (0.0 %) / 28.10 (-3.8 %) |
| WgpuSim (Vulkan T4) ring110k, step 150, 49.6k awake | 20.04 / 19.98 / 19.97 | 19.95 / 19.99 / 19.96 |
| WgpuSim ring110k, step 240, 38.3k awake | 14.66 / 14.63 / 14.61 | 14.63 / 14.59 / 14.63 |
| WgpuSim ring110k, step 400, 68.3k awake | 24.21 / 24.15 / 24.16 | 24.11 / 24.11 / 24.16 |

## The rest of E, stopped

At 38-68k awake on WgpuSim (Vulkan T4), the per-body and per-collider passes the
resting-store design lists cost `archive_touch` + `archive_touch_spread` 0.21-0.35 ms,
`build_aabbs` 0.15-0.19, `pose_pack` 0.09, `update_refs` 0.08, `sleep_island_commit` 0.06 and
`contact_hash_clear` 0.04-0.08, of a 14.6-24.2 ms step: each under 1.5 %, and running them
over the awake (and changed) bodies removes only the sleeping fraction of each. Under the stop
line; the design (`resting-contact-store.md` §2.1) stands for when the floor matters more.

## Mac and Chrome

- WgpuSim on the Mac, ring110k sleep off, step 121 whole-step replay, 3 rounds of 9 (the
  existing primal tail as a control): off 12.23 / 12.75 / 12.57 ms, tail 12.34 / 12.70 /
  12.66; lockstep 12.48 median. The Mac's GPU was shared with 6 to 8 other sessions' jobs
  (lock waits of 45-90 minutes a job).
- Chrome (queued under the Mac's GPU lock, not yet returned when this was written; 32 jobs
  were waiting on the lock): the ring page's kernel replay with sleep off (`--replay 9`,
  hash colouring), the peak gate's `ring-sedan-sleep` with `gate=all` / `gate=quiet`, three
  rounds each, and `ring-sedan` with `colouring=hash` / `degree`, two rounds each
  (`out/probe/chrome2.sh`; results land in `<repo>/out/chrome-peak/gate-*` and
  `colour-*`). The release web build with both controls is built (`build-web.sh`, kernels
  and world).

## The ring page's car

The ring page (`brick-ring-drive.html`) offers the generated sedan as `car=gen`
(`__mods/sedan_new`, as the lab's `car=gen`), with a *Car schedule* control
(`?sched=engine|lab`) and the peak gate's rows `ring-gen` and `ring-gen-sleep`. Its default
car stays the **authored sedan** (`car=sedan`). Measured in Chrome on this branch, the ring
as shipped (sleep on) runs at median 6.4-6.9 ms / max 7.9-8.3 ms a step with the authored
car and 8.0-8.6 / 9.7-10.8 ms with the generated one, so making the generated sedan the
default would make the shipped demo slower today. The owner decides that default once the
generated car's frame has its pending speed-ups. The generated sedan on the page was checked
in Chrome: it drives, breaks the wall, and the coupling works.

## After the merge with `claude/vehicle-architecture`

The colouring switches removed (patch above), the ring page's default car back to the
authored sedan, and the merged tree re-checked (2026-12-01, Modal T4):

- CUDA `rigid_replay`, sleep on, same input, every round (`gate_quiet_rounds=0`, as
  `ENGINE_GATE=all`) against quiet rounds, 27 runs each:

  | scene, step | every round | quiet rounds | hashes |
  |---|---|---|---|
  | Box Pile 32k, 151 | 7.883 ms | 7.681 (-2.6 %) | one, the same both ways |
  | Brick Ring 9k, 151 | 3.293 | 3.275 (-0.5 %) | one, the same both ways |
  | ring110k, 151 (52.9k awake) | 27.934 | 27.797 (-0.5 %) | 27 different each way (the in-place gate is not reproducible run to run with either setting) |
  | Box Pile 32k, 91 | 5.250 | 5.145 (-2.0 %) | one, the same both ways |
  | Brick Ring 9k, 91 | 4.336 | 4.258 (-1.8 %) | one, the same both ways |
  | ring110k, 91 (69.0k awake) | 30.007 | 29.960 (-0.2 %) | different every run, either way |

- Vulkan (WgpuSim): `ring_hold`, `columns_hold` (4), `gables_hold`, `awake_broadphase` (2)
  and `ccd_wake_colliders` (5) pass; `quiet_island_gate_rounds_sleep_the_same_bodies`
  compared 240 steps (167 with revocations, 46 with rounds skipped after a quiet one).

## Not run, and why

- **Chrome timing for every candidate** and **`metalsim`**: queued on the Mac (see above).
  The verdicts here are from CUDA and Vulkan on Modal T4s and from the Mac's WgpuSim where
  stated; Chrome is the owner's verdict and has not returned.
- **The bond ensemble (`sleep_policy_power`, 61 shots)**: not run. The quiet rounds change no
  flag by construction and the same-state test covers sleep with compound bodies and CCD
  strikes; the ensemble needs the Mac (a World with fracture), whose lock was the bottleneck.
- **Chrome's per-kernel replay for B**: queued (above). B's cause is not found; the static
  comparison is all that ran.
- **D in Chrome**: queued (above). D is not recommended on the native and CUDA evidence (a
  hold gate fails), so Chrome can change only the size of the gain, not the recommendation.
- **The Brick Ring 28k / 9k / Box Pile graphs on the Mac**: cancelled to free the Mac's queue;
  the colour counts per scene come from the CUDA runs.
- **A's in-place store, B, C and the rest of E**: not built, by the stop rule (bounds above).
