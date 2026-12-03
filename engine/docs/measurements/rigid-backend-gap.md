# Rigid step: why `WgpuSim` costs more than `MetalSim`, and what Chrome adds (Brick Ring 110k)

2026-12-01, M3 Max, `origin/main` 222de9276, release builds, GPU shared with other sessions
(its lock queued every run; spread between repeated runs is 2 to 8 %). Every figure is a
kernel replay (`RUBBLE_KERNEL_REPLAY_AT`, `metal_profile`, the Chrome harness's `--replay`) unless
a row says lockstep. Runs are repeated and both values shown; a row with one value ran once.

## Conclusion

1. **The 8.6 / 12.4 / 14.7 ms triple compares three workloads.** MetalSim's ring sleeps
   (53k to 86k awake at steps 60 to 120), the wgpu 12.4 has sleep off (110k awake at step 60),
   and Chrome adds a car and a heavier ring state. At the same state the backend gap is
   **+1.1 ms (+12 %)**, not 45 %: step 60 with sleep on, 85.6k awake on both, MetalSim
   9.54 / 9.74, `WgpuSim` default 10.71 / 10.82.
   Of the 3.4 ms between 12.3 (wgpu, step 60, no sleep) and 8.9 (MetalSim, step 120, 53k awake):
   about 1.5 ms is sleep at step 60 (12.31 to 10.76), 0.7 ms is the further sleeping up to
   step 120, 1.1 ms is the backend.
2. **The backend gap is one kernel.** `solve_primal_color_compact` (the colour solve) costs
   +1.9 to +2.3 ms more on native wgpu than on MetalSim at the same state (S10 all awake: 3.71 vs
   5.9; S60 asleep: 3.36 vs 5.25). Every other kernel nets to within 0.3 ms (MetalSim pays 0.6 ms
   for `sleep_island_gate` that wgpu with sleep off does not run).
3. **Not the cause (measured):** shader bounds checks, division guards, loop bound and workgroup
   zeroing together are 1.1 ms from fully checked to all out (8 %); the shipped defaults already
   take 0.8 of it, leaving 0.3; fast math is on in both (MetalSim loses 1.4 ms without it; wgpu cannot turn it off);
   dispatches per step are equal (MetalSim 115 incl. empty, wgpu 106 to 110); indirect
   validation is already off natively; naga's 6 extra barriers per workgroup cost about
   0.003 ms per 2,765-group dispatch in a micro-benchmark. With everything off, wgpu's primal
   solve is still 6.06 ms against MetalSim's 4.3.
4. **Cause (by elimination, and by contrast with Chrome):** the MSL naga writes for the primal
   kernel runs 40 to 60 % slower per workgroup than the MSL Slang writes. Chrome's Tint, fed
   the same WGSL, is within 7 to 20 % of MetalSim on the same kernel: per 1,000 workgroups of
   the big dispatches MetalSim 0.12 to 0.13 ms, Chrome 0.142, naga 0.19. The Metal compiler is the same
   in all three. Naga's output was not profiled instruction by instruction (no shader-profiler
   capture was taken), so the exact construct is open.
5. **Chrome adds nothing to the rigid kernels.** At the same ring state Chrome's rigid replay is
   10.49 / 10.79 ms against native wgpu's 11.47 / 11.53 (-8 %): primal -1.6 ms, but
   `narrowphase_fresh` +0.47 ms. Chrome's extra over a rigid-only step is the car
   (explicit frame 2.43 + coupling plan 0.55 ms = 3.0 ms, 23 % of its live step).
   The GPU process spends 1.4 to 1.5 ms of CPU a frame decoding Dawn commands and 0.6 ms in
   `Queue::Submit`; that is CPU on another thread, not GPU time.
6. **For the 8 ms peak in Chrome the backend is not where the milliseconds are.** Chrome's
   rigid step alone is 9.8 to 10.8 ms. The lossless candidates below total about 1 to 1.5 ms;
   the rest is algorithmic (the primal colour solve is 43 % of the step in Chrome).

## Method

- **MetalSim**: `engine/scripts/metal-profile.sh --scene "rigid:Brick Ring (110k)" --warm W --steps K
  --reps 5 --split 0` (replay at step W+K). **WgpuSim**: the same scene through `World`
  (`brick_ring_drive`, no car, sleep off) with `RUBBLE_KERNEL_REPLAY_AT=N`, 9 reps. The shipped
  `brick_ring_drive_probe` cannot apply `ENGINE_*` switches (`ring_world_def` leaves
  `WorldDef::env_overrides` false), so the runs use a 40-line scratch probe (not committed;
  it is `brick_ring_drive(GpuContext::Default, RingSpec::demo(), |d| { d.gpu_timing = Step;
  d.env_overrides = true; }, &[], &[], &ring_coupling(1024))` plus `env_hook` and counters).
  A measurement-only `BR_ENV=1` in `brick_ring_drive_probe.rs` would remove the need.
- **States** (same scene both hosts; contacts agree when everything is awake, S10 1,004,448 vs
  1,004,796): S10 = step 10 (all awake, 9 colours); S24 = step 24 (all awake, 15 colours, 1.17M
  contacts); S60s = step 60 with sleep on (awake 85,941 MetalSim, 85,585 wgpu LFL, 85,245
  default). MetalSim is not reproducible across processes once the ring has settled
  (`profiling-metal.md` Checks), which fits its 8 % spread at S24 (14.19 vs 13.04).
- **Modes.** MetalSim hard-codes (`engine-metal/src/sim.rs:214`): compact + persistent contacts,
  manifold insert, copy reuse, split narrowphase, listed persist, carry rest, local repair, split
  grid, sparse start 32, headroom 4/2, no archive, no awake broadphase. WgpuSim defaults
  (`features.rs:210`) add awake broadphase and rest tables, awake-list body passes, CCD wake by
  collider, the solve loop, the cold archive and `pose_pack`. **LFL** (like for like) switches
  those off: `ENGINE_BROADPHASE=full ENGINE_REST_TABLE=rebuild ENGINE_CCD_WAKE=body
  ENGINE_BODY_PASSES=all ENGINE_SOLVE=dispatch ENGINE_ARCHIVE=warm ENGINE_REST=carry`. **Default**
  is the shipped configuration. LFL and default differ by -0.2 to +0.5 ms: the extra paths are
  neutral all-awake and help when bodies sleep (S60s: 11.24 vs 10.77).
- **Chrome**: `tools/webgpu-profile/run.sh --page brick-ring-drive.html --query
  'car=sedan&sleep=0&timing=phases' --replay 9 --warm 3 --secs 6` twice (replay at step 482 and
  489). Only that page and `vehicle-lab.html` have the profiler, so the ring is the drive ring
  (car present, idle; the page's `car=sedan` is the authored sedan, which AGENTS.md says not to
  use for vehicle numbers: the rigid figures do not depend on it, but the car's 2.43 + 0.55 ms
  below is that car's, not the generated sedan's). Native twin: `brick_ring_drive_probe` `BR_CAR=showcase BR_THROTTLE=0
  BR_RUNUP=100 RUBBLE_KERNEL_REPLAY_AT=482`. The replay times only the rigid plan.
- A `perl alarm` around a binary that takes the GPU lock times the wait too (it killed the
  first queued runs); use `engine/scripts/gpu-lock.sh --limit N`.

## Per-kernel tables (ms, each column scaled so its kernels add to its whole step)

Raw per-kernel times add to more than the whole step on MetalSim (each op alone, cold caches:
+16 %) and slightly on wgpu (+5 %); scaling puts both on one basis. Dispatch counts in
parentheses; wgpu counts include its 12 empty indirect primal dispatches, MetalSim's do not.

**S10, all awake (two runs per column).**

| kernel | MetalSim | wgpu LFL | wgpu default |
|---|---|---|---|
| `solve_primal_color_compact` | 3.71 (44) | 5.94 (52) | 5.88 (52) |
| `solve_dual_compact` | 1.28 (4) | 1.43 (4) | 1.41 (4) |
| `narrowphase_fresh_copy_persistent` | 1.15 | 1.16 | 1.16 |
| `csr_sort` | 0.74 | 0.79 | 0.78 |
| `broadphase_query` | 0.52 | 0.75 | 0.75 |
| `persist_list_copy_persistent` | 0.56 | 0.69 | 0.67 |
| `sleep_island_gate` | 0.57 (8) | - | - |
| `narrowphase_defer_copy_persistent` | 0.42 | 0.40 | 0.40 |
| `color_bodies_local` | 0.17 | 0.19 | 0.19 |
| `contact_hash_clear` | 0.14 | 0.08 | 0.07 |
| `init_colors` / `build_aabbs` | 0.11 / 0.06 | 0.11 / 0.11 | 0.12 / 0.11 |
| other (43 kernels) | 0.92 | 0.98 | 0.79 |
| **whole step** | **10.36** (10.35, 10.38) | **12.63** (12.84, 12.41) | **12.33** (12.46, 12.19) |
| lockstep GPU (steps 3 to 10 / 1 to 40) | 8.05, 8.01 / 11.68, 12.30 | - / 14.48 | - / 13.58 |

**S60s, sleep on, awake 85.6k (the user's state).**

| kernel | MetalSim | wgpu LFL | wgpu default |
|---|---|---|---|
| `solve_primal_color_compact` | 3.36 (64) | 5.25 (76) | 5.25 (76) |
| `solve_dual_compact` | 1.35 | 1.18 | 1.19 |
| `narrowphase_fresh_copy_persistent` | 1.12 | 1.00 | 1.01 |
| `broadphase_query` | 0.64 | 0.81 | 0.81 |
| `sleep_island_gate` | 0.68 (8) | 0.39 (8) | 0.39 (8) |
| `persist_list_copy_persistent` | 0.68 | 0.61 | 0.58 |
| `narrowphase_defer_copy_persistent` | 0.52 | 0.37 | 0.36 |
| `archive_count` + `archive_scatter` | - | 0.47 | (in other) |
| other | 1.29 | 1.16 | 1.18 (archive included) |
| **whole step** | **9.64** (9.54, 9.74) | **11.24** (11.20, 11.28) | **10.77** (10.71, 10.82) |

S24 (all awake, 15 colours): MetalSim 14.19, 13.04; LFL 15.30, 15.57; default 16.14, 15.19.
MetalSim at step 120 (53k awake, `gapA`): 8.9 ms replay, 8.99 lockstep (the user's 8.6).

**The primal solve by dispatch size** (S10, ms a dispatch, same 5 colour sizes x 4 iterations;
the MetalSim and wgpu colour structure is identical):

| workgroups | 2765 | 2405 | 1266 | 443 | 35 / 6 / 5 / 3 | 1 |
|---|---|---|---|---|---|---|
| MetalSim | 0.244 | 0.236 | 0.155 | 0.208 | 0.034 to 0.037 | 0.037 |
| wgpu native | 0.438 | 0.371 | 0.231 | 0.258 | 0.039 to 0.045 | 0.045 |
| ratio | 1.8 | 1.6 | 1.5 | 1.2 | 1.2 | 1.2 |

Big dispatches, ms per 1,000 workgroups: MetalSim 0.120 to 0.132 (S10, S24), 0.140 (S60s);
Chrome 0.141, 0.144 (step 482); native wgpu 0.182 to 0.194 (S10, step 482), 0.174 (S24). The
tiny tail dispatches (latency of one body's whole solve) are 31 us in Chrome, 35 in MetalSim,
39 to 43 in naga.

**Chrome against native wgpu, the drive ring at step 482, no sleep** (Chrome's step 482 and 489,
native two runs):

| kernel | Chrome | native wgpu |
|---|---|---|
| `solve_primal_color_compact` | 4.45 (40) | 6.05 (40) |
| `solve_dual_compact` | 1.76 | 1.71 |
| `narrowphase_fresh_copy_persistent` | 1.04 | 0.57 |
| `narrowphase_defer_copy_persistent` | 0.87 | 0.85 |
| `broadphase_query` | 0.84 | 0.77 |
| `persist_list_copy_persistent` | 0.34 | 0.24 |
| other | 1.34 | 1.31 |
| **whole step** | **10.64** (10.49, 10.79) | **11.50** (11.47, 11.53) |

Chrome's live step (`timing=phases`, 310 steps): 12.93 and 13.62 ms = rigid phases 9.84 and 10.49
(primal 4.20 / 4.36, narrowphase 1.85 / 1.95, dual 1.75 / 1.82, broadphase 1.07 / 1.38) + explicit
frame 2.43 + `cpl_plan` 0.54 / 0.56. JS per frame 2.87 / 2.97 ms, `world.poll` 2.2 / 2.3.
CDP trace, 3 s, 180 frames, GPU process `CrGpuMain`: `HandleDawnCommands` 254 / 276 ms (1.41 /
1.53 ms a frame), `Queue::Submit` 108 / 115 ms (0.60 / 0.64), `IOSurface...WaitForCommandsToBeScheduled`
538 / 21 ms (3.0 / 0.1 ms a frame: compositor blocked behind compute in one run, not the other).

## The gap split (S10, whole step, LFL base 12.63 = 12.84, 12.41; MetalSim 10.36)

`RUBBLE_RIGID_SHADER_CHECKS_OFF=MASK` (1 bounds, 2 loop bound, 4 division guards, 8 zeroing; the
default applies 2 everywhere on Metal and 8 to `solve_primal*`). Whole step, runs a / b:

| switch | whole step | vs LFL | note |
|---|---|---|---|
| everything checked (0) | 13.66 / 13.18 | +0.8 | what the defaults already saved |
| loop bound only (2) | 12.61 | 0.0 | one run |
| + bounds out (3) | 13.06 / 13.02 | **+0.4** | slower, twice (code motion, not fewer checks) |
| + division guards out (6) | 12.66 | 0.0 | one run |
| + zeroing everywhere out (10) | 12.28 / 13.00 | 0.0 | spread 0.7 |
| all four out (15) | 12.25 / 12.33 | **-0.3** | primal 6.06 vs 6.16 |
| (15) at step 482 / at S24 | 11.62 vs 11.47, 11.53 / 15.39 vs 15.30, 15.57 | 0 | no gain |
| indirect validation on (S24) | 15.60 vs 15.30, 15.57 | +0.1 | off by default natively; Dawn does its own |
| MetalSim `ENGINE_FAST_MATH=off` | 11.73 vs 10.35, 10.38 | +1.4 | wgpu has it on; no gap |
| MetalSim narrowphase fast too | 10.45 | 0.0 | `ENGINE_STRICT_KERNELS=none` |
| `ENGINE_PRIMAL=tail` (S24, default) | 15.28 / 15.17 vs 16.14 / 15.19 | **-0.4** (0.0 to -0.9) | 130 to 114 dispatches |

| cause of the 2.1 ms at S10 (MetalSim 10.36 to wgpu default 12.33) | ms | evidence |
|---|---|---|
| naga's code for the primal solve | about +1.7 | primal 5.9 vs 3.7; checks off 6.06; Chrome 4.45 on one WGSL |
| checks, guards, zeroing | up to 0.3 | mask 15 vs LFL; not additive |
| fast math | 0 | on in both |
| dispatch count, passes | 0 | 103 + 12 empty vs 106; one pass is the shipped shape |
| `sleep_island_gate` (MetalSim only, not run by sleep-off wgpu) | -0.6 | wgpu is cheaper here |
| `broadphase_query`, `persist_list`, `build_aabbs`, `dual` | +0.5 | each 0.1 to 0.25 |

Static facts on the MSL (`naga` 30.0.2 on the exported WGSL with wgpu's Metal options, against
the build's Slang MSL; scratch tool, not committed): checks add 142 `min()` clamps to the primal
kernel (13 without); naga lowers each of 3 `workgroupUniformLoad(gsUniformLanes)` to
barrier-load-barrier (10 barriers in the file against Slang's 3, whose flags are the heavier
`mem_device|threadgroup|texture`); naga writes `while(true)` loops, Slang `for`; neither
compiles to a register limit the pipeline reports (both reach 1,024 threads without
`max_total_threads_per_threadgroup`). `MTLCompileOptions.preserveInvariance = true` is set by
wgpu-hal and not by MetalSim; it cannot be switched from outside and was not isolated.

## Ranked lossless changes toward MetalSim's step in Chrome

Chrome's rigid step is 9.8 to 10.8 ms and its car 3.0 (live step 12.9 to 13.6). None of these
alone reaches 8 ms. Each needs the rigid gate (bit-for-bit, Ring 110k timing in Chrome).

| # | change | expected | files |
|---|---|---|---|
| 1 | `ENGINE_PRIMAL=tail` as default (headroom colours in the single-workgroup tail: -16 dispatches of 31 us each in Chrome) | -0.4 native (0 to -0.9); Chrome about the same (inference; the page has no switch) | `engine-webgpu/src/features.rs`, `rigid_plan.rs`, `slang/kernels/world_step_primal.slang` |
| 2 | `narrowphase_fresh` costs 1.04 in Chrome and 0.57 native: probably Tint's robustness clamps in the manifold code (inference; §8.49: this and `ccd_emit` are the kernels whose results depend on the checks). Find the out-of-range index, or make accesses provably in range | up to -0.45 in Chrome | `slang/kernels/box_collide.slang` (`narrowphaseShapes`, `boxClipPoly`, `boxAddPt`) |
| 3 | Primal code shape for Tint: one `workgroupUniformLoad` instead of three (the micro-benchmark says <= 0.1 ms), fewer struct copies; Chrome is 0.142 against MetalSim's 0.12 ms per 1,000 groups | -0.1 to -0.6 (speculative) | `world_step_primal.slang`, the WGSL post-pass in `engine-webgpu` |
| 4 | Native-only (dev loop, tests, World on Mac): the WgpuSim primal is 40 to 60 % slower than Slang's MSL. Feed the kernel to naga differently, or run native rigid benchmarks on MetalSim | -1.7 native; 0 in Chrome | `engine-webgpu/src/gpu.rs` |
| 5 | Not lossless, listed for the record: all checks off is -0.3 and changes the rigid results from step 20 on (§8.49) | -0.3 | `gpu.rs` `rigid_shader_checks_off` |

The car frame and coupling (3.0 ms), `broadphase_query` (0.84) and `narrowphase_defer` (0.87)
have no backend gap (native equals Chrome); they are algorithmic work, as is the colour solve's
43 % share.

## The ring's wall impact

The page (`brick-ring-drive.html?car=gen&auto=1`, sleep on) is over 8 ms in Chrome only when the
car hits the wall (sim t 6.78 to 6.93 s). This section is the rigid step in those steps, native
wgpu on Metal (M3 Max, release), reproduced by `brick_ring_drive_probe` (generated sedan,
`BR_AUTO=1 BR_SLEEP=1 BR_RUNUP=100`). The probe's trajectory differs between processes (other
awake counts at the same step), so each table row is one saved state.

**Method.** `RUBBLE_REPLAY_AB_AT=K` saves every buffer just before step K's rigid step (the car's
emit already on the GPU), then replays that one rigid step per variant, restoring the state
before each run, 11 interleaved rounds, the same host writes on every side
(`engine-webgpu/src/gpu_replay_ab.rs`). Numbers are wall time, submit to idle (median). A phase
is bounded by doing it twice where it is idempotent (bit for bit) or by skipping it (time only).
Per-kernel timestamps (`RUBBLE_REPLAY_AB_KERNELS=1`) were a first look only.

**Counts.** 113 dispatches every step once any brick is awake (66 with none). Before the impact
(step 398) about 107 awake, 1k contacts, 6 colours. Over the impact (steps 404 to 416) awake
28 to 1,301, contacts 0.6k to 18.6k, colours 6 to 10. After it (step 440) 2,421 awake, 24.7k
contacts, 10 colours. 40 of the dispatches are the primal colour solve (last colour count + 4
headroom, 4 iterations); at 6 colours 16 of them are empty.

**Why about 100 awake bricks already cost 1.6 ms** (the fixed cost over 110k sleepers). First look
at step 398 (107 awake), per-kernel ms:

| phase | ms | scales with |
|---|---|---|
| primal colour dispatches (40, latency-bound: about 25 us each with little work) | 1.03 | dispatch count (colours) |
| `broadphase_query_awake_uniform` (2 workgroups, one thread walks 41 hash chains) | 0.27 | awake movers, serially per thread |
| `archive_touch_spread` + `archive_touch` (one thread per collider, 110k) | 0.13 | all colliders |
| fixed per-collider/per-body passes: `list_moving_colliders` 0.077, `contact_hash_clear` 0.073 (32,768 workgroups), `build_awake_list_bits` 0.04, `pose_pack` 0.035, `sleep_island_commit` 0.028, `update_refs` 0.027, colour tiles 0.033 | 0.35 | all bodies / colliders |
| `sleep_island_gate` | 0.09 | fixed |

Wall bounds at steps 398 and 413: five idempotent per-body passes done twice +0.11 to +0.12;
sleep gate skipped -0.03; `pose_pack` skipped -0.02; the touch scans skipped -0.09 (398) and
-0.31 (413) (time-only, lossy bound); `primal_tail` on 0.00 (97 dispatches against 113, no wall
gain: the empty headroom dispatches cost nothing measurable on Metal).

**Slope.** The step rises from 1.6 to 2.4 to 2.6 ms between about 100 and 300 awake (more colours,
the uniform query's chains, the touch scans), then is nearly flat: about 0.03 ms per 1,000 awake
bodies from 300 to 2,600 (2.44 ms at 184 awake, 2.62 at 483, 2.92 at 878, 2.79 at 1,160, 2.63 at
2,421, with lanes on). The cost is latency, not work: dispatch count and serial per-thread walks.

**Built: the uniform rest query in lanes** (`EngineFeatures::rest_query_lanes`, on;
`ENGINE_REST_QUERY=thread`, `restQueryLanes: false` or `set_rest_query_lanes(false)` turns it off).
The awake-indexed query gave one thread to each listed mover, which walked 14 forward awake cells
and 27 resting cells in turn; at about 100 movers that is 2 workgroups of serial chain walks. It
now runs 64 lanes per mover: lane c < 41 walks cell c, lane 63 the large list, planes, oversize
and large statics. The same function with "all parts" is the thread mode, so the candidates are
the same set (their append order follows the atomics in either mode). Downstream sorts by
physical keys; the replay's bodies digest is identical between modes at every state below.

The mode is bit 7 of host word 25 in the existing entry (a second entry point would add two
compiles to every world-step file's fan-out, past `fanout-allowlist.txt`). One process (`r7`),
11 interleaved rounds, wall ms; the repeat column is the second thread run against the first
lanes run (the second lanes run is within 0.05 of the first everywhere but step 407, +0.10):

| step | awake | contacts | colours | lanes wall | thread minus lanes (repeat) |
|---|---|---|---|---|---|
| 398 | 76 | 722 | 4 | 1.41 | +0.26 (+0.25) |
| 404 | 93 | 1,236 | 6 | 1.86 | +0.27 (+0.29) |
| 407 | 245 | 4,180 | 8 | 2.85 | +0.54 (+0.38) |
| 410 | 523 | 9,043 | 9 | 2.65 | +0.38 (+0.35) |
| 413 | 912 | 14,724 | 10 | 3.11 | +0.34 (+0.33) |
| 416 | 1,136 | 16,894 | 10 | 2.66 | +0.45 (+0.28) |
| 440 | 2,506 | 25,996 | 10 | 2.88 | +0.30 (+0.15) |
| 200 | 25,663 | 270,760 | 7 | 4.36 | +0.15 (+0.05; lanes repeat +0.04) |

A first build as a separate entry (`r4`, other trajectory) gave +0.18 to +0.48 at 28 to 2,421
awake.

At scale the two modes run the same plan when the awake pass is not chosen, and time the same:
every brick awake (`BR_SLEEP=0`, step 60, 110,440 awake, 1.17M contacts) lanes 12.30 ms wall,
thread -0.13, with the lanes-against-lanes repeat at -0.16 (noise), bodies digest identical
(measured on the separate-entry build; with every brick awake the awake pass is not planned
and the host words are the same in both modes). At 25k to 28k awake the step is not
reproducible run to run in either mode: lanes against lanes differs as much as lanes against
thread. The engine-world test `ring_rest_query_lanes_equal_the_thread_query`
holds the candidate multiset equal at 81 states of Brick Ring 28k and the bodies bit for bit at
the 19 states where both modes reproduce themselves (none differs).

**Owner decisions (results-changing, measured, not built).** Skipping the archive touch scans
while the ring is quiet: up to -0.31 ms at step 413, but the touch set is what wakes sleepers.
All shader checks off: -0.3 (above, item 5).

**Remaining leads, ranked by wall bound.**

These three were then bounded and tried (next heading).

### Few awake bodies: the primal, the fixed passes and the touch scans

Run `r8` (one process, steps 398 to 440, 11 interleaved rounds, wall ms against the
unchanged step; a skip changes results, so it is a bound only). At step 398 no brick was
awake in this run.

| step | awake | contacts | primal skipped | primal twice | dual skipped | `contact_hash_clear` twice | `pose_pack` twice | `update_refs` twice | touch scans skipped |
|---|---|---|---|---|---|---|---|---|---|
| 404 | 28 | 632 | -0.73 | +0.70 | -0.04 | +0.07 | +0.03 | +0.01 | -0.18 |
| 410 | 467 | 8,656 | -1.14 | +1.15 | -0.08 | +0.05 | +0.04 | 0.00 | -0.34 |
| 413 | 853 | 14,278 | -1.30 | +1.21 | -0.06 | +0.17 | +0.09 | 0.00 | -0.38 |
| 416 | 1,139 | 16,573 | -1.18 | +1.16 | -0.01 | +0.08 | +0.03 | +0.05 | -0.29 |
| 440 | 2,340 | 24,199 | -1.18 | +1.12 | -0.01 | +0.06 | -0.01 | 0.00 | -0.26 |

(`build_awake_list_bits` twice: 0.00 to +0.02. The repeat of the unchanged step moved
-0.03 to +0.09.)

**The primal colour solve (lead 1): not built.** It is 0.73 ms with 28 awake bodies and
1.1 to 1.3 ms from 467 to 2,340: about 30 us per non-empty colour dispatch whatever its
size, from 5 to 250 bodies a colour. The kernel replay's isolated times say why. A colour
dispatch of one workgroup (8 bodies at 8 lanes) takes 41 to 45 us isolated, a one-thread
args kernel 3 to 7 us, and an empty colour dispatch nothing measurable (the tail that
removes 16 of them saved 0.00). So most of each colour's 30 us is the critical path of one
batch of 8 bodies inside the kernel. Each lane accumulates its share of a body's rows, then
three halving steps with barriers run before the body's update. That is not launch cost.

Solving the same rows in fewer launches, bit for bit, needs the same lanes per body
(`primalLanesForDegree` of the colour's count: 8 below 4,096 bodies) and the same colour
order, with a barrier between colours.
- **One workgroup:** it takes the colour's bodies 8 at a time, so a colour of 114 bodies
  (the impact) costs 15 batches in sequence where the dispatch runs them side by side. That
  is why `solve_loop` stops at 128 contacts (its own measurement: it loses from 192). 256
  threads (WebGPU's limit) make 32 bodies a batch, still 4 batches a colour.
- **Several workgroups:** they would need a barrier across workgroups between colours,
  which WebGPU does not have (no forward-progress guarantee for a spin barrier).
- **A workgroup per island:** this only helps when the colours split into many small
  islands. The woken wall is one connected pile, so it is one island.

The one lossless form left is the solve loop's: a contiguous suffix of colours with at
most one batch each (their counts are GPU-known) could join the tail's single workgroup,
their dispatches emptied. At the impact only the last colour is that small (r2's colour
workgroups at step 398: 8, 8, 6, 5, 2, 1). That is about 4 dispatches a step, of the order
of 0.05 to 0.1 ms; not built.

**`contact_hash_clear` (lead 2): built, measured, dropped.** The record table is 524,288
slots (4 x every body, the floor the stale pipelined manifold count needs), cleared over
2M words. Lookups (`findWarmRecord`, a later pass) stop at an empty first word and read a
record's other words only after this step's insert claimed it. So clearing first words
alone (a thread a slot, a quarter of the threads) answers the same. Bodies digest equal
in every state. Run `r9`: -0.05 to +0.05 against its own repeats' ±0.06, so it does not
clear 0.05 and was not kept. `pose_pack`, `update_refs` and `build_awake_list_bits` bound
under 0.05 each in median. A proportional `pose_pack` (only bodies that can change) would
also need every host write's bodies; not tried.

**The touch query over listed sleepers (lead 3): built, measured, dropped.** A thread a
listed sleeper over its colliders, guarded off under GPU fracture (re-parented colliders).
The spread only lists partners, which `archiveList` dedups, and the touch visits each
listed sleeper once, so the calls are the same; bodies digest equal in every state (`r10`).
It is slower: +0.04 (147 awake), +0.21 (160), +0.31 to +0.49 (597 to 2,539), with repeats
within 0.08. Each thread first binary-searches its body's colliders (about 17 dependent
loads over 110k colliders) and works in the list's atomic order, where the per-collider
pass tested a flag in collider order and ran the query on the few that pass. The skip bound
(-0.18 to -0.38) is the queries' own work, not the scan. A per-body first-collider table
would remove the search; not tried.

**Remaining, ranked.**
1. Primal colour latency (1.1 to 1.3 ms at the impact): the batch's critical path inside
   the kernel (accumulate, three reduction barriers, update) is the lever, not the launch.
   It needs a profiler view of `solve_primal_color` (Xcode capture of MetalSim's equivalent;
   `kernel-long-lived-values-spill` suspects the six-by-six matrix). The suffix-colour
   fusion above is a small lossless extra.
2. The per-collider touch scans with a first-collider table (host-maintained while
   colliders stay sorted), only if it beats the flag scan.
3. The fixed passes (each under 0.05).

## Not measured, and why

- **CUDA**: no CUDA run. `CudaSim` has the ring (`engine-cuda/tests/scale.rs`
  `cuda_ring_110k_...`, `--perf` prints ms a step) and Modal is logged in, but the local Docker
  nvcc build (`run_cuda_tests.sh`, x86 emulation) was still compiling after 60 minutes and I
  stopped it (it also loads the CPU the Mac timings share). The only
  recorded number is `world-on-cuda.md:307`: the 110k ring on a Modal T4, **32 ms a step** with a
  stream wait every step (the test's `ENGINE_CUDA_PERF=1` line), not comparable with the
  replay figures here. To get it: `engine/tools/modal/run_cuda_tests.sh --perf --tests scale
  --filter ring_110k`.
- **Tint's MSL** and any instruction-level view of naga's primal kernel: needs a Dawn shader dump
  (harness flag) or an Xcode capture (`RUBBLE_CAPTURE_STEP` covers MetalSim only).
- **Chrome with sleep on**, `demo.html?scene=ring110k` (no profiler), Chrome at step 10/60.
- **`preserveInvariance`** (not switchable), naga loop structure as the cause (inference).
- Lockstep GPU time per backend over the same steps (MetalSim lockstep at steps 3 to 10 is 8.0 ms
  against its replay of 10.35 at step 10: contact counts change over those steps).
- **Verified vs inferred.** Verified: every table, the switch ladder, the Chrome trace numbers,
  the static MSL counts, the barrier micro-benchmark. Inferred: that naga's code generation is
  the cause (by elimination and the Chrome contrast), and items 1 (for Chrome), 2 and 3.
  Scratch tools (probe, naga-to-MSL, barrier benchmark) are in the gitignored `out/` of the
  measuring worktree, not committed.
