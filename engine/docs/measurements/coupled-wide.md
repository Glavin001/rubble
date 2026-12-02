# Coupled cars on the wide passes (2026-12-02)

Branch `claude/coupled-wide`, cut from `claude/vehicle-architecture` 4060a92af.

## Verdict

- **Every World car ran the per-vehicle frame kernel only because of a stale line.** Each host's
  `set_coupling_on(true)` called `set_wide(false)`. That line dates from 6caef143d (2026-11-05).
  The wide passes learned the coupling ten days later (45c7fe4d2) and the line was never
  removed. *(Code reading.)*
- **The wide passes run the rigid coupling bit for bit as the frame kernel does.** Proven on
  CUDA with strict floats:
  - the scenario matrix's 29 rows;
  - the ring's saved states, both cars;
  - the World replay;
  - `self_collision_paths`, which also compares the coupling's own records and sums.
  *(Measured.)*
- **Built, ON by default:** the planner decides a coupled car's frame kind
  (`FramePlanner::set_coupling`, `perf_bits::coupled_wide_default`). `RUBBLE_COUPLED_WIDE=0`
  brings back the old forcing. All three hosts go through it. There are no kernel edits beyond
  one comment, and no limit was raised.
- **The prize on CUDA (T4, strict floats), the car's frame on the ring:** frame kernel →
  wide passes with the list and fused aux work, median ms a frame of 34 steps. Bit for bit in
  every row. *(Measured.)*

| car | ring state | proxies | frame kernel | wide + list + fused | change |
|---|---|---|---|---|---|
| generated sedan | step 300, driving | 0 | 12.08 | 4.12 | −66 % |
| generated sedan | step 800, among bricks | 58 | 14.15 | 6.45 | −54 % |
| generated sedan | step 1100, wedged | 58 | 14.13 | 5.92 | −58 % |
| authored sedan | step 300, driving | 0 | 6.95 | 3.30 | −53 % |
| authored sedan | step 800 | 64 | 11.05 | 6.11 | −45 % |
| authored sedan | step 1100, wedged | 105 | 12.03 | 5.29 | −56 % |

The ring states are `claude/ring-impact`'s saved `.pfx` files. They were saved natively with
bit-exact results off, then replayed on CUDA with `ENGINE_CUDA_FMAD=0`.

Replays use `explicit_replay --ab-switch coupledwide` with
`RUBBLE_REPLAY_SWITCHES=self_split=0:group_split=0:wide_fused=1` (the World's defaults).

T4 timings are directional. The Mac and Chrome numbers are the next rung.

- **Later (§5–§7):**
  - The ring car's peak frame is the node pass's proxy loop and the hits pass's tests. The
    lossless options are ranked in §5.
  - Slide nodes run on the wide passes (default on). The community ETK takes them:
    9.97 → 6.17 ms GPU, bit for bit.

## 1. What each path runs for the coupling *(code reading)*

| phase | frame kernel (`explicit_beams_frame.slang`) | wide passes |
|---|---|---|
| coupling's frame start (`coupleBegin`, `cplListBegin`, `cplFoldMark`) | frame start | present: `explicit_beams_wide_aux` at copy 0 (`explicit_beams_hits_local.slang`); `coupleBegin` also in `wide_nodes` |
| coupling's step (proxies' integration, count pass, list, fold, ranges: `coupleStep`) | before each step's nodes | present: the aux pass before each step's `wide_nodes`. Fused, steps 1.. run on the list kernel (`wideCoupleApart` / `wideAheadApart`). That is gated off by `Switches::wide_fused_on` while wheels see bodies or with surface contact |
| node phase's proxy contacts, the hits into gAcc (`cplContacts` from `nodeUpdate`) | node loop | present: `wide_nodes` (header from `coupleBegin`, spheres read from the buffers) |
| raycast wheels seeing bodies (`driveStep` after `coupleStep`) | present | present in the aux pass; fused gated off by `wheels_bodies` |
| coupling's end (`coupleEnd`: the sums the World reads) | frame end | present: the aux pass at copy `steps` |
| rebase | present | present (`wide_begin`) |

Nothing is missing.

How each harness chose its frame kind before this change:
- **`explicit_replay`** never calls `set_coupling_on`. A fixture carries its maker's planner, and
  the lab (or the ring page's `?sched=lab`) sets wide after the coupling is on.
- The switches `widelist`, `fused`, `worldsched` and `labsched` call `set_wide(true)` on both
  halves. So car-step-floor.md §8.4's "coupled rows 17–22 % faster" compared wide with wide.
  Only `wl` / `wnl` ever held wide against the frame kernel, and they were bit for bit on wall,
  bricks and rocks.
- **`world_replay`** also replays the maker's choice. Its new `coupled_wide=0|1` replay switch
  applies the World's decision instead.

## 2. Proofs (CUDA T4, `ENGINE_CUDA_FMAD=0`) *(measured)*

### Scenario matrix

`run.sh --cuda coupledwide` on all 29 rows, with `--env
RUBBLE_REPLAY_SWITCHES=self_split=0:group_split=0:wide_fused=1`:
- **Every row bit for bit, none slower.**
- 21 rows ran in one container before Modal's 600 s cap. The other 8 ran with `--pack 4`.
- The one-car rows get faster:

  | row | old ms | new ms | change |
  |---|---|---|---|
  | drive | 12.56 | 4.14 | −67 % |
  | tumble | 12.76 | 4.25 | −67 % |
  | wall | 14.79 | 5.07 | −66 % |
  | bricks | 13.30 | 4.92 | −63 % |
  | rocks | 13.72 | 4.76 | −65 % |
  | pole | 77.98 | 31.08 | −60 % |
  | apart1 | 32.72 | 8.12 | −75 % |
  | wall_s (surface contact on) | 37.72 | 10.50 | −72 % |
  | bricks_s (surface contact on) | 46.82 | 13.98 | −70 % |

- The rows of two or more cars are unchanged. They run vehicle contact's plan, 5 launches, the
  same in both halves:
  - apart2/4/8/32, clash2/8/32, headon, side, pile2/8/32, pile8_s, barrier, mountain20_t2/t7/t12
    and derby20_t2/t5 are all within ±0.3 %;
  - truss (no car, under `WIDE_BEAMS`, so not wide by default) is unchanged.

### World

`run.sh --world --cuda drive bricks rocks` with `coupled_wide=0` against `=1`. World step GPU
ms, median / worst of 60 steps:

| row | old (median / worst) | new (median / worst) |
|---|---|---|
| bricks | 14.02 / 14.80 | 5.62 / 6.15 |
| drive | 12.58 / 13.00 | 4.44 / 4.65 |
| rocks | 14.18 / 14.83 | 5.38 / 5.81 |

The end-state hashes are identical between the two runs (explicit and bodies), and each run's
repeat is bit for bit.

### `self_collision_paths` (engine-cuda)

- **The new coupled case:** a generated sedan into a 600 kg proxy box, then a wall. Over 40
  frames the frame kernel matches wide, wide + list and wide + list + fused. The comparison
  covers the state words and the coupling's records and sums (`coupled_state`). The box moved
  in 37 of the 40 frames.
- **Coupled with vehicle sleep:** `wide_sleep` on, as the WebGPU host sets it. 120 frames are
  bit for bit, and the car is asleep in 114 of them.
  - The test's sleep thresholds are looser so that it sleeps in time. The default never slept
    in 2 s here.
- **The old cases:** pass.
- **`engine-cuda --test world`:** 7 of 7 pass.

### Wheels seeing bodies

`RUBBLE_REPLAY_WHEELS_BODIES=1`. The fused work stays out (`wide_fused_on`), and the frame is
wide + list, unfused. Bit for bit:
- generated sedan, step 1100: 16.47 → 8.91 ms;
- authored sedan, step 1100: 14.03 → 8.65 ms.

The ring page does not turn wheels-on-bodies on; it is the World's default, off.

### Plan crate and build ratchets

- `cargo nextest run -p engine-exec`: 33 of 33 pass. This includes
  `coupling_keeps_the_wide_passes_unless_coupled_wide_is_off`, which also checks that a coupled
  lone car takes the list without the self split's step module compiled.
- `check.py`, `compile_cost.py --check`, `--dup-check` and `inline_budget.py`: ok.
- The only kernel edit is a comment (`cplHas`). The WGSL output is byte for byte the same
  before and after: all 447 files, after a rebuild.
- `fanout.py --check` was not run (it needs a closures log). No `#include` changed.
- `cargo check` passes for engine-webgpu, engine-metal and engine-exec, and for
  engine-world-wasm on wasm32.

## 3. Browser load *(code; predictions from `compile_cost.py`, fast arithmetic)*

A lone coupled car now runs the wide passes with the reused pair list. That frame launches
three modules besides the wide passes: the list's, and the self split's walk and pairs. It
never launches the self split's step module.

Changes:
- `schedule::wide_list_on` waits for those three modules only. Before, it waited for the whole
  self split, including its step module (28.7 s predicted).
- The WebGPU host creates the self split's step, walk and pairs pipelines one by one.
- `ExplicitBeamsGpu::ahead_wide_list`, and `ahead_reachable` for a lone wide fleet, move the
  three ahead, so they compile before the first step. This applies to:
  - the ring page (`ring_drive.rs`);
  - the town (`explicit_world.rs`, a no-op for several cars);
  - the showcase World.

The ring page's blocking list for its lone car (`compute_specs_for` + `ahead_reachable(specs,
false)`). Predicted cold compile seconds, from `compile_cost.py` on the fast-arithmetic WGSL:

| module | before | after |
|---|---|---|
| `explicit_beams_wide_nosurf` (the coupled frame module; a lone car's is never deferred) | 27.9 | 27.9 |
| `explicit_beams_selfsplit_list_wide` (not in `EXPLICIT_BEAMS_SELF_SPLIT`, so `ahead_reachable` already moved it ahead) | 26.1 | 26.1 |
| `explicit_beams_wide_hits` | 3.8 | 3.8 |
| `explicit_beams_wide_aux` | 0.9 | 0.9 |
| `explicit_beams_wide_tris`, `_nodes`, `_beams` | 0.4, 0.3, 0.1 | the same |
| `explicit_beams_wide_begin`, `_rebase`, `_end`, `_close`, `_centred_beams`, `_centred_nodes` | 0.0 each | the same |
| `explicit_beams_selfsplit_walk_wide` | deferred | 0.0 |
| `explicit_beams_selfsplit_pairs_wide` | deferred | 0.0 |
| **sum** | **59.5** | **59.5** |

- **The change adds about 0 s to the ring's cold load.**
  - The list module was already blocking.
  - The only additions are the walk and pairs modules, predicted under 0.05 s each.
  - (An earlier note on this branch counted the list module as an addition. That was wrong.)
- **The page compiles them one at a time, smallest first** (`engine-world-wasm` `warm_pipelines`:
  so that an abandoned load leaves at most one Metal compile behind). So the load is about the
  sum, not the longest.
- Before this branch, the coupling forced the frame kernel, so the list module was compiled and
  never used. Now it is the module the car runs.

**`explicit_beams_wide_nosurf` stays blocking.** It could be deferred only if no frame could
take it before it is ready. No such gate exists today:
- `FramePlanner::commands` chooses wide or a workgroup a vehicle (`Kernel::Frame`) from
  `is_wide()` alone, with no module readiness;
- the WebGPU host creates the frame pipeline at its first use.

With coupled wide on, the ring's lone car never takes it: no vehicle contact for one car,
`wide_sleep` on in the WebGPU host, no surface contact. But nothing enforces that, and a cold
creation would be a GPU-watchdog risk. Deferring it would cut the cold load by 27.9 s to about
31.6 s. It needs that gate first (a frame kind chosen only among ready modules, with a blocking
fallback); not built here.

## 4. How it composes with the ring-impact rule

The planner decides `is_wide` first. The self split, and `claude/ring-impact`'s per-car
self-split rule, only ever see `Kernel::Frame` frames. A coupled car takes those only when it
is not wide:
- vehicle contact is active (two or more cars);
- a fleet with vehicle sleep is not a lone car;
- `RUBBLE_COUPLED_WIDE=0`.

So the choice is one decision in the planner: wide if `is_wide()`, otherwise the frame kernel
or the self split by the per-car rule.

## Merged-tree re-check

After merging `claude/vehicle-architecture` c33088097 (the cold-pipeline guard), I re-ran
`run.sh --cuda coupledwide` on 11 rows (T4, strict, World switches): PASS, every row bit for
bit.

| row | old ms | new ms | change |
|---|---|---|---|
| drive | 12.55 | 4.07 | −68 % |
| bricks | 13.24 | 4.84 | −64 % |
| wall | 14.87 | 5.10 | −66 % |
| tumble | 12.70 | 4.27 | −66 % |
| rocks | 13.87 | 4.87 | −65 % |
| wall_s | 37.78 | 10.24 | −73 % |
| bricks_s | 47.13 | 14.08 | −70 % |
| apart1 | 32.35 | 7.83 | −76 % |

headon, pile2 and truss are within ±0.4 %.

## 5. The ring car's peak frame *(measured, CUDA T4, strict floats)*

The generated sedan on the wide passes with the list and fused aux work (`self_split=1`), from
the ring's saved states. Each dispatch's GPU ms a frame of 34 steps, medians of 10 frames.

| dispatch | step 300, driving | step 800, among bricks (peak) | growth |
|---|---|---|---|
| `wide_nodes` (Wide(2)) | 0.77 | 2.05 | +1.28 |
| `wide_hits` (Wide(7)) | 0.50 | 1.05 | +0.55 |
| `selfsplit_list_wide` | 0.98 | 0.95 | −0.03 |
| `wide_centred_nodes` (Wide(9)) | 0.49 | 0.49 | 0 |
| `selfsplit_pairs_wide` | 0.42 | 0.46 | +0.04 |
| `wide_beams` (Wide(3)) | 0.39 | 0.39 | 0 |
| `selfsplit_walk_wide` | 0.21 | 0.20 | 0 |
| `wide_centred_beams` (Wide(8)) | 0.19 | 0.19 | 0 |
| `wide_aux` (Wide(10)) | 0.05 | 0.12 | +0.07 |
| the frame (GPU) | 3.83 | 5.73 | +1.90 |

- There are 279 launches a frame at both points. The peak adds no launches; it is work inside
  two kernels.
- Step 1100 (wedged) is the same frame: 5.71 ms, nodes 2.05, hits 1.05.
- The authored sedan at step 800 shows the same shape: 5.10 ms, nodes 2.78 (55 %).
- **Where the growth is.** At step 800 the car touches 58 rigid proxies (the bricks). The node
  pass runs each node's coupling loop over them, and the hits pass tests more self contacts.

**Bounds by doing work twice** (memory: time-only bounds, bit for bit). A throwaway build ran
one part of the node phase a second time with a runtime zero folded in; never committed.
Step 800, best of 3 rounds:

| repeated work | frame ms | bound on its cost |
|---|---|---|
| none | 5.93 | — |
| the whole proxy loop, without its atomics | 6.68 | +0.74 |
| each candidate's sphere test and face test | 6.34 | +0.40 |
| the reactions' six atomics a contact | 5.99 | +0.06 (noise) |

So the node pass's 1.28 ms of growth is about 0.74 ms of proxy loop. About 0.40 ms of that is
the per-candidate sphere and face tests; the rest is the loop's walk over proxies. The atomics
cost nothing.

**Warm-up.** No cold pipeline was found on the peak frames. The cold-pipeline guard catches
any cold creation.

**The new profile tool's first reading** (coordinator, `PROFILE=1 run.sh --cuda`, the one-car
drive row; not re-run here):
- every wide pass is launch- or latency-bound (0.02–0.18 waves on the T4);
- the GPU idles 14 % of the frame between its 279 launches;
- one group barrier (explicit_beams.slang:438) takes a third of `wide_list`'s samples.

### Ranked: lossless ways to take 1 ms off the peak frame

Every item gives the same results bit for bit; nothing is dropped or coarsened.

1. **The node pass's proxy loop: lanes take their candidates** (up to about 0.7 ms). Today each
   node lane walks every proxy of its car and skips the far ones. Memory "scan-with-skip runs
   serial on GPU": a loop shaped "skip unless mine" runs its body once per lane. Instead:
   - build a per-step candidate list (node, proxy) once, from the broadphase the pass already
     has;
   - give each lane its own pairs;
   - keep the same per-node sum order (sorted by node, then proxy), so the sums are bit for bit.

   The bound says the loop costs about 0.74 ms at the peak and nothing while cruising. This is
   the single largest lossless item.
2. **The sphere and face tests: one pass, not two** (up to about 0.4 ms, part of item 1's
   bound). The in-flight one-pass hits work (another session) tests each candidate once. Ship
   that, or fold it into item 1's candidate list.
3. **Launch overhead: 279 launches, 14 % idle** (about 0.5–0.8 ms on the T4). Every wide pass
   runs at well under one wave. Ways to cut it:
   - CUDA graphs for the 34-step frame (same kernels in the same order, so bit for bit);
   - on WebGPU, fewer passes per step: the centred nodes and centred beams pair (0.68 ms
     together) already shares one shape.

   This is the cheapest to try on CUDA. Chrome's per-dispatch cost differs, so confirm it there
   last.
4. **`wide_list` (0.95 ms a frame, flat):** the barrier at explicit_beams.slang:438 takes a third
   of its samples. A list kept across steps with an exact invalidation test would give the same
   pairs with fewer builds; so would a barrier-free compaction (a warp-level prefix). This item
   is worth up to about 0.3 ms.
5. **Not worth it:** the reactions' atomics (≤0.06 ms) and the begin, rebase, end and close
   passes (0.02 ms together).

Items 1 and 3 together reach 1 ms with room. Item 1 alone is the only one that targets the
peak's own growth.

## 6. The community ETK on the wide passes *(measured, CUDA T4, strict floats)*

**The 2848 against 3800 beams gap.** It comes from the loader settings, not from the content.
- **The page** loads JBeam cars with `jbeam_vehicle_on(…, JbeamWheels::Raycast)` →
  `from_desc_jbeam_raycast`, with `{fast_inv_sqrt: true, drag: true, turbulence: true}`. Drag
  adds 476 `JbeamAeroTri` and 476 `JbeamAeroTri2` beam records: 2848 + 952 = 3800.
- **The old `explicit_ab` timing** loaded with `drag: false, turbulence: false`, which gives
  2848. It also dropped the slide nodes, through a local hack.
- **Now:** `explicit_ab`'s JBeam loader matches the page (`fast_inv_sqrt: true`, drag and
  turbulence on, raycast wheels), keeps the slide nodes, and prints the car's census.

The ETK census under the page loader:
- 457 nodes, 3800 beams, 508 triangles;
- 2 slide nodes;
- no wings, commands, brakes, shocks2 or triggers.

**Timing:** the crash scenario, 30 frames of 34 steps, the page's loader with the slides kept.

| path | GPU ms a frame | wall ms a frame |
|---|---|---|
| frame kernel, self split (`selfsplit_step_aero_wide`) | 9.97 | 15.61 |
| wide passes + list + fused (this branch) | 6.17 | 5.69 |

- That is −38 % GPU and −64 % wall.
- The two paths match bit for bit (every state word).
- Each matches the CPU reference: 0.000 mm rms, 4/4 broken, 341/341 bent.
- The earlier 6.51 against 5.02 ms used the old loader with the slides dropped. It is
  superseded.

## 7. Slide nodes on the wide passes *(built, default on)*

**Design.** `EB_SLIDES` is a define on the two existing wide modules that need it. There are no
new modules and no new pipelines.
- **`wide_nodes`** takes a slide slot's force once, at the top of `nodeUpdate`
  (`slideTakeForce`, into `gSlideTaken`). Each update form adds it where the frame kernel's
  `slideTake` would.
- **`wide_hits`** runs the slide nodes (`slideNode`, a lane each) after the self hits are
  applied, as the frame kernel does. On the frame's last step it syncs, then runs
  `slideSettle` per slot. The sync's condition is uniform: it comes from the step constant.
- **`wide_close` is unchanged.** Its budget could not take `slideSettle`.
- **The slide code moved, unchanged,** from `explicit_beams_aero.slang` into
  `explicit_beams_slides.slang` and `explicit_beams_slide_math.slang`. The aero modules include
  them where the code was, so their WGSL is byte-identical.

**Planner rule:**
- `wide_ok` admits an aero fleet whose only aero feature is slide nodes
  (`surface_fast::slides_only`).
- `vv_wide` stays off for aero fleets: its node pass has no slide take.
- The wide list for aero fleets uses the lane-based list and the aero walk and pairs.

**Kept the same for other cars.** Of 447 WGSL modules, only `explicit_beams_wide_nodes.wgsl` and
`explicit_beams_wide_hits.wgsl` changed. Every frame-kernel and aero module is byte-identical.
A car without slide nodes takes neither new branch: `FLAG_SLIDES` is off and no node has a slot.

**Proofs (CUDA T4, `ENGINE_CUDA_FMAD=0`):**
- `self_collision_paths::slide_nodes_frame_kernel_and_wide_passes_agree`: the generated sedan
  into a wall with two slide nodes (one holds, one breaks away). 40 frames bit for bit on five
  paths:
  - the frame kernel;
  - wide without the list;
  - wide with the list;
  - the frame kernel's self split;
  - wide with the list, fused.
- `slide_nodes_on_the_wide_passes_match_cpu`: the sedan parked with the slides, 1 s against
  the CPU reference. Results are the same wide and on the frame kernel:
  - rms 0.51 mm, max 1.97 mm (bars 3 mm and 1 cm);
  - the held node's distance to its rail is 138.45 mm on the GPU and on the CPU, against
    163.33 mm without slide nodes;
  - the weak node breaks away.
- The other `self_collision_paths` tests and `explicit_parity` pass (5 + 5).
- The ETK above: bit for bit against the frame kernel, and 0.000 mm against the CPU.
- **The ring states.** The generated sedan at 300, 800 and 1100 and the authored sedan at 800,
  wide against the frame kernel on this build: all four bit for bit (`explicit_replay --ab-switch wide`, 10 frames × 3 rounds). The frame kernel's sources are
  byte-identical to the base, so wide on this build equals the base's wide.
- **The scenario matrix, two builds** (`run.sh --cuda --base f55b83c8c`, 29 rows): PASS, all 29 rows bit for bit base against head, every row within −0.3 % to +1.1 % (12 rows, then the other 17; each build alternating, 3 processes).

**Build ratchets** on fresh WGSL, with the directory passed explicitly:
- `compile_cost --check`: 164 kernels, 0 failing.
- `--dup-check`: 0 failing.
- `inline_budget`: 0 past.
- `check.py`: ok.
- `fanout`, with fresh closures: within its lines. The allowlist gains one line per new file
  only: `slide_math` 64, `slides` 64 and `slides_only` 2. No existing limit was raised.

The first design, separate `_slides` modules, was dropped because it would have raised the
fanout and dup limits.

## 8. The count's records: the node phase takes its shapes *(built, default on)*

This is §5's item 1, built as the lossless form that fits the compile limits.

**What it fixes.** The count pass already finds, per node, every proxy shape the node is
inside and that shape's push direction (`cplFace`), in shape order. Then the node phase
(`cplContacts`) found them again: a sphere test and a face test for each listed or ranged
shape. That rescan is the "scan with skip" of §5. Every lane walks its candidate shapes, and
most of them are outside.

**Design.**
- **The count records what it found.** It writes a record per node into gNext
  (`gP.cplRec`, parameter word `coupling::W_CPL_REC`, `CPL_REC_WORDS` = 13 words a node).
  Word 0 is 1 + the shapes inside. Then up to `CPL_REC_CAP` = 3 entries follow, each a shape
  index and its direction.
- **The node phase reads it.** It reads word 0 at the node's start, so the load's latency
  hides under the beams' sum. It clears word 0 (one record per count). Then it runs the
  contact for exactly those shapes, in the same order, with the same directions.
- **The fallback.** A node inside more than 3 shapes, or any node with the records off, tests
  as before.
- **Same results.** The node phase sees the same shapes, order and normals, so the forces and
  sums are the same bit for bit.
- **Old fixtures.** `pad_records` extends their gNext, and `records_on` turns their planner
  word on, as a new upload's would be.

**Compile limits.** No limit was raised.
- The first version added 27 duplicated statements to 63 kernels. `cplCountShapes` is inlined
  at two or more sites of many kernels.
- The count helper now uses `select` for its conditionals and hoists the tests that can leave
  the loop. With the record code included, it is 311 statements, down from 315. For example,
  `wide_nocpl` duplicates 75 793 statements against its line of 75 795.
- A version that moved the bookkeeping into the callers failed the gate: the callers are
  duplicated in the `contact` and `selfsplit_list` kernels.
- A version that passed the cursor by pointer passed the gate, but only because Slang emitted
  two specialised copies of the helper under different names. The compiler duplication was
  real, so I did not use it.
- On fresh WGSL (explicit directory):
  - `compile_cost --check`: 0 failing;
  - `--dup-check`: 0 failing;
  - `inline_budget`: 0 past;
  - `check.py`: ok.

**Proofs (CUDA T4, `ENGINE_CUDA_FMAD=0`).**
- `self_collision_paths`: 6/6 pass.
  - `coupled_frame_kernel_and_wide_passes_agree` checks six paths against the frame kernel
    without records: the frame kernel with records, then wide without the list, with the
    list, and with the list fused, each with and without records. 40 frames bit for bit.
  - The new `coupled_slide_car_into_bricks_paths_agree` (the ETK-like state: the sedan with
    slide nodes, into 12 overlapping bricks): 30 frames bit for bit on the six paths.
- `explicit_parity` 5/5. `world` 7/7, including the CPU-coupled sedan into a box
  (early worst 6e-8 m).
- **The ring's peak states**, records on against off (`explicit_replay --ab-switch cplrec`,
  wide, list, fused), every state word compared:

| state | self split | GPU ms a frame, on | off | Δ | Wide(2) on / off |
|---|---|---|---|---|---|
| gen_800 | 0 | 5.655 | 6.035 | −0.38 | 1.696 / 2.115 |
| gen_800 | 1 | 5.553 | 5.934 | −0.38 | 1.673 / 2.093 |
| gen_1100 | 0 | 5.519 | 5.925 | −0.41 | 1.681 / 2.086 |
| gen_1100 | 1 | 5.565 | 5.966 | −0.40 | 1.690 / 2.104 |

All four are bit for bit. The bricks row profiled is −9.6 %, bit for bit.
- **The scenario matrix, two builds** (`run.sh --cuda --base 9d1155cda --head 009c2cea5`,
  29 rows): PASS, all 29 bit for bit. Faster rows: bricks −10.3 %, tumble −9.5 %, wall
  −4.2 %, bricks_s −2.3 %, wall_s −2.0 %. Every other row is within −2.7 % to +1.2 %, inside
  the noise threshold.

**Against the 0.7 ms target: about 0.4 ms reached, 0.3 ms short.**
- What is left of the coupling in the node pass: with the coupling turned off (a time-only
  bound, `cplon`), Wide(2) at gen_800 is 0.76 ms; with records it is 1.68 ms.
- Most of that ~0.9 ms is not the scan. The profile's hot lines are latency-bound: the record
  load, the vehicle header, the body loads, the fixed-point rounding of the reaction atomics,
  and the beams' sum.
- A larger record cap (8) measured the same as 3, so overflowing nodes are not the cost.
- §5 item 2 (one test, not two) falls out of this design: the count's face test is the only
  one now.

**What `cpl_plan` costs at the ETK's peak (0.7 ms; 0.18 ms otherwise).** This is from reading
the code, not measured. `cpl_plan` (`vehicle_coupling_query.slang`) runs one group per
vehicle, and its work grows with the candidates and shapes in the car's swept box:
- mode 1's duplicate scan, O(candidates) per candidate lane;
- the rank sort, O(n) per lane;
- `cplPlanShapes`' per-shape O(n) loops (first appearance, plane offsets);
- the hull plane records.

At the peak the ETK's swept box holds many more bricks than while cruising, and the cost
grows faster than linearly with them. A per-vehicle sort or hash in place of the O(n²) scans
would be the lossless fix (not built).

## 9. The plan's scan of every collider, a thread a collider *(built, default on, 2026-12-02)*

**What runs today.** After the rigid step, `cpl_plan` takes its colliders from `cpl_query`
(mode 1: the resting table the awake-indexed broadphase kept, O(nearby + awake)) or, when
the step did not keep that table, scans every collider itself (mode 0, loop 581): one
group of 256 lanes a vehicle, ~430 passes a lane on the ring's 110k colliders. Mode 0 runs
on the WebGPU World whenever the uniform grid left its awake-indexed pass (more than 15 %
awake: the ring settling, after the car hits it), after a host write, and always on CUDA's
World (no resting table there).

**The lead idea, rejected: query the full pass's grid.** The full pass's heads live in
binding 14 "before the contact hash and CSR reuse that region later in the step"
(`world_step.slang`), so keeping them until the plan needs a new region of binding 14 (a
head table, `gridHashSize()` words, ~1 MB) or a copy, a change to the rigid step's buffers.
And it is not enough by itself: the grid holds each collider at its cell at the step's
start, while the plan tests the poses after the step, so every collider that moved in the
step (each awake one, >15 % of the ring, ~16k) must still be tested by a list, as
cpl_query does with its moving list. The cost would be cells + ~16k tests a vehicle, with
memory kept alive in the rigid step.

**Built instead: `cpl_scan` (mode 2).** The same scan, wide: a thread a collider
(`ceil(colliders / 256)` groups), each testing its collider for every vehicle in the
broadphase with the scan's own test (`cplAccept` then `pieceAccept`, as `candTry`), and
appending the ones that pass to the vehicle's candidates (`cpl_query`'s room). `cpl_plan`
takes them exactly as it takes `cpl_query`'s. No rigid buffer is touched or kept alive.

**Why the records are identical, bit for bit.**
- *The same set.* Mode 0 keeps `{c < colliders : cplAccept(c, box) && pieceAccept(v, c,
  reach)}`. `cpl_scan` evaluates that predicate once per collider, on the same buffers
  (bodies and colliders after the rigid step; the vehicle's box and piece boxes from
  `cpl_bounds`), with the same function, so it lists exactly that set, each collider once.
- *Order does not matter.* Both paths then put the set into collider order before any
  record is written: mode 0 by rank (≤ 128) or the bitonic sort; the candidates by the
  duplicate walk + rank (≤ 16) or the sort with its run dedupe (each run of one keeps its
  only copy). A sorted list of distinct indices is unique, so every later record (bodies
  by first appearance, planes, shape ranges, share counts) is the same. The wake flag is
  an OR over the same set.
- *Overflow.* Past the shapes room mode 0 sets ST_SHAPES; `cpl_scan` past its candidates'
  room (3 × shapes) sets ST_SHAPES too, and the plan then sets it again. Either way the
  step fails, with the same status word.
- This consumption path is already proven equal to the scan word for word
  (`coupling_plan.rs`, shuffled and doubled candidates); the new test adds `cpl_scan`'s own
  lists, including scenes with most colliders far away and more than 15 % of them awake.

**Cost model.** Every collider's test once a step on all of the GPU's cores rather than on
one: ~110k threads, one collider's three records and its body's pose and speed read once
(about 14 MB), then a few multiplies per vehicle. On by default past
`SCAN_WIDE_MIN` = 4096 colliders (below that the extra launch costs more than the in-plan
scan saves; measured below); `RUBBLE_CPL_SCAN=plan` keeps the in-plan scan at any count,
`=wide` takes `cpl_scan` at any count (tests, A/B). Over 65535 groups (16.7M colliders) the
host uses the in-plan scan (same records).

### Measured *(CUDA T4, `plan_cost --far`, median µs a plan of 30 launches, one vehicle)*

`plan_cost --far N` adds N asleep free bricks 50 m from the car (none in its box) to K
bricks in it. **Before (the bound, by doing the work twice):** the in-plan scan at 110k
colliders is 831 µs at K = 58 (the ring's peak proxies) against 20 µs for the same plan
from `cpl_query`'s candidates; doubling the colliders to 220k doubles the work and adds
821 µs (1652 µs), identical records (hashes). So the scan is ~7.5 ns a collider, ~0.82 ms
at the ring's 110k on the T4 (the ~0.5 ms seen in Chrome on the M3 Max).

| scene, K | far colliders | in-plan scan | `cpl_scan` + plan | query (reference) |
|---|---|---|---|---|
| bricks, 0 | 110 000 | 822.8 | 90.2 | 6.1 |
| bricks, 58 | 110 000 | 830.8 | 106.7 | 20.2 |
| bricks, 256 | 110 000 | 844.1 | 116.6 | 29.5 |
| bricks, 1000 | 110 000 | 877.2 | 151.6 | 63.4 |
| bricks, 58 | 220 000 | 1651.3 | 183.5 | 20.2 |
| compound, 58 | 110 000 | 842.8 | 108.6 | 20.5 |
| bricks, 58 | 0 | 31.3 | 56.6 | 47.6 |
| compound, 58 | 0 | 14.3 | 24.4 | 20.6 |

- **The >15 %-awake case (the ring's 110k): 831 → 107 µs at the peak's 58 proxies, −724 µs
  (−87 %).** `cpl_scan` alone is ~85 µs at 110k (~0.8 ns a collider, all cores).
- **The normal case is unchanged:** the WebGPU World with its resting table runs
  `cpl_query` (the last column), not `cpl_scan`. Small worlds (the last two rows: no far
  colliders) would pay ~25 µs for the extra launch, so below 4096 colliders the plan keeps
  its own scan.
- Every row's records and share counts are the scan's word for word (`plan_cost` checks
  each; the hashes match the first run's for the same scene: e.g. bricks K 58 at 110k
  `a441aecb00577ffc` before and after).

**Proof (built, default on past 4096 colliders; `RUBBLE_CPL_SCAN=wide|plan` forces either).**
`coupling_plan` (K 12…1000, far bricks a third awake and moving, two cars, an overflow case
whose status must equal the scan's), `world`, `explicit_parity` and `self_collision_paths`
pass on Modal, default and `ENGINE_CUDA_FMAD=0`, with and without `RUBBLE_CPL_SCAN=wide`. The
29-row two-build matrix against `claude/cpl-emit-linear` is bit for bit on every row, every
delta within ±0.3 %. `--world --cuda` drive/bricks/rocks end on the same hashes forced wide or
plan. On the Mac: engine-world's broadphase test compares `cpl_scan`'s plan with the scan's
word for word; engine-metal `explicit_parity`/`explicit_drive_parity` pass.

### 9b. The node pass's candidates, bounded again *(not built: under the bar)*

The node pass's proxy loop already reads the count pass's records (§8) whenever a node has
any. To bound it on today's tree, I ran that record loop a second time in `cplContacts` (a
copy without atomics, folded in only on an impossible NaN payload, so the results stay bit for
bit). A two-build CUDA A/B (`ENGINE_CUDA_FMAD=0`, 8 coupled rows, all bit for bit) gives
+0.00 to +0.08 ms a 34-step frame, i.e. at most ~2 µs a step (bricks +0.067, rocks +0.077,
wall +0.056, drive +0.006, headon +0.027, bricks_s +0.059, clash8 +0.009, side −0.25 noise).
The whole loop costs at most that much, well under the 0.15 ms bar, so "lanes take their
candidates" is not worth building. The ring's own states were not in this A/B.

## Follow-ups

- **A readiness gate for the frame kind** (owner's follow-up, 2026-12-02; not built). The
  planner would choose a frame kind only among modules that are `pipeline_ready`, with a
  blocking fallback. `explicit_beams_wide_nosurf` could then be deferred on the ring page:
  −27.9 s of predicted cold load, 59.5 → about 31.6 s.
- **The combined re-run with `claude/ring-impact`'s coupling-hit change.** Its change runs in
  the wide aux pass and `wide_nodes` too. Once it returns: the ring states for both cars at
  300/800/1100 and the lone-car coupled rows, bit for bit against the frame kernel.

- **A possible inconsistency in the frame kernel (pre-existing, not changed here).** The
  segmented frame's path (`EB_FRAME_SEG`) passes `origin` to `slideNode`; the main path passes
  `SLIDE_FRAME`. Check which one is meant.

## Not done here (the Mac and Chrome rung)

- The Mac wgpu suites: `explicit_rigid_gpu`, `explicit_beams_bitwise`, engine-world
  `explicit_vehicles`, and `engine-metal` parity (`explicit_parity.rs`'s coupled test asserts
  `!is_wide()` on a small procedural car, which still holds there).
- `engine-metal` `vehicle_parity` after the slide-node change (§7): `wide_nodes` and
  `wide_hits` changed for every wide car. Asked of the coordinator; no Mac GPU from here.
- Chrome's module validation (`explicit-wgsl-check.mjs`), the ring page's peak gate (with
  `runConfig.coldPipelines`), and the measured cold load.
