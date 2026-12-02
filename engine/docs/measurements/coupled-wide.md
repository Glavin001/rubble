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

## Follow-ups

- **A readiness gate for the frame kind** (owner's follow-up, 2026-12-02; not built). The
  planner would choose a frame kind only among modules that are `pipeline_ready`, with a
  blocking fallback. `explicit_beams_wide_nosurf` could then be deferred on the ring page:
  −27.9 s of predicted cold load, 59.5 → about 31.6 s.
- **The combined re-run with `claude/ring-impact`'s coupling-hit change.** Its change runs in
  the wide aux pass and `wide_nodes` too. Once it returns: the ring states for both cars at
  300/800/1100 and the lone-car coupled rows, bit for bit against the frame kernel.

## Not done here (the Mac and Chrome rung)

- The Mac wgpu suites: `explicit_rigid_gpu`, `explicit_beams_bitwise`, engine-world
  `explicit_vehicles`, and `engine-metal` parity (`explicit_parity.rs`'s coupled test asserts
  `!is_wide()` on a small procedural car, which still holds there).
- Chrome's module validation (`explicit-wgsl-check.mjs`), the ring page's peak gate (with
  `runConfig.coldPipelines`), and the measured cold load.
