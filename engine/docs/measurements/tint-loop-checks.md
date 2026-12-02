# Tint's loop and index checks in the members' step (plan; branch `claude/tint-loop-checks`)

Status 2026-12-02: prepared, nothing built or measured on this branch. The other session's
native Metal emulation of Chrome's checks puts `split_member` at +2.1-2.6 ms a frame, about
1.5 ms of it loop bounds; `split_group_levels` +0.6, `split_tests` +0.5-0.7, `fleet_plan`
+0.25. (The Metal profile's per-kernel lines for split_tests, fleet_plan, fleet_front and
fleet_post are artefacts of empty indirect passes: not used here.)

## What Tint emits (read from Dawn's sources, 2026-12-02)

- **Loops.** The IR transform `PreventInfiniteLoops`
  (`src/tint/lang/core/ir/transform/prevent_infinite_loops.cc`) gives every loop that
  `LoopAnalysis` cannot prove finite a `vec2<u32>` counter `tint_loop_idx`, set to
  (0xFFFFFFFF, 0xFFFFFFFF) at the loop's entry; the body starts with
  `if all(tint_loop_idx == vec2(0)) { break; }` and the continuing block decrements the low
  word and carries into the high one: per pass a compare and a decrement with carry, two
  more live registers per open loop, and the init at each entry. (The 2024 volatile-bool
  guard, `TINT_ISOLATE_UB`, was replaced by this; the MSL printer itself emits a plain
  `while(true)`.) Expected output: `test/tint/loops/loop.wgsl.expected.msl`. This is the
  same as wgpu/naga's forced loop bound (§8.48 mask 2), which the native Metal build keeps
  by default: so these levers show on native Metal too.
- **Which loops are proven finite** (`src/tint/lang/core/ir/analysis/loop_analysis.cc`): an
  integer index declared in the loop's initializer, stored only once, in the continuing
  block, as `i + 1` or `i - 1`; the body's first `if` compares it (`<`, `<=`, `>`, `>=`)
  with a *constant* and exits. Slang's WGSL never has that shape: no `for` and no
  `continuing`, the counter declared before `loop` and incremented in the body (often
  twice, at a `continue`), and our bounds go through `ebEnd` (runtime values). So all 127
  loops of `explicit_beams_selfsplit_member_vv` get the counter, constant ones included.
- **Index clamps** (`src/tint/lang/core/ir/transform/robustness.cc`): each access whose
  index may be out of range becomes `min(i, len - 1)`, len from `arrayLength` (runtime-sized
  storage arrays) or the type (fixed arrays, vectors, matrices); function, private and
  workgroup arrays always checked. Skipped only when integer range analysis proves the
  index in range (on by default on Metal: "[msl] Enable range analysis by default"). Range
  analysis (`integer_range_analysis.cc`) knows constants, `local_invocation_id/index`
  within the workgroup size (in the entry point), loop indexes of the finite shape above,
  `+ - * / % << >>` (with constant right sides for `%`), `min`, `max`; not `&`, `|`, and not
  across calls. So a constant index (an unrolled loop's `P[x]`, `keys[k]`) is not clamped;
  `lane` passed into a helper is.
- **Integer division**: Tint's polyfill guards `/` and `%` (a zero divisor; signed
  `INT_MIN / -1`); on Metal also the `fix_u32_div_mod` workaround (a zero from the internal
  immediate block, 2026-08). 36 in the members' module: small.

## Inventory of the members' module (static, from its WGSL)

`explicit_beams_selfsplit_member_vv` (entry `explicit_beams_split_member`): 401 functions,
127 loops (all counted by Tint), 1,285 non-constant storage indexes, 294 workgroup indexes,
36 integer divisions. Loops by kind: strided over nodes, beams, triangles or candidates
(step `LANES`); serial per lane over a runtime count (a node's beams, the wheels, the hit
list); and constant short loops (3, 4, 6, 7, 8, 16 passes) that Slang leaves as loops.

## Levers (each its own commit, each bit for bit: the same operations in the same order)

- **L1, loops not entered when their passes do nothing** (commit "L1"): the box-slot loops
  of `nodeUpdateShapes` / `nodeUpdateCoupled` (ids 1034, 1035) with no box slot and no
  guard; `tryContact`'s spawn exclusions with none; `beamSum`'s tail (id 3) with no beam
  left. Saves one counter init and test per skipped entry. Left out: `groundBoxContacts`
  (its first pass is the ground: never empty), `liveAt` (a node has beams).
- **L2, short constant loops unrolled** (commit "L2", `[ForceUnroll]`): `triangleDead`,
  `fkTrackVehicle`'s maxima, `piecesTrack`'s axis loops and both 8-key loops, the 6-word
  box stores. No loop is left, so no counter, and their constant indexes lose their clamps.
  Watch the compile ratchets: the members' module is at the compile limit.
- **L3, two items a pass** in the beam pass (id 146, ~17 passes a lane a step) and the node
  passes: half the counter work, and two items' loads in one body. Each item writes only its
  own slots (the beam forces are summed per node in a fixed order), so bit for bit. Not
  written yet: after the census.
- **L4, fewer distinct indexes** in hot bodies (one vector load where two are read).
- **L5 (measure first)**: Slang's loop shape. A WGSL post-pass that moves a constant loop's
  increment into `continuing` would let Tint prove it finite; fragile, and the hot loops
  have runtime bounds anyway, so only if the census shows constant loops matter.

Bound until the census: about 0.7-1.2 ms of split_member's 2.1-2.6 ms in Chrome (L1+L2
0.45-0.75, L3 ~0.2, L4 0.1-0.3); the ceiling is the 1.5 ms of loop bounds.

## The loop census (measurement only)

`explicit_beams_census.slang` defines `EB_LOOP_CENSUS` over the shipped source: `ebEnd` /
`ebEndMost` add one entry and the granted passes to the loop id's words, `EB_PASS` one pass.
The words sit right after the loop-cap flag, appended and marked by the host when
`RUBBLE_LOOP_CENSUS=1` (`loop_census_pad`); no mark, no writes. engine-cuda builds it with
`ENGINE_CUDA_EB_SRC=explicit_beams_census.slang` (an ENGINE_* name, so Modal builds get
it); `explicit_replay` prints it with `RUBBLE_REPLAY_LOOP_CENSUS=1`. The counts are
backend-independent (the same kernels on the same state), so CUDA serves.

## Commands (from `engine/`; each under an alarm, one GPU job at a time)

1. Tint's MSL for the members' module (Mac, Chrome; checks the counter and clamp counts):
   ```sh
   cargo run -p engine-webgpu-lab --release --example explicit_wgsl_dump -- --fast
   cd crates/engine-webgpu && EXPLICIT_WGSL_DIR=generated/explicit-wgsl-fast \
     EXPLICIT_WGSL_ONLY=explicit_beams_selfsplit_member_vv EXPLICIT_WGSL_DUMP=../../out/tint/member.msl.log \
     node --experimental-websocket explicit-wgsl-check.mjs
   grep -c tint_loop_idx ../../out/tint/member.msl.log; grep -c 'min(' ../../out/tint/member.msl.log
   ```
2. The census on CUDA (Modal T4), rows lab8_t18, pile8, derby8 (`derby20_t5` if no derby8
   fixture), headon:
   ```sh
   ENGINE_CUDA_EB_SRC=explicit_beams_census.slang ENGINE_CUDA_FMAD=0 FRAMES=4 \
     MODAL_OPTS="--env RUBBLE_LOOP_CENSUS=1 --env RUBBLE_REPLAY_LOOP_CENSUS=1 --env RUBBLE_REPLAY_PERF_SET=268435460 \
     --env RUBBLE_REPLAY_PERF2_SET=4 --sedan $PWD/../out/gen/sedan_new" \
     tools/scenario-matrix/run.sh --cuda perf=0 lab8_t18 pile8 derby20_t5 headon
   ```
   The replay prints the census in place of the A/B (`loop ID: entries .. passes ..` a
   frame), so the matrix's verdict lines fail by design; read the log. ENGINE_* variables
   reach the build (gpu_run.sh), the rest go to the replay with `--env`. The census build
   compiles every module again (its own sources): a local nvcc build, minutes.
3. Native Metal A/B with Chrome-like checks (every wgpu check on both sides; ask the
   per-backend-schedule session for its "all Tint-style checks vs none" mode and use it if
   it differs): a kernel-only edit against main's modules,
   ```sh
   RUBBLE_SHADER_CHECKS_OFF=0 EXTRA="--ab-kernel-dir <main build>/wgsl" tools/scenario-matrix/run.sh kernel \
     pile8 headon lab8_t13 lab8_t18
   ```
4. CUDA two-build, every row (native must not get slower):
   ```sh
   ENGINE_CUDA_FMAD=0 MODAL_OPTS="--pack 5 --env RUBBLE_REPLAY_PERF_SET=268435460 --env RUBBLE_REPLAY_PERF2_SET=4 \
     --sedan $PWD/../out/gen/sedan_new" tools/scenario-matrix/run.sh --cuda --base origin/main --head HEAD \
     <the 29 rows> lab8_t13 lab8_t18 mountain20_late
   ```
5. Ratchets: `python3 tools/build-time/check.py`, `inline_budget.py`,
   `compile_cost.py --check`, `compile_cost.py --dup-check`, `fanout.py`; the loop-cap
   census `cargo test -p engine-webgpu --test explicit_loop_cap`; Metal
   `cargo test -p engine-metal --test vehicle_parity` (fast-math codegen moves with any
   kernel edit).
6. Chrome (last, small): `EXPLICIT_WGSL_MODULES_ONLY=1 node --experimental-websocket
   explicit-wgsl-check.mjs` (Tint's validation), then the lab page's lab8-gen and derby8-gen
   peak step, levers on against off.
