# Destruction on every backend: where the work stands (2026-11-30)

For an agent picking this up. Branch `claude/destruction-on-cuda`, PR
[Glavin001/rubble#164](https://github.com/Glavin001/rubble/pull/164). The goal, the plan
and the measurements are in the documents under "Read first"; this file is the state and
the open work.

## The goal

A destructible city that runs from one source on WebGPU (the browser), Apple Metal and
CUDA (Linux, no Vulkan), handling standing loads (a building, lost supports) and dynamic
impacts (projectiles, rams) in real time, as close as possible to the CPU reference solver
(`stress-ref`). Modal's CUDA GPUs are used to fan tests out and to optimise the kernels.

## Read first

| What | Where |
|---|---|
| The CUDA port: what runs, the plan's steps C0 to C7, every verdict | `engine/docs/world-on-cuda.md` |
| CUDA frame times, where the time goes, the two-build gate, sanitizers | `engine/docs/measurements/destruction-cuda-profile.md` |
| Every model scored against the CPU reference (34 scenes) | `engine/docs/measurements/destruction-scorecard.md` |
| Why each model scores as it does, and the opt-in options | `engine/stress-oracle/findings/{blast-gpu-standing-loads,load-path-strike-overbreak,strike-force-from-structure-response,strike-plug-and-passage,lost-support-in-the-fracture-world}.md` |
| Rules that bind this work | `AGENTS.md` (forward-only destruction, lossless optimisations, no dependence on `inspiration/`) |

## What is done (all in PR #164)

- **One source for the fracture world.** `engine/stress-oracle/crates/stress-layout`
  (no GPU types) holds what the stage does as data: the dispatch order (`plan.rs`), buffer
  set-up (`fracture_setup.rs`, `ingest_setup.rs`, `blast_setup.rs`), per-frame host writes
  (`fracture_writes.rs`, `blast_writes.rs`), binding tables, host events
  (`host_events.rs`). Each host composes these helpers and may tune on top.
- **wgpu host** (`stress-gpu`: `GpuFracture`, `EngineIngest`, `BlastFrame`) replays the
  plan. `STRESS_FRACTURE_RECORDER=legacy` keeps the old hand-recorded path as a reference.
- **CUDA host** (`engine/crates/engine-cuda`, feature `stress`: `CudaFracture`,
  `CudaFractureWorld`). All four models run on a T4: `threshold`, `load_path`,
  `impact_local`, `blast_gpu` (vibe-land's GPU stress solver), plus crushing and the
  in-step contact fracture. Two runs of every matrix row are bit for bit.
- **Scorecard** against the CPU reference: standing loads, lost supports, impacts.
  Headline: load path with in-step contact fracture 93 / 86–87 / 73; threshold
  63 / 48 / 43; `blast_gpu` 69 / 46 / 53.
- **Opt-in options, all off by default:** the strike's verdict rules
  (`--impact-response split|pulse|energy|pulse_line|pulse_plug`), the host's lost-support
  calls (`remove_chunks`, `set_supports`, per-chunk loads), `--section-bending`, and the
  faster contact merge (`STRESS_INGEST_MERGE=tile`).
- **With every option off the branch equals main**, checked against main's own build.
  At b1bf3814f: 20 of 20 native bench rows equal in every reported value; the Chrome lab's
  cells match. Again at a3263e2fb (2026-11-30, after main's active-scaled contact ingest
  and strike and crush gating were ported into the plan, below): 20 of 20 rows under the
  plan and 20 of 20 under the legacy recorder; nine `engine-world` destruction suites the
  same test for test. See "With every option off, equal to main" in `world-on-cuda.md`.
- **Main's 2026-11-30 ingest and gating (its pull request 167) in the plan.** Main changed
  what the stage dispatches: the ingest's rows, record passes and awake-body copy are
  indirect, sized by prep kernels (`ingest_prep_*`, counts in `RowCounts` words 512..523,
  copied to `ingest_setup::Buffer::Indirect`); a frame's strike kernels are sized by
  `fr_strike_gate` and its crush bonds and mark by `fr_crush_bonds_gate` (triples 25..33).
  `plan.rs`, `ingest_setup.rs` and both hosts carry it; the CUDA fixtures were written
  again (their buffers changed).

## Rules learned here (keep them)

- **Prove "off = main" against main's own build, on every value the bench reports.** A
  digest of bond states and bodies was equal while one float (the load path's peak
  utilization) differed in its 7th digit. The cause was a kernel rewrite thought to be
  bit for bit. Anything that changes a default result goes behind an option that is off.
- Compare on the WGSL path (`STRESS_GPU_SHADERS=wgsl`): main's Metal library path cannot
  build its stress pipelines (fixed in this PR).
- Chrome lab cells with joint bonds (`d6`) vary run to run on one build; do not read a
  difference there as a regression without repeating it.
- When main edits the stage's dispatch order (stress-gpu `fracture.rs`, `ingest.rs`), git
  merges it into the legacy recorder only. Port it into `plan.rs` by hand, then compare the
  two recorders (`STRESS_FRACTURE_RECORDER=legacy`) and main on the bench, and write the
  CUDA fixtures again (`engine/tools/destruction-matrix/make.sh`; the four committed ones
  too) when a buffer's size or a binding table changed.
- After a merge into this branch run `cargo test -p engine-cuda --release --features
  stress` (it needs slangc: use the build container, below). Its counts of entries and
  parameter banks are asserted and CI fails on them.

## How to run things

All from the repository root unless said. Every command gets a cap of 5 minutes and stdin
from `/dev/null`; a script that starts Docker must be killed by process group and
`docker ps` checked afterwards. One GPU job at a time on the Mac
(`engine/scripts/with-gpu-lock.py --limit N -- env RUBBLE_GPU_LOCK=0 CMD`).

```bash
# The fracture world's bench on the Mac (from engine/stress-oracle):
cargo run --release -p stress-rubble --example stress_bench -- \
  --solver fracture-gpu --set shots --config load_path

# The scorecard (reference on Modal's CPUs, real-time rows on the Mac):
engine/stress-oracle/scripts/destruction_scorecard.sh

# CUDA: the destruction matrix on a T4 (one build, or two builds head to head):
engine/tools/destruction-matrix/run.sh
engine/tools/destruction-matrix/run.sh --base REF --head REF

# CUDA tests on a T4 (local Docker build, then Modal). The fracture world launches no
# vehicle module, and their fatbins take most of an emulated build:
ENGINE_CUDA_EXPLICIT_MODULES=none engine/tools/modal/run_cuda_tests.sh \
  --features stress --tests fracture_world,fracture_kernels
#   add: --sanitize synccheck --filter bit_for_bit      (or memcheck)
#   add: --env STRESS_INGEST_MERGE=tile                 (the opt-in merge)

# Regenerate the stress shaders after editing a .slang (output is checked in):
engine/stress-oracle/crates/stress-gpu/scripts/compile_shaders.sh
node --experimental-websocket engine/stress-oracle/crates/stress-gpu/scripts/chrome_wgsl_check.mjs

# The lab's matrix in Chrome, on a built site (engine/scripts/build-web.sh):
node --experimental-websocket engine/crates/engine-webgpu/fracture/lab-matrix-check.mjs \
  --site "$PWD/engine/web-dist" --scenes cuboid,arch,house,crush-wall
#   --site must be an absolute path with no `..` in it (the checker's server refuses it).
```

To compare with main: build `stress_bench` in a second worktree at `origin/main`, run the
same `--set shots --config PROFILE` on both with `STRESS_GPU_SHADERS=wgsl`, and compare
each JSON line's `digest`, `broken_bonds`, `fragments`, `ram` and `profile` fields.

## Open work, in the order I would take it

1. **Sanitizer cover for the opt-in kernels.** The host-event kernels (`fr_host_*`) and
   the plug kernels (`fr_gp_*`) have no CUDA fixture, so no sanitizer run reaches them.
   Write fixtures with `stress-rubble/examples/fracture_fixture.rs` (lost supports on, and
   `pulse_plug`), add them to `engine-cuda/tests/fracture_world.rs`, run both sanitizers.
2. **Why the tile merge differs.** `ingest_merge_tile` is claimed to do the same
   operations in the same order as `ingest_merge`. On Metal it does not give the same
   floats. Find whether its record order differs or the compiler contracts the arithmetic
   differently; if it can be made bit for bit, it can become the default by the owner's
   decision. On a T4 it is worth 5–12 % of a frame.
3. **`World` on CUDA** (plan step C5, not started). `engine_world::World` is concrete
   over `WgpuSim`. Make it generic over the rigid host (`World<H: RigidHost = WgpuSim>`,
   the trait is started in `engine-exec/src/rigid_host.rs`) so the `engine-world` suites
   run on CUDA. Crushing through `World`, blast pressure, support loss and the city need
   this. The city also needs the sleep archive, the awake-indexed broadphase and
   `pose_pack` on CUDA (C7).
4. **Lost-support calls on `World`.** They exist on the fracture world (both hosts) only.
5. **Impact accuracy** (scorecard impact 73 for the best default; findings name the
   causes): pieces freed by a strike do not act as strikers; city hits need a short-pulse
   response; rams need softening inside the solve.
6. **First-load compile time in a windowed Chrome.** Headless load time equals main's,
   but a headless Chrome arms no GPU watchdog. Use
   `engine/tools/vehicle-lab/sync-pipelines.js` as a preload.

## The owner's decisions, not an agent's

- Turning any opt-in option on by default (`pulse_plug`, the tile merge, section bending,
  lost-support behaviour), and which model is the default.
- CI cannot run the GPU tests: the repository has no `MODAL_TOKEN_ID` /
  `MODAL_TOKEN_SECRET` secrets and no `cuda` label. They were run by hand on Modal.

## Known, the same on main, not changed here

- `engine-world` `threshold::cuboid_house_breaks_and_splits_as_in_the_lab` fails.
- At main's a3263e2fb (each fails the same on main's own build):
  - `coupling::ingest_rows_persistent` binds 9 storage buffers and the ingest builds it
    always, so a device held to WebGPU's default of 8 cannot make an ingest: stress-gpu
    `fracture` (2 tests) and stress-rubble
    `threshold_crush::eight_storage_buffers_run_the_lab_without_crushing` panic on it;
    `engine-world` `crush::eight_storage_buffers_place_without_crush_and_refuse_crush`
    does not finish in 280 s.
  - `engine-world` `destruction`: `destroying_a_destructible_removes_its_bodies` (1,427
    body commands against `max_commands` 1,024) and `threshold_model_names_what_it_needs`
    (an error expected, none given); `threshold::limits_fail_loudly` (the same).
- stress-rubble `fracture_models` fails at random when its tests run in parallel (the
  rigid engine's `threshold frame` pipeline is invalid); 11 of 11 pass with
  `--test-threads 1`.
- `stress-rubble/tests/contact_fracture.rs` does not compile.
- 2026-12-01 (PR #171): fixed: the ingest builds `ingest_rows_persistent` only where the
  device allows 9 storage buffers (a persistent-contact threshold destructible is refused by
  name otherwise); `destroy_destructible` wakes the sleeping pile once after all its bodies
  (no 1,427 wake commands); the two refusal tests ask for compact contacts (persistent ones
  are accepted since `ced9ccbd2`); `contact_fracture` compiles; `contact_fracture` and
  `fracture_models` hold `stress_gpu::gpu::serial()` (parallel test threads ran the GPU out
  of memory: "pipeline ... is invalid").
  `cuboid_house_breaks_and_splits_as_in_the_lab` compares the strike, not the settling: the
  house's loose roof lands in frame 2 on the ridge beam at 97.1 % (World) and 100.6 % (lab)
  of its bonds' 12 kN (`known-bugs.md`).
  `CuboidOptions::seated_roof` (off by default; the lab's "Seat the roof") starts the roof on
  its supports: ridge peak 5.7-6.7 kN, settling at 4.0 kN, nothing broken in either host.
- Lab cells that break nothing: `impact_local` on `cuboid`; `d6` and `threshold` on
  `glass-tower`. `crush-wall × d6` overflows (`Overflow(256)`).
- `city.html`: the War action errors from `destroyBody`.
- PR #91 (CCD on the stress path) conflicts with main and edits the same kernels as this
  work (`fracture.slang`, `coupling.slang`); whoever rebases it must regenerate the
  shaders and rerun the comparison with main.
- A possible race in `il_carry` (an intermittent `impact_local` digest with CCD on).
