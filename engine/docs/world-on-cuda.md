# The World on CUDA

`World`, the stress solver, the scorecard, the films and their tests run on NVIDIA GPUs through
CUDA with the code every other platform runs. `engine-cuda-device` is a `wgpu::Device` whose
buffers are CUDA memory and whose dispatches launch the CUDA build of the same Slang kernel;
`engine-gpu` hands it out for `RUBBLE_GPU=cuda`. It holds no physics, no scene and no list of
features. What differs from WebGPU and Metal, with the reason of each: `platform-differences.md`.

## Build and run

A build with the `cuda` feature needs slangc and nvcc (`tools/cuda/install_linux_toolchain.sh`;
on a Mac the scripts below build in Docker). The kernels are compiled at build time into one
file (`kernels.cudalib`, about 215 MB with the T4's code) the program reads from where it was
built, or from beside itself where it was sent; `engine-gpu/cuda-embed` puts it inside. A kernel
whose CUDA source and flags were compiled before is taken from `ENGINE_CUDA_FATBIN_CACHE`.

```bash
cd engine
# World's shared tests on a machine with an NVIDIA GPU, and on Modal's T4
tools/platform-tests/run.sh cuda
tools/modal/platform_tests.sh cuda
# Anything else of the workspace on Modal: the cuda feature in the selection picks CUDA
tools/modal/gpu_run.sh -- -p engine-world --features cuda --test live_scale
# The destruction matrix: every strength model, crushing, the quiet gate, 10,560 chunks
tools/destruction-matrix/run.sh
```

The scorecard on any platform is `stress-oracle/scripts/platform_scorecard.py` with a
`stress_bench` built with that platform's features; `platform_agreement.py` beside it holds two
platforms' runs to tolerances set before either ran.

| Variable | What it does |
|---|---|
| `RUBBLE_GPU=cuda` | asks for CUDA; anything else then is an error |
| `RUBBLE_CUDA_PROFILE=1` | each kernel's GPU time, launches and mean, printed when the device closes |
| `RUBBLE_CUDA_INDIRECT=host` | an indirect dispatch reads its counts back to the host (the plain way, to compare) |
| `RUBBLE_CUDA_KERNELS=FILE` | another kernel library than the program's own |
| `ENGINE_CUDA_SYNC=1` | waits after every launch: a fault names its kernel, and so does a loop that does not end |
| `ENGINE_CUDA_FMAD=0` (build) | strict floats: no fused multiply-add |

CUDA only computes. A film is simulated on CUDA and drawn on whatever the machine can draw with,
and says both.

## Measured (Tesla T4, 2026-12-30)

**Against the CUDA host of the fracture it replaced** (deleted since), 17 rows of the destruction
matrix, 60 to 250 frames each: broken joints, bodies and events bit for bit equal on every frame.
Wall-clock median, ms a frame, World's device / the old host:

| Row | ms | Row | ms |
|---|---|---|---|
| wall_shot_spall.threshold | 4.08 / 2.22 | house_breaks.threshold | 2.99 / 1.67 |
| wall_shot_spall.load_path | 3.52 / 3.29 | house_idle.threshold | 1.86 / 1.18 |
| wall_shot_spall.impact_local | 1.72 / 1.51 | crush_wall.threshold | 3.01 / 2.25 |
| wall_shot_spall.blast_gpu | 3.01 / 2.78 | plate_weight.load_path | 1.68 / 1.43 |
| wall_shot_spall.blast_wide | 5.56 / 5.14 | wall_row_shot.threshold | 2.92 / 2.70 |
| wall_shot_gated.threshold | 2.54 / 3.01 | shot_grid.threshold | 3.73 / 3.49 |
| wall_shot_gated.load_path | 4.19 / 3.04 | b8_sudden.load_path | 1.93 / 1.67 |
| wall_shot_late.load_path | 3.26 / 3.01 | house_settlement.threshold | 1.85 / 1.53 |
| wall_row2_ball.window | 9.92 / 7.57 | | |

World's device is slower in 16 of 17, by 0.2 to 2.4 ms. The time is the host's: the GPU's own time
is about the old host's whole frame, and a small scene is some 240 launches a frame at 5 µs or more
each. Fewer launches is speed work, for every platform, and comes after this.

**Scale** (`live_scale`): 11,004 to 11,379 awake bodies with destruction, built in code and
stepped live: 10.4 ms a step at the median, 42.1 at the 99th percentile, 46.5 at worst.

**The same answers as other platforms:** `measurements/platform-agreement.md`.

## What a CUDA build must hold to

- **Indirect dispatch.** CUDA has no indirect launch. Each indirectly dispatched kernel gets a
  second entry (`engine_slang_build::cuda_layout::grid_stride_entry`) that reads the group count
  the GPU wrote, launched over a fixed grid without a host wait. Each index runs the same code
  once, so the result is the indirect dispatch's, bit for bit.
- **Atomics.** Slang lowers `Atomic<T>.load()` and `.store()` to plain accesses, so kernels are
  built with `-Xptxas -dlcm=cg`: a block never reads a stale L1 line of a counter another block
  changed in the same launch. About 12 % of a rigid step.
- **Deferred loads.** Slang's CUDA output can load an element after a store to it. The build
  fails on one (`deferred_load_hazards`); the fix is in the shared source: use the value before
  the store.
- **`workgroupUniformLoad` is a barrier only in WGSL.** Slang makes it a plain read elsewhere, so
  a thread can read before thread 0 has written; the threads then disagree on a loop's end and the
  kernel never returns. Shared code gives the other targets the barrier (`blast_sum_read`).
- **Bounds.** WebGPU clamps an index out of range; CUDA does not, and the kernel faults. A debug
  build of the same source says which buffer and index instead (`ENGINE_CUDA_CHECKED=1` at build
  time). Bugs WebGPU had hidden were found this way and fixed in the shared code.


## The loops of the fracture kernels

The loop audit of these kernels (2026-11-28, the 13 modules and what they import). Of
their 269 loops, 262 are `for` loops over a plain counter against a fixed limit or a
size the host set. The other seven:

| Loop | Ends because | Cap |
|---|---|---|
| `coupling.slang:348`, the insertion sort's inner `while` | `b` steps down to the segment's start | the segment's length |
| `fracture.slang:498`, `find`, and `fr_uf_union`'s retry | the parent chain ends at a root; the hook succeeds | `guard < 2^20` (since 2026-11-28 reported as `C_ERROR` 4, as the retry already was); `guard < 4096` |
| `blast_native.slang:290`, the solve's iterations | converged or failed | `params.max_iterations` |
| `blast_topology.slang:335`, `sort_list`'s `span` | `span` doubles past `n` | none needed below 2^31 items |
| `blast_topology.slang:77`, `find` | a parent only ever moves to a smaller root | `guard < params.node_count`, reported in `topo`'s "union did not settle" word (`t_total() + 3`) |
| `fracture.slang:2271`, `il_run`'s rounds | every round passes a further interval's end, at most the tube's count of rounds | `count + 1` rounds (`group_uniform`), reported as `C_ERROR` 256 |
| `blast_motion.slang:539`, the levels | a round that levels no node ends it, at most the island's node count of rounds | `n1 - n0 + 1` rounds (uniform: the island record is), reported as `FRAME_ERROR_TOPOLOGY` |

The last three ended only by an argument about their data, so a corrupted table (a
parent cycle, a list that never empties) would have run them for ever. Since 2026-11-28
each has a cap it can never reach when its data is sound, so results are bit for bit
unchanged (the stress suites print the same numbers before and after; Chrome compiles the
three modules). Reaching a cap sets a status word: `fracture::Counters::error` and the
island frame's error reach the host; `topo`'s word at `t_total() + 3` (bt_union's retry
writes it too) is not read by the host yet.

## The older host, for soft-body vehicles (`engine-cuda`)

Soft-body vehicles on CUDA still run through `engine-cuda`: `CudaSim` (the rigid step),
`CudaExplicitBeams` and `CudaWorld` (`tools/scenario-matrix/run.sh --world --cuda`), which replay
the same schedules (`engine_exec`) from saved states. It is the one part of the engine with a CUDA
host of its own; `World` above does not use it. What follows is its record.

Measured on 2026-11-21 on a Modal T4, strict floats.

**C0, baseline.** The 10 CudaSim tests pass on the branch as it was. 10k awake columns:
1.82 ms a step, 7.1 host waits a step. One run: 6.1 container seconds, $0.0018.

**C1, the rigid step without host waits** (`engine-cuda`: `{entry}_gs` for all 126 rigid
kernels, `CudaSim::set_device_indirect`, `RUBBLE_CUDA_HOST_INDIRECT=1` for the old path).
No indirect rigid kernel writes binding 23 (checked on the generated CUDA), so reading the
counts on the device sees what the slot held at launch.

- *Lossless.* `cudasim_device_indirect_matches_readback`: at 640, 10k and 100k bodies, the
  bodies, counters, colouring and indirect slots are bit for bit at every checkpoint.
- *A finding on the old path.* The append-ordered stores (contacts 4, AABBs 9, candidates
  10, awake list 11, constraint ids 14, manifolds 25, solver points 27 and pairs 28) differ
  between **two runs of the readback path** as much as between the paths: CUDA does not
  repeat atomic order, and the solver's ordering makes the bodies come out the same anyway.
  The test compares those as the control does.
- *Grid.* Resident blocks alone were 12 % slower at 100k (the static split's tail: primal
  4.6 → 6.8 ms); 4x / 16x the resident blocks were 1.6 % / 0.5 % faster at 100k but 4 % /
  46 % slower at 10k (idle blocks). Occupancy of `_gs` equals the direct entry's for all but
  two kernels. Kept: the resident blocks or one per 64 bodies, whichever is more.

| Columns, every body awake | readback (old) | device (`_gs`) | change |
|---|---|---|---|
| 10k bodies, ms a step (3 rounds) | 1.480 / 1.488 / 1.498 | 1.402 / 1.401 / 1.401 | **−6 %** |
| 100k bodies, ms a step (2 rounds) | 11.75 / 11.78 | 11.17 / 11.17 | **−5 %** |
| host waits a step | 7.1 | 0 | |

One run of the suite with the A/B and timing: about 20 container seconds, $0.006.

**C2, the scale gates on CUDA** (`engine-cuda/tests/scale.rs`, `cudasim.rs`). All pass:

| Gate (same assertions as the wgpu test) | Result on the T4 |
|---|---|
| `ring_hold`: 110k brick ring (`engine-scenes`), sleep off, 480 steps | 1,284,737 contacts at step 0; flanks stand; ball through both walls (z 105 m at 8 s); colours valid at every checkpoint; 32 ms a step waiting every step |
| `ccd_scale`: 128 CCD balls, 16 walls | 0 phase-throughs (293 without CCD); 5.06 ms a step (4.49 without) |
| `ccd_scale`: 512 CCD balls, 64 walls (ignored on wgpu as a benchmark) | 0 phase-throughs (2,376 without CCD); 10.18 ms (9.23 without) |
| `columns_hold` 25k and 100k, sleep on | hold |

The colour check moved to `rigid_plan::validate_contact_coloring` (WgpuSim and CudaSim call
it; wgpu `gables_hold` passes on the Mac). Both suites in one container: 38.6 s, $0.011.

**C3, first part: one rigid host state, joints and convex hulls on CUDA.**
`engine_exec::rigid_host` now holds what the plan hosts each copied: body motion flags,
collider flags (convex, height field, filters), joint slots and offsets, the automatic
broadphase grid; each body's reach and a joint's default torque arm are in
`engine_schema::joint`, so `HostWorld` (the scene export) shares them too. WgpuSim, CudaSim
and MetalSim call them. MetalWorld keeps its own hand-encoded step (it never replays the
plan) and is left as it is.

- *WebGPU unchanged, proven:* `rigid_gate` (11 scenes, sleep off) hashes identically before
  and after, and two runs of the old build agree with each other.
- *Two fixes that come with sharing:* CCD counts `BODY_CCD_FAST` on CUDA and MetalSim (only
  WebGPU did); MetalSim and CudaSim fall back to the hierarchical grid when the uniform
  grid's large list overflows (they failed the step).
- *CudaSim* takes joints (`add_joints`, `add_joint_desc`), the hull arena (`set_hulls`;
  larger than the capacity is an error) and feeds the scene's flags to `StepInputs` and
  the host words.
- *One scene gate* (`engine_scenes::invariants::gate`), run by engine-webgpu
  `scene_gate.rs` and engine-cuda `scenes.rs`: finite state, valid colouring, nothing
  through the ground, locked joints within bars set from the WebGPU reference (largest gap
  0.25 m, mean 0.03 m; the reference's Ragdoll Pile opens 0.137 / 0.023 m).

| 10k scene, all pass | WebGPU, M3 Max: ms a step | CUDA, T4: ms a step | joint gap max / mean, M3 / T4 |
|---|---|---|---|
| Convex Pile | 5.13 | 14.2 | — |
| Ragdoll Pile | 4.54 | 6.20 | 0.137 / 0.023, 0.216 / 0.023 |
| Hinge Chains | 1.35 | 1.77 | 0.020 / 0.013, 0.020 / 0.013 |

Observations from one run each, to check before relying on them: CUDA's ragdolls end with
more kinetic energy at step 300 (45.5 J against 10.0) and their largest gap is wider; the
convex pile's lowest body dips to −0.025 m at step 200 on CUDA (0.108 on WebGPU) and is back
at 0.375 by step 300. The convex pile costs 2.8 times the Mac on a T4 (the explicit rows'
T4/Mac ratio is 1.0 to 2.0): a CUDA convex profile is a candidate follow-up.

**C3, second part: height fields, soil and convex bodies.** `rigid_host` also builds a
height field's support body and collider, a convex body's cooked state and colliders, and
finds a soil in the hull arena; WgpuSim and MetalSim use them, CudaSim gains
`add_height_field` and `add_convex_body`. engine-cuda `tests/heightfield.rs` runs
engine-webgpu `heightfield.rs`'s two reference checks with its scene; both pass on a T4
(a sphere rolls 0.9139 m down the 15° field and the 15° plane alike; analytic 0.9068 m).

*Follow-up found on the way (pre-existing, every plan host):* without a hull in the scene
(the uniform grid) a lying capsule of radius 0.25 m rests at 0.2421 m on a plane and at
0.2354 m on a flat height field, on CUDA and on MetalSim to 1e-6 m; with a hull (the
hierarchical grid) it rests at 0.235 on both. Which depth is right, and why the grid
changes it, is for a rigid-solver session.

**C3 is closed here.** Every rigid input the World gate's rows use (boxes, spheres,
capsules, convex hulls, height fields, joints) runs on CUDA through the shared host state.
Not on CUDA yet, and not on those rows: vehicles' raycast wheels, characters and queries,
guidance, explosions, motion locks, the sleep archive (the 37 entries `encode_step` can
emit that CUDA does not build). **Decided:** the portable World fixture and `world_replay`
move into C4. The gate's number is the rigid step, the explicit frame *and* the coupling
together; a replay without the coupling would print a World that does not exist.

**C4, the coupling: the World step on CUDA (2026-11-22).** The whole `run.sh --world`
step now runs on CUDA: emit, rigid step, plan, explicit frame, loads, on one stream.

- *One plan.* The World side's order and parameters moved out of engine-world into
  `engine_exec::explicit_plan::coupling::world`: the nine entries, each binding's source
  and access, the `Params` block and its builder, the work buffer's layout, the window
  clock (`Clock`: the steps owed, the pending emit) and the commands of `emit()` and
  `frame()`. `rigid_host::GpuImpulses` is the flag `mark_gpu_impulses` sets (it becomes
  `MotionInputs::impulses`); WgpuSim and CudaSim both hold it.
- *The wgpu host follows it, unchanged, proven.* `explicit_vehicles.rs` only allocates,
  binds and replays (`Replay`). On Metal (M3 Max) `tests/explicit_world_digest.rs` (two
  sedans onto twelve boxes, 90 steps, bit-exact vehicles) prints the same three hashes
  before and after (vehicles `6f27744e66371c85`, bodies `4d43ab986f580753`, window
  impulses `d9f168781e626775`), and the coupling's suites pass (`explicit_vehicles` 11,
  `explicit_vehicle_broadphase` 3, `explicit_sleep`, `explicit_loop_budget`,
  `explicit_drive_world`, `wheels_hit_bodies_world`, `surface_pairs`,
  `vehicle_lab_piece_windows`, `vehicle_lab_reset` 3). `run.sh --world` on the Mac:
  PASS, the World adds 0.49 to 1.43 ms on the 8 rows.
- *`vehicle_coupling.slang` on CUDA.* engine-cuda `build.rs` `coupling_kernels`: an entry
  a module, `{entry}_gs` for the list dispatches (`cpl_share`, `cpl_loads`, `cpl_emit`),
  the hazard check (nothing found: no source change), the loop caps' presence, the L2
  rule. Slang keeps all fifteen globals in every entry's bank, so one set of pointers
  serves `cpl_query` too.
- *`CudaWorld`* (`engine-cuda/src/world.rs`) owns a `CudaSim` and a `CudaExplicitBeams`
  in the device's primary context (they shared it already) on the rigid host's stream,
  and the coupling's params, work and list-argument buffers. `step(dt)` queues the
  window's parameters, the emit, the rigid step, the plan, the frame and the loads with
  no host wait; the step's counters, the frame's loop-cap flag, the coupling's status
  word and the asleep bits go to pinned memory behind an event (a ring of three, as the
  wgpu readback ring) and are adopted by a later step: one step late when the caller
  waits each step, which is also what makes two runs bit for bit.
- *Not the same as wgpu, on purpose stated:* the plan is always the scan of every
  collider. `cpl_query` (candidates from the World broadphase's resting table) is built
  but never launched: `CudaSim` keeps no resting table for walkers (awake-indexed
  broadphase off, `pose_pack` not built). The proxies are the same either way
  (engine-world `explicit_vehicle_broadphase.rs`, `the_broadphase_plan_is_the_scan_*`);
  the matrix's rows were planned by the scan on wgpu
  too (their Worlds keep no resting table), so the gate compares like with like there.
  The threshold ingest (chunk loads into a fracture) has stand-in buffers: no fracture
  in this host (`World` has it).

Verdicts on a T4, strict floats (`ENGINE_CUDA_FMAD=0`), `engine-cuda/tests/world.rs`
(7 tests, one container, 7.9 s, $0.0023):

| Check | Result |
|---|---|
| Explicit side against the CPU reference coupling (`ProxySet`, proxies written by the host; engine-metal's `coupled_sedan_into_a_rigid_box`) | first contact frames within 6.0e-8 m; box 10.8040 m/s against 10.8041; momentum closed to 0.0079 of 56,441 N s |
| World path, momentum (engine-world's `a_vehicle_shoves_a_free_box_and_momentum_closes`): sedan at 15 m/s into a free 1200 kg box, plan, frame, emit and rigid step on the GPU | worst error 0.023 of 56,441 N s (4e-7); box 13.10 m/s, between the plastic 11.37 and the elastic 22.75 |
| Two sedans dropped onto a static deck and onto dynamic boxes over a static slab, 120 steps | finite; lowest nodes 0.4996 m (deck top 0.5) and −0.0007 m (slab top 0); each vehicle's windows put −616.1 and −615.3 N s a window on the bodies (its weight: −615.0); boxes pushed, none thrown; status words zero |
| The same, two runs | explicit state bit for bit, every state word; 0 of 8 bodies differ |
| The pile with a dynamic deck against the wgpu World on Metal (M3 Max), step for step | lowest nodes within 9.5e-5 m at steps 19, 59 and 119; deck height equal to 1e-4 m; window impulses −614.5701 / −615.3270 N s against −614.5701 / −615.3169 |
| Vehicle sleep on against off (`cpl_sleep_mask` every window, no vehicle asleep) | no state section differs |

*The portable World* (`engine_exec::world_portable`, `ROW.wfx`): the rigid scene (bodies
with their previous rows, colliders, hull arena, joints, materials, parameters,
capacity), the coupling's carried state (clock, pending emit, work buffer with the
vehicle table, the proxied list and the broadphase proxies, the indirect arguments), the
vehicles' portable explicit state and each vehicle's drive input for the 30 steps after
the moment. Written by the wgpu World (`World::save_explicit_world`, `vehicle_lab
--save-world`, `run.sh --make-world`: the row's scene run to its moment, no `.fx`
needed); read by `CudaWorld::from_portable`. **It holds the scene, not the solver's
caches**: a replay starts its contacts cold, so `world_replay` runs 5 warm-up steps
before it times, and its bodies follow the saved World's only as closely as a cold start
allows. Beyond drive inputs, what the lab does before a step (piece labels, retired
nodes) is not replayed.

`tools/scenario-matrix/run.sh --world --cuda` (engine-cuda `world_replay`, all 8 `--world`
rows in one container, 1 core: 16.4 s of replay, 20.8 container seconds, **$0.0038**),
ms a step on a T4; the Mac column is `run.sh --world` on Metal from the same session
(wall, another session sharing the machine's CPU):

| Row | Soft bodies, rigid bodies | T4: World step | frame alone | the World adds | of it the rigid step (GPU) | the coupling's passes (GPU) | T4 step, GPU: p95 / worst | Mac (Metal): the World adds |
|---|---|---|---|---|---|---|---|---|
| drive | 1, 3 | 4.104 | 3.791 | **+0.313** | 0.254 | 0.047 | 4.210 / 4.292 | +0.505 |
| wall | 1, 4 | 4.383 | 4.067 | **+0.316** | 0.255 | 0.054 | 4.486 / 4.604 | +0.541 |
| headon | 2, 3 | 16.529 | 16.221 | **+0.307** | 0.268 | 0.052 | 17.300 / 17.814 | +0.593 |
| side | 2, 3 | 10.686 | 10.341 | **+0.345** | 0.266 | 0.051 | 11.094 / 12.523 | +0.520 |
| bricks | 1, 63 | 5.299 | 4.255 | **+1.045** | 0.975 | 0.089 | 5.474 / 5.551 | +1.428 |
| rocks | 1, 7 | 4.685 | 3.914 | **+0.772** | 0.524 | 0.058 | 4.899 / 4.969 | +0.984 |
| barrier | 2, 3 | 10.304 | 9.984 | **+0.320** | 0.260 | 0.049 | 10.659 / 10.740 | +0.574 |
| truss | 1, 3 | 1.562 | 1.264 | **+0.299** | 0.252 | 0.047 | 1.592 / 1.616 | +0.487 |

- *Every row's second replay from the file ends bit for bit* (explicit state words and
  bodies), and the end-state hashes are the same in three separate runs (three
  containers) of the same files.
- *What the World adds on CUDA is the rigid step's fixed cost.* With 3 bodies the rigid
  step is 0.25 to 0.27 ms: its launches (a fixed cost a step), not its work. The
  coupling's own passes are 0.05 to 0.09 ms together (emit 0.011 to 0.045, plan 0.018 to
  0.027, loads, asleep bits and the status read 0.017). The bricks row's 1.05 ms is
  0.98 ms of rigid step for 63 bodies. The Mac's 0.49 to 1.43 ms is wall time with
  the host's encoding in it, on a machine another session was using.
- *Per step, not only the median:* `world_replay` prints every step's GPU ms, the median,
  p95 and worst step and which it was. The worst step is 4 to 8 % over the median on
  seven rows; side's is 12.5 ms against 10.7 (17 %: the first step from the moment, in every round).
- *A measurement trap found and closed:* the first row a fresh container replays read 14
  to 25 ms a step in its first round against 10.5 in the next two, differently from run
  to run, with bit-identical results: a T4 runs its first seconds of work slower. It is
  not module loading (`CudaExplicitBeams::preload` loads every module before timing and
  changed nothing). `world_replay` now replays the first file once, unreported, before
  it times anything (`warm_gpu`); the barrier row's worst step went from 25.5 to
  10.7 ms. `explicit_replay` has its own warm-up frames (`AB_WARM_MS`).

*Found on the way (pre-existing, both hosts; for a coupling session):* a vehicle resting
on a **dynamic** body that itself rests on a static one sinks through it. The pile test's
sedan on a 3000 kg deck lying on the slab goes down at about 0.2 m/s (0.44 m to 0.11 m
between steps 19 and 119) on Metal and on CUDA alike, while its windows put its full
weight on the deck: within a window the explicit solver integrates the deck's proxy as a
free body, and the slab's support reaches the vehicle only as the deck's reset at the
next window. On a static body (or the vehicles' own ground) it rests (−0.0007 m).
`tests/world.rs` holds CUDA to the wgpu World's numbers for this scene; it does not
judge them.

**C4 is closed here.** Not done, and why: `cpl_query` on CUDA (needs the rigid host's
resting table); `explicit_ab`'s `coupling_list` / `coupling_fold` switches (the
explicit host has `set_coupling_header`; the A/B example was not extended); a two-build
A/B of the World step (`world_replay` reports one build; the explicit frame's A/B is
`run.sh --cuda --base`); the rows' bodies against the wgpu host's after N steps (the
cold start makes that a tolerance, not a bit check; the pile test above is the
cross-host check that exists).
