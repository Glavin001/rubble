# Lost supports in the fracture world: what a faithful test needs (design, then built, 2026-11-28)

The destruction scorecard cannot score a lost support (b4, b8, the arch without its
keystone, supports removed one by one, house settlement, the house's roof load):
`ThresholdWorld` applies no scheduled scene event and no scene load, and `stress_bench`
refuses such a scene for `--solver fracture-gpu`. This note says what the reference does,
what exists on the GPU side, and the smallest host API that would let a bench remove a
support faithfully. The design (the sections up to "Not covered") was written before any code, file and line
references at commit `01cf3132e`, paths from `engine/`; what was built, and where it
differs from the design, is in "What was built" at the end (commit `c60584f9d` and after,
branch `claude/doc-lostsupport`).

## What the reference does

- Events (`stress-ref/src/scene.rs:364-371`): `RemoveChunks { time, duration, body, chunks }`
  and `RemoveSupports { ... }`, "force replacement ramped to zero over `duration`" (the
  alternate-path procedure). `World::process_events` (`world.rs:1751-1781`) fires them each
  step; every cluster is then made active.
- `ReferenceSolver::remove_chunks` (`solver.rs:2206-2243`):
  - every bond touching a removed chunk dies at once (bonds are not ramped);
  - each such bond's current force on the kept chunk becomes a `ReplacementLoad` on that chunk;
  - the removed chunk becomes inactive and removed: it leaves the clusters (its mass goes)
    and leaves contact (contacts are built over active chunks only, `world.rs:1125, 1385`).
- `remove_supports` (`solver.rs:2246-2257`): the chunk's last support reaction becomes a
  `ReplacementLoad`, its support is set to none; the chunk stays and is free.
- The ramp (`solver.rs:346-354`): the replacement load's factor is `1 - (t - start) / duration`,
  clamped; with `duration <= 0` it is 0, so a sudden removal applies no replacement at all.
- Scene loads (`apply_scripted_loads`, `world.rs:1023-1091`): a force per chunk at a point.
  `PointForce` on one chunk, `Pressure` over a face's exposed area, `Blast` pulses. A "line
  load" or "floor load" is written as one `PointForce` per chunk.
- The scenes: b4 removes a fixed chunk suddenly (`builders.rs:453-485`, fracture off, a
  dynamic-amplification check); b8 removes column 1 suddenly under 1.5 kN per beam chunk
  (`builders.rs:724-830`); the arch removes its keystone at 0.1 s (`showcases.rs:155-216`);
  `s_supports_one_by_one` removes two posts with 0.3 s ramps under a line load
  (`showcases.rs:53-79`); `s_house_settlement` removes the settling footings' supports over
  1 s under the roof's 30 kPa (`showcases.rs:235-372`); `s_house_car` has the roof load and no
  event.

## What exists on the GPU side today

| Need | Fracture world (`ThresholdWorld`, stress-gpu) | `engine_world::World` |
|---|---|---|
| Break given bonds by host command | `GpuFracture::break_bonds_sparse(&[u32])` (`stress-gpu/src/fracture.rs:1699`): marks them dead with the next frame (`fr_host_breaks`), then the normal split | used internally (support loss, `threshold.rs:3027, 3045`); no public API |
| Take a chunk out of the world | crushing does it: `fr_crush_bonds` breaks the chunk's bonds, `fr_crush_apply` writes its body static at a park position (`fracture.slang:4518, 4576, 4705`) | `World::destroy_body` parks a user body; refuses a destructible's piece (`lib.rs:1073-1116`) |
| A non-colliding body | none | `shape_set_filter` with an empty mask (`lib.rs:1976`, `retired_collider`) |
| Turn a support off | none: supports are the `INFO_SUPPORT` bit in the set-up tables | `support_loss` reacts to breaks only; no host input |
| Per-chunk external load | none for the rigid step; the load path reads only contact loads and gravity (`fr_lp_sum`); `BlastFrame::set_chunk_loads` feeds only vibe-land's stress solver, for one frame (`stress-gpu/src/blast.rs:791`) | `body_apply_force` per body for one step; no per-chunk force |
| Body type at run time | the GPU's own `write_body` (crush, split) | none (`GpuCommand` has no type change, `engine-schema/src/commands.rs`) |

`DestructibleDef::support_loss` (opt-in, `engine-world/src/destruction.rs:713-749`;
`support_loss.rs`): after a frame's breaks, a piece that holds fewer support chunks than the
piece it came from flows its weight from the anchors by compressive capacity and breaks the
bonds whose demand exceeds it (with a dynamic factor after a sudden loss), and breaks a
toppling member's bonds when its centre of mass leaves its supports' hull. It acts only by
breaking bonds, and only in the World.

## The smallest host API for a faithful removal

1. **Remove a chunk** (`RemoveChunks`): break its bonds and park its body out of every
   pair in the same frame, as crushing does, from a host list:
   `GpuFracture::remove_chunks(&[u32])`, the crush path's two kernels fed by the host instead
   of the crush test. Most of it exists (`fr_host_breaks`, `fr_crush_apply`'s park); what is
   missing is the host entry and a removal that does not count as crushed mass.
2. **Remove a support** (`RemoveSupports`): clear `INFO_SUPPORT` on given chunks at run
   time (`GpuFracture::set_supports(&[(u32, bool)])`) and make the body they leave dynamic
   when no supported chunk remains in it (a split must already decide whether a new piece is
   static from its chunks' support bits; how, and whether an unsplit body can be re-decided,
   was not checked here). Not present in any form.
3. **Per-chunk external loads** (scene loads, and a ramped replacement load): a per-chunk
   force and moment buffer added to the rigid step's external forces and to the load path's
   and threshold rule's chunk loads (`fr_lp_sum` sums contact loads and gravity today):
   `GpuFracture::set_chunk_loads(&[ChunkLoad])`, persistent until changed, the shape of
   `BlastFrame::set_chunk_loads` (which exists for vibe-land's solver only). The bench would
   rewrite it each frame for a ramp. Not present for the rigid step.

A non-colliding ghost (a collider with an empty mask) would let a removed chunk keep its
mass and inertia; the reference removes the mass, so parking (1) is the faithful choice.
With these three the bench could run every refused scene: each event at its time, each load
every frame, the replacement load ramped by the bench from the bond forces at removal (read
back once) or, for the sudden cases (b4, b8, the arch, all with `duration` 0), not at all.

## How each real-time model would be expected to respond

- **Threshold rule + support-loss flow** (the World's `support_loss`): the rule alone sees
  only contact loads, so a beam left on one post keeps its bonds until its pieces' contacts
  overload them; with the support-loss flow, the removal's breaks (1) or the cleared support
  (2) trigger the weight flow from the remaining anchors, which breaks the over-demand bonds
  and the toppling members' bonds (b8's beams over the removed column, the arch's voussoirs,
  the beam over two removed posts). Expected: the right class on the sudden cases, with the
  break set decided by compressive capacity, not by bending; untested on a ramp, since the
  flow reacts to breaks, not to a load rising.
- **Load path**: it solves the network's equilibrium every frame from the supports, so a
  removed chunk (1) or support (2) changes the equilibrium directly, and (3) lets it carry
  floor and roof loads. Expected: bending and shear redistribution into the bonds next to
  the removal, as for the plate's root (`blast-gpu-standing-loads.md`); a ramp is followed
  frame by frame. Its known excess (about twice the reference's bonds on the plates) would
  be expected here too.
- Both are forward-only: the removal happens before the step that sees it, no step is
  redone (AGENTS.md).

## Not covered

How a removal is expressed in a World scene definition (`DestructibleDef`), the cost of the
per-chunk load buffer at 10,000 bodies, and whether vibe-land's stress solver should take the
same loads (it already has its own per-frame entry).

## What was built (2026-11-28)

The three host calls exist, opt-in (`FractureTables::host`, stress-layout `host_events.rs`;
`ThresholdWorld::with_options_host` / `with_impactors_host`), on the wgpu host
(`GpuFracture::remove_chunks`, `set_supports`, `set_chunk_loads`, `host_counts`) and the CUDA
host (`CudaFracture`, `engine-cuda/src/fracture_host_events.rs`), both from the same helpers
(`FrameState::host_frame`, `plan::frame`'s `HostOpts`). Absent, nothing changes: no buffer,
binding, uniform field or dispatch is added (`host_events` tests `off_changes_nothing`,
`plan` test `the_host_s_events`), and every scorecard row's 26 scenes gave the committed
digests (below). Six new kernels at the end of `fracture.slang` (`fr_host_*`), each in its own
function, every loop bounded; no existing kernel changed (the generated Metal and WGSL only
gain lines).

| Call | What it does | Where it differs from the design |
|---|---|---|
| `remove_chunks(&[u32]) -> Removal` | every bond touching the chunks is cut in the next frame **after its verdicts** and before its gate (`fr_host_cut`), the split leaves each chunk alone, `fr_host_park` writes that body static at `(slot % 1024) step, park_y, (slot / 1024) step` (default y -2e4, below crushing's -1e4). The mass leaves the simulation; the call returns the chunks and their mass, the GPU counts the bodies parked and the bonds cut (`host_counts`) | Not crushing's kernels: those are built only with crushing (and bind 10 buffers). The design's "break with `fr_host_breaks`" put the cuts before the frame's load path, which then saw a chunk with no bonds in a supported body and reported a non-positive-definite block (error 64); cut after the verdicts, the frame judges the structure the step had, and the next step runs without the chunk. |
| `set_supports(&[(u32, bool)])` | the `info` word written now; the body marked for the frame's split (`fr_host_dirty`, which also opens the split's gate), which re-decides every piece's anchoring from its chunks' bits: a body left with no support becomes dynamic with its pose and slot (its velocity zero), one given a support static | The design left open whether an unsplit body can be re-decided: it can, by the split itself (one piece, the best root, keeps the slot; `fr_piece` rewrites its record). |
| `set_chunk_loads(&[ChunkLoad])` | a force and moment per chunk (the stress frame, world; moment about the chunk's centre), persistent: added after `fr_loads` to the frame's chunk load (`fr_host_loads`: the threshold rule's magnitude, the stress solver's force, the load path's force and moment) and, after the split, to every dynamic body as the engine's `add_force` (`fr_host_sum`: per-body 64-bit fixed-point sums, scale from the largest term so a term stays under 2^30, `fr_host_apply`: `v += F dt / m`, `w += I^-1 tau dt`, woken) | As designed. Not with the quiet gate: a quiet frame skips `fr_loads`, so the in-place add would count twice (`plan::frame` refuses it with a message). |

The words live in `atom` after the contact patches' room (`host_events::h_base`), not in a
buffer of their own: on Metal every kernel of the module takes every one of its 29 slots,
the device's limit (a 30th binding failed every pipeline: "limit is 29, count was 30").

The scene side (stress-rubble `host_events.rs`): `scene_chunk_loads` (the reference's own
scripted loads at a time, `stress_ref::world::World::scene_loads_at`, new: a pressure over
each face's exposed area **at the start**: the reference re-computes the exposure as bonds
break, the bench does not), `settle_load_path` (the load path's warm start under gravity and
the scene's loads, as its set-up's is under gravity alone), `replacement_loads`, and
`SceneEvents`, the scheduler: each event is made before the frame whose end precedes the
event's time (its cuts and split at that frame's end), so the step starting at the event's
time is the first without the chunk or support, as the reference's `process_events` at that
step; the loads rewritten whenever a ramp or time function moves them, a removed chunk's
dropped.

**The ramp.** The reference's replacement load (a removed bond's force on the kept chunk, a
removed support's last reaction) ramps to zero over the event's duration, and with duration
0 it is zero (`ReplacementLoad::factor`): the sudden scenes (b4 sudden, b8 sudden, the arch)
need none. Four scored scenes have a duration (b4 gradual 0.1 s, b8 gradual 1 s, supports
one by one 0.3 s each, the house's settlement 1 s), so the ramp is built. Its size is not the
reference's own bond forces (those are the reference's dynamic state, not the model's):
`replacement_loads` solves the linear-elastic equilibrium of the GPU world's structure as it
stands at the event (bonds intact now, bodies now, supports before the change, under gravity
and the scene's loads; the load path's f64 twin, conjugate gradients to 1e-10) and takes each
cut bond's load on its kept chunk and each support's reaction. The same for every model.

**Checks** (M3 Max, 2026-11-28, branch `claude/doc-lostsupport`; GPU runs one at a time under
the lock, `--limit 240`):

- stress-rubble `tests/host_events_gpu.rs` (4/4): every column's top removed, the slab falls
  at g (0.21255 m in 12 frames, the engine's semi-implicit Euler's 0.21255), four bodies
  parked, eight bonds cut, the slab body of the slab's mass alone; the feet's supports off, the
  table falls at g, nothing breaks; a load of its weight on the free slab, 2 g (0.19620 m in 8
  frames); the load path's feet carry the table (4 x 2207.25 N against 8829.0 N), and after one
  column's top goes the other three carry the rest and the stub its own weight (367.9 N),
  within 2 % at frame 67 and settled by about 300; a 2000 N load adds itself to the feet.
- stress-layout units (17), plan and writes, the scorer's hand-worked test, stress-ref
  `tests/scene_loads.rs` (2/2); the known-good GPU suites unchanged (fracture 7 + 1 ignored,
  ingest_gpu 1, threshold_split 1, fracture_log 1, fracture_models 11, threshold_crush 2,
  blast_gpu_world 9, fracture_setup 2, strike_verdict_gpu 1, binding_limits 4); Chrome
  compiles the regenerated `fracture.wgsl`; engine-cuda `--lib` (5); the build-time check.
  `cargo test -p stress-ref` (all) passed every binary it reached in its 290 s cap (13 binaries,
  0 failures); the only stress-ref change is the new `scene_loads_at`.
- Inert when absent: every scorecard row's 26 scenes (16 rows, 416 lines) gave the committed
  digests; the CUDA destruction matrix's 14 rows, `run.sh --base 4eb3b124e --head 805c82f0e`
  on a T4: every row bit for bit, none slower (PASS; about $0.02).
- On CUDA (`tools/destruction-matrix/run.sh b8_sudden.load_path house_settlement.threshold`,
  the fixtures `make.sh` writes with `world.host_calls`; T4, about $0.001): both rows repeat bit
  for bit; `house_settlement.threshold` (supports off at frame 2, the roof's and the ramp's loads
  rewritten every frame) equals the Mac's trace on all 60 frames; `b8_sudden.load_path` (the
  column removed at frame 49, the beams' loads, the load path's first breaks at frames 59 and
  60) equals it to frame 68 and then drifts, as the matrix's other load-path rows do once a
  cascade starts (10/60 on `wall_shot_gated.load_path`): the backends' float order differs.

**What each model does** (the scorecard's "Lost supports" section, scores and commands):
the threshold rule and the analytic strike stand on every lost support (no contact load on a
static body: the building hangs, whole, for as long as the run); the load path collapses
wherever the reference does, about twice as much, its fall within 0.1 s of the reference's on
b8 and the arch at 1 ms frames; the stress solver stands as well, and refuses `set_supports`.
The load path's failure index rises past 1 within 10 frames (b8) and 4 (the arch) of a sudden
loss, at any frame rate; a loss that only just overloads takes the slow modes' 70 to 300
frames, 1 to 5 s at 60 Hz.

## Bringing it to `World` (not done here)

`World` drives the same `GpuFracture`, so the calls are there; what it lacks:

- **The quiet gate.** `World` runs every frame gated (`encode_frame_merged`), and the per-chunk
  loads refuse the gate (`plan::frame`). Either the host's loads keep a frame from being quiet
  (the gate's state written not-quiet while loads are on), or `fr_host_loads` writes the sum
  into a word of its own instead of adding in place.
- **The shared fracture.** A world's destructibles share one fracture placed by `append`, and
  the host events' mirror (`HostState`: bonds, masses, supports) is the set-up's: after an
  append it refuses (`mark_stale`). The mirror needs each placed table's bonds, masses and
  supports, and `retire`'s too.
- **The API and the scene.** `World` calls (`destructible_remove_chunks`, `_set_supports`,
  `_set_chunk_loads`, in a destructible's chunk numbering), and `DestructibleDef` scheduled
  events and loads (the reference's `EventDesc` and `LoadDesc`), with the replacement ramp the
  bench's `SceneEvents` applies.
- **The support-loss flow.** `support_loss` reacts to a frame's broken bonds
  (`lost_support`); a removal's cut bonds arrive in the frame's broken events and would
  trigger it, a `set_supports` makes none, so its trigger also needs a changed support set.
- **Events for the host.** A removal's bodies are parked and its chunks' bodies change slot in
  the split; `World`'s body map follows the frame log as for any split, and the removed mass
  needs reporting on the World's event stream.
