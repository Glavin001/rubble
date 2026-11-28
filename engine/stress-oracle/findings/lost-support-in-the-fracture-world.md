# Lost supports in the fracture world: what a faithful test needs (design, 2026-11-28)

The destruction scorecard cannot score a lost support (b4, b8, the arch without its
keystone, supports removed one by one, house settlement, the house's roof load):
`ThresholdWorld` applies no scheduled scene event and no scene load, and `stress_bench`
refuses such a scene for `--solver fracture-gpu`. This note says what the reference does,
what exists on the GPU side, and the smallest host API that would let a bench remove a
support faithfully. Design only: nothing here is implemented, and no solver changes.
File and line references are at commit `01cf3132e`; paths from `engine/`.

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
