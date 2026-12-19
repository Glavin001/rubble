# Rubble for Blender (prototype)

Bake a Blender scene's rigid body world with Rubble instead of Blender's own solver.
Blender stays the source of truth: the Rigid Body World (frame range, substeps,
iterations, gravity), each object's rigid body settings and the rigid body constraints.
Rubble only replaces the solver.

- `rubble_bake/export.py`: the world as plain JSON (bodies, shapes, constraints,
  breaking as force = threshold x substep rate, kinematic paths).
- `engine/crates/engine-world-lab/examples/blender_bake.rs`: the baker (a separate
  process; `PROGRESS` / `DONE` lines on stderr; anything it cannot honour is an error).
- `rubble_bake/bake.py`: `bake()` runs the baker and keys every active body;
  `clear()` removes the keys.
- `tools/run_scene.py`: build a scene script, bake with `rubble` or `blender`, audit.

```sh
cd engine && cargo build --release -p engine-world-lab --example blender_bake && cd ..
blender -b --factory-startup --python-exit-code 1 -P blender/tools/run_scene.py -- \
  path/to/tower-split/scene.py out/tower rubble --tiny --frames 60
```

Supported so far: box, sphere and convex-hull shapes; active, passive and kinematic
bodies; FIXED constraints with breaking and `disable_collisions`.

Rigid joints between heavy bodies: a hard joint row starts each step no softer than the
lighter body's mass (or inertia) over dt², as contacts do. Without that floor a weld between
tonne-scale pieces barely acted and the tower sagged like jelly
(`engine/crates/engine-world/tests/weld_statics.rs`: a welded body must not move, whatever its
mass, and the weld carries exactly its weight).

## Benchmark: Rubble against Blender's own bake

On a machine with a GPU (Rubble times nothing meaningful on a software GPU), from the
repository root, with Physika's examples checked out beside it (`inspiration/physika`):

```sh
cd engine && cargo build --release -p engine-world-lab --example blender_bake && cd ..
SCENE=inspiration/physika/examples/tower-split/scene.py
for engine in rubble blender; do
  blender -b --factory-startup --python-exit-code 1 -P blender/tools/run_scene.py -- \
    "$SCENE" out/bench/tower-$engine $engine
done
cat out/bench/tower-*/result.json   # seconds, dropped (the tower check), breaks
```

`seconds` is the whole bake as a user waits for it (Rubble's includes the export, the
engine and writing the keys back; `timings` splits them). Report each with its `dropped`
count: a faster bake that fails the check is not a result.

Measured reference, Blender's own bake (Bullet), full tower, Blender 4.5.9, 4 Linux CPUs
(2026-12-19): 528 s for 144 frames, and **7,174 of 20,175 pieces dropped more than 1 m by
frame 20**, before the first ball arrives. This matches the 7,174 Physika's README reports
for Blender, so the export reproduces their scene. The correct answer is 0: nothing has
hit the tower yet, and its welds are rated far above the weight they carry. Rubble must
reach 0 as well as a shorter time.

Rubble on the same scene (same machine, software Vulkan, so no timing verdict): **0 dropped
at frame 20**, 914 joints broken over the 144 frames. Physics took 975 s on the CPU's
emulated GPU, and writing the 20,175 bodies' keys back took 88 s at the time; that step
now takes about 9 s.
