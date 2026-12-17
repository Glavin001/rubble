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

Known gap: Rubble's rigid joints start at a fixed penalty (`kStart`), so welds between
heavy bodies (tonnes at 240 Hz) barely act: the tower's concrete falls freely. Contacts
already start at a mass-scaled penalty; joints need the same.
