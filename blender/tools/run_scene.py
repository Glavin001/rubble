"""Build a scene script, bake it with Rubble or Blender's own solver, and audit it.

    blender -b --factory-startup --python-exit-code 1 -P blender/tools/run_scene.py -- \
        SCENE_SCRIPT OUT_DIR {rubble,blender} [--tiny] [--frames N] [-- baker args]

The flow of Physika's `examples/run.py` (an empty home file, 24 fps, frame 1, the scene
script run as is, saved, baked, audited), with Rubble as an engine. The audit for the tower
(`tower-split`): pieces whose centre is more than 1 m below its frame-1 height at frame 20.
Writes OUT_DIR/scene.blend (before the bake), OUT_DIR/baked.blend and OUT_DIR/result.json.
"""

import json
import runpy
import sys
import time
from pathlib import Path

import bpy

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import rubble_bake  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1 :]
rest = argv[argv.index("--") + 1 :] if "--" in argv else []
argv = argv[: argv.index("--")] if "--" in argv else argv
script, out, engine = Path(argv[0]).resolve(), Path(argv[1]).resolve(), argv[2]
tiny = "--tiny" in argv
frames = int(argv[argv.index("--frames") + 1]) if "--frames" in argv else None
assert engine in ("rubble", "blender"), engine

out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.render.fps_base, scene.frame_start = 24, 1, 1
sys.argv = [sys.argv[0], "--", script.parent.name, "blender"] + (["--tiny"] if tiny else [])
for d in [script.parent, script.parent.parent]:
    sys.path.insert(0, str(d))
t = time.perf_counter()
runpy.run_path(str(script))
built = time.perf_counter() - t
scene = bpy.context.scene
world = scene.rigidbody_world
if tiny:
    scene.frame_end = world.point_cache.frame_end = 4
if frames:
    scene.frame_end = world.point_cache.frame_end = frames
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
objects = [o for o in world.collection.all_objects if o.rigid_body.type == "ACTIVE" and not o.rigid_body.kinematic]
start = {o.name: o.matrix_world[2][3] for o in objects}

t = time.perf_counter()
if engine == "rubble":
    report = rubble_bake.bake(scene, workdir=out / "rubble", extra_args=rest)
else:
    bpy.ops.ptcache.bake_all(bake=True)
    report = {}
elapsed = time.perf_counter() - t

frame = min(scene.frame_end, 20 if script.parent.name == "tower-split" else scene.frame_end)
scene.frame_set(frame)
height = {o.name: o.matrix_world[2][3] for o in objects}
result = dict(
    scene=script.parent.name,
    engine=engine,
    tiny=tiny,
    seconds=elapsed,
    build_seconds=built,
    frame=frame,
    dynamic=len(objects),
    dropped=sum(start[n] - height[n] > 1 for n in start),
)
if report:
    result.update(breaks=report["breaks"], timings=report["timings"], keyed=report["keyed"])
print("RUBBLE_RESULT " + json.dumps(result), flush=True)
(out / "result.json").write_text(json.dumps(result, indent=2))
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(out / "baked.blend"))
