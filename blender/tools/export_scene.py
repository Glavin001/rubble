"""Build a scene script in a fresh Blender and export its rigid body world for Rubble.

    blender -b --factory-startup --python-exit-code 1 -P blender/tools/export_scene.py -- \
        SCENE_SCRIPT OUT_DIR [--tiny] [--script-dir DIR ...]

Runs SCENE_SCRIPT as Physika's `examples/run.py` does (an empty home file, 24 fps, frame 1),
with `settings` importable when the script's examples folder is given as a script dir.
Writes OUT_DIR/scene.blend and OUT_DIR/scene.json (`rubble_bake.export`).
"""

import runpy
import sys
import time
from pathlib import Path

import bpy

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from rubble_bake import export  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1 :]
script, out = Path(argv[0]).resolve(), Path(argv[1]).resolve()
tiny = "--tiny" in argv
dirs = [Path(argv[i + 1]).resolve() for i, a in enumerate(argv) if a == "--script-dir"]

out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_homefile(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.render.fps_base, scene.frame_start = 24, 1, 1
# Physika's settings.py parses argv after "--": hand it the shape it expects.
sys.argv = [sys.argv[0], "--", script.parent.name, "blender"] + (["--tiny"] if tiny else [])
for d in [script.parent, script.parent.parent] + dirs:
    sys.path.insert(0, str(d))
t = time.perf_counter()
runpy.run_path(str(script))
built = time.perf_counter() - t
scene = bpy.context.scene
world = scene.rigidbody_world
if tiny:
    scene.frame_end = world.point_cache.frame_end = 4
scene.frame_set(1)
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"))
t = time.perf_counter()
data = export.write(str(out / "scene.json"), scene)
print(
    f"RUBBLE_EXPORT built {built:.1f}s, exported {time.perf_counter() - t:.1f}s: "
    f"{len(data['bodies'])} bodies, {len(data['joints'])} joints, "
    f"{len(data['kinematic_paths'])} kinematic, frames {data['frames']}",
    flush=True,
)
