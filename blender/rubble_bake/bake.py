"""Bake the scene's rigid body world with Rubble and write the motion back to Blender.

The flow (as Physika's add-on does with its engine): export the world (`export.py`), run
the Rubble baker as a separate process (`blender_bake`, progress on stderr), read its poses
and key every active body's location and rotation. The rigid body world's settings stay as
they were; the world itself is disabled so Blender plays the keys instead of re-simulating.
`clear()` removes the keys and enables the world again.

The baker is found at `$RUBBLE_BAKER`, else the engine checkout's release build.
"""

import json
import os
import struct
import subprocess
import tempfile
import time
from array import array
from pathlib import Path

import bpy

from . import export

TAG = "rubble_bake"


def baker():
    path = os.environ.get("RUBBLE_BAKER")
    if path:
        return Path(path)
    here = Path(__file__).resolve()
    return here.parents[2] / "engine" / "target" / "release" / "examples" / "blender_bake"


def _template():
    """An action with one object slot and the seven curves every body needs.

    Each body gets a copy of it: `action.slots.new` costs time in proportion to the whole
    scene (about 2 ms a call with 20,000 objects), while copying an action that already has
    its slot does not.
    """
    action = bpy.data.actions.new(f"{TAG}:template")
    slot = action.slots.new(id_type="OBJECT", name="body")
    bag = action.layers.new("Layer").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    for k in range(3):
        bag.fcurves.new("location", index=k)
    for k in range(4):
        bag.fcurves.new("rotation_quaternion", index=k)
    return action


def install(scene, names, frames, poses):
    """Key each active, non-kinematic body at every frame from `poses` (frame-major, 7 floats)."""
    first, last = frames
    n, count = len(names), last - first + 1
    keyed = 0
    xs = array("f", [float(f) for f in range(first, last + 1)])
    objects = {o.name: o for o in scene.objects}  # objects.get is a linear search
    template = _template()
    for i, name in enumerate(names):
        o = objects.get(name)
        if o is None or o.rigid_body is None or o.rigid_body.type != "ACTIVE" or o.rigid_body.kinematic:
            continue
        o.rotation_mode = "QUATERNION"
        action = template.copy()
        action.name = f"{TAG}:{name}"
        action[TAG] = True
        o.animation_data_create()
        o.animation_data.action = action
        slot = action.slots[0]
        o.animation_data.action_slot = slot
        curves = action.layers[0].strips[0].channelbag(slot).fcurves
        for k, curve in enumerate(curves):
            ys = array("f", poses[i * 7 + k :: n * 7])  # this body's value at every frame
            pts = curve.keyframe_points
            pts.add(count)
            co = array("f", [0.0]) * (2 * count)
            co[0::2], co[1::2] = xs, ys
            pts.foreach_set("co", co)
            pts.foreach_set("interpolation", [1] * count)  # enum index 1: LINEAR
            curve.update()
        keyed += 1
    bpy.data.actions.remove(template)
    return keyed


def bake(scene=None, workdir=None, extra_args=()):
    """Bake with Rubble. Returns a report: ok, bodies, frames, breaks, timings, outputs."""
    scene = scene or bpy.context.scene
    world = scene.rigidbody_world
    if world is None:
        raise RuntimeError("The scene has no rigid body world")
    exe = baker()
    if not exe.exists():
        raise RuntimeError(f"No Rubble baker at {exe}: build it (cargo build --release -p engine-world-lab --example blender_bake) or set RUBBLE_BAKER")
    work = Path(workdir or tempfile.mkdtemp(prefix="rubble_bake_"))
    work.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    export.write(str(work / "scene.json"), scene)
    exported = time.perf_counter() - t
    proc = subprocess.Popen(
        [str(exe), str(work / "scene.json"), str(work), *extra_args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    log = []
    for line in proc.stdout:
        log.append(line)
        if line.startswith(("PROGRESS", "DONE", "scene:")) or "rror" in line:
            print("Rubble:", line.rstrip(), flush=True)
    if proc.wait() != 0:
        raise RuntimeError("Rubble bake failed:\n" + "".join(log[-30:]))
    report = json.loads((work / "bake.json").read_text())
    raw = (work / "poses.bin").read_bytes()
    poses = struct.unpack(f"<{len(raw) // 4}f", raw)
    t = time.perf_counter()
    keyed = install(scene, report["bodies"], report["frames"], poses)
    world.enabled = False
    scene[TAG] = str(work)
    installed = time.perf_counter() - t
    report["timings"].update(export=exported, install=installed)
    report.update(ok=True, keyed=keyed, outputs=[str(work)])
    return report


def clear(scene=None):
    """Remove the keys a Rubble bake installed and give the scene back to its rigid body world."""
    scene = scene or bpy.context.scene
    for a in [a for a in bpy.data.actions if a.get(TAG)]:
        bpy.data.actions.remove(a)
    if scene.rigidbody_world:
        scene.rigidbody_world.enabled = True
    scene.pop(TAG, None)
