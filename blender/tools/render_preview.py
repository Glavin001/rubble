"""Render a baked scene to PNG frames: a fixed camera, a sun, flat colours by object name.

    blender -b BAKED.blend --python-exit-code 1 -P blender/tools/render_preview.py -- \
        OUT_DIR [--label TEXT] [--frames A-B] [--step N] [--camera-frame F] [--size WxH] [--samples N]

A quick look, not a film: Cycles on the CPU at low samples. Colours: concrete grey (deck,
pier, wall), iron dark, ground sand. Works for a Blender bake (the rigid body point cache)
and a Rubble bake (keys) alike.
"""

import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1 :]
out = Path(argv[0]).resolve()
opt = {argv[i]: argv[i + 1] for i in range(1, len(argv) - 1) if argv[i].startswith("--")}
w, h = (int(x) for x in opt.get("--size", "640x360").split("x"))
scene = bpy.context.scene
if "--frames" in opt:
    a, b = (int(x) for x in opt["--frames"].split("-"))
    scene.frame_start, scene.frame_end = a, b
scene.frame_step = int(opt.get("--step", "1"))


def material(name, rgb, rough=0.8, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (*rgb, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    return m


colours = {
    "deck": material("deck", (0.62, 0.61, 0.58)),
    "pier": material("pier", (0.52, 0.51, 0.49)),
    "wall": material("wall", (0.72, 0.68, 0.6)),
    "iron": material("iron", (0.08, 0.08, 0.09), 0.35, 1.0),
    "ground": material("ground", (0.45, 0.4, 0.32), 1.0),
}
for o in scene.objects:
    if o.type != "MESH":
        continue
    for prefix, m in colours.items():
        if o.name.startswith(prefix):
            o.data.materials.clear()
            o.data.materials.append(m)
            break

# Frame the dynamic pieces as they stand at the first frame (or --camera-frame, so that
# renders of single frames share one camera).
scene.frame_set(int(opt.get("--camera-frame", scene.frame_start)))
pts = [o.matrix_world.translation for o in scene.objects if o.type == "MESH" and not o.name.startswith(("ground", "iron"))]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
centre, size = (lo + hi) / 2, (hi - lo).length
cam = bpy.data.objects.new("preview_camera", bpy.data.cameras.new("preview_camera"))
scene.collection.objects.link(cam)
cam.location = centre + Vector((0.9, -1.25, 0.55)) * size
cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 32
scene.camera = cam
sun = bpy.data.objects.new("preview_sun", bpy.data.lights.new("preview_sun", "SUN"))
sun.data.energy = 4
sun.rotation_euler = (0.8, 0.2, 0.6)
scene.collection.objects.link(sun)
if scene.world is None:
    scene.world = bpy.data.worlds.new("preview_world")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.65, 0.8, 1)
scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

r = scene.render
r.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = int(opt.get("--samples", "12"))
scene.cycles.use_denoising = True
r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
r.image_settings.file_format = "PNG"
r.use_stamp = "--label" in opt
if r.use_stamp:
    r.use_stamp_note, r.stamp_note_text = True, opt["--label"]
    r.use_stamp_frame = True
    for k in ("date", "time", "render_time", "filename", "scene", "camera", "lens", "memory", "frame_range", "hostname", "marker", "sequencer_strip"):
        setattr(r, f"use_stamp_{k}", False)
    r.stamp_font_size = 18
r.filepath = str(out / "f_")
bpy.ops.render.render(animation=True)
