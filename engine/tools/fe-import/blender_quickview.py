"""Blender: render the PLY `fe_quickview.py` wrote (length along x, height along z).

    Blender -b --factory-startup -P blender_quickview.py -- IN.ply OUT_PREFIX "Title"

Writes OUT_PREFIX_a.png and OUT_PREFIX_b.png: three-quarter views from the car's two ends
(which end is the front is not known here), Workbench, coloured by part.
"""
import math
import sys

import bpy
from mathutils import Vector

src, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
if hasattr(bpy.ops.wm, "ply_import"):
    bpy.ops.wm.ply_import(filepath=src)
else:
    bpy.ops.import_mesh.ply(filepath=src)
ob = next(o for o in bpy.context.scene.objects if o.type == "MESH")
lo, hi = Vector((1e9,) * 3), Vector((-1e9,) * 3)
for c in ob.bound_box:
    w = ob.matrix_world @ Vector(c)
    lo = Vector(map(min, lo, w))
    hi = Vector(map(max, hi, w))
mid, size = (lo + hi) / 2, (hi - lo).length
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "VERTEX"
sh.show_cavity = True
sh.show_backface_culling = False
sc.render.resolution_x, sc.render.resolution_y = 1280, 720
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.16, 0.16, 0.17)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 70
for name, az in (("a", 215), ("b", 35)):
    a, e = math.radians(az), math.radians(20)
    d = size * 2.1
    cam.location = mid + Vector((d * math.cos(e) * math.cos(a), d * math.cos(e) * math.sin(a), d * math.sin(e)))
    cam.rotation_euler = (mid - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = f"{out}_{name}.png"
    bpy.ops.render.render(write_still=True)
    print("wrote", sc.render.filepath)
