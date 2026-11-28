"""Stills of a film written by `fe_bind_check --film DIR` (a converted FE car's bound paint,
skinned on the CPU reference's nodes: rest, 60 ms after impact, the end of S11), each frame
from two cameras that frame the car itself: front three-quarter from the left, and the right
side. Same files as `engine/tools/vehicle-gen/render_film.py` reads.

    Blender -b --factory-startup --python blender_fe_bind_stills.py -- FILM_DIR OUT_DIR [--size 1280x720] [--samples 16]

Writes OUT_DIR/<film dir name>_<frame>_<camera>.png. Run it under the GPU lock
(engine/scripts/with-gpu-lock.py): EEVEE renders on the GPU.
"""
import json
import math
import os
import struct
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
film, out = argv[0], argv[1]


def opt(k, d):
    return argv[argv.index(k) + 1] if k in argv else d


W, H = (int(x) for x in opt("--size", "1280x720").split("x"))
samples = int(opt("--samples", "16"))
scene = json.load(open(os.path.join(film, "scene.json")))
with open(os.path.join(film, "mesh.bin"), "rb") as f:
    nv, nt = struct.unpack("<II", f.read(8))
    col = np.frombuffer(f.read(nv * 12), dtype="<f4").reshape(nv, 3)
    idx = np.frombuffer(f.read(nt * 12), dtype="<u4").reshape(nt, 3)


def frame_pos(k):
    p = np.fromfile(os.path.join(film, "frame_%04d.bin" % k), dtype="<f4").reshape(-1, 3)
    # Rubble (+X left, +Y up, +Z forward) to Blender (+Z up).
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
try:
    sc.render.engine = "BLENDER_EEVEE_NEXT"
except TypeError:
    sc.render.engine = "BLENDER_EEVEE"
sc.eevee.taa_render_samples = samples
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.62, 0.72, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.7

me = bpy.data.meshes.new("car")
me.vertices.add(nv)
me.vertices.foreach_set("co", frame_pos(0).reshape(-1))
me.loops.add(nt * 3)
me.loops.foreach_set("vertex_index", idx.reshape(-1).astype(np.int32))
me.polygons.add(nt)
me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(nt, 3, dtype=np.int32))
me.update()
ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", np.concatenate([col, np.ones((nv, 1), "f4")], 1).reshape(-1))
me.polygons.foreach_set("use_smooth", np.ones(nt, dtype=bool))
car = bpy.data.objects.new("car", me)
sc.collection.objects.link(car)
mat = bpy.data.materials.new("car")
mat.use_nodes = True
bsdf = mat.node_tree.nodes["Principled BSDF"]
attr = mat.node_tree.nodes.new("ShaderNodeAttribute")
attr.attribute_name = "Col"
mat.node_tree.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.35
bsdf.inputs["Metallic"].default_value = 0.3
me.materials.append(mat)


def solid(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*rgb, 1)
    return m


bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
bpy.context.object.data.materials.append(solid("ground", (0.32, 0.32, 0.30)))
for o in scene.get("obstacles", []):
    if "box" in o:
        c, h = o["box"]["centre"], o["box"]["half"]
        bpy.ops.mesh.primitive_cube_add(location=(c[0], -c[2], c[1]))
        bpy.context.object.scale = (h[0], h[2], h[1])
        bpy.context.object.data.materials.append(solid("wall", (0.55, 0.55, 0.52)))
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.5
sun.rotation_euler = (math.radians(40), math.radians(10), math.radians(-35))
sc.collection.objects.link(sun)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 40
sc.collection.objects.link(cam)
sc.camera = cam


def look(at, frm):
    d = np.asarray(at) - np.asarray(frm)
    cam.location = frm
    cam.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0, math.atan2(d[1], d[0]) - math.pi / 2)


os.makedirs(out, exist_ok=True)
name = os.path.basename(os.path.normpath(film))
for k in range(scene["frames"]):
    P = frame_pos(k)
    me.vertices.foreach_set("co", P.reshape(-1))
    me.update()
    ok = np.isfinite(P).all(1)
    lo, hi = P[ok].min(0), P[ok].max(0)
    c = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    # The car's front is toward Blender -Y; its left is +X.
    views = {
        "front_left": (c[0] + 0.75 * span, c[1] - 0.95 * span, 0.42 * span),
        "right_side": (c[0] - 1.25 * span, c[1] + 0.05 * span, 0.22 * span),
    }
    for v, frm in views.items():
        look((c[0], c[1], 0.45 * (lo[2] + hi[2])), frm)
        sc.render.filepath = os.path.join(out, "%s_%d_%s.png" % (name, k, v))
        bpy.ops.render.render(write_still=True)
print("wrote", out)
