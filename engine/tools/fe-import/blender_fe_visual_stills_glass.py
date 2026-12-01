"""Close stills of a visual mesh's windscreen at rest (Blender, EEVEE): from the front
three-quarter and from inside the cabin (the driver's side of the middle, at head height).

    Blender -b --factory-startup -P blender_fe_visual_stills_glass.py -- CAR.glb OUT_DIR [PREFIX]

Writes OUT_DIR/PREFIXwindscreen_front_34.png and PREFIXwindscreen_inside.png. The studio is
blender_fe_visual_stills.py's (neutral light, a ground); the glass is the GLB's material.
"""

import os
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT = args[0], args[1]
PREFIX = args[2] if len(args) > 2 else ""
os.makedirs(OUT, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
car = [o for o in bpy.context.scene.objects if o.type == "MESH"]
sc = bpy.context.scene
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        continue
sc.render.resolution_x, sc.render.resolution_y = 1600, 900
try:
    sc.eevee.taa_render_samples = 128
    sc.eevee.use_shadows = True
    sc.eevee.use_raytracing = True
except AttributeError:
    pass
sc.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("studio")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.62, 0.64, 0.67, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.45


def bbox(obs):
    lo = Vector((1e9, 1e9, 1e9))
    hi = -lo
    for o in obs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


lo, hi = bbox(car)
cen = (lo + hi) * 0.5
bpy.ops.mesh.primitive_plane_add(size=60, location=(cen.x, cen.y, lo.z - 0.002))
gm = bpy.data.materials.new("ground")
gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.5, 0.5, 0.52, 1)
bpy.context.object.data.materials.append(gm)


def light(name, kind, loc, energy, size=None):
    d = bpy.data.lights.new(name, kind)
    d.energy = energy
    if size:
        d.size = size
    o = bpy.data.objects.new(name, d)
    sc.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (cen - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


light("key", "AREA", cen + Vector((4, -5, 6)), 1100, 5)
light("fill", "AREA", cen + Vector((-5, 4, 4)), 450, 6)
light("sun", "SUN", cen + Vector((2, -1, 8)), 2.5)
cam_d = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
cam_d.clip_start = 0.02

ws = [o for o in car if "windshield" in o.name or "windscreen" in o.name]
if not ws:
    raise SystemExit("no windscreen mesh")
wlo, whi = bbox(ws)
wc = (wlo + whi) * 0.5


def shot(name, loc, target, lens):
    cam_d.lens = lens
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(OUT, PREFIX + name + ".png")
    bpy.ops.render.render(write_still=True)
    print("[stills] wrote", sc.render.filepath, flush=True)


# Blender axes: +X the car's left, -Y forward, +Z up.
shot("windscreen_front_34", wc + Vector((1.5, -2.0, 0.9)), wc, 40)
# inside: 0.25 m left of the middle (between the seats' headrests), 0.85 m behind the
# windscreen's centre, 0.1 m below it, looking at it
shot("windscreen_inside", wc + Vector((0.25, 0.85, -0.1)), wc + Vector((0.0, 0.0, -0.05)), 22)
