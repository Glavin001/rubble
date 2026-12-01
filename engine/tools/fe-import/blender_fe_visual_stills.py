"""Studio stills of a visual-mesh GLB (Blender, EEVEE).

    Blender -b --factory-startup -P blender_fe_visual_stills.py -- CAR.glb visual.json OUT_DIR

front_34, rear_34, side, top, under, exploded (closures, bumpers and wheels moved out:
shut-line thickness, jambs and interior), the solids' thickness (door_edge, door_inside,
hood_below, shut_line, section, section_door: blender_fe_visual_stills_solid.py) and
wire_junction (a wireframe close-up where the
front fender, front door and hood meet). Neutral light, a ground, the painted body, glass
as the GLB's.
"""

import json
import math
import os
import sys

import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
GLB, VJSON, OUT = args[0], args[1], args[2]
os.makedirs(OUT, exist_ok=True)
rep = json.load(open(VJSON))
part_of = {m["name"]: m["part"] for m in rep["meshes"]}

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
sc.render.film_transparent = False
try:
    # 256: at 32 the raytraced lighting left white and dark specks (the Silverado bumper,
    # the Camry windscreen) that were sampling noise, not geometry
    sc.eevee.taa_render_samples = 256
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
size = (hi - lo).length

bpy.ops.mesh.primitive_plane_add(size=60, location=(cen.x, cen.y, lo.z - 0.002))
ground = bpy.context.object
gm = bpy.data.materials.new("ground")
gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.5, 0.5, 0.52, 1)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
ground.data.materials.append(gm)


def light(name, kind, loc, energy, size=None):
    d = bpy.data.lights.new(name, kind)
    d.energy = energy
    if size:
        d.size = size
    o = bpy.data.objects.new(name, d)
    sc.collection.objects.link(o)
    o.location = loc
    o.rotation_euler = (cen - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return o


light("key", "AREA", cen + Vector((4, -5, 6)), 1100, 5)
light("fill", "AREA", cen + Vector((-5, 4, 4)), 450, 6)
sun = light("sun", "SUN", cen + Vector((2, -1, 8)), 2.5)

cam_d = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam


def shot(name, direction, dist=1.0, lens=50, target=None, ortho=None):
    t = target if target is not None else cen
    d = Vector(direction).normalized()
    cam_d.lens = lens
    if ortho:
        cam_d.type = "ORTHO"
        cam_d.ortho_scale = ortho
    else:
        cam_d.type = "PERSP"
    cam.location = t + d * dist * size * 1.35 * (50 / lens) ** 0.0
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_d.clip_end = 200
    sc.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("[stills] wrote", sc.render.filepath, flush=True)


# Blender axes here: +X the car's left, -Y forward, +Z up.
shot("front_34", (0.55, -0.75, 0.32))
shot("rear_34", (-0.55, 0.75, 0.32))
shot("side", (1, 0, 0.06), lens=60, ortho=size * 0.95)
shot("top", (0.0, 0.001, 1), ortho=size * 0.95)
ground.hide_render = True
shot("under", (0.25, -0.3, -1), lens=45)
ground.hide_render = False

# exploded: closures, bumpers and wheels moved out
moves = {"door_": None, "hood": (0, -0.35, 0.65), "trunk": (0, 0.35, 0.65),
         "bumper_F": (0, -0.6, 0), "bumper_R": (0, 0.6, 0)}
saved = {o: o.location.copy() for o in car}
for o in car:
    g = part_of.get(o.name, "")
    if g.startswith("door_"):
        o.location += Vector((0.75 if g.endswith("L") else -0.75, 0, 0.05))
    elif g.startswith(("wheel_", "hub_")):
        o.location += Vector((0.45 if g.endswith("L") else -0.45, 0, 0))
    else:
        for k, v in moves.items():
            if v and g == k:
                o.location += Vector(v)
shot("exploded", (0.6, -0.6, 0.55), dist=1.15)
for o, l in saved.items():
    o.location = l

# the closed solids' thickness: door edge and inside, hood from below, shut line, section
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_fe_visual_stills_solid as ss  # noqa: E402
ss.shots(sc, cam, car, part_of, ground, OUT)

# wireframe close-up: where the front fender, front left door and hood meet
door = [o for o in car if part_of.get(o.name) == "door_FL" and o.name == "door_FL"]
if door:
    dlo, dhi = bbox(door)
    tgt = Vector((dhi.x - 0.04, dlo.y - 0.03, dlo.z + 0.62 * (dhi.z - dlo.z)))
else:
    tgt = Vector((hi.x - 0.1, lo.y + 0.3 * (hi.y - lo.y), lo.z + 0.65 * (hi.z - lo.z)))
wm = bpy.data.materials.new("wire")
wm.use_nodes = True
wm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1)
for o in car:
    olo, ohi = bbox([o])
    near = all(olo[i] - 0.9 < tgt[i] < ohi[i] + 0.9 for i in range(3))
    if not near or len(o.data.polygons) == 0:
        continue
    w = o.copy()
    w.data = o.data.copy()
    sc.collection.objects.link(w)
    w.data.materials.clear()
    w.data.materials.append(wm)
    m = w.modifiers.new("wire", "WIREFRAME")
    m.thickness = 0.0012
    m.use_relative_offset = False
    m.offset = 1.0
cam_d.type = "PERSP"
cam_d.lens = 50
cam.location = tgt + Vector((0.8, -0.45, 0.45)).normalized() * 0.9
cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
sc.render.filepath = os.path.join(OUT, "wire_junction.png")
bpy.ops.render.render(write_still=True)
print("[stills] wrote", sc.render.filepath, flush=True)
