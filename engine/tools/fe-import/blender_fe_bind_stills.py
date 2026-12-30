"""Stills of a film written by `fe_bind_check --film DIR` (a converted FE car's bound paint,
skinned on the CPU reference's nodes: rest, 60 ms after impact, the end of S11), each frame
from two cameras that frame the car itself: front three-quarter from the left, and the right
side. Same files as `engine/tools/vehicle-gen/render_film.py` reads.

    Blender -b --factory-startup --python blender_fe_bind_stills.py -- FILM_DIR OUT_DIR [--size 1280x720] [--samples 16]
        [--engine eevee|cycles] [--video] [--paint R,G,B]
        [--views front_left,right_side,hood_profile,hood_above,front_right,front_low,top]

`--paint R,G,B` (0-1, off by default) tints the grey paint (a vertex of a neutral grey 0.35-0.7:
an unpainted body) so the car stands apart from a light background, keeping its shade; glass,
tyres, lamps and lighter boxes (carried masses) keep their colour. `front_right`, `front_low` and `top` show the front's crush:
the front three-quarter from the right, a low front view from the left and the car from above,
each with a large wall drawn as its footprint.

Writes OUT_DIR/<film dir name>_<frame>_<camera>.png. EEVEE (the default) renders on the GPU:
run it under the GPU lock (engine/scripts/with-gpu-lock.py). `--engine cycles` renders on the
CPU and needs no lock (the same look, about 5 s a frame of 300,000 triangles at 24 samples).

`--video`: every frame of a moving film (`FE_FILM_EVERY_MS=N fe_bind_check --film`), each
camera fixed where it frames the car's first and last frames together, to
OUT_DIR/<camera>/f<frame>.png; a frame already there is not rendered again, so a stopped run
resumes. In the front-left view the wall is drawn as its footprint (it would hide the car's
front). `crash_video.sh` runs the film, this and ffmpeg.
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
engine = opt("--engine", "eevee")
video = "--video" in argv
only = opt("--views", "front_left,right_side").split(",")
scene = json.load(open(os.path.join(film, "scene.json")))
with open(os.path.join(film, "mesh.bin"), "rb") as f:
    nv, nt = struct.unpack("<II", f.read(8))
    col = np.frombuffer(f.read(nv * 12), dtype="<f4").reshape(nv, 3)
    idx = np.frombuffer(f.read(nt * 12), dtype="<u4").reshape(nt, 3)
if "--paint" in argv:
    tint = np.array([float(x) for x in opt("--paint", "1,1,1").split(",")], "f4")
    m = col.mean(1)
    grey = (col.max(1) - col.min(1) < 0.08) & (m >= 0.35) & (m <= 0.7)
    col = np.where(grey[:, None], tint * (m / 0.55)[:, None], col).astype("f4")


def frame_pos(k):
    p = np.fromfile(os.path.join(film, "frame_%04d.bin" % k), dtype="<f4").reshape(-1, 3)
    # Rubble (+X left, +Y up, +Z forward) to Blender (+Z up).
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)


bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
if engine == "cycles":
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = False
else:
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


walls = []
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
bpy.context.object.data.materials.append(solid("ground", (0.32, 0.32, 0.30)))
for o in scene.get("obstacles", []):
    if "box" in o:
        c, h = o["box"]["centre"], o["box"]["half"]
        bpy.ops.mesh.primitive_cube_add(location=(c[0], -c[2], c[1]))
        bpy.context.object.scale = (h[0], h[2], h[1])
        bpy.context.object.data.materials.append(solid("wall", (0.55, 0.55, 0.52)))
        # a pole hides little and is the crash's whole story: never flattened
        if max(h[0], h[2]) > 0.3:
            walls.append((bpy.context.object, h[1]))
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.5
sun.rotation_euler = (math.radians(40), math.radians(10), math.radians(-35))
sc.collection.objects.link(sun)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 40
sc.collection.objects.link(cam)
sc.camera = cam


AT = {}


def look(at, frm):
    d = np.asarray(at) - np.asarray(frm)
    cam.location = frm
    cam.rotation_euler = (math.atan2(math.hypot(d[0], d[1]), -d[2]), 0, math.atan2(d[1], d[0]) - math.pi / 2)


def box_of(k):
    P = frame_pos(k)
    ok = np.isfinite(P).all(1)
    return P, P[ok].min(0), P[ok].max(0)


def cameras(lo, hi):
    c = 0.5 * (lo + hi)
    span = float(np.max(hi - lo))
    # The car's front is toward Blender -Y; its left is +X.
    at = (c[0], c[1], 0.45 * (lo[2] + hi[2]))
    # The hood's views look at the front third from close by, the wall drawn as its footprint:
    # `hood_profile` square on from the left at the hood's height (a fold or a lifted edge
    # shows as the hood's line), `hood_above` down onto the hood and cowl from the front left.
    global AT
    front = (c[0], c[1] - 0.27 * span, 0.62 * hi[2])
    AT = {"hood_profile": front, "hood_above": front, "front_low": front}
    return at, {
        "front_left": (c[0] + 0.75 * span, c[1] - 0.95 * span, 0.42 * span),
        "right_side": (c[0] - 1.25 * span, c[1] + 0.05 * span, 0.22 * span),
        "hood_profile": (c[0] + 0.80 * span, c[1] - 0.27 * span, 0.72 * hi[2]),
        "hood_above": (c[0] + 0.42 * span, c[1] - 0.62 * span, 0.62 * span),
        "front_right": (c[0] - 0.75 * span, c[1] - 0.95 * span, 0.42 * span),
        "front_low": (c[0] + 0.55 * span, c[1] - 0.75 * span, 0.55 * hi[2]),
        "top": (c[0], c[1] - 0.05 * span, 1.45 * span),
    }


def wall_as_footprint(on):
    for o, half in walls:
        o.scale[2] = 0.01 if on else half
        o.location[2] = 0.01 if on else half


os.makedirs(out, exist_ok=True)
name = os.path.basename(os.path.normpath(film))
n = scene["frames"]
# --video: one camera position a view, framing the car in its first, middle and last frames
# together. The car is where all but a thousandth of its vertices are at each end: a shard of
# glass or a part thrown clear does not move the camera.
if video:
    boxes = []
    for k in (0, n // 2, n - 1):
        P = frame_pos(k)
        P = P[np.isfinite(P).all(1) & (np.abs(P).sum(1) > 0)]
        boxes.append(np.percentile(P, [0.1, 99.9], axis=0))
    lo, hi = np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0)
    print("video: the car within", lo.round(2), hi.round(2))
    fixed = cameras(lo, hi)
for k in range(n):
    todo = [v for v in only if not (video and os.path.exists(os.path.join(out, v, "f%04d.png" % k)))]
    if not todo:
        continue
    P, lo, hi = box_of(k)
    me.vertices.foreach_set("co", P.reshape(-1))
    me.update()
    at, views = fixed if video else cameras(lo, hi)
    for v in todo:
        look(AT.get(v, at), views[v])
        wall_as_footprint(v.startswith("hood_") or v in ("front_right", "front_low", "top") or (video and v == "front_left"))
        sc.render.filepath = os.path.join(out, v, "f%04d.png" % k) if video else os.path.join(out, "%s_%d_%s.png" % (name, k, v))
        bpy.ops.render.render(write_still=True)
print("wrote", out)
