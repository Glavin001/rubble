"""CPU inspection cameras for the generated mid-size GLB. No geometry edits.

blender -b --factory-startup --python-exit-code 1 -P tools/vehicle-kit/impact/studio.py \
    -- out/rig/kit_midsize/kit_midsize.glb out/studio [--shots front side rear]
"""
import argparse
from math import cos, sin, tau
from pathlib import Path
import sys

import bpy
from mathutils import Vector

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--shots", nargs="+")
parser.add_argument("--samples", type=int, default=16)
parser.add_argument("--size", type=int, default=100, help="resolution percentage")
parser.add_argument("--orbit", type=int, default=0, help="optional turntable frame count")
parser.add_argument("--match-paint", action="store_true", help="compare earlier fits under the same paint")
args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
args.out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = args.samples
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 6
sc.cycles.transparent_max_bounces = 12
sc.render.resolution_percentage = args.size
sc.render.use_persistent_data = True
sc.render.image_settings.color_mode = "RGB"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.world = bpy.data.worlds.new("Studio")
sc.world.use_nodes = True
bg = sc.world.node_tree.nodes["Background"]
bg.inputs[0].default_value = (.68, .76, .93, 1)
bg.inputs[1].default_value = .48
bpy.ops.import_scene.gltf(filepath=str(args.model.resolve()))
parts = [o for o in sc.objects if o.type == "MESH"]
if args.match_paint:
    for mat in bpy.data.materials:
        if mat.name == "lamp_lens":
            lens = mat.node_tree.nodes["Principled BSDF"].inputs
            lens["Base Color"].default_value = (.17, .20, .23, 1)
            lens["Alpha"].default_value = .085
            lens["Roughness"].default_value = .085
        if mat.name == "paint":
            paint = mat.node_tree.nodes["Principled BSDF"].inputs
            paint["Base Color"].default_value = (.067, .19, .35, 1)
            paint["Metallic"].default_value = .6
            paint["Roughness"].default_value = .27
            paint["Coat Weight"].default_value = .58
            paint["Coat Roughness"].default_value = .12


def aim(obj, target):
    obj.rotation_euler = (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()


def softbox(origin, w, h, power, colour, at=(0, 1.4, .6)):
    lamp = bpy.data.lights.new("Panel", "AREA")
    lamp.shape = "RECTANGLE"
    lamp.size, lamp.size_y = w, h
    lamp.energy, lamp.color = power, colour
    obj = bpy.data.objects.new("Panel", lamp)
    sc.collection.objects.link(obj)
    obj.location = origin
    aim(obj, at)
    return obj


softbox((3, -2, 5), 5, 3.5, 480, (1, .94, .86))
softbox((-3, 4, 4.5), 6, 1, 550, (.78, .88, 1))
softbox((1, 6, 3), 4, 2, 240, (1, .98, .93))
softbox((3.9, 2, 3), 4, .36, 110, (.86, .93, 1))
softbox((0, -5, 1.8), 3, .75, 120, (1, .95, .87))
bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, -.004))
floor = bpy.context.object
finish = bpy.data.materials.new("Floor")
finish.use_nodes = True
finish.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.24, .268, .31, 1)
floor.data.materials.append(finish)
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
sc.collection.objects.link(cam)
sc.camera = cam
centre = (0, 1.37, .685)


def shot(key, angle, span, target=centre, size=(1800, 1000), ortho=False, lens=55):
    if args.shots and key not in args.shots and not key.startswith("orbit-"):
        return
    cam.data.type = "ORTHO" if ortho else "PERSP"
    cam.data.ortho_scale = span
    cam.data.lens = lens
    cam.location = Vector(target) + Vector(angle).normalized() * span * lens / 36
    aim(cam, target)
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.filepath = str(args.out.resolve() / (key + ".png"))
    bpy.ops.render.render(write_still=True)


shot("front", (.92, -1, .34), 5.43)
shot("front-right", (-.95, -1, .49), 5.50)
shot("rear-left", (.82, 1., .30), 5.52)
shot("rear", (-1, 1, .385), 5.58)
shot("side", (1, 0, .022), 5.42, size=(1950, 820), ortho=True)
shot("offside", (-1, 0, .022), 5.42, size=(1950, 820), ortho=True)
shot("roof", (1, 0, 8), 5.35, ortho=True)
shot("nose", (0, -1, .15), 2.95, (0, -.46, .69), (1600, 1024))
shot("aft", (0, 1, .15), 2.95, (0, 3.15, .69), (1600, 1024))
shot("windows", (1, -.25, .21), 2.98, (.61, 1.62, 1.09), (1800, 750))
shot("tail", (.6, 1, .19), 1.47, (.45, 3.64, .79), (1550, 960))
shot("flank", (1, -.71, .18), 1.76, (.85, 1.08, .944), (1550, 960))
shot("lights", (.43, -1, .18), 1.25, (.47, -.71, .60), (1500, 960))
shot("bonnet", (.66, -1, .73), 2.91, (0, -.22, .81), (1680, 1000))
shot("arch", (1, -.33, .15), 1.48, (.80, .01, .53), (1440, 1100))
for i in range(args.orbit):
    a = tau * i / args.orbit
    shot(f"orbit-{i:03}", (sin(a), -cos(a), .34), 5.76, size=(1920, 1080))

floor.hide_render = True
shot("under", (1, 0, -7), 5.38, ortho=True)
floor.hide_render = False
fill = softbox((0, 1.3, 1.29), .75, .45, 8, (1, .99, .94), at=(0, .65, .65))
shot("cockpit", (0, 1, .41), 1.85, (0, .52, .785), (1620, 1024), lens=21)
aim(fill, (0, 2.26, .80))
fill.data.energy = 14
shot("bench", (0, -1, .2), 1.75, (0, 2.28, .803), (1620, 1024), lens=17)
fill.hide_render = True
for part in parts:
    part.hide_render = not part.name.startswith(("seat", "steering", "dashboard", "door_trim_F", "door_trim_R",
                                                 "console", "carpet", "instrument"))
shot("cabin", (-.93, .74, .94), 3.28, (0, 1.38, .65), (1800, 1150))
shot("seats", (.40, -.80, .64), 3.35, (0, 1.38, .65), (1800, 1150))
for part in parts:
    part.hide_render = part.name.startswith(("hood_", "fender_", "wheel_well_", "door_trim_", "roof_panel"))
shot("engine", (.37, -1., 1.6), 2.41, (0, -.01, .47), (1650, 1170))
