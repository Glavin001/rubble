"""CPU Cycles camera for fe_bind_check films. No physics or geometry corrections."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector


sys.path.insert(0, str(Path(__file__).resolve().parent))
from coatings import laminated, targets


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("film", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shot", choices=["track", "high", "plan", "offset", "detail", "portrait"], default="track")
    p.add_argument("--width", type=int, default=1600)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--align-to", type=Path, metavar="FILM",
                   help="Place the obstacle at the same studio coordinates as a reference film")
    return p.parse_args(sys.argv[sys.argv.index("--")+1:])


args = arguments()
film = args.film
data = json.loads((film / "scene.json").read_text())
# Faster full-wall shots have a longer run-up. Translate the entire recorded
# scene together, once, to keep the barrier and fixed camera aligned across speeds.
offset = np.zeros(3, dtype=np.float32)
if args.align_to:
    ref = json.loads((args.align_to / "scene.json").read_text())
    if ref["scenario"] != data["scenario"] or len(ref["obstacles"]) != 1 or len(data["obstacles"]) != 1:
        raise ValueError("Alignment requires matching single-obstacle scenarios")
    src, dst = (record["obstacles"][0]["box"] for record in (data, ref))
    if src["half"] != dst["half"] or src.get("yaw_rad", 0) != dst.get("yaw_rad", 0):
        raise ValueError("Mismatched barrier geometry")
    dx, dy, dz = np.subtract(dst["centre"], src["centre"])
    offset[:] = dx, -dz, dy
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = args.samples
sc.cycles.max_bounces = 4
sc.cycles.transparent_max_bounces = 8
sc.cycles.use_denoising = True
sc.cycles.use_adaptive_sampling = False
sc.render.use_persistent_data = True
sc.render.resolution_x = args.width
sc.render.resolution_y = round(args.width * 9 / 16)
sc.render.resolution_percentage = 100
sc.render.image_settings.color_mode = "RGB"
sc.render.image_settings.compression = 12
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = -.45
sc.world = bpy.data.worlds.new("Bay")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (.38, .47, .58, 1)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = .55
materials = {}


def surface(name, rgb, metal=0., rough=.4, coat=0., light=0., alpha=1.):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    inp = mat.node_tree.nodes["Principled BSDF"].inputs
    inp["Base Color"].default_value = (*rgb, 1)
    inp["Roughness"].default_value = rough
    inp["Metallic"].default_value = metal
    inp["Coat Weight"].default_value = coat
    inp["Coat Roughness"].default_value = .12
    inp["Alpha"].default_value = alpha
    if light:
        inp["Emission Color"].default_value = (*rgb, 1)
        inp["Emission Strength"].default_value = light
    materials[name] = mat
    return mat


def link(name, content):
    obj = bpy.data.objects.new(name, content)
    sc.collection.objects.link(obj)
    return obj


def aim(obj, at):
    obj.rotation_euler = (Vector(at) - obj.location).to_track_quat("-Z", "Y").to_euler()


def softbox(at, target, w, h, energy, color):
    lamp = bpy.data.lights.new("Softbox", "AREA")
    lamp.shape = "RECTANGLE"
    lamp.size, lamp.size_y = w, h
    lamp.energy, lamp.color = energy, color
    obj = link("Softbox", lamp)
    obj.location = at
    aim(obj, target)


def block(name, loc, dims, material, bevel=0):
    x, y, z = [v / 2 for v in dims]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(i*x, j*y, k*z) for k in (-1, 1) for j in (-1, 1) for i in (-1, 1)],
                     [], [(0,2,3,1), (4,5,7,6), (0,1,5,4), (1,3,7,5), (3,2,6,7), (2,0,4,6)])
    mesh.materials.append(material)
    obj = link(name, mesh)
    obj.location = loc
    if name == "Overhead" and args.shot in ("plan", "offset"):
        obj.visible_camera = False
    if bevel:
        mod = obj.modifiers.new("Machined edge", "BEVEL")
        mod.width, mod.segments = bevel, 3
    return obj


def texture(mat, scale, low, high, bump):
    """World-scale concrete mottling with fixed grain across frames."""
    n = mat.node_tree
    bsdf = n.nodes["Principled BSDF"]
    tex = n.nodes.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 6
    tex.inputs["Roughness"].default_value = .71
    n.links.new(n.nodes.new("ShaderNodeTexCoord").outputs["Object"], tex.inputs[0])
    mix = n.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (*low, 1)
    mix.inputs[2].default_value = (*high, 1)
    n.links.new(tex.outputs["Fac"], mix.inputs[0])
    n.links.new(mix.outputs[0], bsdf.inputs["Base Color"])
    b = n.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = .34
    b.inputs["Distance"].default_value = bump
    n.links.new(tex.outputs["Fac"], b.inputs["Height"])
    n.links.new(b.outputs[0], bsdf.inputs["Normal"])


def bay():
    graphite = surface("Charcoal", (.036,.047,.065), .36, .39)
    plate = surface("Plate", (.099,.121,.153), .54, .43)
    seam = surface("Seam", (.017,.02,.022), 0, .77)
    white = surface("Mark", (.73,.78,.81), 0, .35)
    amber = surface("Amber", (1.,.46,.012), .06, .29)
    diffuser = surface("Diffuser", (.7,.86,1), light=3.8)
    floor = surface("Floor", (.14,.165,.19), .23, .30)
    texture(floor, 1.8, (.077,.088,.11), (.17,.19,.22), .00065)
    block("Polished concrete", (0,0,-.05), (60,60,.099), floor)
    for i in range(-6, 7):
        block("Joint", (i*3+1.5,0,0), (.008,38,.0002), seam)
        block("Joint", (0,i*3,0), (38,.008,.0002), seam)
    for sign in (-1,1):
        block("Inlay", (sign*2.42,0,.001), (.058,32,.001), white)
        block("Inlay", (sign*2.54,0,.001), (.022,32,.001), amber)
        for i in range(-24,25):
            long = i%5 == 0
            w = .30 if long else .095
            block("Reference", (sign*(2.38-w/2), i*.25, .001), (w,.029 if long else .017,.001), white)
        # The light wall and its lower crash protection rail.
        for i in range(-7,8):
            y = i*2.5
            block("Lining", (sign*12,y,2.85), (.12,2.47,5.7), graphite)
            block("Stanchion", (sign*11.86,y-1.25,2.85), (.18,.115,5.7), plate)
            for z in (1.12,3.55):
                block("Light", (sign*11.91,y,z), (.055,2.46,.053 if z < 2 else 1.0), diffuser)
            block("Wall", (y,sign*16,2.85), (2.475,.13,5.7), plate)
            block("Rail", (y,sign*15.928,1.12), (2.475,.02,.05), diffuser)
        block("Rail", (sign*11.84,0,.26), (.25,32,.32), graphite, .025)
        block("Rail", (sign*11.70,0,.33), (.04,32,.035), amber)
    for x in (-5,-2,2,5):
        for y in range(-12,13,4):
            block("Overhead", (x,y,5.8), (.48,3.87,.05), diffuser)
    softbox((3,-2,5), (0,0,.6), 5, 3, 760, (1,.92,.82))
    softbox((-4,1.5,3.8), (0,1,.65), 5.5, 1.25, 555, (.74,.87,1))
    softbox((1,5,4.8), (0,1,.4), 5, 1.15, 560, (.84,.94,1))
    wall = surface("Wall", (.17,.2,.22), .22,.52)
    texture(wall, 4, (.08,.1,.12), (.34,.37,.42), .006)
    for obstacle in data["obstacles"]:
        if "box" not in obstacle or obstacle.get("yaw_rad", 0) or obstacle.get("box",{}).get("yaw_rad",0):
            raise ValueError("Only axis-aligned rigid box obstacles are supported")
        b = obstacle["box"]
        x, z, y = b["centre"]
        a, c, d = b["half"]
        y = -y
        pole = max(a,d) < .3
        x, y, z = (x + float(offset[0]), y + float(offset[1]), z + float(offset[2]))
        block("Barrier", (x,y,z), (2*a,2*d,2*c), amber if pole else wall)
        if pole:
            for i in range(21):
                block("Reference band", (x,y,.1+i*.2), (2*a+.0008,2*d+.0008,.068), graphite)
            block("Backing", (x,y,3.79), (2*a+.002,2*d+.002,.42), plate)
        else:
            for side in (-1,1):
                block("Corner", (x+side*(a-.07), y+d+.0005,z), (.14,.001,2*c), amber)
                block("Corner", (x+side*(a+.0005), y+d-.07,z), (.001,.14,2*c), amber)
                for i in range(int(c/.16)):
                    block("Reference band", (x+side*(a-.07), y+d+.0011,.08+i*.32), (.14,.001,.16), graphite)
                    block("Reference band", (x+side*(a+.0011), y+d-.07,.08+i*.32), (.001,.14,.16), graphite)
            for i in range(-9,10):
                block("Datum", (x+i*.2,y+d+.0007,1.35), (.012,.001,.17 if i%5==0 else .077), white)
            block("Datum", (x,y+d+.0007,1.24), (2*a-.32,.001,.014), white)


def roll(positions, k):
    """Integrate the recorded angular speeds about each deformed tyre's own axle.

    The visual skin supplies suspension pose and steering but no wheel spin.
    For this rig +X is the left axle direction and forward is Blender -Y.
    """
    if not k or not data.get("wheel_axles") or not data.get("wheel_spin_rad_s") or len(data["wheel_spin_rad_s"][0]) != 4:
        return
    dt = np.diff(data["times_s"][:k+1])
    omega = np.array(data["wheel_spin_rad_s"][:k+1])
    theta = dt @ ((omega[1:] + omega[:-1]) * .5)
    ranges = {n.split(":")[-1]:slice(i,i+j) for n,i,j in data["pieces"]}
    axles = np.asarray(data["wheel_axles"], dtype=int)
    hubs = np.memmap(film/"nodes.bin", mode="r", dtype="<f4",
                     shape=(data["frames"],data["node_count"],3))[k, axles]
    hubs = hubs[:,:,[0,2,1]] * [1,-1,1]
    for (a,b), label, angle in zip(hubs, ("FL","FR","RL","RR"), theta):
        if "wheel_"+label not in ranges:
            continue
        centre = (a+b)*.5
        normal = (b-a)/max(1e-8,np.linalg.norm(b-a))
        if label.endswith("R"):
            normal = -normal
        c, s = math.cos(angle), math.sin(angle)
        for part in ("wheel_", "rim_", "hub_"):
            if part+label in ranges:
                coords = positions[ranges[part+label]]
                v = coords - centre
                coords[:] = centre + c*v + s*np.cross(normal,v) + (1-c)*(v@normal)[:,None]*normal


def position(k):
    p = np.fromfile(film / f"frame_{k:04d}.bin", "<f4").reshape(-1,3)
    points = np.stack([p[:,0], -p[:,2], p[:,1]], 1)
    roll(points, k)
    points += offset
    return points


def paint_for(n):
    if n.startswith("glass_windshield"):
        return "Laminate"
    if n.startswith("glass_"):
        return "Glass"
    if "grille" in n:
        return "Vent" if "louvre" in n else "Black"
    if "projector" in n:
        return "Projector"
    if n.startswith(("handle", "rim", "hub", "bezel")) or "bezel" in n:
        return "Alloy"
    if n.startswith("headlamp"):
        return "Lamp"
    if n.startswith("tail_lamp"):
        return "Rear"
    if n.startswith("wheel_"):
        return "Tyre"
    if n.startswith(("mirror", "steering_wheel", "dashboard", "door_trim", "console", "carpet", "window_seal", "wheel_well")):
        return "Black"
    if n == "instrument_panel":
        return "Vent"
    if n.startswith("seat"):
        return "Leather"
    if "_outer" in n or n.startswith(("fender", "fuel_flap", "roof_panel", "bumper_cover")):
        return "Paint"
    return "Steel"


def vehicle():
    surface("Steel", (.095,.112,.134), .60,.35)
    surface("Paint", (.009,.105,.294), .66,.25,.61)
    surface("Tyre", (.013,.014,.017), 0,.72)
    surface("Glass", (.012,.027,.037), .12,.16,.4, alpha=.66)
    surface("Rear", (.48,.003,.004), .18,.16,.69)
    surface("Lamp", (.11,.14,.17), .73,.15,.59)
    surface("Alloy", (.48,.53,.59), .85,.25,.26)
    surface("Projector", (.69,.83,1), .43,.18,.73,.65)
    surface("Black", (.013,.017,.022), .13,.38)
    surface("Vent", (.072,.08,.095), .55,.31)
    surface("Leather", (.07,.063,.056), 0,.63)
    with (film / "mesh.bin").open("rb") as f:
        nv, nt = struct.unpack("<II", f.read(8))
        f.seek(nv*12,1)
        tri = np.fromfile(f, "<i4", nt*3).reshape(-1,3)
    obj = bpy.data.meshes.new("Bound panels")
    obj.vertices.add(nv)
    obj.vertices.foreach_set("co", position(0).ravel())
    obj.loops.add(nt*3)
    obj.loops.foreach_set("vertex_index", tri.ravel())
    obj.polygons.add(nt)
    obj.polygons.foreach_set("loop_start", np.arange(0,nt*3,3, dtype="i4"))
    obj.polygons.foreach_set("loop_total", np.full(nt,3,dtype="i4"))
    ranges = {n.split(":")[-1]:slice(i,i+j) for n,i,j in data["pieces"]}
    targets(obj, materials["Paint"], position(0), ranges)
    laminate = surface("Laminate", (.012,.027,.037), .12,.16,.4, alpha=.66)
    trigger = laminated(obj, laminate, position(0), ranges)
    ids = np.zeros(nv, dtype="i4")
    for name, start, count in data["pieces"]:
        name = name.split(":")[-1]
        ids[start:start+count] = list(materials).index(paint_for(name))
    face_ids = ids[tri[:,0]]
    rig = film.parent.parent / "rig/kit_midsize/kit_midsize.glb"
    if rig.is_file() and "window_seal_c" in ranges:
        from orbit.finishes import finishes
        bands = finishes(rig, data, (film/"mesh.bin").read_bytes())
        # Retain the lab paint with its measuring targets, and the separate
        # damaged-glass shader. Use the authored finishes within every other part.
        # Indices are contiguous by piece, but unordered within a piece.
        boundaries = np.maximum.accumulate(tri[:, 0])
        for name, spans in bands.items():
            start = int(boundaries.searchsorted(ranges[name].start))
            for length, r, g, b, rough, metal, coat, light, alpha in spans:
                count = length // 3
                if coat and paint_for(name) == "Paint":
                    key = "Paint"
                else:
                    key = f"Finish {r} {g} {b} {rough} {metal} {coat}"
                    if key not in materials:
                        surface(key, (r,g,b), metal, rough, coat, light, alpha)
                face_ids[start:start+count] = list(materials).index(key)
                start += count
    for m in materials.values():
        obj.materials.append(m)
    obj.polygons.foreach_set("material_index", face_ids)
    obj.polygons.foreach_set("use_smooth", np.ones(nt,dtype=bool))
    obj.update()
    link("Vehicle", obj)
    return obj, trigger


def camera():
    pole = data["obstacles"][0]["box"]["half"][0] < .3
    if pole and args.shot == "offset":
        raise ValueError("The offset camera requires a wall")
    cam = link("Camera", bpy.data.cameras.new("Camera"))
    sc.camera = cam
    target, direction, width = ({
        "track": ((.28,.97,.58), (1,-1.02,.48), 5.87),
        "plan": ((.5,1.33,.75), (.866,.5,2.2), 8.4),
        "high": ((.12,1.17,.54), (.49,-.12,1), 6.1),
        "detail": ((.97,1.43,.82), (1,.61,.34), 3.78),
        "portrait": ((0,1.36,.69), (-.82,-1,.26), 5.60)
    } if pole else {
        "track": ((0,.43,.59), (1,.094,.27), 7.85),
        "plan": ((0,-.82,.75), (1,0,2.1), 5.75),
        # Look over the free side so the half-width wall does not hide the nose.
        "offset": ((-.48,-.30,.76), (-1,-.15,1.65), 8.65),
        "high": ((0,.6,.56), (.72,.31,1.27), 7.85),
        "detail": ((.35,-1.14,.8), (1,.3,.30), 3.82),
        "portrait": ((0,1.36,.69), (-.82,-1,.26), 5.60)
    })[args.shot]
    cam.data.lens = 59 if pole else 48
    cam.location = Vector(target) + Vector(direction).normalized()*width*cam.data.lens/36
    aim(cam, target)
    return cam


def render():
    bay()
    mesh, trigger = vehicle()
    cam = camera()
    sc.view_layers[0].update()
    fail = min((u["broken_ms"] for u in data.get("units",[]) if u["kind"] == "laminated"
                and u["broken_ms"] is not None), default=math.inf)
    args.out.mkdir(exist_ok=True, parents=True)
    camera_info = dict(location=list(cam.location), quaternion=list(cam.matrix_world.to_quaternion()),
                       lens=cam.data.lens, sensor_width=cam.data.sensor_width, shot=args.shot)
    if args.align_to:
        # Projection tools consume the original solver coordinates.
        camera_info["studio_offset"] = offset.tolist()
        camera_info["location"] = (np.asarray(cam.location) - offset).tolist()
    (args.out / 'camera.json').write_text(json.dumps(camera_info, indent=2))
    for k in range(args.start, min(args.stop or data["frames"],data["frames"]),args.step):
        path = args.out / f"f{k:04d}.png"
        if args.resume and path.exists():
            continue
        if trigger is not None:
            trigger.default_value = 1. if "times_ms" in data and data["times_ms"][k] >= fail else 0.
        mesh.vertices.foreach_set("co", position(k).ravel())
        mesh.update()
        sc.render.filepath = str(path.resolve())
        bpy.ops.render.render(write_still=True)


render()
