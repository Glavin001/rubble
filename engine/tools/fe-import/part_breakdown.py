"""A picture of a car's parts from its neutral FE summary (a generated design's from
`gen_summary`, or a converted model's): what each part is made of, or what kind of part it is.

    blender -b -P tools/fe-import/part_breakdown.py -- SUMMARY_DIR OUT.png [--mode grade|parts] [--title TEXT] [--report CAR/reduce_report.json] [--size 1800x1200] [--samples 96]\n        [--view front|rear|side|top|under|nose | --views front,rear,side,top] [--explode 0.6]

  grade   the body-in-white alone (welded steel members and panels, the bumper beams and the
          subframes; no closures, glass, trim or drivetrain), each part in the colour of its
          steel: by the yield stress the summary gives it, on one scale for every car. A
          generated design's body is told by its parts' names; a converted model's needs
          --report (the conversion's own report: its parts classed `body`, and the steel
          of its bumper class)
  parts   every part, pulled apart (doors out, hood and lid up, covers and beams off the
          ends, roof up, drivetrain and running gear down), in the colour of its kind

--views makes OUT_<view>.png for each and OUT.png as one sheet of them. --explode F (by
steel) moves each part off the car's middle by F times its own distance from it, so the
joints between steels inside the body show. A title (--title: the car's name; the summary's by default), what is shown and a legend are drawn into the picture (ffmpeg's drawtext) and a table of the parts is printed
(name, steel, gauge, mass). Reads only SUMMARY_DIR/{model.json, nodes.f32, tris.u32}.
"""
import json, os, subprocess, sys
import bpy, numpy as np
from mathutils import Vector

GRADES = [  # (least yield MPa, name, colour): one scale for every car
    (800, "Ultra-high-strength steel (800 MPa and over)", (0.85, 0.04, 0.04)),
    (550, "Extra-high-strength steel (550 to 800 MPa)", (0.95, 0.45, 0.05)),
    (330, "Very-high-strength steel (330 to 550 MPa)", (0.95, 0.80, 0.05)),
    (210, "High-strength steel (210 to 330 MPa)", (0.10, 0.50, 0.90)),
    (0, "Mild steel (yield under 210 MPa)", (0.62, 0.63, 0.65)),
]
ALUMINIUM = ("Aluminium", (0.25, 0.75, 0.15))
KINDS = [  # (name, colour, how far it is pulled off: (across by side, up, forward by end))
    ("Body structure (welded steel)", (0.10, 0.50, 0.90)),
    ("Doors, hood, lid, fenders (steel panels)", (0.85, 0.20, 0.15)),
    ("Bumper beams and subframes", (0.20, 0.70, 0.25)),
    ("Covers, lamps, trim (plastic)", (0.95, 0.75, 0.10)),
    ("Glass", (0.45, 0.85, 0.95)),
    ("Engine, gearbox, driveline, tank", (0.55, 0.30, 0.70)),
    ("Wheels, hubs, steering", (0.25, 0.25, 0.28)),
    ("Seats, dash, console", (0.90, 0.55, 0.30)),
]
VIEWS = {  # where the camera stands off the car's middle (across, back, up), how far (spans), its name
    "front": ((0.62, -0.70, 0.36), 1.75, "from the front left"),
    "rear": ((-0.62, 0.70, 0.36), 1.75, "from the rear right"),
    "side": ((1.0, -0.02, 0.06), 1.45, "from the left side"),
    "top": ((0.0, -0.03, 1.0), 2.3, "from above (nose down the page)"),
    "under": ((0.45, -0.55, -0.60), 1.75, "from under the front"),
    "nose": ((0.30, -0.80, 0.55), 1.3, "the nose from the front"),
}
NOT_BODY = ("door_", "hood", "trunk_lid", "tailgate", "fender_", "driveshaft", "exhaust", "steering_rack", "mount_bush")

def opt(k, d):
    a = sys.argv[sys.argv.index("--") + 1:]
    return a[a.index(k) + 1] if k in a else d

def kind_of(p):
    n, mat = p["name"], p["material"]
    if n.startswith("mount_bush"):
        return None
    if str(mat.get("model") or "").startswith("ELASTIC_GL") or n.startswith("glass"):
        return 4
    if n.startswith(("hub", "wheel_F", "wheel_R", "steering")):
        return 6
    if n.startswith(("engine", "transmission", "differential", "driveshaft", "exhaust", "fuel_tank", "radiator")):
        return 5
    if n.startswith(("seat_F", "seat_rear", "dash", "console")):
        return 7
    if n.startswith(("impact_beam", "subframe")):
        return 2
    if (mat.get("density") or 7850) < 3000:
        return 3
    if n.startswith(("door_", "hood", "trunk_lid", "tailgate", "fender_")):
        return 1
    return 0

def pull(p, kind, length):
    """How far a part is moved off the car in the `parts` picture (x across, y up, z forward)."""
    n, c = p["name"], p["centroid_m"]
    side = 1.0 if c[0] > 0.05 else -1.0 if c[0] < -0.05 else 0.0
    end = 1.0 if c[2] > 0.0 else -1.0
    if n.startswith("door_") or n.startswith(("glass_door", "mirror", "handle")):
        return (0.75 * side, 0.0, 0.0)
    if n.startswith("fender_"):
        return (0.45 * side, 0.0, 0.25)
    if n.startswith("hood"):
        return (0.0, 0.55, 0.15)
    if n.startswith(("trunk_lid", "tailgate")):
        return (0.0, 0.55, -0.15)
    if n.startswith(("bumper_", "grille", "headlight", "taillight")):
        return (0.0, 0.0, 0.85 * end)
    if n.startswith("impact_beam"):
        return (0.0, 0.0, 0.45 * end)
    if n.startswith(("roof_panel", "headliner")):
        return (0.0, 0.5 if n.startswith("roof") else 0.3, 0.0)
    if n.startswith(("glass_windshield", "wiper")):
        return (0.0, 0.45, 0.35)
    if n.startswith(("glass_rear", "glass_quarter")):
        return (0.3 * side, 0.45, -0.35)
    if kind in (5, 6) or n.startswith(("subframe", "wheel_well")):
        return (0.35 * side if kind == 6 or n.startswith("wheel_well") else 0.0, -0.75 if kind != 6 else -0.35, 0.0)
    return (0.0, 0.0, 0.0)

def material(name, col, glass=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1.0)
    b.inputs["Roughness"].default_value = 0.45
    b.inputs["Metallic"].default_value = 0.0 if glass else 0.25
    if glass:
        b.inputs["Alpha"].default_value = 0.35
        m.blend_method = "BLEND"
    return m

def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    src, out = a[0], a[1]
    mode, view = opt("--mode", "grade"), opt("--view", "front")
    w, h = (int(v) for v in opt("--size", "1800x1200").split("x"))
    model = json.load(open(os.path.join(src, "model.json")))
    nodes = np.fromfile(os.path.join(src, "nodes.f32"), dtype="<f4")
    tris = np.fromfile(os.path.join(src, "tris.u32"), dtype="<u4").reshape(-1, 3)
    stride = 3 if len(nodes) % 3 == 0 and int(tris.max()) < len(nodes) // 3 and (len(nodes) % 4 or int(tris.max()) >= len(nodes) // 4) else 4
    nodes = nodes.reshape(-1, stride)[:, :3].astype(np.float64)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    mats, used, rows, by_grade = {}, set(), [], {}
    classes = None
    if opt("--report", ""):
        classes = {d["id"]: d["class"] for d in json.load(open(opt("--report", "")))["decisions"]}
    length = model.get("length_m", 4.8)
    lo, hi = np.full(3, 1e9), np.full(3, -1e9)
    explode = float(opt("--explode", "0"))
    boxes = [(q["box_lo_m"], q["box_hi_m"]) for q in model["parts"] if q.get("box_lo_m") and q["kind"] == "shell"]
    centre = 0.5 * (np.min([b[0] for b in boxes], 0) + np.max([b[1] for b in boxes], 0))
    for p in model["parts"]:
        k = kind_of(p)
        if k is None or p.get("tri_count", 0) == 0:
            continue
        if mode == "grade":
            mat = p["material"]
            rho, y = mat.get("density") or 0.0, (mat.get("yield_pa") or 0.0) * 1e-6
            metal = rho > 7000 or (2500 < rho < 3000 and not str(mat.get("model", "")).startswith("ELASTIC"))
            if classes is not None:
                body = classes.get(p["id"]) in ("body", "bumper") and y > 0.0
            else:
                body = not p["name"].startswith(NOT_BODY)
            if p["kind"] != "shell" or not metal or not body:
                continue
            g = next(i for i, gr in enumerate(GRADES) if y >= gr[0])
            name, col = (ALUMINIUM if rho < 3000 else GRADES[g][1:])
            key = name
            c = np.array(p.get("centroid_m") or centre)
            off = tuple(explode * (c - centre) * np.array([1.0, 0.9, 0.7]))
            rows.append((p["name"], f"{name.split(' (')[0]}, {y:.0f} MPa", (p.get("thickness_m") or 0.0) * 1e3, p["mass_kg"]))
            by_grade[name] = by_grade.get(name, 0.0) + p["mass_kg"]
        else:
            key, col, off = KINDS[k][0], KINDS[k][1], pull(p, k, length)
            rows.append((p["name"], KINDS[k][0], (p.get("thickness_m") or 0.0) * 1e3, p["mass_kg"]))
        used.add(key)
        if key not in mats:
            mats[key] = material(key, col, glass=(mode != "grade" and k == 4))
        t = tris[p["tri_start"]:p["tri_start"] + p["tri_count"]]
        ids, inv = np.unique(t, return_inverse=True)
        v = nodes[ids] + np.array(off)
        lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
        # the car's x across, y up, z forward -> Blender's x, z up, -y forward
        me = bpy.data.meshes.new(p["name"])
        q = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).astype(np.float32)
        f = inv.reshape(-1, 3).astype(np.int32)
        me.vertices.add(len(q)); me.loops.add(3 * len(f)); me.polygons.add(len(f))
        me.vertices.foreach_set("co", q.ravel())
        me.loops.foreach_set("vertex_index", f.ravel())
        me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(f), 3, dtype=np.int32))
        me.polygons.foreach_set("loop_total", np.full(len(f), 3, dtype=np.int32))
        me.update(calc_edges=True)
        me.materials.append(mats[key])
        ob = bpy.data.objects.new(p["name"], me)
        sc.collection.objects.link(ob)
        if len(tris) < 2_000_000 and (mode == "grade" or k in (0, 1, 2)):
            sol = ob.modifiers.new("gauge", "SOLIDIFY")  # sheet reads as sheet, not as a film
            sol.thickness, sol.offset = 0.004, 0.0
    mid = 0.5 * (lo + hi)
    span = float(np.linalg.norm(hi - lo))
    # the floor and the light
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, float(lo[1]) - 0.01))
    bpy.context.object.data.materials.append(material("floor", (0.86, 0.86, 0.87)))
    bpy.context.object.is_shadow_catcher = False
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.92, 0.92, 0.93, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    sc.world = world
    for loc, e, size in (((4, -6, 7), 420, 6.0), ((-6, 3, 6), 220, 8.0)):
        bpy.ops.object.light_add(type="AREA", location=loc)
        l = bpy.context.object
        l.data.energy, l.data.size = e, size
        l.rotation_euler = (Vector((0, 0, 0.8)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    floor = bpy.context.scene.objects["Plane"]
    target = Vector((float(mid[0]), float(-mid[2]), float(mid[1])))
    cam_data = bpy.data.cameras.new("cam")
    cam_data.lens = 55
    cam = bpy.data.objects.new("cam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples = int(opt("--samples", "96"))
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.view_settings.view_transform = "Standard"
    font = next((f for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(f)), None)
    order = [g[1] for g in reversed(GRADES)] + [ALUMINIUM[0]] if mode == "grade" else [k[0] for k in KINDS]
    cols = {**{g[1]: g[2] for g in GRADES}, ALUMINIUM[0]: ALUMINIUM[1]} if mode == "grade" else {k[0]: k[1] for k in KINDS}
    keys = [k for k in order if k in used]
    esc = lambda t: t.replace(chr(92), "").replace("'", "").replace(":", chr(92) + ":").replace(",", chr(92) + ",").replace("%", " percent")
    views = opt("--views", view).split(",")
    made = []
    for vw in views:
        # (Blender's x across, -y forward, z up) where the camera stands off the car, and how far
        d, far, name = VIEWS[vw]
        cam.location = target + Vector(d).normalized() * span * far * (1.0 if mode == "grade" else 0.92)
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        floor.hide_render = vw == "under"
        one = out if len(views) == 1 else out[:-4] + f"_{vw}.png"
        raw = one + ".raw.png"
        sc.render.filepath = raw
        bpy.ops.render.render(write_still=True)
        fs, x0 = h // 42, int(w * 0.60)
        y0 = h - (len(keys) + 1) * int(fs * 1.9)
        f = []
        for i, k in enumerate(keys):
            y = y0 + i * int(fs * 1.9)
            c = "0x%02x%02x%02x" % tuple(int(255 * v ** (1 / 2.2)) for v in cols[k])
            f.append(f"drawbox=x={x0}:y={y}:w={int(fs * 2.6)}:h={int(fs * 1.1)}:color={c}:t=fill")
            if font:
                f.append(f"drawtext=fontfile={font}:text='{esc(k)}':x={x0 + int(fs * 3.2)}:y={y}:fontsize={fs}:fontcolor=0x222222")
        # the title: the car, what the picture shows, and (by steel) the body's mass in each class
        what = "body structure by steel strength (yield stress)" if mode == "grade" else "every part, pulled apart, by kind"
        what += (", parts pulled apart" if explode > 0 and mode == "grade" else "") + f"; {name}"
        lines = [(opt("--title", model.get("name", os.path.basename(src))), int(fs * 1.7)), (what, int(fs * 1.15))]
        if by_grade:
            whole = sum(by_grade.values())
            lines.append((f"{whole:.0f} kg, by mass in percent: " + ", ".join(f"{k.split(' (')[0].replace(' steel', '').lower()} {100 * by_grade[k] / whole:.0f}" for k in order if k in by_grade), fs))
        y = int(fs * 1.4)
        for text, size in lines:
            if font:
                f.append(f"drawtext=fontfile={font}:text='{esc(text)}':x={int(fs * 1.6)}:y={y}:fontsize={size}:fontcolor=0x222222")
            y += int(size * 1.5)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", raw, "-vf", ",".join(f), one], check=True)
        os.remove(raw)
        made.append(one)
    if len(made) > 1:
        # one sheet of every view, two across
        n = len(made) + len(made) % 2
        ins = sum((["-i", m] for m in made + made[-1:] * (n - len(made))), [])
        lay = "|".join(f"{'w0' if i % 2 else '0'}_{'+'.join(['h0'] * (i // 2)) or '0'}" for i in range(n))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *ins, "-filter_complex", f"xstack=inputs={n}:layout={lay}", out], check=True)
    print(f"\n{out}: {len(rows)} parts ({mode})\n\n| part | {'steel' if mode == 'grade' else 'kind'} | gauge (mm) | mass (kg) |\n|---|---|---|---|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:.2f} | {r[3]:.1f} |")
    if by_grade:
        whole = sum(by_grade.values())
        print(f"\nby steel, of {whole:.0f} kg: " + "; ".join(f"{k.split(' (')[0]} {v:.0f} kg ({100 * v / whole:.0f} %)" for k in order if (v := by_grade.get(k))))

main()
