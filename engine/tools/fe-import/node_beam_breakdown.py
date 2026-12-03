"""A picture of a node-beam car as the solver runs it: its nodes, beams and collision triangles.

    blender -b -P tools/fe-import/node_beam_breakdown.py -- CAR.json OUT.png [--mode parts|surface|section|strength] [--apart 1] [--title TEXT] [--views front,rear,side,top] [--size 1500x1000] [--samples 48]

CAR.json is `jbeam_dump`'s (any JBeam folder: a generated car's, a converted FE model's, a
BeamNG car's), so every car is drawn from what the loader made of it, on one scale.

  parts     every node group pulled apart (doors out, hood and lid up, covers off the ends,
            drivetrain and running gear down), in the colour of its kind; collision triangles
            as sheet, beams as rods, nodes as balls
  surface   the collision skin alone, painted smoothly by its strength: at each skin node the
            yield forces of its part's beams there spread over the skin it owns, Σ(F·L/2) / (2·A),
            a force per metre of width (kN/m), which is what a sheet's yield stress times its
            gauge is (300 MPa at 1 mm = 300 kN/m). One log scale for every car; --apart 1 pulls
            the parts apart; each part's mean (by area) is printed
  section   the collision skin painted by what the car's cross-section there yields at when
            pushed along the car: at each of 40 stations nose to tail, Σ yield·|cos| of the
            beams of the body, its panels and its bumper beams that cross that plane (kN; no
            drivetrain, wheels, trim or cabin lumps). A crush zone reads weak, a cabin strong.
            The profile is printed
  strength  the car together, each beam in the colour of the force it yields at (its deform
            threshold; one log scale for every car), no triangles

Beams that only stop (support) or bound (suspension) are drawn thin and grey. A title, what is
shown and a legend are drawn into the picture (ffmpeg's drawtext); the counts are printed.
A BeamNG car's or a converted model's pictures are local data: keep them under out/.
"""
import json, os, subprocess, sys
import bpy, numpy as np
from mathutils import Vector

KINDS = [
    ("Body structure", (0.10, 0.50, 0.90)),
    ("Doors, hood, lid, fenders", (0.85, 0.20, 0.15)),
    ("Bumper beams and subframes", (0.20, 0.70, 0.25)),
    ("Covers, lamps, trim", (0.95, 0.75, 0.10)),
    ("Engine, gearbox, driveline, tank", (0.55, 0.30, 0.70)),
    ("Wheels, hubs, suspension, steering", (0.25, 0.25, 0.28)),
    ("Seats, dash, cabin", (0.90, 0.55, 0.30)),
]
FORCES = [  # (least yield kN, name, colour)
    (30.0, "yields at 30 kN and over", (0.85, 0.04, 0.04)),
    (10.0, "10 to 30 kN", (0.95, 0.45, 0.05)),
    (3.0, "3 to 10 kN", (0.95, 0.80, 0.05)),
    (1.0, "1 to 3 kN", (0.20, 0.70, 0.25)),
    (0.3, "0.3 to 1 kN", (0.10, 0.50, 0.90)),
    (0.0, "under 0.3 kN", (0.55, 0.30, 0.70)),
]
NEVER = ("never yields (rigid, mount or suspension)", (0.30, 0.30, 0.32))
STOP = ("stops and bounds (no pull)", (0.72, 0.72, 0.74))
VIEWS = {
    "front": ((0.62, -0.70, 0.36), 1.75, "from the front left"),
    "rear": ((-0.62, 0.70, 0.36), 1.75, "from the rear right"),
    "side": ((1.0, -0.02, 0.06), 1.45, "from the left side"),
    "top": ((0.0, -0.03, 1.0), 2.3, "from above (nose down the page)"),
    "under": ((0.45, -0.55, -0.60), 1.75, "from under the front"),
}

RAMP = [(3.0, (0.35, 0.10, 0.55)), (10.0, (0.10, 0.35, 0.90)), (30.0, (0.10, 0.70, 0.75)), (100.0, (0.25, 0.75, 0.25)), (300.0, (0.95, 0.80, 0.05)), (1000.0, (0.95, 0.40, 0.05)), (3000.0, (0.80, 0.04, 0.04))]

def ramp(v):
    """A strength's colour (kN/m; log between RAMP's stops)."""
    x = np.log10(min(max(v, RAMP[0][0]), RAMP[-1][0]))
    for (a, ca), (b, cb) in zip(RAMP, RAMP[1:]):
        if x <= np.log10(b):
            f = (x - np.log10(a)) / (np.log10(b) - np.log10(a))
            return tuple(ca[i] + f * (cb[i] - ca[i]) for i in range(3))
    return RAMP[-1][1]

def skin_strength(car, P, gname):
    """Per skin node: (kN/m, the skin area it owns)."""
    A, W = np.zeros(len(P)), np.zeros(len(P))
    for t in car["triangles"]:
        a, b, c = (P[i] for i in t["nodes"])
        A[list(t["nodes"])] += 0.5 * np.linalg.norm(np.cross(b - a, c - a)) / 3.0
    for b in car["beams"]:
        d = b.get("deform")
        if str(b["kind"]).lower() != "normal" or d is None or float(d) > 1e12 or gname[b["a"]] != gname[b["b"]]:
            continue
        W[[b["a"], b["b"]]] += float(d) * np.linalg.norm(P[b["a"]] - P[b["b"]]) / 2.0
    return np.where(A > 1e-4, W / np.maximum(2.0 * A, 1e-9) / 1e3, 0.0), A

def opt(k, d):
    a = sys.argv[sys.argv.index("--") + 1:]
    return a[a.index(k) + 1] if k in a else d

def has(g, *w):
    return any(x in g for x in w)

def kind_of(g):
    g = g.lower()
    if has(g, "hub", "wheel", "strut", "shock", "arm_", "swaybar", "tierod", "steeringbox", "suspension", "spring", "coilover"):
        return 5
    if has(g, "bumper_beam", "subframe", "bumperbar"):
        return 2
    if has(g, "engine", "transmission", "diff", "exhaust", "tank", "radiator", "airbox", "driveshaft", "battery", "intake"):
        return 4
    if has(g, "seat", "dash", "shifter", "steeringwheel", "console", "lump_"):
        return 6
    if has(g, "bumper", "light", "mirror", "skirt", "grille", "spoiler", "glass", "fascia", "plate", "wiper"):
        return 3
    if has(g, "door", "hood", "trunk", "tailgate", "fender"):
        return 1
    return 0

def pull(g, k, c):
    g = g.lower()
    side = 1.0 if c[0] > 0.05 else -1.0 if c[0] < -0.05 else 0.0
    end = 1.0 if c[2] > 0.0 else -1.0
    if has(g, "door", "mirror", "skirt"):
        return (0.75 * side, 0.0, 0.0)
    if has(g, "fender"):
        return (0.45 * side, 0.0, 0.25 * end)
    if has(g, "hood"):
        return (0.0, 0.55, 0.15)
    if has(g, "trunk", "tailgate", "spoiler"):
        return (0.0, 0.55, -0.15)
    if has(g, "bumper_beam", "bumperbar"):
        return (0.0, 0.0, 0.45 * end)
    if has(g, "bumper", "light", "grille", "fascia", "plate"):
        return (0.0, 0.0, 0.85 * end)
    if has(g, "hardtop", "roof"):
        return (0.0, 0.5, 0.0)
    if k == 5:
        return (0.35 * side, -0.35, 0.0)
    if k in (2, 4):
        return (0.0, -0.75, 0.0)
    if k == 6:
        return (0.0, 0.9, 0.0)
    return (0.0, 0.0, 0.0)

def material(name, col, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1.0)
    b.inputs["Roughness"].default_value = 0.5
    b.inputs["Alpha"].default_value = alpha
    return m

def to_bl(v):
    """The car's x across, y up, z forward -> Blender's x, -y forward, z up."""
    v = np.asarray(v, dtype=np.float64)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1).astype(np.float32)

def rods(name, pts, pairs, radius, mat, sc):
    if not len(pairs):
        return
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", radius, 1
    for a, b in pairs:
        s = cu.splines.new("POLY")
        s.points.add(1)
        s.points[0].co, s.points[1].co = (*pts[a], 1.0), (*pts[b], 1.0)
    cu.materials.append(mat)
    sc.collection.objects.link(bpy.data.objects.new(name, cu))

def balls(name, pts, radius, mat, sc):
    if not len(pts):
        return
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=radius)
    base = bpy.context.object
    bv = np.array([v.co[:] for v in base.data.vertices], dtype=np.float32)
    bf = np.array([p.vertices[:] for p in base.data.polygons], dtype=np.int32)
    bpy.data.objects.remove(base)
    v = (pts[:, None, :] + bv[None]).reshape(-1, 3)
    f = (bf[None] + (np.arange(len(pts)) * len(bv))[:, None, None]).reshape(-1, 3)
    sheet(name, v, f, mat, sc)

def sheet(name, v, f, mat, sc, thick=0.0):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.loops.add(3 * len(f)); me.polygons.add(len(f))
    me.vertices.foreach_set("co", np.asarray(v, dtype=np.float32).ravel())
    me.loops.foreach_set("vertex_index", np.asarray(f, dtype=np.int32).ravel())
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * len(f), 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(len(f), 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    if thick:
        ob.modifiers.new("gauge", "SOLIDIFY").thickness = thick

def main():
    a = sys.argv[sys.argv.index("--") + 1:]
    src, out = a[0], a[1]
    mode = opt("--mode", "parts")
    w, h = (int(v) for v in opt("--size", "1500x1000").split("x"))
    car = json.load(open(src))
    P = np.array([n["position"] for n in car["nodes"]], dtype=np.float64)
    groups = car.get("node_groups") or []
    gname = [groups[n["self_group"] - 1] if n.get("self_group") else "" for n in car["nodes"]]
    names = sorted(set(gname))
    cent = {g: P[[i for i, x in enumerate(gname) if x == g]].mean(0) for g in names}
    kinds = {g: kind_of(g) for g in names}
    apart = mode == "parts" or opt("--apart", "0") == "1"
    off = {g: np.array(pull(g, kinds[g], cent[g]) if apart else (0.0, 0.0, 0.0)) for g in names}
    Q = to_bl(P + np.array([off[g] for g in gname]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    used, mats = [], {}
    def mat(key, col, alpha=1.0):
        if (key, alpha) not in mats:
            mats[(key, alpha)] = material(key, col, alpha)
            if alpha == 1.0 and key not in used:
                used.append(key)
        return mats[(key, alpha)]
    stop = lambda b: str(b["kind"]).lower() in ("support", "bounded", "rope", "hydro")
    pulls = [b for b in car["beams"] if not stop(b)]
    stops = [b for b in car["beams"] if stop(b)]
    if mode == "parts":
        for k, (kn, col) in enumerate(KINDS):
            ids = [i for i, g in enumerate(gname) if kinds[g] == k]
            if not ids:
                continue
            m = mat(kn, col)
            balls(f"nodes{k}", Q[ids], 0.016, m, sc)
            # a beam is drawn with its first node's part; one between two pulled-apart parts is a fastening, left out
            rods(f"beams{k}", Q, [(b["a"], b["b"]) for b in pulls if kinds[gname[b["a"]]] == k and (off[gname[b["a"]]] == off[gname[b["b"]]]).all()], 0.004, m, sc)
            t = [t["nodes"] for t in car["triangles"] if kinds[gname[t["nodes"][0]]] == k and all((off[gname[i]] == off[gname[t["nodes"][0]]]).all() for i in t["nodes"])]
            if t:
                sheet(f"skin{k}", Q, t, mat(kn, tuple(0.5 + 0.5 * c for c in col), 0.999), sc, 0.003)
    elif mode == "section":
        zs = np.linspace(P[:, 2].max(), P[:, 2].min(), 42)[1:-1]
        prof = np.zeros(len(zs))
        for b in car["beams"]:
            dfm = b.get("deform")
            if str(b["kind"]).lower() != "normal" or dfm is None or float(dfm) > 1e12 or kinds[gname[b["a"]]] > 2 or kinds[gname[b["b"]]] > 2:
                continue
            p, q = P[b["a"]], P[b["b"]]
            cross = (p[2] - zs) * (q[2] - zs) < 0
            prof[cross] += float(dfm) * abs(p[2] - q[2]) / max(np.linalg.norm(p - q), 1e-9) / 1e3
        S = np.interp(-P[:, 2], -zs, prof)
        A = np.ones(len(P))
    if mode in ("surface", "section"):
        if mode == "surface":
            S, A = skin_strength(car, P, gname)
        # (the section's colours run 150 kN to 4,700 kN over the same ramp)
        tone = (lambda v: 3.0 * (v / 150.0) ** 2) if mode == "section" else (lambda v: v)
        tri = np.array([t["nodes"] for t in car["triangles"] if all((off[gname[i]] == off[gname[t["nodes"][0]]]).all() for i in t["nodes"])], dtype=np.int32)
        m = bpy.data.materials.new("strength")
        m.use_nodes = True
        at = m.node_tree.nodes.new("ShaderNodeVertexColor")
        at.layer_name = "strength"
        bs = m.node_tree.nodes["Principled BSDF"]
        m.node_tree.links.new(at.outputs["Color"], bs.inputs["Base Color"])
        bs.inputs["Roughness"].default_value = 0.6
        sheet("skin", Q, tri, m, sc)
        me = bpy.data.meshes["skin"]
        ca = me.color_attributes.new("strength", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", np.array([(*ramp(tone(v)), 1.0) if v > 0 else (0.4, 0.4, 0.42, 1.0) for v in S], dtype=np.float32).ravel())
        for pl in me.polygons:
            pl.use_smooth = True
        surf_rows = []
        for g in names:
            ids = [i for i, x in enumerate(gname) if x == g and A[i] > 1e-4 and S[i] > 0]
            if ids:
                surf_rows.append((g or "(no group)", float((S[ids] * A[ids]).sum() / A[ids].sum()), float(A[ids].sum())))
        tot = [i for i in range(len(P)) if A[i] > 1e-4 and S[i] > 0]
        srt = np.sort(S[tot])
        if mode == "section":
            n = len(prof) // 8
            surf_rows = []
            surf_note = "the section yields at (kN), by eighth of the length, nose to tail: " + " ".join(f"{prof[i * n:(i + 1) * n].mean():.0f}" for i in range(8))
        else:
            surf_note = f"skin strength, kN/m: median {srt[len(srt) // 2]:.0f}, weakest tenth {srt[len(srt) // 10]:.0f}, strongest tenth {srt[9 * len(srt) // 10]:.0f}"
    if mode == "strength":
        balls("nodes", Q, 0.010, mat("nodes", (0.2, 0.2, 0.22), 0.999), sc)
        for lo, fn, col in FORCES:
            hi = min([f[0] for f in FORCES if f[0] > lo], default=float("inf"))
            sel = [(b["a"], b["b"]) for b in pulls if b.get("deform") is not None and lo <= float(b["deform"]) / 1e3 < hi and float(b["deform"]) < 1e12]
            if sel:
                rods(fn, Q, sel, 0.006, mat(fn, col), sc)
        sel = [(b["a"], b["b"]) for b in pulls if b.get("deform") is None or float(b["deform"]) >= 1e12]
        if sel:
            rods("never", Q, sel, 0.006, mat(*NEVER), sc)
    if mode == "strength":
        rods("stops", Q, [(b["a"], b["b"]) for b in stops], 0.0025, mat(*STOP), sc)
    lo, hi = Q.min(0), Q.max(0)
    mid, span = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, float(lo[2]) - 0.02))
    floor = bpy.context.object
    floor.data.materials.append(material("floor", (0.86, 0.86, 0.87)))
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
    target = Vector([float(x) for x in mid])
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 55
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.engine = "CYCLES"
    sc.cycles.samples = int(opt("--samples", "48"))
    sc.cycles.use_denoising = True
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.view_settings.view_transform = "Standard"
    font = next((f for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if os.path.exists(f)), None)
    cols = {**{k[0]: k[1] for k in KINDS}, **{f[1]: f[2] for f in FORCES}, NEVER[0]: NEVER[1], STOP[0]: STOP[1]}
    order = [k[0] for k in KINDS] + [f[1] for f in FORCES] + [NEVER[0], STOP[0]]
    keys = [k for k in order if k in used]
    if mode == "section":
        keys = [f"{int(round(150.0 * (v / 3.0) ** 0.5, -1))} kN" for v, _ in RAMP]
        cols.update({k: RAMP[i][1] for i, k in enumerate(keys)})
    if mode == "surface":
        keys = [f"{int(v)} kN/m" + (f" (as {int(v)} MPa sheet at 1 mm)" if i == 4 else "") for i, (v, _) in enumerate(RAMP)]
        cols.update({k: RAMP[i][1] for i, k in enumerate(keys)})
    esc = lambda t: t.replace(chr(92), "").replace("'", "").replace(":", chr(92) + ":").replace(",", chr(92) + ",").replace("%", " percent")
    mass = sum(n["mass"] for n in car["nodes"])
    what = {"parts": "the node-beam model, parts pulled apart, by kind", "surface": "the collision skin by its strength (beam yield force per metre of width)" + (", parts pulled apart" if apart else ""), "section": "the skin by the force its cross-section yields at, pushed along the car"}.get(mode, "the node-beam model, each beam by the force it yields at")
    counts = f"{len(car['nodes'])} nodes, {len(pulls)} beams and {len(stops)} stops, {len(car['triangles'])} collision triangles, {len(names)} node groups, {mass:.0f} kg"
    views, made = opt("--views", "front,rear,side,top").split(","), []
    for vw in views:
        d, far, name = VIEWS[vw]
        cam.location = target + Vector(d).normalized() * span * far * 0.92
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        floor.hide_render = vw == "under"
        one = out if len(views) == 1 else out[:-4] + f"_{vw}.png"
        sc.render.filepath = one + ".raw.png"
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
        y = int(fs * 1.4)
        for text, size in [(opt("--title", car.get("name", "car")), int(fs * 1.7)), (f"{what}; {name}", int(fs * 1.15)), (surf_note if mode in ("surface", "section") else counts, fs)]:
            if font:
                f.append(f"drawtext=fontfile={font}:text='{esc(text)}':x={int(fs * 1.6)}:y={y}:fontsize={size}:fontcolor=0x222222")
            y += int(size * 1.5)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", one + ".raw.png", "-vf", ",".join(f), one], check=True)
        os.remove(one + ".raw.png")
        made.append(one)
    if len(made) > 1:
        n = len(made) + len(made) % 2
        ins = sum((["-i", m] for m in made + made[-1:] * (n - len(made))), [])
        lay = "|".join(f"{'w0' if i % 2 else '0'}_{'+'.join(['h0'] * (i // 2)) or '0'}" for i in range(n))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *ins, "-filter_complex", f"xstack=inputs={n}:layout={lay}", out], check=True)
    print(f"{out}: {counts}")
    if mode == "section":
        print(surf_note)
        print("stations nose to tail (kN): " + " ".join(f"{v:.0f}" for v in prof))
    if mode == "surface":
        print(surf_note + "\n\n| node group | skin strength (kN/m, mean by area) | skin (m2) |\n|---|---|---|")
        for g, v, a in sorted(surf_rows, key=lambda r: -r[2]):
            print(f"| {g} | {v:.0f} | {a:.2f} |")
    by = {}
    for g in names:
        by.setdefault(KINDS[kinds[g]][0], []).append(g or "(no group)")
    for k, v in by.items():
        print(f"  {k}: {', '.join(v)}")

main()
