#!/usr/bin/env python3
"""A car's crush structure nose to tail, from a `structure_dump` JSON (analyze.py's input):
what a crash meets at each slice of the car, so cars from different sources (BeamNG
community cars, cars converted from finite-element models, Rubble's generated designs) are
compared on one scale, as tables and as one page of drawings.

    python3 -I engine/tools/beamng-structure-study/crush_profile.py DUMP.json [...] \
        [--json OUT.json] [--html OUT.html]

Every beam is put in a class by its part's name: `structure` (body, frame, subframe),
`closure` (doors, hood, lid, fenders, bumpers, glass), `subframe`, `lump` (engine, transmission,
battery, tank, exhaust, steering), `running` (wheels, hubs, suspension), `interior`
(seats). A lump's own beams hold a rigid block together: they are not a load path, and
their yield forces (hundreds of kN each) hide the body's, so the profile is of structure
and closures, with the lumps drawn and counted apart.

Per car, at STATIONS planes across its length (0 the nose, 1 the tail; JBeam's +Y is
rearward):

- yield force: the sum, over the beams crossing the plane, of beamDeform times |cos| of the
  beam's angle to the car's axis: what the slice carries before it starts to fold. It is an
  upper bound (a lattice buckles before every member yields): compare cars and zones by it,
  do not read it as a crash force.
- by height: the share of that force below 0.45 m (the rails and sills), and above the
  belt (the hood, the roof).
- elastic energy at yield: the sum of deform^2 / (2 k) over the beams between two planes:
  what the slice gives back when the load comes off. At 2 kHz a beam's spring comes from
  its nodes' mass and is tens of times softer than the steel it stands for, so this is
  what makes a 2 kHz car bounce; the remedy is in the yields and the masses, since the
  springs cannot rise.
- mass: node mass in the slice.

The zones (front: nose to 0.25 of the length; cabin: 0.35 to 0.65; rear: 0.80 on) with the
ratios a crumple zone is judged by, the same across the car's width at the cabin (a side
impact) and down through its roof (a rollover), each node's sum of springs over its mass
against the 2 kHz limit, and how the nodes and beams are spread.

Standard library only. Frame: JBeam (+X left, +Y rear, +Z up), SI.
"""
import json
import math
import os
import sys

STATIONS = 20
INF = 1e30
STEP = 1.0 / 2000.0
# the explicit step's limit on a node: sum of its beams' springs over its mass (s^-2);
# engine/docs/generated-vehicles-lessons.md, "the node budget"
NODE_BUDGET = 8.5e6
CLASSES = ("structure", "closure", "subframe", "lump", "running", "interior")
WORDS = {
    "running": ("wheel", "hub", "suspension", "susp", "tire", "tyre", "brake", "axle", "strut", "swaybar", "coilover", "spring", "leaf", "shock", "steeringknuckle", "knuckle"),
    "lump": ("engine", "transmission", "transaxle", "trans_", "oilpan", "battery", "lump", "fueltank", "fuel_tank", "tank", "exhaust", "steering", "differential", "diff_", "driveshaft", "intake", "header", "radiator", "transfer"),
    "interior": ("seat", "dummy", "steer_wheel"),
    "closure": ("door", "hood", "trunk", "tailgate", "fender", "bumper", "glass", "mirror", "skirt", "grille", "lid", "bed", "windshield", "window", "spoiler", "roofrack", "lip", "splitter", "quarter"),
}


def part_class(part):
    p = part.lower()
    # a subframe carries the engine and the suspension and is bolted to the rails: sources
    # put it with the suspension, with the lumps or with the body, so it is its own class
    if "subframe" in p or "crossmember" in p:
        return "subframe"
    for c in ("running", "lump", "interior", "closure"):
        if any(w in p for w in WORDS[c]):
            return c
    return "structure"


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * (len(v) - 1)))] if v else float("nan")


def load(path):
    d = json.load(open(path))
    pos, mass = {}, {}
    for n in d["nodes"]:
        pos[n["id"]] = n["pos"]
        mass[n["id"]] = n.get("mass", 0.0) or 0.0
    beams = []
    for b in d["rows"]["beams"]:
        r = b["row"]
        a, c = r.get("id1"), r.get("id2")
        if a not in pos or c not in pos:
            continue
        ty = str(r.get("beamType", "|NORMAL")).upper()

        def num(k, default):
            v = r.get(k, default)
            return v if isinstance(v, (int, float)) else default

        beams.append(
            {
                "ia": a,
                "ib": c,
                "a": pos[a],
                "b": pos[c],
                "part": b.get("part", ""),
                "cls": part_class(b.get("part", "")),
                "k": num("beamSpring", 0.0),
                "deform": num("beamDeform", INF),
                "strength": num("beamStrength", INF),
                "support": any(w in ty for w in ("SUPPORT", "BOUNDED", "PRESSURED", "HYDRO", "LBEAM")),
            }
        )
    return d.get("label", os.path.basename(path)), pos, mass, beams


def body(b):
    return b["cls"] in ("structure", "closure") and not b["support"]


def cut(beams, axis, at, low=None, high=None):
    """The body beams crossing the plane pos[axis] = at: yield force, its low and high
    shares (by the crossing point's height against `low` and `high`), counts."""
    f = {"structure": 0.0, "closure": 0.0}
    k = lowf = highf = 0.0
    n = rigid = 0
    ratios = []
    for b in beams:
        p, q = b["a"][axis], b["b"][axis]
        if (p - at) * (q - at) >= 0.0 or not body(b):
            continue
        d = [b["b"][i] - b["a"][i] for i in range(3)]
        ln = math.sqrt(sum(x * x for x in d))
        if ln <= 0.0:
            continue
        c = abs(d[axis]) / ln
        n += 1
        k += b["k"] * c * c
        if b["deform"] >= INF:
            rigid += 1
            continue
        y = b["deform"] * c
        f[b["cls"]] += y
        t = (at - p) / (q - p)
        z = b["a"][2] + t * d[2]
        if low is not None and z < low:
            lowf += y
        if high is not None and z > high:
            highf += y
        if b["strength"] < INF and b["deform"] > 0:
            ratios.append(b["strength"] / b["deform"])
    total = f["structure"] + f["closure"]
    return {
        "force": total,
        "structure": f["structure"],
        "closure": f["closure"],
        "low": lowf / total if total else 0.0,
        "high": highf / total if total else 0.0,
        "k": k,
        "beams": n,
        "rigid": rigid,
        "break_ratio": med(ratios) if ratios else float("inf"),
    }


def profile(path):
    label, pos, mass, beams = load(path)
    bod = {i for b in beams if body(b) for i in (b["ia"], b["ib"])}
    ys = sorted(pos[i][1] for i in bod)
    # the body: 1st to 99th percentile of its nodes (a tow hitch or mirror is not length)
    y0, y1 = pct(ys, 0.01), pct(ys, 0.99)
    xs = sorted(pos[i][0] for i in bod)
    zs = sorted(pos[i][2] for i in bod)
    x0, x1, z0, z1 = pct(xs, 0.01), pct(xs, 0.99), pct(zs, 0.01), pct(zs, 0.99)
    length, height = y1 - y0, z1 - z0
    belt = z0 + 0.62 * height
    # the ground: the lowest node of the whole car (a tyre's)
    ground = min(p[2] for p in pos.values())
    st = []
    for i in range(STATIONS):
        s = (i + 0.5) / STATIONS
        row = cut(beams, 1, y0 + s * length, low=ground + 0.45, high=belt)
        lo, hi = y0 + i / STATIONS * length, y0 + (i + 1) / STATIONS * length
        row["s"] = s
        row["mass"] = sum(m for k, m in mass.items() if lo <= pos[k][1] < hi)
        row["elastic_j"] = sum(
            b["deform"] ** 2 / (2.0 * b["k"])
            for b in beams
            # (a beam whose yield is past a tenth of its length is a limit or a tether, not a spring that loads to yield)
            if body(b) and b["deform"] < INF and b["k"] > 0 and b["deform"] / b["k"] < 0.1 * math.dist(b["a"], b["b"]) and lo <= (b["a"][1] + b["b"][1]) / 2 < hi
        )
        st.append(row)

    def zone(a, b, key="force"):
        return med([r[key] for r in st if a <= r["s"] <= b])

    def total(a, b, key):
        return sum(r[key] for r in st if a <= r["s"] <= b)

    front, cabin, rear = zone(0.0, 0.25), zone(0.35, 0.65), zone(0.80, 1.0)
    first = med([r["force"] for r in st if r["s"] <= 0.10])
    wall = med([r["force"] for r in st if 0.20 <= r["s"] <= 0.30])
    cab = [b for b in beams if 0.35 <= ((b["a"][1] + b["b"][1]) / 2 - y0) / length <= 0.65]
    side = med([cut(cab, 0, x0 + t * (x1 - x0))["force"] for t in (0.08, 0.15, 0.25)])
    roof = med([cut(cab, 2, z0 + t * height)["force"] for t in (0.70, 0.80, 0.90)])
    m_all = sum(mass.values())
    fin = [b for b in beams if body(b) and b["deform"] < INF and b["k"] > 0]
    ksum = {i: 0.0 for i in pos}
    deg = {i: 0 for i in pos}
    for b in beams:
        if b["support"]:
            continue
        ksum[b["ia"]] += b["k"]
        ksum[b["ib"]] += b["k"]
        deg[b["ia"]] += 1
        deg[b["ib"]] += 1
    budget = [ksum[i] / mass[i] / NODE_BUDGET for i in bod if mass[i] > 0]
    bm = [mass[i] for i in bod]

    def zstrain(a, b):
        return med([x["deform"] / (x["k"] * max(1e-6, math.dist(x["a"], x["b"]))) for x in fin if a <= ((x["a"][1] + x["b"][1]) / 2 - y0) / length <= b])

    lumps = {}
    for b in beams:
        if b["cls"] == "lump":
            lumps.setdefault(b["part"], set()).update((b["ia"], b["ib"]))
    lump_rows = []
    for part, ids in sorted(lumps.items()):
        m = sum(mass[i] for i in ids)
        if m < 20.0:
            continue
        c = sum(pos[i][1] * mass[i] for i in ids) / m
        lump_rows.append({"part": part, "kg": m, "s": (c - y0) / length, "front_s": (min(pos[i][1] for i in ids) - y0) / length, "rear_s": (max(pos[i][1] for i in ids) - y0) / length})
    return {
        "label": label,
        "nodes": len(pos),
        "body_nodes": len(bod),
        "beams": len(beams),
        "mass": m_all,
        "length": length,
        "box": [x0, x1, y0, y1, z0, z1],
        "stations": st,
        "front": front,
        "cabin": cabin,
        "rear": rear,
        "cabin_over_front": cabin / front if front else float("nan"),
        "first": first,
        "rise": wall / first if first else float("nan"),
        "front_low": zone(0.0, 0.25, "low"),
        "front_high": zone(0.0, 0.25, "high"),
        "front_closure": total(0.0, 0.25, "closure") / max(1.0, total(0.0, 0.25, "force")),
        "cabin_closure": total(0.35, 0.65, "closure") / max(1.0, total(0.35, 0.65, "force")),
        "side": side,
        "roof": roof,
        "roof_over_weight": roof / (m_all * 9.81) if m_all else float("nan"),
        "elastic_front": total(0.0, 0.25, "elastic_j"),
        "elastic_cabin": total(0.25, 0.70, "elastic_j"),
        "elastic_all": sum(r["elastic_j"] for r in st),
        "strain_front": zstrain(0.0, 0.25),
        "strain_cabin": zstrain(0.35, 0.65),
        "mass_front": total(0.0, 0.25, "mass") / m_all if m_all else 0,
        "mass_cabin": total(0.35, 0.65, "mass") / m_all if m_all else 0,
        "budget_med": med(budget),
        "budget_p95": pct(budget, 0.95),
        "node_kg_med": med(bm),
        "node_kg_p95": pct(bm, 0.95),
        "beams_per_node": med([deg[i] for i in bod]),
        "beam_len_med": med([math.dist(b["a"], b["b"]) for b in fin]),
        "rigid_share": sum(1 for b in beams if body(b) and b["deform"] >= INF) / max(1, sum(1 for b in beams if body(b))),
        "support_share": sum(1 for b in beams if b["support"]) / max(1, len(beams)),
        "lumps": lump_rows,
        "_geo": (pos, mass, beams),
    }


def kn(x):
    return "–" if x != x else ("∞" if x >= INF else f"{x / 1e3:.0f}")


def tables(cars):
    print("Body structure and closures only (engine, wheels, suspension and seats left out). Forces in kN.")
    print()
    print("| car | kg | front | cabin | rear | cabin/front | bumper | bumper→firewall | front below 0.45 m | front above belt | front in closures | cabin in closures | side | roof | roof/weight |")
    print("|" + "---|" * 15)
    for c in cars:
        print(
            f"| {c['label']} | {c['mass']:.0f} | {kn(c['front'])} | {kn(c['cabin'])} | {kn(c['rear'])} | {c['cabin_over_front']:.2f} | {kn(c['first'])} | {c['rise']:.2f} | "
            f"{c['front_low']:.0%} | {c['front_high']:.0%} | {c['front_closure']:.0%} | {c['cabin_closure']:.0%} | {kn(c['side'])} | {kn(c['roof'])} | {c['roof_over_weight']:.1f} |"
        )
    print()
    print("What the 2 kHz step leaves: elastic energy the body holds with every beam at yield (kJ), yield strain, the node budget (1.0 is the limit).")
    print()
    print("| car | elastic front | elastic cabin | elastic all | of a 56 km/h crash | yield strain front | cabin | node budget median | p95 | body nodes | kg a node median | p95 | beams a node | beam length m | never yield |")
    print("|" + "---|" * 15)
    for c in cars:
        ke = 0.5 * c["mass"] * (56.0 / 3.6) ** 2
        print(
            f"| {c['label']} | {c['elastic_front'] / 1e3:.1f} | {c['elastic_cabin'] / 1e3:.1f} | {c['elastic_all'] / 1e3:.1f} | {c['elastic_all'] / ke:.0%} | {c['strain_front']:.2%} | {c['strain_cabin']:.2%} | "
            f"{c['budget_med']:.2f} | {c['budget_p95']:.2f} | {c['body_nodes']} | {c['node_kg_med']:.1f} | {c['node_kg_p95']:.1f} | {c['beams_per_node']} | {c['beam_len_med']:.2f} | {c['rigid_share']:.0%} |"
        )
    print()
    print("Yield force nose to tail (kN; | at 25 % and 65 % of the length):")
    for c in cars:
        cells = []
        for r in c["stations"]:
            cells.append(kn(r["force"]))
            if abs(r["s"] - 0.225) < 1e-6 or abs(r["s"] - 0.625) < 1e-6:
                cells.append("|")
        print(f"  {c['label']:<14} " + " ".join(f"{x:>4}" for x in cells))
    print()
    print("Lumps over 20 kg (where along the car, 0 the nose):")
    for c in cars:
        print(f"  {c['label']:<14} " + "; ".join(f"{l['part'].split('_')[-1] if len(l['part']) > 22 else l['part']} {l['kg']:.0f} kg at {l['front_s']:.2f}–{l['rear_s']:.2f}" for l in c["lumps"]))


# ---------------------------------------------------------------- drawings


def colour(deform):
    """Yield force to a colour: 1 kN blue, 10 kN green, 100 kN red (log scale); grey: never."""
    if deform >= INF:
        return "#888"
    t = min(1.0, max(0.0, (math.log10(max(deform, 1.0)) - 3.0) / 2.0))
    stops = [(0.0, (40, 90, 220)), (0.33, (40, 190, 190)), (0.55, (70, 190, 70)), (0.78, (240, 180, 40)), (1.0, (220, 40, 40))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            u = (t - a) / (b - a)
            return "#%02x%02x%02x" % tuple(int(ca[i] + u * (cb[i] - ca[i])) for i in range(3))
    return "#dc2828"


def view(c, ax, ay, w, h, flip_x=False, sel=None, title=""):
    """An SVG of the beams projected on axes (ax, ay); `sel(beam)` picks them."""
    pos, mass, beams = c["_geo"]
    x0, x1, y0, y1, z0, z1 = c["box"]
    lo = [x0, y0, z0]
    hi = [x1, y1, z1]
    pad = 0.12
    sx = (w - 20) / ((hi[ax] - lo[ax]) * (1 + 2 * pad))
    sy = (h - 24) / ((hi[ay] - lo[ay]) * (1 + 2 * pad))
    s = min(sx, sy)

    def px(p):
        u = (p[ax] - lo[ax]) * s + 10 + (hi[ax] - lo[ax]) * pad * s
        if flip_x:
            u = w - u
        return u, h - 6 - ((p[ay] - lo[ay]) * s + (hi[ay] - lo[ay]) * pad * s)

    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><text x="4" y="11" class="t">{title}</text>']
    order = sorted((b for b in beams if (sel is None or sel(b))), key=lambda b: (body(b), b["deform"] if b["deform"] < INF else 0))
    for b in order:
        (ux, uy), (vx, vy) = px(b["a"]), px(b["b"])
        if not body(b):
            out.append(f'<line x1="{ux:.1f}" y1="{uy:.1f}" x2="{vx:.1f}" y2="{vy:.1f}" stroke="#bbb" stroke-width="0.4" opacity="0.5"/>')
            continue
        wd = 0.5 + 0.5 * min(3.0, math.log10(max(b["deform"], 1e3)) - 3.0) if b["deform"] < INF else 0.6
        out.append(f'<line x1="{ux:.1f}" y1="{uy:.1f}" x2="{vx:.1f}" y2="{vy:.1f}" stroke="{colour(b["deform"])}" stroke-width="{wd:.2f}" opacity="0.75"/>')
    out.append("</svg>")
    return "".join(out)


def section(c, s, w, h):
    """The car cut at station s, seen from the front: each crossing body beam a dot where it
    crosses, its area the force it carries along the car, its colour its yield force."""
    pos, mass, beams = c["_geo"]
    x0, x1, y0, y1, z0, z1 = c["box"]
    at = y0 + s * (y1 - y0)
    sc = min((w - 16) / ((x1 - x0) * 1.2), (h - 26) / ((z1 - z0) * 1.2))
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><text x="4" y="11" class="t">{s:.0%}</text>']
    tot = 0.0
    for b in beams:
        p, q = b["a"][1], b["b"][1]
        if (p - at) * (q - at) >= 0.0:
            continue
        d = [b["b"][i] - b["a"][i] for i in range(3)]
        ln = math.sqrt(sum(x * x for x in d))
        t = (at - p) / (q - p)
        x, z = b["a"][0] + t * d[0], b["a"][2] + t * d[2]
        u, v = w / 2 - (x - (x0 + x1) / 2) * sc, h - 8 - (z - z0) * sc - (z1 - z0) * 0.1 * sc
        if not body(b):
            out.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="1.2" fill="#bbb" opacity="0.5"/>')
            continue
        if b["deform"] >= INF:
            out.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="2" fill="none" stroke="#888"/>')
            continue
        f = b["deform"] * abs(d[1]) / ln
        tot += f
        out.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="{0.6 + 0.045 * math.sqrt(f):.1f}" fill="{colour(b["deform"])}" opacity="0.6"/>')
    out.append(f'<text x="{w - 4}" y="11" class="t" text-anchor="end">{tot / 1e3:.0f} kN</text></svg>')
    return "".join(out)


def bars(cars, w, h, key, unit, scale=1e3):
    """Every car's profile on one set of axes (the axis ends at three times the median of
    the cars' own peaks: a car far above it runs off the top, said in its label)."""
    peaks = sorted(max(r[key] for r in c["stations"]) for c in cars)
    top = min(peaks[-1], 3.0 * peaks[len(peaks) // 2]) or 1.0
    pal = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#e377c2", "#7f7f7f", "#bcbd22", "#ff7f0e"]
    out = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}">']
    for g in (0.25, 0.65):
        out.append(f'<line x1="{40 + g * (w - 50):.0f}" y1="8" x2="{40 + g * (w - 50):.0f}" y2="{h - 18}" stroke="#ccc" stroke-dasharray="3 3"/>')
    for t in (0.0, 0.5, 1.0):
        out.append(f'<text x="36" y="{h - 18 - t * (h - 30) + 3:.0f}" class="t" text-anchor="end">{top * t / scale:.0f}</text>')
    for i, c in enumerate(cars):
        pts = " ".join(f"{40 + r['s'] * (w - 50):.1f},{h - 18 - min(1.04, r[key] / top) * (h - 30):.1f}" for r in c["stations"])
        over = " (off the top)" if max(r[key] for r in c["stations"]) > top * 1.04 else ""
        dash = "" if i < 10 else ' stroke-dasharray="4 2"'
        out.append(f'<polyline points="{pts}" fill="none" stroke="{pal[i % 10]}" stroke-width="{2.4 if i == 0 else 1.4}"{dash}/>')
        out.append(f'<text x="{w - 6}" y="{14 + 12 * i}" class="t" text-anchor="end" style="fill:{pal[i % 10]};font-weight:600">{c["label"]}{over}</text>')
    out.append(f'<text x="40" y="{h - 4}" class="t">nose</text><text x="{w - 10}" y="{h - 4}" class="t" text-anchor="end">tail · {unit}</text></svg>')
    return "".join(out)


def html(cars, path):
    cuts = (0.075, 0.175, 0.275, 0.375, 0.5, 0.625, 0.8)
    rows = []
    for c in cars:
        side = view(c, 1, 2, 520, 190, title="side (nose left)")
        topv = view(c, 1, 0, 520, 200, title="top")
        low = view(c, 1, 0, 520, 200, sel=lambda b, z=c["box"][4] + 0.35 * (c["box"][5] - c["box"][4]): max(b["a"][2], b["b"][2]) < z, title="floor level only (rails, sills, subframe)")
        secs = "".join(section(c, s, 150, 130) for s in cuts)
        rows.append(
            f'<h2>{c["label"]} <small>{c["mass"]:.0f} kg · {c["body_nodes"]} body nodes · cabin/front {c["cabin_over_front"]:.2f} · front {kn(c["front"])} kN · cabin {kn(c["cabin"])} kN · '
            f'elastic at yield {c["elastic_all"] / 1e3:.0f} kJ</small></h2><div class="r">{side}{topv}{low}</div><div class="r">{secs}</div>'
        )
    legend = "".join(f'<span style="background:{colour(v)}">{t}</span>' for v, t in ((1e3, "1 kN"), (3e3, "3"), (1e4, "10"), (3e4, "30"), (1e5, "100 kN")))
    page = f"""<!doctype html><meta charset="utf-8"><title>Crush structure, car by car</title>
<style>body{{font:13px system-ui;margin:16px;background:#fff;color:#111}}h2{{font-size:15px;margin:18px 0 4px}}small{{font-weight:400;color:#555}}
.r{{display:flex;flex-wrap:wrap;gap:6px}}svg{{border:1px solid #e3e3e3;background:#fcfcfc}}.t{{font:10px system-ui;fill:#444}}
.l span{{display:inline-block;padding:2px 8px;color:#fff;font-size:11px}}p{{max-width:980px}}</style>
<h1 style="font-size:18px">Crush structure, car by car</h1>
<p>Each line is a beam, coloured by the force it takes before it bends for good (its yield force): <span class="l">{legend}</span>
grey: engine, wheels, suspension and seats (rigid lumps, not load paths). The cross-sections look from the nose toward the tail
at that share of the car's length: each dot is a beam crossing the cut, its area the force it carries along the car.</p>
<h2>Yield force of the body, nose to tail (kN) <small>dashed lines: 25 % and 65 % of the length</small></h2>{bars(cars, 1000, 260, "force", "kN")}
<h2>Elastic energy the body holds at yield, by slice (kJ) <small>what springs back</small></h2>{bars(cars, 1000, 200, "elastic_j", "kJ")}
<h2>Mass by slice (kg)</h2>{bars(cars, 1000, 200, "mass", "kg", scale=1.0)}
{"".join(rows)}"""
    open(path, "w").write(page)


def main():
    argv = sys.argv[1:]
    outs = {}
    for flag in ("--json", "--html"):
        if flag in argv:
            i = argv.index(flag)
            outs[flag] = argv[i + 1]
            del argv[i : i + 2]
    cars = [profile(p) for p in argv]
    tables(cars)
    if "--html" in outs:
        html(cars, outs["--html"])
    if "--json" in outs:
        json.dump([{k: v for k, v in c.items() if k != "_geo"} for c in cars], open(outs["--json"], "w"), indent=1)


if __name__ == "__main__":
    main()
