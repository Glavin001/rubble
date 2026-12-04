#!/usr/bin/env python3
"""The members, lumps and riding mass of a car built as a node-beam frame (a JBeam car), for the
kit's `kit_fit` assembly beside its outer panels (`drawn_summary.py` + `fit.py`).

    python3 -I tools/vehicle-kit/frame_fit.py DUMP.json MAP.json SKIN_FIT.json OUT_FIT.json OUT_LUMPS.json

DUMP.json: `jbeam_dump`. SKIN_FIT.json: `fit.py` on the drawn summary (its panels and layout are
copied into OUT_FIT). MAP.json (local: it names the car's own nodes and parts):

    {"members": {"front_rail": [["n1", "n2"], ["n3"], ...], ...},   right side, front to back;
     "across":  {"bumper_beam_front": [[...], ...], ...},           whole members across the car
                                                                     ("name#2": a second of one part);
     "blocks":  {"powertrain": ["part", ...], ...},                  rigid lumps by the car's parts;
     "suspension": ["part", ...],                                    running gear (hubs by wheel);
     "panels":  {"firewall_c": [[[n], [n, m], ...], ...], ...},     a panel through rows of rungs
                                                                     (a key without _c: right side, mirrored);
     "closures": {"door_front_outer_l": ["part", ...], ...}}         each fitted closure's parts.

A member runs through its rungs: each rung is one or more of the car's nodes and the member's
centre line passes through each rung's centre (where the car carries that load path). A side
member's left twin takes the mirrored names (trailing r -> l). Its section is the part table's
for that member (`docs/vehicle-part-table.md`, "Sections of the long members": the middle of the
references' outer size), a closed box of 16 points, at the middle of the references' gauge and
yield: a node-beam car's beam strengths are not steel (its cabin's beams sum to three to four
times the references' yield across a plane), so the steel is the references' and the place is
the car's. A rung's spread wider than the part table's largest section is reported.

Lumps: a block is its parts' node mass, extent and second moments; its mounts are the far ends
of the beams from its nodes to body nodes (clustered to eight), each joined at the kit body's
nearest point (`snap`: the frame's nodes stand for steel whose brackets the kit does not build). Running gear: a suspension
node within `HUB_R` of a wheel centre is that wheel's hub, the rest a subframe block per axle.
Closures: a fitted closure's measured part mass beyond its fitted sheet rides on it
(`added_kg`); with `FRAME_POINTS=1` (off by default) its nodes are declared as the part's hard
points (`kit::stations::declared`: those within 5 cm of its sheet keep a node). The rest of the frame's node mass (body, trim, seats, exhaust, glass) less the
fitted body steel and skin rides on the body per 0.5 m cell. Standard library only.
"""
import json
import math
import os
import re
import sys

HUB_R, CELL = 0.35, 0.5
# FRAME_GAUGE_AT=q (unset by default: the middle of the references' gauge by area): each part's
# gauge at q of the way from the references' least to their most, for measuring what the gauge
# does (a bound, not a fit)
GAUGE_AT = float(os.environ["FRAME_GAUGE_AT"]) if os.environ.get("FRAME_GAUGE_AT") else None
# FRAME_GAUGE_Q=FILE (unset by default): {"part": q, ...}, a part's own place in that range (a fit's
# result, e.g. the cabin's parts where its strength across the planes meets the references')
GAUGE_Q = json.load(open(os.environ["FRAME_GAUGE_Q"])) if os.environ.get("FRAME_GAUGE_Q") else {}
# FRAME_GAUGE_AREA=1 (off by default): a drawn panel under FRAME_GAUGE_Q takes its gauge at q of
# the references' area-weighted gauge range, not of their thinnest to thickest sheet. One panel
# stands for a part's many sheets; the thickest (a 5.5 mm hinge plate in a door inner) is local,
# and spread over the whole panel it made a door 2-4 times stronger along the car than the
# references' and pulled the pillars together in the pole. The mass stays what the sheet range
# gives (the references' part mass); what the thinner panel does not carry rides on it.
GAUGE_AREA = os.environ.get("FRAME_GAUGE_AREA") == "1"
AREA_RANGE = {}  # part -> (least, most) mm of the references' area-weighted gauge
RANGE = {}  # part -> ((mass least, most) kg a car, (gauge least, most) mm), from the part table
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "vehicle-part-table.md")


def mid(s):
    a, b = (float(x) for x in s.split(" to "))
    return 0.5 * (a + b), b


def table():
    """member -> (w, h, w_max, h_max) from the sections table; part -> (gauge mm, yield MPa) from the first"""
    sec, gy, in_sec = {}, {}, False
    for line in open(TABLE):
        if line.startswith("## Sections of the long members"):
            in_sec = True
        elif line.startswith("## "):
            in_sec = False
        c = [x.strip() for x in line.split("|")]
        if len(c) < 9 or not re.match(r"^[a-z_]+( \(across [xyz]\))?$", c[1]) or " to " not in c[2] + c[3]:
            continue
        try:
            if in_sec:
                (w, wm), (h, hm) = mid(c[2]), mid(c[4])
                ax = re.findall(r"across ([xyz])", c[1])
                sec.setdefault((c[1].split(" ")[0], ax[0] if ax else None), (w, h, wm, hm))
            elif " of " in c[2] and c[1] not in gy:
                lo, hi = (float(x) for x in c[9].split(" to ")) if " to " in c[9] else (0.0, 0.0)
                q = GAUGE_Q.get(c[1], GAUGE_AT)
                g = mid(c[7])[0] if q is None else lo + q * (hi - lo)
                gy[c[1]] = (g, mid(c[10])[0])
                RANGE[c[1]] = (tuple(float(x) for x in c[3].split(" to ")), (lo, hi))
                AREA_RANGE[c[1]] = tuple(float(x) for x in c[7].split(" to "))
        except ValueError:
            pass
    return sec, gy


def sub(a, b): return [a[i] - b[i] for i in range(3)]
sub_ = sub
def add(a, b, s=1.0): return [a[i] + s * b[i] for i in range(3)]
def dot(a, b): return sum(a[i] * b[i] for i in range(3))
def cross(a, b): return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
def unit(a):
    l = math.sqrt(dot(a, a)) or 1.0
    return [x / l for x in a]


def box16(w, h):
    """16 points round a w x h box (u across, v up), counter-clockwise from +u"""
    out = []
    for k in range(16):
        t = 2 * math.pi * k / 16
        c, s = math.cos(t), math.sin(t)
        f = 1.0 / max(abs(c) / (0.5 * w), abs(s) / (0.5 * h))
        out.append([round(c * f, 5), round(s * f, 5)])
    return out


# FRAME_SECTION_TRUE=1 (off by default): a member's box is a rectangle (its four corners and three
# points along each side; `box16` samples it at 16 equal angles, which draws a tall thin box as a
# diamond with spikes), and a pillar's size along the car, read from a level cut (the sections
# table: "a leaning pillar reads larger than its true section"), is its true section's: times the
# share of the pillar's axis that is vertical. A C-pillar's 0.49 m level cut stood up out of the
# roof as a slab, half of it above the roof rail its rungs follow.
SECTION_TRUE = os.environ.get("FRAME_SECTION_TRUE") == "1"
PIN_MEMBER_FIRST = os.environ.get("FRAME_PIN_MEMBER_FIRST") == "1"
RING = {"sill", "hinge_pillar", "a_pillar", "b_pillar", "c_pillar", "roof_rail"}


def rect16(w, h):
    """16 points round a w x h rectangle (u across, v up), counter-clockwise from +u: the corners and
    three points along each side"""
    a, b = 0.5 * w, 0.5 * h
    side = [(a, 0.0), (a, b / 2), (a, b), (a / 2, b), (0.0, b), (-a / 2, b), (-a, b), (-a, b / 2),
            (-a, 0.0), (-a, -b / 2), (-a, -b), (-a / 2, -b), (0.0, -b), (a / 2, -b), (a, -b), (a, -b / 2)]
    return [[round(x, 5), round(y, 5)] for x, y in side]


def uv(sec, cat, path):
    """the sections table's (w, h, w most, h most) for a member along `path`, as the size along the
    box's u and v (`member`'s frame). The table cuts a member across the axis it runs along; a cut
    across x reads w up and h along the car, while a member across the car has u along the car and
    v up, so its w and h swap (they had not: every member across the car stood turned a quarter)."""
    span = [abs(path[-1][i] - path[0][i]) for i in range(3)]
    ax = "xyz"[span.index(max(span))]
    row = sec.get((cat, ax)) or sec.get((cat, None)) or next((v for k, v in sec.items() if k[0] == cat), None)
    if row is None:
        return None
    w, h, wm, hm = row
    # FRAME_UV_OLD (a measurement, off): the listed catalog parts ("all": every one) keep the
    # quarter-turned cut the fit used before
    old = os.environ.get("FRAME_UV_OLD", "").split(",")
    return (h, w, hm, wm) if ax == "x" and cat not in old and "all" not in old else row


def member(cat, rungs, P, sec, gy, warn):
    cs = [[sum(P[n][i] for n in r) / len(r) for i in range(3)] for r in rungs]
    w, h, wm, hm = uv(sec, cat, cs) or (0.08, 0.12, 0.12, 0.18)
    g, y = gy.get(cat, (1.4, 340))
    path, us, vs = [], [], []
    for i, c in enumerate(cs):
        t = unit(sub(cs[min(i + 1, len(cs) - 1)], cs[max(i - 1, 0)]))
        up = [0, 1, 0] if abs(t[1]) < 0.8 else [0, 0, 1]
        u = unit(cross(up, t))
        v = cross(t, u)
        path.append([round(x, 5) for x in c]), us.append([round(x, 5) for x in u]), vs.append([round(x, 5) for x in v])
        spread = max((abs(dot(sub(P[n], c), d)) * 2 for n in rungs[i] for d in (u, v)), default=0)
        if spread > max(wm, hm) + 0.02:
            warn.append(f"{cat}: rung {i} spreads {spread:.2f} m, past the references' largest section {max(wm, hm):.2f}")
    L = sum(math.dist(cs[i], cs[i + 1]) for i in range(len(cs) - 1))
    sections = [box16(w, h)] * len(cs)
    if SECTION_TRUE:
        span = [abs(cs[-1][i] - cs[0][i]) for i in range(3)]
        lean = 1.0
        if span.index(max(span)) != 0 and cat.endswith("_pillar"):
            # a pillar (cut level): its true depth along the car is the level cut's times the
            # vertical share of its axis
            lean = max(0.2, abs(cs[-1][1] - cs[0][1]) / max(math.dist(cs[0], cs[-1]), 1e-9))
        h = h * lean
        sections = [rect16(w, h)] * len(cs)
        if cat in RING:
            # the body side's ring (sill, pillars, roof rail): a node-beam car's nodes there are on
            # its outer surface, so the box hangs inboard of them (the rung line its outer corner,
            # toward the cabin's middle) instead of half outside the paint
            mid = [0.0, 0.6, 0.5 * (cs[0][2] + cs[-1][2])]
            sections = []
            for c, u, v in zip(cs, us, vs):
                d = sub(mid, c)
                # (only across the car and up or down: along the car the rung line is not an edge)
                du = 0.5 * w * (1 if dot(u, d) > 0 else -1) * (abs(u[0]) > 0.5 or abs(u[1]) > 0.5)
                dv = 0.5 * h * (1 if dot(v, d) > 0 else -1) * (abs(v[0]) > 0.5 or abs(v[1]) > 0.5)
                sections.append([[round(x + du, 5), round(y + dv, 5)] for x, y in rect16(w, h)])
    perim = 2 * (w + h)
    mass = L * perim * g * 1e-3 * 7850
    lo = [min(c[i] for c in cs) for i in range(3)]
    hi = [max(c[i] for c in cs) for i in range(3)]
    n = len(cs)
    return dict(catalog=cat, form="member", gauge_m=g * 1e-3, yield_pa=y * 1e6, density_kg_m3=7850.0, e_pa=2.1e11,
                mass_kg=round(mass, 3), added_kg=0.0, sheets=1, dropped_sheets=0, dropped_kg=0, bbox=[lo, hi],
                residual_mm=[0, 0], member=dict(path=path, u=us, v=vs, sections=sections, closed=True,
                                                wall_m=[g * 1e-3] * n, layers_m=[[g * 1e-3, 0.0, 0.0]] * n))


def panel(cat, rows, P, gy, sub=4):
    """a panel through a grid of rungs (rows of equal length), each cell cut sub x sub"""
    G = [[[sum(P[n][k] for n in r) / len(r) for k in range(3)] for r in row] for row in rows]
    g, y = gy.get(cat, (1.0, 250))
    grid = []
    for i in range(len(G) - 1):
        for a in range(sub + (i == len(G) - 2)):
            s_ = a / sub
            row = []
            for j in range(len(G[0]) - 1):
                for b in range(sub + (j == len(G[0]) - 2)):
                    t = b / sub
                    q = [(1 - s_) * ((1 - t) * G[i][j][k] + t * G[i][j + 1][k]) + s_ * ((1 - t) * G[i + 1][j][k] + t * G[i + 1][j + 1][k]) for k in range(3)]
                    row.append([round(x, 5) for x in q])
            grid.append(row)
    area = 0.0
    for i in range(len(G) - 1):
        for j in range(len(G[0]) - 1):
            a, b, c, d = G[i][j], G[i][j + 1], G[i + 1][j + 1], G[i + 1][j]
            area += 0.5 * math.sqrt(dot(cross(sub_(b, a), sub_(c, a)), cross(sub_(b, a), sub_(c, a)))) + 0.5 * math.sqrt(dot(cross(sub_(c, a), sub_(d, a)), cross(sub_(c, a), sub_(d, a))))
    flat = [q for r in grid for q in r]
    lo = [min(q[k] for q in flat) for k in range(3)]
    hi = [max(q[k] for q in flat) for k in range(3)]
    return dict(catalog=cat, form="panel", gauge_m=g * 1e-3, yield_pa=y * 1e6, density_kg_m3=7850.0, e_pa=2.1e11,
                mass_kg=round(area * g * 1e-3 * 7850, 3), added_kg=0.0, sheets=1, dropped_sheets=0, dropped_kg=0,
                bbox=[lo, hi], residual_mm=[0, 0], panel=dict(grid=grid, surface="mid"))


def mass_cap(parts, warn):
    """FRAME_MASS_CAP=1 (off by default): no catalog part weighs more than the references' most a
    car. A part over it (its sides together) takes a thinner gauge, down to the references'
    thinnest by area, then a member's rings shrink about its path (a box's mass goes with its
    perimeter; at most to half); a part at or under the most is unchanged. A part fitted at the
    references' thickest sheet over all its area (or drawn larger than theirs) carries steel
    they do not have, which is strength in the crash the references do not have."""
    by = {}
    for k, q in parts.items():
        if q.get("catalog") in RANGE and q.get("gauge_m"):
            by.setdefault(q["catalog"], []).append(k)
    only = [c for c in os.environ.get("FRAME_MASS_CAP_ONLY", "").split(",") if c]  # (a list: only these)
    for cat, keys in sorted(by.items()):
        if only and cat not in only:
            continue
        (mlo, mhi), _ = RANGE[cat]
        alo = AREA_RANGE.get(cat, (0.0, 0.0))[0]
        m = sum(parts[k]["mass_kg"] for k in keys)
        if m <= mhi or m <= 0:
            continue
        f = mhi / m
        for k in keys:
            q = parts[k]
            g0 = q["gauge_m"] * 1e3
            g = max(g0 * f, min(alo, g0))
            rest = f * g0 / g
            q["gauge_m"] = g * 1e-3
            q["mass_kg"] = round(q["mass_kg"] * g / g0, 3)
            if q.get("form") == "member":
                n = len(q["member"]["path"])
                q["member"]["wall_m"] = [g * 1e-3] * n
                q["member"]["layers_m"] = [[g * 1e-3, 0.0, 0.0]] * n
                if rest < 0.98:  # its own rings, scaled about the path (at most to half their size)
                    s = max(rest, 0.5)
                    q["member"]["sections"] = [[[round(x * s, 5), round(y * s, 5)] for x, y in r] for r in q["member"]["sections"]]
                    q["mass_kg"] = round(q["mass_kg"] * s, 3)
        m2 = sum(parts[k]["mass_kg"] for k in keys)
        warn.append(f"{cat}: {m:.1f} -> {m2:.1f} kg (the references' most {mhi} kg)")


def mass_fit(parts, made, sec, warn):
    """FRAME_MASS_FIT=1 (off by default): each catalog part this tool made weighs the middle of the
    references' mass range a car: its gauge scaled toward it inside their least-to-most gauge, and
    a member still short (or over) at that bound has its box's size scaled inside the sections
    table's range (a box's mass goes with its perimeter). A part outside after both is reported."""
    by = {}
    for k in made:
        by.setdefault(parts[k]["catalog"], []).append(k)
    for cat, keys in sorted(by.items()):
        if cat not in RANGE:
            continue
        (mlo, mhi), (glo, ghi) = RANGE[cat]
        m = sum(parts[k]["mass_kg"] for k in keys)
        if m <= 0 or glo <= 0:
            continue
        f = 0.5 * (mlo + mhi) / m
        for k in keys:
            q = parts[k]
            g0 = q["gauge_m"] * 1e3
            g = min(max(g0 * f, glo), ghi)
            rest = f * g0 / g
            q["gauge_m"] = g * 1e-3
            q["mass_kg"] = round(q["mass_kg"] * g / g0, 3)
            if q["form"] == "member":
                n = len(q["member"]["path"])
                q["member"]["wall_m"] = [g * 1e-3] * n
                q["member"]["layers_m"] = [[g * 1e-3, 0.0, 0.0]] * n
                if abs(rest - 1) > 0.02 and uv(sec, cat, q["member"]["path"]):
                    w, h, wm, hm = uv(sec, cat, q["member"]["path"])
                    # the box's size inside the table's range: from half the middle to its most
                    s = min(max(rest, 0.5), min(wm / w, hm / h))
                    q["member"]["sections"] = [box16(w * s, h * s)] * n
                    q["mass_kg"] = round(q["mass_kg"] * s, 3)
        m2 = sum(parts[k]["mass_kg"] for k in keys)
        if not mlo <= m2 <= mhi:
            warn.append(f"{cat}: {m2:.1f} kg after the mass fit, outside the references' {mlo}-{mhi} kg")


def mirror(name):
    return re.sub(r"r+$", lambda m: "l" * len(m.group(0)), name)


def stats(ids, P, M):
    m = sum(M[i] for i in ids)
    cg = [sum(M[i] * P[i][k] for i in ids) / m for k in range(3)]
    var = [sum(M[i] * (P[i][k] - cg[k]) ** 2 for i in ids) / m for k in range(3)]
    lo = [min(P[i][k] for i in ids) for k in range(3)]
    hi = [max(P[i][k] for i in ids) for k in range(3)]
    return m, cg, [max(0.05, math.sqrt(3 * v)) for v in var], lo, hi


def mounts(ids, body, B, P):
    """the body ends of the beams from the block's nodes, clustered to at most eight"""
    s = set(ids)
    pts = [P[b] for a, b in B if a in s and b in body] + [P[a] for a, b in B if b in s and a in body]
    while len(pts) > 8:
        i, j = min(((i, j) for i in range(len(pts)) for j in range(i + 1, len(pts))), key=lambda ij: math.dist(pts[ij[0]], pts[ij[1]]))
        pts[i] = [(pts[i][k] + pts[j][k]) / 2 for k in range(3)]
        del pts[j]
    return [[round(x, 4) for x in p] for p in pts]


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    dump, cmap, skin = (json.load(open(p)) for p in sys.argv[1:4])
    N = dump["nodes"]
    # the front axle at z = 0, as `drawn_summary.py` puts it
    z0 = max(0.5 * (N[w["node1"]]["position"][2] + N[w["node2"]]["position"][2]) for w in dump["wheels"])
    P = [[n["position"][0], n["position"][1], n["position"][2] - z0] for n in N]
    M = [n["mass"] for n in N]
    ix = {n["name"]: i for i, n in enumerate(N)}
    part_of = {}
    for p in dump["parts"]:
        for i in p["nodes"]:
            part_of.setdefault(i, p["name"])
    B = [(b["a"], b["b"]) for b in dump["beams"]]
    sec, gy = table()
    warn, parts = [], dict(skin["parts"])
    frame_made = set()
    # (FRAME_GAUGE_Q reaches the drawn skin's parts too: their gauge at q of the references' range)
    for k, q in parts.items():
        if q.get("catalog") in GAUGE_Q and q.get("gauge_m") and q["catalog"] in RANGE:
            lo, hi = RANGE[q["catalog"]][1]
            g = (lo + GAUGE_Q[q["catalog"]] * (hi - lo)) * 1e-3
            m = q["mass_kg"] * g / q["gauge_m"]
            if GAUGE_AREA and q["catalog"] in AREA_RANGE:
                alo, ahi = AREA_RANGE[q["catalog"]]
                ga = (alo + GAUGE_Q[q["catalog"]] * (ahi - alo)) * 1e-3
                if ga < g:
                    ma = q["mass_kg"] * ga / q["gauge_m"]
                    parts[k] = dict(q, gauge_m=ga, mass_kg=round(ma, 3), added_kg=round((q.get("added_kg") or 0.0) + m - ma, 3))
                    continue
            parts[k] = dict(q, gauge_m=g, mass_kg=round(m, 3))
    for cat, rungs in cmap["members"].items():
        # (a second member of one catalog part, as across: "floor_cross_member#long", the parts
        # floor_cross_member_long_l and _r: a floor member running along the car)
        base, _, k = cat.partition("#")
        for side, f in (("r", lambda x: x), ("l", mirror)):
            r = [[ix[f(n)] for n in rung] for rung in rungs]
            parts[f"{base}_{k}_{side}" if k else f"{cat}_{side}"] = dict(member(base, r, P, sec, gy, warn), side=side)
    for cat, rungs in cmap["across"].items():
        # (a second member of one catalog part: "floor_cross_member#2", the part floor_cross_member_2_c)
        base, _, k = cat.partition("#")
        parts[f"{base}_{k}_c" if k else f"{cat}_c"] = dict(member(base, [[ix[n] for n in rung] for rung in rungs], P, sec, gy, warn), side="c")
    if os.environ.get("FRAME_DOOR_UPPER") == "1":  # (off by default) door_upper.py
        import importlib.util
        spec = importlib.util.spec_from_file_location("door_upper", os.path.join(os.path.dirname(os.path.abspath(__file__)), "door_upper.py"))
        du = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(du)
        du.add(parts, rect16, warn)
    # FRAME_TUNNEL_OPEN=1 (off by default): the tunnel as it is built, an inverted U welded to the
    # floor along its flanges and open below (the driveshaft's and exhaust's way), not a closed box:
    # the box carried the floor's centre in bending and crush as a tube of its full outline.
    if os.environ.get("FRAME_TUNNEL_OPEN") == "1":
        for p in parts.values():
            if p.get("catalog") != "tunnel" or p.get("form") != "member":
                continue
            m = p["member"]
            xs = [q[0] for q in m["sections"][0]]
            ys = [q[1] for q in m["sections"][0]]
            a, b, y0 = 0.5 * (max(xs) - min(xs)), max(ys), min(ys)
            u = [(a, y0), (a, 0.5 * (y0 + b)), (a, b), (a / 2, b), (0.0, b), (-a / 2, b), (-a, b), (-a, 0.5 * (y0 + b)), (-a, y0)]
            m["sections"] = [[[round(x, 5), round(y, 5)] for x, y in u]] * len(m["path"])
            m["closed"] = False
            L = sum(math.dist(m["path"][i], m["path"][i + 1]) for i in range(len(m["path"]) - 1))
            p["mass_kg"] = round(L * (2 * a + 2 * (b - y0)) * p["gauge_m"] * 7850.0, 3)
    for key, rows in cmap.get("panels", {}).items():
        if key.endswith("_c"):
            parts[key] = dict(panel(key[:-2], [[[ix[n] for n in r] for r in row] for row in rows], P, gy), side="c")
            continue
        for side, f in (("r", lambda x: x), ("l", mirror)):
            parts[f"{key}_{side}"] = dict(panel(key, [[[ix[f(n)] for n in r] for r in row] for row in rows], P, gy), side=side)
    frame_made |= set(parts) - set(skin["parts"])
    # lumps
    lumped = {p for ps in cmap["blocks"].values() for p in ps} | set(cmap["suspension"])
    body = {i for i in range(len(N)) if part_of.get(i) not in lumped}
    blocks = []
    for name, ps in cmap["blocks"].items():
        ids = [i for i in range(len(N)) if part_of.get(i) in ps]
        m, cg, half, lo, hi = stats(ids, P, M)
        mt = mounts(ids, body, B, P)
        blocks.append(dict(name=name, group="other_" + name, mounts=mt, snap=list(range(len(mt))), mass_kg=round(m, 3), lo=lo, hi=hi, cg=cg, half=half))
    wheels = [(0.5 * (P[w["node1"]][2] + P[w["node2"]][2]), [0.5 * (P[w["node1"]][k] + P[w["node2"]][k]) for k in range(3)], w["mass"]) for w in dump["wheels"]]
    axz = sorted({round(z, 2) for z, _, _ in wheels}, reverse=True)
    axles = []
    for z in axz:
        ws = [c for zz, c, _ in wheels if abs(zz - z) < 0.05]
        sus = [i for i in range(len(N)) if part_of.get(i) in cmap["suspension"] and abs(P[i][2] - z) < 0.8]
        hub = [i for i in sus if min(math.dist(P[i], c) for c in ws) < HUB_R]
        rest = [i for i in sus if i not in hub]
        axles.append(dict(z=z, wheel_kg=max(m for zz, _, m in wheels if abs(zz - z) < 0.05), hub_kg=round(sum(M[i] for i in hub) / len(ws), 3)))
        if rest:
            m, cg, half, lo, hi = stats(rest, P, M)
            nm = "subframe_front" if z == axz[0] else "subframe_rear"
            mt = mounts(rest, body, B, P)
            blocks.append(dict(name=nm, group="other_" + nm, mounts=mt, snap=list(range(len(mt))), mass_kg=round(m, 3), lo=lo, hi=hi, cg=cg, half=half))
    # closures: what their parts weigh beyond the fitted sheet rides on them
    if os.environ.get("FRAME_MASS_FIT") == "1":
        mass_fit(parts, frame_made, sec, warn)
    if os.environ.get("FRAME_MASS_CAP") == "1":
        mass_cap(parts, warn)
    if os.environ.get("FRAME_SKIN_MASS_FIT") == "1":  # (off by default) the drawn skin's parts, as mass_fit
        mass_fit(parts, {k for k in parts if k not in frame_made and parts[k].get("gauge_m") and parts[k].get("catalog")}, sec, warn)
    closure_nodes = set()
    for key, ps in cmap["closures"].items():
        ids = [i for i in range(len(N)) if part_of.get(i) in ps]
        closure_nodes |= set(ids)
        if key in parts:
            if ids:  # (a part listed with no nodes of the car's keeps its own riding mass)
                parts[key]["added_kg"] = round(max(0.0, sum(M[i] for i in ids) - parts[key]["mass_kg"]), 3)
            if os.environ.get("FRAME_POINTS") == "1":  # (off by default) where the car keeps its closures' nodes
                parts[key]["points"] = [[round(v, 4) for v in P[i]] for i in ids]
    # the rest rides on the body, less the fitted body steel and skin
    rest_ids = [i for i in body if i not in closure_nodes]
    # FRAME_BODY_POINTS=part,part (unset by default): those skin parts keep a node where the car
    # keeps a body node on them (its side's nodes; the kit places those within 5 cm of the sheet)
    for cat in filter(None, os.environ.get("FRAME_BODY_POINTS", "").split(",")):
        for key, q in parts.items():
            if q.get("catalog") == cat:
                sd = q.get("side") or key.rsplit("_", 1)[-1]
                ids = [i for i in rest_ids if sd == "c" or (P[i][0] > 0.05 if sd == "l" else P[i][0] < -0.05)]
                q["points"] = [[round(v, 4) for v in P[i]] for i in ids]
    # FRAME_GAUGE_POINTS=CRASH_JSON (unset by default): one hard point at each gauge end, on the
    # first part whose rungs hold that node (a member before a panel), so the gauge has a node there
    if os.environ.get("FRAME_GAUGE_POINTS"):
        own = [(f"{c.replace('#', '_')}_{s}", n) for sec in ("members", "panels") for c, v in cmap.get(sec, {}).items() for s, f in (("r", lambda x: x), ("l", mirror)) for n in [f(x) for x in json.dumps(v).split('"')]]
        own += [(f"{c.partition('#')[0]}_{c.partition('#')[2]}_c" if "#" in c else f"{c}_c", n) for c, v in cmap["across"].items() for n in json.dumps(v).split('"')]
        for g in json.load(open(os.environ["FRAME_GAUGE_POINTS"]))["gauges"]:
            for e in (g["a"], g["b"]):
                key = next((k for k, n in own if n == e and k in parts), None) or next((k for k, q in parts.items() if part_of.get(ix[e], "").endswith("hardtop") and q.get("catalog") == "roof_panel"), None)
                if key:
                    parts[key].setdefault("points", []).append([round(v, 4) for v in P[ix[e]]])
                    parts[key]["points_reach"] = 0.2
                    warn.append(f"gauge end {e} -> {key}")
    # FRAME_SECTION_POINTS=catalog,... (unset by default): those members keep nodes on their
    # section's outline at stations at most 0.5 m apart (rulebook N9's bay). A node-beam member
    # bends in a plane only through two node lines apart in that plane; reduced to one line, a
    # 95 mm closed sill carries no bending across the car and folds into a V at a pole between
    # its pillars. FRAME_SECTION_CORNERS=1 keeps all four corners (bending both ways), else the
    # two walls across the car (u's extremes at mid-height).
    for cat in filter(None, os.environ.get("FRAME_SECTION_POINTS", "").split(",")):
        for key, q in parts.items():
            mb = q.get("member")
            if q.get("catalog") != cat or not mb or len(mb.get("path", [])) < 2:
                continue
            path, us, vs, secs = mb["path"], mb["u"], mb["v"], mb["sections"]
            cum = [0.0]
            for a, b in zip(path, path[1:]):
                cum.append(cum[-1] + math.dist(a, b))
            n = max(1, math.ceil(cum[-1] / 0.5))
            pts = []
            for k in range(n + 1):
                s = cum[-1] * k / n
                i = min(max(1, next((j for j, c in enumerate(cum) if c >= s), len(cum) - 1)), len(path) - 1)
                f = (s - cum[i - 1]) / max(cum[i] - cum[i - 1], 1e-12)
                lerp = lambda A: [A[i - 1][d] + f * (A[i][d] - A[i - 1][d]) for d in range(3)]
                c, u, v = lerp(path), lerp(us), lerp(vs)
                sec = secs[min(i, len(secs) - 1)]
                hu, hv = max(abs(p[0]) for p in sec), max(abs(p[1]) for p in sec)
                offs = [(a * hu, b * hv) for a in (-1, 1) for b in (-1, 1)] if os.environ.get("FRAME_SECTION_CORNERS") == "1" else [(-hu, 0.0), (hu, 0.0)]
                for a, b in offs:
                    pts.append([round(c[d] + a * u[d] + b * v[d], 4) for d in range(3)])
            # FRAME_SECTION_LOCAL=1 (off by default): as the part's `local_points`, which the reduction
            # adds without moving the car's other nodes (fe_import::local_points)
            q.setdefault("local_points" if os.environ.get("FRAME_SECTION_LOCAL") == "1" else "points", []).extend(pts)
            q["points_reach"] = max(q.get("points_reach", 0.05), 0.05)
            warn.append(f"section points {key}: {len(pts)}")
    # FRAME_PIN_NODES=COARSE_JSON (unset by default, a measurement): every body node of an earlier
    # build is declared on the fitted part nearest it (by box), so the reduction places the same
    # nodes and a change at one place is judged without the rest of the car's nodes moving
    if os.environ.get("FRAME_PIN_NODES"):
        def box_d(p, bb):
            return math.sqrt(sum(max(bb[0][k] - p[k], 0.0, p[k] - bb[1][k]) ** 2 for k in range(3)))
        body_parts = [k for k, q in parts.items() if q.get("bbox") and k not in cmap["closures"] and q.get("form") in ("member", "panel", "panels")]
        pinned = 0
        for nd in json.load(open(os.environ["FRAME_PIN_NODES"]))["nodes"]:
            if nd["part"] != "body":
                continue
            key = min(body_parts, key=lambda k: box_d(nd["pos"], parts[k]["bbox"]))
            if PIN_MEMBER_FIRST and box_d(nd["pos"], parts[key]["bbox"]) == 0.0:
                # FRAME_PIN_MEMBER_FIRST=1 (off by default): where several boxes hold the point, a
                # member's holds it before a panel's (the body side's box spans half the car, so a
                # rear rail's own points went to the side sheet half a metre away and were dropped,
                # leaving the rail no node across the rear wheel's span)
                held = [k for k in body_parts if parts[k].get("form") == "member" and box_d(nd["pos"], parts[k]["bbox"]) == 0.0]
                if held:
                    key = min(held, key=lambda k: math.prod(parts[k]["bbox"][1][i] - parts[k]["bbox"][0][i] for i in range(3)))
            if box_d(nd["pos"], parts[key]["bbox"]) > 0.08:
                continue
            parts[key].setdefault("points", []).append([round(v, 4) for v in nd["pos"]])
            parts[key]["points_reach"] = max(parts[key].get("points_reach", 0.05), 0.08)
            pinned += 1
        warn.append(f"pinned {pinned} body nodes")
    fitted = sum(p["mass_kg"] for k, p in parts.items() if not any(k == c for c in cmap["closures"]))
    total = sum(M[i] for i in rest_ids)
    scale = max(0.0, (total - fitted) / total)
    cells = {}
    for i in rest_ids:
        cells.setdefault(tuple(math.floor(P[i][k] / CELL) for k in range(3)), []).append(i)
    rides = []
    for key, ids in sorted(cells.items()):
        m, cg, _, lo, hi = stats(ids, P, M)
        rides.append(dict(group="other_ride_" + "_".join(map(str, key)), mass_kg=round(m * scale, 4), lo=lo, hi=hi, cg=cg))
    doc = dict(skin, parts=parts)
    json.dump(doc, open(sys.argv[4], "w"), separators=(",", ":"))
    json.dump(dict(format=1, blocks=blocks, rides=rides, axles=axles), open(sys.argv[5], "w"), indent=1)
    steel = sum(p["mass_kg"] for p in parts.values() if p["form"] == "member")
    print(f"{sum(p['form'] == 'member' for p in parts.values())} members ({steel:.1f} kg), {len(parts)} parts in all; "
          f"blocks: {', '.join(f'{b['name']} {b['mass_kg']:.0f} kg ({len(b['mounts'])} mounts)' for b in blocks)}; "
          f"axles: {axles}; rides {sum(r['mass_kg'] for r in rides):.0f} kg in {len(rides)} cells "
          f"(frame mass {total:.0f} kg less fitted {fitted:.0f} kg); total node mass {sum(M):.0f} kg")
    for w in warn:
        print("  " + w)


if __name__ == "__main__":
    main()
