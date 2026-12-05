"""kit_geom.py (module of fit.py and shape.py): a summary's parts as triangle meshes, and distances between them.

- `Car`: a neutral summary with every sheet classified (`part_classify.py`, plus the outer skin
  that is not steel: bumper covers and glass, `skin_class`), grouped under `<catalog>_<l|r|c>`.
- `Mesh`: nodes (x, y, z, mass as float32, the summary's layout) and triangles (node indices);
  a part is a list of (first triangle, count) ranges of a mesh.
- `TriGrid`: a uniform grid over a part's triangles for the distance from a point to the
  nearest one; `samples`: points spread over a part's surface by area; `distances`: both.
- `loops`: the boundary polylines of a part (its outline and holes); `simplify`.

Frame: x across (left +), y up, z forward. Lengths in metres unless a name says mm.
"""
import json
import math
import os
import random
import re
import sys
from array import array

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402

SKIN_GROUP = ("Outer skin (not steel)", ["bumper_cover_front", "bumper_cover_rear", "glass_windshield", "glass_rear",
                                         "glass_door_front", "glass_door_rear", "glass_quarter"])
# LAMPS=1 (off by default): the head and tail lamps' shells as skin parts of their own, fitted
# like any other, so the drawn car has their shape where the bumper cover's carried boxes stood
LAMPS = os.environ.get("LAMPS") == "1"
COVER_SPELLINGS = os.environ.get("COVER_SPELLINGS") == "1"
if LAMPS:
    SKIN_GROUP[1].extend(["headlamp", "tail_lamp"])
GROUPS = C.CATALOG + [SKIN_GROUP]
PARTS = [p for _, ps in GROUPS for p in ps]
GROUP_OF = {p: g for g, ps in GROUPS for p in ps}
# the bars of the shape check, in one place: a part passes when both directions are inside both
BAR_P95_MM = 25.0
BAR_MEDIAN_MM = 10.0
CELL = 0.03       # the fine grid's cell
RINGS = 6         # rings of fine cells searched: beyond CELL * RINGS the coarse grid answers
COARSE = 0.25     # the coarse grid's cell (triangle centroids; the answer is within a triangle's size)
FAR_MM = 1000.0   # what is further than this is reported as this
OFF, SPAN = 60.0, 4096  # cell index = int((coordinate + OFF) / cell), packed three to an int


def skin_class(p, L):
    """catalog name of a shell that is outer skin but not steel (bumper cover, glass), or None"""
    if p["kind"] != "shell" or p.get("excluded") or not p.get("tri_count") or not p.get("box_lo_m") or C.steel(p):
        return None
    raw = p["name"].lower().strip()
    n = re.sub(r"[\s\-_.]+", "", re.sub(r"^\d+[_\s]*", "", raw))
    lo, hi, c = p["box_lo_m"], p["box_hi_m"], p["centroid_m"]
    central = (lo[0] < -0.12 * L["hw"] and hi[0] > 0.12 * L["hw"]) or abs(c[0]) < 0.08 * L["hw"]
    z = (c[2] - L["zf"]) / L["wb"]
    if LAMPS and re.search(r"head(light|lamp)", n) and not re.search(r"null|bracket|brkt", n):
        return "headlamp"
    if LAMPS and re.search(r"tail(light|lamp)", n) and not re.search(r"null|bracket|brkt", n):
        return "tail_lamp"
    if re.search(r"trim|frame|regulator|motor|wiper|washer|null|lens|housing|seal|rubber", n):
        return None
    if re.search(r"windshield|windscreen", n):
        return "glass_windshield"
    if re.search(r"window|glass|backlite|backlight", n):
        if central:
            return "glass_windshield" if z > -0.5 else "glass_rear"
        if re.search(r"small|quarter|fixed", n):
            return "glass_quarter"
        return "glass_door_front" if z > -0.56 else "glass_door_rear"
    if re.search(r"bumper|fascia", n) and central and (re.search(r"cover|fascia", n) or re.fullmatch(r"bumper(front|rear)", n)):
        return "bumper_cover_front" if z > -0.5 else "bumper_cover_rear"
    # COVER_SPELLINGS=1 (off by default): a bumper cover named without "cover" or "fascia"
    # ("bumper plastic", "bumper - FT"): any shell across the car named "bumper" that is not
    # steel (this function's first test) and not a bracket, foam, beam or frame. Two references
    # name theirs so, and their twins had no cover (the cover places then named no piece).
    if COVER_SPELLINGS and "bumper" in n and central and not re.search(r"br?a?c?kt|bracket|foam|beam|frame|reinf|absorb|mount|steel", n):
        return "bumper_cover_front" if z > -0.5 else "bumper_cover_rear"
    return None


MIRROR_M = 0.02  # how far a sheet's box may lie from its mirror's, each face
MIRROR_MASS = 0.25  # and how far apart their masses (share of the larger)


# MIRROR_OUTBOARD=1 (off by default): a mirror pair classed one panel's outer on one side and its
# inner on the other (a reference that names one side's two door sheets crossed) takes the outer
# when its sheet lies farther outboard than its side's other sheet of the two, else the inner.
# By nearness alone both crossed pairs took the inner, and the twin had no rear door skin.
MIRROR_OUTBOARD = os.environ.get("MIRROR_OUTBOARD") == "1"


def outer_inner(c1, c2):
    """(outer, inner) when the two catalog parts are one panel's outer and inner sheets"""
    for o, i in ((c1, c2), (c2, c1)):
        if o.endswith("_outer") and i == o[: -len("_outer")] + "_inner":
            return o, i
    return None


def outboard(g, sheets, pair):
    """does g lie farther from the centre line than every other sheet of its side in the pair's parts"""
    rivals = [abs(h[0]["centroid_m"][0]) for h in sheets if h is not g and h[2] == g[2] and h[1] in pair]
    return not rivals or abs(g[0]["centroid_m"][0]) > max(rivals)


def mirror_classes(got):
    """FIT_MIRROR=1 (off by default): a side sheet and its mirror sheet take one catalog part.

    A pair classed apart by their names (one side's sheet named for the rail it hangs under, the
    other's for the rail it belongs to) put the same pressed sheet in different parts on the two
    sides, and the fitted member that took it swept a wrong outline. Both take the part whose other
    sheets lie nearest them (centroids, each side its own); `got` is [part, catalog, side] lists."""
    sheets = [g for g in got if g[1] in GROUP_OF and g[2] in ("l", "r") and g[0].get("box_lo_m")]
    near = lambda g, cat: min((math.dist(g[0]["centroid_m"], h[0]["centroid_m"]) for h in sheets
                               if h is not g and h[1] == cat and h[2] == g[2]), default=math.inf)
    for a in [g for g in sheets if g[2] == "l"]:
        lo, hi = a[0]["box_lo_m"], a[0]["box_hi_m"]
        for b in [g for g in sheets if g[2] == "r" and g[1] != a[1]]:
            blo, bhi = b[0]["box_lo_m"], b[0]["box_hi_m"]
            if abs(lo[0] + bhi[0]) > MIRROR_M or abs(hi[0] + blo[0]) > MIRROR_M:
                continue
            if any(abs(lo[k] - blo[k]) > MIRROR_M or abs(hi[k] - bhi[k]) > MIRROR_M for k in (1, 2)):
                continue
            if abs(a[0]["mass_kg"] - b[0]["mass_kg"]) > MIRROR_MASS * max(a[0]["mass_kg"], b[0]["mass_kg"]):
                continue
            cat = min((a[1], b[1]), key=lambda c: near(a, c) + near(b, c))
            if MIRROR_OUTBOARD and (pair := outer_inner(a[1], b[1])):
                cat = pair[0] if outboard(a, sheets, pair) else pair[1]
            print(f"mirror: {a[0]['name']} ({a[1]}) and {b[0]['name']} ({b[1]}) -> {cat}", file=sys.stderr)
            a[1] = b[1] = cat
            break


class Mesh:
    """nodes (stride 4) and triangles; `wires`: polylines to draw instead of the boundary (a fitted form's)"""
    def __init__(s, n, t, wires=None):
        s.n, s.t, s.wires = n, t, wires


class Car:
    """a summary, its layout, and its sheets under `<catalog>_<side>` (catalog parts and the outer skin only)"""
    def __init__(s, d, ours=False):
        m = json.load(open(os.path.join(d, "model.json")))
        n, t = array("f"), array("I")
        n.frombytes(open(os.path.join(d, "nodes.f32"), "rb").read())
        t.frombytes(open(os.path.join(d, "tris.u32"), "rb").read())
        if sys.byteorder == "big":
            n.byteswap(), t.byteswap()
        s.m, s.mesh, s.L, s.dir = m, Mesh(n, t), C.layout(m), d
        # a summary whose sheets are named by their catalog part (`drawn_summary.py`) says so
        ours = ours or bool(m.get("source", {}).get("named_by_catalog"))
        s.groups, s.other, s.cat_of = {}, [], {}
        got = []
        for p in m["parts"]:
            side = None
            if C.steel(p):
                f = C.Feat(p, s.L)
                cat, side = C.classify(f, ours), f.side.lower()
            else:
                bare = re.sub(r"(_[lrc])?(_\d+)?$", "", p["name"])
                cat = bare if ours and bare in GROUP_OF else skin_class(p, s.L)
                if cat:
                    lo, hi, c = p["box_lo_m"], p["box_hi_m"], p["centroid_m"]
                    hw = s.L["hw"]
                    side = "c" if (lo[0] < -0.12 * hw and hi[0] > 0.12 * hw) or abs(c[0]) < 0.08 * hw else "l" if c[0] > 0 else "r"
            got.append([p, cat, side])
        if os.environ.get("FIT_MIRROR") == "1" and not ours:
            mirror_classes(got)
        for p, cat, side in got:
            if cat in GROUP_OF and p["tri_count"]:
                s.groups.setdefault(f"{cat}_{side}", []).append(p)
                s.cat_of[f"{cat}_{side}"] = (cat, side)
            elif cat and p.get("tri_count"):
                s.other.append(p)

    def shift(s, dy, dz):
        """move the car (to another car's ground and front axle)"""
        n = s.mesh.n
        for i in range(1, len(n), 4):
            n[i] += dy
        for i in range(2, len(n), 4):
            n[i] += dz
        for p in s.m["parts"]:
            for k in ("centroid_m", "box_lo_m", "box_hi_m"):
                if p.get(k):
                    p[k] = [p[k][0], p[k][1] + dy, p[k][2] + dz]
        for a in s.m["axles"]:
            a["z_m"] += dz
            a["wheel_centres_m"] = [[c[0], c[1] + dy, c[2] + dz] for c in a["wheel_centres_m"]]
        s.L = C.layout(s.m)


def ranges(parts):
    return [(p["tri_start"], p["tri_count"]) for p in parts]


def align(subject, ref):
    """put the subject on the reference's ground and front axle (no scaling: distances stay true); the shift"""
    dy, dz = ref.L["y0"] - subject.L["y0"], ref.L["zf"] - subject.L["zf"]
    if abs(dy) > 1e-6 or abs(dz) > 1e-6:
        subject.shift(dy, dz)
    return dy, dz


# ---------------------------------------------------------------- vectors
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b, w=1.0):
    return (a[0] + w * b[0], a[1] + w * b[1], a[2] + w * b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def unit(a):
    l = math.sqrt(dot(a, a))
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-12 else (0.0, 0.0, 0.0)


def pct(v, q):
    """the q-quantile of a sorted list"""
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


# ---------------------------------------------------------------- nearest triangle
def tri_dist2(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    """squared distance from p to triangle abc (the closest point's region by region)"""
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0 and d2 <= 0:
        return apx * apx + apy * apy + apz * apz
    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3) if d1 != d3 else 0.0
        ex, ey, ez = apx - v * abx, apy - v * aby, apz - v * abz
        return ex * ex + ey * ey + ez * ez
    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6) if d2 != d6 else 0.0
        ex, ey, ez = apx - w * acx, apy - w * acy, apz - w * acz
        return ex * ex + ey * ey + ez * ez
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        den = (d4 - d3) + (d5 - d6)
        w = (d4 - d3) / den if den else 0.0
        ex, ey, ez = bpx - w * (cx - bx), bpy - w * (cy - by), bpz - w * (cz - bz)
        return ex * ex + ey * ey + ez * ez
    den = va + vb + vc
    if den == 0:
        return apx * apx + apy * apy + apz * apz
    v, w = vb / den, vc / den
    ex, ey, ez = apx - v * abx - w * acx, apy - v * aby - w * acy, apz - v * abz - w * acz
    return ex * ex + ey * ey + ez * ez


def _shells():
    out = []
    for r in range(RINGS + 1):
        out.append([(i * SPAN + j) * SPAN + k for i in range(-r, r + 1) for j in range(-r, r + 1) for k in range(-r, r + 1)
                    if max(abs(i), abs(j), abs(k)) == r])
    return out


SHELLS = _shells()
COARSE_SHELL = [(i * SPAN + j) * SPAN + k for i in range(-4, 5) for j in range(-4, 5) for k in range(-4, 5)]


class TriGrid:
    """a part's triangles in a uniform grid (each in every cell its box touches)"""
    def __init__(s, mesh, rs):
        s.mesh, s.rs, s.cells, s.coarse, s.count = mesh, rs, {}, None, 0
        n, t, cells, inv = mesh.n, mesh.t, s.cells, 1.0 / CELL
        for ts, tc in rs:
            s.count += tc
            for k in range(3 * ts, 3 * (ts + tc), 3):
                a, b, c = 4 * t[k], 4 * t[k + 1], 4 * t[k + 2]
                i0, j0, k0 = int((n[a] + OFF) * inv), int((n[a + 1] + OFF) * inv), int((n[a + 2] + OFF) * inv)
                i1, j1, k1 = int((n[b] + OFF) * inv), int((n[b + 1] + OFF) * inv), int((n[b + 2] + OFF) * inv)
                i2, j2, k2 = int((n[c] + OFF) * inv), int((n[c + 1] + OFF) * inv), int((n[c + 2] + OFF) * inv)
                if i0 == i1 == i2 and j0 == j1 == j2 and k0 == k1 == k2:
                    key = (i0 * SPAN + j0) * SPAN + k0
                    if key in cells:
                        cells[key].append(k)
                    else:
                        cells[key] = [k]
                    continue
                for i in range(min(i0, i1, i2), max(i0, i1, i2) + 1):
                    for j in range(min(j0, j1, j2), max(j0, j1, j2) + 1):
                        for kk in range(min(k0, k1, k2), max(k0, k1, k2) + 1):
                            key = (i * SPAN + j) * SPAN + kk
                            if key in cells:
                                cells[key].append(k)
                            else:
                                cells[key] = [k]

    def _far(s, px, py, pz):
        if s.coarse is None:
            s.coarse = {}
            n, t, inv = s.mesh.n, s.mesh.t, 1.0 / COARSE
            for ts, tc in s.rs:
                for k in range(3 * ts, 3 * (ts + tc), 3 * max(1, s.count // 4000)):
                    a, b, c = 4 * t[k], 4 * t[k + 1], 4 * t[k + 2]
                    q = ((n[a] + n[b] + n[c]) / 3, (n[a + 1] + n[b + 1] + n[c + 1]) / 3, (n[a + 2] + n[b + 2] + n[c + 2]) / 3)
                    key = (int((q[0] + OFF) * inv) * SPAN + int((q[1] + OFF) * inv)) * SPAN + int((q[2] + OFF) * inv)
                    s.coarse.setdefault(key, []).append(q)
        inv = 1.0 / COARSE
        base = (int((px + OFF) * inv) * SPAN + int((py + OFF) * inv)) * SPAN + int((pz + OFF) * inv)
        best = (FAR_MM / 1e3) ** 2
        for d in COARSE_SHELL:
            for q in s.coarse.get(base + d, ()):
                e = (q[0] - px) ** 2 + (q[1] - py) ** 2 + (q[2] - pz) ** 2
                if e < best:
                    best = e
        return best

    def nearest(s, px, py, pz):
        """distance to the nearest triangle (exact within CELL * RINGS, beyond it to a triangle's centre), m"""
        n, t, cells, inv = s.mesh.n, s.mesh.t, s.cells, 1.0 / CELL
        base = (int((px + OFF) * inv) * SPAN + int((py + OFF) * inv)) * SPAN + int((pz + OFF) * inv)
        best = 1e30
        for r in range(RINGS + 1):
            for d in SHELLS[r]:
                lst = cells.get(base + d)
                if lst:
                    for k in lst:
                        a, b, c = 4 * t[k], 4 * t[k + 1], 4 * t[k + 2]
                        e = tri_dist2(px, py, pz, n[a], n[a + 1], n[a + 2], n[b], n[b + 1], n[b + 2], n[c], n[c + 1], n[c + 2])
                        if e < best:
                            best = e
            if best <= (r * CELL) ** 2:
                return math.sqrt(best)
        if best < 1e29:  # found in the last ring's corner: nothing closer than RINGS * CELL was missed by much
            return math.sqrt(best)
        return math.sqrt(s._far(px, py, pz))


def tri_area(n, a, b, c):
    ux, uy, uz = n[b] - n[a], n[b + 1] - n[a + 1], n[b + 2] - n[a + 2]
    vx, vy, vz = n[c] - n[a], n[c + 1] - n[a + 1], n[c + 2] - n[a + 2]
    x, y, z = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    return 0.5 * math.sqrt(x * x + y * y + z * z)


def samples(mesh, rs, spacing=0.02, lo=80, hi=500, seed=1):
    """points spread over the part's surface by area (about one a spacing squared, between lo and hi points)"""
    n, t = mesh.n, mesh.t
    total = sum(tc for _, tc in rs)
    if not total:
        return []
    stride = max(1, total // (4 * hi))
    cand, areas = [], []
    for ts, tc in rs:
        for k in range(3 * ts, 3 * (ts + tc), 3 * stride):
            ar = tri_area(n, 4 * t[k], 4 * t[k + 1], 4 * t[k + 2])
            if ar > 0:
                cand.append(k)
                areas.append(ar)
    if not cand:
        return []
    area = sum(areas) * stride
    want = max(lo, min(hi, int(area / (spacing * spacing))))
    rnd = random.Random(seed)
    step, acc, out = sum(areas) / want, 0.0, []
    nxt = step * rnd.random()
    for k, ar in zip(cand, areas):
        acc += ar
        while nxt < acc:
            nxt += step
            u, v = rnd.random(), rnd.random()
            if u + v > 1:
                u, v = 1 - u, 1 - v
            a, b, c = 4 * t[k], 4 * t[k + 1], 4 * t[k + 2]
            w = 1 - u - v
            out.append((w * n[a] + u * n[b] + v * n[c], w * n[a + 1] + u * n[b + 1] + v * n[c + 1], w * n[a + 2] + u * n[b + 2] + v * n[c + 2]))
    return out


def distances(pts, grids):
    """sorted distances (mm) from the points to the nearest triangle of any of the grids"""
    out = []
    for p in pts:
        d = min(g.nearest(p[0], p[1], p[2]) for g in grids)
        out.append(min(d * 1e3, FAR_MM))
    out.sort()
    return out


def passes(med, p95):
    return med is not None and med <= BAR_MEDIAN_MM and p95 <= BAR_P95_MM


# ---------------------------------------------------------------- boundary polylines
def loops(mesh, rs):
    """the part's boundary edges (an edge of one triangle only) chained into polylines of points"""
    n, t = mesh.n, mesh.t
    cnt = {}
    big = len(n) // 4 + 1
    for ts, tc in rs:
        for k in range(3 * ts, 3 * (ts + tc), 3):
            a, b, c = t[k], t[k + 1], t[k + 2]
            for i, j in ((a, b), (b, c), (c, a)):
                key = i * big + j if i < j else j * big + i
                cnt[key] = cnt.get(key, 0) + 1
    nb = {}
    for key, v in cnt.items():
        if v == 1:
            i, j = divmod(key, big)
            nb.setdefault(i, []).append(j)
            nb.setdefault(j, []).append(i)
    out = []
    for start in list(nb):
        while nb.get(start):
            line, cur = [start], start
            while nb.get(cur):
                nx = nb[cur].pop()
                nb[nx].remove(cur)
                line.append(nx)
                cur = nx
                if cur == start:
                    break
            out.append([(n[4 * i], n[4 * i + 1], n[4 * i + 2]) for i in line])
    return out


def simplify(line, tol):
    """Douglas-Peucker: the polyline within tol of the given one"""
    if len(line) < 3:
        return list(line)
    keep = [False] * len(line)
    keep[0] = keep[-1] = True
    stack = [(0, len(line) - 1)]
    while stack:
        i, j = stack.pop()
        a, b = line[i], line[j]
        ab = sub(b, a)
        l2 = dot(ab, ab)
        worst, at = tol * tol, -1
        for k in range(i + 1, j):
            ap = sub(line[k], a)
            w = max(0.0, min(1.0, dot(ap, ab) / l2)) if l2 > 0 else 0.0
            e = sub(ap, (w * ab[0], w * ab[1], w * ab[2]))
            d = dot(e, e)
            if d > worst:
                worst, at = d, k
        if at >= 0:
            keep[at] = True
            stack += [(i, at), (at, j)]
    return [p for p, k in zip(line, keep) if k]


def build_mesh(points, tris, wires=None):
    """a Mesh from 3D points and index triples"""
    n = array("f")
    for p in points:
        n.extend((p[0], p[1], p[2], 0.0))
    t = array("I")
    for tr in tris:
        t.extend(tr)
    return Mesh(n, t, wires)


# ---------------------------------------------------------------- a fit file's forms as meshes
def member_points(mb):
    """the 3D points of a member's sections, station by station"""
    return [[add(add(c, u, a), v, b) for a, b in sec] for c, u, v, sec in zip(mb["path"], mb["u"], mb["v"], mb["sections"])]


def _runs(line):
    """the stretches of a grid line that are surface (two points or more)"""
    out, run = [], []
    for p in list(line) + [None]:
        if p is not None:
            run.append(tuple(p))
        else:
            if len(run) > 1:
                out.append(run)
            run = []
    return out


def form_mesh(f):
    """one part of a fit file triangulated the obvious way: a member's stations joined point to point (the ring
    closed when the section is), a panel's grid cell by cell (two triangles where all four corners are surface,
    one where three are)"""
    pts, tris, wires = [], [], []
    if f["form"] == "member":
        rings = member_points(f["member"])
        K = len(rings[0])
        closed = f["member"]["closed"]
        for r in rings:
            pts += r
            wires.append(r + [r[0]] if closed else r)
        for i in range(len(rings) - 1):
            for k in range(K if closed else K - 1):
                a, b = i * K + k, i * K + (k + 1) % K
                tris += [(a, b, b + K), (a, b + K, a + K)]
        wires += [[r[k] for r in rings] for k in range(0, K, 4)]
        return build_mesh(pts, tris, wires)
    if f["form"] == "panels":
        pts, tris, wires = [], [], []
        for pn in f["panels"]["panels"]:
            m = form_mesh(dict(form="panel", panel=pn))
            base = len(pts)
            pts += [(m.n[k], m.n[k + 1], m.n[k + 2]) for k in range(0, len(m.n), 4)]
            tris += [(m.t[k] + base, m.t[k + 1] + base, m.t[k + 2] + base) for k in range(0, len(m.t), 3)]
            wires += m.wires or []
        return build_mesh(pts, tris, wires)
    pn = f["panel"]
    g, nu, nv = pn["grid"], pn["nu"], pn["nv"]
    idx = {}
    for i in range(nu):
        for j in range(nv):
            if g[i][j] is not None:
                idx[(i, j)] = len(pts)
                pts.append(tuple(g[i][j]))
    for i in range(nu - 1):
        for j in range(nv - 1):
            q = [idx.get(c) for c in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))]
            have = [x for x in q if x is not None]
            if len(have) == 4:
                tris += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            elif len(have) == 3:
                tris.append(tuple(have))
    if pn.get("outline"):
        wires.append([tuple(p) for p in pn["outline"]])
    for i in range(0, nu, 4):
        wires += _runs(g[i])
    for j in range(0, nv, 4):
        wires += _runs([g[i][j] for i in range(nu)])
    return build_mesh(pts, tris, wires)
