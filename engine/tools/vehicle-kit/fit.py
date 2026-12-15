#!/usr/bin/env python3
"""The fitter: what a kit part takes, measured from a reference car's own part.

    python3 -I tools/vehicle-kit/fit.py REFERENCE_SUMMARY_DIR OUT.json [--part NAME ...] [--wall rays|area]

Every sheet of the summary is classified to a catalog part (`part_classify.py`, plus bumper
covers and glass, `kit_geom.skin_class`). A part's sheets on one side (l: x > 0, r, c: across
the centre) that touch (boxes within 15 mm; in a part that holds members both along and across
the car, also the same long axis) are one piece; a piece under `SMALL_SHARE` of the side's mass
or `SMALL_KG` is not fitted (its mass and sheet stay in the count: `dropped_kg`, `dropped_sheets`). Each
piece is fitted with one of three forms:

- member: a centre line of 5 to 25 stations (more where the path or the section changes) and
  at every station the section's outer boundary, 16 points in the plane square to the path,
  in a frame (u, v) carried along it without twist. The 16 points are at the same 16 angles
  about the section's centre at every station (chosen out of 72 so that corners are kept), so
  point k of one station joins point k of the next. `closed` false: the section is open over
  `open_deg` (from, to, counter-clockwise from u towards v) and the points run from one lip
  to the other. `wall_m`: the summed gauge of the sheets a ray from the centre crosses.
  `layers_m`: at each station the gauges of those sheets as nested layers, thickest first.
- panel: a frame (origin, a, b, n: the piece's principal axes, snapped to the car's when
  within 10 degrees, n outward) and nu x nv points, grid[i][j] near origin + i da a + j db b,
  on the piece's surface (`surface`: "outer", the sheet furthest along n, for skin parts;
  "mid" between two leaves otherwise), null where there is none. A point within 0.6 of a cell
  of the piece's edge sits on the edge, so the grid reaches the outline. `outline`: the
  piece's longest boundary, closed.

- panels: a pressed part bent round more than one face (a fender, a wheel house, a strut
  tower) as several panels, one per patch of its surface facing one way (`patches`), the
  panels meeting at the bends.

The form is chosen from the geometry (long, and with a section that has depth: member), the
other forms are tried in turn while one misses the shape bars (`kit_geom.BAR_*`), and `FORM` fixes
it for the catalog names listed. `residual_mm`: median and 95th percentile of the distance
between the form triangulated (`kit_geom.form_mesh`) and the piece's own triangles, the worse
of the two directions (`residual_detail_mm` has both). Keys: `<catalog>_<side>` for a side's
heaviest piece, `<catalog>_<side>_2`, ... for the others. `layout`: hard points
(`fit_layout.py`). The file holds a converted car's numbers: it stays local (`engine/out/`).
"""
import bisect
from array import array
import json
import math
import multiprocessing
import os
import re
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_layout  # noqa: E402
import kit_geom as G  # noqa: E402
from kit_geom import add, cross, dot, sub, unit  # noqa: E402

# parts whose outer leaf is the surface wanted (the rest: the mid-surface of a doubled panel)
SKIN = {"door_front_outer", "door_rear_outer", "hood_outer", "trunk_outer", "fender", "roof_panel", "body_side_outer",
        *G.SKIN_GROUP[1]}
# the form fixed by name, where the geometry's choice is not the one a kit part takes
FORM = {"sill": "member", "front_rail": "member", "rear_rail": "member", "roof_rail": "member", "a_pillar": "member",
        "b_pillar": "member", "crash_box": "member", "door_front_beam": "member", "door_rear_beam": "member",
        # load-path members: a better-fitting panel form would lose the member's closed cell
        # and with it the strength the reduction reads from the section
        "rail_root_torque_box": "member", "hinge_pillar": "member", "cross_car_beam": "member", "c_pillar": "member", "heel_kick": "member",
        # the tunnel and its reinforcement are a closed cell along the floor's centre: as one
        # panel the reduction found no member there, the floor got no node at its centre and
        # nothing tied its halves across the cabin (the pole's cabin width 370-408 mm, 314-338
        # as a member, the reference 213-277)
        "tunnel": "member",
        "floor_pan": "panel", "rear_floor": "panel", "firewall": "panel", "roof_panel": "panel"}
BY_AXIS = {"floor_cross_member", "radiator_support", "subframe_front", "cross_car_beam"}  # members along and across the car in one part
# parts whose sheets are pieces by the car axis each runs along most, each piece a member along
# that axis: a hinge pillar is upright walls from the sill to the A-pillar and a foot along the
# sill; swept as one member along their spread (fore and aft) it lost the upright wall the door
# hangs on, and with it the body's bending strength there
BY_LONGEST = {"hinge_pillar"}
# FIT_APART=part,... (off by default): each sheet of those parts its own piece at its own
# gauge. Overlapping sheets merge into one piece whose wall is their summed gauge, and the
# reduction reads one thick sheet near twice the nested ones it stands for (a rail root's
# 2.0 mm channel and 1.4 mm closing support read 320 kN; as one 2.9 mm sheet, 590)
APART = set(filter(None, os.environ.get("FIT_APART", "").split(",")))
# FIT_OPEN_AT=1 (off by default): a closed member records the stations where its sheets leave a
# side open (`open_at`), a gap of at least this share of its outline
OPEN_AT = os.environ.get("FIT_OPEN_AT") == "1"
OPEN_LEAST = 0.2
# FIT_OWN_CUT=1 (off by default): a station's cut keeps only the steel nearest its own stretch of
# the member's path; a plane square to a path that turns at the member's end sweeps over sheets
# that belong further along (the front rail's last cut, 22 degrees off, read a full outline
# where its sheets are one flange)
OWN_CUT = os.environ.get("FIT_OWN_CUT") == "1"
# FIT_SKIN_SHEETS=1 (off by default): a skin part (a door's or a lid's outer, a cover) is fitted as
# a panel or panels only, never swept as a closed member (a short door's outer, fitted as a tube,
# left the door's inner panel outside its closure)
SKIN_SHEETS = os.environ.get("FIT_SKIN_SHEETS") == "1"
# FIT_BEST_FORM=1 (off by default): a piece whose first form passes the bars yet lies more than
# BEST_FORM_MM off its sheets at the median tries the other forms too, and keeps the passing form
# nearest its sheets (a 2 mm latch bracket bent round three faces, one 4 x 4 grid, sat 10 mm off
# its sheet at the median and so out of touch with the rest of its door; as patches, 0.0 mm)
BEST_FORM, BEST_FORM_MM = os.environ.get("FIT_BEST_FORM") == "1", 5.0
# FIT_MIRROR_FORM=1 (off by default): a left and right piece of one catalog part where one side
# passes the bars and the other does not: the failing side also tries the passing side's fit
# mirrored across the car, and keeps it when it lies nearer its own sheets. A pressed part's
# patches are grouped by the axis their normals are nearest, and a band of faces near 45 degrees
# fell on one side of that line on the left fender and split on the right: the right's patch
# came as two pieces each under PATCH_SHARE, was left out, and the right fender was fitted as one
# flat panel 40 mm off its sheets at the 95th percentile (the left: 8 mm), drawn with a slit
MIRROR_FORM = os.environ.get("FIT_MIRROR_FORM") == "1"
# FIT_FLOW=1 (off by default): a part records its sheets' own flow stress (`flow_pa`, mass-weighted;
# each sheet's mean over plastic strain 0-0.2 as the reader gives it), and the kit builds it with
# that, not with the nearest named grade's (the mean of its yield and ultimate). A small car's
# floor rail of 350-380 MPa yield flows at 510-523 MPa; as the grade by its yield, 395: its closed
# cell crushed at 0.77 of the measured force before any difference of shape
FLOW = os.environ.get("FIT_FLOW") == "1"
# parts bolted on below the body that carry the running gear: fitted as blocks by `fit_lumps.py`
# (a subframe welded in as body steel takes the body's nodes and its strength joins the floor's)
# SUBFRAME_PART=1 (off by default): the front subframe is fitted as its own steel, a bolted part
# (`fitted::role`: its own nodes, bolted where it meets the body), as the reference's reduction
# makes it (a part of its own, not body and not a lump). As a rigid block the small car's
# subframe carried 26 kN into the floor ahead of the door where its reference's carries 200 kN
# through a 138 kN support at the sill, and the floor there folded down 220 mm in the full wall
AS_BLOCK = set() if os.environ.get("SUBFRAME_PART") == "1" else {"subframe_front"}
# FIT_CROSS_BRACKETS=1 (off by default): a bracket sheet named for the sill (a rocker bracket) that
# touches a floor cross member is the cross member's, and joins its piece whatever its own long
# axis. In the sill's sweep only steel along the car is kept, so the bracket that ties the seat
# cross member to the sill's inner wall was lost: the member stopped 12 cm short of the sill, the
# beams from it to the sill read 1 kN against 27 kN, and a pole's load stayed in the struck side's
# floor instead of crossing the car (handoff, "the pole door")
CROSS_BRACKETS = os.environ.get("FIT_CROSS_BRACKETS") == "1"
# FIT_ADDED_AT=1 (off by default): a part records where its sheets carry their riding mass
# (`added_at`: each sheet's added mass at its own centre, [x, y, z, kg]), and the kit places it
# there, not spread over the part's whole fitted shape. Three rear floor pans carrying 15, 16 and
# 16 kg (sealer, carpet, the spare wheel's well) fitted as one floor put their 47 kg at the
# floor's centre, 16 cm behind where the measured car carries it: part of the mid-size twin's
# centre of mass 24 mm off its reference's (bar 20)
ADDED_AT = os.environ.get("FIT_ADDED_AT") == "1"
BRACKET_IDS = set()


def rehome_brackets(car):
    """moves bracket sheets from a side's sill group to the floor cross member group they touch"""
    touch = lambda p, q: all(p["box_lo_m"][k] - 0.015 <= q["box_hi_m"][k] and q["box_lo_m"][k] - 0.015 <= p["box_hi_m"][k] for k in range(3))
    for gkey, (cat, side) in list(car.cat_of.items()):
        if cat != "sill":
            continue
        xm = [g for g, cs in car.cat_of.items() if cs == ("floor_cross_member", side)]
        if not xm:
            continue
        for p in list(car.groups[gkey]):
            if not re.search(r"brkt|bracket", p["name"].lower()) or not any(touch(p, q) for q in car.groups[xm[0]]):
                continue
            car.groups[gkey].remove(p)
            car.groups[xm[0]].append(p)
            BRACKET_IDS.add(p["id"])
            print(f"  bracket {p['name']} ({p['mass_kg']:.2f} kg): {gkey} -> {xm[0]}")
STATIONS, NRAY, NSEC = 25, 72, 16
# a member's wall at a station: "rays" (the summed gauge a ray from the centre crosses, averaged
# over the rays) or "area" (the cut's steel over the fitted outline's length; `--wall area`)
WALL = "rays"
# the most sheets a member's wall is recorded as (`layers_m`, each station's nested sheets)
LAYERS = 3
CELL_M, GRID_MAX = 0.05, 40
# FIT_CELL=M (off by default): the panels' grid cell, and the grid's most points a side raised
# to keep that cell over 4 m (`GRID_MAX` caps a 4 m body side at 10 cm cells, and a panel's
# edge loses up to a cell of the reference's surface)
if os.environ.get("FIT_CELL"):
    CELL_M = float(os.environ["FIT_CELL"])
    GRID_MAX = max(GRID_MAX, int(4.0 / CELL_M) + 1)
# FIT_DRAW_CELL=M (off by default): an outer panel also records its drawn surface on a grid of
# this cell (`draw_grid`); the kit draws from it and keeps the physics on the CELL_M grid, whose
# edges are a 5 cm staircase where the panel's outline is not square to its grid
DRAW_CELL = float(os.environ.get("FIT_DRAW_CELL") or 0)
PATCH_SHARE, PATCH_MAX = 0.02, 12  # a bent part's patches: least share of its area fitted, most fitted
SMALL_SHARE, SMALL_KG = 0.03, 0.1  # a piece lighter than both (of its side's mass; kg) is not fitted
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def eig3(m):
    """eigenvectors of a symmetric 3x3 matrix (Jacobi), largest eigenvalue first"""
    a = [list(r) for r in m]
    v = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    for _ in range(40):
        p, q = max(((0, 1), (0, 2), (1, 2)), key=lambda ij: abs(a[ij[0]][ij[1]]))
        if abs(a[p][q]) < 1e-15:
            break
        th = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        c, s = math.cos(th), math.sin(th)
        for k in range(3):
            a[k][p], a[k][q] = c * a[k][p] - s * a[k][q], s * a[k][p] + c * a[k][q]
        for k in range(3):
            a[p][k], a[q][k] = c * a[p][k] - s * a[q][k], s * a[p][k] + c * a[q][k]
        for k in range(3):
            v[k][p], v[k][q] = c * v[k][p] - s * v[k][q], s * v[k][p] + c * v[k][q]
    order = sorted(range(3), key=lambda i: -a[i][i])
    return [unit((v[0][i], v[1][i], v[2][i])) for i in order]


class Piece:
    """sheets fitted as one form: their triangles, centroid, principal axes and extents"""
    def __init__(s, mesh, sheets, tris=None):
        s.mesh, s.sheets, s.rs, s.n = mesh, sheets, G.ranges(sheets), mesh.n
        n, t = mesh.n, mesh.t
        s.tris = []
        if tris is not None:  # a patch of another piece: its own triangles only
            s.tris = list(tris)
            s.mesh = G.Mesh(n, array("I", [o // 4 for tr in s.tris for o in tr[:3]]))
            s.rs = [(0, len(s.tris))]
        for p in sheets if tris is None else ():
            th = p.get("thickness_m") or 0.0
            for k in range(3 * p["tri_start"], 3 * (p["tri_start"] + p["tri_count"]), 3):
                s.tris.append((4 * t[k], 4 * t[k + 1], 4 * t[k + 2], th))
        step = max(1, len(s.tris) // 20000)
        cen = []
        for a, b, c, _ in s.tris[::step]:
            cen.append(((n[a] + n[b] + n[c]) / 3, (n[a + 1] + n[b + 1] + n[c + 1]) / 3, (n[a + 2] + n[b + 2] + n[c + 2]) / 3,
                        G.tri_area(n, a, b, c)))
        w = sum(q[3] for q in cen) or 1.0
        s.c0 = tuple(sum(q[i] * q[3] for q in cen) / w for i in range(3))
        cov = [[sum((q[i] - s.c0[i]) * (q[j] - s.c0[j]) * q[3] for q in cen) / w for j in range(3)] for i in range(3)]
        s.axes = eig3(cov)
        s.lo, s.hi = [], []
        for ax in s.axes:
            pr = sorted(dot(sub(q, s.c0), ax) for q in cen)
            s.lo.append(pr[0])
            s.hi.append(pr[-1])
        s.ext = [h - l for l, h in zip(s.lo, s.hi)]

    def along(s, d):
        """sort the triangles along d for slicing"""
        n, c0, pr = s.n, s.c0, []
        s.d, s.maxlen = d, 0.0
        for tr in s.tris:
            ts = [(n[o] - c0[0]) * d[0] + (n[o + 1] - c0[1]) * d[1] + (n[o + 2] - c0[2]) * d[2] for o in tr[:3]]
            lo, hi = min(ts), max(ts)
            s.maxlen = max(s.maxlen, hi - lo)
            pr.append(((lo + hi) / 2, tr))
        pr.sort(key=lambda x: x[0])
        s.tm, s.sorted = [x[0] for x in pr], [x[1] for x in pr]
        s.t0, s.t1 = s.tm[0], s.tm[-1]


def slice_plane(P, c, T, R, own=None):
    """the piece cut by the plane through c square to T, within R of c: segments (p, q relative to c, gauge);
    own(m): whether a segment's middle (relative to c) is this cut's to keep"""
    n, out = P.n, []
    cx, cy, cz = c
    tx, ty, tz = T
    tc = dot(sub(c, P.c0), P.d)
    w = R * math.sqrt(max(0.0, 1 - dot(T, P.d) ** 2)) + P.maxlen
    for a, b, cc, th in P.sorted[bisect.bisect_left(P.tm, tc - w):bisect.bisect_right(P.tm, tc + w)]:
        sa = (n[a] - cx) * tx + (n[a + 1] - cy) * ty + (n[a + 2] - cz) * tz
        sb = (n[b] - cx) * tx + (n[b + 1] - cy) * ty + (n[b + 2] - cz) * tz
        sc = (n[cc] - cx) * tx + (n[cc + 1] - cy) * ty + (n[cc + 2] - cz) * tz
        if (sa < 0) == (sb < 0) == (sc < 0):
            continue
        pts = []
        for i, j, si, sj in ((a, b, sa, sb), (b, cc, sb, sc), (cc, a, sc, sa)):
            if (si < 0) != (sj < 0):
                f = si / (si - sj)
                pts.append((n[i] + f * (n[j] - n[i]) - cx, n[i + 1] + f * (n[j + 1] - n[i + 1]) - cy, n[i + 2] + f * (n[j + 2] - n[i + 2]) - cz))
        if len(pts) == 2:
            m = ((pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2, (pts[0][2] + pts[1][2]) / 2)
            if dot(m, m) <= R * R and (own is None or own(m)):
                out.append((pts[0], pts[1], th))
    return out


def centroid(segs):
    """the cut's centre: the middle of its box along its own principal directions would move with a bracket,
    so the mean of the segments by length"""
    w = sum(math.dist(p, q) for p, q, _ in segs)
    if w <= 0:
        return None
    return tuple(sum((p[i] + q[i]) / 2 * math.dist(p, q) for p, q, _ in segs) / w for i in range(3))


def smooth(cs, times=2):
    for _ in range(times):
        cs = [cs[0]] + [tuple((cs[i - 1][k] + 2 * cs[i][k] + cs[i + 1][k]) / 4 for k in range(3)) for i in range(1, len(cs) - 1)] + [cs[-1]]
    return cs


def tangents(cs):
    return [unit(sub(cs[min(i + 1, len(cs) - 1)], cs[max(i - 1, 0)])) for i in range(len(cs))]


def rays(segs, u, v):
    """72 rays from the centre in the (u, v) plane: the furthest crossing's radius (None: none), the summed gauge
    and each crossed sheet's gauge"""
    R, TH, TL = [None] * NRAY, [0.0] * NRAY, [[] for _ in range(NRAY)]
    step = 2 * math.pi / NRAY
    for p, q, th in segs:
        p2, q2 = (dot(p, u), dot(p, v)), (dot(q, u), dot(q, v))
        a1, a2 = math.atan2(p2[1], p2[0]), math.atan2(q2[1], q2[0])
        da = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        if da < 0:
            a1, da, p2, q2 = a1 + da, -da, q2, p2
        ex, ey = q2[0] - p2[0], q2[1] - p2[1]
        pxe = p2[0] * ey - p2[1] * ex
        for k in range(math.ceil(a1 / step - 1e-9), math.floor((a1 + da) / step + 1e-9) + 1):
            dx, dy = math.cos(k * step), math.sin(k * step)
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            r = pxe / den
            if r > 0:
                kk = k % NRAY
                TH[kk] += th
                TL[kk].append(th)
                if R[kk] is None or r > R[kk]:
                    R[kk] = r
    return R, TH, TL


def open_arc(RS):
    """the longest run of rays that miss at most stations: (first, count), or None when the section is closed"""
    miss = [sum(1 for R in RS if R[k] is None) > 0.5 * len(RS) for k in range(NRAY)]
    if all(miss) or not any(miss):
        return None
    best, start = (0, 0), next(k for k in range(NRAY) if not miss[k])
    run = 0
    for i in range(1, NRAY + 1):
        k = (start + i) % NRAY
        if miss[k]:
            run += 1
            if run > best[1]:
                best = (k - run + 1, run)
        else:
            run = 0
    return (best[0] % NRAY, best[1]) if best[1] >= 5 else None


def fill(RS, ks, closed):
    """radii at the rays ks for every station: a ray that missed takes its neighbours' (by angle, then by station)"""
    out = []
    for R in RS:
        have = [i for i, k in enumerate(ks) if R[k] is not None]
        if len(have) < 0.3 * len(ks):
            out.append(None)
            continue
        row = []
        for i, k in enumerate(ks):
            if R[k] is not None:
                row.append(R[k])
                continue
            lo = max((h for h in have if h < i), default=None)
            hi = min((h for h in have if h > i), default=None)
            if closed and lo is None:
                lo = have[-1] - len(ks)
            if closed and hi is None:
                hi = have[0] + len(ks)
            if lo is None or hi is None:
                row.append(R[ks[hi if lo is None else lo]])
            else:
                w = (i - lo) / (hi - lo)
                row.append((1 - w) * R[ks[lo % len(ks)]] + w * R[ks[hi % len(ks)]])
        out.append(row)
    ok = [i for i, r in enumerate(out) if r is not None]
    if not ok:
        return None
    return [out[min(ok, key=lambda j: abs(j - i))] for i in range(len(out))]


def seg_d2(p, a, b):
    ab = [b[i] - a[i] for i in range(len(p))]
    ap = [p[i] - a[i] for i in range(len(p))]
    l2 = sum(x * x for x in ab)
    w = max(0.0, min(1.0, sum(x * y for x, y in zip(ap, ab)) / l2)) if l2 > 0 else 0.0
    return sum((ap[i] - w * ab[i]) ** 2 for i in range(len(p)))


def nearest_leg(cs, x):
    """the leg of the path cs (k: from cs[k] to cs[k + 1]) nearest to x"""
    return min(range(len(cs) - 1), key=lambda k: seg_d2(x, cs[k], cs[k + 1]))


def thin(n, cost, least, tol=None, ends=True):
    """drop items of 0..n-1 one by one, the cheapest first (cost(i, j, l): what dropping j between kept i and l
    loses), down to `least` items, or until the cheapest costs more than tol; the kept indices"""
    kept = list(range(n))
    while len(kept) > least:
        best = None
        for x in range(1 if ends else 0, len(kept) - (1 if ends else 0)):
            c = cost(kept[x - 1], kept[x], kept[(x + 1) % len(kept)])
            if best is None or c < best[0]:
                best = (c, x)
        if best is None or (tol is not None and best[0] > tol):
            break
        del kept[best[1]]
    return kept


def fit_member(P, axis=None):
    """the member form of a piece (None when it has no section to fit), along `axis` when given"""
    d = axis or P.axes[0]
    if max(d, key=abs) < 0:
        d = (-d[0], -d[1], -d[2])
    P.along(d)
    cross_ = sorted(range(3), key=lambda i: abs(dot(P.axes[i], d)))[:2]  # the spread square to the axis
    R = 0.75 * math.hypot(*(P.ext[i] for i in cross_)) + 0.03
    m = min(0.01, 0.03 * (P.t1 - P.t0))
    cs = [add(P.c0, d, P.t0 + m + (P.t1 - P.t0 - 2 * m) * i / (STATIONS - 1)) for i in range(STATIONS)]
    Ts = [d] * STATIONS
    for rr in (1.5 * R, R):  # the centre line: through the cuts' centres, then again with cuts square to it
        for i in range(STATIONS):
            off = centroid(slice_plane(P, cs[i], Ts[i], rr))
            if off:
                cs[i] = add(cs[i], sub(off, (dot(off, Ts[i]) * Ts[i][0], dot(off, Ts[i]) * Ts[i][1], dot(off, Ts[i]) * Ts[i][2])))
        cs = smooth(cs)
        Ts = tangents(cs)
    u0 = min(AXES, key=lambda a: (abs(dot(a, Ts[0])) > 0.5, AXES.index(a)))
    owner = (lambda i: lambda m: nearest_leg(cs, add(cs[i], m, 1.0)) in (i - 1, i)) if OWN_CUT else (lambda i: None)
    us, vs, RS, TH, TLS = [], [], [], [], []
    for i in range(STATIONS):
        prev = us[-1] if us else u0
        u = unit(sub(prev, (dot(prev, Ts[i]) * Ts[i][0], dot(prev, Ts[i]) * Ts[i][1], dot(prev, Ts[i]) * Ts[i][2])))
        v = cross(Ts[i], u)
        r, th, tl = rays(slice_plane(P, cs[i], Ts[i], R, owner(i)), u, v)
        us.append(u), vs.append(v), RS.append(r), TH.append(th), TLS.append(tl)
    arc = open_arc(RS)
    ks = list(range(NRAY)) if arc is None else [(arc[0] + arc[1] + i) % NRAY for i in range(NRAY - arc[1])]
    rad = fill(RS, ks, arc is None)
    if rad is None or len(ks) < NSEC:
        return None
    step = 2 * math.pi / NRAY
    pt = lambda s, x: (rad[s][x] * math.cos(ks[x] * step), rad[s][x] * math.sin(ks[x] * step))
    keep = thin(len(ks), lambda i, j, l: max(seg_d2(pt(s, j), pt(s, i), pt(s, l)) for s in range(STATIONS)), NSEC, ends=arc is not None)
    secs = [[pt(s, x) for x in keep] for s in range(STATIONS)]
    X = [[add(add(cs[s], us[s], a), vs[s], b) for a, b in secs[s]] + [cs[s]] for s in range(STATIONS)]
    arcl = [0.0]
    for s in range(1, STATIONS):
        arcl.append(arcl[-1] + math.dist(cs[s], cs[s - 1]))

    def lose(i, j, l):
        w = (arcl[j] - arcl[i]) / max(arcl[l] - arcl[i], 1e-9)
        return max(math.dist(X[j][k], add(X[i][k], sub(X[l][k], X[i][k]), w)) for k in range(len(X[j])))

    st = thin(STATIONS, lose, 5, tol=0.0025)
    r5 = lambda p: [round(x, 5) for x in p]
    wall, layers = [], []
    for s in st:
        # the sheets nested along a ray, thickest first: the k-th layer's gauge is the mean over
        # the rays that cross steel of their k-th thickest sheet (0 where a ray crosses fewer;
        # sheets past the third counted in the third)
        hits = [sorted(TLS[s][k], reverse=True) for k in range(NRAY) if RS[s][k] is not None]
        lay = [sum((h[:LAYERS - 1] + [sum(h[LAYERS - 1:])])[j] if len(h) > j else 0.0 for h in hits) / len(hits) if hits else 0.0 for j in range(LAYERS)]
        layers.append([round(g, 6) for g in lay])
        if WALL == "area":
            # the station's steel as cut (each sheet's cut length times its gauge) over the
            # fitted outline's length, so the outline carries the cut's own steel
            per = sum(math.dist(secs[s][i], secs[s][i + 1]) for i in range(len(secs[s]) - 1))
            per += math.dist(secs[s][-1], secs[s][0]) if arc is None else 0.0
            area = sum(math.dist(p, q) * th for p, q, th in slice_plane(P, cs[s], Ts[s], R, owner(s)))
            wall.append(round(area / per, 5) if per > 0 else 0.0)
            continue
        hit = [TH[s][k] for k in range(NRAY) if RS[s][k] is not None]
        wall.append(round(sum(hit) / len(hit), 5) if hit else 0.0)
    out = dict(path=[r5(cs[s]) for s in st], u=[r5(us[s]) for s in st], v=[r5(vs[s]) for s in st],
               sections=[[r5(p) for p in secs[s]] for s in st], closed=arc is None, wall_m=wall, layers_m=layers)
    if arc is None and OPEN_AT:
        # FIT_OPEN_AT=1: where a closed member's sheets leave a side open at a station (the arc
        # of its outline no ray finds steel on, at least OPEN_LEAST of the way round), that
        # station's gap [first outline point, count]; the kit builds those stretches open
        gaps = []
        for s in st:
            miss = [RS[s][ks[x]] is None for x in keep]
            best, run = (0, 0), 0
            for i in range(2 * len(keep)):
                run = run + 1 if miss[i % len(keep)] else 0
                if min(run, len(keep) - 1) > best[1]:
                    best = ((i - run + 1) % len(keep), min(run, len(keep) - 1))
            gaps.append(list(best) if best[1] >= OPEN_LEAST * len(keep) else None)
        out["open_at"] = gaps
    if arc is not None:
        out["open_deg"] = [round(math.degrees(arc[0] * step), 1), round(math.degrees(((arc[0] + arc[1] - 1) % NRAY) * step), 1)]
    return out


def snap(a):
    """a car axis when the direction is within 10 degrees of one"""
    for ax in AXES:
        c = dot(a, ax)
        if abs(c) > math.cos(math.radians(10)):
            return tuple(math.copysign(1.0, c) * x for x in ax)
    return a


def panel_frame(P, centre):
    nrm, a = snap(P.axes[2]), snap(P.axes[0])
    a = unit(sub(a, (dot(a, nrm) * nrm[0], dot(a, nrm) * nrm[1], dot(a, nrm) * nrm[2])))
    if dot(nrm, sub(P.c0, centre)) < 0:
        nrm = (-nrm[0], -nrm[1], -nrm[2])
    return a, cross(nrm, a), nrm


def fit_panel(P, skin, centre):
    """the panel form of a piece"""
    a, b, nrm = panel_frame(P, centre)
    n, c0 = P.n, P.c0
    loc = {}
    for tr in P.tris:
        for o in tr[:3]:
            if o not in loc:
                q = (n[o] - c0[0], n[o + 1] - c0[1], n[o + 2] - c0[2])
                loc[o] = (dot(q, a), dot(q, b), dot(q, nrm))
    def grid_at(cellm, gmax):
        a0, a1 = min(q[0] for q in loc.values()), max(q[0] for q in loc.values())
        b0, b1 = min(q[1] for q in loc.values()), max(q[1] for q in loc.values())
        nu = max(2, min(gmax, round((a1 - a0) / cellm) + 1))
        nv = max(2, min(gmax, round((b1 - b0) / cellm) + 1))
        da, db = max(a1 - a0, 1e-6) / (nu - 1), max(b1 - b0, 1e-6) / (nv - 1)
        hits = {}
        for tr in P.tris:
            A, B, Cc = loc[tr[0]], loc[tr[1]], loc[tr[2]]
            den = (B[1] - Cc[1]) * (A[0] - Cc[0]) + (Cc[0] - B[0]) * (A[1] - Cc[1])
            if abs(den) < 1e-14:
                continue
            for i in range(math.ceil((min(A[0], B[0], Cc[0]) - a0) / da - 1e-9), math.floor((max(A[0], B[0], Cc[0]) - a0) / da + 1e-9) + 1):
                x = a0 + i * da
                for j in range(math.ceil((min(A[1], B[1], Cc[1]) - b0) / db - 1e-9), math.floor((max(A[1], B[1], Cc[1]) - b0) / db + 1e-9) + 1):
                    y = b0 + j * db
                    w0 = ((B[1] - Cc[1]) * (x - Cc[0]) + (Cc[0] - B[0]) * (y - Cc[1])) / den
                    w1 = ((Cc[1] - A[1]) * (x - Cc[0]) + (A[0] - Cc[0]) * (y - Cc[1])) / den
                    if w0 < -1e-6 or w1 < -1e-6 or w0 + w1 > 1 + 1e-6:
                        continue
                    h = w0 * A[2] + w1 * B[2] + (1 - w0 - w1) * Cc[2]
                    e = hits.get((i, j))
                    hits[(i, j)] = (h, h) if e is None else (min(e[0], h), max(e[1], h))
        grid = [[None] * nv for _ in range(nu)]
        for (i, j), (lo, hi) in hits.items():
            if 0 <= i < nu and 0 <= j < nv:
                grid[i][j] = (a0 + i * da, b0 + j * db, hi if skin or hi - lo > 0.04 else (lo + hi) / 2)
        # a point off the surface but within 0.6 of a cell of it sits on the nearest vertex (one point a vertex)
        cell = max(da, db)
        bins = {}
        for o, q in loc.items():
            bins.setdefault((int(q[0] // cell), int(q[1] // cell)), []).append(q)
        claim = {}
        for i in range(nu):
            for j in range(nv):
                if grid[i][j] is None:
                    x, y = a0 + i * da, b0 + j * db
                    near = [(math.hypot(q[0] - x, q[1] - y), q) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                            for q in bins.get((int(x // cell) + di, int(y // cell) + dj), ())]
                    near = [e for e in near if e[0] <= 0.6 * cell]
                    if near:
                        dmin = min(e[0] for e in near)
                        q = max((e[1] for e in near if e[0] <= dmin + 0.004), key=lambda q: q[2]) if skin else min(near)[1]
                        if q not in claim or dmin < claim[q][0]:
                            claim[q] = (dmin, i, j)
        for q, (_, i, j) in claim.items():
            grid[i][j] = q
        return a0, b0, nu, nv, da, db, grid

    a0, b0, nu, nv, da, db, grid = grid_at(CELL_M, GRID_MAX)
    to3 = lambda q: [round(c0[k] + q[0] * a[k] + q[1] * b[k] + q[2] * nrm[k], 5) for k in range(3)]
    # the outline: the boundary loop enclosing the most area in the panel's plane
    best, area = None, -1.0
    for l in G.loops(P.mesh, P.rs):
        pr = [(dot(sub(p, c0), a), dot(sub(p, c0), b)) for p in l]
        ar = abs(sum(pr[k][0] * pr[(k + 1) % len(pr)][1] - pr[(k + 1) % len(pr)][0] * pr[k][1] for k in range(len(pr)))) / 2
        if ar > area:
            best, area = l, ar
    outline, tol = [], 0.004
    while best:
        outline = G.simplify(best, tol)
        if len(outline) <= 200:
            break
        tol *= 1.5
    if len(outline) > 1 and outline[0] == outline[-1]:
        outline = outline[:-1]
    return dict(origin=to3((a0, b0, 0.0)), a=[round(x, 6) for x in a], b=[round(x, 6) for x in b], n=[round(x, 6) for x in nrm],
                nu=nu, nv=nv, da=round(da, 5), db=round(db, 5), surface="outer" if skin else "mid",
                grid=[[None if q is None else to3(q) for q in row] for row in grid], outline=[[round(x, 5) for x in p] for p in outline],
                **({"draw_grid": [[None if q is None else to3(q) for q in row] for row in grid_at(DRAW_CELL, int(3.0 / DRAW_CELL) + 1)[6]]} if DRAW_CELL and skin else {}))


def patches(P):
    """a pressed part split at its bends: its triangles grouped by the car axis their normal is
    nearest (six directions), each group cut into pieces that share corners; a patch under
    PATCH_SHARE of the part's area is left to its neighbours (the fit's residual counts it)"""
    n = P.n
    lab, area = [], []
    for a, b, c, _ in P.tris:
        u = (n[b] - n[a], n[b + 1] - n[a + 1], n[b + 2] - n[a + 2])
        v = (n[c] - n[a], n[c + 1] - n[a + 1], n[c + 2] - n[a + 2])
        w = cross(u, v)
        k = max(range(3), key=lambda i: abs(w[i]))
        lab.append(2 * k + (w[k] < 0))
        area.append(0.5 * math.sqrt(dot(w, w)))
    par = list(range(len(P.tris)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    first = {}
    for i, tr in enumerate(P.tris):
        for o in tr[:3]:
            j = first.setdefault((o, lab[i]), i)
            par[find(i)] = find(j)
    groups = {}
    for i in range(len(P.tris)):
        groups.setdefault(find(i), []).append(i)
    total = sum(area) or 1.0
    keep = [g for g in groups.values() if sum(area[i] for i in g) >= PATCH_SHARE * total]
    return [Piece(P.mesh, P.sheets, [P.tris[i] for i in g]) for g in sorted(keep, key=lambda g: -sum(area[i] for i in g))[:PATCH_MAX]]


def fit_panels(P, skin, centre):
    """the panels form: one panel per patch (`patches`)"""
    out = [fit_panel(q, skin, centre) for q in patches(P)]
    return dict(panels=out) if len(out) > 1 else None


def residual(f, P):
    """median and 95th percentile distance (mm) between the form and the piece's triangles, both directions"""
    m = G.form_mesh(f)
    rs = [(0, len(m.t) // 3)]
    if not rs[0][1]:
        return None
    fr = G.distances(G.samples(m, rs), [G.TriGrid(P.mesh, P.rs)])
    rf = G.distances(G.samples(P.mesh, P.rs), [G.TriGrid(m, rs)])
    return dict(fit_to_ref=[round(G.pct(fr, 0.5), 1), round(G.pct(fr, 0.95), 1)], ref_to_fit=[round(G.pct(rf, 0.5), 1), round(G.pct(rf, 0.95), 1)])


def long_axis(p, ratio=2.2):
    d = sorted(((p["box_hi_m"][k] - p["box_lo_m"][k], "xyz"[k]) for k in range(3)), reverse=True)
    return d[0][1] if d[0][0] >= ratio * d[1][0] else "p"


def pieces(cat, sheets):
    """(fitted pieces as sheet lists, heaviest first; the sheets left out)"""
    par = list(range(len(sheets)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    if cat in APART:
        # the large sheets stay apart; a small one (a bracket) joins the one large sheet nearest
        # it, so brackets do not chain the large ones back into one
        big = [i for i, p in enumerate(sheets) if p["mass_kg"] >= max(SMALL_SHARE * sum(q["mass_kg"] for q in sheets), SMALL_KG)] or [0]
        gap = lambda p, q: sum(max(0.0, p["box_lo_m"][k] - q["box_hi_m"][k], q["box_lo_m"][k] - p["box_hi_m"][k]) ** 2 for k in range(3))
        for i, p in enumerate(sheets):
            if i not in big:
                par[i] = min(big, key=lambda j: gap(p, sheets[j]))
    for i, p in enumerate(sheets):
        for j in range(i):
            q = sheets[j]
            if cat in BY_AXIS and long_axis(p) != long_axis(q) and not BRACKET_IDS & {p["id"], q["id"]} or cat in BY_LONGEST and long_axis(p, 1) != long_axis(q, 1) or cat in APART:
                continue
            if all(p["box_lo_m"][k] - 0.015 <= q["box_hi_m"][k] and q["box_lo_m"][k] - 0.015 <= p["box_hi_m"][k] for k in range(3)):
                par[find(i)] = find(j)
    groups = {}
    for i, p in enumerate(sheets):
        groups.setdefault(find(i), []).append(p)
    mass = lambda g: sum(p["mass_kg"] for p in g)
    gs = sorted(groups.values(), key=lambda g: -mass(g))
    total = mass(sheets)
    main = [g for g in gs if mass(g) >= max(SMALL_SHARE * total, SMALL_KG)] or gs[:1]
    return main, [p for g in gs if g not in main for p in g]


def fit_piece(job):
    """one piece fitted and scored (run in a forked worker: the car is shared)"""
    key, cat, side, sheets, extra = job
    car = CAR
    P = Piece(car.mesh, sheets)
    area = [(p.get("area_m2") or (p["mass_kg"] / (p["material"]["density"] * p["thickness_m"])), p["thickness_m"]) for p in sheets]
    ym = [(p["mass_kg"], p["material"]["yield_pa"]) for p in sheets if p["material"].get("yield_pa")]
    out = dict(catalog=cat, side=side, form=None,
               gauge_m=round(sum(a * t for a, t in area) / sum(a for a, _ in area), 6),
               yield_pa=round(sum(m * y for m, y in ym) / sum(m for m, _ in ym)) if ym else 0.0,
               **({"flow_pa": round(sum(m * f for m, f in fm) / sum(m for m, _ in fm))} if (fm := [(p["mass_kg"], p["material"]["flow_pa"]) for p in sheets if p["material"].get("flow_pa")]) and FLOW else {}),
               # the material's own density and modulus (mass-weighted): aluminium and plastic are
               # not steel, and a cover drawn at a generic plastic's density loses half its mass
               density_kg_m3=round(sum(p["mass_kg"] * p["material"]["density"] for p in sheets) / max(1e-9, sum(p["mass_kg"] for p in sheets)), 1),
               e_pa=round(sum(p["mass_kg"] * (p["material"].get("e_pa") or 0) for p in sheets) / max(1e-9, sum(p["mass_kg"] for p in sheets))),
               mass_kg=round(sum(p["mass_kg"] for p in sheets) + sum(p["mass_kg"] for p in extra), 4),
               added_kg=round(sum(p.get("added_mass_kg") or 0.0 for p in sheets + extra), 4),
               **({"added_at": [[round(c, 4) for c in p["centroid_m"]] + [round(p["added_mass_kg"], 4)] for p in sheets + extra
                                if (p.get("added_mass_kg") or 0.0) > 0.0 and p.get("centroid_m")]} if ADDED_AT else {}),
               sheets=len(sheets) + len(extra), dropped_sheets=len(extra), dropped_kg=round(sum(p["mass_kg"] for p in extra), 4),
               bbox=[[round(min(p["box_lo_m"][k] for p in sheets), 4) for k in range(3)],
                     [round(max(p["box_hi_m"][k] for p in sheets), 4) for k in range(3)]])
    e = sorted(P.ext, reverse=True)
    first = FORM.get(cat) or ("member" if e[0] >= 2.5 * e[1] and e[1] <= 0.4 and e[2] >= 0.2 * e[1] else "panel")
    centre = (0.0, car.L["y0"] + 0.45 * car.L["H"], car.L["zf"] - 0.5 * car.L["wb"])
    best = None
    forms = (first, "panel" if first == "member" else "member", "panels")
    if SKIN_SHEETS and (cat in SKIN or cat.startswith("bumper_cover")):
        forms = ("panel", "panels")
    for form in forms:
        axis = tuple(float(k == "xyz".index(long_axis(sheets[0], 1))) for k in range(3)) if cat in BY_LONGEST else None
        body = fit_member(P, axis) if form == "member" else fit_panel(P, cat in SKIN, centre) if form == "panel" else fit_panels(P, cat in SKIN, centre)
        if body is None:
            continue
        f = dict(out, form=form, **{form: body})
        res = residual(f, P)
        if res is None:
            continue
        f["residual_mm"] = [max(res["fit_to_ref"][0], res["ref_to_fit"][0]), max(res["fit_to_ref"][1], res["ref_to_fit"][1])]
        f["residual_detail_mm"] = res
        if BEST_FORM and best is not None and G.passes(*best["residual_mm"]):
            if G.passes(*f["residual_mm"]) and f["residual_mm"][0] < best["residual_mm"][0]:
                best = f
            continue
        if best is None or f["residual_mm"][1] < best["residual_mm"][1]:
            best = f
        if G.passes(*f["residual_mm"]) and not (BEST_FORM and f["residual_mm"][0] > BEST_FORM_MM) or (cat in FORM and form != "panels" and FORM[cat] == form):
            break
    if best is None:
        return key, None
    order = ["catalog", "side", "form", "gauge_m", "yield_pa", "flow_pa", "density_kg_m3", "e_pa", "mass_kg", "added_kg", "added_at", "sheets", "dropped_sheets", "dropped_kg", "bbox",
             "residual_mm", "residual_detail_mm", "member", "panel", "panels"]
    return key, {k: best[k] for k in order if k in best}


def mirrored(f):
    """a fit across the car's centre plane (x -> -x); a grid's columns reversed so its cells keep
    their facing"""
    def pt(q):
        return None if q is None else [round(-q[0], 5), q[1], q[2]]

    def panel(pn):
        out = dict(pn)
        for k in ("origin", "a", "b", "n"):
            if k in pn:
                out[k] = [-pn[k][0], pn[k][1], pn[k][2]]
        for k in ("grid", "draw_grid"):
            if k in pn:
                out[k] = [[pt(q) for q in reversed(row)] for row in pn[k]]
        if "outline" in pn:
            out["outline"] = [pt(q) for q in pn["outline"]]
        return out

    if f["form"] == "panel":
        return dict(f, panel=panel(f["panel"]))
    if f["form"] == "panels":
        return dict(f, panels=dict(f["panels"], panels=[panel(q) for q in f["panels"]["panels"]]))
    return None


def mirror_failing(parts, sheets_of, car):
    """`MIRROR_FORM`: each failing side of a pair whose other side passes, against the other's fit mirrored"""
    for key, f in list(parts.items()):
        cat, side, g = sheets_of[key]
        other = key[:-1] + {"l": "r", "r": "l"}.get(key[-1], "") if side in ("l", "r") and key.endswith(side) else None
        o = parts.get(other) if other else None
        if not o or G.passes(*f["residual_mm"]) or not G.passes(*o["residual_mm"]):
            continue
        m = mirrored(o)
        if m is None:
            continue
        P = Piece(car.mesh, g)
        res = residual(m, P)
        if res is None:
            continue
        rm = [max(res["fit_to_ref"][0], res["ref_to_fit"][0]), max(res["fit_to_ref"][1], res["ref_to_fit"][1])]
        print(f"  mirror form: {key} {f['form']} p95 {f['residual_mm'][1]} mm; {other}'s {o['form']} mirrored: median {rm[0]} p95 {rm[1]} mm", file=sys.stderr)
        if rm[1] < f["residual_mm"][1]:
            parts[key] = {k: (m[k] if k in ("form", "panel", "panels", "member") else f[k]) for k in f if k not in ("panel", "panels", "member")}
            parts[key].update({m["form"]: m[m["form"]]}, form=m["form"], residual_mm=rm, residual_detail_mm=res)
            order = ["catalog", "side", "form", "gauge_m", "yield_pa", "flow_pa", "density_kg_m3", "e_pa", "mass_kg", "added_kg", "added_at", "sheets", "dropped_sheets", "dropped_kg", "bbox",
                     "residual_mm", "residual_detail_mm", "member", "panel", "panels"]
            parts[key] = {k: parts[key][k] for k in order if k in parts[key]}


CAR = None  # what the forked workers read


def main():
    global CAR
    t0 = time.time()
    a = sys.argv[1:]
    global WALL
    if "--wall" in a:
        i = a.index("--wall")
        WALL = a[i + 1]
        del a[i:i + 2]
    # --form CAT=FORM: fix a catalog part's form for this run (as `FORM` does), e.g. tunnel=member
    while "--form" in a:
        i = a.index("--form")
        cat, form = a[i + 1].split("=", 1)
        FORM[cat] = form
        del a[i:i + 2]
    want = []
    while "--part" in a:
        i = a.index("--part")
        want.append(a[i + 1])
        del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    CAR = car = G.Car(a[0])
    if CROSS_BRACKETS:
        rehome_brackets(car)
    jobs = []
    for gkey in sorted(car.groups):
        cat, side = car.cat_of[gkey]
        if (want and not any(gkey.startswith(w) for w in want)) or cat in AS_BLOCK:
            continue
        main_, extra = pieces(cat, car.groups[gkey])
        for i, g in enumerate(main_):
            jobs.append((gkey if i == 0 else f"{gkey}_{i + 1}", cat, side, g, extra if i == 0 else []))
    jobs.sort(key=lambda j: -sum(p["tri_count"] for p in j[3]))
    try:
        with multiprocessing.get_context("fork").Pool(min(8, os.cpu_count() or 1)) as pool:
            res = pool.map(fit_piece, jobs, 1)
    except ValueError:
        res = [fit_piece(j) for j in jobs]
    parts = {k: f for k, f in sorted(res) if f}
    if MIRROR_FORM:
        mirror_failing(parts, {key: (cat, side, g) for key, cat, side, g, _ in jobs}, car)
    # a skin part's measured partners: the catalog parts its sheets are joined to (the kit
    # holds it only to those; a cover bracketed to the beam behind it hung off in a crash)
    cat_of_id = {p["id"]: car.cat_of[g][0] for g, ps in car.groups.items() for p in ps}
    for key, cat, side, g, extra in jobs:
        if cat.startswith("bumper_cover") and key in parts:  # (panes: not yet measured with it)
            ids = {p["id"] for p in g + extra}
            got = {cat_of_id.get(j["b"] if j["a"] in ids else j["a"]) for j in car.m.get("joins", []) if (j["a"] in ids) != (j["b"] in ids)}
            got = sorted(c for c in got if c and c != cat)
            if got:  # (none measured: the kit's own rule holds it)
                parts[key]["fastened_to"] = got
    L = car.L
    doc = dict(format=1, frame={k: round(L[k], 5) for k in ("zf", "wb", "y0", "H")}, layout=fit_layout.layout(car), parts=parts)
    os.makedirs(os.path.dirname(os.path.abspath(a[1])), exist_ok=True)
    json.dump(doc, open(a[1], "w"), separators=(",", ":"))
    ok = sum(G.passes(*f["residual_mm"]) for f in parts.values())
    for k, f in sorted(parts.items(), key=lambda kv: -kv[1]["residual_mm"][1]):
        print(f"  {k:32} {f['form']:6} median {f['residual_mm'][0]:6.1f}  p95 {f['residual_mm'][1]:6.1f} mm  "
              f"{f['sheets']:3} sheets ({f['dropped_sheets']} left out)  {'pass' if G.passes(*f['residual_mm']) else 'FAIL'}")
    failed = [k for k, f in res if not f]
    print(f"{len(parts)} pieces fitted ({sum(f['form'] == 'member' for f in parts.values())} members, "
          f"{sum(f['form'] == 'panel' for f in parts.values())} panels), {ok} inside the bars on their own sheets"
          + (f"; not fitted: {', '.join(failed)}" if failed else "") + f"; layout points: {len(doc['layout'])}; {time.time() - t0:.1f} s -> {a[1]}")


if __name__ == "__main__":
    main()
