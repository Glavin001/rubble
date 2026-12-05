#!/usr/bin/env python3
"""What a measured car carries that is not its body: its lumps, the mass that rides, its wheels.

    python3 -I tools/vehicle-kit/fit_lumps.py REF_SUMMARY OUT.json [GROUPS.json]

GROUPS.json: the reduction's groups of the reference (`fe_convert REF_SUMMARY --out DIR
--coarse-only --groups GROUPS.json`); a block's mounts are then where its parts that the
reduction holds in a lump meet anything outside it.

Companion to `fit.py` (which fits the body, closures and skin). Reads a neutral summary and
writes, for the kit's `kit_fit` assembly:

- `blocks`: each group of heavy parts that is rigid in a crash (the powertrain, the fuel
  tank, the front and rear subframes, the steering) as one block: its mass, its extent, its
  mass centre, `half` (the half sizes of the uniform box with the group's own second moments), and its mounts, the places where the group's parts are fastened to the body (at most eight: its join points clustered into bolt places, as the reduction clusters them) (from the summary's own joins; a group with no mount on the body rides instead);
- `rides`: the mass that has no strength of its own and rides on the body where it is
  (seats, interior, trim, fluids, the exhaust): per cell of `RIDE_CELL`, from the summary's
  nodes, its mass, box and mass centre. A seat written
  as a block becomes a rigid box on the tunnel (lessons 30.10), so a seat rides;
- `closures` (with GROUPS.json): each closure's hinges and latch where the measured car has
  them (`closures`), and each bumper cover's bolt places (`covers`, `cover_bolts`);
- `axles`: each axle's wheel mass (tyre and rim) and hub mass (brakes, knuckle, half the
  suspension), per wheel.

The groups are `part_classify.py`'s `other_*` groups. Every part's mass is counted once;
the totals and what was left out are printed. Standard library only; the output is local.
"""
import array
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402
import kit_geom as G  # noqa: E402

RIGID = {"other_powertrain", "other_fuel", "other_subframe_front", "other_subframe_rear", "other_steering"}
AS_BLOCK = set() if os.environ.get("SUBFRAME_PART") == "1" else {"subframe_front"}  # (SUBFRAME_PART: fit.py's) catalog body parts fitted as blocks (bolted on, not welded in; fit.py leaves them out)
# the exhaust rides: a pipe on rubber hangers, not rigid (as one block it was a rigid strut 3.5 m
# long under the floor, sized by its mass spread, and its mounts took the front's work)
RIDES = {"other_seats", "other_interior", "other_trim", "other_unnamed", "other_brackets", "other_exhaust"}
GEAR = {"other_wheels_brakes", "other_suspension"}
MOUNTS = 8  # at most this many bolt places a block, as the reduction keeps
# m: join points this close are one bolt place (the reduction's lump cluster radius, its
# FE_MOUNT_CLUSTER_M when set)
BOLT_R = float(os.environ.get("FE_MOUNT_CLUSTER_M", "0.15"))
RIDE_CELL = float(os.environ.get("RIDE_CELL", "0.5"))  # m: riding mass is written per cell of this size, where the summary's nodes carry it (RIDE_CELL=... to try another)
# LUMP_FRAME=1 (off by default; needs GROUPS.json): a block's box is the reduction's frame of
# the measured lump (`fe_import::mass::lump_frame`) of the group's parts in its heaviest lump:
# about their mass centre, each half size the larger of half their nodes' 2-98 % mass extent
# and their spread. The group's mass and mounts are kept. The uniform box of the whole
# group's second moments (the battery in it, which the reduction makes a lump of its own) was
# 150 mm wider than the measured car's engine and centred 50 mm to the other side, so its
# stop met the other hinge pillar. (Splitting the battery off as its own block left the
# engine on one mount: its others are on subframe brackets, and blocks are not fastened to
# each other.)
LUMP_FRAME = os.environ.get("LUMP_FRAME") == "1"
# LUMP_SPLIT=1 (off by default; needs GROUPS.json): a rigid group splits where the reduction
# holds part of it as a lump of its own (the battery, on its own tray), and a block is mounted
# where its own measured lump's parts are joined: to the body, and to another lump's brackets
# (the engine on the subframe's), those joined at the body's nearest point. Without it the
# powertrain carried the battery and was bolted at the battery tray's welds, 14 beams to the
# body on one side where the measured car's engine has 2, and none on the subframe's places
LUMP_SPLIT = os.environ.get("LUMP_SPLIT") in ("1", "alone")
# LUMP_SPLIT=alone: only what splits off (the battery) is mounted by its own lump's joins; the
# heaviest unit (the powertrain) keeps the group's mounts as without the split. The whole split
# also moved the engine onto the subframe's places (48-49 of 67); this keeps the battery's own
# two mounts to the body apart from that, where the powertrain carried it and was bolted to the
# body at the battery tray's welds
SPLIT_ALONE = os.environ.get("LUMP_SPLIT") == "alone"
# SEAT_LUMPS=1 (off by default; needs GROUPS.json): a seat's parts that the reference's own
# reduction holds in a lump (a front seat's base and floor brackets, welded into one compact heavy
# group; its cushion on them) are a block of the twin's, one per measured lump, mounted where that
# lump's parts are joined; the rest of the seat rides. Riding, the subcompact twin had nothing
# between its door and its tunnel above the floor, where its reference's front seats carry about
# 240 kN across the cabin in a side pole, and its floor folded down under the pole (224 mm
# against 31). (A seat written as one tall rigid block with 29 mounts up to the pillar turned and
# pushed the tunnel down, lessons 30.10: these keep the measured lump's own box and joins.)
SEAT_LUMPS = os.environ.get("SEAT_LUMPS") == "1"
# SEAT_OWN=1 (off by default; with SEAT_LUMPS): a part the reduction's groups list in more than
# one lump (the seat cover's massless null shell, listed in both front seats' lumps and tied to
# the rear seat and both headrests) is neither seat's: it rides, and neither block is mounted
# through its joins. Counted as each seat's own, it gave both front seats the same 8 mounts, at
# the headrests and the rear seat, snapped up to 495 mm onto the B-pillars, and one seat block a
# box the cabin's width: 17 beams across the cabin 0.55 m off centre (363 kN) where the
# reference has one (12 kN), and both side poles were stiffer (80 km/h: 61 g against 35).
SEAT_OWN = os.environ.get("SEAT_OWN") == "1"
# CARRIED=1 (off by default; needs GROUPS.json): the riding parts the reduction holds in a
# plastic skin part's group (a front cover's foam absorber, headlights, brackets: 8.9 kg on
# a 5.2 kg cover) are written as that part's `carried` mass, not as rides on the nearest
# metal. On the body they left the twin's cover nodes light, and the spring each beam may
# have at 2 kHz is set by its lighter node: the cover was softer and came apart in flaps
CARRIED = os.environ.get("CARRIED") in ("1", "parts")
# CARRIED=parts: each of those parts is written at its own box (`cover_parts`), and the kit
# makes it a plastic box bonded to the cover, as the measured group holds it. Spread over the
# cover as mass, the foam and lamps gave the reduction nothing there: it placed the cover's
# fill nodes by the cover's own shape (its lower sides, far back) where the measured car's
# stand at the foam's ends and the cover's lower front edge
CARRIED_PARTS = os.environ.get("CARRIED") == "parts"
# LUMP_ON_LUMP=1 (off by default; needs GROUPS.json): a block fastened to another block in the
# measured car (the engine on the front subframe's mount brackets: 21 mount beams there, 14 on
# the body) is written with those places (`on`), and the kit mounts it there through a bracket.
# Without it the twin's engine hung on the body alone, the subframe went down and back under it
# in the wall, the front dived and the roof sagged, where the measured car's subframe and the
# engine's rear rise and lift the floor's front
LUMP_ON_LUMP = os.environ.get("LUMP_ON_LUMP") == "1"
# LUMP_VIA=1 (off by default): a mount on a bracket the twin does not build (`snap`) also says
# where that bracket is fastened to built body steel (`via`, by mount index), and the kit builds
# the bracket from the mount to there. Snapped to the nearest body point instead, the battery's
# top mount (on a bracket hung from the upper tie bar) moved 18 cm onto the upper rail: a node
# the measured car does not have, whose chord to the rail's rear took a share of the rail steel
# the measured car gives the strut tower's diagonal (37-56 kN against 166), and in the offset
# the tower, and the wheel hung on it, went back four times as far
LUMP_VIA = os.environ.get("LUMP_VIA") == "1"
# LUMP_SNAP_MIXED=1 (off by default): a bolt place whose join points are partly on steel the
# twin builds and partly on brackets it does not (a rear subframe on a welded suspension frame's
# brackets and the floor) is snapped too: joined at the twin's nearest body point and noted with
# its distance. Off, such a place keeps its measured spot, the average of both, which one
# reference puts 98 mm off its floor, and the kit refuses it (the body is not where the mount is).
SNAP_MIXED = os.environ.get("LUMP_SNAP_MIXED") == "1"
# LUMP_GROUP_JOINS=1 (off by default): a block whose measured lump meets no body steel (a
# steering rack, bolted to the front subframe, its column to the dash) is fastened where its
# whole group meets the body (`mounts`) and the other blocks (`on`), as the measured car's is.
# Without it the rack took its box's four lower corners, snapped to the body nearest them: two
# a side 0.13 m apart along the car, which the reduction bolts as one place each side (two
# fastenings where the measured car's reduction has four), on the sills 18-31 cm away.
# LUMP_GROUP_JOINS=steering,... does so for the named blocks only (the fuel tank by its straps'
# places doubled the first twin's 32 km/h pole door on two layouts of four: not adopted). A
# named block is fastened so even when its lump meets some body steel (the front subframe: its
# lump meets the body through four trim brackets, its group the body at eight bolt places)
_GJ = os.environ.get("LUMP_GROUP_JOINS", "")
LUMP_GROUP_JOINS = _GJ == "1" or bool(_GJ and _GJ != "0")
GROUP_JOINS_ONLY = set() if _GJ in ("", "0", "1") else set(_GJ.split(","))
# LUMP_LOOSE_RIDES=steering,... (off by default): in the named rigid groups, the parts the measured
# car's own reduction leaves out of its lumps ride as mass at their places, and the block is
# the lumped parts alone. The steering group is the rack (lumped, on the subframe) and the
# column and wheel (not lumped: the measured car's reduction carries them as mass at the dash).
# As one block the column's dash mounts were joined to the rack's only nodes, its outer ends
# beside the front wheels: six 12 kN mounts tied each rack end to the dash and the hinge
# pillar, took the node the measured rack bears on, and moved its push-only stop onto the
# hinge pillar's foot (202 kN), which the rack, driven back, pushed 190-200 mm in the 80 offset.
LOOSE_RIDES = set(filter(None, os.environ.get("LUMP_LOOSE_RIDES", "").split(",")))
EXTENT_Q = (0.02, 0.98)  # the reduction's (`fe_import::mass::EXTENT_Q`)
LUMP_HALF = 0.07  # m: the reduction's least lump half size (`fe_import::nodes::LUMP_HALF`)


def whole(p):
    return (p.get("mass_kg") or 0.0) + (p.get("added_mass_kg") or 0.0)


def group(p, L):
    """the group of one part: a catalog body part ("body"), an other_* group, or None (left out)"""
    if not p.get("box_lo_m") or whole(p) <= 0 or p["kind"] == "empty":
        return None
    mt = p.get("material") or {}
    if p["name"].lower() == "wall":
        return None  # the barrier, not the car
    # a NULL shell has no strength but its mass is the car's (an engine's contact surface
    # carries part of the engine's mass): it is counted with the group it lies in
    q = dict(p, thickness_m=p.get("thickness_m") or 0.0)
    f = C.Feat(q, L)
    if C.steel(p):
        g = C.classify(f)
        if g in AS_BLOCK:
            return "other_" + g
        return g if g.startswith("other_") else "body"
    if 2200 < (mt.get("density") or 0) < 2800 and (mt.get("e_pa") or 0) > 5e10 and p["kind"] == "shell":
        return "glass"
    # the outer skin that is not steel (bumper covers) is fit.py's, with its own mass: counted
    # here too as riding trim, it was carried twice
    if p.get("tri_count") and p.get("box_lo_m") and p.get("centroid_m") and G.skin_class(p, L):
        return "skin"
    g = C.classify(f)
    if g == "other_test_equipment":
        return None
    return g if g.startswith("other_") else "other_trim"


def bolts(points, n, r=BOLT_R):
    """the places a group is fastened: its join points clustered within r (greedy, in order,
    largest clusters first; at most n), as the reduction clusters a summary's joins into
    mount sites. One bolt is many FE join points; written as single points, the eight most
    spread out of them made eight sites where the measured car has five, and the subframe's
    mounts took 53 kJ of the offset crash against the measured car's 29 (its rails 16 against 29)"""
    cl = []
    for p in points:
        c = next((c for c in cl if math.dist(c[1], p) <= r), None)
        if c:
            c[0].append(p)
            c[1] = [sum(q[k] for q in c[0]) / len(c[0]) for k in range(3)]
        else:
            cl.append([[p], list(p)])
    cl.sort(key=lambda c: -len(c[0]))
    return [c[0] for c in cl[:n]]


VIA_REACH = 0.5  # m: a bracket's reach; a "bracket" fastened further away is a frame, not a bracket


def via(m, cl, snap, held, body_ids):
    """LUMP_VIA: for each snapped mount (its cluster of join points in `cl`), where the brackets
    holding it are fastened to the car's structure (`body_ids`: steel in no lump, the upper tie
    bar's too): their join points there, clustered as bolts, the largest cluster's centre `at`,
    with the brackets' own steel (`gauge_m`, `area_m2`: area-weighted gauge, summed area). A
    bracket with none, or reaching past VIA_REACH, is left out: the mount snaps"""
    out = {}
    byid = {p["id"]: p for p in m["parts"]}
    for i in snap:
        parts = set().union(*(held.get(tuple(q), set()) for q in cl[i]))
        pts = []
        for j in m.get("joins", []):
            a, b = j.get("a"), j.get("b")
            if (a in parts and b in body_ids - parts) or (b in parts and a in body_ids - parts):
                pts += [list(map(float, x)) for x in j.get("points_m") or []]
        if not pts:
            continue
        c = bolts(pts, 1)[0]
        at = [sum(q[k] for q in c) / len(c) for k in range(3)]
        mount = [sum(q[k] for q in cl[i]) / len(cl[i]) for k in range(3)]
        area = sum(byid[p].get("area_m2") or 0.0 for p in parts)
        if math.dist(at, mount) <= VIA_REACH and area > 0:
            gauge = sum((byid[p].get("area_m2") or 0.0) * byid[p]["thickness_m"] for p in parts) / area
            out[str(i)] = dict(at=[round(v, 4) for v in at], gauge_m=round(gauge, 6), area_m2=round(area, 5))
    return out


def on_lumps(m, res, cores):
    """LUMP_ON_LUMP: each block's places on another block (the summary's joins between their
    measured lumps' parts, clustered into bolts as `bolts` does), as `on`: [{block, points}]"""
    of = {i: n for n, c in cores for i in c}
    for b in res["blocks"]:
        core = next((c for n, c in cores if n == b["name"]), set())
        at = {}
        for j in m.get("joins", []):
            a, c = j.get("a"), j.get("b")
            other = c if a in core else a if c in core else None
            if other in of and of[other] != b["name"] and b["mass_kg"] >= next(x["mass_kg"] for x in res["blocks"] if x["name"] == of[other]):
                # (the heavier block is mounted on the lighter: the engine on its subframe)
                at.setdefault(of[other], []).extend(list(map(float, x)) for x in j.get("points_m") or [])
        on = [dict(block=k, points=[[round(sum(q[i] for q in cl) / len(cl), 4) for i in range(3)] for cl in bolts(v, MOUNTS)]) for k, v in sorted(at.items())]
        if on:
            b["on"] = on


def group_mounts(m, res, g, name, ps, gid, body_ids, shape, carried=True):
    """LUMP_GROUP_JOINS: a block fastened where its whole group meets the body (`mounts`, bolt
    places; on steel the twin does not build, `snap`) and the other rigid groups (`on`, by the
    block each group is written as; only when `carried`: a block its own lump fastens to the
    body is not carried by the blocks it holds): whether it found any"""
    mine = {p["id"] for p in ps}
    body, on = [], {}
    built = {}
    for j in m.get("joins", []):
        a, b = j.get("a"), j.get("b")
        other = b if a in mine else a if b in mine else None
        if other is None or other in mine:
            continue
        xs = [list(map(float, x)) for x in j.get("points_m") or []]
        if other in body_ids:
            body.extend(xs)
            for x in xs:
                built[tuple(x)] = True
        elif carried and gid.get(other) in RIGID and gid.get(other) != g:
            on.setdefault(gid[other][len("other_"):], []).extend(xs)
    if not body and not on:
        return False
    cl = bolts(body, MOUNTS) if body else []
    mounts = [[round(sum(q[k] for q in c) / len(c), 4) for k in range(3)] for c in cl]
    blk = dict(name=name, group=g, mounts=mounts, snap=[], **shape)
    places = [dict(block=k, points=[[round(sum(q[i] for q in c) / len(c), 4) for i in range(3)] for c in bolts(v, MOUNTS)]) for k, v in sorted(on.items())]
    if places:
        blk["on"] = places
    res["blocks"].append(blk)
    return True


def box(ps):
    lo = [min(p["box_lo_m"][k] for p in ps) for k in range(3)]
    hi = [max(p["box_hi_m"][k] for p in ps) for k in range(3)]
    m = sum(whole(p) for p in ps)
    cg = [sum(whole(p) * p["centroid_m"][k] for p in ps) / max(m, 1e-12) for k in range(3)]
    # the box of uniform mass with the group's own second moments about its mass centre (each
    # part's spread: its centroid's offset and its own box, as a uniform box): half = sqrt(3 var).
    # The group's extent reaches whatever light part lies furthest (a coolant line); a rigid
    # block that long meets a wall before the engine would.
    var = [sum(whole(p) * ((p["centroid_m"][k] - cg[k]) ** 2 + (p["box_hi_m"][k] - p["box_lo_m"][k]) ** 2 / 12) for p in ps) / max(m, 1e-12) for k in range(3)]
    half = [math.sqrt(3 * v) for v in var]
    return dict(mass_kg=round(m, 3), lo=[round(v, 4) for v in lo], hi=[round(v, 4) for v in hi], cg=[round(v, 4) for v in cg],
                half=[round(v, 4) for v in half])


def framed(ref, ps):
    """`box(ps)` with `cg` and `half` the reduction's frame of these parts' nodes (LUMP_FRAME)"""
    b = box(ps)
    raw = array.array("f")
    with open(os.path.join(ref, "nodes.f32"), "rb") as f:
        raw.frombytes(f.read())
    pts = [((raw[4 * i], raw[4 * i + 1], raw[4 * i + 2]), raw[4 * i + 3]) for p in ps
           for i in range(p.get("node_start", 0), p.get("node_start", 0) + p.get("node_count", 0)) if raw[4 * i + 3] > 0]
    m = sum(w for _, w in pts)
    if m <= 0:
        return b
    c = [sum(x[k] * w for x, w in pts) / m for k in range(3)]
    half = []
    for k in range(3):
        sd = math.sqrt(sum(w * (x[k] - c[k]) ** 2 for x, w in pts) / m)
        v = sorted((x[k], w) for x, w in pts)
        q = []
        for f in EXTENT_Q:
            acc, at = 0.0, v[-1][0]
            for x, w in v:
                acc += w
                if acc >= f * m:
                    at = x
                    break
            q.append(at)
        half.append(round(max(0.5 * (q[1] - q[0]), sd, LUMP_HALF), 4))
    return dict(b, cg=[round(v, 4) for v in c], half=half)


def split_lumps(ps, lump_of, alone):
    """a rigid group's parts by the reduction's lump each lies in (LUMP_SPLIT): [(lump, parts)],
    the heaviest first. Only a lump no other rigid group has a part of (the battery) splits
    off; every other part goes with the heaviest, whose lump it reports"""
    parts = {}
    for p in ps:
        parts.setdefault(lump_of.get(p["name"]) if lump_of.get(p["name"]) in alone else None, []).append(p)
    loose = parts.pop(None, [])
    out = sorted(parts.items(), key=lambda kv: -sum(map(whole, kv[1])))
    if not out:
        return [(None, loose)]
    out[0] = (out[0][0], out[0][1] + loose)
    return out


def rides(ref, parts):
    """the riding mass where the summary's own nodes carry it: one ride per RIDE_CELL cell (its
    mass, the box of its nodes, its mass centre). A group written as one box at its mass centre
    put the trim of the whole car (carpet, headliner, door trims) in one cube mid-cabin, and the
    reduction hung 15 kg of it on the windscreen header's node, the nearest to that cube's top"""
    raw = array.array("f")
    with open(os.path.join(ref, "nodes.f32"), "rb") as f:
        raw.frombytes(f.read())
    cells = {}
    for p in parts:
        n0, n = p.get("node_start", 0), p.get("node_count", 0)
        if not n:
            continue
        own = sum(raw[4 * i + 3] for i in range(n0, n0 + n))
        scale = whole(p) / own if own > 0 else 0.0
        for i in range(n0, n0 + n):
            x = (raw[4 * i], raw[4 * i + 1], raw[4 * i + 2])
            w = raw[4 * i + 3] * scale if own > 0 else whole(p) / n
            c = cells.setdefault(tuple(math.floor(v / RIDE_CELL) for v in x), [0.0, [0.0] * 3, list(x), list(x)])
            c[0] += w
            for k in range(3):
                c[1][k] += w * x[k]
                c[2][k] = min(c[2][k], x[k])
                c[3][k] = max(c[3][k], x[k])
    out = []
    for key, (w, s, lo, hi) in sorted(cells.items()):
        if w <= 0:
            continue
        out.append(dict(group="other_ride_" + "_".join(str(v) for v in key), mass_kg=round(w, 4), lo=[round(v, 4) for v in lo],
                        hi=[round(v, 4) for v in hi], cg=[round(v / w, 4) for v in s]))
    return out


# the reduction's closure groups and the kit's closure keys (catalog closure, side)
CLOSURES = {"door_FL": "door_front_l", "door_FR": "door_front_r", "door_RL": "door_rear_l", "door_RR": "door_rear_r", "hood": "hood_c", "trunk": "trunk_c"}


def closures(m, groups):
    """each closure's hinges and latch where the measured car has them: its join points to the
    body, split as the reduction splits them (a door's hinge edge is its front half, its two
    hinges the upper and lower of it, its latch the mean of the rest; a hood hinges at its rear
    and a lid at its front, split across the car)"""
    body = set(groups.get("body", []))
    out = {}
    for g, key in CLOSURES.items():
        mine = set(groups.get(g, []))
        ps = [p for p in m["parts"] if p["name"] in mine and p.get("box_lo_m")]
        if not ps:
            continue
        ids = {p["id"] for p in ps}
        bid = {p["id"] for p in m["parts"] if p["name"] in body}
        pts = [list(map(float, x)) for j in m.get("joins", []) if (j.get("a") in ids and j.get("b") in bid) or (j.get("b") in ids and j.get("a") in bid) for x in j.get("points_m") or []]
        if not pts:
            continue
        lo = [min(p["box_lo_m"][k] for p in ps) for k in range(3)]
        hi = [max(p["box_hi_m"][k] for p in ps) for k in range(3)]
        mid = [(a + b) / 2 for a, b in zip(lo, hi)]
        ext = [b - a for a, b in zip(lo, hi)]
        ax, high, split = (2, True, 1) if g.startswith("door") else (2, False, 0) if g == "hood" else (2, True, 0) if ext[2] >= ext[1] else (1, True, 0)
        hinge = [q for q in pts if (q[ax] > mid[ax]) == high]
        latch = [q for q in pts if (q[ax] > mid[ax]) != high]
        mean = lambda v: [round(sum(q[k] for q in v) / len(v), 4) for k in range(3)]
        hs = [mean(v) for v in ([q for q in hinge if q[split] >= mid[split]], [q for q in hinge if q[split] < mid[split]]) if v]
        out[key] = dict(hinges=hs, latch=mean(latch) if latch else None)
    return out


COVERS = {"bumper_F": "bumper_cover_front_c", "bumper_R": "bumper_cover_rear_c"}


def cover_bolts(m, groups):
    """each bumper's bolt and clip places where the measured car has them: its group's join
    points to the body clustered within 0.2 m, as the reduction makes a bumper's bolts (the
    group holds what the reduction holds with the cover: its brackets, foam, lamps)"""
    bid = {p["id"] for p in m["parts"] if p["name"] in set(groups.get("body", []))}
    out = {}
    for g, key in COVERS.items():
        ids = {p["id"] for p in m["parts"] if p["name"] in set(groups.get(g, []))}
        pts = [list(map(float, x)) for j in m.get("joins", []) if (j.get("a") in ids and j.get("b") in bid) or (j.get("b") in ids and j.get("a") in bid) for x in j.get("points_m") or []]
        if pts:
            out[key] = [[round(sum(q[k] for q in c) / len(c), 4) for k in range(3)] for c in bolts(pts, MOUNTS, 0.2)]
    return out


def main():
    ref, out = sys.argv[1], sys.argv[2]
    m = json.load(open(os.path.join(ref, "model.json")))
    L = C.layout(m)
    by = {}
    gid = {}
    for p in m["parts"]:
        g = group(p, L)
        gid[p["id"]] = g
        if g:
            by.setdefault(g, []).append(p)
    body_ids = {i for i, g in gid.items() if g == "body"}
    # the reduction's own lumps (`fe_convert --groups`), when given: a block is fastened where
    # the parts the reduction holds in a lump meet anything outside it. The brackets welded to
    # the body that a subframe is bolted to are body there; counted as the subframe's, their
    # welds to the body (radiator corners, firewall supports) were three more mount pairs
    in_lump, in_body, lump_of, shared = set(), set(), {}, set()
    if len(sys.argv) > 3:
        for name, ps in json.load(open(sys.argv[3])).items():
            if name == "engine" or name.startswith("lump_") or name.startswith("subframe"):
                shared |= in_lump & set(ps)
                in_lump |= set(ps)
                lump_of.update((q, name) for q in ps)
            elif name == "body":
                in_body |= set(ps)
    seat_units = set()
    if SEAT_LUMPS:
        for p in list(by.get("other_seats", [])):
            lp = lump_of.get(p["name"])
            if lp and not (SEAT_OWN and p["name"] in shared):
                g = "other_seat_" + lp.removeprefix("lump_")
                by.setdefault(g, []).append(p)
                by["other_seats"].remove(p)
                seat_units.add(g)
    res = dict(format=1, blocks=[], rides=[], axles=[])
    if len(sys.argv) > 3:
        res["closures"] = closures(m, json.load(open(sys.argv[3])))
        res["covers"] = cover_bolts(m, json.load(open(sys.argv[3])))
    rides_too = []
    cores = []  # (block, its parts' ids the measured lump holds), for LUMP_ON_LUMP
    units = [(g, None, by[g]) for g in sorted(RIGID & set(by))]
    seat_rows = [(g, None, by[g]) for g in sorted(seat_units)]
    if LUMP_SPLIT:
        rigid_of = {p["name"]: g for g in RIGID & set(by) for p in by[g]}
        alone = {lp for lp in set(lump_of.values()) if len({rigid_of[q] for q, x in lump_of.items() if x == lp and q in rigid_of}) == 1}
        units = [(g, lp, ps) for g, _, gp in units for lp, ps in split_lumps(gp, lump_of, alone)]
    units += seat_rows  # (SEAT_LUMPS: each its own group, mounted by its own measured lump's joins)
    loose = []  # LUMP_LOOSE_RIDES: the named groups' parts outside the measured lumps
    if LOOSE_RIDES:
        kept = []
        for g, own, ps in units:
            if g[len("other_"):] in LOOSE_RIDES and any(lump_of.get(p["name"]) for p in ps):
                loose += [p for p in ps if not lump_of.get(p["name"])]
                ps = [p for p in ps if lump_of.get(p["name"])]
            kept.append((g, own, ps))
        units = kept
    split_head = {}  # each group's heaviest unit, which keeps the group's name
    for g, _, ps in units:
        split_head.setdefault(g, ps)
    for g, own, ps in units:
        # LUMP_FRAME: the box the reduction frames the measured lump with (its heaviest lump's
        # parts in this group), the group's mass and mounts kept
        heads = {}
        for p in ps:
            if lump_of.get(p["name"]):
                heads.setdefault(lump_of[p["name"]], []).append(p)
        head = max(heads.values(), key=lambda v: sum(map(whole, v)), default=ps)
        # (the whole measured lump, its parts the twin fits elsewhere too: an engine mount's
        # tube fitted as body left the box 40 mm shorter along the car than the measured one)
        if heads:
            lump = lump_of[head[0]["name"]]
            head = [p for p in m["parts"] if lump_of.get(p["name"]) == lump and p.get("node_count")]
        shape = dict(box(ps), **{k: v for k, v in framed(ref, head).items() if k in ("cg", "half")}) if LUMP_FRAME else box(ps)
        name = own.removeprefix("lump_") if own and ps is not split_head.get(g) else g[len("other_"):]
        pts = []
        mine = {p["id"] for p in ps}
        core = {p["id"] for p in ps if p["name"] in in_lump and not (SEAT_OWN and p["name"] in shared)} or mine
        outside = body_ids | {p["id"] for p in m["parts"] if p["name"] in in_body}
        if LUMP_SPLIT and own and not (SPLIT_ALONE and ps is split_head.get(g)):
            # its own measured lump's parts are what is mounted; a join of them to another
            # lump (the engine on the subframe's brackets) is a mount on steel the twin does
            # not build as body: the kit joins it at its body's nearest point (`snap`)
            core = {p["id"] for p in ps if lump_of.get(p["name"]) == own} or mine
            outside = outside | {p["id"] for p in m["parts"] if lump_of.get(p["name"]) not in (None, own)}
        built = {}  # a join point: whether the body steel there is steel the twin builds
        held = {}  # a join point: the parts it joins the lump to
        for j in m.get("joins", []):
            a, b = j.get("a"), j.get("b")
            other = b if a in core else a if b in core else None
            if other in outside:
                for x in j.get("points_m") or []:
                    pts.append(list(map(float, x)))
                    built[tuple(pts[-1])] = built.get(tuple(pts[-1]), False) or other in body_ids
                    held.setdefault(tuple(pts[-1]), set()).add(other)
        lumped = [p for p in ps if p["name"] in in_lump]
        if pts and name in GROUP_JOINS_ONLY and group_mounts(m, res, g, name, ps, gid, body_ids, shape, carried=False):
            cores.append((name, core))
            continue
        if not pts and lumped and LUMP_GROUP_JOINS and (not GROUP_JOINS_ONLY or name in GROUP_JOINS_ONLY) and group_mounts(m, res, g, name, ps, gid, body_ids, shape):
            continue
        if not pts and lumped:
            # a lump the reduction finds no body join for (a steering rack on its cradle, a
            # tank on straps) it mounts at the four lower corners of its box: so does the twin
            # (the kit puts each on its own body's point nearest the corner, as the reduction does)
            bx = box(lumped)
            corners = [[x, bx["lo"][1], z] for x in (bx["lo"][0], bx["hi"][0]) for z in (bx["lo"][2], bx["hi"][2])]
            res["blocks"].append(dict(name=name, group=g, mounts=[[round(v, 4) for v in q] for q in corners], snap=[0, 1, 2, 3], **shape))
            continue
        if not pts:
            # held only by other rigid groups (a steering rack and column on the subframe):
            # it rides. Blocks fastened to each other become one rigid group in the reduction
            # (measured: the subframe and the steering made one lump from below the ground to
            # the dash; the powertrain, exhaust and both subframes one 3.4 m lump, 165 g)
            rides_too.append(g)
            continue
        # a bolt place on a bracket the reduction hosts in the body but the twin does not build
        # (an engine mount's bracket, fitted as the powertrain's): the kit joins it to its own
        # body's nearest point, as the reduction joins a mount, and says how far that was
        cl = bolts(pts, MOUNTS)
        mounts = [[round(sum(q[k] for q in c) / len(c), 4) for k in range(3)] for c in cl]
        snap = [i for i, c in enumerate(cl) if not (all if SNAP_MIXED else any)(built[tuple(q)] for q in c)]
        if g in seat_units:  # (SEAT_LUMPS: a seat's brackets the reduction hosts in the body are too small for the twin's fit to build: each mount on the nearest body point)
            snap = list(range(len(cl)))
        free = {p["id"] for p in m["parts"] if not lump_of.get(p["name"]) and p.get("node_count") and p["id"] not in core}
        extra = {"via": via(m, cl, snap, held, free)} if LUMP_VIA else {}
        res["blocks"].append(dict(name=name, group=g, mounts=mounts, snap=snap, **extra, **shape))
        cores.append((name, core))
    if LUMP_ON_LUMP:
        on_lumps(m, res, cores)
    # CARRIED=1: what rides on a plastic skin part in the measured car rides on it here too
    carried_by = {}
    if CARRIED and len(sys.argv) > 3:
        for gname, names in json.load(open(sys.argv[3])).items():
            ps = [p for p in m["parts"] if p["name"] in set(names)]
            keys = {G.skin_class(p, L) for p in ps} - {None}
            covers = [k for k in keys if k.startswith("bumper_cover")]
            if len(covers) == 1:
                for p in ps:
                    if gid.get(p["id"]) in RIDES:
                        carried_by[p["name"]] = covers[0] + "_c"
        if carried_by and CARRIED_PARTS:
            res["cover_parts"] = {}
            for p in m["parts"]:
                if p["name"] in carried_by and p.get("box_lo_m"):
                    k = carried_by[p["name"]]
                    have = res["cover_parts"].setdefault(k, [])
                    # (a part and its null shell share one box: one part)
                    same = [h for h in have if h["lo"] == p["box_lo_m"] and h["hi"] == p["box_hi_m"]]
                    if same:
                        same[0]["mass_kg"] = round(same[0]["mass_kg"] + whole(p), 4)
                    else:
                        have.append(dict(lo=p["box_lo_m"], hi=p["box_hi_m"], mass_kg=round(whole(p), 4)))
        elif carried_by:
            res["carried"] = {}
            for p in m["parts"]:
                if p["name"] in carried_by:
                    k = carried_by[p["name"]]
                    res["carried"][k] = round(res["carried"].get(k, 0.0) + whole(p), 4)
    res["rides"] = rides(ref, [p for g in sorted((RIDES & set(by)) | set(rides_too)) for p in by[g] if p["name"] not in carried_by] + loose)
    # wheels: each axle's corners, tyre and rim against the rest of the corner
    gear = [p for g in GEAR & set(by) for p in by[g]]
    for ax in sorted(m["axles"], key=lambda a: -a["z_m"]):
        near = [p for p in gear if abs(p["centroid_m"][2] - ax["z_m"]) < 0.6]
        wheel = [p for p in near if any(w in p["name"].lower() for w in ("tire", "tyre", "rim", "wheel"))]
        rest = [p for p in near if p not in wheel]
        n = max(len(ax["wheel_centres_m"]), 1)
        res["axles"].append(dict(z=ax["z_m"], wheel_kg=round(sum(map(whole, wheel)) / n, 3), hub_kg=round(sum(map(whole, rest)) / n, 3)))
    json.dump(res, open(out, "w"), indent=1)
    total = sum(whole(p) for p in m["parts"] if p.get("box_lo_m"))
    counted = {g: sum(whole(p) for p in ps) for g, ps in by.items()}
    print(f"{len(m['parts'])} parts, {total:.1f} kg with a place")
    for g, kg in sorted(counted.items(), key=lambda kv: -kv[1]):
        how = "rides" if g in RIDES or g in rides_too else "block" if g in RIGID or g in seat_units else "wheels" if g in GEAR else "fit.py" if g in ("body", "glass", "skin") else "not written"
        print(f"  {g:28s} {kg:8.1f} kg  {how}")
    print(f"left out (no place, no mass, test equipment, null): {total - sum(counted.values()):.1f} kg")
    for b in res["blocks"]:
        print(f"  block {b['name']}: {b['mass_kg']:.1f} kg, {len(b['mounts'])} mounts")


if __name__ == "__main__":
    main()
