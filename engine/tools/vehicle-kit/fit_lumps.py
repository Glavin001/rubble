#!/usr/bin/env python3
"""What a measured car carries that is not its body: its lumps, the mass that rides, its wheels.

    python3 -I tools/vehicle-kit/fit_lumps.py REF_SUMMARY OUT.json

Companion to `fit.py` (which fits the body, closures and skin). Reads a neutral summary and
writes, for the kit's `kit_fit` assembly:

- `blocks`: each group of heavy parts that is rigid in a crash (the powertrain, the fuel
  tank, the front and rear subframes, the steering) as one block: its mass, its extent, its
  mass centre, `half` (the half sizes of the uniform box with the group's own second moments), and its mounts, the places where the group's parts are fastened to the body (at most eight, spread out) (from the summary's own joins; a group with no mount on the body rides instead);
- `rides`: the mass that has no strength of its own and rides on the body where it is
  (seats, interior, trim, fluids, the exhaust): per cell of `RIDE_CELL`, from the summary's
  nodes, its mass, box and mass centre. A seat written
  as a block becomes a rigid box on the tunnel (lessons 30.10), so a seat rides;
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

RIGID = {"other_powertrain", "other_fuel", "other_subframe_front", "other_subframe_rear", "other_steering"}
AS_BLOCK = {"subframe_front"}  # catalog body parts fitted as blocks (bolted on, not welded in; fit.py leaves them out)
# the exhaust rides: a pipe on rubber hangers, not rigid (as one block it was a rigid strut 3.5 m
# long under the floor, sized by its mass spread, and its mounts took the front's work)
RIDES = {"other_seats", "other_interior", "other_trim", "other_unnamed", "other_brackets", "other_exhaust"}
GEAR = {"other_wheels_brakes", "other_suspension"}
MOUNTS = 8
RIDE_CELL = 0.5  # m: riding mass is written per cell of this size, where the summary's nodes carry it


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
    g = C.classify(f)
    if g == "other_test_equipment":
        return None
    return g if g.startswith("other_") else "other_trim"


def spread(points, n):
    """at most n of the points, each the farthest from those already kept"""
    if len(points) <= n:
        return points
    c = [sum(p[k] for p in points) / len(points) for k in range(3)]
    keep = [max(points, key=lambda p: math.dist(p, c))]
    while len(keep) < n:
        keep.append(max(points, key=lambda p: min(math.dist(p, k) for k in keep)))
    return keep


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
    res = dict(format=1, blocks=[], rides=[], axles=[])
    rides_too = []
    for g in sorted(RIGID & set(by)):
        pts = []
        mine = {p["id"] for p in by[g]}
        for j in m.get("joins", []):
            a, b = j.get("a"), j.get("b")
            other = b if a in mine else a if b in mine else None
            if other in body_ids:
                pts += [list(map(float, x)) for x in j.get("points_m") or []]
        if not pts:
            # held only by other rigid groups (a steering rack and column on the subframe):
            # it rides. Blocks fastened to each other become one rigid group in the reduction
            # (measured: the subframe and the steering made one lump from below the ground to
            # the dash; the powertrain, exhaust and both subframes one 3.4 m lump, 165 g)
            rides_too.append(g)
            continue
        res["blocks"].append(dict(name=g[len("other_"):], group=g, mounts=[[round(v, 4) for v in q] for q in spread(pts, MOUNTS)], **box(by[g])))
    res["rides"] = rides(ref, [p for g in sorted((RIDES & set(by)) | set(rides_too)) for p in by[g]])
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
        how = "rides" if g in RIDES or g in rides_too else "block" if g in RIGID else "wheels" if g in GEAR else "fit.py" if g in ("body", "glass") else "not written"
        print(f"  {g:28s} {kg:8.1f} kg  {how}")
    print(f"left out (no place, no mass, test equipment, null): {total - sum(counted.values()):.1f} kg")
    for b in res["blocks"]:
        print(f"  block {b['name']}: {b['mass_kg']:.1f} kg, {len(b['mounts'])} mounts")


if __name__ == "__main__":
    main()
