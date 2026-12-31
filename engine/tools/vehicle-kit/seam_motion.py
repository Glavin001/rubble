#!/usr/bin/env python3
"""Which seams open in a crash, and whether the part or the body moved: twin beside reference.

    python3 -I tools/vehicle-kit/seam_motion.py names CAR_DIR SEAM_TRACE [TOP]
    python3 -I tools/vehicle-kit/seam_motion.py motion CAR_DIR OUTLINES_JSON NODE...

`names`: SEAM_TRACE is the stderr of `crash_ref ... --json` run with CRASH_SEAM_TRACE=1 (one
line per seam pair: the part node's place at rest and how far the pair opened, mm). Each pair
is named by the reduced car's node nearest that place (`coarse.json` in CAR_DIR), widest
first, so the pairs that set the card's `seam open p90` row are read by part.

`motion`: OUTLINES_JSON is `crash_outlines ... --positions --moments ...` of the same car. For
each part NODE, its nearest body node at rest, and at each moment the gap, the pair's relative
motion (part minus body) and each node's own travel, mm, in the outlines' car frame (x across,
y up, z along the car). Read: a seam that opens because the body moved (a pillar pushed back
or up) points at the structure behind it; one where the part moved alone points at the part
or its fastenings. Standard library only; prints what the files hold, so per-car numbers stay
local.
"""
import json
import math
import sys


def names(car, trace, top):
    nodes = json.load(open(f"{car}/coarse.json"))["nodes"]
    rows = []
    for line in open(trace):
        if not line.startswith("seam "):
            continue
        w = line.split()
        p = [float(w[4]), float(w[5]), float(w[6])]
        n = min(nodes, key=lambda n: math.dist(n["pos"], p))
        rows.append((float(w[8]), n["name"], n["part"], p))
    rows.sort(reverse=True)
    for o, nm, part, p in rows[:top]:
        print(f"{o:5.0f} mm  {nm:8s} {part:12s} {p}")
    print("pairs", len(rows))


def motion(car, outlines, wanted):
    d = json.load(open(outlines))
    part = {n["name"]: n["part"] for n in json.load(open(f"{car}/coarse.json"))["nodes"]}
    names_ = d["node_names"][0]
    idx = {n: i for i, n in enumerate(names_)}
    P = [m["positions"][0] for m in d["moments"]]
    body = [i for i, n in enumerate(names_) if part.get(n) == "body"]
    mm = lambda a, b: [1000 * (x - y) for x, y in zip(a, b)]
    for nm in wanted:
        i = idx[nm]
        j = min(body, key=lambda j: math.dist(P[0][i], P[0][j]))
        r0 = mm(P[0][i], P[0][j])
        print(f"{nm} -> {names_[j]}  rest {math.dist(P[0][i], P[0][j]) * 1000:.0f} mm   (x across, y up, z along)")
        for m, p in zip(d["moments"], P):
            rel = [a - b for a, b in zip(mm(p[i], p[j]), r0)]
            own, other = mm(p[i], P[0][i]), mm(p[j], P[0][j])
            f = lambda v: " ".join(f"{x:5.0f}" for x in v)
            print(f"  {m['name']:>5} gap {math.dist(p[i], p[j]) * 1000:4.0f}  rel {f(rel)}   part {f(own)}   body {f(other)}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "names":
        names(a[1], a[2], int(a[3]) if len(a) > 3 else 10)
    elif len(a) >= 4 and a[0] == "motion":
        motion(a[1], a[2], a[3:])
    else:
        sys.exit(__doc__)
