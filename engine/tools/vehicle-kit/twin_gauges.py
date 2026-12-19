#!/usr/bin/env python3
"""A twin's gauges at its reference's gauge points: each gauge end on the twin's node of the same
part nearest the reference's gauge node at rest (the reduction's own rule picks the nearest node
to a point, and two cars' node layouts put those at different places: a roof gauge on a panel
node 0.17 m off the centre line, a nose 0.26 m up against 0.73).

    python3 -I tools/vehicle-kit/twin_gauges.py TWIN_COARSE REF_COARSE CRASH_JSON

TWIN_COARSE and REF_COARSE are the two cars' coarse.json (same car frame); CRASH_JSON is the
twin's crash.json beside its .pc (in a local copy of the car), rewritten with the matched gauges
(its parts kept). Prints each gauge's ends and how far each lies from the reference's point.
A comparison tool: the rows then compare one place in both cars.

    python3 -I tools/vehicle-kit/twin_gauges.py TWIN_COARSE REF_DUMP.json CRASH_JSON REF_CRASH_JSON

A node-beam reference (a JBeam car): REF_DUMP is its `jbeam_dump`, REF_CRASH_JSON its gauges
(`jbeam_gauges.py`); its frame is moved so its front axle is at z = 0, as `frame_fit.py` and
`drawn_summary.py` place the twin, and each end goes on the twin's nearest body node (a hub end
on the hub node of the same wheel); the twin takes the reference's zones as well. Standard
library only.

TWIN_GAUGE_SET=K (off): each body end becomes the centroid of the twin's K nodes nearest the
reference's point (written `n1+n2+...`), so a gauge does not depend on which one node a mesh
puts nearest; the printed distance is the centroid's.

TWIN_GAUGE_FIT=K (off): each body end becomes the subset of at most K of the twin's 8 nodes
nearest the reference's point whose centroid lies nearest that point, so both cars measure the
same place where the twin has no node on it.

TWIN_GAUGE_REACH=M (off): with TWIN_GAUGE_FIT, the subset is drawn only from nodes within M metres
of the reference's point (the nearest one alone when none is): a centroid of nodes 0.2-0.45 m apart
put a roof gauge's floor end on a node under the floor, and the roof "dropped" 45-235 mm in crashes
where the cabin held, after a change at the bumpers moved one floor node.

TWIN_GAUGE_FRAME=1 (off): ends only on structure nodes, never on the collision skin's own nodes
(a group's prefix then `s` and a number, `skin_nodes.rs`). A skin node flaps: a cabin-width gauge
on one swung 50 mm from one sample to the next in a frontal crash, where the reference's ends are
frame nodes.
"""
import itertools
import json
import math
import os
import re
import sys


def main():
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    tw, rf = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    cj = json.load(open(sys.argv[3]))
    TP = {n["name"]: n for n in tw["nodes"]}
    if len(sys.argv) == 5:  # a JBeam reference: its dump and its own gauges
        z0 = max(rf["nodes"][w["node1"]]["position"][2] for w in rf["wheels"])
        hubs = {i for w in rf["wheels"] for i in (w["node1"], w["node2"])}
        rc = json.load(open(sys.argv[4]))
        # the zones too: the reference's own (none: both cars split by position, front 30 % and
        # rear 25 % of the length), so the work by zone compares the same regions
        cj["parts"] = rc.get("parts", [])
        rf = dict(gauges=rc["gauges"],
                  nodes=[dict(name=n["name"], part="hub" if i in hubs else "body", pos=[n["position"][0], n["position"][1], n["position"][2] - z0])
                         for i, n in enumerate(rf["nodes"])])
    RP = {n["name"]: n for n in rf["nodes"]}
    out = []
    for g in rf["gauges"]:
        ends = []
        for k in ("a", "b"):
            r = RP[g[k]]
            if r["name"] in TP and TP[r["name"]]["part"] == r["part"] and r["part"].startswith("hub"):
                ends.append((r["name"], 0.0))
                continue
            cand = [n for n in tw["nodes"] if n["part"] == r["part"] or r["part"] == "hub" and n["part"].startswith("hub")] or tw["nodes"]
            if os.environ.get("TWIN_GAUGE_FRAME") == "1":  # structure nodes only (see the module's docs)
                pre = min((re.sub(r"\d.*", "", n["name"]) for n in cand), key=len, default="")
                cand = [n for n in cand if not re.match(re.escape(pre) + r"s\d", n["name"])] or cand
            near = sorted(cand, key=lambda n: (math.dist(n["pos"], r["pos"]), n["name"]))[:1 if r["part"].startswith("hub") else max(1, int(os.environ.get("TWIN_GAUGE_SET", "1")))]
            fit = int(os.environ.get("TWIN_GAUGE_FIT", "0"))
            if fit and not r["part"].startswith("hub"):  # the subset of the 8 nearest whose centroid lies nearest the point
                pool = sorted(cand, key=lambda n: (math.dist(n["pos"], r["pos"]), n["name"]))[:8]
                if os.environ.get("TWIN_GAUGE_REACH"):
                    pool = [n for n in pool if math.dist(n["pos"], r["pos"]) <= float(os.environ["TWIN_GAUGE_REACH"])] or pool[:1]
                cen = lambda s: [sum(n["pos"][i] for n in s) / len(s) for i in range(3)]
                near = min((list(s) for k in range(1, fit + 1) for s in itertools.combinations(pool, k)), key=lambda s: math.dist(cen(s), r["pos"]))
            c = [sum(n["pos"][i] for n in near) / len(near) for i in range(3)]
            ends.append(("+".join(n["name"] for n in near), math.dist(c, r["pos"])))
        out.append({"name": g["name"], "a": ends[0][0], "b": ends[1][0]})
        print(f"{g['name']:16} {ends[0][0]:8.24} {1000 * ends[0][1]:4.0f} mm   {ends[1][0]:8.24} {1000 * ends[1][1]:4.0f} mm from the reference's points", file=sys.stderr)
    cj["gauges"] = out
    json.dump(cj, open(sys.argv[3], "w"))


if __name__ == "__main__":
    main()
