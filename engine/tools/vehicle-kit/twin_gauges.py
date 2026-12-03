#!/usr/bin/env python3
"""A twin's gauges at its reference's gauge points: each gauge end on the twin's node of the same
part nearest the reference's gauge node at rest (the reduction's own rule picks the nearest node
to a point, and two cars' node layouts put those at different places: a roof gauge on a panel
node 0.17 m off the centre line, a nose 0.26 m up against 0.73).

    python3 -I tools/vehicle-kit/twin_gauges.py TWIN_COARSE REF_COARSE CRASH_JSON

TWIN_COARSE and REF_COARSE are the two cars' coarse.json (same car frame); CRASH_JSON is the
twin's crash.json beside its .pc (in a local copy of the car), rewritten with the matched gauges
(its parts kept). Prints each gauge's ends and how far each lies from the reference's point.
A comparison tool: the rows then compare one place in both cars. Standard library only.
"""
import json
import math
import sys


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    tw, rf = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    cj = json.load(open(sys.argv[3]))
    TP = {n["name"]: n for n in tw["nodes"]}
    RP = {n["name"]: n for n in rf["nodes"]}
    out = []
    for g in rf["gauges"]:
        ends = []
        for k in ("a", "b"):
            r = RP[g[k]]
            if r["name"] in TP and TP[r["name"]]["part"] == r["part"] and r["part"].startswith("hub"):
                ends.append((r["name"], 0.0))
                continue
            cand = [n for n in tw["nodes"] if n["part"] == r["part"]] or tw["nodes"]
            n = min(cand, key=lambda n: (math.dist(n["pos"], r["pos"]), n["name"]))
            ends.append((n["name"], math.dist(n["pos"], r["pos"])))
        out.append({"name": g["name"], "a": ends[0][0], "b": ends[1][0]})
        print(f"{g['name']:16} {ends[0][0]:8} {1000 * ends[0][1]:4.0f} mm   {ends[1][0]:8} {1000 * ends[1][1]:4.0f} mm from the reference's points", file=sys.stderr)
    cj["gauges"] = out
    json.dump(cj, open(sys.argv[3], "w"))


if __name__ == "__main__":
    main()
