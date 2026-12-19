#!/usr/bin/env python3
"""The crash reference's gauges (`crash.json`) for a loaded JBeam car, by the rules the converted
cars' gauges follow (`fe_import::reduce` refs_and_gauges): wheelbases hub to hub, the cabin's
width and the roof's height at the axles' middle, each door's opening from the body node nearest
its upper hinge to the one nearest its latch, the front overhang from the nose.

    python3 -I tools/vehicle-kit/jbeam_gauges.py DUMP.json --body PART[,PART...] --doors LEFT,RIGHT > crash.json

DUMP.json is `jbeam_dump`'s output; PART names are the configuration's parts (`--body`: the
unibody's parts, `--doors`: the front doors' parts). Put crash.json beside the .pc in a local copy
of the vehicle (and in its files.json) so `crash_ref` measures the gauges. Local only: never
written into third-party content. Standard library only.
"""
import json
import math
import sys


def main():
    a = sys.argv[1:]
    if len(a) != 5 or a[1] != "--body" or a[3] != "--doors":
        sys.exit(__doc__)
    d = json.load(open(a[0]))
    n = d["nodes"]
    P = lambda i: n[i]["position"]
    parts = {p["name"]: p["nodes"] for p in d["parts"]}
    body = sorted({i for k in a[2].split(",") for i in parts[k]})
    W = {}
    for w in d["wheels"]:
        p = P(w["node1"])
        W[("F" if p[2] > 0 else "R") + ("L" if p[0] > 0 else "R")] = w["node1"]
    zf, zr = P(W["FL"])[2], P(W["RL"])[2]
    mid = 0.5 * (zf + zr)
    h = max(x["position"][1] for x in n)
    w = max(x["position"][0] for x in n) - min(x["position"][0] for x in n)
    near = lambda q, no=(): min((i for i in body if i not in no), key=lambda i: (math.dist(P(i), q), i))
    nm = lambda i: n[i]["name"]
    g = [("wheelbase_left", W["FL"], W["RL"]), ("wheelbase_right", W["FR"], W["RR"]),
         ("cabin_width", near((0.45 * w, 0.7 * h, mid)), near((-0.45 * w, 0.7 * h, mid))),
         ("roof_height", near((0.0, 0.2 * h, mid)), near((0.0, h, mid)))]
    for part, name in zip(a[4].split(","), ("door_left", "door_right")):
        dn = [P(i) for i in parts[part]]
        front, rear = max(p[2] for p in dn), min(p[2] for p in dn)
        belt = min(p[1] for p in dn) + 0.75 * (max(p[1] for p in dn) - min(p[1] for p in dn))
        # the upper hinge: the front edge's highest point below the glass; the latch: the rear edge at mid door
        hinge = max((p for p in dn if p[2] >= front - 0.05 and p[1] <= belt), key=lambda p: p[1])
        midy = 0.5 * (min(p[1] for p in dn) + belt)
        latch = min((p for p in dn if p[2] <= rear + 0.05), key=lambda p: abs(p[1] - midy))
        g.append((name, near(hinge), near(latch)))
    nose = max(body, key=lambda i: (P(i)[2] - abs(P(i)[0]), -i))
    g.append(("front_overhang", nose, near((P(nose)[0], P(nose)[1], zf), no=(nose,))))
    for name, i, j in g:
        print(f"{name:16} {nm(i):8} {nm(j):8} {math.dist(P(i), P(j)):.3f} m", file=sys.stderr)
    print(json.dumps({"parts": [], "gauges": [{"name": k, "a": nm(i), "b": nm(j)} for k, i, j in g]}))


if __name__ == "__main__":
    main()
