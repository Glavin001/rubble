#!/usr/bin/env python3
"""The roof's drop over the cabin's middle, the same region in any car, independent of where a
roof gauge's two nodes sit.

    python3 -I tools/vehicle-kit/roofdrop.py OUTLINES.json [HALF_X HALF_Z]

OUTLINES.json is `crash_outlines ... --positions`'s. The region: within HALF_X of the centre
line and HALF_Z of the middle of the car's length (defaults 0.45 and 0.5 m); the roof is the
nodes in its top tenth of height, the floor those in its bottom fifth. At each moment, the
roof's mean height change less the floor's (mm; + the roof rises) and its travel along the
car less the floor's (+ the roof runs ahead: the greenhouse racks forward): what a roof gauge between
floor and roof means, measured over every node there. Standard library only; the output is local.
"""
import json
import sys


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    ms = json.load(open(sys.argv[1]))["moments"]
    hx, hz = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.45, 0.5)
    P0 = ms[0]["positions"][0]
    zs = [p[2] for p in P0]
    mid = 0.5 * (min(zs) + max(zs))
    cx = 0.5 * (min(p[0] for p in P0) + max(p[0] for p in P0))
    reg = [i for i, p in enumerate(P0) if abs(p[0] - cx) < hx and abs(p[2] - mid) < hz]
    ys = [P0[i][1] for i in reg]
    lo, hi = min(ys), max(ys)
    roof = [i for i in reg if P0[i][1] > hi - 0.1 * (hi - lo)]
    floor = [i for i in reg if P0[i][1] < lo + 0.2 * (hi - lo)]
    print(f"region: {len(reg)} nodes, roof {len(roof)}, floor {len(floor)}")
    for m in ms[1:]:
        P = m["positions"][0]
        dy = lambda s: sum(P[i][1] - P0[i][1] for i in s) / len(s)
        worst = min(P[i][1] - P0[i][1] for i in roof) - dy(floor)
        dz = lambda s: sum(P[i][2] - P0[i][2] for i in s) / len(s)
        print(f"  {m['name']:9} roof less floor {1000 * (dy(roof) - dy(floor)):+6.0f} mm   lowest roof node {1000 * worst:+6.0f} mm"
              f"   roof ahead of floor {1000 * (dz(roof) - dz(floor)):+6.0f} mm")


if __name__ == "__main__":
    main()
