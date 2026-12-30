#!/usr/bin/env python3
"""How far each group of a car's struck front corner travels back against the cabin, over a
crash, for cars run side by side.

    python3 -I tools/vehicle-kit/group_travel.py [--side l|r] LABEL:CAR_DIR:OUTLINES_JSON ...

CAR_DIR holds the reduced car (`coarse.json`); OUTLINES_JSON is `crash_outlines ... --positions`
of that car in a crash (positions by `node_names`). Groups, from the reduction's node names and
rest positions (car frame: +x left, +y up, +z forward, front axle at z 0): bumper beam, rail tip
(z > 0.5, low), rail middle, the struck hub, fender and tower (high, over the axle), hinge-pillar
foot, and the cabin (-1.6 < z < -1.0), whose mean is the zero. Printed per moment: each group's
mean travel back relative to the cabin (mm). Read: in an offset, a reference whose rail crushes
while its wheel stays put and a twin whose hub rides back with the rail into the hinge foot is a
load path that bypasses the crush (found this way: the twin's hub 686-750 mm back against 467).
Standard library.
"""
import json
import sys


def groups(c, left):
    side = (lambda x: x > 0.25) if left else (lambda x: x < -0.25)
    hub = "hub_fl" if left else "hub_fr"
    G = {"bumper beam": [], "rail tip": [], "rail mid": [], "hub": [], "fender/tower": [], "hinge foot": [], "cabin": []}
    for n in c["nodes"]:
        x, y, z = n["pos"]
        nm = n["name"]
        if nm.startswith(hub):
            G["hub"].append(nm)
        if not side(x):
            continue
        if nm.startswith("bpbe"):
            G["bumper beam"].append(nm)
        elif nm[:1] == "b" and nm[1:2].isdigit():
            if 0.15 < y < 0.6 and z > 0.5:
                G["rail tip"].append(nm)
            elif 0.15 < y < 0.6 and 0.15 < z <= 0.5:
                G["rail mid"].append(nm)
            elif y > 0.6 and -0.1 < z < 0.7:
                G["fender/tower"].append(nm)
            elif y < 0.5 and -0.8 < z < -0.35 and abs(x) > 0.55:
                G["hinge foot"].append(nm)
            elif -1.6 < z < -1.0:
                G["cabin"].append(nm)
    return G


def main():
    a = sys.argv[1:]
    left = True
    if a[:1] == ["--side"]:
        left, a = a[1] == "l", a[2:]
    if not a:
        sys.exit(__doc__)
    for spec in a:
        lab, car, outl = spec.split(":", 2)
        c = json.load(open(f"{car}/coarse.json"))
        d = json.load(open(outl))
        idx = {n: i for i, n in enumerate(d["node_names"][0])}
        M = d["moments"]
        P0 = M[0]["positions"][0]
        G = groups(c, left)

        def dz(m, names):
            P = m["positions"][0]
            v = [P[idx[n]][2] - P0[idx[n]][2] for n in names if n in idx]
            return sum(v) / max(len(v), 1)

        keys = [k for k in G if k != "cabin"]
        print(f"== {lab}  " + "  ".join(f"{k}({len(G[k])})" for k in keys))
        print("   ms  " + "".join(f"{k[:12]:>13}" for k in keys))
        for m in M:
            cab = dz(m, G["cabin"])
            print(f"  {m['after_impact_ms']:4.0f}  " + "".join(f"{1e3 * (cab - dz(m, G[k])):13.0f}" for k in keys))


if __name__ == "__main__":
    main()
