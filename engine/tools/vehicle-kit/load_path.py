#!/usr/bin/env python3
"""How much force a reduced car's body can send across planes behind its nose, by height.

    python3 -I tools/vehicle-kit/load_path.py NAME=CAR_DIR_OR_COARSE_JSON [NAME=... ...]

For each car (a `coarse.json`, or a folder holding `car/coarse.json` or `coarse.json`) and
each plane 0.3 to 1.3 m behind the foremost node: the sum of the body beams' yield force
along the car where they cross the plane, in three bands of height above the car's lowest
node (low under 0.30 m, rail height to 0.55 m, upper above), the force-weighted mean height,
and the same sum for beams that are not the body's (subframe, engine, mounts).

Why: a body that is strong only low sends a frontal crash's force under the centre of mass
and the car pitches; the upper band is the upper rails, towers and cowl. The reduction gives
a beam the steel between its nodes, so steel with no node pair along the car shows here as
nothing (lessons 30.13). Per-car numbers of converted cars stay local. Standard library only.
"""
import json
import os
import sys

PLANES = (0.3, 0.5, 0.7, 0.9, 1.1, 1.3)


def coarse(path):
    for p in (path, os.path.join(path, "car", "coarse.json"), os.path.join(path, "coarse.json")):
        if os.path.isfile(p):
            return json.load(open(p))
    sys.exit(f"no coarse.json at {path}")


def table(c):
    pos = {n["name"]: n["pos"] for n in c["nodes"]}
    part = {n["name"]: n["part"] for n in c["nodes"]}
    zf, y0 = max(p[2] for p in pos.values()), min(p[1] for p in pos.values())
    rows = []
    for d in PLANES:
        z, band, mom, other = zf - d, [0.0, 0.0, 0.0], 0.0, 0.0
        for b in c["beams"]:
            pa, pb = pos[b["a"]], pos[b["b"]]
            if (pa[2] - z) * (pb[2] - z) >= 0 or not b.get("yield_n"):
                continue
            t = (z - pa[2]) / (pb[2] - pa[2])
            y = pa[1] + t * (pb[1] - pa[1]) - y0
            length = sum((pa[k] - pb[k]) ** 2 for k in range(3)) ** 0.5
            f = b["yield_n"] * abs(pb[2] - pa[2]) / length
            if b["part"] != "body" or part[b["a"]] != "body" or part[b["b"]] != "body":
                other += f
                continue
            band[0 if y < 0.30 else 1 if y < 0.55 else 2] += f
            mom += f * y
        rows.append((d, band, mom / (sum(band) or 1.0), other))
    return rows


def main():
    cars = [a.split("=", 1) for a in sys.argv[1:]]
    for name, path in cars:
        print(f"## {name}\n\n| behind the nose m | body low kN | rail height kN | upper kN | body total kN | mean height m | not body kN |\n|---:|---:|---:|---:|---:|---:|---:|")
        for d, band, h, other in table(coarse(path)):
            print(f"| {d:.1f} | {band[0] / 1e3:.0f} | {band[1] / 1e3:.0f} | {band[2] / 1e3:.0f} | {sum(band) / 1e3:.0f} | {h:.2f} | {other / 1e3:.0f} |")
        print()


if __name__ == "__main__":
    main()
