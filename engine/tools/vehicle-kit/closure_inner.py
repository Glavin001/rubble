#!/usr/bin/env python3
"""A closure's inner panel for a fit that has only its outer, carried over from a donor fit.

    python3 -I tools/vehicle-kit/closure_inner.py FIT_IN DONOR_FIT FIT_OUT [CLOSURE=hood]

A fit made from a node-beam object has a closure's outer skin only (that object has no inner
sheet), while every finite-element car's hood is two sheets: the outer, and an inner frame
(perimeter band, ribs, cut-outs) hemmed to it, whose depth below the outer makes the closure a
box section. Its mass then rides on the outer as `added_kg` with no steel. This writes the
donor's inner onto FIT_IN's outer: each of the outer's grid points takes, at the same place
across the closure's extent (both normalised to their outer's box, across and along the car),
the donor inner's presence (a cut-out stays a cut-out) and its depth below the donor's outer,
and stands that far below its own outer (along the panel's normal). Gauge, grade and density
are the donor's; its mass is its area times gauge times density and comes off the outer's
`added_kg` (never below 0), so the car's mass is unchanged. Names `<closure>_inner_c`,
catalog `<closure>_inner`. Prints the inner's area, mass and the outer's added mass left.
"""
import json
import math
import sys


def grid_pts(panel):
    return [[p for p in row] for row in panel["grid"]]


def box(pts):
    xs = [p[0] for p in pts]
    zs = [p[2] for p in pts]
    return min(xs), max(xs), min(zs), max(zs)


def norm(p, b):
    return ((p[0] - b[0]) / max(b[1] - b[0], 1e-9), (p[2] - b[2]) / max(b[3] - b[2], 1e-9))


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    fin, donor, fout = sys.argv[1:4]
    cl = sys.argv[4] if len(sys.argv) > 4 else "hood"
    f, d = json.load(open(fin)), json.load(open(donor))
    outer, dout, din = f["parts"][f"{cl}_outer_c"], d["parts"][f"{cl}_outer_c"], d["parts"][f"{cl}_inner_c"]
    do = [p for row in grid_pts(dout["panel"]) for p in row if p]
    di = [p for row in grid_pts(din["panel"]) for p in row if p]
    bo = box(do)
    # each donor inner point: its place across the closure and its depth below the donor's outer
    # (the outer point nearest it in plan)
    dn = []
    for p in di:
        q = min(do, key=lambda o: (o[0] - p[0]) ** 2 + (o[2] - p[2]) ** 2)
        dn.append((norm(p, bo), max(q[1] - p[1], 0.0)))
    tp = outer["panel"]
    tg = grid_pts(tp)
    tb = box([p for row in tg for p in row if p])
    n = tp["n"]
    # a target point takes the nearest donor inner point within one donor cell
    cell = max(dout["panel"]["da"], dout["panel"]["db"])
    reach = (cell / max(bo[1] - bo[0], 1e-9), cell / max(bo[3] - bo[2], 1e-9))
    grid = []
    for row in tg:
        out = []
        for p in row:
            if not p:
                out.append(None)
                continue
            s = norm(p, tb)
            g, depth = min(dn, key=lambda x: ((x[0][0] - s[0]) / reach[0]) ** 2 + ((x[0][1] - s[1]) / reach[1]) ** 2)
            if ((g[0] - s[0]) / reach[0]) ** 2 + ((g[1] - s[1]) / reach[1]) ** 2 > 0.75 ** 2:
                out.append(None)
            else:
                out.append([round(p[k] - depth * n[k], 5) for k in range(3)])
        grid.append(out)
    # area: each grid cell whose four corners stand, as two triangles
    def tri(a, b, c):
        u = [b[k] - a[k] for k in range(3)]
        v = [c[k] - a[k] for k in range(3)]
        w = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        return 0.5 * math.sqrt(sum(x * x for x in w))
    area = 0.0
    for i in range(len(grid) - 1):
        for j in range(len(grid[i]) - 1):
            a, b, c, e = grid[i][j], grid[i][j + 1], grid[i + 1][j], grid[i + 1][j + 1]
            if a and b and c and e:
                area += tri(a, b, c) + tri(b, e, c)
    g, rho = din["gauge_m"], din.get("density_kg_m3", 7850.0)
    kg = area * g * rho
    inner = {k: din[k] for k in ("catalog", "side", "form", "gauge_m", "yield_pa", "flow_pa", "density_kg_m3", "e_pa") if k in din}
    inner.update({"mass_kg": round(kg, 4), "added_kg": 0.0, "sheets": 1, "dropped_sheets": 0, "dropped_kg": 0,
                  "panel": dict(tp, grid=grid, surface="inner"),
                  "carried_from": "donor inner panel, by place across the closure and depth below its outer"})
    pts = [p for row in grid for p in row if p]
    inner["bbox"] = [[min(p[k] for p in pts) for k in range(3)], [max(p[k] for p in pts) for k in range(3)]]
    left = max(outer.get("added_kg", 0.0) - kg, 0.0)
    outer["added_kg"] = round(left, 4)
    f["parts"][f"{cl}_inner_c"] = inner
    json.dump(f, open(fout, "w"))
    print(f"{cl}_inner_c: {len(pts)} points, {area:.3f} m2, {g * 1e3:.2f} mm, {kg:.2f} kg; "
          f"depth {min(x[1] for x in dn) * 1e3:.0f}-{max(x[1] for x in dn) * 1e3:.0f} mm; outer's added mass left {left:.2f} kg")


if __name__ == "__main__":
    main()
