#!/usr/bin/env python3
"""A summary of a car that exists only as drawn meshes and a node-beam frame (a JBeam car), so
the kit's fitter (`fit.py`) can fit its outer panels as it fits a converted car's sheets.

    python3 -I tools/vehicle-kit/drawn_summary.py FLEX.json DUMP.json MAP.json OUT_DIR

FLEX.json: `flex_export` (each drawn mesh in the car's frame). DUMP.json: `jbeam_dump` (its
wheels give the axles). MAP.json: {mesh name: catalog part} for the meshes that are a catalog
part's outer surface, and {mesh name: "shell"} for a body shell drawn as one mesh, which is
split by each triangle's facing and place: a triangle facing sideways (|n.x| > 0.6) outboard of
`SIDE_X` of the half width is the body side, one facing back (n.z < -0.6) behind the rear axle
the rear panel, one facing up over the cabin (n.y > 0.6, between the axles, above `ROOF_Y` of
the height) the roof; the rest is not a catalog part. The map names the car's own meshes, so it
stays local beside the car.

The gauge of each part is the middle of the references' range (`docs/vehicle-part-table.md`,
read here), its grade mild steel: a drawn car states no sheet, so this summary is for shape only
(the fitter's forms and their residuals), never for mass or strength. Standard library only.
"""
import json
import math
import os
import re
import struct
import sys

SIDE_X, ROOF_Y = 0.7, 0.85
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "vehicle-part-table.md")


def gauges():
    """catalog part -> the middle of the references' gauge range (mm), from the part table's first table"""
    out = {}
    for line in open(TABLE):
        c = [x.strip() for x in line.split("|")]
        if len(c) > 8 and re.match(r"^[a-z_]+$", c[1] or "") and " to " in c[7] and c[1] not in out:
            try:
                lo, hi = (float(x) for x in c[7].split(" to "))
            except ValueError:
                continue
            out[c[1]] = 0.5 * (lo + hi)
    return out


def normal(a, b, c):
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    l = math.sqrt(sum(x * x for x in n)) or 1.0
    return [x / l for x in n], 0.5 * l


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    flex, dump, cmap = (json.load(open(p)) for p in sys.argv[1:4])
    out = sys.argv[4]
    gauge = gauges()
    N = dump["nodes"]
    wheels = [(N[w["node1"]]["position"], N[w["node2"]]["position"], w["radius"]) for w in dump["wheels"]]
    centres = [[0.5 * (a[i] + b[i]) for i in range(3)] for a, b, _ in wheels]
    # the summaries' convention: the front axle at z = 0 (the reduction reads zones from it)
    z0 = max(c[2] for c in centres)
    centres = [[c[0], c[1], c[2] - z0] for c in centres]
    for r in flex["rows"]:
        r["pos"] = [v - z0 if i % 3 == 2 else v for i, v in enumerate(r["pos"])]
    zs = sorted({round(c[2], 2) for c in centres})
    zr, zf = zs[0], zs[-1]
    tyre = max(r for _, _, r in wheels)
    # the drawn body's extent sets the split's thresholds
    allp = [r["pos"][i:i + 3] for r in flex["rows"] if r["mesh"] in cmap for i in range(0, len(r["pos"]), 3)]
    hw = max(abs(p[0]) for p in allp)
    y0 = min(c[1] for c in centres) - tyre
    H = max(p[1] for p in allp) - y0
    pieces = {}  # (catalog, side) -> (positions, triangles)
    for r in flex["rows"]:
        what = cmap.get(r["mesh"])
        if not what:
            continue
        P = [r["pos"][i:i + 3] for i in range(0, len(r["pos"]), 3)]
        T = [r["tris"][i:i + 3] for i in range(0, len(r["tris"]), 3)]
        for t in T:
            a, b, c = (P[k] for k in t)
            n, _ = normal(a, b, c)
            m = [(a[i] + b[i] + c[i]) / 3 for i in range(3)]
            cat = what
            if what == "shell":
                if abs(n[0]) > 0.6 and abs(m[0]) > SIDE_X * hw:
                    cat = "body_side_outer"
                elif n[2] < -0.6 and m[2] < zr:
                    cat = "rear_panel"
                elif n[1] > 0.6 and zr < m[2] < zf and m[1] - y0 > ROOF_Y * H:
                    cat = "roof_panel"
                else:
                    continue
            side = "c" if cat in ("roof_panel", "rear_panel", "floor_pan", "hood_outer", "trunk_outer", "bumper_cover_front",
                                  "bumper_cover_rear", "glass_windshield", "glass_rear") else "l" if m[0] > 0 else "r"
            pos, tri = pieces.setdefault((cat, side), ([], []))
            base = len(pos)
            pos.extend((a, b, c))
            tri.append((base, base + 1, base + 2))
    nodes, tris, parts = [], [], []
    for k, ((cat, side), (pos, tri)) in enumerate(sorted(pieces.items())):
        # weld the triangle soup back into a mesh (shared corners within 0.1 mm)
        key, idx, own = {}, [], []
        for p in pos:
            q = tuple(round(x * 1e4) for x in p)
            if q not in key:
                key[q] = len(own)
                own.append(p)
            idx.append(key[q])
        area = sum(normal(*(pos[i] for i in t))[1] for t in tri)
        g = gauge.get(cat, 1.0) * 1e-3
        glass = cat.startswith("glass")
        cover = cat.startswith("bumper_cover")
        dens, e, y = (2500.0, 7.0e10, 3.0e7) if glass else (1100.0, 2.0e9, 4.0e7) if cover else (7850.0, 2.1e11, 2.1e8)
        mass = area * g * dens
        node0, tri0 = len(nodes), len(tris)
        w = mass / max(1, len(own))
        nodes.extend((p[0], p[1], p[2], w) for p in own)
        tris.extend(tuple(node0 + idx[i] for i in t) for t in tri)
        lo = [min(p[i] for p in own) for i in range(3)]
        hi = [max(p[i] for p in own) for i in range(3)]
        cen = [sum(p[i] for p in own) / len(own) for i in range(3)]
        name = f"{cat}_{side}"
        parts.append(dict(id=k + 1, name=name, kind="shell", material=dict(model="drawn", density=dens, e_pa=e, yield_pa=y, flow_pa=None, cs_c=None, cs_p=None),
                          thickness_m=g, mass_kg=mass, added_mass_kg=0.0, centroid_m=cen, box_lo_m=lo, box_hi_m=hi, n_elements=len(tri),
                          area_m2=area, volume_m3=None, node_start=node0, node_count=len(own), tri_start=tri0, tri_count=len(tri), excluded=None, file="drawn"))
    axles = []
    for z in (zf, zr):
        cs = [c for c in centres if abs(c[2] - z) < 0.05]
        axles.append(dict(z_m=z, track_m=abs(cs[0][0] - cs[-1][0]), wheel_centres_m=cs, tyre_radius_m=tyre, how="the dump's wheels"))
    allp = [n[:3] for n in nodes]
    model = dict(format=2, name="drawn", source=dict(how="drawn meshes (shape only)", named_by_catalog=True), mass=dict(total_kg=sum(n["mass"] for n in N)),
                 axles=axles, wheelbase_m=zf - zr, length_m=max(p[2] for p in allp) - min(p[2] for p in allp),
                 width_m=2 * hw, height_m=H, parts=parts, joins=[], notes=["shape only: gauges are the part table's middles"])
    os.makedirs(out, exist_ok=True)
    json.dump(model, open(os.path.join(out, "model.json"), "w"), indent=1)
    with open(os.path.join(out, "nodes.f32"), "wb") as f:
        for n in nodes:
            f.write(struct.pack("<4f", *n))
    with open(os.path.join(out, "tris.u32"), "wb") as f:
        for t in tris:
            f.write(struct.pack("<3I", *t))
    for p in parts:
        print(f"  {p['name']:28} {p['tri_count']:5} triangles  {p['area_m2']:5.2f} m2  {p['thickness_m'] * 1e3:.2f} mm")
    print(f"{len(parts)} parts, {len(nodes)} nodes, {len(tris)} triangles -> {out}")


if __name__ == "__main__":
    main()
