#!/usr/bin/env python3
"""Cars compared part by part: the real sheet, the collision model, the strength, the drawing.

    python3 -I tools/fe-import/part_compare.py NAME=CAR_DIR[,SUMMARY_DIR] ... [--md OUT.md]

CAR_DIR is a reduced car (`fe_convert --out`: coarse.json, reduce_report.json and, when its
drawing was bound, bind_report.json); SUMMARY_DIR its neutral summary (model.json), for the
sheet each part was made from. A semantic part is a group of the reduced car, left and right
together (a front door, a rear door, the hood, the lid, a bumper's cover, its beam, the
engine, the other lumps, a hub), and the body in three: ahead of the cabin's front holding
member, the cabin, behind its rear one (the reduction's own planes, rule Y5).

Four tables, a row a part, a column a car:
1. the sheet it stands for: steel kg, gauge (by area), yield (by mass);
2. the collision model: nodes, kg a node, beams (structure / panel / brace), beam length,
   collision triangles and their size;
3. strength: a beam's yield (p50, p90; structure and panel beams), the summed yield a kg, and
   what fastens it (hinge and latch beams, their break force);
4. the drawing (flexbody): meshes, vertices, vertices a node, how far a vertex is from the
   third-nearest node it rides on.

Converted cars' numbers are local data: keep the output under out/ (docs carry ranges only).
"""
import collections
import json
import math
import os
import sys


def p(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else float("nan")


def sem(group, kind):
    g = group
    if g.startswith("door_F"): return "door, front (each)"
    if g.startswith("door_R"): return "door, rear (each)"
    if g == "hood": return "hood"
    if g in ("trunk", "tailgate"): return "lid"
    if g.startswith("bumper_beam_F"): return "bumper beam, front"
    if g.startswith("bumper_beam_R"): return "bumper beam, rear"
    if g.startswith("bumper_F"): return "bumper cover, front"
    if g.startswith("bumper_R"): return "bumper cover, rear"
    if g.startswith("fender"): return "fender (each)"
    if g == "engine": return "engine"
    if g.startswith("lump_subframe") or g.startswith("subframe"): return "subframes"
    if g.startswith("lump_"): return "other lumps"
    if g.startswith("hub_"): return "hub (each)"
    return g


EACH = {"door, front (each)": 2, "door, rear (each)": 2, "fender (each)": 2, "hub (each)": 4}
ORDER = ["body: nose", "body: cabin", "body: tail", "hood", "fender (each)", "door, front (each)", "door, rear (each)", "lid",
         "bumper cover, front", "bumper beam, front", "bumper cover, rear", "bumper beam, rear", "engine", "subframes", "other lumps", "hub (each)"]


def load(spec):
    name, rest = spec.split("=", 1)
    car, _, summ = rest.partition(",")
    c = json.load(open(os.path.join(car, "coarse.json")))
    r = json.load(open(os.path.join(car, "reduce_report.json")))
    cab = r["strength"]["cabin"]
    zf, zr = cab["front_z"], cab["rear_z"]
    kinds = {g["name"]: g["kind"] for g in r["groups"]}
    N = {n["name"]: n for n in c["nodes"]}

    def part_at(group, z):
        if group == "body":
            return "body: nose" if z > zf else "body: tail" if z < zr else "body: cabin"
        return sem(group, kinds.get(group))

    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for n in c["nodes"]:
        rows[part_at(n["part"], n["pos"][2])]["node_kg"].append(n["mass"])
    for b in c["beams"]:
        if b["a"] not in N or b["b"] not in N:
            continue
        a, d = N[b["a"]]["pos"], N[b["b"]]["pos"]
        row = rows[part_at(b["part"], 0.5 * (a[2] + d[2]))]
        row["role_" + (b.get("role") or "none")].append(1)
        if b.get("role") in ("structure", "panel") and b.get("yield_n"):
            row["yield"].append(b["yield_n"]); row["len"].append(math.dist(a, d))
        if b.get("role") in ("hinge", "latch"):
            row[b["role"] + "_break"].append(b.get("break_n") or 0.0)
    for t in c["triangles"]:
        if not all(k in N for k in t["nodes"]):
            continue
        P = [N[k]["pos"] for k in t["nodes"]]
        u, v = [P[1][i] - P[0][i] for i in range(3)], [P[2][i] - P[0][i] for i in range(3)]
        cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
        rows[part_at(t["part"], sum(q[2] for q in P) / 3)]["tri_m2"].append(0.5 * math.hypot(*cr))
    # the sheet each part stands for
    if summ:
        m = json.load(open(os.path.join(summ, "model.json")))
        host = {d["id"]: d for d in r["decisions"]}
        byname = {d["name"]: d for d in r["decisions"]}
        for q in m["parts"]:
            d = host.get(q["id"]) or byname.get(q["name"])
            mt = q.get("material") or {}
            steel = q["kind"] == "shell" and (mt.get("density") or 0) > 7000 and (mt.get("yield_pa") or 0) > 0 and (q.get("thickness_m") or 0) > 0
            if not d or not steel or d.get("host") not in kinds:
                continue
            z = (q.get("centroid_m") or [0, 0, 0.5 * (q["box_lo_m"][2] + q["box_hi_m"][2])])[2]
            row = rows[part_at(d["host"], z)]
            row["steel_kg"].append(q["mass_kg"]); row["steel_area"].append(q.get("area_m2") or q["mass_kg"] / (7850 * q["thickness_m"]))
            row["steel_t"].append(q["thickness_m"]); row["steel_y"].append(mt["yield_pa"])
    # the drawing
    bp = os.path.join(car, "bind_report.json")
    if os.path.exists(bp):
        for me in json.load(open(bp))["meshes"]:
            grp = me.get("part") or "body"
            row = rows["body (whole)" if grp == "body" else sem(grp, kinds.get(grp))]
            row["mesh_v"].append(me["vertices"]); row["mesh_t"].append(me["triangles"]); row["near3"].append(me.get("near3_p50_m") or 0.0)
    whole = rows["body (whole)"]
    for k in ("body: nose", "body: cabin", "body: tail"):
        whole["node_kg"] += rows[k]["node_kg"]
    return name, rows


def tables(cars):
    names = [c[0] for c in cars]
    parts = [k for k in ORDER + ["body (whole)"] if any(k in c[1] and c[1][k] for c in cars)]
    parts += sorted({k for c in cars for k in c[1]} - set(parts))
    out = []

    def table(title, note, cell, only=None):
        out.append(f"\n### {title}\n\n{note}\n\n| part | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
        for k in parts:
            if only and not only(k):
                continue
            cells = [cell(c[1].get(k) or {}, EACH.get(k, 1)) for c in cars]
            if any(x != "-" for x in cells):
                out.append(f"| {k} | " + " | ".join(cells) + " |")

    def sheet(r, n):
        if not r.get("steel_kg"): return "-"
        A = sum(r["steel_area"]); kg = sum(r["steel_kg"])
        t = sum(a * t for a, t in zip(r["steel_area"], r["steel_t"])) / A
        y = sum(k * y for k, y in zip(r["steel_kg"], r["steel_y"])) / kg
        return f"{kg / n:.0f} kg, {t * 1e3:.2f} mm, {y / 1e6:.0f} MPa ({len(r['steel_kg']) // n} sheets)"
    table("1. The sheet steel each part stands for", "kg of steel sheet, its gauge (mean by area), its yield (mean by mass), the model's sheet parts in it.", sheet, lambda k: k != "body (whole)")

    def coll(r, n):
        if not r.get("node_kg"): return "-"
        nb = lambda role: len(r.get("role_" + role, [])) // n
        tri = r.get("tri_m2", [])
        return (f"{len(r['node_kg']) // n} nodes at {p(r['node_kg'], 0.5):.1f} kg; beams {nb('structure')} / {nb('panel')} / {nb('brace')}, {p(r.get('len', []), 0.5):.2f} m; "
                f"{len(tri) // n} triangles" + (f" of {p(tri, 0.5):.3f} m², {sum(tri) / n:.1f} m²" if tri else ""))
    table("2. The collision model", "nodes at their median mass; beams structure / panel / brace and their median length; collision triangles, their median area, the surface they cover.", coll, lambda k: k != "body (whole)")

    def strength(r, n):
        if not r.get("yield"): return "-"
        kg = sum(r["node_kg"]) or 1.0
        s = f"{p(r['yield'], 0.5) / 1e3:.2f} / {p(r['yield'], 0.9) / 1e3:.1f} kN; {sum(r['yield']) / 1e3 / kg:.1f} kN/kg"
        for f in ("hinge", "latch"):
            b = r.get(f + "_break", [])
            if b: s += f"; {f} {len(b) // n} x {p(b, 0.5) / 1e3:.0f} kN"
        return s
    table("3. Strength", "a structure or panel beam's yield force, median / 90th percentile; the summed yield of those beams for each kg of the part; its hinge and latch beams and the force each breaks at.", strength, lambda k: k != "body (whole)")

    def draw(r, n):
        if not r.get("mesh_v"): return "-"
        nodes = max(1, len(r.get("node_kg", [])))
        return f"{len(r['mesh_v']) // n} meshes, {sum(r['mesh_v']) // n:,} vertices ({sum(r['mesh_v']) / nodes:.0f} a node), {sum(r['mesh_t']) // n:,} triangles; rides {p(r['near3'], 0.5) * 1e3:.0f} mm from its nodes"
    table("4. The drawing (flexbody)", "the meshes bound to the part's nodes, their vertices (and vertices for each node that moves them) and triangles; the median distance from a vertex to the third-nearest node it rides on.", draw, lambda k: not k.startswith("body: "))
    return "\n".join(out)


def main():
    args = sys.argv[1:]
    md = None
    if "--md" in args:
        i = args.index("--md"); md = args[i + 1]; del args[i:i + 2]
    if not args:
        sys.exit(__doc__)
    text = "## Cars compared part by part\n" + tables([load(a) for a in args])
    if md:
        open(md, "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
