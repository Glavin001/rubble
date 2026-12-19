#!/usr/bin/env python3
"""How a car's parts are fastened to each other, from `structure_dump` JSONs (crush_profile.py
says how to make them): one table a car, one row per pair of parts with beams between them.

    python3 -I tools/beamng-structure-study/connect_profile.py DUMP.json [...] [--part hood,door,trunk,fender,bumper,light] [--json FILE]

Per pair: the beams between the two parts; how many can break and in how many break groups
(a hinge, a latch, a bolt each its group); what breaks them all (kN, the sum of
beamStrength), the stiffest and the summed spring (MN/m), what bends them (kN, the sum of
beamDeform); the smaller part's nodes, mass (kg) and collision triangles; how many of its
nodes carry a beam to the other part (the fastened ones); and the seam: the nodes of each
within 0.12 m of a node of the other. Beams that never break have strength "inf" and are
counted apart: a part fastened by them cannot come off. `--json FILE`: the rows per car,
for realism_card.py. Standard library only.
"""
import json, math, sys
from collections import defaultdict

BIG = 1e30

def car(path):
    d = json.load(open(path))
    part_of, pos, mass = {}, {}, {}
    for r in d["rows"]["nodes"]:
        x = r["row"]
        part_of[x["id"]] = r["part"]
        pos[x["id"]] = (x.get("posX", 0.0), x.get("posY", 0.0), x.get("posZ", 0.0))
        mass[x["id"]] = x.get("nodeWeight", 0.0) or 0.0
    nodes = defaultdict(list)
    for n, p in part_of.items():
        nodes[p].append(n)
    tris = defaultdict(int)
    for r in d["rows"]["triangles"]:
        tris[part_of.get(r["row"]["id1"], r["part"])] += 1
    pairs = defaultdict(list)
    for r in d["rows"]["beams"]:
        x = r["row"]
        a, b = part_of.get(x.get("id1")), part_of.get(x.get("id2"))
        if a and b and a != b:
            pairs[tuple(sorted((a, b)))].append(x)
    return d.get("label", path), nodes, pos, mass, tris, pairs

def short(p, label):
    for pre in (label + "_", "fe_" + label + "_"):
        if p.startswith(pre):
            return p[len(pre):]
    return p.split("_", 1)[-1] if p.count("_") else p

def main():
    out = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    skip = {sys.argv.index(k) + 1 for k in ("--json", "--part") if k in sys.argv}
    args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and i not in skip]
    cars = {}
    want = sys.argv[sys.argv.index("--part") + 1].split(",") if "--part" in sys.argv else ["hood", "door", "trunk", "fender", "bumper", "light", "tailgate"]
    for path in args:
        label, nodes, pos, mass, tris, pairs = car(path)
        prefix = min((p for p in nodes), key=len)
        print(f"\n## {label} ({path})\n")
        print("| part | fastened to | beams | breakable | groups | breaks all kN | never break | spring sum MN/m | bends kN | nodes | kg | tris | fastened nodes | seam nodes (part / other) |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        rows = []
        for (a, b), bs in pairs.items():
            small, other = (a, b) if len(nodes[a]) <= len(nodes[b]) else (b, a)
            if not any(w in small.lower() for w in want):
                continue
            brk = [x for x in bs if (x.get("beamStrength") or BIG) < BIG]
            groups = {str(x.get("breakGroup")) for x in brk if x.get("breakGroup")}
            fast = {n for x in bs for n in (x["id1"], x["id2"]) if n in set(nodes[small])}
            near = lambda P, Q: sum(1 for n in nodes[P] if any(math.dist(pos[n], pos[m]) < 0.12 for m in nodes[Q]))
            rows.append((small, other, len(bs), len(brk), len(groups), sum(x["beamStrength"] for x in brk) / 1e3, len(bs) - len(brk),
                         sum((x.get("beamSpring") or 0) for x in bs) / 1e6, sum((x.get("beamDeform") or 0) for x in bs if (x.get("beamDeform") or BIG) < BIG) / 1e3,
                         len(nodes[small]), sum(mass[n] for n in nodes[small]), tris[small], len(fast), near(small, other), near(other, small)))
        for r in sorted(rows):
            s = lambda p: p.replace(prefix + "_", "") if p != prefix else p
            cars.setdefault(label, []).append({"part": s(r[0]), "to": s(r[1]), "beams": r[2], "breakable": r[3], "groups": r[4], "breaks_kn": r[5], "never_break": r[6], "bends_kn": r[8], "nodes": r[9], "kg": r[10], "tris": r[11]})
            print(f"| {s(r[0])} | {s(r[1])} | {r[2]} | {r[3]} | {r[4]} | {r[5]:.0f} | {r[6]} | {r[7]:.1f} | {r[8]:.0f} | {r[9]} | {r[10]:.1f} | {r[11]} | {r[12]} | {r[13]} / {r[14]} |")
    if out:
        json.dump(cars, open(out, "w"), indent=1)

if __name__ == "__main__":
    main()
