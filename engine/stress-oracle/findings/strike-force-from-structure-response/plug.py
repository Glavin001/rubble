"""Which chunks a verdict frees near the strike's line (not connected through intact bonds
to a support), by their place along the strike from the contact and off its line."""
import csv, io, json, math, sys
from pathlib import Path
from collections import Counter
DT = 1 / 60
def freed(n, bonds, broken, support):
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, b in enumerate(bonds):
        if not broken[i]:
            ra, rb = find(int(b["a"])), find(int(b["b"]))
            if ra != rb: parent[ra] = rb
    held = {find(k) for k in range(n) if support[k]}
    return [find(k) not in held for k in range(n)]
for scene in sys.argv[2:]:
    ch = list(csv.DictReader(open(f"{scene}/chunks.csv")))
    T = list(csv.DictReader(open(f"{scene}/bonds.csv")))
    n = len(ch); sup = [c["support"] == "1" for c in ch]
    sets = {"static": [float(t["twin_cg"]) >= 1 for t in T], "pulse": [t["v_pulse"] == "1" for t in T], "response": [t["v_resp_cap"] == "1" for t in T], "response, line near field": [t["v_resp_line"] == "1" for t in T]}
    rec = list(Path(sys.argv[1]).glob(f"{scene}__*.json"))
    if rec:
        r = json.load(open(rec[0])); R = list(csv.DictReader(io.StringIO(r["bonds_csv"])))
        travel = float(r["stdout"].split(" after ")[1].split(" m")[0]) if " after " in r["stdout"] else 0
        sets["reference (final)"] = [x["ref_break_t"] not in ("NaN", "nan") for x in R]
    print(f"## {scene}: freed chunks within 0.25 m of the strike's line, by layer along it (along m: count, [offsets])")
    for name, br in sets.items():
        f = freed(n, T, br, sup)
        layers = {}
        for k in range(n):
            if f[k] and float(ch[k]["off"]) < 0.25:
                layers.setdefault(round(float(ch[k]["along"]), 2), []).append(round(float(ch[k]["off"]), 2))
        print(f"  {name:18} freed {sum(f):4} | " + "; ".join(f"{a}: {len(v)} {sorted(Counter(v).items())}" for a, v in sorted(layers.items())))
