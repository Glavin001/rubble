#!/usr/bin/env python3
"""Where a car's body steel is, beside reference cars': by part group, along the car, by height.

    python3 -I tools/vehicle-kit/steel_table.py SUBJECT=SUMMARY_DIR REF=SUMMARY_DIR [REF=SUMMARY_DIR ...] [--md OUT.md]

Reads neutral summaries (no reduction, seconds) and classifies every steel sheet to a catalog
part (`part_classify.py`). Only body steel is counted: the catalog's front structure, cabin and
rear structure, and, apart, its closures. Steel a reference model draws as sheet and a
generated car carries as blocks (wheels, brakes, suspension arms, seat frames, exhaust,
powertrain covers) is left out of every row and totalled once at the end: counted in, it
made a generated body look 250 kg short where it was not.

Each triangle's steel (area x gauge x density) is binned at its centre: along the car in
tenths of the wheelbase from the front axle (station 0 the front axle, 1 the rear, negative
ahead), and by height in fifths of the roof height. With one reference each row is the
subject, the reference, the difference and a verdict against BAR (the twin table's row 4:
20 %, and 2 kg for a bin lighter than 10 kg); with several, the references' least and most
and inside / under / over. Standard library only; the per-car numbers it prints stay local.
"""
import collections
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402
from part_table import load  # noqa: E402

BAR = 0.20
GROUPS = dict((p, g) for g, ps in C.CATALOG for p in ps)


def steel_bins(d, ours):
    m, n, t = load(d)
    L = C.layout(m)
    bins = collections.Counter()
    for p in m["parts"]:
        if not C.steel(p):
            continue
        f = C.Feat(p, L)
        cat = C.classify(f, ours)
        grp = GROUPS.get(cat, "other")
        rho_t = p["material"]["density"] * p["thickness_m"]
        mass = 0.0
        for k in range(p["tri_start"], p["tri_start"] + p["tri_count"]):
            a, b, c = (n[4 * i:4 * i + 3] for i in t[3 * k:3 * k + 3])
            u, v = [b[j] - a[j] for j in range(3)], [c[j] - a[j] for j in range(3)]
            cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            kg = 0.5 * (cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2) ** 0.5 * rho_t
            mass += kg
            if grp in ("other", "Closures"):
                continue
            st = (L["zf"] - (a[2] + b[2] + c[2]) / 3) / L["wb"]
            h = ((a[1] + b[1] + c[1]) / 3 - L["y0"]) / L["H"]
            bins[("station", max(-4, min(14, int(st * 10 // 1))))] += kg
            bins[("height", max(0, min(4, int(h * 5))))] += kg
            bins[("zone", ("front" if st < 0.25 else "cabin" if st < 0.85 else "rear") + (" low" if h < 0.4 else " high"))] += kg
        bins[("group", grp)] += mass
        bins[("part", cat)] += mass
    bins[("group", "body (front + cabin + rear)")] = sum(v for (k, g), v in bins.items() if k == "group" and g in ("Front structure", "Cabin", "Rear structure"))
    return bins


def label(key):
    k, v = key
    if k == "station":
        return f"station {v / 10:+.1f} to {(v + 1) / 10:+.1f}"
    if k == "height":
        return f"height {v * 20} to {v * 20 + 20} % of the roof"
    return str(v)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    md = sys.argv[sys.argv.index("--md") + 1] if "--md" in sys.argv else None
    a = [x for x in a if x != md]
    (sname, sdir), refs = a[0].split("=", 1), [x.split("=", 1) for x in a[1:]]
    S = steel_bins(sdir, True)
    R = [steel_bins(d, False) for _, d in refs]
    out = [f"# body steel: {sname} against {', '.join(n for n, _ in refs)}", ""]
    passed = total = 0
    for kind, title in (("group", "By group (kg)"), ("zone", "By zone (kg): front ahead of station 0.25, rear behind 0.85; low under 40 % of the roof"),
                        ("station", "Along the car (kg a tenth of the wheelbase; 0 the front axle, 1 the rear)"), ("height", "By height (kg)"), ("part", "By catalog part (kg)")):
        keys = sorted({k for b in [S] + R for k in b if k[0] == kind}, key=lambda k: (k[1] if kind in ("station", "height") else 0, str(k[1])))
        out += [f"## {title}", ""]
        if len(R) == 1:
            out += [f"| | {sname} | {refs[0][0]} | difference | |", "|---|---:|---:|---:|---|"]
        else:
            out += [f"| | {sname} | references | |", "|---|---:|---:|---|"]
        for k in keys:
            s, rs = S.get(k, 0.0), [b.get(k, 0.0) for b in R]
            if max([s] + rs) < 0.5:
                continue
            judged = kind in ("zone", "station", "height") or k[1].startswith("body")
            if len(R) == 1:
                r = rs[0]
                ok = abs(s - r) <= max(BAR * r, 2.0 if r < 10 else 0)
                v = ("pass" if ok else "FAIL") if judged else ""
                out.append(f"| {label(k)} | {s:.1f} | {r:.1f} | {s - r:+.1f} ({100 * (s - r) / max(r, 1e-9):+.0f} %) | {v} |")
            else:
                lo, hi = min(rs), max(rs)
                ok = 0.8 * lo <= s <= 1.25 * hi
                v = ("inside" if lo <= s <= hi else "under" if s < lo else "over") + ("" if ok or not judged else " FAIL")
                out.append(f"| {label(k)} | {s:.1f} | {lo:.1f} to {hi:.1f} | {v} |")
            if judged:
                passed, total = passed + ok, total + 1
        out.append("")
    out.append(f"**{passed} of {total} judged rows pass** (zones, stations, heights and the body's total; a range row passes inside 0.8 of the least to 1.25 of the most)")
    text = "\n".join(out) + "\n"
    if md:
        open(md, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
