#!/usr/bin/env python3
"""Rung 1 of the twin ladder: is the twin's node layout its reference's?

    python3 -I tools/vehicle-kit/twin_nodes.py TWIN_COARSE REF_COARSE [--match OUT.json] [--near M]

Both files are reduced cars' `coarse.json` (`fe_convert --out`). Body nodes only (named
`b<digit>...`). For every reference node the nearest twin node, and the other way; prints the
distances (median, p90, max), how many reference nodes have no twin node within NEAR (default
0.10 m), and per region (front / cabin / rear by the summary's z, low / mid / high by its y) the
counts of both cars. `--match` writes {ref node: [twin node, distance m]} for the later rungs.

A twin built from its reference's parts should have its reference's layout before any crash is
run: when the nodes differ, each chord crosses different steel and every crash row is a
different accident of placement. Standard library only; prints distances and counts, no
coordinates of the reference.
"""
import json
import math
import sys


def body(path):
    c = json.load(open(path))
    return {n["name"]: n["pos"] for n in c["nodes"] if n["name"][:1] == "b" and n["name"][1:2].isdigit()}


def nearest(p, pts):
    return min(((math.dist(p, q), k) for k, q in pts.items()), default=(math.inf, None))


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))] if s else math.nan


def region(p):
    x, y, z = p
    return ("front" if z > 0.0 else "cabin" if z > -2.6 else "rear") + "/" + ("low" if y < 0.6 else "mid" if y < 1.0 else "high")


def main():
    a = sys.argv[1:]
    near, out = 0.10, None
    for flag in ("--near", "--match"):
        if flag in a:
            i = a.index(flag)
            v = a[i + 1]
            del a[i:i + 2]
            near, out = (float(v), out) if flag == "--near" else (near, v)
    if len(a) != 2:
        sys.exit(__doc__)
    tw, rf = body(a[0]), body(a[1])
    r2t = {k: nearest(p, tw) for k, p in rf.items()}
    t2r = {k: nearest(p, rf) for k, p in tw.items()}
    d1 = [d for d, _ in r2t.values()]
    d2 = [d for d, _ in t2r.values()]
    print(f"body nodes: twin {len(tw)}, reference {len(rf)}")
    print(f"  reference -> nearest twin: median {1e3 * pct(d1, 0.5):.0f} mm, p90 {1e3 * pct(d1, 0.9):.0f}, max {1e3 * max(d1):.0f}")
    print(f"  twin -> nearest reference: median {1e3 * pct(d2, 0.5):.0f} mm, p90 {1e3 * pct(d2, 0.9):.0f}, max {1e3 * max(d2):.0f}")
    print(f"  reference nodes with no twin node within {1e3 * near:.0f} mm: {sum(d > near for d in d1)} of {len(rf)}")
    print(f"  twin nodes with no reference node within {1e3 * near:.0f} mm: {sum(d > near for d in d2)} of {len(tw)}")
    regs = sorted({region(p) for p in list(tw.values()) + list(rf.values())})
    print(f"\n  {'region':14}{'twin':>6}{'ref':>6}{'ref unmatched':>15}")
    for g in regs:
        nt = sum(region(p) == g for p in tw.values())
        nr = sum(region(p) == g for p in rf.values())
        un = sum(region(p) == g and r2t[k][0] > near for k, p in rf.items())
        print(f"  {g:14}{nt:6}{nr:6}{un:15}")
    if out:
        json.dump({k: [t, round(d, 4)] for k, (d, t) in r2t.items()}, open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
