#!/usr/bin/env python3
"""Two builds of a twin compared row by row: which rows a change moved, and which left or
entered the reference cars' range.

    python3 -I tools/vehicle-kit/rowcmp.py A_DIR[,A_DIR...] B_DIR[,B_DIR...] REF_DIR OTHER_REF_DIR ...

Each A/B list is one build's meshes (`floors.sh` layouts, `x4,x6,...`), each holding
`<scenario>-<speed>.json` from `crash_ref`; REF_DIR the car the twin recreates, the others the
further references (as `twin_score.py`, whose rows, scales and loader this uses). Per crash and
row: the reference, the range of all references, each build's median ± spread over its meshes,
each build's gap to the reference in row scales, and LEFT / ENTERED where a build's median
crossed the range's edge. Read it after `twin_score.py` says the distance moved: it names the
rows that moved it, so a change that helps one crash and hurts another is seen. Standard library.
"""
import importlib.util
import os
import sys

spec = importlib.util.spec_from_file_location("ts", os.path.join(os.path.dirname(os.path.abspath(__file__)), "twin_score.py"))
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)


def rows(meshes, refs):
    out = {}
    for c in ts.CRASHES:
        tv_all = [ts.load(d, c) for d in meshes]
        rv_all = {d: ts.load(d, c) for d in refs}
        if any(t is None for t in tv_all) or any(r is None for r in rv_all.values()):
            continue
        for lab, k, s, fl in ts.ROWS:
            if any(k not in t for t in tv_all) or any(k not in r for r in rv_all.values()):
                continue
            tv = [t[k] * s for t in tv_all]
            rv = {d: r[k] * s for d, r in rv_all.items()}
            lo, hi = min(rv.values()), max(rv.values())
            out[(c, lab)] = (ts.median(tv), max(tv) - min(tv), rv[refs[0]], lo, hi, max(hi - lo, fl))
    return out


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    a_dirs, b_dirs, refs = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3:]
    a, b = rows(a_dirs, refs), rows(b_dirs, refs)
    print(f"{'row':30} {'ref':>7} {'range':>15} | {'A':>16} | {'B':>16}  gap A  gap B")
    for k in a:
        if k not in b:
            continue
        m1, s1, r, lo, hi, sc = a[k]
        m2, s2 = b[k][0], b[k][1]
        ina, inb = lo <= m1 <= hi, lo <= m2 <= hi
        flag = "" if ina == inb else (" LEFT" if ina else " ENTERED")
        print(f"{k[0] + ' ' + k[1]:30} {r:7.1f} {lo:7.1f}-{hi:7.1f} | {m1:7.1f} ±{s1:6.1f} | {m2:7.1f} ±{s2:6.1f}  {abs(m1 - r) / sc:5.2f}  {abs(m2 - r) / sc:5.2f}{flag}")


if __name__ == "__main__":
    main()
