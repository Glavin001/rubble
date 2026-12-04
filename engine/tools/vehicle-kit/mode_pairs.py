#!/usr/bin/env python3
"""Pair a twin's body modes with its reference's by shape (the Modal Assurance Criterion).

    python3 -I tools/vehicle-kit/mode_pairs.py REF.json TWIN.json [REF_COARSE TWIN_COARSE] [--near M] [--count N]

The files are `kit_stiffness`'s with `KIT_MODE_SHAPES=DIR` (the body's nodes and its modes of
1 Hz or more, each with its shape). Reference nodes are matched to the twin's nearest body node
within --near (default 0.05 m), at the positions of the two cars' `coarse.json` when given (the
rest layout, as `twin_nodes.py`; the settled templates are each turned and sagged a little,
which left 69 of 165 matched); the shapes are compared on the matched nodes only:

    MAC(r, t) = (r . t)^2 / ((r . r)(t . t))

1 is the same shape, 0 unrelated; above 0.9 is the usual bar for "the same mode", 0.6-0.9 alike.
For each of the reference's lowest --count modes (default 8): the twin's mode of highest MAC, its
frequency over the reference's, and whether that twin mode is also the reference mode's in
return (a pair both ways). Printed: ratios and MACs only (the cars' own frequencies stay local).
Standard library only.
"""
import json
import math
import sys


def main():
    a = sys.argv[1:]
    near, count = 0.05, 8
    for flag in ("--near", "--count"):
        if flag in a:
            i = a.index(flag)
            v = a[i + 1]
            del a[i:i + 2]
            if flag == "--near":
                near = float(v)
            else:
                count = int(v)
    if len(a) not in (2, 4):
        sys.exit(__doc__)
    R, T = json.load(open(a[0])), json.load(open(a[1]))
    rp = [p for _, p in R["nodes"]]
    tp = [p for _, p in T["nodes"]]
    if len(a) == 4:
        at = [{n["name"]: n["pos"] for n in json.load(open(f))["nodes"]} for f in a[2:]]
        rp = [at[0].get(nm) for nm, _ in R["nodes"]]
        tp = [at[1].get(nm) for nm, _ in T["nodes"]]
    pairs = []  # (ref node index, twin node index)
    for i, p in enumerate(rp):
        if p is None:
            continue
        d, j = min((math.dist(p, q), j) for j, q in enumerate(tp) if q is not None)
        if d <= near:
            pairs.append((i, j))

    def vec(mode, which):
        s = mode["shape"]
        return [s[3 * (i if which == 0 else j) + k] for i, j in pairs for k in range(3)]

    def mac(x, y):
        xy = sum(p * q for p, q in zip(x, y))
        return xy * xy / ((sum(p * p for p in x) * sum(q * q for q in y)) or 1e-300)

    rm = R["modes"][:count]
    tm = T["modes"][:count + 6]
    rv = [vec(m, 0) for m in rm]
    tv = [vec(m, 1) for m in tm]
    M = [[mac(x, y) for y in tv] for x in rv]
    print(f"{len(pairs)} of {len(R['nodes'])} reference body nodes matched within {1e3 * near:.0f} mm")
    print("  ref mode  twin mode  MAC   f twin / f ref  both ways")
    good = 0
    for i, row in enumerate(M):
        j = max(range(len(row)), key=lambda k: row[k])
        back = max(range(len(M)), key=lambda k: M[k][j]) == i
        good += row[j] >= 0.9 and back
        print(f"  {i + 1:8}  {j + 1:9}  {row[j]:.2f}  {tm[j]['hz'] / rm[i]['hz']:14.2f}  {'yes' if back else 'no'}")
    print(f"  {good} of {len(M)} reference modes have a twin mode of MAC >= 0.9 paired both ways")


if __name__ == "__main__":
    main()
