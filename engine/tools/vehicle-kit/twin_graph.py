#!/usr/bin/env python3
"""Rungs 2 and 3 of the twin ladder: the same beams, and the same strength, as the reference?

    python3 -I tools/vehicle-kit/twin_graph.py TWIN_COARSE REF_COARSE [--near M] [--worst N]

Both are reduced cars' `coarse.json`. Body beams only (both nodes `b<digit>...`). Nodes are
matched as `twin_nodes.py` does (each reference node to its nearest twin node, kept within
--near, default 0.05 m).

Rung 2, beams: of the reference's body beams whose both ends are matched, how many the twin has
between the matched nodes; the twin's body beams between matched nodes the reference does not
have; and per present beam the twin's yield and stiffness over the reference's (median, and the
share within 20 %), with the worst N (default 12) listed by node pair.

Rung 3, strength by plane: at planes square to the car every 0.2 m (summary z), the sum of
yield x |cos| along the car of the body beams crossing each plane, and the same across (x) at
planes along the car's left side: twin over reference per plane. A section far from 1 names
where the kit's steel or layout differs, without a crash.

Prints ratios and node names only. Standard library only.
"""
import json
import math
import sys


def load(path):
    c = json.load(open(path))
    P = {n["name"]: n["pos"] for n in c["nodes"] if n["name"][:1] == "b" and n["name"][1:2].isdigit()}
    B = {}
    for b in c["beams"]:
        if b["a"] in P and b["b"] in P:
            y = b.get("yield_n") or 0.0
            B[frozenset((b["a"], b["b"]))] = (y if y < 1e12 else 0.0, b.get("spring") or b.get("k") or 0.0)
    return P, B


def plane_sum(P, B, axis, at, lim=None):
    s = 0.0
    for e, (y, _) in B.items():
        a, b = tuple(e)
        pa, pb = P[a], P[b]
        if (pa[axis] - at) * (pb[axis] - at) >= 0:
            continue
        if lim and not lim(pa, pb):
            continue
        d = [pb[i] - pa[i] for i in range(3)]
        L = math.sqrt(sum(v * v for v in d)) or 1.0
        s += y * abs(d[axis]) / L
    return s


def main():
    a = sys.argv[1:]
    near, worst = 0.05, 12
    for flag in ("--near", "--worst"):
        if flag in a:
            i = a.index(flag)
            v = a[i + 1]
            del a[i:i + 2]
            near, worst = (float(v), worst) if flag == "--near" else (near, int(v))
    if len(a) != 2:
        sys.exit(__doc__)
    PT, BT = load(a[0])
    PR, BR = load(a[1])
    m = {}
    for k, p in PR.items():
        d, t = min((math.dist(p, q), j) for j, q in PT.items())
        if d <= near:
            m[k] = t
    inv = {}
    for k, t in m.items():
        inv.setdefault(t, k)
    ref_both = [e for e in BR if all(x in m for x in e)]
    present = [e for e in ref_both if frozenset(m[x] for x in e) in BT]
    tw_both = [e for e in BT if all(x in inv for x in e)]
    extra = [e for e in tw_both if frozenset(inv[x] for x in e) not in BR]
    print(f"rung 2, beams (nodes matched within {1e3 * near:.0f} mm: {len(m)} of {len(PR)})")
    print(f"  reference body beams between matched nodes: {len(ref_both)}; the twin has {len(present)} ({100 * len(present) / max(1, len(ref_both)):.0f} %)")
    print(f"  twin body beams between matched nodes the reference lacks: {len(extra)} of {len(tw_both)}")
    rat = []
    for e in present:
        yr, kr = BR[e]
        yt, kt = BT[frozenset(m[x] for x in e)]
        if yr > 0 and yt > 0:
            rat.append((yt / yr, kt / kr if kr else math.nan, "-".join(sorted(e)), yr))
    if rat:
        ys = sorted(r[0] for r in rat)
        ks = sorted(r[1] for r in rat if r[1] == r[1])
        print(f"  yield twin/ref: median {ys[len(ys) // 2]:.2f}, within 20 %: {sum(0.8 <= v <= 1.25 for v in ys)} of {len(ys)}"
              + (f"; stiffness median {ks[len(ks) // 2]:.2f}" if ks else ""))
        print(f"  worst by |log yield ratio| x reference yield (ref names):")
        for r in sorted(rat, key=lambda r: -abs(math.log(r[0])) * r[3])[:worst]:
            print(f"    {r[2]:14} yield x{r[0]:.2f}  ({r[3] / 1e3:.0f} kN in the reference)")
    print("\nrung 3, strength by plane (twin / reference; sum of yield x |cos| of body beams crossing)")
    zs = [round(z * 0.2, 2) for z in range(int(min(p[2] for p in PR.values()) / 0.2) + 1, int(max(p[2] for p in PR.values()) / 0.2) + 1)]
    bad = 0
    for z in zs:
        t, r = plane_sum(PT, BT, 2, z), plane_sum(PR, BR, 2, z)
        f = t / r if r else math.nan
        bad += not (0.8 <= f <= 1.25)
        print(f"  along, z {z:+.1f}: x{f:.2f}{'' if 0.8 <= f <= 1.25 else '  <--'}")
    for x in (0.3, 0.5, 0.7):
        for lo, hi in ((-0.8, 0.0), (-2.4, -0.8), (-3.8, -2.4)):
            lim = lambda pa, pb, lo=lo, hi=hi: lo <= (pa[2] + pb[2]) / 2 <= hi
            t, r = plane_sum(PT, BT, 0, x, lim), plane_sum(PR, BR, 0, x, lim)
            f = t / r if r else math.nan
            bad += not (0.8 <= f <= 1.25)
            print(f"  across, x {x:.1f}, z {lo:+.1f}..{hi:+.1f}: x{f:.2f}{'' if 0.8 <= f <= 1.25 else '  <--'}")
    print(f"  planes outside 0.8-1.25: {bad}")


if __name__ == "__main__":
    main()
