#!/usr/bin/env python3
"""The twin's node-beam body over its reference's, at rest: one picture of rungs 1 to 3.

    python3 -I tools/vehicle-kit/twin_overlay.py TWIN_COARSE REF_COARSE OUT.svg [--near M]

Side view (left half of the car, x >= 0) above a top view. The reference's body beams in grey,
the twin's coloured by its yield over the reference beam between the matched nodes (nodes
matched as `twin_graph.py`, within --near, default 0.05 m): blue weaker, grey within 20 %, red
stronger (full colour at 3x); a twin beam the reference lacks in black, dashed. A reference node
with no twin node within reach is a red ring. Line width follows the beam's yield. The picture
holds the reference's geometry: it stays local (`engine/out/`). Standard library only.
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
            B[frozenset((b["a"], b["b"]))] = y if y < 1e12 else 0.0
    return P, B


def colour(r):
    t = max(-1.0, min(1.0, math.log(r) / math.log(3.0))) if r > 0 else -1.0
    if abs(t) < math.log(1.25) / math.log(3.0):
        return "#9a9a9a"
    if t > 0:
        return f"rgb({200 + int(55 * t)},{int(160 * (1 - t))},{int(160 * (1 - t))})"
    return f"rgb({int(160 * (1 + t))},{int(160 * (1 + t))},{200 - int(55 * t)})"


def main():
    a = sys.argv[1:]
    near = 0.05
    if "--near" in a:
        i = a.index("--near")
        near = float(a[i + 1])
        del a[i:i + 2]
    if len(a) != 3:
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
    S, W = 220.0, 1100
    zs = [p[2] for p in PR.values()]
    z0, z1 = max(zs) + 0.2, min(zs) - 0.2
    views = [("side (left half)", lambda p: (p[2], p[1]), 1.7), ("top (left half)", lambda p: (p[2], p[0]), 1.1)]
    H = sum(int(v[2] * S) + 40 for v in views) + 40
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="13">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    y0 = 30
    for title, proj, hgt in views:
        h = int(hgt * S)
        X = lambda p: 40 + (z0 - proj(p)[0]) * S * (W - 80) / ((z0 - z1) * S)
        Y = lambda p: y0 + h - 10 - proj(p)[1] * S * 0.9
        out.append(f'<text x="40" y="{y0 - 8}" font-weight="bold">{title}: front to the left; reference grey, twin by yield over the reference (blue weaker, red stronger), black dashed: twin only</text>')
        def line(pa, pb, col, w, dash=""):
            out.append(f'<line x1="{X(pa):.1f}" y1="{Y(pa):.1f}" x2="{X(pb):.1f}" y2="{Y(pb):.1f}" stroke="{col}" stroke-width="{w:.2f}" stroke-linecap="round"{dash}/>')
        for e, y in BR.items():
            pa, pb = (PR[x] for x in e)
            if pa[0] >= -0.02 and pb[0] >= -0.02:
                line(pa, pb, "#dddddd", 0.6 + 2.5 * math.sqrt(y / 2e5))
        for e, y in BT.items():
            pa, pb = (PT[x] for x in e)
            if pa[0] < -0.02 or pb[0] < -0.02:
                continue
            r = frozenset(inv.get(x) for x in e)
            if None not in r and r in BR and BR[r] > 0:
                line(pa, pb, colour(y / BR[r] if y > 0 else 1e-3), 0.6 + 2.5 * math.sqrt(y / 2e5))
            else:
                line(pa, pb, "#222222", 0.5 + 2.0 * math.sqrt(y / 2e5), ' stroke-dasharray="3,3"')
        for k, p in PR.items():
            if p[0] >= -0.02 and k not in m:
                out.append(f'<circle cx="{X(p):.1f}" cy="{Y(p):.1f}" r="5" fill="none" stroke="#d00" stroke-width="1.5"/>')
        y0 += h + 40
    out.append("</svg>")
    open(a[2], "w").write("\n".join(out))
    print(f"wrote {a[2]}: {len(m)} of {len(PR)} reference nodes matched within {1e3 * near:.0f} mm")


if __name__ == "__main__":
    main()
