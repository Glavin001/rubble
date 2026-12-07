#!/usr/bin/env python3
"""Where a crash gives way: the beams crossing a cut, by part and height, their strength and
how far they shortened, twin beside reference.

    python3 -I tools/vehicle-kit/crash_trace.py CUT RUN[,RUN...] [--side l|r|both] [--part P]
            [--at 15,25,45,95] [--bands 0.3,0.6,0.9,1.2] [--beams N]

CUT is `z=-0.7` (a plane across the car, z along it), `x=0.4` (a plane along the car, x across
it, + left: what carries a side impact across the cabin; only crossings between --span LO,HI
along the car, default -2.2,-0.4) or `node=NAME` (the beams at one node).
Each RUN is `LABEL:CAR_DIR:OUTLINES_JSON`: the reduced car (`coarse.json` in CAR_DIR, for beams and rest) and a
`crash_outlines ... --positions --moments ...` file of the same car in a crash (positions
named by its `node_names`, the spawned order). For a plane, every normal beam crossing it on the side asked
(x > 0.25 m is left), grouped by part and by the height where it crosses: the axial strength
(sum of yield x |cos| to the cut's normal, kN) and the strength-weighted change of length at
each moment (mm; negative is shorter). With --beams N, the N strongest beams of --part (or of
every group) listed one by one. For a node: each beam at it, its direction, length, yield and
change of length. Read: a group the reference holds (little change) and the twin gives up
(hundreds of mm) at the same place and moment names where the twin is weaker; then compare the
groups' strengths at rest. Standard library only; prints what the files hold, so per-car
numbers stay local.
"""
import json
import math
import sys
from collections import defaultdict


def load(spec):
    label, car, outl = spec.split(":", 2)
    c = json.load(open(f"{car}/coarse.json"))
    d = json.load(open(outl))
    if "node_names" not in d:
        sys.exit(f"{outl}: no node_names (rerun crash_outlines --positions): positions are not in coarse.json order")
    names = d["node_names"][0]
    M = d["moments"]
    P = [m["positions"][0] for m in M]
    idx = {n: i for i, n in enumerate(names)}
    missing = [q["name"] for q in c["nodes"] if q["name"] not in idx]
    if len(P[0]) != len(names) or missing:
        sys.exit(f"{label}: {len(P[0])} positions, {len(names)} names, {len(missing)} coarse nodes unnamed: not the same car")
    return label, c, idx, P, [m["after_impact_ms"] for m in M]


def main():
    a = sys.argv[1:]
    opt = {"--side": "l", "--part": None, "--at": "15,25,45,95", "--bands": "0.3,0.6,0.9,1.2", "--beams": "0", "--span": "-2.2,-0.4"}
    for k in list(opt):
        if k in a:
            i = a.index(k)
            opt[k] = a[i + 1]
            del a[i:i + 2]
    if len(a) != 2:
        sys.exit(__doc__)
    cut, runs = a[0], [load(s) for s in a[1].split(",")]
    at = [float(t) for t in opt["--at"].split(",")]
    edges = [float(h) for h in opt["--bands"].split(",")]
    band = lambda y: next((f"<{e:g}" for e in edges if y < e), f">{edges[-1]:g}")
    on_side = lambda x: {"l": x > 0.25, "r": x < -0.25}.get(opt["--side"], True)
    lo, hi = (float(v) for v in opt["--span"].split(","))
    for label, c, idx, P, T in runs:
        rest = {q["name"]: q["pos"] for q in c["nodes"]}
        ks = [min(range(len(T)), key=lambda k: abs(T[k] - t)) for t in at]
        L = lambda k, p, q: math.dist(P[k][idx[p]], P[k][idx[q]])
        dl = lambda p, q: [1e3 * (L(k, p, q) - L(0, p, q)) for k in ks]
        head = " ".join(f"{T[k]:>6.0f}" for k in ks)
        if cut.startswith("node="):
            n = cut[5:]
            print(f"== {label}: beams at {n} (unit direction, length mm, yield kN; change mm at ms {head})")
            rows = [(b["yield_n"] or 0, b["b"] if b["a"] == n else b["a"], b) for b in c["beams"] if n in (b["a"], b["b"])]
            for y, o, b in sorted(rows, key=lambda r: -r[0]):
                v = [rest[o][i] - rest[n][i] for i in range(3)]
                ln = math.hypot(*v)
                print(f"  {o:>8} {b['part']:10} {b['kind']:8} ({', '.join(f'{x / ln:+.2f}' for x in v)}) {1e3 * ln:5.0f} {y / 1e3:6.1f}  "
                      + " ".join(f"{x:+6.0f}" for x in dl(n, o)))
            continue
        ax, z = (0 if cut.startswith("x=") else 2), float(cut.split("=", 1)[1])
        keep = (lambda w: lo <= w <= hi) if ax == 0 else on_side
        groups = defaultdict(lambda: [0.0, [0.0] * len(ks), []])
        for b in c["beams"]:
            if b["kind"] != "normal" or not b["yield_n"]:
                continue
            p, q = rest[b["a"]], rest[b["b"]]
            if (p[ax] - z) * (q[ax] - z) >= 0:
                continue
            t = (z - p[ax]) / (q[ax] - p[ax])
            w, y = p[2 - ax] + t * (q[2 - ax] - p[2 - ax]), p[1] + t * (q[1] - p[1])
            if not keep(w):
                continue
            f = b["yield_n"] * abs(q[ax] - p[ax]) / math.dist(p, q)
            g = groups[(b["part"], band(y))]
            d = dl(b["a"], b["b"])
            g[0] += f
            g[1] = [s + f * x for s, x in zip(g[1], d)]
            g[2].append((f, b, y, d))
        where = f"x = {z:+.2f}, z {lo:+.2f} to {hi:+.2f}" if ax == 0 else f"z = {z:+.2f}, side {opt['--side']}"
        print(f"== {label}: cut {where}: axial strength kN; strength-weighted change mm at ms {head}")
        for (part, hb), (f, s, bs) in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            print(f"  {part:12} {hb:6} {len(bs):3} beams {f / 1e3:7.1f}  " + " ".join(f"{x / f:+6.0f}" for x in s))
            if int(opt["--beams"]) and (opt["--part"] in (None, part)):
                for fb, b, y, d in sorted(bs, key=lambda r: -r[0])[:int(opt["--beams"])]:
                    print(f"      {b['a']:>8}-{b['b']:<8} y {y:.2f} {fb / 1e3:6.1f} kN  " + " ".join(f"{x:+6.0f}" for x in d))
        print(f"  total {sum(g[0] for g in groups.values()) / 1e3:.0f} kN")


if __name__ == "__main__":
    main()
