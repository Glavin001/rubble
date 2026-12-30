#!/usr/bin/env python3
"""Which parts of a car can be seen: at rest, with its closures off, and from below.

    python3 -I tools/vehicle-kit/part_seen.py SUMMARY_DIR OUT.json          (one car, a minute or two)
    python3 -I tools/vehicle-kit/part_seen.py --table A.json B.json ... [--md OUT.md]

A part a crash never loads may still be one a viewer sees, so load (`part_need.py`) decides
how a part is carried and this decides whether it is drawn. Every surface of the car (steel
and not) is sampled at its triangles' centres (every `STEP`th triangle) and looked at from
ten directions (both sides, front, rear, above, below, four upper corners) with a depth
buffer of `PIX` m: a sample is seen when nothing is nearer in its pixel. Glass is taken as
clear. Three counts per catalog part (`part_classify.py`; the rest by its named group):

    rest      seen from outside as the car stands (through the glass too)
    opened    seen only once the closures are off (doors, hood, trunk lid, fenders, bumper
              covers): what a crash that tears a closure away reveals
    below     seen from underneath

as square metres and as a share of the part's own surface. With `--table` the cars' counts
become ranges and a verdict: DRAWN (at least `SEEN` m2 seen at rest or from below in most
cars), REVEALED (that much only once opened), HIDDEN. Standard library only; one car's
numbers stay local.
"""
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402
import part_table as T  # noqa: E402

STEP, PIX, NEAR, SEEN = 3, 0.02, 0.025, 0.05
VIEWS = [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0), (1, 0.6, 1), (-1, 0.6, 1), (1, 0.6, -1), (-1, 0.6, -1)]
COVER = ("bumper", "fascia", "grill", "lamp", "light", "bmpr")


def basis(d):
    n = sum(c * c for c in d) ** 0.5
    w = [c / n for c in d]
    a = (0.0, 1.0, 0.0) if abs(w[1]) < 0.9 else (1.0, 0.0, 0.0)
    u = [a[1] * w[2] - a[2] * w[1], a[2] * w[0] - a[0] * w[2], a[0] * w[1] - a[1] * w[0]]
    un = sum(c * c for c in u) ** 0.5
    u = [c / un for c in u]
    v = [w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2], w[0] * u[1] - w[1] * u[0]]
    return u, v, w


def seen(pts, keep, views):
    """indices of the samples (among `keep`) nearest the eye in their pixel, per view"""
    out = []
    for d in views:
        u, v, w = basis(d)
        near, pix = {}, {}
        for i in keep:
            x, y, z = pts[i]
            k = (int((x * u[0] + y * u[1] + z * u[2]) / PIX), int((x * v[0] + y * v[1] + z * v[2]) / PIX))
            dep = x * w[0] + y * w[1] + z * w[2]  # larger is nearer the eye (the eye is at +d)
            pix[i] = (k, dep)
            if dep > near.get(k, -1e9):
                near[k] = dep
        out.append({i for i, (k, dep) in pix.items() if dep >= near[k] - NEAR})
    return out


def one(d, out):
    m, n, t = T.load(d)
    L = C.layout(m)
    pts, area, cat, opened = [], [], [], []
    total = collections.Counter()
    for p in m["parts"]:
        if not p.get("tri_count") or p.get("excluded"):
            continue
        mt = p.get("material") or {}
        st = C.steel(p)
        if not st and 2300 <= (mt.get("density") or 0) <= 2700 and p["kind"] == "shell":
            continue  # glass: clear
        c = C.classify(C.Feat(p, L), False) if st else "not steel (trim, plastics, rubber)"
        off = (st and c in dict(C.CATALOG)["Closures"]) or (not st and any(w in p["name"].lower() for w in COVER))
        for k in range(p["tri_start"], p["tri_start"] + p["tri_count"], STEP):
            a, b, e = (n[4 * j:4 * j + 3] for j in t[3 * k:3 * k + 3])
            u, v = [b[i] - a[i] for i in range(3)], [e[i] - a[i] for i in range(3)]
            cr = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            ar = 0.5 * STEP * (cr[0] ** 2 + cr[1] ** 2 + cr[2] ** 2) ** 0.5
            pts.append(((a[0] + b[0] + e[0]) / 3, (a[1] + b[1] + e[1]) / 3, (a[2] + b[2] + e[2]) / 3))
            area.append(ar), cat.append(c), opened.append(off)
            total[c] += ar
    every = range(len(pts))
    rest = seen(pts, every, VIEWS)
    below = rest[5]
    rest_all = set().union(*rest)
    inner = [i for i in every if not opened[i]]
    open_all = set().union(*seen(pts, inner, VIEWS)) - rest_all
    res = {c: dict(area=total[c], rest=0.0, opened=0.0, below=0.0) for c in total}
    for name, s in (("rest", rest_all), ("opened", open_all), ("below", below)):
        for i in s:
            res[cat[i]][name] += area[i]
    json.dump(res, open(out, "w"), indent=1)
    print(f"{d}: {len(pts)} samples, {sum(total.values()):.0f} m2 of surface, {sum(r['rest'] for r in res.values()):.0f} m2 seen at rest")


def table(files, md):
    cars = [json.load(open(f)) for f in files]
    rng = lambda vs, f: f(min(vs)) if len(vs) == 1 else f"{f(min(vs))} to {f(max(vs))}"
    f2 = lambda v: f"{v:.2f}"
    rows = []
    for c in sorted({k for x in cars for k in x}):
        have = [x[c] for x in cars if c in x]
        most = lambda key: sum(key(h) >= SEEN for h in have) * 2 > len(have)
        verdict = "DRAWN" if most(lambda h: max(h["rest"], h["below"])) else "REVEALED" if most(lambda h: h["opened"]) else "HIDDEN"
        rows.append((["DRAWN", "REVEALED", "HIDDEN"].index(verdict), -max(h["rest"] for h in have),
                     f"| {c} | {len(have)} | {rng([h['area'] for h in have], f2)} | {rng([h['rest'] for h in have], f2)} | {rng([h['opened'] for h in have], f2)} | {rng([h['below'] for h in have], f2)} | {verdict} |"))
    out = [f"# which parts can be seen ({len(cars)} cars; m2 of surface, both faces counted where both are seen)", "",
           "| part | in cars | surface m2 | seen at rest | more with closures off | seen from below | |", "|---|---:|---:|---:|---:|---:|---|"] + [r[2] for r in sorted(rows)]
    text = "\n".join(out) + "\n"
    if md:
        open(md, "w").write(text)
    print(text)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--table":
        md = a[a.index("--md") + 1] if "--md" in a else None
        table([x for x in a[1:] if x not in ("--md", md)], md)
    else:
        one(a[0], a[1])
