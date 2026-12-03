#!/usr/bin/env python3
"""Which body parts a car needs: each catalog part's share of the load its body can carry.

    python3 -I tools/vehicle-kit/part_need.py NAME=SUMMARY_DIR [NAME=SUMMARY_DIR ...] [--md OUT.md]

A finite-element model draws a thousand sheets; a node-beam car of a few hundred nodes
cannot and need not. A sheet matters to a crash by the force it can carry across a section
of the car, and by its mass. For each car (a neutral summary) every steel sheet is
classified to a catalog part (`part_classify.py`) and the car is cut by planes:

    along   normal to the car's length, every tenth of the wheelbase (frontal and rear crashes)
    across  normal to its width, at the centre line and at 0.45 of the half width either side
            (side crashes: the cross members, floor, roof, firewall)
    up      horizontal, at 0.3, 0.5, 0.7 and 0.85 of the roof height (the pillars: roof crush,
            the door ring)

On each plane a part's force is the steel it puts across the plane (cut length x gauge, times
how far the sheet runs along the plane's normal) times its flow stress; its share is that over the force of all the body's steel on the plane.
Running gear, powertrain, seats and trim (the `other_` groups) are left out: a node-beam
car carries them as blocks.

Per part, over the cars: its mass, and its largest share on any plane of each direction.
A part is NEEDED when in most of the cars it carries at least 5 % of some plane; FOLD when
it never does but weighs at least 1 % of the body (its steel goes into the host part's
gauge or rides as mass); DROP otherwise. With one car the numbers are that car's and stay
local; with several the table is ranges and may be committed. Standard library only.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402
import part_table as T  # noqa: E402

NEED, MASS = 0.05, 0.01


def car(d, ours):
    m, n, t = T.load(d)
    L = C.layout(m)
    P = lambda j: (n[4 * j], n[4 * j + 1], n[4 * j + 2])
    planes = [("along", 2, L["zf"] - s * L["wb"] / 10) for s in range(-3, 14)]
    planes += [("across", 0, x * L["hw"]) for x in (-0.45, 0.0, 0.45)]
    planes += [("up", 1, L["y0"] + h * L["H"]) for h in (0.3, 0.5, 0.7, 0.85)]
    force = [collections.Counter() for _ in planes]
    mass = collections.Counter()
    for p in m["parts"]:
        if not C.steel(p):
            continue
        cat = C.classify(C.Feat(p, L), ours)
        if cat.startswith("other"):
            continue
        mass[cat] += p["mass_kg"]
        ft = T.flow(p) * p["thickness_m"]
        for k in range(p["tri_start"], p["tri_start"] + p["tri_count"]):
            tri = [P(j) for j in t[3 * k:3 * k + 3]]
            u, v = [tri[1][c] - tri[0][c] for c in range(3)], [tri[2][c] - tri[0][c] for c in range(3)]
            nrm = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            nl = sum(c * c for c in nrm) ** 0.5 or 1.0
            for i, (_, ax, at) in enumerate(planes):
                if min(q[ax] for q in tri) >= at or max(q[ax] for q in tri) <= at:
                    continue
                pts = []
                for u, v in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                    if (u[ax] - at) * (v[ax] - at) < 0:
                        s = (at - u[ax]) / (v[ax] - u[ax])
                        pts.append([u[c] + s * (v[c] - u[c]) for c in range(3)])
                if len(pts) == 2:
                    # a sheet carries force in its own plane: the part of it along the plane's normal
                    along = (1.0 - (nrm[ax] / nl) ** 2) ** 0.5
                    force[i][cat] += ft * along * sum((pts[0][c] - pts[1][c]) ** 2 for c in range(3)) ** 0.5
    share = collections.defaultdict(lambda: collections.Counter())
    for (kind, _, _), f in zip(planes, force):
        tot = sum(f.values())
        for cat, v in f.items():
            share[cat][kind] = max(share[cat][kind], v / tot if tot else 0)
    body = sum(mass.values())
    return {c: dict(mass=mass[c], frac=mass[c] / body, **{k: share[c][k] for k in ("along", "across", "up")}) for c in mass}


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    md = sys.argv[sys.argv.index("--md") + 1] if "--md" in sys.argv else None
    cars = [car(x.split("=", 1)[1], False) for x in a if x != md]
    rng = lambda vs, f: f(min(vs)) if len(vs) == 1 else f"{f(min(vs))} to {f(max(vs))}"
    pct = lambda v: f"{100 * v:.0f}"
    out = [f"# which body parts carry the load ({len(cars)} cars)", "",
           "| part | group | in cars | mass kg | % of body steel | largest share along % | across % | up % | |", "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    rows = []
    for g, members in C.CATALOG:
        for c in members:
            have = [x[c] for x in cars if c in x]
            if not have:
                continue
            top = [max(h["along"], h["across"], h["up"]) for h in have]
            needed = sum(v >= NEED for v in top) * 2 > len(cars)
            verdict = "NEEDED" if needed else "FOLD" if sorted(h["frac"] for h in have)[len(have) // 2] >= MASS else "DROP"
            rows.append((verdict, -max(top), f"| {c} | {g} | {len(have)} | {rng([h['mass'] for h in have], lambda v: f'{v:.1f}')} | {rng([h['frac'] for h in have], lambda v: f'{100 * v:.1f}')} | "
                         + " | ".join(rng([h[k] for h in have], pct) for k in ("along", "across", "up")) + f" | {verdict} |"))
    order = {"NEEDED": 0, "FOLD": 1, "DROP": 2}
    out += [r[2] for r in sorted(rows, key=lambda r: (order[r[0]], r[1]))]
    n = collections.Counter(r[0] for r in rows)
    out += ["", f"{n['NEEDED']} parts needed, {n['FOLD']} folded into a host or carried as mass, {n['DROP']} dropped "
            f"(needed: at least {100 * NEED:.0f} % of some plane's force in most cars; folded: under that and at least {100 * MASS:.0f} % of the body's steel)"]
    text = "\n".join(out) + "\n"
    if md:
        open(md, "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
