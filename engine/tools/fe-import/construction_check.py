#!/usr/bin/env python3
"""construction_check.py SUBJECT=coarse.json --ref NAME=coarse.json ... [--md OUT]

What a reduced car's body can carry, cut by cut, against reference cars reduced the same
way: before any crash is run, where the subject has less (or more) steel in the load's way
than every reference. A cut is a plane through the body; each body beam crossing it adds
its yield force times the share of its direction along the load.

Cuts: level planes at eight heights (load along the car, across it, upward), cross planes
at ten stations nose to tail (load along the car), and the body's side below the belt in
thirds along the cabin (load along the car). A row is outside when the subject is under
0.8 of the references' least or over 1.25 of their most.

The references are local files (converted cars are never committed); the table prints the
subject and the references' range only.
"""
import json, math, sys

def load(path):
    m = json.load(open(path))
    N = {n["name"]: n for n in m["nodes"]}
    B = [n for n in m["nodes"] if n["part"] == "body"]
    lo = [min(n["pos"][k] for n in B) for k in range(3)]
    hi = [max(n["pos"][k] for n in B) for k in range(3)]
    beams = []
    for b in m["beams"]:
        a, c = N[b["a"]], N[b["b"]]
        if a["part"] != "body" or c["part"] != "body" or not b.get("yield_n"):
            continue
        # positions as fractions of the body's box: x by half width, y from the floor, z from the nose
        f = lambda p: (p[0] / max(hi[0], -lo[0]), (p[1] - lo[1]) / (hi[1] - lo[1]), (hi[2] - p[2]) / (hi[2] - lo[2]))
        d = [c["pos"][k] - a["pos"][k] for k in range(3)]
        L = math.sqrt(sum(x * x for x in d))
        beams.append((f(a["pos"]), f(c["pos"]), [abs(x) / L for x in d], b["yield_n"] / 1e3))
    return beams

def cut(beams, axis, at, comp, keep=lambda p: True):
    s = 0.0
    for fa, fc, u, y in beams:
        if (fa[axis] - at) * (fc[axis] - at) < 0:
            t = (at - fa[axis]) / (fc[axis] - fa[axis])
            p = [fa[k] + t * (fc[k] - fa[k]) for k in range(3)]
            if keep(p):
                s += y * u[comp]
    return s

def rows(beams):
    out = []
    for h in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        for comp, name in ((2, "along the car"), (0, "across the car"), (1, "upward")):
            out.append((f"level cut at {h:.1f} of the height, {name}", cut(beams, 1, h, comp)))
    for k in range(1, 10):
        out.append((f"cross cut at {k / 10:.1f} of the length, along the car", cut(beams, 2, k / 10, 2)))
    for z0, z1, name in ((0.25, 0.45, "front third of the cabin"), (0.45, 0.62, "middle"), (0.62, 0.85, "rear third")):
        out.append((f"side below the belt (0.4 of the height), {name}, along the car", cut(beams, 1, 0.4, 2, lambda p: abs(p[0]) > 0.7 and z0 <= p[2] < z1)))
        out.append((f"side above the belt (0.75 of the height), {name}, along the car", cut(beams, 1, 0.75, 2, lambda p: abs(p[0]) > 0.5 and z0 <= p[2] < z1)))
    return out

def main():
    a = sys.argv[1:]
    md = a[a.index("--md") + 1] if "--md" in a else None
    refs = [a[i + 1].split("=", 1) for i, x in enumerate(a) if x == "--ref"]
    name, path = a[0].split("=", 1)
    sub = rows(load(path))
    R = [rows(load(p)) for _, p in refs]
    lines = [f"| cut | {name} (kN) | references (kN) | |", "|---|---|---|---|"]
    bad = 0
    for i, (label, v) in enumerate(sub):
        lo, hi = min(r[i][1] for r in R), max(r[i][1] for r in R)
        flag = "**under**" if v < 0.8 * lo else "**over**" if v > 1.25 * hi else ""
        bad += bool(flag)
        lines.append(f"| {label} | {v:.0f} | {lo:.0f} to {hi:.0f} | {flag} |")
    lines.append(f"\n{len(sub) - bad} of {len(sub)} cuts inside 0.8 of the references' least to 1.25 of their most ({len(refs)} references)")
    text = "\n".join(lines)
    if md:
        open(md, "w").write(text + "\n")
    print(text)

if __name__ == "__main__":
    main()
