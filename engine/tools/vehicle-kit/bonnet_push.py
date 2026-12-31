#!/usr/bin/env python3
"""Pushes the bonnet of a car of nodes and beams end-on by itself, as the `bonnet` example of
engine-crash-lab does with the real sheet: how hard it is to shorten, and whether it folds.

    bonnet_push.py KIT_FOLDER [travel=0.4] [speed=4] [rate=8000] [out=FILE.json] [NAME=FACTOR ...]

KIT_FOLDER holds an exported kit_midsize (`vehicle_gen_rig`). Only the bonnet's own nodes and beams
are read, and which of its nodes the hinges and the latch hold. Those of the hinges stand still, those
of the latch and whatever the flat wall has reached go back with it. A beam pushes and pulls along
itself, gives at its `beamDeform` for good and is damped, as in the solver; bodies' contact and the
skin's volume are left out.

    all=5             every bonnet beam's yield times 5
    skin=2            those along the sides of its skin's triangles times 2
    skip=0.1          those from one node of the skin over others to a farther one times 0.1
    rig=0.1           those to the braces behind it times 0.1
"""
import json, os, re, sys
import numpy as np

BEAM = re.compile(r'\["(\w+)","(\w+)",(\{[^}]*\})\]')
NODE = re.compile(r'\["(hd\w*)",\s*([-\d.eE]+),\s*([-\d.eE]+),\s*([-\d.eE]+)')


def read(folder):
    text = open(os.path.join(folder, "kit_midsize_hood.jbeam")).read()
    nodes, mass, weight = {}, {}, None
    for line in text.splitlines():
        w = re.search(r'"nodeWeight":\s*([-\d.eE]+)', line)
        n = NODE.search(line)
        if n:
            nodes[n[1]] = [float(v) for v in n.groups()[1:]]
            mass[n[1]] = float(w[1]) if w else weight
        elif w:
            weight = float(w[1])
    beams, held = [], {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".jbeam"):
            continue
        for a, b, o in BEAM.findall(open(os.path.join(folder, name)).read()):
            if a in nodes and b in nodes:
                f = lambda k: float(re.search(rf'"{k}":\s*"?([-\w.+]+)', o)[1].replace("FLT_MAX", "inf"))
                beams.append((a, b, f("beamSpring"), f("beamDamp"), f("beamDeform")))
            elif (a in nodes) != (b in nodes):
                g = re.search(r'"breakGroup":\s*"(hood_\w+)"', o)
                if g:
                    held.setdefault(g[1], set()).add(a if a in nodes else b)
    part = text[text.index('"triangles"'):]
    skin = set()
    for t in re.findall(r'\["(hd\w+)","(hd\w+)","(hd\w+)"', part):
        skin |= {frozenset((t[i], t[(i + 1) % 3])) for i in range(3)}
    return nodes, mass, beams, held, skin


def kind(a, b, skin):
    return "rig" if "rg" in a + b else "skin" if frozenset((a, b)) in skin else "skip"


def push(folder, travel=0.4, speed=4.0, rate=8000.0, factors=None):
    nodes, mass, beams, held, skin = read(folder)
    names = list(nodes)
    at = {n: i for i, n in enumerate(names)}
    p = np.array([nodes[n] for n in names])
    # JBeam: x left, y back, z up. Here: x left, y up, z ahead.
    x0 = np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)
    m = np.array([mass[n] for n in names])
    a, b = (np.array([at[q[k]] for q in beams]) for k in (0, 1))
    k, c, y = (np.array([q[j] for q in beams]) for j in (2, 3, 4))
    f = factors or {}
    of = [kind(q[0], q[1], skin) for q in beams]
    y = y * f.get("all", 1.0) * np.array([f.get(q, 1.0) for q in of])
    latch = [at[n] for g, s in held.items() if "latch" in g for n in s]
    hinge = [at[n] for g, s in held.items() if "hinge" in g for n in s]
    print(f"{len(names)} nodes {m.sum():.1f} kg, {len(beams)} beams, latch {[names[i] for i in latch]}, hinges {[names[i] for i in hinge]}")
    print("beams, and their yields together (kN):", {q: (of.count(q), round(sum(y[i] for i in range(len(y)) if of[i] == q) / 1e3, 1)) for q in ("skin", "skip", "rig")}, "; sides of the skin with no beam:", len(skin - {frozenset(q[:2]) for q in beams}))
    dt = 1.0 / rate
    x, v = x0.copy(), np.zeros_like(x0)
    rest = np.linalg.norm(x[b] - x[a], axis=1)
    tip, work, curve, film, was = x0[:, 2].max(), 0.0, [], [], 0.0
    steps, every = round(travel / speed / dt), round(0.02 / speed / dt)
    for s in range(steps):
        if s % max(1, steps // 40) == 0:
            film.append(x.copy())
        d = x[b] - x[a]
        l = np.linalg.norm(d, axis=1)
        u = d / l[:, None]
        e = k * (l - rest)
        over = np.sign(e) * np.maximum(np.abs(e) - y, 0.0)
        rest += over / k
        pull = (e - over + c * np.einsum("ij,ij->i", v[b] - v[a], u))[:, None] * u
        force = np.zeros_like(x)
        np.add.at(force, a, pull)
        np.add.at(force, b, -pull)
        free = v + force / m[:, None] * dt
        new = free.copy()
        wall = tip - speed * dt * s
        met = x[:, 2] >= wall
        new[met, 2] = np.minimum(new[met, 2], -speed)
        new[latch] = [0.0, 0.0, -speed]
        new[hinge] = 0.0
        # what the wall and the latch put in: their push along the car times how far they go
        gone = [i for i in range(len(m)) if met[i] or i in latch]
        work -= sum(m[i] * (new[i, 2] - free[i, 2]) / dt * speed * dt for i in gone)
        v = new
        x = x + v * dt
        if (s + 1) % every == 0:
            curve.append((work - was) / 0.02)
            was = work
    film.append(x.copy())
    return names, x0, film, curve, work


if __name__ == "__main__":
    args = dict(q.split("=", 1) for q in sys.argv[2:])
    out = args.pop("out", None)
    own = {q: float(args.pop(q)) for q in ("travel", "speed", "rate") if q in args}
    names, x0, film, curve, work = push(sys.argv[1], factors={q: float(v) for q, v in args.items()}, **own)
    print(f"work {work:.0f} J")
    print("every 2 cm (kN):", " ".join(f"{q / 1e3:.1f}" for q in curve))
    if out:
        json.dump({"names": names, "x": [q.round(4).tolist() for q in film]}, open(out, "w"))
