#!/usr/bin/env python3
"""A node-beam car from a list of its parts, in one step.

  python3 tools/vehicle-kit/list_car.py LIST.json OUT [name=car] [load=KG,X,Z ...]

LIST is what the beam-free solver takes (`engine-crash-lab/src/car/listed.rs`: sheets, members,
blocks, joints, bare weights, axles), so one file makes the car for both. Writes OUT/summary (the
neutral summary), OUT/car (the vehicle, for `local:car/NAME/NAME.pc` with RUBBLE_LOCAL_MODS=OUT)
and prints how much of the steel across the cabin its beams carry. `load` is a weight fixed to the
part named `floor`, such as a person. Needs numpy, and
`cargo build --release -p engine-softbody-lab --example fe_convert`.

The converter shares its nodes by the outer surface and checks strength along the car only. A
list's floor and roll cage so got almost none: a car kept 8 to 10 % of its steel across the cabin,
and a pole went 63 cm into it. `ask` gives each member that crosses the cabin nodes of its own.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

DENSITY = {"steel": 7850.0, "aluminium": 2700.0, "glass": 2500.0, "plastic": 1000.0}
STIFF = {"steel": 2.1e11, "aluminium": 7e10}
JOIN = {"weld": "spotweld", "hinge": "joint", "latch": "extra_nodes", "bolt": "rigid_body", "bond": "tied_contact"}
RIGID = {"model": "RIGID", "density": 7000.0, "e_pa": 2e11}
EDGE = 0.05    # No edge of the summary is longer (m), so that points lie all along a part.
STEP = 0.45    # How far apart along a crossing member nodes are asked for (m),
APART = 0.2    # and how near two of them may be.
BUILT = Path(__file__).resolve().parents[2] / "target/release/examples/fe_convert"


def sweep(p):
    """A member's walls: its outline carried along its path."""
    path, side, line = (np.array(p[k], float) for k in ("path", "side", "outline"))
    rings = []
    for i in range(len(path)):
        w = path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]
        w /= np.linalg.norm(w)
        u = side - w * (side @ w)
        u /= np.linalg.norm(u)
        rings.append(path[i] + line[:, :1] * u + line[:, 1:] * np.cross(w, u))
    n = len(line)
    t = []
    for i in range(len(path) - 1):
        for j in range(n if p["closed"] else n - 1):
            a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
            t += [[a, b, c], [a, c, d]]
    return np.concatenate(rings), np.array(t)


def block(lo, hi):
    x = np.array([[(lo, hi)[k >> c & 1][c] for c in range(3)] for k in range(8)], float)
    return x, np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
                        [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])


def wheel(centre, radius, wide, n):
    half = np.array([wide / 2, 0, 0])
    x, t = [centre - half, centre + half], []
    for i in range(n):
        a = 2 * np.pi * i / n
        rim = np.array([0, radius * np.sin(a), radius * np.cos(a)])
        x += [centre - half + rim, centre + half + rim]
        a, b = 2 + 2 * i, 2 + 2 * ((i + 1) % n)
        t += [[0, b, a], [1, a + 1, b + 1], [a, b, b + 1], [a, b + 1, a + 1]]
    return np.array(x), np.array(t)


def refine(x, t):
    """Halve the longest edges until none is over EDGE. Sheets that share an edge still do."""
    x, t, mid = [np.array(p, float) for p in x], [tuple(z) for z in t], {}
    done = []
    while t:
        z = t.pop()
        d = [np.sum((x[z[i]] - x[z[(i + 1) % 3]]) ** 2) for i in range(3)]
        i = int(np.argmax(d))
        if d[i] <= EDGE ** 2:
            done.append(z)
            continue
        a, b, c = z[i], z[(i + 1) % 3], z[(i + 2) % 3]
        k = (min(a, b), max(a, b))
        if k not in mid:
            mid[k] = len(x)
            x.append((x[a] + x[b]) / 2)
        t += [(a, mid[k], c), (mid[k], b, c)]
    return np.array(x), np.array(done)


def areas(x, t):
    e = x[t]
    return np.linalg.norm(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), axis=1) / 2


def material(made):
    kind, strong = (made, None) if isinstance(made, str) else next(iter(made.items()))
    if kind == "glass":
        return kind, {"model": "ELASTIC_GLASS", "density": DENSITY[kind], "e_pa": 7e10}
    if kind == "plastic":
        return kind, {"model": "PLASTIC", "density": DENSITY[kind], "e_pa": 1.5e9, "yield_pa": 2.5e7}
    return kind, {"model": "PIECEWISE_LINEAR_PLASTICITY", "density": DENSITY[kind], "e_pa": STIFF[kind],
                  "yield_pa": strong, "flow_pa": strong}


def pieces(cars):
    """Every part with its shape, its own weight and what more it weighs."""
    order = {"body": 0, "closure": 1, "bolted": 2}
    out = []
    for p in sorted(cars["parts"], key=lambda p: 3 if "block" in p["is"] else order[p["on"]]):
        (kind, shape), = p["is"].items()
        if kind == "block":
            x, t = refine(*block(*shape))
            out.append({"name": p["name"], "kind": "solid", "made": RIGID, "gauge": None, "x": x, "t": t, "own": p["mass"], "more": 0.0})
            continue
        x, t = sweep(shape) if kind == "member" else (np.array(shape["x"], float), np.array(shape["t"]))
        metal, made = material(p["made"])
        own = float(areas(x, t).sum()) * p["gauge"] * DENSITY[metal]
        x, t = refine(x, t)
        out.append({"name": p["name"], "kind": "shell", "made": made, "gauge": p["gauge"], "x": x, "t": t, "own": own,
                    "more": max((p.get("mass") or 0) - own, 0.0)})
    for i, a in enumerate(cars["axles"]):
        for s, way in (("L", 1), ("R", -1)):
            at = np.array([way * a["track"] / 2, a["radius"], a["z"]])
            hub = at - [way * a["wide"] / 2, 0, 0]
            for what, kg, (x, t) in (("wheel", a["wheel"], wheel(at, a["radius"], a["wide"], 24)),
                                     ("hub", a["hub"], wheel(hub, 0.45 * a["radius"], a["wide"] / 2, 12))):
                out.append({"name": f"{what}_{'FR'[i]}{s}", "kind": "solid", "made": RIGID, "gauge": None, "x": x, "t": t, "own": kg, "more": 0.0})
    return out


def ask(cars, ids):
    """Nodes for each member that crosses the body between the axles, and for the tunnel, from its
    middle out, on the left and the middle: the converter mirrors them. A name in `local_` adds to
    the node count and leaves every other node where it was."""
    front, rear = (a["z"] for a in cars["axles"])
    got = []
    for p in cars["parts"]:
        if p["on"] != "body" or "member" not in p["is"]:
            continue
        path = np.array(p["is"]["member"]["path"], float)
        z = path[:, 2]
        if z.max() > front - 0.25 or z.min() < rear - 0.2 or (np.ptp(path[:, 0]) < 0.4 and not p["name"].startswith("tunnel")):
            continue
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        n = 2 * max(1, round(s[-1] / STEP / 2))
        for k in sorted(range(n + 1), key=lambda k: abs(k - n / 2)):
            q = np.array([np.interp(s[-1] * k / n, s, path[:, c]) for c in range(3)])
            q[0] = 0 if abs(q[0]) < 0.06 else q[0]
            if q[0] >= 0 and all(np.linalg.norm(q - g) > APART for _, g in got):
                got.append((p["name"], q))
    return [{"name": f"local_{n}_{k}", "part": ids[n], "pos_m": q.tolist()} for k, (n, q) in enumerate(got)]


def summary(cars, name, loads, out):
    parts = pieces(cars)
    ids = {p["name"]: i + 1 for i, p in enumerate(parts)}
    at = {n: [] for n in ids}
    for r in cars["rides"]:
        for n, q in r["on"]:
            at[n].append((np.array(q), r["mass"] / len(r["on"])))
    for kg, x, z in loads:
        floor = next(p for p in parts if p["name"] == "floor")["x"]
        at["floor"].append((floor[np.argmin((floor[:, 0] - x) ** 2 + (floor[:, 2] - z) ** 2)], kg))
    nodes, tris, rows, n0, t0 = [], [], [], 0, 0
    for p in parts:
        x, t = p["x"], p["t"]
        a, w = areas(x, t), np.zeros(len(x))
        for k in range(3):
            np.add.at(w, t[:, k], a / 3)
        m = (p["own"] + p["more"]) * w / w.sum()
        for q, kg in at[p["name"]]:
            d = ((x - q) ** 2).sum(1)
            g = w * np.exp((d.min() - d) / (2 * 0.1 ** 2))
            m += kg * g / g.sum()
        total = float(m.sum())
        nodes.append(np.c_[x, m])
        tris.append(t + n0)
        rows.append({"id": ids[p["name"]], "name": p["name"], "kind": p["kind"], "material": p["made"], "thickness_m": p["gauge"],
                     "mass_kg": p["own"], "added_mass_kg": total - p["own"], "centroid_m": ((x * m[:, None]).sum(0) / total).tolist(),
                     "box_lo_m": x.min(0).tolist(), "box_hi_m": x.max(0).tolist(), "area_m2": float(a.sum()),
                     "node_start": n0, "node_count": len(x), "tri_start": t0, "tri_count": len(t)})
        n0, t0 = n0 + len(x), t0 + len(t)
    nodes, tris = np.concatenate(nodes), np.concatenate(tris)
    x, m = nodes[:, :3], nodes[:, 3]
    mass, (lo, hi) = float(m.sum()), (x.min(0), x.max(0))
    cg = (x * m[:, None]).sum(0) / mass
    r = x - cg
    turn = np.einsum("n,ni,nj->ij", m, r, r)
    joins = [{"a": ids[j["parts"][0]], "b": ids[j["parts"][1]], "kind": JOIN[j["how"]], "count": len(j["at"]), "points_m": j["at"],
              **({"joint": {"type": "revolute"}} if j["how"] == "hinge" else {})} for j in cars["joins"]]
    axles = [{"z_m": a["z"], "track_m": a["track"], "tyre_radius_m": a["radius"], "how": "the list",
              "wheel_centres_m": [[s * a["track"] / 2, a["radius"], a["z"]] for s in (1, -1)]} for a in cars["axles"]]
    model = {"format": 1, "name": name, "axles": axles, "wheelbase_m": axles[0]["z_m"] - axles[1]["z_m"],
             "length_m": float(hi[2] - lo[2]), "width_m": float(hi[0] - lo[0]), "height_m": float(hi[1]),
             "mass": {"total_kg": mass, "cg_m": cg.tolist(), "inertia_kgm2": {
                 "xx": turn[1, 1] + turn[2, 2], "yy": turn[0, 0] + turn[2, 2], "zz": turn[0, 0] + turn[1, 1],
                 "xy": -turn[0, 1], "xz": -turn[0, 2], "yz": -turn[1, 2]}},
             "parts": rows, "joins": joins, "hard_points": ask(cars, ids)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model))
    nodes.astype("<f4").tofile(out / "nodes.f32")
    tris.astype("<u4").tofile(out / "tris.u32")
    return model, nodes, tris


def hints(model):
    """As the Kit's own cars are read (`fe_import/kit_car.rs`): bolted fenders belong to the body."""
    return {"closure_share": 0.2, "body_host": True, "tyre_stops": True, "screen_sheet": True, "reach_surface": True,
            "class": {str(p["id"]): "body" for p in model["parts"] if p["name"].startswith("fender")}}


def across(model, nodes, tris, car, body):
    """What the body's beams carry sideways as a share of what its steel would, at three planes along
    the cabin. Thin sheet buckles first, so it need not be all: the Kit's sedan has 0.21 to 0.27."""
    front, rear = (a["z_m"] for a in model["axles"])
    ahead, behind = front - 0.25 * (front - rear), rear + 0.15 * (front - rear)
    place = {n["name"]: np.array(n["pos"]) for n in car["nodes"]}
    shares = []
    for x0 in (0.05, 0.15, 0.3):
        steel = beams = 0.0
        for p in model["parts"]:
            if p["name"] not in body or not p["material"].get("yield_pa"):
                continue
            for t in nodes[tris[p["tri_start"]:p["tri_start"] + p["tri_count"]], :3]:
                d = t[:, 0] - x0
                if (d > 0).all() or (d <= 0).all() or not behind < t[:, 2].mean() < ahead:
                    continue
                a, b = [t[i] + (t[j] - t[i]) * d[i] / (d[i] - d[j]) for i, j in ((0, 1), (1, 2), (2, 0)) if (d[i] > 0) != (d[j] > 0)]
                n = np.cross(t[1] - t[0], t[2] - t[0])
                steel += np.linalg.norm(a - b) * p["thickness_m"] * p["material"]["yield_pa"] * np.sqrt(1 - n[0] ** 2 / (n @ n))
        for b in car["beams"]:
            p, q = place[b["a"]], place[b["b"]]
            if b["part"] == "body" and b["yield_n"] and (p[0] - x0) * (q[0] - x0) < 0 and behind < (p[2] + q[2]) / 2 < ahead:
                beams += b["yield_n"] * abs(p[0] - q[0]) / np.linalg.norm(p - q)
        shares.append(beams / steel)
    return shares


def main(argv):
    named = [a.split("=", 1) for a in argv if "=" in a]
    plain = [a for a in argv if "=" not in a]
    if len(plain) != 2:
        sys.exit(__doc__)
    name = dict(named).get("name", "car")
    loads = [tuple(map(float, v.split(","))) for k, v in named if k == "load"]
    out = Path(plain[1])
    made = summary(json.loads(Path(plain[0]).read_text()), name, loads, out / "summary")
    (out / "hints.json").write_text(json.dumps(hints(made[0])))
    # It ends with 1 where a rule of the rulebook is missed, with the car written all the same.
    run = subprocess.run([BUILT, out / "summary", "--out", out / "car", "--hints", out / "hints.json", "--name", name,
                          "--groups", out / "groups.json"], capture_output=True, text=True)
    (out / "convert.log").write_text(run.stdout + run.stderr)
    if not (out / "car/coarse.json").exists():
        sys.exit(run.stderr[-2000:] or f"no car: see {out / 'convert.log'}")
    car = json.loads((out / "car/coarse.json").read_text())
    print(f"{made[0]['mass']['total_kg']:.1f} kg, {len(car['nodes'])} nodes ({2 * len(made[0]['hard_points'])} at most asked for), "
          f"{len(car['beams'])} beams, {len(car['triangles'])} triangles")
    print("across the cabin the beams carry " + ", ".join(f"{s:.2f}" for s in across(*made, car, json.loads((out / "groups.json").read_text())["body"]))
          + " of the steel (the Kit's sedan 0.21 to 0.27)")
    print("\n".join(x for x in run.stderr.splitlines() if "rules not met" in x or x.startswith("  ")))


if __name__ == "__main__":
    main(sys.argv[1:])
