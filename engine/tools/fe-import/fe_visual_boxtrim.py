"""The box car with a cabin, for selftest_visual.py (standard library): a summary written from
the committed box car with its roof made glass, glass in its side, rear and front openings,
and on the front left door's inboard side a moulded plastic door card (a panel with an
armrest bulge and a pocket ridge) with the window regulator's steel brackets behind it,
welded to the door. What it must read as: the card a trim panel of its own mesh at the
cabin's triangle density, the brackets never in the card's mesh.
"""

import array
import json
import math
import os

GLASS = {"model": "ELASTIC", "density": 2500.0, "e_pa": 7.0e10, "yield_pa": None, "flow_pa": None,
         "cs_c": None, "cs_p": None}
PLASTIC = {"model": "PIECEWISE_LINEAR_PLASTICITY", "density": 1100.0, "e_pa": 2.0e9, "yield_pa": 3.0e7,
           "flow_pa": None, "cs_c": None, "cs_p": None}
STEEL = {"model": "PIECEWISE_LINEAR_PLASTICITY", "density": 7850.0, "e_pa": 2.1e11, "yield_pa": 2.1e8,
         "flow_pa": None, "cs_c": None, "cs_p": None}
PVB = {"model": "ELASTIC", "density": 1000.0, "e_pa": 1.0e7, "yield_pa": None, "flow_pa": None,
       "cs_c": None, "cs_p": None}
CARD_ID, BRACKET_IDS = 901, (911, 912)
WINDSCREEN_IDS = (926, 927, 928)


def _bowed(x, y, z, bow, half):
    """A pane bowed along Z by `bow` at its middle across X (zero at |x| = half): curved glass."""
    return (x, y, z + bow * (1.0 - (x / half) ** 2))


def _plate(fn, nu, nv):
    """Nodes fn(u, v) on an nu x nv grid of quads, split into triangles."""
    pts = [fn(i / nu, j / nv) for j in range(nv + 1) for i in range(nu + 1)]
    tri = []
    for j in range(nv):
        for i in range(nu):
            a = j * (nu + 1) + i
            b, c, d = a + 1, a + nu + 2, a + nu + 1
            tri += [(a, b, c), (a, c, d)]
    return pts, tri


def _card(u, v):
    """The card: X 0.78 (the door skin at 0.85), Y 0.42-1.20, Z -0.70..-1.65 (closing the cavity); an armrest
    bulging 35 mm inboard at Y 0.92 over its middle, a pocket ridge at Y 0.62."""
    y = 0.42 + 0.78 * v
    z = -0.70 - 0.95 * u
    arm = 0.035 * math.exp(-((y - 0.92) / 0.035) ** 2) * math.exp(-((u - 0.55) / 0.28) ** 4)
    ridge = 0.015 * math.exp(-((y - 0.62) / 0.02) ** 2) * (1.0 if 0.15 < u < 0.85 else 0.0)
    return (0.78 - arm - ridge, y, z)


def make(src, out):
    model = json.load(open(os.path.join(src, "model.json")))
    nodes = array.array("f")
    nodes.frombytes(open(os.path.join(src, "nodes.f32"), "rb").read())
    tris = array.array("I")
    tris.frombytes(open(os.path.join(src, "tris.u32"), "rb").read())
    for p in model["parts"]:
        if p["id"] == 160:   # the roof: a glass panel
            p["material"], p["thickness_m"], p["name"] = dict(GLASS), 0.004, "glass roof"
    new = [  # id, name, material, thickness, fn, nu, nv, host
        (921, "side glass front l", GLASS, 0.004, lambda u, v: (0.85, 1.26 + 0.12 * v, -0.70 - 0.95 * u), 20, 3, 171),
        (922, "side glass front r", GLASS, 0.004, lambda u, v: (-0.85, 1.26 + 0.12 * v, -0.70 - 0.95 * u), 20, 3, 172),
        (923, "side glass rear l", GLASS, 0.004, lambda u, v: (0.80, 0.47 + 0.89 * v, -1.72 - 0.67 * u), 14, 18, 133),
        (924, "side glass rear r", GLASS, 0.004, lambda u, v: (-0.80, 0.47 + 0.89 * v, -1.72 - 0.67 * u), 14, 18, 134),
        (925, "rear glass", GLASS, 0.004, lambda u, v: _bowed(-0.75 + 1.50 * u, 0.25 + 1.11 * v, -2.42, -0.04, 0.75), 28, 18, 135),
        # the windscreen a laminate, as the decks have it: two glass layers 2.1 mm thick
        # 2.86 mm apart with a 0.76 mm interlayer between, bowed forward 40 mm, the inner
        # layer meshed apart from the outer (its own element size)
        (926, "windscreen top layer", GLASS, 0.0021, lambda u, v: _bowed(-0.73 + 1.46 * u, 0.86 + 0.50 * v, -0.62, 0.04, 0.73), 28, 10, 131),
        (927, "windscreen bottom layer", GLASS, 0.0021, lambda u, v: _bowed(-0.73 + 1.46 * u, 0.86 + 0.50 * v, -0.62 - 0.00286, 0.04, 0.73), 23, 8, 131),
        (928, "windscreen midlayer", PVB, 0.00076, lambda u, v: _bowed(-0.73 + 1.46 * u, 0.86 + 0.50 * v, -0.62 - 0.00143, 0.04, 0.73), 23, 8, 131),
        (CARD_ID, "door trim front l", PLASTIC, 0.0025, _card, 60, 50, 171),
        (BRACKET_IDS[0], "door window regulator bracket l", STEEL, 0.0015,
         lambda u, v: (0.80, 0.62 + 0.45 * v, -0.95 - 0.12 * u), 8, 30, 171),
        (BRACKET_IDS[1], "door window regulator rail l", STEEL, 0.0015,
         lambda u, v: (0.80, 0.60 + 0.55 * v, -1.30 - 0.05 * u), 3, 36, 171),
        # the door's cavity closed below and at its ends (its inner panel's flanges): the
        # regulator shows only over the card's top edge, through the glass
        (913, "door inner bottom l", STEEL, 0.0008, lambda u, v: (0.78 + 0.07 * v, 0.42, -0.70 - 0.95 * u), 20, 2, 171),
        (914, "door inner front l", STEEL, 0.0008, lambda u, v: (0.78 + 0.07 * v, 0.42 + 0.84 * u, -0.70), 20, 2, 171),
        (915, "door inner rear l", STEEL, 0.0008, lambda u, v: (0.78 + 0.07 * v, 0.42 + 0.84 * u, -1.65), 20, 2, 171),
    ]
    for pid, name, mat, t, fn, nu, nv, host in new:
        pts, tri = _plate(fn, nu, nv)
        n0, t0 = len(nodes) // 4, len(tris) // 3
        area = 0.0
        for a, b, c in tri:
            pa, pb, pc = pts[a], pts[b], pts[c]
            e1 = [pb[i] - pa[i] for i in range(3)]
            e2 = [pc[i] - pa[i] for i in range(3)]
            cr = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0])
            area += 0.5 * math.sqrt(sum(x * x for x in cr))
            tris.extend((n0 + a, n0 + b, n0 + c))
        mass = area * t * mat["density"]
        for q in pts:
            nodes.extend((q[0], q[1], q[2], mass / len(pts)))
        lo = [min(q[i] for q in pts) for i in range(3)]
        hi = [max(q[i] for q in pts) for i in range(3)]
        model["parts"].append({
            "id": pid, "name": name, "kind": "shell", "material": dict(mat), "thickness_m": t,
            "mass_kg": mass, "added_mass_kg": 0.0, "centroid_m": [sum(q[i] for q in pts) / len(pts) for i in range(3)],
            "box_lo_m": lo, "box_hi_m": hi, "n_elements": len(tri) // 2, "area_m2": area, "volume_m3": None,
            "node_start": n0, "node_count": len(pts), "tri_start": t0, "tri_count": len(tri), "excluded": None,
            "file": "box_car_trim (selftest_visual)"})
        model["joins"].append({"a": min(pid, host), "b": max(pid, host), "kind": "shared_nodes"})
    model["name"] = "box_car_trim"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "model.json"), "w") as f:
        json.dump(model, f, indent=1)
    with open(os.path.join(out, "nodes.f32"), "wb") as f:
        f.write(nodes.tobytes())
    with open(os.path.join(out, "tris.u32"), "wb") as f:
        f.write(tris.tobytes())
    return out
