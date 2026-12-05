"""A front door's upper reinforcement, placed and sized from the converted references (off by default).

FRAME_DOOR_UPPER=1 (read by frame_fit.py): each front door gets one more door-inner member, a
closed square tube running the door inner's length. Where and how strong it is comes from the
references' doors cut across the car at 30-90 % of their length (steel length x gauge x flow
stress at each cut), not from a choice:

- every reference carries 120-200 kN along the car at 0.72-0.91 of the door's height (sill
  edge to belt), 0.07-0.14 m in from the outer face: an upper rod or cross member and the
  brackets beside it;
- a door whose lengthwise steel is all in the intrusion beam on the skin keeps its strength
  through the reduction and loses its depth (the plan moment that keeps the door turning in
  as one plate when a pole strikes it), and folds at the pole instead.

The tube takes the middle of each: height 0.815, 0.105 m in, 160 kN. Its steel is the
intrusion beam's (a rod of the same family: the references' upper rods and bars are drawn
tube or high-strength channel, 1.6-2.3 mm, 700-800 MPa); its side follows (perimeter =
force / (flow stress x gauge)), about 30 mm. (At the door inner's 1.3 mm, 210 MPa the side
came to 148 mm, wider than any reference's rod.)
"""

import math

HEIGHT_SHARE = 0.815  # of the door's height, its outer's lowest edge to the belt
IN_M = 0.105  # in from the outer face
FORCE_N = 160e3  # along the car


def _unit(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def add(parts, rect16, warn):
    """Add `door_front_inner_upper_{l,r}` beside each fitted front door inner."""
    for side in ("l", "r"):
        inner, outer, glass = (parts.get(f"{k}_{side}") for k in ("door_front_inner", "door_front_outer", "glass_door_front"))
        if not (inner and outer):
            warn.append(f"door upper {side}: no door inner or outer to place it by")
            continue
        (olo, ohi), (ilo, ihi) = outer["bbox"], inner["bbox"]
        belt = glass["bbox"][0][1] if glass else ihi[1]
        y = olo[1] + HEIGHT_SHARE * (belt - olo[1])
        s = 1.0 if side == "l" else -1.0
        x = s * (max(abs(olo[0]), abs(ohi[0])) - IN_M)
        z0, z1 = ihi[2], ilo[2]
        rod = parts.get(f"door_front_beam_{side}") or inner
        g = float(rod["gauge_m"])
        fy = float(rod.get("flow_pa") or rod["yield_pa"])
        w = FORCE_N / (fy * g) / 4.0
        n = 3
        path = [[x, y, z0 + (z1 - z0) * k / (n - 1)] for k in range(n)]
        t = _unit([0.0, 0.0, z1 - z0])
        u = _unit(_cross([0.0, 1.0, 0.0], t))
        v = _cross(t, u)
        L = abs(z1 - z0)
        mass = L * 4 * w * g * 7850.0
        parts[f"door_front_inner_upper_{side}"] = dict(
            catalog="door_front_inner", side=side, form="member", gauge_m=g, yield_pa=float(rod["yield_pa"]),
            density_kg_m3=7850.0, e_pa=2.1e11, mass_kg=round(mass, 3), added_kg=0.0, sheets=1, dropped_sheets=0,
            dropped_kg=0, bbox=[[x - w / 2, y - w / 2, min(z0, z1)], [x + w / 2, y + w / 2, max(z0, z1)]], residual_mm=[0, 0],
            member=dict(path=[[round(c, 5) for c in p] for p in path], u=[[round(c, 5) for c in u]] * n,
                        v=[[round(c, 5) for c in v]] * n, sections=[rect16(w, w)] * n, closed=True,
                        wall_m=[g] * n, layers_m=[[g, 0.0, 0.0]] * n))
