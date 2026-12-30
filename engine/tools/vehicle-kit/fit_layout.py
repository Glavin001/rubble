"""fit_layout.py (module of fit.py): a car's hard points measured from its summary.

`layout(car)` returns {name: {"value": number} or {"pos": [x, y, z]}, each with "how": the
measurement in words}. Everything is in the summary's own frame (x across, left +; y up; z
forward), in metres, not shifted: a height is a y, not a height above the ground. A point
that cannot be measured (the part is not in the summary) is left out. Side parts are measured
on the left (x > 0).
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_table as T  # noqa: E402


class _F:
    def __init__(s, p):
        s.p = p


def cut(car, key, ax, at):
    """the part's sheets cut by the plane (axis ax = at): (the two other coordinates of a segment's middle, length)"""
    ps = car.groups.get(key) or []
    return [(s[0], s[1], s[2]) for s in T.cut([_F(p) for p in ps], car.mesh.n, car.mesh.t, ax, at)]


def box(car, key):
    ps = car.groups.get(key)
    if not ps:
        return None
    return ([min(p["box_lo_m"][k] for p in ps) for k in range(3)], [max(p["box_hi_m"][k] for p in ps) for k in range(3)])


def verts(car, key):
    n = car.mesh.n
    for p in car.groups.get(key) or []:
        for i in range(4 * p["node_start"], 4 * (p["node_start"] + p["node_count"]), 4):
            yield n[i], n[i + 1], n[i + 2]


def wmean(vals):
    w = sum(l for _, l in vals)
    return sum(v * l for v, l in vals) / w if w else None


def _axles(car, out):
    r4 = lambda v: round(v, 4)
    ax = sorted(car.m["axles"], key=lambda a: -a["z_m"])
    f, r = ax[0], ax[-1]
    out["axle_front_z"] = dict(value=r4(f["z_m"]), how="the summary's front axle (its wheel centres' z)")
    out["axle_rear_z"] = dict(value=r4(r["z_m"]), how="the summary's rear axle")
    out["track"] = dict(value=r4(f["track_m"]), how="the front axle's track (between its wheel centres)")
    out["track_rear"] = dict(value=r4(r["track_m"]), how="the rear axle's track")
    out["tyre_radius"] = dict(value=r4(f["tyre_radius_m"]), how="the front tyres' radius")
    out["wheel_centre_y"] = dict(value=r4(sum(c[1] for c in f["wheel_centres_m"]) / len(f["wheel_centres_m"])),
                                 how="the front wheel centres' y")
    out["ground_y"] = dict(value=r4(car.L["y0"]), how="front wheel centre y less the tyre radius")
    return f, r


def _belt(car):
    """the highest level at which the front door's outer panel is still a panel (its cut at least 0.6 as long as
    its longest): above it only a window frame, or nothing"""
    b = box(car, "door_front_outer_l")
    if not b:
        return None
    ys = [b[0][1] + 0.01 * i for i in range(1, int((b[1][1] - b[0][1]) / 0.01))]
    ln = [sum(s[2] for s in cut(car, "door_front_outer_l", 1, y)) for y in ys]
    if not ln or max(ln) <= 0:
        return None
    return max(y for y, l in zip(ys, ln) if l >= 0.6 * max(ln))


def _arch(car, key, axle):
    """the wheel opening's radius: about the wheel centre in the side view, the nearest point of the outer panel (its
    outermost 60 mm there) in each 10 degrees from 30 to 150 above the axle; the median"""
    b = box(car, key)
    if not b:
        return None
    cy = sum(c[1] for c in axle["wheel_centres_m"]) / len(axle["wheel_centres_m"])
    cz, near, pts = axle["z_m"], {}, []
    for x, y, z in verts(car, key):
        r = math.hypot(z - cz, y - cy)
        if y > cy and r < 2 * axle["tyre_radius_m"]:
            pts.append((x, math.degrees(math.atan2(y - cy, z - cz)), r))
    if not pts:
        return None
    xo = max(p[0] for p in pts)
    for x, ang, r in pts:
        k = int(ang // 10)
        if x >= xo - 0.06 and 3 <= k < 15 and r < near.get(k, 1e9):
            near[k] = r
    v = sorted(near.values())
    return v[len(v) // 2] if len(v) >= 6 else None


def layout(car):
    out = {}
    r4 = lambda v: round(v, 4)
    L = car.L
    f, r = _axles(car, out)
    zmid = L["zf"] - 0.5 * L["wb"]
    s = cut(car, "sill_l", 2, zmid)  # (x, y, length)
    if s:
        out["sill_top_y"] = dict(value=r4(max(q[1] for q in s)), how="the left sill cut midway between the axles: its highest point")
        out["sill_bottom_y"] = dict(value=r4(min(q[1] for q in s)), how="the same cut: its lowest point")
        out["sill_inner_x"] = dict(value=r4(min(q[0] for q in s)), how="the same cut: its innermost point")
        out["sill_outer_x"] = dict(value=r4(max(q[0] for q in s)), how="the same cut: its outermost point")
    belt = _belt(car)
    if belt is not None:
        out["belt_line_y"] = dict(value=r4(belt), how="the highest level at which the left front door's outer panel, cut level, "
                                                      "is at least 0.6 as long as its longest cut")
    b = box(car, "roof_panel_c")
    if b:
        out["roof_y"] = dict(value=r4(b[1][1]), how="the roof panel's highest point")
        out["roof_front_z"] = dict(value=r4(b[1][2]), how="the roof panel's front edge")
        out["roof_rear_z"] = dict(value=r4(b[0][2]), how="the roof panel's rear edge")
    s = cut(car, "firewall_c", 1, L["y0"] + 0.4 * L["H"])  # (x, z, length)
    if s:
        zs = sorted((q[1], q[2]) for q in s)
        half, acc = sum(l for _, l in zs) / 2, 0.0
        for z, l in zs:
            acc += l
            if acc >= half:
                out["firewall_z"] = dict(value=r4(z), how="the firewall cut level at 0.4 of the roof height: the median z of the cut by length")
                break
    for name, key in (("hinge_pillar", "hinge_pillar_l"), ("b_pillar", "b_pillar_l"), ("c_pillar", "c_pillar_l")):
        b = box(car, key)
        if not b or belt is None:
            continue
        y = min(max(belt, b[0][1] + 0.02), b[1][1] - 0.02)
        s = cut(car, key, 1, y)
        if s:
            out[name] = dict(pos=[r4(wmean([(q[0], q[2]) for q in s])), r4(y), r4(wmean([(q[1], q[2]) for q in s]))],
                             how="the left pillar cut level at the belt line" + ("" if abs(y - belt) < 1e-6 else " (at the pillar's nearest level to it)")
                                 + ": the cut's centre by length")
    gl = [p for p in verts(car, "glass_windshield_c") if abs(p[0]) < 0.05]
    if gl:
        lo, hi = max(gl, key=lambda p: p[2]), min(gl, key=lambda p: p[2])
        out["screen_base"] = dict(pos=[0.0, r4(lo[1]), r4(lo[2])], how="the windshield glass on the centre line: its foremost point")
        out["screen_top"] = dict(pos=[0.0, r4(hi[1]), r4(hi[2])], how="the windshield glass on the centre line: its rearmost point")
    else:
        hd = [p for p in verts(car, "header_front_c") if abs(p[0]) < 0.05]
        cw = [p for p in verts(car, "cowl_c") if abs(p[0]) < 0.05]
        if hd:
            q = max(hd, key=lambda p: p[2])
            out["screen_top"] = dict(pos=[0.0, r4(q[1]), r4(q[2])], how="no windshield glass: the front header on the centre line, its foremost point")
        if cw:
            q = max(cw, key=lambda p: p[1])
            out["screen_base"] = dict(pos=[0.0, r4(q[1]), r4(q[2])], how="no windshield glass: the cowl on the centre line, its highest point")
    gl = [p for p in verts(car, "glass_rear_c") if abs(p[0]) < 0.05]
    if gl:
        lo, hi = min(gl, key=lambda p: p[2]), max(gl, key=lambda p: p[2])
        out["rear_screen_base"] = dict(pos=[0.0, r4(lo[1]), r4(lo[2])], how="the rear glass on the centre line: its rearmost point")
        out["rear_screen_top"] = dict(pos=[0.0, r4(hi[1]), r4(hi[2])], how="the rear glass on the centre line: its foremost point")
    if belt is not None and "sill_top_y" in out:
        y = (belt + out["sill_top_y"]["value"]) / 2
        for name, key in (("door_front", "door_front_outer_l"), ("door_rear", "door_rear_outer_l")):
            s = cut(car, key, 1, y)
            if s:
                how = f"the left {name.replace('_', ' ')}'s outer panel cut level midway between the sill top and the belt line: "
                out[name + "_cut_front_z"] = dict(value=r4(max(q[1] for q in s)), how=how + "its front edge")
                out[name + "_cut_rear_z"] = dict(value=r4(min(q[1] for q in s)), how=how + "its rear edge")
                out[name + "_outer_x"] = dict(value=r4(max(q[0] for q in s)), how=how + "its outermost point")
    for name, key, axle in (("wheel_arch_front_radius", "fender_l", f), ("wheel_arch_rear_radius", "body_side_outer_l", r)):
        v = _arch(car, key, axle)
        if v is not None:
            out[name] = dict(value=r4(v), how="about the wheel centre in the side view, the nearest point of the outer panel "
                                              f"({key[:-2]}) in each 10 degrees from 30 to 150 above the axle: the median")
    b = [box(car, k) for k in car.groups]
    out["nose_z"] = dict(value=r4(max(x[1][2] for x in b)), how="the foremost point of any classified part")
    out["tail_z"] = dict(value=r4(min(x[0][2] for x in b)), how="the rearmost point of any classified part")
    out["half_width"] = dict(value=r4(L["hw"]), how="the outer skin's largest |x|")
    return out
