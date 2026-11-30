"""Physics groups for the visual mesh (FE part -> physics part) and the render meshes' names.

Standard library only. With the reduction's `reduce_report.json` the grouping is the
reduction's (`decisions`: each FE part's host group). Without it, a default: wheel pieces
by the summary's wheels, then welded components of the remaining parts (spot welds, weld
beams, shared nodes, tied contacts; hinges are rigid bodies or joints, so closures stay
apart), the largest the body, the others named by position against the car's extents.
"""

import math

from fe_visual_classify import wheel_name

WELD_KINDS = ("spotweld", "weld_beam", "shared_nodes", "tied_contact")


def from_report(report, model):
    """{part id: group} from the reduction's decisions."""
    out = {}
    by_id = {p["id"]: p for p in model["parts"]}
    for d in report["decisions"]:
        h = d.get("host") or "-"
        if h == "-":
            continue
        if h.startswith("nearest"):
            h = "body"
        out[d["id"]] = h.replace(" ", "_")
    for pid in by_id:
        out.setdefault(pid, None)
    return out


def _find(par, a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


def default_groups(model, mclass):
    """{part id: group}, and the reason per component, without a reduction."""
    parts = [p for p in model["parts"] if mclass[p["id"]][0] not in ("never",)]
    out = {p["id"]: None for p in model["parts"]}
    why = {}
    rest = []
    for p in parts:
        c = mclass[p["id"]][0]
        if c in ("tyre", "rim"):
            out[p["id"]] = "wheel_" + _wheel_of(p, model)
        elif c == "brake":
            out[p["id"]] = "hub_" + _wheel_of(p, model)
        else:
            rest.append(p)
    par = {p["id"]: p["id"] for p in rest}
    for j in model.get("joins", []):
        if j["kind"] in WELD_KINDS and j["a"] in par and j["b"] in par:
            ra, rb = _find(par, j["a"]), _find(par, j["b"])
            if ra != rb:
                par[max(ra, rb)] = min(ra, rb)
    comps = {}
    for p in rest:
        comps.setdefault(_find(par, p["id"]), []).append(p)
    if not comps:
        return out, why
    mass = lambda ps: sum((q.get("mass_kg") or 0) + (q.get("added_mass_kg") or 0) for q in ps)
    area = lambda ps: sum(q.get("area_m2") or 0 for q in ps)
    body = max(comps, key=lambda k: (area(comps[k]), -k))
    zs = [a["z_m"] for a in model["axles"]]
    zf_axle, zr_axle = max(zs), min(zs)
    lo = [min(p["box_lo_m"][i] for p in rest) for i in range(3)]
    hi = [max(p["box_hi_m"][i] for p in rest) for i in range(3)]
    width, height = hi[0] - lo[0], hi[1]
    body_kg = mass(comps[body])
    doors = []
    for k, ps in sorted(comps.items()):
        if k == body:
            name, r = "body", "the largest welded component"
        else:
            name, r = _place(ps, lo, hi, width, height, zf_axle, zr_axle, mass(ps), body_kg)
        if name == "door":
            doors.append((k, ps))
            continue
        for p in ps:
            out[p["id"]] = name
        why[name] = why.get(name, r)
    for side in ("L", "R"):
        mine = [(k, ps) for k, ps in doors if _cen(ps)[0] * (1 if side == "L" else -1) > 0]
        mine.sort(key=lambda kp: -_cen(kp[1])[2])
        for i, (k, ps) in enumerate(mine[:2]):
            name = "door_%s%s" % ("F" if i == 0 else "R", side)
            for p in ps:
                out[p["id"]] = name
            why[name] = "a welded component on the %s side, %d of %d from the front" % (
                side, i + 1, len(mine))
        for k, ps in mine[2:]:
            for p in ps:
                out[p["id"]] = "body"
    return out, why


def _wheel_of(p, model):
    from fe_visual_classify import wheel_of
    k, _ = wheel_of(p, model)
    return wheel_name(model, k if k is not None else 0)


def _cen(ps):
    a = sum(q.get("area_m2") or 1e-6 for q in ps)
    return [sum(q["centroid_m"][i] * (q.get("area_m2") or 1e-6) for q in ps) / a for i in range(3)]


def _place(ps, lo, hi, width, height, zf_axle, zr_axle, kg, body_kg):
    c = _cen(ps)
    blo = [min(p["box_lo_m"][i] for p in ps) for i in range(3)]
    bhi = [max(p["box_hi_m"][i] for p in ps) for i in range(3)]
    ext = [bhi[i] - blo[i] for i in range(3)]
    solid = any(p["kind"] == "solid" for p in ps)
    area = sum(p.get("area_m2") or 0 for p in ps)
    if (solid and kg > 8) or (kg > 8 and max(ext) < 1.3 and kg > 0.12 * body_kg):
        if c[2] > 0.5 * (zf_axle + zr_axle) and kg > 30:
            return "engine", "a heavy compact component in the front half"
        return "lump_%d" % ps[0]["id"], "a heavy compact component"
    if area < 0.4:
        return "body", "a small component carried by the body"
    if abs(c[0]) > 0.25 * width and ext[0] < 0.4 and 0.5 < ext[2] < 1.6 and ext[1] > 0.4:
        return "door", "a side panel component"
    if ext[0] > 0.55 * width and c[1] > 0.6 * height and ext[1] < 0.45:
        if c[2] > zf_axle - 0.6:
            return "hood", "a wide component on top at the front"
        if c[2] < zr_axle + 0.6:
            return "trunk", "a wide component on top at the rear"
    if ext[0] > 0.55 * width and c[1] < 0.75:
        if c[2] > hi[2] - 0.45:
            return "bumper_F", "a wide low component at the front end"
        if c[2] < lo[2] + 0.45:
            return "bumper_R", "a wide low component at the rear end"
    return "body", "a light component carried by the body"


BASE = {"body": "body", "hood": "hood", "trunk": "trunk_lid", "bumper_F": "bumper_front",
        "bumper_R": "bumper_rear", "engine": "engine_block", "frame": "frame",
        "subframe_F": "subframe_front", "subframe_R": "subframe_rear"}
SUFFIX = {"paint": "", "paint_open": "_open", "trim": "_trim", "chrome": "_chrome",
          "interior": "_interior", "interior_soft": "_soft", "underbody": "_under",
          "structure": "_structure", "cast": "_cast", "cabin_metal": "_cabin"}
DOOR = {"paint": "door_%s", "paint_open": "door_inner_%s", "trim": "door_trim_%s",
        "chrome": "door_chrome_%s", "interior": "door_card_%s", "interior_soft": "door_soft_%s",
        "underbody": "door_under_%s", "structure": "door_structure_%s", "cast": "door_cast_%s",
        "glass": "glass_door_%s", "cabin_metal": "door_cabin_%s"}


def mesh_name(group, look, where=None):
    """The render mesh's name, in the generated cars' convention (a side token last)."""
    if look == "tyre":
        return "tyre_" + group.split("_")[-1]
    if look == "rim":
        return "rim_" + group.split("_")[-1]
    if look == "brake":
        return "brake_disc_" + group.split("_")[-1]
    if look in ("lamp_front", "lamp_rear"):
        return ("headlight_" if look == "lamp_front" else "taillight_") + (where or "C")
    if group.startswith("door_"):
        return DOOR.get(look, "door_x_%s") % group[5:]
    if look == "glass":
        if group == "trunk":
            return "glass_tailgate"
        return "glass_" + (where or "pane")
    if group.startswith(("hub_", "wheel_")):
        kind, side = group.split("_", 1)
        return "%s%s_%s" % (kind, "" if look == "cast" else SUFFIX.get(look, "_" + look), side)
    return BASE.get(group, group) + SUFFIX.get(look, "_" + look)


def unique(name, taken):
    if name not in taken:
        taken.add(name)
        return name
    head, sep, side = name.rpartition("_")
    side_last = side in ("L", "R", "FL", "FR", "RL", "RR", "C")
    for i in range(2, 1000):
        cand = "%s%d_%s" % (head, i, side) if side_last and head else "%s_%d" % (name, i)
        if cand not in taken:
            taken.add(cand)
            return cand
    raise ValueError(name)


def glass_where(cen, normal, ext):
    """windshield, rear, roof, quarter_L/R for a body pane at centroid `cen` with outward
    `normal` (Rubble's axes). `windshield`: the loader's name for the laminated screen (it
    cracks and stays in its frame; the other panes shatter), and the renderer's screen glass."""
    mid = 0.5 * (ext["z_front"] + ext["z_rear"])
    if abs(cen[0]) < 0.3:
        # (a sedan's backlight is raked 20-30 degrees off the horizontal: its normal 0.87-0.94 up)
        if abs(normal[1]) > 0.98:
            return "roof"
        return "windshield" if cen[2] > mid - 0.2 else "rear"
    return "quarter_" + ("L" if cen[0] > 0 else "R")


def side_of(x):
    return "L" if x > 0.05 else ("R" if x < -0.05 else "C")


def dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))
