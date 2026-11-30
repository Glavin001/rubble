"""Looks for the visual mesh: what each FE part is made of and how it is seen.

Standard library only: imported by `fe_visual.py` and by the Blender side
(`blender_fe_visual.py`), which calls `final_look` once the visibility passes
have measured each part.

Two stages, each with its reason recorded per part:

* `material_class(part, model)`: from data alone (kind, material model,
  density, stiffness, thickness, position against the wheels): never drawn,
  glass, interlayer, rubber, foam, plastic, steel, aluminium, cast (solids),
  and the wheel pieces (tyre, rim, brake).
* `final_look(...)`: the look from the material class and the part's visible
  shares (outside from above and the sides, outside from below, through the
  glass, with the closures removed, its own group alone). Names only break
  ties (lamps).
"""

import math
import re

NEVER_MODELS = ("NULL", "SPRING", "DAMPER", "SPOTWELD", "SEATBELT", "CABLE")
RUBBER_MODELS = ("BLATZ", "MOONEY", "OGDEN", "HYPERELASTIC", "RUBBER")
FOAM_MODELS = ("FOAM", "HONEYCOMB", "CRUSHABLE")

# The looks and their glTF material (names as the generated cars' where they have one).
LOOK_MATERIAL = {
    "paint": "paint", "paint_open": "paint", "glass": "glass",
    "lamp_front": "lamp_lens", "lamp_rear": "lamp_lens_red",
    "tyre": "rubber", "rim": "rim_metal", "brake": "metal_cast", "trim": "trim_black",
    "chrome": "chrome", "interior": "interior_plastic", "interior_soft": "interior_fabric",
    "underbody": "metal_bare", "structure": "metal_bare", "cast": "metal_cast",
    "cabin_metal": "paint",
}

# Triangle budget weight per m2 of kept area (importance by look): what each pool gets (the
# paint, the rest); within a pool the meshes are evened by their surface error (LOOK_P99).
# The cabin 0.9 and 0.6: trim panels and the dash (doubly curved, many small parts) need
# about 2,500-3,000 outer triangles a square metre seen to stay within 2-3 mm (the Camry's
# front door card: 2,500 for 0.78 m2 at 1.2 mm; at 0.28 it got 1,100 and folded into shards).
LOOK_WEIGHT = {
    "paint": 1.0, "paint_open": 0.20, "glass": 0.25, "lamp_front": 1.6, "lamp_rear": 1.6,
    "tyre": 0.9, "rim": 2.0, "brake": 0.25, "trim": 0.6, "chrome": 1.0, "interior": 0.9,
    "interior_soft": 0.6, "underbody": 0.22, "structure": 0.015, "cast": 0.08,
    "cabin_metal": 0.06,
}

# Closed solids (rules section 8 V6): a sheet is drawn at its FE gauge, at least this
# visible minimum (m). 2 mm: what a real panel shows edge-on at a shut line is its hem (the
# outer skin folded over the inner, three gauges of 0.65-0.95 mm), and at arm's length (0.6 m,
# 60 degrees across 1920 pixels: 0.36 mm a pixel) 2 mm is 5-6 pixels, a lit edge, where a
# 0.7 mm gauge is 2 pixels and shimmers. Glass at least 3 mm (a tempered side pane; a
# laminate is drawn at the sum of its layers and interlayer).
LOOK_MIN_THICK = {
    "paint": 0.002, "paint_open": 0.002, "glass": 0.003, "lamp_front": 0.002,
    "lamp_rear": 0.002, "tyre": 0.002, "rim": 0.002, "brake": 0.002, "trim": 0.002,
    "chrome": 0.002, "interior": 0.002, "interior_soft": 0.002, "underbody": 0.002,
    "structure": 0.002, "cast": 0.002, "cabin_metal": 0.002,
}

# After decimation a border vertex is merged into its neighbour where the border moves less
# than this (m): about the decimated surface's own error for the look (its p99 distance to
# the FE surface), so a solid's rim and inner border strip are no denser than its surface.
LOOK_BORDER_TOL = {
    "paint": 0.0008, "paint_open": 0.0015, "glass": 0.0008, "lamp_front": 0.0008,
    "lamp_rear": 0.0008, "tyre": 0.001, "rim": 0.0008, "brake": 0.0015, "trim": 0.001,
    "chrome": 0.0008, "interior": 0.0015, "interior_soft": 0.0015, "underbody": 0.002,
    "structure": 0.003, "cast": 0.002, "cabin_metal": 0.002,
}

# The inner face's triangles against the outer's (its borders are kept exactly; inside them
# it decimates further): inner faces show only through openings, from below and with a
# closure open, and glass's inner face is seen through the pane.
LOOK_INNER = {
    "paint": 0.3, "paint_open": 0.25, "glass": 0.5, "lamp_front": 0.3, "lamp_rear": 0.3,
    "tyre": 0.3, "rim": 0.3, "brake": 0.25, "trim": 0.3, "chrome": 0.3, "interior": 0.3,
    "interior_soft": 0.3, "underbody": 0.2, "structure": 0.2, "cast": 0.2, "cabin_metal": 0.2,
}

# The surface error each look's outer face aims for (p99 distance to the FE surface, m): the
# budget evens every mesh's error against its look's (blender_fe_visual_budget.even_error).
# Paint 0.8 mm (the single-sheet meshes' doors); what is seen close (glass, lamps, chrome,
# rims) the same; trim and tyres 1.2 mm; the cabin 2 mm (seen through the glass or an open
# door: a trim panel past a few mm folds into shards); low-detail looks more.
LOOK_P99 = {
    "paint": 0.0008, "paint_open": 0.003, "glass": 0.0008, "lamp_front": 0.0008,
    "lamp_rear": 0.0008, "tyre": 0.0012, "rim": 0.0008, "brake": 0.003, "trim": 0.0012,
    "chrome": 0.0008, "interior": 0.002, "interior_soft": 0.002, "underbody": 0.004,
    "structure": 0.010, "cast": 0.004, "cabin_metal": 0.004,
}

# A floor under the cabin's meshes: outer triangles per square metre seen. Collapse
# decimation of a trim soup has a cliff: the Camry's front door card (7 parts, 26 k FE
# triangles, 0.78 m2 seen) is 1.2 mm p99 at 2,500 triangles and 14 mm, shards, at 900; its dash
# 3 mm at 12,000 and 17 mm at 6,500. 3,000 a square metre keeps every trim panel above it.
LOOK_MIN_DENSITY = {"interior": 3000.0, "interior_soft": 1500.0}

RIGID_LOOKS =("lamp_front", "lamp_rear", "tyre", "rim", "brake")


def _model(part):
    m = part.get("material") or {}
    return (m.get("model") or "").upper(), m.get("density"), m.get("e_pa")


def wheels(model):
    out = []
    for ax in model.get("axles", []):
        for w in ax["wheel_centres_m"]:
            out.append((w, ax["tyre_radius_m"]))
    return out


def wheel_of(part, model):
    """(wheel index, radial reach / tyre radius) when the part sits in a wheel's cylinder."""
    c = part["centroid_m"]
    lo, hi = part["box_lo_m"], part["box_hi_m"]
    for k, (w, r) in enumerate(wheels(model)):
        d = math.hypot(c[1] - w[1], c[2] - w[2])
        if d < 0.35 * r and abs(c[0] - w[0]) < 0.25:
            reach = max(hi[1] - w[1], w[1] - lo[1], hi[2] - w[2], w[2] - lo[2]) / r
            return k, reach
    return None, 0.0


def wheel_name(model, k):
    """FL, FR, RL, RR for wheel k (front axle first; +X is left)."""
    ws = wheels(model)
    zf = max(w[0][2] for w in ws)
    w = ws[k][0]
    return ("F" if abs(w[2] - zf) < 0.3 else "R") + ("L" if w[0] > 0 else "R")


def material_class(part, model):
    """(class, reason) from data alone."""
    if part.get("excluded"):
        return "never", "excluded by the reader (%s)" % part["excluded"]
    if part["kind"] not in ("shell", "solid") or part["tri_count"] == 0:
        return "never", "no surface (%s)" % part["kind"]
    name, rho, e = _model(part)
    if any(name.startswith(n) for n in NEVER_MODELS):
        return "never", "material %s: a contact or connection element, not a surface" % name
    rho = rho or 0.0
    t = part.get("thickness_m") or 0.0
    wheel, reach = wheel_of(part, model)
    rubbery = any(n in name for n in RUBBER_MODELS) or (
        name == "ELASTIC" and e is not None and e < 1e9 and 700 < rho < 2200)
    if wheel is not None:
        lo, hi = part["box_lo_m"], part["box_hi_m"]
        dy, dz = hi[1] - lo[1], hi[2] - lo[2]
        round_ = dz > 0 and 0.7 < dy / dz < 1.4 and hi[0] - lo[0] < 0.45
        if round_ and (rubbery or (reach > 0.5 and rho < 2600)):
            return "tyre", "rubber-like (%s, %.0f kg/m3), round in wheel %d's cylinder, reaching %.2f of the tyre radius" % (
                name, rho, wheel, reach)
        if round_ and reach > 0.5 and reach < 0.97:
            return "rim", "metal (%.0f kg/m3), round in wheel %d, reaching %.2f of the tyre radius" % (
                rho, wheel, reach)
        if round_ and reach >= 0.97:
            return "tyre", "round, reaching the tyre radius in wheel %d (%s, %.0f kg/m3): the tyre" % (wheel, name, rho)
        if reach <= 0.5 and rho > 2000:
            return "brake", "metal in wheel %d's cylinder, within %.2f of the tyre radius" % (wheel, reach)
    y = (part.get("material") or {}).get("yield_pa")
    if part["kind"] == "shell" and 2050 <= rho <= 2660 and 0.0015 <= t <= 0.008 and (
            e is None or 3e9 <= e <= 95e9) and (y is None or y < 150e6) or (
            part["kind"] == "shell" and 2000 <= rho <= 3600 and t >= 0.0035 and t <= 0.008 and
            e is not None and 60e9 <= e <= 80e9 and y is not None and y < 150e6):
        return "glass", "sheet of %.1f mm at %.0f kg/m3 (E %s): glass" % (
            t * 1e3, rho, "%.0f GPa" % (e / 1e9) if e else "?")
    if part["kind"] == "shell" and 700 <= rho <= 1400 and 0 < t <= 0.0012:
        return "interlayer?", "thin low-density sheet (%.2f mm, %.0f kg/m3)" % (t * 1e3, rho)
    if rubbery:
        return "rubber", "rubber (%s, %.0f kg/m3)" % (name, rho)
    if any(n in name for n in FOAM_MODELS) or (0 < rho < 400):
        return "foam", "foam or honeycomb (%s, %.0f kg/m3)" % (name, rho)
    if 700 <= rho <= 1900:
        return "plastic", "plastic (%.0f kg/m3%s)" % (rho, ", E %.1f GPa" % (e / 1e9) if e else "")
    if part["kind"] == "solid":
        return "cast", "solid of %.0f kg/m3" % rho
    if 6500 <= rho <= 8500:
        return "steel", "steel sheet (%.0f kg/m3, %.2f mm)" % (rho, t * 1e3)
    if 2500 <= rho <= 2950:
        return "aluminium", "aluminium sheet (%.0f kg/m3, %.2f mm)" % (rho, t * 1e3)
    return "steel", "other sheet (%s, %.0f kg/m3): drawn as metal" % (name, rho)


def boxes_coincide(a, b, tol=0.012):
    return all(abs(a["box_lo_m"][i] - b["box_lo_m"][i]) < tol and
               abs(a["box_hi_m"][i] - b["box_hi_m"][i]) < tol for i in range(3))


def resolve_interlayers(parts, mclass):
    """A thin low-density sheet lying on a glass part is that laminate's interlayer."""
    glass = [p for p in parts if mclass[p["id"]][0] == "glass"]
    for p in parts:
        c, why = mclass[p["id"]]
        if c != "interlayer?":
            continue
        host = next((g for g in glass if boxes_coincide(p, g)), None)
        if host is not None:
            mclass[p["id"]] = ("interlayer", why + ", lying on glass part %d: its laminate's "
                               "interlayer, drawn as part of the pane" % host["id"])
        else:
            mclass[p["id"]] = ("plastic", why + " on no glass: plastic")


LAMP_NAME = re.compile(r"lamp|light|lens", re.I)
# named for a lamp but not its lens or housing: mounts, connectors, brackets, a back plate
LAMP_NOT = re.compile(r"mount|connector|clamp|brkt|bracket|back|wire|harness|steer", re.I)


def final_look(part, mclass, vis, ext, group):
    """(look or None, reason). `vis`: the part's visible area shares (a_up, a_down, b, c, d);
    `ext`: the car's extents {z_front, z_rear}; `group`: its physics part."""
    c, why = mclass
    a_up, a_down, b, cc, d = vis
    if c in ("never", "interlayer"):
        return None, why
    tag = "seen: outside %.2f, below %.2f, through glass %.2f, closures off %.2f, alone %.2f" % tuple(vis)
    if c == "glass" and a_up < 0.5:
        # every pane is seen from outside over most of its area (0.81-0.99 on the five
        # models); glass by its material but hidden (the Rogue's air-flow channels behind its
        # grille, 0.01-0.15) is not a pane: black trim
        return ("trim", "%s; seen from outside under 0.5: not a pane, trim; %s" % (why, tag)) if a_up >= 0.12 or b >= 0.05 else (None, why + "; hidden")
    if c in ("tyre", "rim", "glass"):
        return c, "%s; %s" % (why, tag)
    if c == "brake":
        return ("brake", why) if max(vis) > 0.02 else (None, why + "; hidden")
    if a_up >= 0.12:
        cen = part["centroid_m"]
        end = min(ext["z_front"] - cen[2], cen[2] - ext["z_rear"])
        area = part.get("area_m2") or 0.0
        nm = part.get("name") or ""
        named = bool(LAMP_NAME.search(nm)) and not LAMP_NOT.search(nm)
        lampish = (c in ("plastic", "steel", "aluminium") and end < 0.55 and 0.45 < cen[1] < 1.35 and
                   abs(cen[0]) > 0.2 and 0.004 < area < 0.45 and
                   group not in ("bumper_F", "bumper_R"))
        # a plastic part there seen well, or one named a lamp: the decks lump their lamps
        # (housing and lens one part, at a metal's density), so metal there needs the name
        if lampish and (named or (c == "plastic" and a_up > 0.5)):
            front = cen[2] > 0.5 * (ext["z_front"] + ext["z_rear"])
            return ("lamp_front" if front else "lamp_rear"), "%s; a lens %.2f m from the %s end%s; %s" % (
                why, end, "front" if front else "rear", ", name agrees" if named else "", tag)
        if c in ("steel", "aluminium"):
            return "paint", "%s; outside; %s" % (why, tag)
        if c == "cast" and group.startswith(("engine", "lump_", "subframe")):
            return "cast", "%s; a lump, seen from outside; %s" % (why, tag)
        if c == "plastic":
            if group in ("bumper_F", "bumper_R") and area > 0.15:
                return "paint", "%s; a bumper cover; %s" % (why, tag)
            if area > 0.6 and a_up > 0.4:
                return "paint", "%s; a large outside panel; %s" % (why, tag)
        return "trim", "%s; outside, small, low or not metal: black trim; %s" % (why, tag)
    if b >= 0.05:
        if c in ("steel", "aluminium"):
            # the body's painted sheet metal and the hardware seen through the glass (floor,
            # firewall, door inner panels, window regulators): a mesh of its own, so the trim
            # it would share a mesh with keeps its triangles (the Camry's door cards were
            # 21 parts, 14 of them the regulator's steel, decimated into shards)
            return "cabin_metal", "%s; seen through the glass: painted sheet metal; %s" % (why, tag)
        return ("interior_soft" if c == "foam" else "interior"), "%s; seen through the glass; %s" % (why, tag)
    if a_down >= 0.12:
        if c in ("plastic", "rubber", "foam"):
            return "trim", "%s; seen from below; %s" % (why, tag)
        return ("cast" if c == "cast" else "underbody"), "%s; seen from below; %s" % (why, tag)
    lumpy = c == "cast" or group.startswith(("engine", "lump_"))
    if cc >= 0.12:
        if lumpy:
            return "cast", "%s; seen with the closures off; %s" % (why, tag)
        if c in ("plastic", "rubber", "foam"):
            return "trim", "%s; seen with the closures off; %s" % (why, tag)
        return "paint_open", "%s; seen with the closures off (jambs, bays): painted; %s" % (why, tag)
    if d >= 0.12:
        if lumpy:
            return "cast", "%s; seen when its part comes off; %s" % (why, tag)
        return "structure", "%s; seen only when its part comes off: low detail; %s" % (why, tag)
    return None, "%s; hidden from every view: not drawn; %s" % (why, tag)
