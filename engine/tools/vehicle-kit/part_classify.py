"""part_classify.py (module of part_table.py): every steel sheet of a car's neutral summary into one catalog part.

A sheet is classified by its name's keywords AND by where it sits in the car's own layout
(models name the same member differently, and some names are wrong: a "shotgun" under the
floor is a rail). Layout coordinates: z as a fraction of the wheelbase from the front axle
(0 front axle, -1 rear axle, nose positive), h as a fraction of the roof height above the
ground, x as a fraction of the half width. What is not body goes into a named `other_*`
group, so that no mass is lost.
"""
import os
import re

CATALOG = [
    ("Front structure", ["bumper_beam_front", "crash_box", "front_rail", "rail_root_torque_box", "upper_rail",
                         "radiator_support", "front_wheel_house", "strut_tower", "cowl", "firewall", "subframe_front"]),
    ("Cabin", ["sill", "floor_pan", "tunnel", "floor_cross_member", "heel_kick", "hinge_pillar", "a_pillar", "b_pillar",
               "roof_rail", "header_front", "header_rear", "roof_bow", "roof_panel", "body_side_outer", "cross_car_beam"]),
    ("Rear structure", ["c_pillar", "quarter_inner", "rear_wheel_house", "rear_floor", "rear_rail", "rear_cross_member",
                        "rear_bulkhead", "parcel_shelf", "rear_panel", "bumper_beam_rear"]),
    ("Closures", ["door_front_outer", "door_front_inner", "door_front_beam", "door_rear_outer", "door_rear_inner",
                  "door_rear_beam", "hood_outer", "hood_inner", "trunk_outer", "trunk_inner", "fender"]),
]
STRUT_TOP = os.environ.get("STRUT_TOP") == "1"
if STRUT_TOP:
    CATALOG[2][1].append("rear_strut")
BATTERY_TRAY = os.environ.get("BATTERY_TRAY") == "1"
if BATTERY_TRAY:
    CATALOG[0][1].append("battery_tray")
EXHAUST_BODY = os.environ.get("EXHAUST_BODY") == "1"
if EXHAUST_BODY:
    CATALOG.append(("Exhaust", ["exhaust_pipe"]))
# SEAT_BODY_GROUPS=PATH (off unless set; the reference's reduction groups, `fe_convert --groups`):
# a seat part the reference's own reduction makes body (its rails, foot plates, mounts, back
# frame: bolted to the floor, its nodes stand on them) is a body part of the twin's own,
# `seat_frame`. As riding mass the crossover twin had no node inboard of 0.37 m across its
# cabin floor, and a plane along the floor 0.3 m left of centre carried nothing of the 576 kN
# its reference's seat rails and cross members carry there in a side impact.
_SG = os.environ.get("SEAT_BODY_GROUPS")
SEAT_BODY = set()
if _SG:
    import json as _json
    _g = _json.load(open(_SG)).get("body", [])
    SEAT_BODY = {str(x).lower().strip() for x in (_g if isinstance(_g, list) else _g.get("parts", []))}
    CATALOG[1][1].append("seat_frame")
SEAT_BASE_TOP = 0.8  # m above the ground
PARTS = [p for _, ps in CATALOG for p in ps]
# sums that compare where models (and our car) draw a boundary differently
SUMS = {
    "door_front (outer + inner + beam)": ["door_front_outer", "door_front_inner", "door_front_beam"],
    "door_rear (outer + inner + beam)": ["door_rear_outer", "door_rear_inner", "door_rear_beam"],
    "hood (outer + inner)": ["hood_outer", "hood_inner"],
    "trunk (outer + inner)": ["trunk_outer", "trunk_inner"],
    "floor_pan + tunnel": ["floor_pan", "tunnel"],
    "front_rail + crash_box + rail_root": ["front_rail", "crash_box", "rail_root_torque_box"],
    "side ring (sill + pillars + roof_rail + body_side_outer + quarter_inner)":
        ["sill", "hinge_pillar", "a_pillar", "b_pillar", "c_pillar", "roof_rail", "body_side_outer", "quarter_inner"],
    "rear_floor + rear_rail + rear_cross_member": ["rear_floor", "rear_rail", "rear_cross_member"],
    "front_wheel_house + strut_tower": ["front_wheel_house", "strut_tower"],
    "firewall + cowl": ["firewall", "cowl"],
    "parcel_shelf + rear_bulkhead": ["parcel_shelf", "rear_bulkhead"],
}
# long members: the axis their section is cut across ("xz": cross members across x and long members across z)
LONG = {"bumper_beam_front": "x", "bumper_beam_rear": "x", "crash_box": "z", "front_rail": "z", "upper_rail": "z",
        "rail_root_torque_box": "z", "radiator_support": "x", "cowl": "x", "sill": "z", "floor_cross_member": "xz",
        "heel_kick": "x", "tunnel": "z", "hinge_pillar": "y", "a_pillar": "y", "b_pillar": "y", "c_pillar": "y",
        "roof_rail": "z", "header_front": "x", "header_rear": "x", "roof_bow": "x", "rear_rail": "z",
        "rear_cross_member": "x", "door_front_beam": "z", "door_rear_beam": "z", "cross_car_beam": "x"}
# our car's closures are one sheet each: compared by their sums, not by member
ONE_SHEET = ("door_front_outer", "door_front_inner", "door_rear_outer", "door_rear_inner", "hood_outer", "hood_inner",
             "trunk_outer", "trunk_inner")
SKINNED = ("sill", "hinge_pillar", "a_pillar", "b_pillar", "c_pillar", "roof_rail")  # wrapped by body_side_outer

# our generated car's own part names (prefix match, longest first)
ALIASES = sorted({
    "impact_beam_front": "bumper_beam_front", "impact_beam_rear": "bumper_beam_rear", "rail_root": "rail_root_torque_box",
    "floor_longitudinal": "floor_cross_member", "seat_crossmember": "floor_cross_member",
    "inner_apron": "front_wheel_house", "rear_tower": "rear_wheel_house", "rad_support": "radiator_support",
    "windscreen_header": "header_front", "rear_header": "header_rear", "glass_rear_frame": "parcel_shelf",
    "glass_windshield_frame": "cowl", "quarter_": "body_side_outer", "tail_panel": "rear_panel", "hood": "hood_outer",
    "trunk_lid": "trunk_outer", "subframe_rear": "other_subframe_rear", "driveshaft": "other_powertrain",
    "differential": "other_powertrain", "steering_rack": "other_steering", "exhaust": "other_exhaust",
    "fuel_tank": "other_fuel", "wheel_well_f": "front_wheel_house", "wheel_well_r": "rear_wheel_house",
    **{p: p for p in PARTS},
}.items(), key=lambda kv: -len(kv[0]))


def steel(p):
    """a sheet of the body's metal: steel, or aluminium by its modulus (an aluminium bumper beam is
    structure; models give extrusions a density below 2,700, measured 2,255), not plastic or glass
    (glass: 2,500 kg/m3 and 70 GPa like aluminium, but it yields near 30 MPa, aluminium past 100)"""
    mt = p.get("material") or {}
    d = mt.get("density") or 0
    return (p["kind"] == "shell" and not p.get("excluded") and (d > 2600 or (d > 2000 and (mt.get("yield_pa") or 0) >= 1e8))
            and (mt.get("e_pa") or 0) > 5e10 and (p.get("thickness_m") or 0) > 0 and p.get("box_lo_m"))


def layout(m):
    """the car's own frame: front axle z, wheelbase, ground, half width, roof height, the roof panel's z range,
    the front bumper beam's z"""
    zs = [a["z_m"] for a in m["axles"]]
    zf, wb = max(zs), max(zs) - min(zs)
    fa = max(m["axles"], key=lambda a: a["z_m"])
    y0 = sum(c[1] for c in fa["wheel_centres_m"]) / len(fa["wheel_centres_m"]) - fa["tyre_radius_m"]
    st = [p for p in m["parts"] if steel(p)]
    skin = [p for p in st if p["mass_kg"] >= 2 and p["thickness_m"] <= 0.0013]
    hw = max(max(abs(p["box_lo_m"][0]), abs(p["box_hi_m"][0])) for p in skin)
    H = max(p["box_hi_m"][1] for p in skin) - y0
    L = dict(zf=zf, wb=wb, y0=y0, hw=hw, H=H)
    top = [p for p in st if (p["centroid_m"][1] - y0) / H > 0.88 and abs(p["centroid_m"][0]) < 0.1 * hw]
    roof = max(top, key=lambda p: p["mass_kg"])
    L["roof_id"] = roof["id"]
    L["roof_z"] = (roof["box_lo_m"][2], roof["box_hi_m"][2])
    bump = [p for p in st if re.search(r"bumper|impact_beam", p["name"].lower()) and p["centroid_m"][2] > zf]
    L["bumper_z"] = max(bump, key=lambda p: p["mass_kg"])["centroid_m"][2] if bump else None
    return L


class Feat:
    """a sheet in layout coordinates"""
    def __init__(s, p, L):
        lo, hi, c = p["box_lo_m"], p["box_hi_m"], p["centroid_m"]
        s.p, s.L = p, L
        s.raw = p["name"].lower().strip()
        s.n = re.sub(r"[\s\-_.]+", "", re.sub(r"^\d+[_\s]*", "", s.raw))
        s.t = p["thickness_m"] * 1e3
        s.sx = c[0]
        s.x = abs(c[0]) / L["hw"]
        s.z = (c[2] - L["zf"]) / L["wb"]
        s.zlo, s.zhi = (lo[2] - L["zf"]) / L["wb"], (hi[2] - L["zf"]) / L["wb"]
        s.h = (c[1] - L["y0"]) / L["H"]
        s.hlo, s.hhi = (lo[1] - L["y0"]) / L["H"], (hi[1] - L["y0"]) / L["H"]
        s.dx, s.dy, s.dz = (hi[k] - lo[k] for k in range(3))
        s.central = (lo[0] < -0.12 * L["hw"] and hi[0] > 0.12 * L["hw"]) or s.x < 0.08
        s.side = "C" if s.central else ("L" if c[0] > 0 else "R")
        s.inner = bool(re.search(r"inner|inside|reinf|support|suprt|frame|brkt|lever|hinge|lock|sill|(^|[\s\-_.])i([\s\-_.]|$)", s.raw))
        s.outer = bool(re.search(r"outer|outside|(^|[\s\-_.])o([\s\-_.]|$)", s.raw))

    def W(s, *words):
        return any(w in s.n for w in words)


def _roof(f):
    L = f.L
    if f.p["id"] == L["roof_id"]:
        return "roof_panel"
    if not f.central:
        return "roof_rail"
    if f.dx > 0.9 * L["hw"] and f.dz > 0.6 * (L["roof_z"][1] - L["roof_z"][0]):
        return "roof_panel"
    pos = (f.p["centroid_m"][2] - L["roof_z"][0]) / (L["roof_z"][1] - L["roof_z"][0])
    return "header_front" if pos > 0.85 else "header_rear" if pos < 0.15 else "roof_bow"


def _crash_box(f):
    zb = f.L["bumper_z"]
    return zb is not None and f.p["box_lo_m"][2] > zb - 0.30 and 0.25 < f.x < 0.8 and not f.central and f.h < 0.5


def _rail(f):
    if f.h > 0.75:
        return _roof(f)
    if f.W("upper", "shotgun") and f.h > 0.4 and f.z > -0.25 and not f.central:
        return "upper_rail"
    if f.z > -0.07:
        return "crash_box" if _crash_box(f) else "front_rail"
    if f.z > -0.30:
        return "rail_root_torque_box"
    return "floor_cross_member" if f.z > -0.72 else "rear_rail"


UPPER_SPELLINGS = os.environ.get("UPPER_SPELLINGS") == "1"
HOOD_STOPS = os.environ.get("HOOD_STOPS") == "1"
FRAME_SPELLINGS = os.environ.get("FRAME_SPELLINGS") == "1"
MECH_PREFIX = os.environ.get("MECH_PREFIX") == "1"
RAIL = re.compile(r"r(e?a|ae?)r?il")  # rail, reail, raril
PILLAR = re.compile(r"[abcd]pil+[ae]r")
MEMBER = ("xmember", "cross", "support", "suprt", "supprt", "brace", "reinf", "rail", "long", "transver", "extension",
          "section", "structure", "connector", "sup")


def _floor(f):
    if f.W("tunnel"):
        return "tunnel"
    if f.W(*MEMBER) or f.t >= 1.35:
        lateral = f.dx > 1.5 * f.dz
        if f.z < -0.82:
            return "rear_cross_member" if lateral else "rear_rail"
        if f.z < -0.62 and lateral:
            return "heel_kick"
        if f.z > -0.30 and not lateral:
            return "rail_root_torque_box"
        return "floor_cross_member"
    return "floor_pan" if f.z > -0.62 else "rear_floor"


def _pillar(f):
    if f.z > -0.48:
        return "a_pillar" if (f.h > 0.6 or (f.W("upper") and f.h > 0.5)) else "hinge_pillar"
    return "b_pillar" if f.z > -0.75 else "c_pillar"


def classify(f, ours=False):
    """catalog part or other_* group of one steel sheet (ours: the generated car, named by our own part names)"""
    W, n, raw = f.W, f.n, f.raw
    if ours:
        # a kit assembly's piece is named by its catalog part: <part>_<l|r|c>[_<n>]
        bare = re.sub(r"(_[lrc])?(_\d+)?$", "", raw)
        if bare in PARTS or bare.startswith("other_"):
            return bare
        if raw.startswith("door_"):  # door_FL, door_RL_beam: one sheet is skin and frame together
            return ("door_front" if raw[5] == "f" else "door_rear") + ("_beam" if "beam" in raw else "_outer")
        for a, c in ALIASES:
            if raw.startswith(a):
                return c
    front = f.z > -0.5
    biw = raw.startswith("biw")
    # --- not the body
    if W("daq", "accelerom"):
        return "other_test_equipment"
    if re.match(r"in\s*-", raw):
        return "other_seats" if W("seat") else "other_interior"
    # STRUT_TOP=1 (off by default): a rear strut's top, cap, rod and tube as a body part of their
    # own. The measured car's model welds them into one group joined to the body by a rigid
    # link, so its reduction makes them body (a node on the rod's top, 5 mm off); as suspension
    # the twin had no steel within 9 cm of that node. (With the wheel house they touch, they
    # became one piece and the house's fit went from 37 to 99 mm at the 95th percentile.)
    if STRUT_TOP and not front and re.search(r"strut\w*(top|cap|rod|tube)", n):
        return "rear_strut"
    # BATTERY_TRAY=1 (off by default): the battery's tray and the brackets that hold it to the
    # front rail as a body part of their own. The measured car's model welds them to the rail,
    # so its reduction makes them body and stands nodes on them; filed as powertrain (and under
    # the fitter's least mass) the twin had none there, and its node nearest landed 4-5 cm away
    # on the rail with a beam that shared the rail's strength with the strut tower's diagonal.
    if BATTERY_TRAY and front and W("battery") and re.search(r"plate|tray|br?a?c?kt|bracket|support", n):
        return "battery_tray"
    if re.search(r"(strut|ock)hous|struttower|housingsupport", n) and not W("susp"):
        return "strut_tower" if front else "rear_wheel_house"
    if W("seat", "headrest", "armrest") and not W("xmember", "crossmember"):
        # (its base only, under SEAT_BASE_TOP above the ground: rails, rods, feet, lower frames;
        # a seat back's upper frame reaches the floor only through what the reduction makes lumps)
        if raw in SEAT_BODY and f.p["centroid_m"][1] - f.L["y0"] < SEAT_BASE_TOP:
            return "seat_frame"
        if not biw:
            return "other_seats"
        return "parcel_shelf" if f.h > 0.55 else "rear_bulkhead"
    # EXHAUST_BODY=1 (off by default): the exhaust's pipes (not the manifold, which is the
    # engine's) as a body part. The measured car's reduction files its pipes as body and stands
    # nodes on them (one under the engine); riding as mass, the twin had none there, and the
    # nodes nearby took that node's place among their nearest: a beam the measured car does not
    # have then shared the rail's cell with the strut tower's diagonal.
    if EXHAUST_BODY and W("exh", "mufler", "muffler", "catal") and not W("manifold"):
        return "exhaust_pipe"
    if W("exh", "mufler", "muffler", "catal"):
        return "other_exhaust"
    if W("gastank", "fueltank", "fuel"):
        return "other_fuel"
    if W("steering", "tierod"):
        return "other_steering"
    if (re.search(r"sub[fr][a-z]{0,3}m|cradle|suspe[ns]+ionframe", n) and not RAIL.search(n)) or raw.startswith("subframe"):
        return "subframe_front" if front else "other_subframe_rear"
    # the cross-car beam behind the dash (its tubes, the brackets at its ends on the pillars, its
    # legs to the tunnel): steel that ties the A-pillars across the car, body not trim
    if W("ipbeam", "crosscar", "cockpitbeam", "dashtunnelleg"):
        return "cross_car_beam"
    if W("ipbeam", "dash", "airbag", "console", "pedal", "emergency", "glovebox"):
        return "other_interior"
    if W("door", "dor", "window") and not W("radiator"):
        pre = "door_front" if f.z > -0.56 else "door_rear"
        if re.search(r"bar|beam|impact|rod", n):
            return pre + "_beam"
        return pre + ("_outer" if f.outer or not f.inner and f.t < 1.2 and not W("main", "large", "window") else "_inner")
    # FRAME_SPELLINGS=1 (off by default): the front rails' sheets under the name "engine frame"
    # ("engineframe", "enginesectionframe", their supports, not an engine mount). Filed as
    # powertrain by "engine", one reference's rail plates rode with the engine and its front
    # rails and radiator support were welded to nothing behind them. Also a sheet whose name
    # starts with the subframe ("subframe rail under") is the subframe's, not a rail: filed as
    # front rail by "rail", the subframe's lower rail became a loose rail piece 10 cm below the rail.
    if FRAME_SPELLINGS and W("engineframe", "enginesectionframe") and not W("mount"):
        return _rail(f)
    if FRAME_SPELLINGS and re.match(r"(\d+_)?subfr", raw):
        return "subframe_front" if front else "other_subframe_rear"
    if W("engine", "transmission", "transaxle", "oilpan", "fluidpan", "beltdisk", "beltwheel", "alternator", "manifold",
         "intake", "driveshaft", "driverod", "coolant", "hose", "battery", "mastercyl", "boos", "pully"):
        return "other_powertrain"
    if re.search(r"tire|tyre|(?<!t)rim|rotor|drum|caliper|hub|spind|upright|nuckle|disk|wheel(?!well|hous)|brake", n):
        return "other_wheels_brakes"
    if re.search(r"aarm|controlarm|susp|swaybar|antisway|antirol|spring|shock|stru[tb]|stut|axel|axle", n):
        return "other_suspension"
    # --- closures and bolt-on
    if PILLAR.search(n):
        return _pillar(f)
    # HOOD_STOPS=1 (off by default): a hood stop (the rubber bumper the closed hood rests on, and
    # its bracket) is screwed to the body under the hood's edge, not part of the hood: it rides
    # as a bracket. Filed under the hood by its name, a 59 g stop 17 cm below the hood's edge
    # became a hood piece the kit could not reach from the body (the next reference's build).
    if HOOD_STOPS and W("hoodstop", "hoodbump"):
        return "other_brackets"
    if W("hood"):
        return "hood_inner" if f.inner else "hood_outer"
    if W("hatch") and not raw.startswith("ob") and not re.match(r"\d+_ob", raw):  # the opening's ring
        if not f.central:
            return "c_pillar"
        return "header_rear" if f.h > 0.8 else "rear_panel"
    if W("trunk", "hatch", "liftgate", "decklid"):
        if W("floor"):
            return _floor(f)
        if W("frame") and not W("hatch"):
            return "parcel_shelf" if f.h > 0.6 else "rear_panel"
        if W("panel", "latch") and f.h < 0.5:
            return "rear_panel"
        return "trunk_inner" if f.inner else "trunk_outer"
    if W("fender"):
        return "fender"
    if W("bumper", "impactbeam"):
        return "bumper_beam_front" if front else "bumper_beam_rear"
    if W("crashbox", "crushcan", "crushbox"):
        return "crash_box" if front else "rear_rail"
    # MECH_PREFIX=1 (off by default): in a naming scheme that marks mechanical parts by a
    # prefix ("MC - ", "f-mc", "f-mech"), a radiator's mount brackets are the radiator's, not
    # the body's radiator support. One reference's support is a plastic module (not steel):
    # filed as support, its radiator's brackets became loose steel pieces welded to nothing.
    if MECH_PREFIX and W("radiator") and re.match(r"(mc|f-?mc|f-?mech)\b", raw):
        return "other_powertrain"
    if W("radiator", "radsupport"):
        return "radiator_support"
    # --- body
    if W("firewall", "toepan", "dashpanel"):
        if RAIL.search(n) and f.h < 0.3:
            return _rail(f)
        if f.h > 0.5:
            return "cowl"
        if f.h < 0.22 and not f.central:
            return "rail_root_torque_box" if f.z > -0.30 else "floor_cross_member"
        return "firewall"
    if W("cowl", "tray"):
        return "cowl"
    if W("sidepanel", "unibodyframe", "bodyside"):
        return "body_side_outer"
    if W("roof", "header") or (W("bow") and f.h > 0.8):
        return _roof(f)
    if W("wheelwell", "wheelhous", "apron"):
        return "front_wheel_house" if front else "rear_wheel_house"
    if W("rocker", "sill"):
        return "sill"
    if W("shelf", "parcel"):
        return "parcel_shelf"
    if W("quarter"):
        return "quarter_inner" if f.inner else "body_side_outer"
    if W("closeout", "rearpanel", "tailpanel", "lightmount", "latchsupport", "lighthousing", "lighgthousing"):
        return "rear_panel"
    if W("tunnel"):
        return "tunnel"
    if UPPER_SPELLINGS and W("tiebar"):
        return "radiator_support"  # the tie bar from the support's top to the upper rail is its own
    # UPPER_SPELLINGS=1 (off by default): the upper load path's members under other spellings
    # (an upper rail written "uppertail" or "uppertaril", the tie bar from the radiator
    # support's top to the upper rail). Left as unnamed they ride as mass, and one side's
    # upper rail and bridge are not built; as upper rail, fit.py merges the 1 mm tie bars into
    # the rail's member and the front came out stiffer than measured (pitch twice, handoff)
    if RAIL.search(n) or W("shotgun", "longitudinal", "frameupper") or (UPPER_SPELLINGS and W("uppertail", "uppertaril")):
        return _rail(f)
    if W("floor", "flor"):
        return _floor(f)
    if W("xmember", "crossmember"):
        if f.h > 0.8:
            return _roof(f)
        return "cowl" if (f.z > -0.2 and f.h > 0.5) else _floor(f)
    if _crash_box(f) and f.t >= 1.2:
        return "crash_box"
    if f.central and f.h < 0.4 and f.t < 1.3 and f.dx > 0.8 * f.L["hw"] and f.p["mass_kg"] > 2:  # an unnamed floor panel
        return _floor(f)
    if W("brkt", "bracket", "mount", "plate", "hinge", "support", "suprt", "reinf", "brace"):
        return "other_brackets"
    return "other_unnamed"
