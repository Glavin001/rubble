#!/usr/bin/env python3
"""Declare a reference's body nodes on a twin's parts: the twin's node layout is its reference's.

    python3 -I tools/vehicle-kit/fit_points.py KIT_SUMMARY FIT.json REF_COARSE OUT_FIT.json [--reach M]

KIT_SUMMARY is a kit build's summary (`car.sh kit_fit`, the folder with model.json): its sheets
are named by fitted part (`front_rail_l_2`, a wall run `front_rail_l_2_s3`). REF_COARSE is the
reference's reduced car (`coarse.json`). Every reference body node (named `b<digit>...`) on the
left or the centre (the reduction mirrors the right) goes into OUT_FIT as a `points` entry of the
fitted body part whose sheet is nearest to it (`stations::declared` snaps it onto that sheet; one
farther than `--reach`, default 0.05 m, is listed and left out: the kit has no steel where the
reference keeps a node, a shape fault to fix in the part). Closures, bumper, glass and lumps
are not body parts and take no point. A reference node nearer to a lump (`lump_*`, `rides_*`)
than to any body sheet is on what the kit carries as a lump (a subframe mount) and is listed and
left out too: declared on the nearest body sheet it became a node 5 cm from the reference's.
With --closures[=GROUP,...] (off by default; all doors, or the reference groups listed) the reference's closure nodes (its doors', hood's and trunk
lid's) are declared too, each on the nearest sheet of the twin's same closure (a front door's
nodes on the front door's parts, its side): the reduction otherwise lays a door's nodes by the
door's own steel, and a door fitted as its sheets lost the belt line's node chain the
reference's door carries its load along (80 offset: 2 kN where the reference holds 60).
(Leaving out the nodes nearest a door, fender or bumper as well lost 12 matched nodes.) The node sites are measured data in the local fit (no
number is tuned); the reduction places hard points before its members' own seeds.

Prints how many nodes were declared, per part, and the ones out of reach. Standard library only.
"""
import json
import math
import os
import re
import sys
from array import array

LUMPS_CLAIM = "--lumps-claim" in sys.argv
# --skin-nodes (off by default): the reference's body skin nodes (`bs...`) are declared too. The
# reduction lays the twin's skin nodes by its own skin, and where they fall decides how many
# chords share a sheet's cells (80 offset: the A-pillar's lower chords took 13 % of their cells
# on the twin's layout, 20 to 46 % on the reference's). --skin-nodes=Z: only those ahead of z = Z
# (metres along the car; the roof's skin nodes, declared, tore the twin's roof in both crashes)
SKIN_NODES = next((float(x.split("=", 1)[1]) if "=" in x else -math.inf for x in sys.argv if x.startswith("--skin-nodes")), None)
CLOSURES = next((x.split("=", 1)[1].split(",") if "=" in x else ["door_FL", "door_RL"] for x in sys.argv if x.startswith("--closures")), None)
# a reference closure group -> the twin's catalog prefix and side suffix its nodes go on
CLOSURE_OF = {"door_FL": ("door_front", "_l"), "door_RL": ("door_rear", "_l")}
if CLOSURES:
    CLOSURE_OF = {k: v for k, v in CLOSURE_OF.items() if k in CLOSURES}
MOUNTED = ("lump", "rides")
NOT_BODY = ("door", "hood", "trunk", "fender", "bumper", "cover", "glass", "lamp", "lump", "seat", "mirror", "grille", "wheel", "tyre", "tire")


def load(d):
    m = json.load(open(os.path.join(d, "model.json")))
    n = array("f")
    n.frombytes(open(os.path.join(d, "nodes.f32"), "rb").read())
    if sys.byteorder == "big":
        n.byteswap()
    return m, n


def main():
    a = [x for x in sys.argv[1:] if x != "--lumps-claim" and not x.startswith("--skin-nodes") and not x.startswith("--closures")]
    reach = 0.05
    if "--reach" in a:
        i = a.index("--reach")
        reach = float(a[i + 1])
        del a[i:i + 2]
    if len(a) != 4:
        sys.exit(__doc__)
    m, n = load(a[0])
    fit = json.load(open(a[1]))
    parts = fit["parts"]
    ref = json.load(open(a[2]))
    # the kit's body sheets' vertices (every 4th, a 1-2 cm grid), on a 5 cm hash
    cell = 0.05
    grid = {}
    for p in m["parts"]:
        name = p["name"]
        own = re.sub(r"_s\d+$", "", name)
        if not int(p["node_count"]):
            continue
        if LUMPS_CLAIM and name.startswith(MOUNTED):
            own = "!" + name  # a lump: it claims the reference nodes nearest to it
        elif CLOSURES and own in parts and any(own.startswith(c) and (not sd or re.search(sd + r"(_\d+)?$", own)) for c, sd in CLOSURE_OF.values()):
            own = "#" + own  # a closure's sheet: only its own closure's reference nodes
        # (a seat's base made body, `seat_frame`: part_classify SEAT_BODY_GROUPS, takes its reference nodes)
        elif own not in parts or (any(own.startswith(x) for x in NOT_BODY) and not own.startswith("seat_frame")) or p.get("kind", "shell") != "shell":
            continue
        s, c = int(p["node_start"]), int(p["node_count"])
        for k in range(s, s + c, 4):
            q = (n[4 * k], n[4 * k + 1], n[4 * k + 2])
            grid.setdefault(tuple(int(math.floor(v / cell)) for v in q), []).append((q, own))

    def nearest(x, want=None):
        best = (math.inf, None)
        r = int(math.ceil(reach / cell))
        b = [int(math.floor(v / cell)) for v in x]
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                for k in range(-r, r + 1):
                    for q, own in grid.get((b[0] + i, b[1] + j, b[2] + k), ()):
                        if (want is None) == own.startswith("#") or want is not None and not own[1:].startswith(want[0]) or want is not None and want[1] and not re.search(want[1] + r"(_\d+)?$", own):
                            continue
                        d = math.dist(q, x)
                        if d < best[0]:
                            best = (d, own)
        return best

    got, far, other = {}, [], []
    for nd in ref["nodes"]:
        want = CLOSURE_OF.get(nd.get("part")) if CLOSURES else None
        body = nd["name"][:1] == "b" and (nd["name"][1:2].isdigit() or SKIN_NODES is not None and nd["name"][1:2] == "s" and nd["name"][2:3].isdigit() and nd["pos"][2] > SKIN_NODES)
        if not (want or body) or nd["pos"][0] < -0.02:
            continue
        d, own = nearest(nd["pos"], want)
        own = own and own.lstrip("#")
        if own is None or d > reach:
            far.append((nd["name"], d))
            continue
        if own.startswith("!"):
            other.append((nd["name"], own[1:], d))
            continue
        got.setdefault(own, []).append([round(v, 4) for v in nd["pos"]])
    for q in parts.values():  # an earlier run's points go: only this run's are declared
        q.pop("points", None)
        q.pop("points_reach", None)
    for own, pts in got.items():
        parts[own]["points"] = pts
        parts[own]["points_reach"] = reach
    json.dump(fit, open(a[3], "w"))
    print(f"declared {sum(len(v) for v in got.values())} reference body nodes on {len(got)} parts; {len(far)} out of reach ({1e3 * reach:.0f} mm); {len(other)} nearer a part that is not body")
    for own in sorted(got, key=lambda k: -len(got[k])):
        print(f"  {own:28} {len(got[own])}")
    for name, own, d in other:
        print(f"  on {own}: {name} ({1e3 * d:.0f} mm)")
    for name, d in far:
        print(f"  out of reach: {name} ({'none' if d == math.inf else f'{1e3 * d:.0f} mm'})")


if __name__ == "__main__":
    main()
