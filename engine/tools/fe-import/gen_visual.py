#!/usr/bin/env python3
"""`visual.json` for a generated design's own drawing, so `fe_convert --visual` binds it to
the nodes the reduction made (docs/generated-vehicles-lessons.md 30.4).

    python3 -I engine/tools/fe-import/gen_visual.py SUMMARY_DIR CAR_DIR

SUMMARY_DIR is `gen_summary`'s (its `visual/<design>.glb`); CAR_DIR a first conversion's
(`fe_convert SUMMARY_DIR --out CAR_DIR --coarse-only`: its reduce_report.json says which
group each written part went to). Each mesh of the drawing takes the group of the part of
its name; a mesh that is several parts' solids (`structure_*`) or the shell is the body's;
a wheel's rim, tyre and disc are its raycast wheel; an arm, strut or shaft rides its hub.
Sheet metal is bound as paint over its group's skin, panes as glass, a piece that spans
its group (headliner, the body-in-white's solids, trim cards, liners) to the group's nodes,
a small hard piece as one frame; a door's glass, trim, handle and mirror are its door's. Standard library only.
"""
import json
import os
import re
import struct
import sys

PAINT = ("body_shell", "door_", "hood", "trunk_lid", "tailgate", "fender_", "bumper_")


def main():
    summary, car = sys.argv[1], sys.argv[2]
    vis = os.path.join(summary, "visual")
    glb = [f for f in os.listdir(vis) if f.endswith(".glb")][0]
    raw = open(os.path.join(vis, glb), "rb").read()
    n = struct.unpack("<I", raw[12:16])[0]
    names = [m.get("name", "") for m in json.loads(raw[20 : 20 + n])["meshes"]]
    report = json.load(open(os.path.join(car, "reduce_report.json")))
    groups = {g["name"] for g in report["groups"]}
    host = {d["name"]: d.get("host") for d in report["decisions"]}
    # a kit assembly says how each piece is drawn (visual/looks.json); a design is guessed by name
    lp = os.path.join(vis, "looks.json")
    looks = json.load(open(lp)) if os.path.exists(lp) else {}
    meshes, unknown = [], []
    for name in names:
        corner = re.search(r"_(F|R)(L|R)$", name)
        # (a kit cover's drawn inserts, `<cover>_grille`, ride their cover)
        part = host.get(name) or host.get(re.sub(r"_grille$", "", name))
        if re.match(r"(rim|tyre|brake_disc|hub_cap)_", name) and corner:
            part = "wheel_" + corner.group(1) + corner.group(2)
        elif re.match(r"(arm|strut|toe_link|halfshaft|hub)_", name) and corner:
            part = "hub_" + (corner.group(1) + corner.group(2)).lower()
        elif name == "body_shell" or name.startswith("structure_"):
            part = "body"
        elif name == "steering_wheel":
            part = "lump_dash" if "lump_dash" in groups else "body"
        if part not in groups and not str(part).startswith("wheel_"):
            if part is not None or name in host:
                part = "body"  # trim and light parts ride the body
            else:
                unknown.append(name)
                part = "body"
        # what is fastened to a door moves with the door: its glass, its trim card, its
        # handle, a front door's mirror
        door = None
        if corner and re.match(r"(glass_door|door_trim|handle)_", name):
            door = "door_" + corner.group(1) + corner.group(2)
        elif re.match(r"mirror_(L|R)$", name):
            door = "door_F" + name[-1]
        if door in groups:
            part = door
        glass = name.startswith("glass_")
        paint = any(name.startswith(p) for p in PAINT) and not name.startswith("door_trim") and part in groups
        # one frame for a small hard piece (a mirror, a handle, a wheel, a block);
        # anything that spans its group (a headliner, the body-in-white's solids, a trim
        # card, a wheel-arch liner, a subframe, a pipe) deforms with its group's nodes
        # a lamp and the grille are thin plastic in the crush zone: they crush with the metal
        # round them (bound rigid they ride out a wall crash whole, standing proud of the wreck)
        spans = re.match(r"(headliner|structure_|door_trim_|wheel_well_|subframe_|impact_beam_|exhaust|driveshaft|headlight_|taillight_|grille)", name) is not None or name.endswith("_grille")
        if name in looks:
            glass, paint = looks[name] == "glass", looks[name] == "paint" and part in groups
            # GEN_VISUAL_BIW=1 (off by default): a kit assembly's own steel (pillars, rails,
            # bows, the cross-car beam) bends with its nodes as the body-in-white does; bound
            # rigid, a roof rail 0.7 m from its nodes swings out of a crushed roof whole.
            # Its lumps (blocks) stay one frame.
            spans = spans or os.environ.get("GEN_VISUAL_BIW") == "1" and not name.startswith("lump_")
        meshes.append({"name": name, "part": part, "look": "glass" if glass else "paint" if paint else "trim", "material": "glass" if glass else "", "rigid": not (paint or glass or spans)})
    json.dump({"glb": glb, "meshes": meshes}, open(os.path.join(vis, "visual.json"), "w"), indent=1)
    print(f"{len(meshes)} meshes -> {os.path.join(vis, 'visual.json')}; with no part of their name (on the body): {unknown}")


if __name__ == "__main__":
    main()
