#!/usr/bin/env python3
"""The reduction's class hints for a kit summary, from its parts' catalog names.

    python3 -I tools/vehicle-kit/kit_hints.py SUMMARY_DIR > hints.json

The reduction classes a part it is not told about by its place (`fe_import::classify`: a
component on the side between the axles is a door). A kit part says what it is: a fender is a
panel bolted to the body. On a short-nosed car the fender
reaches back past the front axle and was read as a door, and the cover bolted to it with it (a
cover hinted "bumper" is left without a group and its mass is lost: the classifier places it); a
coupe's door (31 kg with its trim, glass and mirror) outweighed the classifier's 0.12 of the
twin's 215 kg of welded steel and was read as a lump, so the hints raise that share
(`closure_share`) and the doors, hood and trunk take their slots by place as before.
Standard library only.
"""
import json
import os
import sys

RULES = (("fender", "body"),)
# a kit car's riding mass is its own pieces, not part of its welded body: a closure (with its
# trim, glass and mirror) may weigh up to this share of the body's welded steel
CLOSURE_SHARE = 0.2
# the parts hinted body join the body group (the hints' `body_host`). Without it a hinted
# fender is classed body and hosted by no group: its steel, mass (6.5 kg the pair), outer
# surface and declared nodes are in no group, so the fender took no skin node (paint to skin
# over the front fender 103 mm median, p95 254; hosted 28, p95 58; the reference 62, p95 130)
# and the struck corner of the 80 offset had a hole where the reference's fender crumples
BODY_HOST = os.environ.get("KIT_BODY_HOST", "1") == "1"


def main():
    m = json.load(open(os.path.join(sys.argv[1], "model.json")))
    cls = {str(p["id"]): c for p in m["parts"] for pre, c in RULES if p["name"].startswith(pre)}
    # the drawing of a far body piece (the radiator support) on the bumper group's nearer nodes
    # (`Hints::bind_nearest`), the windscreen drawn held in its frame (`Hints::screen_sheet`), and
    # a panel corner far from its part's skin drawn on its part's nodes (`Hints::reach_surface`):
    # drawing only
    out = {"class": cls, "closure_share": CLOSURE_SHARE, "bind_nearest": 0.9, "screen_sheet": True, "reach_surface": True, "local_bumper_groups": True}
    stock = "1" if BODY_HOST and m.get("name") == "kit_midsize" else "0"
    if m.get("name") == "kit_midsize":
        out["sheet_shear"] = True
    fenders = os.environ.get("KIT_FENDERS", stock) == "1"
    lamps = os.environ.get("KIT_HEADLAMPS", stock) == "1"
    panels = [p["name"] for p in m["parts"]
              if (fenders and p["name"] in ("fender_l", "fender_r"))
              or (lamps and p["name"] in ("headlamp_l", "headlamp_r"))]
    if panels:
        if not BODY_HOST:
            sys.exit("KIT_BODY_HOST=1 is required to fit the frame before separating front panels")
        out.update(front_panels=panels, tyre_stops=True)
    if BODY_HOST:
        out["body_host"] = True
        # KIT_BODY_JOINED=1 (off): the hosted parts bolted on, as the reference's fender
        # (`Hints::body_joined`): their steel out of the body's strength
        if os.environ.get("KIT_BODY_JOINED") == "1" or any(p.startswith("fender") for p in panels):
            out["body_joined"] = True
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
