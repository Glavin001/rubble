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


def main():
    m = json.load(open(os.path.join(sys.argv[1], "model.json")))
    cls = {str(p["id"]): c for p in m["parts"] for pre, c in RULES if p["name"].startswith(pre)}
    json.dump({"class": cls, "closure_share": CLOSURE_SHARE}, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
