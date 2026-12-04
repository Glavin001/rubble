#!/usr/bin/env python3
"""Pack two cars' `crash_outlines --positions` runs into OUT/data.js for the crash viewer.

    python3 -I tools/vehicle-kit/crash_viewer/pack.py OUT LEFT_LABEL=CAR_DIR RIGHT_LABEL=CAR_DIR CRASH:SPEED...

Positions go as base64 float32, one block a car and crash; beams are the reduced car's
normal beams (by node name, mapped through the run's `node_names`). Standard library only.
"""
import base64
import json
import struct
import sys


def main():
    out, left, right, crashes = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    cars = [s.split("=", 1) for s in (left, right)]
    data = {"labels": [n for n, _ in cars], "crashes": {}}
    for c in crashes:
        key = c.replace(":", "-")
        e = {}
        for n, x in cars:
            d = json.load(open(f"{out}/runs/{n}-{key}/outlines.json"))
            co = json.load(open(f"{x}/car/coarse.json"))
            idx = {k: i for i, k in enumerate(d["node_names"][0])}
            beams = [i for b in co["beams"] if b["kind"] == "normal" and b["a"] in idx and b["b"] in idx for i in (idx[b["a"]], idx[b["b"]])]
            flat = [v for m in d["moments"] for p in m["positions"][0] for v in p]
            e[n] = {"n": len(idx), "t": [m["after_impact_ms"] for m in d["moments"]],
                    "tri": [t[:3] for t in d["triangles"][0]], "grp": [t[3] for t in d["triangles"][0]], "beam": beams,
                    "pos": base64.b64encode(struct.pack(f"<{len(flat)}f", *flat)).decode()}
            e["title"], e["boxes"] = d["title"], d["boxes"]
        data["crashes"][key] = e
    open(f"{out}/data.js", "w").write("window.CRASH=" + json.dumps(data) + ";")


if __name__ == "__main__":
    main()
