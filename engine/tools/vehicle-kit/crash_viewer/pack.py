#!/usr/bin/env python3
"""Pack two cars' `crash_outlines --positions` runs into OUT/data.js for the crash viewer.

    python3 -I tools/vehicle-kit/crash_viewer/pack.py OUT LEFT_LABEL=CAR_DIR RIGHT_LABEL=CAR_DIR CRASH:SPEED...

Positions go as base64 float32, one block a car and crash; beams are the reduced car's
normal beams (by node name, mapped through the run's `node_names`). A run with a film (the drawn
body, `fe_bind_check --film`) also gets OUT/vis/LABEL.mesh.bin (vertex count, triangle count,
colours as bytes, indices) and OUT/vis/LABEL-CRASH.bin (frame count, vertex count, the box's
lowest corner and size as float32, then every frame's positions as int16 over that box; a
torn vertex, written 0 by the film, is -32768). Standard library only.
"""
import array
import base64
import json
import os
import struct
import sys


def film(out, label, key, run):
    """The run's film as the page reads it: the mesh once a car, the frames per crash."""
    d = f"{run}/film"
    if not os.path.exists(f"{d}/mesh.bin"):
        return None
    os.makedirs(f"{out}/vis", exist_ok=True)
    raw = open(f"{d}/mesh.bin", "rb").read()
    nv, nt = struct.unpack_from("<II", raw)
    mesh = f"{out}/vis/{label}.mesh.bin"
    if not os.path.exists(mesh):
        col = array.array("f", raw[8:8 + nv * 12])
        with open(mesh, "wb") as f:
            f.write(struct.pack("<II", nv, nt))
            f.write(bytes(max(0, min(255, int(c * 255))) for c in col))
            f.write(b"\0" * ((-3 * nv) % 4))
            f.write(raw[8 + nv * 12:8 + nv * 12 + nt * 12])
    frames = sorted(x for x in os.listdir(d) if x.startswith("frame_"))
    P = [array.array("f", open(f"{d}/{x}", "rb").read()) for x in frames]
    ok = lambda p, i: p[i] != 0 or p[i + 1] != 0 or p[i + 2] != 0
    lo = [min(p[i + k] for p in P for i in range(0, len(p), 3) if ok(p, i)) for k in range(3)]
    hi = [max(p[i + k] for p in P for i in range(0, len(p), 3) if ok(p, i)) for k in range(3)]
    size = [max(h - l, 1e-6) for l, h in zip(lo, hi)]
    q = array.array("h")
    for p in P:
        for i in range(0, len(p), 3):
            q.extend([round((p[i + k] - lo[k]) / size[k] * 65534) - 32767 for k in range(3)] if ok(p, i) else [-32768] * 3)
    with open(f"{out}/vis/{label}-{key}.bin", "wb") as f:
        f.write(struct.pack("<II6f", len(P), nv, *lo, *size))
        f.write(q.tobytes())
    return {"frames": len(P), "t0": -20, "every": 6}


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
            e[n]["film"] = film(out, n, key, f"{out}/runs/{n}-{key}")
            e["title"], e["boxes"] = d["title"], d["boxes"]
        data["crashes"][key] = e
    open(f"{out}/data.js", "w").write("window.CRASH=" + json.dumps(data) + ";")


if __name__ == "__main__":
    main()
