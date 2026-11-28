#!/usr/bin/env python3
"""Self-test of the visual mesh on the committed synthetic box car (standard library).

    python3 -I engine/tools/fe-import/selftest_visual.py [--out DIR]

Runs fe_visual.py twice on tests/data/fe_import/box_car at a 6,000-triangle budget (so it
decimates) and checks: the default grouping finds the reduction's groups (body, two doors,
hood, engine, four wheels) and the reduction's report, when given, gives the same; the
budget is met; the bounding box is the summary's; closed exterior parts face out; the
surface stays within 1 mm of the FE surface; the two runs' geometry is identical.
"""

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fe_visual  # noqa: E402

ENGINE = os.environ.get("RUBBLE_ENGINE", os.path.dirname(os.path.dirname(HERE)))
BOX = os.path.join(ENGINE, "crates/engine-softbody-authoring/tests/data/fe_import/box_car")
WANT_GROUPS = {"body", "door_FL", "door_FR", "hood", "engine", "wheel_FL", "wheel_FR", "wheel_RL", "wheel_RR"}


def glb_geometry_digest(path):
    """Digest of the GLB's binary chunk (vertex and index data) and its mesh names."""
    data = open(path, "rb").read()
    jl = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + jl])
    binc = data[20 + jl + 8:]
    names = sorted(m["name"] for m in js["meshes"])
    return hashlib.sha256(binc + "\n".join(names).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ENGINE, "out/fe-import/box/selftest_visual"))
    a = ap.parse_args()
    fails = []

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what)
        if not ok:
            fails.append(what)

    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    runs = []
    for k in range(2):
        out = os.path.join(a.out, "run%d" % k)
        rep = fe_visual.main([BOX, out, "--tris", "6000"])
        runs.append((out, rep))
    out, rep = runs[0]
    groups = set(rep["groups"])
    check(groups == WANT_GROUPS, "default groups %s" % sorted(groups))
    meshes = {m["name"]: m for m in rep["meshes"]}
    for need in ("body", "door_FL", "door_FR", "hood", "tyre_FL", "tyre_RR"):
        check(need in meshes, "mesh %s present" % need)
    for m in rep["meshes"]:
        shared = [x for x in rep["meshes"] if x["part"] != m["part"] and set(x["fe_parts"]) & set(m["fe_parts"])]
        if shared:
            check(False, "FE parts of %s also in another physics part" % m["name"])
    tr = rep["triangles"]
    check(tr["final"] <= tr["budget"], "budget met: %d <= %d" % (tr["final"], tr["budget"]))
    check(tr["final"] < tr["kept_fe"], "decimated: %d of %d FE triangles" % (tr["final"], tr["kept_fe"]))
    bb = rep["bbox"]
    dev = max(abs(bb["visual_lo"][i] - bb["fe_lo"][i]) for i in range(3))
    dev = max(dev, max(abs(bb["visual_hi"][i] - bb["fe_hi"][i]) for i in range(3)))
    check(dev < 0.006, "bounding box within 6 mm of the summary's drawn nodes (%.1f mm)" % (dev * 1e3))
    lwh = bb["summary_lwh"]
    size = [bb["visual_hi"][i] - bb["visual_lo"][i] for i in range(3)]
    check(abs(size[2] - lwh[0]) < 0.01 and abs(size[0] - lwh[1]) < 0.01 and abs(size[1] - lwh[2]) < 0.01,
          "length, width, height %.3f %.3f %.3f against the summary's %.3f %.3f %.3f" % (size[2], size[0], size[1], *lwh))
    for name in ("door_FL", "door_FR", "hood", "tyre_FL", "tyre_FR", "tyre_RL", "tyre_RR"):
        s = meshes[name]["outward_share"]
        check(s >= 0.98, "%s faces out (%.4f of its seen area)" % (name, s))
        d = meshes[name]["surface"]["outward_share"]
        check(d >= 0.98, "%s: decimation flips nothing (%.4f)" % (name, d))
    worst = max(m["surface"]["reduced_to_fe"]["max_mm"] for m in rep["meshes"] if m["look"] == "paint")
    check(worst <= 1.0, "paint within 1 mm of the FE surface (max %.3f mm)" % worst)
    worst = max(m["surface"]["fe_to_reduced"]["max_mm"] for m in rep["meshes"] if m["look"] == "paint")
    check(worst <= 1.0, "the FE paint surface within 1 mm of the mesh: no holes (max %.3f mm)" % worst)
    left = sum(rep["coincident_remaining"].values())
    check(left <= 0.001 * tr["final"], "coincident face pairs left: %d (at most 0.1 %% of the triangles)" % left)
    d0 = glb_geometry_digest(os.path.join(runs[0][0], rep["glb"]))
    d1 = glb_geometry_digest(os.path.join(runs[1][0], runs[1][1]["glb"]))
    check(d0 == d1, "deterministic geometry (%s)" % d0[:12])
    report = os.path.join(ENGINE, "out/fe-import/box/conv/reduce_report.json")
    if os.path.exists(report):
        r2 = fe_visual.main([BOX, os.path.join(a.out, "groups"), "--tris", "6000", "--groups", report])
        check(set(r2["groups"]) == WANT_GROUPS, "the reduction's groups %s" % sorted(r2["groups"]))
    else:
        print("skip: no %s (fe_convert the box car to compare groups)" % report)
    print("selftest_visual: %s" % ("PASS" if not fails else "FAIL (%d)" % len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
