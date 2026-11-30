#!/usr/bin/env python3
"""Self-test of the visual mesh on the committed synthetic box car (standard library).

    python3 -I engine/tools/fe-import/selftest_visual.py [--out DIR]

Runs fe_visual.py twice on tests/data/fe_import/box_car at a 6,000-triangle budget (so it
decimates) and checks: the default grouping finds the reduction's groups (body, two doors,
hood, engine, four wheels) and the reduction's report, when given, gives the same; the
budget is met; the bounding box is the summary's; closed exterior parts face out; the
surface stays within 1 mm of the FE surface; every mesh is a closed solid (every edge in two
triangles wound against each other, positive signed volume, no inner face in front of its
own outer face, paint at least 2 mm, volume over area within the drawn thickness, door and
hood inner faces coarser than their outer); the two runs' geometry is identical. Then the
box car with a cabin (fe_visual_boxtrim.py, 12,000 triangles): the door card is a mesh of its
own at the cabin's triangle density and within 2 mm of its FE surface.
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
import fe_visual_boxtrim  # noqa: E402
import fe_visual_classify as fc  # noqa: E402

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


def trim_checks(out, check):
    """The box car with a cabin (fe_visual_boxtrim.py): a moulded door card with the window
    regulator's steel behind it reads as a panel: a mesh of its own (no steel in it), at
    least the cabin's triangle density over its seen area, within 2 mm of its FE surface."""
    s = fe_visual_boxtrim.make(BOX, os.path.join(out, "trim_summary"))
    rep = fe_visual.main([s, os.path.join(out, "trim"), "--tris", "12000"])
    meshes = {m["name"]: m for m in rep["meshes"]}
    card = meshes.get("door_card_FL")
    check(card is not None and card["look"] == "interior", "box car with a cabin: the door card is an interior mesh")
    if card is None:
        return
    check(card["fe_parts"] == [fe_visual_boxtrim.CARD_ID],
          "door card mesh is the card alone (FE parts %s; the regulator's steel elsewhere)" % card["fe_parts"])
    floor = fc.LOOK_MIN_DENSITY["interior"]
    check(card["outer_per_m2_seen"] >= 0.95 * floor,
          "door card at the cabin's density: %d outer triangles a m2 seen (floor %d)" % (card["outer_per_m2_seen"], floor))
    p99 = card["surface"]["reduced_to_fe"]["p99_mm"]
    check(p99 <= 2.0, "door card within 2 mm of its FE surface (p99 %.2f mm): a panel, not shards" % p99)
    # glass: one smooth closed pane per opening, every laminate layer in it, on its outer glass
    panes = [m for m in rep["meshes"] if m["look"] == "glass"]
    ws = [m for m in panes if "windshield" in m["name"]]
    check(len(ws) == 1 and sorted(ws[0]["fe_parts"]) == list(fe_visual_boxtrim.WINDSCREEN_IDS[:2]),
          "the laminated windscreen is one pane of both its glass layers (%s)" % [m["fe_parts"] for m in ws])
    for m in panes:
        p = m.get("pane") or {}
        s = m["surface"]["reduced_to_fe"]
        check(m.get("glass") is True and p.get("max_neighbour_angle_deg", 99) <= 3.0 and s["max_mm"] <= 1.2
              and p.get("vertices_on_fe", 0) >= 0.99,
              "%s: one pane, glass, neighbouring faces within %.2f degrees (3), every vertex on its outer FE "
              "layer (%.3f), faces within %.2f mm of it (1.2 at a %.0f mm grid), %d triangles" % (
                  m["name"], p.get("max_neighbour_angle_deg", 99), p.get("vertices_on_fe", 0), s["max_mm"],
                  p.get("grid_mm", 0), m["triangles"]))
    bad = [m["name"] for m in rep["meshes"] if m["solid"]["open_edges"] or m["solid"]["nonmanifold_edges"]
           or m["solid"]["misoriented_edges"] or m["solid"]["negative_volume_islands"]]
    check(not bad and rep["triangles"]["final"] <= 12000,
          "box car with a cabin: every mesh closed and out, %d of 12000 triangles (%s)" % (rep["triangles"]["final"], bad))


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
    # closed solids (rules section 8 V6)
    for m in rep["meshes"]:
        s = m["solid"]
        check(s["open_edges"] == 0 and s["nonmanifold_edges"] == 0 and s["misoriented_edges"] == 0,
              "%s closed: every edge in exactly two triangles, wound against each other "
              "(open %d, non-manifold %d, misoriented %d)" % (
                  m["name"], s["open_edges"], s["nonmanifold_edges"], s["misoriented_edges"]))
        check(s["closed_islands"] == s["islands"] and s["negative_volume_islands"] == 0 and s["volume_cm3"] > 0,
              "%s faces out by signed volume (%d of %d solids closed, %d negative, %.1f cm3)" % (
                  m["name"], s["closed_islands"], s["islands"], s["negative_volume_islands"], s["volume_cm3"]))
        if "inner_poking" in s:
            p = s["inner_poking"]
            check(p["in_front"] == 0 and p["max_mm"] <= 2.0,
                  "%s: no inner face in front of its own outer face (%d of %d samples, max %.2f mm)" % (
                      m["name"], p["in_front"], p["samples"], p["max_mm"]))
        if m["look"] == "paint" and s["inner_triangles"]:
            check(s["thickness_mm"]["min"] >= 2.0, "%s drawn at least 2 mm thick (%.2f-%.2f mm)" % (
                m["name"], s["thickness_mm"]["min"], s["thickness_mm"]["max"]))
    for m in rep["meshes"]:
        check(m.get("clustered_mm") is None,
              "%s decimated by collapse, not clustered into shards" % m["name"])
    # closing spent by what is seen: the body's buried and hidden borders pinched (no rim
    # there), its inner faces and rims together under 0.6 of its outer face
    s = meshes["body"]["solid"]
    check(s["pinched_vertices"] > 0 and s["inner_triangles"] + s["wall_triangles"] <= 0.6 * s["outer_triangles"],
          "body: %d of %d border vertices pinched, closing %d + %d against %d outer" % (
              s["pinched_vertices"], s["border_vertices"], s["inner_triangles"], s["wall_triangles"],
              s["outer_triangles"]))
    for name in ("door_FL", "hood"):
        s = meshes[name]["solid"]
        check(s["inner_triangles"] < 0.5 * s["outer_triangles"] and s["wall_triangles"] > 0,
              "%s: an inner face coarser than the outer (%d against %d) and a rim (%d)" % (
                  name, s["inner_triangles"], s["outer_triangles"], s["wall_triangles"]))
        # its volume is its area times its drawn thickness: the inner face lies one gauge back
        th = s["thickness_mm"]
        mean_mm = s["volume_cm3"] * 1e-6 / s["sheet_area_m2"] * 1e3
        check(0.9 * th["min"] <= mean_mm <= 1.1 * th["max"],
              "%s: volume / area %.2f mm, within its thickness %.2f-%.2f mm" % (name, mean_mm, th["min"], th["max"]))
    left = sum(rep["coincident_remaining"].values())
    check(left <= 0.001 * tr["final"], "coincident face pairs left: %d (at most 0.1 %% of the triangles)" % left)
    d0 = glb_geometry_digest(os.path.join(runs[0][0], rep["glb"]))
    d1 = glb_geometry_digest(os.path.join(runs[1][0], runs[1][1]["glb"]))
    check(d0 == d1, "deterministic geometry (%s)" % d0[:12])
    trim_checks(a.out, check)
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
