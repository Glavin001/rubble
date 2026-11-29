#!/usr/bin/env python3
"""Self-test of the FE-import summary (fe_model.py) on our own synthetic deck.

    python3 -I engine/tools/fe-import/selftest.py [--update]

Generates the box car (make_box_car.py) into a temporary folder and checks it against the
committed copy (engine/crates/engine-softbody-authoring/tests/data/fe_import/), runs
fe_model.py on it twice, and asserts against box_car.expected.json (computed by the
generator, not the reader): total mass within 1e-6 relative, CG within 1 mm, inertia within
1 % (products of inertia: within 1 % of the largest moment), every part's mass and added
mass within 1e-6 relative and its thickness, the layers, axles within 1 mm, every expected
join with its kind (and a joint's type and axis, a weld's gap), node masses summing to the total and the
deck's total, triangles indexing their own part's nodes, the front rail's yield and flow
stress, and byte-identical output on the second run and against the committed
tests/data/fe_import/box_car/ (model.json, nodes.f32, tris.u32). --update rewrites the
committed files. Standard library only.
"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "crates", "engine-softbody-authoring", "tests", "data", "fe_import"))
GEN = ("box_car.key", "box_car_wall.key", "box_car.expected.json")
OUT = ("model.json", "nodes.f32", "tris.u32", "welds.f32", "welds.u32")
fails = []


def check(ok, what):
    if not ok:
        fails.append(what)
    return ok


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def same(p, q):
    return open(p, "rb").read() == open(q, "rb").read()


def run(cmd):
    r = subprocess.run([sys.executable, "-I"] + cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if r.returncode:
        sys.exit("FAILED: %s\n%s%s" % (" ".join(cmd), r.stdout, r.stderr))
    return r.stdout.strip()


def main():
    update = "--update" in sys.argv
    tmp = tempfile.mkdtemp(prefix="fe_selftest_")
    try:
        gen = os.path.join(tmp, "gen")
        print(run([os.path.join(HERE, "make_box_car.py"), gen]))
        for f in GEN:
            if update:
                os.makedirs(DATA, exist_ok=True); shutil.copyfile(os.path.join(gen, f), os.path.join(DATA, f))
            check(os.path.exists(os.path.join(DATA, f)) and same(os.path.join(gen, f), os.path.join(DATA, f)),
                  "committed %s differs from the generator's (run selftest.py --update)" % f)
        size = os.path.getsize(os.path.join(gen, "box_car.key")) + os.path.getsize(os.path.join(gen, "box_car_wall.key"))
        check(size < 1.5e6, "deck is %d bytes (over 1.5 MB)" % size)
        o1, o2 = os.path.join(tmp, "run1"), os.path.join(tmp, "run2")
        print(run([os.path.join(HERE, "fe_model.py"), os.path.join(gen, "box_car.key"), o1, "--name", "box_car"]))
        run([os.path.join(HERE, "fe_model.py"), os.path.join(gen, "box_car.key"), o2, "--name", "box_car"])
        committed = os.path.join(DATA, "box_car")
        for f in OUT:
            check(same(os.path.join(o1, f), os.path.join(o2, f)), "%s differs between two runs" % f)
            if update:
                os.makedirs(committed, exist_ok=True); shutil.copyfile(os.path.join(o1, f), os.path.join(committed, f))
            check(os.path.exists(os.path.join(committed, f)) and same(os.path.join(o1, f), os.path.join(committed, f)),
                  "committed box_car/%s differs from this run's (run selftest.py --update)" % f)
        verify(json.load(open(os.path.join(gen, "box_car.expected.json"))), o1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if fails:
        print("FAIL (%d):" % len(fails))
        for f in fails:
            print("  " + f)
        sys.exit(1)
    print("PASS")


def verify(E, out):
    m = json.load(open(os.path.join(out, "model.json")))
    raw = open(os.path.join(out, "nodes.f32"), "rb").read()
    nodes = struct.unpack("<%df" % (len(raw) // 4), raw)
    raw = open(os.path.join(out, "tris.u32"), "rb").read()
    tris = struct.unpack("<%dI" % (len(raw) // 4), raw)
    check(m["format"] == E["format"], "format is %s" % m["format"])
    check(m["source"]["units"] == E["units"], "units %s" % m["source"]["units"])
    check(m["source"]["axes"].startswith(E["axes"]), "axes: %s" % m["source"]["axes"][:60])
    M, EM = m["mass"], E["mass"]
    check(rel(M["total_kg"], EM["total_kg"]) < 1e-6, "total mass %.6f kg, expected %.6f" % (M["total_kg"], EM["total_kg"]))
    for k in range(3):
        check(abs(M["cg_m"][k] - EM["cg_m"][k]) < 1e-3, "CG[%d] %.5f m, expected %.5f" % (k, M["cg_m"][k], EM["cg_m"][k]))
    big = max(EM["inertia_kgm2"][k] for k in ("xx", "yy", "zz"))
    for k, v in EM["inertia_kgm2"].items():
        got = M["inertia_kgm2"][k]
        ok = rel(got, v) < 0.01 if k in ("xx", "yy", "zz") else abs(got - v) < 0.01 * big
        check(ok, "inertia %s %.3f kg m2, expected %.3f" % (k, got, v))
    for k, v in EM["layers_kg"].items():
        check(rel(M["layers_kg"][k], v) < 1e-6, "layer %s %.6f kg, expected %.6f" % (k, M["layers_kg"][k], v))
    parts = {str(p["id"]): p for p in m["parts"]}
    for pid, ep in E["parts"].items():
        p = parts.get(pid)
        if not check(p is not None, "part %s missing" % pid):
            continue
        check(rel(p["mass_kg"], ep["mass_kg"]) < 1e-6, "part %s mass %.6f kg, expected %.6f" % (pid, p["mass_kg"], ep["mass_kg"]))
        check(abs(p["added_mass_kg"] - ep["added_mass_kg"]) < 1e-6 * max(1.0, ep["added_mass_kg"]),
              "part %s added mass %.6f kg, expected %.6f" % (pid, p["added_mass_kg"], ep["added_mass_kg"]))
        if ep["thickness_m"] is not None:
            check(p["thickness_m"] is not None and abs(p["thickness_m"] - ep["thickness_m"]) < 1e-9,
                  "part %s thickness %s, expected %s" % (pid, p["thickness_m"], ep["thickness_m"]))
    rs = E["front_rail_section"]
    for pid in rs["part_ids"]:
        mat = parts[str(pid)]["material"]
        check(rel(mat["yield_pa"], rs["yield_pa"]) < 1e-6, "rail %d yield %s" % (pid, mat["yield_pa"]))
        check(rel(mat["flow_pa"], rs["flow_pa_mean_0_0p2"]) < 0.02,
              "rail %d flow %s Pa, expected %.4g (integral mean; the reader samples 41 points)" % (pid, mat["flow_pa"], rs["flow_pa_mean_0_0p2"]))
    check(len(m["axles"]) == len(E["axles"]), "%d axles" % len(m["axles"]))
    for ga, ea in zip(m["axles"], E["axles"]):
        for k in ("z_m", "track_m", "tyre_radius_m"):
            check(abs(ga[k] - ea[k]) < 1e-3, "axle %s %.5f, expected %.5f" % (k, ga[k], ea[k]))
        for gw, ew in zip(sorted(ga["wheel_centres_m"]), sorted(ea["wheel_centres_m"])):
            check(all(abs(a - b) < 1e-3 for a, b in zip(gw, ew)), "wheel centre %s, expected %s" % (gw, ew))
    check(abs(m["wheelbase_m"] - E["wheelbase_m"]) < 1e-3, "wheelbase %.5f" % m["wheelbase_m"])
    got = {(j["a"], j["b"], j["kind"]): j for j in m["joins"]}
    for ej in E["joins"]:
        g = got.get((ej["a"], ej["b"], ej["kind"]))
        if check(g is not None, "join %d-%d %s not found" % (ej["a"], ej["b"], ej["kind"])) and ej["kind"] == "joint":
            check(g["joint"]["type"] == ej["joint"], "joint %d-%d type %s" % (ej["a"], ej["b"], g["joint"]["type"]))
            check(all(abs(a - b) < 1e-6 for a, b in zip(g["joint"]["axis"], ej["axis"])),
                  "joint %d-%d axis %s" % (ej["a"], ej["b"], g["joint"]["axis"]))
        if g is not None and "gap_m" in ej:
            # the deck's own welds: every weld of the pair spans the gap the deck builds it with
            gm = g.get("gap_m") or {}
            check(all(abs(gm.get(k, -1.0) - ej["gap_m"]) < 1e-6 for k in ("p10", "p50", "max")),
                  "join %d-%d %s gap %s, expected %.4f m" % (ej["a"], ej["b"], ej["kind"], gm, ej["gap_m"]))
    # welds.f32 / welds.u32: one (x, y, z, gap) and one (a, b, kind) per weld, as many as the weld
    # kinds' joins count, each pair's part indices those of the join's parts
    wf = open(os.path.join(out, "welds.f32"), "rb").read()
    wu = open(os.path.join(out, "welds.u32"), "rb").read()
    wf = struct.unpack("<%df" % (len(wf) // 4), wf)
    wu = struct.unpack("<%dI" % (len(wu) // 4), wu)
    nw = sum(j["count"] for j in m["joins"] if "gap_m" in j)
    check(len(wf) == 4 * nw and len(wu) == 3 * nw, "welds: %d and %d words for %d welds" % (len(wf), len(wu), nw))
    ids = [p["id"] for p in m["parts"]]
    pairs = {(min(j["a"], j["b"]), max(j["a"], j["b"])) for j in m["joins"] if "gap_m" in j}
    check(all((min(ids[wu[3 * i]], ids[wu[3 * i + 1]]), max(ids[wu[3 * i]], ids[wu[3 * i + 1]])) in pairs and wu[3 * i + 2] <= 3
              for i in range(len(wu) // 3)), "welds.u32: a pair or kind no join names")
    n = len(nodes) // 4
    total = sum(nodes[4 * i + 3] for i in range(n))
    check(rel(total, M["total_kg"]) < 1e-6, "node masses sum to %.6f kg, total %.6f" % (total, M["total_kg"]))
    check(rel(total + M["layers_kg"]["excluded"], M["deck_total_kg"]) < 1e-6, "node masses + excluded != deck total")
    check(n == sum(p["node_count"] for p in m["parts"]), "node count %d" % n)
    check(len(tris) // 3 == sum(p["tri_count"] for p in m["parts"]), "triangle count")
    for p in m["parts"]:
        lo, hi = p["node_start"], p["node_start"] + p["node_count"]
        t = tris[3 * p["tri_start"]:3 * (p["tri_start"] + p["tri_count"])]
        check(all(lo <= i < hi for i in t), "part %d triangles index other parts' nodes" % p["id"])
        if p["excluded"]:
            check(p["node_count"] == 0 and p["tri_count"] == 0, "excluded part %d has nodes" % p["id"])
    for p in m["parts"]:
        if p["node_count"]:
            s = sum(nodes[4 * i + 3] for i in range(p["node_start"], p["node_start"] + p["node_count"]))
            check(rel(s, p["mass_kg"] + p["added_mass_kg"]) < 1e-5, "part %d node masses %.6f" % (p["id"], s))


if __name__ == "__main__":
    main()
