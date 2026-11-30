#!/usr/bin/env python3
"""The box car's panes for the binding's tests (standard library; the geometry in Blender).

    python3 -I engine/tools/fe-import/fe_visual_boxglass.py REDUCE_REPORT.json OUT_DIR [--tris N]

The box car with a cabin (fe_visual_boxtrim.py: a laminated, bowed windscreen of two layers
and an interlayer, a bowed rear window, side glass in both doors and both rear quarters, a
glass roof) made into its visual mesh with the reduction's groups (REDUCE_REPORT.json:
`fe_convert BOX_CAR --coarse-only`'s; the cabin's parts take their host's group), and only
its panes kept: OUT_DIR/box_car_trim.glb and a visual.json of the fields the binding reads
(`tests/data/fe_import/box_glass/`, `tests/fe_import_bind.rs`).
"""

import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fe_visual  # noqa: E402
import fe_visual_boxtrim  # noqa: E402

ENGINE = os.path.dirname(os.path.dirname(HERE))
BOX = os.path.join(ENGINE, "crates/engine-softbody-authoring/tests/data/fe_import/box_car")
# the cabin's parts' hosts (fe_visual_boxtrim.py) as the reduction names its groups
HOSTS = {160: "body", 921: "door_FL", 922: "door_FR", 923: "body", 924: "body", 925: "body", 926: "body",
         927: "body", 928: "body", 901: "door_FL", 911: "door_FL", 912: "door_FL", 913: "door_FL",
         914: "door_FL", 915: "door_FL"}
FIELDS = ("name", "part", "look", "material", "rigid", "glass", "fe_parts", "pane")


def only_meshes(src, dst, keep):
    """A copy of the GLB with only the meshes (and their nodes, accessors, buffer views and
    materials) whose names `keep` accepts; the binary chunk rebuilt from what they use."""
    data = open(src, "rb").read()
    jl = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + jl])
    binc = data[20 + jl + 8:]
    meshes = [k for k, m in enumerate(js["meshes"]) if keep(m["name"])]
    mesh_map = {k: i for i, k in enumerate(meshes)}
    nodes = [n for n in js["nodes"] if n.get("mesh") in mesh_map]
    acc_map, view_map, out_views, out_acc, blob = {}, {}, [], [], bytearray()
    mat_map, out_mats = {}, []

    def view(v):
        if v not in view_map:
            bv = dict(js["bufferViews"][v])
            chunk = binc[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]]
            while len(blob) % 4:
                blob.append(0)
            bv["byteOffset"] = len(blob)
            blob.extend(chunk)
            view_map[v] = len(out_views)
            out_views.append(bv)
        return view_map[v]

    def acc(a):
        if a not in acc_map:
            x = dict(js["accessors"][a])
            x["bufferView"] = view(x["bufferView"])
            acc_map[a] = len(out_acc)
            out_acc.append(x)
        return acc_map[a]
    out_meshes = []
    for k in meshes:
        m = json.loads(json.dumps(js["meshes"][k]))
        for p in m["primitives"]:
            p["attributes"] = {a: acc(v) for a, v in p["attributes"].items()}
            if "indices" in p:
                p["indices"] = acc(p["indices"])
            if "material" in p:
                if p["material"] not in mat_map:
                    mat_map[p["material"]] = len(out_mats)
                    out_mats.append(js["materials"][p["material"]])
                p["material"] = mat_map[p["material"]]
        out_meshes.append(m)
    for n in nodes:
        n["mesh"] = mesh_map[n["mesh"]]
    js.update({"meshes": out_meshes, "nodes": nodes, "accessors": out_acc, "bufferViews": out_views,
               "materials": out_mats, "buffers": [{"byteLength": len(blob)}]})
    js["scenes"] = [{"nodes": list(range(len(nodes)))}]
    js["scene"] = 0
    j = json.dumps(js, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    blob += b"\0" * (-len(blob) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(blob))
    out += struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    open(dst, "wb").write(out)


def make(report_path, out, tris=24000):
    work = os.path.join(ENGINE, "out/fe-import/box/boxglass")
    s = fe_visual_boxtrim.make(BOX, os.path.join(work, "summary"))
    rep = json.load(open(report_path))
    rep["decisions"] = [d for d in rep["decisions"] if d["id"] not in HOSTS] + \
        [{"id": k, "host": v} for k, v in sorted(HOSTS.items())]
    groups = os.path.join(work, "groups_report.json")
    os.makedirs(work, exist_ok=True)
    json.dump(rep, open(groups, "w"))
    vis = fe_visual.main([s, os.path.join(work, "visual"), "--tris", str(tris), "--groups", groups])
    os.makedirs(out, exist_ok=True)
    glb = os.path.join(out, vis["glb"])
    only_meshes(os.path.join(work, "visual", vis["glb"]), glb, lambda n: n.startswith("glass_"))
    meshes = [{k: m.get(k) for k in FIELDS} for m in vis["meshes"] if m["name"].startswith("glass_")]
    json.dump({"format": 1, "name": vis["name"], "glb": vis["glb"],
               "note": "fe_visual_boxglass.py: the box car with a cabin, its panes only, the binding's fields",
               "meshes": meshes}, open(os.path.join(out, "visual.json"), "w"), indent=1)
    return meshes


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a[a.index("--tris") + 1]) if "--tris" in a else 24000
    for m in make(a[0], a[1], n):
        p = m["pane"]
        print(m["name"], m["part"], m["fe_parts"], p["triangles"], "grid", p["grid_mm"], "mm")
