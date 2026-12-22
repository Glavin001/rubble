"""Cracks in a car's drawn body at rest, seen from outside, measured the same way for any car.

    blender -b --factory-startup --python tools/vehicle-kit/seam_gaps.py -- GLB [--out JSON] [--png DIR] [--px MM]

GLB is a drawn body (a kit summary's `visual/<name>.glb`, or a converted car's visual glb;
Rubble's axes, +X left, +Y up, +Z forward). From six views (left, right, top, front, rear,
under) an orthographic depth image of every drawn mesh is made, a ray every `--px` mm (5).
A crack is a pixel that lies deeper than the pixels on both sides of it, along a row, a
column or a diagonal, at one to four pixels away, by more than 15 mm: a groove through the
skin (an open seam, a panel that stops short of the next) and not a step (a wheel arch, a
window's edge), where one side is deep. A shut line is a groove too, so a car is judged
against its reference, not against zero. No mesh names are read: a kit car's open sheets and
a converted car's closed panels are measured alike. Printed: crack area per view (cm²) and
in all; `--png` writes each view's crack pixels over its depth image.
Runs in Blender's Python (numpy, mathutils).
"""
import json
import os
import struct
import sys

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

DEEP = 0.015  # a groove is this much deeper than both its sides, m
REACH = 4  # its sides are up to this many pixels away

# view: (ray direction, the image's right axis, the image's up axis)
VIEWS = {
    "left": ((-1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "top": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
    "front": ((0, 0, -1), (1, 0, 0), (0, 1, 0)),
    "rear": ((0, 0, 1), (-1, 0, 0), (0, 1, 0)),
    "under": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
}


def read_glb(path):
    """The glb's meshes: (name, world positions, triangles)."""
    b = open(path, "rb").read()
    n = struct.unpack("<I", b[12:16])[0]
    j, blob = json.loads(b[20:20 + n]), b[20 + n + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        dt = np.dtype({5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1"}[a["componentType"]])
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        off, step = bv.get("byteOffset", 0) + a.get("byteOffset", 0), bv.get("byteStride") or dt.itemsize * k
        return np.ndarray((a["count"], k), dt, blob, off, (step, dt.itemsize)).astype(np.float64 if dt.kind == "f" else np.int64)

    def local(nd):
        if "matrix" in nd:
            return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T
        m = np.eye(4)
        x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
        m[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(nd.get("scale", [1, 1, 1]))
        m[:3, 3] = nd.get("translation", [0, 0, 0])
        return m

    at = {}

    def walk(i, m):
        m = m @ local(j["nodes"][i])
        if "mesh" in j["nodes"][i]:
            at[j["nodes"][i]["mesh"]] = m
        for c in j["nodes"][i].get("children", []):
            walk(c, m)

    for r in j["scenes"][j.get("scene", 0)]["nodes"]:
        walk(r, np.eye(4))
    out = []
    for mi, me in enumerate(j["meshes"]):
        vs, fs, base = [], [], 0
        for p in me["primitives"]:
            v = acc(p["attributes"]["POSITION"])
            f = acc(p["indices"]).reshape(-1, 3) if "indices" in p else np.arange(len(v)).reshape(-1, 3)
            vs.append(v)
            fs.append(f + base)
            base += len(v)
        m = at.get(mi, np.eye(4))
        v = np.concatenate(vs) @ m[:3, :3].T + m[:3, 3]
        out.append((me.get("name", f"mesh{mi}"), v, np.concatenate(fs)))
    return out


def depth(tree, lo, hi, d, r, u, px):
    """Depth image along d (nan where the ray misses), rows from the top."""
    d, r, u = (np.array(x, float) for x in (d, r, u))
    c = 0.5 * (lo + hi)
    span = hi - lo
    w, h = abs(r) @ span, abs(u) @ span
    start = c - d * (abs(d) @ span) * 0.5 - d * 0.1
    nx, ny = int(w / px) + 1, int(h / px) + 1
    img = np.full((ny, nx), np.nan)
    dv = Vector(d)
    for iy in range(ny):
        for ix in range(nx):
            o = start + r * ((ix + 0.5) * px - 0.5 * w) + u * (0.5 * h - (iy + 0.5) * px)
            hit = tree.ray_cast(Vector(o), dv, 20.0)
            if hit[0] is not None:
                img[iy, ix] = hit[3]
    return img


def grooves(img):
    """Pixels deeper than both sides (row, column or diagonal, 1..REACH px away) by DEEP."""
    z = np.where(np.isnan(img), np.inf, img)
    R, (ny, nx) = REACH, img.shape
    zp = np.pad(z, R, constant_values=np.inf)  # off the image: no side there
    out = np.zeros(img.shape, bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for k in range(1, R + 1):
            a = zp[R - k * dy:R - k * dy + ny, R - k * dx:R - k * dx + nx]
            b = zp[R + k * dy:R + k * dy + ny, R + k * dx:R + k * dx + nx]
            out |= np.isfinite(a) & np.isfinite(b) & (z - np.maximum(a, b) > DEEP)
    return out


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    glb = argv[0]
    out = argv[argv.index("--out") + 1] if "--out" in argv else None
    png = argv[argv.index("--png") + 1] if "--png" in argv else None
    px = float(argv[argv.index("--px") + 1]) * 1e-3 if "--px" in argv else 0.005
    vs, ts, base = [], [], 0
    for _, v, f in read_glb(glb):
        vs.append(v)
        ts.append(f + base)
        base += len(v)
    V, T = np.concatenate(vs), np.concatenate(ts)
    tree = BVHTree.FromPolygons([Vector(p) for p in V], [tuple(int(i) for i in t) for t in T], all_triangles=True)
    lo, hi = V.min(0), V.max(0)
    res = {"px_mm": px * 1e3, "views": {}}
    for name, (d, r, u) in VIEWS.items():
        img = depth(tree, lo, hi, d, r, u, px)
        g = grooves(img)
        res["views"][name] = {"crack_cm2": round(float(g.sum()) * (px * 1e2) ** 2, 1), "drawn_cm2": round(float(np.isfinite(img).sum()) * (px * 1e2) ** 2, 1)}
        if png:
            os.makedirs(png, exist_ok=True)
            f = np.isfinite(img)
            zz = np.where(f, img, 0)
            lo_z, hi_z = (zz[f].min(), zz[f].max()) if f.any() else (0, 1)
            grey = np.where(f, 230 - 170 * (zz - lo_z) / max(hi_z - lo_z, 1e-6), 255).astype(np.uint8)
            rgb = np.stack([grey, grey, grey], -1)
            rgb[g] = (220, 20, 20)
            with open(os.path.join(png, f"{name}.ppm"), "wb") as fh:
                fh.write(f"P6 {rgb.shape[1]} {rgb.shape[0]} 255\n".encode() + rgb.tobytes())
    res["crack_cm2"] = round(sum(v["crack_cm2"] for v in res["views"].values()), 1)
    print("cracks (cm²): " + ", ".join(f"{k} {v['crack_cm2']}" for k, v in res["views"].items()) + f"; all {res['crack_cm2']}")
    if out:
        json.dump(res, open(out, "w"), indent=1)


main()
