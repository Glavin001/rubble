#!/usr/bin/env python3
"""A picture of any finite-element vehicle model, quickly: its shells as a coloured mesh.

    python3 -I engine/tools/fe-import/fe_quickview.py RUN_DECK OUT.ply

Reads the deck (`lsdyna_deck.Deck`) and writes the vehicle's shell elements as a binary PLY,
one colour per part (a hash of the part id), in metres with the car's length along x and its
height along z (a rotation of the deck's axes, never a mirror). Solids (engine blocks, tyres,
foam) and beams are not drawn, and neither is anything from a transformed include (the wall
or barrier). Then:

    Blender -b --factory-startup -P engine/tools/fe-import/blender_quickview.py -- OUT.ply OUT_PREFIX "Title"

A look at the model, not a measurement. Standard library only; the deck is only read.
"""
import colorsys
import os
import struct
import sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lsdyna_deck  # noqa: E402


def colour(pid):
    h = (pid * 2654435761) & 0xFFFFFFFF
    r, g, b = colorsys.hsv_to_rgb((h & 0xFFFF) / 65535.0, 0.35 + 0.3 * ((h >> 16) & 0xFF) / 255.0, 0.55 + 0.4 * ((h >> 24) & 0xFF) / 255.0)
    return int(r * 255), int(g * 255), int(b * 255)


def main():
    deck_path, out = sys.argv[1], sys.argv[2]
    d = lsdyna_deck.Deck()
    d.read(deck_path)
    barrier = getattr(d, "barrier_nodes", set())
    veh = {p for p, v in d.parts.items() if v.get("source") == "vehicle"}
    idx, xyz = d.node_id, d.xyz
    remap, verts, cols, faces = {}, array("f"), bytearray(), array("i")
    n_shell = len(d.shell_pid)
    # A flat sheet as long as the whole model is the road, not the car: not drawn.
    box = {}
    for e in range(n_shell):
        if d.shell_pid[e] not in veh:
            continue
        b = box.setdefault(d.shell_pid[e], [1e30, 1e30, 1e30, -1e30, -1e30, -1e30])
        for n in d.shell_n[4 * e:4 * e + 4]:
            i = idx.get(n)
            if i is None:
                continue
            for a in range(3):
                v = xyz[3 * i + a]
                if v < b[a]:
                    b[a] = v
                if v > b[a + 3]:
                    b[a + 3] = v
    whole = max(max(b[a + 3] for b in box.values()) - min(b[a] for b in box.values()) for a in range(3)) if box else 0.0
    for pid, b in box.items():
        ext = sorted(b[a + 3] - b[a] for a in range(3))
        if ext[2] > 0.9 * whole and ext[0] < 0.002 * ext[2]:
            veh.discard(pid)
            print("not drawn (a flat sheet the size of the model: the road):", pid, d.parts.get(pid, {}).get("title", ""))
    for e in range(n_shell):
        pid = d.shell_pid[e]
        if pid not in veh:
            continue
        ns = d.shell_n[4 * e:4 * e + 4]
        if ns[0] in barrier:
            continue
        c = None
        loc = []
        for n in ns:
            k = (pid, n)
            j = remap.get(k)
            if j is None:
                i = idx.get(n)
                if i is None:
                    loc = None
                    break
                j = len(remap)
                remap[k] = j
                verts.extend(tuple(xyz[3 * i:3 * i + 3]))
                if c is None:
                    c = colour(pid)
                cols.extend(c if c else colour(pid))
            loc.append(j)
        if loc is None:
            continue
        faces.extend((loc[0], loc[1], loc[2]))
        if loc[3] != loc[2]:
            faces.extend((loc[0], loc[2], loc[3]))
    nv = len(verts) // 3
    if nv == 0:
        sys.exit("no vehicle shells in " + deck_path)
    # Length along x, height along z: a proper rotation of the deck's axes (permutation, det +1).
    lo = [min(verts[a::3]) for a in range(3)]
    hi = [max(verts[a::3]) for a in range(3)]
    ext = [hi[a] - lo[a] for a in range(3)]
    # Up is the deck z (every NCAC, CCSA, EDAG and Lotus deck here; a bus is taller than wide,
    # so the smallest extent is not a safe guess); the length is the longer of the other two.
    up = 2
    length = 0 if ext[0] >= ext[1] else 1
    side = 3 - length - up
    even = (length, side, up) in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    scale = 1e-3 if max(ext) > 100.0 else 1.0  # mm decks; a deck in metres is left alone
    with open(out, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face %d\nproperty list uchar int vertex_indices\nend_header\n" % (nv, len(faces) // 3)).encode())
        buf = bytearray()
        pack = struct.Struct("<fffBBB").pack
        for i in range(nv):
            x = (verts[3 * i + length] - lo[length]) * scale
            y = (verts[3 * i + side] - 0.5 * (lo[side] + hi[side])) * scale * (1.0 if even else -1.0)
            z = (verts[3 * i + up] - lo[up]) * scale
            buf += pack(x, y, z, cols[3 * i], cols[3 * i + 1], cols[3 * i + 2])
            if len(buf) > 1 << 22:
                f.write(buf)
                buf = bytearray()
        f.write(buf)
        buf = bytearray()
        pack = struct.Struct("<Biii").pack
        for i in range(0, len(faces), 3):
            buf += pack(3, faces[i], faces[i + 1], faces[i + 2])
            if len(buf) > 1 << 22:
                f.write(buf)
                buf = bytearray()
        f.write(buf)
    print("%s: %d shells of %d drawn, %d parts, %.2f x %.2f x %.2f m" % (os.path.basename(out), len(faces) // 3, n_shell, len(veh), ext[length] * scale, ext[side] * scale, ext[up] * scale))


if __name__ == "__main__":
    main()
