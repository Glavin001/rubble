#!/usr/bin/env python3
"""Ghost triangles on a saved lab state (docs/measurements/ghost-triangles.md), offline.

Reads a vehicle_lab fixture (`--save-fixtures`: the fleet's GPU buffers) of the old
generated sedan, and the old and the fixed car's triangle data (`ghost_triangles MOD --json
F`), and per car prints the live triangles' longest edge and the triangles longer than 2 m
under the old kill lists and under the fixed car's (its lists plus its detach conditions,
judged on the same broken flags: a condition holds once each of its groups' beams has
broken). The state is the same; only the rule differs. No GPU.

    python3 fixture_spans.py STATE.fx OLD.json NEW.json
"""
import json
import math
import struct
import sys


def main():
    fx, old_j, new_j = sys.argv[1:4]
    old, new = json.load(open(old_j)), json.load(open(new_j))
    nn, nb = len(old["names"]), sum(1 for _ in old["beams"])
    b = open(fx, "rb").read()
    at = 8
    nv = struct.unpack_from("<I", b, at)[0]
    at += 4
    for _ in range(nv):
        n = struct.unpack_from("<I", b, at)[0]
        at += 4 + n
        m = struct.unpack_from("<I", b, at)[0]
        at += 4 + m
    w = memoryview(b)[at:].cast("I")
    k = 5
    ncopies = w[k]
    k += 1
    copies = []
    for _ in range(ncopies):
        ln = w[k]
        k += 1
        copies.append((k, ln))
        k += ln
    fw = memoryview(b)[at:].cast("f")
    (n0, nlen), (b0, blen) = copies[0], copies[1]
    assert nlen >= nv * nn * 12, (nlen, nv, nn)
    print(f"{fx}: {nv} cars, {nn} nodes and {nb} beam records each")

    def pos(v, i):
        o = n0 + (v * nn + i) * 12
        return fw[o], fw[o + 1], fw[o + 2]

    def broken(v, j):
        return fw[b0 + ((v * nb + j) * 2 + 1) * 4 + 2] != 0.0

    for v in range(nv):
        row = []
        for label, d, use_detach in (("old", old, False), ("fixed", new, True)):
            longest, over2, live = 0.0, 0, 0
            for t, (nodes, kills) in enumerate(d["tris"]):
                ks = [j for j in kills if j != 4294967295 and j < nb]
                dead = any(broken(v, j) for j in ks)
                if use_detach and not dead:
                    dead = any(c and all(broken(v, j) for j in c) for c in d["detach"][t])
                if dead:
                    continue
                live += 1
                p = [pos(v, i) for i in nodes]
                e = max(math.dist(p[0], p[1]), math.dist(p[1], p[2]), math.dist(p[2], p[0]))
                longest = max(longest, e)
                over2 += e > 2.0
            row.append(f"{label}: live {live}, longest {longest:.1f} m, over 2 m {over2}")
        print(f"  car {v}: " + "; ".join(row))


if __name__ == "__main__":
    main()
