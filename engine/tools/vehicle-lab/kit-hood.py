"""Measure the midsize hood's binding against recorded node positions, offline.

    KIT_NODE_TRACE=1 bash tools/vehicle-lab/kit-review.sh out/rig out/hood frontal56
    python3 -I tools/vehicle-lab/kit-hood.py out/rig out/hood/frontal56.nodes.json --frames 0,4,8,16
    python3 -I tools/vehicle-lab/kit-hood.py out/rig outlines.json --json

Pass a vehicle_gen_rig export with files.json. For Vehicle Lab capture a
single car, starting at rest geometry, as {"data":[{"n":[...]}, ...]}.
At each readback, n is the Float32Array of the nSize node bytes followed
by the 16 origin bytes at the start of the lab's ingest buffer. The
ordinary kit-review trace lacks these arrays. Alternatively pass the
CPU crash_outlines --positions output for the same rig (first body).

Use the rig that produced the trace or another skin on byte-identical
physics. The rest-pose check cannot detect altered strengths or masses.
Frame numbers index the node trace, so Vehicle Lab frame 0 is the initial
pose and frame 1 matches the review's first image. Output is in mm.
Compare nearest distance
to *any vertex* on hood_outer_c with distance to the vertex originally
nearest the node. Tracking the latter catches a patch sliding away even
when a different patch takes its place. Neither is triangle distance or
evidence that the node must lie on the paint. Bow is the greater signed
height of the two middle samples above the end chord in side profile.
Segment lengths and end chord are 3D node distances. Crest is signed
vertical height above the rear node in world space, so it includes pitch.
Read it with bow to distinguish a local fold from a raised rear edge.
Positions use the exported weights in double precision. This is a binding
diagnostic, not an independent check of the GPU renderer or material law.
"""
import argparse
import json
import math
from pathlib import Path
import struct


GAUGES = ("hd1c", "hd8c", "hd9c", "hd3c")


def hood_skin(path, index, name="hood_outer_c"):
    """RSKN v2, see engine-softbody-authoring/src/flexskin.rs. Skip other meshes."""
    with path.open("rb") as f:
        def unpack(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        def string():
            return f.read(unpack("<H")[0]).decode()

        if unpack("<4sI") != (b"RSKN", 2):
            raise ValueError("Expected a version 2 .rskin")
        names = [string() for _ in range(unpack("<I")[0])]
        for _ in range(unpack("<I")[0]):
            mesh = string()
            nv, ne = unpack("<II")
            if mesh != name:
                f.seek(25 * nv + 8 * ne, 1)
                continue
            headers = list(struct.iter_unpack("<B3f12x", f.read(25 * nv)))
            if not nv or len(headers) != nv or sum(h[0] for h in headers) != ne:
                raise ValueError(f"Invalid {name} skin counts")
            entries = iter(struct.iter_unpack("<Hhhh", f.read(8 * ne)))
            vertices = []
            for count, *off in headers:
                weights = []
                for _ in range(count):
                    node, a, u, v = next(entries)
                    weights.append((index[names[node]], a / 8192, u / 512, v / 512))
                if (sum(w[1] for w in weights) != 1 or sum(w[2] for w in weights) != 0
                        or sum(w[3] for w in weights) != 0 or not all(map(math.isfinite, off))):
                    raise ValueError(f"Invalid {name} binding")
                vertices.append((weights, off))
            return vertices
    raise ValueError(f"No {name} mesh in skin")


def cross(a, b):
    x, y, z = a
    i, j, k = b
    return y*k - z*j, z*i - x*k, x*j - y*i


def unit(a):
    length = max(math.hypot(*a), 1e-20)
    return tuple(x / length for x in a)


def vertex(nodes, weights, off):
    # Position half of flexskin::eval / weightedPacked. Accumulate from
    # signed weights, then rotate the detail offset in the deformed frame.
    px = py = pz = ux = uy = uz = vx = vy = vz = 0.
    for node, a, b, c in weights:
        x, y, z = nodes[node]
        px, py, pz = px + a*x, py + a*y, pz + a*z
        ux, uy, uz = ux + b*x, uy + b*y, uz + b*z
        vx, vy, vz = vx + c*x, vy + c*y, vz + c*z
    u = ux, uy, uz
    n = unit(cross(u, (vx, vy, vz)))
    t = unit(u)
    b = cross(n, t)
    return tuple(p + off[0]*i + off[1]*j + off[2]*k
                 for p, i, j, k in zip((px, py, pz), t, b, n))


def positions(words, count):
    if len(words) != count * 12 + 4:
        raise ValueError(f"Expected {count} nodes at 12 floats each plus the origin")
    return [tuple(words[12*i+k] + words[-4+k] for k in range(3)) for i in range(count)]


def check_rest(rest, live):
    """Anonymous captures must match the slot order. Allow spawn yaw and translation."""
    def centred(points):
        mean = [sum(axis) / len(points) for axis in zip(*points)]
        return [(x-mean[0], y-mean[1], z-mean[2]) for x, y, z in points]

    pairs = list(zip(centred(rest), centred(live)))
    dot = sum(x*u + z*w for (x, _, z), (u, _, w) in pairs)
    det = sum(x*w - z*u for (x, _, z), (u, _, w) in pairs)
    angle = math.atan2(det, dot)
    c, s = math.cos(angle), math.sin(angle)
    if not all(math.dist((x*c-z*s, y, x*s+z*c), q) < 0.001 for (x, y, z), q in pairs):
        raise ValueError("First sample disagrees with exported rest geometry or node order")


def bow(points):
    a, b, c, d = points
    dx, dy, dz = (x-y for x, y in zip(a, d))
    span = math.hypot(dx, dz)
    if not span:
        raise ValueError("Cannot project a vertical or collapsed hood chord")

    # Use the chord's horizontal direction so a yawed car has the same bow.
    def height(p):
        along = ((p[0]-d[0])*dx + (p[2]-d[2])*dz) / span
        return ((p[1]-d[1])*span - along*dy) / math.hypot(span, dy)
    return max(height(b), height(c))


def measure(skin, ids, rest, frames):
    def sample(nodes):
        if len(nodes) != len(rest) or any(len(p) != 3 or not all(map(math.isfinite, p)) for p in nodes):
            raise ValueError("Incomplete or nonfinite node positions")
        points = [nodes[j] for j in ids]
        paint = [vertex(nodes, *v) for v in skin]
        closest = [min(range(len(paint)), key=lambda k: math.dist(paint[k], p)) for p in points]
        return points, paint, closest

    _, _, original = sample(rest)
    rows = []
    for i, nodes in frames:
        points, paint, closest = sample(nodes)
        a, b, c, d = points
        row = {
            "frame": i, "bow_mm": round(1000 * bow(points), 2),
            "segments_mm": [round(1000 * math.dist(p, q), 2) for p, q in zip(points, points[1:])],
            "chord_mm": round(1000 * math.dist(a, d), 2),
            "crest_above_rear_mm": round(1000 * (max(b[1], c[1]) - d[1]), 2),
        }
        for key, indices in (("nearest", closest), ("tracked", original)):
            drawn = [paint[j] for j in indices]
            row[key + "_mm"] = {name: round(1000 * math.dist(p, q), 2)
                                for name, p, q in zip(GAUGES, points, drawn)}
            if key == "tracked":
                row["paint_bow_mm"] = round(1000 * bow(drawn), 2)
        rows.append(row)
    return rows


def report(root, trace, selected=None):
    files = json.loads((root / "files.json").read_text())
    skin_path, = (root / f for f in files if f.endswith(".rskin") and not f.endswith(".lite.rskin"))
    parts = {k: v for f in files if f.endswith(".jbeam")
             for k, v in json.loads((root / f).read_text()).items()}
    main, = (v for v in parts.values() if v.get("slotType") == "main")
    rest = {name: (x, z, -y) for _, part, *_ in main["slots"][1:]
            for name, x, y, z, *_ in parts[part]["nodes"][1:]}
    if "node_names" in trace:
        names = trace["node_names"][0]
        data = [m["positions"][0] for m in trace["moments"]]
        if len(names) != len(rest) or set(names) != set(rest):
            raise ValueError("Node names do not match export")
    else:
        names = list(rest)
        data = [positions(m["n"], len(names)) for m in trace["data"]]
        check_rest(list(rest.values()), data[0])
    index = {name: j for j, name in enumerate(names)}
    frames = range(len(data)) if selected is None else selected
    if not frames or min(frames) < 0 or max(frames) >= len(data):
        raise ValueError("Frame outside trace")
    return measure(hood_skin(skin_path, index), [index[n] for n in GAUGES],
                   [rest[n] for n in names], ((i, data[i]) for i in frames))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rig", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--frames", type=lambda x: [int(i) for i in x.split(",")])
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        rows = report(args.rig, json.loads(args.trace.read_text()), args.frames)
    except (ValueError, KeyError, TypeError, IndexError, StopIteration, struct.error, OSError) as exc:
        parser.error(f"Invalid export or trace ({type(exc).__name__}) {exc}")
    if args.json:
        print(json.dumps(rows, allow_nan=False))
    else:
        print("Gaps in mm, each group in order", *GAUGES)
        print(" frame | nodes  paint |         nearest vertex       |         tracked vertex       |    segment lengths    | chord  crest")
        for r in rows:
            print(f"{r['frame']:6} |{r['bow_mm']:6.1f} {r['paint_bow_mm']:6.1f} |"
                  + " |".join("".join(f"{x:7.1f}" for x in r[k].values()) for k in ("nearest_mm", "tracked_mm"))
                  + " |" + "".join(f"{x:7.1f}" for x in r["segments_mm"])
                  + f" |{r['chord_mm']:6.1f} {r['crest_above_rear_mm']:6.1f}")
