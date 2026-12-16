"""Two identical kit cars, posed together in world space by the WebGPU lab.

python3 -I tools/vehicle-kit/pair_crossings.py RIG TRACE --fail-on-crossing --min-gap-m 1 --json

Each data sample holds t and exactly two cars. Each has n (12 floats/node
plus its own origin), collisionFaces (live, car-local indices) and optionally
retention. Sample zero is the spawn pose. Car indices start at zero.

A strict 3D piercing is sampled evidence. Touching boundaries, coplanar
contacts, paint, forces and motion between samples are outside this check.
The reported gap is a conservative horizontal clearance between live face
sets. Zero is inconclusive. Positive clearance alone cannot prove the source
of motion. Check wheel inputs, rebound and each car's motion separately.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

panel = runpy.run_path(str(Path(__file__).with_name("panel_crossings.py")))
reader = panel["reader"]


def load_rig(rig):
    parts = {k: v for f in (rig / "kit_midsize").glob("*.jbeam")
             for k, v in json.loads(f.read_text()).items()}
    rows = [row for _, part, *_ in parts["kit_midsize"]["slots"][1:]
            for row in parts[part]["nodes"][1:]]
    rest = {name: (x, z, -y) for name, x, y, z, *_ in rows}
    if not rest or len(rest) != len(rows):
        raise ValueError("Missing or duplicate node names")
    owners = {}
    for key, part in parts.items():
        if "triangles" in part:
            name = key.removeprefix("kit_midsize_")
            for tri in panel["panel_faces"](parts, name):
                face = tuple(sorted(tri))
                if owners.setdefault(face, name) != name:
                    raise ValueError(f"Ambiguous collision face ownership {face}")
    return rest, owners


def fragments(car, t, names):
    """Map only independently classified nodes. Missing retention stays unknown."""
    retention = car.get("retention")
    if retention is None:
        return None
    pieces = retention.get("fragments", [])
    if (retention["bridgingTriangles"]
            or not math.isclose(sum(p["kg"] for p in pieces), retention["outsideMainKg"], abs_tol=.001)
            or pieces and not math.isclose(retention["sampledAtS"], t, abs_tol=1e-6)):
        raise ValueError("Stale or inconsistent fragment evidence")
    loose = {}
    for piece in pieces:
        ids = piece["nodeIds"]
        if not ids or len(ids) != piece["nodes"] or ids[0] != piece["firstNode"]:
            raise ValueError("Invalid fragment membership")
        for i in ids:
            if type(i) is not int or not 0 <= i < len(names) or names[i] in loose:
                raise ValueError("Invalid fragment index")
            loose[names[i]] = ids[0]
    return loose


def hull(points):
    """Extreme vertices in the horizontal plane, including line and point cases."""
    pts = sorted({(x, z) for x, _, z in points})

    def half(order):
        chain = []
        for x, z in order:
            while len(chain) >= 2:
                (a, b), (c, d) = chain[-2:]
                if (c-a)*(z-b) > (d-b)*(x-a):
                    break
                chain.pop()
            chain.append((x, z))
        return chain[:-1]

    return half(pts) + half(reversed(pts)) if len(pts) > 1 else pts


def gap(a, b):
    """Best separating-plane lower bound along hull normals and the centroid axis."""
    if not a or not b:
        raise ValueError("No live collision geometry for separation")
    axes = [(sum(p)/len(p) - sum(q)/len(q)) for p, q in zip(zip(*a), zip(*b))]
    directions = [axes]
    for poly in (a, b):
        directions.extend((z-v, u-x) for (x, z), (u, v) in zip(poly, poly[1:]+poly[:1]))
    result = 0.
    for dx, dz in directions:
        norm = math.hypot(dx, dz)
        if norm:
            left = [x*dx + z*dz for x, z in a]
            right = [x*dx + z*dz for x, z in b]
            result = max(result, (min(left)-max(right))/norm, (min(right)-max(left))/norm)
    return result


def pose(car, t, rest, owners):
    names = list(rest)
    xyz = reader["positions"](car["n"], len(names))
    if not all(math.isfinite(v) for p in xyz for v in p):
        raise ValueError("Nonfinite recorded position")
    if t == 0:
        reader["check_rest"](list(rest.values()), xyz)
    pos = dict(zip(names, xyz))
    live = panel["surviving"](car, names)
    if not live or live.difference(owners):
        raise ValueError("Empty face mask or face absent from export")
    loose = fragments(car, t, names)
    labels = {}
    for face in live:
        if loose is None:
            labels[face] = "unknown"
        else:
            ids = {loose.get(n) for n in face}
            if len(ids) != 1:
                raise ValueError("Live face bridges disconnected components")
            part = ids.pop()
            labels[face] = "main" if part is None else f"fragment-{part}"
    all_ids = {n for face in live for n in face}
    outline = hull(pos[n] for n in all_ids)
    main = hull(pos[n] for n in all_ids if n not in loose) if loose else outline
    return pos, labels, outline, main


def crossings(cars, owners):
    # Node names coincide on the two cars. Keep the vehicle index in the
    # sweep, then test even edges whose names match the opposing face.
    pos = {(i, n): p for i, car in enumerate(cars) for n, p in car[0].items()}
    live = [tuple((i, n) for n in face) for i, car in enumerate(cars) for face in car[1]]
    seen = set()
    for a, b in panel["overlapping_faces"](pos, live):
        if a[0][0] == b[0][0]:
            continue
        for src, dst in ((a, b), (b, a)):
            i, j = src[0][0], dst[0][0]
            tri = tuple(n for _, n in src)
            face = tuple(n for _, n in dst)
            for edge in combinations(tri, 2):
                key = (i, owners[tri], edge, face)
                if key in seen:
                    continue
                seen.add(key)
                hit = panel["pierces"](*(cars[i][0][n] for n in edge), *(cars[j][0][n] for n in face))
                if hit:
                    yield dict(edge_car=i, edge_part=owners[tri], edge_component=cars[i][1][tri], edge=edge,
                               face_car=j, face_part=owners[face], face_component=cars[j][1][face], face=face, **hit)


def inspect(rig, trace):
    rest, owners = load_rig(rig)
    frames = []
    for sample in trace["data"]:
        t = sample["t"]
        if not math.isfinite(t) or (t <= frames[-1]["t"] if frames else t != 0):
            raise ValueError("Expected increasing timestamps starting at rest")
        if len(sample["cars"]) != 2:
            raise ValueError("Expected exactly two cars")
        cars = [pose(car, t, rest, owners) for car in sample["cars"]]
        all_gap = gap(cars[0][2], cars[1][2])
        scope = ["main" if car.get("retention") is not None else "all" for car in sample["cars"]]
        main_gap = gap(cars[0][3], cars[1][3]) if "main" in scope else all_gap
        # Disjoint projected hulls exclude strict 3D intersections.
        hits = [] if all_gap > 1e-9 else list(crossings(cars, owners))
        frames.append(dict(t=t, gap_m=max(all_gap, main_gap), gap_scope=scope, all_gap_m=all_gap,
                           live_faces=[len(c[1]) for c in cars], hits=hits))
    if not frames:
        raise ValueError("Empty two-car recording")
    times = [f["t"] for f in frames if f["hits"]]
    return dict(samples=len(frames), samples_with_hits=len(times), first_crossing_s=times[0] if times else None,
                last_crossing_s=times[-1] if times else None, final_gap_m=frames[-1]["gap_m"],
                final_all_gap_m=frames[-1]["all_gap_m"], gap_scope=frames[-1]["gap_scope"], frames=frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--fail-on-crossing", action="store_true")
    ap.add_argument("--min-gap-m", type=float, help="Require this much clearance at the final sample")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        if args.min_gap_m is not None and not (math.isfinite(args.min_gap_m) and args.min_gap_m > 0):
            raise ValueError("Expected a positive final clearance")
        report = inspect(args.rig, json.loads(args.trace.read_text()))
    except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
        ap.error(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print(report["samples_with_hits"], "of", report["samples"], "poses with strict crossings")
        print("Final clearance at least", round(report["final_gap_m"], 4), "m", report["gap_scope"],
              "including loose faces", round(report["final_all_gap_m"], 4), "m")
        first = next((f for f in report["frames"] if f["hits"]), None)
        if first:
            hit = first["hits"][0]
            print("First at", first["t"], "s, edge", hit["edge_car"], hit["edge_part"], hit["edge"],
                  "pierces", hit["face_car"], hit["face_part"], hit["face"])
    if (args.fail_on_crossing and report["samples_with_hits"]
            or args.min_gap_m is not None and report["final_gap_m"] < args.min_gap_m):
        raise SystemExit(1)
