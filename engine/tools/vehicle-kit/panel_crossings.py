"""Inspect surviving panel faces at sampled 3D poses from Vehicle Lab.

python3 -I tools/vehicle-kit/panel_crossings.py out/rig out/review/corner130.nodes.json \
    --pair fender_L door_FL --pair fender_L body --json
python3 -I tools/vehicle-kit/panel_crossings.py out/rig out/review/corner130.nodes.json \
    --all-faces --fail-on-crossing

A strict segment through a triangle interior is a witness in the sampled
geometry. Both sides must survive the beam break rules at that sample.
This does not replay pair eligibility, thickness offsets or motion between
samples. It measures neither penetration depth nor contact impulses.
For older recordings without face masks, --export-only checks the original
geometry and can include triangles that no longer exist.
"""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import runpy

reader = runpy.run_path(str(Path(__file__).resolve().parents[1] / "vehicle-lab/kit-hood.py"))


def sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def cross(a, b):
    return a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]


def pierces(p, q, a, b, c):
    """Möller–Trumbore, two-sided. Exclude coplanarity and boundary touches."""
    d, x, y = sub(q, p), sub(b, a), sub(c, a)
    h = cross(d, y)
    det = dot(x, h)
    if abs(det) < 1e-12:
        return None
    s = sub(p, a)
    u = dot(s, h) / det
    if not 0 < u < 1:
        return None
    t = cross(s, x)
    v, fraction = dot(d, t) / det, dot(y, t) / det
    if min(u, v, 1-u-v) <= 1e-5 or not 0 < fraction < 1:
        return None
    # Discard hits within 10 micrometres of an edge endpoint.
    if min(fraction, 1-fraction)*math.dist(p, q) <= 1e-5:
        return None
    normal = cross(x, y)
    length = math.sqrt(dot(normal, normal))
    offsets = [dot(sub(r, a), normal) / length for r in (p, q)]
    return dict(edge_fraction=fraction, barycentrics=[1-u-v, u, v], endpoint_plane_m=offsets,
                point_m=[x0 + fraction*dx for x0, dx in zip(p, d)])


def candidates(first, second):
    for faces, other in [(first, second), (second, first)]:
        edges = {tuple(sorted(pair)) for f in faces for pair in combinations(f, 2)}
        for edge in sorted(edges):
            for face in other:
                if not set(edge).intersection(face):
                    yield edge, face


def surviving(sample, names):
    mask = sample.get("collisionFaces")
    if mask is None:
        raise ValueError("Missing collision faces. Record with monitor=1 and nodeTrace=1 "
                         "or explicitly inspect old geometry with --export-only")
    if (len(mask) % 3 or any(type(n) is not int or not 0 <= n < len(names) for n in mask)):
        raise ValueError("Invalid collision face indices")
    return {tuple(sorted(names[n] for n in mask[i:i+3])) for i in range(0, len(mask), 3)}


def panel_faces(parts, name):
    faces = []
    for row in parts["kit_midsize_" + name]["triangles"][1:]:
        # The kit switches off aerodynamic loads on inner housing walls.
        # These defaults leave collision enabled. Retirement comes from the live mask.
        if isinstance(row, dict):
            if not row or row.keys() - {"dragCoef", "liftCoef", "breakGroup"}:
                raise ValueError(f"Unexpected triangle defaults in {name}")
            continue
        if (not isinstance(row, list) or len(row) < 3
                or not all(isinstance(n, str) and n for n in row[:3]) or len(set(row[:3])) != 3):
            raise ValueError(f"Invalid triangle in {name}")
        faces.append(row[:3])
    return faces


def inspect_pair(parts, pair, rows, draw=False):
    groups = [panel_faces(parts, name) for name in pair]
    if pair[0] == pair[1] or not all(groups):
        raise ValueError("Expected two distinct parts with collision faces")
    events, plots = [], []
    for i, (time, pos, live) in enumerate(rows):
        faces = [[t for t in group if live is None or tuple(sorted(t)) in live] for group in groups]
        if i == 0 and any(not f for f in faces):
            raise ValueError("Panel missing from initial collision surface")
        hits = []
        for edge, face in candidates(*faces):
            result = pierces(*(pos[n] for n in (*edge, *face)))
            if result:
                hits.append(dict(edge=edge, face=face, **result))
        if hits:
            events.append(dict(sample=i, time_s=time, hits=hits))
        if draw:
            ids = {n for group in faces for tri in group for n in tri}
            plots.append(dict(t=time, faces=faces, points={n: pos[n] for n in sorted(ids)},
                              crossings=hits))
    report = dict(pair=pair, samples_with_hits=len(events), events=events)
    if draw:
        report["plots"] = plots
    return report


def overlapping_faces(pos, live):
    """Sweep by x, keeping boundary contact for the strict edge/face test."""
    boxes = []
    for tri in live:
        axes = list(zip(*(pos[n] for n in tri)))
        boxes.append((*(min(axis) for axis in axes), *(max(axis) for axis in axes), tri))
    boxes.sort()
    for i, (x, y, z, x1, y1, z1, a) in enumerate(boxes):
        for j in range(i + 1, len(boxes)):
            u, v, w, _, v1, w1, b = boxes[j]
            if u > x1:
                break
            if v <= y1 and w <= z1 and v1 >= y and w1 >= z:
                yield a, b


def inspect_all(parts, rows):
    """Include folds within one part. Emit each edge/face witness once per part pair."""
    owners = {}
    for key, part in parts.items():
        if "triangles" in part:
            name = key.removeprefix("kit_midsize_")
            for tri in panel_faces(parts, name):
                face = tuple(sorted(tri))
                if owners.setdefault(face, name) != name:
                    raise ValueError(f"Ambiguous collision face ownership: {face}")
    events = {}
    for i, (time, pos, live) in enumerate(rows):
        if not live:
            raise ValueError(f"No live collision faces to check at sample {i}")
        unknown = live.difference(owners)
        if unknown:
            raise ValueError(f"Collision face missing from export at sample {i}: {min(unknown)}")
        hits = {}
        for a, b in overlapping_faces(pos, live):
            for edge, face in candidates([a], [b]):
                hit = pierces(*(pos[n] for n in (*edge, *face)))
                if hit:
                    pair = tuple(sorted((owners[a], owners[b])))
                    hits.setdefault(pair, {})[edge, face] = dict(edge=edge, face=face, **hit)
        for pair, found in hits.items():
            events.setdefault(pair, []).append(dict(sample=i, time_s=time, hits=list(found.values())))
    return [dict(pair=pair, samples_with_hits=len(e), events=e) for pair, e in sorted(events.items())]


def inspect(rig, trace, pairs, *, export_only=False, draw=False):
    parts = {k: v for f in (rig / "kit_midsize").glob("*.jbeam")
             for k, v in json.loads(f.read_text()).items()}
    rest = {n: (x, z, -y) for _, part, *_ in parts["kit_midsize"]["slots"][1:]
            for n, x, y, z, *_ in parts[part]["nodes"][1:]}
    names = list(rest)
    rows = []
    for sample in trace["data"]:
        t = sample["t"]
        if not math.isfinite(t) or (rows and rows[-1][0] >= t) or (not rows and abs(t) > 1e-6):
            raise ValueError("Expected increasing timestamps starting at rest")
        p = reader["positions"](sample["n"], len(rest))
        if not rows:
            reader["check_rest"](list(rest.values()), p)
        if not all(math.isfinite(v) for xyz in p for v in xyz):
            raise ValueError("Nonfinite recorded position")
        live = None if export_only else surviving(sample, names)
        rows.append((t, dict(zip(names, p)), live))
    if not rows:
        raise ValueError("Empty node trace")
    report = dict(samples=len(rows), query=trace.get("query"), rig_digest=trace.get("rigDigest"),
                  geometry=("exported faces without retirement masks" if export_only
                            else "surviving collision faces at recorded poses"))
    if pairs is None:
        if export_only or draw:
            raise ValueError("--all-faces needs live collision masks and runs without drawing")
        report["comparisons"] = inspect_all(parts, rows)
        report["live_faces_per_sample"] = [len(live) for _, _, live in rows]
    else:
        report["comparisons"] = [inspect_pair(parts, pair, rows, draw) for pair in pairs]
    report["samples_with_hits"] = len({e["sample"] for c in report["comparisons"] for e in c["events"]})
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("trace", type=Path)
    scope = ap.add_mutually_exclusive_group(required=True)
    scope.add_argument("--pair", action="append", nargs=2)
    scope.add_argument("--all-faces", action="store_true",
                       help="Scan every surviving face, including same-part folds. List only pairs with hits.")
    ap.add_argument("--fail-on-crossing", action="store_true", help="Exit 1 after reporting any crossing.")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        report = inspect(args.rig, json.loads(args.trace.read_text()), args.pair, export_only=args.export_only)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        ap.error(f"Invalid recording or export: {exc}")
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print(report["geometry"])
        if args.all_faces:
            counts = report["live_faces_per_sample"]
            print(f"All live faces ({min(counts)}–{max(counts)}), "
                  f"{report['samples_with_hits']} of {report['samples']} poses with crossings")
        for row in report["comparisons"]:
            print(*row["pair"], row["samples_with_hits"], "of", report["samples"], "poses")
            if row["events"]:
                event = row["events"][0]
                witness = event["hits"][0]
                print("  First sample", event["sample"], "edge", witness["edge"], "face", witness["face"])
    if args.fail_on_crossing and report["samples_with_hits"]:
        raise SystemExit(1)
