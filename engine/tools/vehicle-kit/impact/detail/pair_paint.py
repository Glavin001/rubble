"""Strict intersections of packed bumper and door drawings on a side-impact trace.

From engine/, with NumPy:
  python3 -I tools/vehicle-kit/impact/detail/pair_paint.py RIG side.nodes.json \
    --frames 0,20,21,22,23,24,25,30,60,132,180,330 --json out/paint.json

Frame zero is spawn. First car supplies the bumper, second the door.
This samples packed skinning before GPU detail, tears, clipping and shading.
Edge-hit counts depend on tessellation. The rest distance is the original
separation between intersecting material points, including the approach
distance between cars. It is not penetration depth or evidence of load.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

arch = runpy.run_path(str(Path(__file__).with_name("arch_review.py")))
prep = arch["prep"]
read = arch["read"]
FRONT = [("bumper_cover_front_c", "paint"),
         ("bumper_cover_front_c_grille", "trim_black"),
         *((f"bumper_beam_front_{s}", "metal_bare") for s in "clr")]


def overlap(points, faces, rest):
    """Keep original primitive indices when pruning out-of-bounds triangles."""
    lo = np.maximum(*(p.min(0) for p in points))
    hi = np.minimum(*(p.max(0) for p in points))
    if (lo > hi).any():
        return None
    subset = []
    for p, f in zip(points, faces):
        tri = p[f]
        keep = ((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1)
        if not keep.any():
            return None
        subset.append(f[keep])
    row, xyz, _ = arch["measure"](points, subset, rest)
    if not row["hits"]:
        return None
    witness = row["witness"]
    witness["edge_car"] = int(witness.pop("edge_owner") == "liner")
    return dict(hits=row["hits"], edge_hits_by_car=[row["paint_edges"], row["liner_edges"]],
                min_m=xyz.min(0).tolist(), max_m=xyz.max(0).tolist(),
                max_rest_mm=row["max_rest_mm"], witness=witness)


def inspect(rig, trace, frames, side):
    if len(frames) < 2 or frames[0] != 0 or frames != sorted(set(frames)) or frames[-1] >= len(trace["data"]):
        raise ValueError("Expected spawn and at least one later sample, in order within trace")
    digest = prep["rig_digest"](rig, read(rig / "files.json"))
    if digest != trace["rigDigest"]:
        raise ValueError("Wrong rig for pair trace")
    index = arch["build"]["scene_nodes"](rig)
    rest = runpy.run_path(str(prep["KIT"] / "pair_crossings.py"))["load_rig"](rig)[0]
    if list(rest) != list(index):
        raise ValueError("Inconsistent slot order")
    samples = [trace["data"][i] for i in frames]
    times = np.array([s["t"] for s in samples])
    if times[0] != 0 or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError("Expected increasing timestamps from spawn")
    nodes = np.asarray([[prep["skin"]["positions"](c["n"], len(index)) for c in s["cars"]] for s in samples])
    if nodes.shape[1] != 2 or not np.isfinite(nodes).all():
        raise ValueError("Expected two finite cars")
    for p in nodes[0]:
        prep["skin"]["check_rest"](list(rest.values()), p)
    base = rig / "kit_midsize/kit_midsize"
    doors = [(f"door_{end}_outer_{side}", "paint") for end in ("front", "rear")]
    rows = [dict(sample=i, t=s["t"], intersections=[]) for i, s in zip(frames, samples)]
    for start in range(1, len(samples), 24):
        ids = [0, *range(start, min(start+24, len(samples)))]
        targets = {name: arch["arch"]["mesh"](base, name, mat, index, nodes[ids, 1])[:2]
                   for name, mat in doors}
        for name, mat in FRONT:
            bumper, bf, _ = arch["arch"]["mesh"](base, name, mat, index, nodes[ids, 0])
            for door, (paint, pf) in targets.items():
                for k, i in enumerate(ids):
                    if k == 0 and start != 1:
                        continue
                    found = overlap((bumper[k], paint[k]), (bf, pf), (bumper[0], paint[0]))
                    if found:
                        rows[i]["intersections"].append(dict(front=name, target=door, **found))
        for r in rows[0 if start == 1 else start:ids[-1]+1]:
            hits = [f"{q['front']} x {q['target']} {q['hits']}" for q in r["intersections"]]
            print(f"{r['sample']} {r['t']:.3f}s", *hits, flush=True)
    return dict(rigDigest=digest, query=trace["query"], front=FRONT, doors=doors, frames=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--frames", help="Comma-separated trace sample indices starting at zero. Default all.")
    parser.add_argument("--side", choices=("l", "r"), default="l")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        trace = read(args.trace)
        frames = list(map(int, args.frames.split(","))) if args.frames else list(range(len(trace["data"])))
        report = inspect(args.rig, trace, frames, args.side)
        if args.json:
            args.json.write_text(json.dumps(report, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))
