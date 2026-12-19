"""Identify crossing drawings in two offset noses before final GPU detail and tearing.

Sample indices, including spawn, in a kit-pair.sh recording. The hit counts
depend on mesh density. They identify intersections, not depth or force.
"""
import argparse
import json
from pathlib import Path
import runpy
from urllib.parse import parse_qs

import numpy as np

paint = runpy.run_path(str(Path(__file__).with_name('pair_paint.py')))
prep = paint["prep"]
pair = runpy.run_path(str(Path(__file__).resolve().parents[2] / "pair_crossings.py"))
parts = paint["FRONT"] + [
    (p + side, material) for side in "lr" for p, material in
    [("crash_box_", "metal_bare"), ("headlamp_", "trim_black"), ("fender_", "paint"),
     ("front_rail_", "metal_bare")]
] + [("radiator_support_c", "metal_bare"), ("lump_powertrain", "metal_bare"),
     ("hood_outer_c", "paint")]


def inspect(rig, trace, frames):
    digest = prep["rig_digest"](rig, paint["read"](rig / "files.json"))
    if (digest != trace["rigDigest"] or not frames or frames[0] != 0
            or frames != sorted(set(frames)) or frames[-1] >= len(trace["data"])
            or parse_qs(trace["query"]).get("pairTest") != ["offset"]):
        raise ValueError("Expected matched rig and ordered samples from spawn")
    index = paint["arch"]["build"]["scene_nodes"](rig)
    samples = [trace["data"][i] for i in frames]
    nodes = np.array([[prep["skin"]["positions"](c["n"], len(index)) for c in s["cars"]] for s in samples])
    if nodes.shape[1] != 2 or not np.isfinite(nodes).all():
        raise ValueError("Expected two finite cars")
    rows = [dict(sample=i, t=s["t"], hits=[]) for i, s in zip(frames, samples)]
    base = rig / "kit_midsize/kit_midsize"
    # Two spawn poses in world space. Preserve the transforms of both cars.
    meshes = {}
    for name, material in parts:
        v, f, _ = paint["arch"]["arch"]["mesh"](base, name, material, index, nodes.reshape(-1, len(index), 3))
        meshes[name] = (v.reshape(len(frames), 2, -1, 3), f)
    for i, row in enumerate(rows):
        # Convex outlines give context only. Markers come from the strict 3D
        # tests below, never from overlap of these footprints.
        row["outlines"] = [{name: pair["hull"](v[i, car].round(4))
                            for name, (v, _) in meshes.items()
                            if name in ("lump_powertrain", "bumper_beam_front_c", "bumper_cover_front_c")}
                           for car in range(2)]
        for a, (v, f) in meshes.items():
            for b, (w, g) in meshes.items():
                hit = paint["overlap"]((v[i, 0], w[i, 1]), (f, g), (v[0, 0], w[0, 1]))
                if hit:
                    row["hits"].append(dict(first=a, second=b, **hit))
        print(f'{row["t"]:.3f}s', [(h['first'], h['second']) for h in row["hits"]], flush=True)
    return dict(query=trace["query"], rigDigest=digest, primitives=parts, frames=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rig", type=Path)
    p.add_argument("trace", type=Path)
    p.add_argument("--frames", default="0,21,22,24,25,27,28,31,33,34,42,132,150,165,180,195,330")
    p.add_argument("--json", type=Path, required=True)
    args = p.parse_args()
    report = inspect(args.rig, json.loads(args.trace.read_text()), list(map(int, args.frames.split(","))))
    args.json.write_text(json.dumps(report, allow_nan=False))
