"""Audit car 1's steel bar against its own cover on a kit pair recording.

Measurements in the eight-point cabin frame. Track a fixed set of front
vertices over time. Triangle intersections are packed drawing witnesses
before the GPU's final tearing and shading. Opposite signed distances from
two snapshots do not determine the path during the intervening substeps.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

here = Path(__file__).resolve().parent
paint = runpy.run_path(str(here / "pair_paint.py"))
lock = runpy.run_path(str(here.parents[1] / "pair_interlock.py"))
drive = lock["drive"]
prep = paint["prep"]


def project(points, camera):
    """Vehicle Lab 55° vertical FOV and 16:9 recorder, coordinates on a 1280 × 720 grid."""
    eye = np.array(camera["eye"])
    forward = prep["unit"](np.array(camera["at"])-eye)
    right = prep["unit"](np.cross(forward, [0, 1, 0]))
    down = np.cross(forward, right)
    offsets = points-eye
    depth = offsets @ forward
    if (depth <= 0).any():
        return []
    px = 360 / np.tan(np.deg2rad(27.5))
    uv = (offsets @ np.stack([right, down]).T)*px/depth[:, None] + [640, 360]
    return drive["pair"]["hull"]([(x, 0, y) for x, y in uv.round(2)])


def inspect(rig, path, frames, compare_rig=None):
    trace = json.loads(path.read_text())
    stats = json.loads(path.with_name(path.name.removesuffix(".nodes.json") + ".stats.json").read_text())
    digest = prep["rig_digest"](rig, paint["read"](rig / "files.json"))
    index = paint["arch"]["build"]["scene_nodes"](rig)
    rest = drive["pair"]["load_rig"](rig)[0]
    drive["validate"](trace, stats, digest, len(index))
    if list(rest) != list(index) or frames != sorted(set(frames)) or frames[0] != 0 or not 2 <= len(frames) <= 24:
        raise ValueError("Expected matching slot order and 2 to 24 increasing samples starting at spawn")
    cars = [s["cars"][0] for s in trace["data"]]
    nodes = np.array([prep["skin"]["positions"](c["n"], len(index)) for c in cars])
    prep["skin"]["check_rest"](list(rest.values()), nodes[0])
    if not np.isfinite(nodes).all() or frames[-1] >= len(nodes):
        raise ValueError("Non-finite pose or unavailable sample")
    anchors, r, t = prep["cabin"](nodes, [index[n] for n in drive["ROOF"]])
    local = (nodes-t) @ r.transpose(0, 2, 1)
    base = rig / "kit_midsize/kit_midsize"
    owners = {row[0]: part for file in base.parent.glob("*.jbeam")
              for part, attrs in json.loads(file.read_text()).items() for row in attrs.get("nodes", [])[1:]}
    bar = np.array([owners[n] == "kit_midsize_bumper_beam_F" for n in index])
    cover = np.array([owners[n] == "kit_midsize_bumper_F" for n in index])
    if not bar.any() or not cover.any():
        raise ValueError("Missing separate front assemblies")
    counts, switches = [], []
    names = list(index)
    for i, car in enumerate(cars):
        live = drive["pair"]["panel"]["surviving"](car, range(len(index)))
        if not live:
            raise ValueError("Missing live triangles")
        faces = np.array(sorted(live))
        current = [(local[i], mask, faces) for mask in (bar, cover)]
        counts.append(int(bar[np.unique(faces)].sum()))
        if i:
            for node, tri, distances, weights in lock["side_changes"](previous, current, 0, bar):
                switches.append(dict(sample=i, point=names[node], face=[names[j] for j in tri],
                                     plane_mm=distances, weights=weights))
        previous = current
    report = dict(rigDigest=digest, samples=len(cars), bar_nodes=int(bar.sum()),
                  max_bar_nodes_on_live_faces=max(counts), candidate_side_changes=switches)
    drawings = [(base, report)]
    if compare_rig is not None:
        files = paint["read"](rig / "files.json")
        other = prep["rig_digest"](compare_rig, files)
        for name in ["files.json", *files]:
            if not name.endswith(".rskin") and (rig / name).read_bytes() != (compare_rig / name).read_bytes():
                raise ValueError(f"Frozen replay requires identical geometry and physics, changed {name}")
        report["comparison"] = dict(rigDigest=other)
        drawings.append((compare_rig / "kit_midsize/kit_midsize", report["comparison"]))
    rows = [dict(frame=i, t=trace["data"][i]["t"], roof_fit_mm=anchors[i]["rms_m"]*1000,
                 damaged=car["retention"]["damaged"],
                 detached_kg=car["retention"]["outsideMainKg"]) for i in frames for car in [cars[i]]]
    camera = None
    inspection = path.with_name(path.name.removesuffix(".nodes.json") + ".inspection.json")
    if inspection.exists() and frames[-1] == len(cars)-1:
        camera = json.loads(inspection.read_text())[0]
        if camera["index"] != 0 or not camera["ready"] or not camera["paused"] or camera["t"] != rows[-1]["t"]:
            raise ValueError("Mismatched inspection camera")
    for model, target in drawings:
        metrics, steel = drawing(model, index, owners, local[frames], rows)
        target.update(metrics)
        target["front_hull"] = project(steel @ r[-1] + t[-1], camera) if camera else []
    return report


def drawing(base, index, owners, poses, samples):
    names = list(index)
    rows = [dict(sample, rearward_mm={}, steel_hits={}) for sample in samples]
    mesh, bindings = {}, {}
    for key, (part, mat) in zip(("cover", "grille", "steel"), paint["FRONT"]):
        v, f, b = paint["arch"]["arch"]["mesh"](base, part, mat, index, poses)
        mesh[key] = v, f
        bindings[key] = sorted({owners[names[j]] for weights, _ in b for j, *w in weights if any(w)})
        # Same 300 mm central swath of each part, first 30 mm from its leading edge.
        patch = (abs(v[0, :, 0]) < .15) & (v[0, :, 2] > v[0, :, 2].max()-.03)
        if not patch.any():
            raise ValueError("Missing central patch")
        for k, row in enumerate(rows):
            row["rearward_mm"][key] = float(np.median(v[0, patch, 2] - v[k, patch, 2])*1000)
    a, af = mesh["steel"]
    for key in ("cover", "grille"):
        v, f = mesh[key]
        for k, row in enumerate(rows):
            result = paint["overlap"]((a[k], v[k]), (af, f), (a[0], v[0]))
            row["steel_hits"][key] = result["hits"] if result else 0
    return dict(bindings=bindings, frames=rows), a[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--frames", default="0,19,21,24,28,42,132,148,330")
    parser.add_argument("--compare-rig", type=Path, help="Replay a second packed skin on the same poses")
    args = parser.parse_args()
    print(json.dumps(inspect(args.rig, args.trace, list(map(int, args.frames.split(","))), args.compare_rig), allow_nan=False))
