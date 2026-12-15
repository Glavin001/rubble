"""Compare the generated midsize's headlamp supports, lens skin and optical failure.

python3 -I tools/vehicle-kit/lamp_strain.py out/rig out/review/frontal56.nodes.json --json

Use a Vehicle Lab recording with nodeTrace=1. Keep its matching .trace.json
beside the .nodes.json for mount failures. Without it, standalone node traces
may still supply row.lamps = (await __damageSnapshot()).units and row.s.
Absent snapshots mean unknown optical state. The renderer tests permanent
beam rest-length changes and failures. Neither instantaneous beam length nor
packed lens stretch measures that state. Lens edges are evaluated before
fragment discard and may include geometry no longer visible.
"""
import argparse
import json
import math
from pathlib import Path
import runpy
import struct

view = runpy.run_path(str(Path(__file__).resolve().parents[1] / "vehicle-lab/kit-hood-view.py"))
skin = view["hood"]


def recording(path):
    """kit-review records mounts in the video trace, which omits the rest pose."""
    trace = json.loads(path.read_text())
    suffix = ".nodes.json"
    sibling = path.with_name(path.name.removesuffix(suffix) + ".trace.json")
    if not path.name.endswith(suffix) or not sibling.is_file():
        return trace
    video = json.loads(sibling.read_text())
    poses, frames = trace["data"], video["frames"]
    if (not frames or len(poses) != len(frames) + 1 or poses[0]["t"] != 0
            or any(not trace.get(k) or trace[k] != video.get(k) for k in ("query", "rigDigest"))):
        raise ValueError("Mismatched lamp recording and node trace")
    for i, (pose, frame) in enumerate(zip(poses[1:], frames)):
        if frame["frame"] != i or not math.isclose(pose["t"], frame["t"], abs_tol=1e-6):
            raise ValueError(f"Mismatched lamp sample at video frame {i}")
        damage = frame.get("damage")
        if damage:
            lamps = [u for u in damage["units"] if u["kind"] == "lamp"]
            if damage.get("issues") or lamps != pose.setdefault("lamps", lamps):
                raise ValueError(f"Inconsistent lamp snapshot at video frame {i}")
        pose["s"] = dict(retention=frame["retention"], parts=pose.get("lamps", []))
    return trace


def peaks(edges, rest, frames, threshold):
    """Engineering strain relative to rest. Each edge votes once across all samples."""
    lengths = [math.dist(rest[i], rest[j]) for i, j in edges]
    if not lengths or not all(math.isfinite(r) and r > 0 for r in lengths):
        raise ValueError("Empty or degenerate support")
    tensile = [0.] * len(edges)
    peak = (0., None, None)
    compression = 0.
    for step, points in enumerate(frames):
        for k, (a, b) in enumerate(edges):
            strain = math.dist(points[a], points[b]) / lengths[k] - 1
            if not math.isfinite(strain):
                raise ValueError(f"Invalid length at sample {step}")
            if strain > tensile[k]:
                tensile[k] = strain
                if strain > peak[0]:
                    peak = strain, step, [a, b]
            compression = max(compression, -strain)
    return dict(edges=len(edges), peak_tension=peak[0], peak_sample=peak[1],
                peak_edge=peak[2], peak_compression=compression,
                p95_tension=sorted(tensile)[math.ceil(.95 * len(edges)) - 1],
                above_threshold=sum(v > threshold for v in tensile))


def observations(rows, name, threshold, count):
    snapshots = []
    for i, row in enumerate(rows):
        for u in row.get("lamps", []):
            if u["name"] != name:
                continue
            if not math.isclose(threshold, u["threshold"], rel_tol=1e-6) or len(u["triggers"]) != count:
                raise ValueError(f"{name} damage group disagrees with export at sample {i}")
            snapshots.append(dict(sample=i, rest_change=u["strain"], active=u["active"],
                                  broken=u["broken"], discarded=u["discarded"], dark=u["dark"]))
    return snapshots


def lamp(name, part, index, rest, frames, rows, drawing, binding, min_mm):
    local = {n[0] for n in part["nodes"][1:]}
    beams = [(a, b, props) for a, b, props in part["beams"][1:] if a in local and b in local]
    watched = [(a, b, p) for a, b, p in beams if p.get("deformGroup") == name]
    if not watched:
        raise ValueError(f"No local trigger beams for {name}")
    threshold, = {p["deformationTriggerRatio"] for _, _, p in watched}
    edges = [(index[a], index[b]) for a, b, _ in watched]
    support = peaks(edges, rest, frames, threshold)
    if support["peak_edge"]:
        names = {i: n for n, i in index.items()}
        support["peak_edge"] = [names[i] for i in support["peak_edge"]]

    mesh = name + "_lens"
    pos, tris = view["geometry"](drawing, mesh)
    packed = skin["hood_skin"](binding, index, mesh)

    def vertices(nodes):
        return [skin["vertex"](nodes, *v) for v in packed]

    base = vertices(rest)
    if len(pos) != len(base) or not all(math.dist(p, q) < 1e-4 for p, q in zip(pos, base)):
        raise ValueError(f"{mesh} GLB and skin disagree at rest")
    all_edges = {tuple(sorted((a, b))) for t in tris for a, b in zip(t, (*t[1:], t[0]))}
    # Exclude very short edges across the lens wall from the surface comparison.
    kept = sorted((a, b) for a, b in all_edges if math.dist(base[a], base[b]) > min_mm / 1000)
    lens = peaks(kept, base, map(vertices, frames), threshold)
    lens["excluded_edges"] = len(all_edges) - len(kept)
    final = rows[-1].get("s", {})
    car = final.get("car", final)
    mounts = car.get("retention", {}).get("damaged")
    return dict(name=name, threshold=threshold, housing=support, lens=lens,
                internal_beams=len(beams),
                breakable_internal=sum(p.get("beamStrength", "FLT_MAX") != "FLT_MAX" for _, _, p in beams),
                final_unit=next((p for p in car.get("parts", []) if p["name"] == name), None),
                failed_mount_links=None if mounts is None else
                [m for m in mounts if m["name"].startswith(name + "_")],
                snapshots=observations(rows, name, threshold, len(watched)))


def report(root, trace, min_mm=2.):
    rows = trace["data"]
    if not rows or not math.isfinite(min_mm) or min_mm < 0:
        raise ValueError("Expected a nonempty trace and a nonnegative minimum edge length")
    files = json.loads((root / "files.json").read_text())

    def one(ext):
        path, = (root / f for f in files if f.endswith(ext) and not f.endswith(".lite" + ext))
        return path

    parts = {k: v for f in files if f.endswith(".jbeam")
             for k, v in json.loads((root / f).read_text()).items()}
    main, = (v for v in parts.values() if v.get("slotType") == "main")
    rest = {name: (x, z, -y) for _, part, *_ in main["slots"][1:]
            for name, x, y, z, *_ in parts[part]["nodes"][1:]}
    index = {name: j for j, name in enumerate(rest)}
    frames = [skin["positions"](r["n"], len(index)) for r in rows]
    skin["check_rest"](list(rest.values()), frames[0])
    lamps = [lamp(name, parts["kit_midsize_" + name], index, list(rest.values()), frames,
                  rows, one(".glb"), one(".rskin"), min_mm) for name in ("headlamp_l", "headlamp_r")]
    return dict(samples=len(rows), min_lens_edge_mm=min_mm, strain_units="fraction", lamps=lamps)


def summary(result):
    print(f"{result['samples']} pose samples. Lens edges longer than {result['min_lens_edge_mm']:g} mm.")
    print("Lens stretch is a drawing diagnostic. Only observed damage snapshots report optical failure.")
    for lamp in result["lamps"]:
        h, l, s = lamp["housing"], lamp["lens"], lamp["snapshots"]
        peak = f" on {h['peak_edge']} at sample {h['peak_sample']}" if h["peak_edge"] else ""
        print(lamp["name"], f"peak live housing extension {h['peak_tension']:.2%}{peak}")
        mounts = lamp["failed_mount_links"]
        if mounts is None:
            print("  Mount state unknown. No matched retention data.")
        else:
            failed = [f"{m['name']} ({m['broken']}/{m['total']})" for m in mounts]
            print("  Failed mount links", ", ".join(failed) or "none")
        print(f"  Peak lens extension p95 {l['p95_tension']:.2%}, "
              f"{l['above_threshold']}/{l['edges']} edges exceeded {lamp['threshold']:.2%}")
        if s:
            print(f"  {len(s)} snapshots, peak rest change {max(x['rest_change'] for x in s):.2%}, "
                  f"sample {s[-1]['sample']} broken={s[-1]['broken']} "
                  f"discarded={s[-1]['discarded']} dark={s[-1]['dark']}")
        else:
            print("  Optical state unknown. No damage snapshots.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rig", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--min-mm", type=float, default=2.)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        data = report(args.rig, recording(args.trace), args.min_mm)
        if args.json:
            print(json.dumps(data, allow_nan=False, indent=2))
        else:
            summary(data)
    except (KeyError, ValueError, OSError, struct.error) as e:
        parser.error(str(e))
