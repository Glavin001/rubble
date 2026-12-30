"""Compare the generated midsize's lamp mounts, trigger beams, drawn layers and optical failure.

python3 -I tools/vehicle-kit/lamp_strain.py out/rig out/review/frontal56.nodes.json --json

Use a Vehicle Lab recording with nodeTrace=1. Keep its matching .trace.json
beside the .nodes.json for mount failures. Without it, standalone node traces
may still supply row.lamps = (await __damageSnapshot()).units and row.s.
Absent snapshots mean unknown optical state. The renderer tests permanent
beam rest-length changes and failures. Neither instantaneous beam length nor
packed surface stretch measures that state. Drawn edges are evaluated before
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


def peaks(edges, rest, frames, threshold=None):
    """Engineering strain relative to rest. Each edge votes once across all samples."""
    lengths = [math.dist(rest[i], rest[j]) for i, j in edges]
    if not lengths or not all(math.isfinite(r) and r > 0 for r in lengths):
        raise ValueError("Empty or degenerate support")
    tensile = [0.] * len(edges)
    peak = (0., None, None)
    compressed = [0.] * len(edges)
    final = None
    for step, points in enumerate(frames):
        final = []
        for k, (a, b) in enumerate(edges):
            strain = math.dist(points[a], points[b]) / lengths[k] - 1
            if not math.isfinite(strain):
                raise ValueError(f"Invalid length at sample {step}")
            if strain > tensile[k]:
                tensile[k] = strain
                if strain > peak[0]:
                    peak = strain, step, [a, b]
            compressed[k] = max(compressed[k], -strain)
            final.append(abs(strain))
    if not final:
        raise ValueError("Expected at least one pose")
    rank = math.ceil(.95 * len(edges)) - 1
    result = dict(edges=len(edges), peak_tension=peak[0], peak_sample=peak[1],
                  peak_edge=peak[2], peak_compression=max(compressed),
                  p95_tension=sorted(tensile)[rank], p95_compression=sorted(compressed)[rank],
                  final_p95_abs=sorted(final)[rank])
    if threshold is not None:
        result["above_threshold"] = sum(v > threshold for v in tensile)
    return result


def surfaces(mesh, index, local, rest, frames, drawing, binding, min_mm, threshold):
    """Evaluate each material separately. The bezel includes both chrome and black trim."""
    packed = skin["hood_skin"](binding, index, mesh)
    if any(i not in local for weights, _ in packed for i, *_ in weights):
        raise ValueError(f"{mesh} follows nodes outside its housing")
    offset = 0
    result = []
    for material, pos, tris in view["primitives"](drawing, mesh):
        section = packed[offset:offset + len(pos)]

        def vertices(nodes):
            return [skin["vertex"](nodes, *v) for v in section]

        base = vertices(rest)
        if len(pos) != len(base) or not all(math.dist(p, q) < 1e-4 for p, q in zip(pos, base)):
            raise ValueError(f"{mesh} GLB and skin disagree at rest")
        edges = {tuple(sorted((a, b))) for t in tris for a, b in zip(t, (*t[1:], t[0]))}
        kept = sorted((a, b) for a, b in edges if (d := math.dist(base[a], base[b])) > 0 and d >= min_mm / 1000)
        # A narrow trim piece may have no edges above the selected gauge length.
        values = peaks(kept, base, map(vertices, frames), threshold) if kept else dict(edges=0)
        result.append(dict(material=material, vertices=len(pos), excluded_edges=len(edges)-len(kept), **values))
        offset += len(pos)
    if offset != len(packed):
        raise ValueError(f"{mesh} GLB and skin vertex counts disagree")
    return result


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

    nodes = {index[n] for n in local}
    layers = {}
    for mesh, _, _, props in part["flexbodies"][1:]:
        group = props.get("deformGroup")
        if group not in (None, name):
            raise ValueError(f"{mesh} assigned to unrelated damage group {group}")
        sections = surfaces(mesh, index, nodes, rest, frames, drawing, binding, min_mm,
                            threshold if mesh == name + "_lens" else None)
        layers[mesh] = dict(group=group, sections=sections)
    lens, = layers[name + "_lens"]["sections"]
    if not lens["edges"]:
        raise ValueError(f"No {name} lens edges above {min_mm} mm")
    final = rows[-1].get("s", {})
    car = final.get("car", final)
    mounts = car.get("retention", {}).get("damaged")
    return dict(name=name, threshold=threshold, housing=support, lens=lens, layers=layers,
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


def check_v9(result):
    """The kit_bumper V9 limit applied to sampled edges before fragment discard."""
    if result["samples"] < 2 or result["min_lens_edge_mm"] != 0.1:
        raise ValueError("V9 requires at least one moving sample and a 0.1 mm gauge")
    for lamp in result["lamps"]:
        for mesh, layer in lamp["layers"].items():
            for part in layer["sections"]:
                label = f"{mesh} {part['material']}"
                if not part["edges"]:
                    raise ValueError(f"V9 has no measurable edges on {label}")
                ratio = 1 + part["peak_tension"]
                if ratio > 1.6:
                    raise ValueError(f"V9 stretch {ratio:.3f} exceeds 1.6 on {label}, "
                                     f"sample {part['peak_sample']}, edge {part['peak_edge']}")


def summary(result):
    print(f"{result['samples']} pose samples. Drawn edges at least {result['min_lens_edge_mm']:g} mm.")
    print("Surface stretch is a drawing diagnostic. Only observed damage snapshots report optical failure.")
    for lamp in result["lamps"]:
        h, l, s = lamp["housing"], lamp["lens"], lamp["snapshots"]
        peak = f" on {h['peak_edge']} at sample {h['peak_sample']}" if h["peak_edge"] else ""
        print(lamp["name"], f"peak live trigger beam extension {h['peak_tension']:.2%}{peak}")
        mounts = lamp["failed_mount_links"]
        if mounts is None:
            print("  Mount state unknown. No matched retention data.")
        else:
            failed = [f"{m['name']} ({m['broken']}/{m['total']})" for m in mounts]
            print("  Failed mount links", ", ".join(failed) or "none")
        print(f"  Peak lens extension p95 {l['p95_tension']:.2%}, "
              f"{l['above_threshold']}/{l['edges']} edges exceeded {lamp['threshold']:.2%}")
        for mesh, layer in lamp["layers"].items():
            for section in layer["sections"]:
                label = f"{mesh} {section['material']} ({section['vertices']} vertices)"
                if section["edges"]:
                    print(f"  {label} p95 peak stretch {section['p95_tension']:.2%}, "
                          f"maximum {section['peak_tension']:.2%} at sample {section['peak_sample']}, "
                          f"p95 peak compression {section['p95_compression']:.2%}, "
                          f"final absolute strain {section['final_p95_abs']:.2%}")
                else:
                    print(f"  {label} too short to measure")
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
    gauge = parser.add_mutually_exclusive_group()
    gauge.add_argument("--min-mm", type=float, default=2.)
    gauge.add_argument("--v9", action="store_true",
                       help="Fail on a sampled edge at least 0.1 mm long stretching past 1.6 times rest")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        data = report(args.rig, recording(args.trace), .1 if args.v9 else args.min_mm)
        if args.json:
            print(json.dumps(data, allow_nan=False, indent=2))
        else:
            summary(data)
        if args.v9:
            check_v9(data)
    except (KeyError, ValueError, OSError, struct.error) as e:
        parser.error(str(e))
