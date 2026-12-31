"""Locate visible-mesh crossings behind the front left wheel on saved kit poses.

Run after prepare.py and capture.cjs with NumPy installed. Example from engine/

    python3 tools/vehicle-kit/impact/detail/wheel_arch.py RIG COLLECTCC WORK corner50 --sample 16

For ordinary contact, pass the matching LIVEFACES recording and --ordinary.
Use the JSON for triangle IDs and the self-contained HTML for visual review.
This evaluates the packed binding before GPU tear/discard/lighting.
A crossing only establishes a geometric intersection in the drawing.
"""
import argparse
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
prep = runpy.run_path(str(HERE / "prepare.py"))
panels = runpy.run_path(str(HERE.parents[1] / "panel_crossings.py"))
build = runpy.run_path(str(HERE / "build.py"))


def crossings(liner, paint):
    """Strict edge-to-triangle interior hits. The denser mesh supplies the edges.

    One direction is sufficient for positive witnesses, but can miss a triangle
    passing entirely between sampled edges. Use the same 10 µm endpoint
    exclusion as panel_crossings.py. This is not an absence-of-contact test.
    """
    lp, lf = liner
    pp, pf = paint
    edges = np.unique(np.sort(np.concatenate([pf[:, [i, (i + 1) % 3]]
                                              for i in range(3)]), axis=1), axis=0)
    lo, hi = pp[edges].min(axis=1), pp[edges].max(axis=1)
    # Drop edges outside the liner bounds before per-triangle AABB queries.
    candidates = np.all((lo <= lp.max(axis=0)) & (hi >= lp.min(axis=0)), axis=1)
    edges, lo, hi = edges[candidates], lo[candidates], hi[candidates]
    hits = []
    for i, (lower, upper) in enumerate(zip(lp[lf].min(axis=1), lp[lf].max(axis=1))):
        mask = ((lo[:, 0] <= upper[0]) & (hi[:, 0] >= lower[0])
                & (lo[:, 1] <= upper[1]) & (hi[:, 1] >= lower[1])
                & (lo[:, 2] <= upper[2]) & (hi[:, 2] >= lower[2]))
        for edge in edges[mask]:
            hit = panels["pierces"](*pp[edge], *lp[lf[i]])
            if hit:
                hits.append(dict(edge=edge.tolist(), face=lf[i].tolist(), **hit))
    return hits


def rest_distance(hit, liner, paint):
    """Distance in metres at rest between the material points that now coincide."""
    a, b = paint[hit["edge"]]
    on_edge = a + hit["edge_fraction"] * (b - a)
    on_face = hit["barycentrics"] @ liner[hit["face"]]
    return float(np.linalg.norm(on_edge - on_face))


def mesh(base, name, material, index, nodes):
    """Select the specified primitive in skin order, including gaps for earlier materials."""
    skin = prep["skin"]["hood_skin"](base.with_suffix(".rskin"), index, name)
    start, selected = 0, []
    for mat, points, faces in prep["view"]["primitives"](base.with_suffix(".glb"), name):
        if mat == material:
            binding = skin[start:start + len(points)]
            selected.append((prep["draw"](nodes, binding), np.array(faces), binding))
        start += len(points)
    if start != len(skin) or len(selected) != 1:
        raise ValueError(f"Expected one packed {material} primitive on {name}")
    pos, triangles, binding = selected[0]
    if not np.isfinite(pos).all():
        raise ValueError(f"Invalid packed position on {name}")
    return pos, triangles, binding


def influences(index, binding, triangles):
    """Include tangent and normal dependencies, even if position weights are zero."""
    used = {i for j in np.unique(triangles) for i, a, u, v in binding[j][0] if a or u or v}
    return sorted(name for name, i in index.items() if i in used)


def hub_supports(parts):
    """Count explicit push-only connections in either direction across all installed parts."""
    main, = (p for p in parts.values() if p.get("slotType") == "main")
    installed = [parts[part] for _, part, *_ in main["slots"][1:]]
    hub = {name for p in installed for name, *_ in p["nodes"][1:] if name.startswith("hub_fl_")}
    if not hub:
        raise ValueError("Missing front left hub")
    return [[a, b] for p in installed for a, b, props in p["beams"][1:]
            if ((a in hub) != (b in hub)) and props["beamType"] == "|SUPPORT"]


def camera(path, nodes, layers):
    pose = build["read"](path.with_suffix(".json"))
    vp = np.array(pose["vp"]).reshape(4, 4)
    width, height = pose["size"]

    def project(xyz):
        q = np.asarray(xyz).reshape(-1, 3)
        clip = q @ vp[:3] + vp[3]
        if not np.isfinite(clip).all() or np.any(clip[:, 3] <= 0):
            raise ValueError("Invalid camera projection")
        return clip[:, :2] / clip[:, 3:] * [width / 2, -height / 2] + [width / 2, height / 2]

    if not np.allclose(project(nodes), np.array(pose["proj"][:len(nodes)])[:, :2], atol=.02, rtol=0):
        raise ValueError(f"Stale camera pose for {path}")
    return dict(size=[width, height], image=build["uri"](path.with_suffix(".jpg"), "image/jpeg"),
                layers={k: project(v).round(2).tolist() for k, v in layers.items()})


def inspect(rig, run, work, scene, sample, continuous):
    files = build["read"](rig / "files.json")
    digest = prep["rig_digest"](rig, files)
    supports = hub_supports({k: v for f in files if f.endswith(".jbeam")
                             for k, v in build["read"](rig / f).items()})
    index = build["scene_nodes"](rig)
    trace = build["read"](run / f"{scene}.nodes.json")
    prep["validate"](scene, trace, build["read"](run / f"{scene}.trace.json"),
                     build["read"](run / f"{scene}.stats.json"), digest, len(index), continuous)
    nodes = np.array([prep["skin"]["positions"](trace["data"][i]["n"], len(index)) for i in (0, sample)])
    base = rig / "kit_midsize/kit_midsize"
    liner, lt, lb = mesh(base, "wheel_well_l", "rubber", index, nodes)
    paint, pt, pb = mesh(base, "fender_l", "paint", index, nodes)
    # Both wheel openings share one rubber mesh. Identify the front by
    # nearest axle at rest. The rear edge of the front opening remains included.
    front, rear = (nodes[0, index[f"hub_{end}l_ai"]] for end in ("f", "r"))
    mask = np.linalg.norm(liner[0] - front, axis=1) < np.linalg.norm(liner[0] - rear, axis=1)
    if not mask.any() or mask.all() or np.any(mask[lt].any(axis=1) != mask[lt].all(axis=1)):
        raise ValueError("Could not isolate the front liner")
    lt = lt[mask[lt].all(axis=1)]
    rest, current = [crossings((liner[i], lt), (paint[i], pt)) for i in (0, 1)]
    for hit in current:
        hit["initial_distance_m"] = rest_distance(hit, liner[0], paint[0])
    layers = dict(liner=liner[1, mask], paint=paint[1], hits=[h["point_m"] for h in current])
    folder = work / scene / ("collectcc" if continuous else "livefaces")
    views = {}
    for angle in ["side", "high"]:
        path = folder / f"{angle}{sample:02}"
        if angle == "side" or path.with_suffix(".json").exists():
            views[angle] = camera(path, nodes[1], layers)
    report = dict(rigDigest=digest, query=trace["query"], sample=sample, time=trace["data"][sample]["t"],
                  rest=rest, current=current, hub_supports=supports, liner_nodes=influences(index, lb, lt),
                  fender_nodes=influences(index, pb, pt))
    return report, views


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rig", "run", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("scene", choices=tuple(build["KEY"]))
    parser.add_argument("--ordinary", action="store_true")
    parser.add_argument("--sample", type=int, choices=range(1, 49), default=16)
    args = parser.parse_args()
    report, views = inspect(args.rig, args.run, args.work, args.scene, args.sample, not args.ordinary)
    summary = dict(scene=args.scene, ms=round(report["time"] * 1000), rest=len(report["rest"]),
                   hits=len(report["current"]), mode="ordinary" if args.ordinary else "continuous")
    liner, fender = set(report["liner_nodes"]), set(report["fender_nodes"])
    summary.update(supports=len(report["hub_supports"]), liner=len(liner), fender=len(fender), shared=len(liner & fender))
    distances = [1000 * h["initial_distance_m"] for h in report["current"]]
    if distances:
        summary.update(min_mm=round(min(distances)), max_mm=round(max(distances)))
    out = args.work / f'{args.scene}-{summary["mode"]}-{args.sample}-arch'
    out.with_suffix(".json").write_text(build["compact"](report))
    page = Path(__file__).with_suffix(".html").read_text()
    out.with_suffix(".html").write_text(page.replace("__EVIDENCE__", build["compact"](dict(**summary, views=views))))
    print(summary, out.with_suffix(".html"))
