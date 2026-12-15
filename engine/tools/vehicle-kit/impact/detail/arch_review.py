"""Audit both front liners against painted fenders at recorded kit poses.

From engine/ with NumPy, after KIT_CONTINUOUS=1 KIT_NODE_TRACE=1 kit-review:
    python3 -I tools/vehicle-kit/impact/detail/arch_review.py RIG RUN corner50
    python3 -I tools/vehicle-kit/impact/detail/arch_review.py RIG RUN corner50 \
        --against NEW_RIG NEW_RUN --html out/arches.html

This tests the packed drawing before GPU clipping or tearing, not the collision
skin. A witness is a strict edge pierce in either direction. Rest separation
measures how far apart those same material points started, not penetration.
The offline viewer requires ffprobe. Keep the original kit-review videos.
Timing and format are verified, but a substituted movie cannot be detected.
"""
import argparse
import json
from pathlib import Path
import re
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
arch = runpy.run_path(str(HERE / "wheel_arch.py"))
prep, build = arch["prep"], arch["build"]
read = build["read"]


def repeat_ids(counts):
    """Each index repeated by count, alongside its zero-based repeat offset."""
    ends = counts.cumsum()
    rows = np.repeat(np.arange(len(counts)), counts)
    return rows, np.arange(len(rows)) - (ends-counts)[rows]


def candidates(a, b):
    """Conservative 2D grid over the largest axes, then exact 3D box overlap."""
    lower, upper = (a.min(1), b.min(1)), (a.max(1), b.max(1))
    lo = np.minimum(*(v.min(0) for v in lower))
    extent = np.maximum(*(v.max(0) for v in upper)) - lo
    axes = np.argsort(extent)[-2:]
    step = max(.022, extent.max()/128)

    def cells(low, high):
        start = np.floor((low-lo)[:, axes] / step).astype(int)
        spans = np.floor((high-lo)[:, axes] / step).astype(int) - start + 1
        rows, local = repeat_ids(spans.prod(1))
        x, y = np.divmod(local, spans[rows, 1])
        first = start[:, 0]*256 + start[:, 1]
        return rows, first[rows] + 256*x + y, start

    ia, ca, sa = cells(lower[0], upper[0])
    ib, cb, sb = cells(lower[1], upper[1])
    order = ca.argsort()
    ca, ia = ca[order], ia[order]
    start = ca.searchsorted(cb)
    count = ca.searchsorted(cb, side="right") - start
    # Emit each pair only from its first shared cell.
    rows, offset = repeat_ids(count)
    i, j = ia[start[rows]+offset], ib[rows]
    first = np.maximum(sa[i], sb[j])
    ok = (first[:, 0]*256 + first[:, 1] == cb[rows])
    for k in range(3):
        ok &= (lower[0][i, k] <= upper[1][j, k]) & (upper[0][i, k] >= lower[1][j, k])
    return i[ok], j[ok]


def piercings(points, faces, rest, reverse=False):
    """Vectorized panel_crossings.pierces. Only count each edge/face once."""
    edge = np.sort(np.concatenate([faces[0][:, [j, (j+1) % 3]] for j in range(3)]), axis=1)
    tri = np.tile(faces[1], (3, 1))
    p, q = points[0][edge].transpose(1, 0, 2)
    a, b, c = points[1][tri].transpose(1, 0, 2)
    d, x, y, s = q-p, b-a, c-a, p-a
    h, t = np.cross(d, y), np.cross(s, x)
    def dot(m, n):
        return np.einsum("ij,ij->i", m, n)

    det = dot(x, h)
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v, f = dot(s, h)/det, dot(d, t)/det, dot(y, t)/det
        ok = ((np.abs(det) >= 1e-12) & (np.minimum.reduce([u, v, 1-u-v]) > 1e-5)
              & (np.minimum(f, 1-f)*np.linalg.norm(d, axis=1) > 1e-5))
    ids = np.flatnonzero(ok)
    _, unique = np.unique(np.column_stack([edge[ids], tri[ids]]), axis=0, return_index=True)
    ids = ids[unique]
    xyz = p[ids] + f[ids, None]*d[ids]
    p, q = rest[0][edge[ids]].transpose(1, 0, 2)
    a, b, c = rest[1][tri[ids]].transpose(1, 0, 2)
    on_edge = p + f[ids, None]*(q-p)
    on_face = a + u[ids, None]*(b-a) + v[ids, None]*(c-a)
    distance = np.linalg.norm(on_edge-on_face, axis=1)*1000
    witness = None
    if len(ids):
        j = distance.argmax()
        k = ids[j]
        witness = dict(edge_owner="liner" if reverse else "paint", edge=edge[k].tolist(),
                       face=tri[k].tolist(), point_m=xyz[j].tolist(),
                       rest_edge_m=on_edge[j].tolist(), rest_face_m=on_face[j].tolist())
    return xyz, distance, witness


def measure(points, faces, rest):
    i, j = candidates(points[0][faces[0]], points[1][faces[1]])
    pair = faces[0][i], faces[1][j]
    x, d, a = piercings(points, pair, rest)
    y, e, b = piercings(points[::-1], pair[::-1], rest[::-1], True)
    distances = np.r_[d, e]
    witness = a if len(d) and (not len(e) or d.max() >= e.max()) else b
    row = dict(paint_edges=len(x), liner_edges=len(y), hits=len(distances),
               max_rest_mm=round(float(distances.max(initial=0)), 3), witness=witness)
    return row, np.vstack([x, y]), distances


def front_faces(liner, faces, front, rear, separate):
    mask = np.linalg.norm(liner-front, axis=1) < np.linalg.norm(liner-rear, axis=1)
    selected = mask[faces]
    if (not selected.any() or selected.all() != separate
            or np.any(selected.any(axis=1) != selected.all(axis=1))):
        raise ValueError("Unexpected front/rear liner split")
    return faces[selected.all(axis=1)]


def illustration(vertices, triangles, count):
    """Stable material points across all poses. Only the display is thinned."""
    ids = np.unique(triangles)
    if len(ids) > count:
        ids = np.random.default_rng(42).choice(ids, count, replace=False)
    return vertices[:, ids]


def geometry(rows, nodes, index, parts, side, name, layers):
    """Express each run in its own starting cabin axes, relative to the front hub at rest."""
    roof = [index[n + key] for n in ("bs10", "b63", "bs19", "bs20") for key in "lr"]
    anchors, rotations, translations = prep["cabin"](nodes, roof)
    center = nodes[0, [index[f"hub_f{side}_{p}"] for p in ("ai", "ao")]].mean(axis=0)

    def own(mesh):
        return {index[n] for n, *_ in parts.get("kit_midsize_"+mesh, {}).get("nodes", [])[1:]}

    def panel(mask, ids):
        return np.array([f for f in mask if all(j in ids for j in f)], dtype=int).reshape(-1, 3)

    liner, paint = own(name), own("fender_"+side.upper())
    out = []
    for i, (layer, row) in enumerate(zip(layers, rows)):
        def mm(points):
            at_rest = (np.asarray(points).reshape(-1, 3)-translations[i]) @ rotations[i].T
            return np.rint((at_rest-center)*1000).astype(int).tolist()

        mask = np.asarray(row["collisionFaces"]).reshape(-1, 3)
        out.append(dict(**{k: mm(v) for k, v in layer.items()},
                        linerFaces=mm(nodes[i, panel(mask, liner)]),
                        paintFaces=mm(nodes[i, panel(mask, paint)]),
                        roof_mm=round(anchors[i]["rms_m"]*1000, 2)))
    return dict(geometry=out, center=center.tolist())


def inspect(rig, folder, scene, frames, viewer=False):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", scene) or not frames or frames[0] != 0:
        raise ValueError("Expected a scenario name and frames starting at rest")
    files = read(rig / "files.json")
    parts = {k: v for f in files if f.endswith(".jbeam") for k, v in read(rig/f).items()}
    meshes = {row[0] for part in parts.values() for row in part.get("flexbodies", [])[1:]}
    digest = prep["rig_digest"](rig, files)
    index = build["scene_nodes"](rig)
    trace = read(folder / f"{scene}.nodes.json")
    settings = prep["validate"](scene, trace, read(folder / f"{scene}.trace.json"),
                                read(folder / f"{scene}.stats.json"), digest, len(index), True)
    nodes = np.asarray([prep["skin"]["positions"](trace["data"][f]["n"], len(index)) for f in frames])
    rest = [(x, z, -y) for _, part, *_ in parts["kit_midsize"]["slots"][1:]
            for _, x, y, z, *_ in parts[part]["nodes"][1:]]
    prep["skin"]["check_rest"](rest, nodes[0])
    base = rig / "kit_midsize/kit_midsize"
    report = dict(rigDigest=digest, scene=scene, query=trace["query"], settings=settings, sides={})
    for side in "lr":
        split = "wheel_liner_F" + side.upper()
        name = split if split in meshes else "wheel_well_" + side
        liner, lt, lb = arch["mesh"](base, name, "rubber", index, nodes)
        paint, pt, pb = arch["mesh"](base, "fender_" + side, "paint", index, nodes)
        front, rear = (nodes[0, index[f"hub_{end}{side}_ai"]] for end in "fr")
        lt = front_faces(liner[0], lt, front, rear, name == split)
        rows, layers = [], []
        if viewer:
            paint_sample = illustration(paint, pt, 1600)
            liner_sample = illustration(liner, lt, 950)
        for i, f in enumerate(frames):
            row, xyz, distances = measure((paint[i], liner[i]), (pt, lt), (paint[0], liner[0]))
            rows.append(dict(frame=f, ms=round(1000*trace["data"][f]["t"], 2), **row))
            if viewer:
                witness = row["witness"]
                layers.append(dict(paint=paint_sample[i], liner=liner_sample[i],
                                   hits=xyz[::max(1, (len(xyz)+319)//320)],
                                   peak=[xyz[distances.argmax()]] if witness else []))
            print(f"{scene} {side.upper()} f{f:02} paint {row['paint_edges']} liner {row['liner_edges']}"
                  f" max rest {row['max_rest_mm']:.2f} mm", flush=True)
        report["sides"][side] = dict(liner=name, frames=rows, liner_nodes=arch["influences"](index, lb, lt),
                                     paint_nodes=arch["influences"](index, pb, pt))
        if viewer:
            report["sides"][side].update(geometry(
                [trace["data"][f] for f in frames], nodes, index, parts, side, name, layers))
    return report


def compare(a, b, frames):
    if a["scene"] != b["scene"] or a["settings"] != b["settings"]:
        raise ValueError("Capture settings differ. Use the same crash, camera and solver options.")
    for side in "lr":
        for report in (a, b):
            rows = report["sides"][side]["frames"]
            if [r["frame"] for r in rows] != frames:
                raise ValueError("Expected matching frame numbers including rest")


def page(output, reports, folders):
    movie = runpy.run_path(str(HERE / "mirror_review.py"))["movie"]
    captures = [dict(**r, video=movie(folder / f'vehicle-lab-{r["scene"]}.mp4'))
                for r, folder in zip(reports, folders)]
    html = Path(__file__).with_suffix(".html").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html.replace("/*CAPTURES*/", build["compact"](captures).replace("<", r"\u003c")))
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("scene")
    parser.add_argument("--frames", help="Comma-separated frames. Rest (0) is always included.")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--against", nargs=2, type=Path, metavar=("NEW_RIG", "NEW_RUN"))
    parser.add_argument("--html", type=Path, help="Self-contained A/B page. Requires --against and all frames.")
    args = parser.parse_args()
    frames = sorted({0, *map(int, args.frames.split(","))}) if args.frames else list(range(49))
    if frames[0] < 0 or frames[-1] > 48:
        parser.error("Expected sample numbers 0–48")
    if args.html and (not args.against or args.frames):
        parser.error("--html requires --against and the full timeline")
    configs = [(args.rig, args.run)] + ([args.against] if args.against else [])
    reports = []
    for rig, folder in configs:
        print(rig, folder, flush=True)
        reports.append(inspect(rig, folder, args.scene, frames, bool(args.html)))
    if args.against:
        compare(*reports, frames)
    if args.html:
        page(args.html, reports, [folder for _, folder in configs])
    if args.json:
        args.json.write_text(build["compact"](reports if args.against else reports[0]))
