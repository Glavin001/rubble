"""Build a self-contained diagnostic for the generated midsize centre hood.

Run after kit-review.sh with KIT_NODE_TRACE=1. Supply matched exports and
frontal56.nodes.json files. The first pair is the default display.

    python3 -I tools/vehicle-lab/kit-hood-view.py out/hood.html \
        --case Trial out/rig out/review/frontal56.nodes.json --impact-ms 64.3 \
        --case Previous out/old out/before/frontal56.nodes.json

Projects the exported internal network and triangle topology on recorded
nodes. Uses recorded sheet failures when available. Outer vertices follow the packed
binding. Zoom and highlights are diagnostics, independent of game shading.
"""
import argparse
import base64
import json
import math
from pathlib import Path
import runpy
import struct

hood = runpy.run_path(str(Path(__file__).with_name("kit-hood.py")))


def cabin_transform(rest, live):
    """Map live points into the original vehicle axes using paired roof landmarks.

    The first four points are forward. Each pair is left then right. Register
    both poses so that the original roof slope isn't mistaken for pitch.
    """
    def mean(vectors):
        return tuple(sum(axis)/len(axis) for axis in zip(*vectors))

    def sub(a, b):
        return tuple(x-y for x, y in zip(a, b))

    def unit(v):
        d = math.hypot(*v)
        if not math.isfinite(d) or d < 1e-6:
            raise ValueError("Degenerate cabin reference")
        return tuple(x/d for x in v)

    def axes(points):
        if len(points) != 8:
            raise ValueError("Expected four pairs of cabin landmarks")
        front = unit(sub(mean(points[:4]), mean(points[4:])))
        left = unit(sub(mean(points[::2]), mean(points[1::2])))
        up = unit(hood["cross"](front, left))
        return hood["cross"](up, front), up, front

    a, b = mean(rest), mean(live)
    source, dest = axes(live), axes(rest)
    rotation = [[sum(x*y for x, y in zip(col, row)) for col in zip(*source)]
                for row in zip(*dest)]

    def project(p):
        v = sub(p, b)
        return tuple(offset + sum(x*y for x, y in zip(row, v))
                     for offset, row in zip(a, rotation))

    rms = math.sqrt(sum(math.dist(project(p), q)**2 for p, q in zip(live, rest))/8)
    return project, rms


def primitives(path, name):
    """Read tightly packed kit primitives in skin order, with local indices."""
    with path.open("rb") as f:
        magic, version, _, size, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON"):
            raise ValueError("Expected a binary glTF 2.0 export")
        doc = json.loads(f.read(size))
        if f.read(8)[4:] != b"BIN\0":
            raise ValueError("Missing GLB buffer")
        start = f.tell()

        def read(i, fmt, component, shape):
            a = doc["accessors"][i]
            b = doc["bufferViews"][a["bufferView"]]
            if (a["componentType"] != component or a["type"] != shape or
                    "byteStride" in b or "sparse" in a or b["buffer"] != 0):
                raise ValueError(f"Unexpected {name} vertex layout")
            f.seek(start + b.get("byteOffset", 0) + a.get("byteOffset", 0))
            return f.read(a["count"] * struct.calcsize(fmt))

        mesh, = (m for m in doc["meshes"] if m["name"] == name)
        result = []
        for part in mesh["primitives"]:
            pos = list(struct.iter_unpack("<fff", read(part["attributes"]["POSITION"], "<fff", 5126, "VEC3")))
            tris = list(struct.iter_unpack("<III", read(part["indices"], "<I", 5125, "SCALAR")))
            if not tris or max(map(max, tris)) >= len(pos) or len(pos) > 65535:
                raise ValueError(f"Unexpected {name} topology")
            material = doc["materials"][part["material"]]["name"] if "material" in part else None
            result.append((material, pos, tris))
        return result


def geometry(path, name="hood_outer_c"):
    (_, pos, tris), = primitives(path, name)
    return pos, tris


def centre_strip(pos, tris):
    """Walk the actual top sheet edges along the original centre seam."""
    links = {}
    for t in tris:
        for a, b in zip(t, (*t[1:], t[0])):
            if pos[a][0] == pos[b][0] == 0 and pos[a][2] != pos[b][2]:
                if pos[a][2] < pos[b][2]:
                    a, b = b, a
                if links.setdefault(a, b) != b:
                    raise ValueError("Ambiguous centre seam")
    if not links:
        raise ValueError("No centre seam")
    strip = [max(links, key=lambda i: pos[i][2])]
    while strip[-1] in links:
        strip.append(links[strip[-1]])
    if pos[strip[-1]][2] > 0:
        raise ValueError("Incomplete centre seam")
    return strip


def turn(points):
    """Change in direction in the YZ projection, straight = 0 degrees."""
    a, b, c = points
    u, v = (tuple(q[k] - p[k] for k in (1, 2)) for p, q in ((a, b), (b, c)))
    if not math.hypot(*u) or not math.hypot(*v):
        raise ValueError("Collapsed segment")
    return math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), u[0]*v[0]+u[1]*v[1]))


def encode(blob):
    return base64.b64encode(blob).decode("ascii")


def sheet_mask(sheet, local, beams, faces):
    """Map recorded node names to this export, without assuming beam array order."""
    if sheet["links"] != len(beams) or sheet["faces"] != len(faces):
        raise ValueError("Sheet topology differs from the recording")

    def indices(ids, rows):
        index = {tuple(sorted(row)): i for i, row in enumerate(rows)}
        try:
            return sorted(index[tuple(sorted(local[n] for n in names))] for names in ids)
        except KeyError as e:
            raise ValueError("Sheet support absent from this export") from e

    return dict(broken=indices((row[:2] for row in sheet["broken"]), beams),
                unsupported=indices(sheet["unsupported"], faces))


def build(label, root, trace, selected, photos=None, cabin=False):
    files = json.loads((root / "files.json").read_text())

    def one(ext):
        path, = (root / f for f in files if f.endswith(ext) and not f.endswith(".lite" + ext))
        return path

    parts = {k: v for f in files if f.endswith(".jbeam")
             for k, v in json.loads((root / f).read_text()).items()}
    main, = (v for v in parts.values() if v.get("slotType") == "main")
    rest = {name: (x, z, -y) for _, part, *_ in main["slots"][1:]
            for name, x, y, z, *_ in parts[part]["nodes"][1:]}
    index = {n: i for i, n in enumerate(rest)}
    piece = parts["kit_midsize_hood"]
    local = {n[0]: i for i, n in enumerate(piece["nodes"][1:])}
    gauges = [local[n] for n in hood["GAUGES"]]
    beams = [[local[a], local[b]] for a, b, *_ in piece["beams"][1:] if a in local and b in local]
    faces = [[local[n] for n in t[:3]] for t in piece["triangles"][1:]]
    # The physical line extends beyond the first gauge along a triangle
    # median to the edge shared by the two leading lip samples.
    lip = [local["hds2l"], local["hds2r"]]
    if not any(set(face) == {*lip, gauges[0]} for face in faces):
        raise ValueError("No centre lip triangle in this export")
    skin = hood["hood_skin"](one(".rskin"), index)
    pos, tris = geometry(one(".glb"))
    base = list(rest.values())
    if len(pos) != len(skin) or any(math.dist(p, hood["vertex"](base, *s)) > 1e-4
                                   for p, s in zip(pos, skin)):
        raise ValueError("GLB and skin disagree at rest")
    strip = centre_strip(pos, tris)
    anchors = [min(strip, key=lambda i: abs(pos[i][2] - rest[n][2])) for n in hood["GAUGES"]]
    rows = json.loads(trace.read_text())["data"]
    hood["check_rest"](base, hood["positions"](rows[0]["n"], len(base)))
    if cabin:
        roof = [index[key + side] for key in ("bs10", "b63", "bs19", "bs20") for side in "lr"]
    frames = []
    for i in selected:
        live = hood["positions"](rows[i]["n"], len(base))
        if cabin:
            project, rms = cabin_transform([base[j] for j in roof], [live[j] for j in roof])
            live = [project(p) for p in live]
        origin = live[index[hood["GAUGES"][-1]]]

        def mm(p):
            return tuple((x-y)*1000 for x, y in zip(p, origin))

        points = [mm(live[index[n]]) for n in local]
        paint = [mm(hood["vertex"](live, *s)) for s in skin]
        g = [points[j] for j in gauges]
        q = [paint[j] for j in anchors]
        # Display only, in 0.1 mm units. Measurements precede quantisation.
        buf = b"".join(struct.pack("<hhh", *(round(x*10) for x in p)) for p in paint)
        metrics = dict(nodeTurn=turn(g[:3]), paintTurn=turn(q[:3]),
                       nodeBow=hood["bow"](g), paintBow=hood["bow"](q),
                       crest=max(g[1][1], g[2][1]), paintCrest=max(paint[j][1] for j in strip))
        edge = [(a+b)/2 for a, b in zip(*(points[j] for j in lip))]
        frame = dict(i=i, points=points, paint=encode(buf), edge=edge,
                     gap=math.dist(edge, paint[strip[0]]), **metrics)
        if cabin:
            frame.update(roofRms=rms*1000, rear=[x*1000 for x in origin])
        if rows[i].get("sheet"):
            frame.update(sheet_mask(rows[i]["sheet"], local, beams, faces))
        if photos:
            frame["photo"] = encode(Path(photos.format(i=i)).read_bytes())
        frames.append(frame)
    return dict(label=label, names=list(local), contact=[n[4]["collision"] for n in piece["nodes"][1:]],
                beams=beams, faces=faces, gauges=gauges, strip=strip, anchors=anchors,
                triangles=encode(b"".join(struct.pack("<HHH", *t) for t in tris)),
                frames=frames, count=len(pos))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", nargs=3, action="append", required=True, metavar=("LABEL", "RIG", "TRACE"))
    parser.add_argument("--photos", action="append", help="One JPEG pattern per case, e.g. nose{i}.jpg")
    parser.add_argument("--frames", default="0,4,6,8,12,16,48")
    parser.add_argument("--impact-ms", type=float, help="Nominal contact time from launch, at 60 fps")
    parser.add_argument("--cabin", action="store_true", help="Remove cabin rotation using eight roof landmarks")
    args = parser.parse_args()
    ids = sorted(set(map(int, args.frames.split(","))))
    if args.cabin and len(args.case) == 1 and 0 not in ids:
        ids.insert(0, 0)
    if min(ids) < 0 or (args.photos and len(args.photos) != len(args.case)):
        parser.error("Expected nonnegative frames and matching photo patterns")
    cases = [build(label, Path(root), Path(trace), ids, args.photos[i] if args.photos else None, args.cabin)
             for i, (label, root, trace) in enumerate(args.case)]
    template = Path(__file__).with_suffix(".html").read_text()
    payload = json.dumps(dict(cases=cases, impact=args.impact_ms, cabin=args.cabin), allow_nan=False,
                         separators=(",", ":")).replace("<", r"\u003c")
    args.out.write_text(template.replace("/*DATA*/", payload))
