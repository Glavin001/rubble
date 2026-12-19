"""Measure flat mass-frame panels against a selected rest-pose kit drawing.

From engine, using a Python with NumPy and Pillow:
python -I tools/vehicle-kit/lump_fit.py out/front/rig --out out/front/powertrain

Every aligned panel is sampled normal to its face. The first visible surface
on that ray may be different hardware in the same mesh. A ray with no mesh
behind it is counted separately, never assigned zero depth error. These are
rest-pose graphics measurements, not evidence that the car collided.
"""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np
from PIL import Image, ImageDraw, ImageFont

primitives = runpy.run_path(str(Path(__file__).resolve().parents[1] / "vehicle-lab/kit-hood-view.py"))["primitives"]
# Depth axis, outward sign, horizontal axis, horizontal sign, vertical axis.
VIEWS = {"Left": (0, 1, 2, -1, 1), "Right": (0, -1, 2, 1, 1),
         "Front": (2, 1, 0, 1, 1), "Rear": (2, -1, 0, -1, 1),
         "Top": (1, 1, 0, -1, 2), "Bottom": (1, -1, 0, 1, 2)}
KEY = [(0, "#112133", "Empty"), (1, "#4263b1", "Mesh only"), (2, "#a65ea4", "Panel only"),
       (3, "#63dbc2", "Within 10 mm"), (4, "#9bd7ff", "Mesh ahead"),
       (5, "#e7bd5d", "Panel ahead 10-50 mm"), (6, "#ed7658", "Panel ahead >50 mm")]


def geometry(root, part, mesh):
    p = root / "kit_midsize"
    key = "kit_midsize_" + part
    body = json.loads((p / (key + ".jbeam")).read_text())[key]
    if not any(row[0] == mesh for row in body["flexbodies"][1:] if isinstance(row, list)):
        raise ValueError(f"{mesh} does not belong to {part}")
    xyz = {name: (x, z, -y) for name, x, y, z, *_ in body["nodes"][1:]}
    faces = [[xyz[s] for s in t[:3]] for t in body.get("triangles", [])[1:] if isinstance(t, list)]
    draw = [np.asarray(pos)[tris] for _, pos, tris in primitives(p / "kit_midsize.glb", mesh)]
    return (1000 * np.asarray(faces).reshape(-1, 3, 3), 1000 * np.concatenate(draw),
            1000 * np.asarray(list(xyz.values())))


def depth(triangles, xs, ys):
    """Orthographic z buffer at pixel centres. Missing points retain -inf."""
    result = np.full((len(ys), len(xs)), -np.inf)
    for a, b, c in triangles:
        x, y, z = a
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-9:
            continue
        i, j = np.searchsorted(xs, (min(x, b[0], c[0]), max(x, b[0], c[0])), side="left")
        k, l = np.searchsorted(ys, (min(y, b[1], c[1]), max(y, b[1], c[1])), side="left")
        dx, dy = xs[None, i:j+1] - x, ys[k:l+1, None] - y
        s, t = (dx*v[1] - dy*v[0])/det, (dy*u[0] - dx*u[1])/det
        inside = (s >= -1e-9) & (t >= -1e-9) & (s+t <= 1+1e-9)
        window = result[k:l+1, i:j+1]
        np.maximum(window, z + s*u[2] + t*v[2], out=window, where=inside)
    return result


def compare(panel, mesh):
    p, m = np.isfinite(panel), np.isfinite(mesh)
    both = p & m
    delta = panel[both] - mesh[both]
    image = p.astype(int)*2 + m
    image[both] = np.select([delta < -10, delta > 50, delta > 10], [4, 6, 5], 3)
    stats = dict(panelSamples=int(p.sum()), meshSamples=int(m.sum()), commonSamples=len(delta),
                 panelOnly=int((p & ~m).sum()), meshOnly=int((m & ~p).sum()),
                 panelAhead50=int((delta > 50).sum()), meshAhead10=int((delta < -10).sum()))
    if len(delta):
        stats.update(medianMm=float(np.median(delta)), p95Mm=float(np.percentile(delta, 95)))
    return stats, image


def views(faces, drawing, nodes, mm):
    if np.any((np.ptp(faces, axis=1) > .01).sum(axis=1) != 2):
        raise ValueError("Expected axis-aligned, non-degenerate mass-frame panels")
    counted = 0
    for label, (axis, sign, h, right, v) in VIEWS.items():
        wall = sign * faces[..., axis]
        # Do not mistake the opposite face of an open frame for a near panel.
        frame = sign * nodes[:, axis]
        top, bottom = frame.max(), frame.min()
        if top == bottom:
            raise ValueError("Need a full mass frame extent")
        patch = faces[np.all(np.abs(wall-top) < .01, axis=1)]

        def project(arr):
            return arr[..., [h, v, axis]] * [right, 1, sign]

        a, b = project(patch), project(drawing)
        pts = np.concatenate((a, b))
        xs, ys = [np.arange(pts[..., i].min()+mm/2, pts[..., i].max(), mm) for i in (0, 1)]
        stats, image = compare(depth(a, xs, ys), depth(b, xs, ys))
        stats["triangles"] = len(a)
        counted += len(a)
        yield label, stats, np.flipud(image)
    if counted != len(faces):
        raise ValueError("Interior panels are not supported by this diagnostic")


def report(rows, mesh):
    canvas = Image.new("RGB", (1190, 146 + 418*((len(rows)+1)//2)), "#0a1624")
    pen = ImageDraw.Draw(canvas)

    def text(x, y, s, size=18):
        pen.text((x, y), s, fill="#e9f0fc", font=ImageFont.load_default(size=size))

    text(22, 14, f"{mesh}   /   Contact panels and visible mesh at rest", 26)
    text(22, 51, "Views from outside the assembly. Depth is measured toward the viewer on rays that hit both surfaces.")
    x = 24
    for _, color, label in KEY[1:]:
        pen.rectangle((x, 92, x+14, 106), fill=color)
        text(x+22, 90, label, 16)
        x += 42 + int(pen.textlength(label, font=ImageFont.load_default(size=16)))
    for i, (name, stats, data) in enumerate(rows):
        x, y = 22 + i%2*585, 140 + i//2*418
        panel = Image.fromarray(data.astype("uint8"), mode="P")
        panel.putpalette(b"".join(bytes.fromhex(c[1:]) for _, c, _ in KEY))
        fit = min(556/panel.width, 315/panel.height)
        panel = panel.resize((round(panel.width*fit), round(panel.height*fit)), Image.Resampling.NEAREST)
        canvas.paste(panel.convert("RGB"), (x+(556-panel.width)//2, y+40+(315-panel.height)//2))
        text(x, y, f"{name} view", 22)
        if not stats["triangles"]:
            text(x, y+364, "No matching contact panel on this face")
        elif stats["commonSamples"]:
            text(x, y+364, f"Panel lead   median {stats['medianMm']:+.0f} mm    p95 {stats['p95Mm']:+.0f} mm")
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rig", type=Path)
    ap.add_argument("--part", default="engine")
    ap.add_argument("--mesh", default="lump_powertrain")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mm", type=float, default=2.)
    args = ap.parse_args()
    if not 0.5 <= args.mm <= 10:
        ap.error("Use a sample spacing between 0.5 and 10 mm")
    faces, drawing, nodes = geometry(args.rig, args.part, args.mesh)
    rows = list(views(faces, drawing, nodes, args.mm))
    summary = dict(part=args.part, mesh=args.mesh, mm=args.mm, views={k: s for k, s, _ in rows})
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "depth.json").write_text(json.dumps(summary, indent=2))
    report(rows, args.mesh).save(args.out / "depth.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
