#!/usr/bin/env python3
"""A converted car's node-beam structure as a picture: side, top and three-quarter views.

    python3 -I engine/tools/fe-import/fe_skeleton.py COARSE.json OUT.svg [TITLE]

Reads the coarse car `fe_convert` writes (`DIR/coarse.json`) and draws every beam, coloured
by what it is: the body's members (their strength from the real sections), the body's
panels and braces, closures and bumpers, lumps (engine, cradle, tank), hubs and their links,
hardware in break groups (hinges, latches, mounts), and push-only stops and seals.
Standard library only. On macOS `qlmanage -t -s 1800 -o DIR OUT.svg` makes a PNG of it.
"""
import json
import math
import sys

ORDER = [
    "body panels and braces",
    "doors, hood, lid, bumpers, bed",
    "push-only stops and seals",
    "hubs and suspension links",
    "engine, cradle, tank and other lumps",
    "body and frame members (strength from the real sections)",
    "hinges, latches, mounts (break groups)",
]


def colour(b):
    if b["kind"] != "normal":
        return ("#d9962a", 0.55, ORDER[2])
    if b.get("break_group"):
        return ("#e03b3b", 0.95, ORDER[6])
    p = b["part"]
    if p in ("body", "frame"):
        if b["role"] == "structure":
            return ("#2f76c0", 0.9, ORDER[5])
        return ("#8fb0d2", 0.4, ORDER[0])
    if p.startswith(("door", "hood", "trunk", "bumper", "bed", "tailgate")):
        return ("#3a9e63", 0.6, ORDER[1])
    if p.startswith(("engine", "lump", "subframe")):
        return ("#8456cf", 0.75, ORDER[4])
    return ("#444444", 0.8, ORDER[3])


def main():
    c = json.load(open(sys.argv[1]))
    pos = {n["name"]: n["pos"] for n in c["nodes"]}
    az, el = math.radians(-38), math.radians(24)

    def quarter(p):
        x, y, z = p
        xr = x * math.cos(az) + z * math.sin(az)
        zr = -x * math.sin(az) + z * math.cos(az)
        return (xr, y * math.cos(el) - zr * math.sin(el))

    w, h = 1800, 1800
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">', f'<rect width="{w}" height="{h}" fill="#ffffff"/>']
    counts = {}

    def view(proj, box, title):
        x0, y0, bw, bh = box
        pts = {k: proj(v) for k, v in pos.items()}
        xs, ys = [p[0] for p in pts.values()], [p[1] for p in pts.values()]
        s = min(bw / (max(xs) - min(xs)), (bh - 30) / (max(ys) - min(ys))) * 0.94
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2

        def at(p):
            return (x0 + bw / 2 + (p[0] - cx) * s, y0 + 30 + (bh - 30) / 2 - (p[1] - cy) * s)

        out.append(f'<text x="{x0 + 6}" y="{y0 + 20}" font-family="Helvetica,Arial" font-size="20" fill="#222">{title}</text>')
        layers = {k: [] for k in ORDER}
        for b in c["beams"]:
            if b["a"] in pts and b["b"] in pts:
                col, a, lab = colour(b)
                (xa, ya), (xb, yb) = at(pts[b["a"]]), at(pts[b["b"]])
                layers[lab].append((col, a, f"M{xa:.1f} {ya:.1f}L{xb:.1f} {yb:.1f}"))
        for lab in ORDER:
            if layers[lab]:
                col, a, _ = layers[lab][0]
                counts[lab] = (col, len(layers[lab]))
                wd = 1.5 if a > 0.7 else 0.9
                out.append(f'<path d="{"".join(d for _, _, d in layers[lab])}" stroke="{col}" stroke-opacity="{a}" stroke-width="{wd}" fill="none"/>')
        out.append("".join(f'<circle cx="{at(p)[0]:.1f}" cy="{at(p)[1]:.1f}" r="2.2" fill="#111"/>' for p in pts.values()))

    title = sys.argv[3] if len(sys.argv) > 3 else c["name"]
    out.append(f'<text x="14" y="34" font-family="Helvetica,Arial" font-size="26" font-weight="bold" fill="#111">{title}: {len(c["nodes"])} nodes, {len(c["beams"])} beams, {len(c["parts"])} parts</text>')
    view(lambda p: (-p[2], p[1]), (10, 50, 1780, 470), "Side (front at left)")
    view(lambda p: (-p[2], p[0]), (10, 530, 1780, 430), "Top (front at left)")
    view(quarter, (10, 970, 1780, 740), "Three-quarter")
    for i, lab in enumerate(ORDER):
        if lab in counts:
            col, n = counts[lab]
            cx, cy = 14 + (i % 3) * 590, 1730 + (i // 3) * 26
            out.append(f'<rect x="{cx}" y="{cy - 12}" width="26" height="6" fill="{col}"/><text x="{cx + 34}" y="{cy - 4}" font-family="Helvetica,Arial" font-size="17" fill="#222">{lab} ({n})</text>')
    out.append("</svg>")
    with open(sys.argv[2], "w") as f:
        f.write("\n".join(out))
    print("wrote", sys.argv[2])


if __name__ == "__main__":
    main()
