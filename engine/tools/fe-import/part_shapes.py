"""How a panel changes shape in a filmed crash: does it fold like sheet metal, or shrink?

    <blender's python> tools/fe-import/part_shapes.py OUT.png NAME=FILM_DIR [NAME=FILM_DIR ...] [--parts hood,trunk] [--frame K] [--json FILE]

FILM_DIR is `fe_bind_check --film`'s with its frames kept (mesh.bin, frame_NNNN.bin,
scene.json with `pieces`). For each car and each part (the pieces whose group name, before
the colon, ends with the part's; or `nose`: every piece ahead of 0.40 of the car's length,
the car's silhouette at its centre; or `fender`: the body's top between 0.78 and 0.90 of the
half width on one side, ahead of 0.33 of the length), the part's centre line: the top of its skin over the
middle tenth of the car's width, 40 stations nose to tail, the same vertices followed from
the first frame to frame K (default: the last). Per part:

  chord      the straight distance between the line's ends, before and after, and its change
  surface    the line's own length, before and after: sheet metal keeps it (it folds); a
             panel whose surface gets shorter is being squeezed in its own plane
  fold       how far the line stands off its chord at its most (mm), and the folds: the
             places the line turns by more than 15 degrees between neighbouring stations
  turned     the chord's rotation (deg, nose up positive) and how far its rear end rose (mm)
  across     the same line across the car at the part's mid-length: its surface and fold height
  rigid      the share of the part's motion a rigid move explains (best fit over all its
             vertices; 100 % = it only moved, 0 % = it only changed shape)

Everything is measured in the cabin's frame (the car's own rigid move undone by the best
fit of the body between 0.40 and 0.75 of its length). OUT.png draws every car's lines,
before (grey) and after (colour): per part a row for its centre line (nose left) and a row
for its line across the car, each car in its own column at the same scale. Needs numpy and ffmpeg (to write the PNG).
"""
import json, os, subprocess, sys
import numpy as np

def opt(k, d):
    return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d

def load(film, frame):
    sc = json.load(open(os.path.join(film, "scene.json")))
    P = lambda k: np.fromfile(os.path.join(film, "frame_%04d.bin" % k), dtype="<f4").reshape(-1, 3).astype(np.float64)
    return sc, P(0), P(sc["frames"] - 1 if frame < 0 else frame)

def rigid_share(a, b):
    """1 - (what is left after the best rigid fit of a onto b) / (what moved), by squares."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    left = ((b - cb) - (a - ca) @ r.T)
    moved = b - a
    return 1.0 - float((left ** 2).sum() / max((moved ** 2).sum(), 1e-12))

def cabin_frame(sc, p0, p1):
    """p1 with the cabin's own rigid move undone (best fit over the body's vertices between
    0.40 and 0.75 of the car's length from the nose): what is left is the car changing shape."""
    sel = np.zeros(len(p0), bool)
    for n, first, count in sc["pieces"]:
        if n.split(":")[0].endswith("body"):
            sel[first:first + count] = True
    ok = np.isfinite(p1).all(1)
    zlo, zhi = np.percentile(p0[ok, 2], [0.5, 99.5])
    s = (zhi - p0[:, 2]) / (zhi - zlo)
    sel &= ok & (s > 0.40) & (s < 0.75)
    a, b = p0[sel], p1[sel]
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return (p1 - cb) @ r + ca

def cross(p0, p1):
    """The top of the skin across the car at the part's middle (a tenth of its length), followed."""
    z = p0[:, 2]
    mid = np.abs(z - 0.5 * (z.min() + z.max())) < 0.05 * (z.max() - z.min())
    if mid.sum() < 40:
        return None
    x = p0[mid, 0]
    edges = np.linspace(x.min(), x.max(), 41)
    idx = np.nonzero(mid)[0]
    pick = [m[np.argmax(p0[m, 1])] for k in range(40) for m in [idx[(x >= edges[k]) & (x <= edges[k + 1])]] if len(m)]
    pick = np.array(pick)
    return p0[pick][:, [0, 1]] * [-1, 1], p1[pick][:, [0, 1]] * [-1, 1]

def line(p0, p1, width):
    """The top of the skin along the centre: per station the highest vertex at rest, followed."""
    mid = np.abs(p0[:, 0] - np.median(p0[:, 0])) < 0.05 * width
    if mid.sum() < 40:
        return None
    z = p0[mid, 2]
    edges = np.linspace(z.min(), z.max(), 41)
    idx = np.nonzero(mid)[0]
    pick = []
    for k in range(40):
        m = idx[(z >= edges[k]) & (z <= edges[k + 1])]
        if len(m):
            pick.append(m[np.argmax(p0[m, 1])])
    pick = np.array(pick[::-1])  # nose first (+z is forward)
    return p0[pick][:, [2, 1]], p1[pick][:, [2, 1]]

def measure(l0, l1):
    arc = lambda l: float(np.linalg.norm(np.diff(l, axis=0), axis=1).sum())
    chord = lambda l: float(np.linalg.norm(l[-1] - l[0]))
    def off(l):
        c = (l[-1] - l[0]) / max(chord(l), 1e-9)
        d = l - l[0]
        return np.abs(d[:, 0] * c[1] - d[:, 1] * c[0])
    seg = np.diff(l1, axis=0)
    ang = np.degrees(np.arctan2(seg[:, 1], seg[:, 0]))
    turn = np.abs((np.diff(ang) + 180) % 360 - 180)
    seg0 = np.diff(l0, axis=0)
    ang0 = np.degrees(np.arctan2(seg0[:, 1], seg0[:, 0]))
    turn0 = np.abs((np.diff(ang0) + 180) % 360 - 180)
    a = lambda l: np.degrees(np.arctan2(l[0, 1] - l[-1, 1], l[0, 0] - l[-1, 0]))
    return {
        "chord_before_m": chord(l0), "chord_after_m": chord(l1), "chord_change": chord(l1) / chord(l0) - 1,
        "surface_before_m": arc(l0), "surface_after_m": arc(l1), "surface_change": arc(l1) / arc(l0) - 1,
        "fold_height_mm": 1e3 * float(off(l1).max()), "rest_height_mm": 1e3 * float(off(l0).max()),
        "folds": int(((turn > 15) & (turn0 <= 15)).sum()), "sharpest_turn_deg": float((np.abs((np.diff(ang) - np.diff(ang0) + 180) % 360 - 180)).max()),
        "turned_deg": float(a(l1) - a(l0)), "rear_rise_mm": 1e3 * float(l1[-1, 1] - l0[-1, 1]),
    }

def draw(path, rows, names):
    """rows: per part, per car (l0, l1) or None. One cell a car and part, 1 px = 4 mm."""
    S, W, H = 250.0, 520, 300
    img = np.full((H * len(rows), W * len(names), 3), 255, np.uint8)
    cols = [(200, 40, 40), (40, 90, 200), (30, 150, 80), (160, 90, 180), (200, 140, 30), (90, 90, 90)]
    def seg(a, b, c, t):
        n = int(max(abs(b - a).max(), 1)) * 2
        for s in np.linspace(0, 1, n):
            x, y = (a + (b - a) * s).astype(int)
            img[max(y - t, 0):y + t + 1, max(x - t, 0):x + t + 1] = c
    for r, cells in enumerate(rows):
        for c, cell in enumerate(cells):
            if cell is None:
                continue
            l0, l1 = cell
            org = np.array([l0[:, 0].max(), l0[:, 1].min()])
            to = lambda l: np.stack([c * W + 40 + (org[0] - l[:, 0]) * S, r * H + H - 60 - (l[:, 1] - org[1]) * S], 1)
            for l, col, t in ((l0, (170, 170, 170), 0), (l1, cols[c % len(cols)], 1)):
                q = to(l)
                q[:, 0] = np.clip(q[:, 0], c * W + 2, c * W + W - 3)
                q[:, 1] = np.clip(q[:, 1], r * H + 2, r * H + H - 3)
                for k in range(len(q) - 1):
                    seg(q[k], q[k + 1], col, t)
            img[r * H:(r + 1) * H, c * W] = (220, 220, 220)
        img[r * H] = (220, 220, 220)
    ppm = path + ".ppm"
    with open(ppm, "wb") as f:
        f.write(b"P6 %d %d 255\n" % (img.shape[1], img.shape[0]))
        f.write(img.tobytes())
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", ppm, path], check=True)
    os.remove(ppm)

def main():
    out = sys.argv[1]
    cars = [a.split("=", 1) for a in sys.argv[2:] if "=" in a and not a.startswith("--")]
    parts = opt("--parts", "hood").split(",")
    frame = opt("--frame", -1)
    report, rows = {}, [[None] * len(cars) for _ in range(2 * len(parts))]
    for c, (name, film) in enumerate(cars):
        sc, p0, p1 = load(film, frame)
        p1 = np.where(np.isfinite(p1), p1, np.nan)
        p1 = cabin_frame(sc, p0, p1)
        width = np.percentile(p0[:, 0], 99.5) - np.percentile(p0[:, 0], 0.5)
        for r, part in enumerate(parts):
            sel = np.zeros(len(p0), bool)
            for n, first, count in sc["pieces"]:
                g = n.split(":")[0]
                if part == "nose" or (part == "fender" and g.endswith("body")) or (g.endswith(part) and not any(w in n.lower() for w in ("light", "grille", "trim", "structure", "under"))):
                    sel[first:first + count] = True
            if part in ("nose", "fender"):
                ok = np.isfinite(p0).all(1)
                zlo, zhi = np.percentile(p0[ok, 2], [0.5, 99.5])
                xmid = 0.5 * (np.percentile(p0[ok, 0], 0.5) + np.percentile(p0[ok, 0], 99.5))
                ahead = (zhi - p0[:, 2]) / (zhi - zlo) < (0.40 if part == "nose" else 0.33)
                off = (p0[:, 0] - xmid) / (0.5 * width)
                sel &= ahead & ((np.abs(off) < 0.05) if part == "nose" else ((off > 0.78) & (off < 0.90)))
            sel &= np.isfinite(p1).all(1)
            if sel.sum() < 100:
                continue
            l = line(p0[sel], p1[sel], width)
            if l is None:
                continue
            m = measure(*l)
            m["rigid_share"] = rigid_share(p0[sel], p1[sel])
            report.setdefault(part, {})[name] = m
            rows[2 * r][c] = l
            x = cross(p0[sel], p1[sel])
            if x is not None:
                mx = measure(*x)
                m.update({"across_surface_change": mx["surface_change"], "across_chord_change": mx["chord_change"], "across_fold_height_mm": mx["fold_height_mm"], "across_rest_height_mm": mx["rest_height_mm"]})
                rows[2 * r + 1][c] = x
    for part in parts:
        if part not in report:
            continue
        print(f"\n### {part}\n\n| car | chord before → after (m) | chord | surface before → after (m) | surface | fold height (mm; at rest) | folds | sharpest new turn (deg) | turned (deg) | rear end rose (mm) | rigid share | across: surface, fold height (mm; at rest) |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for name, m in report[part].items():
            print(f"| {name} | {m['chord_before_m']:.2f} → {m['chord_after_m']:.2f} | {100*m['chord_change']:+.0f} % | {m['surface_before_m']:.2f} → {m['surface_after_m']:.2f} | {100*m['surface_change']:+.0f} % | {m['fold_height_mm']:.0f} ({m['rest_height_mm']:.0f}) | {m['folds']} | {m['sharpest_turn_deg']:.0f} | {m['turned_deg']:+.0f} | {m['rear_rise_mm']:+.0f} | {100*m['rigid_share']:.0f} % | {100*m.get('across_surface_change', float('nan')):+.0f} %, {m.get('across_fold_height_mm', float('nan')):.0f} ({m.get('across_rest_height_mm', float('nan')):.0f}) |")
    draw(out, rows, [n for n, _ in cars])
    print(f"\n{out}: columns {', '.join(n for n, _ in cars)}; rows per part its centre line (nose left) then its line across the car at mid-length; in the cabin's frame; grey before, colour after; 1 px = 4 mm")
    if "--json" in sys.argv:
        json.dump(report, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)

if __name__ == "__main__":
    main()
