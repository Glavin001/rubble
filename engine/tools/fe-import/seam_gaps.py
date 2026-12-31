"""How far neighbouring parts' edges move apart in a filmed crash: the drawn car's seams.

    <blender's python> tools/fe-import/seam_gaps.py FILM_DIR [--frame K] [--reach 0.02] [--top 15] [--json FILE]

FILM_DIR is `fe_bind_check --film`'s with its frames kept (mesh.bin, frame_NNNN.bin,
scene.json with `pieces`). A seam is the set of vertex pairs of two different named pieces
within `reach` (m) of each other in the first frame; its gap is how much farther apart each
pair is in frame K (default: the last). Per pair of pieces: pairs, the gap's median, 90th
percentile and largest (mm), and the share of the seam open by more than 30 mm. Panes,
wheels and inner pieces are listed like any other; read the names. `--json FILE`: the
whole car's numbers and every row, for realism_card.py. Needs numpy.
"""
import json, os, sys
import numpy as np

def opt(k, d):
    return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d

film = sys.argv[1]
reach, top = opt("--reach", 0.02), opt("--top", 15)
sc = json.load(open(os.path.join(film, "scene.json")))
P = lambda k: np.fromfile(os.path.join(film, "frame_%04d.bin" % k), dtype="<f4").reshape(-1, 3)
p0, p1 = P(0), P(opt("--frame", sc["frames"] - 1))
piece = np.zeros(len(p0), dtype=np.int32)
names = []
for k, (n, first, count) in enumerate(sc["pieces"]):
    piece[first:first + count] = k
    names.append(n)
# pairs of vertices of different pieces within reach at rest: a grid of reach-sized cells
cell = np.floor(p0 / reach).astype(np.int64)
key = lambda c: (c[:, 0] + 4096) * (1 << 26) + (c[:, 1] + 4096) * (1 << 13) + (c[:, 2] + 4096)
k0 = key(cell)
order = np.argsort(k0, kind="stable")
ks = k0[order]
A, B = [], []
for dx in (-1, 0, 1):
    for dy in (-1, 0, 1):
        for dz in (-1, 0, 1):
            kn = key(cell + np.array([dx, dy, dz]))
            lo, hi = np.searchsorted(ks, kn, "left"), np.searchsorted(ks, kn, "right")
            # one neighbour per vertex and cell is enough to mark a seam: the nearest of up to 4
            for j in range(4):
                has = lo + j < hi
                a = np.nonzero(has)[0]
                b = order[lo[a] + j]
                ok = (piece[a] < piece[b]) & (np.linalg.norm(p0[a] - p0[b], axis=1) < reach)
                A.append(a[ok]); B.append(b[ok])
A, B = np.concatenate(A), np.concatenate(B)
gap = np.linalg.norm(p1[A] - p1[B], axis=1) - np.linalg.norm(p0[A] - p0[B], axis=1)
pair = piece[A].astype(np.int64) * 100000 + piece[B]
rows = []
for u in np.unique(pair):
    g = gap[pair == u]
    if len(g) < 30:
        continue
    rows.append((float(np.mean(g > 0.03)) * len(g), names[u // 100000], names[u % 100000], len(g), np.median(g), np.percentile(g, 90), g.max(), float(np.mean(g > 0.03))))
rows.sort(reverse=True)
allg = gap
print(f"{film}: {len(names)} pieces, {len(allg)} seam pairs; gap median {1e3*np.median(allg):.0f} mm, p90 {1e3*np.percentile(allg,90):.0f} mm, p99 {1e3*np.percentile(allg,99):.0f} mm; open past 30 mm {100*np.mean(allg>0.03):.1f} %")
print(f"{'piece':24}{'piece':24}{'pairs':>7}{'p50':>6}{'p90':>6}{'max':>6}{'open':>7}  (mm; open = share past 30 mm)")
for _, a, b, n, m, q, x, o in rows[:top]:
    print(f"{a[:23]:24}{b[:23]:24}{n:>7}{1e3*m:>6.0f}{1e3*q:>6.0f}{1e3*x:>6.0f}{100*o:>6.0f}%")
if "--json" in sys.argv:
    json.dump({"pairs": int(len(allg)), "gap_p50_mm": 1e3 * float(np.median(allg)), "gap_p90_mm": 1e3 * float(np.percentile(allg, 90)), "open_share": float(np.mean(allg > 0.03)),
               "seams": [{"a": a, "b": b, "pairs": int(n), "p50_mm": 1e3 * float(m), "p90_mm": 1e3 * float(q), "open_share": o} for _, a, b, n, m, q, x, o in rows]},
              open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
