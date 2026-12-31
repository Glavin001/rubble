#!/usr/bin/env python3
"""The shape check: a car's parts against the reference car's, by distance between their surfaces.

    python3 -I tools/vehicle-kit/shape.py SUBJECT_SUMMARY_DIR REFERENCE_SUMMARY_DIR [--out DIR] [--group NAME]
    python3 -I tools/vehicle-kit/shape.py --fit FIT.json [--drawn] REFERENCE_SUMMARY_DIR [--out DIR] [--group NAME]

Both cars' sheets are classified to catalog parts (`part_classify.py`, plus bumper covers and
glass, `kit_geom.skin_class`) and the subject is put on the reference's ground and front axle
(no scaling: a car of another size fails by its size). Per catalog part and side:

    subject -> reference   distance from points spread over the subject part's surface to the
                           nearest triangle of the reference part: median and 95th percentile, mm
    reference -> subject   the reverse (what of the reference the subject does not cover)

A part passes when both directions are inside the bars (`kit_geom.BAR_P95_MM`,
`BAR_MEDIAN_MM`). Where the two cars split a part differently between left, right and centre,
the part is compared with all its sides together. A part only one car has fails. Rows are
sorted worst first; the last lines count the parts passing and the sheets without a
counterpart. Distances beyond a metre read as a metre.

--drawn (with --fit): each panel's drawn grid (`draw_grid`, `fit.py` FIT_DRAW_CELL) where it has one, the
surface the kit draws, in place of the physics grid.

--fit: the subject is a fit file's forms (`fit.py`), triangulated the obvious way
(`kit_geom.form_mesh`), so the fitter is scored against its own reference.

--out DIR: shape.md (the table) and overlay drawings, reference in grey and the subject's
parts green (pass) or red (fail): side.svg (z, y), top.svg (z, x), front.svg (x, y), each
part by its boundary lines, and sections.svg, nine cuts across the car. A reference's
numbers are a converted car's: the output stays local (`engine/out/`).
"""
import json
import multiprocessing
import os
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_geom as G  # noqa: E402

GREY, GREEN, RED = "#9a9a9a", "#1a9850", "#d73027"
ROWS, ZS = [], None  # what the forked workers read


class Body:
    """what is compared: {key: [(mesh, triangle ranges)]}, {key: (catalog, side)}, {key: sheets}"""
    def __init__(s):
        s.parts, s.cat_of, s.sheets, s.other = {}, {}, {}, 0

    @staticmethod
    def of_car(car):
        b = Body()
        for k, ps in car.groups.items():
            b.parts[k] = [(car.mesh, G.ranges(ps))]
            b.cat_of[k] = car.cat_of[k]
            b.sheets[k] = len(ps)
        b.other = len(car.other)
        return b

    @staticmethod
    def of_fit(path, drawn=False):
        b = Body()
        for f in json.load(open(path))["parts"].values():
            k = f"{f['catalog']}_{f['side']}"
            m = G.form_mesh(drawn_form(f) if drawn else f)
            b.parts.setdefault(k, []).append((m, [(0, len(m.t) // 3)]))
            b.cat_of[k] = (f["catalog"], f["side"])
            b.sheets[k] = b.sheets.get(k, 0) + 1
        return b


def drawn_form(f):
    """a fit form with each panel's drawn grid (`draw_grid`, `fit.py` FIT_DRAW_CELL) in place of its physics grid"""
    def one(pn):
        g = pn.get("draw_grid")
        return dict(pn, grid=g, nu=len(g), nv=len(g[0])) if g else pn
    if f["form"] == "panel":
        return dict(f, panel=one(f["panel"]))
    if f["form"] == "panels":
        return dict(f, panels=dict(f["panels"], panels=[one(p) for p in f["panels"]["panels"]]))
    return f


class Side:
    """one car's share of a row: its meshes, grids (made when first asked for) and sample points"""
    def __init__(s, body, keys):
        s.items = [it for k in keys for it in body.parts[k]]
        s.sheets = sum(body.sheets[k] for k in keys)
        s._grids = s._pts = None

    def grids(s):
        if s._grids is None:
            s._grids = [G.TriGrid(m, rs) for m, rs in s.items]
        return s._grids

    def pts(s):
        if s._pts is None:
            s._pts = [p for m, rs in s.items for p in G.samples(m, rs)]
        return s._pts


def rows(subject, ref, group):
    """one row a catalog part and side: dict(name, group, a (Side of the subject or None), b (the reference's))"""
    out = []
    for cat in G.PARTS:
        if group and group.lower() not in G.GROUP_OF[cat].lower():
            continue
        sa = sorted(k for k, (c, _) in subject.cat_of.items() if c == cat)
        sb = sorted(k for k, (c, _) in ref.cat_of.items() if c == cat)
        if not sa and not sb:
            continue
        if sa == sb:
            sets = [(k, [k], [k]) for k in sa]
        elif sa and sb:
            sets = [(f"{cat} (all sides)", sa, sb)]
        else:
            sets = [(k, [k] if sa else [], [k] if sb else []) for k in (sa or sb)]
        for name, ka, kb in sets:
            out.append(dict(name=name, group=G.GROUP_OF[cat], a=Side(subject, ka) if ka else None, b=Side(ref, kb) if kb else None))
    return out


def measure(r):
    a, b = r["a"], r["b"]
    r["sheets_a"], r["sheets_b"] = (a.sheets if a else 0), (b.sheets if b else 0)
    if not a or not b or not a.pts() or not b.pts():
        r.update(ab=None, ba=None, ok=False, worst=G.FAR_MM * 2)
        return
    dab, dba = G.distances(a.pts(), b.grids()), G.distances(b.pts(), a.grids())
    r["ab"] = (G.pct(dab, 0.5), G.pct(dab, 0.95))
    r["ba"] = (G.pct(dba, 0.5), G.pct(dba, 0.95))
    r["ok"] = G.passes(*r["ab"]) and G.passes(*r["ba"])
    r["worst"] = max(r["ab"][1] / G.BAR_P95_MM, r["ba"][1] / G.BAR_P95_MM, r["ab"][0] / G.BAR_MEDIAN_MM, r["ba"][0] / G.BAR_MEDIAN_MM)


def table(rs, title, subject, ref, secs):
    f = lambda v: "-" if v is None else f"{v[0]:.1f} | {v[1]:.1f}"
    M = [f"# {title}", "",
         f"Bars: 95th percentile {G.BAR_P95_MM:.0f} mm and median {G.BAR_MEDIAN_MM:.0f} mm, both directions. Worst first.", "",
         "| part | group | subject -> reference median mm | p95 mm | reference -> subject median mm | p95 mm | sheets subject / reference | |",
         "|---|---|---:|---:|---:|---:|---:|---|"]
    for r in sorted(rs, key=lambda r: -r["worst"]):
        M.append(f"| {r['name']} | {r['group']} | {f(r['ab'])} | {f(r['ba'])} | {r['sheets_a']} / {r['sheets_b']} | {'pass' if r['ok'] else 'FAIL'} |")
    only_a = sum(r["sheets_a"] for r in rs if r["b"] is None)
    only_b = sum(r["sheets_b"] for r in rs if r["a"] is None)
    M += ["", f"**{sum(r['ok'] for r in rs)} of {len(rs)} parts pass**", "",
          f"Sheets without a counterpart: {only_a} of the subject's are in parts the reference has not, "
          f"{only_b} of the reference's in parts the subject has not. Not in the catalog (not compared): "
          f"{subject.other} of the subject's, {ref.other} of the reference's.", "", f"{secs:.1f} s"]
    return "\n".join(M) + "\n"


# ---------------------------------------------------------------- drawings
def lines_of(side, tol=0.003):
    out = []
    for m, rs in side.items:
        src = m.wires if m.wires is not None else G.loops(m, rs)
        out += [G.simplify(l, tol) for l in src if len(l) > 1]
    return out


def svg(path, layers, px, py, title, width=1800):
    """layers: (colour, stroke width px, polylines of 3D points); px, py: a point's drawing coordinates in m"""
    xs = [px(p) for _, _, ls in layers for l in ls for p in l]
    ys = [py(p) for _, _, ls in layers for l in ls for p in l]
    if not xs:
        return
    x0, x1, y0, y1 = min(xs) - 0.05, max(xs) + 0.05, min(ys) - 0.12, max(ys) + 0.05
    sc = width / (x1 - x0)
    S = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{(y1 - y0) * sc:.0f}" viewBox="0 0 {width} {(y1 - y0) * sc:.0f}">',
         '<rect width="100%" height="100%" fill="white"/>',
         f'<text x="12" y="24" font-family="sans-serif" font-size="18">{title}: reference grey, subject green (pass) or red (FAIL)</text>']
    for colour, w, ls in layers:
        d = []
        for l in ls:
            d.append("M" + "L".join(f"{(px(p) - x0) * sc:.1f},{(py(p) - y0) * sc:.1f}" for p in l))
        S.append(f'<path d="{"".join(d)}" fill="none" stroke="{colour}" stroke-width="{w}" stroke-linejoin="round"/>')
    S.append("</svg>")
    open(path, "w").write("\n".join(S) + "\n")


def cut_z(side, z):
    """the segments where the plane z cuts the side's triangles (found through the grids' cells)"""
    out = []
    kz = int((z + G.OFF) / G.CELL)
    for g in side.grids():
        if getattr(g, "by_z", None) is None:
            g.by_z = {}
            for key in g.cells:
                g.by_z.setdefault(key % G.SPAN, []).append(key)
        n, t, seen = g.mesh.n, g.mesh.t, set()
        for key in g.by_z.get(kz, ()):
            for k in g.cells[key]:
                if k in seen:
                    continue
                seen.add(k)
                v = [(n[4 * t[k + i]], n[4 * t[k + i] + 1], n[4 * t[k + i] + 2]) for i in range(3)]
                s = [p[2] - z for p in v]
                pts = []
                for i, j in ((0, 1), (1, 2), (2, 0)):
                    if (s[i] < 0) != (s[j] < 0):
                        w = s[i] / (s[i] - s[j])
                        pts.append((v[i][0] + w * (v[j][0] - v[i][0]), v[i][1] + w * (v[j][1] - v[i][1]), z))
                if len(pts) == 2:
                    out.append(pts)
    return out


def section_zs(ref_car, keys):
    """nine cuts across the car, nose to tail, evenly through the reference parts' length"""
    lo = min(p["box_lo_m"][2] for k in keys for p in ref_car.groups[k])
    hi = max(p["box_hi_m"][2] for k in keys for p in ref_car.groups[k])
    return [hi - (i + 1) * (hi - lo) / 10 for i in range(9)]


def work(i):
    """one row measured, and drawn when drawings are asked for (run in a forked worker: the cars are shared)"""
    r, zs = ROWS[i], ZS
    measure(r)
    out = {k: r[k] for k in ("ab", "ba", "ok", "worst", "sheets_a", "sheets_b")}
    if zs is not None:
        for s in "ab":
            out["lines_" + s] = lines_of(r[s]) if r[s] else []
            out["cuts_" + s] = [cut_z(r[s], z) for z in zs] if r[s] else [[] for _ in zs]
    return out


def measure_all(rs, zs):
    global ROWS, ZS
    ROWS, ZS = rs, zs
    try:
        ctx = multiprocessing.get_context("fork")
    except ValueError:
        ctx = None
    order = sorted(range(len(rs)), key=lambda i: -sum(tc for s in (rs[i]["a"], rs[i]["b"]) if s for _, r in s.items for _, tc in r))
    if ctx and len(rs) > 1:
        with ctx.Pool(min(8, os.cpu_count() or 1)) as pool:
            res = pool.map(work, order, 1)
    else:
        res = [work(i) for i in order]
    for i, o in zip(order, res):
        rs[i].update(o)


def drawings(rs, out_dir, L, zs):
    ref_l, ok_l, bad_l = [], [], []
    for r in rs:
        ref_l += r["lines_b"]
        (ok_l if r["ok"] else bad_l).extend(r["lines_a"])
    layers = [(GREY, 1.0, ref_l), (GREEN, 0.9, ok_l), (RED, 0.9, bad_l)]
    svg(os.path.join(out_dir, "side.svg"), layers, lambda p: -p[2], lambda p: -p[1], "side (front to the left)")
    svg(os.path.join(out_dir, "top.svg"), layers, lambda p: -p[2], lambda p: p[0], "top (front to the left, the car's left below)")
    svg(os.path.join(out_dir, "front.svg"), layers, lambda p: -p[0], lambda p: -p[1], "front (seen from ahead)", 1200)
    cols, dx, dy = [[], [], []], 2.3, 1.9  # three cuts to a row
    labels = []
    for i, z in enumerate(zs):
        ox, oy = (i % 3) * dx, -(i // 3) * dy
        mv = lambda segs: [[(p[0] - ox, p[1] + oy, 0.0) for p in s] for s in segs]
        for r in rs:
            cols[0] += mv(r["cuts_b"][i])
            cols[1 if r["ok"] else 2] += mv(r["cuts_a"][i])
        labels.append((ox, oy, f"z = {(z - L['zf']) / L['wb']:+.2f} wheelbase from the front axle"))
    path = os.path.join(out_dir, "sections.svg")
    frame = [[(-(2 * dx + 1.1), -2 * dy - 0.05, 0), (1.1, -2 * dy - 0.05, 0)], [(1.1, 1.75, 0), (-(2 * dx + 1.1), 1.75, 0)]]
    px, py = lambda p: -p[0], lambda p: -p[1]
    svg(path, [("#ffffff", 0.1, frame), (GREY, 1.0, cols[0]), (GREEN, 0.9, cols[1]), (RED, 0.9, cols[2])], px, py,
        "sections, nose (top left) to tail (seen from ahead)", 2100)
    x0, y0 = -1.1 - 0.05, -1.75 - 0.12
    sc = 2100 / (2 * dx + 2.2 + 0.1)
    text = "".join(f'<text x="{(ox - 1.0 - x0) * sc:.0f}" y="{(-oy - 1.62 - y0) * sc:.0f}" font-family="sans-serif" font-size="15">{t}</text>\n'
                   for ox, oy, t in labels)
    s = open(path).read().replace("</svg>", text + "</svg>")
    open(path, "w").write(s)


def main():
    t0 = time.time()
    a = sys.argv[1:]
    opt = {}
    drawn = "--drawn" in a
    a = [x for x in a if x != "--drawn"]
    for flag in ("--out", "--group", "--fit"):
        if flag in a:
            i = a.index(flag)
            opt[flag] = a[i + 1]
            del a[i:i + 2]
    if len(a) != (1 if "--fit" in opt else 2):
        sys.exit(__doc__)
    ref_car = G.Car(a[-1])
    if "--fit" in opt:
        subject, title = Body.of_fit(opt["--fit"], drawn), f"fit {opt['--fit']}{' (drawn grids)' if drawn else ''} against its reference"
    else:
        car = G.Car(a[0], ours=not any(p.get("file") for p in json.load(open(os.path.join(a[0], "model.json")))["parts"][:5]))
        dy, dz = G.align(car, ref_car)
        subject = Body.of_car(car)
        title = (f"shape of {a[0]} against its reference (moved {dy * 1e3:+.0f} mm up, {dz * 1e3:+.0f} mm forward onto its ground and "
                 f"front axle; wheelbase {(car.L['wb'] - ref_car.L['wb']) * 1e3:+.0f} mm, roof {(car.L['H'] - ref_car.L['H']) * 1e3:+.0f} mm)")
    ref = Body.of_car(ref_car)
    rs = rows(subject, ref, opt.get("--group"))
    zs = section_zs(ref_car, list(ref.cat_of)) if "--out" in opt else None
    measure_all(rs, zs)
    t1 = time.time()
    text = table(rs, title, subject, ref, t1 - t0)
    print(text)
    if "--out" in opt:
        os.makedirs(opt["--out"], exist_ok=True)
        open(os.path.join(opt["--out"], "shape.md"), "w").write(text)
        drawings(rs, opt["--out"], ref_car.L, zs)
        print(f"written {time.time() - t1:.1f} s, in all {time.time() - t0:.1f} s: {opt['--out']}")


if __name__ == "__main__":
    main()
