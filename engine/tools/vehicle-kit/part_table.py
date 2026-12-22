#!/usr/bin/env python3
"""The reference part table: what each catalog body part is made of in the reference cars.

    python3 -I tools/vehicle-kit/part_table.py NAME=SUMMARY_DIR ... [--subject NAME=SUMMARY_DIR] --out OUT_DIR [--ranges OUT.md]

SUMMARY_DIR is a car's neutral finite-element summary (fe-import: model.json, nodes.f32,
tris.u32). Every steel sheet (shell, not excluded, density > 2600, E > 50 GPa, a gauge) goes
into one catalog part or a named `other_*` group (part_classify.py: name keywords and the
sheet's place in the car's own layout). Per catalog part and car:
- steel mass (both sides, and left / right / centre), sheets, gauge (by area), yield (by mass);
- extent in layout coordinates: z as a fraction of the wheelbase from the front axle (rear
  axle -1, nose positive), height above the ground (m and fraction of the roof height), |x| as
  a fraction of the half width;
- long members: the section at the member's middle, cut across its long axis (a side's sheets
  together): outer size, wall length, steel area, area x flow stress; for the members the
  one-piece body side wraps, also with the body side's sheet inside the section's box;
- fastening: connections between two catalog parts by kind, per side, and their spacing
  (a join keeps at most 16 points evenly through its list, so a longer seam's spacing is the
  sample's, scaled by its share).

Writes OUT_DIR/table.json, table.md (a column a car, and where the subject is furthest from
the references), audit_<car>.md (every part's member sheets, what was left in other). These
are local: converted cars' numbers and names are never committed. --ranges writes the
committable file: the references' range a part and the subject beside it, no car, no sheet name.
"""
import collections
import json
import math
import os
import sys
import time
from array import array

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402

FAST = {"spotweld": "weld", "weld_beam": "weld", "rigid_body": "rigid", "extra_nodes": "rigid", "tied_contact": "tied",
        "shared_nodes": "merged", "joint": "joint"}
AX = {"x": 0, "y": 1, "z": 2}


def load(d):
    m = json.load(open(os.path.join(d, "model.json")))
    n, t = array("f"), array("I")
    n.frombytes(open(os.path.join(d, "nodes.f32"), "rb").read())
    t.frombytes(open(os.path.join(d, "tris.u32"), "rb").read())
    if sys.byteorder == "big":
        n.byteswap(), t.byteswap()
    return m, n, t


def flow(p):
    mt = p["material"]
    return mt.get("flow_pa") or mt.get("yield_pa") or 0.0


def stats(fs, L):
    """mass, gauge, yield and extent of one catalog part's sheets (Feat list)"""
    mass = sum(f.p["mass_kg"] for f in fs)
    side = {s: sum(f.p["mass_kg"] for f in fs if f.side == s) for s in "LRC"}
    area = [(f.p.get("area_m2") or f.p["mass_kg"] / (f.p["material"]["density"] * f.p["thickness_m"]), f.t) for f in fs]
    ym = [(f.p["mass_kg"], f.p["material"]["yield_pa"] / 1e6) for f in fs if f.p["material"].get("yield_pa")]
    big = [f for f in fs if f.p["mass_kg"] >= 0.02 * mass] or fs
    xlo = lambda f: 0.0 if f.p["box_lo_m"][0] < 0 < f.p["box_hi_m"][0] else min(abs(f.p["box_lo_m"][0]), abs(f.p["box_hi_m"][0]))
    xhi = lambda f: max(abs(f.p["box_lo_m"][0]), abs(f.p["box_hi_m"][0]))
    r = lambda v, k=3: round(v, k)
    return dict(
        mass_kg=r(mass), left_kg=r(side["L"]), right_kg=r(side["R"]), centre_kg=r(side["C"]), sheets=len(fs),
        gauge_mm=r(sum(a * t for a, t in area) / sum(a for a, _ in area)), gauge_min_mm=r(min(f.t for f in fs)),
        gauge_max_mm=r(max(f.t for f in fs)),
        yield_mpa=r(sum(a * y for a, y in ym) / sum(a for a, _ in ym), 1) if ym else None,
        yield_min_mpa=r(min(y for _, y in ym), 1) if ym else None, yield_max_mpa=r(max(y for _, y in ym), 1) if ym else None,
        z_lo=r(min(f.zlo for f in big)), z_hi=r(max(f.zhi for f in big)),
        h_lo=r(min(f.hlo for f in big)), h_hi=r(max(f.hhi for f in big)),
        h_lo_m=r(min(f.hlo for f in big) * L["H"]), h_hi_m=r(max(f.hhi for f in big) * L["H"]),
        x_lo=r(min(xlo(f) for f in big) / L["hw"]), x_hi=r(max(xhi(f) for f in big) / L["hw"]))


def cut(fs, n, t, ax, at, clip=None):
    """the sheets' triangles crossing the plane (axis ax = at): segments (u, v, length, gauge m, flow Pa)"""
    u_, v_ = [k for k in range(3) if k != ax]
    out = []
    for f in fs:
        p = f.p
        if not (p["box_lo_m"][ax] < at < p["box_hi_m"][ax]):
            continue
        th, fl = p["thickness_m"], flow(p)
        for k in range(3 * p["tri_start"], 3 * (p["tri_start"] + p["tri_count"]), 3):
            a, b, c = 4 * t[k], 4 * t[k + 1], 4 * t[k + 2]
            sa, sb, sc = n[a + ax] - at, n[b + ax] - at, n[c + ax] - at
            if (sa < 0) == (sb < 0) == (sc < 0):
                continue
            pts = []
            for i, j, si, sj in ((a, b, sa, sb), (b, c, sb, sc), (c, a, sc, sa)):
                if (si < 0) != (sj < 0):
                    w = si / (si - sj)
                    pts.append((n[i + u_] + w * (n[j + u_] - n[i + u_]), n[i + v_] + w * (n[j + v_] - n[i + v_])))
            if len(pts) == 2:
                mu, mv = (pts[0][0] + pts[1][0]) / 2, (pts[0][1] + pts[1][1]) / 2
                if clip and not (clip[0] <= mu <= clip[1] and clip[2] <= mv <= clip[3]):
                    continue
                out.append((mu, mv, math.dist(pts[0], pts[1]), th, fl, p["id"]))
    return out


def section(fs, skin, n, t, axis):
    """the section of one side's sheets at their middle, across `axis`; None when nothing crosses"""
    ax = AX[axis]
    mass = sum(f.p["mass_kg"] for f in fs)
    at = sum(f.p["centroid_m"][ax] * f.p["mass_kg"] for f in fs) / mass
    if axis == "x" and fs[0].side == "C":  # a member across the car: a quarter of its span off the centre
        at = 0.5 * max(f.p["box_hi_m"][0] for f in fs if f.p["mass_kg"] >= 0.1 * mass)
    segs = cut(fs, n, t, ax, at)
    if not segs:
        return None
    # the member is the sheet with the most steel in the cut and what lies within 40 mm of its box
    by = collections.Counter()
    for s in segs:
        by[s[5]] += s[2] * s[3]
    main = [s for s in segs if s[5] == by.most_common(1)[0][0]]
    box = lambda ss, pad=0.0: (min(s[0] for s in ss) - pad, max(s[0] for s in ss) + pad, min(s[1] for s in ss) - pad, max(s[1] for s in ss) + pad)
    b = box(main, 0.04)
    segs = [s for s in segs if b[0] <= s[0] <= b[1] and b[2] <= s[1] <= b[3]]
    box = box(segs)
    area = sum(s[2] * s[3] for s in segs)
    out = dict(at_m=round(at, 3), w_m=round(box[1] - box[0], 3), h_m=round(box[3] - box[2], 3),
               wall_m=round(sum(s[2] for s in segs), 3), area_cm2=round(area * 1e4, 2),
               force_kn=round(sum(s[2] * s[3] * s[4] for s in segs) / 1e3, 1))
    if skin is not None:
        sk = cut(skin, n, t, ax, at, (box[0] - 0.03, box[1] + 0.03, box[2] - 0.03, box[3] + 0.03))
        out["area_with_skin_cm2"] = round((area + sum(s[2] * s[3] for s in sk)) * 1e4, 2)
        out["force_with_skin_kn"] = round(out["force_kn"] + sum(s[2] * s[3] * s[4] for s in sk) / 1e3, 1)
    return out


def sections(cat, fs, skin, n, t):
    """{axis: the sides' mean section} of a long member"""
    out = {}
    for axis in C.LONG[cat]:
        per = []
        for side in "LRC":
            g = [f for f in fs if f.side == side]
            if len(C.LONG[cat]) > 1:  # cross members across x, long members across z
                g = [f for f in g if (f.dx > f.dz) == (axis == "x")]
            if g:
                s = section(g, [f for f in skin if f.side == side] if cat in C.SKINNED else None, n, t, axis)
                if s:
                    per.append(s)
        if per:
            out[axis] = {k: round(sum(s[k] for s in per) / len(per), 3) for k in per[0] if k != "at_m"}
            out[axis]["sides"] = len(per)
    return out


def spacing(pts, count):
    """median distance to the nearest neighbour, the sample scaled to the join's count (m)"""
    full = len(pts)
    pts = [p for i, p in enumerate(pts) if all(math.dist(p, q) > 0.003 for q in pts[:i])]  # one weld through three sheets
    if len(pts) < 3:
        return None
    count -= full - len(pts)
    nn = sorted(min(math.dist(p, q) for q in pts if q is not p) for p in pts)
    return nn[len(nn) // 2] * (len(pts) - 1) / max(count - 1, len(pts) - 1)


def fastening(m, cls, side):
    """{(part a, part b): counts by kind, per side, spacing} over the joins between classified sheets"""
    out = collections.defaultdict(lambda: dict(kinds=collections.Counter(), L=0.0, R=0.0, C=0.0, sp=[]))
    for j in m["joins"]:
        a, b = cls.get(j["a"]), cls.get(j["b"])
        if not a or not b or a.startswith("other") or b.startswith("other"):
            continue
        e = out[tuple(sorted((a, b)))]
        kind = FAST.get(j["kind"], "other")
        e["kinds"][kind] += j["count"]
        if kind in ("weld", "rigid", "tied"):
            pts = j.get("points_m") or []
            for s, test in (("L", lambda x: x > 0.05), ("R", lambda x: x < -0.05), ("C", lambda x: abs(x) <= 0.05)):
                # without points: the side both sheets are on (a centre sheet takes the other's side)
                sides = {side[j["a"]], side[j["b"]]} - {"C"}
                e[s] += j["count"] * (sum(1 for p in pts if test(p[0])) / len(pts) if pts else (s == (sides.pop() if len(sides) == 1 else "C")))
            sp = spacing(pts, j["count"]) if kind == "weld" else None
            if sp:
                e["sp"].append((sp, j["count"]))
    res = {}
    for (a, b), e in out.items():
        k = e["kinds"]
        fast = k["weld"] + k["rigid"] + k["tied"]
        sp = None
        if e["sp"]:  # the median by connection
            tot, acc = sum(c for _, c in e["sp"]), 0
            for s, c in sorted(e["sp"]):
                acc += c
                if acc >= tot / 2:
                    sp = round(s * 1e3, 1)
                    break
        res[f"{a} | {b}"] = dict(fasteners=fast, **{x: k[x] for x in ("weld", "rigid", "tied", "merged", "joint")},
                                 left=round(e["L"]), right=round(e["R"]), centre=round(e["C"]),
                                 per_side=round((e["L"] + e["R"]) / 2) if e["L"] + e["R"] > e["C"] else fast, spacing_mm=sp)
    return res


def analyse(name, d, ours, out_dir):
    m, n, t = load(d)
    L = C.layout(m)
    fs = [C.Feat(p, L) for p in m["parts"] if C.steel(p)]
    groups = collections.defaultdict(list)
    for f in fs:
        f.cat = C.classify(f, ours)
        groups[f.cat].append(f)
    total = sum(f.p["mass_kg"] for f in fs)
    gm = {c: sum(f.p["mass_kg"] for f in g) for c, g in groups.items()}
    cat_kg = sum(v for c, v in gm.items() if c in C.PARTS)
    named_kg = sum(v for c, v in gm.items() if c.startswith("other_") and c not in ("other_unnamed", "other_brackets"))
    left_kg = gm.get("other_unnamed", 0) + gm.get("other_brackets", 0)
    assert abs(cat_kg + named_kg + left_kg - total) < 1e-6
    parts = {}
    for c, g in groups.items():
        parts[c] = stats(g, L)
        if c in C.LONG:
            parts[c]["section"] = sections(c, g, groups.get("body_side_outer", []), n, t)
    car = dict(name=name, ours=ours, wheelbase_m=round(L["wb"], 3), half_width_m=round(L["hw"], 3), roof_height_m=round(L["H"], 3),
               steel_sheet_kg=round(total, 2), catalog_kg=round(cat_kg, 2), other_named_kg=round(named_kg, 2),
               other_left_kg=round(left_kg, 2), classified_pct=round(100 * (cat_kg + named_kg) / total, 1),
               catalog_pct=round(100 * cat_kg / total, 1), parts=parts,
               fastening=fastening(m, {f.p["id"]: f.cat for f in fs}, {f.p["id"]: f.side for f in fs}))
    # the audit: every part's member sheets
    row = lambda f: f"  - {f.p['name']} | {f.p['mass_kg']:.2f} kg | t {f.t:.2f} | {f.side} | z {f.z:+.2f} h {f.h:.2f} x {f.x:.2f}"
    A = [f"# {name}: classification audit (local, confidential)", "",
         f"wheelbase {L['wb']:.3f} m, half width {L['hw']:.3f} m, roof {L['H']:.3f} m above the ground at y = {L['y0']:.3f}", "",
         f"steel sheet {total:.2f} kg = catalog {cat_kg:.2f} + named other {named_kg:.2f} + left in other {left_kg:.2f} "
         f"(classified {car['classified_pct']} %, catalog alone {car['catalog_pct']} %)", ""]
    for c in C.PARTS + sorted(x for x in groups if x not in C.PARTS):
        g = sorted(groups.get(c, []), key=lambda f: -f.p["mass_kg"])
        A.append(f"## {c}: {gm.get(c, 0):.2f} kg, {len(g)} sheets")
        cap = 40 if c in ("other_unnamed", "other_brackets") else 15 if c.startswith("other") else len(g)
        A += [row(f) for f in g[:cap]] + ([f"  - ... {len(g) - cap} more, {sum(f.p['mass_kg'] for f in g[cap:]):.2f} kg"] if len(g) > cap else []) + [""]
    left = sorted(groups.get("other_unnamed", []) + groups.get("other_brackets", []), key=lambda f: -f.p["mass_kg"])
    A += ["## the 40 heaviest sheets left in other"] + [row(f) for f in left[:40]]
    open(os.path.join(out_dir, f"audit_{name}.md"), "w").write("\n".join(A) + "\n")
    return car


def with_sums(parts):
    """the car's parts plus the sums (mass and sheets only)"""
    out = dict(parts)
    for s, members in C.SUMS.items():
        have = [parts[c] for c in members if c in parts]
        if have:
            out[s] = dict(mass_kg=round(sum(p["mass_kg"] for p in have), 3), sheets=sum(p["sheets"] for p in have))
    return out


def get(part, key):
    """a part's value by a dotted key (section.z.area_cm2)"""
    v = part
    for k in key.split("."):
        v = v.get(k) if isinstance(v, dict) else None
        if v is None:
            return None
    return v


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"


def rng(vals):
    return f"{fmt(min(vals))} to {fmt(max(vals))}" if vals else "-"


def verdict(v, vals):
    if not vals or v is None:
        return "-"
    return "under" if v < min(vals) else "over" if v > max(vals) else "inside"


def gaps(refs, subj):
    """where the subject is furthest from the references' mass range: (kind, part, subject kg, lo, hi, distance kg), worst first"""
    out = []
    sp = with_sums(subj["parts"])
    for c in C.PARTS + list(C.SUMS):
        vals = [p[c]["mass_kg"] for p in (with_sums(r["parts"]) for r in refs) if c in p]
        if len(vals) < 3 or c in C.ONE_SHEET:
            continue
        v = sp.get(c, {}).get("mass_kg", 0.0)
        if v == 0:
            out.append(("missing", c, v, min(vals), max(vals), min(vals)))
        elif v < min(vals) or v > max(vals):
            out.append(("under" if v < min(vals) else "over", c, v, min(vals), max(vals), max(min(vals) - v, v - max(vals))))
    return sorted(out, key=lambda g: (g[0] != "missing", -g[5]))


COLS = [("mass kg", "mass_kg"), ("sheets", "sheets"), ("gauge mm", "gauge_mm"), ("yield MPa", "yield_mpa")]
EXT = [("z front", "z_hi"), ("z rear", "z_lo"), ("h low", "h_lo"), ("h high", "h_hi"), ("h low m", "h_lo_m"),
       ("h high m", "h_hi_m"), ("x in", "x_lo"), ("x out", "x_hi")]
SEC = [("w m", "w_m"), ("h m", "h_m"), ("wall m", "wall_m"), ("area cm2", "area_cm2"), ("area x flow kN", "force_kn"),
       ("with body side cm2", "area_with_skin_cm2"), ("with body side kN", "force_with_skin_kn")]


def sec_rows():
    for c in C.PARTS:
        for axis in C.LONG.get(c, ""):
            yield c, axis, c + (f" (across {axis})" if len(C.LONG[c]) > 1 else "")


def table_md(refs, subj):
    """the local table: a column a car"""
    cars = refs + ([subj] if subj else [])
    P = [with_sums(c["parts"]) for c in cars]
    head = lambda first: [f"| {first} | " + " | ".join(c["name"] for c in cars) + " |", "|---|" + "---:|" * len(cars)]
    M = ["# Reference part table (local, confidential: converted cars' numbers)", "",
         "Made by `tools/vehicle-kit/part_table.py`. Mass is both sides together; (L/R/C) is left, right, centre.", ""]
    M += head("car") + [f"| {k} | " + " | ".join(str(c[k]) for c in cars) + " |" for k in
                        ("wheelbase_m", "half_width_m", "roof_height_m", "steel_sheet_kg", "catalog_kg", "other_named_kg",
                         "other_left_kg", "classified_pct", "catalog_pct")] + [""]
    if subj:
        M += [f"## Where {subj['name']} is furthest from the references (missing parts first, by kg)", "",
              "| | part | subject kg | references kg | distance kg |", "|---|---|---:|---:|---:|"]
        M += [f"| {k} | {c} | {v:.2f} | {lo:.2f} to {hi:.2f} | {d:.2f} |" for k, c, v, lo, hi, d in gaps(refs, subj)] + [""]
    others = sorted({c for p in P for c in p if c.startswith("other_")})
    cell = lambda p, c: f"{p[c]['mass_kg']:.2f} ({p[c]['left_kg']:.1f}/{p[c]['right_kg']:.1f}/{p[c]['centre_kg']:.1f})" if "left_kg" in p.get(c, {}) else fmt(get(p.get(c, {}), "mass_kg"))
    M += ["## Steel mass, kg (L/R/C)", ""] + head("part")
    M += [f"| {c} | " + " | ".join(cell(p, c) for p in P) + " |" for c in C.PARTS + list(C.SUMS) + others] + [""]
    for title, key in COLS[1:] + [("gauge min mm", "gauge_min_mm"), ("gauge max mm", "gauge_max_mm"),
                                  ("yield min MPa", "yield_min_mpa"), ("yield max MPa", "yield_max_mpa")] + EXT:
        M += [f"## {title}", ""] + head("part")
        M += [f"| {c} | " + " | ".join(fmt(get(p.get(c, {}), key)) for p in P) + " |" for c in C.PARTS] + [""]
    M += ["## Sections at the member's middle (" + ", ".join(t for t, _ in SEC) + ")", ""] + head("member")
    for c, axis, label in sec_rows():
        M.append(f"| {label} | " + " | ".join(
            " / ".join(fmt(get(p.get(c, {}), f"section.{axis}.{k}")) for _, k in SEC) for p in P) + " |")
    pairs = collections.Counter()
    for c in cars:
        for k, e in c["fastening"].items():
            pairs[k] += e["fasteners"] + e["merged"]
    M += ["", "## Fastening between parts: fasteners (weld/rigid/tied), per side, merged nodes, spacing mm", ""] + head("pair")
    for k, _ in pairs.most_common():
        fe = lambda e: f"{e['fasteners']} ({e['weld']}/{e['rigid']}/{e['tied']}), {e['per_side']} a side, {e['merged']} merged, {fmt(e['spacing_mm'])} mm" if e else "-"
        M.append(f"| {k} | " + " | ".join(fe(c["fastening"].get(k)) for c in cars) + " |")
    return "\n".join(M) + "\n"


def ranges_md(refs, subj):
    """the committable file: the references' range a part, the subject beside it; no car, no sheet name"""
    R = [with_sums(c["parts"]) for c in refs]
    S = with_sums(subj["parts"]) if subj else {}

    def cells(c, key, flag=True):
        vals = [v for v in (get(p.get(c, {}), key) for p in R) if v is not None]
        sv = get(S.get(c, {}), key)
        if 0 < len(vals) < 3:  # (one or two cars' numbers are not a range: not written)
            return f"fewer than 3 cars | {fmt(sv)}"
        return f"{rng(vals)} | {fmt(sv)}" + (f" {verdict(sv, vals)}" if flag and sv is not None else "")

    n = len(refs)
    M = ["# Vehicle part table: what each body part is in the reference cars", "",
         f"The range of each catalog part across {n} reference cars (four government sedan/crossover/compact",
         "crash models, read as neutral finite-element summaries), and our generated sedan beside it. Made by",
         "`engine/tools/vehicle-kit/part_table.py` (`--ranges`); the per-car tables and the audit of which sheet",
         "went into which part stay local (`engine/out/kit/part-table/`). Do not edit by hand.", "",
         "How to read it:", "",
         "- A part is every steel sheet classified to it, left and right together (inner, outer, reinforcements).",
         "  Models draw boundaries differently (a floor with or without its tunnel, a door frame in the inner or",
         "  apart), so the sums at the end of each table compare more fairly than their members.",
         "- z is a fraction of the wheelbase from the front axle (rear axle -1, nose positive); h a fraction of",
         "  the roof height above the ground; x a fraction of the half width.",
         "- inside / under / over: our sedan against the references' least and most. A part in fewer than three",
         "  cars has no verdict.",
         "- Our sedan's doors, hood and lid are one sheet each (skin and frame together), counted as the outer.", "",
         f"Steel sheet classified to a catalog part or a named other group: {rng([c['classified_pct'] for c in refs])} % of each",
         f"reference car's steel-sheet mass ({rng([c['catalog_pct'] for c in refs])} % to catalog parts alone)."
         + (f" Our sedan: {subj['classified_pct']} %." if subj else ""), ""]
    for group, ps in C.CATALOG + [("Sums", list(C.SUMS)), ("Other steel", sorted({c for p in R for c in p if c.startswith("other_")}))]:
        M += [f"## {group}: mass, sheets, gauge, yield", "",
              "| part | cars | mass kg | sedan | sheets | sedan | gauge mm (by area) | sedan | gauge least to most | yield MPa (by mass) | sedan | yield least to most |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for c in ps:
            have = sum(1 for p in R if c in p)
            glo = [v for v in (get(p.get(c, {}), "gauge_min_mm") for p in R) if v is not None]
            ghi = [v for v in (get(p.get(c, {}), "gauge_max_mm") for p in R) if v is not None]
            ylo = [v for v in (get(p.get(c, {}), "yield_min_mpa") for p in R) if v is not None]
            yhi = [v for v in (get(p.get(c, {}), "yield_max_mpa") for p in R) if v is not None]
            sv = get(S.get(c, {}), "mass_kg")
            mass = cells(c, "mass_kg")
            if sv is None and have >= 3 and c in C.PARTS:
                mass += " in the outer" if c in C.ONE_SHEET else " missing"
            M.append(f"| {c} | {have} of {n} | {mass} | {cells(c, 'sheets', False)} | {cells(c, 'gauge_mm')} | "
                     f"{rng([min(glo), max(ghi)] if have >= 3 and glo else [])} | {cells(c, 'yield_mpa')} | {rng([min(ylo), max(yhi)] if have >= 3 and ylo else [])} |")
        M.append("")
    M += ["## Extent (layout fractions; the range of each bound across the cars, then our sedan's)", "",
          "| part | " + " | ".join(f"{t} | sedan" for t, _ in EXT) + " |", "|---|" + "---:|" * (2 * len(EXT))]
    M += [f"| {c} | " + " | ".join(cells(c, k, False) for _, k in EXT) + " |" for c in C.PARTS] + [""]
    M += ["## Sections of the long members", "",
          "One side's sheets of the member, cut at its middle across its long axis (a member across the car: a",
          "quarter of its span off the centre). w and h are the cut's outer size: across z, w is lateral and h",
          "vertical; across x (a member across the car), w is vertical and h along the car; across y (pillars, a level cut, so a leaning pillar reads",
          "larger than its true section), w is lateral and h along the car. \"With body side\" adds the one-piece",
          "body side's sheet inside the section's box (the references' sills, pillars and roof rails are closed by it).", "",
          "| member | " + " | ".join(f"{t} | sedan" for t, _ in SEC) + " |", "|---|" + "---:|" * (2 * len(SEC))]
    M += [f"| {label} | " + " | ".join(cells(c, f"section.{axis}.{k}", k in ("area_cm2", "force_kn")) for _, k in SEC) + " |"
          for c, axis, label in sec_rows()] + [""]
    M += ["## Fastening between parts", "",
          "Connections between two catalog parts in at least three reference cars: fasteners (spot welds, weld",
          "beams, rigid links, tied nodes; both sides together), a side, the spacing along the seam (median",
          "distance between neighbouring welds; an estimate where a seam has more than 16), and merged mesh",
          "nodes (sheets modelled as one mesh). Our sedan's count beside it.", "",
          "| pair | cars | fasteners | sedan | a side | sedan | spacing mm | merged nodes |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    pairs = collections.defaultdict(list)
    for c in refs:
        for k, e in c["fastening"].items():
            if e["fasteners"] + e["merged"]:
                pairs[k].append(e)
    SF = subj["fastening"] if subj else {}
    for k, es in sorted(pairs.items(), key=lambda kv: -sorted(e["fasteners"] for e in kv[1])[len(kv[1]) // 2]):
        a, b = k.split(" | ")
        if len(es) < 3 and k not in SF:
            continue
        s = SF.get(k)
        if len(es) < 3:  # (one or two cars' numbers are not a range: not written)
            M.append(f"| {a} to {b} | {len(es)} of {n} | fewer than 3 cars | {s['fasteners'] if s else '-'} | - | {s['per_side'] if s else '-'} | - | - |")
            continue
        M.append(f"| {a} to {b} | {len(es)} of {n} | {rng([e['fasteners'] for e in es])} | {s['fasteners'] if s else '-'} | "
                 f"{rng([e['per_side'] for e in es])} | {s['per_side'] if s else '-'} | "
                 f"{rng([e['spacing_mm'] for e in es if e['spacing_mm']])} | {rng([e['merged'] for e in es])} |")
    only = sorted(k for k in SF if k not in pairs)
    if only:
        M += ["", f"Our sedan's summary also joins {len(only)} pairs that no reference fastens directly "
                  f"({sum(SF[k]['fasteners'] for k in only)} fasteners; the local table lists them)."]
    return "\n".join(M) + "\n"


def main():
    t0 = time.time()
    a = sys.argv[1:]
    opt = {}
    for flag in ("--subject", "--out", "--ranges"):
        if flag in a:
            i = a.index(flag)
            opt[flag] = a[i + 1]
            del a[i:i + 2]
    if not a or "--out" not in opt:
        sys.exit(__doc__)
    os.makedirs(opt["--out"], exist_ok=True)
    refs = [analyse(*x.split("=", 1), False, opt["--out"]) for x in a]
    subj = analyse(*opt["--subject"].split("=", 1), True, opt["--out"]) if "--subject" in opt else None
    for c in refs + ([subj] if subj else []):
        print(f"{c['name']:12} steel sheet {c['steel_sheet_kg']:8.2f} kg = catalog {c['catalog_kg']:7.2f} + named other "
              f"{c['other_named_kg']:7.2f} + left in other {c['other_left_kg']:6.2f}   classified {c['classified_pct']} % "
              f"(catalog {c['catalog_pct']} %)")
    json.dump(dict(references=refs, subject=subj), open(os.path.join(opt["--out"], "table.json"), "w"), indent=1)
    open(os.path.join(opt["--out"], "table.md"), "w").write(table_md(refs, subj))
    if "--ranges" in opt:
        open(opt["--ranges"], "w").write(ranges_md(refs, subj))
    if subj:
        for k, c, v, lo, hi, d in gaps(refs, subj)[:12]:
            print(f"  {k:8} {c:60} {v:6.2f} kg against {lo:.2f} to {hi:.2f}")
    print(f"{time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
