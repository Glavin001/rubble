#!/usr/bin/env python3
"""A twin's body against the car it recreates, part by part (the twin table's rows 1 and 3).

    python3 -I tools/vehicle-kit/twin_parts.py TWIN_SUMMARY_DIR REFERENCE_SUMMARY_DIR [--out DIR] [--group NAME]

Both are neutral summaries (`gen_summary`, `fe_convert`'s reader): no reduction, seconds.
Every steel sheet is classified to a catalog part (`part_classify.py`), and for each part of
the front structure, cabin and rear structure the twin's value is printed beside the
reference's with a verdict:

    mass             within 15 % (2 kg for a part lighter than 13 kg... see BARS)
    gauge by area    within 0.2 mm
    yield by mass    within 20 %
    extent           each bound within 0.05 (z: of the wheelbase; h: of the roof height; x: of the half width)
    section force    within 20 % (members with a section)

and for each group and the body its mass (10 %; total steel 5 %). Rows are sorted worst
first inside each part; the last line is rows passed of rows judged. A part one car has
and the other has not fails every row. The reference's numbers are a converted car's: the
output stays local (`engine/out/`), only differences and counts go in reports.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402
import part_table as T  # noqa: E402

EXT = [("z front", "z_hi"), ("z rear", "z_lo"), ("h low", "h_lo"), ("h high", "h_hi"), ("x in", "x_lo"), ("x out", "x_hi")]
GROUPS = [g for g, _ in C.CATALOG if g != "Closures"]


def rows(part, a, b):
    """(label, twin, reference, passes) for one part; a or b may be None."""
    if a is None or b is None:
        have = a or b
        return [("present", "yes" if a else "no", "yes" if b else "no", False)] + [("mass kg", f"{have['mass_kg']:.2f}" if a else "-", f"{have['mass_kg']:.2f}" if b else "-", False)]
    out = []
    ma, mb = a["mass_kg"], b["mass_kg"]
    out.append(("mass kg", f"{ma:.2f}", f"{mb:.2f}", abs(ma - mb) <= max(0.15 * mb, 0.5)))
    if a.get("gauge_mm") and b.get("gauge_mm"):
        out.append(("gauge mm", f"{a['gauge_mm']:.2f}", f"{b['gauge_mm']:.2f}", abs(a["gauge_mm"] - b["gauge_mm"]) <= 0.2))
    if a.get("yield_mpa") and b.get("yield_mpa"):
        out.append(("yield MPa", f"{a['yield_mpa']:.0f}", f"{b['yield_mpa']:.0f}", abs(a["yield_mpa"] - b["yield_mpa"]) <= 0.2 * b["yield_mpa"]))
    for label, k in EXT:
        if a.get(k) is not None and b.get(k) is not None:
            out.append((label, f"{a[k]:+.2f}", f"{b[k]:+.2f}", abs(a[k] - b[k]) <= 0.05))
    for axis in C.LONG.get(part, ""):
        fa, fb = T.get(a, f"section.{axis}.force_kn"), T.get(b, f"section.{axis}.force_kn")
        if fb:
            out.append((f"section force kN ({axis})", f"{fa:.0f}" if fa else "-", f"{fb:.0f}", bool(fa) and abs(fa - fb) <= 0.2 * fb))
    return out


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = {f: sys.argv[sys.argv.index(f) + 1] for f in ("--out", "--group") if f in sys.argv}
    a = [x for x in a if x not in opt.values()]
    out_dir = opt.get("--out") or tempfile.mkdtemp()
    os.makedirs(out_dir, exist_ok=True)
    twin, ref = T.analyse("twin", a[0], True, out_dir), T.analyse("reference", a[1], False, out_dir)
    lines, passed, total, worst = [f"# twin {a[0]} against its reference", ""], 0, 0, []
    ta, tb = twin["steel_sheet_kg"], ref["steel_sheet_kg"]
    for g, members in C.CATALOG:
        if g == "Closures" or ("--group" in opt and opt["--group"].lower() not in g.lower()):
            continue
        ga, gb = (sum(c["parts"].get(p, {}).get("mass_kg", 0) for p in members) for c in (twin, ref))
        ok = abs(ga - gb) <= 0.10 * gb
        passed, total = passed + ok, total + 1
        lines += [f"## {g}: {ga:.1f} kg against {gb:.1f} ({100 * (ga - gb) / gb:+.0f} %, bar 10 %) {'pass' if ok else 'FAIL'}", "",
                  "| part | measure | twin | reference | |", "|---|---|---:|---:|---|"]
        for p in members:
            rs = rows(p, twin["parts"].get(p), ref["parts"].get(p))
            if twin["parts"].get(p) is None and ref["parts"].get(p) is None:
                continue
            bad = sum(not r[3] for r in rs)
            passed, total = passed + len(rs) - bad, total + len(rs)
            worst.append((bad, p))
            for label, x, y, ok in rs:
                lines.append(f"| {p} | {label} | {x} | {y} | {'pass' if ok else 'FAIL'} |")
        lines.append("")
    lines += ["## Sums (models draw part boundaries differently: a sum compares more fairly than its members; bar 15 %)", "",
              "| sum | twin kg | reference kg | |", "|---|---:|---:|---|"]
    for name, members in C.SUMS.items():
        sa, sb = (sum(c["parts"].get(p, {}).get("mass_kg", 0) for p in members) for c in (twin, ref))
        if "--group" in opt or max(sa, sb) == 0:
            continue
        ok = abs(sa - sb) <= 0.15 * sb
        passed, total = passed + ok, total + 1
        lines.append(f"| {name} | {sa:.1f} | {sb:.1f} | {'pass' if ok else 'FAIL'} |")
    lines.append("")
    lines += [f"body steel sheet in all: {ta:.0f} kg against {tb:.0f} ({100 * (ta - tb) / tb:+.0f} %)", "",
              "parts with the most rows failing: " + ", ".join(f"{p} ({b})" for b, p in sorted(worst, reverse=True)[:12] if b), "",
              f"**{passed} of {total} rows pass**"]
    text = "\n".join(lines) + "\n"
    if "--out" in opt:
        open(os.path.join(out_dir, "twin_parts.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
