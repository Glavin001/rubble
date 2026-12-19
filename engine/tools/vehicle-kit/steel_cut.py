#!/usr/bin/env python3
"""The steel of one catalog part crossing planes across the car, by height: twin against reference.

    python3 -I tools/vehicle-kit/steel_cut.py PART_PREFIX SIDE Z[,Z...] REF_SUMMARY:0 TWIN_SUMMARY:1 [...]

Each summary is `DIR:ours` (ours 1 for a kit build, named by catalog part; 0 for a reference,
classified by `part_classify.py`). For every plane z (metres, the car's axis), the sheets of the
catalog parts starting with PART_PREFIX on SIDE (L, R or C) are cut (`part_table.cut`) and summed
by height above the ground in bands (under 0.6, 0.6-0.9, 0.9-1.2, over 1.2 m): steel area (mm2)
and its yield force (kN), with the sheets that carry most of one band (STEEL_CUT_BAND, default
0.9-1.2; STEEL_CUT_TOP of them, default 5). Read beside
`crash_trace.py` (the same cut in the reduced car): where the steel matches and the beams do not,
the reduction's nodes are the cause, not the fit. Standard library only; prints one car's numbers,
so they stay local.
"""
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import part_classify as C  # noqa: E402
import part_table as PT  # noqa: E402


def band(y):
    return "<0.6" if y < 0.6 else "0.6-0.9" if y < 0.9 else "0.9-1.2" if y < 1.2 else ">1.2"


def main():
    a = sys.argv[1:]
    focus, ntop = os.environ.get("STEEL_CUT_BAND", "0.9-1.2"), int(os.environ.get("STEEL_CUT_TOP", "5"))
    if len(a) < 4:
        sys.exit(__doc__)
    prefix, side, zs = a[0], a[1], [float(z) for z in a[2].split(",")]
    for spec in a[3:]:
        d, ours = spec.rsplit(":", 1)
        m, n, t = PT.load(d)
        L = C.layout(m)
        fs = [C.Feat(p, L) for p in m["parts"] if C.steel(p)]
        for f in fs:
            f.cat = C.classify(f, ours == "1")
        mine = [f for f in fs if f.cat.startswith(prefix) and f.side == side]
        name = {f.p["id"]: f.p["name"] for f in mine}
        print(f"== {d} ({len(mine)} sheets)")
        for z in zs:
            b, who = collections.defaultdict(lambda: [0.0, 0.0]), collections.defaultdict(float)
            for u, v, ln, th, fl, pid in PT.cut(mine, n, t, 2, z):
                k = band(v - L["y0"])
                b[k][0] += ln * th * 1e6
                b[k][1] += ln * th * fl / 1e3
                if k == focus:
                    who[name[pid]] += ln * th * 1e6
            print(f"  z {z:+.2f}: " + "  ".join(f"{k} {s:.0f} mm2 {f:.0f} kN" for k, (s, f) in sorted(b.items())))
            top = sorted(who.items(), key=lambda kv: -kv[1])[:ntop]
            if top:
                print(f"     {focus} m: " + ", ".join(f"{k} {v:.0f}" for k, v in top))


if __name__ == "__main__":
    main()
