#!/usr/bin/env python3
"""Where a reduced car's strength runs: the beams that cross cuts across the car, by height.

    python3 -I tools/vehicle-kit/cut_strength.py [--all] [--xmin M] [--band M] [--across LO,HI] CAR_DIR[=LABEL] ... -- CUT ...

CAR_DIR holds a reduced car's `.jbeam` files (`fe_convert --out`, the folder with the `.pc`).
A cut is a plane across the car at CUT metres behind the front axle line's origin (the summary's
z = -CUT; jbeam y = CUT). For each cut and car it prints the yield force (`beamDeform`, kN) of the
beams crossing it on the outer sides (|x| > --xmin, default 0.15 m), summed in height bands
(--band, default 0.1 m), and the total. Only body beams count (both nodes named `b<digit>...`)
unless --all: a cut at an axle otherwise reads the wheel mounts' links, not the body's steel.

`--across LO,HI` cuts along the car instead: a plane at x = CUT (left +), counting the beams
that cross it between LO and HI metres behind the front axle line, by height (what carries a
side impact across the car: floor members, roof bows, headers).

Two reduced cars with the same steel by part can carry it very differently: the reduction
places nodes by the parts' shapes and joins, and a member with no node along it is one long
beam. Compare a twin's cuts with its reference's to find the load path that is missing.
"""
import collections
import glob
import json
import re
import sys


def load(d):
    """(nodes {id: [x, y, z]}, beams [(a, b, options)]) of every jbeam file in `d`"""
    nodes, beams = {}, []
    for f in sorted(glob.glob(d + "/*.jbeam")):
        txt = re.sub(r",(\s*[\]}])", r"\1", re.sub(r"//[^\n]*", "", open(f).read()))
        try:
            j = json.loads(txt)
        except ValueError as e:
            print(f"skip {f}: {e}", file=sys.stderr)
            continue
        for part in j.values():
            opts = {}
            for row in part.get("nodes", [])[1:]:
                if isinstance(row, list) and len(row) >= 4:
                    nodes[row[0]] = row[1:4]
            for row in part.get("beams", [])[1:]:
                if isinstance(row, dict):
                    opts.update(row)
                elif isinstance(row, list) and len(row) >= 2:
                    o = dict(opts)
                    for x in row[2:]:
                        if isinstance(x, dict):
                            o.update(x)
                    beams.append((row[0], row[1], o))
    return nodes, beams


def cut(nodes, beams, y, xmin, band, body, across=None):
    """{height band: (beams, kN)} of the beams crossing jbeam y = `y` (with `across`, x = `y`
    between jbeam y `across[0]` and `across[1]`)"""
    out = collections.defaultdict(lambda: [0, 0.0])
    for a, b, o in beams:
        if a not in nodes or b not in nodes:
            continue
        if body and not (re.match(r"b\d", a) and re.match(r"b\d", b)):
            continue
        pa, pb = nodes[a], nodes[b]
        k = 0 if across else 1
        if (pa[k] - y) * (pb[k] - y) >= 0:
            continue
        t = (y - pa[k]) / (pb[k] - pa[k])
        if across:
            at = pa[1] + t * (pb[1] - pa[1])
            if not across[0] <= at <= across[1]:
                continue
        elif min(abs(pa[0]), abs(pb[0])) <= xmin:
            continue
        h = round((pa[2] + t * (pb[2] - pa[2])) / band) * band
        s = o.get("beamDeform", 0)
        out[round(h, 3)][0] += 1
        out[round(h, 3)][1] += s / 1e3 if isinstance(s, (int, float)) and s < 1e12 else 0.0
    return out


def main():
    a = sys.argv[1:]
    body, xmin, band, across = "--all" not in a, 0.15, 0.1, None
    a = [x for x in a if x != "--all"]
    if "--across" in a:
        i = a.index("--across")
        across = tuple(float(v) for v in a[i + 1].split(","))
        del a[i:i + 2]
    for flag in ("--xmin", "--band"):
        if flag in a:
            i = a.index(flag)
            v = float(a[i + 1])
            del a[i:i + 2]
            xmin, band = (v, band) if flag == "--xmin" else (xmin, v)
    if "--" not in a:
        sys.exit(__doc__)
    i = a.index("--")
    cars = [(c.split("=", 1) + [c.rstrip("/").split("/")[-1]])[:2] for c in a[:i]]
    cuts = [float(x) for x in a[i + 1:]]
    loaded = [(label, load(d)) for d, label in cars]
    for y in cuts:
        res = [(label, cut(n, b, y, xmin, band, body, across)) for label, (n, b) in loaded]
        hs = sorted({h for _, r in res for h in r})
        print(f"cut {y:+.2f} m (kN by height, m)" + "".join(f"{label:>12}" for label, _ in res))
        for h in hs:
            print(f"  h {h:5.2f}" + " " * 22 + "".join(f"{r[h][1]:12.0f}" if h in r else f"{'':12}" for _, r in res))
        print("  total" + " " * 24 + "".join(f"{sum(v[1] for v in r.values()):12.0f}" for _, r in res))


if __name__ == "__main__":
    main()
