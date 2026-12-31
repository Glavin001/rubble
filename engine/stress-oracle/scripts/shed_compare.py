#!/usr/bin/env python3
"""Two traces of `lost_support_shed --trace` side by side: where they first break different
joints, and how close to its limit the joint was that decided it.

    shed_compare.py BASE OTHER [--frames N]
    shed_compare.py BASE.inside OTHER.inside      (what the solver did within one step)

A frame's line: joints broken in each, chunks whose largest failure index differs by more than
one part in 10^6, the largest relative difference among chunks at an index over 0.1, and the
index nearest 1 in each trace. While both hold the same joints, a difference of the size of
rounding times the solve's condition is a platform's arithmetic; a joint whose index is nearer to
1 than that difference breaks on one and holds on the other. With `--inside` a line is a moment
of the step: the largest difference of a piece's velocity (m/s) and of a joint's load over its
strength, whose they are, and the joints that let go in one only."""

import argparse


def read(path):
    out = {}
    for line in open(path):
        f, worst, gone = line.rstrip("\n").split("\t")
        out[int(f)] = ([float(x) for x in worst.split()], {int(x) for x in gone.split()})
    return out


def moments(path):
    out = []
    for line in open(path):
        t, *rest = line.rstrip("\n").split("\t")
        pieces, joints = {}, {}
        for r in rest:
            name, *v = r.split(" ")
            (pieces if name[0] == "p" else joints)[int(name[1:])] = [float(x) for x in v]
        out.append((float(t), pieces, joints))
    return out


def inside(base, other):
    print("time ms    piece: largest velocity difference      joint: largest load difference          let go: base/other, not the same")
    for (t, p, j), (_, q, k) in zip(moments(base), moments(other)):
        far = max(((max(abs(a - b) for a, b in zip(p[c][3:], q[c][3:])), c) for c in p if c in q), default=(0.0, None))
        load = max(((abs(j[b][0] % 2.0 - k[b][0] % 2.0), b) for b in j if b in k), default=(0.0, None))
        gone = [{b for b in x if x[b][0] >= 2.0} for x in (j, k)]
        apart = sorted(gone[0] ^ gone[1])
        only = sorted(set(p) ^ set(q))
        b = load[1]
        print(f"{1e3 * t:8.3f} {far[1]!s:>6}: {far[0]:.2e} of {max(abs(x) for c in p for x in p[c][3:]):.2e}   {b!s:>6}: {load[0]:.2e} ({j[b][0]:.5f}, {k[b][0]:.5f})   {len(gone[0])}/{len(gone[1])} {apart[:8]}" + (f"  pieces of one only {only[:8]}" if only else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("other")
    ap.add_argument("--frames", type=int, default=6, help="frames to print either side of the first difference")
    a = ap.parse_args()
    if a.base.endswith(".inside"):
        return inside(a.base, a.other)
    base, other = read(a.base), read(a.other)
    frames = sorted(set(base) & set(other))
    first = next((f for f in frames if base[f][1] != other[f][1]), None)
    print("frame broken base/other  differ  largest difference  nearest to 1: base, other")
    for f in frames:
        if abs(f - (frames[-1] if first is None else first)) > a.frames:
            continue
        (x, gx), (y, gy) = base[f], other[f]
        d = [abs(p - q) / max(p, q) for p, q in zip(x, y) if max(p, q) > 0.1]
        near = [min(v, key=lambda i: abs(i - 1.0)) for v in (x, y)]
        print(f"{f:5} {len(gx):6}/{len(gy):<6} {sum(e > 1e-6 for e in d):12} {max(d, default=0.0):19.2e}  {near[0]:.7f}, {near[1]:.7f}")
    if first is None:
        print("the same joints break in every frame")
        return
    (x, gx), (y, gy) = base[first], other[first]
    print(f"first difference: frame {first}; only in base {sorted(gx - gy)}, only in other {sorted(gy - gx)}")
    for k, (p, q) in enumerate(zip(x, y)):
        if (p >= 1.0) != (q >= 1.0):
            print(f"  chunk {k}: {p:.7f} against {q:.7f} (the limit is 1)")


if __name__ == "__main__":
    main()
