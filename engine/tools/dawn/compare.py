#!/usr/bin/env python3
"""Two Dawn runs' GPU time a step, side by side (T4, Dawn, directional).

    engine/tools/dawn/compare.py A.json B.json [--from STEP] [--to STEP]

A and B are world_ab.mjs RESULTs (engine/out/dawn/TAG.json) of the same scene and steps:
two lossless settings (--side) or two builds, bit-exact results on, so step k is the same
state in both. Prints, for the whole step (World timestamps) and its explicit_frame: the
median, p90, p99, max and sum of each, B/A, and the median of the per-step ratios.
Also the state hashes at each moment when both runs have them (two-build compares).
"""
import json
import sys


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def main() -> None:
    args = sys.argv[1:]
    lo, hi = 0, 1 << 30
    if "--from" in args:
        i = args.index("--from"); lo = int(args[i + 1]); del args[i:i + 2]
    if "--to" in args:
        i = args.index("--to"); hi = int(args[i + 1]); del args[i:i + 2]
    a, b = (json.load(open(p)) for p in args[:2])
    sa = {r[0]: (r[1], r[2]) for r in a.get("perStep", []) if lo <= r[0] < hi}
    sb = {r[0]: (r[1], r[2]) for r in b.get("perStep", []) if lo <= r[0] < hi}
    common = sorted(set(sa) & set(sb))
    print(f"steps paired: {len(common)} ({lo}..{min(hi, max(common) + 1) if common else '-'})   A: {args[0]}   B: {args[1]}")
    for name, k in (("step", 0), ("explicit_frame", 1)):
        xa = [sa[s][k] for s in common]
        xb = [sb[s][k] for s in common]
        if not xa or not any(xa):
            continue
        print(f"{name:15} {'A':>9} {'B':>9} {'B/A':>6}")
        for lab, f in (("median", lambda x: q(x, .5)), ("p90", lambda x: q(x, .9)), ("p99", lambda x: q(x, .99)),
                       ("max", max), ("sum", sum)):
            va, vb = f(xa), f(xb)
            print(f"  {lab:13} {va:9.2f} {vb:9.2f} {vb / va if va else float('nan'):6.3f}")
        r = [y / x for x, y in zip(xa, xb) if x > 0]
        print(f"  {'paired median':13} {'':9} {'':9} {q(r, .5):6.3f}")
    for ma, mb in zip(a.get("moments", []), b.get("moments", [])):
        if "hash" in ma and "hash" in mb:
            same = [x == y for x, y in zip(ma["hash"], mb["hash"])]
            print(f"hash at step {ma['step']}: {'identical' if all(same) else 'DIFFERENT'} "
                  f"({sum(same)}/{len(same)} cars equal)")


if __name__ == "__main__":
    main()
