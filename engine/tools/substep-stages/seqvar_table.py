#!/usr/bin/env python3
"""The census's in-sequence variants (RUBBLE_STAGES_SEQ_VARIANTS=1 with the rubble_reps patch):
per launch a (as is), b (its workgroups walked twice in one launch), c (launched twice), z (an
empty indirect launch), and the split: work = b - a, whole second launch = c - a, fixed of a
second launch = c - b, first launch's start = a - (b - a). Per row: the substep's sums.

    python3 tools/substep-stages/seqvar_table.py LOG [--sub N]
"""
import re
import sys

args = sys.argv[1:]
log = args.pop(0)
sub = int(args[args.index("--sub") + 1]) if "--sub" in args else 17
R = re.compile(r"^\[(\w+)\]\s+census seqvar s(\d+) (.*?) \[([^\]]*)\]: a (\S+) b (\S+) c (\S+) z (\S+) us")
rows = {}
for line in open(log, errors="replace"):
    m = R.match(line)
    if m and int(m[2]) == sub:
        f = lambda v: None if v == "-" else float(v)
        rows.setdefault(m[1], []).append((m[3].replace("explicit ", ""), m[4].replace("explicit_beams_", ""), f(m[5]), f(m[6]), f(m[7]), f(m[8])))
for row, ls in rows.items():
    print(f"\n### {row}, substep {sub} (µs, in sequence)\n")
    print("| dispatch | module | a as is | b work twice | c launched twice | z empty | work b-a | second launch c-a | c-b | start a-(b-a) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    sa = sz = sft = scb = 0.0
    for name, mod, a, b, c, z in ls:
        sa += a
        if b is None or z is None:
            print(f"| {name} | {mod} | {a} | - | {c} | {z} | | | | |")
            continue
        work, sec, cb, start = b - a, c - a, c - b, a - (b - a)
        sz += min(a, z)
        # (A second pass that repeats the work: b - a at least an empty launch's z. Then
        # a - (b - a) - z is what the first pass pays beyond z: first touch.)
        repeats = work >= z and work >= 0.5 * (a - z)
        ft = max(start - z, 0.0) if repeats else None
        if ft is not None:
            sft += ft
        if a > z + 3:
            scb += cb
        print(f"| {name} | {mod} | {a:.1f} | {b:.1f} | {c:.1f} | {z:.1f} | {work:.1f} | {sec:.1f} | {cb:.1f} | "
              f"{start:.1f}{'' if repeats else ' (pass two repeats no work)'} |")
    print(f"\nsum a {sa:.0f} µs; every launch's start-up (min(a, z)) {sz:.0f} µs ({sz / sa * 100:.0f} %); first touch where measurable "
          f"(a - (b - a) - z) {sft:.0f} µs ({sft / sa * 100:.0f} %); c - b over working launches {scb:.0f} µs")
