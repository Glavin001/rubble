#!/usr/bin/env python3
"""Where a car shortens along its length in a crash, independent of where its gauges' nodes sit.

    python3 -I tools/vehicle-kit/zband.py OUTLINES.json [Y_LO Y_HI]

OUTLINES.json is `crash_outlines ... --positions`'s. The car's nodes in 0.2 m bands by their
place before impact (metres back from the front-most node; only those Y_LO to Y_HI high when
given), and at each moment each band's mean travel along the car relative to the rearmost band's
(mm): the crush at a depth is the front band's figure less that band's. Two cars' gauges can
start from different points (a low bumper node against a radiator support's top); the bands
compare the same depths. Standard library only; the output is local.
"""
import json, sys
ms = json.load(open(sys.argv[1]))['moments']
ylo, yhi = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (-9, 9)
P0 = ms[0]['positions'][0]
zmax = max(p[2] for p in P0)
idx = [i for i, p in enumerate(P0) if ylo <= p[1] <= yhi]
band = lambda i: int((zmax - P0[i][2]) / 0.2)
nb = max(band(i) for i in idx) + 1
for m in ms[1:]:
    P = m['positions'][0]
    mean = []
    for b in range(nb):
        s = [P[i][2] - P0[i][2] for i in idx if band(i) == b]
        mean.append(sum(s) / len(s) if s else None)
    ref = next(x for x in reversed(mean) if x is not None)
    print(f"{m['name']:9}", ' '.join('   -' if x is None else f"{1000*(x-ref):+5.0f}" for x in mean))
print('band m   ', ' '.join(f"{0.2*b:5.1f}" for b in range(nb)))
