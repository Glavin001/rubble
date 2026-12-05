#!/usr/bin/env python3
"""ISO/TS 18571 objective rating of a crash pulse: how alike two time histories are, 0 to 1.

    python3 -I tools/vehicle-kit/iso18571.py TWIN_DIR[,TWIN_DIR...] REF_DIR [OTHER_REF_DIR ...]

Each DIR holds `<scenario>-<speed>.json` files from `crash_ref` (`car.sh`, `floors.sh`). For each
crash both cars have, the cabin's acceleration (the `reference` location's nodes, the crash's
accelerometer site, from the 1 kHz `fine` series) along the car in the wall and offset crashes
and across it at the side pole (the axis is the crash's, not the larger pulse's: at 80 km/h the
offset car's lateral peak can pass its longitudinal one) is filtered CFC 60 (SAE
J211, two passes) and rated against the reference's, the way crash finite-element models are
validated against tests:

- corridor Z (weight 0.4): inner corridor 5 % of the reference's peak, outer 50 %, exponent 2;
- phase E_P (0.2): the shift that best correlates the two, at most 20 % of the interval;
- magnitude E_M (0.2): after that shift, dynamic time warping, then sum|c - r| / sum|r|,
  0 at 0.5;
- slope E_S (0.2): the same on the derivatives (9-sample moving average), 0 at 2.0.

R = 0.4 Z + 0.2 E_P + 0.2 E_M + 0.2 E_S: above 0.94 excellent, 0.80 good, 0.58 fair, else poor.
The interval runs from the impact (t = 0) to where the reference's filtered pulse has fallen
for good under 5 % of its peak, plus 10 %. A second reference car rated the same way against
the reference is the bar a twin has to beat (a different real car's score). Deviation from the
standard, said here so a number is read right: it samples at 10 kHz, these series are 1 kHz.
Standard library only; prints scores, not the cars' own curves.
"""
import json
import math
import os
import sys

CRASHES = ("S11-56", "S01-64", "S13-32", "S11-80", "S01-80", "S13-80")
GRADES = ((0.94, "excellent"), (0.80, "good"), (0.58, "fair"), (0.0, "poor"))


def cfc(x, dt, c=60.0):
    """SAE J211 channel frequency class filter, forward and backward."""
    wd = 2 * math.pi * c * 2.0775
    wa = math.tan(wd * dt / 2)
    d = 1 + math.sqrt(2) * wa + wa * wa
    a0 = wa * wa / d
    b1 = -2 * (wa * wa - 1) / d
    b2 = (-1 + math.sqrt(2) * wa - wa * wa) / d

    def run(v):
        y = list(v[:2])
        for n in range(2, len(v)):
            y.append(a0 * (v[n] + 2 * v[n - 1] + v[n - 2]) + b1 * y[n - 1] + b2 * y[n - 2])
        return y
    return run(run(x)[::-1])[::-1]


def corridor(c, r):
    peak = max(abs(v) for v in r) or 1e-12
    di, do = 0.05 * peak, 0.5 * peak
    s = 0.0
    for a, b in zip(c, r):
        e = abs(a - b)
        s += 1.0 if e <= di else 0.0 if e >= do else ((do - e) / (do - di)) ** 2
    return s / len(r)


def best_shift(c, r, most):
    def rho(k):
        a = c[k:] if k >= 0 else c[:k]
        b = r[:len(r) - k] if k >= 0 else r[-k:]
        n = len(a)
        ma, mb = sum(a) / n, sum(b) / n
        sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
        sa = math.sqrt(sum((x - ma) ** 2 for x in a))
        sb = math.sqrt(sum((y - mb) ** 2 for y in b))
        return sab / (sa * sb) if sa > 0 and sb > 0 else -1.0
    return max(range(-most, most + 1), key=lambda k: (rho(k), -abs(k)))


def shifted(c, r, k):
    return (c[k:], r[:len(r) - k]) if k >= 0 else (c[:k], r[-k:])


def dtw(c, r):
    n, m = len(c), len(r)
    inf = math.inf
    D = [[inf] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(1, n + 1):
        Di, Dp, ci = D[i], D[i - 1], c[i - 1]
        for j in range(1, m + 1):
            Di[j] = (ci - r[j - 1]) ** 2 + min(Dp[j], Di[j - 1], Dp[j - 1])
    i, j, pc, pr = n, m, [], []
    while i > 0 and j > 0:
        pc.append(c[i - 1])
        pr.append(r[j - 1])
        k = min((D[i - 1][j - 1], 0), (D[i - 1][j], 1), (D[i][j - 1], 2))[1]
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return pc[::-1], pr[::-1]


def smooth_slope(v, dt):
    d = [(v[i + 1] - v[i]) / dt for i in range(len(v) - 1)]
    return [sum(d[max(0, i - 4):i + 5]) / len(d[max(0, i - 4):i + 5]) for i in range(len(d))]


def rate(c, r, dt):
    """(R, Z, E_P, E_M, E_S, shift in samples) of curve c against the reference r."""
    z = corridor(c, r)
    most = int(0.2 * len(r))
    k = best_shift(c, r, most)
    ep = max(0.0, 1 - abs(k) / most) if most else 1.0
    cs, rs = shifted(c, r, k)
    cw, rw = dtw(cs, rs)
    em = max(0.0, 1 - (sum(abs(a - b) for a, b in zip(cw, rw)) / (sum(abs(b) for b in rw) or 1e-12)) / 0.5)
    sc, sr = smooth_slope(cs, dt), smooth_slope(rs, dt)
    es = max(0.0, 1 - (sum(abs(a - b) for a, b in zip(sc, sr)) / (sum(abs(b) for b in sr) or 1e-12)) / 2.0)
    return 0.4 * z + 0.2 * ep + 0.2 * em + 0.2 * es, z, ep, em, es, k


def pulse(d, crash):
    f = os.path.join(d, crash + ".json")
    if not os.path.exists(f):
        return None
    s = json.load(open(f))["series"]["fine"]
    t = s["t_ms"]
    loc = s["bodies"][0]["reference"]
    dt = (t[1] - t[0]) * 1e-3
    i0 = next(i for i, v in enumerate(t) if v >= 0)
    ax = {k: cfc(loc[k], dt)[i0:] for k in ("ax_g", "ay_g")}
    axis = "ay_g" if crash.startswith("S13") else "ax_g"
    return ax[axis], dt, axis


def interval(r):
    peak = max(abs(v) for v in r)
    last = max(i for i, v in enumerate(r) if abs(v) >= 0.05 * peak)
    return min(len(r), int(1.1 * (last + 1)) + 1)


def grade(v):
    return next(g for lim, g in GRADES if v >= lim)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    twins, ref, others = sys.argv[1].split(","), sys.argv[2], sys.argv[3:]
    print("ISO/TS 18571 rating against the reference (cabin pulse, CFC 60; R = 0.4 Z + 0.2 P + 0.2 M + 0.2 S)")
    print(f"  {'crash':7} {'axis':5} {'R':>5} {'Z':>5} {'P':>5} {'M':>5} {'S':>5} {'shift ms':>8}  grade      best other car R")
    allr, allo = [], []
    for c in CRASHES:
        rp = pulse(ref, c)
        if rp is None:
            continue
        r, dt, axis = rp
        n = interval(r)
        r = r[:n]
        rows = []
        for d in twins:
            tp = pulse(d, c)
            if tp is not None and len(tp[0]) >= n:
                rows.append(rate(tp[0][:n], r, dt))
        if not rows:
            continue
        rows.sort()
        R, z, p, m, s, k = rows[len(rows) // 2]
        o = [rate(op[0][:n], r, dt)[0] for op in (pulse(d, c) for d in others) if op is not None and len(op[0]) >= n]
        best = max(o) if o else float("nan")
        allr.append(R)
        allo.append(best)
        print(f"  {c:7} {axis[:2]:5} {R:5.2f} {z:5.2f} {p:5.2f} {m:5.2f} {s:5.2f} {k * dt * 1e3:8.0f}  {grade(R):9}  {best:.2f}"
              + ("" if not o else "  (twin above)" if R > best else "  (twin below)"))
    if allr:
        print(f"  mean R {sum(allr) / len(allr):.2f} ({grade(sum(allr) / len(allr))});"
              f" twin above the best other car on {sum(a > b for a, b in zip(allr, allo))} of {len(allr)} crashes")


if __name__ == "__main__":
    main()
