#!/usr/bin/env python3
"""Measurement: how far a car's nodes move relative to (a) its mean translation, (b) its best
rigid motion (Horn's quaternion fit), over intervals of k dumps (vehicle_lab AB_DUMP). Pure Python."""
import math, struct, sys

def load(path):
    b = open(path, "rb").read()
    a = struct.unpack(f"{len(b) // 4}f", b)
    nv = int(a[0]); counts = [int(c) for c in a[1:1 + nv]]; total = sum(counts)
    body = a[1 + nv:]
    n = len(body) // (3 * total)
    frames = [[(body[(f * total + i) * 3], body[(f * total + i) * 3 + 1], body[(f * total + i) * 3 + 2]) for i in range(total)] for f in range(n)]
    offs = [0]
    for c in counts:
        offs.append(offs[-1] + c)
    return frames, offs

def mean(p):
    n = len(p)
    return tuple(sum(q[k] for q in p) / n for k in range(3))

def rot_from_quat(q):
    w, x, y, z = q
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]

def fit(x, y):
    cx, cy = mean(x), mean(y)
    S = [[0.0] * 3 for _ in range(3)]
    for p, q in zip(x, y):
        a = [p[k] - cx[k] for k in range(3)]; b = [q[k] - cy[k] for k in range(3)]
        for i in range(3):
            for j in range(3):
                S[i][j] += a[i] * b[j]
    (sxx, sxy, sxz), (syx, syy, syz), (szx, szy, szz) = S
    N = [[sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
         [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
         [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
         [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]]
    # largest eigenvector by power iteration on N + c I
    c = sum(abs(v) for r in N for v in r) + 1.0
    q = [1.0, 0.0, 0.0, 0.0]
    for _ in range(200):
        nq = [sum((N[i][j] + (c if i == j else 0.0)) * q[j] for j in range(4)) for i in range(4)]
        s = math.sqrt(sum(v * v for v in nq)); q = [v / s for v in nq]
    R = rot_from_quat(q)
    return cx, cy, R

def resid(x, y):
    d = [tuple(q[k] - p[k] for k in range(3)) for p, q in zip(x, y)]
    md = mean(d)
    tr = [math.dist(e, md) for e in d]
    cx, cy, R = fit(x, y)
    r = []
    for p, q in zip(x, y):
        a = [p[k] - cx[k] for k in range(3)]
        z = [sum(R[i][j] * a[j] for j in range(3)) + cy[i] for i in range(3)]
        r.append(math.dist(z, q))
    return tr, r

def pct(v, p):
    s = sorted(v); return s[min(len(s) - 1, int(p / 100 * len(s)))]

path = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 8
frames, offs = load(path)
print(f"{path}: {len(frames)} states, {len(offs) - 1} vehicles, {steps} passes apart")
for k in (1, 2, 4, 8, 12):
    if k >= len(frames):
        break
    T, Rr = [], []
    for v in range(len(offs) - 1):
        x = frames[0][offs[v]:offs[v + 1]]; y = frames[k][offs[v]:offs[v + 1]]
        tr, r = resid(x, y)
        T += tr; Rr += r
    f = lambda a, t: 100 * sum(1 for e in a if e > t) / len(a)
    print(f"  {k * steps:4d} passes: translation only: >2.5cm {f(T, .025):5.1f}%  >5cm {f(T, .05):5.1f}%  p99 {pct(T, 99) * 100:6.2f} cm  max {max(T) * 100:7.2f} cm | rigid: >2.5cm {f(Rr, .025):5.1f}%  >5cm {f(Rr, .05):5.1f}%  p99 {pct(Rr, 99) * 100:6.2f} cm  max {max(Rr) * 100:7.2f} cm")
