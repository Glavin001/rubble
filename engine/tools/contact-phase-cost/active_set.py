#!/usr/bin/env python3
"""An exact active-set solve's work on dumped velocity-contact solves (a measurement;
`docs/continuous-contact-design.md`, "A direct solve's cost").

  uv run --with numpy python tools/contact-phase-cost/active_set.py DIR [DIR ...]

Lawson-Hanson on the QP min ½λᵀAλ + cᵀλ, λ ≥ 0 (A = J M⁻¹ Jᵀ, c = J v + b): the free set's
equations solved by least squares (A is singular there: near-copy rows), a step back to the
bound when a free impulse turns negative, the most violated bound row freed next. Prints the
rows, the final free set, the additions and removals (each a factor update on the GPU) and the
residual.
"""
import sys
import numpy as np

def load(d):
    r = np.fromfile(f"{d}/rows.bin", dtype="<f4").reshape(-1, 12)
    io = np.fromfile(f"{d}/io.bin", dtype="<f4").reshape(-1, 4)
    k = r[:, :4].copy().view("<u4").astype(int)
    w, n, b = r[:, 4:8].astype(float), r[:, 8:11].astype(float), r[:, 11].astype(float)
    J = np.zeros((len(b), 3 * len(io)))
    for i in range(len(b)):
        for q in range(4):
            J[i, 3 * k[i, q]:3 * k[i, q] + 3] += w[i, q] * n[i]
    Mi = np.repeat(io[:, 3].astype(float), 3)
    return (J * Mi) @ J.T, J @ io[:, :3].astype(float).reshape(-1) + b

for d in sys.argv[1:]:
    A, c = load(d)
    R = len(c)
    lam = np.zeros(R)
    F = np.zeros(R, bool)
    adds = removes = 0
    tol = 1e-9 * max(1.0, np.abs(c).max())
    for outer in range(4 * R):
        g = A @ lam + c
        cand = np.where(~F & (g < -tol))[0]
        if len(cand) == 0:
            break
        F[cand[np.argmin(g[cand])]] = True
        adds += 1
        while True:
            idx = np.where(F)[0]
            z = np.zeros(R)
            z[idx] = np.linalg.lstsq(A[np.ix_(idx, idx)], -c[idx], rcond=1e-12)[0]
            if (z[idx] >= -1e-15).all():
                lam = np.maximum(z, 0)
                break
            neg = idx[z[idx] < 0]
            t = np.min(lam[neg] / (lam[neg] - z[neg]))
            lam = lam + t * (z - lam)
            out = F & (lam <= 1e-14)
            removes += int(out.sum())
            F &= ~out
            lam[~F] = 0
    g = A @ lam + c
    sc = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300))
    idx = np.where(F)[0]
    ev = np.linalg.eigvalsh((A * sc[:, None] * sc[None, :])[np.ix_(idx, idx)]) if len(idx) else np.array([1.0])
    print(f"{d}: rows {R}, free {F.sum()} (scaled condition {ev.max() / max(ev.min(), 1e-300):.1e}), additions {adds}, removals {removes}, worst closing {-min(g.min(), 0):.1e} m/s, worst λ·g {np.abs(lam * g).max():.1e}")

# Primal-dual active set (Hintermüller-Ito-Kunisch 2002, a semismooth Newton): each iteration the
# free set is every row with λ + σ·(Aλ + c)·(−1) > 0, i.e. pushing or closing; its equations solved
# at once (least squares), the rest at 0. Iterations until the set repeats; the free set's size
# and condition (scaled) at the end. `PDAS=1` runs it.
import os
if os.environ.get("PDAS") == "1":
    for d in sys.argv[1:]:
        A, c = load(d)
        R = len(c)
        s = 1 / np.sqrt(np.maximum(np.diag(A), 1e-300))
        A, c = A * s[:, None] * s[None, :], c * s
        lam = np.zeros(R)
        F = c < 0
        seen = []
        for it in range(60):
            idx = np.where(F)[0]
            lam = np.zeros(R)
            if len(idx):
                lam[idx] = np.linalg.lstsq(A[np.ix_(idx, idx)], -c[idx], rcond=1e-10)[0]
            g = A @ lam + c
            Fn = (lam - g) > 1e-12
            if (Fn == F).all():
                break
            key = Fn.tobytes()
            if key in seen:
                it = -it
                break
            seen.append(key)
            F = Fn
        idx = np.where(F)[0]
        ev = np.linalg.eigvalsh(A[np.ix_(idx, idx)]) if len(idx) else np.array([1.0])
        g = A @ lam + c
        print(f"PDAS {d}: rows {R}, iterations {it + 1 if it >= 0 else 'cycle at ' + str(-it)}, free {len(idx)}, cond {ev.max() / max(ev.min(), 1e-300):.1e}, worst closing {-min(g.min(), 0):.1e}, negative λ {-min(lam.min(), 0):.1e}")

# The clusters (`CLUSTERS=1`): rows joined through shared nodes; Lawson-Hanson run on each
# cluster alone (clusters are independent problems), its changes counted. The sequential depth
# on a GPU solving clusters in parallel is the largest cluster's changes.
def lh(A, c):
    R = len(c); lam = np.zeros(R); F = np.zeros(R, bool); ch = 0
    tol = 1e-9 * max(1.0, np.abs(c).max())
    for _ in range(4 * R):
        g = A @ lam + c
        cand = np.where(~F & (g < -tol))[0]
        if len(cand) == 0:
            break
        F[cand[np.argmin(g[cand])]] = True; ch += 1
        while True:
            idx = np.where(F)[0]; z = np.zeros(R)
            z[idx] = np.linalg.lstsq(A[np.ix_(idx, idx)], -c[idx], rcond=1e-12)[0]
            if (z[idx] >= -1e-15).all():
                lam = np.maximum(z, 0); break
            neg = idx[z[idx] < 0]; t = np.min(lam[neg] / (lam[neg] - z[neg]))
            lam = lam + t * (z - lam); out = F & (lam <= 1e-14); ch += int(out.sum()); F &= ~out; lam[~F] = 0
    return ch, F.sum()
if os.environ.get("CLUSTERS") == "1":
    for d in sys.argv[1:]:
        r = np.fromfile(f"{d}/rows.bin", dtype="<f4").reshape(-1, 12)
        k = r[:, :4].copy().view("<u4").astype(int); w = r[:, 4:8]
        A, c = load(d); R = len(c)
        parent = list(range(R)); owner = {}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        for i in range(R):
            for q in range(4):
                if w[i, q] != 0:
                    j = owner.setdefault(k[i, q], i)
                    parent[find(i)] = find(j)
        comps = {}
        for i in range(R):
            comps.setdefault(find(i), []).append(i)
        res = sorted((lh(A[np.ix_(m, m)], c[m]) + (len(m),) for m in comps.values()), reverse=True)
        print(f"CLUSTERS {d}: {len(comps)} clusters, total changes {sum(x[0] for x in res)}, largest by changes (changes, free, rows): {res[:4]}")

# Batched additions (`BATCH=1`): each change frees every violated bound row that shares no node
# (A_ij = 0) with a row already chosen in that change, most violated first; removals as before.
# The sequential depth is the changes.
if os.environ.get("BATCH") == "1":
    for d in sys.argv[1:]:
        A, c = load(d)
        R = len(c); lam = np.zeros(R); F = np.zeros(R, bool); steps = adds = 0
        tol = 1e-9 * max(1.0, np.abs(c).max())
        for _ in range(4 * R):
            g = A @ lam + c
            cand = np.where(~F & (g < -tol))[0]
            if len(cand) == 0:
                break
            picked = []
            for i in cand[np.argsort(g[cand])]:
                if all(A[i, j] == 0.0 for j in picked):
                    picked.append(i)
            F[picked] = True; steps += 1; adds += len(picked)
            while True:
                idx = np.where(F)[0]; z = np.zeros(R)
                z[idx] = np.linalg.lstsq(A[np.ix_(idx, idx)], -c[idx], rcond=1e-12)[0]
                if (z[idx] >= -1e-15).all():
                    lam = np.maximum(z, 0); break
                neg = idx[z[idx] < 0]; t = np.min(lam[neg] / (lam[neg] - z[neg]))
                lam = lam + t * (z - lam); out = F & (lam <= 1e-14); F &= ~out; lam[~F] = 0; steps += 1
        g = A @ lam + c
        print(f"BATCH {d}: rows {R}, changes {steps} (rows added {adds}), free {F.sum()}, worst closing {-min(g.min(), 0):.1e}, worst λ·g {np.abs(lam * g).max():.1e}")
