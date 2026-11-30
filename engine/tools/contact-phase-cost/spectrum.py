#!/usr/bin/env python3
"""A dumped velocity-contact solve's conditioning (a measurement; `DAT_DUMP_ROWS`,
`docs/continuous-contact-design.md`, "Why the hard solves converge slowly").

  uv run --with numpy python tools/contact-phase-cost/spectrum.py DIR [DIR ...]

For each dump: the LCP λ ≥ 0 ⟂ Aλ + c ≥ 0 (A = J M⁻¹ Jᵀ, c = J v + b) solved to f64 by
projected Gauss-Seidel sweeps, then the Jacobi-scaled matrix on the solution's free set: its
size, J's rank there (independent constraints), the smallest nonzero and largest eigenvalues.
"""
import sys
import numpy as np

def load(d):
    r = np.fromfile(f"{d}/rows.bin", dtype="<f4").reshape(-1, 12)
    io = np.fromfile(f"{d}/io.bin", dtype="<f4").reshape(-1, 4)
    k = r[:, :4].copy().view("<u4").astype(int)
    return k, r[:, 4:8].astype(float), r[:, 8:11].astype(float), r[:, 11].astype(float), io[:, :3].astype(float), io[:, 3].astype(float)

for d in sys.argv[1:]:
    k, w, n, b, v0, im = load(d)
    R, N = len(b), len(im)
    J = np.zeros((R, 3 * N))
    for i in range(R):
        for q in range(4):
            J[i, 3 * k[i, q]:3 * k[i, q] + 3] += w[i, q] * n[i]
    Mi = np.repeat(im, 3)
    A = (J * Mi) @ J.T
    c = J @ v0.reshape(-1) + b
    dg = np.diag(A).copy()
    lam = np.zeros(R)
    for sweep in range(20000):
        for i in range(R):
            if dg[i] > 0:
                lam[i] = max(0.0, lam[i] - (A[i] @ lam + c[i]) / dg[i])
        if sweep % 200 == 199:
            g = A @ lam + c
            res = max(np.max(np.abs(np.minimum(g, 0))), np.max(np.abs(lam * g)))
            if res < 1e-10:
                break
    g = A @ lam + c
    F = lam > 1e-12
    s = 1 / np.sqrt(np.where(dg > 0, dg, 1))
    As = (A * s[:, None]) * s[None, :]
    ev = np.linalg.eigvalsh(As[np.ix_(F, F)]) if F.any() else np.array([0.0])
    rank = np.linalg.matrix_rank(J[F], tol=1e-6 * np.abs(J).max()) if F.any() else 0
    evp = ev[ev > 1e-9 * ev.max()]
    evall = np.linalg.eigvalsh(As)
    evallp = evall[evall > 1e-9 * evall.max()]
    gersh = np.max(np.abs(As).sum(1))
    print(f"{d}: rows {R} nodes {N} | sweeps {sweep + 1}, residual {max(np.max(-np.minimum(g,0)), np.max(np.abs(lam*g))):.1e} | "
          f"free {F.sum()} rank {rank} | free face: eig max {ev.max():.2f} min>0 {evp.min():.2e} cond {ev.max()/evp.min():.1e}, zero eigs {len(ev)-len(evp)} | "
          f"all rows: eig max {evall.max():.2f} (Gershgorin {gersh:.1f}) min>0 {evallp.min():.2e}, zero eigs {len(evall)-len(evallp)} | max λ {lam.max():.3g}")
