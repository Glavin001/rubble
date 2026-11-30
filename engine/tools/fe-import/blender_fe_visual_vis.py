"""Visibility of FE triangles by orthographic depth buffers from many directions (numpy).

Each triangle is sampled (its centroid; a big one at the centroids of an n x n
subdivision so samples are at most 0.8 of a cell apart). For each view direction the
samples are projected onto a grid of `cell` metres, the nearest depth per cell kept
(`np.minimum.at`), and a sample is visible when it lies within a tolerance of that depth
(1.5 mm plus half a cell times the slope of its triangle to the view, so a surface seen
obliquely does not hide itself). A triangle's visible share in a pass is the best share of
its samples over the pass's directions; the side it was seen from votes on its outward
normal (weighted by pass).
"""

import numpy as np


def tri_geometry(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    cr = np.cross(b - a, c - a)
    ln = np.linalg.norm(cr, axis=1)
    area = 0.5 * ln
    nrm = cr / np.maximum(ln, 1e-20)[:, None]
    cen = (a + b + c) / 3.0
    e = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                  np.linalg.norm(a - c, axis=1)], 1)
    return nrm.astype(np.float32), area, cen.astype(np.float32), e.max(1)


def directions(kind):
    """View vectors (pointing into the scene). 'all': the 26 of a cube; 'upper': those not
    looking up from below; 'few': the 14 axes and corners."""
    out = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                if (i, j, k) == (0, 0, 0):
                    continue
                if kind == "few" and sum(abs(x) for x in (i, j, k)) == 2:
                    continue
                v = np.array([i, j, k], np.float64)
                v /= np.linalg.norm(v)
                if kind == "upper" and v[1] > 0.25:
                    continue
                out.append(v)
    return out


def make_samples(P, T, maxedge, cell):
    """(points, triangle of each point)."""
    n = np.clip(np.ceil(maxedge / (0.8 * cell)), 1, 12).astype(np.int32)
    pts, own = [], []
    for k in np.unique(n):
        ids = np.nonzero(n == k)[0]
        bary = []
        for i in range(k):
            for j in range(k - i):
                bary.append(((i + 1 / 3) / k, (j + 1 / 3) / k))
                if i + j <= k - 2:
                    bary.append(((i + 2 / 3) / k, (j + 2 / 3) / k))
        bary = np.array(bary, np.float32)
        a, b, c = P[T[ids, 0]], P[T[ids, 1]], P[T[ids, 2]]
        for u, v in bary:
            pts.append((a + u * (b - a) + v * (c - a)).astype(np.float32))
            own.append(ids)
    return np.concatenate(pts), np.concatenate(own).astype(np.int32)


class Visibility:
    def __init__(self, P, T, cell):
        self.nrm, self.area, self.cen, maxedge = tri_geometry(P, T)
        self.cell = cell
        self.S, self.own = make_samples(P, T, maxedge, cell)
        self.ntri = len(T)
        self.nsamp = np.bincount(self.own, minlength=self.ntri).astype(np.float32)

    def run(self, active_tri, dirs, vote_weight=0.0, votes=None, below=None, sides=None):
        """Best visible share per triangle over `dirs` with only `active_tri` drawn.
        With `below` (a list of booleans per direction) returns (share above, share below).
        `sides` (ntri x 2): the best share seen from the side the triangle's normal points to
        (column 0) and from behind it (column 1), kept as a maximum over calls."""
        act = active_tri[self.own]
        S, own = self.S[act], self.own[act]
        best = np.zeros(self.ntri, np.float32)
        best_b = np.zeros(self.ntri, np.float32) if below is not None else None
        if len(S) == 0:
            return (best, best_b) if below is not None else best
        cell = self.cell
        for di, v in enumerate(dirs):
            v = v.astype(np.float32)
            t = np.array([0, 1, 0], np.float32) if abs(v[1]) < 0.9 else np.array([1, 0, 0], np.float32)
            u = np.cross(v, t); u /= np.linalg.norm(u)
            w = np.cross(v, u)
            pu, pw, d = S @ u, S @ w, S @ v
            iu = ((pu - pu.min()) / cell).astype(np.int64)
            iw = ((pw - pw.min()) / cell).astype(np.int64)
            key = iu * (int(iw.max()) + 1) + iw
            z = np.full(int(key.max()) + 1, np.inf, np.float32)
            np.minimum.at(z, key, d)
            cs = np.abs(self.nrm[own] @ v)
            tan = np.sqrt(np.maximum(1 - cs * cs, 0)) / np.maximum(cs, 0.24)
            tol = 0.0015 + 0.5 * cell * tan
            vis = d <= z[key] + tol
            share = np.bincount(own[vis], minlength=self.ntri).astype(np.float32) / np.maximum(self.nsamp, 1)
            if sides is not None:
                back = (self.nrm @ v) > 0
                np.maximum(sides[:, 0], np.where(back, 0, share), out=sides[:, 0])
                np.maximum(sides[:, 1], np.where(back, share, 0), out=sides[:, 1])
            if below is not None and below[di]:
                np.maximum(best_b, share, out=best_b)
            else:
                np.maximum(best, share, out=best)
            if votes is not None and vote_weight:
                wgt = vote_weight / 3.0 if (below is not None and below[di]) else vote_weight
                seen = share > 0.25
                side = -np.sign(self.nrm[seen] @ v)
                votes[seen] += wgt * side * share[seen]
        return (best, best_b) if below is not None else best


def part_shares(share, tri_part, area, nparts):
    """Area-weighted visible share per part index."""
    tot = np.bincount(tri_part, weights=area, minlength=nparts)
    vis = np.bincount(tri_part, weights=area * share, minlength=nparts)
    return vis / np.maximum(tot, 1e-12)
