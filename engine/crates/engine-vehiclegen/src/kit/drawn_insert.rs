//! The grille and lamp inserts drawn in a bumper cover's openings.
//!
//! A cover's grille is slats moulded into the cover, stacked one above the other behind its
//! openings. The fit records each patch of the cover as a height over its own plane
//! (`tools/vehicle-kit/fit.py`), and slats stacked along that height keep only the outermost, so
//! the drawn cover's grille and fog-lamp openings were empty holes with the bare radiator
//! support standing in them (seen from the front as a grey frame). The cover's own steel and
//! physics never had the slats either: they are thin plastic carrying no load. Here each opening
//! the cover encloses (a hole in a patch's drawn grid not reached from the grid's border) gets a
//! dark insert, the smooth surface across the opening from its rim (`RECESS` behind it), as the
//! real car's black grille and lamp bezels close those openings. Drawing only: no node, beam,
//! mass or collision triangle comes from it.

use glam::DVec3;

use super::shape::Tri;

/// How far behind its opening's rim an insert's middle stands (m).
pub const RECESS: f64 = 0.02;
/// How far behind the cover an insert's rim stands (m). At the cover's surface the insert's rim,
/// a staircase on this module's projection grid, met the cover's smoothed opening edge where the
/// cover curls in at its lip, and the two drew interleaved: a dark comb along every opening.
pub const RIM_BACK: f64 = 0.01;
/// Openings larger than this share of the cover seen from outside are not openings (a cover
/// that is mostly missing is the fit's, not the cover's). It was a quarter: the mid-size twin's
/// front cover is a third openings seen from ahead (grille, lower grille, fog lamps; a real
/// sedan's fascia), so none of its openings got an insert and the radiator support stood in them.
const MOST: f64 = 0.5;

/// The cell of the projection the openings are found on (m).
pub const CELL: f64 = 0.008;

/// The cover's drawn surface seen along `n` (+z for a front cover, -z for a rear): a grid across
/// the car (x, y) of the outermost surface point over each cell, `None` where the cover is not.
/// An opening is bounded by several of the cover's patches, so it is found on the whole cover
/// seen from outside, not in one patch's grid. A cell a crack's width wide (both its opposite
/// neighbours drawn) counts as drawn, so a hairline between patches does not open an opening to
/// the outside.
pub fn seen(m: &Tri, n: DVec3) -> Vec<Vec<Option<DVec3>>> {
    let s = n.z.signum();
    let (mut lo, mut hi) = (DVec3::splat(f64::MAX), DVec3::splat(f64::MIN));
    for v in &m.0 {
        lo = lo.min(*v);
        hi = hi.max(*v);
    }
    if m.1.is_empty() || s == 0.0 {
        return Vec::new();
    }
    let nu = ((hi.x - lo.x) / CELL).ceil() as usize + 3;
    let nv = ((hi.y - lo.y) / CELL).ceil() as usize + 3;
    let (x0, y0) = (lo.x - CELL, lo.y - CELL);
    let mut g: Vec<Vec<Option<DVec3>>> = vec![vec![None; nv]; nu];
    for t in &m.1 {
        let (a, b, c) = (m.0[t[0] as usize], m.0[t[1] as usize], m.0[t[2] as usize]);
        let den = (b.y - c.y) * (a.x - c.x) + (c.x - b.x) * (a.y - c.y);
        if den.abs() < 1e-14 {
            continue;
        }
        let i0 = ((a.x.min(b.x).min(c.x) - x0) / CELL).ceil().max(0.0) as usize;
        let i1 = (((a.x.max(b.x).max(c.x) - x0) / CELL).floor() as usize).min(nu - 1);
        let j0 = ((a.y.min(b.y).min(c.y) - y0) / CELL).ceil().max(0.0) as usize;
        let j1 = (((a.y.max(b.y).max(c.y) - y0) / CELL).floor() as usize).min(nv - 1);
        for i in i0..=i1 {
            let x = x0 + i as f64 * CELL;
            for j in j0..=j1 {
                let y = y0 + j as f64 * CELL;
                let w0 = ((b.y - c.y) * (x - c.x) + (c.x - b.x) * (y - c.y)) / den;
                let w1 = ((c.y - a.y) * (x - c.x) + (a.x - c.x) * (y - c.y)) / den;
                if w0 < -1e-9 || w1 < -1e-9 || w0 + w1 > 1.0 + 1e-9 {
                    continue;
                }
                let z = w0 * a.z + w1 * b.z + (1.0 - w0 - w1) * c.z;
                if g[i][j].is_none_or(|p| (z - p.z) * s > 0.0) {
                    g[i][j] = Some(DVec3::new(x, y, z));
                }
            }
        }
    }
    // a crack's width: a missing cell between two drawn ones, across or along
    let mut out = g.clone();
    for i in 1..nu - 1 {
        for j in 1..nv - 1 {
            if g[i][j].is_none() {
                for (p, q) in [(g[i - 1][j], g[i + 1][j]), (g[i][j - 1], g[i][j + 1])] {
                    if let (Some(p), Some(q)) = (p, q) {
                        out[i][j] = Some(0.5 * (p + q));
                    }
                }
            }
        }
    }
    out
}

/// The inserts of one drawn grid; `n` its outward normal.
pub fn inserts(rows: &[Vec<Option<DVec3>>], n: DVec3) -> Tri {
    let (nu, nv) = (rows.len(), rows.first().map_or(0, Vec::len));
    let mut out: Tri = (Vec::new(), Vec::new());
    if nu < 3 || nv < 3 {
        return out;
    }
    let at = |i: usize, j: usize| i * nv + j;
    // the missing points reached from the border through missing points are outside the cover
    let mut outside = vec![false; nu * nv];
    let mut stack: Vec<(usize, usize)> = (0..nu).flat_map(|i| [(i, 0), (i, nv - 1)]).chain((0..nv).flat_map(|j| [(0, j), (nu - 1, j)])).filter(|&(i, j)| rows[i][j].is_none()).collect();
    while let Some((i, j)) = stack.pop() {
        if outside[at(i, j)] || rows[i][j].is_some() {
            continue;
        }
        outside[at(i, j)] = true;
        for (di, dj) in [(-1i64, 0i64), (1, 0), (0, -1), (0, 1)] {
            let (a, b) = (i as i64 + di, j as i64 + dj);
            if a >= 0 && b >= 0 && (a as usize) < nu && (b as usize) < nv {
                stack.push((a as usize, b as usize));
            }
        }
    }
    let hole: Vec<bool> = (0..nu * nv).map(|k| rows[k / nv][k % nv].is_none() && !outside[k]).collect();
    let holes = hole.iter().filter(|h| **h).count();
    let have = rows.iter().flatten().filter(|p| p.is_some()).count();
    if holes == 0 || holes as f64 > MOST * (holes + have) as f64 {
        return out;
    }
    // the opening's surface: each missing point the mean of its four neighbours, its rim fixed
    // (a harmonic fill, Jacobi), then set back along the normal by its depth into the opening
    let mut p: Vec<DVec3> = (0..nu * nv).map(|k| rows[k / nv][k % nv].unwrap_or(DVec3::ZERO)).collect();
    let mut depth = vec![0.0f64; nu * nv];
    let near = |k: usize| -> Vec<usize> {
        let (i, j) = (k / nv, k % nv);
        let mut v = Vec::with_capacity(4);
        if i > 0 { v.push(k - nv) }
        if i + 1 < nu { v.push(k + nv) }
        if j > 0 { v.push(k - 1) }
        if j + 1 < nv { v.push(k + 1) }
        v
    };
    let idx: Vec<usize> = (0..nu * nv).filter(|&k| hole[k]).collect();
    // a first guess from known neighbours, spreading inward ring by ring
    let mut known: Vec<bool> = (0..nu * nv).map(|k| !hole[k] && rows[k / nv][k % nv].is_some()).collect();
    let mut ring = 0.0;
    loop {
        ring += 1.0;
        let next: Vec<(usize, DVec3)> = idx.iter().filter(|&&k| !known[k]).filter_map(|&k| {
            let ks: Vec<usize> = near(k).into_iter().filter(|&m| known[m]).collect();
            (!ks.is_empty()).then(|| (k, ks.iter().map(|&m| p[m]).sum::<DVec3>() / ks.len() as f64))
        }).collect();
        if next.is_empty() {
            break;
        }
        for (k, q) in next {
            p[k] = q;
            depth[k] = ring;
            known[k] = true;
        }
    }
    for _ in 0..200 {
        let q: Vec<(usize, DVec3)> = idx.iter().filter(|&&k| known[k]).map(|&k| {
            let ks: Vec<usize> = near(k).into_iter().filter(|&m| known[m]).collect();
            (k, ks.iter().map(|&m| p[m]).sum::<DVec3>() / ks.len() as f64)
        }).collect();
        for (k, v) in q {
            p[k] = v;
        }
    }
    // set back: the full recess one cell in from the rim and beyond
    for &k in &idx {
        p[k] -= n * RECESS * depth[k].min(1.0);
    }
    for k in 0..nu * nv {
        if !hole[k] {
            p[k] -= n * RIM_BACK;
        }
    }
    // the insert's cells: every cell of the grid with all four corners drawn or filled and at
    // least one filled
    let mut id = vec![u32::MAX; nu * nv];
    for i in 0..nu - 1 {
        for j in 0..nv - 1 {
            let q = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            if q.iter().all(|&k| hole[k] && known[k] || rows[k / nv][k % nv].is_some()) && q.iter().any(|&k| hole[k]) {
                for &k in &q {
                    if id[k] == u32::MAX {
                        id[k] = out.0.len() as u32;
                        out.0.push(p[k]);
                    }
                }
                out.1.push([id[q[0]], id[q[1]], id[q[2]]]);
                out.1.push([id[q[0]], id[q[2]], id[q[3]]]);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_an_enclosed_opening_and_not_the_outline() {
        // a 10 x 10 flat grid at z = 0 with a 3 x 3 opening in the middle and its corner missing
        let rows: Vec<Vec<Option<DVec3>>> = (0..10).map(|i| (0..10).map(|j| {
            let open = (4..7).contains(&i) && (4..7).contains(&j);
            let corner = i == 0 && j == 0;
            (!open && !corner).then(|| DVec3::new(i as f64 * 0.01, j as f64 * 0.01, 0.0))
        }).collect()).collect();
        let (v, t) = inserts(&rows, DVec3::Z);
        // the opening's 3 x 3 points plus its rim: cells from (3,3) to (7,7), 16 cells
        assert_eq!(t.len(), 32);
        assert!(v.iter().any(|p| (p.z + RECESS).abs() < 1e-12), "the middle is set back");
        assert!(v.iter().all(|p| p.x > 0.025 && p.y > 0.025), "nothing at the missing corner");
        assert!(v.iter().all(|p| p.z <= -RIM_BACK + 1e-12), "the rim stands behind the cover");
    }
}
