//! Closing the cracks between a fitted panel's drawn patches.
//!
//! A pressed part that bends (a bumper cover, a fender, a body side) is fitted as several flat
//! patches, each drawn as its own fine grid (`kit::drawn`). A grid keeps a point only where its
//! patch's surface is, so along a bend each grid stops up to a cell or two short of the line the
//! two patches share, and nothing joins them: drawn, the bend is a dashed dark crack (seen at rest
//! across the front bumper, along a fender's crest and a hood's edges). The real panel is one
//! sheet there. Here each grid's open edge is moved onto the line between it and the nearest open
//! edge of another of the part's grids, when that is within `REACH` cells: both sides meet in the
//! middle. A grid's open edge with no other grid near it (a panel's outline, a lamp's or a
//! grille's opening, a shut line to the next part) does not move. Drawing only: the physics, its
//! nodes and its collision skin are the coarse grid's, untouched.

use glam::DVec3;

use super::shape::Tri;

/// How far apart, in drawn cells, two patches' open edges may be and still be one sheet's bend.
pub const REACH: f64 = 2.5;
/// A point moves only where its way to the other patch is at most this cosine along its own edge.
const ALONG: f64 = 0.75;

/// Each grid's open edges (edges of one triangle only), as vertex index pairs.
fn open_edges(m: &Tri) -> Vec<(u32, u32)> {
    let mut count = std::collections::HashMap::new();
    for t in &m.1 {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            *count.entry((a.min(b), a.max(b))).or_insert(0u32) += 1;
        }
    }
    let mut out: Vec<(u32, u32)> = count.into_iter().filter(|&(_, c)| c == 1).map(|(e, _)| e).collect();
    out.sort_unstable();
    out
}

/// The nearest point to `p` on segment `a`-`b`.
fn on_segment(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let d = b - a;
    let l = d.length_squared();
    if l <= 0.0 {
        return a;
    }
    a + d * ((p - a).dot(d) / l).clamp(0.0, 1.0)
}

/// The median length of the grids' edges: the drawn cell.
fn cell(grids: &[Tri]) -> f64 {
    let mut l: Vec<f64> = grids.iter().flat_map(|m| m.1.iter().map(move |t| (m.0[t[0] as usize] - m.0[t[1] as usize]).length())).collect();
    if l.is_empty() {
        return 0.0;
    }
    l.sort_by(f64::total_cmp);
    l[l.len() / 2]
}

/// Moves every open-edge point of each grid halfway to the nearest open edge of another grid,
/// where that is within `REACH` cells; returns how many points moved. Grids are moved from their
/// positions before any moves, so the result does not depend on the grids' order.
pub fn stitch(grids: &mut [Tri]) -> usize {
    if grids.len() < 2 {
        return 0;
    }
    let reach = REACH * cell(grids);
    if reach <= 0.0 {
        return 0;
    }
    let edges: Vec<Vec<(u32, u32)>> = grids.iter().map(open_edges).collect();
    // each grid's open edges as segments with their boxes' low corners, for a quick reject
    let segs: Vec<Vec<(DVec3, DVec3)>> = grids.iter().zip(&edges).map(|(m, e)| e.iter().map(|&(a, b)| (m.0[a as usize], m.0[b as usize])).collect()).collect();
    let mut moves: Vec<(usize, u32, DVec3)> = Vec::new();
    for (i, m) in grids.iter().enumerate() {
        // each open-edge point's tangent: the sum of its open edges' directions, signed to agree
        let mut tangent: std::collections::BTreeMap<u32, DVec3> = std::collections::BTreeMap::new();
        for &(a, b) in &edges[i] {
            let d = (m.0[b as usize] - m.0[a as usize]).normalize_or_zero();
            for v in [a, b] {
                let t = tangent.entry(v).or_insert(DVec3::ZERO);
                *t += if t.dot(d) < 0.0 { -d } else { d };
            }
        }
        for (&v, t) in &tangent {
            let p = m.0[v as usize];
            let t = t.normalize_or_zero();
            let mut best: Option<(f64, DVec3)> = None;
            for (j, s) in segs.iter().enumerate() {
                if j == i {
                    continue;
                }
                for &(a, b) in s {
                    if (p - a).length() > reach + (b - a).length() {
                        continue;
                    }
                    let q = on_segment(p, a, b);
                    let d = (q - p).length();
                    if d <= reach && best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, q));
                    }
                }
            }
            // (a point of an outline that runs into the bend would be pulled along its own edge:
            // it moves only across its edge, toward the other patch)
            if let Some((_, q)) = best.filter(|&(d, q)| d <= 1e-12 || ((q - p) / d).dot(t).abs() < ALONG) {
                moves.push((i, v, 0.5 * (p + q)));
            }
        }
    }
    for &(i, v, p) in &moves {
        grids[i].0[v as usize] = p;
    }
    moves.len()
}

/// A drawn shut line's width: the gap left between two parts' panels that face each other (m).
pub const SHUT_GAP: f64 = 0.004;
/// How far apart two parts' drawn edges may be and still be one shut line (m).
pub const SHUT_REACH: f64 = 0.04;

/// Narrows the drawn gaps between different parts' panels to [`SHUT_GAP`]. Each fitted grid stops
/// up to a cell or two short of its panel's edge, so where two panels meet at a shut line (hood
/// and cover, fender and headlamp, door and door) the drawing showed a dark band 2-3 cm wide where
/// the real gap is 3-5 mm. Each open-edge point of a grid whose nearest open edge of another
/// part's grid (`owner` differs) is within [`SHUT_REACH`], and lies across its own edge rather
/// than along it, moves toward it by half the excess over [`SHUT_GAP`]; the other side's points
/// do the same, so the two edges stand `SHUT_GAP` apart. Grids move from their positions before
/// any move. Drawing only. Returns how many points moved.
pub fn shut_lines(grids: &mut [&mut Tri], owner: &[usize]) -> usize {
    let edges: Vec<Vec<(u32, u32)>> = grids.iter().map(|m| open_edges(m)).collect();
    let segs: Vec<Vec<(DVec3, DVec3)>> = grids.iter().zip(&edges).map(|(m, e)| e.iter().map(|&(a, b)| (m.0[a as usize], m.0[b as usize])).collect()).collect();
    let mut moves: Vec<(usize, u32, DVec3)> = Vec::new();
    for (i, m) in grids.iter().enumerate() {
        let mut tangent: std::collections::BTreeMap<u32, DVec3> = std::collections::BTreeMap::new();
        for &(a, b) in &edges[i] {
            let d = (m.0[b as usize] - m.0[a as usize]).normalize_or_zero();
            for v in [a, b] {
                let t = tangent.entry(v).or_insert(DVec3::ZERO);
                *t += if t.dot(d) < 0.0 { -d } else { d };
            }
        }
        // each outline point's surface normal (its triangles' area-weighted, signs agreed): a
        // point moves within its panel's surface, so an edge is extended, never bent toward a
        // part that stands above or below it (the hood's front edge over the cover)
        let mut normal: std::collections::BTreeMap<u32, DVec3> = std::collections::BTreeMap::new();
        // and the way back into its own panel (toward its triangles' centres): an edge moves only
        // outward, so a narrow strip's far edge (a cover's grille opening below the hood) is not
        // pulled across the strip to the part beyond it
        let mut inward: std::collections::BTreeMap<u32, DVec3> = std::collections::BTreeMap::new();
        for t in &m.1 {
            let (a, b, c) = (m.0[t[0] as usize], m.0[t[1] as usize], m.0[t[2] as usize]);
            let n = (b - a).cross(c - a);
            let mid = (a + b + c) / 3.0;
            for v in *t {
                if tangent.contains_key(&v) {
                    let e = normal.entry(v).or_insert(DVec3::ZERO);
                    *e += if e.dot(n) < 0.0 { -n } else { n };
                    *inward.entry(v).or_insert(DVec3::ZERO) += mid - m.0[v as usize];
                }
            }
        }
        for (&v, t) in &tangent {
            let p = m.0[v as usize];
            let t = t.normalize_or_zero();
            let nv = normal.get(&v).copied().unwrap_or(DVec3::ZERO).normalize_or_zero();
            let mut best: Option<(f64, DVec3)> = None;
            for (j, s) in segs.iter().enumerate() {
                if owner[j] == owner[i] {
                    continue;
                }
                for &(a, b) in s {
                    if (p - a).length() > SHUT_REACH + (b - a).length() {
                        continue;
                    }
                    let q = on_segment(p, a, b);
                    let d = (q - p).length();
                    if d <= SHUT_REACH && best.is_none_or(|(bd, _)| d < bd) {
                        best = Some((d, q));
                    }
                }
            }
            // the way to the other edge within this panel's surface, and how far that is
            let w = (q_in_plane(p, best.map(|b| b.1), nv)).filter(|w| w.length() > SHUT_GAP);
            if let (Some((d, q)), Some(w)) = (best, w) {
                let l = w.length();
                // (side by side only: an edge above or behind this panel, the hood's front edge
                // over the cover's, is a lap, not a shut line to close)
                let off = (q - p).dot(nv).abs();
                let back = inward.get(&v).copied().unwrap_or(DVec3::ZERO);
                if d > SHUT_GAP && ((q - p) / d).dot(t).abs() < ALONG && off <= 0.5 * l && w.dot(back) < 0.0 {
                    moves.push((i, v, p + w * (0.5 * (l - SHUT_GAP) / l)));
                }
            }
        }
    }
    for &(i, v, p) in &moves {
        grids[i].0[v as usize] = p;
    }
    moves.len()
}

/// The way from `p` to `q` with its component along the unit normal `n` removed.
fn q_in_plane(p: DVec3, q: Option<DVec3>, n: DVec3) -> Option<DVec3> {
    let w = q? - p;
    Some(w - n * w.dot(n))
}

/// Taubin's two steps (a pull toward the neighbours' mean, then a push back slightly larger), so
/// a smoothed outline keeps its length and the panel does not shrink.
const LAMBDA: f64 = 0.5;
const MU: f64 = -0.53;

/// Smooths each open outline of a trimmed grid along itself (`passes` λ/μ pairs): a grid trimmed
/// to its panel's outline cell by cell has a staircase one cell high there (an 8 mm sawtooth
/// along a hood's shut line, a lamp's opening, a cover's top). Each outline point moves toward
/// the mean of its two outline neighbours, so the steps flatten into the line they stand on.
/// A point with other than two outline neighbours (where outlines touch) stays. Drawing only.
pub fn smooth_outline(m: &mut Tri, passes: usize) {
    let mut near: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    for (a, b) in open_edges(m) {
        near.entry(a).or_default().push(b);
        near.entry(b).or_default().push(a);
    }
    let line: Vec<(u32, u32, u32)> = near.iter().filter(|(_, n)| n.len() == 2).map(|(&v, n)| (v, n[0], n[1])).collect();
    for _ in 0..passes {
        for f in [LAMBDA, MU] {
            let to: Vec<(u32, DVec3)> = line
                .iter()
                .map(|&(v, a, b)| {
                    let p = m.0[v as usize];
                    (v, p + f * (0.5 * (m.0[a as usize] + m.0[b as usize]) - p))
                })
                .collect();
            for (v, p) in to {
                m.0[v as usize] = p;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sheet(x0: f64, x1: f64, z: f64, n: usize) -> Tri {
        // a flat strip in x from x0 to x1, y 0 to 0.1, at height z, cells of 0.01 along y
        let rows: Vec<Vec<Option<DVec3>>> = (0..=n).map(|i| (0..=10).map(|j| Some(DVec3::new(x0 + (x1 - x0) * i as f64 / n as f64, j as f64 * 0.01, z))).collect()).collect();
        super::super::prim::grid_trimmed(&rows).unwrap()
    }

    #[test]
    fn closes_a_bend_and_leaves_an_outline() {
        // two patches 1.5 cells apart along x = 0.1 .. 0.115: their facing edges meet in the middle
        let mut g = vec![sheet(0.0, 0.1, 0.0, 10), sheet(0.115, 0.215, 0.0, 10)];
        let moved = stitch(&mut g);
        assert_eq!(moved, 22, "both facing edges' 11 points each, none of the outlines along x");
        for m in &g {
            for p in &m.0 {
                assert!((p.x - 0.1075).abs() < 1e-9 || p.x < 0.095 || p.x > 0.12, "a point between: {p}");
            }
        }
        // the far outlines stay
        assert!(g[0].0.iter().any(|p| p.x == 0.0) && g[1].0.iter().any(|p| (p.x - 0.215).abs() < 1e-12));
    }

    #[test]
    fn smooths_a_staircase_outline() {
        // a flat grid of 1 cm cells trimmed along a 1:2 slope (i + 2j < 38): a staircase edge
        let rows: Vec<Vec<Option<DVec3>>> = (0..40).map(|i| (0..20).map(|j| (i + 2 * j < 38).then(|| DVec3::new(i as f64 * 0.01, j as f64 * 0.01, 0.0))).collect()).collect();
        let mut m = super::super::prim::grid_trimmed(&rows).unwrap();
        let spread = |m: &Tri| -> f64 {
            // the outline points' spread across the slope (x + 2y), away from the grid's sides
            let d: Vec<f64> = open_edges(m).iter().flat_map(|&(a, b)| [a, b]).map(|v| m.0[v as usize]).filter(|p| p.x > 0.06 && p.y > 0.03 && p.x + 2.0 * p.y > 0.3).map(|p| p.x + 2.0 * p.y).collect();
            d.iter().cloned().fold(f64::MIN, f64::max) - d.iter().cloned().fold(f64::MAX, f64::min)
        };
        let before = spread(&m);
        smooth_outline(&mut m, 6);
        assert!(before > 0.009 && spread(&m) < 0.5 * before, "staircase {before} -> {}", spread(&m));
        assert!(m.0.iter().all(|p| p.z == 0.0), "stays in the panel's plane");
    }

    #[test]
    fn narrows_a_shut_line_between_two_parts_to_its_gap() {
        // two parts' panels 20 mm apart along x = 0.1 .. 0.12: their facing edges end SHUT_GAP apart
        let (mut a, mut b) = (sheet(0.0, 0.1, 0.0, 10), sheet(0.12, 0.22, 0.0, 10));
        let moved = shut_lines(&mut [&mut a, &mut b], &[0, 1]);
        assert_eq!(moved, 22);
        let ea = a.0.iter().map(|p| p.x).fold(f64::MIN, f64::max);
        let eb = b.0.iter().map(|p| p.x).fold(f64::MAX, f64::min);
        assert!((eb - ea - SHUT_GAP).abs() < 1e-9, "gap {}", eb - ea);
        // one part's own patches are left to `stitch`
        let (mut c, mut d) = (sheet(0.0, 0.1, 0.0, 10), sheet(0.12, 0.22, 0.0, 10));
        assert_eq!(shut_lines(&mut [&mut c, &mut d], &[0, 0]), 0);
    }

    #[test]
    fn leaves_patches_far_apart() {
        let mut g = vec![sheet(0.0, 0.1, 0.0, 10), sheet(0.2, 0.3, 0.0, 10)];
        let before = g.clone();
        assert_eq!(stitch(&mut g), 0);
        assert_eq!(g, before);
    }
}
