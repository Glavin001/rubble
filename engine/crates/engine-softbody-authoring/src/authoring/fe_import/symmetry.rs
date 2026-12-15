//! Mirror symmetry by construction (rulebook N13): a beam and its mirror image get the same
//! yield, a node and its mirror image (of the same group) the same mass.
//!
//! Why it is needed even with every rule a function of the geometry alone: the real cuts are
//! not exactly symmetric (a wall's polyline starts on one side, so its strips split and their
//! Winter widths differ by a few per cent; float sums run in a different order on each side),
//! and a centre-plane piece is equidistant from a chord and its image (the strength module's
//! ties are shared, [`super::strength_wire::TIE`], and the mass's, [`super::mass`]). The pair
//! takes the MEAN of the two: the sum over a symmetric pair (a station's Σ yield·cos, Y1; a
//! group's mass, M4) is unchanged, so no beam is given more than the pair's own steel. Mass is
//! averaged only within a group (a left and a right door each keep their own FE mass, M4);
//! yields also across mirrored groups (a right door's beam and its left twin's).
//!
//! A node with no image (an FE part not symmetric: its image off the steel, `nodes::place`)
//! keeps its own values.

use super::draft::Draft;
use std::collections::HashMap;

/// Every node's mirror image (the node at (-x, y, z), the 0.1 mm grid), itself on the plane.
fn images(d: &Draft) -> Vec<Option<usize>> {
    (0..d.nodes.len()).map(|i| d.mirror(i)).collect()
}

/// A node and its image of the same group take the mean of their masses. Returns the pairs.
pub fn masses(d: &mut Draft) -> usize {
    let im = images(d);
    let mut n = 0;
    for (i, j) in im.iter().enumerate() {
        let Some(j) = *j else { continue };
        if j <= i || d.nodes[j].group != d.nodes[i].group {
            continue;
        }
        let m = 0.5 * (d.nodes[i].mass + d.nodes[j].mass);
        d.nodes[i].mass = m;
        d.nodes[j].mass = m;
        n += 1;
    }
    n
}

/// A stop and its mirror image take the mean of their precompressions (their gaps, as a
/// fraction of the length: the real gaps differ by the FE mesh's asymmetry). Returns the pairs.
pub fn precomp(d: &mut Draft) -> usize {
    let im = images(d);
    let key = |a: usize, b: usize| (a.min(b), a.max(b));
    let by: HashMap<(usize, usize), usize> = d.beams.iter().enumerate().map(|(k, b)| (key(b.a, b.b), k)).collect();
    let mut n = 0;
    let ks: Vec<usize> = d.precomp.keys().copied().collect();
    for k in ks {
        let (a, b) = (d.beams[k].a, d.beams[k].b);
        let (Some(ma), Some(mb)) = (im[a], im[b]) else { continue };
        let Some(&m) = by.get(&key(ma, mb)) else { continue };
        if m <= k {
            continue;
        }
        if let (Some(&x), Some(&y)) = (d.precomp.get(&k), d.precomp.get(&m)) {
            // the mean of the gaps: the lengths are equal to the 0.1 mm grid
            let v = 0.5 * (x + y);
            d.precomp.insert(k, v);
            d.precomp.insert(m, v);
            n += 1;
        }
    }
    n
}

/// A beam with a yield and its mirror image take the mean of their yields. Returns the pairs.
pub fn yields(d: &mut Draft) -> usize {
    yields_where(d, |_, _| true)
}

/// A late local change must leave all other panels and hardware intact. Both
/// beams of the mirrored pair must belong to the selected set.
pub(super) fn yields_where(d: &mut Draft, selected: impl Fn(&Draft, &super::draft::DBeam) -> bool) -> usize {
    let im = images(d);
    let key = |a: usize, b: usize| (a.min(b), a.max(b));
    let by: HashMap<(usize, usize), usize> = d.beams.iter().enumerate().map(|(k, b)| (key(b.a, b.b), k)).collect();
    let mut n = 0;
    for k in 0..d.beams.len() {
        let (a, b) = (d.beams[k].a, d.beams[k].b);
        let (Some(ma), Some(mb)) = (im[a], im[b]) else { continue };
        let Some(&m) = by.get(&key(ma, mb)) else { continue };
        if m <= k || !selected(d, &d.beams[k]) || !selected(d, &d.beams[m]) {
            continue;
        }
        if let (Some(x), Some(y)) = (d.beams[k].yield_n, d.beams[m].yield_n) {
            let v = 0.5 * (x + y);
            d.beams[k].yield_n = Some(v);
            d.beams[m].yield_n = Some(v);
            n += 1;
        }
    }
    n
}
