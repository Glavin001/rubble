//! What of a cut and trimmed sheet is still sheet. Metal is joined along edges: a crumb that lies
//! by itself, or a flap that hangs by one corner, carries nothing and would only whip about.

use super::net::sides;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// The least of a piece that is a piece in its own right (m²): one even triangle `size` across.
pub fn cell(size: f64) -> f64 {
    0.25 * 3f64.sqrt() * size * size
}

pub fn area(t: [u32; 3], x: &[DVec3]) -> f64 {
    let [a, b, c] = t.map(|i| x[i as usize]);
    0.5 * (b - a).cross(c - a).length()
}

/// The triangles of each piece joined along edges, the largest piece first.
pub fn pieces(tris: &[[u32; 3]], x: &[DVec3]) -> Vec<(f64, Vec<usize>)> {
    let mut up: Vec<usize> = (0..tris.len()).collect();
    fn top(up: &mut [usize], mut i: usize) -> usize {
        while up[i] != i {
            up[i] = up[up[i]];
            i = up[i];
        }
        i
    }
    let mut on: BTreeMap<[u32; 2], usize> = BTreeMap::new();
    for (k, &t) in tris.iter().enumerate() {
        for e in sides(t) {
            let (a, b) = (top(&mut up, *on.entry(e).or_insert(k)), top(&mut up, k));
            up[a] = b;
        }
    }
    let mut out: BTreeMap<usize, (f64, Vec<usize>)> = BTreeMap::new();
    for (k, &t) in tris.iter().enumerate() {
        let piece = out.entry(top(&mut up, k)).or_default();
        piece.0 += area(t, x);
        piece.1.push(k);
    }
    let mut out: Vec<_> = out.into_values().collect();
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// Which triangles stay: those of pieces of at least `least`, and of smaller ones that alone hold
/// one of the corners `held`.
pub fn stays(tris: &[[u32; 3]], x: &[DVec3], least: f64, held: &BTreeSet<u32>) -> Vec<bool> {
    let mut stay = vec![false; tris.len()];
    let mut left = held.clone();
    for (area, piece) in pieces(tris, x) {
        let corners = || piece.iter().flat_map(|&k| tris[k]);
        if area >= least || corners().any(|i| left.contains(&i)) {
            corners().for_each(|i| {
                left.remove(&i);
            });
            piece.iter().for_each(|&k| stay[k] = true);
        }
    }
    stay
}
