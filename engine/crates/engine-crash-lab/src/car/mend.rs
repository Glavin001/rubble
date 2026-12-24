//! Takes the slivers out of a sheet sewn from patches: sides much shorter than a cell, and
//! needles.

use super::net::{key, on_line, Mesh};
use glam::DVec3;
use std::collections::BTreeSet;

/// Sides shorter than this share of a cell are drawn together.
const SHORT: f64 = 0.25;
/// Needles whose point is nearer the far side than this share are laid into it.
const THIN: f64 = 0.12;

/// Mends a sheet; held corners stay where they are. Returns which point each became.
pub fn mend(m: &mut Mesh, held: &BTreeSet<u32>, size: f64) -> Vec<u32> {
    let mut to: Vec<u32> = (0..m.x.len() as u32).collect();
    // Every step takes away a point or a triangle's worth of sliver; the limit is for safety.
    for _ in 0..20 * m.t.len() {
        if !(shorten(m, held, SHORT * size, &mut to) || flatten(m, THIN * size)) {
            break;
        }
    }
    for i in 0..to.len() {
        while to[to[i] as usize] != to[i] {
            to[i] = to[to[i] as usize];
        }
    }
    to
}

/// Drops triangles without three corners, and all but one of those with the same three.
pub fn tidy(m: &mut Mesh) {
    let mut seen = BTreeSet::new();
    m.t.retain(|t| {
        let mut same = *t;
        same.sort();
        same[0] != same[1] && same[1] != same[2] && seen.insert(same)
    });
}

fn shorten(m: &mut Mesh, held: &BTreeSet<u32>, short: f64, to: &mut [u32]) -> bool {
    let x = |i: u32| m.x[i as usize];
    let long = |e: &[u32; 2]| x(e[0]).distance(x(e[1]));
    let on = m.on();
    let free = |e: &&[u32; 2]| long(e) < short && !e.iter().all(|i| held.contains(i));
    let Some(&[a, b]) = on
        .keys()
        .filter(free)
        .min_by(|a, b| long(a).total_cmp(&long(b)))
    else {
        return false;
    };
    let edge: BTreeSet<u32> = on
        .iter()
        .filter(|e| e.1.len() == 1)
        .flat_map(|e| *e.0)
        .collect();
    let [stay, go] = if held.contains(&b) { [b, a] } else { [a, b] };
    let p = if held.contains(&stay) {
        x(stay)
    } else if edge.contains(&a) != edge.contains(&b) {
        x(if edge.contains(&a) { a } else { b })
    } else {
        0.5 * (x(a) + x(b))
    };
    m.x[stay as usize] = p;
    to[go as usize] = stay;
    for t in &mut m.t {
        *t = t.map(|i| if i == go { stay } else { i });
    }
    tidy(m);
    true
}

fn flatten(m: &mut Mesh, thin: f64) -> bool {
    let needle = |t: [u32; 3]| {
        (0..3).find_map(|c| {
            let (a, b, tip) = (t[(c + 1) % 3], t[(c + 2) % 3], t[c]);
            let [p, q, r]: [DVec3; 3] = [a, b, tip].map(|i| m.x[i as usize]);
            let on = on_line(r, p, q);
            let inside = on != p && on != q;
            (inside && on.distance(r) < thin).then_some((a, b, tip))
        })
    };
    let Some((k, (a, b, tip))) = (0..m.t.len()).find_map(|k| Some((k, needle(m.t[k])?))) else {
        return false;
    };
    m.t.swap_remove(k);
    // What else is on the far side is cut at the tip.
    for k in 0..m.t.len() {
        let t = m.t[k];
        if t.contains(&a) && t.contains(&b) {
            let swap = |from: u32| t.map(|i| if i == from { tip } else { i });
            m.t[k] = swap(a);
            m.t.push(swap(b));
        }
    }
    debug_assert!(!m.on().contains_key(&key(a, b)));
    tidy(m);
    true
}
