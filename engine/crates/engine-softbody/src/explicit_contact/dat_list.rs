//! Continuous contact's broad phase ([`super::Dat`]): every pair of surface features close enough at
//! a step's start to meet in it, in a fixed order. The exact distance decides what is listed; the
//! boxes only leave out what cannot pass it, so how they are searched changes nothing.

use super::{bounds, clearance, close_pairs, fq, vel, Dat, DatStats, Rec, Surface};
use glam::Vec3;
use std::cell::OnceCell;

/// Primitives' boxes in a tree: split at the middle of the widest axis down to [`LEAF`] boxes.
pub(super) struct Boxes {
    leaves: Vec<([f32; 3], [f32; 3], u32)>,
    /// Depth first, the lower half behind its parent: a box, the node after its branch, and the
    /// leaves it holds (none: a branch).
    nodes: Vec<([f32; 3], [f32; 3], u32, [u32; 2])>,
    /// The largest coordinate (the distances' rounding).
    far: f32,
}

const LEAF: usize = 4;

fn meet(l: &[f32; 3], h: &[f32; 3], lo: &[f32; 3], hi: &[f32; 3]) -> bool {
    (h[0] >= lo[0])
        & (l[0] <= hi[0])
        & (h[1] >= lo[1])
        & (l[1] <= hi[1])
        & (h[2] >= lo[2])
        & (l[2] <= hi[2])
}

impl Boxes {
    pub(super) fn new(boxes: impl Iterator<Item = (Vec3, Vec3)>) -> Self {
        let leaves: Vec<_> = boxes
            .enumerate()
            .map(|(k, (lo, hi))| (lo.to_array(), hi.to_array(), k as u32))
            .collect();
        let mut tree = Self {
            nodes: Vec::with_capacity(leaves.len()),
            leaves,
            far: 0.0,
        };
        if !tree.leaves.is_empty() {
            tree.split(0, tree.leaves.len());
            let (lo, hi) = (Vec3::from(tree.nodes[0].0), Vec3::from(tree.nodes[0].1));
            tree.far = lo.abs().max(hi.abs()).max_element();
        }
        tree
    }

    fn split(&mut self, from: usize, to: usize) {
        let part = &mut self.leaves[from..to];
        let (mut lo, mut hi) = (part[0].0, part[0].1);
        for (l, h, _) in part.iter() {
            for c in 0..3 {
                (lo[c], hi[c]) = (lo[c].min(l[c]), hi[c].max(h[c]));
            }
        }
        let at = self.nodes.len();
        let leaf = to - from <= LEAF;
        self.nodes.push((
            lo,
            hi,
            0,
            if leaf {
                [from as u32, to as u32]
            } else {
                [0; 2]
            },
        ));
        if !leaf {
            let size = [0, 1, 2].map(|c| hi[c] - lo[c]);
            let axis = (1..3).fold(0, |a, b| if size[b] > size[a] { b } else { a });
            let half = part.len() / 2;
            part.select_nth_unstable_by(half, |a, b| {
                (a.0[axis] + a.1[axis]).total_cmp(&(b.0[axis] + b.1[axis]))
            });
            self.split(from, from + half);
            self.split(from + half, to);
        }
        self.nodes[at].2 = self.nodes.len() as u32;
    }

    /// The primitives from number `from` on whose boxes come within `r` of the box `lo hi`,
    /// ascending: every one closer than `r`, whatever the rounding, and some farther.
    pub(super) fn near(&self, lo: Vec3, hi: Vec3, r: f32, from: u32, out: &mut Vec<u32>) {
        out.clear();
        let far = self.far.max(lo.abs().max(hi.abs()).max_element());
        let r = Vec3::splat(r * 1.001 + 32.0 * f32::EPSILON * far);
        let (lo, hi) = ((lo - r).to_array(), (hi + r).to_array());
        let mut k = 0;
        while let Some((l, h, next, held)) = self.nodes.get(k) {
            if !meet(l, h, &lo, &hi) {
                k = *next as usize;
                continue;
            }
            k += 1;
            for (l, h, id) in &self.leaves[held[0] as usize..held[1] as usize] {
                if meet(l, h, &lo, &hi) && *id >= from {
                    out.push(*id);
                }
            }
        }
        out.sort_unstable();
    }
}

/// Every listed pair at the step's start `x0` (point-triangle, edge-edge; between vehicles
/// within r_q of their paint, within one vehicle sharing no node),
/// in a fixed order: vehicle a, vehicle b, then a's nodes or edges ascending, b's primitives
/// ascending.
#[allow(clippy::too_many_arguments)]
pub(super) fn list_pairs(
    dat: &mut Dat,
    x0: &[Vec<Vec3>],
    surf: &[Surface],
    off: &[Vec<Vec3>],
    reach: &[f32],
    refs: &[(Vec3, Vec3)],
    own_reach: &mut [f32],
    st: &mut DatStats,
) -> Vec<Rec> {
    let r_q = dat.r_q;
    dat.near.clear();
    let mut recs: Vec<Rec> = Vec::new();
    // Pairs are listed within r_q of their paint (the gap less the two sides' offsets).
    let mo: Vec<f32> = off
        .iter()
        .map(|o| o.iter().map(|v| v.length()).fold(0.0f32, f32::max))
        .collect();
    let boxes: Vec<(Vec3, Vec3)> = surf
        .iter()
        .enumerate()
        .map(|(v, s)| bounds(s.external.iter().map(|&i| x0[v][i as usize])))
        .collect();
    let mut found = Vec::new();
    let nv = x0.len();
    let none: Vec<Vec<Vec3>> = vec![Vec::new(); nv];
    if dat.self_contact {
        dat.checked.resize(nv, false);
        for v in 0..nv {
            if !dat.checked[v] {
                dat.first.resize(nv, Vec::new());
                dat.first[v] = x0[v].clone();
                if let Err(e) = clearance(close_pairs(&x0[v], &surf[v], dat.self_gap), dat.self_gap)
                {
                    panic!("vehicle {v}: {e}");
                }
                dat.checked[v] = true;
            }
        }
    }
    // (Each vehicle's trees, built once a listing.)
    let tris: Vec<OnceCell<Boxes>> = (0..nv).map(|_| OnceCell::new()).collect();
    let edges: Vec<[OnceCell<Boxes>; 2]> = (0..nv).map(|_| Default::default()).collect();
    for a in 0..nv {
        for b in 0..nv {
            let ((alo, ahi), (blo, bhi)) = (boxes[a], boxes[b]);
            // A car against itself: its own pairs sharing no node, at thickness 0 (its
            // collision surface never passes through itself).
            let own = a == b;
            let apart = |a: usize, b: usize| vel::relative_travel(refs, a, b);
            // (A car's own: the largest relative motion of any vehicle near enough to touch it,
            // whose impulses can shove its surface this step.)
            let near = |a: usize, c: usize| {
                let ((alo, ahi), (clo, chi)) = (boxes[a], boxes[c]);
                let r = Vec3::splat(r_q + mo[a] + mo[c]);
                c != a && !((alo - r).cmpgt(chi).any() || (clo - r).cmpgt(ahi).any())
            };
            let apart_ab = if own {
                (0..nv)
                    .filter(|&c| near(a, c))
                    .map(|c| apart(a, c))
                    .fold(0.0f32, f32::max)
            } else {
                apart(a, b)
            };
            let r_q = r_q.min(vel::search_reach(reach, a, b, apart_ab));
            if own {
                own_reach[a] = r_q;
            }
            let floor = dat.pressure_floor(own);
            let (mo_a, mo_b) = if own { (0.0, 0.0) } else { (mo[a], mo[b]) };
            let radius = (r_q + mo_a + mo_b).max(r_q + floor);
            let off: &[Vec<Vec3>] = if own { &none } else { off };
            let r = Vec3::splat(radius);
            if (own && !dat.self_contact)
                || (alo - r).cmpgt(bhi).any()
                || (blo - r).cmpgt(ahi).any()
            {
                continue;
            }
            if a < b {
                dat.near.push((a, b));
            }
            // a's nodes against b's triangles (both orders run: every node of both).
            let (sa, sb) = (&surf[a], &surf[b]);
            let tris = tris[b].get_or_init(|| {
                Boxes::new(
                    sb.tris
                        .iter()
                        .map(|tri| bounds(tri.map(|i| x0[b][i as usize]))),
                )
            });
            for &i in if own {
                sa.own_points(dat.laws())
            } else {
                &sa.external
            } {
                let p = x0[a][i as usize];
                tris.near(p, p, radius, 0, &mut found);
                for &k in &found {
                    let tri = sb.tris[k as usize];
                    if own && tri.contains(&i) {
                        continue;
                    }
                    let [q0, q1, q2] = tri.map(|j| x0[b][j as usize]);
                    let (c, cw) = fq::closest_on_triangle(p, q0, q1, q2);
                    if (p - c).length_squared() < radius.powi(2) {
                        let neg = tri.map(|j| (b, j));
                        let mut rec = Rec::new(&neg, &cw, &[(a, i)], &[1.0], c, p, off);
                        if own {
                            rec.d = sa.own_gap(&dat.first[a], i, tri, dat.self_gap);
                        }
                        if rec.g < rec.d.max(floor) + r_q {
                            st.pairs_vt += 1;
                            recs.push(rec);
                        }
                    }
                }
            }
            // Edge pairs once (a < b).
            if a > b {
                continue;
            }
            let shared = own || std::ptr::eq(sb.contact_edges(true), sb.contact_edges(false));
            let edges = edges[b][usize::from(shared)].get_or_init(|| {
                Boxes::new(
                    sb.contact_edges(own)
                        .iter()
                        .map(|e| bounds(e.map(|i| x0[b][i as usize]))),
                )
            });
            for (ke, e) in sa.contact_edges(own).iter().enumerate() {
                let [p1, q1] = e.map(|i| x0[a][i as usize]);
                let (lo, hi) = bounds([p1, q1]);
                // (Its own: each pair once, from its lower edge.)
                edges.near(
                    lo,
                    hi,
                    radius,
                    if own { ke as u32 + 1 } else { 0 },
                    &mut found,
                );
                for &k in &found {
                    let f = sb.contact_edges(own)[k as usize];
                    if (own && f.iter().any(|x| e.contains(x)))
                        || (!own && sa.is_member(ke) && sb.is_member(k as usize))
                    {
                        continue;
                    }
                    let [p2, q2] = f.map(|j| x0[b][j as usize]);
                    let (s1, s2) = fq::closest_seg_seg(p1, q1, p2, q2);
                    let (c1, c2) = (p1 + (q1 - p1) * s1, p2 + (q2 - p2) * s2);
                    if (c2 - c1).length_squared() < radius.powi(2) {
                        let mut rec = Rec::new(
                            &e.map(|i| (a, i)),
                            &[1.0 - s1, s1],
                            &f.map(|j| (b, j)),
                            &[1.0 - s2, s2],
                            c1,
                            c2,
                            off,
                        );
                        if own {
                            rec.d = dat.self_gap;
                        }
                        if rec.g < rec.d.max(floor) + r_q {
                            st.pairs_ee += 1;
                            recs.push(rec);
                        }
                    }
                }
            }
        }
    }
    if let Some(k) = dat.keys.as_mut() {
        *k = recs.iter().map(|r| r.k).collect();
        // (CC_DEBUG_PAIR="v:i,v:j,v:k,v:l" sorted: that pair's record, a diagnostic.)
        if let Ok(want) = std::env::var("CC_DEBUG_PAIR") {
            for r in &recs {
                let mut k: Vec<String> = r.k.iter().map(|(v, i)| format!("{v}:{i}")).collect();
                k.sort();
                if k.join(",") == want {
                    eprintln!("CC_DEBUG_PAIR {want}: g {:e} d {:e} r_q {:e} nn {} len {} offsets {:?} x0 {:?}", r.g, r.d, r_q, r.nn, r.len, r.k.map(|(v, i)| off[v].get(i as usize).map_or(0.0, |o| o.length())), r.k.map(|(v, i)| x0[v][i as usize]));
                }
            }
        }
    }
    recs
}

#[cfg(test)]
#[test]
fn near_boxes_leave_out_nothing_close() {
    // Boxes and queries strewn over a car's length, far from the origin and near it: the search
    // must hand on every box within the radius, ascending, each once.
    let mut s = 7u32;
    let mut next = || {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        (s >> 8) as f32 / (1u32 << 24) as f32
    };
    for origin in [0.0f32, 900.0] {
        let mut some = |n: usize| -> Vec<(Vec3, Vec3)> {
            (0..n)
                .map(|_| {
                    let p = Vec3::new(origin + 2.0 * next(), 1.5 * next(), -origin + 5.0 * next());
                    (p, p + 0.4 * Vec3::new(next(), next(), next()))
                })
                .collect()
        };
        let (boxes, asked) = (some(300), some(200));
        let index = Boxes::new(boxes.iter().copied());
        let mut out = Vec::new();
        let mut close = 0;
        for &(lo, hi) in &asked {
            index.near(lo, hi, 0.08, 40, &mut out);
            assert!(out.windows(2).all(|w| w[0] < w[1]) && out.iter().all(|&k| k >= 40));
            for (k, &(l, h)) in boxes.iter().enumerate().skip(40) {
                let gap = (l - hi).max(lo - h).max(Vec3::ZERO).length();
                if gap < 0.08 {
                    close += 1;
                    assert!(
                        out.contains(&(k as u32)),
                        "box {k} is {gap} m away and was left out"
                    );
                }
            }
        }
        assert!(close > 200, "only {close} close pairs tested");
        assert!(Boxes::new(std::iter::empty()).nodes.is_empty());
    }
}
