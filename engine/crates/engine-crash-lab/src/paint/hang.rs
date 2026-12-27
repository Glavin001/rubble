//! What is drawn away from the metal hangs from it at places a few centimetres apart.
//!
//! A corner that lies on a panel follows the triangle under it. A liner, a seal or a grille stands
//! off the metal, and the triangles nearest to two corners side by side may be far apart, or fold
//! apart: drawn that way its edges are a saw. So such corners follow hangers on the drawing itself,
//! and each of those goes where the metal all round it goes, the closer the more.

use super::bind::nearest;
use super::glb::Corner;
use glam::DVec3;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

/// How far along the drawing its corners are from a hanger (m): two are up to twice that apart.
const STEP: f64 = 0.08;
/// A hanger follows the metal up to this much more than twice as far as the closest (m).
const ROUND: f64 = 0.03;
/// And no more triangles than this.
const MOST: usize = 8;

/// A place on the drawing, and the metal it follows: each triangle, the place on it (the weights of
/// its second and third corner), and its share. The first has the most.
#[derive(Clone, Debug)]
pub struct Hanger {
    pub at: DVec3,
    pub on: Vec<(u32, [f64; 2], f64)>,
}

impl Hanger {
    /// At `at`, on the metal `near`: how far each triangle is, which it is, and where on it.
    fn new(at: DVec3, mut near: Vec<(f64, u32, [f64; 2])>) -> Self {
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let reach = 2.0 * near[0].0 + ROUND;
        let share = |far: f64| (1.0 - far / reach).max(0.0).powi(2);
        let on = near.iter().take(MOST).take_while(|n| n.0 < reach);
        let mut on: Vec<_> = on.map(|&(far, k, place)| (k, place, share(far))).collect();
        let all: f64 = on.iter().map(|o| o.2).sum();
        on.iter_mut().for_each(|o| o.2 /= all);
        Hanger { at, on }
    }
}

/// The hangers of some drawings, and the triangles they make: a corner of a drawing follows one of
/// those as it would a triangle of metal. In place of a triangle there may be a line, whose last two
/// are the same, or a point.
#[derive(Default)]
pub struct Net {
    pub hangers: Vec<Hanger>,
    pub tris: Vec<[u32; 3]>,
    /// Whether each of those is metal: that is drawn out further than trim before it is gone.
    pub metal: Vec<bool>,
}

/// The hangers of one drawing: whose each point is, and which triangles each is in.
pub struct Hung {
    /// Which point each corner is: many share a place.
    pub point: Vec<u32>,
    owner: Vec<u32>,
    of: BTreeMap<u32, Vec<u32>>,
}

/// Which point each corner is, and where those are.
pub fn points(corners: &[Corner]) -> (Vec<u32>, Vec<DVec3>) {
    let (mut known, mut at) = (BTreeMap::new(), Vec::new());
    let point = |c: &Corner| {
        // To a hundredth of a millimetre.
        let key = c.at.to_array().map(|v| (v * 1e5).round() as i32);
        *known.entry(key).or_insert_with(|| {
            at.push(c.at.as_dvec3());
            at.len() as u32 - 1
        })
    };
    (corners.iter().map(point).collect(), at)
}

/// The closest of a few places, spread along the drawing, that each point follows.
fn spread(at: &[DVec3], tris: &[[u32; 3]]) -> (Vec<u32>, Vec<u32>) {
    let mut next = vec![Vec::new(); at.len()];
    for t in tris {
        for k in 0..3 {
            let (i, j) = (t[k], t[(k + 1) % 3]);
            next[i as usize].push(j);
            next[j as usize].push(i);
        }
    }
    let (mut owner, mut far) = (vec![u32::MAX; at.len()], vec![f64::INFINITY; at.len()]);
    let mut first = Vec::new();
    for from in 0..at.len() as u32 {
        if owner[from as usize] != u32::MAX || next[from as usize].is_empty() {
            continue;
        }
        let own = first.len() as u32;
        first.push(from);
        far[from as usize] = 0.0;
        owner[from as usize] = own;
        // Distances in micrometres, which a heap can order.
        let mut heap = BinaryHeap::from([(Reverse(0u64), from)]);
        while let Some((Reverse(d), i)) = heap.pop() {
            let d = d as f64 * 1e-6;
            if d > far[i as usize] + 2e-6 {
                continue;
            }
            for &j in &next[i as usize] {
                let there = d + at[i as usize].distance(at[j as usize]);
                if there < STEP && there + 2e-6 < far[j as usize] {
                    far[j as usize] = there;
                    owner[j as usize] = own;
                    heap.push((Reverse((there * 1e6) as u64), j));
                }
            }
        }
    }
    (first, owner)
}

impl Net {
    /// Hang a drawing whose corners are at the points `point` of `at`, with those triangles, on the
    /// metal that `near` tells for a place (how far each triangle is, which it is, where on it).
    pub fn hang(
        &mut self,
        (point, at): (Vec<u32>, Vec<DVec3>),
        tris: &[[u32; 3]],
        metal: bool,
        mut near: impl FnMut(DVec3) -> Vec<(f64, u32, [f64; 2])>,
    ) -> Hung {
        let tris: Vec<[u32; 3]> = tris.iter().map(|t| t.map(|c| point[c as usize])).collect();
        let (first, owner) = spread(&at, &tris);
        let from = self.hangers.len() as u32;
        let hang = first.iter().map(|&i| at[i as usize]);
        self.hangers.extend(hang.map(|p| Hanger::new(p, near(p))));
        let owner: Vec<u32> = owner.iter().map(|o| o.wrapping_add(from)).collect();
        let (mut whole, mut lines) = (BTreeSet::new(), BTreeSet::new());
        for t in &tris {
            let mut own = t.map(|i| owner[i as usize]);
            own.sort_unstable();
            let [a, b, c] = own;
            if a < b && b < c {
                whole.insert(own);
            } else if a < c {
                lines.insert([a, c, c]);
            }
        }
        // A line that a triangle has is part of it.
        for [a, b, c] in &whole {
            [[*a, *b, *b], [*b, *c, *c], [*a, *c, *c]]
                .iter()
                .for_each(|l| {
                    lines.remove(l);
                });
        }
        let mut of: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for t in whole.into_iter().chain(lines) {
            let k = self.tris.len() as u32;
            self.tris.push(t);
            BTreeSet::from(t).iter().for_each(|&h| {
                of.entry(h).or_default().push(k);
            });
        }
        // One that is by itself.
        for h in from..self.hangers.len() as u32 {
            of.entry(h).or_insert_with(|| {
                self.tris.push([h; 3]);
                vec![self.tris.len() as u32 - 1]
            });
        }
        self.metal.resize(self.tris.len(), metal);
        Hung { point, owner, of }
    }

    fn at(&self, t: u32) -> [DVec3; 3] {
        self.tris[t as usize].map(|h| self.hangers[h as usize].at)
    }

    /// The place on a triangle of hangers closest to `p`, and what is left of the way.
    fn place(&self, t: u32, p: DVec3) -> ([f64; 2], DVec3) {
        let [a, b, c] = self.at(t);
        let on = if b == c {
            let way = b - a;
            let along = (p - a).dot(way) / way.length_squared().max(1e-30);
            [along.clamp(0.0, 1.0), 0.0]
        } else {
            nearest([a, b, c], p)
        };
        (on, p - (a + (b - a) * on[0] + (c - a) * on[1]))
    }

    /// The triangle that a corner of the drawing follows, where on it, and how far off.
    pub fn tie(&self, hung: &Hung, corner: u32, p: DVec3) -> (u32, [f64; 2], DVec3) {
        let own = hung.owner[hung.point[corner as usize] as usize];
        let all = hung.of[&own].iter().map(|&t| (t, self.place(t, p)));
        let closest = all.min_by(|a, b| a.1 .1.length().total_cmp(&b.1 .1.length()));
        let (t, (on, off)) = closest.expect("every hanger is in a triangle");
        (t, on, off)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip over a plate that folds in the middle: each side of the strip goes with its half, and
    /// no edge of it grows much, while on the nearest triangle alone it would.
    #[test]
    fn a_strip_over_a_fold_is_no_saw() {
        let metal = [
            [DVec3::ZERO, DVec3::X, DVec3::Z],
            [DVec3::ZERO, DVec3::NEG_X, DVec3::Z],
        ];
        let mut corners = Vec::new();
        let mut tris = Vec::new();
        for i in 0..81u32 {
            for z in [0.30, 0.31] {
                corners.push(Corner {
                    at: DVec3::new(0.01 * i as f64 - 0.4, 0.08, z).as_vec3(),
                    normal: glam::Vec3::Y,
                    tint: [255; 4],
                });
            }
            if i > 0 {
                let k = 2 * i;
                tris.extend([[k - 2, k - 1, k], [k, k - 1, k + 1]]);
            }
        }
        let near = |p: DVec3| {
            let on = |(k, t): (usize, &[DVec3; 3])| {
                let [s, u] = nearest(*t, p);
                let at = t[0] + (t[1] - t[0]) * s + (t[2] - t[0]) * u;
                (at.distance(p), k as u32, [s, u])
            };
            metal.iter().enumerate().map(on).collect::<Vec<_>>()
        };
        let mut net = Net::default();
        let hung = net.hang(points(&corners), &tris, false, near);
        // Each half turns up about the fold by half a right angle.
        let turn = |k: u32| glam::DQuat::from_rotation_z([1.0, -1.0][k as usize] * 0.78);
        let moved: Vec<(DVec3, glam::DQuat)> = net
            .hangers
            .iter()
            .map(|h| {
                assert!((h.on.iter().map(|o| o.2).sum::<f64>() - 1.0).abs() < 1e-12);
                let x = h.on.iter().map(|o| turn(o.0) * h.at * o.2).sum();
                let q = h.on.iter().map(|o| turn(o.0) * o.2);
                (x, q.reduce(|a, b| a + b).unwrap().normalize())
            })
            .collect();
        let mut most: f64 = 1.0;
        let place = |c: u32| {
            let p = corners[c as usize].at.as_dvec3();
            let (t, on, off) = net.tie(&hung, c, p);
            let w = [1.0 - on[0] - on[1], on[0], on[1]];
            let (own, mut at) = (net.tris[t as usize], DVec3::ZERO);
            for k in 0..3 {
                let (x, q) = moved[own[k] as usize];
                at += (x + q * (p - net.hangers[own[k] as usize].at)) * w[k];
            }
            // Before anything has moved it is where it was drawn.
            let was = net.at(t);
            let rest: DVec3 = (0..3).map(|k| was[k] * w[k]).sum::<DVec3>() + off;
            assert!((rest - p).length() < 1e-12);
            (p, at)
        };
        for t in &tris {
            for k in 0..3 {
                let ((a, x), (b, y)) = (place(t[k]), place(t[(k + 1) % 3]));
                most = most.max(x.distance(y) / a.distance(b));
            }
        }
        // It is drawn out over the fold, but nowhere to a tooth: alone, the two corners beside the
        // fold would go 0.11 m apart, eleven times as far as they were.
        assert!(most < 2.5, "{most}");
    }
}
