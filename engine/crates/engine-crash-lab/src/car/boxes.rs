//! Boxes that stand for an engine, a subframe or a tank, cut back from what else is there.
//!
//! The Kit gives such a thing the box that a solid of its weight and spread would fill, and the
//! real one fits in between its neighbours. So a box keeps its size but for the one face that
//! something reaches in through, whichever costs it the least of its length that way. Drawn in
//! all round instead, an engine lost a third of its length to the subframe below it, and met
//! the wall and the firewall 9 cm late.

use engine_crash::Model;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// Air left before a face (m).
const AIR: f64 = 2e-3;

#[derive(Clone, Copy, Debug)]
struct Room {
    lo: DVec3,
    hi: DVec3,
}

impl Room {
    fn of(on: &[u32; 8], x: &[DVec3]) -> Room {
        let all = || on.iter().map(|&i| x[i as usize]);
        Room {
            lo: all().fold(DVec3::MAX, DVec3::min),
            hi: all().fold(DVec3::MIN, DVec3::max),
        }
    }
    /// What part of a triangle is inside: its corners.
    fn inside(&self, t: [DVec3; 3]) -> Vec<DVec3> {
        let mut all = t.to_vec();
        for k in 0..6 {
            let c = k / 2;
            let depth = |p: &DVec3| match k % 2 {
                0 => p[c] - self.lo[c],
                _ => self.hi[c] - p[c],
            };
            let mut cut = Vec::new();
            for (i, p) in all.iter().enumerate() {
                let q = &all[(i + 1) % all.len()];
                let (a, b) = (depth(p), depth(q));
                if a > 0.0 {
                    cut.push(*p);
                }
                if (a > 0.0) != (b > 0.0) {
                    cut.push(p.lerp(*q, a / (a - b)));
                }
            }
            all = cut;
        }
        all
    }
    /// Cuts two boxes back from each other, each by the same share of its length, the way that
    /// takes the least.
    fn part(a: &mut Room, b: &mut Room) {
        let over = a.hi.min(b.hi) - a.lo.max(b.lo) + AIR;
        if over.min_element() <= AIR {
            return;
        }
        let long = a.hi - a.lo + b.hi - b.lo;
        let c = (0..3).min_by(|&i, &j| (over[i] / long[i]).total_cmp(&(over[j] / long[j])));
        let c = c.unwrap();
        let (low, high) = if a.lo[c] + a.hi[c] < b.lo[c] + b.hi[c] {
            (a, b)
        } else {
            (b, a)
        };
        // How far the one reaches into the other, all told: it may reach right through.
        let share = (low.hi[c] - high.lo[c] + AIR) / long[c];
        low.hi[c] -= share * (low.hi[c] - low.lo[c]);
        high.lo[c] += share * (high.hi[c] - high.lo[c]);
    }
}

/// Cuts boxes, given by their corners, back from each other and from everything else there is.
pub fn trim(m: &Model, boxes: &[[u32; 8]], x: &mut [DVec3]) {
    let drawn: Vec<Room> = boxes.iter().map(|b| Room::of(b, x)).collect();
    let mut rooms = drawn.clone();
    for i in 0..rooms.len() {
        for j in 0..i {
            let (first, rest) = rooms.split_at_mut(i);
            Room::part(&mut rest[0], &mut first[j]);
        }
    }
    let corners: BTreeSet<u32> = boxes.iter().flatten().copied().collect();
    let others = m.tris.iter().filter(|t| !corners.contains(&t.v[0]));
    let others: Vec<(u16, f64, [DVec3; 3])> = others
        .map(|t| (t.part, t.thick, t.v.map(|i| x[i as usize])))
        .collect();
    for ((room, was), on) in rooms.iter_mut().zip(drawn).zip(boxes) {
        // One after another, whatever would cost it the least first.
        loop {
            // How far each face must go back for each part (m).
            let mut need: BTreeMap<u16, [f64; 6]> = BTreeMap::new();
            for (part, thick, t) in &others {
                for p in room.inside(*t) {
                    let need = need.entry(*part).or_default();
                    for c in 0..3 {
                        let more = 0.5 * thick + AIR;
                        need[2 * c] = need[2 * c].max(p[c] - room.lo[c] + more);
                        need[2 * c + 1] = need[2 * c + 1].max(room.hi[c] - p[c] + more);
                    }
                }
            }
            let long = was.hi - was.lo;
            let all = need.values().map(|n| {
                let each = (0..6).map(|k| (n[k] / long[k / 2], k, n[k]));
                each.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
            });
            let Some((_, k, by)) = all.min_by(|a, b| a.0.total_cmp(&b.0)) else {
                break;
            };
            let c = k / 2;
            // No thinner than can be told from nothing: what is still there is drawn in.
            let left = room.hi[c] - room.lo[c] - by;
            if left < 0.1 * long[c] {
                break;
            }
            match k % 2 {
                0 => room.lo[c] += by,
                _ => room.hi[c] -= by,
            }
        }
        for &i in on {
            let p = &mut x[i as usize];
            let far = (*p - was.lo) / (was.hi - was.lo);
            *p = room.lo + far * (room.hi - room.lo);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_crash::model::{Tri, SKIN};

    /// Two boxes that overlap by 0.1 of their 1 m, and a sheet that reaches 0.05 into the first
    /// from the other side: each gives way where it costs least, and nothing else of it moves.
    #[test]
    fn boxes_are_cut_back_only_where_something_is() {
        let mut m = Model::default();
        let mut boxed = |lo: DVec3, hi: DVec3| -> [u32; 8] {
            std::array::from_fn(|k| {
                let up = |c: usize| if k >> c & 1 == 1 { hi[c] } else { lo[c] };
                m.point([up(0), up(1), up(2)])
            })
        };
        let first = boxed(DVec3::ZERO, DVec3::ONE);
        let next = boxed(DVec3::new(0.9, 0.0, 0.0), DVec3::new(1.9, 1.0, 1.0));
        for b in [first, next] {
            let v = [b[0], b[3], b[6]];
            m.tris.push(Tri {
                v,
                thick: 1e-3,
                material: SKIN,
                part: 0,
            });
        }
        let v = [[-0.5, 0.2, 0.5], [-0.5, 0.8, 0.5], [0.05, 0.5, 0.5]].map(|p| m.point(p));
        m.tris.push(Tri {
            v,
            thick: 2e-3,
            material: SKIN,
            part: 1,
        });
        let mut x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        trim(&m, &[first, next], &mut x);
        let near = |b: &[u32; 8], lo: DVec3, hi: DVec3| {
            let r = Room::of(b, &x);
            assert!(
                (r.lo - lo).abs().max_element() < 1e-9 && (r.hi - hi).abs().max_element() < 1e-9,
                "{r:?}"
            );
        };
        // Each gives half of what they overlap by, with the air between them.
        let gap = 0.5 * (0.1 + AIR);
        let from = DVec3::new(0.05 + 1e-3 + AIR, 0.0, 0.0);
        near(&first, from, DVec3::new(1.0 - gap, 1.0, 1.0));
        near(
            &next,
            DVec3::new(0.9 + gap, 0.0, 0.0),
            DVec3::new(1.9, 1.0, 1.0),
        );
    }
}
