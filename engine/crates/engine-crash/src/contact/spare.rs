//! Triangles that only stand in for a surface: they sleep until nothing else that moves as one with
//! them has one about their weight.
//!
//! A bracket's one triangle is no surface that a car has. While the bracket hangs on something that
//! has one, that is what others meet; it is needed when the bracket falls off, for it would fall
//! through the road. So it is when a radiator breaks away with a strip of its support: resting on
//! that alone, it would swing about under the road. If something goes through the triangle at that
//! moment, it sleeps on until nothing does: awake, it would be held there.

use super::hull::Ids;
use super::patch::{Patch, Patches};
use super::watch::Watches;
use crate::crossing::pierce;
use crate::frame::FREE;
use crate::model::Model;
use glam::DVec3;
use std::collections::BTreeMap;

/// What comes this near to a thing may soon touch it (m): further than anything goes in a step.
const REACH: f64 = 0.03;

impl Watches {
    /// Call for a stand-in on every frame that has no surface awake.
    pub fn call(&mut self, frames: usize) {
        let mut covered = vec![false; frames];
        let awake = self.patches.all.iter().zip(&self.asleep);
        let awake = awake.filter(|(_, &asleep)| !asleep);
        for f in awake.flat_map(|(p, _)| p.on).filter(|&f| f != FREE) {
            covered[f as usize] = true;
        }
        for p in (0..self.asleep.len()).filter(|&p| self.asleep[p]) {
            // One for each frame will do.
            let has = covered.get_mut(self.patches.all[p].frame as usize);
            if !has.is_some_and(|has| std::mem::replace(has, true)) {
                self.called.push(p as u32);
            }
        }
    }

    /// Frames came apart, and may have lost what they had, all of it or what was about their
    /// weight.
    fn call_for_lost(&mut self, x: &[DVec3]) {
        let less = std::mem::take(&mut self.less);
        let all = &self.patches.all;
        let mine = |&p: &u32| self.asleep[p as usize] && less.contains(&all[p as usize].frame);
        let spare = (self.patches.real as u32..all.len() as u32).filter(mine);
        let lost: Vec<u32> = spare.filter(|p| !self.called.contains(p)).collect();
        if lost.is_empty() {
            return;
        }
        self.outside.retain(|p| !lost.contains(p));
        let frames = lost.iter().map(|&p| (all[p as usize].frame, Vec::new()));
        let mut has: BTreeMap<u32, Vec<DVec3>> = frames.collect();
        let awake = all.iter().zip(&self.asleep).filter(|(_, &asleep)| !asleep);
        for (&i, f) in awake.flat_map(|(p, _)| p.ids.iter().zip(&p.on)) {
            if let Some(has) = has.get_mut(f) {
                has.push(x[i as usize]);
            }
        }
        for p in lost {
            let own = &all[p as usize];
            let [a, b, c] = corners(own, x, 0);
            let has = has.get_mut(&own.frame).expect("each has a list");
            if has.is_empty() {
                has.extend([a, b, c]);
                self.called.push(p);
            } else if beyond((a + b + c) / 3.0, has, a.distance(b)) {
                self.outside.push(p);
            }
        }
    }

    /// Wake those called for that nothing goes through, with the points at `x`, as a step begins.
    pub fn rouse(&mut self, x: &[DVec3]) {
        if !self.less.is_empty() {
            self.call_for_lost(x);
        }
        let mut near = std::mem::take(&mut self.outside);
        near.retain(|&p| {
            let t = corners(&self.patches.all[p as usize], x, 0);
            let is =
                |[lo, hi]: &[DVec3; 2]| t.iter().any(|&a| a.distance(a.clamp(*lo, *hi)) < REACH);
            let calls = self.still.iter().any(is);
            if calls {
                self.called.push(p);
            }
            !calls
        });
        self.outside = near;
        for p in std::mem::take(&mut self.called) {
            if self.is_clear(p, x) {
                self.asleep[p as usize] = false;
                self.leaves(p);
                self.use_up_to(self.used.max(p as usize + 1));
            } else {
                self.called.push(p);
            }
        }
    }

    /// Whether a triangle sleeps.
    pub fn sleeps(&self, t: &[u32; 3]) -> bool {
        // A stand-in's points are in no other patch.
        self.uses(t[0]).iter().any(|&p| self.asleep[p as usize])
    }

    fn is_clear(&self, p: u32, x: &[DVec3]) -> bool {
        let corners = |p: usize| {
            let p = &self.patches.all[p];
            (0..p.n[1] as usize).map(move |k| corners(p, x, k))
        };
        let own: Vec<_> = corners(p as usize).collect();
        let bounds = |t: &[DVec3; 3]| (t[0].min(t[1]).min(t[2]), t[0].max(t[1]).max(t[2]));
        let awake = (0..self.used).filter(|&q| !self.asleep[q]);
        !awake.flat_map(corners).any(|t| {
            let (lo, hi) = bounds(&t);
            own.iter().any(|s| {
                let (l, h) = bounds(s);
                (lo - h).max(l - hi).max_element() <= 0.0 && pierce(*s, t)
            })
        })
    }
}

/// The boxes of the patches of which no point ever moves.
pub fn still(m: &Model, patches: &Patches) -> Vec<[DVec3; 2]> {
    let mut fixed = vec![false; m.points.len()];
    m.fixed.iter().for_each(|&i| fixed[i as usize] = true);
    for t in m.ties.iter().filter(|t| m.bodies[t.body as usize].fixed) {
        fixed[t.point as usize] = true;
    }
    let still = |ids: &&Ids| ids.iter().all(|&i| fixed[i as usize]);
    let room = |ids: &Ids| {
        let at = ids.map(|i| DVec3::from(m.points[i as usize]));
        [
            at.into_iter().fold(DVec3::MAX, DVec3::min),
            at.into_iter().fold(DVec3::MIN, DVec3::max),
        ]
    };
    patches.ids.iter().filter(still).map(room).collect()
}

/// The corners of a patch's triangle `k`, with the points at `x`.
fn corners(p: &Patch, x: &[DVec3], k: usize) -> [DVec3; 3] {
    let (row, l) = (&p.faces[k / 8], k % 8);
    [0, 1, 2].map(|c| x[p.ids[row[c][l] as usize] as usize])
}

/// Whether `at` is further than `far` from all that is between these points.
fn beyond(at: DVec3, points: &[DVec3], far: f64) -> bool {
    /// Looks before it is said to be near: what is that hard to tell is about `far` away.
    const LOOKS: usize = 30;
    let mut near = points[0];
    for _ in 0..LOOKS {
        let to = at - near;
        let d = to.length();
        if d <= far {
            return false;
        }
        // Nothing between them goes further its way than the one that goes furthest.
        let most = |a: &&DVec3, b: &&DVec3| to.dot(**a).total_cmp(&to.dot(**b));
        let next = *points.iter().max_by(most).expect("there are some");
        if to.dot(at - next) > far * d {
            return true;
        }
        let way = next - near;
        near += way * (to.dot(way) / way.length_squared()).clamp(0.0, 1.0);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crew::Crew;
    use crate::frame::Frames;
    use crate::model::{Body, Tie, Tri, Weld, SKIN};

    /// A bracket on a plate sleeps; torn off it wakes, but not while a sheet is through it.
    #[test]
    fn a_stand_in_wakes_when_it_is_all_there_is() {
        let mut m = Model::default();
        let (plate, bracket) = (m.part("plate"), m.part("bracket"));
        m.stand_ins.push(bracket);
        // The bracket, the plate, and a sheet.
        for (at, part) in [(0.0, bracket), (1.0, plate), (2.0, plate)] {
            let v = [[at, 0.0, 0.0], [at, 0.1, 0.0], [at, 0.0, 0.1]].map(|p| m.point(p));
            let (thick, material) = (1e-3, SKIN);
            m.tris.push(Tri {
                v,
                thick,
                material,
                part,
            });
        }
        // The first two are welded together.
        m.bodies = vec![Body::default(); 2];
        m.ties = (0..6).map(|i| Tie::new(i, i / 3)).collect();
        m.welds.push(Weld {
            bodies: [0, 1],
            spots: Vec::new(),
        });
        let (n, alone) = (m.points.len(), Crew::default());
        let mut frames = Frames::new(&m, &vec![1.0; n], &[vec![], vec![]]);
        let home: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        // The sheet is where one of its corners is behind the bracket.
        let mut across = home.clone();
        for (c, x) in across[6..].iter_mut().enumerate() {
            *x += DVec3::new([-1.95, -2.05, -1.95][c], 0.02, 0.02);
        }
        let mut w = Watches::new(&m, &frames);
        let mut awake = |frames: Option<&Frames>, x: &[DVec3]| {
            if let Some(f) = frames {
                w.parted(f, &[3, 4, 5]);
            }
            w.rouse(x);
            w.arrive(x, &vec![DVec3::ZERO; n], 1e-4, &alone, |_, _| {});
            w.moved();
            w.used
        };
        assert_eq!(awake(None, &home), 2);
        frames.split(
            0,
            vec![vec![0], vec![1]],
            &mut vec![DVec3::ZERO; n],
            &mut Vec::new(),
        );
        assert_eq!(awake(Some(&frames), &across), 2);
        assert_eq!(awake(None, &across), 2);
        assert_eq!(awake(None, &home), 3);
        assert_eq!(awake(None, &across), 3);
    }

    /// A radiator on the end of a long plate that breaks away with its near half: it goes without a
    /// surface until it comes near the road.
    #[test]
    fn a_weight_outside_wakes_near_the_road() {
        let mut m = Model::default();
        let (plate, weight) = (m.part("plate"), m.part("weight"));
        m.stand_ins.push(weight);
        let mut add = |at: [f64; 3], side: f64, part| {
            let ends = [[0.0, 0.0], [side, 0.0], [0.0, side]];
            let v = ends.map(|[a, b]| m.point([at[0] + a, at[1], at[2] + b]));
            m.tris.push(Tri {
                v,
                thick: 1e-3,
                material: SKIN,
                part,
            });
        };
        // The near half with the weight, the far half, and the road.
        add([1.0, 1.0, 0.0], 0.05, weight);
        add([0.0, 1.0, 0.0], 0.5, plate);
        add([2.0, 1.0, 0.0], 0.5, plate);
        add([-9.0, 0.0, -9.0], 30.0, plate);
        m.bodies = vec![Body::default(); 3];
        m.bodies[2].fixed = true;
        m.ties = (0..12)
            .map(|i| Tie::new(i, [0, 0, 1, 2][i as usize / 3]))
            .collect();
        m.welds.push(Weld {
            bodies: [0, 1],
            spots: Vec::new(),
        });
        let mut frames = Frames::new(&m, &[1.0; 12], &[vec![], vec![], vec![]]);
        let mut x: Vec<DVec3> = m.points.iter().map(|&p| p.into()).collect();
        let mut w = Watches::new(&m, &frames);
        w.rouse(&x);
        assert_eq!(w.used, 3);
        let whole = frames.by[0];
        let halves = vec![vec![0], vec![1]];
        frames.split(whole, halves, &mut [DVec3::ZERO; 12], &mut Vec::new());
        w.parted(&frames, &[0, 1, 2, 3, 4, 5, 6, 7, 8]);
        w.rouse(&x);
        assert_eq!((w.used, w.outside.len()), (3, 1), "far above the road");
        x[..3].iter_mut().for_each(|x| x.y = 0.02);
        w.rouse(&x);
        assert_eq!((w.used, w.outside.len()), (4, 0), "near it");
    }

    #[test]
    fn what_is_between_points_is_not_beyond_them() {
        let box_ = [0, 1, 2, 3, 4, 5, 6, 7]
            .map(|k| DVec3::from([k & 1, k >> 1 & 1, k >> 2].map(f64::from)));
        for (at, d) in [
            ([0.5, 0.4, 0.7], 0.0),
            ([0.3, 1.2, 0.6], 0.2),
            ([2.0, 2.0, 2.0], 3f64.sqrt()),
        ] {
            let at = DVec3::from(at);
            assert!(!beyond(at, &box_, 1.1 * d + 1e-3), "{at}");
            assert!(d == 0.0 || beyond(at, &box_, 0.9 * d), "{at}");
        }
    }
}
