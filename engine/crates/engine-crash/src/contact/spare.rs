//! Triangles that only stand in for a surface: they sleep until nothing else that moves as one with
//! them has one.
//!
//! A bracket's one triangle is no surface that a car has. While the bracket hangs on something that
//! has one, that is what others meet; it is needed when the bracket falls off, for it would fall
//! through the road. If something goes through the triangle at that moment, it sleeps on until
//! nothing does: awake, it would be held there.

use super::watch::Watches;
use crate::crossing::pierce;
use crate::frame::FREE;
use glam::DVec3;

impl Watches {
    /// Call for a stand-in on every frame that has no surface awake. Only a frame that comes apart
    /// can lose what it has. There are so many `frames`.
    pub fn call(&mut self, frames: usize) {
        self.called.clear();
        if !self.asleep.contains(&true) {
            return;
        }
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

    /// Wake those called for that nothing goes through, with the points at `x`, as a step begins.
    pub fn rouse(&mut self, x: &[DVec3]) {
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
            let at = move |k: usize| {
                let (row, l) = (&p.faces[k / 8], k % 8);
                [0, 1, 2].map(|c| x[p.ids[row[c][l] as usize] as usize])
            };
            (0..p.n[1] as usize).map(at)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crew::Crew;
    use crate::frame::Frames;
    use crate::model::{Body, Model, Tie, Tri, Weld, SKIN};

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
}
