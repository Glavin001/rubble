//! How things joined into one share out what each needs between their joints.
//!
//! The joints are taken as a little springy, each as stiff as it is strong and at its own place:
//! where there is only one way for a load to go it goes there, whatever the stiffness, and where
//! there are several, two joints apart take a turning load by one pushing and the other pulling.

use glam::{DMat3, DVec3};
use std::collections::BTreeMap;

/// A force and a turning moment, or a shift and a turn, about a common origin.
pub type Six = [DVec3; 2];

/// Six by six, in threes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block(pub [[DMat3; 2]; 2]);

impl Block {
    pub const NONE: Block = Block([[DMat3::ZERO; 2]; 2]);

    pub fn of(&self, v: Six) -> Six {
        let m = &self.0;
        [
            m[0][0] * v[0] + m[0][1] * v[1],
            m[1][0] * v[0] + m[1][1] * v[1],
        ]
    }
    fn flipped(&self) -> Self {
        let m = &self.0;
        let t = |i: usize, j: usize| m[j][i].transpose();
        Block([[t(0, 0), t(0, 1)], [t(1, 0), t(1, 1)]])
    }
    pub fn times(&self, o: &Self) -> Self {
        let at = |i: usize, j: usize| self.0[i][0] * o.0[0][j] + self.0[i][1] * o.0[1][j];
        Block([[at(0, 0), at(0, 1)], [at(1, 0), at(1, 1)]])
    }
    pub fn add(&mut self, o: &Self, by: f64) {
        for i in 0..2 {
            for j in 0..2 {
                self.0[i][j] += o.0[i][j] * by;
            }
        }
    }
    /// Of one that is its own mirror image.
    pub fn inverse(&self) -> Self {
        let [[a, b], [c, d]] = self.0;
        let ai = a.inverse();
        let s = (d - c * ai * b).inverse();
        let ab = ai * b;
        Block([
            [ai + ab * s * ab.transpose(), -(ab * s)],
            [-(s * ab.transpose()), s],
        ])
    }
}

/// A joint between two of them.
#[derive(Clone, Copy, Debug)]
pub struct Joint {
    pub ends: [usize; 2],
    pub at: DVec3,
    /// How much it resists being drawn apart, and turned.
    pub firm: f64,
    pub turning: DMat3,
}

/// The matrix of `v ×`.
pub fn across(v: DVec3) -> DMat3 {
    DMat3::from_cols(
        DVec3::new(0.0, v.z, -v.y),
        DVec3::new(-v.z, 0.0, v.x),
        DVec3::new(v.y, -v.x, 0.0),
    )
}

impl Joint {
    fn block(&self) -> Block {
        let m = across(self.at);
        let (u, t) = (DMat3::IDENTITY * self.firm, m * self.firm);
        Block([[u, t.transpose()], [t, self.turning - t * m]])
    }
    /// What its first end does to its second where it is, from [`Share::solve`]'s answer.
    pub fn load(&self, all: &[Six]) -> Six {
        let [a, b] = self.ends.map(|e| all[e]);
        let turn = b[1] - a[1];
        [
            (b[0] - a[0] + turn.cross(self.at)) * self.firm,
            self.turning * turn,
        ]
    }
}

/// One of them, taken out of the sum: what the others then get of its need, and its own answer.
#[derive(Clone, Debug)]
struct Out {
    who: usize,
    inverse: Block,
    to: Vec<(usize, Block)>,
}

/// Everything about a set of joined things but what they need.
#[derive(Clone, Debug, Default)]
pub struct Share(Vec<Out>);

impl Share {
    /// Of `still.len()` things. What is still takes whatever the others need; if nothing is, their
    /// needs must come to nothing between them.
    pub fn new(still: &[bool], joints: &[Joint]) -> Self {
        let n = still.len();
        let mut still = still.to_vec();
        if !still.contains(&true) {
            still[0] = true;
        }
        let mut own = vec![Block::NONE; n];
        let mut rest: Vec<BTreeMap<usize, Block>> = vec![BTreeMap::new(); n];
        for j in joints {
            let ([a, b], k) = (j.ends, j.block());
            own[a].add(&k, 1.0);
            own[b].add(&k, 1.0);
            if !still[a] && !still[b] {
                for (p, q) in [(a, b), (b, a)] {
                    rest[p].entry(q).or_insert(Block::NONE).add(&k, -1.0);
                }
            }
        }
        // Whoever has least to do with others goes first: along a tree nothing is ever added.
        let mut left: Vec<usize> = (0..n).filter(|&i| !still[i]).collect();
        let mut out = Vec::new();
        while let Some(k) = (0..left.len()).min_by_key(|&k| rest[left[k]].len()) {
            let who = left.swap_remove(k);
            let inverse = own[who].inverse();
            let near = std::mem::take(&mut rest[who]);
            let to: Vec<(usize, Block)> = near
                .iter()
                .map(|(&j, b)| (j, b.flipped().times(&inverse)))
                .collect();
            for (j, by) in &to {
                rest[*j].remove(&who);
                for (i, b) in &near {
                    let more = by.times(b);
                    if i == j {
                        own[*j].add(&more, -1.0);
                    } else {
                        rest[*j].entry(*i).or_insert(Block::NONE).add(&more, -1.0);
                    }
                }
            }
            out.push(Out { who, inverse, to });
        }
        Share(out)
    }

    /// From what each needs to how each would shift; [`Joint::load`] makes loads of that.
    pub fn solve(&self, need: &mut [Six]) {
        let less = |a: &mut Six, b: Six| {
            a[0] -= b[0];
            a[1] -= b[1];
        };
        for o in &self.0 {
            let own = need[o.who];
            for (j, by) in &o.to {
                less(&mut need[*j], by.of(own));
            }
        }
        let mut moves = vec![false; need.len()];
        for o in self.0.iter().rev() {
            let mut x = o.inverse.of(need[o.who]);
            for (j, by) in &o.to {
                less(&mut x, by.flipped().of(need[*j]));
            }
            need[o.who] = x;
            moves[o.who] = true;
        }
        for (x, moves) in need.iter_mut().zip(moves) {
            if !moves {
                *x = [DVec3::ZERO; 2];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joint(ends: [usize; 2], at: DVec3, firm: f64) -> Joint {
        let turning = DMat3::IDENTITY * firm * 1e-4;
        Joint {
            ends,
            at,
            firm,
            turning,
        }
    }

    #[test]
    fn a_load_takes_the_only_way_there_is() {
        // A chain of three along x, whose last needs a push up at its end.
        let joints = [
            joint([0, 1], DVec3::X, 2.0),
            joint([1, 2], DVec3::X * 2.0, 5.0),
        ];
        let push = |f: f64, x: f64| [DVec3::Y * f, (DVec3::X * x).cross(DVec3::Y * f)];
        let mut all = [push(-1.0, 3.0), [DVec3::ZERO; 2], push(1.0, 3.0)];
        Share::new(&[false; 3], &joints).solve(&mut all);
        for (j, lever) in joints.iter().zip([2.0, 1.0]) {
            let [f, t] = j.load(&all);
            assert!((f - DVec3::Y).length() < 1e-9, "{f}");
            assert!((t - DVec3::Z * lever).length() < 1e-9, "{t}");
        }
    }

    #[test]
    fn two_joints_apart_take_a_turning_load_by_pushing_against_each_other() {
        let joints = [
            joint([0, 1], DVec3::X * 0.5, 3.0),
            joint([0, 1], DVec3::X * -0.5, 3.0),
        ];
        let mut all = [[DVec3::ZERO; 2], [DVec3::ZERO, DVec3::Z * 10.0]];
        Share::new(&[true, false], &joints).solve(&mut all);
        let [f, t] = joints[0].load(&all);
        assert!((f - DVec3::Y * 10.0).length() < 0.01, "{f}");
        assert!(t.length() < 0.01, "{t}");
    }

    #[test]
    fn a_ring_shares_and_every_need_is_met() {
        // A ring of five with a spur, needs at random that come to nothing between them.
        let at = |i: usize| DVec3::new((i as f64).sin(), (2.0 * i as f64).cos(), 0.3 * i as f64);
        let ends = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 0], [2, 5], [1, 3]];
        let joints: Vec<Joint> = (0..7)
            .map(|k| joint(ends[k], at(k), 1.0 + k as f64))
            .collect();
        let mut need: Vec<Six> = (0..6).map(|i| [at(i + 7), at(i + 20)]).collect();
        let sum = need
            .iter()
            .fold([DVec3::ZERO; 2], |a, n| [a[0] + n[0], a[1] + n[1]]);
        need[3] = [need[3][0] - sum[0], need[3][1] - sum[1]];
        let mut all = need.clone();
        Share::new(&[false; 6], &joints).solve(&mut all);
        for j in &joints {
            let [f, t] = j.load(&all);
            let t = t + j.at.cross(f);
            for (e, s) in j.ends.into_iter().zip([1.0, -1.0]) {
                need[e] = [need[e][0] + f * s, need[e][1] + t * s];
            }
        }
        // To a millionth of them: loads only decide what lets go, they push on nothing.
        for n in need {
            assert!(n[0].length() + n[1].length() < 1e-5, "{n:?}");
        }
    }
}
