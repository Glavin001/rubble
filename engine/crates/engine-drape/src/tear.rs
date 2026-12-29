//! Where a sheet tears: across the sides of its cage that are drawn further than its metal goes.
//!
//! A side that parts does so half-way. What is on either side of the tear goes with the corners there from
//! then on, as long as it was at that moment, so the tear gapes by all that they part further. In a cell of
//! which only one side has parted it ends, until that is drawn on: what is torn already gives before
//! anything beside it does.

use crate::build::{name, root};
use crate::{Edge, Sheet};
use glam::Vec3;
use std::collections::BTreeSet;

/// A neck is so many times as wide as the sheet is thick, and doubles in length before it parts: as
/// in `engine_crash`'s own tears.
const NECK: f32 = 0.54;

/// A side of the cage that has parted, and the end of it that something goes with.
type End = ([u32; 2], u32);

/// How far a tear that comes in across from the corner `c` and ends in the cell has opened at a place there.
fn gapes(by: [f32; 3], c: usize) -> f32 {
    let least = by[(c + 1) % 3].min(by[(c + 2) % 3]);
    (1.0 - by[c] / least.max(1e-6)).clamp(0.0, 1.0)
}

impl Sheet {
    /// Parts what is drawn too far now that the cage's corners are at `at`.
    pub(crate) fn part(&mut self, at: &[Vec3]) {
        let Some(necks) = self.metal.necks else {
            return;
        };
        let neck = |s: &Sheet, [a, b]: [u32; 2]| {
            let long = s.cage.x[a as usize].distance(s.cage.x[b as usize]);
            NECK * 2.0 * s.metal.thick / long.max(1e-2)
        };
        let drawn = self.draws(at);
        let far = |s: &Sheet, cell: usize, side: [u32; 2]| {
            let most = s.next.get(&side).copied().unwrap_or(necks);
            !s.parted.contains(&side) && s.far(&drawn, cell, side) > most + neck(s, side)
        };
        let new = self.sides().filter(|&(k, e)| far(self, k, e));
        let new: BTreeSet<[u32; 2]> = new.map(|(_, e)| e).collect();
        if new.is_empty() {
            return;
        }
        // What they are off the corners stays as it is now.
        let hit = |s: &Sheet, cell: u32| {
            let t = s.cage.t[cell as usize];
            (0..3).any(|c| new.contains(&name(t[c], t[(c + 1) % 3])))
        };
        for i in 0..self.home.len() {
            let h = self.home[i];
            if hit(self, h.cell) {
                let v = self.cage.t[h.cell as usize].map(|v| v as usize);
                let lie = self.lie.x[i];
                self.home[i].off = v.map(|v| self.turned[v].transpose() * (lie - self.at[v]));
            }
        }
        self.parted.extend(&new);
        // A tear goes on through the side that is drawn more, once it is opened by a neck's width.
        for (cell, t) in self.cage.t.iter().enumerate() {
            if let [c] = self.open(cell as u32)[..] {
                let [a, b] = [1, 2].map(|k| name(t[c], t[(c + k) % 3]));
                let [p, q] = [a, b].map(|side| self.far(&drawn, cell, side));
                let (side, by) = if p > q { (a, p) } else { (b, q) };
                if by > 0.0 {
                    self.next.entry(side).or_insert(by.min(necks));
                }
            }
        }
        self.split();
    }

    /// The corners of a cell that are across from a side that has parted.
    fn open(&self, cell: u32) -> Vec<usize> {
        let t = self.cage.t[cell as usize];
        let parted = |c: &usize| self.parted.contains(&name(t[(c + 1) % 3], t[(c + 2) % 3]));
        (0..3).filter(parted).collect()
    }

    /// Which end of each parted side of its cell a place there goes with.
    fn ends(&self, cell: u32, by: [f32; 3]) -> Vec<End> {
        let t = self.cage.t[cell as usize];
        let nearer = |a: usize, b: usize| if by[a] > by[b] { a } else { b };
        let end = |c: usize, end: usize| (name(t[(c + 1) % 3], t[(c + 2) % 3]), t[end]);
        match self.open(cell)[..] {
            // It ends here: it is open where it comes in, and closed at the other sides.
            [c] => {
                let (a, b) = ((c + 1) % 3, (c + 2) % 3);
                let open = gapes(by, c) > 0.0;
                open.then(|| end(c, nearer(a, b))).into_iter().collect()
            }
            // One corner comes off the other two.
            [c, d] => {
                let off = 3 - c - d;
                let away = by[off] > 0.5;
                // The side across from c ends at d and at the corner that comes off.
                let one = |c: usize, d: usize| end(c, if away { off } else { d });
                vec![one(c, d), one(d, c)]
            }
            // They all come off each other.
            [_, _, _] => {
                let most = nearer(nearer(0, 1), 2);
                let one = |c: usize| {
                    let (a, b) = ((c + 1) % 3, (c + 2) % 3);
                    end(c, if c == most { nearer(a, b) } else { most })
                };
                (0..3).map(one).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Gives the triangles on either side of the tears points of their own, that go with the corners there.
    fn split(&mut self) {
        let ends: Vec<_> = (self.of.iter())
            .map(|&(cell, by)| self.ends(cell, by))
            .collect();
        let fights = |k: u32, l: u32| {
            let other = |e: &End| (ends[l as usize].iter()).any(|f| f.0 == e.0 && f.1 != e.1);
            ends[k as usize].iter().any(other)
        };
        for i in 0..self.round[2].from.len() - 1 {
            let mut left: Vec<u32> = self.round[2].at(i).to_vec();
            if left.iter().all(|&k| ends[k as usize].is_empty()) {
                continue;
            }
            // The triangles round it that hang together: those that share a side and are on one side of all tears.
            let mut first = true;
            while let Some(k) = left.pop() {
                let mut fan = vec![k];
                let mut n = 0;
                while n < fan.len() {
                    let t = self.t[fan[n] as usize];
                    let at = |s: &Sheet, l: u32| {
                        let both = s.t[l as usize].iter().filter(|v| t.contains(v)).count();
                        both > 1 && !fights(fan[n], l)
                    };
                    let (on, off): (Vec<u32>, Vec<u32>) = left.iter().partition(|&&l| at(self, l));
                    fan.extend(on);
                    left = off;
                    n += 1;
                }
                let mine = if first { i } else { self.copy(i, &fan) };
                first = false;
                let goes = fan.iter().flat_map(|&k| ends[k as usize].iter().copied());
                let goes: Vec<End> = goes.collect();
                self.go_with(mine, &goes);
            }
        }
        self.sort_out();
    }

    /// Another point where `i` is, for the triangles `fan`.
    fn copy(&mut self, i: usize, fan: &[u32]) -> usize {
        let new = self.x.len();
        self.x.push(self.x[i]);
        self.torn.push(i as u32);
        self.up.push(self.up[i]);
        self.bed.push(self.bed[i]);
        self.room.push(self.room[i]);
        self.set.push(self.set[i]);
        self.home.push(self.home[i]);
        self.lie.x.push(self.lie.x[i]);
        self.lie.turn.push(self.lie.turn[i]);
        if !self.wheels.is_empty() {
            self.by.push(self.by[i]);
            self.far.push(self.far[i]);
        }
        for &k in fan {
            let own = self.t[k as usize].iter_mut();
            own.filter(|v| **v == i as u32)
                .for_each(|v| *v = new as u32);
        }
        new
    }

    /// A point beside a tear goes with the corners on its own side.
    fn go_with(&mut self, i: usize, goes: &[End]) {
        let h = self.home[i];
        let t = self.cage.t[h.cell as usize];
        let ends = |k: usize| goes.iter().filter(|g| g.1 == t[k]).count();
        let mut by = h.place;
        match self.open(h.cell)[..] {
            [c] => {
                let (a, b) = ((c + 1) % 3, (c + 2) % 3);
                let side = name(t[a], t[b]);
                let mut goes = goes.iter().filter(|g| g.0 == side);
                // What hangs together round the end of the tear stays where it is.
                if let Some(end) = goes.next().filter(|g| goes.all(|h| h.1 == g.1)) {
                    let (to, from) = if t[a] == end.1 { (a, b) } else { (b, a) };
                    let more = by[from] * gapes(by, c);
                    by[to] += more;
                    by[from] -= more;
                }
            }
            [c, d] => {
                let off = 3 - c - d;
                let sides = [c, d].map(|c| name(t[(c + 1) % 3], t[(c + 2) % 3]));
                if let Some(end) = goes.iter().find(|g| sides.contains(&g.0)) {
                    if end.1 == t[off] {
                        by = [0.0; 3];
                        by[off] = 1.0;
                    } else {
                        let rest = by[c] + by[d];
                        by[off] = 0.0;
                        if rest > 1e-3 {
                            by.iter_mut().for_each(|b| *b /= rest);
                        } else {
                            // It lay on the corner that comes off, and goes with the one its triangles do.
                            by = [0, 1, 2].map(|k| f32::from(u8::from(t[k] == end.1)));
                        }
                    }
                }
            }
            [_, _, _] => {
                let most = (0..3).max_by_key(|&k| ends(k)).unwrap();
                if ends(most) > 0 {
                    by = [0.0; 3];
                    by[most] = 1.0;
                }
            }
            _ => {}
        }
        self.home[i].by = by;
    }

    /// The edges and bends of the triangles as they are now: those across a tear are gone.
    fn sort_out(&mut self) {
        let t = &self.t;
        let root = |i: u32| root(self.built, &self.torn, i as usize);
        let find = |k: u32, i: u32| *t[k as usize].iter().find(|&&v| root(v) == root(i)).unwrap();
        // The sides that a tear goes along: as the one of their triangles has them, and the other.
        let mut cut = std::collections::BTreeMap::new();
        self.bends.retain_mut(|b| {
            let [k, l] = b.t;
            let side = [k, l].map(|k| [find(k, b.v[2]), find(k, b.v[3])]);
            if side[0] != side[1] {
                cut.insert(name(side[0][0], side[0][1]), (l, side[1]));
                cut.insert(name(side[1][0], side[1][1]), (k, side[0]));
                return false;
            }
            b.v = [find(k, b.v[0]), find(l, b.v[1]), side[0][0], side[0][1]];
            true
        });
        let mut half = Vec::new();
        for e in &mut self.edges {
            e.v = e.v.map(|i| find(e.t, i));
            if let Some(&(t, v)) = cut.get(&name(e.v[0], e.v[1])) {
                e.stiff *= 0.5;
                half.push(Edge { v, t, ..*e });
            }
        }
        self.edges.extend(half);
        self.meet();
    }
}
