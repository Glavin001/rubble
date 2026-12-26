//! What a tear does to contact: one point becomes two, each with the sheet on its side of it.
//!
//! The two edges of the sheet are drawn back from each other by what the neck between them was
//! drawn out by, before anything asks where they are. So they never lie in each other, and need no
//! exception: from then on they are two surfaces like any others.

use super::block::Block;
use super::patch::{Patch, Patches};
use super::shape::{meet, near, Kind};
use super::watch::Watches;
use super::{Contact, DIP, FLOOR};
use crate::crossing::cut_through;
use crate::frame::FREE;
use crate::pane::{edges, face, Edge, Face};
use glam::DVec3;
use std::collections::BTreeSet;

/// The edges and corners that another patch answers for now.
#[derive(Clone, Debug, Default)]
pub struct Moved {
    edges: BTreeSet<Edge>,
    corners: BTreeSet<u32>,
}

/// Point `i` of a sheet becomes two: `j` is the new one, which the triangles `gone`, by their
/// points before, have now.
#[derive(Clone, Copy, Debug)]
pub struct Rip<'a> {
    pub i: u32,
    pub j: u32,
    pub gone: &'a BTreeSet<Face>,
}

impl Rip<'_> {
    /// A triangle's points once it is done.
    pub fn of(&self, t: [u32; 3]) -> [u32; 3] {
        if self.gone.contains(&face(t)) {
            t.map(|v| if v == self.i { self.j } else { v })
        } else {
            t
        }
    }
    /// What becomes of an edge.
    fn both(&self, e: Edge) -> impl Iterator<Item = Edge> {
        let has = e.contains(&self.i);
        // The new point is the last of all.
        let other = if e[0] == self.i { e[1] } else { e[0] };
        std::iter::once(e).chain(has.then_some([other, self.j]))
    }
}

impl Patches {
    /// `who` are the patches with point `i`; those that are made for it are added.
    fn rip(&mut self, r: &Rip, who: &mut Vec<u32>, on: &[u32]) -> Moved {
        self.half.push(self.half[r.i as usize]);
        let old: Vec<Patch> = who.iter().map(|&p| self.all[p as usize]).collect();
        // The points and triangles of each, and then what it answers for.
        let mut new: Vec<(Vec<u32>, Vec<[u32; 3]>)> = Vec::new();
        let mut more = Vec::new();
        for p in &old {
            let mut points = p.points();
            let all: Vec<[u32; 3]> = p.triangles().map(|t| r.of(t)).collect();
            let has = |i: u32| all.iter().any(|t| t.contains(&i));
            if has(r.j) && !has(r.i) {
                points.iter_mut().for_each(|k| {
                    if *k == r.i {
                        *k = r.j;
                    }
                });
            } else if has(r.j) && points.len() < p.ids.len() {
                points.push(r.j);
            } else if has(r.j) {
                let (its, own) = all.iter().partition(|t| t.contains(&r.j));
                let its: Vec<[u32; 3]> = its;
                let corners: BTreeSet<u32> = its.iter().flatten().copied().collect();
                more.push((corners.into_iter().collect(), its));
                new.push((points, own));
                continue;
            }
            new.push((points, all));
        }
        new.append(&mut more);
        let sides: Vec<BTreeSet<Edge>> = (new.iter())
            .map(|(_, t)| t.iter().flat_map(|&t| edges(t)).collect())
            .collect();
        let mut own = vec![(Vec::new(), Vec::new()); new.len()];
        let mut moved = Moved::default();
        for (n, p) in old.iter().enumerate() {
            for e in p.sides().flat_map(|e| r.both(e)) {
                let first = || sides.iter().position(|s| s.contains(&e));
                let to = if sides[n].contains(&e) {
                    Some(n)
                } else {
                    first()
                };
                let Some(to) = to else { continue };
                own[to].0.push(e);
                if to != n {
                    moved.edges.insert(e);
                }
            }
            for c in p.tips() {
                let both = [Some(c), (c == r.i).then_some(r.j)];
                for c in both.into_iter().flatten() {
                    let has = |k: usize| new[k].1.iter().any(|t| t.contains(&c));
                    // What is left of dice stays where it is.
                    let to = std::iter::once(n).chain(0..new.len()).find(|&k| has(k));
                    let to = to.unwrap_or(n);
                    own[to].1.push(c);
                    if to != n {
                        moved.corners.insert(c);
                    }
                }
            }
        }
        for (n, ((points, all), (edges, corners))) in new.iter().zip(&own).enumerate() {
            let mut p = Patch::new(points, all, edges, corners, &self.half);
            p.carried(on);
            if let Some(&k) = who.get(n) {
                (self.all[k as usize], self.ids[k as usize]) = (p, p.ids);
            } else {
                who.push(self.all.len() as u32);
                self.ids.push(p.ids);
                self.all.push(p);
            }
        }
        moved
    }
}

impl Watches {
    fn rip(&mut self, r: &Rip, on: &[u32]) -> Moved {
        let mut who = self.uses[r.i as usize].clone();
        let had = self.patches.all.len();
        let moved = self.patches.rip(r, &mut who, on);
        self.uses.push(Vec::new());
        let ids = &self.patches.ids;
        self.uses[r.i as usize].retain(|&p| ids[p as usize].contains(&r.i));
        for &p in &who {
            for &i in &ids[p as usize] {
                if !self.uses[i as usize].contains(&p) {
                    self.uses[i as usize].push(p);
                }
            }
        }
        if ids.len() > had {
            self.grow();
        }
        self.parted.extend(who);
        self.parted.sort_unstable();
        self.parted.dedup();
        self.lain = None;
        moved
    }
}

impl Contact {
    /// Whether the triangles round a point that is torn in two can be drawn back: point `i` by the
    /// first of `by`, and `j`, which is where `i` is until then, by the second. Nothing may be passed
    /// through or come too near for it. `round` are the triangles about it as they will be, and
    /// `others` all else there is.
    pub fn is_clear(
        &self,
        round: &[[u32; 3]],
        others: impl Iterator<Item = [u32; 3]>,
        x: &[DVec3],
        on: &[u32],
        [i, j]: [u32; 2],
        by: [DVec3; 2],
    ) -> bool {
        let old = |k: u32| if k == j { i } else { k };
        let at = |k: u32| x[old(k) as usize];
        let way = |k: u32| match k {
            _ if k == i => by[0],
            _ if k == j => by[1],
            _ => DVec3::ZERO,
        };
        let half = |k: u32| self.watches.patches.half(&[old(k)]);
        let far = by[0].length().max(by[1].length());
        let reach = far + 2.0 * FLOOR * self.watches.patches.thickest;
        let bounds = |t: [u32; 3]| {
            let p = t.map(at);
            (p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2]))
        };
        let ask = |kind: Kind, e: &[u32], f: &[u32]| {
            let all = || e.iter().chain(f).copied();
            let shares = e.iter().any(|k| f.contains(k));
            if shares || !all().any(|k| k == i || k == j) {
                return true;
            }
            let frame = on[old(e[0]) as usize];
            if frame != FREE && all().all(|k| on[old(k) as usize] == frame) {
                return true;
            }
            let v: [u32; 4] = std::array::from_fn(|n| all().nth(n).expect("a pair has four"));
            let (from, go) = (v.map(at), v.map(way));
            let mean = |e: &[u32]| e.iter().map(|&k| half(k)).sum::<f64>() / e.len() as f64;
            let keep = FLOOR * (mean(e) + mean(f));
            if all().any(|k| k == i) && all().any(|k| k == j) {
                // The two were one: they part from there on, straight away.
                return near(kind, &std::array::from_fn(|c| from[c] + go[c])).gap > keep;
            }
            let gap = near(kind, &from).gap;
            let floor = (1.0 - DIP) * keep.min(gap);
            gap - far > floor || meet(kind, &from, &go, floor).is_none()
        };
        let clear = |t: [u32; 3], u: [u32; 3]| {
            let point = u[0] == u[1];
            // Two that hung together may part into each other without coming near.
            let has = |k: u32| t.contains(&k) || u.contains(&k);
            if has(i) && has(j) && cut_through([t, u], |k| at(k) + way(k)) {
                return false;
            }
            (0..3).all(|c| {
                ask(Kind::Face, &[u[c]], &t)
                    && (point || ask(Kind::Face, &[t[c]], &u))
                    && (point
                        || (0..3).all(|d| {
                            let (e, f) = ([t[c], t[(c + 1) % 3]], [u[d], u[(d + 1) % 3]]);
                            ask(Kind::Edge, &e, &f)
                        }))
            })
        };
        let own = round.iter().enumerate();
        if !own
            .clone()
            .all(|(k, &t)| round[..k].iter().all(|&u| clear(t, u)))
        {
            return false;
        }
        let boxes: Vec<_> = round.iter().map(|&t| bounds(t)).collect();
        let (lo, hi) = boxes.iter().fold((DVec3::MAX, DVec3::MIN), |(l, h), b| {
            (l.min(b.0), h.max(b.1))
        });
        let dice = self.dice.iter().map(|&i| [i; 3]);
        others.chain(dice).all(|u| {
            let (l, h) = bounds(u);
            let apart = |lo: DVec3, hi: DVec3| (lo - h).max(l - hi).max_element() > reach;
            apart(lo, hi)
                || self.gone.contains(&face(u))
                || self.watches.sleeps(&u)
                || (round.iter().zip(&boxes)).all(|(&t, b)| apart(b.0, b.1) || clear(t, u))
        })
    }

    /// One point has become two; `on` is what carries each, the new one with it, which has this
    /// `share` of the old one's metal.
    ///
    /// Pairs with it begin anew, and what their springs held is heat: a surface that leant on the
    /// one leans on two now.
    pub fn rip(&mut self, r: &Rip, on: &[u32], share: f64) {
        let moved = self.watches.rip(r, on);
        let edge = |a: u32, b: u32| moved.edges.contains(&[a.min(b), a.max(b)]);
        self.springs.drop(|([a, b, c, d], kind)| {
            [a, b, c, d].contains(&r.i)
                || match kind {
                    Kind::Face => moved.corners.contains(&a),
                    Kind::Edge => edge(a, b) || edge(c, d),
                }
        });
        let i = r.i as usize;
        self.rough.0.push(self.rough.0[i]);
        let new = self.holds[i].part(share);
        self.holds.push(new);
        self.given.push(DVec3::ZERO);
        self.lean.push(0.0);
        self.behind.clear();
    }
}

impl Block {
    /// There are so many patches now.
    pub fn room_for(&mut self, all: usize) {
        self.met.resize(all, 0);
        let own = super::block::PATCHES.min(all - self.first as usize);
        self.of.resize(own, Vec::new());
    }
}
