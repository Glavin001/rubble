//! The search asked, the slow way, whether it overlooked anything.

use super::gap::SLOP;
use super::shape::{near, Kind};
use super::{Contact, DIP, FLOOR};
use crate::frame::FREE;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

impl Contact {
    /// Every close pair that came nearer in the last step, from `from` to `to`, than the share
    /// it may: its gap then and now. There should be none unless the step was split. For tests.
    pub fn dipped(&self, from: &[DVec3], to: &[DVec3]) -> Vec<([u32; 4], f64, f64)> {
        let half = |i: &[u32]| self.watches.patches.half(i);
        let dips = |(v, kind): ([u32; 4], Kind)| {
            let (a, b) = v.split_at(if kind == Kind::Face { 1 } else { 2 });
            let keep = FLOOR * (half(a) + half(b));
            let [was, now] = [from, to].map(|x| near(kind, &v.map(|i| x[i as usize])).gap);
            // To the rounding of what touching is.
            let least = (1.0 - DIP) * was.min(keep) * (1.0 - 1e-6);
            (now < least).then_some((v, was, now))
        };
        self.watches.known().into_iter().filter_map(dips).collect()
    }

    /// Every pair within touching distance at `x` that is in no watch the next push goes by,
    /// and its gap: there should be none after a step. Asked of all pairs, without the lists, but
    /// of a pane that broke only for its points ([`Contact::awake`]);
    /// `on` is what carried each point as the step began. Slow; for tests.
    pub fn overlooked(&self, tris: &[[u32; 3]], on: &[u32], x: &[DVec3]) -> Vec<([u32; 4], f64)> {
        let name = |kind: Kind, [a, b, c, d]: [u32; 4]| {
            let two = |a: u32, b: u32| [a.min(b), a.max(b)];
            match kind {
                Kind::Face => {
                    let mut t = [b, c, d];
                    t.sort_unstable();
                    (true, [a, t[0], t[1], t[2]])
                }
                Kind::Edge => {
                    let (e, f) = (two(a, b), two(c, d));
                    let (e, f) = (e.min(f), e.max(f));
                    (false, [e[0], e[1], f[0], f[1]])
                }
            }
        };
        let mut known = BTreeSet::new();
        let all = self.watches.known().into_iter();
        known.extend(all.map(|(v, kind)| name(kind, v)));
        let mut out = BTreeMap::new();
        let patches = &self.watches.patches;
        let reach = 2.0 * patches.thickest;
        crate::crossing::within(tris, x, reach, |a, b| {
            let (p, q) = (tris[a as usize], tris[b as usize]);
            let mut ask = |kind: Kind, e: &[u32], f: &[u32]| {
                let point = |e: &[u32]| e.len() > 1 && e[0] == e[1];
                if point(e) || point(f) {
                    return;
                }
                let all = || e.iter().chain(f);
                let one =
                    all().all(|&i| on[i as usize] != FREE && on[i as usize] == on[e[0] as usize]);
                if one || e.iter().any(|i| f.contains(i)) {
                    return;
                }
                let v: [u32; 4] = std::array::from_fn(|k| *all().nth(k).unwrap());
                let gap = near(kind, &v.map(|i| x[i as usize])).gap;
                let half = |e: &[u32]| patches.half(e);
                if gap < half(e) + half(f) - 2.0 * SLOP as f64 && !known.contains(&name(kind, v)) {
                    out.insert(name(kind, v).1, gap);
                }
            };
            for c in 0..3 {
                ask(Kind::Face, &[p[c]], &q);
                ask(Kind::Face, &[q[c]], &p);
                for d in 0..3 {
                    let (e, f) = ([p[c], p[(c + 1) % 3]], [q[d], q[(d + 1) % 3]]);
                    ask(Kind::Edge, &e, &f);
                }
            }
        });
        out.into_iter().collect()
    }
}
