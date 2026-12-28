//! Joints whose metal was left out. Where two sheets cut to large triangles stood in each other,
//! some triangles went (`clear.rs`), and a joint at a corner of theirs went with them: a strut's
//! tower came off the wall beside it, and the car bent the panel in front by standing. The parts
//! are welded there all the same, so what is left of the sheet next to the joint is held by it.

use super::build::{together, Build};
use engine_crash::model::{Tie, SKIN};
use glam::DVec3;
use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

/// As a share of a cell, how far from its joint metal is still what the joint holds: no further
/// than a corner may be from the fasteners that share it.
const REACH: f64 = 0.4;

impl Build<'_> {
    /// Holds again every sheet that lost its corner at a joint. Returns how many.
    pub fn rejoin(&mut self) -> usize {
        let mut own: BTreeMap<u16, BTreeSet<u32>> = BTreeMap::new();
        for t in self.m.tris.iter().filter(|t| t.material != SKIN) {
            own.entry(t.part).or_default().extend(t.v);
        }
        let mut tied: BTreeMap<u32, u32> = self.m.ties.iter().map(|t| (t.point, t.body)).collect();
        let mut places: BTreeMap<usize, BTreeSet<u16>> = BTreeMap::new();
        for h in 0..self.holds.all.len() {
            let part = self.holds.all[h].part as u16;
            places.entry(self.holds.top(h)).or_default().insert(part);
        }
        let mut done = 0;
        for (h, parts) in places {
            let point = self.held[h];
            let at = DVec3::from(self.m.points[point as usize]);
            let (mut here, mut lost) = (false, Vec::new());
            for part in parts {
                let Some(own) = own.get(&part) else { continue };
                if own.contains(&point) {
                    here = true;
                    continue;
                }
                let far = |i: &u32| DVec3::from(self.m.points[*i as usize]).distance(at);
                let near = own.iter().min_by(|a, b| far(a).total_cmp(&far(b)));
                lost.extend(near.filter(|i| far(i) < REACH * self.cell).copied());
            }
            lost.sort();
            lost.dedup();
            let body = tied.get(&point).copied().or(self.holds.body(h));
            // Two sheets that nothing else holds there: a bracket does.
            if lost.is_empty() || body.is_none() && lost.len() + here as usize == 1 {
                continue;
            }
            let hold = together(&self.holds.spots(h));
            let body = body.unwrap_or_else(|| {
                let b = self.body(at);
                self.m.ties.push(Tie::new(point, b));
                b
            });
            for i in lost {
                if let Entry::Vacant(free) = tied.entry(i) {
                    free.insert(body);
                    let tie = Tie::new(i, body);
                    self.m.ties.push(Tie { hold, ..tie });
                    done += 1;
                }
            }
        }
        done
    }
}
