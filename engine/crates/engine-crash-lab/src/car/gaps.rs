//! Seams that the cut car does not hold together where its parts are welded.
//!
//! A mesh has fewer corners than a car has welds, so some welds share one. One that is far from
//! wherever its two parts are really held leaves a slit there, and what should be a box is two
//! loose plates.

use super::build::Build;
use super::parts::Parts;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// Two parts' seam: how many fasteners it has, and how far each is from where the parts are held
/// to each other (m; infinite if nowhere), the furthest first.
#[derive(Clone, Debug)]
pub struct Seam {
    pub parts: [String; 2],
    pub far: Vec<f64>,
}

/// Where a part can be held, and by which body, or which corner of its own if by none.
type Place = (DVec3, [u32; 2]);

/// What holds what in a cut car.
struct Known<'a> {
    b: &'a Build<'a>,
    tied: BTreeMap<u32, u32>,
    own: BTreeMap<usize, BTreeSet<u32>>,
    bodies: BTreeMap<usize, Vec<u32>>,
    welded: BTreeSet<[u32; 2]>,
}
impl<'a> Known<'a> {
    fn new(b: &'a Build<'a>) -> Self {
        let m = &b.m;
        let mut own: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
        for t in &m.tris {
            own.entry(t.part as usize).or_default().extend(t.v);
        }
        let mut bodies: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
        for i in 0..m.bodies.len() as u32 {
            if let Some(k) = b.part_of(i) {
                bodies.entry(k).or_default().push(i);
            }
        }
        let welds = m.welds.iter().map(|w| w.bodies);
        Known {
            b,
            tied: m.ties.iter().map(|t| (t.point, t.body)).collect(),
            own,
            bodies,
            welded: welds.flat_map(|[x, y]| [[x, y], [y, x]]).collect(),
        }
    }
    fn places(&self, of: &Parts, k: usize) -> Vec<Place> {
        let m = &self.b.m;
        if of.parts[k].rigid() {
            let all = self.bodies.get(&k).into_iter().flatten();
            let at = |&i: &u32| (m.bodies[i as usize].at.into(), [1, i]);
            return all.map(at).collect();
        }
        let on = self.own.get(&k).into_iter().flatten();
        on.map(|&i| {
            let what = self.tied.get(&i).map_or([0, i], |&b| [1, b]);
            (m.points[i as usize].into(), what)
        })
        .collect()
    }
    /// Where two parts are held to each other: at a corner of the sheet, if one is.
    fn held(&self, of: &Parts, x: usize, y: usize) -> Vec<DVec3> {
        let one = |a: [u32; 2], b: [u32; 2]| {
            a == b || a[0] == 1 && b[0] == 1 && self.welded.contains(&[a[1], b[1]])
        };
        let (p, q) = (self.places(of, x), self.places(of, y));
        let (p, q) = if of.parts[x].rigid() { (q, p) } else { (p, q) };
        let on = p.iter().filter(|a| q.iter().any(|b| one(a.1, b.1)));
        on.map(|a| a.0).collect()
    }
}

/// Every seam between two parts of the cut car, one of them a sheet at least. What is too small to be
/// cut is not in it.
pub fn seams(of: &Parts, b: &Build) -> Vec<Seam> {
    let known = Known::new(b);
    let mut by: BTreeMap<[usize; 2], Vec<DVec3>> = BTreeMap::new();
    for j in of.joins.iter().filter(|j| !super::build::mounted(of, j)) {
        let [x, y] = j.parts;
        if !(of.parts[x].rigid() && of.parts[y].rigid()) {
            by.entry([x.min(y), x.max(y)])
                .or_default()
                .extend(&j.points);
        }
    }
    let there = |k: usize| !known.places(of, k).is_empty();
    by.retain(|&[x, y], _| there(x) && there(y));
    let seam = |([x, y], points): ([usize; 2], Vec<DVec3>)| {
        let held = known.held(of, x, y);
        let off = |f: &DVec3| {
            held.iter()
                .map(|h| h.distance(*f))
                .fold(f64::INFINITY, f64::min)
        };
        let mut far: Vec<f64> = points.iter().map(off).collect();
        far.sort_by(|a, b| b.total_cmp(a));
        let parts = [x, y].map(|k| of.parts[k].name.clone());
        Seam { parts, far }
    };
    by.into_iter().map(seam).collect()
}

/// A part held more narrowly than its fasteners are spread: how far they reach, and how far from
/// where it is held the furthest is (m).
#[derive(Clone, Debug)]
pub struct Hung {
    pub part: String,
    pub reach: f64,
    pub far: f64,
    pub holds: usize,
}

/// Every part of the cut car, by what holds it to any other.
pub fn hung(of: &Parts, b: &Build) -> Vec<Hung> {
    let known = Known::new(b);
    let mut on: BTreeMap<usize, Vec<DVec3>> = BTreeMap::new();
    let mut with: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for j in of.joins.iter().filter(|j| !super::build::mounted(of, j)) {
        let [x, y] = j.parts;
        for (k, o) in [(x, y), (y, x)] {
            if !known.places(of, o).is_empty() {
                on.entry(k).or_default().extend(&j.points);
                with.entry(k).or_default().insert(o);
            }
        }
    }
    let mut out = Vec::new();
    for (k, points) in on {
        let mine = known.places(of, k);
        if mine.is_empty() {
            continue;
        }
        let mut held = Vec::new();
        for &o in &with[&k] {
            held.extend(known.held(of, k, o));
        }
        let from = |p: &DVec3| points.iter().map(|q| q.distance(*p)).fold(0.0, f64::max);
        let reach = points.iter().map(from).fold(0.0, f64::max);
        let off = |p: &DVec3| {
            held.iter()
                .map(|h| h.distance(*p))
                .fold(f64::INFINITY, f64::min)
        };
        out.push(Hung {
            part: of.parts[k].name.clone(),
            reach,
            far: points.iter().map(off).fold(0.0, f64::max),
            holds: held.len(),
        });
    }
    out
}
