//! Where sheets are held: at corners of their own, each to a station of a member or another
//! rigid thing, or to the corner of another sheet.

use super::net::Seek;
use super::parts::{ultimate, Part};
use engine_crash::model::Spot;
use engine_vehiclegen::kit::{join::JoinKind, Material as Kit};
use glam::DVec3;

/// Fasteners to one station share a corner within this share of a cell, and corners are never
/// closer than the second.
const SHARED: f64 = 0.95;
const CLOSE: f64 = 0.85;
/// Two sheets with a corner in common this near need no other.
const SAME: f64 = 0.6;
/// Unless they are held by things that have nothing else to do with each other: then this.
const ROOM: f64 = 0.4;
/// Making one corner of two draws neither further than this from where it belongs.
const DRAWN: f64 = 0.2;

/// A corner that a sheet must have.
pub struct Hold {
    pub part: usize,
    pub at: DVec3,
    /// What it is held to, and by which fasteners. A place shared by several sheets has one.
    pub body: Option<u32>,
    pub spots: Vec<Spot>,
    /// It is part of what holds it, and no fastener is to give there.
    pub good: bool,
}

/// A way to join two sheets: how far off it is (m), a corner of one, and the other's or where to
/// give it one.
type Way = (f64, usize, Result<usize, (usize, DVec3)>);

pub struct Holds<'a> {
    pub all: Vec<Hold>,
    up: Vec<usize>,
    cell: f64,
    /// Every sheet's surface.
    seek: Vec<Option<Seek<'a>>>,
    /// Fasteners that hold to the station next to their own, and joints between sheets that had
    /// no corner to spare.
    pub moved: usize,
    pub dropped: usize,
}

impl<'a> Holds<'a> {
    pub fn new(of: &'a [Part], cell: f64) -> Self {
        let sheet = |p: &'a Part| (!p.rigid()).then(|| Seek::new(&p.mesh));
        Holds {
            all: Vec::new(),
            up: Vec::new(),
            cell,
            seek: of.iter().map(sheet).collect(),
            moved: 0,
            dropped: 0,
        }
    }
    pub fn top(&self, mut h: usize) -> usize {
        while self.up[h] != h {
            h = self.up[h];
        }
        h
    }
    fn group(&self, h: usize) -> impl Iterator<Item = usize> + '_ {
        let top = self.top(h);
        (0..self.all.len()).filter(move |&g| self.top(g) == top)
    }
    /// What the place of a hold is held to, whichever of its sheets is.
    pub fn body(&self, h: usize) -> Option<u32> {
        self.group(h).find_map(|g| self.all[g].body)
    }
    /// All that holds its place there.
    pub fn spots(&self, h: usize) -> Vec<Spot> {
        if self.group(h).any(|g| self.all[g].good) {
            return Vec::new();
        }
        let all = self.group(h).flat_map(|g| &self.all[g].spots);
        all.copied().collect()
    }
    /// The hold of a sheet at or near a place, and how far that is.
    fn near(&self, part: usize, p: DVec3, good: impl Fn(usize) -> bool) -> Option<(usize, f64)> {
        let mine = (0..self.all.len()).filter(|&h| self.all[h].part == part && good(h));
        let far = mine.map(|h| (h, self.all[h].at.distance(p)));
        far.min_by(|a, b| a.1.total_cmp(&b.1))
    }
    fn add(&mut self, part: usize, at: DVec3) -> usize {
        self.all.push(Hold {
            part,
            at,
            body: None,
            spots: Vec::new(),
            good: false,
        });
        self.up.push(self.up.len());
        self.all.len() - 1
    }
    /// A corner of the sheet for something to hold on to at `p`.
    pub fn any(&mut self, part: usize, p: DVec3) -> usize {
        match self.near(part, p, |_| true) {
            Some((h, far)) if far < ROOM * self.cell => h,
            _ => self.add(part, p),
        }
    }
    /// Holds a sheet to a rigid thing with some fasteners. Corners closer together than most of a
    /// cell would only cut the sheet up, so where a corner near is held already by something that
    /// is itself `linked` to this one, they add to that. Where it is not and there is no room for
    /// another corner, returns what is held there: the two are to be joined directly.
    pub fn tie(
        &mut self,
        part: usize,
        p: DVec3,
        body: u32,
        spots: Vec<Spot>,
        linked: impl Fn(u32, u32) -> bool,
    ) -> Option<(u32, Vec<Spot>)> {
        let free = |s: &Self, h: usize| s.body(h).is_none_or(|b| b == body);
        let mut h = self.near(part, p, |h| free(self, h));
        h = h.filter(|h| h.1 < SHARED * self.cell);
        if h.is_none() {
            if let Some((g, far)) = self.near(part, p, |_| true) {
                let other = self.body(g).expect("only a held corner is not free");
                if far < CLOSE * self.cell && linked(other, body) {
                    self.moved += spots.len();
                    h = Some((g, far));
                } else if far < ROOM * self.cell {
                    return Some((other, spots));
                }
            }
        }
        let h = h.map_or_else(|| self.add(part, p), |h| h.0);
        let held = self.group(h).find(|&g| self.all[g].body.is_some());
        let h = held.unwrap_or(h);
        self.all[h].body.get_or_insert(body);
        self.all[h].spots.extend(spots);
        None
    }
    /// Holds a sheet to something for good.
    pub fn fix(&mut self, part: usize, p: DVec3, body: u32) {
        let h = self.add(part, p);
        (self.all[h].body, self.all[h].good) = (Some(body), true);
    }
    /// Two holds of a sheet turned out to be one corner. Returns what they are held to, if that
    /// is two things: those are to be joined directly, by what held the second.
    pub fn same(&mut self, h: usize, g: usize) -> Option<([u32; 2], Vec<Spot>)> {
        let direct = match (self.body(h), self.body(g)) {
            (Some(a), Some(b)) if a != b => {
                let mut spots = self.spots(g);
                if spots.is_empty() {
                    spots = self.spots(h);
                }
                for k in self.group(g).collect::<Vec<_>>() {
                    self.all[k].spots.clear();
                    (self.all[k].body, self.all[k].good) = (None, false);
                }
                Some(([a, b], spots))
            }
            _ => None,
        };
        let (h, g) = (self.top(h), self.top(g));
        self.up[h.max(g)] = h.min(g);
        direct
    }
    /// The middle of what is to be one corner, and how far the furthest is from it.
    fn middle(&self, h: usize, g: usize) -> (DVec3, f64) {
        let all: Vec<DVec3> = self
            .group(h)
            .chain(self.group(g))
            .map(|i| self.all[i].at)
            .collect();
        let at = all.iter().sum::<DVec3>() / all.len() as f64;
        (at, all.iter().map(|p| p.distance(at)).fold(0.0, f64::max))
    }
    /// Joins two sheets at or near `p`, where they touch: by a corner that both have. It is one
    /// that either has already if they touch there too, and if there is none, a new one. Where
    /// both have one and those are held by two things already, returns those: they are to be
    /// joined directly.
    pub fn join(&mut self, a: usize, b: usize, p: DVec3) -> Option<[u32; 2]> {
        let has = |s: &Self, h: usize, part: usize| s.group(h).any(|i| s.all[i].part == part);
        let same = |&h: &usize| self.all[h].at.distance(p) < SAME * self.cell && has(self, h, b);
        let near = |s: &Self, part: usize| -> Vec<usize> {
            let close =
                |&h: &usize| s.all[h].part == part && s.all[h].at.distance(p) < SHARED * s.cell;
            (0..s.all.len()).filter(close).collect()
        };
        let (mine, theirs) = (near(self, a), near(self, b));
        if mine.iter().any(same) {
            self.moved += 1;
            return None;
        }
        let mut ways: Vec<Way> = Vec::new();
        for &h in &mine {
            for &g in theirs.iter().filter(|&&g| !has(self, g, a)) {
                let off = match (self.body(h), self.body(g)) {
                    (Some(x), Some(y)) if x != y => self.all[h].at.distance(self.all[g].at) * 0.5,
                    _ => self.middle(h, g).1,
                };
                ways.push((off, h, Ok(g)));
            }
        }
        for (all, other) in [(&mine, b), (&theirs, a)] {
            for &h in all {
                let at = self.middle(h, h).0;
                let on = self.seek[other].as_ref().expect("a sheet").near(at).0;
                let taken = self.near(other, on, |_| true);
                if taken.is_none_or(|t| t.1 > ROOM * self.cell) && !has(self, h, other) {
                    ways.push((0.5 * at.distance(on), h, Err((other, on))));
                }
            }
        }
        ways.retain(|w| w.0 < DRAWN * self.cell);
        // Not far off, and not far away either.
        let bad = |w: &Way| w.0 + 0.2 * self.all[w.1].at.distance(p);
        let best = ways.into_iter().min_by(|v, w| bad(v).total_cmp(&bad(w)));
        let (h, g) = match best {
            Some((_, h, Ok(g))) => (h, g),
            Some((_, h, Err((other, on)))) => (h, self.add(other, on)),
            None => {
                let room = |s: &Self, part: usize| {
                    let near = s.near(part, p, |_| true);
                    near.is_none_or(|n| n.1 > ROOM * s.cell)
                };
                if !room(self, a) || !room(self, b) {
                    self.dropped += 1;
                    return None;
                }
                (self.add(a, p), self.add(b, p))
            }
        };
        if let (Some(x), Some(y)) = (self.body(h), self.body(g)) {
            if x != y {
                return Some([x, y]);
            }
        }
        let (h, g) = (self.top(h), self.top(g));
        self.up[h.max(g)] = h.min(g);
        None
    }
}

/// What a fastener between two parts holds, by the weaker of them.
///
/// A spot weld pulls a button out of the thinner sheet: k·t·d·σ with the usual nugget
/// d = 5√t (mm), k 3.2 in shear and 2.0 pulled apart, which gives the tests' 5 kN and 3 kN for
/// 1 mm of mild steel and 15 and 9 for 1.15 mm of DP780 (Masuda and Chen 2017). A 10 mm bolt
/// tears its hole at 2.5·t·d·σ or pulls its head through. Glue and clips hold by their area.
pub fn fastener(kind: JoinKind, at: DVec3, normal: DVec3, a: &Part, b: &Part) -> Spot {
    let soft = |p: &Part| matches!(p.material, Kit::Glass | Kit::Plastic) && p.gauge > 0.0;
    let one = |p: &Part| {
        let (t, s) = (p.gauge, ultimate(&p.material));
        if t == 0.0 {
            return (f64::MAX, f64::MAX);
        }
        match kind {
            JoinKind::Bolt => (
                std::f64::consts::PI * 0.018 * t * 0.6 * s,
                2.5 * t * 0.01 * s,
            ),
            _ => {
                let nugget = 5e-3 * (t * 1e3).sqrt();
                (2.0 * t * nugget * s, 3.2 * t * nugget * s)
            }
        }
    };
    let (p, q) = (one(a), one(b));
    let (mut pull, mut shear) = (p.0.min(q.0), p.1.min(q.1));
    if kind == JoinKind::Bond {
        // One fastening stands for 45 mm of a 12 mm bead.
        let pa = if soft(a) || soft(b) { 5e6 } else { 15e6 };
        (pull, shear) = (0.7 * pa * 0.045 * 0.012, pa * 0.045 * 0.012);
    }
    if pull == f64::MAX {
        (pull, shear) = (40e3, 60e3);
    }
    let thin = [a.gauge, b.gauge].into_iter().filter(|&t| t > 0.0);
    Spot {
        at: at.to_array(),
        normal: normal.to_array(),
        pull,
        shear,
        open: thin.fold(3e-3, f64::min),
    }
}
