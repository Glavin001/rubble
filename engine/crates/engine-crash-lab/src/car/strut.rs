//! What a strut stands under: a plate below its tower's top, or below the sheet its tube meets.

use super::build::Build;
use super::net::Seek;
use engine_crash::model::Tie;
use glam::DVec3;
use std::collections::BTreeSet;
use std::f64::consts::TAU;

/// Half as wide as the plate is (m). One that is sold for a car has [155 mm across
/// all](https://partsfinder.bilsteingroup.com/article/febi/27362).
const PLATE: f64 = 0.5 * 0.155;
/// Its three studs stand on a circle within that (m).
const STUDS: f64 = 0.055;

pub fn is_tower(name: &str) -> bool {
    name.starts_with("strut_tower")
}

/// A plate: what sheet lies on it, its middle, and its body.
pub struct Seat {
    sheet: usize,
    at: DVec3,
    body: u32,
}

impl Build<'_> {
    /// Puts the plates in and holds each by its studs. A tower too small for cells of its own is
    /// the plate itself.
    pub fn towers(&mut self) {
        let of = self.of;
        for (k, p) in of.parts.iter().enumerate() {
            let at = self.top(k);
            let (sheet, body) = if is_tower(&p.name) && p.rigid() {
                (None, self.nearest(k, at))
            } else if is_tower(&p.name) {
                (Some(k), self.body(at))
            } else if p.name.starts_with("rear_strut") {
                let on = of.joins.iter().filter(|j| j.parts.contains(&k));
                let on = on.map(|j| j.parts[(j.parts[0] == k) as usize]);
                let on = on.filter(|&o| !of.parts[o].rigid());
                let far = |o: &usize| Seek::new(&of.parts[*o].mesh).near(at).1;
                let on = on.min_by(|a, b| far(a).total_cmp(&far(b)));
                (on, self.nearest(k, at))
            } else {
                continue;
            };
            self.plates.insert(k, body);
            let Some(sheet) = sheet.filter(|&s| !of.parts[s].rigid()) else {
                continue;
            };
            // As far out as the panel goes.
            let seek = Seek::new(&of.parts[sheet].mesh);
            let mut studs: Vec<DVec3> = Vec::new();
            for third in 0..3 {
                let t = (0.25 + third as f64 / 3.0) * TAU;
                let q = seek.near(at + STUDS * DVec3::new(t.cos(), 0.0, t.sin())).0;
                if studs.iter().all(|b| b.distance(q) > 0.03) {
                    studs.push(q);
                }
            }
            studs.iter().for_each(|&q| self.holds.fix(sheet, q, body));
            self.seats.push(Seat { sheet, at, body });
        }
    }
    /// Lays the sheets on them. A strut pushes with all of its plate: held by the studs alone, a
    /// fine mesh let them punch through a tower as the car stood. Returns all corners on them, which
    /// stay where they are when parts are moved clear of each other: a wheel stands below.
    pub fn lay(&mut self) -> BTreeSet<u32> {
        let held: BTreeSet<u32> = self.m.ties.iter().map(|t| t.point).collect();
        for s in &self.seats {
            let (_, points) = self.cut[s.sheet].as_ref().expect("a sheet is cut");
            let x = |p: u32| DVec3::from(self.m.points[p as usize]);
            let on = points.iter().copied();
            let on = on.filter(|&p| x(p).distance(s.at) < PLATE && !held.contains(&p));
            let on: BTreeSet<u32> = on.collect();
            self.m.ties.extend(on.iter().map(|&p| Tie::new(p, s.body)));
        }
        let plate = |t: &&Tie| self.seats.iter().any(|s| s.body == t.body);
        self.m.ties.iter().filter(plate).map(|t| t.point).collect()
    }
    /// Where a strut meets its tower: the highest place it has a corner to hold by.
    pub fn top(&self, part: usize) -> DVec3 {
        let m = &self.of.parts[part].mesh;
        let high = m.x.iter().map(|p| p.y).fold(f64::MIN, f64::max);
        let near: Vec<DVec3> = m.x.iter().copied().filter(|p| p.y > high - 0.03).collect();
        near.iter().sum::<DVec3>() / near.len() as f64
    }
}
