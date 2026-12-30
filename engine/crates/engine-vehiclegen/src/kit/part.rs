//! What a kit part is and what it gives: sheets, joins, hard points.

use super::{Join, Layout};
use crate::structure::{Grade, RHO_STEEL};
use glam::DVec3;
use std::collections::HashMap;

/// What a sheet is made of.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Material {
    Steel(Grade),
    /// any sheet metal by its own numbers (a grade the table has no name for, aluminium)
    Metal { density: f64, e_pa: f64, yield_pa: f64, flow_pa: f64 },
    Glass,
    Plastic,
}

impl Material {
    /// kg/m³
    pub fn density(self) -> f64 {
        match self {
            Material::Steel(_) => RHO_STEEL,
            Material::Metal { density, .. } => density,
            Material::Glass => 2500.0,
            Material::Plastic => 1000.0,
        }
    }
}

/// What a sheet belongs to: the reduction welds the body into one structure and hangs the
/// others on it by their joins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// the welded body-in-white
    Body,
    /// hinged and latched: doors, hood, lid
    Closure,
    /// bolted on: fenders, bumper beams and covers, subframes
    Bolted,
}

/// One sheet of a part: a triangle mesh with a thickness.
#[derive(Clone, Debug)]
pub struct Sheet {
    /// unique in the vehicle; a pair ends `_l` / `_r`
    pub name: String,
    pub class: Class,
    pub material: Material,
    /// thickness (m)
    pub gauge: f64,
    pub v: Vec<DVec3>,
    pub t: Vec<[u32; 3]>,
    /// what rides on it that is not its own sheet (trim, sealer, wiring; kg)
    pub rides: f64,
}

impl Sheet {
    pub fn steel(name: impl Into<String>, grade: Grade, gauge: f64, mesh: (Vec<DVec3>, Vec<[u32; 3]>)) -> Sheet {
        Sheet { name: name.into(), class: Class::Body, material: Material::Steel(grade), gauge, v: mesh.0, t: mesh.1, rides: 0.0 }
    }
    /// m²
    pub fn area(&self) -> f64 {
        self.t.iter().map(|t| 0.5 * (self.v[t[1] as usize] - self.v[t[0] as usize]).cross(self.v[t[2] as usize] - self.v[t[0] as usize]).length()).sum()
    }
    /// The sheet's own mass (kg).
    pub fn mass(&self) -> f64 {
        self.area() * self.gauge * self.material.density()
    }
    /// (lowest corner, highest corner)
    pub fn bbox(&self) -> (DVec3, DVec3) {
        self.v.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), p| (lo.min(*p), hi.max(*p)))
    }
    /// The total length of the edges that belong to one triangle only (m): 0 for a closed
    /// cell, a section's two end rings for an open tube.
    pub fn free_edge_length(&self) -> f64 {
        let mut n: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &self.t {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                *n.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        n.iter().filter(|e| *e.1 == 1).map(|(e, _)| (self.v[e.0 as usize] - self.v[e.1 as usize]).length()).sum()
    }
    /// The same sheet on the other side of the car (x mirrored, winding kept outward), its
    /// name's `_l` made `_r`.
    pub fn mirrored(&self) -> Sheet {
        let name = match self.name.strip_suffix("_l") {
            Some(n) => format!("{n}_r"),
            None => format!("{}_r", self.name),
        };
        Sheet { name, v: self.v.iter().map(|p| DVec3::new(-p.x, p.y, p.z)).collect(), t: self.t.iter().map(|t| [t[0], t[2], t[1]]).collect(), ..self.clone() }
    }
}

/// A point that must keep a node of its own in the reduced car (a hinge, a latch, a mount, a
/// member's joint), so that steel added elsewhere does not move it.
#[derive(Clone, Debug)]
pub struct HardPoint {
    pub name: String,
    /// the sheet it is on
    pub sheet: String,
    pub pos: DVec3,
}

/// What a part gives.
#[derive(Clone, Debug, Default)]
pub struct PartOut {
    pub sheets: Vec<Sheet>,
    pub joins: Vec<Join>,
    pub hard_points: Vec<HardPoint>,
    /// The design's own parts this one takes the place of (names; a name ending `*` is a
    /// prefix).
    pub replaces: Vec<String>,
}

impl PartOut {
    /// Both sides of the car from the left side's sheets, joins and points.
    pub fn both_sides(mut self) -> PartOut {
        let r = |n: &str| n.strip_suffix("_l").map_or_else(|| n.to_string(), |s| format!("{s}_r"));
        let flip = |p: DVec3| DVec3::new(-p.x, p.y, p.z);
        let sheets: Vec<Sheet> = self.sheets.iter().map(Sheet::mirrored).collect();
        let joins: Vec<Join> = self.joins.iter().map(|j| Join { a: r(&j.a), b: r(&j.b), points: j.points.iter().map(|p| flip(*p)).collect(), ..j.clone() }).collect();
        let points: Vec<HardPoint> = self.hard_points.iter().map(|h| HardPoint { name: r(&h.name), sheet: r(&h.sheet), pos: flip(h.pos) }).collect();
        let replaces: Vec<String> = self.replaces.iter().map(|n| r(n)).filter(|n| !self.replaces.contains(n)).collect();
        self.sheets.extend(sheets);
        self.joins.extend(joins);
        self.hard_points.extend(points);
        self.replaces.extend(replaces);
        self
    }
}

/// What a part is built on: the vehicle's layout and the sheets of the design it stands in
/// (to meet a neighbour where it really is).
pub struct Ctx<'a> {
    pub layout: &'a Layout,
    pub base: &'a [Sheet],
}

impl Ctx<'_> {
    pub fn sheet(&self, name: &str) -> Option<&Sheet> {
        self.base.iter().find(|s| s.name == name)
    }
}

/// A part of the catalog: parameters in, steel out.
pub trait PartDef {
    /// The catalog part it is (`docs/vehicle-part-table.md`): `rear_wheel_house`.
    fn slot(&self) -> &'static str;
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String>;
}

/// A design's own sheets at a stated gauge and grade: the part keeps the geometry the design
/// drew (until the kit draws it) and takes its steel from the part table. `names` are the
/// design's sheets (a name ending `*` is a prefix).
pub struct Resheet {
    pub slot: &'static str,
    pub names: &'static [&'static str],
    pub gauge: f64,
    pub grade: crate::structure::Grade,
}

impl PartDef for Resheet {
    fn slot(&self) -> &'static str {
        self.slot
    }
    fn build(&self, ctx: &Ctx) -> Result<PartOut, String> {
        let is = |n: &str| self.names.iter().any(|r| r.strip_suffix('*').map_or(*r == n, |pre| n.starts_with(pre)));
        let sheets: Vec<Sheet> = ctx.base.iter().filter(|s| is(&s.name)).map(|s| Sheet { rides: 0.0, ..Sheet::steel(s.name.clone(), self.grade, self.gauge, (s.v.clone(), s.t.clone())) }).collect();
        if sheets.is_empty() {
            return Err(format!("the design has none of {:?}", self.names));
        }
        Ok(PartOut { replaces: sheets.iter().map(|s| s.name.clone()).collect(), sheets, ..PartOut::default() })
    }
}

/// The checks every part's output passes (the kit's rules; the messages name the sheet).
pub fn check(out: &PartOut) -> Result<(), String> {
    for s in &out.sheets {
        if s.t.is_empty() || s.v.iter().any(|p| !p.is_finite()) {
            return Err(format!("{}: no triangles, or a point that is not finite", s.name));
        }
        if !(0.4e-3..=6.0e-3).contains(&s.gauge) {
            return Err(format!("{}: gauge {:.2} mm is not sheet (0.4 to 6 mm)", s.name, s.gauge * 1e3));
        }
        if s.t.iter().flatten().any(|i| *i as usize >= s.v.len()) {
            return Err(format!("{}: a triangle names a vertex it does not have", s.name));
        }
        if out.sheets.iter().filter(|o| o.name == s.name).count() > 1 {
            return Err(format!("{}: two sheets with one name", s.name));
        }
    }
    for j in &out.joins {
        if j.a == j.b || j.points.is_empty() {
            return Err(format!("join {} to {}: needs two parts and at least one place", j.a, j.b));
        }
    }
    Ok(())
}
