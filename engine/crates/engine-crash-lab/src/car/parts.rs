//! The Kit's assembly sorted by what each piece is to the solver: a rod that bends, a sheet, a
//! lump, or something too small for either, which is taken as rigid.

use super::net::Mesh;
use super::rod::{Rod, Run};
use engine_crash::Material;
use engine_vehiclegen::kit::asm::{Assembly, Axle, Piece, Resolved, Role, Swept};
use engine_vehiclegen::kit::join::JoinKind;
use engine_vehiclegen::kit::{wall_runs::member_of, Material as Kit};
use glam::DVec3;
use std::collections::BTreeMap;

pub enum Shape {
    Rod(Rod),
    Sheet,
    /// A block with a skin of its own.
    Block,
    /// Smaller than a cell: rigid, and lost inside whatever is around it.
    Stub,
}

pub struct Part {
    pub name: String,
    pub role: Role,
    pub shape: Shape,
    pub material: Kit,
    pub gauge: f64,
    /// The sheet that a fastener holds (m).
    pub held: f64,
    /// How thick the sheet was measured, and how far to either side of the one here it lies (m).
    pub thin: Option<f64>,
    pub deep: Option<f64>,
    pub mesh: Mesh,
    /// Its own mass (kg), and what rides on it: spread evenly, and at places.
    pub mass: f64,
    pub even: f64,
    pub at: Vec<(DVec3, f64)>,
}

/// What holds two parts together.
#[derive(Clone)]
pub struct Join {
    pub parts: [usize; 2],
    pub kind: JoinKind,
    pub points: Vec<DVec3>,
    /// The two are one piece of metal there.
    pub one: bool,
}

impl Join {
    /// A hinge or a latch.
    pub fn gives(&self) -> bool {
        matches!(self.kind, JoinKind::Hinge | JoinKind::Latch)
    }
}

/// Something that is only mass (a seat, a trim panel): where it is and which parts carry it, at
/// which places.
pub struct Load {
    pub at: DVec3,
    pub mass: f64,
    pub on: Vec<(usize, DVec3)>,
}

pub struct Parts {
    pub parts: Vec<Part>,
    pub joins: Vec<Join>,
    pub loads: Vec<Load>,
    pub axles: Vec<Axle>,
}

/// The mass's middle, taking a mesh as a shell of one thickness.
pub fn middle(m: &Mesh) -> DVec3 {
    let (mut sum, mut all) = (DVec3::ZERO, 0.0);
    for &t in &m.t {
        let [a, b, c] = m.corners(t);
        let area = m.normal(t).length();
        sum += (a + b + c) / 3.0 * area;
        all += area;
    }
    sum / all
}

/// A sheet no longer than this many cells is too short to show a bend. A narrow one that is longer
/// has as little metal, but it bends: taken as rigid, the strip under a door's window was a bar a
/// metre long that held a pole off with 60 kN.
pub const SHORT: f64 = 1.5;

/// How long a piece is, from corner to corner of the box round it (m).
fn long(p: &Piece) -> f64 {
    let (lo, hi) = p.bbox();
    lo.distance(hi)
}

/// How thick a part's sheet is (m). The Kit gives a screen the mean gauge of the layers it was
/// measured in and lets the rest of its mass ride on it. Bent as fast as in a crash they go as one
/// pane, as thick as it is heavy.
fn gauge(p: &Piece) -> f64 {
    match p.material {
        Kit::Glass => p.gauge * (1.0 + p.mass / p.own_mass()),
        _ => p.gauge,
    }
}

/// The Kit thins or thickens a fitted part's sheet until what is drawn of it weighs what it should.
/// A weld holds as well as the real sheet: at least as thick as measured, and thicker where one
/// wall stands for several with welds of their own.
fn held(p: &Piece) -> f64 {
    p.measured.map_or(p.gauge, |m| m.max(p.gauge))
}

fn is_load(p: &Piece) -> bool {
    p.name.starts_with("rides_") || p.name.contains("_part_")
}

impl Parts {
    /// Sorts an assembly for cells of `cell`.
    pub fn new(a: &Assembly, r: &Resolved, cell: f64) -> Parts {
        let mesh = |p: &Piece| Mesh {
            x: p.mesh.0.clone(),
            t: p.mesh.1.clone(),
        };
        let mut parts: Vec<Part> = Vec::new();
        let mut of: BTreeMap<&str, usize> = BTreeMap::new();
        for p in a.pieces.iter().filter(|p| !is_load(p)) {
            // A member's next run goes on where the last one ends.
            if let (Some(s), Some(last)) = (&p.swept, parts.last_mut()) {
                if member_of(&last.name) == member_of(&p.name) && last.go_on(s, p) {
                    of.insert(&p.name, parts.len() - 1);
                    continue;
                }
            }
            let shape = match &p.swept {
                _ if p.role == Role::Block => Shape::Block,
                Some(s) => Shape::Rod(Rod::new(s, run(s, p))),
                // A strut's tube is no sheet metal: nothing dents it before its mounts give.
                None if p.name.starts_with("rear_strut") => Shape::Stub,
                None if p.area() < 2.0 * cell * cell && long(p) < SHORT * cell => Shape::Stub,
                None => Shape::Sheet,
            };
            of.insert(&p.name, parts.len());
            parts.push(Part {
                name: p.name.clone(),
                role: p.role,
                shape,
                material: p.material,
                gauge: gauge(p),
                held: held(p),
                thin: p.measured,
                deep: p.deep,
                mesh: mesh(p),
                mass: p.own_mass(),
                even: if p.role == Role::Block { 0.0 } else { p.mass },
                at: Vec::new(),
            });
        }
        for p in &mut parts {
            if matches!(&p.shape, Shape::Rod(r) if r.long() < cell) {
                p.shape = Shape::Stub;
            }
        }
        for (name, places) in &a.riding_at {
            if let Some(&k) = of.get(name.as_str()) {
                parts[k].even -= places.iter().map(|p| p.1).sum::<f64>();
                parts[k].at.extend(places.iter().filter(|p| p.1 > 0.0));
            }
        }
        let mut joins = Vec::new();
        let mut on: BTreeMap<&str, Vec<(usize, DVec3)>> = BTreeMap::new();
        for j in &r.joins {
            match (of.get(j.a.as_str()), of.get(j.b.as_str())) {
                (Some(&a), Some(&b)) if a != b => joins.push(Join {
                    parts: [a, b],
                    kind: j.kind,
                    points: j.points.clone(),
                    one: false,
                }),
                (None, Some(&k)) => on
                    .entry(&j.a)
                    .or_default()
                    .extend(j.points.iter().map(|&p| (k, p))),
                (Some(&k), None) => on
                    .entry(&j.b)
                    .or_default()
                    .extend(j.points.iter().map(|&p| (k, p))),
                _ => {}
            }
        }
        let loads = a.pieces.iter().filter(|p| is_load(p)).map(|p| Load {
            at: middle(&mesh(p)),
            mass: p.own_mass() + p.mass,
            on: on.remove(p.name.as_str()).unwrap_or_default(),
        });
        let mut all = Parts {
            loads: loads.collect(),
            parts,
            joins,
            axles: a.axles.clone(),
        };
        // While they are whole: under the door's own sheet a frame's legs go on.
        super::frame::close(&mut all);
        trim_laps(&mut all.parts, &all.joins);
        all
    }
}

/// Where a sheet laps onto a larger one that it is fastened to, the two are one there: the
/// smaller gives up its flange, and its edge is held where the flange was.
fn trim_laps(parts: &mut [Part], joins: &[Join]) {
    let mut on: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let area: Vec<f64> = parts.iter().map(|p| p.mesh.area()).collect();
    for j in joins.iter().filter(|j| !j.gives()) {
        let [a, b] = j.parts;
        if !parts[a].rigid() && !parts[b].rigid() {
            let (small, large) = if area[a] < area[b] { (a, b) } else { (b, a) };
            on.entry(small).or_default().push(large);
        }
    }
    let whole: Vec<Mesh> = parts.iter().map(|p| p.mesh.clone()).collect();
    for (k, on) in on {
        let mut left = whole[k].clone();
        on.iter().for_each(|&l| {
            super::sheets::trim(&mut left, &whole[l]);
        });
        // Something has to be left to hold.
        if left.area() > 0.2 * area[k] {
            parts[k].mesh = left;
        }
    }
}

fn run(s: &Swept, p: &Piece) -> Run {
    Run {
        to: 0.0,
        gauge: p.gauge,
        sheets: s.sheets,
    }
}

impl Part {
    fn go_on(&mut self, s: &Swept, p: &Piece) -> bool {
        let Shape::Rod(r) = &mut self.shape else {
            return false;
        };
        if !r.go_on(s, run(s, p)) {
            return false;
        }
        let base = self.mesh.x.len() as u32;
        self.mesh.x.extend(&p.mesh.0);
        let more = p.mesh.1.iter().map(|t| t.map(|i| i + base));
        self.mesh.t.extend(more);
        self.mass += p.own_mass();
        self.even += p.mass;
        true
    }
    /// Whether it moves as rigid stations rather than as a sheet.
    pub fn rigid(&self) -> bool {
        !matches!(self.shape, Shape::Sheet)
    }
}

/// The Kit's materials as the solver's. Where the Kit knows only a yield stress, the ultimate is
/// taken as half as much again, and no more than 300 MPa above it: about what automotive grades
/// have, from mild steel to press-hardened.
pub fn material(m: &Kit) -> Material {
    match *m {
        Kit::Steel(g) => Material::steel(&format!("{g:?}"), g.yield_pa(), g.ultimate_pa()),
        Kit::Metal {
            density,
            e_pa,
            yield_pa,
            ..
        } => {
            let mpa = (yield_pa / 1e6).round();
            let most = (1.5 * yield_pa).min(yield_pa + 300e6);
            Material {
                density,
                e: e_pa,
                ..Material::steel(&format!("{mpa} MPa"), yield_pa, most)
            }
        }
        Kit::Glass => Material::tempered(),
        Kit::Plastic => Material::plastic(),
    }
}
impl Part {
    /// What its sheet is made of: the Kit has one kind of glass, and a car two.
    pub fn stuff(&self) -> Material {
        match self.material {
            Kit::Glass if self.name.starts_with("glass_windshield") => Material::laminated(),
            _ => material(&self.material),
        }
    }
}

/// The stress a fastener has to tear it at (Pa).
pub fn ultimate(m: &Kit) -> f64 {
    match *m {
        Kit::Steel(g) => g.ultimate_pa(),
        Kit::Metal { yield_pa, .. } => (1.5 * yield_pa).min(yield_pa + 300e6),
        Kit::Glass => 50e6,
        Kit::Plastic => 30e6,
    }
}
