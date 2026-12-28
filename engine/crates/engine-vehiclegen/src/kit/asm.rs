//! An assembly: a whole thing written as pieces and how they are fastened, with nothing
//! underneath it (`docs/vehicle-kit.md`, "The compositional core").
//!
//! A piece is a mesh with what it is made of ([`Piece`]): a sheet of some gauge, or a block
//! with a mass. Pieces are made from the general shapes of [`super::prim`] by ordinary code,
//! so a vehicle is a function that adds pieces, and a part type (a rail, a pillar) is a
//! function or struct that returns one. Fastenings name two pieces ([`Assembly::fasten`]).
//! A weld's place can be left to the assembly: it is where the two pieces' sheets really
//! touch ([`Place::Touch`]), and two pieces that do not touch are an error that says how far
//! apart they are, not a weld across a gap.
//!
//! What an assembly gives for free ([`Assembly::resolve`]): every sheet checked (gauge,
//! finite, named once), every fastening with a place, the body one welded whole, nothing
//! riding on nothing, and the left side mirrored to the right ([`Assembly::mirror_left`]).
//! The back end writes it as a neutral summary (`gen2::fe_summary`) and reduces it like any
//! other car.

use super::prim;
use super::shape::Tri;
use super::{HardPoint, Join, JoinKind, Material};
use glam::DVec3;

/// What a piece is in the assembly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// welded structure: the pieces fastened by welds and bonds must make one whole
    Body,
    /// hinged and latched to the body
    Closure,
    /// bolted or clipped on
    Bolted,
    /// a rigid lump with a mass (an engine, a battery, a counterweight)
    Block,
}

/// One piece.
#[derive(Clone, Debug)]
pub struct Piece {
    /// unique; a left piece ends `_l` and gets a mirrored `_r`
    pub name: String,
    pub role: Role,
    pub material: Material,
    /// a sheet's thickness (m); not used by a block
    pub gauge: f64,
    /// what a fitted sheet was measured at (m), where `gauge` makes up for its drawn area
    pub measured: Option<f64>,
    /// how far to either side of a fitted sheet the measured part's metal lies (m, 95 of 100
    /// places): the depth of a pressed section that the fit brings down to one sheet
    pub deep: Option<f64>,
    pub mesh: Tri,
    /// a block's whole mass, or what rides on a sheet beyond its own (kg)
    pub mass: f64,
    /// whether it is painted outer surface (drawn, and the collision skin's source)
    pub outer: bool,
    /// what is drawn for it when that is not its mesh (a fitted panel drawn finer than its
    /// physics grid: [`super::drawn`]); empty: drawn by another piece of its part
    pub drawn: Option<Tri>,
    /// what is drawn dark in its openings and is no part of its physics (a cover's grille and
    /// lamp inserts: [`super::drawn_insert`])
    pub insert: Option<Tri>,
    /// the stations it is swept through, when it is a member
    pub swept: Option<Swept>,
}

/// A member as what it is, a section along a path, for a back end that builds members.
#[derive(Clone, Debug)]
pub struct Swept {
    pub stations: Vec<prim::Station>,
    /// whether its outline closes on itself
    pub closed: bool,
    /// how many equal sheets nested in one another its gauge stands for, (Σt)² / Σt²: each
    /// buckles and folds at its own gauge
    pub sheets: f64,
}

impl Swept {
    fn flip(&self) -> Swept {
        let st = |s: &prim::Station| prim::Station { at: flip(s.at), u: flip(s.u), v: flip(s.v), ring: s.ring.clone() };
        Swept { stations: self.stations.iter().map(st).collect(), ..self.clone() }
    }
}

impl Piece {
    pub fn sheet(name: impl Into<String>, role: Role, material: Material, gauge: f64, mesh: Tri) -> Piece {
        Piece { name: name.into(), role, material, gauge, measured: None, deep: None, mesh, mass: 0.0, outer: false, drawn: None, insert: None, swept: None }
    }
    pub fn block(name: impl Into<String>, mass: f64, mesh: Tri) -> Piece {
        Piece { name: name.into(), role: Role::Block, material: Material::Plastic, gauge: 0.0, measured: None, deep: None, mesh, mass, outer: false, drawn: None, insert: None, swept: None }
    }
    pub fn outer(mut self) -> Piece {
        self.outer = true;
        self
    }
    pub fn area(&self) -> f64 {
        self.mesh.1.iter().map(|t| 0.5 * (self.mesh.0[t[1] as usize] - self.mesh.0[t[0] as usize]).cross(self.mesh.0[t[2] as usize] - self.mesh.0[t[0] as usize]).length()).sum()
    }
    /// The piece's own mass: a sheet's area by its gauge and density, a block's stated one.
    pub fn own_mass(&self) -> f64 {
        if self.role == Role::Block {
            self.mass
        } else {
            self.area() * self.gauge * self.material.density()
        }
    }
    pub fn bbox(&self) -> (DVec3, DVec3) {
        self.mesh.0.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(lo, hi), p| (lo.min(*p), hi.max(*p)))
    }
}

/// Where a fastening is.
#[derive(Clone, Debug)]
pub enum Place {
    /// at these points
    Points(Vec<DVec3>),
    /// wherever the two pieces come within `reach` of each other, one fastener every `pitch`
    Touch { reach: f64, pitch: f64 },
}

#[derive(Clone, Debug)]
pub struct Fasten {
    pub a: String,
    pub b: String,
    pub kind: JoinKind,
    pub place: Place,
}

/// An axle: where its two wheels are.
#[derive(Clone, Copy, Debug)]
pub struct Axle {
    pub z: f64,
    pub track: f64,
    pub wheel_y: f64,
    pub tyre_r: f64,
    /// the tyre's width (m)
    pub tyre_w: f64,
    /// one wheel (tyre and rim) and one hub with its brake and knuckle (kg)
    pub wheel_kg: f64,
    pub hub_kg: f64,
}

impl Axle {
    /// An axle of passenger-car wheels: a 0.21 m tyre, 19 kg a wheel, 17 kg a hub.
    pub fn car(z: f64, track: f64, tyre_r: f64) -> Axle {
        Axle { z, track, wheel_y: tyre_r, tyre_r, tyre_w: 0.21, wheel_kg: 19.0, hub_kg: 17.0 }
    }
}

/// A weld row's reach (two sheets' mid-surfaces a flange apart) and pitch (m).
pub const WELD: Place = Place::Touch { reach: 0.012, pitch: 0.045 };

#[derive(Clone, Debug, Default)]
pub struct Assembly {
    pub name: String,
    pub pieces: Vec<Piece>,
    pub fastens: Vec<Fasten>,
    pub points: Vec<HardPoint>,
    pub axles: Vec<Axle>,
    /// what the writer decided that a reader should know (printed with the summary)
    pub notes: Vec<String>,
    /// where a piece's riding mass sits when not spread evenly over it: the piece's name and its
    /// places with their kg ([`super::fitted_rides`]); the writer weights the mass toward them
    pub riding_at: Vec<(String, Vec<(DVec3, f64)>)>,
}

/// An assembly with every fastening placed.
#[derive(Clone, Debug)]
pub struct Resolved {
    pub joins: Vec<Join>,
    /// (role, pieces, kg)
    pub mass: Vec<(Role, usize, f64)>,
}

fn other_side(n: &str) -> Option<String> {
    n.strip_suffix("_l").map(|s| format!("{s}_r"))
}

fn flip(p: DVec3) -> DVec3 {
    DVec3::new(-p.x, p.y, p.z)
}

impl Assembly {
    pub fn new(name: impl Into<String>) -> Assembly {
        Assembly { name: name.into(), ..Assembly::default() }
    }
    pub fn add(&mut self, p: Piece) -> &mut Assembly {
        self.pieces.push(p);
        self
    }
    pub fn piece(&self, name: &str) -> Option<&Piece> {
        self.pieces.iter().find(|p| p.name == name)
    }
    pub fn fasten(&mut self, a: &str, b: &str, kind: JoinKind, place: Place) -> &mut Assembly {
        self.fastens.push(Fasten { a: a.into(), b: b.into(), kind, place });
        self
    }
    /// A weld row where `a` and `b` touch.
    pub fn weld(&mut self, a: &str, b: &str) -> &mut Assembly {
        self.fasten(a, b, JoinKind::Weld, WELD)
    }
    /// A point of piece `sheet` that keeps a node of its own in the reduced car.
    pub fn point(&mut self, name: &str, sheet: &str, pos: DVec3) -> &mut Assembly {
        self.points.push(HardPoint { name: name.into(), sheet: sheet.into(), pos });
        self
    }
    /// The right side from the left: every piece named `…_l` again as `…_r` across x = 0,
    /// and every fastening and point that names one, with a centre piece keeping its name.
    pub fn mirror_left(&mut self) -> &mut Assembly {
        let side = |n: &str| other_side(n).unwrap_or_else(|| n.to_string());
        let pieces: Vec<Piece> = self
            .pieces
            .iter()
            .filter_map(|p| Some(Piece { name: other_side(&p.name)?, swept: p.swept.as_ref().map(Swept::flip), mesh: (p.mesh.0.iter().map(|v| flip(*v)).collect(), p.mesh.1.iter().map(|t| [t[0], t[2], t[1]]).collect()), drawn: p.drawn.as_ref().map(|d| (d.0.iter().map(|v| flip(*v)).collect(), d.1.iter().map(|t| [t[0], t[2], t[1]]).collect())), insert: p.insert.as_ref().map(|d| (d.0.iter().map(|v| flip(*v)).collect(), d.1.iter().map(|t| [t[0], t[2], t[1]]).collect())), ..p.clone() }))
            .collect();
        let fastens: Vec<Fasten> = self
            .fastens
            .iter()
            .filter(|f| f.a.ends_with("_l") || f.b.ends_with("_l"))
            .map(|f| Fasten { a: side(&f.a), b: side(&f.b), kind: f.kind, place: if let Place::Points(p) = &f.place { Place::Points(p.iter().map(|p| flip(*p)).collect()) } else { f.place.clone() } })
            .collect();
        let points: Vec<HardPoint> = self.points.iter().filter(|h| h.sheet.ends_with("_l") || h.name.ends_with("_l")).map(|h| HardPoint { name: side(&h.name), sheet: side(&h.sheet), pos: flip(h.pos) }).collect();
        self.pieces.extend(pieces);
        self.fastens.extend(fastens);
        self.points.extend(points);
        self
    }

    /// The running gear the axles state, as blocks: a wheel and a hub at each wheel centre
    /// (the back end hangs each pair on the body by its own hub links; they need no
    /// fastening here). Named `wheel_<axle><L|R>` and `hub_<axle><L|R>`, axles from the front.
    pub fn running_gear(&self) -> Vec<Piece> {
        let mut ax: Vec<&Axle> = self.axles.iter().collect();
        ax.sort_by(|a, b| b.z.total_cmp(&a.z));
        let mut out = Vec::new();
        for (i, a) in ax.iter().enumerate() {
            for (side, sx) in [("L", 1.0), ("R", -1.0)] {
                let c = DVec3::new(sx * 0.5 * a.track, a.wheel_y, a.z);
                let tag = format!("{}{side}", if i == 0 { "F".to_string() } else if i == 1 { "R".to_string() } else { format!("R{i}") });
                out.push(Piece::block(format!("wheel_{tag}"), a.wheel_kg, prim::wheel_solid(c, a.tyre_r, a.tyre_w, 24)));
                out.push(Piece::block(format!("hub_{tag}"), a.hub_kg, prim::wheel_solid(c - DVec3::X * (sx * 0.5 * a.tyre_w), 0.45 * a.tyre_r, 0.5 * a.tyre_w, 12)));
            }
        }
        out
    }

    /// Where two pieces touch: points of `a` within `reach` of `b`, thinned to one every
    /// `pitch`, each moved half way to `b`. `Err` is the least distance between them.
    fn touch(a: &Piece, b: &Piece, reach: f64, pitch: f64) -> Result<Vec<DVec3>, f64> {
        let (blo, bhi) = b.bbox();
        let grid = prim::TriGrid::new(&b.mesh, reach.max(0.02));
        let mut least = f64::MAX;
        let mut at: Vec<DVec3> = Vec::new();
        for p in prim::samples(&a.mesh, 0.5 * pitch) {
            let out = (blo - p).max(p - bhi).max(DVec3::ZERO).length();
            if out > reach {
                least = least.min(out);
                continue;
            }
            match grid.near(p) {
                Some((d, q)) => {
                    least = least.min(d);
                    if d <= reach && at.iter().all(|o| (*o - p).length() >= pitch) {
                        at.push(0.5 * (p + q));
                    }
                }
                None => least = least.min(reach.max(0.02)),
            }
        }
        if at.is_empty() {
            // (how far apart they really are, for the message)
            if least <= reach.max(0.02) {
                least = prim::samples(&a.mesh, 2.0 * pitch).iter().map(|p| prim::nearest(*p, &b.mesh).0).fold(f64::MAX, f64::min);
            }
            Err(least)
        } else {
            Ok(at)
        }
    }

    /// Check every piece and place every fastening. The errors are the kit's guidance: each
    /// names the piece or the pair and what is wrong with it.
    pub fn resolve(&self) -> Result<Resolved, String> {
        for (i, p) in self.pieces.iter().enumerate() {
            let n = &p.name;
            if p.mesh.1.is_empty() || p.mesh.0.iter().any(|v| !v.is_finite()) || p.mesh.1.iter().flatten().any(|k| *k as usize >= p.mesh.0.len()) {
                return Err(format!("{n}: no triangles, a point that is not finite, or a triangle past its points"));
            }
            if self.pieces[..i].iter().any(|o| o.name == *n) {
                return Err(format!("{n}: two pieces with one name"));
            }
            if p.role == Role::Block {
                if p.mass <= 0.0 {
                    return Err(format!("{n}: a block needs a mass"));
                }
            } else if !(0.3e-3..=12.0e-3).contains(&p.gauge) {
                return Err(format!("{n}: gauge {:.2} mm is not sheet (0.3 to 12 mm)", p.gauge * 1e3));
            }
        }
        let find = |n: &str| self.pieces.iter().position(|p| p.name == n).ok_or_else(|| format!("fastening: no piece `{n}`"));
        let mut joins = Vec::new();
        let mut link: Vec<usize> = (0..self.pieces.len()).collect();
        fn root(l: &mut [usize], mut i: usize) -> usize {
            while l[i] != i {
                l[i] = l[l[i]];
                i = l[i];
            }
            i
        }
        let mut held = vec![false; self.pieces.len()];
        for f in &self.fastens {
            let (ia, ib) = (find(&f.a)?, find(&f.b)?);
            if ia == ib {
                return Err(format!("fastening: `{}` to itself", f.a));
            }
            let points = match &f.place {
                Place::Points(p) if p.is_empty() => return Err(format!("{} to {}: a fastening with no place", f.a, f.b)),
                Place::Points(p) => p.clone(),
                Place::Touch { reach, pitch } => Self::touch(&self.pieces[ia], &self.pieces[ib], *reach, *pitch)
                    .map_err(|d| format!("{} to {}: they do not touch (nearest {:.0} mm apart, a fastener reaches {:.0} mm): move one to the other or give the fastening's points", f.a, f.b, d * 1e3, reach * 1e3))?,
            };
            if matches!(f.kind, JoinKind::Weld | JoinKind::Bond) {
                let (ra, rb) = (root(&mut link, ia), root(&mut link, ib));
                link[ra] = rb;
            }
            (held[ia], held[ib]) = (true, true);
            joins.push(Join { a: f.a.clone(), b: f.b.clone(), kind: f.kind, points });
        }
        let body: Vec<usize> = (0..self.pieces.len()).filter(|i| self.pieces[*i].role == Role::Body).collect();
        if let Some(first) = body.first() {
            let whole = root(&mut link, *first);
            let apart: Vec<&str> = body.iter().filter(|i| root(&mut link, **i) != whole).map(|i| self.pieces[*i].name.as_str()).collect();
            if !apart.is_empty() {
                return Err(format!("the body is not one welded whole: {} not welded (by any chain of welds) to {}", apart.join(", "), self.pieces[*first].name));
            }
        }
        let loose: Vec<&str> = (0..self.pieces.len()).filter(|i| !held[*i] && self.pieces.len() > 1).map(|i| self.pieces[i].name.as_str()).collect();
        if !loose.is_empty() {
            return Err(format!("{}: fastened to nothing", loose.join(", ")));
        }
        for h in &self.points {
            find(&h.sheet).map_err(|_| format!("point {}: no piece `{}`", h.name, h.sheet))?;
        }
        let mass = [Role::Body, Role::Closure, Role::Bolted, Role::Block]
            .into_iter()
            .map(|r| {
                let of: Vec<&Piece> = self.pieces.iter().filter(|p| p.role == r).collect();
                (r, of.len(), of.iter().map(|p| p.own_mass() + if r == Role::Block { 0.0 } else { p.mass }).sum())
            })
            .collect();
        Ok(Resolved { joins, mass })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structure::Grade;

    fn rail(name: &str, x: f64) -> Piece {
        let path: Vec<DVec3> = (0..=10).map(|i| DVec3::new(x, 0.4, -1.0 + 0.2 * f64::from(i))).collect();
        let st = prim::stations(&path, DVec3::X, |_, _| prim::rect(0.08, 0.12));
        Piece::sheet(name, Role::Body, Material::Steel(Grade::Hsla), 1.8e-3, prim::sweep(&st, true).unwrap())
    }

    fn cross(name: &str, z: f64, x0: f64) -> Piece {
        let path: Vec<DVec3> = (0..=6).map(|i| DVec3::new(x0 + (0.4 - x0) * f64::from(i) / 6.0, 0.4, z)).collect();
        let st = prim::stations(&path, DVec3::Z, |_, _| prim::rect(0.06, 0.10));
        Piece::sheet(name, Role::Body, Material::Steel(Grade::Hsla), 1.5e-3, prim::sweep(&st, true).unwrap())
    }

    #[test]
    fn a_weld_is_where_the_pieces_touch_and_a_gap_is_an_error() {
        let mut a = Assembly::new("frame");
        a.add(rail("rail_l", 0.44)).add(cross("cross_1", 0.5, -0.4)).weld("rail_l", "cross_1");
        a.mirror_left();
        let r = a.resolve().expect("touching pieces weld");
        assert_eq!(r.joins.len(), 2);
        assert!(r.joins.iter().all(|j| !j.points.is_empty() && j.points.iter().all(|p| (p.z - 0.5).abs() < 0.06)));
        // the cross member cut short: no weld is written across the gap
        let mut b = Assembly::new("frame");
        b.add(rail("rail_l", 0.44)).add(cross("cross_1", 0.5, 0.2));
        b.pieces[1].mesh.0.iter_mut().for_each(|p| p.x = p.x.min(0.3));
        b.weld("rail_l", "cross_1");
        let e = b.resolve().unwrap_err();
        assert!(e.contains("do not touch") && e.contains("rail_l"), "{e}");
    }

    #[test]
    fn the_body_must_be_one_whole_and_nothing_rides_on_nothing() {
        let mut a = Assembly::new("frame");
        a.add(rail("rail_l", 0.44)).add(cross("cross_1", 0.5, -0.4)).add(cross("cross_2", -0.5, -0.4)).weld("rail_l", "cross_1");
        a.mirror_left();
        assert!(a.resolve().unwrap_err().contains("cross_2"));
        a.weld("rail_l", "cross_2").weld("rail_r", "cross_2");
        a.add(Piece::block("engine", 150.0, prim::cuboid(DVec3::new(-0.3, 0.3, 0.2), DVec3::new(0.3, 0.8, 0.8))));
        assert!(a.resolve().unwrap_err().contains("engine: fastened to nothing"));
        a.fasten("engine", "rail_l", JoinKind::Bolt, Place::Points(vec![DVec3::new(0.4, 0.4, 0.5)]));
        let r = a.resolve().unwrap();
        assert!(r.mass.iter().any(|(role, n, kg)| *role == Role::Block && *n == 1 && (*kg - 150.0).abs() < 1e-9));
    }

    #[test]
    fn a_section_may_change_along_its_path() {
        let path: Vec<DVec3> = (0..=8).map(|i| DVec3::new(0.0, 0.3 + 0.02 * f64::from(i * i), 0.25 * f64::from(i))).collect();
        let st = prim::stations(&path, DVec3::X, |_, s| prim::rect(0.06 + 0.06 * s, 0.10 + 0.08 * s));
        let (v, t) = prim::sweep(&st, true).unwrap();
        assert_eq!((v.len(), t.len()), (9 * 4, 8 * 4 * 2));
        let wide = |i: usize| (v[i * 4 + 1] - v[i * 4]).length();
        assert!((wide(0) - 0.06).abs() < 1e-9 && (wide(8) - 0.12).abs() < 1e-9);
        assert!(prim::sweep(&[st[0].clone(), Station { ring: prim::hat(0.1, 0.05, 0.02), ..st[1].clone() }], true).is_err());
    }

    use prim::Station;
}
