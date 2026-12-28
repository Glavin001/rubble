//! A car's outer panels cut finely, on the cells that the crash solver would have of them, for `engine-drape` to hang on a car that is
//! drawn: a crash of the node-beam solver, whose nodes are too far apart for a crease.

use super::net::Mesh;
use super::parts::{Part, Parts};
use super::remesh::finer;
use super::sheets::orient;
use super::{sorted, SHOWN};
use crate::paint::{layer, SKIN};
use engine_crash::model::{Tri, SKIN as BARE};
use engine_crash::Model;
use engine_drape::{Cage, Metal, Panel};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// The furthest that room is looked for behind or before a panel, and the least it is given (m).
const FAR: f64 = 0.15;
const LEAST: f64 = 2e-3;

/// A panel and the model's points that it has.
#[derive(Serialize, Deserialize)]
pub struct Cut {
    pub part: String,
    /// Those of its cage's corners, and its own.
    pub corners: Vec<u32>,
    pub points: Vec<u32>,
    pub panel: Panel,
}

/// Cuts the outer panels of the Kit's car `name` into triangles about `cell` across (m) and puts them
/// in the place of those of `car`, which is the same car in coarse ones.
pub fn panels(name: &str, car: &Model, cell: f64) -> Result<(Model, Vec<Cut>), String> {
    let of = sorted(name, SHOWN)?;
    let mut car = car.clone();
    let outer = |p: &Part| !p.rigid() && layer(&p.name) == SKIN;
    let near = Near::new(&of.parts);
    let mut done = Vec::new();
    for (i, p) in of.parts.iter().enumerate().filter(|(_, p)| outer(p)) {
        let Some(part) = car.parts.iter().position(|n| *n == p.name) else {
            return Err(format!("the car has no {}", p.name));
        };
        let bare = |t: &&Tri| t.part as usize == part && t.material != BARE;
        let Some(like) = car.tris.iter().find(bare).copied() else {
            continue;
        };
        let mut cells = Mesh {
            x: car.points.iter().map(|&x| x.into()).collect(),
            t: car.tris.iter().filter(bare).map(|t| t.v).collect(),
        };
        let kept = cells.pack();
        orient(&mut cells);
        let mut corners = vec![0; cells.x.len()];
        for (i, to) in kept.iter().enumerate() {
            to.iter().for_each(|&to| corners[to as usize] = i as u32);
        }
        let cage = Cage {
            x: cells.x.iter().map(|x| x.as_vec3()).collect(),
            t: cells.t,
        };
        let panel = panel(&of, i, cell, &near, cage);
        car.tris.retain(|t| t.part as usize != part);
        let first = car.points.len() as u32;
        car.points
            .extend(panel.x.iter().map(|x| x.as_dvec3().to_array()));
        let tris = panel.t.iter().map(|t| Tri {
            v: t.map(|i| i + first),
            ..like
        });
        car.tris.extend(tris);
        done.push(Cut {
            part: p.name.clone(),
            corners,
            points: (first..car.points.len() as u32).collect(),
            panel,
        });
    }
    Ok((car, done))
}

fn panel(of: &Parts, i: usize, cell: f64, near: &Near, cage: Cage) -> Panel {
    let p = &of.parts[i];
    let mut mesh = finer(&p.mesh, 1.4 * cell);
    orient(&mut mesh);
    mesh.pack();
    let made = p.stuff();
    let mut up = vec![DVec3::ZERO; mesh.x.len()];
    for &t in &mesh.t {
        t.iter().for_each(|&c| up[c as usize] += mesh.normal(t));
    }
    let room = mesh.x.iter().zip(&up).map(|(&x, up)| {
        let up = up.normalize_or(DVec3::Y);
        [up, -up].map(|way| near.ahead(i, x, way).max(LEAST) as f32)
    });
    Panel {
        room: room.collect(),
        cage,
        t: mesh.t.clone(),
        metal: Metal {
            e: made.e as f32,
            nu: made.nu as f32,
            yields: made.flow.at(0.0).0,
            thick: p.gauge as f32,
            necks: made.necks.map(|n| n as f32),
        },
        x: mesh.x.iter().map(|x| x.as_vec3()).collect(),
    }
}

/// The triangles of a car's parts by the place that they are at.
struct Near(BTreeMap<[i32; 3], Vec<(usize, [DVec3; 3])>>);

impl Near {
    const CELL: f64 = 0.05;
    fn at(p: DVec3) -> [i32; 3] {
        (p / Self::CELL).floor().as_ivec3().to_array()
    }
    fn new(parts: &[Part]) -> Self {
        let mut all = BTreeMap::<_, Vec<_>>::new();
        for (i, p) in parts.iter().enumerate() {
            for &t in &p.mesh.t {
                let c = p.mesh.corners(t);
                let lo = Self::at(c[0].min(c[1]).min(c[2]));
                let hi = Self::at(c[0].max(c[1]).max(c[2]));
                for x in lo[0]..=hi[0] {
                    for y in lo[1]..=hi[1] {
                        for z in lo[2]..=hi[2] {
                            all.entry([x, y, z]).or_default().push((i, c));
                        }
                    }
                }
            }
        }
        Near(all)
    }
    /// How far it is from `x` along `way` to a part that is not `own`, up to `FAR`.
    fn ahead(&self, own: usize, x: DVec3, way: DVec3) -> f64 {
        let mut least = FAR;
        let mut last = None;
        for k in 0..=(FAR / Self::CELL * 4.0) as usize {
            let at = Self::at(x + way * (k as f64 * Self::CELL / 4.0));
            if last == Some(at) {
                continue;
            }
            last = Some(at);
            for (_, c) in self.0.get(&at).into_iter().flatten().filter(|t| t.0 != own) {
                least = least.min(hit(x, way, c).unwrap_or(FAR));
            }
        }
        least
    }
}

/// How far a line goes from `x` along `way` before it meets a triangle (Möller and Trumbore 1997).
fn hit(x: DVec3, way: DVec3, [a, b, c]: &[DVec3; 3]) -> Option<f64> {
    let (e, f) = (*b - *a, *c - *a);
    let p = way.cross(f);
    let det = e.dot(p);
    if det.abs() < 1e-14 {
        return None;
    }
    let s = x - *a;
    let u = s.dot(p) / det;
    let q = s.cross(e);
    let v = way.dot(q) / det;
    let far = f.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && far > 0.0).then_some(far)
}
