//! How a written car is put together: its blocks, and the tools that fasten and load its pieces.

use crate::kit::asm::{Assembly, Piece, Place};
use crate::kit::shape::Tri;
use crate::kit::JoinKind::{self, Weld};
use crate::kit::prim;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

pub fn block(a: &mut Assembly, name: &str, lo: [f64; 3], hi: [f64; 3], kg: f64) {
    a.add(Piece::block(name, kg, prim::cuboid(lo.into(), hi.into())));
}

/// What is moulded round foam keeps its shape, and goes as a whole when its bolts do.
/// The piece is the skin `of` its middle made `deep`, half of that to each side of it.
pub fn solid(name: &str, of: Tri, deep: DVec3, kg: f64) -> Piece {
    let mut at: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut x = Vec::new();
    let one: Vec<u32> = (of.0.iter())
        .map(|q| {
            let key = (*q * 1e6).round().as_i64vec3().to_array();
            *at.entry(key).or_insert_with(|| {
                x.push(*q);
                x.len() as u32 - 1
            })
        })
        .collect();
    let n = x.len() as u32;
    let top: Vec<[u32; 3]> = (of.1.iter()).map(|t| t.map(|i| one[i as usize])).filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).collect();
    let sides: BTreeSet<[u32; 2]> = top.iter().flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]]).collect();
    let mut all = top.clone();
    all.extend(top.iter().map(|&[a, b, c]| [a + n, c + n, b + n]));
    for &[a, b] in sides.iter().filter(|s| !sides.contains(&[s[1], s[0]])) {
        all.extend([[b, a, a + n], [b, a + n, b + n]]);
    }
    let points: Vec<DVec3> = (x.iter().map(|q| *q + 0.5 * deep)).chain(x.iter().map(|q| *q - 0.5 * deep)).collect();
    let volume: f64 = all.iter().map(|t| t.map(|i| points[i as usize])).map(|[a, b, c]| a.cross(b).dot(c)).sum();
    if volume < 0.0 {
        all.iter_mut().for_each(|t| t.swap(1, 2));
    }
    Piece::block(name, kg, (points, all))
}

/// The left side's fastenings, and the middle's on both sides.
pub struct Tools<'a>(pub &'a mut Assembly);

impl Tools<'_> {
    /// Welded wherever the two are within `reach` (mm) of each other.
    pub fn weld(&mut self, x: &str, y: &str, reach: f64) {
        self.0.fasten(x, y, Weld, Place::Touch { reach: reach * 1e-3, pitch: 0.055 });
    }
    pub fn touch(&mut self, x: &str, y: &str, kind: JoinKind, reach: f64, pitch: f64) {
        self.0.fasten(x, y, kind, Place::Touch { reach: reach * 1e-3, pitch });
    }
    pub fn at(&mut self, x: &str, y: &str, kind: JoinKind, at: &[DVec3]) {
        self.0.fasten(x, y, kind, Place::Points(at.into()));
    }
    /// Between two that are in the middle: here and across.
    pub fn mid(&mut self, x: &str, y: &str, kind: JoinKind, at: &[DVec3]) {
        self.at(x, y, kind, at);
        let other: Vec<DVec3> = at.iter().map(|q| DVec3::new(-q.x, q.y, q.z)).collect();
        self.at(x, y, kind, &other);
    }
    /// Things that are not drawn as metal of their own weigh on what they are bolted to, evenly.
    pub fn carry(&mut self, kg: f64, on: &[&str]) {
        for name in on {
            let p = self.0.pieces.iter_mut().find(|p| p.name == *name).unwrap_or_else(|| panic!("no {name} to carry"));
            p.mass += kg / on.len() as f64;
        }
    }
}
