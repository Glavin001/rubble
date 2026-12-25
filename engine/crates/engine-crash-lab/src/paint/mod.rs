//! Dresses the metal in the Kit's own drawing, for the replay page: paint, glass, chrome, lamps
//! and seats, each corner of them carried by the metal under it. The solver never sees any of it.

pub mod bind;
pub mod glb;
pub mod slim;

use bind::{Metal, Tied};
use engine_crash::Model;
use glam::DVec3;
use glb::Look;
use serde_json::json;

pub struct Paint {
    pub looks: Vec<Look>,
    pub corners: Vec<(Tied, u8)>,
    /// Triangles, those seen through apart.
    pub solid: Vec<[u32; 3]>,
    pub clear: Vec<[u32; 3]>,
    /// Each mesh: where its solid triangles end, how many it has, and how many it had in the drawing.
    pub count: Vec<(String, usize, usize, usize)>,
    /// See `Metal::whole`.
    pub whole: Vec<Vec<u32>>,
    /// The metal as it was built.
    points: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
}

/// The underside of a bumper cover, which the metal does not have: further than this from it (m).
/// Tied to the cover's lower edge it would swing about it like a flag.
const FAR: f64 = 0.12;
fn beneath(name: &str) -> bool {
    name == "bumper_cover_front_c" || name == "bumper_cover_rear_c"
}

/// Dress the car `m` in the drawing `glb`, slimmed or whole.
pub fn dress(m: &Model, glb: &[u8], thin: bool) -> Result<Paint, String> {
    let (drawn, looks) = glb::read(glb)?;
    let mut metal = Metal::new(m);
    let mut p = Paint {
        looks,
        corners: Vec::new(),
        solid: Vec::new(),
        clear: Vec::new(),
        count: Vec::new(),
        whole: Vec::new(),
        points: m.points.clone(),
        tris: m.tris.iter().map(|t| t.v).collect(),
    };
    for d in drawn.iter().filter(|d| !d.tris.is_empty()) {
        let was = d.tris.len();
        let d = &if thin { slim::slim(d) } else { d.clone() };
        let (corners, tris) = metal.carry(d);
        let first = p.corners.len() as u32;
        let mut look = vec![0; corners.len()];
        for (t, &l) in tris.iter().zip(&d.look) {
            if beneath(&d.name) && t.iter().all(|&c| corners[c as usize].off.length() > FAR) {
                continue;
            }
            t.iter().for_each(|&c| look[c as usize] = l);
            let clear = p.looks[l as usize].clear;
            let to = if clear { &mut p.clear } else { &mut p.solid };
            to.push(t.map(|c| c + first));
        }
        p.count
            .push((d.name.clone(), p.solid.len(), d.tris.len(), was));
        p.corners.extend(corners.into_iter().zip(look));
    }
    p.whole = metal.whole;
    Ok(p)
}

/// A direction as a point of a square: an octahedron unfolded.
fn fold(n: DVec3) -> [i16; 2] {
    let n = n / (n.x.abs() + n.y.abs() + n.z.abs());
    let sign = |v: f64| if v < 0.0 { -1.0 } else { 1.0 };
    let flat = if n.z >= 0.0 {
        [n.x, n.y]
    } else {
        [(1.0 - n.y.abs()) * sign(n.x), (1.0 - n.x.abs()) * sign(n.y)]
    };
    flat.map(|v| (v * 32767.0).round() as i16)
}

impl Paint {
    /// How far each corner is from the metal that carries it (m), the furthest last.
    pub fn off(&self) -> Vec<f64> {
        let mut all: Vec<f64> = self.corners.iter().map(|c| c.0.off.length()).collect();
        all.sort_by(f64::total_cmp);
        all
    }

    /// As the page reads it, all little-endian: the length of a line of JSON and that line; the
    /// metal's points (3 f32) and triangles (3 u32); the corners, 20 bytes each (triangle u16,
    /// weights 2 u16, offset 3 i16, normal 2 i16, tint 3 u8, look u8); the triangles (3 u32).
    pub fn pack(&self) -> Vec<u8> {
        let most = self.off().last().copied().unwrap_or(0.0).max(1e-3);
        let unit = most / 32767.0;
        let look = |l: &Look| json!({"name": l.name, "color": l.color, "metallic": l.metallic, "rough": l.rough, "coat": l.coat, "clear": l.clear});
        let mut head = json!({
            "looks": self.looks.iter().map(look).collect::<Vec<_>>(),
            "points": self.points.len(), "tris": self.tris.len(), "corners": self.corners.len(),
            "solid": self.solid.len(), "clear": self.clear.len(), "unit": unit, "whole": self.whole,
            "meshes": self.count.iter().map(|c| json!([c.0, c.1])).collect::<Vec<_>>(),
        })
        .to_string();
        while !head.len().is_multiple_of(4) {
            head.push(' ');
        }
        let mut out = (head.len() as u32).to_le_bytes().to_vec();
        out.extend_from_slice(head.as_bytes());
        for v in self.points.iter().flatten() {
            out.extend_from_slice(&(*v as f32).to_le_bytes());
        }
        for i in self.tris.iter().flatten() {
            out.extend_from_slice(&i.to_le_bytes());
        }
        assert!(
            self.tris.len() + self.whole.len() <= u16::MAX as usize,
            "a car of too many triangles"
        );
        for (c, look) in &self.corners {
            let n = fold(c.corner.normal.as_dvec3().normalize_or(DVec3::Y));
            let on = c.on.map(|w| (w * 65535.0).round() as u16);
            let off = c.off.to_array().map(|v| (v / unit).round() as i16);
            let [r, g, b, _] = c.corner.tint;
            out.extend_from_slice(&(c.tri as u16).to_le_bytes());
            on.iter()
                .for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
            let whole = off.iter().chain(&n);
            whole.for_each(|v| out.extend_from_slice(&v.to_le_bytes()));
            out.extend_from_slice(&[r, g, b, *look]);
        }
        for i in self.solid.iter().chain(&self.clear).flatten() {
            out.extend_from_slice(&i.to_le_bytes());
        }
        out
    }
}
