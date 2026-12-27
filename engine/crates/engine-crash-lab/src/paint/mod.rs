//! Dresses the metal in the Kit's own drawing, for the replay page: paint, glass, chrome, lamps
//! and seats, each corner of them carried by the metal under it. The solver never sees any of it.

pub mod bind;
pub mod glb;
pub mod hang;
pub mod slim;

use bind::{Metal, Tied, LOOSE};
use engine_crash::Model;
use glam::DVec3;
use glb::{Drawn, Look};
use hang::{Hanger, Net};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    /// See `Metal::net`.
    pub net: Net,
    /// The metal as it was built.
    points: Vec<[f64; 3]>,
    tris: Vec<[u32; 3]>,
}

/// The bits of a corner's look that tell which it is; those above tell its layer.
const LOOKS: u32 = 5;
/// Which of two drawings that touch is on the other, whatever a dent does to them: the metal never
/// crosses, but the drawings of two sheets stand off it, each its own way. 1 is inside the skin, 2 on
/// it, 3 a door's lining, 4 the skin itself.
fn layer(name: &str) -> u8 {
    let has = |all: &[&str]| all.iter().any(|k| name.contains(k));
    if has(&[
        "_grille",
        "_garnish",
        "_bezel",
        "_seal",
        "_projector",
        "handle",
        "mirror",
        "fuel_flap",
        "lamp",
    ]) {
        2
    } else if name.starts_with("door_trim") {
        3
    } else if has(&["_inner", "_beam"]) {
        1
    } else if has(&["_outer", "roof_panel", "fender", "bumper_cover"]) {
        4
    } else {
        0
    }
}

/// Every drawing slimmed, some at a time.
fn all_slim(drawn: &[Drawn]) -> Vec<Drawn> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = AtomicUsize::new(0);
    let work = || {
        let mut own = Vec::new();
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            match drawn.get(k) {
                Some(d) => own.push((k, slim::slim(d))),
                None => return own,
            }
        }
    };
    let mut all: Vec<(usize, Drawn)> = std::thread::scope(|s| {
        let on: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        on.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    all.sort_by_key(|a| a.0);
    all.into_iter().map(|a| a.1).collect()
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
        net: Net::default(),
        points: m.points.clone(),
        tris: m.tris.iter().map(|t| t.v).collect(),
    };
    let drawn: Vec<_> = drawn.into_iter().filter(|d| !d.tris.is_empty()).collect();
    let slimmed = if thin {
        all_slim(&drawn)
    } else {
        drawn.clone()
    };
    for (d, whole) in slimmed.iter().zip(&drawn) {
        let was = whole.tris.len();
        let (corners, tris) = metal.carry(d);
        let first = p.corners.len() as u32;
        let mut look = vec![0; corners.len()];
        for (t, &l) in tris.iter().zip(&d.look) {
            t.iter()
                .for_each(|&c| look[c as usize] = l | layer(&d.name) << LOOKS);
            let clear = p.looks[l as usize].clear;
            let to = if clear { &mut p.clear } else { &mut p.solid };
            to.push(t.map(|c| c + first));
        }
        p.count
            .push((d.name.clone(), p.solid.len(), d.tris.len(), was));
        p.corners.extend(corners.into_iter().zip(look));
    }
    let first = (p.tris.len() + metal.whole.len()) as u32;
    for (c, _) in &mut p.corners {
        if c.tri >= LOOSE {
            c.tri = c.tri - LOOSE + first;
        }
    }
    p.whole = metal.whole;
    p.net = metal.net;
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
        assert!(self.looks.len() <= 1 << LOOKS, "too many looks");
        let look = |l: &Look| json!({"name": l.name, "color": l.color, "metallic": l.metallic, "rough": l.rough, "coat": l.coat, "clear": l.clear});
        // To a hundredth of a millimetre and a thousandth of a share: where it is, and then of each
        // triangle it follows which that is, where on it, and how much.
        let hanger = |h: &Hanger| {
            let short = |v: f64, by: f64| (v * by).round() / by;
            let mut all: Vec<f64> = h.at.to_array().map(|v| short(v, 1e5)).to_vec();
            for (t, on, share) in &h.on {
                all.extend([
                    *t as f64,
                    short(on[0], 1e4),
                    short(on[1], 1e4),
                    short(*share, 1e4),
                ]);
            }
            all
        };
        let mut head = json!({
            "hangers": self.net.hangers.iter().map(hanger).collect::<Vec<_>>(), "nets": self.net.tris, "metal": self.net.metal.iter().map(|m| u8::from(*m)).collect::<Vec<_>>(),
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
            self.tris.len() + self.whole.len() + self.net.tris.len() <= u16::MAX as usize,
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
