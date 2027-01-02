//! A drawing being made: meshes by name, each corner with its direction and colour.

use crate::export::RenderPart;
use crate::kit::asm::Piece;
use crate::kit::prim;
use crate::kit::shape::Tri;
use crate::mesh::Mat;
use glam::DVec3;
use std::collections::{BTreeMap, HashMap};

pub type Rgb = [f32; 3];

#[derive(Clone, Copy)]
pub struct Corner {
    pub at: DVec3,
    pub out: DVec3,
}

/// A triangle with its colour and what it is made of.
#[derive(Clone, Copy)]
pub struct Face {
    pub c: [Corner; 3],
    pub rgb: Rgb,
    pub mat: Mat,
}

/// The triangles of a mesh, each corner facing as those round it do that do not turn off by more
/// than an edge (degrees).
pub fn faces(m: &Tri, mat: Mat, rgb: Rgb) -> Vec<Face> {
    const EDGE: f64 = 38.0;
    let m = &super::patch::weld(m);
    let up: Vec<DVec3> = m.1.iter().map(|t| {
        let [a, b, c] = t.map(|i| m.0[i as usize]);
        (b - a).cross(c - a)
    }).collect();
    let mut on: Vec<Vec<u32>> = vec![Vec::new(); m.0.len()];
    for (k, t) in m.1.iter().enumerate() {
        t.iter().for_each(|&i| on[i as usize].push(k as u32));
    }
    let least = EDGE.to_radians().cos();
    m.1.iter().zip(&up).map(|(t, own)| {
        let own = own.normalize_or(DVec3::Y);
        let c = t.map(|i| {
            let same = |k: &&u32| up[**k as usize].normalize_or_zero().dot(own) >= least;
            let sum: DVec3 = on[i as usize].iter().filter(same).map(|&k| up[k as usize]).sum();
            Corner { at: m.0[i as usize], out: sum.normalize_or(own) }
        });
        Face { c, rgb, mat }
    }).collect()
}

/// A car as it is drawn: its meshes, and how each of them is to be looked at.
pub struct Drawing {
    pub parts: Vec<RenderPart>,
    pub looks: Vec<(String, &'static str)>,
    /// What a glb has as its materials: under the colours, paint and cloth are white.
    pub materials: Vec<serde_json::Value>,
}

#[derive(Default)]
pub struct Art {
    /// How each mesh is to be looked at (`paint`, `glass` or `trim`), and what is in it.
    pub parts: BTreeMap<String, (&'static str, Vec<Face>)>,
}

impl Art {
    pub fn faces(&mut self, name: &str, look: &'static str, f: Vec<Face>) {
        self.parts.entry(name.into()).or_insert((look, Vec::new())).1.extend(f);
    }
    pub fn add(&mut self, name: &str, mat: Mat, rgb: Rgb, m: &Tri) {
        self.faces(name, "trim", faces(m, mat, rgb));
    }
    /// The same on both sides: `name` ends as a left thing's does.
    pub fn pair(&mut self, name: &str, mat: Mat, rgb: Rgb, m: &Tri) {
        self.add(name, mat, rgb, m);
        self.add(&right(name), mat, rgb, &super::patch::flip(m));
    }

    pub fn render(&self) -> Vec<RenderPart> {
        self.parts.iter().map(|(name, (_, f))| part(name, f)).collect()
    }
}

/// A left thing's name on the right.
pub fn right(name: &str) -> String {
    for (l, r) in [("_FL", "_FR"), ("_RL", "_RR"), ("mirror_L", "mirror_R"), ("_l_", "_r_")] {
        if name.contains(l) {
            return name.replacen(l, r, 1);
        }
    }
    name.strip_suffix("_l").map_or_else(|| panic!("{name} is not on the left"), |n| format!("{n}_r"))
}

fn part(name: &str, faces: &[Face]) -> RenderPart {
    let mut p = RenderPart { name: name.into(), ..RenderPart::default() };
    let mut of: HashMap<(Mat, [i64; 9]), u32> = HashMap::new();
    let mut by: BTreeMap<Mat, Vec<&Face>> = BTreeMap::new();
    faces.iter().for_each(|f| by.entry(f.mat).or_default().push(f));
    let mut tint = Vec::new();
    for (mat, faces) in by {
        let first = p.indices.len() as u32;
        for f in faces {
            for c in &f.c {
                let key = |v: DVec3, by: f64| (v * by).round().as_i64vec3().to_array();
                let ([x, y, z], [i, j, k]) = (key(c.at, 1e5), key(c.out, 1e3));
                let [r, g, b] = f.rgb.map(|c| (c * 255.0) as i64);
                let id = *of.entry((mat, [x, y, z, i, j, k, r, g, b])).or_insert_with(|| {
                    p.positions.extend(c.at.as_vec3().to_array());
                    p.normals.extend(c.out.as_vec3().to_array());
                    p.uvs.extend([0.0, 0.0]);
                    p.surf.push(crate::mesh::Surf::Outer);
                    tint.extend([f.rgb[0], f.rgb[1], f.rgb[2], 1.0]);
                    p.positions.len() as u32 / 3 - 1
                });
                p.indices.push(id);
            }
        }
        p.groups.push((mat, first, p.indices.len() as u32 - first));
    }
    p.colors = Some(tint);
    p
}

/// A tube's piece with its section as round as `n` sides make it.
pub fn tube(p: &Piece, n: usize) -> Tri {
    let Some(s) = &p.swept else { return p.mesh.clone() };
    let r = s.stations[0].ring.iter().map(|q| q[0].hypot(q[1])).fold(0.0, f64::max);
    let ring: Vec<[f64; 2]> = (0..n).map(|k| std::f64::consts::TAU * k as f64 / n as f64).map(|a| [r * a.cos(), r * a.sin()]).collect();
    let st: Vec<prim::Station> = s.stations.iter().map(|s| prim::Station { ring: ring.clone(), ..s.clone() }).collect();
    prim::sweep(&st, true).unwrap_or_else(|_| p.mesh.clone())
}
