//! What to simulate, as plain data. The solver knows sheets, members, joints and bodies; it
//! knows nothing about cars.

use crate::material::Material;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Tri {
    pub v: [u32; 3],
    /// Gauge (m).
    pub thick: f64,
    pub material: u16,
    /// Which piece it belongs to (drawing and reports only).
    pub part: u16,
}

/// The material of a surface that things touch but that is not itself a sheet: the outside of an
/// engine or a member. Its points are tied to bodies.
pub const SKIN: u16 = u16::MAX;

/// Something rigid: an engine, a wheel, or a member's cross-section at one of its stations.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Body {
    /// Its own centre of mass; what is joined to it adds to its mass by itself.
    pub at: [f64; 3],
    pub velocity: [f64; 3],
    /// rad/s
    pub spin: [f64; 3],
    pub mass: f64,
    /// About `at`: xx, yy, zz, xy, yz, zx (kg m²).
    pub inertia: [f64; 6],
    /// Keeps its motion whatever pushes it.
    pub fixed: bool,
}

/// A point held to a body.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Tie {
    pub point: u32,
    pub body: u32,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Model {
    pub materials: Vec<Material>,
    pub points: Vec<[f64; 3]>,
    pub velocity: Vec<[f64; 3]>,
    pub tris: Vec<Tri>,
    /// Mass carried at a point besides its sheets' own (kg).
    pub lumps: Vec<(u32, f64)>,
    /// Points that never move: the ground, a wall.
    pub fixed: Vec<u32>,
    #[serde(default)]
    pub bodies: Vec<Body>,
    #[serde(default)]
    pub ties: Vec<Tie>,
    /// Part names, by `Tri::part`.
    pub parts: Vec<String>,
    /// The mesh is fine enough to show every fold: none are hidden in its cells.
    #[serde(default)]
    pub resolved: bool,
}

impl Model {
    pub fn material(&mut self, m: Material) -> u16 {
        self.materials.push(m);
        self.materials.len() as u16 - 1
    }
    pub fn part(&mut self, name: &str) -> u16 {
        self.parts.push(name.into());
        self.parts.len() as u16 - 1
    }
    pub fn point(&mut self, p: [f64; 3]) -> u32 {
        self.points.push(p);
        self.velocity.push([0.0; 3]);
        self.points.len() as u32 - 1
    }
    /// A flat sheet of `nu` × `nv` cells from `o` along `u` and `v`; returns its points, row by
    /// row. Diagonals alternate, so the mesh has no preferred direction.
    pub fn sheet(
        &mut self,
        o: [f64; 3],
        u: [f64; 3],
        v: [f64; 3],
        nu: usize,
        nv: usize,
        thick: f64,
        material: u16,
        part: u16,
    ) -> Vec<u32> {
        let ids: Vec<u32> = (0..=nv)
            .flat_map(|j| (0..=nu).map(move |i| (i as f64 / nu as f64, j as f64 / nv as f64)))
            .map(|(a, b)| self.point(std::array::from_fn(|c| o[c] + a * u[c] + b * v[c])))
            .collect();
        self.grid(&ids, nu, nv, false, thick, material, part);
        ids
    }
    /// Triangles over a grid of points already made; `round` joins the last column to the first.
    pub fn grid(
        &mut self,
        ids: &[u32],
        nu: usize,
        nv: usize,
        round: bool,
        thick: f64,
        material: u16,
        part: u16,
    ) {
        let w = if round { nu } else { nu + 1 };
        let at = |i: usize, j: usize| ids[j * w + i % w];
        for j in 0..nv {
            for i in 0..nu {
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
                let two = if (i + j) % 2 == 0 {
                    [[a, b, c], [a, c, d]]
                } else {
                    [[a, b, d], [b, c, d]]
                };
                self.tris.extend(two.map(|v| Tri {
                    v,
                    thick,
                    material,
                    part,
                }));
            }
        }
    }
    /// A square tube along z: `n` cells a side, `nz` along; its open ends are free.
    pub fn square_tube(
        &mut self,
        o: [f64; 3],
        side: f64,
        length: f64,
        n: usize,
        nz: usize,
        thick: f64,
        material: u16,
        part: u16,
    ) -> Vec<u32> {
        let ring: Vec<[f64; 2]> = (0..4 * n)
            .map(|k| {
                let (s, t) = (k / n, (k % n) as f64 / n as f64);
                let (a, b) = [(t, 0.0), (1.0, t), (1.0 - t, 1.0), (0.0, 1.0 - t)][s];
                [(a - 0.5) * side, (b - 0.5) * side]
            })
            .collect();
        let ids: Vec<u32> = (0..=nz)
            .flat_map(|j| ring.iter().map(move |p| (p, length * j as f64 / nz as f64)))
            .map(|(p, z)| self.point([o[0] + p[0], o[1] + p[1], o[2] + z]))
            .collect();
        self.grid(&ids, 4 * n, nz, true, thick, material, part);
        ids
    }
    /// Puts the walls of a square tube along z out of flat by `by` (m), as real ones are: waves
    /// as long as a wall is wide, two walls in where the other two are out. A perfect tube
    /// folds at a higher load than any real one. (EN 10219 allows 0.8 % of the side, or 0.5 mm.)
    pub fn wave(&mut self, tube: &[u32], o: [f64; 3], side: f64, by: f64) {
        let pi = std::f64::consts::PI;
        for &i in tube {
            let p = &mut self.points[i as usize];
            let (a, b) = ((p[0] - o[0]) / side, (p[1] - o[1]) / side);
            let wave = by * (pi * (p[2] - o[2]) / side).sin();
            p[1] += 2.0 * b * wave * (pi * a).cos();
            p[0] -= 2.0 * a * wave * (pi * b).cos();
        }
    }
    /// A solid box of `kg` about `o`, its sides along the axes, with a skin `thick` for contact.
    /// Returns the body and its corners.
    pub fn block(
        &mut self,
        o: [f64; 3],
        size: [f64; 3],
        kg: f64,
        thick: f64,
        part: u16,
    ) -> (u32, Vec<u32>) {
        let [a, b, c] = size.map(|s| s * s * kg / 12.0);
        self.bodies.push(Body {
            at: o,
            mass: kg,
            inertia: [b + c, c + a, a + b, 0.0, 0.0, 0.0],
            ..Default::default()
        });
        let body = self.bodies.len() as u32 - 1;
        let ids: Vec<u32> = (0..8)
            .map(|k| {
                let side = [k & 1, k >> 1 & 1, k >> 2].map(|s| s as f64 - 0.5);
                self.point(std::array::from_fn(|c| o[c] + side[c] * size[c]))
            })
            .collect();
        const FACES: [[usize; 4]; 6] = [
            [0, 2, 3, 1],
            [4, 5, 7, 6],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 4, 6, 2],
            [1, 3, 7, 5],
        ];
        for [a, b, c, d] in FACES.map(|f| f.map(|i| ids[i])) {
            self.tris.extend([[a, b, c], [a, c, d]].map(|v| Tri {
                v,
                thick,
                material: SKIN,
                part,
            }));
        }
        self.ties
            .extend(ids.iter().map(|&point| Tie { point, body }));
        (body, ids)
    }
    pub fn set_velocity(&mut self, ids: impl IntoIterator<Item = u32>, v: [f64; 3]) {
        for i in ids {
            self.velocity[i as usize] = v;
        }
    }
}
