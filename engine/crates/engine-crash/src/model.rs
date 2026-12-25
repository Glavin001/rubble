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
    /// What it is made of, besides the members that end at it: a blow harder than that can spring
    /// back from dents it. A thing with none springs, however hard it is struck.
    #[serde(default)]
    pub metal: Option<u16>,
}

impl Body {
    /// Adds a mass at a place, for good.
    pub fn bear(&mut self, at: [f64; 3], kg: f64) {
        let all = self.mass + kg;
        if all <= 0.0 {
            return;
        }
        let d: [f64; 3] = std::array::from_fn(|k| at[k] - self.at[k]);
        let [x, y, z] = d;
        // Two masses about their common middle.
        let m = self.mass * kg / all;
        let more = [
            y * y + z * z,
            z * z + x * x,
            x * x + y * y,
            -x * y,
            -y * z,
            -z * x,
        ];
        (0..6).for_each(|k| self.inertia[k] += m * more[k]);
        (0..3).for_each(|k| self.at[k] += d[k] * kg / all);
        self.mass = all;
    }
}

/// One thin wall of a section, across the member (m).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Wall {
    pub from: [f64; 2],
    pub to: [f64; 2],
    pub thick: f64,
    /// How many equal sheets, one in another, make up that thickness: each buckles and folds by
    /// itself, at its own gauge.
    #[serde(default = "one")]
    pub sheets: f64,
}
fn one() -> f64 {
    1.0
}

/// A member's cross-section. Walls that share an end are joined there.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Section {
    pub walls: Vec<Wall>,
}

impl Section {
    /// A rectangular box `b` wide (y) and `h` deep (z), measured between its walls' middles.
    pub fn boxed(b: f64, h: f64, thick: f64) -> Self {
        let p = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]].map(|[y, z]| [y * b, z * h]);
        let wall = |i: usize| Wall {
            from: p[i],
            to: p[(i + 1) % 4],
            thick,
            sheets: 1.0,
        };
        Section {
            walls: (0..4).map(wall).collect(),
        }
    }
}

/// A straight length of member between two bodies, moving with them.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Member {
    pub ends: [u32; 2],
    /// Where its ends are: the line its section is measured from.
    pub at: [[f64; 3]; 2],
    /// Which way its section's y points.
    pub side: [f64; 3],
    pub section: u16,
    pub material: u16,
    pub part: u16,
}

/// One weld spot, bolt or stretch of glue: what holds two things together at a place.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Spot {
    pub at: [f64; 3],
    /// From the first thing to the second, across the joint.
    pub normal: [f64; 3],
    /// What it holds when pulled apart along that, and when sheared (N).
    pub pull: f64,
    pub shear: f64,
    /// How far it gives at that load before it lets go (m): for a weld, about the sheet's gauge,
    /// as the nugget is drawn out of it.
    pub open: f64,
}

/// A point held to a body, for good unless `hold` says what it takes to part them.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Tie {
    pub point: u32,
    pub body: u32,
    #[serde(default)]
    pub hold: Option<Spot>,
}

impl Tie {
    pub fn new(point: u32, body: u32) -> Self {
        Tie {
            point,
            body,
            hold: None,
        }
    }
}

/// Two bodies held together at some spots: they move as one until those let go.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Weld {
    pub bodies: [u32; 2],
    pub spots: Vec<Spot>,
}

/// What a mount holds: a body, or a point.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Anchor {
    Body(u32),
    Point(u32),
}

/// Something that holds two things together but gives: a rubber mount, a bushing, a hinge, a
/// latch, a spring. A number for each way it can shift, then each way it can turn, along and
/// about its x, y and z.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Mount {
    /// One of them at least a body.
    pub ends: [Anchor; 2],
    pub at: [f64; 3],
    /// Its x, and roughly its y.
    pub axes: [[f64; 3]; 2],
    /// Stiffness (N/m, N m/rad): 0 lets it move that way, [`Mount::FIRM`] holds it as firmly as
    /// the step can.
    pub stiff: [f64; 6],
    /// Resistance to moving at all: a damper (N s/m, N m s/rad).
    pub drag: [f64; 6],
    /// The load at which it yields (N, N m).
    pub most: [f64; 6],
    /// The work of yielding before it breaks (J).
    pub tough: f64,
    /// Where it is slack, from where it stands in the model (m, rad): a spring that carries a
    /// load there is slack longer.
    #[serde(default)]
    pub slack: [f64; 6],
    /// How far it goes either way from where it stands in the model before it meets a stop (m,
    /// rad), as firm as the step can hold: a strut's travel. [`Mount::FIRM`] for one without.
    #[serde(default = "endless")]
    pub travel: [f64; 6],
}
fn endless() -> [f64; 6] {
    [Mount::FIRM; 6]
}

impl Mount {
    /// For a stiffness: no give worth speaking of. For a load or work: never reached.
    pub const FIRM: f64 = f64::MAX;

    /// Rubber, as stiff each way: an engine or cab mount.
    pub fn rubber(ends: [Anchor; 2], at: [f64; 3], stiff: f64, most: f64, tough: f64) -> Self {
        Mount {
            ends,
            at,
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            stiff: [stiff, stiff, stiff, 0.0, 0.0, 0.0],
            drag: [0.0; 6],
            most: [most, most, most, Self::FIRM, Self::FIRM, Self::FIRM],
            tough,
            slack: [0.0; 6],
            travel: endless(),
        }
    }
    /// A pin along `axis`: free to turn about it and nothing else, until it is torn with `most`.
    pub fn hinge(ends: [Anchor; 2], at: [f64; 3], axis: [f64; 3], most: f64, tough: f64) -> Self {
        let y = if axis[1].abs() < 0.9 * axis.iter().map(|a| a * a).sum::<f64>().sqrt() {
            [0.0, 1.0, 0.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let f = Self::FIRM;
        Mount {
            axes: [axis, y],
            stiff: [f, f, f, 0.0, f, f],
            ..Self::rubber(ends, at, f, most, tough)
        }
    }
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
    #[serde(default)]
    pub welds: Vec<Weld>,
    #[serde(default)]
    pub mounts: Vec<Mount>,
    #[serde(default)]
    pub sections: Vec<Section>,
    #[serde(default)]
    pub members: Vec<Member>,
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
    pub fn section(&mut self, s: Section) -> u16 {
        self.sections.push(s);
        self.sections.len() as u16 - 1
    }
    /// A member through the points of `path`, a station at each, with its section's walls as the
    /// skin that things touch. Returns the stations' bodies and the skin's points, station by
    /// station.
    pub fn member(
        &mut self,
        path: &[[f64; 3]],
        side: [f64; 3],
        section: u16,
        material: u16,
        part: u16,
    ) -> (Vec<u32>, Vec<Vec<u32>>) {
        use glam::DVec3;
        let p: Vec<DVec3> = path.iter().map(|&p| p.into()).collect();
        let walls = self.sections[section as usize].walls.clone();
        let mut nodes: Vec<[f64; 2]> = Vec::new();
        let mut node = |p: [f64; 2]| {
            let same = |q: &[f64; 2]| (q[0] - p[0]).hypot(q[1] - p[1]) < 1e-6;
            nodes.iter().position(same).unwrap_or_else(|| {
                nodes.push(p);
                nodes.len() - 1
            })
        };
        let edges: Vec<[usize; 2]> = walls.iter().map(|w| [node(w.from), node(w.to)]).collect();
        let first = self.bodies.len() as u32;
        let mut rings: Vec<Vec<u32>> = Vec::new();
        for (k, &at) in p.iter().enumerate() {
            self.bodies.push(Body {
                at: at.to_array(),
                ..Default::default()
            });
            // The skin's rings stand half way round each bend.
            let ahead = (p[(k + 1).min(p.len() - 1)] - at).normalize_or_zero();
            let along = (ahead + (at - p[k.saturating_sub(1)]).normalize_or_zero()).normalize();
            let y = DVec3::from(side);
            let y = (y - along * y.dot(along)).normalize();
            let z = along.cross(y);
            let ring: Vec<u32> = nodes
                .iter()
                .map(|n| self.point((at + y * n[0] + z * n[1]).to_array()))
                .collect();
            let body = first + k as u32;
            self.ties
                .extend(ring.iter().map(|&point| Tie::new(point, body)));
            rings.push(ring);
        }
        for k in 1..p.len() {
            let ends = [first + k as u32 - 1, first + k as u32];
            self.members.push(Member {
                ends,
                at: [path[k - 1], path[k]],
                side,
                section,
                material,
                part,
            });
            for (w, e) in walls.iter().zip(&edges) {
                let (a, b) = (&rings[k - 1], &rings[k]);
                let [p, q, r, s] = [a[e[0]], a[e[1]], b[e[1]], b[e[0]]];
                let two = if k % 2 == 0 {
                    [[p, q, r], [p, r, s]]
                } else {
                    [[p, q, s], [q, r, s]]
                };
                self.tris.extend(two.map(|v| Tri {
                    v,
                    thick: w.thick,
                    material: SKIN,
                    part,
                }));
            }
        }
        ((first..first + p.len() as u32).collect(), rings)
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
        (body, self.boxed(body, o, size, thick, part))
    }
    /// Gives a body the skin of a box about `o`, its sides along the axes. Returns its corners.
    pub fn boxed(
        &mut self,
        body: u32,
        o: [f64; 3],
        size: [f64; 3],
        thick: f64,
        part: u16,
    ) -> Vec<u32> {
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
            .extend(ids.iter().map(|&point| Tie::new(point, body)));
        ids
    }
    pub fn set_velocity(&mut self, ids: impl IntoIterator<Item = u32>, v: [f64; 3]) {
        for i in ids {
            self.velocity[i as usize] = v;
        }
    }
}
