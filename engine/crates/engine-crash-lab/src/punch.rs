//! A cone pressed through a clamped steel plate: Alsos and Amdahl's test of 2009 on a plate
//! without stiffeners ("On the resistance to penetration of stiffened plates, Part I", Int. J.
//! Impact Eng. 36). The plate is 1.2 × 0.72 m of 5 mm; the cone opens at 90° and has a round nose
//! of 0.2 m. The steel is as Storheim gives it for the same test (thesis, NTNU 2016, table 4.3).

use crate::record::Recording;
use engine_crash::model::{Body, Tie, Tri, SKIN};
use engine_crash::{Material, Model, Sim};
use std::f64::consts::{FRAC_PI_4, TAU};

/// What was measured: how far the cone had gone (m) and its force (N), up to where the plate tore
/// and after. Read from Storheim's figure C.19 to about 20 kN.
pub const MEASURED: [(f64, f64); 6] = [
    (0.050, 190e3),
    (0.100, 610e3),
    (0.135, 930e3),
    (0.170, 1230e3),
    (0.203, 1500e3),
    (0.217, 670e3),
];

pub struct Punch {
    /// How large a cell of the plate is (m).
    pub cell: f64,
    /// m/s; the test took minutes.
    pub speed: f64,
    /// How far (m).
    pub far: f64,
}

pub struct Punched {
    /// How far it had gone (m) and its force over the last millisecond (N).
    pub force: Vec<(f64, f64)>,
    /// Where the plate first tore, and the greatest force and where that was.
    pub tore: f64,
    pub peak: (f64, f64),
    /// What the books miss, as a share of the work.
    pub gap: f64,
    pub film: Recording,
    pub tears: usize,
}

impl Punched {
    /// The force when it had gone so far.
    pub fn at(&self, far: f64) -> f64 {
        let k = self.force.partition_point(|f| f.0 < far);
        self.force[k.min(self.force.len() - 1)].1
    }
}

/// σ = 740 (ε₀ + ε)^0.24 MPa from 285 MPa on.
pub fn plate_steel() -> Material {
    let (k, n, first) = (740e6f64, 0.24f64, 285e6f64);
    let e0 = (first / k).powf(1.0 / n);
    let most = k * n.powf(n) * (e0 - n).exp();
    let mut m = Material::steel("plate", first, most);
    m.flow = engine_crash::material::Flow::swift(first, most, n, 0.0);
    m.necks = Some(n);
    m
}

impl Punch {
    pub fn model(&self) -> Model {
        let mut m = Model::default();
        let steel = m.material(plate_steel());
        let (plate, cone) = (m.part("plate"), m.part("cone"));
        let (size, thick) = ([1.2, 0.72], 5e-3);
        let [nx, ny] = size.map(|s: f64| (s / self.cell).round() as usize);
        let o = [-0.5 * size[0], -0.5 * size[1], 0.0];
        let (u, v) = ([size[0], 0.0, 0.0], [0.0, size[1], 0.0]);
        let ids = m.sheet(o, u, v, nx, ny, thick, steel, plate);
        for (k, &i) in ids.iter().enumerate() {
            let (x, y) = (k % (nx + 1), k / (nx + 1));
            if x == 0 || x == nx || y == 0 || y == ny {
                m.fixed.push(i);
            }
        }
        // Its outside in rings of 6, 12, 18… points, from the tip down: it comes from below, so that
        // the plate's torn side shows.
        m.bodies.push(Body {
            at: [0.0, 0.0, -0.3],
            velocity: [0.0, 0.0, self.speed],
            mass: 100.0,
            inertia: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            fixed: true,
            ..Default::default()
        });
        let (nose, step) = (0.2, 0.025);
        let skin = 1e-3;
        let tip = 0.5 * (thick + skin) * 1.05;
        let round = nose * FRAC_PI_4;
        let mut rings: Vec<Vec<u32>> = vec![vec![m.point([0.0, 0.0, -tip])]];
        for k in 1..=(0.34 / step) as usize {
            let s = k as f64 * step;
            let (r, z) = if s < round {
                (nose * (s / nose).sin(), nose * (1.0 - (s / nose).cos()))
            } else {
                let (w, on) = (FRAC_PI_4, s - round);
                (
                    nose * w.sin() + on * w.cos(),
                    nose * (1.0 - w.cos()) + on * w.sin(),
                )
            };
            let ring = (0..6 * k).map(|j| {
                let a = TAU * j as f64 / (6 * k) as f64;
                m.point([r * a.cos(), r * a.sin(), -tip - z])
            });
            rings.push(ring.collect());
        }
        let mut tris = Vec::new();
        for (k, w) in rings.windows(2).enumerate() {
            let (a, b) = (&w[0], &w[1]);
            for side in 0..6 {
                let at = |r: &Vec<u32>, n: usize, j: usize| r[(side * n + j) % r.len()];
                for j in 0..=k {
                    tris.push([at(a, k, j.min(k)), at(b, k + 1, j), at(b, k + 1, j + 1)]);
                    if j < k {
                        tris.push([at(a, k, j), at(b, k + 1, j + 1), at(a, k, j + 1)]);
                    }
                }
            }
        }
        m.tris.extend(tris.into_iter().map(|v| Tri {
            v,
            thick: skin,
            material: SKIN,
            part: cone,
        }));
        let all = rings.into_iter().flatten();
        m.ties.extend(all.map(|i| Tie::new(i, 0)));
        m
    }

    /// Press it through, in steps that carry the metal's true stiffness. `watch` sees each step.
    pub fn press(&self, mut watch: impl FnMut(&Sim)) -> Punched {
        let m = self.model();
        let mut s = Sim::new(&m);
        let dt = 0.9 * s.stable_step();
        let (mut next, mut was) = (0.0, (0.0, 0.0));
        let mut r = Punched {
            force: Vec::new(),
            tore: f64::NAN,
            peak: (0.0, 0.0),
            gap: 0.0,
            film: Recording::new("A cone through a plate", "", &m),
            tears: 0,
        };
        while s.time * self.speed < self.far {
            if s.time >= next {
                r.film.frame(&s);
                next += self.far / self.speed / 100.0;
            }
            s.step(dt);
            watch(&s);
            let far = s.time * self.speed;
            if r.tore.is_nan() && !s.tears.all.is_empty() {
                r.tore = far;
            }
            if s.time - was.0 > 1e-3 {
                let force = (s.ledger.outside - was.1) / (self.speed * (s.time - was.0));
                was = (s.time, s.ledger.outside);
                r.force.push((far, force));
                if force > r.peak.1 {
                    r.peak = (far, force);
                }
            }
        }
        r.gap = s.ledger.gap() / s.ledger.outside;
        r.tears = s.tears.all.len();
        r
    }
}
