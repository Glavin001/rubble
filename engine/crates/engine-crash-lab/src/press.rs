//! Square tubes in a press, as in the published crushing tests, and pairs of them pushed into
//! each other off-centre.

use crate::record::Recording;
use engine_crash::model::Section;
use engine_crash::{Material, Model, Sim};

/// What a tube is made of here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Metal {
    /// Sheet, so many cells to a side; `resolved` leaves folds to the mesh
    /// ([`Model::resolved`]).
    Sheet { cells: usize, resolved: bool },
    /// A member in so many lengths.
    Beam { lengths: usize },
    /// The same in two halves ([`Model::halved`]): one before the other as things strike or bend
    /// it, or side by side.
    Halves { lengths: usize, beside: bool },
}

/// The bodies at either end of a member, and its skin, ring by ring.
type Laid = ([Vec<u32>; 2], Vec<Vec<u32>>);

impl Metal {
    /// Puts a member in, a square tube along z from the origin, if that is what it is. Returns
    /// what it laid.
    pub fn member(
        &self,
        m: &mut Model,
        [c, t, len]: [f64; 3],
        material: u16,
        part: u16,
    ) -> Option<Laid> {
        let side = [0.0, 1.0, 0.0];
        let path = |n: usize| -> Vec<[f64; 3]> {
            let at = |i| [0.0, 0.0, len * i as f64 / n as f64];
            (0..=n).map(at).collect()
        };
        match *self {
            Metal::Sheet { .. } => None,
            Metal::Beam { lengths: n } => {
                let section = m.section(Section::boxed(c, c, t));
                let (b, skin) = m.member(&path(n), side, section, material, part);
                Some(([vec![b[0]], vec![b[n]]], skin))
            }
            Metal::Halves { lengths: n, beside } => {
                let section = m.section(Section::boxed(c, c, t));
                let first = if beside {
                    [true, false, false, true]
                } else {
                    [true, true, false, false]
                };
                let (b, skin) = m.halved(&path(n), side, section, &first, material, part);
                Some(([b[0].to_vec(), b[n].to_vec()], skin))
            }
        }
    }
}

impl std::fmt::Display for Metal {
    /// `4` cells, `12f` cells that show every fold themselves, `b3` lengths of member, `h3` in
    /// halves, `s3` in halves side by side.
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Metal::Sheet { cells, resolved } => {
                write!(f, "{cells}{}", if *resolved { "f" } else { "" })
            }
            Metal::Beam { lengths } => write!(f, "b{lengths}"),
            Metal::Halves { lengths, beside } => {
                write!(f, "{}{lengths}", if *beside { "s" } else { "h" })
            }
        }
    }
}

impl std::str::FromStr for Metal {
    type Err = std::num::ParseIntError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(n) = s.strip_prefix('b') {
            return n.parse().map(|lengths| Metal::Beam { lengths });
        }
        if let Some(n) = s.strip_prefix(['h', 's']) {
            let beside = s.starts_with('s');
            return n.parse().map(|lengths| Metal::Halves { lengths, beside });
        }
        let (n, resolved) = s.strip_suffix('f').map_or((s, false), |n| (n, true));
        n.parse().map(|cells| Metal::Sheet { cells, resolved })
    }
}

#[derive(Clone, Debug)]
pub struct Press {
    pub steel: Material,
    pub side: f64,
    pub thick: f64,
    /// Of each tube.
    pub length: f64,
    pub metal: Metal,
    /// Two tubes clamped by their far ends, a little off-centre, instead of one between plates.
    pub pair: bool,
    /// How far the walls start out of flat, in gauges: a third is well within a real tube's
    /// tolerance.
    pub waves: f64,
    pub speed: f64,
}

pub struct Crushed {
    /// Mean and greatest force (N), over 60 % of the length: before the folds are packed.
    pub mean: f64,
    pub peak: f64,
    /// Shares of the press's work: bent metal, and what the books miss.
    pub bent: f64,
    pub gap: f64,
    pub tris: usize,
    pub film: Recording,
}

impl Press {
    /// A 50 × 1.5 mm steel tube of 300/400 MPa, without rate effects.
    pub fn small(cells: usize) -> Self {
        let mut steel = Material::steel("tube", 300e6, 400e6);
        steel.flow.rate = 0.0;
        Press {
            steel,
            side: 0.05,
            thick: 1.5e-3,
            length: 0.15,
            metal: Metal::Sheet {
                cells,
                resolved: false,
            },
            pair: false,
            waves: 0.3,
            speed: 10.0,
        }
    }
    /// Abramowicz and Jones's mean force (N); tests lie within about 15 % of it.
    pub fn theory(&self) -> f64 {
        13.06 * self.steel.folding() * self.thick.powf(5.0 / 3.0) * self.side.cbrt()
    }
    /// Crush it, in steps that `step` chooses, given the longest that carries the metal's true
    /// stiffness (s).
    pub fn crush(&self, step: impl Fn(f64) -> f64) -> Crushed {
        let (c, t, len) = (self.side, self.thick, self.length);
        let mut m = Model::default();
        let mat = m.material(self.steel.clone());
        let (part, other) = (m.part("tube"), m.part("press"));
        let (n, resolved) = match self.metal {
            Metal::Sheet { cells, resolved } => (cells, resolved),
            _ => (1, false),
        };
        m.resolved = resolved;
        let nz = (len / c * n as f64).round() as usize;
        let tube = |m: &mut Model, o: [f64; 3], part| {
            let ids = m.square_tube(o, c, len, n, nz, t, mat, part);
            m.wave(&ids, o, c, self.waves * t);
            ids
        };
        let mut driven = Vec::new();
        if let Some((ends, _)) = self.metal.member(&mut m, [c, t, len], mat, part) {
            assert!(!self.pair, "members are pressed one at a time");
            for (end, to) in ends.iter().zip([0.0, -self.speed]) {
                for &b in end {
                    let b = &mut m.bodies[b as usize];
                    (b.fixed, b.velocity) = (true, [0.0, 0.0, to]);
                }
            }
        } else if self.pair {
            let ids = tube(&mut m, [0.0; 3], part);
            let far = tube(&mut m, [0.043 * c, 0.07 * c, len + 1.2 * t], other);
            driven.push((ids[..4 * n].to_vec(), 0.0));
            driven.push((far[4 * n * nz..].to_vec(), -self.speed));
        } else {
            tube(&mut m, [0.0; 3], part);
            let w = 3.0 * c;
            for (z, to) in [(-1.2 * t, 0.0), (len + 1.2 * t, -self.speed)] {
                let o = [-0.5 * w, -0.5 * w, z];
                let ids = m.sheet(o, [w, 0.0, 0.0], [0.0, w, 0.0], 2, 2, t, mat, other);
                driven.push((ids, to));
            }
        }
        for (ids, to) in driven {
            m.set_velocity(ids.iter().copied(), [0.0, 0.0, to]);
            m.fixed.extend(ids);
        }
        let mut s = Sim::new(&m);
        let dt = step(s.stable_step());
        let title = format!("{:.0} × {:.2} mm tube", c * 1e3, t * 1e3);
        let mut film = Recording::new(&title, "", &m);
        let stroke = 0.6 * len * if self.pair { 2.0 } else { 1.0 };
        let (mut next, mut peak, mut force, mut was) = (0.0, 0.0f64, 0.0, 0.0);
        while s.time * self.speed < stroke {
            if s.time >= next {
                film.frame(&s);
                next += stroke / self.speed / 100.0;
            }
            s.step(dt);
            // Force over the last 0.1 ms.
            let now = (s.ledger.outside - was) / (self.speed * dt);
            force += (now - force) * (dt / 1e-4).min(1.0);
            was = s.ledger.outside;
            peak = peak.max(force);
        }
        let l = s.ledger;
        Crushed {
            mean: l.outside / stroke,
            peak,
            bent: l.plastic / l.outside,
            gap: l.gap() / l.outside,
            tris: m.tris.len(),
            film,
        }
    }
}
