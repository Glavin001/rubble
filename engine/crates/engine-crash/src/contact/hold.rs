//! How much two pieces of metal struck flat against each other can give back.
//!
//! A sheet that is hit is squeezed through its thickness, and the metal round about keeps it from
//! spreading. Until it yields it springs: that is up to σ(1−ν)/(1−2ν), which is known as its
//! Hugoniot elastic limit, and squeezed like that its stiffness is M = E(1−ν)/((1+ν)(1−2ν)). So
//! a m³ holds half its limit² over M and no more. Steel comes off a blow at some ten metres a
//! second, however hard it was struck. What is beyond that has flattened it, and is heat.
//!
//! Without this a pair would keep the whole blow of two engines, and throw the scrap of bumper
//! caught between them out at five hundred metres a second.
//!
//! Rigid things need it most, because nothing in them shows a dent: an engine, or the section of
//! a member. What has no metal given springs, however hard it is struck, as a tyre does.

//!
//! A rigid piece that hangs on nothing lands on the ground, or on another, with a corner, not flat,
//! and nothing in either can bend for it. A corner of radius R sinks in at three times the yield
//! stress, p, over a circle of radius a, which takes W = πpa⁴/4R. It gives back what it springs by
//! at the end, as Hertz has it for a load P = πa²p on that circle: 3P²/10aE*. A sheet's edge is half
//! as round as it is thick, so a steel bracket dropped from a metre comes back a centimetre or so.
//! In every other pair there is metal that bends, and that is where a crash's energy goes.

use crate::material::Material;
use crate::model::{Model, SKIN};
use glam::DVec3;
use std::f64::consts::PI;

/// What there is to squeeze at a point: the pressure it yields at (Pa), and how much smaller it
/// gets by each pascal (m³/Pa).
#[derive(Clone, Copy, Debug)]
pub struct Hold {
    yields: f64,
    gives: f64,
    /// What a corner of 1 m gives back of 1 J.
    back: f64,
}

impl Hold {
    /// Rigid through and through, a wall: it holds nothing, and leaves it all to the other side.
    const NOTHING: Hold = Hold {
        yields: f64::INFINITY,
        gives: 0.0,
        back: f64::INFINITY,
    };
    /// Springs, however hard it is struck.
    const ALL: Hold = Hold {
        yields: f64::INFINITY,
        gives: f64::INFINITY,
        back: f64::INFINITY,
    };

    pub fn of(m: &Material, volume: f64) -> Hold {
        let (hemmed, nu) = ((1.0 - m.nu) / (1.0 - 2.0 * m.nu), m.nu);
        let yields = m.flow.at(0.0).0 as f64;
        // What is brittle chips instead: pressed by p, the rim of the circle is pulled by
        // (1−2ν)p/2 (Hertz again).
        let p = match m.breaks {
            Some(b) => 2.0 * b.pa / (1.0 - 2.0 * nu),
            None => 3.0 * yields,
        };
        // Both sides give as much.
        let both = m.e / (2.0 * (1.0 - nu * nu));
        Hold {
            yields: yields * hemmed,
            gives: volume * (1.0 + nu) / (m.e * hemmed),
            back: 0.3 * (PI * p).powi(2) / both * (4.0 / (PI * p)).powf(0.75),
        }
    }
    fn and(self, b: Hold) -> Hold {
        Hold {
            yields: self.yields.min(b.yields),
            gives: self.gives + b.gives,
            back: self.back.min(b.back),
        }
    }

    /// Take this share of it away, for another point.
    pub fn part(&mut self, share: f64) -> Hold {
        let gives = self.gives;
        self.gives = gives * (1.0 - share);
        Hold {
            gives: gives * share,
            ..*self
        }
    }

    /// What there is at each point of a model.
    pub fn all(m: &Model) -> Vec<Hold> {
        let mut all = vec![Hold::NOTHING; m.points.len()];
        let mut skin = vec![false; all.len()];
        for t in &m.tris {
            if t.material == SKIN {
                t.v.iter().for_each(|&i| skin[i as usize] = true);
                continue;
            }
            let [a, b, c] = t.v.map(|i| DVec3::from(m.points[i as usize]));
            let volume = 0.5 * (b - a).cross(c - a).length() * t.thick;
            let third = Hold::of(&m.materials[t.material as usize], volume / 3.0);
            for i in t.v {
                all[i as usize] = all[i as usize].and(third);
            }
        }
        // Rigid things: their metal is that of all the points of their skin.
        let mut own = vec![Hold::NOTHING; m.bodies.len()];
        for r in &m.members {
            let walls = &m.sections[r.section as usize].walls;
            let across =
                |w: &crate::model::Wall| (w.to[0] - w.from[0]).hypot(w.to[1] - w.from[1]) * w.thick;
            let area: f64 = walls.iter().map(across).sum();
            let [a, b] = r.at.map(DVec3::from);
            let half = Hold::of(
                &m.materials[r.material as usize],
                0.5 * area * a.distance(b),
            );
            for e in r.ends {
                own[e as usize] = own[e as usize].and(half);
            }
        }
        for (b, own) in m.bodies.iter().zip(&mut own) {
            if let Some(k) = b.metal {
                let of = &m.materials[k as usize];
                *own = own.and(Hold::of(of, b.mass / of.density));
            } else if own.gives == 0.0 && !b.fixed {
                *own = Hold::ALL;
            }
        }
        let skins = || m.ties.iter().filter(|t| skin[t.point as usize]);
        let mut points = vec![0.0; m.bodies.len()];
        skins().for_each(|t| points[t.body as usize] += 1.0);
        for t in skins() {
            let of = own[t.body as usize];
            all[t.point as usize] = Hold {
                gives: of.gives / points[t.body as usize],
                ..of
            };
        }
        m.fixed
            .iter()
            .for_each(|&i| all[i as usize] = Hold::NOTHING);
        all
    }

    /// The most that one pair can hold (J): what there is at each of its points, how much the
    /// pair leans on that point, and how much all pairs do. The same pressure is in both sides,
    /// so it is the softer one that sets it. `corner`: where one yields, how round it is and the
    /// work of the blow so far (m, J).
    pub fn most(at: impl Iterator<Item = (Hold, f64, f64)>, corner: Option<(f64, f64)>) -> f64 {
        let both = at
            .filter(|&(_, w, _)| w != 0.0)
            .fold(Hold::NOTHING, |sum, (h, w, lean)| {
                sum.and(Hold {
                    gives: h.gives * w.abs() / lean.max(1.0),
                    ..h
                })
            });
        if both.yields == f64::INFINITY {
            return f64::INFINITY;
        }
        let flat = 0.5 * both.yields * both.yields * both.gives;
        match corner {
            // Hardly struck, it does not yield.
            Some((round, work)) => flat.min(work.min(both.back * (round * work).powf(0.75))),
            None => flat,
        }
    }
}
