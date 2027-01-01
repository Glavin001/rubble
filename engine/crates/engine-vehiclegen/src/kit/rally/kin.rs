//! Sister cars of the rally hatch: its structure, gear and drawing, put through a smooth change of
//! shape ([`Shape`]) and a livery of their own. A panel, a pane or a seam goes where the change takes
//! it. What a car does not resize stays as it is: a member keeps its section and gauge along its new
//! path, and wheels, seats and crew are moved whole. So each sister weighs what its metal does.

use super::shape::{AXLE, TYRE};
use crate::curves::{smoothstep, Pchip};
use crate::kit::asm::{Assembly, Piece, Place};
use glam::{DMat3, DVec3};

type Rgb = [f32; 3];

/// How a car's bands run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Bands {
    /// Round the tail and the nose, as the hatch's.
    Round,
    /// Along its sides.
    Along,
    /// Round the tail, leaning the other way.
    Leaning,
}

pub struct Kin {
    pub name: &'static str,
    /// How far what was at each place moves (m), even beyond the ends: along, and up (by its
    /// height). Where two neighbours move alike nothing is resized, which is so at the
    /// wheels' arches, the rails and the engine.
    pub along: &'static [(f64, f64)],
    pub up: &'static [(f64, f64)],
    /// How far ahead the top of the tail goes: a screen that leans more, or (less than 0) less.
    pub top: f64,
    pub tyre: f64,
    /// Members that are longer than the hatch's, and where on the hatch's they need one more node to
    /// bend at: in the middle, or on the left and so on the right too.
    pub nodes: &'static [(&'static str, [f64; 3])],
    pub number: &'static str,
    pub bands: Bands,
    /// What the hatch's colours become.
    pub colours: &'static [(Rgb, Rgb)],
}

use super::draw::{AMBER, BRONZE, IVORY, PINE};

/// The hatch itself, and the cars made of it.
pub static ALL: [Kin; 4] = [
    Kin { name: super::NAME, along: &[], up: &[], top: 0.0, tyre: TYRE, nodes: &[], number: "52", bands: Bands::Round, colours: &[] },
    // Low, with a longer nose and tail and a back window that lies down.
    Kin {
        name: "kit_rally_coupe",
        along: &[(-1.83, -0.08), (-1.56, 0.0), (1.55, 0.0), (1.74, 0.05)],
        up: &[(0.93, -0.02), (1.32, -0.10)],
        top: 0.13,
        tyre: TYRE,
        nodes: &[],
        number: "7",
        bands: Bands::Along,
        colours: &[(IVORY, [0.012, 0.060, 0.300]), (PINE, [0.78, 0.78, 0.76]), (AMBER, [0.86, 0.50, 0.015]), (BRONZE, [0.62, 0.62, 0.60])],
    },
    // Sixteen centimetres more between the axles, and a roof that goes on to an upright tail.
    Kin {
        name: "kit_rally_estate",
        along: &[(-0.65, -0.16), (-0.05, 0.0)],
        up: &[(0.93, 0.0), (1.32, 0.03)],
        top: -0.22,
        tyre: TYRE,
        nodes: &[
            ("cage_header", [0.0, 1.325, -0.120]),
            ("cage_door_a_l", [0.680, 0.455, -0.312]),
            ("cage_door_b_l", [0.685, 0.681, -0.302]),
        ],
        number: "18",
        bands: Bands::Round,
        colours: &[(IVORY, [0.50, 0.016, 0.014]), (PINE, [0.020, 0.022, 0.026]), (AMBER, [0.74, 0.74, 0.72]), (BRONZE, [0.66, 0.66, 0.64])],
    },
    // Nine centimetres further off the ground on tyres of 73 cm.
    Kin {
        name: "kit_rally_raid",
        along: &[],
        up: &[(0.93, 0.09), (1.32, 0.12)],
        top: -0.07,
        tyre: 0.365,
        nodes: &[],
        number: "41",
        bands: Bands::Leaning,
        colours: &[(IVORY, [0.60, 0.40, 0.17]), (PINE, [0.012, 0.085, 0.130]), (AMBER, [0.72, 0.075, 0.012]), (BRONZE, [0.030, 0.032, 0.035])],
    },
];

pub fn of(name: &str) -> Option<&'static Kin> {
    ALL.iter().find(|k| k.name == name)
}

/// What a thing drawn is, to a change of shape.
#[derive(Clone, Copy)]
enum Is {
    Body,
    Seat,
    /// The tyre and its rim, which grow with it.
    Wheel,
    Hub,
    /// Between the body and a hub.
    Leg,
}

fn kind(name: &str) -> Is {
    let any = |of: &[&str]| of.iter().any(|p| name.starts_with(p));
    if any(&["wheel_", "rim_"]) {
        Is::Wheel
    } else if any(&["hub_caliper_"]) {
        Is::Hub
    } else if any(&["arm_", "strut_F", "strut_R", "halfshaft_", "toe_link_"]) {
        Is::Leg
    } else if any(&["seat_front_"]) {
        Is::Seat
    } else {
        Is::Body
    }
}

pub struct Shape {
    of: [Option<(Pchip, f64, f64)>; 2],
    top: f64,
    tyre: f64,
}

impl Shape {
    pub fn new(k: &Kin) -> Self {
        let curve = |p: &[(f64, f64)]| (!p.is_empty()).then(|| (Pchip::new(p), p[0].0, p[p.len() - 1].0));
        Shape { of: [k.up, k.along].map(curve), top: k.top, tyre: k.tyre }
    }
    fn by(&self, axis: usize, at: f64) -> f64 {
        self.of[axis].as_ref().map_or(0.0, |(c, lo, hi)| c.eval(at.clamp(*lo, *hi)))
    }
    /// Where a point of the hatch's body is on this car.
    pub fn at(&self, p: DVec3) -> DVec3 {
        let top = self.top * smoothstep(0.93, 1.30, p.y) * smoothstep(0.35, 1.15, -p.z);
        p + DVec3::new(0.0, self.by(0, p.y), self.by(1, p.z) + top)
    }
    /// How directions change there.
    fn turn(&self, p: DVec3) -> DMat3 {
        const H: f64 = 1e-5;
        DMat3::from_cols_array_2d(&[DVec3::X, DVec3::Y, DVec3::Z].map(|e| ((self.at(p + e * H) - self.at(p - e * H)) / (2.0 * H)).to_array()))
    }
    /// The middle of the wheel nearest to a point, on the hatch and on this car.
    fn hub(&self, p: DVec3) -> [DVec3; 2] {
        let was = DVec3::new(0.81f64.copysign(p.x), TYRE, AXLE.copysign(p.z));
        let now = self.at(was);
        [was, DVec3::new(now.x, self.tyre, now.z)]
    }
    /// Where a corner of the drawing goes, and which way it faces there.
    pub fn drawn(&self, name: &str, at: DVec3, out: DVec3) -> (DVec3, DVec3) {
        match kind(name) {
            Is::Body => (self.at(at), (self.turn(at).inverse().transpose() * out).normalize_or(out)),
            Is::Seat => {
                let was = DVec3::new(0.335f64.copysign(at.x), 0.335, -0.20);
                (at + self.at(was) - was, out)
            }
            Is::Wheel | Is::Hub => {
                let [was, now] = self.hub(at);
                let big = if matches!(kind(name), Is::Wheel) { self.tyre / TYRE } else { 1.0 };
                (now + (at - was) * big, out)
            }
            Is::Leg => {
                let [was, now] = self.hub(at);
                // All the hub's at its foot, all the body's at the arm's inner end and the strut's top.
                let body = smoothstep(0.66, 0.40, at.x.abs()).max(smoothstep(0.38, 0.75, at.y));
                (at + (now - was).lerp(self.at(at) - at, body), out)
            }
        }
    }

    /// The whole assembly, both its sides, to this car's shape.
    pub fn change(&self, a: &mut Assembly) {
        a.pieces.iter_mut().for_each(|p| self.piece(p));
        for f in &mut a.fastens {
            if let Place::Points(all) = &mut f.place {
                all.iter_mut().for_each(|p| *p = self.at(*p));
            }
        }
        a.points.iter_mut().for_each(|h| h.pos = self.at(h.pos));
        a.riding_at.iter_mut().flat_map(|r| &mut r.1).for_each(|(p, _)| *p = self.at(*p));
        for x in &mut a.axles {
            let [_, now] = self.hub(DVec3::new(0.5 * x.track, x.wheel_y, x.z));
            (x.z, x.track, x.wheel_y, x.tyre_r) = (now.z, 2.0 * now.x, self.tyre, self.tyre);
        }
    }

    fn piece(&self, p: &mut Piece) {
        let Some(s) = &mut p.swept else {
            let all = [Some(&mut p.mesh), p.drawn.as_mut(), p.insert.as_mut()];
            all.into_iter().flatten().flat_map(|m| &mut m.0).for_each(|q| *q = self.at(*q));
            return;
        };
        let sides = s.stations[0].ring.len();
        assert_eq!(p.mesh.0.len(), sides * s.stations.len(), "{}: its mesh is its stations' outlines", p.name);
        let was: Vec<DVec3> = s.stations.iter().map(|s| s.at).collect();
        for s in &mut s.stations {
            // Its section stays flat and square to its path, and the size that it was.
            let turn = self.turn(s.at);
            let along = (turn * s.u.cross(s.v)).normalize();
            let u = (turn * s.u).reject_from_normalized(along).normalize();
            (s.at, s.u, s.v) = (self.at(s.at), u, along.cross(u));
        }
        let at = |s: &crate::kit::prim::Station, q: [f64; 2]| s.at + s.u * q[0] + s.v * q[1];
        for (k, q) in p.mesh.0.iter_mut().enumerate() {
            let s = &s.stations[k / sides];
            *q = at(s, s.ring[k % sides]);
        }
        // What is drawn for it keeps its place by the nearest station.
        for q in p.drawn.iter_mut().flat_map(|m| &mut m.0) {
            let near = was.iter().copied().min_by(|a, b| a.distance_squared(*q).total_cmp(&b.distance_squared(*q))).expect("a member has stations");
            *q = self.at(near) + self.turn(near) * (*q - near);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No part of a car is turned inside out or pressed flat, and its middle stays its middle.
    #[test]
    fn shapes_never_fold() {
        for k in &ALL {
            let s = Shape::new(k);
            for (x, y, z) in (0..=10).flat_map(|i| (0..=17).flat_map(move |j| (0..=42).map(move |l| (0.1 * f64::from(i), 0.1 * f64::from(j), 0.1 * f64::from(l) - 2.1)))) {
                let p = DVec3::new(x, y, z);
                let d = s.turn(p).determinant();
                assert!((0.5..2.0).contains(&d), "{} at {p}: {d}", k.name);
                let other = s.at(DVec3::new(-x, y, z));
                assert!(other.distance(s.at(p) * DVec3::new(-1.0, 1.0, 1.0)) < 1e-12);
            }
        }
    }

    /// The hatch is as it was, and a sister's members have the hatch's sections.
    #[test]
    fn members_keep_their_sections() {
        let hatch = super::super::build("{}").unwrap();
        for k in &ALL[1..] {
            let a = super::super::sister(k).unwrap();
            for (p, q) in hatch.pieces.iter().zip(&a.pieces) {
                let (Some(s), Some(t)) = (&p.swept, &q.swept) else { continue };
                assert_eq!((&p.name, p.gauge), (&q.name, q.gauge));
                for (s, t) in s.stations.iter().zip(&t.stations) {
                    assert_eq!(s.ring, t.ring);
                    assert!(t.u.dot(t.v).abs() < 1e-9 && (t.u.length() - 1.0).abs() < 1e-9);
                    assert!(s.u.cross(s.v).dot(t.u.cross(t.v)) > 0.5, "{}: turned over", p.name);
                }
            }
        }
    }
}
