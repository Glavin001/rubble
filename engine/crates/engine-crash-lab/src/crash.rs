//! Whole cars, thrown at things.

use crate::record::GROUND;
use engine_crash::{
    model::{Body, Tie, Tri, SKIN},
    Model,
};
use glam::DVec3;
use serde_json::json;
use std::collections::BTreeSet;
use std::ops::Range;

/// A crash to run: everything in place and moving.
pub struct Crash {
    pub name: String,
    pub title: String,
    pub model: Model,
    /// How long it lasts (s).
    pub time: f64,
    pub cars: Vec<Car>,
    /// The part whose motion is the car's, as test laboratories have it: they measure at the
    /// rear seat what comes from ahead, and at the middle what comes from the side.
    pub seat: &'static str,
    /// The part they are thrown at, unless that is each other.
    pub barrier: Option<&'static str>,
    /// Where to look at it from.
    pub view: serde_json::Value,
}

/// One of a crash's cars: its points and bodies in the model, and which way it came from.
#[derive(Clone, Debug)]
pub struct Car {
    pub points: Range<usize>,
    pub bodies: Range<u32>,
    pub back: DVec3,
}

/// Room left between things as a run starts (m).
const APART: f64 = 0.02;
/// How far the ground goes on (m): further than anything is thrown.
const ROOM: f64 = 200.0;
/// The most a run is off to one side (m), and askew (rad).
const SIDE: f64 = 0.02;
const SKEW: f64 = 0.005;

/// The seats that crossmember and that middle are, as the Kit calls them.
const REAR_SEAT: &str = "heel_kick_c";
const MIDDLE: &str = "tunnel_c";

/// - `wall`: straight into a rigid wall. At 40 and 56 km/h NHTSA has crashed many cars so.
/// - `offset`: a rigid block meets 40 % of the front, on the driver's side, as Euro NCAP's
///   crushable one does at 64 km/h.
/// - `block`: the same block, but only 0.9 m wide, so that the car can go on past it.
/// - `pole`: carried sideways at 75° into a pole of 254 mm beside the driver's head, as NHTSA
///   does at 32 km/h.
/// - `headon`: two cars head-on. `half`: the same, half of each front beside the other's.
pub const NAMES: [&str; 6] = ["wall", "offset", "block", "pole", "headon", "half"];

/// How far behind the front axle NHTSA's pole struck the two cars most like the Kit's (m), and
/// how thick it is.
const POLE_AT: f64 = 1.113;
const POLE: f64 = 0.254;

/// The crash called `name`, each car at `kmh`. No two real tests are quite alike: `run` 0 is as
/// drawn, the others a little to one side and askew, within what test laboratories allow.
pub fn crash(name: &str, car: &Model, kmh: f64, run: u32) -> Crash {
    let v = kmh / 3.6;
    let most = |c: usize| car.points.iter().fold(f64::MIN, |a, p| a.max(p[c]));
    let (front, half) = (most(2), most(0));
    // The way it goes is by its own axes: straight on, unless it is carried.
    let rolling = |[x, z]: [f64; 2], yaw: f64, way: Option<DVec3>| {
        let mut m = car.clone();
        match way {
            None => roll(&mut m, v),
            Some(way) => m.drive((way * v).into()),
        }
        // Evenly spread over -1 to 1.
        let odd = |k: f64| 2.0 * (run as f64 * k + 0.5 * yaw).fract() - 1.0;
        let (side, skew) = if run == 0 {
            (0.0, 0.0)
        } else {
            (SIDE * odd(0.618034), SKEW * odd(0.754878))
        };
        let across = way.unwrap_or(DVec3::Z).cross(DVec3::Y) * side;
        m.placed(yaw + skew, [x + across.x, 0.0, z + across.z])
    };
    let mut model = Model::default();
    let mut cars = Vec::new();
    let mut come = |model: &mut Model, at: [f64; 2], yaw: f64, way: Option<DVec3>| {
        let (n, b) = (model.points.len(), model.bodies.len() as u32);
        model.join(&rolling(at, yaw, way));
        cars.push(Car {
            points: n..model.points.len(),
            bodies: b..model.bodies.len() as u32,
            back: -way.unwrap_or(DVec3::new(yaw.sin(), 0.0, yaw.cos())),
        });
    };
    let (mut seat, mut barrier) = (REAR_SEAT, None);
    let (title, view) = match name {
        "wall" => {
            come(&mut model, [0.0, -front - APART], 0.0, None);
            slab(&mut model, "wall", [0.0, 1.0, 0.25], [5.0, 2.0, 0.5]);
            barrier = Some("wall");
            let title = format!("Into a rigid wall at {kmh:.0} km/h");
            let view = json!({"yaw": 1.9, "pitch": 0.2, "far": 9.5, "mid": [0.0, 0.6, -1.6]});
            (title, view)
        }
        "offset" | "block" => {
            come(&mut model, [0.0, -front - APART], 0.0, None);
            // From 40 % of the way in from its left side.
            let from = half - 0.4 * 2.0 * half;
            let (wide, deep, what) = match name {
                "offset" => (
                    half + 1.0 - from,
                    1.0,
                    "40 % of the front into a rigid block",
                ),
                _ => (0.9, 2.0, "40 % of the front into a narrow block"),
            };
            let at = [from + 0.5 * wide, 1.0, 0.5 * deep];
            slab(&mut model, "block", at, [wide, 2.0, deep]);
            barrier = Some("block");
            let title = format!("{what} at {kmh:.0} km/h");
            let view = json!({"yaw": 0.95, "pitch": 0.35, "far": 10.5, "mid": [0.0, 0.6, -1.0]});
            (title, view)
        }
        "pole" => {
            let angle = 75f64.to_radians();
            let way = DVec3::new(angle.sin(), 0.0, angle.cos());
            come(&mut model, [0.0, 0.0], 0.0, Some(way));
            // Straight ahead of the place on its side.
            let off = 0.5 * POLE + 2.0 * APART;
            let at = DVec3::new(half, 0.0, -POLE_AT) + way * (off / way.x);
            post(&mut model, "pole", at, 0.5 * POLE, 2.0);
            (seat, barrier) = (MIDDLE, Some("pole"));
            let title = format!("Sideways into a pole at {kmh:.0} km/h");
            let view = json!({"yaw": 0.6, "pitch": 0.4, "far": 9.0, "mid": [0.2, 0.6, -1.2]});
            (title, view)
        }
        "headon" | "half" => {
            let gap = 0.5 * APART + front;
            let aside = if name == "half" { half } else { 0.0 };
            come(&mut model, [0.0, -gap], 0.0, None);
            come(&mut model, [aside, gap], std::f64::consts::PI, None);
            let how = if name == "half" {
                "Half head-on"
            } else {
                "Head-on"
            };
            let title = format!("{how}, both at {kmh:.0} km/h");
            let view = json!({"yaw": -1.05, "pitch": 0.24, "far": 11.5, "mid": [0.0, 0.6, 0.0]});
            (title, view)
        }
        _ => panic!("no crash called {name}: there are {NAMES:?}"),
    };
    slab(
        &mut model,
        GROUND,
        [0.0, -0.1 - 1e-4, 0.0],
        [ROOM, 0.2, ROOM],
    );
    Crash {
        name: format!("{name}-{kmh:.0}"),
        title,
        model,
        time: 0.15,
        cars,
        seat,
        barrier,
        view,
    }
}

/// Something that never moves.
pub fn slab(m: &mut Model, name: &str, at: [f64; 3], size: [f64; 3]) {
    let part = m.part(name);
    let (b, _) = m.block(at, size, 1.0, 1e-3, part);
    m.bodies[b as usize].fixed = true;
}

/// A round post that never moves, its foot at `at`.
fn post(m: &mut Model, name: &str, at: DVec3, r: f64, high: f64) {
    /// So many sides that its flats are within a millimetre of round.
    const SIDES: usize = 32;
    let part = m.part(name);
    m.bodies.push(Body {
        at: at.into(),
        mass: 1.0,
        inertia: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        fixed: true,
        ..Default::default()
    });
    let body = m.bodies.len() as u32 - 1;
    let ends = [0.0, high].map(|y| at + DVec3::Y * y);
    let mut ids: Vec<u32> = ends.iter().map(|&p| m.point(p.into())).collect();
    for k in 0..SIDES {
        let (s, c) = (k as f64 / SIDES as f64 * std::f64::consts::TAU).sin_cos();
        ids.extend(ends.map(|p| m.point((p + DVec3::new(c, 0.0, s) * r).into())));
    }
    m.ties.extend(ids.iter().map(|&p| Tie::new(p, body)));
    for k in 0..SIDES {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| ids[2 + (2 * k + i) % (2 * SIDES)]);
        let all = [[a, b, d], [a, d, c], [ids[0], a, c], [ids[1], d, b]];
        m.tris.extend(all.map(|v| Tri {
            v,
            thick: 1e-3,
            material: SKIN,
            part,
        }));
    }
}

/// Sets a car rolling forwards (+z), its wheels turning with the road.
fn roll(m: &mut Model, v: f64) {
    m.drive([0.0, 0.0, v]);
    let wheel = |part: u16| m.parts[part as usize].starts_with("wheel_");
    let tyres = m
        .tris
        .iter()
        .filter(|t| t.material == SKIN && wheel(t.part));
    let of: BTreeSet<u32> = tyres.flat_map(|t| t.v).collect();
    let wheels: BTreeSet<u32> = m
        .ties
        .iter()
        .filter(|t| of.contains(&t.point))
        .map(|t| t.body)
        .collect();
    for w in wheels {
        let b = &mut m.bodies[w as usize];
        b.spin = [v / b.at[1], 0.0, 0.0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_crash::{crossing::standing, Sim};

    /// Every crash starts clear and soon happens; the pole meets the car's left side where it
    /// was meant to, and what is offset only its left.
    #[test]
    fn everything_meets_where_it_should() {
        let mut car = Model::default();
        let part = car.part("car");
        car.block([0.0, 0.7, -1.5], [1.8, 1.0, 4.8], 1500.0, 1e-3, part);
        for name in NAMES {
            let set = crash(name, &car, 50.0, 0);
            let (m, dt) = (&set.model, 1.0 / 8000.0);
            let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
            let mut s = Sim::new(m);
            assert!(standing(&tris, &s.x).is_empty(), "{name}");
            let started = s.kinetic();
            while s.kinetic() > 0.999 * started && s.time < 0.02 {
                s.step(dt);
            }
            assert!(s.time < 0.02, "{name}: nothing met");
            // A block that meets its left turns its nose there; the pole meets it ahead of its
            // middle, which this one has further back than a car, and turns it away.
            let of = |b: u32| s.frames.parts[b as usize].frame as usize;
            let turn = s.frames.all[of(set.cars[0].bodies.start)].spin.y;
            let turn = if name == "pole" { -turn } else { turn };
            let even = matches!(name, "wall" | "headon");
            assert_eq!(turn.abs() < 1e-6, even, "{name}: {turn}");
            assert!(even || turn > 0.0, "{name}: {turn}");
        }
    }
}
