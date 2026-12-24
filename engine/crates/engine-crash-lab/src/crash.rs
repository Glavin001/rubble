//! Whole cars, thrown at things.

use crate::record::GROUND;
use engine_crash::{frame::Frame, model::SKIN, Model, Sim};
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
    /// Where to look at it from.
    pub view: serde_json::Value,
}

/// One of a crash's cars: its points and bodies in the model, and which way it came from.
#[derive(Clone, Debug)]
pub struct Car {
    pub points: Range<usize>,
    bodies: Range<u32>,
    pub back: DVec3,
}

/// After a crash: drag every car back the way it came, all of it alike, at so much more speed a
/// second (m/s²), for the step to come. A tow truck cannot tell whether what it pulls is
/// crushed; two cars that only touch must part.
pub fn tow(s: &mut Sim, cars: &[Car], by: f64, dt: f64) {
    let before = s.kinetic();
    for c in cars {
        let more = c.back * (by * dt);
        for i in c.points.clone() {
            s.v[i] += more;
        }
        for f in &mut s.frames.all {
            if f.bodies.iter().any(|b| c.bodies.contains(b)) {
                f.v += more;
            }
        }
    }
    s.ledger.outside += s.kinetic() - before;
}

/// How far each car's middle is along the way it came from (m).
pub fn backed(s: &Sim, cars: &[Car]) -> Vec<f64> {
    let middle = |c: &Car| {
        let sum: DVec3 = s.x[c.points.clone()].iter().sum();
        sum.dot(c.back) / c.points.len() as f64
    };
    cars.iter().map(middle).collect()
}

/// How fast each car goes back the way it came as a whole (m/s).
pub fn leaving(s: &Sim, cars: &[Car]) -> Vec<f64> {
    let whole = |c: &Car| {
        let loose = c.points.clone().filter(|&i| s.inv[i] > 0.0);
        let loose = loose.map(|i| (s.mass[i], s.v[i]));
        let of = |f: &&Frame| f.bodies.iter().any(|b| c.bodies.contains(b));
        let framed = s.frames.all.iter().filter(of).map(|f| (f.mass, f.v));
        let all = loose.chain(framed);
        let (kg, p) = all.fold((0.0, 0.0), |(m, p), (kg, v)| {
            (m + kg, p + kg * v.dot(c.back))
        });
        p / kg
    };
    cars.iter().map(whole).collect()
}

/// Room left between things as a run starts (m).
const APART: f64 = 0.02;
/// The most a run is off to one side (m), and askew (rad).
const SIDE: f64 = 0.02;
const SKEW: f64 = 0.005;

pub const NAMES: [&str; 2] = ["wall", "headon"];

/// The crash called `name`, each car at `kmh`. No two real tests are quite alike: `run` 0 is as
/// drawn, the others a little to one side and askew, within what test laboratories allow.
pub fn crash(name: &str, car: &Model, kmh: f64, run: u32) -> Crash {
    let v = kmh / 3.6;
    let front = car.points.iter().fold(f64::MIN, |a, p| a.max(p[2]));
    let rolling = |z: f64, yaw: f64| {
        let mut m = car.clone();
        roll(&mut m, v);
        // Evenly spread over -1 to 1.
        let odd = |k: f64| 2.0 * (run as f64 * k + 0.5 * yaw).fract() - 1.0;
        let (side, skew) = if run == 0 {
            (0.0, 0.0)
        } else {
            (SIDE * odd(0.618034), SKEW * odd(0.754878))
        };
        m.placed(yaw + skew, [side, 0.0, z])
    };
    let mut model = Model::default();
    let mut cars = Vec::new();
    let mut come = |model: &mut Model, z: f64, yaw: f64| {
        let (n, b) = (model.points.len(), model.bodies.len() as u32);
        model.join(&rolling(z, yaw));
        cars.push(Car {
            points: n..model.points.len(),
            bodies: b..model.bodies.len() as u32,
            back: DVec3::new(-yaw.sin(), 0.0, -yaw.cos()),
        });
    };
    let (title, view) = match name {
        "wall" => {
            come(&mut model, -front - APART, 0.0);
            slab(&mut model, "wall", [0.0, 1.0, 0.25], [5.0, 2.0, 0.5]);
            let title = format!("Into a rigid wall at {kmh:.0} km/h");
            let view = json!({"yaw": 1.75, "pitch": 0.25, "far": 8.0, "mid": [0.0, 0.6, -2.0]});
            (title, view)
        }
        "headon" => {
            let gap = 0.5 * APART + front;
            come(&mut model, -gap, 0.0);
            come(&mut model, gap, std::f64::consts::PI);
            let title = format!("Head-on, both at {kmh:.0} km/h");
            let view = json!({"yaw": 1.2, "pitch": 0.25, "far": 11.0, "mid": [0.0, 0.7, 0.0]});
            (title, view)
        }
        _ => panic!("no crash called {name}: there are {NAMES:?}"),
    };
    slab(
        &mut model,
        GROUND,
        [0.0, -0.1 - 1e-4, 0.0],
        [12.0, 0.2, 30.0],
    );
    Crash {
        name: format!("{name}-{kmh:.0}"),
        title,
        model,
        time: 0.15,
        cars,
        view,
    }
}

/// Something that never moves.
pub fn slab(m: &mut Model, name: &str, at: [f64; 3], size: [f64; 3]) {
    let part = m.part(name);
    let (b, _) = m.block(at, size, 1.0, 1e-3, part);
    m.bodies[b as usize].fixed = true;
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
