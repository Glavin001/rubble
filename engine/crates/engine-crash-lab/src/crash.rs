//! Whole cars, thrown at things.

use crate::record::GROUND;
use engine_crash::{model::SKIN, Model};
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
            let view = json!({"yaw": 1.9, "pitch": 0.2, "far": 9.5, "mid": [0.0, 0.6, -1.6]});
            (title, view)
        }
        "headon" => {
            let gap = 0.5 * APART + front;
            come(&mut model, -gap, 0.0);
            come(&mut model, gap, std::f64::consts::PI);
            let title = format!("Head-on, both at {kmh:.0} km/h");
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
