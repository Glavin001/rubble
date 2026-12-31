//! The takes: buildings, what hits them and where the camera stands. Z up, metres, SI.

use rubble::DestructibleAssetDesc;
use serde_json::Value;
use stress_ref::math::Vec3;
use stress_ref::wrecking::{Aim, Structure};
use stress_rubble::render::CameraPose;

/// A building or a vehicle: where it stands, turned `heading` about the vertical, and how fast
/// it comes (a vehicle).
pub struct Part {
    pub pack: Pack,
    pub at: [f64; 3],
    pub heading: f64,
    pub velocity: [f64; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub enum Pack {
    /// `engine/stress-oracle/packs/NAME.json`.
    File(&'static str),
    /// `stress_ref::wrecking::structure`.
    Built(&'static str),
    /// `scenes::anchored_wall`, so many pieces high.
    Wall(usize),
    Car,
    Bus,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Form {
    Ball(f64),
    /// Its half extents.
    Box([f64; 3]),
}

/// One solid body: thrown, rolled or, without mass, standing (a ramp).
pub struct Shot {
    pub form: Form,
    pub mass: f64,
    pub at: [f64; 3],
    /// Its turn (x, y, z, w).
    pub turn: [f64; 4],
    pub velocity: [f64; 3],
    pub spin: [f64; 3],
    /// Let go at this step.
    pub step: usize,
}

pub struct Take {
    pub title: &'static str,
    pub parts: Vec<Part>,
    pub shots: Vec<Shot>,
    pub seconds: f64,
    /// Where the camera stands, by the time (s).
    pub camera: fn(f64) -> CameraPose,
    /// The same for the film inside a hit.
    pub inside: fn(f64) -> CameraPose,
}

/// A part's asset and the scene it is drawn from.
pub struct Loaded {
    pub desc: DestructibleAssetDesc,
    pub scene: stress_ref::scene::Scene,
}

fn vehicle(v: stress_ref::vehicles::Vehicle, key: &'static str) -> Value {
    let still = stress_ref::vehicles::Placement { at: [0.0; 3], heading: 0.0 };
    let aim = Aim { target: [0.0; 3], direction: [1.0, 0.0, 0.0] };
    let base = Structure { key, title: key, chunks: Vec::new(), bonds: Vec::new(), aim, ball: stress_ref::wrecking::BALLS[0], charges: Vec::new() };
    stress_ref::vehicles::compose(key, key, base, Vec::new(), &[(v, still, None)]).to_pack()
}

pub fn load(p: &Pack) -> anyhow::Result<Loaded> {
    let profile = stress_ref::capability::Profile::LoadPath;
    let pack: Value = match p {
        Pack::Wall(high) => {
            let mut scene = stress_rubble::scenes::anchored_wall(*high, "wall").with_derived();
            scene.impactors.clear();
            scene.probes.clear();
            scene.sim.methods = stress_ref::scene::Methods::established();
            profile.apply_scene(&mut scene);
            return Ok(Loaded { desc: DestructibleAssetDesc::from_stress_scene(&scene)?, scene });
        }
        Pack::File(name) => serde_json::from_slice(&engine_gpu_wait::read_file(stress_rubble::scenes::packs_dir().join(format!("{name}.json")))?)?,
        Pack::Built(key) => stress_ref::wrecking::pack(key).ok_or_else(|| anyhow::anyhow!("no structure {key}"))?,
        Pack::Car => vehicle(stress_ref::vehicles::car("car"), "car"),
        Pack::Bus => vehicle(stress_ref::vehicles::bus("bus"), "bus"),
    };
    let scene = stress_rubble::scenes::pack_scene(&pack, "part", profile, 1.0);
    Ok(Loaded { desc: DestructibleAssetDesc::from_pack(&serde_json::to_vec(&pack)?)?, scene })
}

fn stands(pack: Pack, at: [f64; 3], heading: f64) -> Part {
    Part { pack, at, heading, velocity: [0.0; 3] }
}

fn ball(radius: f64, mass: f64, at: [f64; 3], velocity: [f64; 3], step: usize) -> Shot {
    Shot { form: Form::Ball(radius), mass, at, turn: [0.0, 0.0, 0.0, 1.0], velocity, spin: [0.0; 3], step }
}

impl Shot {
    /// As the reference describes it (to draw it).
    pub fn desc(&self) -> stress_ref::scene::ImpactorDesc {
        let [x, y, z, w] = self.turn;
        let shape = match self.form {
            Form::Ball(radius) => stress_ref::scene::ImpactorShape::Sphere { radius },
            Form::Box(half_extents) => stress_ref::scene::ImpactorShape::Box { half_extents },
        };
        stress_ref::scene::ImpactorDesc { shape, orientation: [w, x, y, z], ..stress_rubble::scenes::shot_at(1.0, self.mass.max(1.0), self.at, self.velocity) }
    }
}

/// A box of these half extents.
fn solid(half: [f64; 3], mass: f64, at: [f64; 3], velocity: [f64; 3], step: usize) -> Shot {
    Shot { form: Form::Box(half), ..ball(0.0, mass, at, velocity, step) }
}

/// A ball that is at `to` after `after` s of free flight, going `level` m/s (x, y) and neither
/// up nor down on average.
fn thrown(radius: f64, mass: f64, to: [f64; 3], level: [f64; 2], after: f64) -> Shot {
    ball(radius, mass, [to[0] - level[0] * after, to[1] - level[1] * after, to[2]], [level[0], level[1], 0.5 * 9.81 * after], 0)
}

fn view(target: [f64; 3], distance: f64, yaw: f64, pitch: f64) -> CameraPose {
    CameraPose { target: Vec3::from_array(target), distance, yaw, pitch, fov: 0.75 }
}

/// A vehicle whose nose reaches `to` after `after` s, driving along `heading` at `speed` m/s.
/// `nose`: how far its nose is ahead of its origin.
fn drives(pack: Pack, nose: f64, to: [f64; 3], heading: f64, speed: f64, after: f64) -> Part {
    let (sin, cos) = heading.sin_cos();
    let back = nose + speed * after;
    Part { pack, at: [to[0] - back * cos, to[1] - back * sin, to[2]], heading, velocity: [speed * cos, speed * sin, 0.0] }
}

/// Where a car's and a bus's noses are ahead of their origins (m).
const CAR: f64 = 0.5 * stress_ref::vehicles::CarLayout::LENGTH;
const BUS: f64 = 0.5 * stress_ref::vehicles::BusLayout::LENGTH + 0.2;
const NORTH: f64 = std::f64::consts::FRAC_PI_2;

pub const NAMES: &[&str] = &["speeds", "house", "lean", "cars", "storefront", "flying_car", "apartment", "toppled", "car_idle", "car_slides", "car_drops"];

pub fn take(name: &str) -> anyhow::Result<Take> {
    Ok(match name {
        // The same ball at three speeds into three equal walls: it bounces, breaks through, punches.
        "speeds" => Take {
            title: "One ball, three speeds",
            parts: [-5.0, 0.0, 5.0].map(|x| stands(Pack::Wall(15), [x, 0.0, 0.0], 0.0)).into(),
            // An iron ball. The slow one rolls along a ledge: in the air it would come down more
            // than along. (The reference: at 0.7 m/s nothing breaks and it comes back at 0.1 m/s;
            // at 12 and 60 m/s it goes through and leaves at 4.3 and 32.7 m/s.)
            shots: vec![
                Shot { spin: [-0.7 / 0.15, 0.0, 0.0], ..ball(0.15, 100.0, [-5.0, -0.43, 0.95], [0.0, 0.7, 0.0], 0) },
                solid([0.25, 0.4, 0.4], 0.0, [-5.0, -0.5, 0.399], [0.0; 3], 0),
                thrown(0.15, 100.0, [0.0, -0.15, 0.95], [0.0, 12.0], 0.4),
                thrown(0.15, 100.0, [5.0, -0.15, 0.95], [0.0, 60.0], 0.4),
            ],
            seconds: 2.5,
            camera: |t| view([0.0, 0.6, 0.8], 13.0, -1.1 - 0.05 * t, 0.26),
            inside: |_| view([0.0, 0.2, 0.85], 9.5, -1.15, 0.18),
        },
        "house" => Take {
            title: "Wrecking ball into a house",
            parts: vec![stands(Pack::File("house-2story"), [0.0; 3], 0.0)],
            shots: vec![thrown(0.6, 4000.0, [0.0, -4.0, 2.4], [0.0, 18.0], 0.5)],
            seconds: 4.0,
            camera: |t| view([0.0, 0.0, 2.4], 19.0, -0.9 - 0.08 * t, 0.25),
            inside: |_| view([0.0, 0.0, 2.4], 14.0, -1.0, 0.2),
        },
        // A heavy ball rolls down a slope to a wall, touches it and leans: nothing breaks.
        "lean" => Take {
            title: "A ball rolls up and leans",
            parts: vec![stands(Pack::Wall(15), [0.0; 3], 0.0)],
            shots: {
                // Its top runs down to the wall's foot, 6 degrees.
                let (sin, cos) = 6.0f64.to_radians().sin_cos();
                let up = |along: f64, out: f64| [0.0, -along * cos - 0.12 + out * sin, along * sin + out * cos];
                let turn = [-(3.0f64.to_radians().sin()), 0.0, 0.0, 3.0f64.to_radians().cos()];
                let ramp = Shot { mass: 0.0, turn, ..solid([1.0, 1.0, 0.1], 0.0, up(1.0, -0.1), [0.0; 3], 0) };
                vec![ball(0.4, 600.0, up(0.45, 0.401), [0.0; 3], 0), ramp]
            },
            seconds: 6.0,
            camera: |_| view([0.0, 0.0, 0.7], 4.6, -0.75, 0.25),
            inside: |_| view([0.0, 0.0, 0.7], 4.6, -0.75, 0.25),
        },
        // The same car at three speeds into three equal walls.
        "cars" => Take {
            title: "One car, three speeds",
            parts: [(-4.0, 3.0), (0.0, 10.0), (4.0, 25.0)]
                .into_iter()
                .flat_map(|(x, v)| [stands(Pack::Wall(15), [x, 0.0, 0.0], 0.0), drives(Pack::Car, CAR, [x, -0.1, 0.0], NORTH, v, 0.4)])
                .collect(),
            shots: Vec::new(),
            seconds: 2.5,
            camera: |t| view([0.0, -0.5, 0.8], 14.0, -0.95 - 0.05 * t, 0.32),
            inside: |_| view([1.0, -0.8, 0.8], 11.0, -0.95, 0.3),
        },
        // A car alone: standing, sliding, let fall 0.3 m. None of it may break it.
        "car_idle" | "car_slides" | "car_drops" => Take {
            title: "A car alone",
            parts: {
                let (speed, up) = match name {
                    "car_slides" => (15.0, 0.0),
                    "car_drops" => (0.0, 0.3),
                    _ => (0.0, 0.0),
                };
                vec![drives(Pack::Car, CAR, [0.0, 0.0, up], NORTH, speed, 0.4)]
            },
            shots: Vec::new(),
            seconds: 1.0,
            camera: |_| view([0.0, 0.0, 0.8], 10.0, -0.95, 0.3),
            inside: |_| view([0.0, 0.0, 0.8], 10.0, -0.95, 0.3),
        },
        // A car and a bus into a row of shops, at 15 m/s.
        "storefront" => Take {
            title: "A car and a bus into a row of shops",
            parts: {
                use stress_ref::buildings::StorefrontLayout as L;
                let window = |i: usize| {
                    let (_, w) = L::shopfront(i);
                    0.5 * (w.0 + w.1)
                };
                let face = -0.5 * L::DEPTH;
                vec![
                    stands(Pack::Built("rr_storefront_row"), [0.0; 3], 0.0),
                    drives(Pack::Car, CAR, [window(2), face, L::FOOTING_DEPTH + 0.01], NORTH, 15.0, 0.4),
                    drives(Pack::Bus, BUS, [window(4), face, L::FOOTING_DEPTH + 0.01], NORTH, 15.0, 0.6),
                ]
            },
            // The street, level with the footings' tops.
            shots: vec![solid([20.0, 15.0, 0.25], 0.0, [0.0, -19.0, 0.25], [0.0; 3], 0)],
            seconds: 4.0,
            camera: |t| view([3.0, -3.0, 2.6], 25.0 - t, -1.05 - 0.05 * t, 0.22),
            inside: |_| view([2.0, -3.5, 2.0], 12.0, -1.0, 0.2),
        },
        // A car thrown into the upper floor of a house.
        "flying_car" => Take {
            title: "A car flies into the upper floor",
            parts: {
                let (speed, after) = (22.0, 0.5);
                let mut car = drives(Pack::Car, CAR, [0.6, -4.4, 4.6], NORTH, speed, after);
                car.velocity[2] = 0.5 * 9.81 * after;
                vec![stands(Pack::File("house-2story"), [0.0; 3], 0.0), car]
            },
            shots: Vec::new(),
            seconds: 4.0,
            camera: |t| view([0.0, -1.0, 3.4], 21.0, -0.9 - 0.08 * t, 0.22),
            inside: |_| view([0.0, -2.0, 4.6], 14.0, -1.0, 0.2),
        },
        // A 5 t ball through the ground floor of an apartment block.
        "apartment" => Take {
            title: "A wrecking ball into an apartment block",
            parts: vec![stands(Pack::Built("ft_apartment_block"), [0.0; 3], 0.0)],
            shots: vec![thrown(0.6, 5000.0, [3.0, -6.6, 2.4], [0.0, 25.0], 0.4), thrown(0.6, 5000.0, [-9.0, -6.6, 2.4], [0.0, 25.0], 0.9)],
            seconds: 5.0,
            camera: |t| view([0.0, 0.0, 8.0], 44.0, -1.0 - 0.05 * t, 0.2),
            inside: |_| view([1.0, -5.0, 4.0], 22.0, -1.0, 0.15),
        },
        // A brick tower's foot knocked out on one side: it falls on the house beside it.
        "toppled" => Take {
            title: "A tower's foot is shot away: it falls on a house",
            parts: vec![stands(Pack::Built("wy_brick_tower"), [0.0; 3], 0.0), stands(Pack::File("house-1story"), [10.0, 0.0, 0.0], 0.0)],
            shots: (0..6).map(|i| thrown(0.35, 1400.0, [1.6 - 0.1 * (i % 2) as f64, -2.3, 0.8 + 0.5 * (i / 2) as f64], [0.0, 40.0], 0.3 + 0.25 * i as f64)).collect(),
            seconds: 7.0,
            camera: |t| view([4.0, 0.0, 5.0], 34.0, -1.1 - 0.04 * t, 0.2),
            inside: |_| view([0.0, -1.0, 2.0], 12.0, -1.0, 0.15),
        },
        _ => anyhow::bail!("no take {name}: {}", NAMES.join(", ")),
    })
}
