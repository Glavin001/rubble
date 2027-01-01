//! Whole cars, thrown at things.

use crate::barrier;
use crate::car::{
    laden::Load,
    people::Place::{Left, Rear, Right},
};
use crate::record::GROUND;
use crate::shapes::{post, slab, wall};
use crate::tyre::turn;
use engine_crash::{
    model::{Tri, SKIN},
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
    /// The way it looks where it is struck, if its dents are to be measured.
    pub struck: Option<DVec3>,
    /// How the names of the parts begin that they meet, unless that is each other.
    pub barrier: Option<&'static str>,
    /// The body of the cart that it meets, and which way that looks.
    pub cart: Option<(u32, DVec3)>,
    /// Where to look at it from.
    pub view: serde_json::Value,
}

/// One of a crash's cars: its points and bodies in the model, and which way it came from, or is
/// thrown if it stood.
#[derive(Clone, Debug)]
pub struct Car {
    pub points: Range<usize>,
    pub bodies: Range<u32>,
    pub back: DVec3,
    /// How many cars are ahead of it, going the same way.
    pub ahead: u32,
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
/// And its roof.
const ROOF: &str = "roof_panel_c";

/// - `wall`: straight into a rigid wall. At 40 and 56 km/h NHTSA has crashed many cars so.
/// - `offset`: 40 % of the front, on the driver's side, into the crushable block of Euro NCAP's
///   test at 64 km/h.
/// - `rigid`: the same, into a rigid block.
/// - `block`: the same block, but only 0.9 m wide, so that the car can go on past it.
/// - `pole`: carried sideways at 75° into a pole of 254 mm beside the driver's head, as NHTSA
///   does at 32 km/h.
/// - `broadside`: carried straight sideways into the same pole with its middle.
/// - `post`: straight into the same pole with the middle of its nose.
/// - `hammer`: [`HAMMER`] comes straight down on the roof of a car that stands.
/// - `side`: a cart with a crushable face, 27° askew, into the driver's side of a car that
///   stands, as NHTSA does at 62 km/h. `square`: the same, straight.
/// - `corner`: a heavier cart at 15° into 35 % of the front of a car that stands, on the driver's
///   side, as NHTSA does at 90 km/h.
/// - `headon`: two cars head-on. `half`: the same, half of each front beside the other's.
/// - `pile4`, `pile8`: the same, and one or three more behind each that run into the wreck.
pub const NAMES: [&str; 15] = [
    "wall",
    "offset",
    "rigid",
    "block",
    "pole",
    "side",
    "square",
    "corner",
    "headon",
    "half",
    "pile4",
    "pile8",
    "post",
    "hammer",
    "broadside",
];

/// How much room cars leave to the one ahead (m), and how far each is to one side of it (m).
const BEHIND: f64 = 3.0;
const BESIDE: [f64; 4] = [0.0, 0.35, -0.3, 0.45];

/// How far behind the front axle NHTSA's pole struck the two cars most like the Kit's (m), and
/// how thick it is.
const POLE_AT: f64 = 1.113;
const POLE: f64 = 0.254;
/// A hammer's head, a block of solid steel: its size (m) and its weight (kg).
const HAMMER: ([f64; 3], f64) = ([1.0, 0.5, 0.7], 2750.0);
/// How high the eight cells stand that measure what it is pushed with (m), and its top.
const CELLS: [f64; 9] = [0.182, 0.47, 0.698, 0.986, 1.212, 1.641, 1.854, 2.053, 2.2];
/// How wide the cells are that measure what a wall is pushed with (m): 16 beside each other and 8
/// up, the lowest 80 mm up.
const CELL: f64 = 0.125;
/// How far ahead of the middle between its axles the edge of the cart's face meets a car (m),
/// where the axles of the Kit's are, and how far askew the cart goes: 49 CFR 571.214.
const CART_AT: f64 = 0.94;
const AXLES: [f64; 2] = [0.0, -2.79];
const CRAB: f64 = 27.0;

/// What a car carries in each of them (kg). NHTSA's are as heavy as the cars most like the Kit's
/// were: with a man and a small woman beside him or, struck from the side, behind him; two men
/// where a cart meets the front; a small woman alone beside a pole. Elsewhere it is Euro NCAP's,
/// two men and their luggage, on a car of 1456 kg.
pub fn load(name: &str) -> Load {
    const MAN: f64 = 78.0;
    let (riders, all) = match name {
        "wall" => (vec![(MAN, Left), (49.0, Right)], 1663.0),
        "side" | "square" => (vec![(72.4, Left), (44.1, Rear)], 1645.0),
        "pole" => (vec![(44.1, Left)], 1566.0),
        "corner" => (vec![(MAN, Left), (MAN, Right)], 1746.0),
        _ => (vec![(MAN, Left), (MAN, Right)], 1648.0),
    };
    Load { riders, all }
}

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
            ahead: 0,
        });
    };
    let (mut seat, mut barrier, mut struck, mut cart) = (REAR_SEAT, None, None, None);
    let (title, view) = match name {
        "wall" | "post" => {
            come(&mut model, [0.0, -front - APART], 0.0, None);
            let (is, what) = if name == "wall" {
                celled(&mut model);
                ("wall", "Into a rigid wall")
            } else {
                let r = 0.5 * POLE;
                post(&mut model, "pole", DVec3::Z * r, r, &CELLS);
                ("pole", "Nose into a pole")
            };
            barrier = Some(is);
            let view = json!({"yaw": 1.9, "pitch": 0.2, "far": 9.5, "mid": [0.0, 0.6, -1.6]});
            (format!("{what} at {kmh:.0} km/h"), view)
        }
        "offset" => {
            come(&mut model, [0.0, -front - APART], 0.0, None);
            let blocks = barrier::offset();
            let deep: f64 = blocks.iter().map(|b| b.deep).sum();
            // From 40 % of the way in from its left side.
            let x = half - 0.4 * 2.0 * half + blocks[0].wide[1];
            let face = barrier::standing(&blocks);
            model.join(&face.placed(std::f64::consts::PI, [x, 0.0, deep]));
            barrier = Some("barrier");
            let title = format!("40 % of the front into a crushable block at {kmh:.0} km/h");
            let view = json!({"yaw": 0.95, "pitch": 0.35, "far": 10.5, "mid": [0.0, 0.6, -1.0]});
            (title, view)
        }
        "rigid" | "block" => {
            come(&mut model, [0.0, -front - APART], 0.0, None);
            let from = half - 0.4 * 2.0 * half;
            let (wide, deep, what) = match name {
                "rigid" => (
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
        "pole" | "broadside" => {
            let (angle, z) = sideways(name, car);
            let way = DVec3::new(angle.sin(), 0.0, angle.cos());
            come(&mut model, [0.0, 0.0], 0.0, Some(way));
            // Straight ahead of the place on its side.
            let off = 0.5 * POLE + 2.0 * APART;
            let at = DVec3::new(half, 0.0, z) + way * (off / way.x);
            post(&mut model, "pole", at, 0.5 * POLE, &CELLS);
            // It stands on pads that slide, not on the road.
            model.rough.clear();
            (seat, barrier, struck) = (MIDDLE, Some("pole"), Some(DVec3::X));
            let title = format!("Sideways into a pole at {kmh:.0} km/h");
            let view = json!({"yaw": 0.6, "pitch": 0.4, "far": 9.0, "mid": [0.2, 0.6, -1.2]});
            (title, view)
        }
        "hammer" => {
            come(&mut model, [0.0, 0.0], 0.0, Some(DVec3::ZERO));
            cars[0].back = DVec3::Y;
            let t = hammer(&mut model, car, v) / 1e3;
            (seat, barrier) = (MIDDLE, Some("hammer"));
            let view = json!({"yaw": 0.9, "pitch": 0.3, "far": 9.5, "mid": [0.0, 0.8, -1.2]});
            (
                format!("{t:.1} t of steel onto the roof at {kmh:.0} km/h"),
                view,
            )
        }
        "side" | "square" => {
            let (blocks, on) = barrier::side();
            let deep: f64 = blocks.iter().map(|b| b.deep).sum();
            let crab = if name == "side" { CRAB } else { 0.0 };
            let crab = crab.to_radians();
            // It faces the car's left side, and goes that way and towards its rear.
            let way = DVec3::new(-crab.cos(), 0.0, -crab.sin());
            come(&mut model, [0.0, 0.0], 0.0, Some(DVec3::ZERO));
            cars[0].back = way;
            let edge = 0.5 * (AXLES[0] + AXLES[1]) + CART_AT;
            let meets = DVec3::new(half + deep, 0.0, edge - blocks[0].wide[1]);
            let at = meets - way * (APART / crab.cos());
            cart = Some((model.bodies.len() as u32, DVec3::NEG_X));
            let on = barrier::rolling(&blocks, &on, v, crab);
            model.join(&on.placed(-std::f64::consts::FRAC_PI_2, at.into()));
            (seat, barrier, struck) = (MIDDLE, Some("barrier"), Some(DVec3::X));
            let title = format!("A cart into its side at {kmh:.0} km/h");
            let view = json!({"yaw": 0.6, "pitch": 0.4, "far": 10.0, "mid": [0.6, 0.6, -1.2], "follow": true});
            (title, view)
        }
        "corner" => {
            let (blocks, on) = barrier::oblique();
            let deep: f64 = blocks.iter().map(|b| b.deep).sum();
            let wide = blocks[0].wide[1];
            // It comes from ahead and from the car's left.
            let yaw = -165f64.to_radians();
            let way = DVec3::new(yaw.sin(), 0.0, yaw.cos());
            let left = DVec3::Y.cross(way);
            come(&mut model, [0.0, 0.0], 0.0, Some(DVec3::ZERO));
            cars[0].back = way;
            // Its left edge passes the car's nose 35 % of the way in from the car's left.
            let passes = DVec3::new(half - 0.35 * 2.0 * half, 0.0, front);
            let mid = passes - left * wide;
            let first = first_met(car, mid, way, wide);
            let at = mid - way * (first + deep + APART);
            cart = Some((model.bodies.len() as u32, way));
            let on = barrier::rolling(&blocks, &on, v, 0.0);
            model.join(&on.placed(yaw, at.into()));
            (seat, barrier, struck) = (MIDDLE, Some("barrier"), Some(DVec3::Z));
            let title = format!("A cart into its corner at {kmh:.0} km/h");
            let view = json!({"yaw": 0.95, "pitch": 0.4, "far": 12.0, "mid": [0.6, 0.6, 0.6], "follow": true});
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
            let view = json!({"yaw": -1.05, "pitch": 0.24, "far": 12.0, "mid": [0.0, 0.6, 0.0], "follow": true});
            (title, view)
        }
        "pile4" | "pile8" => {
            let long = front - car.points.iter().fold(f64::MAX, |a, p| a.min(p[2]));
            let each = if name == "pile4" { 2 } else { 4 };
            for (k, beside) in BESIDE.iter().enumerate().take(each) {
                let at = 0.5 * APART + front + k as f64 * (long + BEHIND);
                come(&mut model, [-beside, -at], 0.0, None);
                come(&mut model, [half + beside, at], std::f64::consts::PI, None);
            }
            (0..).zip(&mut cars).for_each(|(k, c)| c.ahead = k / 2);
            let title = format!("{} cars at {kmh:.0} km/h", 2 * each);
            let far = 15.0 * each as f64;
            let view = json!({"yaw": -1.05, "pitch": 0.45, "far": far, "mid": [0.45, 0.6, 0.0], "follow": true});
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
        struck,
        barrier,
        cart,
        view,
    }
}

/// How far towards what comes along `way` a car reaches (m from `mid`), within `wide` of its middle.
fn first_met(car: &Model, mid: DVec3, way: DVec3, wide: f64) -> f64 {
    let left = DVec3::Y.cross(way);
    let points = car.points.iter().map(|&p| DVec3::from(p));
    let on_its_way = points.filter(|p| (*p - mid).dot(left).abs() < wide);
    let first = on_its_way.map(|p| (mid - p).dot(way));
    first.fold(f64::MIN, f64::max)
}

/// Which way a car goes that is carried into the pole (rad from straight on), and where along it
/// the pole meets its side (m).
fn sideways(name: &str, car: &Model) -> (f64, f64) {
    if name == "pole" {
        return (75f64.to_radians(), -POLE_AT);
    }
    let along = car.points.iter().map(|p| p[2]);
    let ends = along.fold([f64::MAX, f64::MIN], |e, z| [e[0].min(z), e[1].max(z)]);
    (std::f64::consts::FRAC_PI_2, 0.5 * (ends[0] + ends[1]))
}

/// The wall, with the load cells that it has.
fn celled(m: &mut Model) {
    let cells = |from: f64, n: usize| (0..n).map(move |k| from + CELL * (k as f64 + 0.5));
    let line = |ends: [f64; 2], cells: &mut dyn Iterator<Item = f64>| {
        let all = std::iter::once(ends[0]).chain(cells);
        all.chain([ends[1]]).collect::<Vec<f64>>()
    };
    let across = line([-2.5, 2.5], &mut cells(-1.0, 16));
    let up = line([0.0, 2.0], &mut cells(0.08, 8));
    wall(m, "wall", &across, &up);
    // What its load cells stand on.
    slab(m, "wall_block", [0.0, 1.0, 0.505], [5.0, 2.0, 1.0]);
}

/// Lets the hammer come down at `v` on the middle of a car's roof. How heavy it is (kg).
fn hammer(m: &mut Model, car: &Model, v: f64) -> f64 {
    let (size, kg) = HAMMER;
    // Without a roof to go by, on the middle of the car.
    let roof = car.parts.iter().position(|p| p == ROOF);
    let on = |t: &&Tri| roof.is_none_or(|r| t.part as usize == r);
    let over = car.tris.iter().filter(on);
    let over = over.flat_map(|t| t.v.map(|i| car.points[i as usize][2]));
    let ends = over.fold([f64::MAX, f64::MIN], |e, z| [e[0].min(z), e[1].max(z)]);
    let z = 0.5 * (ends[0] + ends[1]);
    // From just over the highest surface that is under it, if only in part.
    let under = |t: &&Tri| {
        let p = t.v.map(|i| car.points[i as usize]);
        let meets = |k: usize, at: f64, half: f64| {
            p.iter().any(|p| p[k] > at - half) && p.iter().any(|p| p[k] < at + half)
        };
        meets(0, 0.0, 0.5 * size[0]) && meets(2, z, 0.5 * size[2])
    };
    let high = car.tris.iter().filter(under);
    let high = high.flat_map(|t| t.v.map(|i| car.points[i as usize][1]));
    let high = high.fold(0.0, f64::max);
    let part = m.part("hammer");
    let steel = m.material(engine_crash::Material::mild());
    let (b, _) = m.block([0.0, high + APART + 0.5 * size[1], z], size, kg, 1e-3, part);
    let head = &mut m.bodies[b as usize];
    (head.velocity, head.metal) = ([0.0, -v, 0.0], Some(steel));
    kg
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
        let up = m.bodies[w as usize].at[1];
        turn(m, w, DVec3::X * (v / up));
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
            let of = |s: &Sim, b: u32| {
                let f = &s.frames.all[s.frames.parts[b as usize].frame as usize];
                (f.v, f.spin)
            };
            let hit = set.cars[0].bodies.start;
            let was = of(&s, hit).0;
            while (of(&s, hit).0 - was).length() < 0.2 && s.time < 0.02 {
                s.step(dt);
            }
            assert!(s.time < 0.02, "{name}: nothing met");
            let (push, turn) = (of(&s, hit).0 - was, of(&s, hit).1.y);
            match name {
                "hammer" => assert!(push.y < -0.9 * push.length(), "{push}"),
                // A round pole's edge on a flat nose.
                "post" => assert!(turn.abs() < 1e-3, "{turn}"),
                "wall" | "headon" => assert!(turn.abs() < 1e-6, "{name}: {turn}"),
                // It is met on its left, by something that goes aft too if it is askew.
                "side" => assert!(push.x < 5.0 * push.z && push.z < -0.05 * push.length()),
                "square" => assert!(push.x < -20.0 * push.z.abs(), "{push}"),
                // The pole meets it ahead of its middle, which this one has further back than a
                // car, and turns it away.
                "pole" => assert!(turn < 0.0, "{turn}"),
                "broadside" => assert!(push.x < -0.9 * push.length(), "{push}"),
                // What meets its front on the left turns its nose there.
                _ => assert!(turn > 0.0 && push.z < 0.0, "{name}: {turn}, {push}"),
            }
        }
    }
}
