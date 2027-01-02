//! What is on the outside of the body besides its panels: lamps, grille, mirrors, handles, plates, the black
//! edges of the glass, wipers, tail pipe.

use super::{BLACK, BRIGHT, INK, RED};
use crate::kit::sedan::shape::{Body, DOOR, FOOT, FRONT, REAR, TYRE};
use crate::kit::sedan::skin::{up_nose, Skin, BACK, GRILLE, LAMP, LIGHT, MOUTH};
use crate::kit::written::art::{faces, Art, Rgb};
use crate::kit::written::forms::{all, band, block, disc, loft, oval, pipe, smooth, turned};
use crate::kit::written::paint::{Field, Place};
use crate::kit::written::panel::under;
use crate::kit::written::patch::{edge, flip, hem, turned_over, Hole, Patch};
use crate::mesh::Mat;
use glam::DVec3;

const CLEAR: Rgb = [0.92, 0.95, 1.0];
const WHITE: Rgb = [0.80, 0.80, 0.78];
const SIGNAL: Rgb = [0.90, 0.24, 0.010];
const STOP: Rgb = [0.62, 0.006, 0.006];
const FRONT_COVER: &str = "bumper_cover_front_c";
const REAR_COVER: &str = "bumper_cover_rear_c";
const LID: &str = "trunk_outer_c";

/// What of a painted panel is bare black plastic.
pub fn dark(panel: &str) -> Vec<Field> {
    let below = |y: f64| vec![Field { planes: vec![(DVec3::NEG_Y, -y)], face: None, rgb: INK }];
    match panel {
        "bumper_cover_front_c" => below(0.252),
        "bumper_cover_rear_c" => below(0.335),
        n if n.starts_with("skirt") => below(0.232),
        _ => Vec::new(),
    }
}

pub fn add(art: &mut Art, s: &Skin) {
    nose(art, &s.0);
    lamps(art, &s.0);
    glass(art, s);
    tail(art, s);
    sides(art, s);
}

/// The nose's surface, so deep behind it, and which way it faces there.
fn ahead(b: &Body, t: f64, v: f64, deep: f64) -> DVec3 {
    b.front(t, v) - out(t) * deep
}
fn out(t: f64) -> DVec3 {
    DVec3::new(0.30 * t + 0.55 * t.powi(7), 0.0, 1.0).normalize()
}
/// Round a hole, corner to corner, `n` points a side.
fn round(h: Hole, n: u32, at: impl Fn(f64, f64) -> DVec3) -> Vec<DVec3> {
    let c = [(h.u[0], h.v[0]), (h.u[1], h.v[0]), (h.u[1], h.v[1]), (h.u[0], h.v[1]), (h.u[0], h.v[0])];
    let line = c.windows(2).flat_map(|w| (0..n).map(move |k| (w[0], w[1], f64::from(k) / f64::from(n))));
    let mut line: Vec<DVec3> = line.map(|(p, q, t)| at(p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t)).collect();
    line.push(line[0]);
    line
}
/// What closes a hole behind: its bottom, and walls back to it.
fn box_in(b: &Body, h: Hole, deep: f64) -> crate::kit::shape::Tri {
    let floor = Patch::new(&h.u, &h.v, |u, v| ahead(b, u, v, deep)).cut(0.03);
    let wall = |fixed: f64, up: bool| {
        let ends = if up { h.u } else { h.v };
        Patch::new(&ends, &[0.0, 1.0], move |t, d| {
            let (x, y) = if up { (t, fixed) } else { (fixed, t) };
            ahead(b, x, y, deep * d)
        }).cut(0.03)
    };
    let walls = [wall(h.v[0], true), turned_over(&wall(h.v[1], true)), turned_over(&wall(h.u[0], false)), wall(h.u[1], false)];
    all([floor].into_iter().chain(walls))
}

fn nose(art: &mut Art, b: &Body) {
    for (h, deep, blades, half) in [(GRILLE, 0.045, 5, GRILLE.u[1]), (MOUTH, 0.060, 5, 0.425)] {
        art.add(FRONT_COVER, Mat::TrimBlack, BLACK, &box_in(b, h, deep));
        let across = (0..blades).map(|k| {
            let v = h.v[0] + (h.v[1] - h.v[0]) * (f64::from(k) + 0.5) / f64::from(blades);
            let path: Vec<DVec3> = (0..=24).map(|i| ahead(b, half * (f64::from(i) / 12.0 - 1.0), v, 0.016)).collect();
            band(&path, 0.020, 0.006, DVec3::new(0.0, 0.94, 0.34))
        });
        art.add(FRONT_COVER, Mat::TrimBlack, BLACK, &all(across));
    }
    // A bright frame round the grille, and the badge on it.
    art.add(FRONT_COVER, Mat::Chrome, BRIGHT, &pipe(&round(GRILLE, 12, |u, v| ahead(b, u, v, 0.001)), 0.0062, 8));
    let c = ahead(b, 0.0, 0.5 * (GRILLE.v[0] + GRILLE.v[1]), 0.004);
    art.add(FRONT_COVER, Mat::Chrome, BRIGHT, &turned(&[(0.030, 0.0), (0.041, 0.0), (0.042, 0.007), (0.037, 0.011), (0.032, 0.007)], c, DVec3::Z, 40));
    art.add(FRONT_COVER, Mat::Paint, INK, &disc(0.032, 0.006, c, DVec3::Z, 36));
    art.add(FRONT_COVER, Mat::Chrome, BRIGHT, &all([pipe(&[c + DVec3::new(-0.014, -0.022, 0.008), c + DVec3::new(-0.014, 0.022, 0.008)], 0.0030, 8), pipe(&[c + DVec3::new(0.016, -0.022, 0.008), c + DVec3::new(-0.012, 0.0, 0.008), c + DVec3::new(0.016, 0.022, 0.008)], 0.0030, 8)]));
    // Fog lamps at the ends of the mouth.
    for s in [-1.0, 1.0] {
        let c = ahead(b, 0.495 * s, 0.245, 0.030);
        art.add(FRONT_COVER, Mat::TrimBlack, BLACK, &turned(&[(0.0, -0.03), (0.046, -0.03), (0.047, 0.012), (0.040, 0.014), (0.038, 0.0), (0.0, 0.0)], c, out(0.5 * s), 30));
        art.add(FRONT_COVER, Mat::Chrome, [0.9; 3], &turned(&[(0.0, 0.001), (0.018, 0.002), (0.036, 0.011), (0.038, 0.011), (0.038, 0.0005), (0.0, 0.0005)], c, out(0.5 * s), 30));
        art.add(FRONT_COVER, Mat::LampEmissive, CLEAR, &disc(0.010, 0.007, c, out(0.5 * s), 18));
    }
    let at = ahead(b, 0.0, up_nose(0.560), -0.010);
    number(art, FRONT_COVER, Place { at, right: DVec3::X, up: DVec3::Y });
}

/// A number plate on a black holder.
fn number(art: &mut Art, on: &str, p: Place) {
    let face = p.right.cross(p.up).normalize();
    art.add(on, Mat::TrimBlack, BLACK, &block(p.at - face * 0.004, p.right.abs() * 0.262 + p.up.abs() * 0.060 + face.abs() * 0.006, 0.003));
    let mut f = faces(&block(p.at + face * 0.0025, p.right.abs() * 0.252 + p.up.abs() * 0.052 + face.abs() * 0.0025, 0.002), Mat::Paint, WHITE);
    for w in p.text("KIT 2745", 0.066, 0.17, INK) {
        // (a field's own limit keeps it to one side of the car: a plate is where it is)
        f = Field { planes: w.planes.into_iter().take(8).collect(), ..w }.paint(f);
    }
    art.faces(on, "trim", f);
}

/// Each lamp: a dark bowl, two round lights, a line of light under them and one that turns, behind a lens.
fn lamps(art: &mut Art, b: &Body) {
    let lamp = "headlamp_l";
    let h = LAMP;
    let mid = |t: f64, v: f64, deep: f64| ahead(b, h.u[0] + (h.u[1] - h.u[0]) * t, h.v[0] + (h.v[1] - h.v[0]) * v, deep);
    for (t, r) in [(0.20, 0.036), (0.50, 0.037)] {
        let c = mid(t, 0.54, 0.046);
        let d = out(h.u[0] + (h.u[1] - h.u[0]) * t);
        art.pair(lamp, Mat::Chrome, [0.9; 3], &turned(&[(0.0, 0.0), (0.5 * r, 0.002), (0.85 * r, 0.014), (r, 0.030), (r + 0.003, 0.030), (r + 0.003, -0.002), (0.0, -0.002)], c, d, 36));
        art.pair(lamp, Mat::LampEmissive, CLEAR, &turned(&[(0.0, 0.0), (0.58 * r, 0.0), (0.55 * r, 0.012), (0.35 * r, 0.020), (0.0, 0.023)], c, d, 28));
    }
    let strip = |t: [f64; 2], v: f64, r: f64| -> crate::kit::shape::Tri {
        pipe(&(0..=14).map(|k| mid(t[0] + (t[1] - t[0]) * f64::from(k) / 14.0, v, 0.016)).collect::<Vec<_>>(), r, 8)
    };
    art.pair(lamp, Mat::LampEmissive, [1.0, 0.97, 0.90], &strip([0.05, 0.93], 0.10, 0.0045));
    art.pair(lamp, Mat::LampEmissive, SIGNAL, &all((0..3).map(|k| strip([0.72, 0.94], 0.36 + 0.17 * f64::from(k), 0.0070))));
    let lens = Patch::new(&[h.u[0] + 0.004, h.u[1] - 0.003], &[h.v[0] + 0.0025, h.v[1] - 0.0025], |u, v| ahead(b, u, v, 0.0015)).cut(0.02);
    art.pair(lamp, Mat::LampLens, BLACK, &hem(&lens, 0.004));
    art.pair(lamp, Mat::TrimBlack, BLACK, &box_in(b, h, 0.050));
}

fn glass(art: &mut Art, s: &Skin) {
    let b = &s.0;
    let strip = |p: &Patch, wide: [f64; 2]| under(&edge(p, wide, 0.02), 0.0016);
    art.add("cowl_screen_edge", Mat::TrimBlack, BLACK, &strip(&s.screen(), [0.040, 0.050]));
    art.add("header_rear_glass_edge", Mat::TrimBlack, BLACK, &strip(&s.back_glass(), [0.040, 0.040]));
    // The wires that warm the rear window.
    for k in 0..11 {
        let v = 0.12 + 0.072 * f64::from(k);
        let path: Vec<DVec3> = (0..=14).map(|i| b.back(-0.86 + 1.72 * f64::from(i) / 14.0, v) - DVec3::new(0.0, 0.7, -0.5) * 0.004).collect();
        art.add("header_rear_glass_edge", Mat::Paint, [0.10, 0.035, 0.015], &pipe(&path, 0.0008, 4));
    }
    // The dark panel between the bonnet and the screen, and the wipers.
    let scuttle = Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| {
        let x = 0.720 * u;
        let back = b.hood_back(x);
        let front = DVec3::new(x, b.hood_y(x.clamp(-0.70, 0.70), back) - 0.012, back + 0.012);
        let mut p = front.lerp(b.screen(u * 0.99, 0.014), v);
        p.y -= 0.010 * (4.0 * v * (1.0 - v));
        p
    });
    art.add("cowl_scuttle", Mat::TrimBlack, BLACK, &scuttle.cut(0.02));
    let up = DVec3::new(0.0, 0.8, 0.6);
    for (foot, tip) in [(0.50, -0.14), (-0.06, -0.66)] {
        let on = |u: f64, v: f64, h: f64| b.screen(u, v) + up * h;
        let arm = [on(foot, 0.0, 0.016), on(foot + 0.55 * (tip - foot), 0.07, 0.022), on(tip + 0.20, 0.105, 0.015)];
        art.add("cowl_wiper", Mat::TrimBlack, BLACK, &band(&arm, 0.012, 0.006, up));
        let blade: Vec<DVec3> = (0..=12).map(|k| f64::from(k) / 12.0).map(|k| on(tip + 0.44 * k, 0.130 - 0.055 * k, 0.008)).collect();
        art.add("cowl_wiper", Mat::Rubber, BLACK, &band(&blade, 0.009, 0.013, up));
        art.add("cowl_wiper", Mat::TrimBlack, BLACK, &disc(0.013, 0.020, on(foot, 0.0, 0.003), up, 18));
    }
}

fn tail(art: &mut Art, s: &Skin) {
    let b = &s.0;
    let lamp = "tail_lamp_l";
    let h = BACK;
    let away = |u: f64| DVec3::new(0.85 * (1.0 - ((u - h.u[0]) / (h.u[1] - h.u[0])).powi(2)) + 0.15, 0.0, -((u - h.u[0]) / (h.u[1] - h.u[0])).powf(1.2)).normalize();
    let on = |t: f64, v: f64, deep: f64| {
        let u = h.u[0] + (h.u[1] - h.u[0]) * t;
        b.quarter(u, h.v[0] + (h.v[1] - h.v[0]) * v) - away(u) * deep
    };
    // A red lens with brighter lines in it, and a pale and an amber window at its foot.
    let plate = |t: [f64; 2], v: [f64; 2], deep: f64| Patch::new(&t, &v, |t, v| on(t, v, deep)).cut(0.018);
    art.pair(lamp, Mat::LampEmissive, STOP, &hem(&plate([0.008, 0.992], [0.016, 0.984], 0.002), 0.005));
    for v in [0.56, 0.70, 0.84] {
        let line: Vec<DVec3> = (0..=16).map(|k| on(0.06 + 0.88 * f64::from(k) / 16.0, v, 0.001)).collect();
        art.pair(lamp, Mat::LampEmissive, [0.95, 0.030, 0.020], &pipe(&line, 0.0055, 8));
    }
    art.pair(lamp, Mat::LampEmissive, [0.85; 3], &hem(&plate([0.70, 0.96], [0.12, 0.36], -0.001), 0.003));
    art.pair(lamp, Mat::LampEmissive, SIGNAL, &hem(&plate([0.36, 0.67], [0.12, 0.36], -0.001), 0.003));
    // The lid: a bright bar over the plate, the handle under it, a brake light on the shelf inside.
    let at = |u: f64, v: f64, deep: f64| b.lid(u, v) + DVec3::new(0.0, 0.10, -1.0).normalize() * deep;
    let line: Vec<DVec3> = (0..=20).map(|k| at(-0.50 + f64::from(k) / 20.0, 0.800, 0.004)).collect();
    art.add(LID, Mat::Chrome, BRIGHT, &band(&line, 0.018, 0.010, DVec3::Y));
    let plate = at(0.0, 0.895, 0.010);
    number(art, LID, Place { at: plate, right: DVec3::NEG_X, up: DVec3::Y });
    art.add("parcel_shelf_lamp", Mat::LampEmissive, STOP, &block(DVec3::new(0.0, 0.985, -1.700), DVec3::new(0.110, 0.010, 0.012), 0.004));
    // The cover: a black diffuser's ribs, reflectors, the pipe.
    for x in [-0.30, -0.10, 0.10, 0.30] {
        let z = b.rear(x, 0.30).z;
        art.add(REAR_COVER, Mat::TrimBlack, BLACK, &block(DVec3::new(x, 0.298, z - 0.002), DVec3::new(0.005, 0.030, 0.016), 0.003));
    }
    for x in [-0.80, 0.60] {
        let strip = Patch::new(&[x, x + 0.20], &[0.380, 0.410], |x, y| {
            let along = b.rear(-x + 0.01, y) - b.rear(-x - 0.01, y);
            b.rear(-x, y) + DVec3::new(along.z, 0.0, -along.x).normalize() * 0.003
        });
        art.add(REAR_COVER, Mat::LampEmissive, STOP, &hem(&strip.cut(0.018), 0.005));
    }
    let mouth = DVec3::new(-0.480, 0.255, -2.230);
    art.add("rear_panel_exhaust", Mat::Chrome, BRIGHT, &turned(&[(0.031, 0.0), (0.034, 0.0), (0.036, 0.105), (0.033, 0.108), (0.031, 0.102)], mouth, DVec3::NEG_Z, 32));
    let can = |a: DVec3, long: f64, r: f64| loft(&[(0.0, 0.6), (0.02, 1.0), (long - 0.02, 1.0), (long, 0.6)].map(|(z, k)| oval(a - DVec3::Z * z, DVec3::X * r * 1.5 * k, DVec3::Y * r * k, 2.8, 30)));
    art.add("rear_panel_exhaust", Mat::MetalBare, [0.8; 3], &all([can(DVec3::new(-0.440, 0.300, -1.860), 0.34, 0.085), pipe(&smooth(&[[-0.400, 0.300, -1.870], [-0.300, 0.330, -1.620], [-0.260, 0.350, -1.360], [-0.240, 0.300, -1.060]], 8), 0.024, 14)]));
    let run = smooth(&[[0.030, 0.330, 1.120], [0.0, 0.260, 0.980], [0.0, 0.250, 0.800], [0.0, 0.270, 0.300], [0.0, 0.270, -0.700], [-0.120, 0.265, -0.860], [-0.240, 0.290, -1.050]], 10);
    art.add("tunnel_exhaust", Mat::MetalBare, [0.85, 0.80, 0.74], &pipe(&run, 0.027, 16));
    art.add("tunnel_exhaust", Mat::MetalBare, [0.8; 3], &turned(&[(0.0, 0.0), (0.030, 0.0), (0.052, 0.03), (0.052, 0.26), (0.030, 0.29), (0.0, 0.29)], DVec3::new(0.0, 0.262, 0.62), DVec3::NEG_Z, 28));
}

fn sides(art: &mut Art, s: &Skin) {
    let b = &s.0;
    // The screen's pillar and the edge of the roof over the doors, painted.
    let post = Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| b.screen(0.971, v).lerp(b.cabin(0.010, v), u)).cut(0.018);
    let eave = Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| b.roof(0.987, u).lerp(b.cabin(u, 0.984), 1.0 - v)).cut(0.018);
    for m in [&post, &eave] {
        art.pair("roof_rail_l", Mat::Paint, RED, m);
    }
    // Under the panels, where the shut lines and the arches let one see in, it is dark.
    let sill = Patch::new(&[-DOOR[0], 0.90], &[0.0, 1.0], |u, v| b.on_side(FOOT - 0.014 + 0.028 * v, -u) - DVec3::X * 0.014).cut(0.06);
    art.pair("sill_l", Mat::TrimBlack, BLACK, &sill);
    for (end, z, last) in [("F", -0.085, false), ("R", -0.965, true)] {
        let of = |what: &str| format!("{what}_{end}L");
        // The handle: a cup in the door with a bar over it.
        let y = b.belt(z) - 0.100;
        let q = |dz: f64, off: f64| b.on_side(y, z + dz) + DVec3::X * off;
        art.pair(&of("handle"), Mat::TrimBlack, BLACK, &block(q(0.0, 0.0), DVec3::new(0.0025, 0.017, 0.050), 0.002));
        let bar = [q(0.085, 0.002), q(0.066, 0.019), q(0.0, 0.021), q(-0.066, 0.019), q(-0.085, 0.002)];
        let bar = smooth(&bar.map(|p| p.to_array()), 5);
        art.pair(&of("handle"), Mat::Paint, RED, &band(&bar, 0.021, 0.009, DVec3::X));
        // A bright line at the foot of the window, and rubber round the pane.
        let door = if last { s.last_door() } else { s.door() };
        let (a, z) = if last { (0.0, 1.0) } else { (-DOOR[0], -DOOR[1]) };
        let line: Vec<DVec3> = (0..=16).map(|k| (door.at)(a + (z - a) * f64::from(k) / 16.0, 1.0) + DVec3::new(-0.001, 0.004, 0.0)).collect();
        art.pair(&of("door_trim_seal"), Mat::Chrome, BRIGHT, &pipe(&line, 0.0050, 8));
        let (h, f) = (LIGHT, s.door_frame(last));
        let side = |u: [f64; 2], v: [f64; 2]| (0..12).map(move |k| f64::from(k) / 12.0).map(move |t| (u[0] + (u[1] - u[0]) * t, v[0] + (v[1] - v[0]) * t));
        let line: Vec<DVec3> = side([h.u[0]; 2], [0.0, h.v[1]]).chain(side(h.u, [h.v[1]; 2])).chain(side([h.u[1]; 2], [h.v[1], 0.0])).map(|(u, v)| (f.at)(u, v)).collect();
        art.pair(&of("door_trim_frame"), Mat::Rubber, BLACK, &pipe(&line, 0.0045, 6));
    }
    // The mirror: a rounded shell on a foot, with its glass to the driver and a light in its edge.
    let foot = DVec3::new(0.795, 0.965, 0.775);
    let head = DVec3::new(0.945, 1.010, 0.760);
    let ring = |z: f64, s: f64| oval(head + DVec3::new(-0.010 * (1.0 - s), 0.0, z), DVec3::X * 0.096 * s, DVec3::Y * 0.062 * s, 3.2, 30);
    let shell = [(-0.040, 0.97), (-0.032, 1.0), (0.0, 0.99), (0.030, 0.90), (0.056, 0.70), (0.070, 0.42)].map(|(z, s)| ring(z, s));
    art.pair("mirror_L", Mat::Paint, RED, &loft(&shell));
    art.pair("mirror_L", Mat::Chrome, [0.75, 0.80, 0.85], &loft(&[ring(-0.0420, 0.90), ring(-0.0405, 0.90)]));
    art.pair("mirror_L", Mat::LampEmissive, SIGNAL, &block(head + DVec3::new(0.088, 0.004, 0.012), DVec3::new(0.007, 0.006, 0.022), 0.003));
    let stalk = smooth(&[[foot.x - 0.012, foot.y, foot.z], [foot.x + 0.055, foot.y + 0.008, foot.z], [head.x - 0.040, head.y - 0.045, head.z]], 6);
    art.pair("mirror_base_FL", Mat::TrimBlack, BLACK, &band(&stalk, 0.050, 0.026, DVec3::Y));
    // The radio's fin on the roof, and the flap of the filler.
    let fin = [(0.0, 0.030, 0.004), (0.030, 0.026, 0.020), (0.085, 0.019, 0.042), (0.125, 0.010, 0.056), (0.150, 0.005, 0.052)];
    let top = b.roof(0.0, 0.86);
    let fin = fin.map(|(z, w, h)| oval(DVec3::new(0.0, b.roof(0.0, 0.86).y - 0.004 + 0.5 * h, top.z - z), DVec3::X * w, DVec3::Y * (0.5 * h + 0.004), 2.4, 20));
    art.add("roof_panel_c", Mat::Paint, RED, &loft(&fin));
    let c = b.on_side(0.790, -1.560);
    let ring: Vec<DVec3> = (0..=40).map(|k| std::f64::consts::TAU * f64::from(k) / 40.0).map(|a| b.on_side(c.y + 0.074 * a.sin(), c.z + 0.074 * a.cos())).collect();
    art.add("body_side_outer_r", Mat::TrimBlack, BLACK, &flip(&pipe(&ring, 0.0018, 6)));
    // Rolled black lips inside the wheels' openings.
    for (end, axle) in [("front", FRONT), ("rear", REAR)] {
        let line: Vec<DVec3> = (0..=40).map(|k| std::f64::consts::PI * (0.02 + 0.96 * f64::from(k) / 40.0)).map(|a| {
            let (y, z) = (TYRE + 0.378 * a.sin(), axle + 0.378 * a.cos());
            b.on_side(y, z) - DVec3::X * 0.016
        }).collect();
        art.pair(&format!("arch_{end}_l"), Mat::TrimBlack, BLACK, &band(&line, 0.028, 0.004, DVec3::new(0.0, 1.0, 0.0)));
    }
}
