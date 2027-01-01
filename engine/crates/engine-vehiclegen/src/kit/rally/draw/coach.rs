//! What is on the outside of the body besides its panels: lamps and grille, vents, mirrors, the
//! wing, the black edges of the glass, wipers, flaps and tail pipe.

use super::art::{faces, Art, Face, Rgb};
use super::forms::{all, band, block, disc, loft, oval, pipe, plate, smooth, turned};
use super::livery::{AMBER, INK, IVORY, PINE, WHITE};
use super::paint::Place;
use crate::kit::rally::gear::{wing, PLATE, SPAN};
use crate::kit::rally::patch::{flip, hem, Hole, Patch};
use crate::kit::rally::shape::{Body, AXLE, DOOR};
use crate::kit::rally::skin::{under, up_nose, Skin, BACK, DUCT, GRILLE, LIGHT, SIDE, TUNNEL, VISOR};
use crate::kit::shape::Tri;
use crate::mesh::Mat;
use glam::{DVec2, DVec3};

const GREY: Rgb = [0.55; 3];
const BLACK: Rgb = [1.0; 3];
const CLEAR: Rgb = [0.92, 0.95, 1.0];

/// The edge of a window: the strip between its outline and one a little inside, on the pane.
fn edge(p: &Patch, wide: [f64; 2], step: f64) -> Tri {
    let ends = |m: &[f64]| (m[0], m[m.len() - 1]);
    let ((a, b), (c, d)) = (ends(&p.u), ends(&p.v));
    let (u, v) = ([a + wide[0], b - wide[0]], [c + wide[1], d - wide[1]]);
    Patch { u: vec![a, u[0], u[1], b], v: vec![c, v[0], v[1], d], holes: vec![Hole { u, v }], at: Box::new(|x, y| (p.at)(x, y)) }.cut(step)
}

pub fn add(art: &mut Art, s: &Skin) {
    let b = &s.0;
    nose(art, b);
    glass(art, s);
    tail(art, s);
    bonnet(art, b);
    sides(art, s);
    aero(art, b);
}

fn nose(art: &mut Art, b: &Body) {
    let cover = "bumper_cover_front_c";
    let inside = |u: [f64; 2], v: [f64; 2], deep: f64| {
        let p = Patch::new(&[u[0], u[1]], &[v[0], v[1]], move |u, v| b.front(u, v) - DVec3::new(0.25 * u, 0.0, 1.0).normalize() * deep);
        p.cut(0.02)
    };
    // The band's bottom and its walls.
    let Hole { u, v } = VISOR;
    art.add(cover, Mat::TrimBlack, BLACK, &inside(u, v, 0.060));
    let wall = |fixed: f64, up: bool| {
        let (a, z) = if up { (u[0], u[1]) } else { (v[0], v[1]) };
        Patch::new(&[a, z], &[0.0, 1.0], move |t, d| {
            let (x, y) = if up { (t, fixed) } else { (fixed, t) };
            b.front(x, y) - DVec3::new(0.25 * x, 0.0, 1.0).normalize() * 0.060 * d
        }).cut(0.02)
    };
    art.add(cover, Mat::TrimBlack, BLACK, &all([wall(v[0], true), wall(v[1], true), wall(u[0], false), wall(u[1], false)]));
    // Behind the grille: blades across and posts, following the nose.
    let on = |t: f64, y: f64, deep: f64| {
        let q = b.front(t, up_nose(y));
        q - DVec3::new(0.25 * t, 0.0, 1.0).normalize() * deep
    };
    let heights = |h: Hole| (0.215 + (0.735 - 0.215) * h.v[0] / Body::TURN, 0.215 + (0.735 - 0.215) * h.v[1] / Body::TURN);
    for (h, blades, posts) in [(GRILLE, 7, 13), (DUCT, 5, 4), (Hole { u: [-DUCT.u[1], -DUCT.u[0]], v: DUCT.v }, 5, 4)] {
        let (low, high) = heights(h);
        let mut m = Vec::new();
        for k in 0..blades {
            let y = low + (high - low) * (f64::from(k) + 0.5) / f64::from(blades);
            let path: Vec<DVec3> = (0..=24).map(|i| on(h.u[0] + (h.u[1] - h.u[0]) * f64::from(i) / 24.0, y, 0.016)).collect();
            m.push(band(&path, 0.024, 0.0055, DVec3::new(0.0, 0.94, 0.34)));
        }
        for k in 0..posts {
            let t = h.u[0] + (h.u[1] - h.u[0]) * (f64::from(k) + 0.5) / f64::from(posts);
            m.push(pipe(&[on(t, low, 0.024), on(t, 0.5 * (low + high), 0.024), on(t, high, 0.024)], 0.0036, 6));
        }
        art.add(cover, Mat::TrimBlack, BLACK, &all(m));
        // A bright line round the opening.
        let ring: Vec<DVec3> = [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.75, 0.0), (1.0, 0.0), (1.0, 1.0), (0.75, 1.0), (0.5, 1.0), (0.25, 1.0), (0.0, 1.0), (0.0, 0.0)].iter().map(|&(x, y)| on(h.u[0] + (h.u[1] - h.u[0]) * x, low + (high - low) * y, 0.004)).collect();
        art.add(cover, Mat::TrimBlack, BLACK, &pipe(&ring, 0.005, 8));
    }
    lamps(art, b);
    // Eyes to tow it by, and its splitter's stays.
    let hook = smooth(&[[0.41, 0.470, 1.955], [0.41, 0.462, 2.010], [0.41, 0.425, 2.022], [0.41, 0.395, 2.005], [0.41, 0.392, 1.955]], 6);
    art.add(cover, Mat::Paint, AMBER, &band(&hook, 0.020, 0.005, DVec3::X));
    for x in [-0.52, 0.52] {
        let stay = [DVec3::new(x, 0.300, b.nose(x / 0.93, 0.30).z - 0.002), DVec3::new(x, 0.208, b.nose(x / 0.93, 0.30).z + 0.022)];
        art.add("splitter", Mat::LampEmissive, GREY, &pipe(&stay, 0.0035, 8));
    }
}

/// Two pairs of square lamps at the outside and a round one inside them, all in the black band.
fn lamps(art: &mut Art, b: &Body) {
    let lamp = "headlamp_l";
    let mid = |t: f64, deep: f64| {
        let q = b.front(t, 0.5 * (VISOR.v[0] + VISOR.v[1]));
        q - DVec3::new(0.25 * t, 0.0, 1.0).normalize() * deep
    };
    for t in [0.635, 0.775] {
        let (c, half) = (mid(t, 0.052), DVec3::new(0.040, 0.034, 0.020));
        art.pair(lamp, Mat::TrimBlack, BLACK, &block(c, half, 0.008));
        let bowl = turned(&[(0.0, 0.0), (0.012, 0.001), (0.022, 0.006), (0.030, 0.016), (0.0315, 0.016), (0.0315, -0.002), (0.0, -0.002)], c + DVec3::Z * 0.0205, DVec3::Z, 32);
        art.pair(lamp, Mat::Chrome, [0.95; 3], &bowl);
        art.pair(lamp, Mat::LampEmissive, CLEAR, &turned(&[(0.0, 0.0), (0.014, 0.0), (0.011, 0.008), (0.0, 0.011)], c + DVec3::Z * 0.022, DVec3::Z, 24));
        let f = |s: f64| oval(c + DVec3::Z * (0.040 + 0.0025 * s), DVec3::X * 0.037, DVec3::Y * 0.031, 7.0, 32);
        art.pair(lamp, Mat::LampLens, [1.0; 3], &loft(&[f(0.0), f(1.0)]));
    }
    // A line of light over them that turns down at the end.
    let path: Vec<DVec3> = (0..=14).map(|k| {
        let t = 0.575 + 0.330 * f64::from(k) / 14.0;
        b.front(t, VISOR.v[1] - 0.018 - 0.10 * ((t - 0.84).max(0.0) / 0.065).powi(2)) - DVec3::new(0.25 * t, 0.0, 1.0).normalize() * 0.018
    }).collect();
    art.pair(lamp, Mat::LampEmissive, [1.0, 0.93, 0.80], &pipe(&path, 0.0048, 10));
    // The round one, for the night, in its own ring.
    let c = mid(0.395, 0.030);
    let r = 0.041;
    art.pair(lamp, Mat::TrimBlack, BLACK, &turned(&[(0.0, -0.045), (0.020, -0.045), (r, -0.010), (r + 0.003, 0.006), (r - 0.002, 0.009), (r - 0.003, 0.002), (0.0, -0.030)], c, DVec3::Z, 48));
    art.pair(lamp, Mat::Chrome, [0.95; 3], &turned(&[(0.0, -0.026), (0.016, -0.024), (0.030, -0.014), (r - 0.003, 0.001), (r - 0.002, 0.001), (0.031, -0.017), (0.0, -0.029)], c, DVec3::Z, 48));
    art.pair(lamp, Mat::LampEmissive, [1.0, 0.86, 0.55], &turned(&[(0.0, -0.024), (0.009, -0.024), (0.008, -0.010), (0.0, -0.008)], c, DVec3::Z, 20));
    art.pair(lamp, Mat::LampLens, [1.0, 0.90, 0.60], &turned(&[(0.0, 0.010), (0.022, 0.008), (r - 0.003, 0.003), (r - 0.003, 0.0015), (0.022, 0.0065), (0.0, 0.0085)], c, DVec3::Z, 48));
    for a in [-0.6, 0.0, 0.6] {
        let x = r * f64::sin(a);
        let h = (r * r - x * x).sqrt();
        art.pair(lamp, Mat::TrimBlack, BLACK, &pipe(&[c + DVec3::new(x, -h, 0.013), c + DVec3::new(x, h, 0.013)], 0.0014, 6));
    }
}

fn glass(art: &mut Art, s: &Skin) {
    let b = &s.0;
    let strip = |art: &mut Art, name: &str, p: &Patch, wide: [f64; 2]| {
        let m = under(&edge(p, wide, 0.02), 0.0016);
        art.add(name, Mat::TrimBlack, BLACK, &m);
    };
    strip(art, "cowl_screen_edge", &s.screen(), [0.045, 0.050]);
    strip(art, "trunk_outer_c", &s.back_glass(), [0.050, 0.030]);
    for (name, p, wide) in [("door_trim_edge_FL", s.door_glass(), [0.022, 0.035]), ("quarter_edge_l", s.quarter_glass(), [0.034, 0.026])] {
        art.pair(name, Mat::TrimBlack, BLACK, &under(&edge(&p, wide, 0.02), 0.0016));
    }
    // A band across the top of the screen with the car's name.
    let top = Patch::new(&[-0.940, 0.0, 0.940], &[0.800, 0.955], |u, v| b.screen(u, v)).cut(0.012);
    let mut f = faces(&crate::kit::rally::patch::off(&top, 0.0012), Mat::Paint, PINE);
    for w in Place::ahead(0.0, 1.279).text("RUBBLE", 0.040, 0.21, IVORY) {
        f = w.paint(f);
    }
    art.faces("cowl_screen_band", "trim", f);
    // The dark panel between the bonnet and the screen, with slots, and the wipers.
    let scuttle = Patch::new(&[-1.0, 0.0, 1.0], &[0.0, 1.0], |u, v| {
        let x = 0.655 * u;
        let front = DVec3::new(x, b.hood_y(x.clamp(-0.64, 0.64), b.hood_back(x)) - 0.010, b.hood_back(x) + 0.004);
        let mut p = front.lerp(b.screen(u, 0.012), v);
        p.y -= 0.010 * (4.0 * v * (1.0 - v));
        p
    });
    art.add("cowl_scuttle", Mat::TrimBlack, BLACK, &scuttle.cut(0.015));
    for (foot, tip) in [(0.44, -0.12), (-0.06, -0.58)] {
        let on = |u: f64, v: f64, up: f64| b.screen(u, v) + DVec3::new(0.0, 0.8, 0.6) * up;
        let arm = [on(foot, 0.0, 0.018), on(foot + 0.55 * (tip - foot), 0.10, 0.026), on(tip + 0.18, 0.155, 0.018)];
        art.add("cowl_wiper", Mat::TrimBlack, BLACK, &band(&arm, 0.012, 0.006, DVec3::new(0.0, 0.8, 0.6)));
        let blade: Vec<DVec3> = (0..=12).map(|k| on(tip + 0.40 * f64::from(k) / 12.0, 0.185 - 0.075 * f64::from(k) / 12.0, 0.010)).collect();
        art.add("cowl_wiper", Mat::Rubber, BLACK, &band(&blade, 0.009, 0.014, DVec3::new(0.0, 0.8, 0.6)));
        art.add("cowl_wiper", Mat::TrimBlack, BLACK, &disc(0.013, 0.022, on(foot, 0.0, 0.004), DVec3::new(0.0, 0.8, 0.6), 18));
    }
}

fn tail(art: &mut Art, s: &Skin) {
    let b = &s.0;
    let lamp = "tail_lamp_l";
    let on = |t: f64, y: f64, deep: f64| b.tail(t, y) + DVec3::new(-0.45 * t, 0.0, 1.0).normalize() * deep;
    // Three bars of light in a dark housing, under a clear cover.
    for (k, rgb) in [[0.80, 0.012, 0.010], [0.80, 0.012, 0.010], [0.90, 0.24, 0.010]].into_iter().enumerate() {
        let y = 0.700 + 0.062 * k as f64;
        let path: Vec<DVec3> = (0..=12).map(|i| on(0.640 + 0.245 * f64::from(i) / 12.0, y, -0.004)).collect();
        art.pair(lamp, Mat::LampEmissive, rgb, &band(&path, 0.040, 0.010, DVec3::Y));
    }
    let path: Vec<DVec3> = (0..=8).map(|i| on(0.650 + 0.220 * f64::from(i) / 8.0, 0.876, -0.003)).collect();
    art.pair(lamp, Mat::LampEmissive, [0.95; 3], &band(&path, 0.016, 0.008, DVec3::Y));
    // Under the tail: a floor that rises, with fins, and the pipe through it.
    let cover = "bumper_cover_rear_c";
    let (a, z) = (0.40, [-1.62, -1.955]);
    let rise = |t: f64| 0.215 + 0.135 * t * t;
    let floor = Patch::new(&[-a, 0.0, a], &[0.0, 1.0], |x, v| DVec3::new(x, rise(v), z[0] + (z[1] - z[0]) * v)).cut(0.03);
    art.add(cover, Mat::TrimBlack, BLACK, &floor);
    for k in 0..6 {
        let x = -0.36 + 0.144 * f64::from(k);
        let q = |t: f64, down: f64| DVec2::new(z[0] + (z[1] - z[0]) * t, rise(t) - down);
        let fin = [q(0.05, 0.0), q(0.5, 0.0), q(1.0, 0.0), q(1.0, 0.085), q(0.5, 0.050), q(0.05, 0.012)];
        art.add(cover, Mat::TrimBlack, BLACK, &plate(&fin, DVec3::X * (x - 0.002), DVec3::Z, DVec3::Y, 0.004));
    }
    let y = 0.25 + 0.39 * TUNNEL.v[1];
    let trim: Vec<DVec3> = (0..=20).map(|k| b.tail(TUNNEL.u[0] + (TUNNEL.u[1] - TUNNEL.u[0]) * f64::from(k) / 20.0, y)).collect();
    art.add(cover, Mat::TrimBlack, BLACK, &pipe(&trim, 0.006, 8));
    let mouth = DVec3::new(-0.235, 0.375, -1.900);
    art.add("exhaust", Mat::LampEmissive, [0.50, 0.47, 0.44], &turned(&[(0.040, 0.0), (0.044, 0.0), (0.046, 0.115), (0.042, 0.118), (0.040, 0.112)], mouth, DVec3::NEG_Z, 36));
    let run = smooth(&[[-0.10, 0.360, 1.020], [-0.150, 0.225, 0.860], [-0.205, 0.200, 0.600], [-0.215, 0.200, -0.700], [-0.300, 0.225, -1.000], [-0.350, 0.330, -1.300], [-0.290, 0.370, -1.600], [-0.235, 0.375, -1.905]], 10);
    art.add("exhaust", Mat::MetalBare, [0.85, 0.78, 0.70], &pipe(&run, 0.030, 18));
    let can = |a: DVec3, long: f64, r: f64| turned(&[(0.0, 0.0), (0.6 * r, 0.0), (r, 0.03), (r, long - 0.03), (0.6 * r, long), (0.0, long)], a, DVec3::NEG_Z, 30);
    art.add("exhaust", Mat::MetalBare, [0.8; 3], &all([can(DVec3::new(-0.210, 0.205, 0.50), 0.24, 0.055), can(DVec3::new(-0.262, 0.372, -1.665), 0.20, 0.070)]));
    let hook = smooth(&[[0.47, 0.420, -1.945], [0.47, 0.412, -2.005], [0.47, 0.380, -2.018], [0.47, 0.352, -2.000], [0.47, 0.348, -1.945]], 6);
    art.add(cover, Mat::Paint, AMBER, &band(&hook, 0.020, 0.005, DVec3::X));
    // The hatch: its handle, a brake light and two pins.
    let h = b.hatch(0.0, 0.52);
    art.add("trunk_outer_c", Mat::LampEmissive, [0.80, 0.012, 0.010], &block(b.hatch(0.0, 0.985) + DVec3::new(0.0, 0.012, -0.010), DVec3::new(0.13, 0.007, 0.010), 0.003));
    art.add("trunk_outer_c", Mat::TrimBlack, BLACK, &block(h + DVec3::new(0.0, -0.040, -0.004), DVec3::new(0.090, 0.010, 0.010), 0.004));
    for x in [-0.56, 0.56] {
        pin(art, "trunk_outer_c", b.hatch(x / 0.66, 0.44), DVec3::new(0.0, 0.25, -1.0));
    }
}

/// A pin that keeps a lid shut: a plate, a post through it, a clip on a wire.
fn pin(art: &mut Art, on: &str, at: DVec3, up: DVec3) {
    let up = up.normalize();
    art.add(on, Mat::LampEmissive, GREY, &disc(0.020, 0.0035, at - up * 0.0005, up, 28));
    art.add(on, Mat::LampEmissive, [0.35; 3], &disc(0.0055, 0.018, at, up, 14));
    let side = up.any_orthonormal_vector();
    art.add(on, Mat::Paint, AMBER, &pipe(&[at + up * 0.011 - side * 0.020, at + up * 0.011 + side * 0.024], 0.0028, 8));
}

fn bonnet(art: &mut Art, b: &Body) {
    let hood = "hood_outer_c";
    let on = |x: f64, z: f64, up: f64| DVec3::new(x, b.hood_y(x, z) + up, z);
    // Two vents, each a dark floor with blades that lean back.
    let (x, z) = ([0.130, 0.385], [1.225, 1.430]);
    let bed = Patch::new(&x, &[0.0, 1.0], |x, v| on(x, z[1] + (z[0] - z[1]) * v, 0.0015)).cut(0.02);
    art.faces(hood, "paint", Vec::new());
    for s in [false, true] {
        let to = |m: Tri| if s { flip(&m) } else { m };
        art.add(hood, Mat::TrimBlack, BLACK, &to(bed.clone()));
        let blades = (0..6).map(|k| {
            let z = z[1] - 0.012 - 0.034 * f64::from(k);
            Patch::new(&[x[0] + 0.006, x[1] - 0.006], &[0.0, 0.5, 1.0], move |x, v| on(x, z - 0.030 * v, 0.003 + 0.013 * v.powf(0.7))).cut(0.02)
        });
        art.add(hood, Mat::TrimBlack, BLACK, &to(hem(&all(blades), 0.003)));
        let c = [(x[0], z[0]), (x[1], z[0]), (x[1], z[1]), (x[0], z[1]), (x[0], z[0])];
        let ring: Vec<DVec3> = c.windows(2).flat_map(|w| (0..8).map(move |k| (w[0], w[1], f64::from(k) / 8.0))).map(|(a, c, t)| on(a.0 + (c.0 - a.0) * t, a.1 + (c.1 - a.1) * t, 0.002)).collect();
        let ring: Vec<DVec3> = ring.iter().copied().chain([ring[0]]).collect();
        art.add(hood, Mat::TrimBlack, BLACK, &to(pipe(&ring, 0.0045, 8)));
    }
    for (x, z) in [(0.47, 1.755), (-0.47, 1.755), (0.52, 0.900), (-0.52, 0.900)] {
        pin(art, hood, on(x, z, 0.0), DVec3::new(0.0, 1.0, 0.12));
    }
}

fn sides(art: &mut Art, s: &Skin) {
    let b = &s.0;
    // The screen's pillar and the edge of the roof over the door, painted.
    let post = Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| b.screen(0.971, v).lerp(b.cabin(0.010, v), u)).cut(0.014);
    let eave = Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| b.roof(0.987, u).lerp(b.cabin(u, 0.984), 1.0 - v)).cut(0.014);
    for left in [true, false] {
        let name = if left { "roof_rail_l" } else { "roof_rail_r" };
        for m in [&post, &eave] {
            let m = if left { m.clone() } else { flip(m) };
            let mut f = faces(&m, Mat::Paint, IVORY);
            for w in super::livery::on("roof_rail", art.kin) {
                f = w.paint(f);
            }
            art.faces(name, "trim", f);
        }
    }
    // Under the panels, where the shut lines and the arches let one see in, it is dark.
    let sill = Patch::new(&[-DOOR[0], -DOOR[1]], &[0.0, 1.0], |u, v| b.on_side(0.352 + 0.020 * v, -u) - DVec3::X * 0.014).cut(0.05);
    art.pair("sill_l", Mat::TrimBlack, BLACK, &sill);
    // The handle: a cup in the door with a bar over it.
    let h = b.on_side(0.800, -0.395);
    art.pair("handle_FL", Mat::TrimBlack, BLACK, &block(h, DVec3::new(0.0022, 0.018, 0.055), 0.002));
    let bar = smooth(&[[h.x + 0.001, 0.800, -0.345], [h.x + 0.016, 0.801, -0.362], [h.x + 0.016, 0.801, -0.428], [h.x + 0.001, 0.800, -0.445]], 5);
    art.pair("handle_FL", Mat::Paint, INK, &band(&bar, 0.018, 0.007, DVec3::X));
    // The mirror: a wedge on a stalk, dark behind and with its glass to the driver.
    let foot = b.cabin(0.115, 0.035);
    let head = foot + DVec3::new(0.150, 0.045, -0.006);
    let ring = |z: f64, s: f64| oval(head + DVec3::Z * z, DVec3::X * 0.080 * s, DVec3::Y * 0.050 * s, 4.0, 28);
    let shell = [(-0.030, 0.98), (-0.024, 1.0), (0.000, 1.0), (0.028, 0.90), (0.052, 0.66), (0.062, 0.36)].map(|(z, s)| ring(z, s));
    art.pair("mirror_L", Mat::Paint, PINE, &loft(&shell));
    art.pair("mirror_L", Mat::Chrome, [0.75, 0.80, 0.85], &loft(&[ring(-0.0315, 0.90), ring(-0.0305, 0.90)]));
    art.pair("mirror_L", Mat::Paint, AMBER, &loft(&[ring(-0.022, 1.012), ring(-0.010, 1.012)]));
    let stalk = smooth(&[[foot.x - 0.006, foot.y - 0.010, foot.z], [foot.x + 0.050, foot.y + 0.008, foot.z], [head.x - 0.030, head.y - 0.030, head.z]], 6);
    art.pair("mirror_base_FL", Mat::TrimBlack, BLACK, &band(&stalk, 0.030, 0.014, DVec3::Y));
    // The ends of the door's window and the quarter's, in dark rubber.
    let seal: Vec<DVec3> = (0..=16).map(|k| (s.door().at)(-DOOR[0] + (DOOR[0] - DOOR[1]) * f64::from(k) / 16.0, 1.0) + DVec3::new(-0.004, 0.004, 0.0)).collect();
    art.pair("door_trim_seal_FL", Mat::Rubber, BLACK, &pipe(&seal, 0.0065, 8));
    let h = LIGHT;
    let f = s.door_frame();
    let line: Vec<DVec3> = (0..=10).map(|k| (f.at)(h.u[0], h.v[1] * f64::from(k) / 10.0)).chain((1..=10).map(|k| (f.at)(h.u[0] + (h.u[1] - h.u[0]) * f64::from(k) / 10.0, h.v[1]))).chain((1..=10).map(|k| (f.at)(h.u[1], h.v[1] * (1.0 - f64::from(k) / 10.0)))).collect();
    art.pair("door_trim_frame_FL", Mat::Rubber, BLACK, &pipe(&line, 0.0045, 6));
    let h = SIDE;
    let c = [(h.u[0], h.v[0]), (h.u[1], h.v[0]), (h.u[1], h.v[1]), (h.u[0], h.v[1]), (h.u[0], h.v[0])];
    let line: Vec<DVec3> = c.windows(2).flat_map(|w| (0..8).map(move |k| (w[0], w[1], f64::from(k) / 8.0))).map(|(p, q, t)| b.quarter(p.0 + (q.0 - p.0) * t, p.1 + (q.1 - p.1) * t)).collect();
    let line: Vec<DVec3> = line.iter().copied().chain([line[0]]).collect();
    art.pair("quarter_seal_l", Mat::Rubber, BLACK, &pipe(&line, 0.0050, 6));
    let h = BACK;
    let c = [(h.u[0], h.v[0]), (h.u[1], h.v[0]), (h.u[1], h.v[1]), (h.u[0], h.v[1]), (h.u[0], h.v[0])];
    let line: Vec<DVec3> = c.windows(2).flat_map(|w| (0..12).map(move |k| (w[0], w[1], f64::from(k) / 12.0))).map(|(p, q, t)| b.hatch(-(p.0 + (q.0 - p.0) * t), p.1 + (q.1 - p.1) * t)).collect();
    let line: Vec<DVec3> = line.iter().copied().chain([line[0]]).collect();
    art.add("trunk_outer_c", Mat::Rubber, BLACK, &pipe(&line, 0.0055, 6));
    // Flaps behind the wheels.
    for (end, z) in [("F", AXLE - 0.420), ("R", -AXLE - 0.402)] {
        let m = Patch::new(&[-0.905, -0.660], &[0.0, 1.0], |x, v| DVec3::new(-x, 0.075 + 0.285 * v, z - 0.030 * (1.0 - v).powi(2))).cut(0.03);
        art.pair(&format!("mudflap_{end}L"), Mat::Paint, AMBER, &hem(&m, 0.004));
    }
}

fn aero(art: &mut Art, b: &Body) {
    // The wing's planes with a real section, its end plates and its two posts.
    for (name, upper, thick) in [("trunk_wing_c", false, 0.024), ("trunk_wing_c_upper", true, 0.015)] {
        let ring = |u: f64| -> Vec<DVec3> {
            let half = |under: bool| (0..=14).map(move |k| {
                let t = f64::from(k) / 14.0;
                let v = if under { 1.0 - t } else { t };
                let v = v * v * (3.0 - 2.0 * v);
                let h = thick * 2.6 * (v.sqrt() * 0.60 - 0.60 * v) + 0.002;
                wing(upper, u, v) + DVec3::Y * if under { -h } else { 0.35 * h }
            });
            half(false).chain(half(true)).collect()
        };
        let rings: Vec<Vec<DVec3>> = (0..=48).map(|k| ring(-1.0 + f64::from(k) / 24.0)).collect();
        paint(art, name, &loft(&rings));
    }
    let outline: Vec<DVec2> = PLATE.iter().map(|p| DVec2::new(p[1], p[0])).collect();
    let m = plate(&outline, DVec3::X * (SPAN + 0.005), DVec3::Z, DVec3::Y, 0.005);
    paint(art, "trunk_wing_c_end_l", &m);
    paint(art, "trunk_wing_c_end_r", &flip(&m));
    let splitter = "splitter";
    let lip = |v: f64, y: f64| -> Vec<DVec3> {
        (0..=40).map(|k| {
            let t = -1.0 + f64::from(k) / 20.0;
            let q = b.nose(t * 0.97, 0.215);
            let z = q.z + 0.028 + 0.018 * (1.0 - t * t);
            DVec3::new(q.x * 1.012 * (1.0 - 0.10 * v), y, z + (1.60 - z) * v)
        }).collect()
    };
    let (top, low) = ([lip(0.0, 0.208), lip(1.0, 0.212)], [lip(1.0, 0.200), lip(0.0, 0.196)]);
    let ring = |k: usize| vec![top[0][k], top[1][k], low[0][k], low[1][k]];
    art.add(splitter, Mat::TrimBlack, BLACK, &loft(&(0..=40).map(ring).collect::<Vec<_>>()));
    // The scoop on the roof and a rod for the radio.
    let ring = |z: f64, wide: f64, high: f64| -> Vec<DVec3> {
        let y = b.roof(0.0, 0.0).y + 0.012;
        oval(DVec3::new(0.0, y + 0.5 * high, z), DVec3::X * wide, DVec3::Y * (0.5 * high + 0.012), 3.6, 36)
    };
    let scoop = [(-0.075, 0.150, 0.066), (-0.105, 0.152, 0.068), (-0.190, 0.146, 0.062), (-0.290, 0.126, 0.042), (-0.400, 0.092, 0.014)].map(|(z, w, h)| ring(z, w, h));
    art.add("roof_panel_c", Mat::Paint, PINE, &loft(&scoop));
    art.add("roof_panel_c", Mat::TrimBlack, BLACK, &loft(&[ring(-0.0735, 0.135, 0.050), ring(-0.0745, 0.135, 0.050)]));
    for x in [-0.045, 0.045] {
        let y = b.roof(0.0, 0.0).y + 0.040;
        art.add("roof_panel_c", Mat::Paint, WHITE, &block(DVec3::new(x, y, -0.0730), DVec3::new(0.003, 0.026, 0.0025), 0.001));
    }
    let foot = b.roof(-0.35, 0.88);
    art.add("roof_panel_c", Mat::TrimBlack, BLACK, &all([disc(0.018, 0.014, foot, DVec3::Y, 20), pipe(&[foot, foot + DVec3::new(0.0, 0.18, -0.03), foot + DVec3::new(0.0, 0.36, -0.08)], 0.0022, 8)]));
}

/// A painted panel with what is painted on it.
pub fn paint(art: &mut Art, name: &str, m: &Tri) {
    let mut f: Vec<Face> = faces(m, Mat::Paint, super::livery::ground(name));
    for field in super::livery::on(name, art.kin) {
        f = field.paint(f);
    }
    art.faces(name, "paint", f);
}
