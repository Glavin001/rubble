//! The rally car's colours and what is written on it. All names are made up.

use super::art::Rgb;
use super::paint::{Field, Place};
use crate::kit::rally::kin::{Bands, Kin};
use glam::DVec3;

pub const IVORY: Rgb = [0.74, 0.71, 0.62];
pub const PINE: Rgb = [0.010, 0.095, 0.062];
pub const AMBER: Rgb = [0.86, 0.235, 0.012];
pub const INK: Rgb = [0.012, 0.013, 0.014];
pub const WHITE: Rgb = [0.86, 0.86, 0.84];

fn between(n: DVec3, low: f64, high: f64, rgb: Rgb) -> Field {
    let l = n.length();
    Field { planes: vec![(n / l, low / l), (-n / l, -high / l)], face: None, rgb }
}

/// The bands that go round the tail, each a slab across the whole car, and those round the nose.
fn bands(of: Bands) -> Vec<Field> {
    let foot = between(DVec3::Y, 0.0, 0.352, PINE);
    match of {
        Bands::Round => {}
        Bands::Along => return vec![between(DVec3::Y, 0.600, 0.742, PINE), between(DVec3::Y, 0.555, 0.582, AMBER), foot],
        Bands::Leaning => {
            let tail = DVec3::new(0.0, -0.85, 1.0);
            return vec![between(tail, -9.0, -1.350, PINE), between(tail, -1.310, -1.200, AMBER), between(tail, -1.160, -1.135, PINE), foot];
        }
    }
    let back = DVec3::new(0.0, 0.48, 1.0);
    let nose = DVec3::new(0.0, -1.1, 1.0);
    vec![
        between(back, -9.0, -0.560, PINE),
        between(back, -0.530, -0.430, AMBER),
        between(back, -0.395, -0.370, PINE),
        between(nose, 1.215, 9.0, PINE),
        between(nose, 1.120, 1.190, AMBER),
        // Along the foot of the car.
        foot,
    ]
}

/// What is painted on the panel of this name.
pub fn on(panel: &str, kin: &Kin) -> Vec<Field> {
    let mut all = Vec::new();
    let is = |of: &[&str]| of.iter().any(|p| panel.starts_with(p));
    if !is(&["hood", "trunk_wing"]) {
        all.extend(bands(kin.bands));
    }
    if is(&["hood"]) {
        for s in [-1.0, 1.0] {
            let half = |low: f64, high: f64, rgb| {
                let mut f = between(DVec3::new(-0.62 * s, 0.0, 1.0), low, high, rgb);
                f.planes.push((DVec3::X * s, 0.0));
                f
            };
            all.extend([half(0.0, 0.985, PINE), half(1.005, 1.055, AMBER)]);
        }
        all.extend(Place::above(0.0, 1.605).leaning(0.12).text("RUBBLE", 0.120, 0.21, PINE));
        all.extend(Place::above(0.0, 1.735).text("VEHICLE KIT", 0.026, 0.17, INK));
        for x in [-0.505, 0.505] {
            all.push(Place::above(x, 1.42).bar(0.150, 0.130, WHITE));
            all.extend(Place::above(x, 1.42).text(kin.number, 0.085, 0.20, INK));
        }
    }
    if is(&["roof_panel"]) {
        let p = Place::above(0.0, -0.62);
        all.push(p.bar(0.62, 0.46, WHITE));
        all.extend(p.text(kin.number, 0.34, 0.21, INK));
    }
    for left in [true, false] {
        let at = |z, y| Place::side(left, z, y);
        if is(&["door_front_outer"]) {
            let p = at(0.150, 0.590);
            all.push(p.bar(0.550, 0.375, INK));
            all.push(p.bar(0.535, 0.360, WHITE));
            all.push(at(0.150, 0.742).bar(0.535, 0.056, PINE));
            all.extend(at(0.150, 0.742).text("RUBBLE RALLY", 0.030, 0.19, IVORY));
            all.extend(at(0.150, 0.560).text(kin.number, 0.235, 0.21, INK));
            all.extend(at(0.170, 0.868).leaning(0.12).text("GNEISS", 0.048, 0.20, PINE));
        }
        if is(&["fender"]) {
            all.extend(at(1.275, 0.752).leaning(0.12).text("SCREE", 0.040, 0.21, INK));
            all.extend(at(0.775, 0.520).text("TALUS", 0.022, 0.18, INK));
        }
        if is(&["body_side"]) {
            all.extend(at(-1.235, 0.886).leaning(0.12).text("MORAINE", 0.062, 0.20, IVORY));
            all.extend(at(-1.590, 1.080).leaning(0.12).text("R5", 0.080, 0.20, AMBER));
        }
        if is(&["skirt"]) {
            all.extend(at(0.0, 0.295).leaning(0.12).text("BEDROCK  RUBBLE  BEDROCK", 0.036, 0.20, IVORY));
        }
        if is(&["trunk_wing_c_end"]) {
            all.extend(at(-1.690, 1.545).text(kin.number, 0.120, 0.20, WHITE));
        }
    }
    if is(&["bumper_cover_front"]) {
        all.extend(Place::ahead(0.0, 0.567).text("BEDROCK", 0.038, 0.21, IVORY));
        for x in [-0.66, 0.66] {
            all.extend(Place::ahead(x, 0.553).text("SCREE", 0.026, 0.21, AMBER));
        }
    }
    if is(&["trunk_outer"]) {
        all.extend(Place::behind(0.0, 0.885).leaning(0.12).text("RUBBLE", 0.055, 0.21, IVORY));
        all.push(Place::behind(0.0, 0.770).bar(0.42, 0.105, INK));
        all.push(Place::behind(0.0, 0.770).bar(0.41, 0.095, WHITE));
        all.extend(Place::behind(0.0, 0.770).text(&format!("RBL {:0>3}", kin.number), 0.060, 0.17, INK));
    }
    if is(&["bumper_cover_rear"]) {
        all.extend(Place::behind(0.0, 0.520).text("BEDROCK", 0.040, 0.21, IVORY));
        for x in [-0.62, 0.62] {
            all.extend(Place::behind(x, 0.480).text("TALUS", 0.028, 0.21, AMBER));
        }
    }
    if panel == "trunk_wing_c" {
        all.extend(Place::above(0.0, -1.650).leaning(0.12).text("RUBBLE", 0.120, 0.21, IVORY));
    }
    all
}

/// The colour a panel is before anything is painted on it.
pub fn ground(panel: &str) -> Rgb {
    if panel.starts_with("trunk_wing_c_end") {
        AMBER
    } else if panel.starts_with("trunk_wing") {
        PINE
    } else {
        IVORY
    }
}
