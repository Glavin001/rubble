//! What is under the sedan's skin: the rails, the cell round the cabin, its sheets and the frames bolted
//! below. Each member is a section along a path, of the gauge and grade that such a member has.

use super::shape::{Body, ARCH, DOOR, FRONT, REAR, TYRE};
use crate::curves::smoothstep;
use crate::kit::asm::{Assembly, Piece, Role};
use crate::kit::written::curve::{over, to};
use crate::kit::written::member::{member, Cut, MILD, PILLAR, RAIL};
use crate::kit::written::patch::Patch;
use crate::kit::Material;
use crate::structure::Grade;
use glam::DVec3;

/// Hot pressed steel: what must not fold into the cabin.
pub const HARD: Material = Material::Steel(Grade::Boron);

const UP: DVec3 = DVec3::Y;
const ALONG: DVec3 = DVec3::Z;
const ACROSS: DVec3 = DVec3::X;

/// How high the floor is: flat, with the tunnel for the exhaust along its middle.
pub const FLOOR: f64 = 0.225;
pub fn floor(x: f64) -> f64 {
    FLOOR + 0.160 * (1.0 - smoothstep(0.080, 0.165, x.abs()))
}
/// The floor under the rear seat and the boot.
pub const BOOT: f64 = 0.495;

/// The inside of a wheel's arch: round its opening, a little further out.
pub fn house(axle: f64, t: f64, x: f64, more: f64) -> DVec3 {
    let a = std::f64::consts::PI * (0.02 + 0.96 * t);
    let r = ARCH + 0.012 + more;
    DVec3::new(x, TYRE + r * a.sin(), axle - r * a.cos())
}

fn sheet(name: &str, of: Material, gauge: f64, p: &Patch) -> Piece {
    Piece::sheet(name, Role::Body, of, gauge * 1e-3, p.cut(0.045))
}
fn rod(name: &str, path: &[DVec3], cut: Cut, side: DVec3, of: Material, gauge: f64) -> Piece {
    member(name, Role::Body, path, cut, side, of, gauge * 1e-3)
}
fn bolted(p: Piece) -> Piece {
    Piece { role: Role::Bolted, ..p }
}

pub fn add(a: &mut Assembly, b: &Body) {
    nose(a);
    tail(a, b);
    floors(a);
    cell(a, b);
}

/// Ahead of the cabin. What is to fold folds from the nose back, so each length is stronger than the one
/// ahead of it. To stop 1,450 kg from 56 km/h in 0.6 m takes 290 kN, of which the two rails carry a little
/// over half: 82 kN each, by the section's mean crush force, and the can ahead of it 58. But the stop peaks at
/// some 43 g, 305 kN a side, and behind the engine nothing may fold at that. There the rail drops 20 cm to get
/// under the floor and would bend first: from ahead of the strut's tower it is deeper, and hot pressed.
fn nose(a: &mut Assembly) {
    let front = to(&[[0.471, 0.487, 1.480], [0.472, 0.500, 1.60], [0.475, 0.505, 1.80], [0.475, 0.505, 2.030]]);
    a.add(rod("rail_front_l", &front, Cut::Box(0.080, 0.115), ACROSS, RAIL, 2.05));
    let drop = to(&[[0.471, 0.318, 0.860], [0.470, 0.345, 0.930], [0.470, 0.370, 1.06], [0.470, 0.425, 1.18], [0.470, 0.455, 1.26], [0.470, 0.475, 1.38], [0.471, 0.490, 1.505]]);
    a.add(rod("rail_drop_l", &drop, Cut::Box(0.088, 0.150), ACROSS, HARD, 2.8));
    a.add(rod("toe_cross_member", &over(&[[0.700, 0.480, 0.955], [0.600, 0.480, 0.968], [0.0, 0.480, 0.968]]), Cut::Box(0.070, 0.040), UP, PILLAR, 1.8));
    a.add(rod("crash_can_l", &to(&[[0.475, 0.505, 2.033], [0.475, 0.505, 2.160]]), Cut::Box(0.066, 0.092), ACROSS, RAIL, 1.8));
    a.add(rod("bumper_beam_front", &over(&[[0.56, 0.505, 2.160], [0.475, 0.505, 2.180], [0.25, 0.505, 2.205], [0.0, 0.505, 2.215]]), Cut::Box(0.105, 0.050), UP, PILLAR, 2.2));
    a.add(rod("upper_rail_l", &to(&[[0.680, 0.885, 0.90], [0.675, 0.875, 1.20], [0.665, 0.835, 1.60], [0.645, 0.775, 1.83], [0.612, 0.730, 1.985]]), Cut::Box(0.044, 0.055), ACROSS, RAIL, 1.6));
    a.add(rod("radiator_support", &over(&[[0.600, 0.730, 2.030], [0.45, 0.765, 2.030], [0.0, 0.775, 2.030]]), Cut::Box(0.045, 0.070), UP, MILD, 1.2));
    let sub = over(&[[0.350, 0.225, 1.00], [0.360, 0.225, 1.20], [0.350, 0.225, 1.40], [0.365, 0.235, 1.63], [0.410, 0.255, 1.835]]);
    a.add(bolted(rod("lump_subframe_front", &sub, Cut::Box(0.050, 0.065), UP, RAIL, 2.3)));
    a.add(bolted(rod("lump_subframe_front_tail", &over(&[[0.325, 0.225, 1.14], [0.0, 0.225, 1.14]]), Cut::Box(0.050, 0.060), UP, RAIL, 2.3)));
    a.add(rod("subframe_leg_a_l", &to(&[[0.470, 0.380, 1.16], [0.415, 0.250, 1.16]]), Cut::Box(0.060, 0.045), ALONG, RAIL, 2.0));
    a.add(rod("subframe_leg_b_l", &to(&[[0.475, 0.455, 1.815], [0.440, 0.280, 1.815]]), Cut::Box(0.050, 0.045), ALONG, RAIL, 2.0));
    let line = |p: &[[f64; 3]], t: f64| {
        let k = ((t * (p.len() - 1) as f64) as usize).min(p.len() - 2);
        let f = t * (p.len() - 1) as f64 - k as f64;
        DVec3::from(p[k]).lerp(DVec3::from(p[k + 1]), f)
    };
    let low = [[0.522, 0.440, 0.98], [0.522, 0.520, 1.22], [0.522, 0.550, 1.55], [0.522, 0.555, 1.90]];
    let high = [[0.652, 0.860, 0.98], [0.648, 0.850, 1.22], [0.640, 0.815, 1.58], [0.612, 0.735, 1.90]];
    a.add(sheet("apron_l", MILD, 0.9, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| line(&low, u).lerp(line(&high, u), v))));
    a.add(sheet("strut_tower_l", PILLAR, 2.2, &tower(FRONT, 0.560, 0.845)));
    a.add(sheet("arch_front_l", MILD, 0.7, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| house(FRONT, u, 0.650 + 0.235 * v, 0.006))));
}

/// Behind it. The rear rail climbs 17 cm over the axle, and in a stop the 300 kg behind push along it: at 50 g
/// that is 74 kN a side with 17 cm to bend it by, 12 kN m. Of the rails' steel, 1.7 mm thick, it folded at 9
/// and the tail came in under the cabin. Hot pressed it holds 30, and it climbs as evenly as it can.
fn tail(a: &mut Assembly, b: &Body) {
    let kick = to(&[[0.480, 0.285, -0.42], [0.480, 0.322, -0.70], [0.490, 0.372, -0.88], [0.500, 0.425, -1.06], [0.500, 0.440, -1.36], [0.500, 0.440, -1.580]]);
    a.add(rod("rail_kick_l", &kick, Cut::Box(0.078, 0.110), ACROSS, HARD, 2.2));
    a.add(rod("rail_rear_l", &to(&[[0.500, 0.440, -1.555], [0.500, 0.440, -1.80], [0.500, 0.440, -2.285]]), Cut::Box(0.078, 0.100), ACROSS, RAIL, 1.7));
    a.add(rod("bumper_beam_rear", &over(&[[0.56, 0.455, -2.318], [0.30, 0.455, -2.332], [0.0, 0.455, -2.340]]), Cut::Box(0.100, 0.045), UP, RAIL, 1.8));
    a.add(sheet("rear_floor_c", MILD, 0.8, &Patch::new(&[-0.62, 0.0, 0.62], &[0.0, 1.0], |x, v| DVec3::new(x, BOOT, -0.860 - 1.430 * v))));
    a.add(rod("boot_cross_member", &over(&[[0.455, 0.462, -1.740], [0.0, 0.462, -1.740]]), Cut::Box(0.060, 0.050), ALONG, RAIL, 1.4));
    a.add(rod("seat_cross_member", &over(&[[0.455, 0.462, -1.170], [0.0, 0.462, -1.170]]), Cut::Box(0.060, 0.050), ALONG, RAIL, 1.4));
    a.add(sheet("rear_panel", MILD, 0.9, &Patch::new(&[-0.62, 0.0, 0.62], &[0.0, 0.35, 1.0], |x, v| DVec3::new(-x, 0.395 + 0.250 * v, -2.292))));
    a.add(rod("rear_panel_top", &over(&[[0.620, 0.632, -2.270], [0.0, 0.632, -2.270]]), Cut::Box(0.040, 0.040), UP, MILD, 1.2));
    // From the panel between the lamps round to the quarter, a little inside it.
    a.add(sheet("rear_corner_l", MILD, 0.9, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| {
        let edge = b.quarter(2.02, 0.02 + 0.42 * v) - DVec3::new(0.008, 0.0, 0.0);
        edge.lerp(DVec3::new(0.616, 0.640 + 0.300 * v, -2.286 + 0.050 * v), u)
    })));
    a.add(rod("gutter_l", &[DVec3::new(0.712, 0.975, -1.800), DVec3::new(0.690, 0.978, -2.02), DVec3::new(0.635, 0.962, -2.225)], Cut::Box(0.035, 0.035), ACROSS, MILD, 1.0));
    a.add(sheet("rear_strut_l", PILLAR, 2.0, &tower(REAR, 0.500, 0.800)));
    a.add(sheet("arch_rear_l", MILD, 0.8, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| house(REAR, u, 0.625 + 0.265 * v, 0.004))));
    let sub = over(&[[0.365, 0.240, -1.16], [0.365, 0.240, -1.56]]);
    a.add(bolted(rod("lump_subframe_rear", &sub, Cut::Box(0.045, 0.060), UP, RAIL, 2.2)));
    a.add(bolted(rod("lump_subframe_rear_nose", &over(&[[0.335, 0.240, -1.17], [0.0, 0.240, -1.17]]), Cut::Box(0.045, 0.060), UP, RAIL, 2.2)));
    a.add(rod("subframe_leg_c_l", &to(&[[0.500, 0.385, -1.19], [0.425, 0.265, -1.19]]), Cut::Box(0.050, 0.045), ALONG, RAIL, 2.0));
    a.add(rod("subframe_leg_d_l", &to(&[[0.500, 0.385, -1.54], [0.425, 0.265, -1.54]]), Cut::Box(0.050, 0.045), ALONG, RAIL, 2.0));
    // The shelf behind the seat keeps the two sides apart, and with it the rear window's frame.
    a.add(sheet("parcel_shelf", MILD, 0.8, &Patch::new(&[-0.600, 0.0, 0.600], &[0.0, 1.0], |x, v| DVec3::new(x, 0.945, -1.300 - 0.480 * v))));
    a.add(rod("shelf_front", &over(&[[0.640, 0.925, -1.300], [0.0, 0.925, -1.300]]), Cut::Box(0.045, 0.040), UP, MILD, 1.2));
    a.add(rod("shelf_rear", &over(&[[0.690, 0.975, -1.790], [0.560, 0.985, -1.835], [0.28, 0.995, -1.880], [0.0, 1.000, -1.895]]), Cut::Box(0.045, 0.040), UP, MILD, 1.2));
    a.add(rod("seat_brace_l", &to(&[[0.560, 0.515, -1.255], [0.300, 0.720, -1.280], [0.040, 0.915, -1.300]]), Cut::Box(0.040, 0.025), ALONG, MILD, 1.2));
}

/// The floor holds the cabin square when one rail alone is struck: the sheet carries the shear, and these its
/// edges. The front rail's root goes on under it to the rear rail, a rail lies along the tunnel's foot, and
/// braces are bolted across under the tunnel, or it would open like a hinge.
fn floors(a: &mut Assembly) {
    a.add(rod("rail_root_l", &to(&[[0.470, 0.340, 0.925], [0.472, 0.300, 0.83], [0.476, 0.268, 0.72], [0.480, 0.268, 0.10]]), Cut::Box(0.085, 0.072), ACROSS, PILLAR, 2.0));
    a.add(rod("floor_longeron_l", &to(&[[0.480, 0.252, 0.13], [0.480, 0.252, -0.50]]), Cut::Box(0.074, 0.062), ACROSS, PILLAR, 2.0));
    a.add(rod("torque_box_l", &to(&[[0.515, 0.300, 0.860], [0.710, 0.290, 0.860]]), Cut::Box(0.130, 0.130), UP, PILLAR, 2.0));
    a.add(rod("sill_l", &to(&[[0.775, 0.262, 0.970], [0.775, 0.262, 0.0], [0.775, 0.262, -0.950]]), Cut::Box(0.125, 0.150), ACROSS, PILLAR, 1.6));
    a.add(rod("tunnel_rail_l", &to(&[[0.182, 0.246, 0.960], [0.182, 0.246, -0.850]]), Cut::Box(0.045, 0.040), ACROSS, RAIL, 1.5));
    for (k, z) in [(1, -0.35), (2, 0.15), (3, 0.62)] {
        a.add(rod(&format!("floor_cross_member_{k}_l"), &to(&[[0.204, 0.255, z], [0.708, 0.255, z]]), Cut::Box(0.050, 0.062), UP, PILLAR, 1.4));
        a.add(rod(&format!("tunnel_brace_{k}"), &over(&[[0.182, 0.214, z], [0.0, 0.214, z]]), Cut::Box(0.080, 0.018), UP, RAIL, 1.5));
    }
    a.add(rod("heel_kick_c", &over(&[[0.715, 0.345, -0.825], [0.655, 0.470, -0.838], [0.0, 0.470, -0.838]]), Cut::Box(0.042, 0.042), ALONG, RAIL, 1.3));
    a.add(rod("tunnel_c", &to(&[[0.0, 0.402, -0.79], [0.0, 0.402, 0.885]]), Cut::Box(0.110, 0.028), ACROSS, RAIL, 1.2));
    let across = [-0.708, -0.165, -0.080, 0.080, 0.165, 0.708];
    a.add(sheet("floor", MILD, 0.9, &Patch::new(&across, &[0.0, 1.0], |x, v| DVec3::new(x, floor(x), 0.925 - 1.785 * v))));
    a.add(sheet("firewall", MILD, 0.9, &Patch::new(&across, &[0.0, 1.0], |x, v| {
        let foot = floor(x);
        DVec3::new(x * (1.0 + 0.03 * v), foot + (0.930 - foot) * v, 0.925 + 0.040 * smoothstep(0.0, 0.35, v) * (1.0 - (x / 0.73).powi(4)))
    })));
    a.add(sheet("bulkhead", MILD, 0.8, &Patch::new(&across, &[0.0, 1.0], |x, v| {
        let foot = floor(x);
        DVec3::new(-x, foot + (BOOT - foot) * v, -0.860)
    })));
}

/// The cabin's sides and top.
fn cell(a: &mut Assembly, b: &Body) {
    a.add(rod("hinge_pillar_l", &to(&[[0.785, 0.335, 0.900], [0.785, 0.640, 0.900], [0.750, 0.935, 0.878]]), Cut::Box(0.115, 0.085), ALONG, PILLAR, 1.8));
    a.add(rod("roof_rail_l", &rail(b), Cut::Box(0.052, 0.058), ACROSS, PILLAR, 1.4));
    let post = |v: f64| {
        let z = DOOR[1] - 0.002;
        b.cabin(b.along(z, v), v) - DVec3::new(0.055, 0.0, 0.0)
    };
    let z = post(0.5).z;
    let b_pillar = [DVec3::new(0.785, 0.335, z), DVec3::new(0.790, 0.70, z), DVec3::new(0.768, 0.92, z), post(0.35), post(0.65), post(0.93)];
    a.add(rod("b_pillar_l", &b_pillar, Cut::Box(0.120, 0.055), ALONG, HARD, 1.6));
    // Behind the rear door, along the wheel's arch and up to the roof.
    let high = |v: f64| b.cabin(b.last_frame(v) + 0.045, v) - DVec3::new(0.050, 0.0, 0.0);
    let c_post = [DVec3::new(0.790, 0.320, -0.915), DVec3::new(0.800, 0.540, -0.985), DVec3::new(0.800, 0.760, -1.085), DVec3::new(0.765, 0.930, -1.180), high(0.35), high(0.65), high(0.90)];
    a.add(rod("c_post_l", &c_post, Cut::Box(0.060, 0.045), ALONG, PILLAR, 1.4));
    let bow = |v: f64, down: f64| -> Vec<DVec3> { (0..=8).map(|k| b.roof(0.94 - 0.235 * f64::from(k), v) - UP * down).collect() };
    a.add(rod("header_front", &bow(0.035, 0.022), Cut::Box(0.032, 0.065), UP, RAIL, 1.2));
    a.add(rod("header_rear", &bow(0.955, 0.022), Cut::Box(0.032, 0.060), UP, MILD, 1.2));
    a.add(rod("roof_bow_1", &bow(0.325, 0.016), Cut::Box(0.020, 0.065), UP, RAIL, 1.0));
    a.add(rod("roof_bow_2", &bow(0.650, 0.016), Cut::Box(0.020, 0.055), UP, MILD, 0.9));
    a.add(rod("cowl", &over(&[[0.735, 0.918, 0.880], [0.56, 0.938, 0.965], [0.28, 0.948, 1.030], [0.0, 0.952, 1.050]]), Cut::Box(0.050, 0.065), UP, MILD, 1.2));
    a.add(rod("dash_beam", &over(&[[0.715, 0.800, 0.800], [0.0, 0.800, 0.720]]), Cut::Round(0.060), UP, RAIL, 1.8));
}

/// The dome that a strut's top is bolted in.
fn tower(axle: f64, foot: f64, top: f64) -> Patch<'static> {
    Patch::new(&[0.0, 0.22, 0.78, 1.0], &[0.0, 0.30, 0.94, 1.0], move |u, v| {
        let (x, z) = (0.512 + 0.125 * v, 0.275 * (0.5 - u));
        let side = smoothstep(0.0, 0.22, u) * smoothstep(1.0, 0.78, u) * smoothstep(0.0, 0.30, v);
        DVec3::new(x, foot + (top - foot) * side.max(smoothstep(0.55, 1.0, v)), axle + z)
    })
}

/// Up the screen's pillar, back along the roof's side and down to the deck, a little inside.
fn rail(b: &Body) -> Vec<DVec3> {
    let up = (0..5).map(|k| b.pillar(0.24 * f64::from(k)) - DVec3::new(0.036, 0.018, 0.032));
    let top = (1..8).map(|k| b.eave(0.125 * f64::from(k)) - DVec3::new(0.036, 0.034, 0.0));
    let down = (0..5).map(|k| b.last(1.0 - 0.24 * f64::from(k)) - DVec3::new(0.036, 0.022, -0.042));
    up.chain(top).chain(down).collect()
}
