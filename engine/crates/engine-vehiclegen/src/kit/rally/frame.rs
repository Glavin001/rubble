//! What is under the rally car's skin: the rails, the cell, its sheets and the cage. Each member is
//! a section along a path, of the gauge and grade that such a member has.

use super::patch::Patch;
use super::shape::{bend, Body, AXLE, DOOR, TYRE};
use super::skin::ALU;
use crate::curves::smoothstep;
use crate::kit::asm::{Assembly, Piece, Role, Swept};
use crate::kit::{prim, Material};
use crate::structure::Grade;
use glam::DVec3;

pub const RAIL: Material = Material::Steel(Grade::Hsla);
pub const PILLAR: Material = Material::Steel(Grade::Dp600);
pub const MILD: Material = Material::Steel(Grade::Mild);
/// Cold drawn seamless tube of carbon steel, as motor sport's rules ask for a cage.
pub const TUBE: Material = Material::Metal { density: 7850.0, e_pa: 210e9, yield_pa: 235e6, flow_pa: 330e6 };

const UP: DVec3 = DVec3::Y;
const ALONG: DVec3 = DVec3::Z;
const ACROSS: DVec3 = DVec3::X;

/// A section: so wide along the member's side, so deep square to that; or a tube.
#[derive(Clone, Copy)]
pub enum Cut {
    Box(f64, f64),
    Round(f64),
}

impl Cut {
    fn ring(self) -> Vec<[f64; 2]> {
        match self {
            Cut::Box(w, d) => prim::rect(w, d),
            Cut::Round(d) => (0..8)
                .map(|k| (f64::from(k) + 0.5) * std::f64::consts::FRAC_PI_4)
                .map(|a| [0.5 * d * a.cos(), 0.5 * d * a.sin()])
                .collect(),
        }
    }
}

/// A member through `path`, with a station at least every 8 cm.
pub fn member(name: &str, role: Role, path: &[DVec3], cut: Cut, side: DVec3, of: Material, gauge: f64) -> Piece {
    let mut all = vec![path[0]];
    for w in path.windows(2) {
        let n = (w[0].distance(w[1]) / 0.08).ceil().max(1.0) as usize;
        all.extend((1..=n).map(|k| w[0] + (w[1] - w[0]) * (k as f64 / n as f64)));
    }
    let st = prim::stations(&all, side, |_, _| cut.ring());
    let mesh = prim::sweep(&st, true).expect("a path has two points");
    let mut p = Piece::sheet(name, role, of, gauge, mesh);
    p.swept = Some(Swept { stations: st, closed: true, sheets: 1.0 });
    p
}

fn to(p: &[[f64; 3]]) -> Vec<DVec3> {
    p.iter().map(|&p| p.into()).collect()
}
/// From the left through the middle to the right.
fn over(half: &[[f64; 3]]) -> Vec<DVec3> {
    let left = to(half);
    let right = left.iter().rev().filter(|p| p.x > 1e-9).map(|p| DVec3::new(-p.x, p.y, p.z));
    left.iter().copied().chain(right).collect()
}

/// How high the floor is: flat, with the tunnel for the gears and the shaft along its middle.
pub const FLOOR: f64 = 0.235;
pub fn floor(x: f64) -> f64 {
    FLOOR + 0.180 * (1.0 - smoothstep(0.085, 0.165, x.abs()))
}

/// The inside of a wheel's arch: its opening's own shape, a little further out.
pub fn house(axle: f64, t: f64, x: f64, more: f64) -> DVec3 {
    let a = std::f64::consts::PI * (0.03 + 0.94 * t);
    let (c, s) = (a.cos(), a.sin());
    let r = (c.abs().powf(2.7) + s.abs().powf(2.7)).powf(-1.0 / 2.7);
    DVec3::new(x, TYRE + (0.392 + more) * r * s, axle - (0.405 + more) * r * c)
}

pub const STEP: f64 = 0.045;

fn sheet(name: &str, of: Material, gauge: f64, p: &Patch) -> Piece {
    Piece::sheet(name, Role::Body, of, gauge, p.cut(STEP))
}

pub fn add(a: &mut Assembly, b: &Body) {
    let body = Role::Body;
    let bolted = Role::Bolted;
    let rod = |name: &str, role, path: &[DVec3], cut, side, of, mm: f64| member(name, role, path, cut, side, of, mm * 1e-3);
    // ---- Ahead of the cell.
    // What is to fold folds from the nose back, so each length is stronger than the one ahead of it.
    // To stop 1,230 kg from 56 km/h in 0.6 m takes 250 kN, of which the two rails carry a little over
    // half: 70 kN each, by the section's mean crush force; the can ahead of it 48, its root 157. The root
    // drops 20 cm to get under the floor and would bend there first: it is deeper, and the cage's two
    // tubes go past it.
    let front = to(&[[0.452, 0.455, 1.15], [0.452, 0.480, 1.27], [0.455, 0.515, 1.50], [0.455, 0.550, 1.65], [0.455, 0.550, 1.735]]);
    a.add(rod("rail_front_l", body, &front, Cut::Box(0.077, 0.110), ACROSS, RAIL, 1.9));
    let drop = to(&[[0.455, 0.365, 0.79], [0.455, 0.380, 0.95], [0.452, 0.443, 1.10], [0.452, 0.459, 1.17]]);
    a.add(rod("rail_drop_l", body, &drop, Cut::Box(0.085, 0.145), ACROSS, RAIL, 3.0));
    a.add(rod("toe_cross_member", body, &over(&[[0.665, 0.500, 0.835], [0.600, 0.500, 0.845], [0.0, 0.500, 0.845]]), Cut::Box(0.070, 0.040), UP, RAIL, 1.8));
    a.add(rod("crash_can_l", body, &to(&[[0.455, 0.550, 1.738], [0.455, 0.550, 1.868]]), Cut::Box(0.065, 0.090), ACROSS, RAIL, 1.6));
    a.add(rod("bumper_beam_front", body, &over(&[[0.53, 0.550, 1.885], [0.30, 0.550, 1.908], [0.0, 0.550, 1.922]]), Cut::Box(0.100, 0.050), UP, PILLAR, 2.2));
    a.add(rod("upper_rail_l", body, &to(&[[0.602, 0.812, 0.80], [0.602, 0.800, 1.10], [0.597, 0.770, 1.50], [0.592, 0.722, 1.65], [0.585, 0.680, 1.76]]), Cut::Box(0.042, 0.050), ACROSS, RAIL, 1.8));
    a.add(rod("radiator_support", body, &over(&[[0.58, 0.690, 1.80], [0.0, 0.690, 1.80]]), Cut::Box(0.040, 0.070), UP, MILD, 1.2));
    let nose = over(&[[0.34, 0.230, 0.95], [0.345, 0.230, 1.10], [0.335, 0.230, 1.27], [0.350, 0.235, 1.50], [0.390, 0.255, 1.69]]);
    a.add(rod("lump_subframe_front", bolted, &nose, Cut::Box(0.045, 0.065), UP, RAIL, 2.3));
    a.add(rod("lump_subframe_front_tail", bolted, &over(&[[0.310, 0.230, 1.08], [0.0, 0.230, 1.08]]), Cut::Box(0.045, 0.055), UP, RAIL, 2.3));
    a.add(rod("subframe_leg_a_l", body, &to(&[[0.455, 0.400, 1.10], [0.400, 0.255, 1.10]]), Cut::Box(0.060, 0.045), ALONG, RAIL, 2.0));
    a.add(rod("subframe_leg_b_l", body, &to(&[[0.455, 0.500, 1.685], [0.425, 0.275, 1.685]]), Cut::Box(0.050, 0.045), ALONG, RAIL, 2.0));
    let line = |p: &[[f64; 3]], t: f64| {
        let k = ((t * (p.len() - 1) as f64) as usize).min(p.len() - 2);
        let f = t * (p.len() - 1) as f64 - k as f64;
        DVec3::from(p[k]).lerp(DVec3::from(p[k + 1]), f)
    };
    let low = [[0.500, 0.455, 0.85], [0.500, 0.540, 1.12], [0.500, 0.560, 1.40], [0.500, 0.600, 1.67]];
    let high = [[0.580, 0.785, 0.85], [0.580, 0.778, 1.12], [0.576, 0.752, 1.45], [0.571, 0.700, 1.67]];
    a.add(sheet("apron_l", MILD, 1.0e-3, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| line(&low, u).lerp(line(&high, u), v))));
    a.add(sheet("strut_tower_l", PILLAR, 2.5e-3, &tower(1.275, 0.575)));
    a.add(rod("strut_brace", bolted, &over(&[[0.54, 0.802, 1.275], [0.44, 0.818, 1.275], [0.0, 0.818, 1.275]]), Cut::Round(0.032), UP, ALU, 2.5));
    a.add(sheet("arch_front_l", MILD, 0.8e-3, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| house(AXLE, u, 0.625 + 0.270 * v, 0.014))));
    a.add(Piece { role: bolted, ..sheet("skid_plate", ALU, 4.0e-3, &Patch::new(&[-0.36, 0.0, 0.36], &[0.0, 1.0], |x, v| DVec3::new(x, 0.188, 1.70 - 0.78 * v))) });
    // ---- Behind it.
    a.add(rod("rail_rear_l", body, &to(&[[0.457, 0.290, -0.42], [0.457, 0.292, -0.68], [0.455, 0.340, -0.84], [0.455, 0.410, -1.00], [0.452, 0.466, -1.27], [0.455, 0.466, -1.60], [0.455, 0.466, -1.835]]), Cut::Box(0.075, 0.100), ACROSS, RAIL, 1.6));
    a.add(rod("bumper_beam_rear", body, &over(&[[0.53, 0.480, -1.868], [0.0, 0.480, -1.888]]), Cut::Box(0.100, 0.040), UP, RAIL, 1.6));
    a.add(sheet("rear_floor_c", MILD, 0.8e-3, &Patch::new(&[-0.60, 0.0, 0.60], &[0.0, 1.0], |x, v| DVec3::new(x, 0.522, -0.868 - 0.972 * v))));
    a.add(sheet("rear_panel", MILD, 0.9e-3, &Patch::new(&[-0.60, 0.0, 0.60], &[0.0, 0.3, 1.0], |x, v| DVec3::new(-x, 0.430 + 0.300 * v, -1.843))));
    a.add(rod("rear_panel_top", body, &over(&[[0.600, 0.712, -1.823], [0.0, 0.712, -1.823]]), Cut::Box(0.035, 0.035), UP, MILD, 1.2));
    a.add(sheet("rear_corner_l", MILD, 0.9e-3, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| {
        let edge = b.quarter(1.0, 0.03 + 0.46 * v) - DVec3::new(0.006, 0.0, 0.0);
        edge.lerp(DVec3::new(0.596, 0.655 + 0.070 * v, -1.838), u)
    })));
    a.add(sheet("rear_strut_l", PILLAR, 2.5e-3, &tower(-1.275, 0.530)));
    a.add(sheet("arch_rear_l", MILD, 0.8e-3, &Patch::new(&[0.0, 1.0], &[0.0, 1.0], |u, v| house(-AXLE, u, 0.602 + 0.300 * v, 0.010))));
    a.add(rod("lump_subframe_rear", bolted, &over(&[[0.335, 0.230, -1.07], [0.335, 0.230, -1.47]]), Cut::Box(0.045, 0.055), UP, RAIL, 2.3));
    a.add(rod("lump_subframe_rear_nose", bolted, &over(&[[0.305, 0.230, -1.08], [0.0, 0.230, -1.08]]), Cut::Box(0.045, 0.055), UP, RAIL, 2.3));
    a.add(rod("subframe_leg_c_l", body, &to(&[[0.455, 0.405, -1.10], [0.400, 0.255, -1.10]]), Cut::Box(0.050, 0.045), ALONG, RAIL, 2.0));
    a.add(rod("subframe_leg_d_l", body, &to(&[[0.455, 0.420, -1.45], [0.400, 0.255, -1.45]]), Cut::Box(0.050, 0.045), ALONG, RAIL, 2.0));
    // ---- The cell. A rail goes on under the floor, and a box ties its root to the sill.
    a.add(rod("rail_root_l", body, &to(&[[0.455, 0.360, 0.785], [0.456, 0.315, 0.70], [0.457, 0.282, 0.60], [0.457, 0.282, 0.08]]), Cut::Box(0.080, 0.070), ACROSS, RAIL, 2.0));
    a.add(rod("torque_box_l", body, &to(&[[0.497, 0.310, 0.735], [0.668, 0.300, 0.735]]), Cut::Box(0.120, 0.130), UP, RAIL, 2.2));
    a.add(rod("sill_l", body, &to(&[[0.735, 0.278, 0.83], [0.735, 0.278, 0.0], [0.735, 0.278, -0.86]]), Cut::Box(0.125, 0.145), ACROSS, RAIL, 1.6));
    a.add(rod("hinge_pillar_l", body, &to(&[[0.735, 0.345, 0.755], [0.735, 0.620, 0.755], [0.708, 0.918, 0.733]]), Cut::Box(0.130, 0.085), ALONG, PILLAR, 1.6));
    a.add(rod("roof_rail_l", body, &rail(b), Cut::Box(0.050, 0.055), ACROSS, PILLAR, 1.5));
    let post = |v: f64| {
        let z = DOOR[1] - 0.016;
        b.cabin(b.along(z, v), v) - DVec3::new(0.052, 0.0, 0.0)
    };
    let z = post(0.5).z;
    let b_pillar = [DVec3::new(0.728, 0.345, z), DVec3::new(0.734, 0.70, z), DVec3::new(0.725, 0.92, z), post(0.35), post(0.65), post(0.93)];
    a.add(rod("b_pillar_l", body, &b_pillar, Cut::Box(0.115, 0.055), ALONG, PILLAR, 1.6));
    let bow = |v: f64, down: f64| -> Vec<DVec3> { (0..=8).map(|k| b.roof(0.94 - 0.235 * f64::from(k), v) - UP * down).collect() };
    a.add(rod("header_front", body, &bow(0.035, 0.020), Cut::Box(0.030, 0.060), UP, MILD, 1.2));
    a.add(rod("header_rear", body, &bow(0.955, 0.020), Cut::Box(0.030, 0.050), UP, MILD, 1.2));
    a.add(rod("cowl", body, &over(&[[0.695, 0.900, 0.70], [0.50, 0.917, 0.755], [0.25, 0.928, 0.790], [0.0, 0.932, 0.800]]), Cut::Box(0.050, 0.060), UP, MILD, 1.2));
    for (k, z) in [(1, -0.50), (2, -0.05)] {
        a.add(rod(&format!("floor_cross_member_{k}_l"), body, &to(&[[0.200, 0.262, z], [0.668, 0.262, z]]), Cut::Box(0.045, 0.060), UP, RAIL, 1.4));
    }
    // The floor holds the cell square when one rail alone is struck: the sheet carries the shear, and these
    // its edges. A longeron joins the front rail's root to the rear rail, a rail lies along the tunnel's foot,
    // and braces are bolted across under the tunnel, or it would open like a hinge.
    a.add(rod("floor_longeron_l", body, &to(&[[0.457, 0.262, 0.11], [0.457, 0.262, -0.45]]), Cut::Box(0.070, 0.050), ACROSS, RAIL, 1.6));
    a.add(rod("tunnel_rail_l", body, &to(&[[0.180, 0.256, 0.785], [0.180, 0.256, -0.862]]), Cut::Box(0.045, 0.040), ACROSS, RAIL, 1.5));
    for (k, z) in [(1, -0.50), (2, -0.05), (3, 0.50)] {
        a.add(rod(&format!("tunnel_brace_{k}"), body, &over(&[[0.180, 0.226, z], [0.0, 0.226, z]]), Cut::Box(0.080, 0.018), UP, RAIL, 1.5));
    }
    a.add(rod("floor_cross_member_3_l", body, &to(&[[0.200, 0.262, 0.50], [0.668, 0.262, 0.50]]), Cut::Box(0.045, 0.040), UP, RAIL, 1.4));
    a.add(rod("heel_kick_c", body, &over(&[[0.690, 0.365, -0.835], [0.640, 0.496, -0.845], [0.0, 0.496, -0.845]]), Cut::Box(0.040, 0.040), ALONG, MILD, 1.2));
    a.add(rod("tunnel_c", body, &to(&[[0.0, 0.432, -0.80], [0.0, 0.432, 0.755]]), Cut::Box(0.110, 0.028), ACROSS, RAIL, 1.2));
    a.add(sheet("floor", MILD, 1.0e-3, &Patch::new(&[-0.668, -0.165, -0.085, 0.085, 0.165, 0.668], &[0.0, 1.0], |x, v| DVec3::new(x, floor(x), 0.795 - 1.660 * v))));
    a.add(sheet("firewall", MILD, 1.0e-3, &Patch::new(&[-0.690, -0.165, -0.085, 0.085, 0.165, 0.690], &[0.0, 1.0], |x, v| {
        let foot = floor(x);
        DVec3::new(x, foot + (0.905 - foot) * v, 0.795 + 0.030 * smoothstep(0.0, 0.35, v) * (1.0 - (x / 0.69).powi(4)))
    })));
    a.add(sheet("bulkhead", MILD, 0.8e-3, &Patch::new(&[-0.668, -0.165, -0.085, 0.085, 0.165, 0.668], &[0.0, 1.0], |x, v| {
        let foot = floor(x);
        DVec3::new(-x, foot + (0.522 - foot) * v, -0.868)
    })));
    cage(a);
}

/// The dome that a strut's top is bolted in.
fn tower(axle: f64, foot: f64) -> Patch<'static> {
    Patch::new(&[0.0, 0.22, 0.78, 1.0], &[0.0, 0.30, 0.94, 1.0], move |u, v| {
        let (x, z) = (0.488 + 0.128 * v, 0.265 * (0.5 - u));
        let side = smoothstep(0.0, 0.22, u) * smoothstep(1.0, 0.78, u) * smoothstep(0.0, 0.30, v);
        DVec3::new(x, foot + (0.780 - foot) * side.max(smoothstep(0.55, 1.0, v)), axle + z)
    })
}

/// Up the screen's pillar, back along the roof's side and down to the tail, a little inside.
fn rail(b: &Body) -> Vec<DVec3> {
    let up = (0..5).map(|k| b.pillar(0.24 * f64::from(k)) - DVec3::new(0.034, 0.018, 0.030));
    let top = (1..8).map(|k| b.eave(0.125 * f64::from(k)) - DVec3::new(0.034, 0.032, 0.0));
    let down = (0..4).map(|k| b.last(1.0 - 0.27 * f64::from(k)) - DVec3::new(0.034, 0.020, -0.040));
    up.chain(top).chain(down).collect()
}

/// The cage: a main hoop of 45 mm tube and the rest of 38 mm, with walls of 2.5 mm.
fn cage(a: &mut Assembly) {
    let mut tube = |name: &str, path: &[DVec3], d: f64, side: DVec3| {
        a.add(member(name, Role::Body, path, Cut::Round(d), side, TUBE, 2.5e-3));
    };
    let hoop = [[0.620, 0.262, -0.65], [0.652, 0.340, -0.65], [0.672, 0.600, -0.65], [0.668, 0.860, -0.65], [0.638, 1.020, -0.65], [0.588, 1.170, -0.65], [0.505, 1.308, -0.65], [0.0, 1.330, -0.65]];
    tube("cage_hoop", &over(&hoop), 0.045, ALONG);
    let leg = [[0.655, 0.262, 0.600], [0.655, 0.700, 0.575], [0.645, 0.860, 0.550], [0.622, 0.965, 0.485], [0.575, 1.140, 0.250], [0.530, 1.285, -0.010], [0.515, 1.312, -0.150], [0.506, 1.314, -0.630]];
    tube("cage_leg_l", &to(&leg), 0.038, ACROSS);
    tube("cage_door_a_l", &to(&[[0.662, 0.350, -0.625], [0.698, 0.560, 0.0], [0.660, 0.780, 0.560]]), 0.038, ACROSS);
    tube("cage_door_b_l", &to(&[[0.672, 0.800, -0.625], [0.698, 0.562, 0.02], [0.660, 0.350, 0.585]]), 0.038, ACROSS);
    tube("cage_dash", &over(&[[0.640, 0.830, 0.550], [0.0, 0.830, 0.550]]), 0.038, UP);
    tube("cage_across", &over(&[[0.655, 0.600, -0.650], [0.0, 0.600, -0.650]]), 0.038, UP);
    tube("cage_header", &over(&[[0.512, 1.308, -0.120], [0.0, 1.325, -0.120]]), 0.038, UP);
    tube("cage_brace_a", &to(&[[0.640, 0.350, -0.655], [-0.530, 1.255, -0.655]]), 0.038, ALONG);
    tube("cage_stay_l", &to(&[[0.500, 1.300, -0.672], [0.445, 0.830, -1.330]]), 0.038, ACROSS);
    tube("cage_rear", &over(&[[0.440, 0.828, -1.335], [0.0, 0.828, -1.335]]), 0.038, UP);
    tube("cage_roof_a", &to(&[[0.495, 1.312, -0.630], [-0.500, 1.316, -0.140]]), 0.038, UP);
    tube("cage_rear_x", &to(&[[0.480, 1.265, -0.720], [-0.425, 0.850, -1.305]]), 0.038, UP);
    // Past the firewall to the strut's tower, from the dash and from over the sill.
    tube("cage_front_a_l", &to(&[[0.645, 0.855, 0.552], [0.545, 0.850, 0.800], [0.545, 0.800, 1.165]]), 0.038, ACROSS);
    tube("cage_front_b_l", &to(&[[0.655, 0.460, 0.588], [0.500, 0.580, 0.835], [0.470, 0.640, 1.150]]), 0.038, ACROSS);
    tube("cage_low_l", &to(&[[0.655, 0.800, -0.675], [0.460, 0.535, -1.300]]), 0.038, ACROSS);
}

/// A curve through three points of a tube, for what is drawn and not crashed.
pub fn curve(a: [f64; 3], b: [f64; 3], c: [f64; 3], n: usize) -> Vec<DVec3> {
    (0..=n).map(|k| bend(a.into(), b.into(), c.into(), k as f64 / n as f64)).collect()
}
