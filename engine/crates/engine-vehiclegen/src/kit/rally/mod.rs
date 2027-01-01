//! A rally car, all of it written here: its shape, its structure, its cage, what drives it and how
//! it is drawn. No drawing or measurement of any other car is in it.
//!
//! A three-door hatchback of 4.0 by 1.86 by 1.37 m on a wheelbase of 2.55 m, 1,080 kg empty: engine
//! across the nose, four driven wheels, a steel shell with a welded cage, a bonnet of aluminium and
//! covers of plastic. To make another car, change [`shape::Body`] (the outside), the paths in
//! [`frame`] and the list in [`gear`]; the panels, their liners, the glass and the shut lines follow. Or state how it differs from
//! this one, as its sisters do ([`kin`]).

pub mod draw;
pub mod frame;
pub mod gear;
pub mod kin;
pub mod loose;
pub mod patch;
pub mod shape;
pub mod skin;

use crate::kit::asm::{Assembly, Role};
use crate::kit::part::HardPoint;
use frame::{member, Cut};
use glam::DVec3;
use shape::{Body, DOOR};
use skin::{Skin, PANEL};

pub const NAME: &str = "kit_rally";

pub fn build(_params: &str) -> Result<Assembly, String> {
    let s = Skin(Body::new());
    let mut a = Assembly::new(NAME);
    frame::add(&mut a, &s.0);
    skin::add(&mut a, &s);
    door(&mut a, &s);
    gear::add(&mut a, &s.0);
    stations(&mut a);
    a.mirror_left();
    gear::rest(&mut a);
    Ok(a)
}

/// One of the cars made of it ([`kin`]).
pub fn sister(k: &kin::Kin) -> Result<Assembly, String> {
    let mut a = build("{}")?;
    a.name = k.name.into();
    for (n, (sheet, at)) in k.nodes.iter().enumerate() {
        let mut add = |side: &str, sheet: String, x: f64| a.points.push(HardPoint { name: format!("own_{n}{side}"), sheet, pos: DVec3::new(x, at[1], at[2]) });
        match sheet.strip_suffix("_l") {
            Some(whole) => [("_l", at[0]), ("_r", -at[0])].into_iter().for_each(|(side, x)| add(side, format!("{whole}{side}"), x)),
            None => add("", (*sheet).into(), at[0]),
        }
    }
    kin::Shape::new(k).change(&mut a);
    Ok(a)
}
pub fn coupe(_params: &str) -> Result<Assembly, String> {
    sister(&kin::ALL[1])
}
pub fn estate(_params: &str) -> Result<Assembly, String> {
    sister(&kin::ALL[2])
}
pub fn raid(_params: &str) -> Result<Assembly, String> {
    sister(&kin::ALL[3])
}

/// Where the coarse car must have nodes: along the sills, the tunnel and its feet, wherever a rail bends,
/// and at the feet of the roof's rails and of the cage's stays. Without them it spends all it has on the
/// bars over the crew, and nothing stands for the steel in the floor and the tail: a rail that drops or
/// rises between two nodes is there a slanting bar that holds a tenth of it. At 100 km/h into a wall the
/// floor before the rear axle then went 29 % shorter under a roof that held, and the tail folded down.
fn stations(a: &mut Assembly) {
    let sill = [0.77, 0.48, 0.12, -0.32, -0.80].map(|z| ("sill_l", 0.801, 0.278, z));
    let root = [0.56, 0.12].map(|z| ("rail_root_l", 0.457, 0.282, z));
    let foot = [0.72, 0.45, 0.00, -0.45, -0.82].map(|z| ("tunnel_rail_l", 0.180, 0.256, z));
    let tunnel = [0.67, 0.20, -0.27].map(|z| ("tunnel_c", 0.0, 0.432, z));
    let tail = [("roof_rail_l", 0.640, 1.070, -1.600), ("cage_stay_l", 0.445, 0.830, -1.330), ("cage_stay_l", 0.500, 1.300, -0.672)];
    let front = [("rail_front_l", 0.455, 0.540, 1.610), ("rail_drop_l", 0.453, 0.415, 1.045), ("rail_drop_l", 0.455, 0.366, 0.790)];
    // Between its rails a bumper's bar would else be one straight rod, and could not fold round what it hits.
    let bars = [("bumper_beam_front", 0.0, 0.550, 1.922), ("bumper_beam_rear", 0.0, 0.480, -1.888)];
    // Where two tubes of the cage cross, or one goes far with nothing on it: with nodes at its ends alone a tube
    // could shorten there and never bend.
    let cage = [
        ("cage_dash", 0.0, 0.830, 0.550), ("cage_leg_l", 0.640, 0.820, 0.560), ("header_front", 0.0, 1.335, -0.060), ("strut_brace", 0.0, 0.818, 1.275),
        ("cage_roof_a", 0.0, 1.314, -0.386), ("cage_brace_a", 0.0, 0.845, -0.655), ("cage_across", 0.320, 0.600, -0.652), ("cage_door_a_l", 0.698, 0.560, 0.0),
        ("cage_stay_l", 0.472, 1.065, -1.000), ("cage_rear_x", 0.0, 1.045, -1.030), ("cage_rear", 0.0, 0.828, -1.335), ("toe_cross_member", 0.470, 0.500, 0.845),
        ("heel_kick_c", 0.0, 0.496, -0.845), ("roof_rail_l", 0.521, 1.298, -1.150), ("roof_rail_l", 0.534, 1.319, -0.280), ("tunnel_c", 0.0, 0.432, -0.760),
        ("floor_longeron_l", 0.457, 0.262, -0.050),
    ];
    let rear = [("floor_longeron_l", 0.457, 0.262, -0.300), ("rail_rear_l", 0.457, 0.292, -0.680), ("rail_rear_l", 0.455, 0.410, -1.000), ("rail_rear_l", 0.455, 0.466, -1.600)];
    for (k, (sheet, x, y, z)) in sill.into_iter().chain(root).chain(foot).chain(tunnel).chain(tail).chain(front).chain(rear).chain(bars).chain(cage).enumerate() {
        let side = if x > 0.0 { "_l" } else { "" };
        a.points.push(HardPoint { name: format!("station_{k}{side}"), sheet: sheet.into(), pos: DVec3::new(x, y, z) });
    }
}

/// The door's bar against a blow from the side, and the frame round its window.
fn door(a: &mut Assembly, s: &Skin) {
    let b = &s.0;
    let at = |y: f64, z: f64| b.on_side(y, z) - DVec3::X * 0.026;
    let bar = [at(0.63, 0.60), at(0.60, 0.05), at(0.57, -0.46)];
    a.add(member("door_front_beam_l", Role::Closure, &bar, Cut::Round(0.030), DVec3::X, crate::kit::Material::Steel(crate::structure::Grade::Boron), 2.0e-3));
    let f = s.door_frame();
    let on = |u: f64, v: f64| (f.at)(u, v) - DVec3::X * 0.018;
    let mut path: Vec<DVec3> = (0..=6).map(|k| on(0.028, 0.155 * f64::from(k))).collect();
    path.extend((0..=5).map(|k| on(0.05 + 0.186 * f64::from(k), 0.965)));
    path.extend((1..=6).map(|k| on(0.982, 0.965 - 0.155 * f64::from(k))));
    // Its feet stand in the door.
    path.insert(0, b.on_side(0.900, path[0].z.min(DOOR[0] - 0.03)) - DVec3::X * 0.030);
    let mut p = member("door_front_frame_l", Role::Closure, &path, Cut::Box(0.022, 0.030), DVec3::X, PANEL, 1.2e-3);
    p.drawn = Some(patch::hem(&f.cut(skin::FINE), 0.012));
    a.add(p);
}
