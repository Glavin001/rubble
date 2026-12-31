//! The mid-size sedan: a design fitted from a measured body (`data/kit_midsize.json`), with what the fit cannot say
//! put to it here: what its solid parts hold, and where its long members bend.

use super::asm::Assembly;
use super::loose::{crush, section, tears_out, Breakaway, KNUCKLE, POWERTRAIN, SPOKE, STUD};
use serde_json::{json, Value};

/// A 6 mm bolt's 18 mm washer in a bumper cover of 2.15 mm in front and 2.65 behind (25 MPa).
const COVER_F: f64 = tears_out(2.15e-3, 18.0e-3, 25e6);
const COVER_R: f64 = tears_out(2.65e-3, 18.0e-3, 25e6);
/// The tank, 1.1 mm of steel (its 14.8 kg over its own surface), 0.56 by 0.23 m.
const TANK: f64 = crush(1.1e-3, 350e6, 7.11);
/// The battery's 12.5 kg of lead plates (20 MPa); its plastic box adds nothing to that.
const BATTERY: f64 = section(12.5, 11340.0, 0.26, 20e6);
/// The steering rack and column, 17.8 kg of steel over 1.42 m.
const RACK: f64 = section(17.8, 7850.0, 1.42, 350e6);
/// A subframe is four box tubes of pressed steel, two of them across any cut: the front's walls 2.5 mm and sides
/// 128 mm, the rear's 2.0 and 78, which is what each weighs.
const SUBFRAME_F: f64 = 2.0 * crush(2.5e-3, 400e6, 3.71);
const SUBFRAME_R: f64 = 2.0 * crush(2.0e-3, 400e6, 3.39);

pub const BREAKAWAY: Breakaway = Breakaway {
    parts: &[],
    covers: &[("bumper_F", COVER_F), ("bumper_R", COVER_R)],
    knuckle_n: STUD,
    solids: &[
        ("engine", "lump_powertrain", POWERTRAIN),
        ("lump_fuel", "lump_fuel", TANK),
        ("lump_battery", "lump_battery", BATTERY),
        ("lump_steering", "lump_steering", RACK),
        ("lump_subframe", "lump_subframe_front", SUBFRAME_F),
        ("lump_subframe2", "lump_subframe_rear", SUBFRAME_R),
    ],
    knuckle_gives_n: KNUCKLE,
    spoke_n: SPOKE,
    travel_m: 0.020,
    // its members that must bend say where themselves (`BENDS`)
    bend_nodes: 0,
    tyres: true,
};

/// The middle of each member that went 0.77 to 0.99 m with no node, and could shorten there but never bend. Added
/// beside the car's other nodes, which stay where they are (`local_points`); the sill's is on both sides.
const BENDS: [(&str, [f64; 3]); 4] = [
    ("roof_bow_c", [0.0, 1.4278, -1.7098]),
    ("header_rear_c", [0.0, 1.3745, -2.5044]),
    ("radiator_support_c", [0.0, 0.2418, 0.6779]),
    ("sill_l", [0.7419, 0.2730, -2.0600]),
];

/// The mid-size sedan's drawn grids (`twin_recipe.py --freeze` writes them apart from the
/// design so that no committed file passes CI's 5 MB limit for raw blobs).
const MIDSIZE_DRAW: &[&str] = &[
    include_str!("../../data/kit_midsize_draw1.json"),
    include_str!("../../data/kit_midsize_draw2.json"),
    include_str!("../../data/kit_midsize_draw3.json"),
];

/// The sedan from its committed file (parameters with the fit and lumps inline); `params` may override any of them.
pub fn build(params: &str) -> Result<Assembly, String> {
    let mut p: Value = serde_json::from_str(include_str!("../../data/kit_midsize.json")).map_err(|e| format!("kit_midsize.json: {e}"))?;
    super::wholes::with_draw_grids(&mut p, MIDSIZE_DRAW)?;
    for (part, at) in BENDS {
        let part = p["fit"]["parts"].get_mut(part).ok_or_else(|| format!("no {part} to bend"))?;
        part["local_points"] = json!([at]);
    }
    let over: Value = serde_json::from_str(if params.trim().is_empty() { "{}" } else { params }).map_err(|e| format!("parameters: {e}"))?;
    for (k, v) in over.as_object().into_iter().flatten() {
        p[k] = v.clone();
    }
    super::fitted::from_fit(&p.to_string())
}
