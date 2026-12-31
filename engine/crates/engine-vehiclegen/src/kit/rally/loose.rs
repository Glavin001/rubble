//! What the rally car sheds. The bolts are in [`super::gear`]; here is only which parts go, and how
//! much one bolt of each holds.

use crate::kit::loose::{crush, squash, tears_out, Breakaway, Drawn, Loose, KNUCKLE, POWERTRAIN, SPOKE, STUD};

/// A 6 mm bolt's 18 mm washer in 4 mm moulded plastic (25 MPa).
const PLASTIC: f64 = tears_out(4.0e-3, 18.0e-3, 25e6);
/// The same in a bumper cover's 2.6 mm.
const COVER: f64 = tears_out(2.6e-3, 18.0e-3, 25e6);
/// The same in a lamp's 3 mm housing.
const HOUSING: f64 = tears_out(3.0e-3, 12.0e-3, 25e6);
/// An 8 mm bolt in the hatch's 0.7 mm steel.
const SHEET: f64 = tears_out(0.7e-3, 8.0e-3, 330e6);
/// A 6 mm bolt in a cooler's 1.5 mm aluminium ears.
const EAR: f64 = tears_out(1.5e-3, 6.0e-3, 180e6);

const fn part(name: &'static str, meshes: &'static [&'static str], hold_n: f64) -> Loose {
    Loose { name, meshes, drawn: None, hold_n, faces: false, gives_n: None, deep_m: 0.0 }
}

/// The wing's two blades (chords 270 and 120 mm, 30 mm deep) bend at the moment their skins hold, 2.5 mm
/// of glass fibre in polyester (90 MPa); here the couple of that moment over the 0.28 m its frame is deep.
const BLADES: f64 = 2.0 * (90e6 * 2.5e-3 * 0.39 * 0.030) / 0.28;
/// A door mirror's shell, 3 mm of plastic round 0.15 m.
const SHELL: f64 = crush(3.0e-3, 25e6, 3.68);
/// A headlamp's housing, 3 mm of plastic, 0.10 m high and 0.15 m deep behind its lens.
const LAMP: f64 = crush(3.0e-3, 25e6, 3.47);
/// The air filter's box, 2.5 mm of plastic, 0.155 m square.
const FILTER: f64 = crush(2.5e-3, 25e6, 3.96);
/// The tank, 1.2 mm of steel, 0.25 by 0.24 m.
const TANK: f64 = crush(1.2e-3, 350e6, 5.89);
/// The differential's cast aluminium case, 0.20 m across with 8 mm walls.
const CASE: f64 = squash(0.20, 8.0e-3, 160e6);

pub const BREAKAWAY: Breakaway = Breakaway {
    parts: &[
        part("splitter", &["splitter"], PLASTIC),
        Loose { gives_n: Some(LAMP), deep_m: 0.15, ..part("headlamp_l", &["headlamp_l"], HOUSING) },
        part("tail_lamp_l", &["tail_lamp_l"], HOUSING),
        Loose { faces: true, ..part("skirt_l", &["skirt_l"], PLASTIC) },
        Loose {
            name: "wing",
            meshes: &["trunk_wing_c", "trunk_wing_c_upper", "trunk_wing_c_end_l", "trunk_wing_c_end_r", "trunk_wing_c_post_l", "trunk_wing_c_post_r"],
            drawn: None,
            hold_n: SHEET,
            faces: true,
            gives_n: Some(BLADES),
            deep_m: 0.0,
        },
        part("radiator", &["radiator"], EAR),
        part("intercooler", &["intercooler"], EAR),
        part("battery", &["lump_battery"], SHEET),
        Loose { gives_n: Some(FILTER), ..part("airbox", &["lump_airbox"], PLASTIC) },
        Loose {
            name: "mirror_l",
            meshes: &["mirror_L", "mirror_base_FL"],
            drawn: Some(Drawn { kg: 0.7, on: "door_FL", bolts: &[[0.78, 0.945, 0.39]] }),
            hold_n: HOUSING,
            faces: false,
            gives_n: Some(SHELL),
            deep_m: 0.0,
        },
    ],
    covers: &[("bumper_F", COVER), ("bumper_R", COVER)],
    knuckle_n: STUD,
    solids: &[("engine", "lump_powertrain", POWERTRAIN), ("lump_fuel", "lump_fuel", TANK), ("lump_diff", "lump_diff", CASE)],
    knuckle_gives_n: KNUCKLE,
    spoke_n: SPOKE,
    travel_m: 0.020,
    bend_nodes: 20,
    tyres: true,
};
