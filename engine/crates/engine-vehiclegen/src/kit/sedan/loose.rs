//! What the sedan sheds. The bolts are in [`super::gear`]; here is only which parts go, and how much one bolt
//! of each holds.

use crate::kit::loose::{crush, tears_out, Breakaway, Drawn, Loose, KNUCKLE, POWERTRAIN, SPOKE, STUD};

/// A 5 mm screw's 15 mm washer in an undertray's 2.5 mm of moulded plastic (25 MPa).
const TRAY: f64 = tears_out(2.5e-3, 15.0e-3, 25e6);
/// A 6 mm bolt's 18 mm washer in a bumper cover's or a sill cover's 2.6 mm.
const COVER: f64 = tears_out(2.6e-3, 18.0e-3, 25e6);
/// The same, 12 mm, in a lamp's 3 mm housing.
const HOUSING: f64 = tears_out(3.0e-3, 12.0e-3, 25e6);
/// An 8 mm bolt in a tray's 0.7 mm steel.
const SHEET: f64 = tears_out(0.7e-3, 8.0e-3, 330e6);
/// A 6 mm bolt in a cooler's 1.5 mm aluminium ears.
const EAR: f64 = tears_out(1.5e-3, 6.0e-3, 180e6);

/// A door mirror's shell, 3 mm of plastic round 0.15 m.
const SHELL: f64 = crush(3.0e-3, 25e6, 3.68);
/// A headlamp's housing, 3 mm of plastic, 0.10 m high and 0.16 m deep behind its lens.
const LAMP: f64 = crush(3.0e-3, 25e6, 3.51);
/// The air filter's box, 2.5 mm of plastic, 0.19 by 0.17 m.
const FILTER: f64 = crush(2.5e-3, 25e6, 4.16);
/// The tank, 1.0 mm of steel, 0.170 by 0.195 m.
const TANK: f64 = crush(1.0e-3, 350e6, 5.67);
/// The rear axle's frame, pressed along the car: its two sides, 45 by 60 mm boxes of 2.2 mm steel.
const CRADLE: f64 = 2.0 * crush(2.2e-3, 395e6, 2.88);
/// The front axle's, 50 by 65 mm of 2.3 mm.
const CRADLE_FRONT: f64 = 2.0 * crush(2.3e-3, 395e6, 2.92);

const fn part(name: &'static str, meshes: &'static [&'static str], hold_n: f64) -> Loose {
    Loose { name, meshes, drawn: None, hold_n, faces: false, gives_n: None, deep_m: 0.0 }
}

pub const BREAKAWAY: Breakaway = Breakaway {
    parts: &[
        part("undertray", &["undertray"], TRAY),
        Loose { gives_n: Some(LAMP), deep_m: 0.16, ..part("headlamp_l", &["headlamp_l"], HOUSING) },
        part("tail_lamp_l", &["tail_lamp_l"], HOUSING),
        Loose { faces: true, ..part("skirt_l", &["skirt_l"], COVER) },
        part("radiator", &["radiator"], EAR),
        part("battery", &["lump_battery"], SHEET),
        Loose { gives_n: Some(FILTER), ..part("airbox", &["lump_airbox"], TRAY) },
        Loose {
            name: "mirror_l",
            meshes: &["mirror_L", "mirror_base_FL"],
            drawn: Some(Drawn { kg: 1.0, on: "door_FL", bolts: &[[0.815, 0.975, 0.760]] }),
            hold_n: HOUSING,
            faces: false,
            gives_n: Some(SHELL),
            deep_m: 0.0,
        },
    ],
    covers: &[("bumper_F", COVER), ("bumper_R", COVER)],
    knuckle_n: STUD,
    solids: &[("engine", "lump_powertrain", POWERTRAIN), ("lump_fuel", "lump_fuel", TANK), ("lump_subframe", "lump_subframe_front", CRADLE_FRONT), ("lump_subframe2", "lump_subframe_rear", CRADLE)],
    knuckle_gives_n: KNUCKLE,
    spoke_n: SPOKE,
    travel_m: 0.020,
    bend_nodes: 32,
    tyres: true,
};
