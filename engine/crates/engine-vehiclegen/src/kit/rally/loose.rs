//! What the rally car sheds. The bolts are in [`super::gear`]; here is only which parts go, and how
//! much one bolt of each holds.

use crate::kit::loose::{shears, tears_out, Breakaway, Drawn, Loose};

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
/// A 14 mm stud of a ball joint or of a strut's foot.
const STUD: f64 = shears(115e-6);

const fn part(name: &'static str, meshes: &'static [&'static str], hold_n: f64) -> Loose {
    Loose { name, meshes, drawn: None, hold_n, faces: false }
}

pub const BREAKAWAY: Breakaway = Breakaway {
    parts: &[
        part("splitter", &["splitter"], PLASTIC),
        part("headlamp_l", &["headlamp_l"], HOUSING),
        part("tail_lamp_l", &["tail_lamp_l"], HOUSING),
        part("skirt_l", &["skirt_l"], PLASTIC),
        Loose {
            name: "wing",
            meshes: &["trunk_wing_c", "trunk_wing_c_upper", "trunk_wing_c_end_l", "trunk_wing_c_end_r", "trunk_wing_c_post_l", "trunk_wing_c_post_r"],
            drawn: None,
            hold_n: SHEET,
            faces: true,
        },
        part("radiator", &["radiator"], EAR),
        part("intercooler", &["intercooler"], EAR),
        part("battery", &["lump_battery"], SHEET),
        part("airbox", &["lump_airbox"], PLASTIC),
        Loose {
            name: "mirror_l",
            meshes: &["mirror_L", "mirror_base_FL"],
            drawn: Some(Drawn { kg: 0.7, on: "door_FL", bolts: &[[0.78, 0.945, 0.39]] }),
            hold_n: HOUSING,
            faces: false,
        },
    ],
    covers: &[("bumper_F", COVER), ("bumper_R", COVER)],
    knuckle_n: STUD,
    travel_m: 0.020,
    tyres: true,
};
