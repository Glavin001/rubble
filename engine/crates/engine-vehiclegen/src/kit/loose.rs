//! What comes off a car: the parts a design lets go, by name. The back end gives each a body of its
//! own (its mass, a hull round its drawing) and holds it by the fastenings the design already lists
//! ([`super::asm::Assembly::fasten`]), each of which lets go by its hardware's own strength.

/// One part. A name that ends in `_l`, `_L` or `_FL` stands for both sides of the car.
pub struct Loose {
    /// Its name as a body, small letters.
    pub name: &'static str,
    /// The sheets and drawn meshes that go with it.
    pub meshes: &'static [&'static str],
    /// For what is drawn only, and is no sheet of the structure: its mass (kg), what carries it, and
    /// where it is bolted on (m, the left side). Else all three come from the design's sheets.
    pub drawn: Option<Drawn>,
    /// The force (N) at which one fastening lets go ([`tears_out`]).
    pub hold_n: f64,
    /// It stands clear of the car, and has faces that other things meet. A part packed among the
    /// car's own panels is met by its points and beams alone.
    pub faces: bool,
    /// The force (N) along its length at which it gives, for a part whose sheets do not say
    /// ([`section`], [`crush`]). A part bends between its bays at this.
    pub gives_n: Option<f64>,
    /// How deep (m) the body is behind what is drawn of it, where that is more: a lamp's housing behind its lens.
    pub deep_m: f64,
}

pub struct Drawn {
    pub kg: f64,
    pub on: &'static str,
    pub bolts: &'static [[f64; 3]],
}

/// What a design says of how it comes apart.
pub struct Breakaway {
    pub parts: &'static [Loose],
    /// The bumper covers, by the converter's names for them, and the force (N) at which one of a cover's fastenings
    /// lets go. They bend, so they are no [`Loose`] parts; only what holds them on is theirs.
    pub covers: &'static [(&'static str, f64)],
    /// The force (N) at which one joint of a wheel's knuckle lets go: a ball joint, or the strut's foot ([`shears`]).
    pub knuckle_n: f64,
    /// The solid lumps: the converter's block, the drawing of the solid in it, and the force (N) along its
    /// length at which that gives. What else is in the block is steel and gives at its own section.
    pub solids: &'static [(&'static str, &'static str, f64)],
    /// The same for a wheel's knuckle, and for one of the links that stand for a wheel's spokes.
    pub knuckle_gives_n: f64,
    pub spoke_n: f64,
    /// How far (m) a hinge, a latch or a mount is drawn out before it lets go. A bolt tears out of its
    /// sheet, and a bracket comes off its weld, within one or two diameters of the bolt.
    pub travel_m: f64,
    /// The body's nodes past the count its size gives it: for members that would else go so far with no node
    /// that they could not bend (rule N9), such as a cage's tubes.
    pub bend_nodes: usize,
    /// The wheels stop at a wall and at other cars. A wheel is otherwise a ray to the ground.
    pub tyres: bool,
}

/// The force (N) at which a bolt or its washer, `d` across, tears out of a sheet `t` thick (both m)
/// of strength `fu` (Pa): bearing failure at 2.5 fu d t, the most a design code gives a bolt well
/// inside its sheet (EN 1993-1-8, table 3.4, without its safety factor).
pub const fn tears_out(t: f64, d: f64, fu: f64) -> f64 {
    2.5 * fu * d * t
}

/// The force (N) at which one plane of a grade 10.9 bolt or stud shears, `area` its thread's stress area (m2): half
/// its strength (EN 1993-1-8, table 3.4, without its safety factor).
pub const fn shears(area: f64) -> f64 {
    0.5 * 1000e6 * area
}

/// The force (N) at which a solid of mass `kg` and length `long` (m) gives: its mean section, from
/// its mass and density (kg/m3), at its yield strength (Pa).
pub const fn section(kg: f64, density: f64, long: f64, yield_pa: f64) -> f64 {
    kg / (density * long) * yield_pa
}

/// The mean force (N) that folds a box of sides `a` and `b` and wall `t` (m) end on, `flow` its wall's
/// flow stress (Pa): 52.22 M0 (c/t)^(1/3), M0 = flow t2/4, c = (a + b)/2 (Abramowicz and Jones, 1984).
/// `cube_root` is that of c/t: a constant cannot take one.
pub const fn crush(t: f64, flow: f64, cube_root: f64) -> f64 {
    52.22 * flow * t * t / 4.0 * cube_root
}

/// The force (N) at which a round hollow casting's wall (m) yields all the way round, `across` its middle (m): too
/// thick to fold as a pressed box does ([`crush`]), it squashes and cracks.
pub const fn squash(across: f64, wall: f64, yield_pa: f64) -> f64 {
    std::f64::consts::PI * across * wall * yield_pa
}

/// Engine and gearbox, where they are weakest: the gearbox's case, 0.35 m across with 5 mm walls of cast aluminium
/// (160 MPa). Their weight is no guide: as one solid bar of it they would hold 17 MN, and a press of 1.87 MN cracks
/// a bare engine ([`PRESS_N`]).
pub const POWERTRAIN: f64 = squash(0.35, 5.0e-3, 160e6);
/// A scrap press of 210 short tons (N), by its maker enough to crack bare engines: nothing on a car holds more.
pub const PRESS_N: f64 = 210.0 * 8896.4;

/// A 14 mm stud of a ball joint or of a strut's foot.
pub const STUD: f64 = shears(115e-6);
/// A knuckle of cast iron (300 MPa): 6 of the 22 kg, the rest its bearing, disc and brake.
pub const KNUCKLE: f64 = section(6.0, 7200.0, 0.29, 300e6);
/// A cast wheel has five spokes of 30 by 40 mm (200 MPa) round its 360 degrees. Each of the tread's points
/// stands for 44 degrees of one shoulder, and hangs on four links that lie some 0.75 along the spoke.
pub const SPOKE: f64 = 30e-3 * 40e-3 * 200e6 * 5.0 * (44.0 / 360.0) / 2.0 / (4.0 * 0.75);

impl Loose {
    pub fn paired(&self) -> bool {
        self.name.ends_with("_l")
    }
}

/// The right side's name of a left one (itself where it has none).
pub fn right(name: &str) -> String {
    for (l, r) in [("_FL", "_FR"), ("_RL", "_RR"), ("_L", "_R"), ("_l", "_r")] {
        if let Some(s) = name.strip_suffix(l) {
            return format!("{s}{r}");
        }
    }
    name.into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_has_its_other_side() {
        for (l, r) in [("headlamp_l", "headlamp_r"), ("mirror_L", "mirror_R"), ("door_FL", "door_FR"), ("splitter", "splitter")] {
            assert_eq!(right(l), r);
        }
    }

    #[test]
    fn a_bolt_tears_out_of_a_thin_sheet_before_it_breaks() {
        // An 8 mm bolt of grade 8.8 breaks at 29 kN; body steel 0.7 mm thick lets it go at 4.6 kN.
        let f = tears_out(0.7e-3, 8.0e-3, 330e6);
        assert!((4.5e3..4.8e3).contains(&f), "{f}");
    }
}
