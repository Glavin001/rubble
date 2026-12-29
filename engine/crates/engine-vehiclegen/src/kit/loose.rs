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
    /// How far (m) a hinge, a latch or a mount is drawn out before it lets go. A bolt tears out of its
    /// sheet, and a bracket comes off its weld, within one or two diameters of the bolt.
    pub travel_m: f64,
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
