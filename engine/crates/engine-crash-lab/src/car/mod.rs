//! Builds a car the solver can crash from the Vehicle Kit's parts.

mod bare;
mod boxes;
pub mod build;
pub mod clear;
mod cradle;
mod flaps;
pub mod frame;
pub mod gaps;
mod hang;
pub mod holds;
pub mod hollow;
pub mod laden;
pub mod listed;
pub mod mend;
pub mod mounts;
pub mod net;
pub mod panels;
pub mod parts;
pub mod people;
mod rack;
mod rejoin;
pub mod remesh;
pub mod rod;
pub mod scale;
pub mod sheets;
mod strut;
mod tube;
mod weave;
pub mod welds;

use build::Build;
use engine_crash::Model;
use engine_vehiclegen::kit::wholes::whole;

/// What building a car had to do to its parts, besides cutting them.
#[derive(Clone, Debug)]
pub struct Report {
    pub cleared: clear::Cleared,
    /// Fasteners that hold by a corner near them, and joints there was no corner for.
    pub moved: usize,
    pub dropped: usize,
    /// The furthest a sheet's corner is from the place that was to be held (m).
    pub off: f64,
    /// Its seams, and how far their fasteners are from where they are held.
    pub seams: Vec<gaps::Seam>,
    /// How each part hangs on the others.
    pub hung: Vec<gaps::Hung>,
}

/// The size of a car's triangles (m), and how often it steps (1/s). Three times as fast, a wall
/// at 56 km/h crushes it 7 % more, and cut finer as well 4 % less; half as fast, 9 % more.
pub const CELL: f64 = 0.25;
pub const RATE: f64 = 16_000.0;

/// Whatever cells of this size give a shape of its own keeps it in larger ones too (m): what is
/// left out to be quicker is detail within a part, never a door.
const SHOWN: f64 = 0.5;

/// A car of the Kit, cut into cells of about `cell` (m), standing on y = 0.
pub fn kit(name: &str, cell: f64) -> Result<(Model, Report), String> {
    Ok(build(&mut sorted(name, cell)?, cell))
}

/// Its parts, by what they are to cells of this size.
fn sorted(name: &str, cell: f64) -> Result<parts::Parts, String> {
    let w = whole(name).ok_or_else(|| format!("the Kit has no {name}"))?;
    let a = (w.build)(hang::KIT)?;
    let r = a.resolve()?;
    let mut parts = parts::Parts::new(&a, &r, cell.min(SHOWN));
    cradle::open(&mut parts);
    rack::open(&mut parts);
    hollow::split(&mut parts, cell.min(SHOWN));
    hang::hang(&mut parts);
    Ok(parts)
}

/// A car from a [list of parts](listed), cut into cells of about `cell` (m).
pub fn listed(json: &[u8], cell: f64) -> Result<(Model, Report), String> {
    Ok(build(&mut listed::parts(json)?, cell))
}

fn build(parts: &mut parts::Parts, cell: f64) -> (Model, Report) {
    let b = Build::new(parts, cell);
    let report = Report {
        seams: gaps::seams(b.of, &b),
        hung: gaps::hung(b.of, &b),
        cleared: b.cleared,
        moved: b.holds.moved,
        dropped: b.holds.dropped,
        off: b.off,
    };
    (b.m, report)
}
