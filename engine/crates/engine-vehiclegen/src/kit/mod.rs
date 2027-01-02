//! The vehicle kit: a vehicle as source code, written as a list of typed parts on a layout
//! (`docs/vehicle-kit.md`).
//!
//! A part ([`PartDef`]) is a small struct of parameters. Built on a [`Layout`] it gives its
//! steel as geometry with a gauge and a grade ([`Sheet`]), how it is fastened to its
//! neighbours ([`Join`]) and the points that must keep a node of their own ([`HardPoint`]).
//! One back end turns the parts into a car: they are written as the finite-element import's
//! neutral summary and reduced like a converted model
//! (`engine-softbody-authoring`, `gen2::fe_summary`), so every beam's strength comes from the
//! steel between its nodes and nothing is tuned per car.
//!
//! A [`Vehicle`] names the design its outer surface, closures and mechanical parts come from
//! and lists the kit parts that are its body. Until a design's whole body is kit parts, a
//! kit part takes the place of the design's own member by naming it ([`PartOut::replaces`]).
//!
//! Rules of the kit (each held by a test in `part.rs` or by the back end's own gates):
//! - a part's values come from the reference part table (`docs/vehicle-part-table.md`) or
//!   from a stated physical source, never from a crash score;
//! - a section is real sheet: closed where the real one is closed, with no free edge inside
//!   a cell, and long enough to reach what it is joined to;
//! - a join names two parts and where it is; a fastening with no place is not written.
//! - a twin built from a fit (`fitted`) stands on the kit's general shapes alone: no registry
//!   design or design-route part underneath (`no_base.rs`).

pub mod asm;
pub mod cabin;
pub mod cabin_floor;
pub mod cabin_side;
pub mod coachwork;
pub mod detail;
pub mod drawn;
pub mod drawn_insert;
pub mod drawn_stitch;
pub mod fitted;
pub mod fitted_rides;
pub mod lumps;
pub mod front;
pub mod greenhouse;
pub mod join;
pub mod layout;
pub mod loose;
pub mod mech;
pub mod midsize;
#[cfg(test)]
mod no_base;
pub mod part;
pub mod prim;
pub mod rally;
pub mod rear;
pub mod rear_body;
pub mod sedan;
pub mod shape;
pub mod sill_corners;
pub mod cover_lip;
pub mod partners;
pub mod stations;
pub mod tower;
pub mod vehicles;
pub mod wall_runs;
pub mod wholes;
pub mod written;

pub use join::{Join, JoinKind};
pub use layout::Layout;
pub use part::{Class, Ctx, HardPoint, Material, PartDef, PartOut, Resheet, Sheet};
pub use vehicles::{find, Vehicle, VEHICLES};
