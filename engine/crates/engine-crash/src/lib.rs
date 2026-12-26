//! Crashes, from the metal up.
//!
//! The inputs are real: shape, gauge, material, speed. How much a structure crushes, springs
//! back, tears or takes up is the result, never a setting. See `engine/docs/crash-solver.md`.

// Loops over matching parts of several arrays read better by index.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

mod air;
pub mod beam;
mod between;
pub mod clock;
pub mod contact;
mod crease;
pub mod crew;
pub mod crossing;
mod dues;
pub mod fiber;
pub mod fold;
pub mod frame;
mod gather;
mod grip;
pub mod joint;
mod lag;
pub mod ledger;
pub mod material;
pub mod model;
pub mod mount;
mod movers;
pub mod pace;
pub mod pane;
pub mod pivot;
mod place;
mod portion;
mod ring;
mod room;
pub mod section;
mod share;
pub mod sheet;
pub mod sim;
pub mod simd;
pub mod span;
mod swing;
pub mod tear;
pub mod tube;
mod tumble;
pub mod web;
pub mod weld;

pub use ledger::Ledger;
pub use material::Material;
pub use model::{Model, Tri};
pub use sim::Sim;
