//! Crashes, from the metal up.
//!
//! The inputs are real: shape, gauge, material, speed. How much a structure crushes, springs
//! back, tears or takes up is the result, never a setting. See `engine/docs/crash-solver.md`.

mod crease;
pub mod ledger;
pub mod material;
pub mod model;
pub mod sheet;
pub mod sim;
pub mod simd;

pub use ledger::Ledger;
pub use material::Material;
pub use model::{Model, Tri};
pub use sim::Sim;
