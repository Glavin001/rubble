//! Soft-body (node–beam) vehicles for Rubble's AVBD solver: Rigs of Rods and
//! BeamNG-style vehicles simulated as 3-DOF particles joined by plastic,
//! breakable beams (`slang/kernels/soft_step.slang`), with a rigid core that
//! carries Rubble's raycast wheels and drivetrain (stage 1).
//!
//! Pipeline: parse (`truck`, `jbeam`) → lower into [`SoftVehicleDesc`] →
//! validate and repair → pack GPU records ([`pack`]) → upload through a
//! [`SoftBackend`] ([`SoftHost`]). [`cpu`] is a reference solver of the same
//! particle and beam model for tests and calibration.

// Vehicle authoring (the generated cars), their visual meshes (flexmesh, flexskin,
// glb) and the vehicle comparisons live in engine-softbody-authoring: the runtime
// model here is what the plans, hosts and World build on.
pub mod buggy;
pub mod calibrate;
pub mod color;
pub mod cpu;
pub mod crash_reference;
pub mod crash_rigs;
pub mod damage;
pub mod drive_ai;
pub mod desc;
pub mod elements;
pub mod explicit_aero;
pub mod explicit_beams;
pub mod explicit_contact;
pub mod explicit_debris;
pub mod explicit_drive;
pub mod explicit_bar;
pub mod explicit_guard;
pub mod explicit_relax;
pub mod explicit_crush;
pub mod explicit_jbeam_ext;
pub mod explicit_ref;
pub mod explicit_rigid;
pub mod explicit_shift;
pub mod explicit_skin;
pub mod explicit_surface;
pub mod explicit_sleep;
pub mod explicit_tab;
pub mod explicit_triggers;
pub mod flexbody;
pub mod footage;
pub mod flextex;
pub mod hires;
pub mod host;
pub mod jbeam;
mod jbeam_rupture;
pub mod jbeam_fixture;
pub mod layout;
pub mod metrics;
pub mod model;
mod normal_system;
pub mod pack;
pub mod press;
pub mod procedural;
pub mod reference_cars;
pub mod skin_point;
pub mod torn_patch;
pub mod truck;
pub mod truck_export;
pub mod visual;

pub use damage::{damage_summary, SoftDamage};
pub use desc::*;
pub use host::{
    decode_beam_breaks, BeamBreak, PieceDetached, SkinBinding, SoftBackend, SoftCounts, SoftEntry,
    SoftHandle, SoftHost,
};
pub use layout::*;
pub use pack::SpawnOptions;

/// A measurement only: `RUBBLE_STEP_DIV=k` at build time runs the whole explicit update
/// (beams, contact, everything) at k × 2 kHz; drivers then step k times a 0.5 ms frame. Default 1.
pub const STEP_DIV: u32 = match option_env!("RUBBLE_STEP_DIV") {
    Some(s) => parse_u32(s),
    None => 1,
};
const fn parse_u32(s: &str) -> u32 {
    let (b, mut i, mut n) = (s.as_bytes(), 0, 0u32);
    while i < b.len() {
        n = n * 10 + (b[i] - b'0') as u32;
        i += 1;
    }
    n
}
