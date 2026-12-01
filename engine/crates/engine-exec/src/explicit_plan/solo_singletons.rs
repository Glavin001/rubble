//! Lone vehicles on the solo frame on unsplit contact frames ([`FramePlanner::set_solo_singletons`]).
//!
//! With vehicle contact the grouping pass makes a vehicle without partners a contact group
//! of one (`explicit_beams_vv_group`), so that the split group path's members' module needs
//! no solo step. On the contact path unsplit (native Metal; wgpu and CUDA without the split
//! group path) the solo frame is the cheaper kernel for such a vehicle: 8 to 64 procedural
//! sedans parked apart ran 27 % faster on Metal (`explicit_bench`). The step is the same bit
//! for bit (`engine-metal` `tests/explicit_solo_singletons.rs`, `engine-webgpu`
//! `tests/explicit_solo_singletons_gpu.rs`). On by default (PR #173); `RUBBLE_SOLO_SINGLETONS=0`
//! turns it off, an opt-out for bisecting.

use super::{FramePlanner, PARAM_STRIDE, W_VV_ON};

/// [`W_VV_ON`] bit: the grouping pass leaves a vehicle without partners solo (stepped by
/// the solo frame) instead of making it a contact group of one. The kernel's VV_SOLO_ONES.
pub const VV_ON_SOLO_ONES: u32 = 8;

/// The start value of [`FramePlanner::set_solo_singletons`]: on, unless
/// `RUBBLE_SOLO_SINGLETONS=0` (the opt-out, for bisecting).
pub fn solo_singletons_default() -> bool {
    std::env::var("RUBBLE_SOLO_SINGLETONS").as_deref() != Ok("0")
}

impl FramePlanner {
    pub fn set_solo_singletons(&mut self, on: bool) {
        self.solo_singletons = on;
    }

    pub fn solo_singletons(&self) -> bool {
        self.solo_singletons
    }

    /// With [`Self::set_solo_singletons`] on and vehicle contact active, sets
    /// [`VV_ON_SOLO_ONES`] in every parameter copy `bytes` holds (from [`Self::write_params`]
    /// for `steps`, or a schedule's frame trimmed to the copies its dispatches read). Only
    /// for a frame that runs the contact path unsplit ([`Self::commands`]' solo, contact
    /// and big-group dispatches): the split group path's members' module would not step a
    /// solo vehicle.
    pub fn mark_solo_singletons(&self, bytes: &mut [u8], steps: u32) {
        if !(self.solo_singletons && self.contact_active()) {
            return;
        }
        let at = 4 * W_VV_ON;
        let copies = (bytes.len() / PARAM_STRIDE as usize).min(steps as usize + 1);
        for k in 0..copies {
            let i = PARAM_STRIDE as usize * k + at;
            let w = u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) | VV_ON_SOLO_ONES;
            bytes[i..i + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
}
