//! The pages' warm-up (`docs/measurements/first-load-peaks.md`): which of a fleet's
//! deferred modules a browser host compiles before the first step. Only edits
//! [`crate::ComputeSpec`]s; nothing here creates a pipeline.

use super::{ExplicitBeamsGpu, Kernel, SPLIT_GROUP_ENTRY};

impl ExplicitBeamsGpu {
    /// For a host that compiles before the first step every module its settings can reach
    /// (the pages' warm-up; `first-load-peaks.md`): the deferred `specs` the frames can
    /// take with these settings are moved ahead (compiled and waited for before the first
    /// step), so no path switches to a module that becomes ready mid-run. Left deferred
    /// (compiled in the background, as before): the paths the schedule takes only when a
    /// faster one is off or not ready, which the warm-up makes ready from the first frame:
    /// the contact groups', solo and larger groups' workgroup frames, the groups' kernel
    /// with every pass, the split group path's member step, the fleet's plain frame (taken
    /// only once vehicle contact is turned off), and with `self_split` off the self split's
    /// own modules. What a run then still creates is measured by the peak gate's
    /// "pipelines created after the first step" column. Measurement-backed scheduling
    /// only: the same modules and pipelines, compiled earlier.
    pub fn ahead_reachable(specs: &mut [crate::ComputeSpec], self_split: bool) {
        let fallback_labels = [
            Kernel::Contact.entry(),
            Kernel::Solo.entry(),
            Kernel::ContactBig.entry(),
            "explicit_beams_frame",
        ];
        for s in specs.iter_mut().filter(|s| s.deferred) {
            let member = s.module.starts_with("explicit_beams_split_member");
            let self_mod = crate::EXPLICIT_BEAMS_SELF_SPLIT
                .iter()
                .any(|(n, _)| *n == s.module);
            if fallback_labels.contains(&s.label)
                || s.entry == SPLIT_GROUP_ENTRY
                || member
                || (!self_split && self_mod)
            {
                continue;
            }
            s.deferred = false;
        }
    }
}
