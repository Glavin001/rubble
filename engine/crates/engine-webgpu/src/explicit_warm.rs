//! The pages' warm-up (`docs/measurements/first-load-peaks.md`): which of a fleet's
//! deferred modules a browser host compiles before the first step. Only edits
//! [`crate::ComputeSpec`]s; nothing here creates a pipeline.

use super::{plan, ExplicitBeamsGpu, Kernel, SPLIT_GROUP_ENTRY};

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
        let lone_wide = Self::lone_wide(specs);
        for s in specs.iter_mut().filter(|s| s.deferred) {
            let member = s.module.starts_with("explicit_beams_split_member");
            let self_mod = crate::EXPLICIT_BEAMS_SELF_SPLIT
                .iter()
                .any(|(n, _)| *n == s.module);
            if fallback_labels.contains(&s.label)
                || s.entry == SPLIT_GROUP_ENTRY
                || member
                || (!self_split && self_mod && !(lone_wide && Self::wide_list_spec(s)))
            {
                continue;
            }
            s.deferred = false;
        }
    }

    /// The fleet runs the wide passes from its first frame: their modules are in `specs`
    /// and vehicle contact's are not (a lone vehicle). Coupled or not: the World's coupled
    /// car keeps the wide passes (coupled-wide.md).
    fn lone_wide(specs: &[crate::ComputeSpec]) -> bool {
        specs.iter().any(|s| s.module == plan::WIDE_PASSES[0]) && !specs.iter().any(|s| s.module == plan::VV_PASSES[0])
    }

    /// A module the wide passes' reused pair list launches: the list's, and the self
    /// split's walk and pairs without vehicle contact (schedule::wide_list_ready).
    fn wide_list_spec(s: &crate::ComputeSpec) -> bool {
        s.entry == plan::WIDE_LIST_ENTRY
            || ((s.entry == plan::SELF_WALK_ENTRY || s.entry == plan::SELF_PAIRS_ENTRY) && !s.module.contains("_vv"))
    }

    /// For a page with no other warm-up ([`Self::ahead_reachable`] does this too): a lone
    /// vehicle's wide frames with the reused pair list compile their three modules before
    /// the first step (the list's, the self split's walk and pairs), so the list is taken
    /// from the first frame and no pipeline is created mid-run. Others keep their settings.
    pub fn ahead_wide_list(specs: &mut [crate::ComputeSpec]) {
        if !Self::lone_wide(specs) {
            return;
        }
        for s in specs.iter_mut().filter(|s| s.deferred && Self::wide_list_spec(s)) {
            s.deferred = false;
        }
    }
}
