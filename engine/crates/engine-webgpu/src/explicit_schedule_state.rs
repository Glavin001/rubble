//! The frame schedule's lossless switches as they are set, so a host that changed them at
//! run time (the ring page's *Car schedule*) can put back the engine's own choice.

use super::ExplicitBeamsGpu;

impl ExplicitBeamsGpu {
    /// `[self_split, group_split, wide, wide_list, wide_fused]` as set
    /// ([`Self::set_self_split`], [`Self::set_group_split`], [`Self::set_wide`],
    /// [`Self::set_wide_list`], [`Self::set_wide_fused`]). `wide` is the choice, not whether
    /// frames run wide now ([`Self::is_wide`]: not while vehicle contact is active).
    pub fn schedule_switches(&self) -> [bool; 5] {
        let wide = self.planner.settings().wide_on;
        [self.self_split, self.group_split, wide, self.wide_list, self.wide_fused]
    }
}
