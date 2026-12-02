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

    /// Whether a lone vehicle's frames can take the self split: they do unless the fleet runs
    /// the wide passes ([`Self::lone_wide`]; only `Kernel::Frame` frames split). A car the wide
    /// passes do not run (one with the `EB_AERO` features other than slide nodes: wings,
    /// fuselage drag, commands, shocks2, triggers or parking brakes) runs the frame kernel,
    /// which splits by default: its page compiles the split's step, walk and pairs before
    /// the first step ([`Self::ahead_reachable`] with `self_split` on), as the lab's pages
    /// do. (A car with slide nodes alone, such as the community ETK K-series, runs the wide
    /// passes, whose node and hits passes take their forces and run them: `EB_SLIDES`.)
    pub fn self_split_reachable(specs: &[crate::ComputeSpec]) -> bool {
        !Self::lone_wide(specs)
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

#[cfg(test)]
mod tests {
    use super::ExplicitBeamsGpu;
    use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};

    /// The ring page's warm-up (ring_drive.rs): a lone wide car compiles the kept list's
    /// modules ahead and leaves the self split's step module deferred; a car with slide
    /// nodes alone (here the generated sedan with one, as the ETK K-series has two) runs
    /// the wide passes too, with the same warm-up; a car with another aero feature (a
    /// parking brake) runs the frame kernel and compiles the split's step, walk and pairs
    /// ahead.
    #[test]
    fn ring_warms_the_self_split_of_a_car_off_the_wide_passes() {
        use engine_exec::explicit_plan::WIDE_PASSES;
        use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
        let truck = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() }).unwrap().truck;
        let sedan = ExplicitBeams::from_truck_raycast(&truck, None, glam::Vec3::ZERO, 0.0, glam::Vec3::ZERO, ExplicitBeamsSettings::default())
            .unwrap()
            .0;
        let mut slide = sedan.clone();
        slide.slides.push(engine_softbody::explicit_triggers::SlideNode {
            node: 0,
            spring: 1.0e4,
            break_force: 1.0e9,
            tolerance: 0.0,
            segment: None,
            broken_away: false,
        });
        let mut brake = slide.clone();
        brake.brakes.push(engine_softbody::explicit_beams::WheelBrake { axle: [0, 1], arm: 2, first: 3, count: 1, torque: 100.0 });
        let cap = engine_exec::explicit_plan::CouplingCapacity { bodies: 2, shapes: 4, planes: 16 };
        let ring = |car: &ExplicitBeams| {
            let mut specs = ExplicitBeamsGpu::compute_specs_for(std::slice::from_ref(car), Some(cap), false);
            let split = ExplicitBeamsGpu::self_split_reachable(&specs);
            ExplicitBeamsGpu::ahead_reachable(&mut specs, split);
            (split, specs)
        };
        let deferred = |specs: &[crate::ComputeSpec], m: &str| specs.iter().find(|s| s.module == m).unwrap_or_else(|| panic!("no spec {m}")).deferred;
        let (split, specs) = ring(&sedan);
        assert!(!split, "the generated sedan runs the wide passes");
        assert!(deferred(&specs, "explicit_beams_selfsplit_step_wide"));
        assert!(!deferred(&specs, "explicit_beams_selfsplit_walk_wide") && !deferred(&specs, "explicit_beams_selfsplit_pairs_wide"));
        let (split, specs) = ring(&slide);
        assert!(!split, "a car with slide nodes alone runs the wide passes");
        for m in WIDE_PASSES {
            assert!(!deferred(&specs, m), "{m} compiled ahead");
        }
        // (The kept list's modules: the list's, the aero frame variant's walk and pairs.)
        for m in ["explicit_beams_selfsplit_list_wide", "explicit_beams_selfsplit_walk_aero_wide", "explicit_beams_selfsplit_pairs_aero_wide"] {
            assert!(!deferred(&specs, m), "{m} compiled ahead");
        }
        assert!(deferred(&specs, "explicit_beams_selfsplit_step_aero_wide"));
        let (split, specs) = ring(&brake);
        assert!(split, "a car with a parking brake runs the frame kernel");
        assert!(!specs.iter().any(|s| s.module == WIDE_PASSES[0]));
        for m in ["explicit_beams_selfsplit_step_aero_wide", "explicit_beams_selfsplit_walk_aero_wide", "explicit_beams_selfsplit_pairs_aero_wide"] {
            assert!(!deferred(&specs, m), "{m} compiled ahead");
        }
    }
}
