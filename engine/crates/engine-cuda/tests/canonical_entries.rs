//! The canonical-contact host's entries (`CudaSim::with_storage(capacity, true)`, feature
//! `stress`) are built: every kernel the rigid plan emits for the canonical storage, over
//! the modes and inputs the persistent coverage test walks (engine-exec
//! `persistent_entries_cover_every_planned_kernel`), resolves to a compiled CUDA kernel.
//! CPU only.
#![cfg(feature = "stress")]

use engine_cuda::CUDA_KERNELS;
use engine_exec::rigid_host::canonical_modes;
use engine_exec::rigid_plan::{
    encode_step, resolve_entry, Cmd, MotionInputs, SoftCounts, StepInputs, StepModes,
};
use engine_schema::StepCounters;

#[test]
fn canonical_plans_launch_built_kernels() {
    let base = StepModes {
        carry_rest: true,
        local_repair: true,
        grid_split: true,
        sparse_start: 32,
        color_headroom: Some(4),
        color_round_headroom: Some(2),
        contact_events: true,
        ..StepModes::default()
    };
    for awake in [false, true] {
        for split in [false, true] {
            let m = canonical_modes(StepModes {
                awake_broadphase: awake,
                rest_uniform: split,
                rest_incremental: split,
                ccd_by_collider: awake,
                awake_body_passes: awake,
                primal_tail: awake,
                solve_loop: awake,
                fast_indirect: awake,
                full_bounds: split,
                rest_rebuild: split,
                ..base
            });
            for (convex, ccd, joints) in [(false, false, 0), (true, true, 3)] {
                let i = StepInputs {
                    body_count: 9132,
                    collider_count: 1024,
                    joint_count: joints,
                    joint_hash_slots: 65536,
                    has_convex: convex,
                    has_height_field: false,
                    reuse_contacts: true,
                    max_colors: 32,
                    iterations: 4,
                    sleep_time: 1e6,
                    sleep_island_rounds: 8,
                    grid_hash_words: 131072,
                    warm_hash_words: 65536,
                    steps_done: 60,
                    last: StepCounters {
                        color_count: 10,
                        ..StepCounters::default()
                    },
                    vehicle_count: 0,
                    wheel_count: 0,
                    motion: MotionInputs {
                        ccd,
                        ..MotionInputs::default()
                    },
                    soft: SoftCounts::default(),
                    command_count: 0,
                    guidance: false,
                    guide_slots: 0,
                    soil: false,
                    explosion_count: 0,
                    post_stabilize: false,
                };
                for whole in [false, true] {
                    for c in encode_step(&m, &i, whole, true) {
                        if let Cmd::Dispatch { kernel, .. } | Cmd::Indirect { kernel, .. } = c {
                            let e = resolve_entry(kernel, false);
                            assert!(
                                CUDA_KERNELS.iter().any(|k| k.entry == e),
                                "{kernel} -> {e}: not built for CUDA"
                            );
                        }
                    }
                }
            }
        }
    }
}
