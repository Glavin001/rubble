//! Every kernel the World runs, once: the browser's and wgpu's WGSL (engine-webgpu) and the
//! CUDA library (engine-cuda-device) are both built from these lists, so a kernel added here
//! exists on every platform. The stress solver's modules are listed by their directory
//! instead (`stress-gpu/shaders`: each `.slang` with an entry point).

/// The modules of one entry each, named after it ([`source`]: the file). `broadphase_grid`
/// is not here: a thin wrapper slangc crashes on for SPIR-V ([`WRAPPERS`]).
pub const ENTRIES: &[&str] = &[
    "solve_primal_sparse",
    "solve_primal_sparse_compact",
    "solve_primal_sparse_persistent",
    "solve_primal_sparse_tail",
    "solve_primal_sparse_tail_compact",
    "solve_primal_sparse_tail_persistent",
    "solve_primal_sparse_loop",
    "solve_primal_sparse_loop_compact",
    "solve_primal_sparse_loop_persistent",
    "narrowphase_copy_persistent",
    "narrowphase_defer_copy_persistent",
    "narrowphase_fresh_copy_persistent",
    "csr_degree_contacts_persistent",
    "persist_list_copy_persistent",
    "write_work_args_copy_persistent",
    "csr_scatter_contacts_persistent",
    "persist_contacts_copy_persistent",
    "apply_commands",
    "apply_commands_persistent",
    "narrowphase_persistent",
    "contact_hash_insert_persistent",
    "contact_hash_insert_manifolds_persistent",
    "persist_contacts_persistent",
    "persist_manifolds_persistent",
    "pack_solver_pairs_persistent",
    "solve_primal_color_persistent",
    "solve_primal_one_persistent",
    "solve_dual_persistent",
    "predict_bodies",
    "build_aabbs",
    "joint_hash_clear",
    "joint_hash_insert",
    "broadphase_clear",
    "broadphase_insert",
    "broadphase_query",
    "broadphase_query_awake",
    "list_moving_colliders",
    "build_aabbs_listed",
    "broadphase_query_finer",
    "write_finer_args",
    "write_moved_args",
    "list_awake_colliders",
    "write_awake_collider_args",
    "rest_clear",
    "rest_insert",
    "rest_publish",
    "broadphase_insert_awake",
    "broadphase_clear_awake",
    "rest_insert_uniform",
    "rest_publish_uniform",
    "broadphase_insert_awake_uniform",
    "broadphase_query_awake_uniform",
    "write_sleeper_large_args",
    "broadphase_sleeper_large",
    "broadphase_sleeper_large_walk",
    "broadphase_clear_awake_uniform",
    "rest_sleepers_mark",
    "write_rest_dirty_args",
    "rest_unlink",
    "rest_push",
    "narrowphase",
    "update_refs",
    "contact_hash_clear",
    "contact_hash_insert",
    "contact_hash_insert_manifolds",
    "persist_contacts",
    "persist_manifolds",
    "persist_manifolds_compact",
    "warmstart_joints",
    "bond_wake",
    "build_awake_list",
    "csr_clear",
    "csr_degree_contacts",
    "csr_degree_joints",
    "csr_prefix",
    "csr_prefix_blocks",
    "csr_prefix_block_sums",
    "csr_prefix_add",
    "csr_prefix_init",
    "csr_prefix_scan",
    "csr_prefix_swap",
    "csr_prefix_finalize",
    "csr_scatter_contacts",
    "csr_scatter_joints",
    "csr_sort",
    "csr_sort_append",
    "color_bodies",
    "color_bodies_local",
    "color_bodies_tail",
    "carry_rest_pairs",
    "archive_free",
    "archive_count",
    "archive_alloc",
    "archive_scatter",
    "archive_seal",
    "archive_emit",
    "archive_spread",
    "archive_touch",
    "archive_touch_spread",
    "archive_touch_snap",
    "archive_touch_args",
    "archive_touch_seed",
    "archive_count_persistent",
    "archive_scatter_persistent",
    "init_colors",
    "pack_color_lists",
    "count_color_tiles",
    "count_color_tiles_bits",
    "scatter_color_tiles_bits",
    "clear_awake_bits",
    "build_awake_list_bits",
    "prefix_color_tiles",
    "prefix_color_tiles_parallel",
    "scatter_color_tiles",
    "write_color_args",
    "write_work_args",
    "write_sleep_args",
    "clear_solver_contacts",
    "pack_solver_contacts",
    "solve_primal_color_compact",
    "solve_primal_one_compact",
    "solve_dual_compact",
    "solve_primal_color",
    "solve_primal_one",
    "solve_dual",
    "sleep_island_gate",
    "sleep_island_commit",
    "record_stab_velocity",
    "extract_velocity_sleep",
    "recompute_inertia",
    // Continuous collision and step-start impulses (ccd_step.slang).
    "apply_impulses",
    "ccd_register",
    "broadphase_fast",
    "write_fast_args",
    "ccd_toi",
    "ccd_pick_key",
    "ccd_pick",
    "ccd_wake",
    "ccd_mark",
    "ccd_respond",
    "ccd_respond_apply",
    "ccd_trust",
    "ccd_unhold",
    "ccd_unhold_bits",
    "ccd_reach_args",
    "ccd_slot_reach",
    "ccd_slot_reach_listed",
    "ccd_wake_colliders",
    "ccd_validate",
    "ccd_clamp",
    "ccd_emit",
    "ccd_emit_persistent",
    "ccd_emit_copy_persistent",
    "record_color_degrees",
    "reuse_all_manifolds",
    "reuse_all_manifolds_persistent",
    "convex_classify",
    "convex_classify_persistent",
    "convex_bucket",
    "convex_write_args",
    "convex_sat_small",
    "convex_sat_large",
    "convex_manifold",
    "convex_manifold_persistent",
    // Vehicle controller (slang/kernels/vehicle_step.slang).
    "vehicle_input",
    "wheel_query",
    "vehicle_link",
    "vehicle_prepare",
    "vehicle_iterate",
    "vehicle_loads",
    "vehicle_loads_persistent",
    "vehicle_post",
    "raycast_batch",
    "wheel_soil",
    "wheel_soil_press",
    // Characters, in-step queries, projectiles (slang/kernels/character_step.slang).
    "char_move",
    "char_post",
    "query_batch",
    "projectile_step",
    // Soft bodies (slang/kernels/soft_step.slang).
    "soft_wake",
    "soft_begin",
    "soft_bounds",
    "soft_tri_planes",
    "soft_pairs",
    "soft_velocity",
    "soft_contact_lists",
    "soft_collide_nodes",
    "soft_collide_tris",
    "soft_primal",
    "soft_primal_fused",
    "soft_primal_bodies",
    "soft_chebyshev",
    "soft_mode",
    "soft_dual",
    "soft_plastic",
    "soft_break_groups",
    "soft_sleep",
    // Render poses for hosts (slang/kernels/pose_pack.slang).
    "pose_pack",
    // Directed debris (slang/kernels/guide_step.slang).
    "guide_scan",
    "guide_select",
    "guide_rank",
    "guide_plan",
    "guide_commit",
    // Deformable terrain MPM (slang/kernels/terrain_mpm.slang).
    "mpm_clear",
    "mpm_touch",
    "mpm_write_args",
    "mpm_count",
    "mpm_scan_cells",
    "mpm_scatter",
    "mpm_cell_sort",
    "mpm_payload",
    "mpm_p2g",
    "mpm_grid",
    "mpm_g2p",
    "mpm_activate_count",
    "mpm_activate_scan",
    "mpm_activate_emit",
    "mpm_activate_lower",
    "mpm_bake_bin",
    "mpm_bake_raise",
    "mpm_bake_header",
    "mpm_couple_clear",
    "mpm_couple_bin",
    "mpm_couple_gather",
    "mpm_couple_apply",
    "mpm_couple_emit",
    "mpm_couple_finish",
    "mpm_parcels",
    "mpm_deposit_raise",
    "mpm_deposit_header",
    "mpm_source",
    "mpm_absorb_init",
    "mpm_geostatic",
    "mpm_absorb_faces",
    "mpm_bake_shift",
    "mpm_bake_edge_clear",
    "mpm_bake_edge_count",
    "mpm_bake_edge_scan",
    "mpm_bake_edge_scatter",
    "mpm_bake_edge_sort",
    "mpm_source_surface",
    "mpm_grow_shift",
    "mpm_wheel_loads",
    "mpm_wheel_mass",
    "mpm_parcels_land",
    "mpm_pass",
    "mpm_sleep_wheels",
    "mpm_sleep_ring",
    "mpm_sleep_dilate",
    "mpm_sleep_touch",
    "mpm_pool_reserve",
    "mpm_pool_top",
    "mpm_pool_trim",
    "mpm_pool_holes_count",
    "mpm_pool_holes_scan",
    "mpm_pool_holes_list",
    "mpm_pool_finish",
    "mpm_parcels_pack",
    "mpm_parcels_unpack",
    // Terrain look-ahead (slang/kernels/terrain_watch.slang).
    "terrain_watch_energy",
    "terrain_watch_pick",
    "terrain_watch_write",
    // Render-only terrain surface (slang/kernels/terrain_surface.slang).
    "terrain_surface_clear",
    "terrain_surface_shift",
    "terrain_surface_shift_mean",
    "terrain_surface_bin",
    "terrain_surface_resolve",
    "terrain_surface_debris",
    "terrain_surface_gather",
    "terrain_surface_gather_parcels",
    "terrain_surface_publish",
    // Contact events (P4), canonical and persistent storage.
    "contact_events",
    "contact_events_persistent",
    // Overlap queries (P5) and explosions.
    "overlap_query",
    "explode",
    // Motion locks (P3).
    "lock_predict",
    "lock_project",
];

/// Entries built for WGSL and CUDA only (SPIR-V aliases `broadphase_grid` to
/// `broadphase_query`).
pub const WRAPPERS: &[&str] = &["broadphase_grid"];

/// A module of several entries under one name: its source under `slang/kernels/` and the
/// entries; compiled without defines.
pub struct Module {
    pub name: &'static str,
    pub source: &'static str,
    pub entries: &'static [&'static str],
}

pub const MODULES: &[Module] = &[
    // Explicit vehicles in the World (engine-world `explicit_vehicles.rs`).
    Module {
        name: "vehicle_coupling",
        source: "vehicle_coupling.slang",
        entries: &[
            "cpl_bounds", "cpl_plan", "cpl_share", "cpl_loads", "cpl_loads_end", "cpl_emit", "cpl_emit_end", "cpl_query", "cpl_sleep_mask", "cpl_scan",
        ],
    },
    // Soft-body skinning.
    Module { name: "soft_skin", source: "soft_skin.slang", entries: &["soft_skin_vertices", "soft_skin_faces", "soft_skin_normals"] },
    // The extent of each buffer's used words (compact snapshots).
    Module { name: "state_extent", source: "state_extent.slang", entries: &["state_extent"] },
    // Mass, momentum and kinetic energy of the moving bodies.
    Module { name: "motion_totals", source: "motion_totals.slang", entries: &["motion_totals"] },
    // The least a timed pass can run.
    Module { name: "gpu_mark", source: "gpu_mark.slang", entries: &["gpu_mark"] },
];

/// The file under `slang/kernels/` that defines `entry`.
pub fn source(entry: &str) -> &'static str {
    if entry == "vehicle_loads_persistent" {
        return "vehicle_step_persistent.slang";
    }
    if crate::rigid::VEHICLE_ENTRIES.contains(&entry) {
        return "vehicle_step.slang";
    }
    if crate::rigid::CHARACTER_ENTRIES.contains(&entry) {
        return "character_step.slang";
    }
    if entry.starts_with("soft_") {
        return "soft_step.slang";
    }
    if entry == "pose_pack" {
        return "pose_pack.slang";
    }
    if entry.starts_with("guide_") {
        return "guide_step.slang";
    }
    if entry.starts_with("mpm_") {
        return "terrain_mpm.slang";
    }
    if entry.starts_with("terrain_surface_") {
        return "terrain_surface.slang";
    }
    if entry.starts_with("terrain_watch_") {
        return "terrain_watch.slang";
    }
    if entry.starts_with("convex_") {
        return if entry.ends_with("_persistent") { "convex_persistent.slang" } else { "convex_step.slang" };
    }
    if entry.ends_with("_copy_persistent") {
        "reuse_copy.slang"
    } else if entry.ends_with("_persistent") {
        "persistent_solve.slang"
    } else if entry.ends_with("_compact")
        || entry == "pack_solver_contacts"
        || entry == "clear_solver_contacts"
    {
        "compact_solve.slang"
    } else {
        "world_step.slang"
    }
}
