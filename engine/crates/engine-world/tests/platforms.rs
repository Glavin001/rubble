//! World's tests as one program: the same set on every platform.
//!
//! Every file of `tests/` that runs a World on a GPU is a module here, so that a platform needs
//! one build of them (`cargo test -p engine-world --test platforms`; `test = false` in
//! Cargo.toml, as `cargo test` already runs each file) and `tools/platform-tests/run.sh` runs
//! the same names on each: NVIDIA CUDA, Apple Metal, Vulkan, a browser. A file that is not here
//! is in [`ELSEWHERE`] with its reason; `tools/build-time/check.py` fails for one in neither.
//! What a platform skips is `tools/platform-tests/skips.txt`, each with its reason.

mod assembly;
mod awake_broadphase_scenes;
mod blast;
mod bridge_acceptance;
mod bridge_out;
mod broadside;
mod broadside_take;
mod bullets;
mod car_stands;
mod ccd_wake_city;
mod ccd_wake_unsorted;
mod city_scale;
mod compare;
mod contact_events;
mod contacts;
mod crush;
mod destruction;
mod drive_through;
mod equivalence;
mod floor_probe;
mod glass_tower_felling_probe;
mod gpu_timing;
mod grid_strike;
mod guidance;
mod heightfield;
mod host_state;
mod kernel_replay;
mod kill_bounds;
mod kinematic;
mod lab_api;
mod live_scale;
mod motion;
mod motion_totals;
mod move_reports;
mod outputs;
mod play_presets;
mod post_stabilization;
mod prewarm;
mod queries;
mod quiet_gate;
mod reactions;
mod rigid_scenes;
mod snapshot_import;
mod stress_block;
mod stress_models;
mod strike_prediction;
mod strike_through;
mod support_loss;
mod terrain;
mod terrain_fingerprint;
mod terrain_surface;
mod threshold;
mod timber_take;
mod timber_yard;
mod town_columns_probe;
mod town_solver_probe;
mod tuning;
mod unsupported_sleepers;
mod what_breaks;
mod wheel_loads;
mod world;

/// Files of `tests/` that are not shared, and why.
#[allow(dead_code)]
const ELSEWHERE: &[(&str, &str)] = &[
    ("api_types", "no GPU: the TypeScript generated from the Rust types"),
    ("api_wire", "no GPU: the wire form of the data types"),
    ("explicit_drive_world", "soft-body vehicles"),
    ("explicit_loop_budget", "soft-body vehicles"),
    ("explicit_sleep", "soft-body vehicles"),
    ("explicit_vehicle_broadphase", "soft-body vehicles"),
    ("explicit_vehicles", "soft-body vehicles"),
    ("explicit_world_digest", "soft-body vehicles"),
    ("kit_spawn_clearance", "no GPU: an exported kit's preflight"),
    ("surface_pairs", "soft-body vehicles"),
    ("vehicle_lab_mountain_shot", "soft-body vehicles"),
    ("vehicle_lab_piece_windows", "soft-body vehicles"),
    ("vehicle_lab_pose_time", "soft-body vehicles"),
    ("vehicle_lab_reset", "soft-body vehicles"),
    ("wheels_hit_bodies_world", "soft-body vehicles"),
];
