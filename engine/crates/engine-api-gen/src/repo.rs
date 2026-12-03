//! This repository's inputs and outputs: which files are read and which are written.

use crate::parse::Sources;
use crate::Api;
use std::path::{Path, PathBuf};

/// Declarations exported under another name (`pub use ... as` in engine-world's lib.rs).
const EXPORTED_AS: &[(&str, &str)] = &[("CollisionFilter", "Filter")];

/// What the hand-written parts of the bindings return (a polled frame's contents).
const EXTRA_TYPES: &[&str] = &["BodyStateRead", "RayBatchResult"];

const VEHICLES: &str = "vehicles join the generated API as `vehicle`, in their own change";
const DESTRUCTION: &str = "destruction joins the generated API in its own change";
const CHARACTERS: &str = "characters and projectiles join the generated API in their own change";
const TERRAIN: &str = "terrain joins the generated API in its own change";
const GUIDANCE: &str = "guidance joins the generated API in its own change";
const GPU: &str = "a GPU object or a native wait: each binding hands out its own";
const FRAME: &str = "stepping and frames are written per binding (non-blocking in the browser)";
const INTERNAL: &str = "engine diagnostics, not part of the public API";

/// Methods that stay Rust-only on purpose (a name or a `*` pattern), each with why. A
/// method is otherwise bound as soon as its types can cross.
const RUST_ONLY: &[(&str, &str)] = &[
    ("new", "each binding has its own constructor (the device differs)"),
    ("*explicit*", VEHICLES),
    ("*vehicle*", VEHICLES),
    ("soft_*", VEHICLES),
    ("set_soft_settings", VEHICLES),
    ("*destructible*", DESTRUCTION),
    ("*assembly*", DESTRUCTION),
    ("detonate", DESTRUCTION),
    ("*character*", CHARACTERS),
    ("spawn_projectile", CHARACTERS),
    ("terrain_*", TERRAIN),
    ("enable_terrain", TERRAIN),
    ("*height_field*", TERRAIN),
    ("*guid*", GUIDANCE),
    ("device", GPU),
    ("queue", GPU),
    ("gpu_context", GPU),
    ("sim", GPU),
    ("sim_mut", GPU),
    ("export_poses", GPU),
    ("completed_pose_export", GPU),
    ("prewarm*", GPU),
    ("last_submit_instant", GPU),
    ("step", FRAME),
    ("step_sync", FRAME),
    ("poll*", FRAME),
    ("can_step_without_waiting", FRAME),
    ("cast_ray_blocking", "waits on the GPU: `cast_rays` is the non-blocking form"),
    ("read_body_state", "waits on the GPU: each binding has its own non-blocking read"),
    ("read_transforms", "waits on the GPU: each binding has its own non-blocking read"),
    ("begin_body_read", "a read in flight holds a GPU buffer: written per binding"),
    ("save_state*", "a snapshot holds GPU-sized state: written per binding"),
    ("restore_state", "a snapshot holds GPU-sized state: written per binding"),
    ("import_snapshot", "a snapshot holds GPU-sized state: written per binding"),
    ("draw", "debug drawing takes a callback object"),
    ("counters", INTERNAL),
    ("measure_state", INTERNAL),
    ("profile_ms", INTERNAL),
    ("settle_uploads", INTERNAL),
    ("carry_rest", INTERNAL),
    ("set_carry_rest", INTERNAL),
    ("readbacks_in_flight", INTERNAL),
    ("enable_sleep_archive", INTERNAL),
    ("reserve_moving_radius", INTERNAL),
    ("tick_gpu_ms", INTERNAL),
    ("last_step_gpu_*", INTERNAL),
    ("set_gpu_timing", INTERNAL),
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("directory entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            rust_files(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

/// `(path relative to engine/, text)` of every source the API is read from: the World's
/// crate, and the shared types it re-exports.
pub fn sources(engine: &Path) -> Vec<(String, String)> {
    let mut paths = Vec::new();
    rust_files(&engine.join("crates/engine-world/src"), &mut paths);
    paths.push(engine.join("crates/engine-schema/src/convex.rs"));
    paths.push(engine.join("crates/engine-schema/src/convex_api.rs"));
    paths
        .iter()
        .filter(|p| !p.to_string_lossy().ends_with("_tests.rs"))
        .map(|p| {
            let rel = p.strip_prefix(engine).expect("under engine/").to_string_lossy().replace('\\', "/");
            (rel, std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
        })
        .collect()
}

/// The World's API as the sources under `engine` declare it.
pub fn api(engine: &Path) -> Result<Api, String> {
    let files = sources(engine);
    Api::parse(&Sources { files: &files, receiver: "World", exported_as: EXPORTED_AS, extra_types: EXTRA_TYPES, rust_only: RUST_ONLY })
}

/// The JavaScript names of the `WebWorld` methods written by hand in engine-world-wasm
/// (everything but its `generated/` folder). The generated glue leaves these out: a
/// method moves to the generated API by deleting its hand-written one.
pub fn hand_written_wasm(engine: &Path) -> std::collections::BTreeSet<String> {
    let mut paths = Vec::new();
    rust_files(&engine.join("crates/engine-world-wasm/src"), &mut paths);
    let mut names = std::collections::BTreeSet::new();
    for p in paths.iter().filter(|p| !p.components().any(|c| c.as_os_str() == "generated")) {
        let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        let file = syn::parse_file(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
        for item in &file.items {
            let syn::Item::Impl(i) = item else { continue };
            let on_world = matches!(&*i.self_ty, syn::Type::Path(t) if t.path.is_ident("WebWorld"));
            if !on_world || !i.attrs.iter().any(|a| a.path().is_ident("wasm_bindgen")) {
                continue;
            }
            for it in &i.items {
                let syn::ImplItem::Fn(f) = it else { continue };
                if !matches!(f.vis, syn::Visibility::Public(_)) {
                    continue;
                }
                let mut name = f.sig.ident.to_string();
                for a in f.attrs.iter().filter(|a| a.path().is_ident("wasm_bindgen")) {
                    let _ = a.parse_nested_meta(|m| {
                        if m.path.is_ident("js_name") {
                            let v = m.value()?;
                            name = match v.parse::<syn::Ident>() {
                                Ok(id) => id.to_string(),
                                Err(_) => v.parse::<syn::LitStr>()?.value(),
                            };
                        } else if let Ok(v) = m.value() {
                            let _ = v.parse::<syn::Lit>();
                        }
                        Ok(())
                    });
                }
                names.insert(name);
            }
        }
    }
    names
}

/// The C ABI's header (cbindgen writes it from engine-ffi).
pub const C_HEADER: &str = "crates/engine-ffi/include/rubble.h";

/// The generated API reference.
pub const REFERENCE: &str = "docs/api-reference.md";

/// Bound methods whose C function is the same operation under another name than
/// [`crate::names::c_function`] gives. Each was checked against the C function's comment
/// and its body in engine-ffi (it calls this method and nothing else of the World).
pub const C_RENAMED: &[(&str, &str)] = &[
    // Box3D's spelling, `b3World_OverlapAABB`.
    ("overlap_aabb", "rbWorld_OverlapAABB"),
    // A body's setting, so C puts it on the body.
    ("set_body_move_reports", "rbBody_SetMoveReports"),
];

/// Bound methods the C ABI has no function for (yet). Exact: the parity test fails when
/// one gains a function or stops being a bound method, so the list only shrinks by
/// being kept true. Near misses that are not the same operation stay here:
/// `rbShape_SetFriction` sets two fields of `shape_set_surface_material`'s material,
/// `rbCreate*Joint` are one function per joint kind where Rust has `create_joint`.
pub const C_MISSING: &[&str] = &[
    "body_apply_mass_from_shapes",
    "body_at",
    "body_count",
    "body_damping",
    "body_gravity_scale",
    "body_initial_transform",
    "body_is_bullet",
    "body_local_center",
    "body_motion_locks",
    "body_name",
    "body_set_bullet",
    "body_set_type",
    "body_set_velocity",
    "body_shapes",
    "create_joint",
    "create_shape",
    "create_transformed_box_shape",
    "create_transformed_hull_shape",
    "joint_set_linear_penalty",
    "joint_user_data",
    "owned_body",
    "set_material_slot",
    "set_readback_poses",
    "shape_body",
    "shape_collider",
    "shape_filter",
    "shape_geometry",
    "shape_mesh",
    "shape_set_surface_material",
    "shape_surface_material",
    "shape_user_data",
    "step_count",
    "user_data",
];

/// Every `rb*` function of the C header.
pub fn c_functions(engine: &Path) -> Result<Vec<crate::cxx::CFunction>, String> {
    let text = std::fs::read_to_string(engine.join(C_HEADER)).map_err(|e| format!("{C_HEADER}: {e}"))?;
    crate::cxx::functions(&text)
}

/// How the bound methods meet the C ABI.
#[derive(Clone, Debug, Default)]
pub struct CParity {
    /// Each bound method's C function, `None` for one in [`C_MISSING`].
    pub names: std::collections::BTreeMap<String, Option<String>>,
    /// Every way [`C_RENAMED`] and [`C_MISSING`] disagree with the methods and the header.
    pub problems: Vec<String>,
}

/// The C function of every bound method of `api` among `functions`, by [`C_RENAMED`],
/// else by [`crate::names::c_function`]'s rule, else none when [`C_MISSING`] says so.
pub fn c_parity(api: &Api, functions: &[crate::cxx::CFunction]) -> CParity {
    c_parity_with(api, functions, C_RENAMED, C_MISSING)
}

/// [`c_parity`] with the two lists given (for tests of the check itself).
pub fn c_parity_with(api: &Api, functions: &[crate::cxx::CFunction], renamed: &[(&str, &str)], missing: &[&str]) -> CParity {
    use std::collections::{BTreeMap, BTreeSet};
    let have: BTreeSet<&str> = functions.iter().map(|f| f.name.as_str()).collect();
    let bound: BTreeSet<&str> = api.methods.iter().map(|m| m.name.as_str()).collect();
    let mut problems = Vec::new();
    let mut renames: BTreeMap<&str, &str> = BTreeMap::new();
    for &(m, f) in renamed {
        if renames.insert(m, f).is_some() {
            problems.push(format!("C_RENAMED lists `{m}` twice"));
        }
        if !bound.contains(m) {
            problems.push(format!("C_RENAMED lists `{m}`, which is not a bound method of World: remove it"));
        }
        if !have.contains(f) {
            problems.push(format!("C_RENAMED maps `{m}` to `{f}`, which {C_HEADER} does not declare: remove or correct it"));
        }
        if crate::names::c_function(m) == f {
            problems.push(format!("C_RENAMED maps `{m}` to `{f}`, which the naming rule gives already: remove it"));
        }
        if missing.contains(&m) {
            problems.push(format!("`{m}` is in both C_RENAMED and C_MISSING"));
        }
    }
    let mut seen = BTreeSet::new();
    for &m in missing {
        if !seen.insert(m) {
            problems.push(format!("C_MISSING lists `{m}` twice"));
        }
        if !bound.contains(m) {
            problems.push(format!("C_MISSING lists `{m}`, which is not a bound method of World: remove it"));
        }
        let rule = crate::names::c_function(m);
        if have.contains(rule.as_str()) {
            problems.push(format!("C_MISSING lists `{m}`, but {C_HEADER} now declares `{rule}`: remove it"));
        }
    }
    let mut names = BTreeMap::new();
    let mut users: BTreeMap<String, &str> = BTreeMap::new();
    for m in &api.methods {
        let c = renames.get(m.name.as_str()).map(|f| (*f).to_owned()).unwrap_or_else(|| crate::names::c_function(&m.name));
        let found = have.contains(c.as_str());
        if found {
            if let Some(other) = users.insert(c.clone(), &m.name) {
                problems.push(format!("`{other}` and `{}` both map to `{c}`", m.name));
            }
        } else if !missing.contains(&m.name.as_str()) {
            problems.push(format!(
                "`{}` has no C function `{c}`: add it to engine-ffi, map the real name in C_RENAMED, or list the method in C_MISSING",
                m.name
            ));
        }
        names.insert(m.name.clone(), found.then_some(c));
    }
    CParity { names, problems }
}

/// The header of every generated file.
fn header(comment: &str) -> String {
    format!(
        "{comment} Generated by engine-api-gen from the Rust `World` (engine/crates/engine-world). Do not edit:\n\
         {comment} change the Rust and run `BLESS=1 cargo test -p engine-api-gen` (engine/docs/unified-bindings.md).\n"
    )
}

/// Every generated file as `(path relative to engine/, contents)`.
pub fn outputs(engine: &Path) -> Result<Vec<(String, String)>, String> {
    let api = api(engine)?;
    let hand = hand_written_wasm(engine);
    // The wasm glue carries every bound method that has no hand-written one.
    let generated: Vec<&crate::Method> =
        api.methods.iter().filter(|m| !hand.contains(&crate::names::camel(&m.name))).collect();
    let c_header = std::fs::read_to_string(engine.join(C_HEADER)).map_err(|e| format!("{C_HEADER}: {e}"))?;
    let functions = crate::cxx::functions(&c_header)?;
    let parity = c_parity(&api, &functions);
    let cxx: std::collections::BTreeMap<String, String> = crate::cxx::methods(&functions).into_iter().collect();
    Ok(vec![
        (
            "crates/engine-ffi/include/rubble.hpp".into(),
            crate::cxx::header(&c_header, &header("//"))?,
        ),
        (REFERENCE.into(), crate::reference::markdown(&api, &hand, &parity.names, &cxx)),
        (
            "crates/engine-world-wasm/src/generated/world_api.rs".into(),
            crate::wasm::glue(&api, &generated, &header("//")),
        ),
        (
            "crates/engine-webgpu/types/rubble-world.d.ts".into(),
            crate::ts::declarations(&api, &generated, &header("//")),
        ),
    ])
}
