// The engine-webgpu kernels' compile: every Slang entry this crate runs, to SPIR-V and
// WGSL, into a directory (`spirv/`, `spirv_entries.txt`, `wgsl/`). `include!`d by
// build.rs (the embedded kernels: release, the C library, wasm) and by lib.rs's
// kernel_store (the kernels compiled at run time: the fast profile on native, so a
// kernel edit compiles no Rust): one compile, the same bytes either way. No `use` lines
// here: the including file brings anyhow's Context and Result, engine_slang_build's
// compile functions, Path and PathBuf, wgsl_loop_cap.rs and explicit_post.rs.

/// What a compile leaves besides the files in OUT_DIR: the `cargo:warning` lines and
/// the entries whose WGSL compiled (for `direct_wgsl.rs`, which names OUT_DIR paths).
pub(crate) struct Compiled {
    pub(crate) warnings: Vec<String>,
    pub(crate) wgsl_ok: Vec<String>,
}

/// Every slangc compile of this crate into `out_dir` (`spirv/`, `spirv_entries.txt`,
/// `wgsl/`).

pub(crate) fn compile_all(slang_root: &Path, out_dir: &Path) -> Result<Compiled> {
    let out = out_dir.join("spirv");
    std::fs::create_dir_all(&out)?;
    let mut warnings = Vec::new();
    let abi = slang_root.join("kernels/abi_probe.slang");
    compile(
        &abi,
        "abi_roundtrip",
        SlangTarget::Spirv,
        &out.join("abi_roundtrip.spv"),
        &[],
    )?;

    let mut ok = vec!["abi_roundtrip".to_string()];
    let mut failed = Vec::new();
    // Direct Slang → WGSL. `ENGINE_WGSL` switches atomic slots to Atomic<uint>
    // (physics/atomics.slang); the WGSL is embedded so wasm32 needs no filesystem.
    let wgsl_dir = out_dir.join("wgsl");
    std::fs::create_dir_all(&wgsl_dir)?;
    let mut wgsl_ok = Vec::new();
    let mut wgsl_failed = Vec::new();
    let wgsl_entries: Vec<&str> = engine_kernel_manifest::world::ENTRIES
        .iter()
        .copied()
        .chain(engine_kernel_manifest::world::WRAPPERS.iter().copied())
        .collect();
    // The SPIR-V and the WGSL of every world entry in one compile_many: the entries of
    // one source and target in a few processes, each parsing the source once (the same
    // outputs as a compile each), both targets at once.
    let spv_sources: Vec<PathBuf> = engine_kernel_manifest::world::ENTRIES.iter().map(|e| slang_root.join("kernels").join(engine_kernel_manifest::world::source(e))).collect();
    let spv_dests: Vec<PathBuf> = engine_kernel_manifest::world::ENTRIES.iter().map(|e| out.join(format!("{e}.spv"))).collect();
    let wgsl_sources: Vec<PathBuf> = wgsl_entries.iter().map(|e| slang_root.join("kernels").join(engine_kernel_manifest::world::source(e))).collect();
    let wgsl_dests: Vec<PathBuf> = wgsl_entries.iter().map(|e| wgsl_dir.join(format!("{e}.wgsl"))).collect();
    let mut jobs: Vec<Compile> = Vec::new();
    for (k, entry) in engine_kernel_manifest::world::ENTRIES.iter().enumerate() {
        jobs.push(Compile {
            source: &spv_sources[k],
            entry,
            stage: "compute",
            target: SlangTarget::Spirv,
            out: &spv_dests[k],
            include_dirs: &[],
            defines: &[],
        });
    }
    for (k, entry) in wgsl_entries.iter().enumerate() {
        jobs.push(Compile {
            source: &wgsl_sources[k],
            entry,
            stage: "compute",
            target: SlangTarget::Wgsl,
            out: &wgsl_dests[k],
            include_dirs: &[],
            defines: &[("ENGINE_WGSL", "1")],
        });
    }
    let mut results = compile_many(&jobs).into_iter();
    let spirv: Vec<Result<()>> = results.by_ref().take(engine_kernel_manifest::world::ENTRIES.len()).collect();
    let wgsl: Vec<Result<()>> = results.collect();
    for (entry, result) in engine_kernel_manifest::world::ENTRIES.iter().zip(spirv) {
        match result {
            Ok(()) => ok.push((*entry).to_string()),
            Err(e) => {
                warnings.push(format!("SPIR-V skip {entry}: {e}"));
                failed.push((*entry).to_string());
            }
        }
    }
    // Alias for phase-graph name used by Metal. Not conditional on the alias being
    // absent: a reused OUT_DIR already holds it, and the entry list must not change.
    let query = out.join("broadphase_query.spv");
    let grid = out.join("broadphase_grid.spv");
    if query.is_file() {
        std::fs::copy(&query, &grid)?;
        ok.push("broadphase_grid".to_string());
    }

    std::fs::write(out_dir.join("spirv_entries.txt"), ok.join("\n") + "\n")?;
    if !failed.is_empty() {
        warnings.push(format!(
            "SPIR-V failed for {} entries: {}",
            failed.len(),
            failed.join(", ")
        ));
    }
    for (entry, result) in wgsl_entries.iter().zip(wgsl) {
        match result {
            Ok(()) => wgsl_ok.push((*entry).to_string()),
            Err(e) => {
                warnings.push(format!("WGSL skip {entry}: {e}"));
                wgsl_failed.push(*entry);
            }
        }
    }
    // The World's modules of several entries: one standalone WGSL module each.
    for m in engine_kernel_manifest::world::MODULES {
        let entries: Vec<(&str, &str)> = m.entries.iter().map(|&e| (e, "compute")).collect();
        compile_entries_to(&slang_root.join("kernels").join(m.source), &entries, SlangTarget::Wgsl, &wgsl_dir.join(format!("{}.wgsl", m.name)), &[], &[])
            .with_context(|| format!("slangc failed for {}", m.source))?;
    }
    // Every explicit module is regenerated below: clear the previous build's, so a
    // module that no longer exists does not linger in the output directory (the loop-cap
    // test reads every `explicit_*.wgsl` there).
    for entry in std::fs::read_dir(&wgsl_dir)?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with("explicit_") && name.ends_with(".wgsl") {
            std::fs::remove_file(entry.path())?;
        }
    }
    // Vehicle–vehicle contact: the plan passes (one module each) and the contact
    // groups' entry at the frame module's four variants.
    let mut vv: Vec<(String, &str, Vec<(&str, &str)>)> = ["bounds", "pairs", "group"]
        .iter()
        .map(|p| {
            (
                format!("explicit_beams_vv_{p}"),
                "",
                vec![("ENGINE_WGSL", "1")],
            )
        })
        .collect();
    // The frame module (`ExplicitBeamsGpu`, entry `explicit_beams_frame`), the same
    // with 512 lanes per vehicle for large vehicles, and the wide passes, one module per
    // entry point (aux: a workgroup a vehicle of 512 lanes; nodes and hits with slide nodes,
    // EB_SLIDES: explicit::WIDE_SLIDES_PASSES). Their barriers order storage only: Slang
    // lowers DeviceMemoryBarrierWithGroupSync with a texture barrier naga rejects (and an
    // empty statement Safari's parser rejects): `explicit_post` keeps storage and workgroup ones.
    vv.push(("explicit_beams".to_string(), "explicit_beams_frame", vec![("ENGINE_WGSL", "1")]));
    vv.push(("explicit_beams_wide".to_string(), "explicit_beams_frame", vec![("ENGINE_WGSL", "1"), ("EB_LANES", "512")]));
    // With wings, the fuselage drag and command beams (EB_AERO), at both lane counts:
    // the modules above stay those of vehicles without them.
    vv.push(("explicit_beams_aero".to_string(), "explicit_beams_frame", vec![("ENGINE_WGSL", "1"), ("EB_LANES", "256"), ("EB_AERO", "1")]));
    vv.push(("explicit_beams_aero_wide".to_string(), "explicit_beams_frame", vec![("ENGINE_WGSL", "1"), ("EB_LANES", "512"), ("EB_AERO", "1")]));
    for pass in ["begin", "rebase", "nodes", "beams", "tris", "end", "close", "hits", "centred_beams", "centred_nodes", "aux"] {
        let defines = [vec![("ENGINE_WGSL", "1")], match pass { "aux" => vec![("EB_LANES", "512")], "nodes" | "hits" => vec![("EB_SLIDES", "1")], _ => vec![] }].concat();
        vv.push((format!("explicit_beams_wide_{pass}"), "", defines));
    }
    // Vehicle sleep's awake list (engine_kernel_manifest::explicit::SLEEP_LIST).
    vv.push((
        "explicit_beams_sleep_list".to_string(),
        "",
        vec![("ENGINE_WGSL", "1"), ("EB_SLEEP_LIST", "1")],
    ));
    for (name, lanes, aero) in [
        ("explicit_beams_contact", "256", false),
        ("explicit_beams_contact_wide", "512", false),
        ("explicit_beams_contact_aero", "256", true),
        ("explicit_beams_contact_aero_wide", "512", true),
    ] {
        let mut d = vec![("ENGINE_WGSL", "1"), ("EB_LANES", lanes)];
        if aero {
            d.push(("EB_AERO", "1"));
        }
        // The solo vehicles' frame (the frame entry with EB_VV_SOLO), and the same
        // with the contact groups past the vehicles (EB_VV_GROUPS).
        d.push(("EB_VV_SOLO", "1"));
        vv.push((
            name.replace("contact", "solo"),
            "explicit_beams_frame",
            d.clone(),
        ));
        d.push(("EB_VV_GROUPS", "1"));
        // The groups of at most four members here (EB_VV_SMALL_ONLY), the larger ones
        // in their own module (EB_VV_BIG_ONLY, entry explicit_beams_contact):
        // engine_exec::explicit_plan Kernel::ContactBig.
        let mut small = d.clone();
        small.push(("EB_VV_SMALL_ONLY", "1"));
        vv.push((name.to_string(), "explicit_beams_frame", small));
        d.push(("EB_VV_BIG_ONLY", "1"));
        vv.push((name.replace("contact", "contact_big"), "explicit_beams_contact", d));
    }
    // (The explicit modules compile in parallel, as the baseline's: each a slangc of its own.)
    for r in par_map(&vv, |(name, entry, defines)| -> Result<()> {
        let out = wgsl_dir.join(format!("{name}.wgsl"));
        let entry = if entry.is_empty() { name.as_str() } else { entry };
        compile_with_defines(&explicit_beams_source(slang_root), entry, SlangTarget::Wgsl, &out, &[], defines)?;
        explicit_post(&out)
    }) {
        r?;
    }
    // The sixteen frame and contact modules again without surface contact
    // (EB_NO_SURFACE, the `_nosurf` names; engine_kernel_manifest::explicit::Kernel::module_for):
    // the host runs them when no vehicle of the upload has it, so a browser's first
    // load compiles the frame kernels without the surface pass (feature_query and the
    // pair path).
    const W: (&str, &str) = ("ENGINE_WGSL", "1");
    const L256: (&str, &str) = ("EB_LANES", "256");
    const L512: (&str, &str) = ("EB_LANES", "512");
    const AERO: (&str, &str) = ("EB_AERO", "1");
    const SOLO: (&str, &str) = ("EB_VV_SOLO", "1");
    const GROUPS: (&str, &str) = ("EB_VV_GROUPS", "1");
    const SMALL: (&str, &str) = ("EB_VV_SMALL_ONLY", "1");
    const BIG: (&str, &str) = ("EB_VV_BIG_ONLY", "1");
    const F: &str = "explicit_beams_frame";
    const C: &str = "explicit_beams_contact";
    let frames: [(&str, &str, &[(&str, &str)]); 16] = [
        ("explicit_beams", F, &[W]),
        ("explicit_beams_wide", F, &[W, L512]),
        ("explicit_beams_aero", F, &[W, L256, AERO]),
        ("explicit_beams_aero_wide", F, &[W, L512, AERO]),
        ("explicit_beams_solo", F, &[W, L256, SOLO]),
        ("explicit_beams_solo_wide", F, &[W, L512, SOLO]),
        ("explicit_beams_solo_aero", F, &[W, L256, AERO, SOLO]),
        ("explicit_beams_solo_aero_wide", F, &[W, L512, AERO, SOLO]),
        ("explicit_beams_contact", F, &[W, L256, SOLO, GROUPS, SMALL]),
        ("explicit_beams_contact_wide", F, &[W, L512, SOLO, GROUPS, SMALL]),
        ("explicit_beams_contact_aero", F, &[W, L256, AERO, SOLO, GROUPS, SMALL]),
        ("explicit_beams_contact_aero_wide", F, &[W, L512, AERO, SOLO, GROUPS, SMALL]),
        ("explicit_beams_contact_big", C, &[W, L256, SOLO, GROUPS, BIG]),
        ("explicit_beams_contact_big_wide", C, &[W, L512, SOLO, GROUPS, BIG]),
        ("explicit_beams_contact_big_aero", C, &[W, L256, AERO, SOLO, GROUPS, BIG]),
        ("explicit_beams_contact_big_aero_wide", C, &[W, L512, AERO, SOLO, GROUPS, BIG]),
    ];
    for r in par_map(&frames, |&(name, entry, defines)| -> Result<()> {
        let out = wgsl_dir.join(format!("{name}_nosurf.wgsl"));
        let mut d = defines.to_vec();
        d.push(("EB_NO_SURFACE", "1"));
        compile_with_defines(&explicit_beams_source(slang_root), entry, SlangTarget::Wgsl, &out, &[], &d)?;
        explicit_post(&out)
    }) {
        r?;
    }
    // Twelve of the sixteen with surface contact but without the World's coupling
    // (EB_NO_COUPLING, the `_nocpl` names; explicit_beams_gpu::frame_module): the surface
    // pass without its proxy paths, for an upload that has no coupling room.
    for r in par_map(&frames, |&(name, entry, defines)| -> Result<()> {
        // (Not the large groups' modules: a fleet of more than four vehicles without
        // coupling runs the shipped ones.)
        if name.contains("contact_big") {
            return Ok(());
        }
        let out = wgsl_dir.join(format!("{name}_nocpl.wgsl"));
        let mut d = defines.to_vec();
        d.push(("EB_NO_COUPLING", "1"));
        compile_with_defines(&explicit_beams_source(slang_root), entry, SlangTarget::Wgsl, &out, &[], &d)?;
        explicit_post(&out)
    }) {
        r?;
    }
    // A fleet with surface contact on the frame modules (no contact groups): the frame
    // in segments, a step each (EB_FRAME_SEG, `<module>_seg`), with the surface pass
    // as its own small pipelines between them (EB_SURF_PIPE: the prep, then per kind
    // its find and its apply; engine_kernel_manifest::explicit::Kernel::FrameSeg, Surf). A
    // browser compiles these in seconds; the frame with the pass in it took minutes.
    let segs: [(&str, &[(&str, &str)]); 4] = [
        ("explicit_beams_seg", &[W]),
        ("explicit_beams_wide_seg", &[W, L512]),
        ("explicit_beams_aero_seg", &[W, L256, AERO]),
        ("explicit_beams_aero_wide_seg", &[W, L512, AERO]),
    ];
    let mut jobs: Vec<(String, &str, Vec<(&str, &str)>)> = segs
        .iter()
        .map(|(name, defines)| {
            let mut d = defines.to_vec();
            d.push(("EB_FRAME_SEG", "1"));
            (name.to_string(), F, d)
        })
        .collect();
    jobs.push(("explicit_surface_prep".into(), "explicit_surface_prep", vec![W, ("EB_SURF_PIPE", "1")]));
    for (kind, tag) in [("1", "tri"), ("2", "seg"), ("3", "point"), ("4", "pair")] {
        for phase in ["find", "apply"] {
            jobs.push((
                format!("explicit_surface_{phase}_{tag}"),
                if phase == "find" { "explicit_surface_find" } else { "explicit_surface_apply" },
                vec![W, ("EB_SURF_PIPE", "1"), ("EB_SURF_KIND", kind)],
            ));
        }
    }
    // The split paths' modules (the split group path, self-collision split, the wide
    // passes' reused pair list, self split with vehicle contact): one list for every
    // host's build (engine_kernel_manifest::explicit::split_modules); and surface_fast_modules.
    for m in engine_kernel_manifest::explicit::split_modules().into_iter().chain(engine_kernel_manifest::explicit::fast_schedule_modules()) {
        jobs.push((m.name, m.entry, m.defines));
    }
    for r in par_map(&jobs, |(name, entry, defines)| -> Result<()> {
        let out = wgsl_dir.join(format!("{name}.wgsl"));
        compile_with_defines(&explicit_beams_source(slang_root), entry, SlangTarget::Wgsl, &out, &[], defines)?;
        explicit_post(&out)
    }) {
        r?;
    }
    // (The test-only modules, the frozen baseline and reference and the deterministic-hits
    // and ablation builds, are not compiled here: engine-webgpu's test_kernels_dir
    // compiles them when a test or a measurement asks, from
    // engine_kernel_manifest::explicit::test_modules.)
    // Tests only (tests/explicit_loop_cap.rs): the explicit kernels' Slang loop caps
    // (explicit_loop_cap.slang) on a runaway, read at run time.
    compile_with_defines(
        &slang_root.join("kernels/explicit_loop_cap_test.slang"),
        "explicit_loop_cap_test",
        SlangTarget::Wgsl,
        &wgsl_dir.join("loop_cap_test.wgsl"),
        &[],
        &[],
    )?;
    // MPM material probe (tests/mpm_material.rs): standalone, with its own bindings,
    // so it stays out of the world's pipeline table.
    compile_with_defines(
        &slang_root.join("kernels/mpm_material_probe.slang"),
        "mpm_material_probe",
        SlangTarget::Wgsl,
        &wgsl_dir.join("mpm_material_probe.wgsl"),
        &[],
        &[("ENGINE_WGSL", "1")],
    )?;
    if !wgsl_failed.is_empty() {
        warnings.push(format!("direct WGSL failed: {}", wgsl_failed.join(", ")));
    }
    Ok(Compiled { warnings, wgsl_ok })
}

/// An explicit-beams module as slangc wrote it, made ready to ship. Slang's storage
/// barrier carries a texture barrier naga rejects (and an empty statement Safari's
/// parser rejects): keep the storage and workgroup barriers. Every loop is capped:
/// a runaway loop stops, flagged, instead of holding the GPU. The shipped kernel
/// (`explicit_beams.slang`) caps its loops in its source (`EB_LOOP_CAP`, every
/// target; its modules call `ebLoopCapHit`); a module without them (the frozen
/// baseline and reference, or a measurement build of another source) is capped
/// here (`src/wgsl_loop_cap.rs`, `cap_explicit_loops`). Measurement builds only (in
/// their own target directory): `RUBBLE_EB_REF_UNCAPPED=1` leaves the frozen
/// reference modules (`explicit_ref_*`) uncapped, so `tests/explicit_beams_bitwise.rs`
/// compares the capped kernel with the uncapped one bit for bit.
fn explicit_post(out: &Path) -> Result<()> {
    let name = out.file_name().and_then(|n| n.to_str()).unwrap_or_default();
    let text = explicit_post_text(name, &std::fs::read_to_string(out)?).map_err(|e| anyhow::anyhow!("{}: {e}", out.display()))?;
    std::fs::write(out, text)?;
    Ok(())
}

/// The shipped explicit-beams modules' source: `explicit_beams.slang`; for
/// measurement builds only (each in its own target directory), `RUBBLE_EB_REF=1`
/// the frozen reference `explicit_beams_ref.slang` and `RUBBLE_EB_SRC=<file>` any
/// other file, so a before/after timing runs both kernels through the same pipelines.
fn explicit_beams_source(slang_root: &Path) -> PathBuf {
    if let Ok(f) = std::env::var("RUBBLE_EB_SRC") {
        return PathBuf::from(f);
    }
    if std::env::var("RUBBLE_EB_REF").is_ok_and(|v| v == "1") {
        slang_root.join("kernels/explicit_beams_ref.slang")
    } else {
        slang_root.join("kernels/explicit_beams.slang")
    }
}
