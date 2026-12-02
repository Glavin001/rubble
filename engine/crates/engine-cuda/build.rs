//! The shared rigid plan's kernels (`engine_kernel_manifest::rigid::PERSISTENT_ENTRIES`),
//! Slang → CUDA C++ in the browser's `ENGINE_WGSL` layout, then → a fatbin with
//! nvcc when it is installed. Emits `cuda_kernels.rs`: per entry the fatbin
//! (empty without nvcc), thread-group size and `SLANG_globalParams` field →
//! BIND slot. The explicit-beams modules, the terrain kernels and the World coupling's
//! (`vehicle_coupling.slang`) are built the same way by the functions below.
//!
//! `writes_indirect` marks the kernels whose body indexes `gIndirectArgs`: the
//! host reads binding 23 back only after one of them ran.
//!
//! Each fatbin holds SASS for `ENGINE_CUDA_SASS` (default `75,89`: T4, and the
//! Ada L4 / L40S / RTX 4090) so those GPUs load it without JIT, plus PTX for
//! `ENGINE_CUDA_ARCH` (default compute_75) that any newer GPU JIT-compiles.
//! Hosts without nvcc (macOS) still build and check the CUDA sources;
//! `ENGINE_CUDA_REQUIRE_PTX=1` turns a missing nvcc into a build error (CI,
//! Modal archives).

use anyhow::{anyhow, Context, Result};
use engine_kernel_manifest::rigid::{kernel_source, CANONICAL_ENTRIES, PERSISTENT_ENTRIES};
use engine_slang_build::cuda_layout::{compile_kernel, deferred_load_hazards, fatbin, CudaKernel};
use engine_slang_build::msl_layout::bind_slots;
use engine_slang_build::{find_nvcc, find_slangc};
use std::env;
use std::fmt::Write;
use std::path::PathBuf;

/// (reflection, CUDA source bytes, fatbin built, writes binding 23)
type Compiled = Result<(CudaKernel, u64, bool, bool)>;

fn main() -> Result<()> {
    engine_slang_build::report_slangc_for_cargo();
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let root = manifest.join("../../slang");
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    let dir = out_dir.join("cuda");
    std::fs::create_dir_all(&dir)?;
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_SASS");
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_LOAD_CACHE");
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_FMAD");
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_REQUIRE_PTX");
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_EXPLICIT_MODULES");

    let slangc = find_slangc()?;
    let nvcc = match find_nvcc() {
        Ok(p) => Some(p),
        Err(e) if env::var("ENGINE_CUDA_REQUIRE_PTX").as_deref() == Ok("1") => return Err(e),
        Err(_) => {
            println!("cargo:warning=nvcc not found: engine-cuda embeds CUDA sources without PTX (GPU tests skip)");
            None
        }
    };
    let arch = env::var("ENGINE_CUDA_ARCH").unwrap_or_else(|_| "compute_75".into());
    let sass_list = env::var("ENGINE_CUDA_SASS").unwrap_or_else(|_| "75,89".into());
    let sass: Vec<&str> = sass_list
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let kernels = root.join("kernels");
    let slots = bind_slots(&[
        kernels.join("world_step.slang"),
        kernels.join("convex_step.slang"),
        kernels.join("vehicle_step.slang"),
        kernels.join("character_step.slang"),
        root.join("physics/contact_storage.slang"),
    ])?;

    // The persistent host's entries; with `stress` also the canonical-contact host's (the
    // fracture world reads the contact rows as `Contact` records: `CudaSim::canonical`).
    let mut entries: Vec<&str> = PERSISTENT_ENTRIES.to_vec();
    if env::var_os("CARGO_FEATURE_STRESS").is_some() {
        entries.extend_from_slice(CANONICAL_ENTRIES);
    }
    // world_step entries are large and nvcc is slow: compile in parallel.
    let threads = engine_slang_build::build_jobs();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut compiled: Vec<(usize, Compiled)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(&entry) = entries.get(k) else {
                            break;
                        };
                        let cu = dir.join(format!("{entry}.cu"));
                        let r = compile_kernel(
                            &slangc,
                            &root,
                            &kernels.join(kernel_source(entry)),
                            entry,
                            &cu,
                        )
                        .and_then(|kernel| {
                            let source = std::fs::read_to_string(&cu)?;
                            // Slang keeps every global in the bank, so whether a
                            // kernel rewrites binding 23 comes from its body.
                            let writes_indirect = source.contains("gIndirectArgs_0)[");
                            let hazards = deferred_load_hazards(&source);
                            if !hazards.is_empty() {
                                anyhow::bail!(
                                    "{entry}: Slang's CUDA output reads a buffer element after storing to it \
                                     (use the value before the store in the .slang source):\n  {}",
                                    hazards.join("\n  ")
                                );
                            }
                            // A second entry for indirect dispatches, the workgroup counts
                            // read on the GPU (`{entry}_gs`, grid_stride_entry): CudaSim
                            // launches it without waiting for the stream.
                            std::fs::write(
                                &cu,
                                engine_slang_build::cuda_layout::grid_stride_entry(&source, entry)?,
                            )?;
                            if let Some(nvcc) = &nvcc {
                                fatbin(nvcc, &cu, &cu.with_extension("fatbin"), &arch, &sass)?;
                            }
                            Ok((kernel, source.len() as u64, nvcc.is_some(), writes_indirect))
                        });
                        done.push((k, r));
                    }
                    done
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    compiled.sort_by_key(|(k, _)| *k);

    let mut table = format!(
        "/// PTX virtual architecture in each fatbin (empty: no nvcc).\n\
         pub const PTX_ARCH: &str = {:?};\n\
         /// SASS architectures in each fatbin (`sm_XX`, no JIT on those GPUs).\n\
         pub const SASS_ARCHS: &[&str] = &{:?};\n\
         /// Rigid plan kernels: entry, CUDA source bytes, fatbin, threads, globals.\n\
         pub static CUDA_KERNELS: &[CudaKernel] = &[\n",
        if nvcc.is_some() { arch.as_str() } else { "" },
        if nvcc.is_some() {
            sass.clone()
        } else {
            Vec::new()
        }
    );
    for (k, r) in compiled {
        let entry = entries[k];
        let (kernel, cu_bytes, has_image, writes_indirect) = r?;
        let mut binds = String::new();
        let mut params_bytes = 0;
        for f in &kernel.fields {
            let slot = slots
                .get(&f.name)
                .ok_or_else(|| anyhow!("{entry}: global {} has no BIND slot", f.name))?;
            write!(binds, "({}, {}, {slot}), ", f.offset, f.size)?;
            params_bytes = params_bytes.max(f.offset + f.size);
        }
        let image = if has_image {
            format!(
                "include_bytes!({:?})",
                dir.join(format!("{entry}.fatbin")).display().to_string()
            )
        } else {
            "&[]".into()
        };
        writeln!(
            table,
            "    CudaKernel {{ entry: {entry:?}, cu_bytes: {cu_bytes}, image: {image}, threads: {:?}, params_bytes: {params_bytes}, writes_indirect: {writes_indirect}, binds: &[{binds}] }},",
            kernel.threads
        )?;
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("cuda_kernels.rs"), table)?;
    terrain_kernels(&slangc, nvcc.as_deref(), &arch, &sass, &root, &out_dir)?;
    explicit_kernels(&slangc, nvcc.as_deref(), &arch, &sass, &root, &out_dir)?;
    coupling_kernels(&slangc, nvcc.as_deref(), &arch, &sass, &root, &out_dir)?;
    if env::var_os("CARGO_FEATURE_STRESS").is_some() {
        let shaders = manifest.join("../../stress-oracle/crates/stress-gpu/shaders");
        println!("cargo:rerun-if-changed={}", shaders.display());
        fracture_kernels(nvcc.as_deref(), &arch, &sass, &shaders, &out_dir)?;
    }
    Ok(())
}

/// The stress solver's modules the fracture world runs (stress-gpu `GpuFracture`,
/// `EngineIngest`, `BlastFrame`, `FractureLog`; engine/docs/world-on-cuda.md, C6): every
/// compute entry of each, found in its source.
const FRACTURE_MODULES: &[&str] = &[
    "coupling",
    "fracture",
    "fracture_log",
    "blast_fracture",
    "blast_topology",
    "blast_material",
    "blast_native",
    "blast_native_wide",
    "blast_wide_gate",
    "blast_motion",
    "blast_cgls",
    "blast_virial",
    "blast_view",
];

/// The compute entries a stress shader declares, in source order: the function named
/// after each `[shader("compute")]` (and its `[numthreads]`).
fn compute_entries(text: &str) -> Result<Vec<String>> {
    const ATTR: &str = "[shader(\"compute\")]";
    let mut out = Vec::new();
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let Some(rest) = line.trim_start().strip_prefix(ATTR) else { continue };
        // The declaration: on the attribute's own line after `[numthreads(...)]`, or
        // the first line after it that is neither an attribute nor a comment.
        let after_attrs = |l: &str| -> String {
            let mut l = l.trim_start();
            while l.starts_with('[') {
                l = l.split_once(']').map_or("", |x| x.1).trim_start();
            }
            l.to_string()
        };
        let mut decl = after_attrs(rest);
        while decl.is_empty() || decl.starts_with("//") {
            let next = lines.next().ok_or_else(|| anyhow!("a {ATTR} with no function after it"))?;
            decl = after_attrs(next);
        }
        let name = decl
            .strip_prefix("void ")
            .and_then(|r| r.split('(').next())
            .ok_or_else(|| anyhow!("not a compute entry's declaration: {decl}"))?;
        out.push(name.trim().to_string());
    }
    Ok(out)
}

/// The fracture world's kernels, Slang → CUDA an entry a module (as stress-gpu's
/// `compile_shaders.sh` compiles them: no defines, `-I shaders`), with the hazard check,
/// the indirect entry (`{entry}_gs`) and fatbins when nvcc is present; each
/// `SLANG_globalParams` field mapped to its module's `[[vk::binding]]`. slangc runs in
/// the stress-gpu crate, so the CUDA text is the same in every checkout. Emits
/// `cuda_fracture_kernels.rs` (`CUDA_FRACTURE_KERNELS`).
fn fracture_kernels(
    nvcc: Option<&std::path::Path>,
    arch: &str,
    sass: &[&str],
    shaders: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<()> {
    use engine_slang_build::cuda_layout::{compile_kernel_at, fatbin_threads, grid_stride_entry};
    use engine_slang_build::msl_layout::vk_binding_slots;
    let dir = out_dir.join("cuda_fracture");
    std::fs::create_dir_all(&dir)?;
    let base = shaders.join("..");
    let mut jobs: Vec<(&str, String, std::collections::HashMap<String, u32>)> = Vec::new();
    for &module in FRACTURE_MODULES {
        let source = shaders.join(format!("{module}.slang"));
        let slots = vk_binding_slots(std::slice::from_ref(&source))?;
        for entry in compute_entries(&std::fs::read_to_string(&source)?)? {
            jobs.push((module, entry, slots.clone()));
        }
    }
    let compiled = engine_slang_build::par_map(&jobs, |(module, entry, _)| -> Compiled {
        let source = shaders.join(format!("{module}.slang"));
        let cu = dir.join(format!("{module}.{entry}.cu"));
        let kernel = compile_kernel_at(Some(&base), &[shaders], &source, entry, &cu, &[])?;
        let text = std::fs::read_to_string(&cu)?;
        let hazards = deferred_load_hazards(&text);
        if !hazards.is_empty() {
            anyhow::bail!(
                "{module}.{entry}: Slang's CUDA output reads a buffer element after storing to it \
                 (use the value before the store in the .slang source):\n  {}",
                hazards.join("\n  ")
            );
        }
        std::fs::write(&cu, grid_stride_entry(&text, entry).with_context(|| format!("{module}.{entry}"))?)?;
        if let Some(nvcc) = nvcc {
            let threads = kernel.threads.iter().product();
            fatbin_threads(nvcc, &cu, &cu.with_extension("fatbin"), arch, sass, threads)?;
        }
        Ok((kernel, text.len() as u64, nvcc.is_some(), false))
    });
    let mut table = String::from(
        "/// The fracture world's kernels: module, entry, CUDA source bytes, fatbin, threads,\n\
         /// globals (byte offset in `SLANG_globalParams`, field bytes 8|16, the module's binding).\n\
         pub static CUDA_FRACTURE_KERNELS: &[FractureCudaKernel] = &[\n",
    );
    for ((module, entry, slots), r) in jobs.iter().zip(compiled) {
        let (kernel, cu_bytes, has_image, _) = r?;
        let mut binds = String::new();
        let mut params_bytes = 0;
        for f in &kernel.fields {
            let slot = slots
                .get(&f.name)
                .ok_or_else(|| anyhow!("{module}.{entry}: global {} has no vk::binding", f.name))?;
            write!(binds, "({}, {}, {slot}), ", f.offset, f.size)?;
            params_bytes = params_bytes.max(f.offset + f.size);
        }
        let image = if has_image {
            format!("include_bytes!({:?})", dir.join(format!("{module}.{entry}.fatbin")).display().to_string())
        } else {
            "&[]".into()
        };
        writeln!(
            table,
            "    FractureCudaKernel {{ module: {module:?}, entry: {entry:?}, cu_bytes: {cu_bytes}, image: {image}, threads: {:?}, params_bytes: {params_bytes}, binds: &[{binds}] }},",
            kernel.threads
        )?;
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("cuda_fracture_kernels.rs"), table)?;
    Ok(())
}

/// The entries of `vehicle_coupling.slang` (the explicit vehicles' World coupling), in
/// the order of `engine_exec::explicit_plan::coupling::world::Entry::ALL` (engine-cuda's
/// `coupling_entries_are_the_plans` test holds the two together).
const COUPLING_ENTRIES: &[&str] = &[
    "cpl_bounds",
    "cpl_plan",
    "cpl_share",
    "cpl_loads",
    "cpl_loads_end",
    "cpl_emit",
    "cpl_emit_end",
    "cpl_sleep_mask",
    "cpl_query",
];

/// The World coupling's kernels (`vehicle_coupling.slang`, compiled as the WebGPU build
/// compiles it: no defines), Slang → CUDA an entry a module, with the hazard check, the
/// loop caps' presence, the indirect entry (`{entry}_gs`: `cpl_share`, `cpl_loads` and
/// `cpl_emit` run over the proxied list's count) and fatbins when nvcc is present; each
/// `SLANG_globalParams` field mapped to the module's `[[vk::binding]]`
/// (`engine_exec::explicit_plan::coupling::world::source`). Emits
/// `cuda_coupling_kernels.rs` (`CUDA_COUPLING_KERNELS`, `CudaWorld`).
fn coupling_kernels(
    slangc: &std::path::Path,
    nvcc: Option<&std::path::Path>,
    arch: &str,
    sass: &[&str],
    root: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<()> {
    use engine_slang_build::cuda_layout::compile_kernel_with_defines;
    use engine_slang_build::msl_layout::vk_binding_slots;
    let dir = out_dir.join("cuda_coupling");
    std::fs::create_dir_all(&dir)?;
    let source = root.join("kernels/vehicle_coupling.slang");
    let slots = vk_binding_slots(std::slice::from_ref(&source))?;
    let compiled = engine_slang_build::par_map(COUPLING_ENTRIES, |&entry| -> Compiled {
        let cu = dir.join(format!("{entry}.cu"));
        let kernel = compile_kernel_with_defines(slangc, root, &source, entry, &cu, &[])?;
        let text = std::fs::read_to_string(&cu)?;
        let hazards = deferred_load_hazards(&text);
        if !hazards.is_empty() {
            anyhow::bail!(
                "{entry}: Slang's CUDA output reads a buffer element after storing to it \
                 (use the value before the store in the .slang source):\n  {}",
                hazards.join("\n  ")
            );
        }
        // The module caps its loops in its source (explicit_loop_cap.slang, the status
        // word's ST_LOOP): every entry with a loop carries them on this target too.
        let code = text.split_once("SLANG_globalParams;").map_or(text.as_str(), |x| x.1);
        anyhow::ensure!(
            code.contains("ebLoopCapHit") || code.contains("ebLoopHit") || only_constant_loops(code),
            "{entry}: the CUDA source has no loop caps (explicit_loop_cap.slang)"
        );
        std::fs::write(&cu, engine_slang_build::cuda_layout::grid_stride_entry(&text, entry)?)?;
        if let Some(nvcc) = nvcc {
            let threads = kernel.threads.iter().product();
            engine_slang_build::cuda_layout::fatbin_threads(nvcc, &cu, &cu.with_extension("fatbin"), arch, sass, threads)?;
        }
        Ok((kernel, text.len() as u64, nvcc.is_some(), false))
    });
    let mut table = String::from(
        "/// The World coupling's kernels: entry, CUDA source bytes, fatbin, threads, globals\n\
         /// (byte offset in `SLANG_globalParams`, field bytes 8|16, the module's binding).\n\
         pub static CUDA_COUPLING_KERNELS: &[CouplingCudaKernel] = &[\n",
    );
    for (&entry, r) in COUPLING_ENTRIES.iter().zip(compiled) {
        let (kernel, cu_bytes, has_image, _) = r?;
        let mut binds = String::new();
        let mut params_bytes = 0;
        for f in &kernel.fields {
            let slot = slots
                .get(&f.name)
                .ok_or_else(|| anyhow!("{entry}: global {} has no vk::binding", f.name))?;
            write!(binds, "({}, {}, {slot}), ", f.offset, f.size)?;
            params_bytes = params_bytes.max(f.offset + f.size);
        }
        let image = if has_image {
            format!("include_bytes!({:?})", dir.join(format!("{entry}.fatbin")).display().to_string())
        } else {
            "&[]".into()
        };
        writeln!(
            table,
            "    CouplingCudaKernel {{ entry: {entry:?}, cu_bytes: {cu_bytes}, image: {image}, threads: {:?}, params_bytes: {params_bytes}, binds: &[{binds}] }},",
            kernel.threads
        )?;
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("cuda_coupling_kernels.rs"), table)?;
    Ok(())
}

/// The explicit-beams solver's modules (`engine_kernel_manifest::explicit::MODULES`:
/// name, entry, defines), Slang → CUDA from `explicit_beams.slang` with the same
/// hazard check as the rigid kernels and fatbins when nvcc is present; each
/// `SLANG_globalParams` field mapped to the plan's binding (its
/// `[[vk::binding]]`). Emits `cuda_explicit_kernels.rs`
/// (`CUDA_EXPLICIT_KERNELS`, `CudaExplicitBeams`).
fn explicit_kernels(
    slangc: &std::path::Path,
    nvcc: Option<&std::path::Path>,
    arch: &str,
    sass: &[&str],
    root: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<()> {
    use engine_kernel_manifest::explicit::{split_modules, surface_fast_modules, surface_split_modules, vv_wide_modules, MODULES};
    use engine_slang_build::cuda_layout::compile_kernel_with_defines;
    use engine_slang_build::msl_layout::vk_binding_slots;
    // The plan's modules and the split paths' (one list for every host's build).
    let modules: Vec<(String, &str, Vec<(&str, &str)>)> = MODULES
        .iter()
        .map(|m| (m.name.to_string(), m.entry, m.defines.to_vec()))
        .chain(split_modules().into_iter().map(|m| (m.name, m.entry, m.defines)))
        // (Surface contact on the frame modules, split: the frame in segments and the
        // surface pass's pipelines, as the WebGPU host runs a fleet with no contact groups.)
        .chain(surface_split_modules().into_iter().map(|m| (m.name, m.entry, m.defines)))
        // (And the pass's pipelines of the fast schedules.)
        .chain(surface_fast_modules().into_iter().map(|m| (m.name, m.entry, m.defines)))
        // (And the wide frame of a fleet with vehicle contact: its gate and two passes.)
        .chain(vv_wide_modules().into_iter().map(|m| (m.name, m.entry, m.defines)))
        .collect();
    let dir = out_dir.join("cuda_explicit");
    std::fs::create_dir_all(&dir)?;
    // (`ENGINE_CUDA_EB_SRC=<file in slang/kernels>`: a measurement build's source in place
    // of the shipped one, e.g. the loop census `explicit_beams_census.slang`; its own target
    // directory. An ENGINE_* name, so the Modal builds pass it: remote_build.sh.)
    println!("cargo:rerun-if-env-changed=ENGINE_CUDA_EB_SRC");
    let source = match std::env::var("ENGINE_CUDA_EB_SRC").ok().filter(|f| !f.trim().is_empty()) {
        Some(f) => root.join("kernels").join(f.trim()),
        None => root.join("kernels/explicit_beams.slang"),
    };
    // The bindings of the solver and of the split paths' files it includes (the fleet's
    // second arguments, gArgs2 at binding 11, are declared in explicit_beams_fleet.slang).
    let slots = vk_binding_slots(
        &std::fs::read_dir(root.join("kernels"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.starts_with("explicit_beams") && n.ends_with(".slang") && !n.contains("baseline") && !n.contains("_ref")
            })
            .collect::<Vec<_>>(),
    )?;
    // `ENGINE_CUDA_EXPLICIT_MODULES=a,b*,...`: device code only for the modules named (a
    // trailing `*` is a prefix). nvcc takes minutes per explicit module, and a scenario
    // needs a handful; CI builds the ones its tests load (ci_explicit_modules.txt). Every
    // module's CUDA source is still generated and checked (hazards, loop caps); the
    // others are listed with no device code, and `CudaExplicitBeams` names any it needs
    // that were left out.
    let only: Option<Vec<String>> = env::var("ENGINE_CUDA_EXPLICIT_MODULES")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect());
    let wanted = |name: &str| {
        only.as_ref().is_none_or(|list| {
            list.iter().any(|p| match p.strip_suffix('*') {
                Some(prefix) => name.starts_with(prefix),
                None => name == p,
            })
        })
    };
    let compiled = engine_slang_build::par_map(&modules, |(name, entry, defines)| -> Compiled {
        // Every module is generated and checked; only the device code is filtered.
        let cu = dir.join(format!("{name}.cu"));
        let kernel = compile_kernel_with_defines(slangc, root, &source, entry, &cu, defines)?;
        let text = std::fs::read_to_string(&cu)?;
        let hazards = deferred_load_hazards(&text);
        if !hazards.is_empty() {
            anyhow::bail!(
                "{}: Slang's CUDA output reads a buffer element after storing to it \
                 (use the value before the store in the .slang source):\n  {}",
                name,
                hazards.join("\n  ")
            );
        }
        // The kernel caps its loops in its source (explicit_loop_cap.slang): every
        // module with a loop carries them on this target too.
        // (The kernel's code: past Slang's CUDA prelude, which has loops of its own.)
        let code = text.split_once("SLANG_globalParams;").map_or(text.as_str(), |x| x.1);
        anyhow::ensure!(
            code.contains("ebLoopCapHit") || code.contains("ebLoopHit") || only_constant_loops(code),
            "{}: the CUDA source has no loop caps (explicit_loop_cap.slang)",
            name
        );
        // A second entry for indirect dispatches, the workgroup counts read on the GPU
        // (`{entry}_gs`, grid_stride_entry): the host launches it without waiting.
        std::fs::write(&cu, engine_slang_build::cuda_layout::grid_stride_entry(&text, entry)?)?;
        let nvcc = nvcc.filter(|_| wanted(name));
        if let Some(nvcc) = nvcc {
            let threads = kernel.threads.iter().product();
            engine_slang_build::cuda_layout::fatbin_threads(nvcc, &cu, &cu.with_extension("fatbin"), arch, sass, threads)?;
        }
        Ok((kernel, text.len() as u64, nvcc.is_some(), false))
    });
    let mut table = String::from(
        "/// Explicit-beams modules: plan module, entry, CUDA source bytes, fatbin, threads, globals.\n\
         pub static CUDA_EXPLICIT_KERNELS: &[ExplicitCudaKernel] = &[\n",
    );
    for ((name, entry, _), r) in modules.iter().zip(compiled) {
        let (kernel, cu_bytes, has_image, _) = r?;
        let mut binds = String::new();
        let mut params_bytes = 0;
        for f in &kernel.fields {
            let slot = slots
                .get(&f.name)
                .ok_or_else(|| anyhow!("{}: global {} has no vk::binding", name, f.name))?;
            write!(binds, "({}, {}, {slot}), ", f.offset, f.size)?;
            params_bytes = params_bytes.max(f.offset + f.size);
        }
        let image = if has_image {
            format!(
                "include_bytes!({:?})",
                dir.join(format!("{name}.fatbin")).display().to_string()
            )
        } else {
            "&[]".into()
        };
        writeln!(
            table,
            "    ExplicitCudaKernel {{ name: {:?}, entry: {:?}, cu_bytes: {cu_bytes}, image: {image}, threads: {:?}, params_bytes: {params_bytes}, binds: &[{binds}] }},",
            name, entry, kernel.threads
        )?;
    }
    table.push_str("];\n");
    // Tests only: the loop caps on a runaway (tests/explicit_loop_cap.rs).
    let test_source = root.join("kernels/explicit_loop_cap_test.slang");
    let test_slots = vk_binding_slots(std::slice::from_ref(&test_source))?;
    let entry = "explicit_loop_cap_test";
    let cu = dir.join(format!("{entry}.cu"));
    let kernel = compile_kernel_with_defines(slangc, root, &test_source, entry, &cu, &[])?;
    let cu_bytes = std::fs::metadata(&cu)?.len();
    let image = match nvcc {
        Some(nvcc) => {
            fatbin(nvcc, &cu, &cu.with_extension("fatbin"), arch, sass)?;
            format!("include_bytes!({:?})", cu.with_extension("fatbin").display().to_string())
        }
        None => "&[]".into(),
    };
    let mut binds = String::new();
    let mut params_bytes = 0;
    for f in &kernel.fields {
        let slot = test_slots
            .get(&f.name)
            .ok_or_else(|| anyhow!("{entry}: global {} has no vk::binding", f.name))?;
        write!(binds, "({}, {}, {slot}), ", f.offset, f.size)?;
        params_bytes = params_bytes.max(f.offset + f.size);
    }
    writeln!(
        table,
        "/// Tests only: `explicit_loop_cap_test.slang` (bindings 0 gAcc, 1 gOut).\n\
         pub static CUDA_LOOP_CAP_TEST: ExplicitCudaKernel = ExplicitCudaKernel {{ name: {entry:?}, entry: {entry:?}, cu_bytes: {cu_bytes}, image: {image}, threads: {:?}, params_bytes: {params_bytes}, binds: &[{binds}] }};",
        kernel.threads
    )?;
    std::fs::write(out_dir.join("cuda_explicit_kernels.rs"), table)?;
    Ok(())
}

/// `terrain_mpm_fast.slang`'s entries (the native fast paths, engine-metal
/// `TerrainCaps`).
const TERRAIN_FAST_ENTRIES: &[&str] = &["mpm_p2g_cells", "mpm_p2g_nodes"];

/// Grid-stride entries of `terrain_mpm_cuda.slang`: each stands for the plan's
/// indirect dispatch of the kernel it names (without `_gs`).
const TERRAIN_GS_ENTRIES: &[&str] = &[
    "mpm_touch_gs",
    "mpm_count_gs",
    "mpm_scatter_gs",
    "mpm_payload_gs",
    "mpm_g2p_gs",
    "mpm_geostatic_gs",
    "mpm_source_gs",
    "mpm_bake_bin_gs",
    "mpm_parcels_gs",
    "mpm_parcels_land_gs",
    "mpm_sleep_touch_gs",
    "mpm_sleep_dilate_gs",
    "mpm_cell_sort_gs",
    "mpm_p2g_gs",
    "mpm_grid_gs",
    "mpm_couple_apply_gs",
    "mpm_p2g_nodes_gs",
    "mpm_scan_cells_gs",
    "mpm_p2g_cells_gs",
];

/// The terrain plan's kernels (`engine_kernel_manifest::terrain::KERNELS`, bindings
/// 37-51), the native fast paths (`terrain_mpm_fast.slang`) and the CUDA
/// grid-stride entries for the plan's indirect dispatches
/// (`terrain_mpm_cuda.slang`), Slang → CUDA with the same hazard check as the
/// rigid kernels, and fatbins when nvcc is present. Emits
/// `cuda_terrain_kernels.rs` (`CUDA_TERRAIN_KERNELS`). No host executor runs
/// them yet (engine/docs/deformable-terrain.md, "Native backends").
fn terrain_kernels(
    slangc: &std::path::Path,
    nvcc: Option<&std::path::Path>,
    arch: &str,
    sass: &[&str],
    root: &std::path::Path,
    out_dir: &std::path::Path,
) -> Result<()> {
    let dir = out_dir.join("cuda_terrain");
    std::fs::create_dir_all(&dir)?;
    let kernels = root.join("kernels");
    let mpm = kernels.join("terrain_mpm.slang");
    let fast = kernels.join("terrain_mpm_fast.slang");
    let gs = kernels.join("terrain_mpm_cuda.slang");
    let slots = bind_slots(&[
        kernels.join("world_step.slang"),
        root.join("physics/contact_storage.slang"),
        mpm.clone(),
        fast.clone(),
    ])?;
    let entries: Vec<(&str, &std::path::Path)> = engine_kernel_manifest::terrain::KERNELS
        .iter()
        .map(|&e| (e, mpm.as_path()))
        .chain(TERRAIN_FAST_ENTRIES.iter().map(|&e| (e, fast.as_path())))
        .chain(TERRAIN_GS_ENTRIES.iter().map(|&e| (e, gs.as_path())))
        .collect();
    let compiled = engine_slang_build::par_map(&entries, |&(entry, source)| -> Compiled {
        let cu = dir.join(format!("{entry}.cu"));
        let kernel = compile_kernel(slangc, root, source, entry, &cu)?;
        let text = std::fs::read_to_string(&cu)?;
        let hazards = deferred_load_hazards(&text);
        if !hazards.is_empty() {
            anyhow::bail!(
                "{entry}: Slang's CUDA output reads a buffer element after storing to it \
                 (use the value before the store in the .slang source):\n  {}",
                hazards.join("\n  ")
            );
        }
        if let Some(nvcc) = nvcc {
            fatbin(nvcc, &cu, &cu.with_extension("fatbin"), arch, sass)?;
        }
        Ok((kernel, text.len() as u64, nvcc.is_some(), false))
    });
    let mut table = String::from(
        "/// Terrain kernels: plan, fast paths, grid-stride entries (see build.rs).\n\
         pub static CUDA_TERRAIN_KERNELS: &[CudaKernel] = &[\n",
    );
    for (&(entry, _), r) in entries.iter().zip(compiled) {
        let (kernel, cu_bytes, has_image, _) = r?;
        let mut binds = String::new();
        let mut params_bytes = 0;
        for f in &kernel.fields {
            let slot = slots
                .get(&f.name)
                .ok_or_else(|| anyhow!("{entry}: global {} has no BIND slot", f.name))?;
            write!(binds, "({}, {}, {slot}), ", f.offset, f.size)?;
            params_bytes = params_bytes.max(f.offset + f.size);
        }
        let image = if has_image {
            format!(
                "include_bytes!({:?})",
                dir.join(format!("{entry}.fatbin")).display().to_string()
            )
        } else {
            "&[]".into()
        };
        writeln!(
            table,
            "    CudaKernel {{ entry: {entry:?}, cu_bytes: {cu_bytes}, image: {image}, threads: {:?}, params_bytes: {params_bytes}, writes_indirect: false, binds: &[{binds}] }},",
            kernel.threads
        )?;
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("cuda_terrain_kernels.rs"), table)?;
    Ok(())
}

/// Every loop of Slang's CUDA `code` is constant: `for(;;)` whose first test is
/// `if(i < int(N))` or `if(i < NU)` (Slang's own helpers, e.g. a vector's lanes).
fn only_constant_loops(code: &str) -> bool {
    if code.contains("while") || code.contains("for (") {
        return false;
    }
    code.split("for(;;)").skip(1).all(|rest| {
        let first = rest
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty() && *l != "{" && !l.starts_with("#line"))
            .unwrap_or("");
        let Some(cond) = first.strip_prefix("if(").and_then(|c| c.strip_suffix(')')) else {
            return false;
        };
        let Some((_, bound)) = cond.split_once(" < ") else { return false };
        let n = bound.strip_prefix("int(").and_then(|b| b.strip_suffix(')')).unwrap_or(bound);
        let n = n.strip_suffix('U').unwrap_or(n);
        !n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())
    })
}
