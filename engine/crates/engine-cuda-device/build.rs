//! The kernel library: every kernel of `engine_kernel_manifest::world` and every compute
//! entry of the stress solver's shaders, Slang → CUDA C++ → a fatbin with nvcc, in one file
//! (`src/library.rs` reads it). The lists are the ones the WGSL is built from, so a kernel
//! added for one platform is here too, or this build fails.
//!
//! Without nvcc the CUDA sources are still made and checked, and the library holds no device
//! code (opening the device says so). `ENGINE_CUDA_REQUIRE_PTX=1` makes a missing nvcc an
//! error. `ENGINE_CUDA_SASS` (default `75,89`: T4, and L4 / L40S / RTX 40) picks the GPUs that
//! load without a compile; the PTX (`ENGINE_CUDA_ARCH`) serves any newer one.
//! `ENGINE_CUDA_CHECKED=1` builds the library that says which kernel indexes out of range
//! (`src/checked.h`): for tests, slower.

use anyhow::{anyhow, Context, Result};
use engine_kernel_manifest::world;
use engine_slang_build::cuda_layout::{compile_kernel_at, deferred_load_hazards, fatbin_threads, grid_stride_entry, CudaKernel};
use std::path::{Path, PathBuf};

/// WebGPU's `maxComputeWorkgroupsPerDimension` (`lib.rs` gives the device the same).
const MAX_GROUPS: u32 = 65535;

/// The kernels that divide as WebGPU does (`fatbin_threads`): a listed difference with its
/// measured gain (docs/platform-differences.md, "Faster paths").
const GPU_DIVISION: [&str; 1] = ["fracture.fr_sw_run"];

struct Job {
    module: String,
    entry: String,
    source: PathBuf,
    include: Vec<PathBuf>,
    base: Option<PathBuf>,
    defines: &'static [(&'static str, &'static str)],
}

/// The compute entries a shader file declares: the function after each
/// `[shader("compute")]` and its other attributes; those of the parts it includes too.
fn compute_entries(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    let mut out = Vec::new();
    for part in text.split("[shader(\"compute\")]").skip(1) {
        let mut rest = part;
        loop {
            rest = rest.trim_start();
            if rest.starts_with('[') {
                rest = rest.split_once(']').map_or("", |x| x.1);
            } else if rest.starts_with("//") {
                rest = rest.split_once('\n').map_or("", |x| x.1);
            } else {
                break;
            }
        }
        let name = rest.strip_prefix("void ").and_then(|r| r.split('(').next());
        out.push(name.ok_or_else(|| anyhow!("{}: no function after [shader(\"compute\")]", path.display()))?.trim().to_string());
    }
    for line in text.lines() {
        if let Some(inc) = line.trim().strip_prefix("#include \"").and_then(|l| l.strip_suffix('"')) {
            out.extend(compute_entries(&path.with_file_name(inc))?);
        }
    }
    Ok(out)
}

fn jobs(slang: &Path, stress: &Path) -> Result<Vec<Job>> {
    let kernels = slang.join("kernels");
    let include = vec![slang.join("physics"), kernels.clone()];
    let mut jobs = Vec::new();
    for &e in world::ENTRIES.iter().chain(world::WRAPPERS) {
        jobs.push(Job { module: e.into(), entry: e.into(), source: kernels.join(world::source(e)), include: include.clone(), base: None, defines: &[("ENGINE_WGSL", "1")] });
    }
    for m in world::MODULES {
        for &e in m.entries {
            jobs.push(Job { module: m.name.into(), entry: e.into(), source: kernels.join(m.source), include: include.clone(), base: None, defines: &[] });
        }
    }
    let mut shaders: Vec<PathBuf> = std::fs::read_dir(stress)?.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "slang")).collect();
    shaders.sort();
    for source in shaders {
        for entry in compute_entries(&source)? {
            let module = source.file_stem().expect("a file").to_string_lossy().to_string();
            jobs.push(Job { module, entry, source: source.clone(), include: vec![stress.to_path_buf()], base: Some(stress.join("..")), defines: &[] });
        }
    }
    Ok(jobs)
}

/// Every loop of the CUDA source (Slang writes each as `for(;;)`) counting its passes
/// (`checked.h` `rubble_loop`), named by the Slang line it comes from.
fn counted_loops(text: &str) -> String {
    let (mut file, mut line, mut out) = (String::new(), String::new(), String::new());
    for l in text.lines() {
        if let Some(rest) = l.strip_prefix("#line ") {
            let (n, path) = rest.split_once(' ').unwrap_or((rest, ""));
            line = n.into();
            if let Some(p) = path.trim_matches('"').rsplit('/').next().filter(|p| !p.is_empty()) {
                file = p.into();
            }
        }
        out += &l.replace("for(;;)", &format!("for(unsigned int rubble_pass = 0; rubble_loop(\"{file}:{line}\", ++rubble_pass);)"));
        out.push('\n');
    }
    out
}

fn main() -> Result<()> {
    engine_slang_build::report_slangc_for_cargo();
    for v in ["NVCC", "ENGINE_CUDA_ARCH", "ENGINE_CUDA_SASS", "ENGINE_CUDA_LOAD_CACHE", "ENGINE_CUDA_FMAD", "ENGINE_CUDA_DIVISION", "ENGINE_CUDA_REQUIRE_PTX", "ENGINE_CUDA_CHECKED"] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let out = PathBuf::from(std::env::var("OUT_DIR")?);
    let (slang, stress) = (manifest.join("../../slang"), manifest.join("../../stress-oracle/crates/stress-gpu/shaders"));
    println!("cargo:rerun-if-changed={}", slang.display());
    println!("cargo:rerun-if-changed={}", stress.display());

    let nvcc = match engine_slang_build::find_nvcc() {
        Ok(p) => Some(p),
        Err(e) if std::env::var("ENGINE_CUDA_REQUIRE_PTX").as_deref() == Ok("1") => return Err(e),
        Err(_) => {
            println!("cargo:warning=nvcc not found: the CUDA kernel library holds no device code");
            None
        }
    };
    let arch = std::env::var("ENGINE_CUDA_ARCH").unwrap_or_else(|_| "compute_75".into());
    let sass = std::env::var("ENGINE_CUDA_SASS").unwrap_or_else(|_| "75,89".into());
    let sass: Vec<&str> = sass.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();

    let checked = std::env::var("ENGINE_CUDA_CHECKED").as_deref() == Ok("1");
    let dir = out.join("cuda");
    std::fs::create_dir_all(&dir)?;
    let jobs = jobs(&slang, &stress)?;
    let known = |k: &&str| jobs.iter().any(|j| format!("{}.{}", j.module, j.entry) == **k);
    anyhow::ensure!(GPU_DIVISION.iter().all(|k| known(&k)), "GPU_DIVISION names a kernel there is not: {GPU_DIVISION:?}");
    let built = engine_slang_build::par_map(&jobs, |j: &Job| -> Result<(CudaKernel, Vec<u8>)> {
        let name = format!("{}.{}", j.module, j.entry);
        let cu = dir.join(format!("{name}.cu"));
        let include: Vec<&Path> = j.include.iter().map(PathBuf::as_path).collect();
        let kernel = compile_kernel_at(j.base.as_deref(), &include, &j.source, &j.entry, &cu, j.defines).with_context(|| name.clone())?;
        let text = std::fs::read_to_string(&cu)?;
        // Only the globals the code reads: the others stay null.
        let mut kernel = kernel;
        kernel.fields.retain(|f| text.contains(&format!("->{}_", f.name)));
        let hazards = deferred_load_hazards(&text);
        anyhow::ensure!(
            hazards.is_empty(),
            "{name}: Slang's CUDA output reads a buffer element after storing to it (use the value before the store in the .slang source):\n  {}",
            hazards.join("\n  ")
        );
        // A second entry for indirect dispatches: the counts read on the GPU.
        let mut text = grid_stride_entry(&text, &j.entry).with_context(|| name.clone())?;
        // As WebGPU: counts past the limit run nothing (a kernel can leave them unset).
        let counts = "const uint nz = rubble_counts[2];\n";
        anyhow::ensure!(text.matches(counts).count() == 1, "{name}: no indirect entry");
        text = text.replace(counts, &format!("{counts}    if (nx > {MAX_GROUPS}u || ny > {MAX_GROUPS}u || nz > {MAX_GROUPS}u) return;\n"));
        if checked {
            // The engine's WGSL stops every loop at 65536 passes (`WGSL_LOOP_CAP`); the fracture's
            // stops none, and some of its loops run over every body: a count only a loop that
            // never ends reaches.
            let cap = if j.base.is_some() { 1u32 << 24 } else { 1 << 16 };
            text = format!("#define RUBBLE_KERNEL \"{name}\"\n#define RUBBLE_LOOP_CAP {cap}u\n{}{}", include_str!("src/checked.h"), counted_loops(&text));
        }
        std::fs::write(&cu, text)?;
        let Some(nvcc) = &nvcc else { return Ok((kernel, Vec::new())) };
        let fat = cu.with_extension("fatbin");
        fatbin_threads(nvcc, &cu, &fat, &arch, &sass, kernel.threads.iter().product(), GPU_DIVISION.contains(&name.as_str()))?;
        Ok((kernel, std::fs::read(&fat)?))
    });

    // One line a kernel (module, entry, workgroup, the globals as name:offset:bytes, where its
    // device code is), then the code.
    let (mut head, mut code) = (String::new(), Vec::new());
    for (j, b) in jobs.iter().zip(built) {
        let (k, fat) = b?;
        let fields: Vec<String> = k.fields.iter().map(|f| format!("{}:{}:{}", f.name, f.offset, f.size)).collect();
        head += &format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n", j.module, j.entry, k.threads[0], k.threads[1], k.threads[2], fields.join(","), code.len(), fat.len());
        code.extend_from_slice(&fat);
        code.resize(code.len().next_multiple_of(64), 0);
    }
    let mut pack = format!("RUBBLE-CUDA-1 {}{}\n", head.len(), if checked { " checked" } else { "" }).into_bytes();
    pack.extend_from_slice(head.as_bytes());
    pack.extend_from_slice(&code);
    let path = out.join("kernels.cudalib");
    std::fs::write(&path, pack)?;
    println!("cargo:rustc-env=RUBBLE_CUDA_LIBRARY={}", path.display());
    Ok(())
}
