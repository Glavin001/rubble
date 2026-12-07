//! Builds the explicit-beams modules (the same list, source and defines as engine-cuda's
//! and engine-webgpu's) as native code: Slang → C++ by engine-slang-build `cpp_layout`,
//! then the system C++ compiler, with the runtime (`src/runtime.cpp`), into one static
//! library. Emits `cpu_explicit_kernels.rs`: per module its lane function, threads,
//! barriers and globals.
//!
//! * `ENGINE_CPU_EXPLICIT_MODULES=a,b*,...`: only the modules named (a trailing `*` is a
//!   prefix); the others are listed without code and fail when a fleet needs them.
//! * `ENGINE_CPU_CXXFLAGS`: extra compiler flags (e.g. `-O3 -march=native`). The floats
//!   stay strict: `-ffp-contract=off` and no fast-math, as the bit-exact GPU builds.
//!   Variables are zero-initialized (`-ftrivial-auto-var-init=zero`), as in WGSL.
//! * `ENGINE_CPU_CHECKED=1`: Slang's bounds assertions on every buffer and array access.
//!
//! Each module's object is kept by the hash of its C++ text and flags, so an edit
//! recompiles only the modules whose C++ changed.

use anyhow::{anyhow, Context, Result};
use std::collections::hash_map::DefaultHasher;
use std::env;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;

fn main() -> Result<()> {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let root = manifest.join("../../slang").canonicalize()?;
    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    engine_slang_build::report_slangc_for_cargo();
    println!("cargo:rerun-if-changed={}", root.display());
    println!("cargo:rerun-if-changed=src/runtime.cpp");
    for v in [
        "ENGINE_CPU_EXPLICIT_MODULES",
        "ENGINE_CPU_CXXFLAGS",
        "ENGINE_CPU_CHECKED",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
    use engine_kernel_manifest::explicit::{
        split_modules, surface_fast_modules, surface_split_modules, vv_wide_modules, MODULES,
    };
    let modules: Vec<(String, &str, Vec<(&str, &str)>)> = MODULES
        .iter()
        .map(|m| (m.name.to_string(), m.entry, m.defines.to_vec()))
        .chain(
            split_modules()
                .into_iter()
                .map(|m| (m.name, m.entry, m.defines)),
        )
        .chain(
            surface_split_modules()
                .into_iter()
                .map(|m| (m.name, m.entry, m.defines)),
        )
        .chain(
            surface_fast_modules()
                .into_iter()
                .map(|m| (m.name, m.entry, m.defines)),
        )
        .chain(
            vv_wide_modules()
                .into_iter()
                .map(|m| (m.name, m.entry, m.defines)),
        )
        .collect();
    let only: Option<Vec<String>> = env::var("ENGINE_CPU_EXPLICIT_MODULES")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(|v| {
            v.split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        });
    let wanted = |name: &str| {
        only.as_ref().is_none_or(|list| {
            list.iter().any(|p| match p.strip_suffix('*') {
                Some(prefix) => name.starts_with(prefix),
                None => name == p,
            })
        })
    };
    let picked: Vec<_> = modules.iter().filter(|m| wanted(&m.0)).cloned().collect();
    let slots = engine_slang_build::msl_layout::vk_binding_slots(
        &std::fs::read_dir(root.join("kernels"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.starts_with("explicit_beams")
                    && n.ends_with(".slang")
                    && !n.contains("baseline")
                    && !n.contains("_ref")
            })
            .collect::<Vec<_>>(),
    )?;
    let dir = out_dir.join("cpu_explicit");
    std::fs::create_dir_all(&dir)?;
    let source = root.join("kernels/explicit_beams.slang");
    let t0 = std::time::Instant::now();
    let generated = engine_slang_build::par_map(&picked, |(name, entry, defines)| {
        let sym = symbol(name);
        engine_slang_build::cpp_layout::compile_kernel_cpp(
            &root,
            &source,
            entry,
            &dir.join(format!("{sym}.cpp")),
            defines,
            &sym,
        )
        .with_context(|| format!("explicit module {name}"))
    });
    let generated: Vec<_> = generated.into_iter().collect::<Result<_>>()?;
    let slang_s = t0.elapsed().as_secs_f64();

    // C++ → objects (kept by content), then one archive with the runtime.
    let checked = env::var("ENGINE_CPU_CHECKED").as_deref() == Ok("1");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .opt_level(2)
        .flag("-ffp-contract=off")
        .flag("-fno-fast-math")
        .warnings(false)
        .flag("-w");
    // WGSL zero-initializes function variables (and the runtime zeroes workgroup memory):
    // a kernel that reads a variable before writing it reads zero here as in the browser.
    build.flag_if_supported("-ftrivial-auto-var-init=zero");
    if checked {
        build.define("SLANG_PRELUDE_ENABLE_ASSERT", None);
    }
    if let Ok(extra) = env::var("ENGINE_CPU_CXXFLAGS") {
        for f in extra.split_whitespace() {
            build.flag(f);
        }
    }
    let compiler = build.get_compiler();
    let objs = dir.join("obj");
    std::fs::create_dir_all(&objs)?;
    let mut units: Vec<PathBuf> = picked
        .iter()
        .map(|(n, _, _)| dir.join(format!("{}.cpp", symbol(n))))
        .collect();
    units.push(manifest.join("src/runtime.cpp"));
    let t1 = std::time::Instant::now();
    let compiled = engine_slang_build::par_map(&units, |unit| -> Result<(PathBuf, bool)> {
        let text = std::fs::read(unit)?;
        let mut h = DefaultHasher::new();
        text.hash(&mut h);
        format!("{:?}", compiler.args()).hash(&mut h);
        compiler.path().hash(&mut h);
        let obj = objs.join(format!("{:016x}.o", h.finish()));
        if obj.is_file() {
            return Ok((obj, false));
        }
        let tmp = obj.with_extension("tmp.o");
        let out = compiler
            .to_command()
            .arg("-c")
            .arg(unit)
            .arg("-o")
            .arg(&tmp)
            .output()?;
        if !out.status.success() {
            return Err(anyhow!(
                "{}: {}",
                unit.display(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        std::fs::rename(&tmp, &obj)?;
        Ok((obj, true))
    });
    let compiled: Vec<_> = compiled.into_iter().collect::<Result<_>>()?;
    let cxx_s = t1.elapsed().as_secs_f64();
    let fresh = compiled.iter().filter(|c| c.1).count();
    let lib = out_dir.join("libengine_cpu_kernels.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = build.get_archiver();
    ar.arg("crs").arg(&lib);
    for (o, _) in &compiled {
        ar.arg(o);
    }
    let st = ar.status()?;
    anyhow::ensure!(st.success(), "ar failed");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=engine_cpu_kernels");
    let target = env::var("TARGET")?;
    println!(
        "cargo:rustc-link-lib={}",
        if target.contains("apple") {
            "c++"
        } else {
            "stdc++"
        }
    );
    // (Reported by `cargo build -vv`, and in the table: what an edit costs.)
    println!(
        "cargo:warning=engine-cpu: {} modules, Slang → C++ {slang_s:.1} s, C++ → objects {cxx_s:.1} s ({fresh} of {} compiled, the rest kept)",
        picked.len(),
        compiled.len()
    );

    let mut table = String::from("// Generated by engine-cpu's build.rs.\n");
    let _ = writeln!(
        table,
        "pub const BUILD_SECONDS: (f64, f64, usize) = ({slang_s:.3}, {cxx_s:.3}, {fresh});"
    );
    table.push_str("extern \"C\" {\n");
    for k in &generated {
        let _ = writeln!(
            table,
            "    fn {}(lane: *mut core::ffi::c_void, globals: *mut core::ffi::c_void);",
            k.symbol
        );
        let _ = writeln!(table, "    fn {}_reset();", k.symbol);
    }
    table.push_str("}\npub static CPU_EXPLICIT_KERNELS: &[CpuKernel] = &[\n");
    let mut by_name = generated
        .iter()
        .zip(&picked)
        .map(|(k, m)| (m.0.as_str(), k))
        .collect::<Vec<_>>();
    by_name.sort_by_key(|x| x.0);
    for (name, entry, _) in &modules {
        let k = by_name
            .binary_search_by_key(&name.as_str(), |x| x.0)
            .ok()
            .map(|i| by_name[i].1);
        let Some(k) = k else {
            let _ = writeln!(table, "    CpuKernel {{ name: {name:?}, entry: {entry:?}, run: None, reset: None, threads: [0; 3], barriers: false, groupshared: 0, params_bytes: 0, binds: &[] }},");
            continue;
        };
        let mut binds = String::new();
        let mut params_bytes = 0;
        for f in &k.fields {
            let slot = slots
                .get(&f.name)
                .ok_or_else(|| anyhow!("{name}: global {} has no vk::binding", f.name))?;
            let _ = write!(binds, "({}, {}, {slot}, {}), ", f.offset, f.size, f.stride);
            params_bytes = params_bytes.max(f.offset + f.size);
        }
        let _ = writeln!(
            table,
            "    CpuKernel {{ name: {name:?}, entry: {entry:?}, run: Some({}), reset: Some({}_reset), threads: {:?}, barriers: {}, groupshared: {}, params_bytes: {params_bytes}, binds: &[{binds}] }},",
            k.symbol, k.symbol, k.threads, k.barriers, k.groupshared
        );
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("cpu_explicit_kernels.rs"), table)?;
    Ok(())
}

/// A module's name as a C identifier.
fn symbol(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}
