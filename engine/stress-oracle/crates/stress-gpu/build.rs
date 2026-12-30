//! Compiles the checked-in Metal Shading Language (generated from Slang by
//! `scripts/compile_shaders.sh`) into `.metallib` libraries with Xcode's `metal`, so
//! shader errors surface at build time and nothing is compiled at run time. Without
//! Xcode (or off macOS) the libraries are left empty and the solver compiles the MSL
//! source at load instead.
//!
//! Each shader is built twice: the parity library without fast math (IEEE division and
//! square root, no reassociation), and `<name>.fast.metallib` with it, for production
//! (`STRESS_GPU_MATH=fast`). The shaders test NaN by its bits, so fast math (which
//! assumes no NaN) keeps their sentinels.
//!
//! `STRESS_GPU_METAL_CONTRACT=off` builds both without floating-point contraction (no
//! fused multiply-adds the source does not write): a diagnostic. With it, two shapes of
//! the same arithmetic give the same digests, which separates a fused-rounding difference
//! from a semantic one. It proves nothing about the default build, which once compiled a
//! correct rewrite wrongly (findings/substep-latency.md).

use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let generated = Path::new("shaders/generated");
    println!("cargo:rerun-if-changed=shaders/generated");
    println!("cargo:rerun-if-env-changed=STRESS_GPU_METAL_CONTRACT");
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    let mut entries: Vec<_> = std::fs::read_dir(generated).expect("shaders/generated").flatten().map(|e| e.path()).collect();
    entries.sort();
    reflect_bindings(&entries, &out.join("entry_bindings.rs"));
    for metal in entries.iter().filter(|p| p.extension().is_some_and(|e| e == "metal")) {
        let name = metal.file_stem().unwrap().to_string_lossy().to_string();
        println!("cargo:rerun-if-changed={}", metal.display());
        for (suffix, fast) in [("", false), (".fast", true)] {
            let lib = out.join(format!("{name}{suffix}.metallib"));
            let built = macos && compile(metal, &out.join(format!("{name}{suffix}.air")), &lib, fast);
            if !built {
                std::fs::write(&lib, []).expect("write placeholder metallib");
            }
        }
    }
}

/// Writes `entry_bindings.rs`: for every generated WGSL module, how many storage buffers its
/// group 0 declares, and the group-0 bindings each entry point uses (Naga's validation
/// reports every global an entry point reaches, through the functions it calls). A device
/// that allows fewer storage buffers per stage than a module declares builds each entry's
/// layout from its own bindings (`Gpu::compute`).
fn reflect_bindings(paths: &[PathBuf], out: &Path) {
    use naga::valid::{Capabilities, ValidationFlags, Validator};
    let mut modules = String::new();
    let mut entries = String::new();
    for wgsl in paths.iter().filter(|p| p.extension().is_some_and(|e| e == "wgsl")) {
        let name = wgsl.file_stem().unwrap().to_string_lossy().to_string();
        let source = std::fs::read_to_string(wgsl).expect("read generated WGSL");
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}: {}", wgsl.display(), e.emit_to_string(&source)));
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}: {}", wgsl.display(), e.emit_to_string(&source)));
        let group0 = |g: &naga::GlobalVariable| g.binding.as_ref().filter(|b| b.group == 0).map(|b| b.binding);
        let storage = module.global_variables.iter().filter(|(_, g)| group0(g).is_some() && matches!(g.space, naga::AddressSpace::Storage { .. })).count();
        let buffers = module.global_variables.iter().filter(|(_, g)| group0(g).is_some()).count();
        modules.push_str(&format!("    (\"{name}\", {storage}, {buffers}),\n"));
        for (i, ep) in module.entry_points.iter().enumerate() {
            let uses = info.get_entry_point(i);
            let reached: Vec<&naga::GlobalVariable> = module.global_variables.iter().filter(|(h, _)| !uses[*h].is_empty()).map(|(_, g)| g).collect();
            let mut used: Vec<u32> = reached.iter().filter_map(|g| group0(g)).collect();
            used.sort_unstable();
            let storage = reached.iter().filter(|g| group0(g).is_some() && matches!(g.space, naga::AddressSpace::Storage { .. })).count();
            let size = ep.workgroup_size;
            entries.push_str(&format!("    (\"{name}\", \"{}\", &{used:?}, {storage}, ({}, {}, {})),\n", ep.name, size[0], size[1], size[2]));
        }
    }
    let text = format!(
        "/// (module, storage buffers its group 0 declares, buffers of every kind)\npub static MODULE_STORAGE: &[(&str, u32, u32)] = &[\n{modules}];\n\
         /// (module, entry point, group-0 bindings the entry point uses, storage buffers among them, workgroup size)\npub static ENTRY_BINDINGS: &[(&str, &str, &[u32], u32, (u32, u32, u32))] = &[\n{entries}];\n"
    );
    std::fs::write(out, text).expect("write entry_bindings.rs");
}

fn compile(metal: &Path, air: &Path, lib: &Path, fast: bool) -> bool {
    let run = |args: &[&std::ffi::OsStr]| match Command::new("xcrun").args(args).status() {
        Ok(s) if s.success() => true,
        Ok(s) => {
            println!("cargo:warning=xcrun {:?} failed ({s}); MSL will be compiled at load", args);
            false
        }
        Err(e) => {
            println!("cargo:warning=xcrun unavailable ({e}); MSL will be compiled at load");
            false
        }
    };
    let math = if fast { "-ffast-math" } else { "-fno-fast-math" };
    let mut args: Vec<&std::ffi::OsStr> = vec!["-sdk".as_ref(), "macosx".as_ref(), "metal".as_ref(), math.as_ref()];
    if std::env::var("STRESS_GPU_METAL_CONTRACT").as_deref() == Ok("off") {
        args.push("-ffp-contract=off".as_ref());
    }
    args.extend::<[&std::ffi::OsStr; 4]>(["-c".as_ref(), metal.as_os_str(), "-o".as_ref(), air.as_os_str()]);
    run(&args)
        && run(&["-sdk".as_ref(), "macosx".as_ref(), "metallib".as_ref(), air.as_os_str(), "-o".as_ref(), lib.as_os_str()])
}
