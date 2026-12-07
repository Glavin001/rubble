//! Slang → C++ for the CPU executor (engine-cpu): the production kernels, unchanged, built
//! as native code that runs on any machine without a GPU.
//!
//! Slang's C++ target leaves out three things a GPU kernel relies on; this module
//! supplies them without touching the kernel source:
//!
//! * **Barriers.** Slang refuses `AllMemoryBarrierWithGroupSync` and its forms on the
//!   C++ target. A wrapper places `cpp_shim.slang` ahead of the kernel and `-D` macros
//!   map the barriers onto `rubbleCpuBarrier`, a call into the runtime (engine-cpu's
//!   `runtime.cpp`), which runs a workgroup's lanes as fibers and switches lanes there.
//! * **`Atomic<T>`** (no C++ form in Slang) maps onto a plain value type with the same
//!   methods: lanes switch only at barriers, so a read-modify-write is atomic.
//! * **`groupshared`.** Slang emits each groupshared variable as a local of the entry
//!   function, so each lane would have its own copy. [`hoist_groupshared`] moves them
//!   out as `static thread_local`: one copy that every lane of the workgroup (one OS
//!   thread) shares, as on a GPU, zeroed at each workgroup's start by the module's reset
//!   function, as WGSL zero-initializes workgroup memory.
//!
//! WGSL also zero-initializes function variables; engine-cpu compiles with
//! `-ftrivial-auto-var-init=zero` for the same.
//!
//! Each module's code goes into a namespace of its own (every module of a source has
//! the same type and entry names) with one `extern "C"` function per module that runs
//! one lane, `rubble_cpu_<symbol>(ComputeThreadVaryingInput*, globals)`.
//!
//! The globals are the CUDA target's layout: a uniform block is a pointer and a
//! structured buffer `{pointer, element count}`, at the offsets reflection gives.

use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};

/// The shim placed ahead of every kernel (see the module docs).
pub const SHIM: &str = include_str!("cpp_shim.slang");

/// The macros that route the kernel's barriers and atomics to [`SHIM`].
pub const SHIM_DEFINES: [(&str, &str); 4] = [
    ("Atomic", "RubbleCpuAtomic"),
    ("AllMemoryBarrierWithGroupSync", "rubbleCpuBarrier"),
    ("GroupMemoryBarrierWithGroupSync", "rubbleCpuBarrier"),
    ("DeviceMemoryBarrierWithGroupSync", "rubbleCpuBarrier"),
];

/// One global of the kernel's globals struct: a uniform block pointer (8 bytes) or a
/// structured buffer (16 bytes: pointer, element count) of `stride`-byte elements.
#[derive(Clone, Debug)]
pub struct CppField {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    /// Bytes per element (a buffer's count is its bytes over this; 0 for a pointer).
    pub stride: u32,
}

#[derive(Clone, Debug)]
pub struct CppKernel {
    pub threads: [u32; 3],
    pub fields: Vec<CppField>,
    /// The kernel calls a workgroup barrier (its lanes need fibers).
    pub barriers: bool,
    /// Groupshared variables made shared ([`hoist_groupshared`]).
    pub groupshared: usize,
    /// The `extern "C"` function that runs one lane.
    pub symbol: String,
}

/// Compile `entry` of `source` (under `root`, the engine's Slang tree; includes from its
/// `physics` and `kernels`) to C++ at `dest`, with `defines` (the module's, as for the
/// GPU targets) and the shim. `symbol` names the module's namespace and lane function.
pub fn compile_kernel_cpp(
    root: &Path,
    source: &Path,
    entry: &str,
    dest: &Path,
    defines: &[(&str, &str)],
    symbol: &str,
) -> Result<CppKernel> {
    let dir = dest
        .parent()
        .ok_or_else(|| anyhow!("{}: no directory", dest.display()))?;
    std::fs::create_dir_all(dir)?;
    // A wrapper per module (modules compile in parallel): the shim, then the kernel.
    let name = source
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("{}: no file name", source.display()))?;
    let wrapper = dir.join(format!("{symbol}.wrap.slang"));
    write_if_changed(&wrapper, &format!("{SHIM}\n#include \"{name}\"\n"))?;
    let raw = dir.join(format!("{symbol}.slang.cpp"));
    let reflection = dir.join(format!("{symbol}.json"));
    let mut all: Vec<(&str, &str)> = defines.to_vec();
    all.extend_from_slice(&SHIM_DEFINES);
    let source_dir = source.parent().unwrap_or(root);
    let include_dirs = [
        root.join("physics"),
        root.join("kernels"),
        source_dir.to_path_buf(),
    ];
    let include_dirs: Vec<&Path> = include_dirs.iter().map(PathBuf::as_path).collect();
    crate::Slangc {
        source: &wrapper,
        entries: &[(entry, "compute")],
        target: "cpp",
        include_dirs: &include_dirs,
        defines: &all,
        out: &raw,
        out_ext: "cpp",
        reflection: Some(&reflection),
        base: Some(root),
    }
    .run()
    .with_context(|| format!("slangc {entry} (cpp)"))?;
    let text = std::fs::read_to_string(&raw)?;
    let hazards = crate::cuda_layout::deferred_load_hazards(&text);
    if !hazards.is_empty() {
        bail!(
            "{symbol}: Slang's C++ output reads a buffer element after storing to it:\n  {}",
            hazards.join("\n  ")
        );
    }
    let (text, shared) = hoist_groupshared(&text);
    let barriers = text.contains("rubble_cpu_barrier()");
    let text = namespaced(&text, entry, symbol, &shared)?;
    let groupshared = shared.len();
    write_if_changed(dest, &text)?;
    let json = std::fs::read_to_string(&reflection)?;
    Ok(CppKernel {
        threads: crate::msl_layout::reflected_threads(&json, entry)?,
        fields: fields(&json, entry)?,
        barriers,
        groupshared,
        symbol: format!("rubble_cpu_{symbol}"),
    })
}

fn write_if_changed(path: &Path, text: &str) -> Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() != Some(text) {
        std::fs::write(path, text)?;
    }
    Ok(())
}

/// Make every groupshared variable one copy per OS thread, zeroed at the start of each
/// workgroup as WGSL zero-initializes workgroup memory. Slang emits each as a local of
/// the entry function wired into the kernel context,
/// `T gsX_1;` then `(&kernelContext_N)->gsX_0 = &gsX_1;`. The local's declaration moves
/// out of the function as `static thread_local` (returned, to be placed ahead of the
/// entry); the module's reset function zeroes them. (Private `static` globals are context
/// fields by value, not pointers, and stay per lane.) Returns the text without those
/// declarations, and the declarations.
pub fn hoist_groupshared(text: &str) -> (String, Vec<(String, String)>) {
    let mut lines: Vec<Option<String>> = text.lines().map(|l| Some(l.to_string())).collect();
    let mut hoisted = Vec::new();
    let mut last_decl: Option<usize> = None;
    for i in 0..lines.len() {
        let Some(t) = lines[i].as_deref().map(str::trim) else {
            continue;
        };
        if t.is_empty() || t.starts_with("#line") {
            continue;
        }
        if t.starts_with("(&kernelContext_") && t.contains("= &") && t.ends_with(';') {
            let local = t
                .rsplit("= &")
                .next()
                .unwrap_or("")
                .trim_end_matches(';')
                .trim()
                .to_string();
            if let Some(d) = last_decl {
                let decl = lines[d].as_deref().unwrap_or("").trim().to_string();
                if decl.ends_with(&format!(" {local};")) && !decl.starts_with("static ") {
                    hoisted.push((local, decl));
                    lines[d] = None;
                }
            }
        }
        last_decl = Some(i);
    }
    let mut out = lines.into_iter().flatten().collect::<Vec<_>>().join("\n");
    out.push('\n');
    (out, hoisted)
}

/// Slang's C++ prelude (2026.19) declares `asint` of a `uint` (`U32_asint`) as returning
/// `uint32_t`, as its CUDA prelude does (`cuda_prelude.rs`): `asint(u) > 0` then holds for a
/// negative int, so every `asint(throttle) > 0` test skipped a triangle hit the step before
/// (its throttle -20000), and the wall crash left the reference at its 28th step. Declared
/// in the module's namespace, the signed one hides the prelude's for every call there.
const ASINT_SIGNED: &str =
    "// (cpp_layout: asint of a uint is signed, as in WGSL, MSL and SPIR-V.)\n\
    SLANG_FORCE_INLINE int32_t U32_asint(uint32_t x) { return int32_t(x); }\n";

/// The shim's `RubbleCpuAtomic` operations (`cpp_shim.slang`): relaxed C++ atomics, so a
/// dispatch's workgroups may run on several OS threads (engine-cpu, RUBBLE_CPU_THREADS).
/// The GPU's own atomics are relaxed too; a dispatch's end is the only ordering the
/// kernels rely on, and the runtime joins its threads there.
const ATOMICS: &str = "// (cpp_layout: the shim's atomics.)\n\
    template<class T> SLANG_FORCE_INLINE T rubble_atomic_load(T* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }\n\
    template<class T> SLANG_FORCE_INLINE void rubble_atomic_store(T* p, T x) { __atomic_store_n(p, x, __ATOMIC_RELAXED); }\n\
    template<class T> SLANG_FORCE_INLINE T rubble_atomic_cas(T* p, T c, T x) {\n\
        __atomic_compare_exchange_n(p, &c, x, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED); return c; }\n\
    template<class T> SLANG_FORCE_INLINE T rubble_atomic_rmw(T* p, T x, int op) {\n\
        switch (op) {\n\
        case 0: return __atomic_fetch_add(p, x, __ATOMIC_RELAXED);\n\
        case 1: return __atomic_fetch_sub(p, x, __ATOMIC_RELAXED);\n\
        case 4: return __atomic_fetch_or(p, x, __ATOMIC_RELAXED);\n\
        case 5: return __atomic_fetch_and(p, x, __ATOMIC_RELAXED);\n\
        case 6: return __atomic_fetch_xor(p, x, __ATOMIC_RELAXED);\n\
        case 7: return __atomic_exchange_n(p, x, __ATOMIC_RELAXED);\n\
        default: {\n\
            T o = __atomic_load_n(p, __ATOMIC_RELAXED);\n\
            for (;;) {\n\
                T n = op == 2 ? (x < o ? x : o) : (x > o ? x : o);\n\
                if (n == o || __atomic_compare_exchange_n(p, &o, n, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return o;\n\
            }\n\
        }\n\
        }\n\
    }\n";

/// The module's code in `namespace rubble_<symbol>`, its exports made internal, its
/// groupshared variables ([`hoist_groupshared`]) ahead of the entry, and two `extern "C"`
/// functions: `rubble_cpu_<symbol>` runs one lane, `rubble_cpu_<symbol>_reset` zeroes
/// the workgroup's shared memory.
fn namespaced(
    text: &str,
    entry: &str,
    symbol: &str,
    shared: &[(String, String)],
) -> Result<String> {
    // The prelude and its `using` stay at file scope.
    let anchor = "using namespace SLANG_PRELUDE_NAMESPACE;\n#endif\n";
    let at = text
        .find(anchor)
        .ok_or_else(|| anyhow!("{symbol}: no prelude in Slang's C++ output"))?
        + anchor.len();
    let mut body = text[at..].replace("SLANG_PRELUDE_EXPORT\n", "");
    let thread = format!("{entry}_Thread(");
    if !body.contains(&thread) {
        bail!("{symbol}: Slang's C++ output has no {entry}_Thread");
    }
    let head = format!("\nvoid _{entry}(");
    let at_entry = body
        .find(&head)
        .ok_or_else(|| anyhow!("{symbol}: no _{entry} in Slang's C++ output"))?;
    let mut decls = String::from("\n// Groupshared (cpp_layout::hoist_groupshared).\n");
    let mut reset = String::from("\nvoid rubble_reset_shared()\n{\n");
    for (name, decl) in shared {
        decls.push_str(&format!("static thread_local {decl}\n"));
        reset.push_str(&format!(
            "    std::memset((void*)&{name}, 0, sizeof({name}));\n"
        ));
    }
    reset.push_str("}\n");
    body.insert_str(at_entry, &format!("{decls}{reset}"));
    Ok(format!(
        "{}\n#include <cstring>\nextern \"C\" void rubble_cpu_barrier();\nnamespace rubble_{symbol} {{\n{ASINT_SIGNED}{ATOMICS}{body}\n}} // namespace\n\
         extern \"C\" void rubble_cpu_{symbol}(ComputeThreadVaryingInput* lane, void* globals)\n\
         {{\n    rubble_{symbol}::{entry}_Thread(lane, nullptr, globals);\n}}\n\
         extern \"C\" void rubble_cpu_{symbol}_reset()\n{{\n    rubble_{symbol}::rubble_reset_shared();\n}}\n",
        &text[..at]
    ))
}

/// The globals with their offsets, sizes and element strides.
fn fields(json: &str, entry: &str) -> Result<Vec<CppField>> {
    let v: serde_json::Value =
        serde_json::from_str(json).with_context(|| format!("{entry}: reflection json"))?;
    let params = v["parameters"]
        .as_array()
        .ok_or_else(|| anyhow!("{entry}: reflection has no parameters"))?;
    let mut out = Vec::new();
    for p in params {
        let b = &p["binding"];
        let name = p["name"]
            .as_str()
            .ok_or_else(|| anyhow!("{entry}: unnamed global"))?
            .to_string();
        if b["kind"] != "uniform" {
            bail!(
                "{entry}: global {name} is bound as {}, not uniform",
                b["kind"]
            );
        }
        let num = |k: &str| {
            b[k].as_u64()
                .map(|x| x as u32)
                .ok_or_else(|| anyhow!("{entry}: global {name} has no {k}"))
        };
        let (size, offset) = (num("size")?, num("offset")?);
        if size != 8 && size != 16 {
            bail!("{entry}: global {name} is {size} bytes (expected a pointer or buffer)");
        }
        let stride = if size == 16 {
            element_stride(&p["type"]["resultType"]).unwrap_or(4)
        } else {
            0
        };
        out.push(CppField {
            name,
            offset,
            size,
            stride,
        });
    }
    Ok(out)
}

fn element_stride(t: &serde_json::Value) -> Option<u32> {
    let sizes = t["sizes"].as_array()?;
    sizes
        .iter()
        .find(|s| s["kind"] == "uniform")
        .and_then(|s| s["value"].as_u64())
        .map(|x| x as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groupshared_locals_become_thread_local() {
        let src = "void f()\n{\n    KernelContext_0 kernelContext_1;\n\n    FixedArray<uint32_t, 4>  gsA_1;\n\n#line 3\n    (&kernelContext_1)->gsA_0 = &gsA_1;\n    uint32_t i_0;\n}\n";
        let (out, shared) = hoist_groupshared(src);
        assert_eq!(
            shared,
            vec![(
                "gsA_1".to_string(),
                "FixedArray<uint32_t, 4>  gsA_1;".to_string()
            )]
        );
        assert!(!out.contains("FixedArray<uint32_t, 4>  gsA_1;"));
        assert!(out.contains("    (&kernelContext_1)->gsA_0 = &gsA_1;"));
        assert!(out.contains("    uint32_t i_0;"));
    }
}
