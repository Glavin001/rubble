//! Slang's CUDA prelude, corrected where it differs from the other targets.

use anyhow::{bail, Context, Result};

/// [`fix_prelude`] on a `.cu` file slangc wrote (`cuda_layout::compile_kernel_at`).
pub(crate) fn fix_file(path: &std::path::Path) -> Result<()> {
    let text = std::fs::read_to_string(path)?;
    let fixed = fix_prelude(&text).with_context(|| format!("{}", path.display()))?;
    if fixed != text {
        std::fs::write(path, fixed)?;
    }
    Ok(())
}

/// Slang's CUDA prelude (2026.19): `asint` of a `uint`, as slangc writes it inline.
const ASINT_UNSIGNED: &str =
    "SLANG_FORCE_INLINE SLANG_CUDA_CALL uint32_t U32_asint(int32_t x)\n{\n    return uint32_t(x);\n}";
const ASINT_SIGNED: &str =
    "SLANG_FORCE_INLINE SLANG_CUDA_CALL int32_t U32_asint(uint32_t x)\n{\n    return int32_t(x);\n}";
/// After an `#include` of the prelude (the build's form): the prelude's definition
/// renamed by a macro before the include, the signed one after it.
const ASINT_AFTER_INCLUDE: &str = "#undef U32_asint\n// (engine_slang_build::cuda_layout::fix_prelude: asint of a uint is signed.)\n\
    SLANG_FORCE_INLINE SLANG_CUDA_CALL int32_t U32_asint(uint32_t x)\n{\n    return int32_t(x);\n}\n";

/// Slang's CUDA prelude declares `asint` of a `uint` (`U32_asint`) as returning
/// `uint32_t`, so on CUDA alone `asint(u) > 0`, `< 0`, `min`/`max`, shifts, division and
/// conversion to float treat a negative int as a large unsigned one (WGSL, MSL and SPIR-V
/// return a signed int). It made every test `asint(throttle) > 0` (the kept pair list's
/// `pairReuseNear`, the early pairs, the grid list, the members' tests) skip each triangle
/// hit at the step before (its throttle word -20000 read as above 0), so the CUDA frame
/// kernel and the kept list found no self-collision on those triangles while the wide
/// walk (`int w = asint(...)`) did (car-step-floor.md §8). The definition is replaced by the
/// signed one: inline, or (the prelude `#include`d) renamed by a macro around the include
/// and the signed one defined after it. A prelude in neither form fails the build.
pub fn fix_prelude(text: &str) -> Result<String> {
    if text.contains(ASINT_AFTER_INCLUDE)
        || (text.contains(ASINT_SIGNED) && !text.contains(ASINT_UNSIGNED))
    {
        return Ok(text.to_string());
    }
    if text.contains(ASINT_UNSIGNED) {
        return Ok(text.replace(ASINT_UNSIGNED, ASINT_SIGNED));
    }
    let include = text
        .lines()
        .find(|l| l.starts_with("#include") && l.trim_end().ends_with("slang-cuda-prelude.h\""));
    match include {
        Some(line) => Ok(text.replacen(
            line,
            &format!(
                "#define U32_asint rubble_slang_U32_asint_unsigned\n{line}\n{ASINT_AFTER_INCLUDE}"
            ),
            1,
        )),
        None if text.contains("U32_asint(") => {
            bail!("U32_asint used with Slang's CUDA prelude in a form fix_prelude does not know: asint could compare unsigned on CUDA")
        }
        None => Ok(text.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::{fix_prelude, ASINT_AFTER_INCLUDE, ASINT_SIGNED, ASINT_UNSIGNED};

    /// `asint` of a uint is signed on CUDA too: the prelude's unsigned definition is
    /// replaced inline, or renamed around its `#include` with the signed one after;
    /// fixing twice changes nothing; an unknown form is refused.
    #[test]
    fn asint_is_signed_on_cuda() {
        let body = "int k(uint32_t u) { return U32_asint(u) > 0; }\n";
        let cu = format!("#define X 1\n{ASINT_UNSIGNED}\n{body}");
        let out = fix_prelude(&cu).unwrap();
        assert!(out.contains(ASINT_SIGNED) && !out.contains(ASINT_UNSIGNED));
        assert_eq!(fix_prelude(&out).unwrap(), out);
        let inc = format!("#include \"/opt/slang/include/slang-cuda-prelude.h\"\n\n{body}");
        let out = fix_prelude(&inc).unwrap();
        assert!(out.starts_with("#define U32_asint rubble_slang_U32_asint_unsigned\n#include \"/opt/slang/include/slang-cuda-prelude.h\"\n"));
        assert!(out.contains(&format!("{ASINT_AFTER_INCLUDE}\n\n{body}")));
        assert_eq!(fix_prelude(&out).unwrap(), out);
        assert!(fix_prelude(&format!("#include \"prelude.h\"\n{body}")).is_err());
        assert_eq!(
            fix_prelude("int k() { return 1; }").unwrap(),
            "int k() { return 1; }"
        );
    }
}
