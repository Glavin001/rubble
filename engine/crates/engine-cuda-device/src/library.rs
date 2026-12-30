//! The kernel library `build.rs` writes: a header line a kernel, then the device code.

use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::sync::OnceLock;

/// A field of a kernel's `SLANG_globalParams`: a pointer (8 bytes), or a pointer and an
/// element count (16).
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    pub offset: usize,
    pub bytes: usize,
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub threads: [u32; 3],
    pub fields: Vec<Field>,
    code: std::ops::Range<usize>,
}

pub struct Library {
    entries: HashMap<(String, String), Entry>,
    bytes: std::borrow::Cow<'static, [u8]>,
    code_at: usize,
    /// Its kernels check every index (`checked.h`).
    pub checked: bool,
}

const MAGIC: &str = "RUBBLE-CUDA-1 ";

impl Library {
    pub fn parse(bytes: std::borrow::Cow<'static, [u8]>) -> Result<Library> {
        let end = bytes.iter().position(|&b| b == b'\n').ok_or_else(|| anyhow!("not a kernel library"))?;
        let first = std::str::from_utf8(&bytes[..end])?;
        let head = first.strip_prefix(MAGIC).ok_or_else(|| anyhow!("not a kernel library ({first:?})"))?;
        let (head, checked) = head.strip_suffix(" checked").map_or((head, false), |h| (h, true));
        let head: usize = head.parse()?;
        let code_at = end + 1 + head;
        let text = std::str::from_utf8(bytes.get(end + 1..code_at).ok_or_else(|| anyhow!("cut short"))?)?;
        let mut entries = HashMap::new();
        for line in text.lines() {
            let c: Vec<&str> = line.split('\t').collect();
            let [module, entry, x, y, z, fields, at, len] = c[..] else { bail!("bad line {line:?}") };
            let fields = fields
                .split(',')
                .filter(|f| !f.is_empty())
                .map(|f| {
                    let p: Vec<&str> = f.split(':').collect();
                    let [name, offset, bytes] = p[..] else { bail!("bad field {f:?}") };
                    Ok(Field { name: name.into(), offset: offset.parse()?, bytes: bytes.parse()? })
                })
                .collect::<Result<Vec<_>>>()?;
            let (at, len): (usize, usize) = (at.parse()?, len.parse()?);
            if bytes.len() < code_at + at + len {
                bail!("cut short at {module}.{entry}");
            }
            let e = Entry { threads: [x.parse()?, y.parse()?, z.parse()?], fields, code: at..at + len };
            entries.insert((module.to_string(), entry.to_string()), e);
        }
        Ok(Library { entries, bytes, code_at, checked })
    }

    /// The library this process runs: `RUBBLE_CUDA_KERNELS`'s file; the one inside it
    /// (`embed`); the one shipped with it (`PROGRAM.cudalib`, or `kernels.cudalib` in its
    /// folder); else the file its build wrote.
    pub fn get() -> Result<&'static Library> {
        static LIBRARY: OnceLock<std::result::Result<Library, String>> = OnceLock::new();
        LIBRARY.get_or_init(|| Self::open().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("the CUDA kernel library: {e}"))
    }

    fn open() -> Result<Library> {
        #[cfg(feature = "embed")]
        if std::env::var_os("RUBBLE_CUDA_KERNELS").is_none() {
            return Self::parse(std::borrow::Cow::Borrowed(include_bytes!(env!("RUBBLE_CUDA_LIBRARY"))));
        }
        let shipped = || {
            let program = std::env::current_exe().ok()?;
            let mut own = program.clone().into_os_string();
            own.push(".cudalib");
            [own.into(), program.with_file_name("kernels.cudalib")].into_iter().find(|p: &std::path::PathBuf| p.is_file())
        };
        let path = std::env::var_os("RUBBLE_CUDA_KERNELS").map(Into::into).or_else(shipped).unwrap_or_else(|| env!("RUBBLE_CUDA_LIBRARY").into());
        let read = std::fs::read(&path).with_context(|| format!("{} (RUBBLE_CUDA_KERNELS names another file)", path.display()))?;
        Self::parse(read.into()).with_context(|| path.display().to_string())
    }

    /// `entry` of `module`; without an entry the module's only one.
    pub fn find(&self, module: &str, entry: Option<&str>) -> Result<(&str, &Entry)> {
        if let Some(e) = entry {
            if let Some(((_, name), x)) = self.entries.get_key_value(&(module.to_string(), e.to_string())) {
                return Ok((name, x));
            }
            bail!("no kernel {module}.{e}");
        }
        let mut of = self.entries.iter().filter(|((m, _), _)| m == module);
        match (of.next(), of.next()) {
            (Some(((_, name), x)), None) => Ok((name, x)),
            (None, _) => bail!("no kernel module {module}"),
            _ => bail!("module {module} has several entries: name one"),
        }
    }

    /// The device code (empty: the library was built without nvcc).
    pub fn code(&self, e: &Entry) -> &[u8] {
        &self.bytes[self.code_at + e.code.start..self.code_at + e.code.end]
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str, &Entry)> {
        self.entries.iter().map(|((m, e), x)| (m.as_str(), e.as_str(), x))
    }
}

/// `(name, group, binding)` of each resource a WGSL module declares, the names as in the
/// Slang source: `@binding(6) @group(0) var<uniform> gHost_0 : …` is `("gHost", 0, 6)`. The
/// WGSL is how the caller says which number is which buffer; the kernel's code is the
/// library's.
pub fn wgsl_bindings(wgsl: &str) -> Vec<(String, u32, u32)> {
    let number = |line: &str, key: &str| line.split_once(key).and_then(|(_, r)| r.split_once(')')).and_then(|(n, _)| n.trim().parse::<u32>().ok());
    wgsl.lines()
        .filter(|l| l.contains("@binding("))
        .filter_map(|l| {
            let (binding, group) = (number(l, "@binding(")?, number(l, "@group(")?);
            let name = l.split_once(" var")?.1;
            let name = if name.starts_with('<') { name.split_once('>')?.1 } else { name };
            let name = name.split(':').next()?.trim();
            // Slang numbers every name: `gHost_0`.
            let name = match name.rsplit_once('_') {
                Some((n, d)) if !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()) => n,
                _ => name,
            };
            Some((name.to_string(), group, binding))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_library_reads_back() {
        let head = "a\tmain\t64\t1\t1\tgHost:0:8,gData:8:16\t0\t3\nm\tx\t1\t1\t1\t\t64\t0\nm\ty\t1\t1\t1\t\t64\t0\n";
        let mut b = format!("{MAGIC}{}\n{head}", head.len()).into_bytes();
        b.extend_from_slice(b"abc");
        b.resize(b.len() + 61, 0);
        let l = Library::parse(b.clone().into()).unwrap();
        let (name, e) = l.find("a", None).unwrap();
        assert_eq!((name, e.threads, l.code(e)), ("main", [64, 1, 1], &b"abc"[..]));
        assert_eq!(e.fields[1], Field { name: "gData".into(), offset: 8, bytes: 16 });
        assert!(l.find("a", Some("other")).is_err() && l.find("b", None).is_err() && l.find("m", None).is_err());
        assert!(Library::parse(b[..60].to_vec().into()).is_err());
    }

    #[test]
    fn bindings_come_from_the_wgsl() {
        let w = "@binding(22) @group(0) var<uniform> gPass_0 : PassUniform_std140_0;\n@binding(7) @group(1) var<storage, read_write> work_list_0 : array<atomic<u32>>;\nfn f() {}\n";
        assert_eq!(wgsl_bindings(w), [("gPass".to_string(), 0, 22), ("work_list".to_string(), 1, 7)]);
    }

    /// Every buffer a kernel's code reads has its number in the WGSL built from the same
    /// source (the stress solver's, which is checked in; the World's is checked where it is
    /// built, `engine-webgpu`'s `cuda_library` test).
    #[test]
    fn the_stress_solvers_wgsl_names_every_field() {
        let lib = Library::get().unwrap();
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../stress-oracle/crates/stress-gpu/shaders/generated");
        let mut seen = 0;
        for (module, entry, e) in lib.iter() {
            let Ok(wgsl) = std::fs::read_to_string(format!("{dir}/{module}.wgsl")) else { continue };
            seen += 1;
            let names = wgsl_bindings(&wgsl);
            for f in &e.fields {
                assert!(names.iter().any(|n| n.0 == f.name), "{module}.{entry}: {} is in no binding of the WGSL", f.name);
            }
        }
        assert!(seen > 100, "{seen} kernels of the stress solver");
    }
}
