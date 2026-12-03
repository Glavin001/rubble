//! The C++ wrapper, `rubble.hpp`: `rb::World`, a move-only owner of an `RbWorld` with one
//! method per C function that takes the world (`rbBody_SetTransform(world, ...)` is
//! `world.bodySetTransform(...)`). It is written from the C header's own prototypes, so it
//! has every operation the C ABI has and cannot drift from it.
//!
//! What a method changes from its C function, and nothing else:
//! - a failing `RbResult` is thrown as `rb::Error` (its `code`, and `rbGetLastError()` as
//!   its message);
//! - a single result written through a last `T *out` parameter is returned by value;
//! - a definition passed as `const T *def` is taken as `const T &def`.
//!
//! Arrays stay pointer and count, as in C.

use crate::names::cxx_method;

/// One parameter of a C prototype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CParam {
    /// Its type as written (`const struct RbBodyDef *`).
    pub ty: String,
    pub name: String,
}

/// One function declared in the C header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CFunction {
    pub name: String,
    /// Its return type as written (`enum RbResult`).
    pub ret: String,
    pub params: Vec<CParam>,
    /// The comment above it.
    pub docs: Vec<String>,
}

/// Every `rb*` function the header declares, in its order. Errors on a prototype this
/// reader cannot split (a function-pointer parameter), so none is skipped silently.
pub fn functions(header: &str) -> Result<Vec<CFunction>, String> {
    let lines: Vec<&str> = header.lines().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let starts = !line.starts_with(' ')
            && !line.starts_with('#')
            && !line.starts_with("//")
            && !line.starts_with("typedef")
            && line.contains('(')
            && line.split('(').next().is_some_and(|head| {
                head.rsplit(|c: char| !(c.is_alphanumeric() || c == '_')).next().is_some_and(|n| n.starts_with("rb"))
            });
        if !starts {
            i += 1;
            continue;
        }
        let mut docs = Vec::new();
        let mut d = i;
        while d > 0 && lines[d - 1].starts_with("//") {
            d -= 1;
        }
        for l in &lines[d..i] {
            docs.push(l.trim_start_matches("//").strip_prefix(' ').unwrap_or(l.trim_start_matches("//")).to_owned());
        }
        let mut text = String::new();
        loop {
            text.push_str(lines[i].trim());
            text.push(' ');
            i += 1;
            if text.trim_end().ends_with(';') || i >= lines.len() {
                break;
            }
        }
        let text = text.trim().trim_end_matches(';');
        let (head, rest) = text.split_once('(').ok_or_else(|| format!("no `(` in `{text}`"))?;
        let params_text = rest.strip_suffix(')').ok_or_else(|| format!("no closing `)` in `{text}`"))?;
        if params_text.contains('(') {
            return Err(format!("`{text}`: a function-pointer parameter is not supported by the C++ generator"));
        }
        let (ret, name) = split_declarator(head).ok_or_else(|| format!("no name in `{head}`"))?;
        let mut params = Vec::new();
        if params_text.trim() != "void" && !params_text.trim().is_empty() {
            for p in params_text.split(',') {
                let (ty, name) = split_declarator(p).ok_or_else(|| format!("`{text}`: parameter `{p}` has no name"))?;
                params.push(CParam { ty, name });
            }
        }
        out.push(CFunction { name, ret, params, docs });
    }
    Ok(out)
}

/// `const struct RbBodyDef *def` → (`const struct RbBodyDef *`, `def`).
fn split_declarator(text: &str) -> Option<(String, String)> {
    let text = text.trim();
    let at = text.rfind(|c: char| !(c.is_alphanumeric() || c == '_'))? + 1;
    let (ty, name) = text.split_at(at);
    (!name.is_empty() && !ty.trim().is_empty()).then(|| (ty.trim().to_owned(), name.to_owned()))
}

/// A C type as C++ writes it (no `struct` / `enum` keyword).
fn cxx_type(c: &str) -> String {
    c.replace("struct ", "").replace("enum ", "")
}

fn is_world(p: &CParam) -> bool {
    p.name == "world" && cxx_type(&p.ty).replace(' ', "") == "RbWorld*"
}

/// Parameters that say another parameter is an array.
fn has_count(params: &[CParam]) -> bool {
    params.iter().any(|p| {
        let n = p.name.as_str();
        n == "count" || n == "capacity" || n == "len" || n.ends_with("_count") || n.ends_with("_capacity") || n.starts_with("max_")
    })
}

/// The method of `rb::World` for `f`, or `None` when `f` does not take the world first.
fn method(f: &CFunction) -> Option<String> {
    let (first, rest) = f.params.split_first()?;
    if !is_world(first) || f.name == "rbDestroyWorld" {
        return None;
    }
    let name = cxx_method(&f.name)?;
    let fallible = cxx_type(&f.ret) == "RbResult";
    // A single result written through a last `T *out`.
    let by_value = match rest.last() {
        Some(last) if fallible && last.name == "out" && last.ty.ends_with('*') && !last.ty.starts_with("const ") && !has_count(rest) => {
            Some(cxx_type(last.ty.trim_end_matches('*').trim()))
        }
        _ => None,
    };
    let taken = if by_value.is_some() { &rest[..rest.len() - 1] } else { rest };
    let mut decl = Vec::new();
    let mut args = vec!["world_".to_owned()];
    for p in taken {
        let ty = cxx_type(&p.ty);
        if p.name == "def" && ty.starts_with("const ") && ty.ends_with('*') {
            decl.push(format!("{}&{}", ty.trim_end_matches('*'), p.name));
            args.push(format!("&{}", p.name));
        } else {
            let space = if ty.ends_with('*') { "" } else { " " };
            decl.push(format!("{ty}{space}{}", p.name));
            args.push(p.name.clone());
        }
    }
    let mut out = String::new();
    for d in &f.docs {
        out.push_str(&format!("  ///{}{d}\n", if d.is_empty() { "" } else { " " }));
    }
    out.push_str(&format!("  /// C: `{}`.\n", f.name));
    let call = |extra: &str| format!("{}({}{extra})", f.name, args.join(", "));
    match (&by_value, fallible) {
        (Some(t), _) => out.push_str(&format!(
            "  {t} {name}({}) {{\n    {t} out{{}};\n    check({});\n    return out;\n  }}\n",
            decl.join(", "),
            call(", &out")
        )),
        (None, true) => out.push_str(&format!("  void {name}({}) {{ check({}); }}\n", decl.join(", "), call(""))),
        (None, false) if cxx_type(&f.ret) == "void" => {
            out.push_str(&format!("  void {name}({}) {{ {}; }}\n", decl.join(", "), call("")))
        }
        (None, false) => {
            let ret = cxx_type(&f.ret);
            let space = if ret.ends_with('*') { "" } else { " " };
            out.push_str(&format!("  {ret}{space}{name}({}) {{ return {}; }}\n", decl.join(", "), call("")));
        }
    }
    Some(out)
}

/// The C++ method name of each C function that becomes a method of `rb::World`.
pub fn methods(functions: &[CFunction]) -> Vec<(String, String)> {
    functions
        .iter()
        .filter(|f| method(f).is_some())
        .map(|f| (f.name.clone(), cxx_method(&f.name).expect("an rb name")))
        .collect()
}

const PRELUDE: &str = r#"
#ifndef RUBBLE_HPP
#define RUBBLE_HPP

#include "rubble.h"

#include <stdexcept>
#include <utility>

namespace rb {

/// A call the World refused: `code` says how, `what()` is `rbGetLastError()`.
class Error : public std::runtime_error {
 public:
  Error(RbResult code, const char *message)
      : std::runtime_error(message && *message ? message : "rubble: the call failed"), code(code) {}
  RbResult code;
};

/// Throws `Error` unless `result` is `RB_OK`.
inline void check(RbResult result) {
  if (result != RB_OK) throw Error(result, rbGetLastError());
}

/// A world (`RbWorld`), destroyed with this object. Move-only. Every method is the C
/// function named in its comment, with the same arguments after the world: ids are the C
/// ids, definitions the C structs (`rbDefaultBodyDef()` and its siblings give their
/// defaults), arrays a pointer and a count.
class World {
 public:
  /// A world on a new device (`rbCreateWorld`).
  explicit World(const RbWorldDef &def) { check(rbCreateWorld(&def, &world_)); }
  /// Takes ownership of a world another C function created (`rbCreateWorldOnMetal`).
  explicit World(RbWorld *adopted) noexcept : world_(adopted) {}
  ~World() {
    if (world_) rbDestroyWorld(world_);
  }
  World(World &&other) noexcept : world_(std::exchange(other.world_, nullptr)) {}
  World &operator=(World &&other) noexcept {
    if (this != &other) {
      if (world_) rbDestroyWorld(world_);
      world_ = std::exchange(other.world_, nullptr);
    }
    return *this;
  }
  World(const World &) = delete;
  World &operator=(const World &) = delete;

  /// The C world, for a C function this class does not wrap.
  RbWorld *get() const noexcept { return world_; }

"#;

/// `rubble.hpp` for the header text `c_header`.
pub fn header(c_header: &str, banner: &str) -> Result<String, String> {
    let functions = functions(c_header)?;
    let mut out = String::from(banner);
    out.push_str(PRELUDE);
    let mut seen = std::collections::BTreeSet::new();
    let mut first = true;
    for f in &functions {
        let Some(text) = method(f) else { continue };
        let name = cxx_method(&f.name).expect("an rb name");
        if !seen.insert(name.clone()) {
            return Err(format!("two C functions become `rb::World::{name}` (one is `{}`)", f.name));
        }
        if !first {
            out.push('\n');
        }
        first = false;
        out.push_str(&text);
    }
    out.push_str("\n private:\n  RbWorld *world_ = nullptr;\n};\n\n}  // namespace rb\n\n#endif  // RUBBLE_HPP\n");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEADER: &str = "typedef struct RbWorld RbWorld;\n\n// Moves a body.\n// Teleports.\nenum RbResult rbBody_SetTransform(struct RbWorld *world,\n                                  RbBodyId body,\n                                  struct RbTransform transform);\n\nenum RbResult rbCreateBody(struct RbWorld *world, const struct RbBodyDef *def, RbBodyId *out);\n\nenum RbResult rbCreateBodies(struct RbWorld *world,\n                             const struct RbBodyDef *defs,\n                             uint32_t count,\n                             RbBodyId *out);\n\nbool rbBody_IsValid(struct RbWorld *world, RbBodyId body);\n\nstruct RbBodyDef rbDefaultBodyDef(void);\n";

    #[test]
    fn reads_prototypes_and_writes_methods() {
        let fs = functions(HEADER).unwrap();
        assert_eq!(fs.len(), 5);
        assert_eq!(fs[0].docs, ["Moves a body.", "Teleports."]);
        assert_eq!(fs[0].params[2], CParam { ty: "struct RbTransform".into(), name: "transform".into() });
        let h = header(HEADER, "").unwrap();
        assert!(h.contains("  void bodySetTransform(RbBodyId body, RbTransform transform) { check(rbBody_SetTransform(world_, body, transform)); }"));
        // A single result is returned; a definition is a reference.
        assert!(h.contains("  RbBodyId createBody(const RbBodyDef &def) {\n    RbBodyId out{};\n    check(rbCreateBody(world_, &def, &out));\n    return out;\n  }"));
        // An array result stays an out pointer.
        assert!(h.contains("  void createBodies(const RbBodyDef *defs, uint32_t count, RbBodyId *out) { check(rbCreateBodies(world_, defs, count, out)); }"));
        assert!(h.contains("  bool bodyIsValid(RbBodyId body) { return rbBody_IsValid(world_, body); }"));
        // A function without the world is not a method.
        assert!(!h.contains("defaultBodyDef"));
    }
}
