//! The fitted route stands on the kit's general shapes alone (a test).
//!
//! A twin is built by [`super::fitted`]: every part a section swept along a path, a panel from
//! a grid, a block, joins where pieces touch, each at its own gauge and material, from a fit
//! file. No registry design, generated-sedan body or design-route part ([`super::vehicles`],
//! which still lays kit parts over a design) may sit underneath it. This test reads the kit's
//! sources, follows `super::` from `fitted` through every kit module it reaches, and fails if
//! any of them names a design or a design-route module, or takes from the old structure
//! module more than its material grades and steel density.

use std::collections::BTreeSet;

/// Kit modules that build on a design (the design route): the fitted route must not reach them.
const DESIGN_ROUTE: &[&str] = &["vehicles", "cabin", "cabin_floor", "cabin_side", "front", "greenhouse", "rear", "rear_body", "tower", "part", "layout", "mech"];
/// What the old structure module may give the kit: materials, not shapes.
const STRUCTURE_OK: &[&str] = &["Grade", "RHO_STEEL"];

fn source(module: &str) -> Option<String> {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/src/kit");
    std::fs::read_to_string(format!("{dir}/{module}.rs")).ok().or_else(|| std::fs::read_to_string(format!("{dir}/{module}/mod.rs")).ok())
}

/// The kit modules a source names through `super::` (the first path segment, or each name in
/// a `super::{...}` list that is itself a module file).
fn kit_refs(src: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (k, _) in src.match_indices("super::") {
        let rest = &src[k + 7..];
        let names: Vec<&str> = if let Some(list) = rest.strip_prefix('{') {
            list.split('}').next().unwrap_or("").split(',').map(|s| s.trim().split("::").next().unwrap_or("").trim()).collect()
        } else {
            vec![rest.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("")]
        };
        out.extend(names.into_iter().filter(|n| n.starts_with(|c: char| c.is_ascii_lowercase()) && source(n).is_some()).map(str::to_string));
    }
    out
}

/// Each `crate::structure::NAME` a source takes (also `structure::{A, B}`).
fn structure_names(src: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for (k, _) in src.match_indices("structure::") {
        let rest = &src[k + 11..];
        let names: Vec<&str> = match rest.strip_prefix('{') {
            Some(list) => list.split('}').next().unwrap_or("").split(',').map(|s| s.trim().split("::").next().unwrap_or("").trim()).collect(),
            None => vec![rest.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("")],
        };
        out.extend(names.into_iter().filter(|n| !n.is_empty()).map(str::to_string));
    }
    out
}

/// Every kit module the fitted route reaches, `fitted` included.
fn fitted_route() -> BTreeSet<String> {
    let mut seen = BTreeSet::new();
    let mut todo = vec!["fitted".to_string()];
    while let Some(m) = todo.pop() {
        if !seen.insert(m.clone()) {
            continue;
        }
        let src = source(&m).unwrap_or_else(|| panic!("kit module {m} has no source"));
        todo.extend(kit_refs(&src).into_iter().filter(|r| !seen.contains(r)));
    }
    seen
}

#[test]
fn fitted_route_has_no_base_design() {
    let route = fitted_route();
    assert!(route.contains("asm") && route.contains("prim"), "the fitted route builds on asm and prim: {route:?}");
    let mut bad = Vec::new();
    for m in &route {
        let src = source(m).unwrap();
        // the test's own words (comments) may name what is forbidden; code may not
        let code: String = src.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
        if DESIGN_ROUTE.contains(&m.as_str()) {
            bad.push(format!("{m}: a design-route module"));
        }
        for needle in ["crate::designs", "crate::gen", "crate::sedan", "unibody", "SedanParams", "REGISTRY"] {
            if code.contains(needle) {
                bad.push(format!("{m}: names {needle}"));
            }
        }
        for n in structure_names(&code) {
            if !STRUCTURE_OK.contains(&n.as_str()) {
                bad.push(format!("{m}: takes structure::{n}"));
            }
        }
    }
    assert!(bad.is_empty(), "the fitted route ({} modules: {route:?}) reaches a base design:\n{}", route.len(), bad.join("\n"));
}

#[test]
fn the_check_sees_a_design_route() {
    // the same check on the design route must fail, or it proves nothing
    let src = source("vehicles").unwrap();
    assert!(src.contains("crate::designs::REGISTRY") || kit_refs(&src).iter().any(|r| DESIGN_ROUTE.contains(&r.as_str())), "vehicles.rs no longer names a design: update DESIGN_ROUTE");
}
