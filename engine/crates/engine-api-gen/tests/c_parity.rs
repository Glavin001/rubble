//! Every bound World method has its C function, or is listed as missing one: the C ABI's
//! names follow `names::c_function`'s rule, `repo::C_RENAMED` holds the exceptions and
//! `repo::C_MISSING` the methods C has no function for. Both lists stay exact.

use engine_api_gen::repo;
use std::path::Path;

fn engine() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn every_bound_method_has_its_c_function_or_is_listed() {
    let engine = engine();
    let api = repo::api(&engine).expect("the World's API reads");
    let functions = repo::c_functions(&engine).expect("the C header reads");
    let parity = repo::c_parity(&api, &functions);
    assert!(parity.problems.is_empty(), "C parity:\n  {}", parity.problems.join("\n  "));
    let missing = parity.names.values().filter(|c| c.is_none()).count();
    assert_eq!(missing, repo::C_MISSING.len());
}

#[test]
fn the_check_finds_stale_and_unlisted_entries() {
    let engine = engine();
    let api = repo::api(&engine).expect("the World's API reads");
    let functions = repo::c_functions(&engine).expect("the C header reads");
    let mut missing: Vec<&str> = repo::C_MISSING.to_vec();
    let dropped = missing.remove(0);
    // An unlisted method without a function, a listed one that is gone, one whose function
    // exists, and renames to a function that is not there or that the rule gives anyway.
    missing.push("no_such_method");
    missing.push("create_body");
    let renamed = [("overlap_aabb", "rbWorld_NoSuchFunction"), ("set_gravity", "rbWorld_SetGravity")];
    let p = repo::c_parity_with(&api, &functions, &renamed, &missing).problems;
    let has = |needle: &str| p.iter().any(|x| x.contains(needle));
    assert!(has(&format!("`{dropped}` has no C function")), "{p:?}");
    assert!(has("C_MISSING lists `no_such_method`, which is not a bound method"), "{p:?}");
    assert!(has("C_MISSING lists `create_body`, but"), "{p:?}");
    assert!(has("`rbWorld_NoSuchFunction`, which"), "{p:?}");
    assert!(has("C_RENAMED maps `set_gravity` to `rbWorld_SetGravity`, which the naming rule gives already"), "{p:?}");
}
