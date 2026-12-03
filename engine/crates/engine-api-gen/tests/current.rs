//! The generated bindings are current: each checked-in file is what the generator writes
//! from today's Rust. `BLESS=1 cargo test -p engine-api-gen` rewrites them.

use std::path::Path;

#[test]
fn generated_files_are_current() {
    let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let outputs = engine_api_gen::repo::outputs(&engine).expect("the World's API reads");
    let bless = std::env::var_os("BLESS").is_some();
    let mut stale = Vec::new();
    for (rel, text) in &outputs {
        let path = engine.join(rel);
        if std::fs::read_to_string(&path).ok().as_deref() == Some(text.as_str()) {
            continue;
        }
        if bless {
            std::fs::create_dir_all(path.parent().expect("a file path")).expect("create the folder");
            std::fs::write(&path, text).expect("write the generated file");
        } else {
            stale.push(rel.as_str());
        }
    }
    assert!(
        stale.is_empty(),
        "stale generated bindings: {stale:?}. The Rust World changed: run `BLESS=1 cargo test -p engine-api-gen` and commit the result."
    );
}
