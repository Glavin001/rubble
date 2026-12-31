//! A generated design written as the finite-element import's neutral summary
//! (`gen2::fe_summary`), for `fe_convert` to reduce like a converted car:
//!
//!   cargo run --release -p engine-softbody-lab --example gen_summary -- kit_midsize --out DIR [--params FILE]
//!   cargo run --release -p engine-softbody-lab --example fe_convert -- DIR --out CAR_DIR
use std::path::PathBuf;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let name = a.first().filter(|s| !s.starts_with("--")).cloned().unwrap_or_else(|| "kit_midsize".into());
    let flag = |f: &str| a.iter().position(|x| x == f).and_then(|i| a.get(i + 1)).cloned();
    let Some(out) = flag("--out").map(PathBuf::from) else {
        eprintln!("usage: gen_summary DESIGN --out DIR [--params FILE]");
        std::process::exit(2);
    };
    let params = flag("--params").map(|p| std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))).unwrap_or_else(|| "{}".into());
    match engine_softbody_authoring::authoring::gen2::fe_summary::write(&name, &params, &out) {
        Ok(notes) => {
            println!("{name}: summary in {}", out.display());
            notes.iter().for_each(|n| println!("  {n}"));
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
