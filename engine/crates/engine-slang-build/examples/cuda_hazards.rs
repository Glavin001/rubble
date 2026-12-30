//! `cuda_layout::deferred_load_hazards` over generated CUDA sources (every `.cu` under the
//! folders or the files given): what the build refuses, for all kernels at once.
//!
//!   cargo run -p engine-slang-build --example cuda_hazards -- target/release/build/engine-cuda/HASH/out

fn walk(p: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    if p.is_dir() {
        for e in std::fs::read_dir(p).into_iter().flatten().flatten() {
            walk(&e.path(), out);
        }
    } else if p.extension().is_some_and(|x| x == "cu") {
        out.push(p.to_path_buf());
    }
}

fn main() {
    let mut files = Vec::new();
    for a in std::env::args().skip(1) {
        walk(std::path::Path::new(&a), &mut files);
    }
    files.sort();
    let mut bad = 0;
    for f in &files {
        let hazards = engine_slang_build::cuda_layout::deferred_load_hazards(&std::fs::read_to_string(f).expect("a source"));
        if !hazards.is_empty() {
            bad += 1;
            println!("{}:\n  {}", f.display(), hazards.join("\n  "));
        }
    }
    println!("{} sources, {bad} with a load after a store", files.len());
}
