//! Rubble's command-line tools in a page, their sources as they are: `tools/platform-tests/chrome.py
//! BUILD TOOL ARGS...` runs one, with its arguments, its lines and the files it writes. What a
//! page cannot do stays outside: drawing a take to a video starts ffmpeg, and comparing two
//! builds starts both.
#![allow(dead_code)]

#[path = "../../engine-world-lab/examples/destruction_film/main.rs"]
mod destruction_film;
#[path = "../../../stress-oracle/crates/stress-rubble/examples/destruction_matrix.rs"]
mod destruction_matrix;
#[path = "../../../stress-oracle/crates/stress-rubble/examples/stress_bench.rs"]
mod stress_bench;

#[export_name = "tool:destruction_film"]
extern "C" fn film() {
    destruction_film::main().unwrap_or_else(|e| panic!("{e:?}"));
}

#[export_name = "tool:destruction_matrix"]
extern "C" fn matrix() {
    destruction_matrix::main();
}

#[export_name = "tool:stress_bench"]
extern "C" fn bench() {
    stress_bench::main();
}
