//! World's shared tests in a browser: `engine-world/tests/platforms.rs` and the device's own
//! (`engine-gpu/tests/device.rs`), the two programs every platform runs, as they are, with
//! `#[test]`, `println!` and `eprintln!` meaning what a page can do. Every export is called
//! through `WebAssembly.promising` (`tools/platform-tests/chrome.html`), so a test waits for
//! the GPU as it does natively (engine-gpu-wait). `tools` has Rubble's command-line tools.
#![cfg(target_arch = "wasm32")]

#[macro_use]
extern crate engine_web_test_macro;

use wasm_bindgen::prelude::*;

#[wasm_bindgen(inline_js = "
export function line(text) { globalThis.rubbleLine(text); }
export function file(path) { return globalThis.rubbleFile(path); }
export function write(path, bytes) { globalThis.rubbleWrite(path, bytes); }
export function args() { return globalThis.rubbleArgs; }
")]
extern "C" {
    fn line(text: &str);
    #[wasm_bindgen(catch)]
    fn file(path: &str) -> Result<js_sys::Uint8Array, JsValue>;
    #[wasm_bindgen(catch)]
    fn write(path: &str, bytes: &[u8]) -> Result<(), JsValue>;
    fn args() -> js_sys::Array;
}

/// A line of the test's output.
pub fn say(text: std::fmt::Arguments<'_>) {
    line(&text.to_string());
}

macro_rules! println {
    () => { $crate::say(format_args!("")) };
    ($($t:tt)*) => { $crate::say(format_args!($($t)*)) };
}
macro_rules! eprintln {
    ($($t:tt)*) => { println!($($t)*) };
}
macro_rules! print {
    ($($t:tt)*) => { println!($($t)*) };
}

/// `path` without `.` and `..`.
fn plain(path: &str) -> String {
    let mut parts = Vec::new();
    for part in path.split('/').filter(|p| !p.is_empty() && *p != ".") {
        if part == ".." {
            parts.pop();
        } else {
            parts.push(part);
        }
    }
    format!("/{}", parts.join("/"))
}

/// The repository's files, by the path a test gives (relative: from engine-world, a native
/// test's working directory): the test server has `engine/`.
fn read(path: &str) -> Result<Vec<u8>, String> {
    const HERE: &str = env!("CARGO_MANIFEST_DIR");
    let path = plain(&if path.starts_with('/') { path.into() } else { format!("{HERE}/../engine-world/{path}") });
    let engine = plain(&format!("{HERE}/../..")) + "/";
    let from_engine = path.strip_prefix(&engine).ok_or_else(|| format!("not in {engine}"))?;
    file(from_engine).map(|bytes| bytes.to_vec()).map_err(|e| format!("{e:?}"))
}

#[wasm_bindgen(start)]
pub fn start() {
    engine_gpu_wait::set_files(read, |path, bytes| write(path, bytes).map_err(|e| format!("{e:?}")));
    engine_gpu_wait::set_args(args().iter().filter_map(|a| a.as_string()).collect());
    std::panic::set_hook(Box::new(|info| println!("{info}")));
}

/// Opens the device as every test does and says what it is: a page that got another device
/// than `RUBBLE_GPU` asks for fails here, before anything runs on it.
#[export_name = "device"]
extern "C" fn device() {
    let request = engine_gpu::Request { label: "device check", ..Default::default() };
    // (Opening says it: `rubble: running on ...`.)
    engine_gpu::block_on(engine_gpu::open(request)).unwrap_or_else(|e| panic!("{e}"));
}

mod timed;

mod tools;

#[path = "../../engine-gpu/tests/device.rs"]
mod device;
#[path = "../../engine-world/tests/platforms.rs"]
mod platforms;
