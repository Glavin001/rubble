//! Waiting for a GPU buffer map from synchronous code.
//!
//! Natively the caller's `device.poll(wait_indefinitely)` has already blocked until the
//! map callback ran, so [`until`] returns at once and [`recv`] is `Receiver::recv`: native
//! behaviour is unchanged. In the browser a poll cannot block: the map completes on the
//! event loop. There [`until`] suspends the wasm stack to the event loop until the
//! callback has run, through JavaScript Promise Integration: the import
//! `rubble-gpu-wait.yield_to_browser` is a `WebAssembly.Suspending` that resolves after
//! one macrotask, and the export that reached the wait is called through
//! `WebAssembly.promising` (`engine-webgpu/fracture/gpu-wait.mjs`). Without JSPI (Safari)
//! the same import is the Asyncify unwind of an Asyncify build of the module (`build-web.sh`),
//! and the page rewinds the stack after the macrotask (`asyncifyPromising`).

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "rubble-gpu-wait")]
extern "C" {
    fn yield_to_browser();
}

/// Waits for maps and the suspensions they took (the browser's; zero natively).
pub static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static YIELDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Returns once `done()` is true (a map callback has run).
#[inline]
pub fn until(mut done: impl FnMut() -> bool) {
    #[cfg(target_arch = "wasm32")]
    {
        WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        while !done() {
            YIELDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // SAFETY: an import without arguments or results; it only suspends this stack.
            unsafe { yield_to_browser() }
        }
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = &mut done;
}

/// Lets the browser run what waits for this code to return (its frames, map callbacks), for a
/// loop that polls without waiting: a page's own loop returns to it between frames. Natively
/// the thread's turn passes.
pub fn pause() {
    #[cfg(target_arch = "wasm32")]
    {
        let mut paused = false;
        until(|| std::mem::replace(&mut paused, true));
    }
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::yield_now();
}

/// The value a map callback sends on `rx`.
pub fn recv<T>(rx: &std::sync::mpsc::Receiver<T>) -> T {
    #[cfg(target_arch = "wasm32")]
    WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_arch = "wasm32")]
    loop {
        if let Ok(v) = rx.try_recv() {
            return v;
        }
        YIELDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: as in `until`.
        unsafe { yield_to_browser() }
    }
    #[cfg(not(target_arch = "wasm32"))]
    rx.recv().expect("map callback")
}

/// Runs `future` to its end from synchronous code (opening a device).
#[cfg(not(target_arch = "wasm32"))]
pub use pollster::block_on;

/// Runs `future` to its end from synchronous code: polled again after each suspension,
/// so it only works under an export called through `WebAssembly.promising`, as [`until`].
#[cfg(target_arch = "wasm32")]
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let mut out = None;
    until(|| match future.as_mut().poll(&mut cx) {
        std::task::Poll::Ready(v) => {
            out = Some(v);
            true
        }
        std::task::Poll::Pending => false,
    });
    out.expect("the future is done")
}

/// How a page reads a file and writes one ([`set_files`]): its path to its bytes.
#[cfg(target_arch = "wasm32")]
pub type ReadFile = fn(&str) -> Result<Vec<u8>, String>;
#[cfg(target_arch = "wasm32")]
pub type WriteFile = fn(&str, &[u8]) -> Result<(), String>;

#[cfg(target_arch = "wasm32")]
static FILES: std::sync::OnceLock<(ReadFile, WriteFile)> = std::sync::OnceLock::new();

/// Installs the page's reader and writer (once): a browser has no files, so a page that needs
/// the repository's (its tests) or leaves a result (its tools) has a server for them.
#[cfg(target_arch = "wasm32")]
pub fn set_files(read: ReadFile, write: WriteFile) {
    let _ = FILES.set((read, write));
}

/// `std::fs::read`, also in a page whose server has the file.
pub fn read_file(path: impl AsRef<std::path::Path>) -> std::io::Result<Vec<u8>> {
    #[cfg(not(target_arch = "wasm32"))]
    return std::fs::read(path);
    #[cfg(target_arch = "wasm32")]
    {
        let path = path.as_ref().to_string_lossy().into_owned();
        let (read, _) = FILES.get().ok_or_else(|| std::io::Error::other(format!("{path}: this page serves no files (engine_gpu_wait::set_files)")))?;
        read(&path).map_err(|e| std::io::Error::other(format!("{path}: {e}")))
    }
}

/// `std::fs::write`, its folder made when missing, also in a page whose server takes files.
pub fn write_file(path: impl AsRef<std::path::Path>, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    let path = path.as_ref();
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)?;
        }
        std::fs::write(path, bytes)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let path = path.to_string_lossy();
        let (_, write) = FILES.get().ok_or_else(|| std::io::Error::other(format!("{path}: this page takes no files (engine_gpu_wait::set_files)")))?;
        write(&path, bytes.as_ref()).map_err(|e| std::io::Error::other(format!("{path}: {e}")))
    }
}

#[cfg(target_arch = "wasm32")]
static ARGS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// Gives a page's command-line tool its arguments (once), without the program's name.
#[cfg(target_arch = "wasm32")]
pub fn set_args(args: Vec<String>) {
    let _ = ARGS.set(args);
}

/// `std::env::args()` without the program's name, also in a page ([`set_args`]).
pub fn args() -> Vec<String> {
    #[cfg(not(target_arch = "wasm32"))]
    return std::env::args().skip(1).collect();
    #[cfg(target_arch = "wasm32")]
    ARGS.get().cloned().unwrap_or_default()
}
