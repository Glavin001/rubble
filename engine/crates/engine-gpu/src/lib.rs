//! The one place that picks the platform.
//!
//! Everything above this crate (World, the stress solver, the scorecard, the films, their
//! tests) asks [`open`] for a device and gets a `wgpu::Device`, whichever platform runs it.
//! `RUBBLE_GPU` picks:
//!
//! | value      | device                                                                  |
//! |------------|-------------------------------------------------------------------------|
//! | `cuda`     | NVIDIA CUDA (`engine-cuda-device`; a build with the `cuda` feature)     |
//! | `metal`    | Apple Metal                                                             |
//! | `vulkan`   | Vulkan                                                                  |
//! | `gpu`      | the machine's best through wgpu, whichever that is                      |
//! | `nvidia`   | the same, and it must be NVIDIA's (a page: that Chrome really has it)   |
//! | `software` | a software renderer: checks without a GPU (CI)                          |
//! | unset      | as `gpu`, or a software renderer when there is nothing else             |
//!
//! In a browser the platform is the browser's WebGPU, and the page's `globalThis.RUBBLE_GPU`
//! is the variable (`gpu`, `nvidia` or `software`). Any value but `software` refuses a
//! software renderer, and `cuda`, `metal`, `vulkan` and `nvidia` refuse every other device:
//! a run that asked for a GPU never measures something else. Each process says once, on
//! stderr, what it runs on; [`describe`] is the line a result records.

/// Waits for a device (a page: under JSPI; its own code awaits).
pub mod trace;

pub use engine_gpu_wait::block_on;

/// The CUDA kernels, for the checks that every platform has the same ones.
#[cfg(feature = "cuda")]
pub mod cuda {
    pub use engine_cuda_device::{wgsl_bindings, Library};
}

/// What the caller needs of the device.
#[derive(Clone, Copy, Default)]
pub struct Request<'a> {
    pub label: &'a str,
    /// Features to have where the platform has them (timestamps, for a caller that measures).
    pub features: wgpu::Features,
    /// The instance to look on (a window's: the one that made its surface).
    pub instance: Option<&'a wgpu::Instance>,
    /// A window to present to.
    pub surface: Option<&'a wgpu::Surface<'a>>,
}

pub struct Opened {
    /// None on CUDA, which presents to no surface.
    pub adapter: Option<wgpu::Adapter>,
    pub info: wgpu::AdapterInfo,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

/// `RUBBLE_GPU`'s choice.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Choice {
    Cuda,
    Backend(wgpu::Backends),
    Gpu,
    Nvidia,
    Software,
    Any,
}

fn choice(value: Option<&str>) -> Result<Choice, String> {
    Ok(match value {
        Some("cuda") => Choice::Cuda,
        Some("metal") => Choice::Backend(wgpu::Backends::METAL),
        Some("vulkan") => Choice::Backend(wgpu::Backends::VULKAN),
        Some("gpu") => Choice::Gpu,
        Some("nvidia") => Choice::Nvidia,
        Some("software") => Choice::Software,
        None | Some("") => Choice::Any,
        Some(other) => return Err(format!("RUBBLE_GPU={other}: expected cuda, metal, vulkan, gpu, nvidia or software")),
    })
}

/// The value of `RUBBLE_GPU`: the environment's, or the page's global of that name.
pub fn wanted() -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    return std::env::var("RUBBLE_GPU").ok();
    #[cfg(target_arch = "wasm32")]
    return js_sys::Reflect::get(&js_sys::global(), &"RUBBLE_GPU".into()).ok()?.as_string();
}

/// What the browser says of a device's adapter, which wgpu passes on only in part: the name
/// becomes `vendor architecture description` (Chrome often leaves the description empty) and
/// the driver what a Chrome with its developer features on adds.
#[cfg(target_arch = "wasm32")]
fn from_browser(info: &mut wgpu::AdapterInfo, device: &wgpu::Device) {
    let Some(js) = device.as_webgpu() else { return };
    let get = |of: &js_sys::wasm_bindgen::JsValue, key: &str| js_sys::Reflect::get(of, &key.into()).ok();
    let Some(said) = get(js.as_ref(), "adapterInfo") else { return };
    let text = |key: &str| get(&said, key).and_then(|v| v.as_string()).filter(|s| !s.is_empty());
    let join = |keys: &[&str]| keys.iter().filter_map(|k| text(k)).collect::<Vec<_>>().join(" ");
    info.name = join(&["vendor", "architecture", "description"]);
    info.driver_info = join(&["backend", "type", "driver"]);
    if get(&said, "isFallbackAdapter").and_then(|v| v.as_bool()) == Some(true) {
        info.device_type = wgpu::DeviceType::Cpu;
    }
}

/// Whether an adapter is NVIDIA's: its PCI vendor, or in a browser (which has none) its name.
pub fn nvidia(info: &wgpu::AdapterInfo) -> bool {
    info.vendor == 0x10de || (info.vendor == 0 && info.name.to_lowercase().split(' ').next() == Some("nvidia"))
}

/// Whether an adapter is the CPU at work: lavapipe, llvmpipe, SwiftShader.
pub fn software(info: &wgpu::AdapterInfo) -> bool {
    let name = format!("{} {}", info.name, info.driver_info).to_lowercase();
    info.device_type == wgpu::DeviceType::Cpu || ["llvmpipe", "lavapipe", "swiftshader", "softpipe", "software"].iter().any(|s| name.contains(s))
}

/// The platform's name.
pub fn platform(info: &wgpu::AdapterInfo) -> &'static str {
    match info.backend {
        _ if info.driver == "CUDA" => "NVIDIA CUDA",
        wgpu::Backend::Metal => "Apple Metal",
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::BrowserWebGpu => "WebGPU (browser)",
        wgpu::Backend::Gl => "OpenGL",
        wgpu::Backend::Dx12 => "Direct3D 12",
        wgpu::Backend::Noop => "no backend",
    }
}

/// `Apple Metal, Apple M4 Max` or `Vulkan, llvmpipe (software renderer, not a GPU)`: what a
/// run records.
pub fn describe(info: &wgpu::AdapterInfo) -> String {
    let name = if info.name.is_empty() { "unnamed device" } else { &info.name };
    let how = if software(info) { " (software renderer, not a GPU)" } else { "" };
    format!("{}, {name}{how}", platform(info))
}

/// The instance flags every device here is opened with: wgpu's defaults without the checks of
/// indirect dispatches in a release build (a compute pass before every one, and a strike
/// window makes thousands).
pub fn instance_flags() -> wgpu::InstanceFlags {
    let mut flags = wgpu::InstanceFlags::from_build_config();
    if !cfg!(debug_assertions) {
        flags -= wgpu::InstanceFlags::VALIDATION_INDIRECT_CALL;
    }
    flags.with_env()
}

fn chosen() -> Result<Choice, String> {
    choice(wanted().as_deref())
}

/// The device this run is on (the module's table), with the platform's full limits.
pub async fn open(request: Request<'_>) -> Result<Opened, String> {
    let opened = match chosen()? {
        Choice::Cuda => cuda(&request)?,
        choice => through_wgpu(&request, choice).await?,
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| say("running on", &opened.info));
    Ok(opened)
}

/// A device that draws. The run's own, unless that is CUDA, which only computes: then the
/// machine's best through wgpu (what it draws was simulated on CUDA), and the run says so.
pub async fn open_to_draw(request: Request<'_>) -> Result<Opened, String> {
    if chosen()? != Choice::Cuda {
        return open(request).await;
    }
    let opened = through_wgpu(&request, Choice::Any).await?;
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| say("drawing on", &opened.info));
    Ok(opened)
}

fn say(what: &str, info: &wgpu::AdapterInfo) {
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("rubble: {what} {}", describe(info));
    // (The browser's console.)
    #[cfg(target_arch = "wasm32")]
    {
        let get = |of: &js_sys::wasm_bindgen::JsValue, key: &str| js_sys::Reflect::get(of, &key.into()).ok();
        let Some(console) = get(&js_sys::global(), "console") else { return };
        let info_fn = get(&console, "info").map(js_sys::Function::from);
        let _ = info_fn.map(|f| f.call1(&console, &format!("rubble: {what} {}", describe(info)).into()));
    }
}

/// An instance to make a window's or a canvas's surface on, for [`Request::instance`].
pub fn instance() -> wgpu::Instance {
    instance_for(chosen().unwrap_or(Choice::Any))
}

fn instance_for(choice: Choice) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.flags = instance_flags();
    desc.backends = match choice {
        _ if cfg!(target_arch = "wasm32") => wgpu::Backends::BROWSER_WEBGPU,
        Choice::Backend(b) => b,
        _ => (wgpu::Backends::METAL | wgpu::Backends::VULKAN | wgpu::Backends::GL).with_env(),
    };
    wgpu::Instance::new(desc)
}

#[cfg(feature = "cuda")]
fn cuda(request: &Request<'_>) -> Result<Opened, String> {
    if request.surface.is_some() {
        return Err("RUBBLE_GPU=cuda: CUDA draws to no window (simulate on it, draw on another device)".into());
    }
    let (info, device, queue) = engine_cuda_device::open(request.features.contains(wgpu::Features::TIMESTAMP_QUERY)).map_err(|e| format!("RUBBLE_GPU=cuda: {e:#}"))?;
    Ok(Opened { adapter: None, info, device, queue })
}

#[cfg(not(feature = "cuda"))]
fn cuda(_: &Request<'_>) -> Result<Opened, String> {
    Err("RUBBLE_GPU=cuda: this build has no CUDA (build with `--features cuda`)".into())
}

async fn through_wgpu(request: &Request<'_>, choice: Choice) -> Result<Opened, String> {
    let made;
    let instance = match request.instance {
        Some(instance) => instance,
        None => {
            made = instance_for(choice);
            &made
        }
    };
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: request.surface,
            // (A browser's fallback is always its own SwiftShader. A page takes the software
            // renderer its browser was started on, and is refused a GPU below.)
            force_fallback_adapter: choice == Choice::Software && cfg!(not(target_arch = "wasm32")),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("no GPU ({}): {e}", asked()))?;
    let info = adapter.get_info();
    // (In a browser the vendor is known only once the device is open: checked again below.)
    if cfg!(not(target_arch = "wasm32")) || software(&info) {
        allowed(&info, choice)?;
    }
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some(request.label),
            required_features: adapter.features() & request.features,
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("{}: {e}", describe(&info)))?;
    #[cfg(target_arch = "wasm32")]
    let info = {
        let mut info = info;
        from_browser(&mut info, &device);
        allowed(&info, choice)?;
        info
    };
    Ok(Opened { adapter: Some(adapter), info, device, queue })
}

fn asked() -> String {
    wanted().map_or("RUBBLE_GPU unset".into(), |v| format!("RUBBLE_GPU={v}"))
}

/// Refuses a device that is not what the run asked for.
fn allowed(info: &wgpu::AdapterInfo, choice: Choice) -> Result<(), String> {
    let refuse = |why: &str| Err(format!("{} got {}: {why}", asked(), describe(info)));
    match choice {
        Choice::Software if !software(info) => refuse("not a software renderer"),
        Choice::Backend(b) if !b.contains(info.backend.into()) => refuse("another platform"),
        Choice::Backend(_) | Choice::Gpu | Choice::Nvidia if software(info) => refuse("a GPU was asked for"),
        Choice::Nvidia if !nvidia(info) => refuse("not an NVIDIA GPU"),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(name: &str, kind: wgpu::DeviceType, backend: wgpu::Backend) -> wgpu::AdapterInfo {
        let mut i = wgpu::AdapterInfo::new(kind, backend);
        i.name = name.into();
        i
    }

    #[test]
    fn a_gpu_that_was_asked_for_is_never_a_software_renderer() {
        let lavapipe = info("llvmpipe (LLVM 20.1.2, 256 bits)", wgpu::DeviceType::Cpu, wgpu::Backend::Vulkan);
        let zink = info("llvmpipe", wgpu::DeviceType::Other, wgpu::Backend::Gl);
        let t4 = info("Tesla T4", wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan);
        let vulkan = choice(Some("vulkan")).unwrap();
        for i in [&lavapipe, &zink] {
            assert!(software(i));
            assert!(allowed(i, vulkan).is_err() && allowed(i, Choice::Gpu).is_err());
            assert!(allowed(i, Choice::Software).is_ok() && allowed(i, Choice::Any).is_ok());
        }
        assert!(!software(&t4) && allowed(&t4, vulkan).is_ok() && allowed(&t4, Choice::Gpu).is_ok());
        assert!(allowed(&t4, Choice::Software).is_err());
        assert!(allowed(&t4, choice(Some("metal")).unwrap()).is_err(), "another platform than asked");
        assert!(describe(&lavapipe).contains("not a GPU") && !describe(&t4).contains("not a GPU"));
    }

    /// `nvidia` takes NVIDIA's device by its PCI vendor, or by the browser's words, and
    /// nothing else: not another GPU, not Chrome's SwiftShader, not a device without a name.
    #[test]
    fn an_nvidia_gpu_that_was_asked_for_is_nothing_else() {
        let nvidia = choice(Some("nvidia")).unwrap();
        let page = |name: &str, kind| info(name, kind, wgpu::Backend::BrowserWebGpu);
        let mut t4 = info("Tesla T4", wgpu::DeviceType::DiscreteGpu, wgpu::Backend::Vulkan);
        assert!(allowed(&t4, nvidia).is_err(), "no vendor: not known to be NVIDIA's");
        t4.vendor = 0x10de;
        assert!(allowed(&t4, nvidia).is_ok());
        assert!(allowed(&page("nvidia turing", wgpu::DeviceType::Other), nvidia).is_ok());
        for (name, kind) in [
            ("google swiftshader", wgpu::DeviceType::Cpu),
            ("nvidia turing", wgpu::DeviceType::Cpu),
            ("apple metal-3", wgpu::DeviceType::Other),
            ("amd rdna-3 a card beside an nvidia one", wgpu::DeviceType::Other),
            ("", wgpu::DeviceType::Other),
        ] {
            assert!(allowed(&page(name, kind), nvidia).is_err(), "{name}");
        }
    }

    #[test]
    fn an_unknown_choice_is_an_error() {
        assert!(choice(Some("cuda-ish")).is_err());
        assert_eq!(choice(Some("cuda")), Ok(Choice::Cuda));
        assert_eq!(choice(None), Ok(Choice::Any));
    }

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn cuda_without_cuda_says_so() {
        assert!(cuda(&Request::default()).err().unwrap().contains("--features cuda"));
    }
}
