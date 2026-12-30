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
//! | `software` | a software renderer: checks without a GPU (CI)                          |
//! | unset      | as `gpu`, or a software renderer when there is nothing else             |
//!
//! In a browser the platform is the browser's WebGPU. Any value but `software` refuses a
//! software renderer, and `cuda`, `metal` and `vulkan` refuse every other platform: a run
//! that asked for a GPU never measures something else. Each process says once, on stderr,
//! what it runs on; [`describe`] is the line a result records.

/// Waits for a device (native programs; a page awaits).
#[cfg(not(target_arch = "wasm32"))]
pub use pollster::block_on;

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
    Software,
    Any,
}

fn choice(value: Option<&str>) -> Result<Choice, String> {
    Ok(match value {
        Some("cuda") => Choice::Cuda,
        Some("metal") => Choice::Backend(wgpu::Backends::METAL),
        Some("vulkan") => Choice::Backend(wgpu::Backends::VULKAN),
        Some("gpu") => Choice::Gpu,
        Some("software") => Choice::Software,
        None | Some("") => Choice::Any,
        Some(other) => return Err(format!("RUBBLE_GPU={other}: expected cuda, metal, vulkan, gpu or software")),
    })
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
    choice(std::env::var("RUBBLE_GPU").ok().as_deref())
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
    // A page shows the device itself.
    #[cfg(target_arch = "wasm32")]
    let _ = (what, info);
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
            force_fallback_adapter: choice == Choice::Software,
            ..Default::default()
        })
        .await
        .map_err(|e| format!("no GPU ({}): {e}", asked()))?;
    let info = adapter.get_info();
    allowed(&info, choice)?;
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some(request.label),
            required_features: adapter.features() & request.features,
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
        .map_err(|e| format!("{}: {e}", describe(&info)))?;
    Ok(Opened { adapter: Some(adapter), info, device, queue })
}

fn asked() -> String {
    std::env::var("RUBBLE_GPU").map_or("RUBBLE_GPU unset".into(), |v| format!("RUBBLE_GPU={v}"))
}

/// Refuses a device that is not what the run asked for.
fn allowed(info: &wgpu::AdapterInfo, choice: Choice) -> Result<(), String> {
    let refuse = |why: &str| Err(format!("{} got {}: {why}", asked(), describe(info)));
    match choice {
        Choice::Software if !software(info) => refuse("not a software renderer"),
        Choice::Backend(b) if !b.contains(info.backend.into()) => refuse("another platform"),
        Choice::Backend(_) | Choice::Gpu if software(info) => refuse("a GPU was asked for"),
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
