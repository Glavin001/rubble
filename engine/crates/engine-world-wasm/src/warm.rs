//! The pages' warm-up of the World's own kernels before the first step
//! (`docs/measurements/first-load-peaks.md`).

/// The World's own kernels (rigid bodies, the coupling: everything but the explicit
/// vehicles' modules) compiled before the first step: each kernel the World has not built
/// yet (`WgpuSim::unbuilt_specs`: the kernels in no feature group, and those of `groups`)
/// compiled with `createComputePipelineAsync` off the GPU process's main thread, a few at a
/// time, then created synchronously (`prewarm_specs`: cache hits). Without it the World
/// creates each kernel synchronously at its first dispatch: most in the first step, the
/// rest (sleep, contact paths that appear later) in whichever real-time step first needs
/// them (`first-load-peaks.md`). The same pipelines either way. `hear` gets two `stage`
/// lines (a loading card's stage: the count before, the seconds after).
pub(crate) async fn warm_world(
    world: &rubble::World,
    groups: engine_webgpu::KernelGroups,
    hear: &crate::Hear,
) -> Result<(), String> {
    #[cfg(target_arch = "wasm32")]
    {
        let device = world.device();
        if device.as_webgpu().is_none() {
            return Ok(());
        }
        let specs = world.sim().unbuilt_specs(groups, true);
        if specs.is_empty() {
            return Ok(());
        }
        let t0 = js_sys::Date::now();
        hear(format!(
            "stage Compiling the World's {} GPU kernels",
            specs.len()
        ));
        // A few at a time (they are small; one at a time took longer than the rest of the
        // load): at most this many left compiling if the page is closed meanwhile.
        const IN_FLIGHT: usize = 4;
        for chunk in specs.chunks(IN_FLIGHT) {
            let mut waits = Vec::new();
            for (name, wgsl, entries) in chunk {
                match crate::start_pipeline_parts(device, name, wgsl, None, Some(entries)) {
                    Ok(Some(p)) => waits.push(wasm_bindgen_futures::JsFuture::from(p)),
                    Ok(None) => {}
                    Err(e) => web_sys::console::warn_2(
                        &format!("world kernel warm-up skipped ({name})").into(),
                        &e,
                    ),
                }
            }
            for w in waits {
                // A rejected compile is left to the synchronous creation, which reports it.
                let _ = w.await;
            }
            if crate::DEVICE_LOST.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(format!(
                    "The browser lost the GPU device while compiling the World's kernels: {}",
                    crate::gpu_error()
                ));
            }
        }
        let built = world.sim().prewarm_specs(groups, true);
        hear(format!(
            "stage The World's {built} GPU kernels compiled in {:.1} s",
            (js_sys::Date::now() - t0) / 1000.0
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    let _ = (world, groups, hear);
    Ok(())
}
