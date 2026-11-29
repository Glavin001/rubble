//! What one change of the exact cluster solve (Lawson-Hanson) costs on this GPU, a measurement
//! (`docs/continuous-contact-design.md`, "A direct solve's cost"): a product over the rows, a
//! workgroup argmin, and the free set's factor grown and solved in one subgroup by register
//! shuffles (`contact_cluster_cost.wgsl`). Reads a dumped solve (`DAT_DUMP_ROWS`: rows.bin,
//! io.bin, wsum.bin).
//!
//! ```bash
//! cargo run --release -p engine-webgpu --example contact_cluster_cost -- DIR [changes] [dispatches]
//! ```
//! Prints the time per dispatch with 0 and with the changes, and per change.

const WGSL: &str = include_str!("contact_cluster_cost.wgsl");

use wgpu::util::DeviceExt;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let dir = a.first().ok_or_else(|| anyhow::anyhow!("usage: contact_cluster_cost DIR [changes] [dispatches]"))?;
    let changes: u32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(36);
    let dispatches: u32 = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(200);
    let rows = std::fs::read(format!("{dir}/rows.bin"))?;
    let io = std::fs::read(format!("{dir}/io.bin"))?;
    let ws = std::fs::read(format!("{dir}/wsum.bin"))?;
    let (n_rows, n_nodes) = (rows.len() / 48, io.len() / 16);
    engine_webgpu::hold_gpu_lock();
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { power_preference: wgpu::PowerPreference::HighPerformance, ..Default::default() }))?;
    anyhow::ensure!(adapter.features().contains(wgpu::Features::SUBGROUP), "the adapter has no subgroups");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_features: wgpu::Features::SUBGROUP, required_limits: adapter.limits(), ..Default::default() }))?;
    println!("adapter: {} ({:?}); {n_rows} rows, {n_nodes} nodes", adapter.get_info().name, adapter.get_info().backend);
    let buf = |data: &[u8], usage: wgpu::BufferUsages| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: data, usage });
    let b_rows = buf(&rows, wgpu::BufferUsages::STORAGE);
    let b_io = buf(&io, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    let b_ws = buf(&ws, wgpu::BufferUsages::STORAGE);
    let b_p = device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    // REGS=1: the factor in register arrays (the first version), else in workgroup memory.
    let regs: u32 = std::env::var("REGS").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let threads: u32 = std::env::var("THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(256);
    let src = WGSL.replace("{NODES}", &n_nodes.to_string()).replace("{ROWS}", &n_rows.to_string()).replace("{T}", &threads.to_string()).replace("{PER}", &n_rows.div_ceil(threads as usize).to_string()).replace("{REGS}", if regs == 1 { "true" } else { "false" }).replace("{INV}", if std::env::var("INV").is_ok_and(|v| v == "1") { "true" } else { "false" });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("contact_cluster_cost"), source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: b_rows.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: b_io.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: b_ws.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: b_p.as_entire_binding() },
        ],
    });
    // MODE=1: the subgroup's factor work skipped; MODE=2: the product's scatter skipped.
    let mode: u32 = std::env::var("MODE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    // GROUPS=n: n workgroups a dispatch, each the same solve (crashes in parallel; and whether a
    // lone workgroup runs at a lower clock).
    let groups: u32 = std::env::var("GROUPS").ok().and_then(|s| s.parse().ok()).unwrap_or(1);
    let skip: u32 = std::env::var("SKIP").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let run = |n: u32| -> f64 {
        queue.write_buffer(&b_io, 0, &io);
        queue.write_buffer(&b_p, 0, bytemuck::cast_slice(&[n, mode, skip, 0]));
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..dispatches {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        let t = std::time::Instant::now();
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        t.elapsed().as_secs_f64() * 1e6 / dispatches as f64
    };
    run(changes);
    let (mut base, mut full) = (f64::MAX, f64::MAX);
    for _ in 0..5 {
        base = base.min(run(0));
        full = full.min(run(changes));
    }
    println!("per dispatch (best of 5, {dispatches} dispatches): 0 changes {base:.1} µs, {changes} changes {full:.1} µs");
    println!("per change ({threads} threads): {:.2} µs; the hardest pass's {changes} changes: {:.1} µs", (full - base) / changes as f64, full - base);
    Ok(())
}
