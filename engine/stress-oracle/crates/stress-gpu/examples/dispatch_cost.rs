//! What a dispatch costs by itself: the floor under anything that takes a dispatch a substep
//! (the strike window). Each case runs N dependent rounds over one buffer, timed by GPU
//! timestamps.
//!
//!   cargo run --release -p stress-gpu --example dispatch_cost

use stress_gpu::gpu::Gpu;
use wgpu::util::DeviceExt;

const ROUNDS: u32 = 2000;

fn main() {
    let gpu = Gpu::new().expect("GPU");
    let (d, q) = (&gpu.device, &gpu.queue);
    let own = |n: u32| -> String { (0..n).map(|i| format!("@group(0) @binding({i}) var<storage, read_write> b{i}: array<vec4<f32>>;\n")).collect() };
    let touch = |n: u32| -> String { (1..n).map(|i| format!("x += b{i}[id.x & 255u].x;\n")).collect() };
    let small = |n: u32| format!("{}@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{ var x = b0[id.x].x;\n{} b0[id.x].x = x + 1.0; }}", own(n), touch(n));
    let long = |rounds: u32| format!("{}@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{ var x = b0[id.x]; for (var i = 0u; i < {rounds}u; i++) {{ x = x.yzwx * 0.999 + vec4<f32>(0.1, 0.2, 0.3, 0.4) * x; }} b0[id.x] = x; }}", own(1));
    let looped = |threads: u32| format!("{}@compute @workgroup_size({threads}) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{ for (var r = 0u; r < {ROUNDS}u; r++) {{ let x = b0[(id.x + 1u) % {threads}u].x; workgroupBarrier(); storageBarrier(); b0[id.x].x = x + 1.0; workgroupBarrier(); storageBarrier(); }} }}", own(1));
    let cases: Vec<(String, String, u32, u32, u32, bool)> = vec![
        ("empty (indirect, 0 groups)".into(), small(1), 1, 0, ROUNDS, true),
        ("1 group".into(), small(1), 1, 1, ROUNDS, false),
        ("1 group, indirect".into(), small(1), 1, 1, ROUNDS, true),
        ("1 group, 8 buffers".into(), small(8), 8, 1, ROUNDS, false),
        ("16 groups".into(), small(1), 1, 16, ROUNDS, false),
        ("64 groups".into(), small(1), 1, 64, ROUNDS, false),
        ("16 groups of 100 dependent steps".into(), long(100), 1, 16, ROUNDS, false),
        ("16 groups of 1000 dependent steps".into(), long(1000), 1, 16, ROUNDS, false),
        ("one dispatch, 64 threads, a barrier a round".into(), looped(64), 1, 1, 1, false),
        ("one dispatch, 256 threads, a barrier a round".into(), looped(256), 1, 1, 1, false),
    ];
    let period = q.get_timestamp_period() as f64 * 1e-3;
    println!("{} ({:?}): us a round ({ROUNDS} rounds; the least of 5)", gpu.adapter_info.name, gpu.adapter_info.backend);
    for (name, code, buffers, groups, dispatches, indirect) in cases {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(code.into()) });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let made: Vec<wgpu::Buffer> = (0..buffers).map(|_| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16 * 64 * 64, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false })).collect();
        let entries: Vec<wgpu::BindGroupEntry> = made.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        let args = d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[groups, 1u32, 1]), usage: wgpu::BufferUsages::INDIRECT });
        let queries = d.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 });
        let resolve = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let mut e = d.create_command_encoder(&Default::default());
            {
                let mut p = e.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: Some(wgpu::ComputePassTimestampWrites { query_set: &queries, beginning_of_pass_write_index: Some(0), end_of_pass_write_index: Some(1) }) });
                p.set_pipeline(&pipe);
                p.set_bind_group(0, &bind, &[]);
                for _ in 0..dispatches {
                    if indirect {
                        p.dispatch_workgroups_indirect(&args, 0);
                    } else {
                        p.dispatch_workgroups(groups, 1, 1);
                    }
                }
            }
            e.resolve_query_set(&queries, 0..2, &resolve, 0);
            e.copy_buffer_to_buffer(&resolve, 0, &read, 0, 16);
            q.submit([e.finish()]);
            let t: Vec<u64> = gpu.read_range(&read, 0, 2);
            best = best.min((t[1] - t[0]) as f64 * period / ROUNDS as f64);
        }
        println!("  {name:46} {best:8.3}");
    }
}
