//! What one iteration of a velocity-contact solve costs on this GPU when a crash's contact
//! state stays in workgroup memory (a measurement, `docs/continuous-contact-design.md`,
//! "Can the GPU solve it in real time?"). Synthetic but sized like the CPU's head-on at
//! 100 + 100 km/h: 700 rows of 4 nodes over 600 nodes, about 120 iterations a step.
//!
//! One workgroup (256 threads) runs Jacobi with mass splitting: each iteration, every row
//! at once computes its impulse from the nodes' velocities (each thread holds its rows'
//! accumulated impulses in registers) and adds it to the nodes in fixed point (workgroup
//! atomics, as the CPU's `FixedSums`); a barrier; every node takes its sum; a barrier. The
//! velocities and the sums live in workgroup memory (14.4 KB, under WebGPU's 16 KB).
//!
//! ```bash
//! cargo run --release -p engine-webgpu --example contact_phase_cost -- [iterations] [dispatches]
//! ```
//! Prints the time per dispatch with 0 and with the iterations, and per iteration.

const WGSL: &str = r#"
const NODES: u32 = 600u;
const ROWS: u32 = 700u;
const T: u32 = {T}u;
const PER: u32 = {PER}u; // rows per thread: ceil(700 / T)
const SCALE: f32 = 65536.0;

struct Row { k: vec4<u32>, w: vec4<f32>, n: vec4<f32> } // n.xyz normal, n.w = b
@group(0) @binding(0) var<storage, read> rows: array<Row>;
@group(0) @binding(1) var<storage, read_write> io: array<vec4<f32>>; // NODES: xyz velocity, w inverse mass
@group(0) @binding(2) var<storage, read> wsum: array<f32>;            // ROWS
@group(0) @binding(3) var<uniform> P: vec4<u32>;                      // x: iterations

var<workgroup> vx: array<f32, NODES>;
var<workgroup> vy: array<f32, NODES>;
var<workgroup> vz: array<f32, NODES>;
var<workgroup> ax: array<atomic<i32>, NODES>;
var<workgroup> ay: array<atomic<i32>, NODES>;
var<workgroup> az: array<atomic<i32>, NODES>;

@compute @workgroup_size({T})
fn main(@builtin(local_invocation_index) t: u32) {
    for (var i = t; i < NODES; i += T) {
        let v = io[i];
        vx[i] = v.x; vy[i] = v.y; vz[i] = v.z;
        atomicStore(&ax[i], 0); atomicStore(&ay[i], 0); atomicStore(&az[i], 0);
    }
    workgroupBarrier();
    var lam: array<f32, {PER}>;
    // Each thread's rows and their effective masses, read once (`P.y == 1`: re-read every
    // iteration from device memory instead).
    var mine: array<Row, {PER}>;
    var mw: array<f32, {PER}>;
    for (var j = 0u; j < PER; j++) {
        let r = min(t + j * T, ROWS - 1u);
        mine[j] = rows[r];
        mw[j] = wsum[r];
    }
    let iters = min(P.x, 4096u); // a bound, whatever the host sends
    for (var it = 0u; it < iters; it++) {
        // (`P.y == 3`: the barriers alone.)
        for (var j = 0u; j < PER; j++) {
            let r = t + j * T;
            if (r < ROWS && P.y != 3u) {
                var row = mine[j];
                var ws = mw[j];
                if (P.y == 1u) { row = rows[r]; ws = wsum[r]; }
                let n = row.n.xyz;
                var jv = 0.0;
                for (var q = 0u; q < 4u; q++) {
                    let k = row.k[q];
                    jv += row.w[q] * dot(n, vec3<f32>(vx[k], vy[k], vz[k]));
                }
                let nl = max(lam[j] - (jv + row.n.w) / ws, 0.0);
                let d = nl - lam[j];
                lam[j] = nl;
                // (`P.y == 2`: no scatter, the rows' computation and the barriers only.)
                for (var q = 0u; q < 4u; q++) {
                    if (P.y == 2u) { break; }
                    let k = row.k[q];
                    let f = n * (d * row.w[q] * SCALE);
                    atomicAdd(&ax[k], i32(f.x)); atomicAdd(&ay[k], i32(f.y)); atomicAdd(&az[k], i32(f.z));
                }
            }
        }
        workgroupBarrier();
        for (var i = t; i < select(NODES, 0u, P.y == 3u); i += T) {
            let im = io[i].w / SCALE;
            vx[i] += im * f32(atomicExchange(&ax[i], 0));
            vy[i] += im * f32(atomicExchange(&ay[i], 0));
            vz[i] += im * f32(atomicExchange(&az[i], 0));
        }
        workgroupBarrier();
    }
    for (var i = t; i < NODES; i += T) {
        io[i] = vec4<f32>(vx[i], vy[i], vz[i], io[i].w);
    }
}
"#;

use wgpu::util::DeviceExt;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let iters: u32 = a.first().and_then(|s| s.parse().ok()).unwrap_or(120);
    // MODE=1: rows re-read from device memory every iteration (the first version); 2: no
    // scatter; 3: the barriers alone.
    let mode: u32 = std::env::var("MODE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let dispatches: u32 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(200);
    let (info, device, queue) = engine_webgpu::default_device_with(false)?;
    println!("adapter: {} ({:?})", info.name, info.backend);
    // Synthetic rows: 4 distinct nodes each, weights of a node-against-triangle pair, a
    // random normal, every row closing at 1 m/s (b = 1: the solve must push them all).
    let mut seed = 0x2545F491u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let (nodes, rows) = (600usize, 700usize);
    let mut rdata: Vec<f32> = Vec::with_capacity(rows * 12);
    let mut ws: Vec<f32> = Vec::with_capacity(rows);
    let im = |k: u32| 1.0 / (1.0 + (k % 7) as f32); // node masses 1-7 kg
    let mut count = vec![0u32; nodes];
    let mut ks = Vec::new();
    for _ in 0..rows {
        let mut k = [0u32; 4];
        for q in 0..4 {
            loop {
                let c = rnd() % nodes as u32;
                if !k[..q].contains(&c) {
                    k[q] = c;
                    break;
                }
            }
            count[k[q] as usize] += 1;
        }
        ks.push(k);
    }
    for k in &ks {
        let w = [-0.5f32, -0.3, -0.2, 1.0];
        let n = glam::Vec3::new((rnd() % 1000) as f32 - 500.0, (rnd() % 1000) as f32 - 500.0, (rnd() % 1000) as f32 - 500.0).normalize_or(glam::Vec3::Y);
        rdata.extend(k.map(f32::from_bits));
        rdata.extend(w);
        rdata.extend([n.x, n.y, n.z, 1.0]);
        // Mass splitting: each node's inverse mass over its count of rows.
        ws.push((0..4).map(|q| w[q] * w[q] * im(k[q]) * count[k[q] as usize] as f32).sum());
    }
    let io0: Vec<f32> = (0..nodes as u32).flat_map(|k| [0.0, 0.0, 0.0, im(k) * count[k as usize].max(1) as f32]).collect();
    let buf = |label: &str, data: &[u8], usage: wgpu::BufferUsages| device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: data, usage });
    let b_rows = buf("rows", bytemuck::cast_slice(&rdata), wgpu::BufferUsages::STORAGE);
    let b_io = buf("io", bytemuck::cast_slice(&io0), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    let b_ws = buf("wsum", bytemuck::cast_slice(&ws), wgpu::BufferUsages::STORAGE);
    let b_p = device.create_buffer(&wgpu::BufferDescriptor { label: Some("P"), size: 16, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    // THREADS=n: the workgroup's size (256, WebGPU's default limit; up to the adapter's).
    let threads: u32 = std::env::var("THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(256);
    let wgsl = WGSL.replace("{T}", &threads.to_string()).replace("{PER}", &rows.div_ceil(threads as usize).to_string());
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("contact_phase_cost"), source: wgpu::ShaderSource::Wgsl(wgsl.into()) });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: Some("contact_phase_cost"), layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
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
    // One dispatch is one step's solve; `dispatches` of them back to back, one submit.
    let run = |n_iters: u32| -> f64 {
        queue.write_buffer(&b_io, 0, bytemuck::cast_slice(&io0));
        queue.write_buffer(&b_p, 0, bytemuck::cast_slice(&[n_iters, mode, 0, 0]));
        let mut enc = device.create_command_encoder(&Default::default());
        for _ in 0..dispatches {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let t = std::time::Instant::now();
        queue.submit([enc.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        t.elapsed().as_secs_f64() * 1e6 / dispatches as f64
    };
    run(iters); // warm up (pipeline, caches)
    let mut base = f64::MAX;
    let mut full = f64::MAX;
    for _ in 0..5 {
        base = base.min(run(0));
        full = full.min(run(iters));
    }
    println!("per dispatch (best of 5, {dispatches} dispatches): 0 iterations {base:.1} µs, {iters} iterations {full:.1} µs");
    println!("per iteration (2 barriers, 700 rows, 600 nodes, {threads} threads): {:.2} µs", (full - base) / iters as f64);
    println!("a 2 kHz step's solve at {iters} iterations: {:.3} ms; 17 steps (a 120 Hz frame): {:.2} ms", full * 1e-3, 17.0 * full * 1e-3);
    Ok(())
}
