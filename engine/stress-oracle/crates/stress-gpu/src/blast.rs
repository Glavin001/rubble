//! Blast's bond-impulse stress solver on the GPU: the Slang port of the PhysX fork's GPU
//! backend (`stressgpu/NvBlastExtStressGpu.cu`), host path. The kernels are
//! `shaders/blast_cgls.slang` (the per-island node-space CGLS), `shaders/blast_material.slang`
//! (stresses and damage), `shaders/blast_topology.slang` (the islands, from the bonds' health)
//! and `shaders/blast_fracture.slang` (its inputs and breaks in [`crate::fracture`]'s frame); the
//! f64 reference they are diffed against is `stress_ref::blast_bond`, which also derives the
//! graph's fixed data (scales, offsets, weights, column scales) uploaded here.
//!
//! Nodes and bonds keep their indices (the structure's chunks and bonds): an island is a list
//! of each, which the GPU rebuilds when a bond breaks, so a frame reads nothing back to run.

use stress_ref::blast_bond::{sym_apply, RigidFrame, SolverKind, 
    AngLin, BlastGraph, BlastMaterial, BondStress, Damage, IslandReport, Islands, NO_ISLAND,
};
use stress_ref::math::Vec3;

use crate::fracture::legacy_recorder;
use crate::gpu::{Binding, Gpu, Kernel};
use stress_layout::plan::solver::{Grid, WIDE_END, WIDE_ITERATION, WIDE_SETUP};
use stress_layout::plan::{self, Buf, Cmd, Module};
use crate::shaders;

// The solver's records, buffers and binding tables as data live in stress-layout
// (`blast_setup`), its parameters and host writes in `blast_writes`: this host makes, binds,
// writes and dispatches them.
pub use stress_layout::blast_setup::Params;
pub use stress_layout::blast_writes::ChunkLoad;
use stress_layout::blast_setup::{self as setup, BondGpu, Buffer, NodeGpu, Slot, FRAME_ROWS};
use stress_layout::blast_writes as writes;
use stress_layout::fracture_setup::Access;
use stress_layout::fracture_writes::Write;
const REPORT_CONVERGED: u32 = 1;
const REPORT_SKIPPED: u32 = 2;

/// A module's binding kinds from its table (`stress_layout::blast_setup`).
const fn binding<const N: usize>(a: [Access; N]) -> [Binding; N] {
    let mut out = [Binding::Uniform; N];
    let mut i = 0;
    while i < N {
        out[i] = match a[i] {
            Access::Uniform => Binding::Uniform,
            Access::Read => Binding::Storage,
            Access::ReadWrite => Binding::StorageRw,
        };
        i += 1;
    }
    out
}
const CGLS_BINDINGS: [Binding; 10] = binding(setup::access(setup::CGLS));
const NATIVE_BINDINGS: [Binding; 11] = binding(setup::access(setup::NATIVE));
const MATERIAL_BINDINGS: [Binding; 9] = binding(setup::access(setup::MATERIAL));
const TOPOLOGY_BINDINGS: [Binding; 8] = binding(setup::access(setup::TOPOLOGY));
const MOTION_BINDINGS: [Binding; 7] = binding(setup::access(setup::MOTION));
const FRACTURE_BINDINGS: [Binding; 11] = binding(setup::access(setup::FRACTURE));
const VIRIAL_BINDINGS: [Binding; 9] = binding(setup::access(setup::VIRIAL));
const VIEW_BINDINGS: [Binding; 6] = binding(setup::access(setup::VIEW));
const WIDE_BINDINGS: [Binding; 14] = binding(setup::access(setup::WIDE));
const WIDE_GATE_BINDINGS: [Binding; 4] = binding(setup::access(setup::WIDE_GATE));

/// A module's buffers in its table's order: `own` the solver's, `fracture` the fracture's.
fn slots<'a>(table: &[(Slot, Access)], own: impl Fn(Buffer) -> &'a wgpu::Buffer, fracture: Option<&FractureBuffers<'a>>) -> Vec<&'a wgpu::Buffer> {
    table
        .iter()
        .map(|&(slot, _)| match slot {
            Slot::Own(b) => own(b),
            other => {
                let f = fracture.expect("the fracture's buffers");
                match other {
                    Slot::FractureWork => f.work,
                    Slot::FractureAtom => f.atom,
                    Slot::FractureFrames => f.frames,
                    Slot::EngineBodies => f.bodies,
                    Slot::FractureLoads => f.loads,
                    Slot::CrushRw => f.crush.expect("crushing").0,
                    Slot::Own(_) => unreachable!(),
                }
            }
        })
        .collect()
}

/// The topology kernels and their indirect sizes (`blast_topology.slang` `A_*`, words).
const TOPOLOGY: [(&str, u64); 12] = plan::solver::TOPOLOGY;
const A_SOLVE: u64 = 0;
const A_COUNT: usize = 3;
const A_NODES: u64 = 4;
const A_BONDS: u64 = 7;
const A_SCAN: u64 = 10;
const A_ONE: u64 = 13;
const A_SORT: u64 = 16;
use stress_layout::blast_setup::ARGS_BYTES;

fn v3(a: [f32; 4]) -> Vec3 {
    Vec3::new(a[0] as f64, a[1] as f64, a[2] as f64)
}

/// A bond's results after a solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BondResult {
    pub impulse: AngLin,
    pub stress: BondStress,
    pub damage: Damage,
}

/// The device buffers of one support graph.
pub struct BlastBuffers {
    pub params: wgpu::Buffer,
    pub islands: wgpu::Buffer,
    pub nodes: wgpu::Buffer,
    pub refs: wgpu::Buffer,
    pub bonds: wgpu::Buffer,
    /// Per node 2 float4 (angular, linear acceleration, structure frame): the frame's input.
    pub accel: wgpu::Buffer,
    /// Per bond 2 float4: the solver variable (scaled units).
    pub x: wgpu::Buffer,
    pub scratch: wgpu::Buffer,
    pub report: wgpu::Buffer,
    pub lists: wgpu::Buffer,
    pub topo: wgpu::Buffer,
    /// Indirect sizes the topology writes (`A_*`).
    pub args: wgpu::Buffer,
    /// `args` copied for the indirect dispatches (a buffer a dispatch binds for writing cannot
    /// size it).
    pub dispatch: wgpu::Buffer,
    pub geometry: wgpu::Buffer,
    pub materials: wgpu::Buffer,
    /// Per bond 4 float4: impulse (angular, linear), (normal, shear, bend, compression),
    /// (tension, damage, multiplier, command).
    pub out: wgpu::Buffer,
    /// Per bond `STIFFNESS_WORDS` float4: A, W, Al, Wl (`BlastGraph::rotation`, `shear`).
    pub stiffness: wgpu::Buffer,
    /// Per bond 3 float4: its section and the lever to its centroid (`blast_material.slang`).
    pub sections: wgpu::Buffer,
}

impl BlastBuffers {
    /// The solver's own buffer `b` (`None`: the native solve's or the frame's).
    fn own(&self, b: Buffer) -> Option<&wgpu::Buffer> {
        Some(match b {
            Buffer::Params => &self.params,
            Buffer::Islands => &self.islands,
            Buffer::Nodes => &self.nodes,
            Buffer::Refs => &self.refs,
            Buffer::Bonds => &self.bonds,
            Buffer::Accel => &self.accel,
            Buffer::X => &self.x,
            Buffer::Scratch => &self.scratch,
            Buffer::Report => &self.report,
            Buffer::Lists => &self.lists,
            Buffer::Topo => &self.topo,
            Buffer::Args => &self.args,
            Buffer::Dispatch => &self.dispatch,
            Buffer::Geometry => &self.geometry,
            Buffer::Materials => &self.materials,
            Buffer::Out => &self.out,
            Buffer::Stiffness => &self.stiffness,
            Buffer::Sections => &self.sections,
            Buffer::Motion | Buffer::Wide | Buffer::WideMeta | Buffer::WideDispatch | Buffer::NodeFrame | Buffer::Centroids | Buffer::View => return None,
        })
    }

    fn solver(&self, b: Buffer) -> &wgpu::Buffer {
        self.own(b).unwrap_or_else(|| panic!("{b:?}: not the solver's own"))
    }
}

/// Blast's stress solver on a device, for one support graph.
pub struct GpuBlastSolver {
    gpu: Gpu,
    pub graph: BlastGraph,
    /// The materials it was made with.
    materials: Vec<BlastMaterial>,
    pub buffers: BlastBuffers,
    solve: Kernel,
    stress: Kernel,
    gate: Kernel,
    topology: Vec<(Kernel, u64)>,
    solve_bind: wgpu::BindGroup,
    stress_bind: wgpu::BindGroup,
    topology_bind: wgpu::BindGroup,
    has_warm_start: bool,
    /// The native solve's rigid-mode frames (`blast_motion.slang`), built after each island
    /// rebuild, with its node records.
    motion: Option<(Kernel, wgpu::BindGroup, wgpu::Buffer)>,
    /// The parameters last written (`write_params`).
    written: std::sync::Mutex<Option<Params>>,
    /// The native solve of islands over `wide_min` nodes (`blast_native_wide.slang`).
    wide: Option<Wide>,
}

/// `blast_native_wide.slang`: its kernels, its state and partial sums, its row table and the
/// indirect sizes copied from it.
struct Wide {
    /// Each kernel with its bind group (on WGSL past the device's storage limit, each entry has
    /// its own layout).
    kernels: Vec<(Kernel, Grid, wgpu::BindGroup)>,
    /// `blast_wide_gate.slang`: before each iteration, the iterations' sizes zeroed once no
    /// row is active.
    gate: (Kernel, wgpu::BindGroup),
    /// Its state and partial sums (`blast_native_wide.slang` `wide`).
    state: wgpu::Buffer,
    meta: wgpu::Buffer,
    /// The indirect sizes: the iterations' (the gate zeroes them; bytes 0..48), then the
    /// set-up's and the end's (48..96).
    dispatch: wgpu::Buffer,
    rows: u32,
    blocks: u32,
    min: u32,
    /// Whether any island can ever be over `min` nodes (`stress_layout::blast_islands`): if
    /// not, the wide path is left out of every list (its launches would dispatch nothing).
    reachable: bool,
}

static WIDE_MIN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// [`wide_min`] of the solvers made from now on, whatever the environment says (a browser has none
/// to set); `None`: as it says.
pub fn set_wide_min(nodes: Option<u32>) {
    WIDE_MIN.store(nodes.unwrap_or(u32::MAX), std::sync::atomic::Ordering::Relaxed);
}

/// Islands over this many nodes take the wide solve (`STRESS_BLAST_WIDE_MIN`; `0` sends every
/// island there, a large number none).
fn wide_min() -> u32 {
    let set = WIDE_MIN.load(std::sync::atomic::Ordering::Relaxed);
    if set != u32::MAX {
        return set;
    }
    std::env::var("STRESS_BLAST_WIDE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)
}

impl GpuBlastSolver {
    pub fn new(gpu: &Gpu, graph: BlastGraph, materials: Vec<BlastMaterial>) -> GpuBlastSolver {
        Self::with_wide_min(gpu, graph, materials, wide_min())
    }

    /// `new`, the native solve taking islands over `wide_min` nodes to its many-group path.
    pub fn with_wide_min(gpu: &Gpu, graph: BlastGraph, materials: Vec<BlastMaterial>, wide_min: u32) -> GpuBlastSolver {
        // Every buffer as the set-up describes it, in `Buffer::SOLVER` order.
        let specs = setup::solver(&graph, &materials);
        // The largest island any frame can build (`stress_layout::blast_islands`): whether the
        // wide path can ever have a row.
        let largest = stress_layout::blast_islands::largest_island_of_specs(&specs).expect("the solver's node and bond records");
        let mut made = specs.into_iter().map(|spec| crate::fracture::make(gpu, &spec));
        let mut next = || made.next().expect("a solver buffer");
        let buffers = BlastBuffers {
            params: next(),
            islands: next(),
            nodes: next(),
            refs: next(),
            bonds: next(),
            accel: next(),
            x: next(),
            scratch: next(),
            report: next(),
            lists: next(),
            topo: next(),
            args: next(),
            dispatch: next(),
            geometry: next(),
            materials: next(),
            out: next(),
            stiffness: next(),
            sections: next(),
        };
        let native = graph.settings.solver == SolverKind::Native;
        let solve = if native {
            gpu.compute(&shaders::BLAST_NATIVE, "blast_native", &NATIVE_BINDINGS)
        } else {
            gpu.compute(&shaders::BLAST_CGLS, "blast_solve", &CGLS_BINDINGS)
        };
        let stress = gpu.compute(
            &shaders::BLAST_MATERIAL,
            "blast_bond_stress",
            &MATERIAL_BINDINGS,
        );
        let gate = gpu.compute(&shaders::BLAST_TOPOLOGY, "bt_gate", &TOPOLOGY_BINDINGS);
        let topology = TOPOLOGY
            .iter()
            .map(|&(e, at)| {
                (
                    gpu.compute(&shaders::BLAST_TOPOLOGY, e, &TOPOLOGY_BINDINGS),
                    at,
                )
            })
            .collect();
        let b = &buffers;
        let solve_bind = gpu.bind(&solve.group, &slots(if native { &setup::NATIVE[..] } else { &setup::CGLS[..] }, |x| b.solver(x), None));
        let stress_bind = gpu.bind(&stress.group, &slots(&setup::MATERIAL, |x| b.solver(x), None));
        let topology_bind = gpu.bind(&gate.group, &slots(&setup::TOPOLOGY, |x| b.solver(x), None));
        let s = GpuBlastSolver {
            gpu: gpu.clone(),
            graph,
            materials,
            buffers,
            solve,
            stress,
            gate,
            topology,
            solve_bind,
            stress_bind,
            topology_bind,
            has_warm_start: false,
            motion: None,
            written: std::sync::Mutex::new(None),
            wide: None,
        };
        let mut s = s;
        if native {
            let motion = gpu.compute(&shaders::BLAST_MOTION, "blast_motion", &MOTION_BINDINGS);
            let words = crate::fracture::make(gpu, &setup::motion(&s.graph));
            let b = &s.buffers;
            let bind = gpu.bind(&motion.group, &slots(&setup::MOTION, |x| if x == Buffer::Motion { &words } else { b.solver(x) }, None));
            s.motion = Some((motion, bind, words));
            s.wide = Some(s.build_wide(gpu, wide_min, largest));
        }
        s.write_params(&s.params(false, false, 0.0, false));
        s
    }

    fn build_wide(&self, gpu: &Gpu, min: u32, largest: u32) -> Wide {
        let w = setup::wide(&self.graph, min);
        let (rows, blocks) = (w.rows, w.blocks);
        let [wide, meta, dispatch] = w.buffers.map(|spec| crate::fracture::make(gpu, &spec));
        let b = &self.buffers;
        let own = |x: Buffer| match x {
            Buffer::Wide => &wide,
            Buffer::WideMeta => &meta,
            Buffer::WideDispatch => &dispatch,
            x => b.solver(x),
        };
        let buffers = slots(&setup::WIDE, own, None);
        let kernels = WIDE_SETUP
            .iter()
            .chain(WIDE_ITERATION)
            .chain(WIDE_END)
            .map(|&(e, g)| {
                let k = gpu.compute(&shaders::BLAST_NATIVE_WIDE, e, &WIDE_BINDINGS);
                let bind = gpu.bind(&k.group, &buffers);
                (k, g, bind)
            })
            .collect();
        let gate = gpu.compute(&shaders::BLAST_WIDE_GATE, "w_gate", &WIDE_GATE_BINDINGS);
        let gate_bind = gpu.bind(&gate.group, &slots(&setup::WIDE_GATE, own, None));
        let reachable = stress_layout::blast_islands::wide_reachable(largest, min);
        Wide { kernels, gate: (gate, gate_bind), state: wide, meta, dispatch, rows, blocks, min, reachable }
    }

    /// The materials it was made with.
    pub fn materials(&self) -> &[BlastMaterial] {
        &self.materials
    }

    /// The wide solve's set-up (`stress_layout::blast_setup::wide`), when the native solve has it.
    pub fn wide_setup(&self) -> Option<setup::WideSetup> {
        self.wide.as_ref().map(|w| setup::wide(&self.graph, w.min))
    }

    /// Diagnostic (the set-up's check, `tests/fracture_setup.rs`): every buffer the solver
    /// owns, by its set-up id.
    #[doc(hidden)]
    pub fn owned_buffers(&self) -> Vec<(Buffer, &wgpu::Buffer)> {
        let mut out: Vec<(Buffer, &wgpu::Buffer)> = Buffer::SOLVER.iter().map(|&b| (b, self.buffers.solver(b))).collect();
        if let Some((_, _, words)) = &self.motion {
            out.push((Buffer::Motion, words));
        }
        if let Some(w) = &self.wide {
            out.extend([(Buffer::Wide, &w.state), (Buffer::WideMeta, &w.meta), (Buffer::WideDispatch, &w.dispatch)]);
        }
        out
    }

    /// The parameters of a solve (`blast_common.slang` `BlastParams`); `warm` as the settings
    /// allow it, once a solve has run.
    pub fn params(&self, warm: bool, skip_settled: bool, dt: f64, apply_damage: bool) -> Params {
        writes::params(&self.graph, self.has_warm_start, self.wide.as_ref().map(|w| (w.min, w.rows, w.blocks)), warm, skip_settled, dt, apply_damage)
    }

    /// A host write (`stress_layout::blast_writes`) to the solver's own buffers.
    fn apply(&self, w: &Write<Buffer>) {
        self.gpu.write_buffer(self.buffers.solver(w.buf), w.offset, &w.bytes);
    }

    /// The solve's parameters, written only when they changed (a steady frame writes none).
    pub fn write_params(&self, p: &Params) {
        let w = writes::params_if_changed(&mut self.written.lock().unwrap(), p);
        if let Some(w) = w {
            self.apply(&w);
        }
    }

    /// Record the islands' rebuild from the bonds' health. It runs only when a bond broke since
    /// the last one (gated on the GPU: nothing is read back).
    pub fn record_topology(&self, encoder: &mut wgpu::CommandEncoder) {
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.gate.pipeline);
            pass.set_bind_group(0, &self.topology_bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        for (i, (k, at)) in self.topology.iter().enumerate() {
            // The gate sized the rebuild; bt_scan_top then sizes the sort (and the solve).
            if i == 0 || *at == A_SORT {
                encoder.copy_buffer_to_buffer(
                    &self.buffers.args,
                    0,
                    &self.buffers.dispatch,
                    0,
                    ARGS_BYTES,
                );
            }
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, &self.topology_bind, &[]);
            pass.dispatch_workgroups_indirect(&self.buffers.dispatch, 4 * at);
        }
        // The rebuilt islands' rigid-mode frames, one group each (the sort's size: zero on a
        // frame without a break).
        if let Some((k, bind, _)) = &self.motion {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.dispatch_workgroups_indirect(&self.buffers.dispatch, 4 * A_SORT);
        }
    }

    /// Record the solve of every island (one group each, sized on the GPU).
    pub fn record_solve(&self, encoder: &mut wgpu::CommandEncoder) {
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.solve.pipeline);
            pass.set_bind_group(0, &self.solve_bind, &[]);
            pass.dispatch_workgroups_indirect(&self.buffers.dispatch, 4 * A_SOLVE);
        }
        if let Some(w) = self.wide.as_ref().filter(|w| w.reachable) {
            self.record_wide(encoder, w);
        }
    }

    /// The large islands' solve: set-up (their rows listed, then the sizes copied for the
    /// indirect dispatches), `max_iterations` iterations, the end.
    fn record_wide(&self, encoder: &mut wgpu::CommandEncoder, w: &Wide) {
        let setup = WIDE_SETUP.len();
        let iteration = WIDE_ITERATION.len();
        // `sizes`: the byte offset of the copy of the sizes a kernel takes (0: the iterations').
        let run = |pass: &mut wgpu::ComputePass<'_>, (k, grid, bind): &(Kernel, Grid, wgpu::BindGroup), sizes: u64| {
            pass.set_pipeline(&k.pipeline);
            pass.set_bind_group(0, bind, &[]);
            match grid {
                Grid::One => pass.dispatch_workgroups(1, 1, 1),
                Grid::Islands => pass.dispatch_workgroups(crate::gpu::groups(self.graph.node_count().max(1), k.workgroup), 1, 1),
                Grid::Nodes => pass.dispatch_workgroups_indirect(&w.dispatch, sizes),
                Grid::Bonds => pass.dispatch_workgroups_indirect(&w.dispatch, sizes + 16),
                Grid::Rows => pass.dispatch_workgroups_indirect(&w.dispatch, sizes + 32),
            }
        };
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for k in &w.kernels[..3] {
                run(&mut pass, k, 48);
            }
        }
        // meta words 4..16: the node, bond and row grids, once for the iterations and once for
        // the set-up and the end.
        encoder.copy_buffer_to_buffer(&w.meta, 16, &w.dispatch, 0, 48);
        encoder.copy_buffer_to_buffer(&w.meta, 16, &w.dispatch, 48, 48);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        for k in &w.kernels[3..setup] {
            run(&mut pass, k, 48);
        }
        for _ in 0..self.graph.settings.max_iterations {
            pass.set_pipeline(&w.gate.0.pipeline);
            pass.set_bind_group(0, &w.gate.1, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            for k in &w.kernels[setup..setup + iteration] {
                run(&mut pass, k, 0);
            }
        }
        for k in &w.kernels[setup + iteration..] {
            run(&mut pass, k, 48);
        }
    }

    /// Record every bond's stresses and damage (and, with the params' `apply_damage`, the
    /// damage taken from its health).
    pub fn record_stress(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        self.stress
            .dispatch(&mut pass, &self.stress_bind, self.graph.bond_count().max(1));
    }

    /// A solve has been recorded (the next one warm-starts from it).
    pub fn mark_solved(&mut self) {
        self.has_warm_start = true;
    }

    /// Solve the bond impulses for node accelerations `accel` (as `BlastSolver::solve`).
    pub fn solve(&mut self, accel: &[AngLin], skip_settled: bool) -> Vec<IslandReport> {
        assert_eq!(
            accel.len(),
            self.graph.node_count(),
            "one acceleration per node"
        );
        if let Some(w) = writes::accel(accel) {
            self.apply(&w);
        }
        self.write_params(&self.params(true, skip_settled, 0.0, false));
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.record_topology(&mut encoder);
        self.record_solve(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        self.mark_solved();
        self.reports()
    }

    /// The islands' reports of the last solve, by island.
    pub fn reports(&self) -> Vec<IslandReport> {
        let report: Vec<[u32; 4]> =
            self.gpu
                .read_range(&self.buffers.report, 0, self.island_count());
        report
            .iter()
            .map(|r| IslandReport {
                iterations: r[0],
                converged: r[1] & REPORT_CONVERGED != 0,
                skipped: r[1] & REPORT_SKIPPED != 0,
                residual2: f32::from_bits(r[2]) as f64,
                target2: f32::from_bits(r[3]) as f64,
            })
            .collect()
    }

    fn island_count(&self) -> usize {
        self.gpu.read_range::<u32>(&self.buffers.args, A_COUNT, 1)[0] as usize
    }

    /// The islands as the GPU built them (each node's and bond's island; and it checks that the
    /// lists are sorted and cover every member once).
    pub fn islands(&self) -> Islands {
        let (n, m) = (self.graph.node_count(), self.graph.bond_count());
        let count = self.island_count();
        let ranges: Vec<[u32; 4]> = self.gpu.read_range(&self.buffers.islands, 0, count);
        let lists: Vec<u32> = self.gpu.read_range(&self.buffers.lists, 0, n + m);
        let mut out = Islands {
            count,
            node: vec![NO_ISLAND; n],
            bond: vec![NO_ISLAND; m],
        };
        for (k, r) in ranges.iter().enumerate() {
            for (members, (lo, hi)) in
                [(&mut out.node, (r[0], r[1])), (&mut out.bond, (r[2], r[3]))]
            {
                let list = &lists[lo as usize..hi as usize];
                assert!(
                    list.windows(2).all(|w| w[0] < w[1]),
                    "island {k}: list not ascending: {list:?}"
                );
                for &i in list {
                    assert_eq!(
                        members[i as usize], NO_ISLAND,
                        "island {k}: member {i} listed twice"
                    );
                    members[i as usize] = k as u32;
                }
            }
        }
        out
    }

    /// Every island's rigid-mode frame as `blast_motion.slang` built it (the native solve;
    /// none for the host path).
    pub fn rigid_frames(&self) -> Vec<RigidFrame> {
        if self.motion.is_none() {
            return Vec::new();
        }
        let n = self.graph.node_count().max(1);
        let count = self.island_count();
        let rows: Vec<[u32; 4]> = self.gpu.read_range(&self.buffers.islands, n, FRAME_ROWS * count);
        let nodes: Vec<NodeGpu> = self.gpu.read_range(&self.buffers.nodes, 0, self.graph.node_count());
        let islands = self.islands();
        (0..count)
            .map(|k| {
                let w: Vec<u32> = rows[FRAME_ROWS * k..FRAME_ROWS * (k + 1)].iter().flatten().copied().collect();
                let f = |i: usize| f32::from_bits(w[i]) as f64;
                let anchored = w[0] != 0;
                RigidFrame {
                    anchored,
                    rotations: w[1] as usize,
                    error: w[2],
                    axis: [f(4), f(5), f(6)],
                    scale: std::array::from_fn(|i| f(8 + i)),
                    factor: std::array::from_fn(|i| f(14 + i)),
                    relative: if anchored {
                        Vec::new()
                    } else {
                        (0..self.graph.node_count())
                            .filter(|&i| islands.node[i] == k as u32)
                            .map(|i| (i, std::array::from_fn(|c| nodes[i].position[c] as f64)))
                            .collect()
                    },
                }
            })
            .collect()
    }

    /// Every bond's impulse, stresses and damage verdict; with `apply_damage`, the damage is
    /// taken from the bonds' health (a broken bond's islands are rebuilt before the next solve).
    pub fn bond_results(&mut self, dt: f64, apply_damage: bool) -> Vec<BondResult> {
        self.write_params(&self.params(true, false, dt, apply_damage));
        let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
        self.record_stress(&mut encoder);
        self.gpu.queue.submit([encoder.finish()]);
        let m = self.graph.bond_count();
        let out: Vec<[f32; 4]> = self.gpu.read_range(&self.buffers.out, 0, 4 * m);
        (0..m)
            .map(|j| {
                let o = &out[4 * j..4 * j + 4];
                BondResult {
                    impulse: AngLin {
                        ang: v3(o[0]),
                        lin: v3(o[1]),
                    },
                    stress: BondStress {
                        normal: o[2][0] as f64,
                        shear: o[2][1] as f64,
                        bend: o[2][2] as f64,
                        compression: o[2][3] as f64,
                        tension: o[3][0] as f64,
                    },
                    damage: Damage {
                        damage: o[3][1] as f64,
                        multiplier: o[3][2] as f64,
                        command: o[3][3] != 0.0,
                    },
                }
            })
            .collect()
    }

    /// Every bond's health on the device.
    pub fn health(&self) -> Vec<f64> {
        let bonds: Vec<BondGpu> =
            self.gpu
                .read_range(&self.buffers.bonds, 0, self.graph.bond_count());
        bonds.iter().map(|b| b.health as f64).collect()
    }

    /// Every bond's physical impulse.
    pub fn impulses(&self) -> Vec<AngLin> {
        let x = self.solution();
        let g = &self.graph;
        (0..g.bond_count())
            .map(|j| {
                let linear = g.length_scale * g.mass_scale * g.col_scale[j];
                let angular = g.length_scale * linear;
                // With per-bond stiffness the physical moment (force) is s A (s Al) times the variable.
                let ang = g.rotation.get(j).map_or(x[j].ang, |r| sym_apply(&r[0], x[j].ang));
                let lin = g.shear.get(j).map_or(x[j].lin, |r| sym_apply(&r[0], x[j].lin));
                AngLin {
                    ang: ang * angular,
                    lin: lin * linear,
                }
            })
            .collect()
    }

    /// Start the next solve warm from `x` (scaled units, as `BlastSolver::set_solution`).
    pub fn set_solution(&mut self, x: &[AngLin]) {
        assert_eq!(x.len(), self.graph.bond_count());
        if let Some(w) = writes::solution(x) {
            self.apply(&w);
        }
        self.has_warm_start = true;
    }

    /// The solver variable by bond (scaled units, as `BlastSolver::x`).
    pub fn solution(&self) -> Vec<AngLin> {
        let xs: Vec<[f32; 4]> =
            self.gpu
                .read_range(&self.buffers.x, 0, 2 * self.graph.bond_count());
        xs.chunks(2)
            .map(|p| AngLin {
                ang: v3(p[0]),
                lin: v3(p[1]),
            })
            .collect()
    }

    /// Set a bond's health (0 breaks it, and clears its impulse): its islands are rebuilt before
    /// the next solve.
    pub fn set_health(&mut self, bond: usize, health: f64) {
        for w in writes::health(&self.graph, bond, health) {
            self.apply(&w);
        }
    }
}

/// What [`BlastFrame`] reads and writes of the GPU fracture (`fracture.slang`), and where its
/// `work` and `atom` keep the bonds' alive flags, dirty marks and counters.
pub struct FractureBuffers<'a> {
    pub work: &'a wgpu::Buffer,
    pub atom: &'a wgpu::Buffer,
    pub frames: &'a wgpu::Buffer,
    pub bodies: &'a wgpu::Buffer,
    pub loads: &'a wgpu::Buffer,
    pub w_alive: u32,
    pub a_dirty: u32,
    pub a_counters: u32,
    /// The broken-bond event list (`fracture.slang` `a_events`) and its room (0: none).
    pub a_events: u32,
    pub ev_broken_cap: u32,
    /// With crushing: `crush_rw` and the word its bond virial starts at (`blast_virial.slang`).
    pub crush: Option<(&'a wgpu::Buffer, u32)>,
}

/// Blast's solver in the GPU fracture's frame (`Profile::BlastGpu`): each frame, after the
/// fracture's loads, Blast's inputs, its islands (when a bond broke), the solve, the stresses
/// and damage, and the bonds that broke marked in the fracture for its split. The fracture's
/// chunks and bonds are the graph's nodes and bonds, index for index. A host's chunk loads
/// for a frame: [`ChunkLoad`].
pub struct BlastFrame {
    pub solver: GpuBlastSolver,
    node_frame: wgpu::Buffer,
    sync: Kernel,
    /// The bonds' virial for crushing (`blast_virial.slang`): the kernel, its bonds' centroids,
    /// and its bind group once the fracture crushes.
    virial: Kernel,
    centroids: wgpu::Buffer,
    virial_bind: Option<(wgpu::BindGroup, u32)>,
    /// Chunk loads set for the coming frame (`set_chunk_loads`); they apply to it alone.
    chunk_loads: bool,
    /// Chunks the last loads touched (cleared before new ones are written).
    loaded: Vec<u32>,
    loads: Kernel,
    breaks: Kernel,
    /// The stress view (`blast_view.slang`): on, each frame leaves every node's largest
    /// bond stress over its fatal limit in `view` (f32 bits, a word per node). Off by
    /// default; the frame's damage and breaks are the same with it or without.
    pub stress_view: bool,
    pub view: wgpu::Buffer,
    view_kernels: [Kernel; 2],
    view_bind: wgpu::BindGroup,
    bind: Option<wgpu::BindGroup>,
    gravity: Vec3,
    w_alive: u32,
    a_dirty: u32,
    a_counters: u32,
    a_events: u32,
    ev_broken_cap: u32,
}

impl BlastFrame {
    pub fn new(
        gpu: &Gpu,
        graph: BlastGraph,
        materials: Vec<BlastMaterial>,
        gravity: Vec3,
    ) -> BlastFrame {
        let [node_frame, centroids, view] = setup::frame(&graph).map(|spec| crate::fracture::make(gpu, &spec));
        let sync = gpu.compute(&shaders::BLAST_FRACTURE, "blast_sync", &FRACTURE_BINDINGS);
        let virial = gpu.compute(&shaders::BLAST_VIRIAL, "blast_virial", &VIRIAL_BINDINGS);
        let loads = gpu.compute(&shaders::BLAST_FRACTURE, "blast_loads", &FRACTURE_BINDINGS);
        let breaks = gpu.compute(&shaders::BLAST_FRACTURE, "blast_breaks", &FRACTURE_BINDINGS);
        let solver = GpuBlastSolver::new(gpu, graph, materials);
        let view_kernels = [gpu.compute(&shaders::BLAST_VIEW, "blast_view_clear", &VIEW_BINDINGS), gpu.compute(&shaders::BLAST_VIEW, "blast_view", &VIEW_BINDINGS)];
        let view_bind = {
            let b = &solver.buffers;
            gpu.bind(&view_kernels[0].group, &slots(&setup::VIEW, |x| if x == Buffer::View { &view } else { b.solver(x) }, None))
        };
        BlastFrame {
            stress_view: false,
            view,
            view_kernels,
            view_bind,
            solver,
            node_frame,
            sync,
            virial,
            centroids,
            virial_bind: None,
            chunk_loads: false,
            loaded: Vec::new(),
            loads,
            breaks,
            bind: None,
            gravity,
            w_alive: 0,
            a_dirty: 0,
            a_counters: 0,
            a_events: 0,
            ev_broken_cap: 0,
        }
    }

    /// Diagnostic (the set-up's check): the frame's own buffers, by name.
    #[doc(hidden)]
    pub fn owned_buffers(&self) -> Vec<(Buffer, &wgpu::Buffer)> {
        [Buffer::NodeFrame, Buffer::Centroids, Buffer::View].iter().map(|&b| (b, self.own(b))).collect()
    }

    /// Loads on chunks for the coming frame alone (PhysX's `setChunkLoads`: a frame without
    /// new loads has none). A host stimulus: the only upload it makes.
    pub fn set_chunk_loads(&mut self, gpu: &Gpu, loads: &[ChunkLoad]) -> Result<(), String> {
        // The last loads' rows cleared, then the new ones written.
        for w in writes::chunk_loads(self.solver.graph.node_count(), &self.loaded, loads)? {
            gpu.write_buffer(self.own(w.buf), w.offset, &w.bytes);
        }
        self.loaded = loads.iter().map(|l| l.chunk).collect();
        self.chunk_loads = !loads.is_empty();
        Ok(())
    }

    /// Bind the fracture's buffers (again whenever they change).
    pub fn bind(&mut self, gpu: &Gpu, f: &FractureBuffers) {
        self.bind = Some(gpu.bind(&self.loads.group, &slots(&setup::FRACTURE, |x| self.own(x), Some(f))));
        (self.w_alive, self.a_dirty, self.a_counters) = (f.w_alive, f.a_dirty, f.a_counters);
        (self.a_events, self.ev_broken_cap) = (f.a_events, f.ev_broken_cap);
        self.virial_bind = f.crush.map(|(_, at)| {
            let bind = gpu.bind(&self.virial.group, &slots(&setup::VIRIAL, |x| self.own(x), Some(f)));
            (bind, at)
        });
    }

    /// The frame's own buffer `b`, else the solver's.
    fn own(&self, b: Buffer) -> &wgpu::Buffer {
        match b {
            Buffer::NodeFrame => &self.node_frame,
            Buffer::Centroids => &self.centroids,
            Buffer::View => &self.view,
            b => self.solver.buffers.solver(b),
        }
    }

    /// The plan's commands (`stress_layout::plan::solver`), in order.
    fn replay(&self, encoder: &mut wgpu::CommandEncoder, cmds: &[Cmd]) {
        let s = &self.solver;
        let frame_bind = self.bind.as_ref().expect("BlastFrame::bind before record");
        // An entry's kernel and bind group.
        let kernel = |module: Module, entry: &str| -> (&Kernel, &wgpu::BindGroup) {
            match (module, entry) {
                (Module::BlastFracture, "blast_sync") => (&self.sync, frame_bind),
                (Module::BlastFracture, "blast_loads") => (&self.loads, frame_bind),
                (Module::BlastFracture, "blast_breaks") => (&self.breaks, frame_bind),
                (Module::BlastTopology, "bt_gate") => (&s.gate, &s.topology_bind),
                (Module::BlastTopology, e) => {
                    let i = plan::solver::TOPOLOGY.iter().position(|t| t.0 == e).expect("topology entry");
                    (&s.topology[i].0, &s.topology_bind)
                }
                (Module::BlastMotion, _) => {
                    let (k, bind, _) = s.motion.as_ref().expect("the native solve's frames");
                    (k, bind)
                }
                (Module::BlastNative | Module::BlastCgls, _) => (&s.solve, &s.solve_bind),
                (Module::BlastNativeWide, e) => {
                    let w = s.wide.as_ref().expect("the native solve's wide path");
                    let names = plan::solver::WIDE_SETUP.iter().chain(plan::solver::WIDE_ITERATION).chain(plan::solver::WIDE_END);
                    let i = names.into_iter().position(|k| k.0 == e).expect("wide entry");
                    (&w.kernels[i].0, &w.kernels[i].2)
                }
                (Module::BlastWideGate, _) => {
                    let w = s.wide.as_ref().expect("the native solve's wide path");
                    (&w.gate.0, &w.gate.1)
                }
                (Module::BlastVirial, _) => (&self.virial, &self.virial_bind.as_ref().expect("the virial's bind").0),
                (Module::BlastMaterial, _) => (&s.stress, &s.stress_bind),
                (Module::BlastView, "blast_view_clear") => (&self.view_kernels[0], &self.view_bind),
                (Module::BlastView, _) => (&self.view_kernels[1], &self.view_bind),
                (m, e) => unreachable!("{}::{e}: not the solver's", m.name()),
            }
        };
        let buffer = |b: Buf| -> &wgpu::Buffer {
            match b {
                Buf::SolverArgs => &s.buffers.args,
                Buf::SolverDispatch => &s.buffers.dispatch,
                Buf::WideMeta => &s.wide.as_ref().expect("the wide path").meta,
                Buf::WideDispatch => &s.wide.as_ref().expect("the wide path").dispatch,
                _ => unreachable!("{b:?}: not the solver's"),
            }
        };
        let mut i = 0;
        while i < cmds.len() {
            let cmd = cmds[i];
            i += 1;
            match cmd {
                Cmd::Copy { src, src_offset, dst, dst_offset, size } => encoder.copy_buffer_to_buffer(buffer(src), src_offset, buffer(dst), dst_offset, size),
                Cmd::Pass { label, .. } => {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes: None });
                    while let Some(&cmd) = cmds.get(i) {
                        match cmd {
                            Cmd::Dispatch { module, entry, items } => {
                                let (k, bind) = kernel(module, entry);
                                k.dispatch(&mut pass, bind, items as usize);
                            }
                            Cmd::Groups { module, entry, groups } => {
                                let (k, bind) = kernel(module, entry);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, bind, &[]);
                                pass.dispatch_workgroups(groups, 1, 1);
                            }
                            Cmd::IndirectAt { module, entry, args, offset } => {
                                let (k, bind) = kernel(module, entry);
                                pass.set_pipeline(&k.pipeline);
                                pass.set_bind_group(0, bind, &[]);
                                pass.dispatch_workgroups_indirect(buffer(args), offset);
                            }
                            _ => break,
                        }
                        i += 1;
                    }
                }
                _ => unreachable!("not a solver command: {cmd:?}"),
            }
        }
    }

    /// A frame's parameters (`dt`: its duration, for the gradual damage), its solve warm
    /// from the last when `has_warm_start`, with the host's chunk loads when `chunk_loads`.
    pub fn frame_params(&self, dt: f64, has_warm_start: bool, chunk_loads: bool) -> Params {
        let words = writes::FractureWords { w_alive: self.w_alive, a_dirty: self.a_dirty, a_counters: self.a_counters, a_events: self.a_events, ev_broken_cap: self.ev_broken_cap };
        let wide = self.solver.wide.as_ref().map(|w| (w.min, w.rows, w.blocks));
        let solve = writes::params(&self.solver.graph, has_warm_start, wide, true, true, dt, true);
        writes::frame_params(solve, self.gravity, words, chunk_loads, self.virial_bind.as_ref().map_or(0, |v| v.1))
    }

    /// What the frame's list (`plan::solver::frame`) depends on.
    pub fn opts(&self) -> plan::solver::Opts {
        plan::solver::Opts {
            nodes: self.solver.graph.node_count() as u64,
            bonds: self.solver.graph.bond_count() as u64,
            native: self.solver.wide.is_some(),
            wide: self.solver.wide.as_ref().is_some_and(|w| w.reachable),
            iterations: self.solver.graph.settings.max_iterations,
            virial: self.virial_bind.is_some(),
            stress_view: self.stress_view,
        }
    }

    /// Record the frame's Blast work after `fr_loads` (`dt`: the frame's duration, for the
    /// gradual damage), before the fracture's gate and split.
    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, dt: f64) {
        let bind = self.bind.as_ref().expect("BlastFrame::bind before record");
        let p = self.frame_params(dt, self.solver.has_warm_start, self.chunk_loads);
        self.chunk_loads = false;
        self.solver.write_params(&p);
        let (n, m) = (
            self.solver.graph.node_count(),
            self.solver.graph.bond_count(),
        );
        if !legacy_recorder() {
            self.replay(encoder, &plan::solver::frame(&self.opts()));
            self.solver.mark_solved();
            return;
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            // The fracture's own breaks (strikes, crushes) into Blast first: one bond state.
            self.sync.dispatch(&mut pass, bind, m.max(1));
            self.loads.dispatch(&mut pass, bind, n.max(1));
        }
        self.solver.record_topology(encoder);
        self.solver.record_solve(encoder);
        if let Some((bind, _)) = &self.virial_bind {
            // The bonds' virial for crushing, before the frame's damage.
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.virial.dispatch(&mut pass, bind, n.max(1));
        }
        self.solver.record_stress(encoder);
        if self.stress_view {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.view_kernels[0].dispatch(&mut pass, &self.view_bind, n.max(1));
            self.view_kernels[1].dispatch(&mut pass, &self.view_bind, m.max(1));
        }
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            self.breaks.dispatch(&mut pass, bind, m.max(1));
        }
        self.solver.mark_solved();
    }
}
