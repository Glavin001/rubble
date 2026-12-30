//! The host's events on a [`ThresholdWorld`] in its scene's terms (stress-layout
//! `host_events`; the world made with them: `ThresholdWorld::with_impactors_host`): chunks
//! removed, supports turned off or on, persistent per-chunk loads, and the host-side pieces a
//! scene's scheduled events need (the scene's loads at a time, the replacement loads of a
//! removal from the current bonds' equilibrium, the load path's state settled under the
//! loads). Forward only: each change is made before the step that sees it.

use crate::threshold::ThresholdWorld;
use stress_gpu::fracture::{ChunkLoad, Removal, INFO_SUPPORT};
use stress_gpu::gpu::Gpu;
use stress_ref::load_path::Dof;
use stress_ref::math::Vec3;

impl ThresholdWorld {
    /// The fracture's chunk index of a scene chunk (structure `s`, its chunk `c`).
    pub fn global_chunk(&self, s: usize, c: usize) -> Option<u32> {
        self.chunk_of.iter().position(|&x| x == (s, c)).map(|k| k as u32)
    }

    /// Remove `chunks` (fracture chunk indices) with the next frame: their bonds broken, their
    /// bodies parked after the split. Their mass leaves the simulation (the returned
    /// [`Removal`]).
    pub fn remove_chunks(&mut self, chunks: &[u32]) -> Result<Removal, String> {
        self.fracture.remove_chunks(chunks)
    }

    /// Each `(chunk, supported)` with the next frame (`GpuFracture::set_supports`); the
    /// mirror tables keep the new bits (the host's equilibrium reads them).
    pub fn set_supports(&mut self, gpu: &Gpu, changes: &[(u32, bool)]) -> Result<(), String> {
        self.fracture.set_supports(gpu, changes)?;
        for &(k, on) in changes {
            let w = &mut self.tables.info[k as usize];
            *w = if on { *w | INFO_SUPPORT } else { *w & !INFO_SUPPORT };
        }
        Ok(())
    }

    /// The persistent per-chunk loads (`GpuFracture::set_chunk_loads`).
    pub fn set_chunk_loads(&mut self, gpu: &Gpu, loads: &[ChunkLoad]) -> Result<(), String> {
        self.fracture.set_chunk_loads(gpu, loads)
    }

    /// The scene's scripted loads at `t` (`stress_ref::world::World::scene_loads_at` on a
    /// world of the scene as it starts: point forces as given, a pressure over each face's
    /// exposed area at the start) as the fracture's chunk loads. A blast load is an error
    /// (the fracture world takes no pressure pulse).
    pub fn scene_chunk_loads(&self, reference: &mut stress_ref::world::World, t: f64) -> Result<Vec<ChunkLoad>, String> {
        if self.scene.loads.iter().any(|l| matches!(l, stress_ref::scene::LoadDesc::Blast { .. })) {
            return Err(format!("{}: a blast load; the fracture world's host loads are static forces", self.scene.name));
        }
        let l = reference.scene_loads_at(t);
        let mut out = Vec::new();
        for (k, &(s, c)) in self.chunk_of.iter().enumerate() {
            let (f, m) = (l.force[s][c], l.torque[s][c]);
            if f == Vec3::ZERO && m == Vec3::ZERO {
                continue;
            }
            out.push(ChunkLoad { chunk: k as u32, force: f32s(f), moment: f32s(m) });
        }
        Ok(out)
    }

    /// The load path's state settled under gravity and `loads` (f64, solved to 1e-9 or 20000
    /// iterations, as its warm start at set-up is under gravity alone), written before the
    /// next frame: a scene's standing loads start in equilibrium, as its weight does.
    pub fn settle_load_path(&self, gpu: &Gpu, loads: &[ChunkLoad]) -> Result<(), String> {
        if self.fracture.models().0 != 1 {
            return Ok(());
        }
        let net = self.load_path_network();
        let f = net.relieve(&self.chunk_dofs(&net, loads));
        let fixed = net.fixed();
        let alive = vec![true; net.bonds.len()];
        let mut x = vec![[0.0; 6]; net.chunks.len()];
        net.solve(&f, &fixed, &alive, &mut x, 1e-9, 20_000);
        let lp_chunk = stress_gpu::fracture::LP_CHUNK_WORDS as u64;
        for (k, d) in x.iter().enumerate() {
            let rec = [[d[0] as f32, d[1] as f32, d[2] as f32, 0.0], [d[3] as f32, d[4] as f32, d[5] as f32, 0.0]];
            // (Its third copy: at rest, whichever way its body is swept.)
            for copy in 0..3 {
                gpu.write_buffer(&self.fracture.lp, 16 * (lp_chunk * k as u64 + 2 * copy), bytemuck::cast_slice(&rec));
            }
        }
        Ok(())
    }

    /// Gravity and `loads` per chunk of `net` (force; moment about the chunk's centre).
    fn chunk_dofs(&self, net: &stress_ref::load_path::Network, loads: &[ChunkLoad]) -> Vec<Dof> {
        let g = Vec3::new(self.tables.gravity[0] as f64, self.tables.gravity[1] as f64, self.tables.gravity[2] as f64);
        let mut f: Vec<Dof> = net.chunks.iter().map(|c| [g.x * c.mass, g.y * c.mass, g.z * c.mass, 0.0, 0.0, 0.0]).collect();
        for l in loads {
            for a in 0..3 {
                f[l.chunk as usize][a] += l.force[a] as f64;
                f[l.chunk as usize][3 + a] += l.moment[a] as f64;
            }
        }
        f
    }

    /// The replacement loads of a removal (the reference's alternate-path procedure,
    /// stress-ref `ReferenceSolver::remove_chunks` / `remove_supports`): each kept chunk's
    /// load from the bonds to the `removed` chunks, and each of `unsupported`'s support
    /// reaction, in the linear-elastic equilibrium of the structure as it stands (the bonds
    /// intact now, the bodies as they are, the supports before the change) under gravity and
    /// `loads`, solved on the host by the load path's f64 twin (`stress_ref::load_path`,
    /// conjugate gradients to 1e-10 or 20000 iterations). Not the reference's own forces: the
    /// GPU world's structure in equilibrium, the same for every model. One read of the bonds
    /// and bodies (it waits for the GPU).
    pub fn replacement_loads(&self, gpu: &Gpu, removed: &[u32], unsupported: &[u32], loads: &[ChunkLoad]) -> Vec<ChunkLoad> {
        let mut net = self.load_path_network();
        let bodies = self.fracture.chunk_bodies(gpu);
        for (k, c) in net.chunks.iter_mut().enumerate() {
            c.body = bodies[k] as usize;
        }
        let alive = self.fracture.bonds_intact(gpu);
        let f = net.relieve(&self.chunk_dofs(&net, loads));
        let fixed = net.fixed();
        let mut x = vec![[0.0; 6]; net.chunks.len()];
        net.solve(&f, &fixed, &alive, &mut x, 1e-10, 20_000);
        let gone: std::collections::HashSet<u32> = removed.iter().copied().collect();
        let mut out: std::collections::BTreeMap<u32, ([f64; 3], [f64; 3])> = Default::default();
        let mut add = |k: u32, d: Dof| {
            let e = out.entry(k).or_insert(([0.0; 3], [0.0; 3]));
            for a in 0..3 {
                e.0[a] += d[a];
                e.1[a] += d[3 + a];
            }
        };
        for (i, b) in net.bonds.iter().enumerate() {
            if !alive[i] {
                continue;
            }
            let (ra, rb) = (gone.contains(&(b.a as u32)), gone.contains(&(b.b as u32)));
            if ra == rb {
                continue;
            }
            let kept = if ra { b.b } else { b.a };
            add(kept as u32, net.chunk_load(i, kept, &net.force(i, &x)));
        }
        if !unsupported.is_empty() {
            // A fixed chunk's reaction balances its loads and its bonds' (minus the residual).
            let r = net.residual(&f, &x, &alive);
            for &k in unsupported {
                if fixed[k as usize] {
                    add(k, r[k as usize].map(|v| -v));
                }
            }
        }
        out.into_iter().map(|(k, (f, m))| ChunkLoad { chunk: k, force: f.map(|v| v as f32), moment: m.map(|v| v as f32) }).collect()
    }
}

fn f32s(v: Vec3) -> [f32; 3] {
    [v.x as f32, v.y as f32, v.z as f32]
}

/// A scene's scheduled events and loads, applied to a fracture world as the reference applies
/// them (`stress_ref::world::World::process_events`, `apply_scripted_loads`), by the host
/// between frames, forward only:
///
/// - each event before the frame whose step is the first at or after its time is the
///   frame before it: the event's removal is made after that frame's verdicts and split, so
///   the step starting at the event's time is the first without the chunk or support;
/// - `RemoveChunks`: the chunks removed (their mass leaves); `RemoveSupports`: their support
///   bits off. With a duration, the reference's replacement loads ramp to zero over it
///   (factor `1 - (t - start) / duration`, stress-ref `ReplacementLoad::factor`), their size
///   from [`ThresholdWorld::replacement_loads`] at the event; with none, no replacement (as
///   the reference: its factor is 0);
/// - the scene's loads (`scene_chunk_loads`) every frame: at the start, then again whenever
///   a time function or a ramp changes them; a removed chunk's load dropped. The load
///   path's state settled under them at the start.
///
/// Not supported (an error, never a silent change): a blast load, a removal of chunks with
/// child chunks (the reference removes their descendants too).
pub struct SceneEvents {
    events: Vec<Event>,
    reference: stress_ref::world::World,
    constant: bool,
    base: Vec<ChunkLoad>,
    ramps: Vec<(ChunkLoad, f64, f64)>,
    removed: std::collections::HashSet<u32>,
    written: Option<Vec<ChunkLoad>>,
    /// What was done, frame by frame (for the bench's line).
    pub log: Vec<serde_json::Value>,
    /// Every call made, before which frame (for a portable world's `world.host_calls`).
    pub calls: Vec<HostCall>,
    frame: usize,
}

/// A host call [`SceneEvents`] made, before frame `frame`.
#[derive(Clone, Debug, PartialEq)]
pub enum HostCall {
    Remove { frame: usize, chunks: Vec<u32> },
    Supports { frame: usize, changes: Vec<(u32, bool)> },
    Loads { frame: usize, loads: Vec<ChunkLoad> },
}

struct Event {
    time: f64,
    duration: f64,
    support: bool,
    chunks: Vec<u32>,
    fired: bool,
}

impl SceneEvents {
    /// The scene's events and loads in the world's chunk numbering.
    pub fn new(w: &ThresholdWorld) -> Result<SceneEvents, String> {
        use stress_ref::scene::{EventDesc, TimeFunction};
        let scene = &w.scene;
        let mut events = Vec::new();
        for e in &scene.events {
            let (time, duration, body, selector, support) = match e {
                EventDesc::RemoveChunks { time, duration, body, chunks } => (*time, *duration, body, chunks, false),
                EventDesc::RemoveSupports { time, duration, body, chunks } => (*time, *duration, body, chunks, true),
            };
            let s = scene.bodies.iter().position(|b| &b.name == body).ok_or_else(|| format!("{}: an event on no body {body}", scene.name))?;
            let picked = selector.select(&scene.bodies[s]);
            if !support && scene.bodies[s].chunks.iter().any(|c| c.parent.is_some()) {
                return Err(format!("{}: a removal in a structure of chunk levels (its descendants would go too)", scene.name));
            }
            let chunks = picked.iter().map(|&c| w.global_chunk(s, c).ok_or_else(|| format!("{}: chunk {s}/{c} not in the world", scene.name))).collect::<Result<Vec<_>, _>>()?;
            events.push(Event { time, duration, support, chunks, fired: false });
        }
        let constant = scene.loads.iter().all(|l| match l {
            stress_ref::scene::LoadDesc::PointForce { magnitude, .. } => matches!(magnitude, TimeFunction::Constant { .. }),
            stress_ref::scene::LoadDesc::Pressure { pressure, .. } => matches!(pressure, TimeFunction::Constant { .. }),
            stress_ref::scene::LoadDesc::Blast { .. } => false,
        });
        let mut reference = stress_ref::world::World::new(scene);
        let base = w.scene_chunk_loads(&mut reference, 0.0)?;
        Ok(SceneEvents { events, reference, constant, base, ramps: Vec::new(), removed: Default::default(), written: None, log: Vec::new(), calls: Vec::new(), frame: 0 })
    }

    /// The scene's loads at the start.
    pub fn base_loads(&self) -> Vec<ChunkLoad> {
        self.base.clone()
    }

    /// The chunks removed so far.
    pub fn removed(&self) -> &std::collections::HashSet<u32> {
        &self.removed
    }

    /// Before the first frame: the scene's loads written and the load path settled under them.
    pub fn start(&mut self, gpu: &Gpu, w: &mut ThresholdWorld) -> Result<(), String> {
        w.settle_load_path(gpu, &self.base)?;
        self.write_loads(gpu, w, 0.0)
    }

    /// Before frame `f` (its step from `f dt`): the events due by the next frame's step, and
    /// the loads at the next step's start.
    pub fn before_frame(&mut self, gpu: &Gpu, w: &mut ThresholdWorld, f: usize) -> Result<(), String> {
        self.frame = f;
        let dt = w.frame_dt;
        let next = (f + 1) as f64 * dt;
        for i in 0..self.events.len() {
            if self.events[i].fired || next + 1e-12 < self.events[i].time {
                continue;
            }
            self.events[i].fired = true;
            let (support, duration, chunks) = (self.events[i].support, self.events[i].duration, self.events[i].chunks.clone());
            let loads = self.current(next);
            if duration > 0.0 {
                let (removed, unsupported): (&[u32], &[u32]) = if support { (&[], &chunks) } else { (&chunks, &[]) };
                for l in w.replacement_loads(gpu, removed, unsupported, &loads) {
                    self.ramps.push((l, next, duration));
                }
            }
            if support {
                let changes: Vec<(u32, bool)> = chunks.iter().map(|&k| (k, false)).collect();
                w.set_supports(gpu, &changes)?;
                self.calls.push(HostCall::Supports { frame: f, changes });
                self.log.push(serde_json::json!({"frame": f, "time": next, "supports_off": chunks, "ramp_s": duration}));
            } else {
                let r = w.remove_chunks(&chunks)?;
                self.calls.push(HostCall::Remove { frame: f, chunks: chunks.clone() });
                self.removed.extend(r.chunks.iter().copied());
                self.log.push(serde_json::json!({"frame": f, "time": next, "removed": r.chunks, "removed_mass": r.mass, "bonds_cut": r.bonds.len(), "ramp_s": duration}));
            }
        }
        self.write_loads(gpu, w, next)
    }

    /// The loads at `t`: the scene's (re-evaluated when a time function moves them) and the
    /// ramps, a removed chunk's dropped, summed per chunk.
    fn current(&mut self, t: f64) -> Vec<ChunkLoad> {
        let base = if self.constant { self.base.clone() } else { self.reference_loads(t) };
        let mut sum: std::collections::BTreeMap<u32, ChunkLoad> = Default::default();
        let ramped = self.ramps.iter().map(|(l, start, d)| {
            let factor = (1.0 - (t - start) / d).clamp(0.0, 1.0) as f32;
            ChunkLoad { chunk: l.chunk, force: l.force.map(|v| v * factor), moment: l.moment.map(|v| v * factor) }
        });
        for l in base.into_iter().chain(ramped) {
            if self.removed.contains(&l.chunk) {
                continue;
            }
            let e = sum.entry(l.chunk).or_insert(ChunkLoad { chunk: l.chunk, ..Default::default() });
            for a in 0..3 {
                e.force[a] += l.force[a];
                e.moment[a] += l.moment[a];
            }
        }
        sum.into_values().filter(|l| l.force != [0.0; 3] || l.moment != [0.0; 3]).collect()
    }

    fn reference_loads(&mut self, t: f64) -> Vec<ChunkLoad> {
        let l = self.reference.scene_loads_at(t);
        let mut out = Vec::new();
        let mut k = 0u32;
        for s in 0..l.force.len() {
            for c in 0..l.force[s].len() {
                let (f, m) = (l.force[s][c], l.torque[s][c]);
                if f != Vec3::ZERO || m != Vec3::ZERO {
                    out.push(ChunkLoad { chunk: k, force: f32s(f), moment: f32s(m) });
                }
                k += 1;
            }
        }
        out
    }

    fn write_loads(&mut self, gpu: &Gpu, w: &mut ThresholdWorld, t: f64) -> Result<(), String> {
        let loads = self.current(t);
        if self.written.as_ref() != Some(&loads) {
            w.set_chunk_loads(gpu, &loads)?;
            self.calls.push(HostCall::Loads { frame: self.frame, loads: loads.clone() });
            self.written = Some(loads);
        }
        Ok(())
    }
}
