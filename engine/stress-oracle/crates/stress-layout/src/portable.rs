//! A portable fracture world: one moment of a fracture world as named byte blobs, so a host
//! with no scene, no assets and no GPU API of the host that saved it can step it on
//! (engine-cuda's `fracture_replay`, written on the Mac by stress-rubble's
//! `fracture_fixture`; engine/docs/world-on-cuda.md C6). The set-ups' buffers are kept as
//! specs ([`BufferSpec`]: the helper's size and kind, the saving host's contents at the
//! moment), the uniforms' host records as their bytes.
//!
//! File: [`MAGIC`], [`VERSION`] (u32 LE), the note (u32 length, UTF-8), the blob count
//! (u32), then per blob its name (u32 length, UTF-8) and its bytes (u64 length).

use crate::fracture::{CrushParams, Events, FractureParams, Layout};
use crate::fracture_setup::{BufferSpec, Init, Kind, Setup};

pub const MAGIC: &[u8; 8] = b"RUBBLEFX";
/// Raised with every change of what the buffers hold: an older file is refused.
pub const VERSION: u32 = 3;

/// Named blobs, in order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Portable {
    pub note: String,
    pub blobs: Vec<(String, Vec<u8>)>,
}

fn take<'a>(bytes: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let out = bytes.get(*at..*at + n).ok_or("the file ends early")?;
    *at += n;
    Ok(out)
}

fn u32_at(bytes: &[u8], at: &mut usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(take(bytes, at, 4)?.try_into().unwrap()))
}

impl Portable {
    pub fn put(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        let name = name.into();
        assert!(self.get(&name).is_none(), "blob {name} twice");
        self.blobs.push((name, bytes));
    }

    pub fn put_pod<T: bytemuck::Pod>(&mut self, name: impl Into<String>, v: &[T]) {
        self.put(name, bytemuck::cast_slice(v).to_vec());
    }

    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.blobs.iter().find(|b| b.0 == name).map(|b| &b.1[..])
    }

    pub fn blob(&self, name: &str) -> Result<&[u8], String> {
        self.get(name).ok_or_else(|| format!("portable fracture world: no blob {name}"))
    }

    /// The blob's records (any alignment); an error unless it is whole records.
    pub fn pods<T: bytemuck::Pod>(&self, name: &str) -> Result<Vec<T>, String> {
        let b = self.blob(name)?;
        let size = std::mem::size_of::<T>();
        if b.len() % size != 0 {
            return Err(format!("blob {name}: {} bytes, not whole {size}-byte records", b.len()));
        }
        Ok(b.chunks_exact(size).map(bytemuck::pod_read_unaligned).collect())
    }

    pub fn pod<T: bytemuck::Pod>(&self, name: &str) -> Result<T, String> {
        let v = self.pods::<T>(name)?;
        if v.len() != 1 {
            return Err(format!("blob {name}: {} records, one expected", v.len()));
        }
        Ok(v[0])
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(self.note.len() as u32).to_le_bytes());
        out.extend_from_slice(self.note.as_bytes());
        out.extend_from_slice(&(self.blobs.len() as u32).to_le_bytes());
        for (name, bytes) in &self.blobs {
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Portable, String> {
        if bytes.len() < 12 || &bytes[..8] != MAGIC {
            return Err("not a portable fracture world (no RUBBLEFX magic)".into());
        }
        let mut at = 8;
        let version = u32_at(bytes, &mut at)?;
        if version != VERSION {
            return Err(format!("portable fracture world version {version} (this build reads {VERSION})"));
        }
        let text = |b: &[u8]| String::from_utf8(b.to_vec()).map_err(|e| format!("not UTF-8: {e}"));
        let n = u32_at(bytes, &mut at)? as usize;
        let note = text(take(bytes, &mut at, n)?)?;
        let count = u32_at(bytes, &mut at)?;
        let mut blobs = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let n = u32_at(bytes, &mut at)? as usize;
            let name = text(take(bytes, &mut at, n)?)?;
            let len = u64::from_le_bytes(take(bytes, &mut at, 8)?.try_into().unwrap()) as usize;
            blobs.push((name, take(bytes, &mut at, len)?.to_vec()));
        }
        if at != bytes.len() {
            return Err(format!("{} bytes past the last blob", bytes.len() - at));
        }
        Ok(Portable { note, blobs })
    }

    /// `specs` under `prefix` (`{prefix}.{i}` per spec, [`spec_bytes`]); `index` numbers each
    /// buffer id (its position in the set-up's `ALL`).
    pub fn put_specs<B: Copy>(&mut self, prefix: &str, specs: &[BufferSpec<B>], index: impl Fn(B) -> usize) {
        self.put_pod(format!("{prefix}.count"), &[specs.len() as u32]);
        for s in specs {
            self.put(format!("{prefix}.{}", index(s.buf)), spec_bytes(s));
        }
    }

    /// The specs [`Self::put_specs`] wrote, in `all` order (each id's label `label`).
    pub fn specs<B: Copy>(&self, prefix: &str, all: &[B], label: &'static str) -> Result<Vec<BufferSpec<B>>, String> {
        let n = self.pod::<u32>(&format!("{prefix}.count"))? as usize;
        if n != all.len() {
            return Err(format!("{prefix}: {n} buffers, this build has {}", all.len()));
        }
        all.iter().enumerate().map(|(i, &b)| spec_from_bytes(b, label, self.blob(&format!("{prefix}.{i}"))?)).collect()
    }

    /// The specs [`Self::put_specs`] wrote for some of `all` (a set-up that makes only
    /// some of its buffers), in `all` order.
    pub fn specs_present<B: Copy>(&self, prefix: &str, all: &[B], label: &'static str) -> Result<Vec<BufferSpec<B>>, String> {
        let n = self.pod::<u32>(&format!("{prefix}.count"))? as usize;
        let out: Vec<BufferSpec<B>> = all.iter().enumerate().filter_map(|(i, &b)| self.get(&format!("{prefix}.{i}")).map(|bytes| spec_from_bytes(b, label, bytes))).collect::<Result<_, _>>()?;
        if out.len() != n {
            return Err(format!("{prefix}: {n} buffers written, {} read", out.len()));
        }
        Ok(out)
    }

    /// A fracture's set-up (its layout, uniforms' records, kernels' switches and buffers).
    pub fn put_setup(&mut self, prefix: &str, s: &Setup) {
        let l = &s.layout;
        // The ninth word (the host's events) only when on: a world without them saves as before.
        let mut words = vec![l.n, l.e, l.b, l.events.broken, l.events.moved, l.events.frames, s.crush_on as u32, s.models_on as u32];
        if s.host_on {
            words.push(1);
        }
        self.put_pod(format!("{prefix}.layout"), &words);
        self.put_pod(format!("{prefix}.params"), std::slice::from_ref(&s.params));
        self.put_pod(format!("{prefix}.crush"), std::slice::from_ref(&s.crush));
        let all = crate::fracture_setup::Buffer::ALL;
        self.put_specs(&format!("{prefix}.buffers"), &s.buffers, |b| all.iter().position(|&a| a == b).expect("a fracture buffer"));
    }

    pub fn setup(&self, prefix: &str) -> Result<Setup, String> {
        let w = self.pods::<u32>(&format!("{prefix}.layout"))?;
        if w.len() != 8 && w.len() != 9 {
            return Err(format!("{prefix}.layout: {} words", w.len()));
        }
        let layout = Layout { n: w[0], e: w[1], b: w[2], events: Events { broken: w[3], moved: w[4], frames: w[5] } };
        let params: FractureParams = self.pod(&format!("{prefix}.params"))?;
        let crush: CrushParams = self.pod(&format!("{prefix}.crush"))?;
        let host_on = w.get(8).is_some_and(|&x| x != 0);
        let buffers = self.specs(&format!("{prefix}.buffers"), &crate::fracture_setup::Buffer::ALL, "fracture (portable)")?;
        Ok(Setup { layout, params, crush, crush_on: w[6] != 0, models_on: w[7] != 0, window_on: params.sw_steps != 0, host_on, buffers })
    }
}

/// The blobs of a fracture world at one moment (stress-rubble `ThresholdWorld`), by name:
/// what the saving host writes and a replaying host reads.
pub mod world {
    /// The rigid scene (`engine_exec::world_portable::RigidHeader` as JSON, then its blobs,
    /// each `rigid.{name}`), and the engine's parameters of each frame (`AvbdParams`).
    pub const RIGID_HEADER: &str = "rigid.header.json";
    pub const RIGID: [&str; 6] = ["bodies", "bodies_previous", "colliders", "hulls", "joints", "materials"];
    pub const FRAME_PARAMS: &str = "rigid.frame_params";
    /// The fracture's set-up ([`super::Portable::put_setup`]), the log's and the ingest's
    /// buffers ([`super::Portable::put_specs`]) and the ingest's dims (4 words).
    pub const FRACTURE: &str = "fracture";
    pub const LOG: &str = "log";
    pub const INGEST: &str = "ingest";
    pub const INGEST_DIMS: &str = "ingest.dims";
    /// The stress solver in the fracture's frame (`blast_gpu`), when the world has it: its
    /// buffers ([`super::Portable::put_specs`] by `blast_setup::Buffer::ALL`, those it
    /// makes), its frame's parameters cold and warm (`blast_setup::Params`, two), and
    /// [`SolverRecord`].
    pub const SOLVER: &str = "solver";
    pub const SOLVER_PARAMS: &str = "solver.params";
    pub const SOLVER_RECORD: &str = "solver.record";

    /// What the solver's frame list depends on (`plan::solver::Opts`, without the view).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct SolverRecord {
        pub nodes: u32,
        pub bonds: u32,
        pub native: u32,
        pub iterations: u32,
        pub virial: u32,
    }

    impl SolverRecord {
        /// `wide`: whether an island can ever be wide (`blast_islands`, from the world's
        /// solver buffers and parameters: [`Self::opts_of`]).
        pub fn opts(&self, wide: bool) -> crate::plan::solver::Opts {
            crate::plan::solver::Opts { nodes: self.nodes as u64, bonds: self.bonds as u64, native: self.native != 0, iterations: self.iterations, virial: self.virial != 0, stress_view: false, wide }
        }

        /// [`Self::opts`] with the wide path decided from the world's solver buffers (their
        /// node and bond records) and its frame's parameters (`wide_min`, the same cold and warm).
        pub fn opts_of(&self, specs: &[crate::fracture_setup::BufferSpec<crate::blast_setup::Buffer>], params: &[crate::blast_setup::Params; 2]) -> Result<crate::plan::solver::Opts, String> {
            if params[0].wide_min != params[1].wide_min {
                return Err(format!("the stress solver's wide_min: {} cold, {} warm", params[0].wide_min, params[1].wide_min));
            }
            let largest = crate::blast_islands::largest_island_of_specs(specs)?;
            Ok(self.opts(crate::blast_islands::wide_reachable(largest, params[0].wide_min)))
        }
    }

    /// [`Record`], and the rigid plan's phase the in-step contact fracture runs at (UTF-8).
    pub const RECORD: &str = "world";
    pub const PHASE: &str = "world.phase";

    /// The world's own settings.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct Record {
        /// A frame's (one engine step's) seconds: the ingest's substep.
        pub frame_dt: f64,
        /// The in-step contact fracture's sweeps (0: none).
        pub contact_sweeps: u32,
        /// The engine's planning hints (`set_plan_hints`): contacts, colours.
        pub plan_contacts: u32,
        pub plan_colors: u32,
        /// The frames the saving host ran past the moment (its trace's), for the record.
        pub frames: u32,
    }

    /// How the frames are driven past the defaults ([`Drive`]; absent: [`Drive::default`]),
    /// and the host's breaks the frames take ([`HostBreak`]s; absent: none).
    pub const DRIVE: &str = "world.drive";
    pub const HOST_BREAKS: &str = "world.host_breaks";

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct Drive {
        /// 1: each frame's ingest merge and fracture frame behind the quiet gate (engine-world
        /// `World`'s path, `GpuFracture::encode_frame_merged` with one substep and no own
        /// rows); 0: the merge, then the frame (`ThresholdWorld::step_frame`'s default).
        pub gated: u32,
        pub pad: [u32; 3],
    }

    /// A bond the host breaks before frame `frame` (`break_bonds_sparse`: the frame's
    /// `fr_host_breaks`), frames counted from the moment.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct HostBreak {
        pub frame: u32,
        pub bond: u32,
    }

    /// The host's breaks before frame `frame`, in the order they were written.
    pub fn breaks_before(breaks: &[HostBreak], frame: u32) -> Vec<u32> {
        breaks.iter().filter(|b| b.frame == frame).map(|b| b.bond).collect()
    }

    /// The host's events the frames take (`crate::host_events`; absent: none), [`HostCall`]s.
    pub const HOST_CALLS: &str = "world.host_calls";

    /// A host event before frame `frame` (frames counted from the moment): `kind`
    /// [`HostCall::REMOVE`] (the chunk removed), [`HostCall::SUPPORT_OFF`] /
    /// [`HostCall::SUPPORT_ON`] (its support bit), [`HostCall::LOAD`] (its load, one record per
    /// loaded chunk of a frame that sets them), [`HostCall::LOADS`] (that frame sets the loads:
    /// its `LOAD` records are all of them, none for no loads).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
    pub struct HostCall {
        pub frame: u32,
        pub kind: u32,
        pub chunk: u32,
        pub pad: u32,
        pub force: [f32; 4],
        pub moment: [f32; 4],
    }

    impl HostCall {
        pub const REMOVE: u32 = 0;
        pub const SUPPORT_OFF: u32 = 1;
        pub const SUPPORT_ON: u32 = 2;
        pub const LOAD: u32 = 3;
        pub const LOADS: u32 = 4;
    }

    /// The host's events of frame `frame`: the chunks removed, the support changes, and the
    /// loads when the frame sets them, each as the calls take them.
    pub type FrameCalls = (Vec<u32>, Vec<(u32, bool)>, Option<Vec<crate::host_events::ChunkLoad>>);

    pub fn calls_before(calls: &[HostCall], frame: u32) -> FrameCalls {
        let mine: Vec<&HostCall> = calls.iter().filter(|c| c.frame == frame).collect();
        let removed = mine.iter().filter(|c| c.kind == HostCall::REMOVE).map(|c| c.chunk).collect();
        let supports = mine.iter().filter(|c| c.kind == HostCall::SUPPORT_OFF || c.kind == HostCall::SUPPORT_ON).map(|c| (c.chunk, c.kind == HostCall::SUPPORT_ON)).collect();
        let loads = mine.iter().any(|c| c.kind == HostCall::LOADS).then(|| {
            mine.iter()
                .filter(|c| c.kind == HostCall::LOAD)
                .map(|c| crate::host_events::ChunkLoad { chunk: c.chunk, force: [c.force[0], c.force[1], c.force[2]], moment: [c.moment[0], c.moment[1], c.moment[2]] })
                .collect()
        });
        (removed, supports, loads)
    }
}

/// A spec's size (u64), kind (u32), whether it has bytes (u32), then its bytes.
pub fn spec_bytes<B>(s: &BufferSpec<B>) -> Vec<u8> {
    let kind = match s.kind {
        Kind::Uniform => 0u32,
        Kind::Storage => 1,
        Kind::Indirect => 2,
        Kind::IndirectStorage => 3,
    };
    let mut out = Vec::new();
    out.extend_from_slice(&s.size.to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    match &s.init {
        Init::Zeroed => out.extend_from_slice(&0u32.to_le_bytes()),
        Init::Bytes(b) => {
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(b);
        }
    }
    out
}

pub fn spec_from_bytes<B>(buf: B, label: &'static str, b: &[u8]) -> Result<BufferSpec<B>, String> {
    if b.len() < 16 {
        return Err("a buffer spec of fewer than 16 bytes".into());
    }
    let size = u64::from_le_bytes(b[..8].try_into().unwrap());
    let kind = match u32::from_le_bytes(b[8..12].try_into().unwrap()) {
        0 => Kind::Uniform,
        1 => Kind::Storage,
        2 => Kind::Indirect,
        3 => Kind::IndirectStorage,
        k => return Err(format!("buffer kind {k}")),
    };
    let init = match u32::from_le_bytes(b[12..16].try_into().unwrap()) {
        0 => Init::Zeroed,
        _ => Init::Bytes(b[16..].to_vec()),
    };
    if let Init::Bytes(bytes) = &init {
        if bytes.len() as u64 > size {
            return Err(format!("{} bytes of contents for a buffer of {size}", bytes.len()));
        }
    }
    Ok(BufferSpec { buf, label, size, kind, init })
}

/// FNV-1a over `words`' bytes (the fracture replays' state hashes, on every host).
pub fn fnv1a(h: u64, words: &[u32]) -> u64 {
    let mut h = h;
    for w in words {
        for x in w.to_le_bytes() {
            h = (h ^ x as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// The FNV-1a offset basis.
pub const FNV_START: u64 = 0xcbf29ce484222325;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fracture::{Capacity, FractureTables};

    /// A set-up through the file and back is the same set-up; a truncated file is refused.
    #[test]
    fn a_setup_round_trips() {
        let t = FractureTables {
            chunks: vec![[[0.0, 0.0, 0.0, 1.0], [0.1, 0.1, 0.1, 0.0], [0.0, 0.0, f32::from_bits(0), f32::from_bits(1)], [3e10, 0.2, 0.1, 0.05]]; 2],
            parts: vec![[[0.0; 4], [0.0, 0.0, 0.0, 1.0]]; 2],
            bonds: vec![[0, 1, 1e4f32.to_bits(), 0.01f32.to_bits()]],
            info: vec![0, 0],
            chunk_body: vec![0, 0],
            frames: vec![[[0.0; 4], [0.0, 0.0, 0.0, 1.0]]; 3],
            free: vec![0, 1, 1],
            max_bodies: 4,
            pool_cap: 64,
            dt: 1.0 / 60.0,
            ..Default::default()
        };
        let room = Capacity { chunks: 2, bonds: 1, parts: 2, events: Events::default() };
        let s = crate::fracture_setup::setup(&t, room).expect("set up");
        let mut p = Portable { note: "test".into(), ..Default::default() };
        p.put_setup("fracture", &s);
        p.put_pod("extra", &[7u32, 8]);
        let back = Portable::from_bytes(&p.to_bytes()).expect("reads back");
        assert_eq!(back, p);
        let s2 = back.setup("fracture").expect("the set-up");
        assert_eq!(bytemuck::bytes_of(&s2.params), bytemuck::bytes_of(&s.params));
        assert_eq!(bytemuck::bytes_of(&s2.crush), bytemuck::bytes_of(&s.crush));
        assert_eq!((s2.layout.n, s2.layout.e, s2.layout.b), (s.layout.n, s.layout.e, s.layout.b));
        assert_eq!(s2.buffers.len(), s.buffers.len());
        for (a, b) in s2.buffers.iter().zip(&s.buffers) {
            assert_eq!((a.buf, a.size, a.kind, &a.init), (b.buf, b.size, b.kind, &b.init));
        }
        assert_eq!(back.pods::<u32>("extra").unwrap(), vec![7, 8]);
        let bytes = p.to_bytes();
        assert!(Portable::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    }
}
