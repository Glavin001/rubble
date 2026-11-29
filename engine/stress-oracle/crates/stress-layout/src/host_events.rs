//! The host's events on the fracture world, opt-in (`FractureTables::host`): what a host
//! changes in a structure at run time, forward only, as data both hosts write the same way
//! (engine/docs/world-on-cuda.md C6; the design note
//! engine/stress-oracle/findings/lost-support-in-the-fracture-world.md).
//!
//! - **Remove chunks** ([`HostState::remove_chunks`]): every bond touching a removed chunk
//!   breaks in the next frame after its verdicts and before its split (`fr_host_cut`: the
//!   frame judges the structure the step had, the chunk in it), the split leaves the chunk on
//!   a body of its own, and `fr_host_park` then writes that body static at a park position
//!   out of every pair, as crushing parks a crushed chunk; the next step runs without it. **Its mass leaves the simulation**: the pieces
//!   the split leaves carry only the kept chunks' mass, and the parked body is static (as the
//!   reference's `remove_chunks`, which takes the chunk out of its clusters and of contact).
//!   The call returns what left ([`Removal`]: the chunks and their mass); the GPU counts the
//!   chunks it parked (header word [`H_PARKED`]).
//! - **Set supports** ([`HostState::set_supports`]): a chunk's `INFO_SUPPORT` bit written,
//!   and its body marked for the next frame's split (`fr_host_dirty`), which re-decides each
//!   piece from its chunks' bits: a body left with no supported chunk becomes dynamic (it
//!   keeps its pose and its slot), one given a support becomes static.
//! - **Per-chunk loads** ([`HostState::chunk_loads`]): a force and a moment (the stress frame,
//!   world; the moment about the chunk's centre) per chunk, persistent until set again. The
//!   frame's chunk loads take them (`fr_host_loads`, after `fr_loads`: the threshold rule's
//!   load, the stress solver's and the load path's), and so does the rigid step: after the
//!   split each dynamic body's sum of its chunks' loads (64-bit fixed point, so the sum does
//!   not depend on the order of the atomics) is applied as the engine's own `add_force`
//!   applies a force for a step (`v += F dt / m`, `w += I^-1 tau dt`, the body woken;
//!   `fr_host_sum`, `fr_host_apply`), before the next step. Not with the quiet gate (a quiet
//!   frame skips `fr_loads`): an error.
//!
//! Their words are in the fracture's `atom` after the contact patches' room ([`h_base`]; the
//! buffer holds them only with the host's events, so without them nothing changes, not its
//! size): [`H_HEAD`] header words, then the removed chunks' list and the dirty chunks' list
//! (a word per chunk each), then per chunk its load ([`LOAD_WORDS`]), then per body slot its
//! load sums ([`SUM_WORDS`]). No binding of their own: on Metal every kernel of the module
//! binds each of its slots, and the module already binds its device's 29.

use crate::fracture::{Layout, INFO_SUPPORT};
use crate::fracture_setup::{Buffer, Setup};

const ATOM: Buffer = Buffer::Atom;
use crate::fracture_writes::Write;

/// Opt-in: the fracture takes the host's events. Where a removed chunk's body is parked
/// (rubble frame, as `CrushTables`): x = (slot % 1024) step, y, z = (slot / 1024) step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HostTables {
    pub park_y: f32,
    pub park_step: f32,
}

impl Default for HostTables {
    /// Below crushing's park (-1e4) and the spare slots' (y -1e4), so neither meets it.
    fn default() -> Self {
        HostTables { park_y: -2.0e4, park_step: 8.0 }
    }
}

/// The header's words: this frame's removed and dirty counts, whether the loads are on,
/// the park's y and step (f32 bits), the loads' fixed-point scale (f32 bits), the chunks
/// parked in all (the GPU counts), error bits (the GPU's: [`ERROR_LOAD_RANGE`]), this
/// frame's cut bonds' count, the bonds the cuts broke in all (the GPU counts; they are also
/// in the fracture's broken count, as the host's breaks are).
pub const H_HEAD: u32 = 12;
pub const H_REMOVED_COUNT: u32 = 0;
pub const H_DIRTY_COUNT: u32 = 1;
pub const H_LOADS_ON: u32 = 2;
pub const H_PARK_Y: u32 = 3;
pub const H_PARK_STEP: u32 = 4;
pub const H_SCALE: u32 = 5;
pub const H_PARKED: u32 = 6;
pub const H_ERROR: u32 = 7;
pub const H_CUT_COUNT: u32 = 8;
pub const H_CUT_DONE: u32 = 9;
/// Error bit: a load's term was out of the fixed-point sums' range (dropped, reported).
pub const ERROR_LOAD_RANGE: u32 = 1;
/// Words per chunk load: force (3), -, moment (3), -.
pub const LOAD_WORDS: u32 = 8;
/// Words per body slot's sums: force and torque, 64-bit each (lo, hi).
pub const SUM_WORDS: u32 = 12;

/// `set_supports` with the stress solver deciding the bonds: an error (its graph's supports
/// are its nodes' weights, made with it; a support bit changed in the fracture would not
/// reach it).
pub const SOLVER_SUPPORTS: &str = "fracture: set_supports with the stress solver deciding the bonds: its graph's supports are its nodes' weights, fixed when the solver is made, and a run-time change would not reach it";

/// The entry points only the host's events run: built only with them.
pub const HOST_ENTRIES: [&str; 6] = ["fr_host_dirty", "fr_host_loads", "fr_host_cut", "fr_host_park", "fr_host_sum", "fr_host_apply"];

/// Where `atom` keeps each thing (`fracture.slang` `h_*`): after the contact patches' room,
/// which is there with or without crushing when the host's events are on.
pub fn h_base(l: &Layout) -> u32 {
    l.a_cover() + l.cover_words()
}
pub fn h_removed(l: &Layout) -> u32 {
    h_base(l) + H_HEAD
}
pub fn h_dirty(l: &Layout) -> u32 {
    h_removed(l) + l.n
}
pub fn h_loads(l: &Layout) -> u32 {
    h_dirty(l) + l.n
}
pub fn h_sums(l: &Layout) -> u32 {
    h_loads(l) + LOAD_WORDS * l.n
}
/// The removed chunks' bonds to cut this frame (a word per bond at most).
pub fn h_cut(l: &Layout) -> u32 {
    h_sums(l) + SUM_WORDS * l.b
}
/// `atom`'s words with the host's events.
pub fn atom_words(l: &Layout) -> u32 {
    h_cut(l) + l.e
}
fn head(l: &Layout, word: u32) -> u64 {
    4 * (h_base(l) + word) as u64
}

/// A chunk's load: the stress frame (Z up), world axes; the moment about the chunk's centre.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChunkLoad {
    pub chunk: u32,
    pub force: [f32; 3],
    pub moment: [f32; 3],
}

/// What a removal took out of the simulation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Removal {
    /// The chunks removed by this call (not removed before), ascending.
    pub chunks: Vec<u32>,
    /// The bonds touching them, broken with the next frame (some may be broken already).
    pub bonds: Vec<u32>,
    /// Their mass (kg), which leaves the simulation.
    pub mass: f64,
}

/// The frame's host-event dispatches (`plan::frame`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostOpts {
    /// Chunks whose bodies the split re-decides (`fr_host_dirty`).
    pub dirty: u64,
    /// Chunks whose bodies are parked after the split (`fr_host_park`).
    pub removed: u64,
    /// Their bonds, cut after the frame's verdicts (`fr_host_cut`).
    pub cut: u64,
    /// The per-chunk loads are on (`fr_host_loads`, `fr_host_sum`, `fr_host_apply`).
    pub loads: bool,
}

/// The host's mirror of what its events decide, from the fracture's set-up, and the events
/// not yet written.
#[derive(Clone, Debug)]
pub struct HostState {
    /// Each chunk's `info` word as last written.
    info: Vec<u32>,
    /// The bond table (chunk a, chunk b, ...) and each chunk's mass.
    bonds: Vec<[u32; 4]>,
    mass: Vec<f32>,
    /// The largest distance between two chunk centres (structure frame) bounds a load's arm
    /// about its body's centre of mass, for the sums' scale.
    reach: f32,
    removed: Vec<bool>,
    /// This frame's lists, not yet written.
    to_park: Vec<u32>,
    to_dirty: Vec<u32>,
    to_cut: Vec<u32>,
    loads_on: bool,
    /// A table placed or retired since the set-up (`GpuFracture::append`): the mirror no
    /// longer describes it.
    stale: bool,
}

fn words<T: bytemuck::Pod>(s: &Setup, b: Buffer) -> Vec<T> {
    let bytes = s.buffer(b).contents();
    bytes.chunks_exact(std::mem::size_of::<T>()).map(bytemuck::pod_read_unaligned).collect()
}

impl HostState {
    /// The mirror of `s` (its chunks', bonds' and info's contents as set up, or as a portable
    /// world saved them); `None` without the host's events.
    pub fn from_setup(s: &Setup) -> Option<HostState> {
        if !s.host_on {
            return None;
        }
        let used_n = s.params.chunk_used as usize;
        let chunks: Vec<[f32; 4]> = words(s, Buffer::Chunks);
        let mass: Vec<f32> = (0..used_n).map(|k| chunks[4 * k][3]).collect();
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for k in 0..used_n {
            for a in 0..3 {
                lo[a] = lo[a].min(chunks[4 * k][a]);
                hi[a] = hi[a].max(chunks[4 * k][a]);
            }
        }
        let reach = if used_n == 0 { 0.0 } else { ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() };
        let mut info: Vec<u32> = words(s, Buffer::Info);
        info.truncate(s.layout.n as usize);
        let mut bonds: Vec<[u32; 4]> = words(s, Buffer::Bonds);
        bonds.truncate(s.params.bond_used as usize);
        // The loads as the set-up's (or a saved world's) header has them.
        let atom: Vec<u32> = words(s, Buffer::Atom);
        let loads_on = atom.get((h_base(&s.layout) + H_LOADS_ON) as usize).is_some_and(|&w| w != 0);
        Some(HostState { info, bonds, mass, reach, removed: vec![false; s.layout.n as usize], to_park: Vec::new(), to_dirty: Vec::new(), to_cut: Vec::new(), loads_on, stale: false })
    }

    /// The tables changed under the mirror (a placement or retirement): later events are an
    /// error until a mirror is made again.
    pub fn mark_stale(&mut self) {
        self.stale = true;
    }

    fn check(&self, chunks: impl Iterator<Item = u32>) -> Result<(), String> {
        if self.stale {
            return Err("fracture: the host's events after a table was placed or retired are not supported (their mirror is the set-up's)".into());
        }
        for k in chunks {
            if k as usize >= self.mass.len() {
                return Err(format!("fracture: chunk {k}; {} in use", self.mass.len()));
            }
        }
        Ok(())
    }

    /// Remove `chunks` with the next frame: the bonds touching them for `fr_host_cut`, the
    /// chunks for `fr_host_park`. A chunk removed before is skipped. Their mass leaves the
    /// simulation.
    pub fn remove_chunks(&mut self, chunks: &[u32]) -> Result<Removal, String> {
        self.check(chunks.iter().copied())?;
        let mut new: Vec<u32> = chunks.iter().copied().filter(|&k| !self.removed[k as usize]).collect();
        new.sort_unstable();
        new.dedup();
        let mut gone = vec![false; self.mass.len()];
        for &k in &new {
            gone[k as usize] = true;
            self.removed[k as usize] = true;
        }
        let bonds: Vec<u32> = self.bonds.iter().enumerate().filter(|(_, b)| gone[b[0] as usize] || gone[b[1] as usize]).map(|(i, _)| i as u32).collect();
        let mass = new.iter().map(|&k| self.mass[k as usize] as f64).sum();
        self.to_park.extend_from_slice(&new);
        self.to_cut.extend_from_slice(&bonds);
        Ok(Removal { chunks: new, bonds, mass })
    }

    /// Whether chunk `k` was removed.
    pub fn is_removed(&self, k: u32) -> bool {
        self.removed.get(k as usize).copied().unwrap_or(false)
    }

    /// Each `(chunk, supported)`: its support bit written (the `info` word), and its body
    /// re-decided by the next frame's split. A chunk already so is skipped.
    pub fn set_supports(&mut self, changes: &[(u32, bool)]) -> Result<Vec<Write>, String> {
        self.check(changes.iter().map(|c| c.0))?;
        let mut out = Vec::new();
        for &(k, on) in changes {
            let w = self.info[k as usize];
            let next = if on { w | INFO_SUPPORT } else { w & !INFO_SUPPORT };
            if next == w {
                continue;
            }
            self.info[k as usize] = next;
            out.push(Write::of(Buffer::Info, 4 * k as u64, &[next]));
            self.to_dirty.push(k);
        }
        Ok(out)
    }

    /// Whether chunk `k` is a support (as last written).
    pub fn is_support(&self, k: u32) -> bool {
        self.info.get(k as usize).is_some_and(|w| w & INFO_SUPPORT != 0)
    }

    /// The per-chunk loads, every chunk's (a chunk not listed has none): persistent until
    /// set again. An empty list turns them off. A chunk listed twice, or a load that is not
    /// finite, is an error.
    pub fn chunk_loads(&mut self, l: &Layout, loads: &[ChunkLoad]) -> Result<Vec<Write>, String> {
        self.check(loads.iter().map(|c| c.chunk))?;
        let mut region = vec![0u32; (LOAD_WORDS * l.n) as usize];
        let mut seen = vec![false; l.n as usize];
        let (mut fmax, mut mmax) = (0.0f32, 0.0f32);
        for c in loads {
            if std::mem::replace(&mut seen[c.chunk as usize], true) {
                return Err(format!("fracture: chunk {} loaded twice", c.chunk));
            }
            if !c.force.iter().chain(&c.moment).all(|x| x.is_finite()) {
                return Err(format!("fracture: chunk {}'s load is not finite", c.chunk));
            }
            let at = (LOAD_WORDS * c.chunk) as usize;
            for a in 0..3 {
                region[at + a] = c.force[a].to_bits();
                region[at + 4 + a] = c.moment[a].to_bits();
            }
            let norm = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            fmax = fmax.max(norm(c.force));
            mmax = mmax.max(norm(c.moment));
        }
        let on = !loads.is_empty();
        self.loads_on = on;
        let scale = sum_scale(fmax, mmax + self.reach * fmax);
        Ok(vec![
            Write::of(ATOM, 4 * h_loads(l) as u64, &region),
            Write::of(ATOM, head(l, H_LOADS_ON), &[on as u32]),
            Write::of(ATOM, head(l, H_SCALE), &[scale.to_bits()]),
        ])
    }

    /// The frame's lists, written for its `fr_host_dirty`, `fr_host_cut` and `fr_host_park`
    /// (their counts, then each list ascending, each entry once), and the frame's dispatches.
    pub fn frame(&mut self, l: &Layout) -> (Vec<Write>, HostOpts) {
        let mut out = Vec::new();
        for list in [&mut self.to_park, &mut self.to_dirty, &mut self.to_cut] {
            list.sort_unstable();
            list.dedup();
        }
        let (r, d, c) = (self.to_park.len() as u32, self.to_dirty.len() as u32, self.to_cut.len() as u32);
        if r + d + c > 0 {
            out.push(Write::of(ATOM, head(l, H_REMOVED_COUNT), &[r, d]));
            out.push(Write::of(ATOM, head(l, H_CUT_COUNT), &[c]));
            if r > 0 {
                out.push(Write::of(ATOM, 4 * h_removed(l) as u64, &self.to_park));
            }
            if d > 0 {
                out.push(Write::of(ATOM, 4 * h_dirty(l) as u64, &self.to_dirty));
            }
            if c > 0 {
                out.push(Write::of(ATOM, 4 * h_cut(l) as u64, &self.to_cut));
            }
        }
        self.to_park.clear();
        self.to_dirty.clear();
        self.to_cut.clear();
        (out, HostOpts { dirty: d as u64, removed: r as u64, cut: c as u64, loads: self.loads_on })
    }
}

/// The sums' fixed-point scale: a power of two that keeps every term (a force component at
/// most `force`, a torque component at most `torque`) under 2^30, as the mass sums' scales
/// (`FractureTables::scales`); 1 without loads.
pub fn sum_scale(force: f32, torque: f32) -> f32 {
    let b = force.max(torque);
    if !(b > 0.0) {
        return 1.0;
    }
    2f32.powi((30.0 - (b as f64).log2().ceil()) as i32 - 1)
}

/// `atom` at set-up with the host's events: its words, and its first contents (zero, then the
/// header: the park, the loads off).
pub fn host_init(l: &Layout, h: &HostTables) -> (u32, Vec<u8>) {
    let mut words = vec![0u32; (h_base(l) + H_HEAD) as usize];
    let at = h_base(l) as usize;
    words[at + H_PARK_Y as usize] = h.park_y.to_bits();
    words[at + H_PARK_STEP as usize] = h.park_step.to_bits();
    words[at + H_SCALE as usize] = 1f32.to_bits();
    (atom_words(l), bytemuck::cast_slice(&words).to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fracture::{Capacity, Events, FractureTables};

    fn row(n: u32, host: bool) -> FractureTables {
        let mut t = FractureTables { max_bodies: n + 8, pool_cap: 16, dt: 1.0 / 60.0, band: 0.1, host: host.then(HostTables::default), ..Default::default() };
        for k in 0..n {
            t.chunks.push([[k as f32, 0.0, 0.0, 2.0 + k as f32], [0.1; 4], [0.0, 0.0, f32::from_bits(k), f32::from_bits(1)], [3e10, 0.2, 0.1, 0.05]]);
            t.parts.push([[k as f32, 0.0, 0.0, f32::from_bits(k)], [0.0, 0.0, 0.0, 1.0]]);
            t.info.push(if k == 0 || k == n - 1 { INFO_SUPPORT } else { 0 });
            t.chunk_body.push(0);
        }
        for k in 0..n - 1 {
            t.bonds.push([k, k + 1, 1e4f32.to_bits(), 0.01f32.to_bits()]);
        }
        t.frames = vec![[[0.0; 4], [0.0, 0.0, 0.0, 1.0]]; n as usize + 4];
        t.free = (0..n + 4).map(|s| (s > 0) as u32).collect();
        t
    }

    fn setup(t: &FractureTables) -> Setup {
        let room = Capacity { chunks: t.chunk_count(), bonds: t.bond_count(), parts: t.parts.len() as u32, events: Events::default() };
        crate::fracture_setup::setup(t, room).expect("set up")
    }

    /// Without the host's events: no mirror, every buffer as before; with them `atom` alone
    /// grows, its header written, the params unchanged.
    #[test]
    fn off_changes_nothing() {
        let s = setup(&row(5, false));
        assert!(HostState::from_setup(&s).is_none());
        let on = setup(&row(5, true));
        assert_eq!(bytemuck::bytes_of(&s.params), bytemuck::bytes_of(&on.params), "the uniform does not change");
        for (a, b) in s.buffers.iter().zip(&on.buffers) {
            if a.buf != Buffer::Atom {
                assert_eq!(a, b);
            }
        }
        let l = on.layout;
        assert_eq!(s.buffer(Buffer::Atom).size, (4 * l.atom_words() as u64).next_multiple_of(16));
        assert_eq!(on.buffer(Buffer::Atom).size, (4 * atom_words(&l) as u64).next_multiple_of(16));
        let atom = on.buffer(Buffer::Atom).contents();
        let w = |i: u32| u32::from_le_bytes(atom[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        assert_eq!(f32::from_bits(w(h_base(&l) + H_PARK_Y)), -2.0e4);
        assert_eq!(f32::from_bits(w(h_base(&l) + H_SCALE)), 1.0);
        assert!(h_base(&l) >= l.atom_words() + l.cover_words());
    }

    /// A removal breaks exactly the bonds that touch the chunks, counts their mass once, and
    /// lists each chunk once for the park; a chunk removed again is skipped.
    #[test]
    fn a_removal_breaks_its_bonds_and_takes_its_mass() {
        let s = setup(&row(6, true));
        let mut h = HostState::from_setup(&s).expect("on");
        let r = h.remove_chunks(&[3, 2, 3]).expect("removed");
        assert_eq!(r.chunks, vec![2, 3]);
        assert_eq!(r.bonds, vec![1, 2, 3]);
        assert_eq!(r.mass, (2.0 + 2.0) + (2.0 + 3.0));
        let again = h.remove_chunks(&[3]).expect("again");
        assert!(again.chunks.is_empty() && again.bonds.is_empty() && again.mass == 0.0);
        let (ws, o) = h.frame(&s.layout);
        assert_eq!(o, HostOpts { dirty: 0, removed: 2, cut: 3, loads: false });
        assert_eq!(ws[0], Write::of(Buffer::Atom, 4 * h_base(&s.layout) as u64, &[2u32, 0]));
        assert_eq!(ws[1], Write::of(Buffer::Atom, 4 * (h_base(&s.layout) + H_CUT_COUNT) as u64, &[3u32]));
        assert_eq!(ws[2], Write::of(Buffer::Atom, 4 * h_removed(&s.layout) as u64, &[2u32, 3]));
        assert_eq!(ws[3], Write::of(Buffer::Atom, 4 * h_cut(&s.layout) as u64, &[1u32, 2, 3]));
        // The next frame lists nothing.
        let (ws, o) = h.frame(&s.layout);
        assert!(ws.is_empty() && o == HostOpts::default());
        assert!(h.remove_chunks(&[6]).is_err(), "a chunk out of range");
    }

    /// A support change writes the info word and marks the chunk dirty, once; a chunk
    /// already so writes nothing.
    #[test]
    fn a_support_change_writes_info_and_marks_its_body() {
        let s = setup(&row(4, true));
        let mut h = HostState::from_setup(&s).expect("on");
        let ws = h.set_supports(&[(0, false), (1, false), (3, false), (0, false)]).expect("set");
        assert_eq!(ws, vec![Write::of(Buffer::Info, 0, &[0u32]), Write::of(Buffer::Info, 12, &[0u32])]);
        assert!(!h.is_support(0) && !h.is_support(3));
        let (ws, o) = h.frame(&s.layout);
        assert_eq!(o.dirty, 2);
        assert_eq!(ws.last().unwrap(), &Write::of(Buffer::Atom, 4 * h_dirty(&s.layout) as u64, &[0u32, 3]));
    }

    /// A portable world's mirror keeps the loads on when its saved header has them, and
    /// its host calls give back each frame's removals, support changes and loads.
    #[test]
    fn a_saved_world_s_mirror_and_calls() {
        use crate::fracture_setup::Init;
        use crate::portable::world::{calls_before, HostCall};
        let mut s = setup(&row(4, true));
        let l = s.layout;
        let mut atom = s.buffer(Buffer::Atom).contents();
        let at = 4 * (h_base(&l) + H_LOADS_ON) as usize;
        atom[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        s.buffers.iter_mut().find(|b| b.buf == Buffer::Atom).unwrap().init = Init::Bytes(atom);
        let mut h = HostState::from_setup(&s).expect("on");
        assert!(h.frame(&l).1.loads, "the saved header's loads are on");
        let calls = [
            HostCall { frame: 3, kind: HostCall::REMOVE, chunk: 2, ..Default::default() },
            HostCall { frame: 3, kind: HostCall::SUPPORT_OFF, chunk: 0, ..Default::default() },
            HostCall { frame: 3, kind: HostCall::LOADS, ..Default::default() },
            HostCall { frame: 3, kind: HostCall::LOAD, chunk: 1, force: [0.0, 0.0, -5.0, 0.0], moment: [1.0, 0.0, 0.0, 0.0], ..Default::default() },
            HostCall { frame: 4, kind: HostCall::LOADS, ..Default::default() },
        ];
        let (r, sup, loads) = calls_before(&calls, 3);
        assert_eq!((r, sup), (vec![2], vec![(0, false)]));
        assert_eq!(loads, Some(vec![ChunkLoad { chunk: 1, force: [0.0, 0.0, -5.0], moment: [1.0, 0.0, 0.0] }]));
        assert_eq!(calls_before(&calls, 4).2, Some(vec![]), "frame 4 sets no loads: off");
        assert_eq!(calls_before(&calls, 5), (vec![], vec![], None));
    }

    /// The loads: each chunk's record at its place, the rest zero, the scale keeping every
    /// term under 2^30, off again with an empty list; a repeated chunk is an error.
    #[test]
    fn the_loads_region() {
        let s = setup(&row(4, true));
        let l = s.layout;
        let mut h = HostState::from_setup(&s).expect("on");
        let ws = h.chunk_loads(&l, &[ChunkLoad { chunk: 2, force: [0.0, 0.0, -1500.0], moment: [1.0, 0.0, 0.0] }]).expect("loads");
        let region: Vec<u32> = bytemuck::cast_slice(&ws[0].bytes).to_vec();
        assert_eq!(region.len(), (LOAD_WORDS * l.n) as usize);
        assert_eq!(f32::from_bits(region[16 + 2]), -1500.0);
        assert_eq!(f32::from_bits(region[16 + 4]), 1.0);
        assert_eq!(region.iter().filter(|&&w| w != 0).count(), 2);
        let scale = f32::from_bits(bytemuck::cast_slice::<u8, u32>(&ws[2].bytes)[0]);
        // The arm is at most the chunks' reach (3 m): |torque| <= 1 + 3 * 1500.
        assert!(scale * (1.0 + 3.0 * 1500.0) < (1u32 << 30) as f32 && 2.0 * scale * 4501.0 >= (1u32 << 29) as f32);
        assert_eq!(h.frame(&l).1, HostOpts { dirty: 0, removed: 0, cut: 0, loads: true });
        assert!(h.chunk_loads(&l, &[ChunkLoad { chunk: 1, ..Default::default() }, ChunkLoad { chunk: 1, ..Default::default() }]).is_err());
        h.chunk_loads(&l, &[]).expect("off");
        assert!(!h.frame(&l).1.loads);
    }
}
