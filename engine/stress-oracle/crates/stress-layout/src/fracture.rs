//! The GPU fracture's plain data (stress-gpu `fracture`, `shaders/fracture.slang`): what it
//! is made from (its tables), what its tables hold room for, where its `work`, `atom`,
//! `frames` and `lp` arrays keep each thing ([`Layout`]), and its uniforms' records, with
//! no GPU types: [`crate::fracture_setup`] turns them into buffers,
//! [`crate::fracture_writes`] into the host's writes.

use stress_ref::capability::{LoadModel, StrikeModel};

/// Per chunk (`fracture.slang` `chunks`): (centre (structure frame), mass); inertia about
/// the centre (xx, yy, zz, xy); (xz, yz, first part as bits, parts as bits); (Young's
/// modulus, Poisson's ratio, cbrt(volume), smallest half extent).
pub type ChunkRecord = [[f32; 4]; 4];
/// Per part: (origin (structure frame), engine collider as bits); rotation (x, y, z, w).
pub type PartRecord = [[f32; 4]; 2];
/// Per engine body: (centre of mass (structure frame), structure as bits); principal
/// rotation (structure frame, x, y, z, w).
pub type FrameRecord = [[f32; 4]; 2];

/// Chunk flag (`info`): a support (its piece is anchored, static).
pub const INFO_SUPPORT: u32 = 1;

/// What the fracture is made from, once, at load.
#[derive(Clone, Debug, Default)]
pub struct FractureTables {
    pub chunks: Vec<ChunkRecord>,
    pub info: Vec<u32>,
    /// Per bond: chunk a, chunk b (in the same body), tensile capacity (N) as bits, area
    /// (m^2) as bits (the strike's share, `fr_strike_breaks`).
    pub bonds: Vec<[u32; 4]>,
    pub parts: Vec<PartRecord>,
    /// Each chunk's engine body at the start.
    pub chunk_body: Vec<u32>,
    /// Per engine body slot (`body_count` of them): its frame (zero for slots no chunk
    /// uses), and whether the fracture may give it to a new piece.
    pub frames: Vec<FrameRecord>,
    pub free: Vec<u32>,
    /// The engine's body capacity (its previous-pose region starts there).
    pub max_bodies: u32,
    /// Carried impact pulses each half of the pool holds (impact.slang; `fracture.slang`
    /// `l_pool`): from the engine's contact records, so it holds every pulse a frame can
    /// keep; more is an error, reported.
    pub pool_cap: u32,
    /// Impacts at their Hertz peak force (the threshold profile's), else their mean.
    pub impact_peak: bool,
    /// |g| dt: closing speeds within it are not impacts.
    pub band: f32,
    pub dt: f32,
    /// Per chunk 3 float4, for strike prediction (`fracture.slang` `geometry`): (box centre
    /// (structure frame), bounding radius); (half extents, plane-strain modulus E'); box
    /// rotation (structure frame, x, y, z, w). Empty: no strikes.
    pub geometry: Vec<[[f32; 4]; 3]>,
    /// A slower closing is no strike (world_coupling.rs `tiered_impact_speed`).
    pub strike_speed: f32,
    /// How a frame's loads and a strike break bonds (stress-ref `capability`).
    pub load_model: LoadModel,
    pub strike_model: StrikeModel,
    /// A strike's structural response through the load path (`capability::ImpactResponse`;
    /// `None`: off). Needs the load path.
    pub impact_response: Option<stress_ref::capability::ImpactResponse>,
    /// The strike window (`fracture.slang` `fr_sw_*`; `PulseModel::Window`), opt-in: `None`
    /// builds and runs none of it.
    pub window: Option<WindowTables>,
    /// Gravity (the stress frame), for the load path.
    pub gravity: [f32; 3],
    /// The load path's and the analytic strike's tables (empty for neither).
    pub ext: ExtTables,
    /// The load path's warm start: each chunk's displacement (translation, rotation;
    /// structure frame). Empty: from rest.
    pub lp_init: Vec<[[f32; 4]; 2]>,
    /// The in-step contact fracture: on when above 0, and the load path's sweeps (even) of a
    /// strike's load (`capability::Profile::contact_fracture`). The load path's and the
    /// analytic strike's need `ext`; the threshold rule's `geometry`.
    pub contact_sweeps: u32,
    /// The engine's contact rows a step holds at most (its `max_contacts`): the in-step
    /// contact fracture reads that many at most.
    pub max_contacts: u32,
    /// The engine's colliders, at most (the strike window's).
    pub max_colliders: u32,
    /// Chunk crushing (`fracture.slang` `fr_crush_*`), opt-in: `None` runs none of it.
    pub crush: Option<CrushTables>,
    /// The host's events (chunks removed, supports changed, per-chunk loads;
    /// `crate::host_events`), opt-in: `None` builds and runs none of it.
    pub host: Option<crate::host_events::HostTables>,
}

/// What the strike window runs with (stress-ref `strike_window`, `fracture.slang` `fr_sw_*`).
/// Each bond's dashpot ratio and each chunk's added inertia are in the `ext` tables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowTables {
    /// Substeps of a window, at most: a multiple of [`WINDOW_ROUND`].
    pub steps: u32,
    /// One substep (s).
    pub substep: f32,
    /// Its length (s) at least; it lasts to the end of the step.
    pub span: f32,
    /// The contacts' dashpot over critical.
    pub loose: f32,
    /// The engine's colliders, at most.
    pub colliders: u32,
    /// Room for the pieces struck structures have in one step, and for those pieces' joints
    /// (each counted on both). More is an error ([`ERROR_WINDOW`]), never a silent drop.
    pub pieces: u32,
    pub sides: u32,
}

/// The pieces struck structures may have in one step, and their joints' sides, at most.
pub const WINDOW_PIECES: u32 = 1 << 15;
pub const WINDOW_SIDES: u32 = 1 << 18;
/// A window's length is whole rounds of this many substeps (`fr_sw_strikers`).
pub const WINDOW_ROUND: u32 = 6;
/// `Counters::error` bit: more struck, or more strikers, than the window's room.
pub const ERROR_WINDOW: u32 = 512;
/// `Counters::error` bit: a striker's collider in the window that is no sphere or box.
pub const ERROR_SHAPE: u32 = 1024;
/// float4s of the window's fixed records, a piece's and a joint side's (strike_window.slangh
/// `sw_piece(0)`, `SW_PIECE`, `SW_SIDE`).
pub const SW_HEAD: u32 = SW_MOVERS_AT + 14 * SW_SHAPES;
/// Where the strikers' colliders and the strikers begin (`sw_shape(0)`, `sw_mover(0)`).
pub const SW_SHAPES_AT: u32 = 4;
pub const SW_MOVERS_AT: u32 = SW_SHAPES_AT + 4 * SW_SHAPES;
pub const SW_PIECE: u32 = 16;
pub const SW_SIDE: u32 = 13;
/// Strikers' colliders in one window, at most.
pub const SW_SHAPES: u32 = 128;
/// Struck structures and pieces of them in one window, at most.
pub const SW_BODIES: u32 = 4096;
/// Its fixed `atom` words, and a piece's (`SW_FIXED`, `SW_SUM`).
pub const SW_FIXED: u32 = 16 + 4 * (SW_BODIES + 1) + 3 * SW_SHAPES + 6 * SW_SHAPES + SW_BODIES;
pub const SW_SUM: u32 = 36;
/// The groups a window's pieces are shared out to: threads each, pieces each at most, and how
/// many there is always room for (strike_tiles.slangh `SW_LANES`, `SW_TILE`, `SW_TILES`).
pub const SW_LANES: u32 = 256;
pub const SW_TILE: u32 = 96;
pub const SW_TILES: u32 = 64;
/// `atom` words a tile keeps beside its lists (`SW_T`).
pub const SW_T: u32 = 10;
/// How often a group looks for a word of another's before it ends its launch
/// (`FractureParams::sw_wait`): far longer than a substep takes.
pub const SW_WAIT: u32 = 2_000;

impl WindowTables {
    /// One window for two sets of structures: the smaller substep, as many as the longer needs,
    /// room for both.
    pub fn with(&self, other: &WindowTables) -> WindowTables {
        let substep = self.substep.min(other.substep);
        let length = (self.steps as f32 * self.substep).max(other.steps as f32 * other.substep);
        WindowTables {
            steps: if substep == self.substep && substep == other.substep { self.steps.max(other.steps) } else { ((length / substep).ceil() as u32).next_multiple_of(WINDOW_ROUND) },
            substep,
            span: self.span.max(other.span),
            loose: self.loose.max(other.loose),
            colliders: self.colliders.max(other.colliders),
            pieces: (self.pieces + other.pieces).min(WINDOW_PIECES),
            sides: (self.sides + other.sides).min(WINDOW_SIDES),
        }
    }

    /// Words of `atom` it takes, with `bodies` body slots of the fracture's and the engine's
    /// `max_bodies`.
    pub fn atom_words(&self, bodies: u32, max_bodies: u32) -> u32 {
        let tile = SW_T + (self.pieces / 32 + 1) + 2 * 8 * SW_SHAPES;
        SW_FIXED + self.colliders + max_bodies + 2 * bodies + (SW_SUM + 2 * 16) * self.pieces + 2 * self.sides + tile * self.tiles()
    }

    /// The groups of pieces there is room for (strike_tiles.slangh `sw_tile_room`).
    fn tiles(&self) -> u32 {
        self.pieces.div_ceil(SW_TILE).max(SW_TILES)
    }

    /// float4s of its buffer (`sw`).
    pub fn words(&self) -> u64 {
        SW_HEAD as u64 + SW_PIECE as u64 * self.pieces as u64 + (SW_SIDE + 2 + 4 + 2) as u64 * self.sides as u64 + 4 * SW_SHAPES as u64 * self.tiles() as u64
    }
}

/// What the last strike window worked out, in the stress frame.
#[derive(Clone, Debug, PartialEq)]
pub struct StrikeWindow {
    /// From the first touch to its end, in the step (s).
    pub start: f32,
    pub end: f32,
    /// The struck structures' pieces in it.
    pub pieces: u32,
    pub strikers: Vec<WindowStriker>,
}

/// A striker's velocity as it came to the window and as the hit left it (m/s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WindowStriker {
    /// The engine's body slot.
    pub body: u32,
    pub before: [f32; 3],
    pub after: [f32; 3],
}

impl StrikeWindow {
    /// From the first `SW_HEAD` records of the window's buffer (strike_window.slangh `sw`).
    pub fn read(w: &[[f32; 4]]) -> StrikeWindow {
        let at = |m: usize| SW_MOVERS_AT as usize + 14 * m;
        let v3 = |r: [f32; 4]| [r[0], r[1], r[2]];
        StrikeWindow {
            start: w[0][1],
            end: w[0][2],
            pieces: w[1][0].to_bits(),
            strikers: (0..w[1][1].to_bits().min(SW_SHAPES) as usize).map(|m| WindowStriker { body: w[at(m) + 1][3].to_bits(), before: v3(w[at(m) + 3]), after: v3(w[at(m) + 6]) }).collect(),
        }
    }
}

impl std::fmt::Display for StrikeWindow {
    /// The window in a line, its fastest striker at most.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "window {:.3} to {:.3} ms, {} pieces, {} strikers", self.start * 1e3, self.end * 1e3, self.pieces, self.strikers.len())?;
        let speed = |v: [f32; 3]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if let Some(s) = self.strikers.iter().max_by(|a, b| speed(a.before).total_cmp(&speed(b.before))) {
            write!(f, "; body {}: {:.4?} to {:.4?} m/s", s.body, s.before, s.after)?;
        }
        Ok(())
    }
}

/// What chunk crushing is made from (engine/docs/destruction-reactions.md section 1).
#[derive(Clone, Debug, Default)]
pub struct CrushTables {
    /// Per chunk: (capPressure, cohesion, frictionSlope, crushEnergy), (crushViscosity,
    /// volume, crushable 0/1, particles (`particles`: how many it crushes into, at least
    /// 1)). An uncrushable chunk's material row is ignored.
    pub chunks: Vec<[[f32; 4]; 2]>,
    /// Per bond: (centroid (structure frame), area).
    pub bonds: Vec<[f32; 4]>,
    /// Per bond: its normal (structure frame, either sense), for `flow`; empty without it.
    pub normals: Vec<[f32; 4]>,
    /// The support-loss flow loads the chunks (`fracture.slang` `crush_loads_flow`): each
    /// intact bond's compressive load, set by stress-gpu's `GpuFracture::set_crush_flow`, pushes into
    /// its chunks. Needs `normals`.
    pub flow: bool,
    /// A crushed chunk's mass kept as `fragments` boxes (`pool`), else removed.
    pub conserve: bool,
    /// Fragments per crushed chunk (conserve): a power of two, at most 64.
    pub fragments: u32,
    /// With `conserve`: a crushed chunk's mass kept as its own count of particles (`pool`
    /// spheres that never rotate; the host gives them a shared negative filter group so
    /// they never collide with one another) instead of `fragments` boxes.
    pub particles: bool,
    /// The particles' continuous collision while fast (rubble's BODY_CCD_FAST).
    pub particle_ccd: bool,
    /// The reserved fragment bodies (engine body, its one box or sphere collider): the budget; a
    /// crush past it is an error (`CRUSH_ERROR_FRAGMENTS`), never a silent drop.
    pub pool: Vec<[u32; 2]>,
    /// Crushes one frame reports at most (the events' room); more is an error.
    pub max_events: u32,
    /// Where a crushed chunk's body is parked (rubble frame): x = (slot % 1024) step,
    /// y, z = (slot / 1024) step.
    pub park_y: f32,
    pub park_step: f32,
}

/// The crush scan packs one event over a chunk's pool entries (`fracture.slang`
/// `CRUSH_EVENT_ONE`): a pool and a frame's entries stay under this.
pub const CRUSH_POOL_SPAN: u32 = (1 << 20) - 1;
/// `Counters::error` bit: a crush found the fragment pool spent.
pub const CRUSH_ERROR_FRAGMENTS: u32 = 16;
/// `Counters::error` bit: more crushes in a frame than `CrushTables::max_events`.
pub const CRUSH_ERROR_EVENTS: u32 = 32;
/// Words per crush event (`fracture.slang` `fr_crush_apply`): 6 float4.
pub const CRUSH_EVENT_WORDS: u32 = 24;
/// The counters word holding this frame's crush count (`C_CRUSH_EVENTS`).
pub const C_CRUSH_EVENTS: usize = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CrushParams {
    pub enabled: u32,
    pub mode: u32,
    pub fragments: u32,
    pub pool_size: u32,
    pub max_events: u32,
    pub t_bonds: u32,
    pub t_adj: u32,
    pub t_list: u32,
    pub t_pool: u32,
    pub r_bill: u32,
    pub r_shot: u32,
    pub r_events: u32,
    pub park_y: f32,
    pub park_step: f32,
    pub flow: u32,
    pub t_normal: u32,
    pub r_flow: u32,
    pub r_blast: u32,
    pub particle_ccd: u32,
    pub r_virial: u32,
    pub bond_virial: u32,
    pub pad1: f32,
}

impl CrushParams {
    /// Where a frame's crush events are in `crush_rw` (bytes: offset, size): the room for
    /// `max_events` events of [`CRUSH_EVENT_WORDS`] words; the frame's count is the
    /// counters' word [`C_CRUSH_EVENTS`].
    pub fn events_range(&self) -> (u64, u64) {
        (16 * self.r_events as u64, 4 * CRUSH_EVENT_WORDS as u64 * self.max_events as u64)
    }
}

/// What the load path and the analytic strike read (`fracture.slang` `ext`).
#[derive(Clone, Debug, Default)]
pub struct ExtTables {
    /// Per bond (as `bonds`): centroid, normal, t1 (structure frame), then its JointBond
    /// (stress-layout `GpuJointBond`, its material an index into `materials`).
    pub bonds: Vec<[[f32; 4]; 10]>,
    /// Per chunk: ((first, count) of its bonds in `adjacency`, as bits; the strike window's:
    /// its inertia's ease, its material's friction); the analytic
    /// strike's material: (density, tensile, compressive, shear); (DIF reference rate,
    /// exponent, transition rate, high exponent); (DIF max (0: none), Poisson's ratio,
    /// Young's modulus, the first of its entries in `near` and 1 more, as bits; 0: none).
    pub chunks: Vec<[[f32; 4]; 4]>,
    /// Each chunk's bonds (ascending), in chunk order.
    pub adjacency: Vec<u32>,
    /// stress-layout `GpuJointMaterial`s.
    pub materials: Vec<[[f32; 4]; 5]>,
    /// The strike window's: for each chunk, those next to it in its structure with no joint
    /// between (they run into each other when a hit lets them go); the last has `NEAR_LAST`.
    pub near: Vec<u32>,
}

/// The last of a chunk's entries in [`ExtTables::near`].
pub const NEAR_LAST: u32 = 1 << 31;

/// Per entry of `adjacency` (`fracture.slang` `lp_side`, in `ext` at `ext_sides`): what a
/// load-path sweep takes of that bond for that chunk. Its arms are f32 differences of the
/// f32 centroid and centres, as the kernels make them.
pub fn sides(ext: &ExtTables, chunks: &[ChunkRecord], bonds: &[[u32; 4]]) -> Vec<[f32; 4]> {
    let mut out = Vec::with_capacity(5 * ext.adjacency.len());
    for (k, c) in ext.chunks.iter().enumerate() {
        let (first, count) = (c[0][0].to_bits() as usize, c[0][1].to_bits() as usize);
        for &i in &ext.adjacency[first..first + count] {
            let (b, bond) = (&ext.bonds[i as usize], bonds[i as usize]);
            let arm = |chunk: u32| {
                let c = chunks[chunk as usize][0];
                [b[0][0] - c[0], b[0][1] - c[1], b[0][2] - c[2]]
            };
            let (ra, rb) = (arm(bond[0]), arm(bond[1]));
            let first_side = bond[0] as usize == k;
            let other = if first_side { bond[1] } else { bond[0] };
            let (stiff0, stiff1) = (b[5], b[6]);
            out.push([ra[0], ra[1], ra[2], f32::from_bits(i)]);
            out.push([rb[0], rb[1], rb[2], f32::from_bits(other)]);
            out.push([b[2][0], b[2][1], b[2][2], stiff0[1]]);
            out.push([b[1][0], b[1][1], b[1][2], stiff0[0]]);
            out.push([stiff0[2], stiff0[3], stiff1[0], if first_side { 1.0 } else { 0.0 }]);
        }
    }
    out
}

impl ExtTables {
    /// Its float4s, and where the chunks', the adjacency's, the materials' and `near`'s begin.
    pub fn words(&self) -> (Vec<[f32; 4]>, u32, u32, u32, u32) {
        let packed = |list: &[u32], w: &mut Vec<[f32; 4]>| {
            for q in list.chunks(4) {
                let mut v = [0.0f32; 4];
                for (i, &b) in q.iter().enumerate() {
                    v[i] = f32::from_bits(b);
                }
                w.push(v);
            }
        };
        let mut w: Vec<[f32; 4]> = self.bonds.iter().flatten().copied().collect();
        let chunks = w.len() as u32;
        w.extend(self.chunks.iter().flatten().copied());
        let adj = w.len() as u32;
        packed(&self.adjacency, &mut w);
        let mat = w.len() as u32;
        w.extend(self.materials.iter().flatten().copied());
        let near = w.len() as u32;
        packed(&self.near, &mut w);
        (w, chunks, adj, mat, near)
    }
}

/// Fixed-point scale of the load path's per-body sums (N and N m): 1/256 resolution.
pub const LP_SCALE: f32 = 256.0;

impl FractureTables {
    pub fn chunk_count(&self) -> u32 {
        self.chunks.len() as u32
    }
    pub fn bond_count(&self) -> u32 {
        self.bonds.len() as u32
    }
    pub fn body_count(&self) -> u32 {
        self.frames.len() as u32
    }

    /// Fixed-point scales of a piece's mass sums (`fracture.slang` `add64`): powers of two
    /// that keep every chunk's term within 2^30 (a piece's offsets from its root are at
    /// most its structure's extent), so a 64-bit sum of up to 2^32 of them cannot overflow.
    pub fn scales(&self) -> [f32; 3] {
        let n = self.chunks.len();
        // Each structure's extent: the largest distance between two of its chunks' centres
        // is at most twice the largest distance from any one of them.
        let mut first: std::collections::HashMap<u32, [f32; 3]> = std::collections::HashMap::new();
        let mut reach: std::collections::HashMap<u32, f32> = std::collections::HashMap::new();
        for k in 0..n {
            let s = self
                .frames
                .get(self.chunk_body[k] as usize)
                .map_or(0, |f| f[0][3].to_bits());
            let c = self.chunks[k][0];
            let o = *first.entry(s).or_insert([c[0], c[1], c[2]]);
            let d = ((c[0] - o[0]).powi(2) + (c[1] - o[1]).powi(2) + (c[2] - o[2]).powi(2)).sqrt();
            let r = reach.entry(s).or_insert(0.0);
            *r = r.max(d);
        }
        let extent = 2.0 * reach.values().copied().fold(0.0f32, f32::max) + 1e-3;
        let mut bm = 0.0f32;
        let mut bs = 0.0f32;
        let mut bj = 0.0f32;
        for c in &self.chunks {
            let m = c[0][3];
            bm = bm.max(m);
            bs = bs.max(m * extent);
            let i = c[1][0]
                .abs()
                .max(c[1][1].abs())
                .max(c[1][2].abs())
                .max(c[1][3].abs())
                .max(c[2][0].abs())
                .max(c[2][1].abs());
            bj = bj.max(i + 2.0 * m * extent * extent);
        }
        let scale = |b: f32| 2f32.powi((30.0 - (b.max(1e-30) as f64).log2().ceil()) as i32 - 1);
        [scale(bm), scale(bs), scale(bj)]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct FractureParams {
    pub chunk_count: u32,
    pub bond_count: u32,
    pub body_count: u32,
    pub max_bodies: u32,
    pub step: u32,
    pub pool_cap: u32,
    pub impact_peak: u32,
    pub parity: u32,
    pub dt: f32,
    pub band: f32,
    pub scale_m: f32,
    pub scale_s: f32,
    pub scale_j: f32,
    pub strike_speed: f32,
    pub shot_count: u32,
    /// Chunks and bonds in use (`fracture.slang`): placed into capacity-sized tables.
    pub chunk_used: u32,
    pub bond_used: u32,
    pub ev_broken_cap: u32,
    pub ev_moved_cap: u32,
    pub ev_frames_cap: u32,
    pub load_model: u32,
    pub strike_model: u32,
    pub fracture_work: u32,
    pub sweeps: u32,
    pub gx: f32,
    pub gy: f32,
    pub gz: f32,
    /// The load path's recurrence; `lp_c1` negative: on free bodies too
    /// (`stress_ref::load_path::Momentum`).
    pub lp_c1: f32,
    pub lp_c2: f32,
    pub ext_chunks: u32,
    pub ext_adj: u32,
    pub ext_mat: u32,
    pub lp_scale: f32,
    pub cs_sweeps: u32,
    pub cs_row_cap: u32,
    pub cs_c1: f32,
    pub cs_c2: f32,
    pub cs_row_offset: u32,
    pub ext_sides: u32,
    pub strike_radius: f32,
    pub gi_mode: u32,
    pub gi_scale: f32,
    pub gi_sweeps: u32,
    pub ext_near: u32,
    pub sw_steps: u32,
    pub sw_atom: u32,
    pub sw_pieces: u32,
    pub sw_sides: u32,
    pub sw_colliders: u32,
    pub sw_span: f32,
    pub sw_loose: f32,
    pub sw_h: f32,
    pub sw_groups: u32,
    pub sw_wait: u32,
    pub sw_film: u32,
    pub sw_pad: u32,
}

/// The load path's displacement in chunk record `c` (`fracture.slang` `lp_swings`): on a free
/// body in the step's place.
pub fn lp_settled(c: &[[f32; 4]]) -> [[f32; 4]; 2] {
    let at = if c[4][3] < 0.0 { 0 } else { 4 };
    [c[at], c[at + 1]]
}

/// What a fracture's tables hold room for (stress-gpu `GpuFracture::with_capacity`): its layout is
/// sized by these, and stress-gpu `GpuFracture::append` places more chunks, bonds and parts into
/// them. More than the room is an error, never a silent drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capacity {
    pub chunks: u32,
    pub bonds: u32,
    pub parts: u32,
    /// Room in each frame's event lists (zero: none kept).
    pub events: Events,
}

/// Each frame's event lists (`fracture.slang` `a_events`, `f_events`): what changed, for a
/// host that reads them instead of every chunk owner, bond state and body frame. More
/// events in a frame than their room is an error ([`ERROR_EVENTS`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Events {
    /// Bonds broken.
    pub broken: u32,
    /// Chunks that moved to another body (chunk, body).
    pub moved: u32,
    /// Bodies whose frame changed (slot, frame).
    pub frames: u32,
}

/// `Counters::error`'s bit for a full event list.
pub const ERROR_EVENTS: u32 = 128;

/// Where stress-gpu `GpuFracture::append` places a table's records: its first chunk, bond and part.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Base {
    pub chunk: u32,
    pub bond: u32,
    pub part: u32,
}

// WebGPU binds a uniform at its size rounded up to 16 bytes; Metal does not check it.
const _: () = assert!(std::mem::size_of::<FractureParams>() % 16 == 0);

/// A shot, for strike prediction (`fracture.slang` `shots`).
#[derive(Clone, Copy, Debug)]
pub struct Shot {
    pub body: u32,
    /// Its sphere's bounding radius (the punch list's: 1.01 r + 1e-3).
    pub bound: f32,
    /// Its contact face radius (Hertz).
    pub face: f32,
    pub mass: f32,
    /// Plane-strain modulus E'.
    pub modulus: f32,
    /// Which launch it is (1, 2, ...; 0 parked): a later analytic strike of the same launch
    /// on what it broke out is not a new strike (`fr_il_mark`).
    pub launch: u32,
    /// None: the sphere is the body's (a ball, centred on its body). Some: a sphere fixed in
    /// a launched bonded island (`stress_ref::launch::Strike`), its centre at this point of
    /// the body's structure frame, moving with the body (its velocity there, spin
    /// included). A body's own chunks are never its strike's.
    pub at: Option<[f32; 3]>,
    /// Some: the shot is this collider of its body (with `at` None), a box met by chunk
    /// boxes exactly: `bound` is then its bounding radius (the broad phase only) and `face`
    /// its Hertz face (a sphere's radius).
    pub body_part: Option<ShotPart>,
}

/// A sphere or box collider of a shot's body, posed in the engine body's frame (rubble's,
/// Y up).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShotPart {
    pub centre: [f32; 3],
    pub rotation: [f32; 4],
    /// A box's half extents; None for a sphere (its radius is the shot's `face`).
    pub half: Option<[f32; 3]>,
}

/// float4s a shot takes in the shot table (`fracture.slang` `SHOT_WORDS`).
pub const SHOT_WORDS: usize = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ScanParams {
    pub n: u32,
    pub in_base: u32,
    pub out_base: u32,
    pub block_base: u32,
}

/// Where `fracture.slang`'s `work` and `atom` arrays start (its `w_*` and `a_*`).
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub n: u32,
    pub e: u32,
    pub b: u32,
    pub events: Events,
}

impl Layout {
    pub fn w_body(&self) -> u32 {
        0
    }
    pub fn w_alive(&self) -> u32 {
        self.n
    }
    pub fn w_label(&self) -> u32 {
        self.w_alive() + self.e
    }
    pub fn w_slot(&self) -> u32 {
        self.w_label() + self.n
    }
    pub fn w_new(&self) -> u32 {
        self.w_slot() + self.n
    }
    pub fn w_rank(&self) -> u32 {
        self.w_new() + self.n
    }
    pub fn w_free(&self) -> u32 {
        self.w_rank() + self.n
    }
    pub fn w_free_rank(&self) -> u32 {
        self.w_free() + self.b
    }
    pub fn w_free_list(&self) -> u32 {
        self.w_free_rank() + self.b
    }
    pub fn scan_new_blocks(&self) -> u32 {
        self.w_free_list() + self.b
    }
    pub fn scan_free_blocks(&self) -> u32 {
        self.scan_new_blocks() + 1025
    }
    pub fn w_pulses(&self) -> u32 {
        self.scan_free_blocks() + 1025
    }
    /// Per chunk: the launch whose analytic strike broke it out.
    pub fn w_marks(&self) -> u32 {
        self.w_pulses() + 4 * self.n
    }
    /// Per chunk: the struck body slot + 1 whose plug it came out in this frame.
    pub fn w_carry(&self) -> u32 {
        self.w_marks() + self.n
    }
    /// The struck structures' chunks (per chunk), then the struck structures (per body
    /// slot): the in-step contact fracture's lists.
    pub fn w_cs_list(&self) -> u32 {
        self.w_carry() + self.n
    }
    /// The struck bodies' tubes (2 words per chunk: its interval along the path), listed
    /// body by body: the analytic strike's run (`fracture.slang` `fr_il_tube_*`).
    pub fn w_il_tube(&self) -> u32 {
        self.w_cs_list() + self.n + self.b
    }
    /// Bonds the host broke between frames (`fracture.slang` `fr_host_breaks`): their
    /// count, then the bonds (room for every bond).
    pub fn w_host_breaks(&self) -> u32 {
        self.w_il_tube() + 2 * self.n
    }
    /// The engine's contact rows this step (`fracture.slang` `w_cs_rows`), copied in from
    /// its counters.
    pub fn w_cs_rows(&self) -> u32 {
        self.w_host_breaks() + 1 + self.e
    }
    /// The frame's state on the GPU (`fracture.slang` `w_frame`): parity, step, log stamp.
    pub fn w_frame(&self) -> u32 {
        self.w_cs_rows() + 1
    }
    pub fn work_words(&self) -> u32 {
        self.w_frame() + 3
    }
    pub fn a_dirty(&self) -> u32 {
        3 * self.n + SUMS * self.n
    }
    pub fn a_counters(&self) -> u32 {
        self.a_dirty() + 3 * self.b
    }
    /// Per body slot 9 words: the strike's bounds, entry time, and entry chunk.
    pub fn a_strike(&self) -> u32 {
        self.a_counters() + COUNTER_WORDS as u32
    }
    /// Per body slot 16 words of the load path's sums.
    pub fn a_lp(&self) -> u32 {
        self.a_strike() + 9 * self.b
    }
    /// Per body slot 6 words of the analytic strike: its run's end, its tube's count, its
    /// plug's mass, its tube's start and fill.
    pub fn a_il(&self) -> u32 {
        self.a_lp() + 16 * self.b
    }
    /// Per shot ([`MAX_SHOTS`]) the earliest strike time of the frame.
    pub fn a_first(&self) -> u32 {
        self.a_il() + 6 * self.b
    }
    /// After the shots' words, the analytic strike's tubes listed so far; then per body
    /// slot 12 words of the in-step contact strike.
    pub fn a_cs(&self) -> u32 {
        self.a_first() + MAX_SHOTS as u32 + 1
    }
    /// Per chunk: its distance to its body's strike path (`fracture.slang` `a_strike_dist`).
    pub fn a_strike_dist(&self) -> u32 {
        self.a_cs() + 12 * self.b
    }
    /// This frame's broken bonds, then (chunk, body) per chunk moved.
    pub fn a_events(&self) -> u32 {
        self.a_strike_dist() + self.n
    }
    pub fn a_moved(&self) -> u32 {
        self.a_events() + self.events.broken
    }
    /// The contact-force rule's stress view (`fracture.slang` `a_view`): a word per chunk.
    pub fn a_view(&self) -> u32 {
        self.a_moved() + 2 * self.events.moved
    }
    pub fn atom_words(&self) -> u32 {
        self.a_view() + self.n
    }
    /// With crushing, per body slot 2 words per cell of a strike's contact patch
    /// (`fracture.slang` `a_cover`): the first depth, the chunk there. After `atom_words`.
    pub fn a_cover(&self) -> u32 {
        self.atom_words()
    }
    pub fn cover_words(&self) -> u32 {
        2 * COVER_SAMPLES * self.b
    }
    /// `frames` float4: per body whose frame changed this frame, (slot as bits, -) and
    /// its two frame float4.
    pub fn f_events(&self) -> u32 {
        2 * self.b + 9 * self.n + 3 * self.b
    }
    /// The counters' words for this frame's event counts (broken, moved, frames); 7-19
    /// are the crush, strike and load-path counters.
    pub const EVENT_COUNTERS: [u32; 3] = [20, 21, 22];
    /// `lp` (float4s): per chunk [`LP_CHUNK`], then per body slot [`LP_BODY`].
    pub fn lp_words(&self) -> u32 {
        self.lp_view() + self.n
    }
    /// The stress view (`fracture.slang` `lp_view`): a float4 per chunk, after the body
    /// records; the contact rows' anchors follow it.
    pub fn lp_view(&self) -> u32 {
        LP_CHUNK * self.n + LP_BODY * self.b
    }
}

pub const SUMS: u32 = 20;
/// The counters' words (`fracture.slang` `C_*`; `a_strike` follows them).
pub const COUNTER_WORDS: usize = 26;
/// Cells of a strike's contact patch (`fracture.slang` `COVER_SAMPLES`).
pub const COVER_SAMPLES: u32 = 64;
/// float4s per chunk in `lp` (`fracture.slang` `LP_CHUNK`): the load path's state (0..8),
/// its block's factor (8..14), the contact fracture's increment (14..22).
pub const LP_CHUNK: u32 = 22;
pub const CS_STATE: usize = 14;
/// float4s per body slot in `lp` (`fracture.slang` `lp_body`): the analytic strike's record
/// (2), the in-step contact strike's (5).
pub const LP_BODY: u32 = 7;
/// The shots strike prediction checks, at most.
pub const MAX_SHOTS: usize = crate::plan::MAX_SHOTS as usize;
pub const BODY_WORDS: u32 = 7;

/// The counters (`fracture.slang` `C_*`), from their [`COUNTER_WORDS`] words at
/// [`Layout::a_counters`] of `atom`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    pub broken: u32,
    pub pieces: u32,
    /// Bits: 1 no free slot, 2 a mass sum out of range, 4 a union did not settle, 8 the
    /// impact pulse pool overflowed (`pool_cap`), 16 a crush found the fragment pool spent
    /// ([`CRUSH_ERROR_FRAGMENTS`]), 32 more crushes in a frame than the events' room
    /// ([`CRUSH_ERROR_EVENTS`]), 64 a load-path block was not positive definite.
    pub error: u32,
    pub split_frames: u32,
    /// Analytic strikes by outcome (`fr_il_strike`), in all.
    pub bounces: u32,
    pub craters: u32,
    pub spalls: u32,
    pub perforations: u32,
    /// The load path's largest failure index (1: a bond's strength), in all.
    pub peak_utilization: f32,
    /// The in-step contact fracture's strikes solved and the bonds they broke, in all.
    pub contact_strikes: u32,
    pub contact_breaks: u32,
    /// Chunk crushing: the chunks crushed in all, and this frame's crush events
    /// ([`C_CRUSH_EVENTS`]; their words at [`CrushParams::events_range`] of `crush_rw`).
    pub crushed: u32,
    pub crush_events: u32,
}

impl Counters {
    /// From the counter words.
    pub fn from_words(c: &[u32]) -> Counters {
        Counters { broken: c[1], pieces: c[2], error: c[3], split_frames: c[4], bounces: c[11], craters: c[12], spalls: c[13], perforations: c[14], peak_utilization: f32::from_bits(c[15]), contact_strikes: c[16], contact_breaks: c[17], crushed: c[9], crush_events: c[C_CRUSH_EVENTS] }
    }
}
