//! The fracture's change log's buffers as data (stress-gpu `fracture_log.rs`,
//! `shaders/fracture_log.slang`; engine/docs/world-on-cuda.md C6): its parameters, every
//! buffer it owns with its size and first contents, and the order its kernels bind them in
//! ([`BINDINGS`]). Its entries are dispatched by the fracture's plan (`plan::log`).

use crate::fracture::{FrameRecord, Layout};
use crate::fracture_setup::{Access, BufferSpec, Init, Kind, NONE};

/// The log's header words, and each section's words per entry (bonds, chunks, frames).
pub const HEADER: u32 = 8;
pub const BOND_WORDS: u32 = 2;
pub const CHUNK_WORDS: u32 = 3;
pub const FRAME_WORDS: u32 = 10;

/// `fracture_log.slang` `LogParams`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LogParams {
    pub chunk_count: u32,
    pub bond_count: u32,
    pub body_count: u32,
    pub w_stamp: u32,
    pub w_alive: u32,
    pub cap_bonds: u32,
    pub cap_chunks: u32,
    pub cap_frames: u32,
}

impl LogParams {
    /// The log of a fracture of layout `l`.
    pub fn of(l: &Layout) -> LogParams {
        let (n, e, b) = (l.n, l.e, l.b);
        LogParams { chunk_count: n, bond_count: e, body_count: b, w_stamp: l.w_frame() + 2, w_alive: l.w_alive(), cap_bonds: e.clamp(1, 2048), cap_chunks: n.clamp(1, 2048), cap_frames: b.clamp(1, 512) }
    }

    /// The log ring's words: the header, then each section's entries.
    pub fn words(&self) -> u32 {
        HEADER + BOND_WORDS * self.cap_bonds + CHUNK_WORDS * self.cap_chunks + FRAME_WORDS * self.cap_frames
    }
}

/// A buffer the log owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Buffer {
    Params,
    /// What the log last saw (every bond's state, every chunk's body, every slot's frame).
    Track,
    /// The ring the host reads.
    Log,
}

impl Buffer {
    pub const ALL: [Buffer; 3] = [Buffer::Params, Buffer::Track, Buffer::Log];
}

/// A binding slot of the log's kernels (`fracture_log.slang`), in [`BINDINGS`] order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Bind {
    Params,
    /// The fracture's `work` and `frames`.
    FractureWork,
    FractureFrames,
    Track,
    Log,
}

/// The log module's binding slots, in order.
pub const BINDINGS: [Bind; 5] = [Bind::Params, Bind::FractureWork, Bind::FractureFrames, Bind::Track, Bind::Log];

impl Bind {
    pub const fn access(self) -> Access {
        match self {
            Bind::Params => Access::Uniform,
            Bind::FractureWork | Bind::FractureFrames => Access::Read,
            Bind::Track | Bind::Log => Access::ReadWrite,
        }
    }

    /// The log's own buffer in the slot; `None`: the fracture's.
    pub const fn own(self) -> Option<Buffer> {
        match self {
            Bind::Params => Some(Buffer::Params),
            Bind::Track => Some(Buffer::Track),
            Bind::Log => Some(Buffer::Log),
            Bind::FractureWork | Bind::FractureFrames => None,
        }
    }
}

/// A log over a fracture of layout `l`, starting from the state its tables describe: the
/// `bonds` placed intact, each chunk on `chunk_body`, each slot at `frames`; the room for
/// more as the fracture holds it (a free bond broken, a free chunk's body NONE). Every
/// buffer, in [`Buffer::ALL`] order (stress-gpu `Gpu::uniform` and `Gpu::storage` sizes).
pub fn setup(l: &Layout, bonds: u32, chunk_body: &[u32], frames: &[FrameRecord]) -> (LogParams, Vec<BufferSpec<Buffer>>) {
    let params = LogParams::of(l);
    let mut track: Vec<u32> = vec![1; bonds as usize];
    track.resize(l.e as usize, 0);
    track.extend_from_slice(chunk_body);
    track.resize((l.e + l.n) as usize, NONE);
    for f in frames {
        for v in f {
            track.extend(v.iter().map(|x| x.to_bits()));
        }
    }
    assert_eq!(track.len() as u32, l.e + l.n + 8 * l.b, "the fracture log's tables cover every body slot");
    let bytes = |words: &[u32]| {
        let mut b: Vec<u8> = bytemuck::cast_slice(words).to_vec();
        if b.len() < 16 {
            b.resize(16, 0);
        }
        b
    };
    let mut p = bytemuck::bytes_of(&params).to_vec();
    p.resize(p.len().next_multiple_of(16), 0);
    let track = bytes(&track);
    let log = bytes(&vec![0u32; params.words() as usize]);
    let specs = vec![
        BufferSpec { buf: Buffer::Params, label: "fracture log params", size: p.len() as u64, kind: Kind::Uniform, init: Init::Bytes(p) },
        BufferSpec { buf: Buffer::Track, label: "fracture log track", size: track.len() as u64, kind: Kind::Storage, init: Init::Bytes(track) },
        BufferSpec { buf: Buffer::Log, label: "fracture log", size: log.len() as u64, kind: Kind::Storage, init: Init::Bytes(log) },
    ];
    (params, specs)
}
