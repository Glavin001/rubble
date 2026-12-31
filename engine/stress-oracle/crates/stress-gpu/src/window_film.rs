//! Diagnostic: what a strike window does inside a step, from the solver's own state.
//!
//! [`GpuFracture::film_window`] keeps a copy of the window (strike_window.slangh `sw`) every so
//! many substeps of the next step's hit; [`GpuFracture::window_film`] reads them back. The
//! copies go between launches of the window's last group (`fr_sw_run`), each of which ends at
//! the next copy's substep: what it computes is the same with them.

use stress_layout::fracture::{SW_HEAD, SW_MOVERS_AT, SW_PIECE, SW_SHAPES, SW_SIDE};

use crate::fracture::GpuFracture;
use crate::gpu::Gpu;

/// Where and how fast something is, in the stress frame (Z up).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FilmMotion {
    /// How far it has come since the step began (m), and turned (x, y, z, w).
    pub moved: [f32; 3],
    pub turned: [f32; 4],
    pub velocity: [f32; 3],
    /// When, in the step (s).
    pub time: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmPiece {
    pub chunk: u32,
    /// Its centre of mass as the step began.
    pub centre: [f32; 3],
    pub motion: FilmMotion,
}

/// A joint in the window: its pieces (places in [`FilmFrame::pieces`]), the force it puts on the
/// first (N), the most it has been loaded over its strength, and whether it has let go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmJoint {
    pub bond: u32,
    pub a: u32,
    pub b: u32,
    pub force: [f32; 3],
    pub load: f32,
    pub crushed: f32,
    pub broken: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FilmStriker {
    /// The engine's body slot, and its centre as the step began.
    pub body: u32,
    pub centre: [f32; 3],
    pub inv_mass: f32,
    pub motion: FilmMotion,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FilmFrame {
    /// The last substep's end, in the step (s).
    pub time: f32,
    pub pieces: Vec<FilmPiece>,
    pub joints: Vec<FilmJoint>,
    pub strikers: Vec<FilmStriker>,
}

/// The copies: one every `every` substeps, each the head, `pieces` pieces and `sides` sides.
pub(crate) struct WindowFilm {
    every: u32,
    copies: u32,
    pieces: u32,
    sides: u32,
    buffer: wgpu::Buffer,
    /// Copies made.
    taken: u32,
}

const RECORD: u64 = 16;

impl WindowFilm {
    fn stride(&self) -> u64 {
        RECORD * (SW_HEAD + SW_PIECE * self.pieces + SW_SIDE * self.sides) as u64
    }

    /// Whether there are copies to make.
    pub(crate) fn filming(&self) -> bool {
        self.taken < self.copies
    }

    /// Copies the window as it is now. `room`: the pieces the window has room for.
    pub(crate) fn copy(&mut self, encoder: &mut wgpu::CommandEncoder, window: &wgpu::Buffer, room: u32) {
        let at = self.stride() * self.taken as u64;
        let head = RECORD * (SW_HEAD + SW_PIECE * self.pieces) as u64;
        encoder.copy_buffer_to_buffer(window, 0, &self.buffer, at, head);
        encoder.copy_buffer_to_buffer(window, RECORD * (SW_HEAD + SW_PIECE * room) as u64, &self.buffer, at + head, RECORD * (SW_SIDE * self.sides) as u64);
        self.taken += 1;
    }
}

impl GpuFracture {
    /// Shares the strike windows' pieces out to `groups` groups side by side, not as many as this
    /// device was found to run. What a hit does is the same bit for bit; only its time is not.
    pub fn window_groups(&mut self, groups: u32) {
        self.params.sw_groups = groups.clamp(1, stress_layout::fracture::SW_TILES);
    }

    /// Films the next step's strike window: a copy every `every` substeps, with room for
    /// `pieces` struck pieces and `sides` of their joints and contacts (0: off).
    pub fn film_window(&mut self, gpu: &Gpu, every: u32, pieces: u32, sides: u32) -> Result<(), String> {
        if every == 0 {
            self.film = None;
            self.params.sw_film = 0;
            return Ok(());
        }
        let copies = self.params.sw_steps / every;
        let (pieces, sides) = (pieces.min(self.params.sw_pieces), sides.min(self.params.sw_sides));
        let mut film = WindowFilm { every, copies, pieces, sides, buffer: gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("window film"), size: 16, usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }), taken: 0 };
        let size = film.stride() * copies as u64;
        let most = gpu.device.limits().max_buffer_size;
        if copies == 0 || size > most {
            return Err(format!("a window film of {copies} copies, {size} bytes: the device allows {most}"));
        }
        film.buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("window film"), size, usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        self.film = Some(film);
        self.params.sw_film = every;
        Ok(())
    }

    /// The film of the last step (waits on the GPU), then stops filming. Empty when nothing was
    /// struck. An error when the hit had more pieces or joints than the film's room.
    pub fn window_film(&mut self, gpu: &Gpu) -> Result<Vec<FilmFrame>, String> {
        let Some(film) = self.film.take() else { return Ok(Vec::new()) };
        self.params.sw_film = 0;
        let stride = (film.stride() / RECORD) as usize;
        let mut frames: Vec<FilmFrame> = Vec::new();
        for k in 0..film.taken as usize {
            let w: Vec<[f32; 4]> = gpu.read_range(&film.buffer, k * stride, stride);
            let (pieces, movers, sides) = (w[1][0].to_bits() as usize, w[1][1].to_bits().min(SW_SHAPES) as usize, w[1][2].to_bits());
            if pieces as u32 > film.pieces || sides > film.sides {
                return Err(format!("the hit has {pieces} pieces and {sides} sides; the film has room for {} and {}", film.pieces, film.sides));
            }
            if pieces == 0 {
                return Ok(Vec::new());
            }
            let v3 = |r: [f32; 4]| [r[0], r[1], r[2]];
            let motion = |at: usize| FilmMotion { moved: v3(w[at]), time: w[at][3], turned: w[at + 1], velocity: v3(w[at + 2]) };
            let piece = |j: usize| (SW_HEAD + SW_PIECE * j as u32) as usize;
            let side = |e: u32| (SW_HEAD + SW_PIECE * film.pieces + SW_SIDE * e) as usize;
            let mut frame = FilmFrame::default();
            for j in 0..pieces {
                let at = piece(j);
                frame.pieces.push(FilmPiece { chunk: w[at + 5][3].to_bits(), centre: v3(w[at]), motion: motion(at + 6) });
            }
            // (A held piece's motion stays as the window began.)
            frame.time = frame.pieces.iter().fold(0.0, |t: f32, p| t.max(p.motion.time));
            // The substeps past the window's end change nothing.
            if frames.last().is_some_and(|f| f.time >= frame.time) {
                break;
            }
            for e in 0..sides {
                let o = side(e);
                let tag = w[o][3].to_bits();
                // Contacts are no joints; a joint is kept on both pieces and worked out on one:
                // `a`, or `b` where `a` is held (`fr_sw_twin`).
                let (own, other, on_a) = (w[o + 11][3].to_bits(), tag & 0x0fff_ffff, tag & 0x8000_0000 != 0);
                let (a, b) = if on_a { (own, other) } else { (other, own) };
                if tag & 0x2000_0000 != 0 || own as usize >= pieces || on_a == (w[piece(a as usize)][3] <= 0.0) {
                    continue;
                }
                let sign = if on_a { 1.0 } else { -1.0 };
                let (h, f) = (w[o + 9], w[o + 11]);
                frame.joints.push(FilmJoint { bond: w[o + 3][3].to_bits(), a, b, force: [sign * f[0], sign * f[1], sign * f[2]], load: h[2].max(h[3]), crushed: h[1], broken: h[0] >= 1.0 });
            }
            // (A striker's motion is kept as the window began, and where it is since.)
            for m in 0..movers {
                let at = (SW_MOVERS_AT + 14 * m as u32) as usize;
                frame.strikers.push(FilmStriker { body: w[at + 1][3].to_bits(), centre: v3(w[at]), inv_mass: w[at][3], motion: motion(if w[at + 8][3] > w[at + 4][3] { at + 8 } else { at + 4 }) });
            }
            frames.push(frame);
        }
        Ok(frames)
    }
}
