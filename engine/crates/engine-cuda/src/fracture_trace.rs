//! What each launch of a fracture frame left, for finding a kernel whose result depends on the
//! order its threads ran in: two runs of one frame, their lines compared, the first line that
//! differs is the kernel's. A diagnostic (it waits after every launch and reads the buffers).
//!
//! Lists filled through an atomic counter hold the same entries in another order from run to
//! run, and that is no fault. So the strike window is hashed as its pieces by their chunk, each
//! with its sides in the order `fr_sw_step` adds them, the places in the lists left out.

use engine_exec::ExecError;
use stress_layout::fracture as fr;
use stress_layout::fracture_setup::Buffer;
use stress_layout::portable::{fnv1a, FNV_START};

use crate::fracture_host::CudaFracture;

#[derive(Default)]
pub struct Trace {
    /// Launches still to trace.
    pub left: u32,
    pub lines: Vec<String>,
    /// The window's pieces as `fr_sw_gate` left them: a line a side.
    pub sides: Vec<String>,
}

const PIECES: usize = fr::SW_HEAD as usize;
const PIECE: usize = 16;
const SIDE: usize = fr::SW_SIDE as usize;

/// `RUBBLE_CUDA_FRACTURE_DIR` (a measurement): `dir/{module}.{entry}.fatbin` in place of this
/// build's kernel, where there is one.
pub(crate) fn other_kernel(name: &str) -> Option<Vec<u8>> {
    let dir = std::env::var_os("RUBBLE_CUDA_FRACTURE_DIR")?;
    let image = std::fs::read(std::path::Path::new(&dir).join(format!("{name}.fatbin"))).ok()?;
    eprintln!("RUBBLE_CUDA_FRACTURE_DIR: {name}");
    Some(image)
}

impl CudaFracture {
    /// Trace the coming `launches` launches.
    pub fn trace(&mut self, launches: u32) {
        self.tracing = Some(Trace { left: launches, ..Default::default() });
    }

    /// The last strike window's record (waits); `None` without the window.
    pub fn strike_window(&self) -> Result<Option<fr::StrikeWindow>, ExecError> {
        if self.params.sw_steps == 0 {
            return Ok(None);
        }
        let words = self.read_words(self.own(Buffer::Window), 0, 4 * fr::SW_HEAD as usize)?;
        let rows: Vec<[f32; 4]> = words.chunks_exact(4).map(|r| std::array::from_fn(|i| f32::from_bits(r[i]))).collect();
        Ok(Some(fr::StrikeWindow::read(&rows)))
    }

    pub fn take_trace(&mut self) -> Option<Trace> {
        self.tracing.take()
    }

    pub(crate) fn traced(&mut self, entry: &'static str) -> Result<(), ExecError> {
        let Some(mut t) = self.tracing.take() else { return Ok(()) };
        if t.left > 0 {
            t.left -= 1;
            let all = |b: crate::fracture_host::DevBuf| self.read_words(b, 0, (b.bytes / 4) as usize);
            let engine = self.engine();
            let l = self.layout;
            let work = all(self.buffer(Buffer::Work))?;
            let mut line = format!("{entry:<18}");
            for (name, words) in [
                ("bodies", all(engine.bodies)?),
                ("rows", all(engine.contacts)?),
                ("alive", work[l.w_alive() as usize..(l.w_alive() + l.e) as usize].to_vec()),
                ("body", work[l.w_body() as usize..(l.w_body() + l.n) as usize].to_vec()),
                ("lp", all(self.buffer(Buffer::Lp))?),
            ] {
                line += &format!(" {name} {:08x}", fnv1a(FNV_START, &words) as u32);
            }
            if self.params.sw_steps != 0 {
                let sides = self.window_sides(&all(self.buffer(Buffer::Window))?);
                let h = sides.iter().fold(FNV_START, |h, s| fnv1a(h, &s.bytes().map(u32::from).collect::<Vec<_>>()));
                line += &format!(" window {:08x} ({} sides)", h as u32, sides.len());
                if entry == "fr_sw_gate" {
                    t.sides = sides;
                }
            }
            t.lines.push(line);
        }
        self.tracing = Some(t);
        Ok(())
    }

    /// Each piece of the window and its sides, a line each, by the pieces' chunks; empty before
    /// `fr_sw_gate` and while nothing is struck.
    fn window_sides(&self, w: &[u32]) -> Vec<String> {
        let rec = |i: usize| -> [u32; 4] { std::array::from_fn(|k| w[4 * i + k]) };
        let n = rec(1)[0] as usize;
        let room = self.params.sw_pieces as usize;
        if n > room {
            return Vec::new();
        }
        let chunk = |j: usize| rec(PIECES + PIECE * j + 5)[3];
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&j| chunk(j));
        let hex = |r: &[u32]| r.iter().map(|x| format!("{x:08x}")).collect::<Vec<_>>().join(" ");
        let mut out = Vec::new();
        for j in order {
            let at = PIECES + PIECE * j;
            let mut words: Vec<u32> = (0..PIECE).flat_map(|k| rec(at + k)).collect();
            let base = std::mem::take(&mut words[4 * 2 + 3]) as usize;
            let sides = (rec(at + 4)[3] & 0xffff) as usize;
            out.push(format!("chunk {} piece {}", chunk(j), hex(&words)));
            for e in base..base + sides {
                let o = PIECES + PIECE * room + SIDE * e;
                let mut s: Vec<u32> = (0..SIDE).flat_map(|k| rec(o + k)).collect();
                let other = (s[3] & 0x1fff_ffff) as usize;
                s[3] &= 0xe000_0000;
                s[4 * 11..].fill(0); // `fr_sw_pull`'s, before its first substep
                out.push(format!("chunk {} side {} other {} {}", chunk(j), e - base, if other < n { chunk(other) } else { u32::MAX }, hex(&s)));
            }
        }
        out
    }
}
