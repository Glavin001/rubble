//! `--merge-stats`: after each frame, what the contact ingest's merge (`coupling.slang`
//! `ingest_merge`, one thread a chunk) had to do, read back from its buffers (waits: a
//! measurement, never in a timed run). Per frame: the chunks with records, the records, the
//! most a chunk had, the insertion sort's comparisons at worst (k(k-1)/2 a chunk, summed)
//! and at best (k-1), the manifold search's steps (exact: for each record, the manifolds it
//! compared before its match or all of them), the manifolds, and per warp of 32 chunks the
//! largest chunk's share summed over warps (a warp runs as long as its longest lane), with a
//! histogram of records a chunk.

use engine_cuda::fracture_world::CudaFractureWorld;
use stress_layout::ingest_setup::Buffer;

/// Words of a `coupling.slang` `Record` (80 B): ids.y (the other body) at 1.
const RECORD_WORDS: usize = 20;

pub fn print(w: &CudaFractureWorld, frame: u32) -> anyhow::Result<()> {
    let e = |x: engine_exec::ExecError| anyhow::anyhow!("{x}");
    let f = &w.fracture;
    let n = f.dims.chunk_count as usize;
    let sort_buf = f.ingest_buffer(Buffer::Sort);
    let starts = f.read_words(sort_buf, 0, 2 * n + 1).map_err(e)?;
    let total = starts[n] as usize;
    let slots = f
        .read_words(sort_buf, (2 * n + 1) as u64, total)
        .map_err(e)?;
    let rec_buf = f.ingest_buffer(Buffer::Records);
    let records = f
        .read_words(rec_buf, 0, (rec_buf.bytes / 4) as usize)
        .map_err(e)?;
    let (mut chunks, mut most, mut worst, mut best, mut search, mut manifolds) =
        (0usize, 0usize, 0u64, 0u64, 0u64, 0u64);
    let mut warp_worst = 0u64;
    let mut warp_search = 0u64;
    let mut hist = [0usize; 8];
    for warp in (0..n).step_by(32) {
        let (mut ww, mut ws) = (0u64, 0u64);
        for k in warp..(warp + 32).min(n) {
            let (b, end) = (starts[k] as usize, starts[k + 1] as usize);
            let c = end.saturating_sub(b);
            hist[match c {
                0 => 0,
                1 => 1,
                2..=4 => 2,
                5..=8 => 3,
                9..=16 => 4,
                17..=32 => 5,
                33..=64 => 6,
                _ => 7,
            }] += 1;
            if c == 0 {
                continue;
            }
            chunks += 1;
            most = most.max(c);
            let wc = (c * (c - 1) / 2) as u64;
            worst += wc;
            best += (c - 1) as u64;
            // The search as the kernel runs it, over the sorted slots.
            let mut others: Vec<u32> = Vec::new();
            let mut steps = 0u64;
            for &slot in &slots[b..end] {
                let other = records[slot as usize * RECORD_WORDS + 1];
                match others.iter().position(|&o| o == other) {
                    Some(q) => steps += q as u64 + 1,
                    None => {
                        steps += others.len() as u64;
                        others.push(other);
                    }
                }
            }
            search += steps;
            manifolds += others.len() as u64;
            ww = ww.max(wc);
            ws = ws.max(steps);
        }
        warp_worst += ww;
        warp_search += ws;
    }
    println!(
        "merge frame {frame}: chunks {chunks}/{n} records {total} most {most} sort worst {worst} best {best} search {search} manifolds {manifolds} warps' longest: sort worst {warp_worst} search {warp_search} hist [0,1,2-4,5-8,9-16,17-32,33-64,65+] {hist:?}"
    );
    Ok(())
}
