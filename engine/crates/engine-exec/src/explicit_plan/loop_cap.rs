//! The explicit kernels' loop cap and the error for a flag read back
//! (`explicit_loop_cap.slang`).

/// The explicit kernels' loop cap (`EB_LOOP_CAP` in `explicit_beams.slang`, every
/// target): a loop whose bound is not a constant runs at most this many passes.
/// Far above any legitimate count (a few loops run on one lane over a whole
/// vehicle's beams: tens of thousands for a large vehicle), so a capped loop
/// computes what an uncapped one does.
pub const EXPLICIT_LOOP_CAP: u32 = 1 << 20;

/// The kernel's tag on a loop-cap flag (`EB_LOOP_CAP_TAG`): the flag is the tag
/// | the stopped loop's id (its `EB_END(ID, ..)` / `EB_PASS(ID, ..)`). Untagged, the flag is the loop's number in
/// its WGSL module (counting from 1): the frozen test modules
/// (`explicit_beams_baseline.slang`, `explicit_beams_ref.slang`), capped by
/// engine-webgpu's WGSL post-process.
pub const EXPLICIT_LOOP_CAP_TAG: i32 = 1 << 24;

/// The error for a loop-cap flag read back from gAcc ([`ExplicitLayout::loop_cap_flag`];
/// 0: none).
pub fn explicit_loop_cap_hit(flag: i32) -> Result<(), String> {
    if flag == 0 {
        return Ok(());
    }
    let place = if flag & EXPLICIT_LOOP_CAP_TAG != 0 {
        let id = flag & !EXPLICIT_LOOP_CAP_TAG;
        format!("the loop with id {id} (`rg -n 'EB_[A-Z_]*\\({id},|ebLoopCapHit\\({id}\\)' engine/slang/kernels`)")
    } else {
        format!("a kernel loop (number {flag} in its WGSL module, counting from 1)")
    };
    // The flag names the highest stopped loop: past its own cap (EXPLICIT_LOOP_CAP passes,
    // or a barrier loop's real maximum), or the first to find the frame's pass budget
    // spent (the passes were taken by all the loops before it).
    Err(format!(
        "{place} was stopped: at its cap ({EXPLICIT_LOOP_CAP} passes, or a barrier loop's \
         maximum) or when the frame's pass budget ran out; that frame's results are invalid \
         (a runaway loop: a corrupt count or bound)"
    ))
}

/// The loop census (measurement only; `explicit_loop_cap.slang` `ebCensus`, built from
/// `explicit_beams_census.slang`): loop ids it counts.
pub const LOOP_CENSUS_IDS: usize = 2048;
/// The census region's mark (its first word), `EB_LOOP_CENSUS_MAGIC`.
pub const LOOP_CENSUS_MAGIC: i32 = 0x4345_4E53;

/// The census region (RUBBLE_LOOP_CENSUS=1): appended to gAcc right after the loop-cap
/// flag at byte `cap` and marked; per loop id two words (entries, passes). Only where the
/// flag is gAcc's last word (else an error: the region would overlap another).
pub fn loop_census_pad(acc: &mut Vec<u8>, cap: u64) -> Result<(), String> {
    let end = cap as usize + 4;
    if acc.len() != end {
        return Err(format!(
            "loop census: the loop-cap flag (byte {cap}) is not gAcc's last word ({} bytes)",
            acc.len()
        ));
    }
    acc.extend_from_slice(&LOOP_CENSUS_MAGIC.to_le_bytes());
    acc.resize(end + 4 + 8 * LOOP_CENSUS_IDS, 0);
    Ok(())
}

/// The census read back (gAcc's words): per loop id with any count, (id, entries, passes)
/// since the counts were last zeroed. None without the mark.
pub fn loop_census_read(acc: &[u32], cap: u64) -> Option<Vec<(u32, u32, u32)>> {
    let at = cap as usize / 4 + 1;
    if acc.get(at).copied() != Some(LOOP_CENSUS_MAGIC as u32)
        || acc.len() < at + 1 + 2 * LOOP_CENSUS_IDS
    {
        return None;
    }
    Some(
        (0..LOOP_CENSUS_IDS)
            .map(|id| (id as u32, acc[at + 1 + 2 * id], acc[at + 2 + 2 * id]))
            .filter(|&(_, e, p)| e != 0 || p != 0)
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The region after the flag, marked; the read finds a count written at an id's words;
    /// a flag that is not the last word refuses the region.
    #[test]
    fn loop_census_region() {
        let mut acc = vec![0u8; 16];
        loop_census_pad(&mut acc, 12).unwrap();
        let mut w: Vec<u32> = acc
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        w[4 + 1 + 2 * 7] = 3;
        w[4 + 2 + 2 * 7] = 51;
        assert_eq!(loop_census_read(&w, 12), Some(vec![(7, 3, 51)]));
        let mut short = vec![0u8; 20];
        assert!(loop_census_pad(&mut short, 12).is_err());
    }
}
