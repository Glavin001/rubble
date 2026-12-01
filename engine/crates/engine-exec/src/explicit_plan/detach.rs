//! Detach conditions on collision triangles in the GPU's records (spec §18.5,
//! `engine_softbody::explicit_tri_detach`; the kernels' `triangleDead`).

use engine_softbody::explicit_beams::ExplicitBeams;

/// A break record's slot naming a triangle's detach conditions (spec §18.5): bit 31 and
/// the conditions' offset in gLists (the kernels' `TRI_DETACH`). u32::MAX stays "none".
pub const DETACH_SLOT: u32 = 0x8000_0000;

/// Triangle `t`'s break record (spec §18): its four beams as global indices, and with
/// detach conditions (§18.5) a free slot naming them as [`DETACH_SLOT`] | their offset in
/// `list` (the record's length, then each condition's global beams and u32::MAX;
/// [`place_detach_lists`] moves the offsets into gLists).
pub(super) fn tri_break_record(
    v: &ExplicitBeams,
    t: usize,
    beam_off: u32,
    list: &mut Vec<u32>,
) -> [u32; 4] {
    let l = v.tri_breaks.get(t).copied().unwrap_or([u32::MAX; 4]);
    let mut g = l.map(|j| if j == u32::MAX { j } else { beam_off + j });
    let conds = v.tri_detach.get(t).map_or(&[][..], |c| &c[..]);
    if !conds.is_empty() {
        let free = g.iter().position(|&j| j == u32::MAX).expect(
            "a triangle with detach conditions keeps a free slot (ExplicitBeams::tri_detach)",
        );
        g[free] = DETACH_SLOT | list.len() as u32;
        list.push(conds.iter().map(|c| c.len() as u32 + 1).sum());
        for c in conds {
            list.extend(c.iter().map(|&j| beam_off + j));
            list.push(u32::MAX);
        }
    }
    g
}

/// The detach records at the end of gLists, their slots pointed at them.
pub(super) fn place_detach_lists(recs: &mut [[u32; 4]], detach: Vec<u32>, lists: &mut Vec<u32>) {
    if detach.is_empty() {
        return;
    }
    let at = lists.len() as u32;
    lists.extend(detach);
    for j in recs.iter_mut().flatten() {
        if *j != u32::MAX && *j & DETACH_SLOT != 0 {
            *j += at;
        }
    }
}
