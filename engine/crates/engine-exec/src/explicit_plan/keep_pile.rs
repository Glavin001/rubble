//! The kept candidates' layout: on piles ([`super::PERF2_FLEET_KEEP_PILE`]; engine/docs/measurements/fleet-tests-scale.md,
//! the kernels' fkPile in explicit_beams_fleet.slang) and with car-against-car detection hoisted out of the
//! substep loop ([`super::PERF2_FLEET_HOIST`]; engine/docs/hoisted-detection.md, explicit_beams_fleet_hoist.slang).
//! Their switches and settings live in the word after the beam order: its table is `carried.rs`.

/// Words of the fleet's gNext region after the levels' ([`super::PERF2_FLEET_KEEP_PILE`], the kernel's fkCoverAt):
/// the epoch of the pile build that wrote it, then per vehicle a build's covered partners, a count and
/// [`super::vv_room`] entries. (At the region's end: a state saved before them reads zeros there, a stale epoch, so its
/// first pass with the switch builds.)
pub const fn fleet_pile_words(nv: usize) -> usize {
    1 + nv * (super::vv_room(nv) + 1)
}

/// Words of gAcc after the fleet's ([`super::fleet_acc_words`]) and before the loop-cap word that
/// [`super::PERF2_FLEET_HOIST`] takes (the kernel's fhSlack, fhGroup, fhCheck): one unused (a layout saved
/// before them has its loop-cap word there), per node its slack (float bits), per contact group 8
/// accumulators, 4 counters. Only with vehicle contact's kept candidates' regions (two vehicles or more
/// and a pair list).
pub const fn hoist_acc_words(nodes: usize, nv: usize) -> usize {
    1 + nodes + 8 * nv + 4
}

/// [`hoist_acc_words`] when the kept candidates' regions exist (`pairs`: the upload has a pair list), else 0:
/// after the fleet's own gAcc words.
pub const fn hoist_words_if(pairs: bool, nodes: usize, nv: usize) -> usize {
    if pairs {
        hoist_acc_words(nodes, nv)
    } else {
        0
    }
}

/// [`super::state_words`]' row of [`super::PERF2_FLEET_HOIST`]'s invariant check (on with
/// [`super::FramePlanner::set_fleet_hoist_check`]): the pairs inside today's box test, counted the same way by
/// today's walk and by the kept list's tests (the kernels' fhCheckAt(0)). Empty without it.
pub fn hoist_check_words(layout: &super::ExplicitLayout, w: &[u32], acc: &[u32]) -> Vec<u32> {
    let at = w[super::W_VV_FLEET] as usize;
    if at == 0 || w[super::W_VV_TRI_PAIRS] == 0 || w[super::W_BEAM_ORDER + 1] & (1 << 25) == 0 {
        return Vec::new();
    }
    let nv = layout.spans.len();
    let c = at + super::fleet_acc_words(nv) + 1 + layout.total[0] as usize + 8 * nv;
    acc.get(c..c + 1).map(<[u32]>::to_vec).unwrap_or_default()
}

/// A fixture's gAcc for this build where [`hoist_acc_words`] were added since it was saved (CUDA's
/// portable fixtures keep their own layout): padded with zeros past the region's end. (Its loop-cap
/// word is the region's first, unused word.)
pub fn pad_hoist_acc(layout: &super::ExplicitLayout, bindings: &mut [Vec<u8>]) {
    let at = layout.words[super::W_VV_FLEET] as usize;
    if at != 0 && layout.words[super::W_VV_TRI_PAIRS] != 0 {
        let nv = layout.spans.len();
        let nodes = layout.total[0] as usize;
        let end = 4 * (at + super::fleet_acc_words(nv) + hoist_acc_words(nodes, nv));
        let acc = &mut bindings[super::BIND_ACC as usize];
        if acc.len() < end {
            acc.resize(end, 0);
        }
    }
}
