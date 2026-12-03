//! Measurement (FK_DEBUG=1): the kept candidates' control words and covers, split from
//! `explicit_beams_gpu.rs`.

use super::{plan, ExplicitBeamsGpu};

impl ExplicitBeamsGpu {
    /// Measurement (FK_DEBUG=1, with [`Self::take_fleet_keep_stats`]): why a list is or is
    /// not kept: the control words (the kernel's fkCtl), each vehicle's partners in the plan
    /// and of the last pass against the partners a build covers, and what the last build covered.
    pub(super) fn fleet_keep_debug(&self, next: &[u32], at: usize, ctl: usize) {
        let (w, nv, cover) = (&self.planner.words, self.layout.spans.len(), plan::FLEET_KEEP_COVER);
        let c = &next[ctl..ctl + plan::FLEET_CTL_WORDS];
        eprintln!("     fk ctl: mode {} valid {} epoch {} wait {} (streak {}) subs {} (over {}) pass {} builds {} reused {}", c[0], c[1], c[2], c[3] & 0xFFFF, c[3] >> 16, c[4] & 127, c[4] >> 7, c[14], c[5], c[6]);
        // The plan's adjacency (flAdjFirst, flAdjAt) and the last pass's bits (1 partners,
        // 4 a later copy of a pair); the build's cover (before four rows of nv + 1 and 9 · nv).
        let (adj, bits, covered) = (at + nv + 1, at + nv + 1 + 2 * w[49] as usize, ctl - 9 * nv - 4 * (nv + 1) - nv * (cover + 1));
        let count = |v: usize, mask: u32, want: u32| (next[at + v]..next[at + v + 1]).filter(|&e| next[bits + next[adj + e as usize] as usize] & mask == want).count();
        let per = |f: &dyn Fn(usize) -> usize| (0..nv).map(f).collect::<Vec<_>>();
        eprintln!("     fk partners in the plan (a build covers {cover}): {:?}; of the last pass: {:?}; covered at the last build: {:?}", per(&|v| count(v, 4, 0)), per(&|v| count(v, 5, 1)), per(&|v| next[covered + v * (cover + 1)] as usize));
        // (PERF_FLEET_KEEP_PILE: its covers after the levels' words, the first their build's
        // epoch; the allowance between vehicles and the nodes wild at the last build.)
        let pile = ctl + plan::FLEET_CTL_WORDS + plan::fleet_level_words(nv);
        let room = plan::vv_room(nv);
        let beams: Vec<u32> = bytemuck::cast_slice(&self.read(&self.bufs[4])).to_vec();
        let refs = w[plan::W_VV_FLEET_BOX] as usize + 4 * nv;
        let nodes = self.layout.total[0] as usize;
        let wild = (0..nodes).filter(|&n| beams[(refs + n) * 4 + 3] & 1 != 0).count();
        // (Each owner's pairs at the last build, past its share too: gAcc's fkAcc(v, FK_PAIRS).)
        let acc: Vec<u32> = bytemuck::cast_slice(&self.read(&self.bufs[5])).to_vec();
        let fk_acc = w[plan::W_VV_FLEET] as usize + nv * (plan::FLEET_OWN_WORDS + 1 + 1024) + plan::FLEET_CTL_WORDS;
        let pairs: Vec<u32> = (0..nv).map(|v| acc[fk_acc + 14 * v + 4]).collect();
        eprintln!("     fk pairs listed at the last build: {} (most an owner {})", pairs.iter().map(|&p| u64::from(p)).sum::<u64>(), pairs.iter().max().unwrap_or(&0));
        // (PERF_FLEET_HOIST's words, explicit_beams_fleet_track.slang fhBase: after fkAccCtl(4),
        // per node a slack, per group 8, then the check's counters. A vehicle's giant-triangle
        // tag (FH_GIANT) is current when it holds this pass: its group, when stale, sends every
        // pass to today's front without a build, fhDecide.)
        let fh = fk_acc + 14 * nv + 5;
        let check = fh + nodes + 8 * nv;
        let giant: Vec<u8> = (0..nv).map(|v| u8::from(acc[fk_acc + 14 * v] == (0x8000_0000 | c[14]))).collect();
        let tagged: Vec<u8> = (0..nv).map(|v| u8::from(acc[fk_acc + 14 * v] & 0x8000_0000 != 0)).collect();
        let stale: Vec<u32> = (0..nv).map(|v| acc[fk_acc + 14 * v + 3]).collect();
        let built: Vec<u32> = (0..nv).map(|v| acc[fk_acc + 14 * v + 2]).collect();
        eprintln!(
            "     fh: backoff left {} thrash {} streak {} over {}; giant now {:?} (ever {:?}); stale {:?}; built {:?}; group giant {:?} stale {:?}",
            acc[check + 1] as i32,
            acc[check + 2] as i32,
            acc[check + 3] as i32,
            acc[fk_acc + 14 * nv + 2] as i32,
            giant,
            tagged,
            stale,
            built,
            (0..nv).map(|g| acc[fh + nodes + 8 * g + 6]).collect::<Vec<_>>(),
            (0..nv).map(|g| acc[fh + nodes + 8 * g + 7]).collect::<Vec<_>>()
        );
        eprintln!(
            "     fk pile: epoch {} (list's {}), covered {:?}; allowance between vehicles {:.3} m; wild nodes at the build {wild} of {nodes}",
            next[pile],
            c[2],
            per(&|v| next[pile + 1 + v * (room + 1)] as usize),
            f32::from_bits(c[13])
        );
    }
}
