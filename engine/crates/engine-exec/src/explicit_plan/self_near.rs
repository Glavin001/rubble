//! Self-collision's near list switch ([`PERF_SELF_NEAR`]; the kernel's
//! explicit_beams_selfsplit.slang; docs/measurements/car-step-floor.md §7, with why it is
//! exact) and the word after [`super::W_BEAM_ORDER`] that carries it with the other switches the
//! perf word has no bit for.

use super::{FramePlanner, PERF_FLEET_WALK_BOX, PERF_SELF_BY_TRIANGLE};

/// The switches kept in the word after [`super::W_BEAM_ORDER`], one bit up, not in the perf
/// word.
pub(super) const PERF_PAD_FLAGS: u32 = PERF_FLEET_WALK_BOX | PERF_SELF_BY_TRIANGLE;

/// Kept as bit 28 of the word after [`super::W_BEAM_ORDER`] (bit 31 is a measurement's): on the
/// self split's paths (the wide passes' list kernel, the self split's step and members'
/// steps), a building step's pairs dispatch also lists the kept pairs that could make a
/// contact while no tracked node moves more than a skin from the build and the nodes' relative
/// speeds stay under a cap (the near list), and the steps that reuse the list test only those
/// while both hold. The same hits, so the same results bit for bit. On by default;
/// `RUBBLE_SELF_NEAR=0` turns it off.
pub const PERF_SELF_NEAR: u32 = 1 << 30;

/// That word's switch bits for `flags`: [`PERF_PAD_FLAGS`] one bit up, [`PERF_SELF_NEAR`] two
/// down.
pub(super) fn pad_bits(flags: u32) -> u32 {
    (flags & PERF_PAD_FLAGS) << 1 | (flags & PERF_SELF_NEAR) >> 2
}

/// The perf flags that word carries.
pub(super) fn pad_flags(word: u32) -> u32 {
    (word >> 1 & PERF_PAD_FLAGS) | (word << 2 & PERF_SELF_NEAR)
}

/// The bits of that word that hold switches.
pub(super) const PAD_SWITCH_BITS: u32 = PERF_PAD_FLAGS << 1 | PERF_SELF_NEAR >> 2;

/// The switches on at start: [`PERF_SELF_BY_TRIANGLE`] and [`PERF_SELF_NEAR`], on by default
/// (car-step-floor.md §7: bit for bit, no matrix row slower on the Mac or CUDA);
/// `RUBBLE_SELF_BY_TRIANGLE=0`, `RUBBLE_SELF_NEAR=0` turn them off.
pub(super) fn pad_defaults() -> u32 {
    let on = |name: &str, flag: u32| {
        if std::env::var(name).as_deref() == Ok("0") {
            0
        } else {
            flag
        }
    };
    on("RUBBLE_SELF_BY_TRIANGLE", PERF_SELF_BY_TRIANGLE) | on("RUBBLE_SELF_NEAR", PERF_SELF_NEAR)
}

impl FramePlanner {
    /// [`PERF_SELF_NEAR`] on or off, the other switches kept.
    pub fn set_self_near(&mut self, on: bool) {
        let f = self.perf_flags();
        self.set_perf_flags(if on {
            f | PERF_SELF_NEAR
        } else {
            f & !PERF_SELF_NEAR
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_word_round_trips() {
        for f in [
            0,
            PERF_SELF_NEAR,
            PERF_PAD_FLAGS,
            PERF_PAD_FLAGS | PERF_SELF_NEAR,
        ] {
            assert_eq!(pad_flags(pad_bits(f)), f);
            assert_eq!(pad_bits(f) & !PAD_SWITCH_BITS, 0);
        }
        // (Bit 31 of the word, a measurement's, and the low ablation bits stay apart.)
        assert_eq!(PAD_SWITCH_BITS & (1 << 31 | 0xFFFF), 0);
    }
}
