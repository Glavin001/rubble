//! The warm-start hash's size: heads (one word a slot) or records (four words a slot, one
//! record per previous-step manifold), within the pre-CSR region of `gConstraintIds`.

use super::constraint_id_cap;
use engine_schema::WorldCapacity;

/// The most record slots the pre-CSR region reserves: half the contact capacity (at
/// least 4x the bodies), the table the region has always held.
pub fn max_record_slots(c: &WorldCapacity) -> u32 {
    (c.max_contacts.max(256) / 2)
        .max(4 * c.max_bodies)
        .max(1024)
        .next_power_of_two()
        .min(constraint_id_cap(c) / 4)
}

/// Warm hash size in slots: one word per slot (heads), or four-word record
/// slots (one record per previous-step manifold), within the pre-CSR region.
/// A record table holds at least 3x the previous step's manifolds (load at most 1/3: a
/// 64-slot linear probe first fails near load 0.55), never fewer than half the
/// contact points or 4x the bodies (the sizes when the manifold count is not known
/// yet). The table is cleared and rebuilt every step, so its size may change between
/// steps and no lookup depends on it.
///
/// `bodies` and `prev_contacts` are at most the capacity's ([`constraint_id_words`]
/// holds the largest table). Limit: the table never exceeds that region
/// ([`max_record_slots`]), so more than about 0.4 x `max_record_slots` live manifolds
/// raise `OVERFLOW_WARM_HASH`; raise `max_contacts` to raise it.
pub fn warm_hash_slots(
    c: &WorldCapacity,
    bodies: u32,
    prev_contacts: u32,
    manifolds: u32,
    record: bool,
) -> u32 {
    let ids_len = constraint_id_cap(c);
    if record {
        (prev_contacts / 2)
            .max(4 * bodies)
            .max(manifolds.saturating_mul(3))
            .max(1024)
            .min(max_record_slots(c))
            .next_power_of_two()
    } else {
        const MAX_WARM_HASH: u32 = 1 << 21;
        prev_contacts
            .saturating_mul(4)
            .max(1024)
            .next_power_of_two()
            .min(ids_len)
            .min(MAX_WARM_HASH)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid_plan::constraint_id_words;

    /// The record warm hash is sized by what is inserted into it (manifolds), not by contact
    /// points: the brick ring's collapse loses points (1.17M -> 0.935M) while manifolds rise
    /// (214k -> 299k), and halving the table to 524,288 slots overflowed the 64-slot probe.
    #[test]
    fn record_hash_follows_manifolds_not_points() {
        let ring = WorldCapacity {
            max_bodies: 131072,
            max_colliders: 262144,
            max_contacts: 2097152,
            max_joints: 64,
            ..WorldCapacity::small()
        };
        let slots = |bodies, contacts, manifolds| warm_hash_slots(&ring, bodies, contacts, manifolds, true);
        // Start of the wall's collapse: contacts / 2 already gives a big table.
        assert_eq!(slots(110_000, 1_170_000, 214_000), 1 << 20);
        // Late: the old rule gave 524,288 slots (load 0.57); 3 x manifolds keeps the table.
        assert_eq!(slots(110_000, 935_000, 299_000), 1 << 20);
        assert_eq!(slots(110_000, 1_035_000, 280_000), 1 << 20);
        // Load is at most 1/3 whenever the region can hold 3 x manifolds.
        for m in [1u32, 1000, 50_000, 100_000, 299_000, 349_000] {
            let n = slots(1000, m, m);
            assert!(n.is_power_of_two() && 3 * u64::from(m) <= u64::from(n).max(3 * 1024), "{m}: {n}");
        }
        // Box Pile 32k: ~3 manifolds a body. The 4 x bodies floor alone loaded 0.76.
        let pile = WorldCapacity {
            max_bodies: 32768,
            max_contacts: 1 << 20,
            ..WorldCapacity::small()
        };
        let n = warm_hash_slots(&pile, 32768, 300_000, 100_000, true);
        assert!(100_000.0 / n as f64 <= 1.0 / 3.0, "{n}");
        // Never past the region reserved for it, however many manifolds are claimed.
        assert_eq!(slots(110_000, 2_000_000, u32::MAX), 1 << 20);
        assert_eq!(max_record_slots(&ring), 1 << 20);
        assert!(4 * max_record_slots(&ring) <= constraint_id_words(&ring));
        // Heads (the manifold-insert default) ignore manifolds.
        assert_eq!(
            warm_hash_slots(&ring, 1000, 50_000, 0, false),
            warm_hash_slots(&ring, 1000, 50_000, 40_000, false)
        );
        // With no manifold count yet the old sizes hold.
        assert_eq!(warm_hash_slots(&ring, 110_000, 935_000, 0, true), 1 << 19);
    }

    /// Wherever the old table already held 3 x manifolds the size is unchanged (so scenes
    /// that never came near overflow keep their table); elsewhere it only grows.
    #[test]
    fn record_hash_size_unchanged_unless_manifolds_need_more() {
        let old = |c: &WorldCapacity, bodies: u32, prev: u32| {
            (prev / 2)
                .max(4 * bodies)
                .max(1024)
                .next_power_of_two()
                .min(constraint_id_cap(c) / 4)
        };
        for (mb, mcon) in [(131072, 2097152), (32768, 1 << 20), (4096, 32768), (1024, 4096)] {
            let c = WorldCapacity { max_bodies: mb, max_contacts: mcon, ..WorldCapacity::small() };
            for bodies in [0, mb / 4, mb] {
                for prev in [256, mcon / 8, mcon / 2, mcon] {
                    for m in [0, prev / 8, prev / 4, prev / 2, prev] {
                        let (o, n) = (old(&c, bodies, prev), warm_hash_slots(&c, bodies, prev, m, true));
                        assert!(n >= o && n <= max_record_slots(&c));
                        if 3 * u64::from(m) <= u64::from(o) {
                            assert_eq!(n, o, "{bodies} {prev} {m}");
                        }
                    }
                }
            }
        }
    }
}
