//! The order a step's pose records are visited in (`World::frame`).

/// A step's pose records in body order. Slots are unique in a step's list, so a dense list
/// (most bodies moved) is placed by slot instead of sorted: a record index per slot (4 bytes,
/// not a 40-byte `Option` of the record), then the records read out in slot order. Records
/// past `body_slots` are dropped by the dense path and skipped by the caller either way.
pub(crate) fn order_records(records: &mut Vec<engine_webgpu::PoseRecord>, body_slots: usize) {
    // Already in body order, one per slot, all within the slots: nothing to do.
    if records.last().is_none_or(|r| (r.body() as usize) < body_slots)
        && records.is_sorted_by(|a, b| a.body() < b.body())
    {
        return;
    }
    if records.len() >= 1024 && records.len() * 4 >= body_slots {
        const NONE: u32 = u32::MAX;
        let mut at = vec![NONE; body_slots];
        for (k, r) in records.iter().enumerate() {
            if let Some(a) = at.get_mut(r.body() as usize) {
                *a = k as u32;
            }
        }
        let placed: Vec<engine_webgpu::PoseRecord> = at
            .iter()
            .filter(|&&k| k != NONE)
            .map(|&k| records[k as usize])
            .collect();
        *records = placed;
    } else {
        records.sort_unstable_by_key(|r| r.body());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_webgpu::PoseRecord;

    /// The ordering `frame` used before `order_records`: sorted when sparse, placed by slot in
    /// an `Option` table when dense.
    fn ordered_before(mut records: Vec<PoseRecord>, body_slots: usize) -> Vec<PoseRecord> {
        if records.len() >= 1024 && records.len() * 4 >= body_slots {
            let mut placed: Vec<Option<PoseRecord>> = vec![None; body_slots];
            for r in records.drain(..) {
                if let Some(p) = placed.get_mut(r.body() as usize) {
                    *p = Some(r);
                }
            }
            records.extend(placed.into_iter().flatten());
        } else {
            records.sort_unstable_by_key(|r| r.body());
        }
        records
    }

    #[test]
    fn records_come_out_in_body_order_as_before() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        for case in 0..60 {
            let slots = 1 + rnd(6000) as usize;
            // Distinct slots (a step's list), some past the world's slots; dense, sparse and
            // already sorted lists.
            let mut ids: Vec<u32> = (0..(slots as u32 + 50)).collect();
            for i in (1..ids.len()).rev() {
                ids.swap(i, rnd(i as u64 + 1) as usize);
            }
            ids.truncate(rnd(ids.len() as u64 + 1) as usize);
            if case % 3 == 0 {
                ids.sort_unstable();
            }
            let records: Vec<PoseRecord> = ids
                .iter()
                .map(|&b| PoseRecord {
                    position: [b as f32, 1.0, 2.0],
                    word: b | ((rnd(8) as u32) << 28),
                    rotation: [0.0, 0.0, 0.0, 1.0],
                })
                .collect();
            let expect = ordered_before(records.clone(), slots);
            let mut got = records;
            order_records(&mut got, slots);
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&got),
                bytemuck::cast_slice::<_, u8>(&expect),
                "case {case}: {} records, {slots} slots",
                got.len()
            );
        }
    }
}
