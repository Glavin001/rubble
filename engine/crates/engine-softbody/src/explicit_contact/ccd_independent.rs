//! A failed group must not force every other impact into rigid motion.
//! Solve each connected component on its own sparse state. Publish its
//! velocity, drift and warm starts together only after a full scene test.
use super::{group, CcdPair, CcdStats, State, Vec3, Warm};
use std::collections::{BTreeMap, BTreeSet};

type Key = (usize, u32);
pub(in super::super) type Certified = BTreeMap<usize, [Vec3; 4]>;

fn components(pairs: &[CcdPair], hits: &[(usize, f32)]) -> Vec<Vec<usize>> {
    let mut incident = BTreeMap::<Key, Vec<usize>>::new();
    for &(q, _) in hits {
        for key in pairs[q].k {
            incident.entry(key).or_default().push(q);
        }
    }
    let mut seen = BTreeSet::new();
    let mut groups = Vec::new();
    for &(first, _) in hits {
        if !seen.insert(first) {
            continue;
        }
        let mut part = vec![first];
        let mut i = 0;
        while i < part.len() {
            for k in pairs[part[i]].k {
                if let Some(neighbors) = incident.remove(&k) {
                    part.extend(neighbors.into_iter().filter(|q| seen.insert(*q)));
                }
            }
            i += 1;
        }
        part.sort_unstable();
        groups.push(part);
    }
    groups
}

fn gather<T: Copy>(x: &[Vec<T>], keys: &[Key]) -> Vec<Vec<T>> {
    vec![keys.iter().map(|&(b, i)| x[b][i as usize]).collect()]
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn project(
    pairs: &[CcdPair],
    x0: &State,
    end: &mut State,
    vel: &mut State,
    mass: &[Vec<f32>],
    inv: &[Vec<f32>],
    h: f32,
    st: &mut CcdStats,
    collide: &dyn Fn(&State) -> Vec<(usize, f32)>,
    pre: &State,
    warm: &mut Warm,
) -> Certified {
    let mut clear = Certified::new();
    if pre.len() != vel.len() || warm.vf.len() != vel.len() {
        return clear;
    }
    let hits = collide(end);
    let parts = components(pairs, &hits);
    if parts.len() < 2 {
        return clear;
    }
    let mut proposed = end.to_vec();
    let mut changed = Vec::new();
    let mut impulses = Vec::new();
    let mut count = 0;
    for part in parts {
        if part.len() > group::LIMIT {
            continue;
        }
        let keys: Vec<_> = part
            .iter()
            .flat_map(|&q| pairs[q].k)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let local: Vec<_> = part
            .iter()
            .map(|&q| CcdPair {
                k: pairs[q]
                    .k
                    .map(|k| (0, keys.binary_search(&k).unwrap() as u32)),
                ..pairs[q]
            })
            .collect();
        let mut trial = Warm {
            vf: gather(&warm.vf, &keys),
            moving_enabled: true,
            ..Default::default()
        };
        let mut post = gather(vel, &keys);
        let mut drift = gather(end, &keys);
        // Every listed pair gets the fixed-plane certificate in project.
        // New pairs are checked once on the combined proposal below.
        let listed = |_: &State| (0..part.len()).map(|q| (q, 0.)).collect();
        if !super::project(
            &local,
            &gather(x0, &keys),
            &mut drift,
            &mut post,
            &gather(mass, &keys),
            &gather(inv, &keys),
            h,
            &mut CcdStats::default(),
            &listed,
            &gather(pre, &keys),
            &mut trial,
        ) {
            continue;
        }
        count += 1;
        for (i, &(b, k)) in keys.iter().enumerate() {
            proposed[b][k as usize] = drift[0][i];
            changed.push((b, k as usize, post[0][i]));
        }
        for (&q, p) in part.iter().zip(&local) {
            clear.insert(q, p.k.map(|(_, i)| drift[0][i as usize]));
            if trial.touched_next.contains(&p.k) {
                impulses.push((pairs[q].k, trial.next.get(&p.k).copied()));
            }
        }
    }
    if clear.is_empty() {
        return clear;
    }
    let original: BTreeSet<_> = hits.iter().map(|&(q, _)| q).collect();
    if collide(&proposed)
        .iter()
        .any(|(q, _)| !original.contains(q))
    {
        return Certified::new();
    }
    st.zones += count;
    st.zone_nodes += changed.len() as u64;
    for (b, i, v) in changed {
        end[b][i] = proposed[b][i];
        vel[b][i] = v;
    }
    for (k, j) in impulses {
        warm.touched_next.insert(k);
        if let Some(j) = j {
            *warm.next.entry(k).or_default() += j;
        }
    }
    // If a later zone moves even one endpoint, the caller retests the
    // pair. A certificate belongs to this precise straight drift only.
    clear
}
