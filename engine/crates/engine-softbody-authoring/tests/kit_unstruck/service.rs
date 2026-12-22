use engine_softbody::{BeamKind, SoftVehicleDesc};
use std::collections::{BTreeMap, VecDeque};

// The effective proof strain is F/(kL). The smallest steel yield stress
// present in the steel grade table is an upper target for the minimum
// strain, never a reason to increase section strength. A sparse graph can
// support less than that. Search the feasible interval by section balance.
struct Edge {
    index: usize,
    kl: f64,
    proof: f64,
    projection: f64,
    lo: usize,
    hi: usize,
}

const LIMIT: f64 = 180e6 / 210e9;
fn balance(n: usize, links: &[Edge], eps: f64) -> Option<Vec<f64>> {
    let mut residual = vec![vec![0.; n + 2]; n + 2];
    let mut demand = vec![0.; n];
    let (src, sink) = (n, n + 1);
    let floor = |b: &Edge| eps * b.kl;

    for b in links {
        let f = floor(b);
        let q = (b.proof - f) * b.projection;
        demand[b.lo] += q.min(0.);
        demand[b.hi] -= q.min(0.);
        residual[b.lo][b.hi] += q
            .max(0.)
            .max((LIMIT * b.kl - b.proof.max(f)) * b.projection);
        residual[b.hi][b.lo] += q.max(0.);
    }
    for (i, d) in demand.into_iter().enumerate() {
        residual[src][i] = d.max(0.);
        residual[i][sink] = (-d).max(0.);
    }
    let adjacency: Vec<Vec<usize>> = (0..n + 2)
        .map(|i| {
            (0..n + 2)
                .filter(|&j| residual[i][j] > 0. || residual[j][i] > 0.)
                .collect()
        })
        .collect();
    let original = residual.clone();
    loop {
        let mut prev = vec![usize::MAX; n + 2];
        prev[src] = src;
        let mut queue = VecDeque::from([src]);
        while let Some(i) = queue.pop_front() {
            if i == sink {
                break;
            }
            for &j in &adjacency[i] {
                if residual[i][j] > 1e-10 && prev[j] == usize::MAX {
                    prev[j] = i;
                    queue.push_back(j);
                }
            }
        }
        if prev[sink] == usize::MAX {
            break;
        }
        let mut amount = f64::INFINITY;
        let mut i = sink;
        while i != src {
            amount = amount.min(residual[prev[i]][i]);
            i = prev[i];
        }
        i = sink;
        while i != src {
            residual[prev[i]][i] -= amount;
            residual[i][prev[i]] += amount;
            i = prev[i];
        }
    }
    if residual[src].iter().sum::<f64>() > 1e-7 {
        return None;
    }
    let values = links
        .iter()
        .map(|b| {
            let min = floor(b);
            let change = residual[b.hi][b.lo] - original[b.hi][b.lo];
            let spare = (b.proof - min).max(0.);
            let initial = b.proof.max(min);
            if change == 0. {
                initial
            } else if change < 0. {
                initial + spare * change / original[b.hi][b.lo]
            } else {
                initial + (LIMIT * b.kl - initial).max(spare) * change / original[b.lo][b.hi]
            }
        })
        .collect();
    Some(values)
}
pub(super) fn apply(desc: &mut SoftVehicleDesc) {
    for name in ["kit_midsize_body", "kit_midsize_hood"] {
        let group = desc.node_groups.iter().position(|s| s == name).unwrap() as u32 + 1;
        let mut levels = BTreeMap::new();
        let mut links = Vec::new();
        for (i, b) in desc.beams.iter().enumerate() {
            let [a, z] = [b.a as usize, b.b as usize];
            if desc.nodes[a].self_group != group
                || desc.nodes[z].self_group != group
                || b.kind != BeamKind::Normal
                || !b.deform.is_finite()
                || !b.strength.is_infinite()
                || b.break_group != 0
                || b.precompression != 1.0
            {
                continue;
            }
            let za = desc.nodes[a].position[2] as f64;
            let zb = desc.nodes[z].position[2] as f64;
            if za == zb {
                continue;
            }
            let l = desc.rest_length(b) as f64;
            let mut id = |v: f64| {
                let next = levels.len();
                *levels.entry(v.to_bits()).or_insert(next)
            };
            links.push(Edge {
                index: i,
                kl: l * b.spring as f64,
                proof: b.deform as f64,
                projection: (za - zb).abs() / l,
                lo: id(za.min(zb)),
                hi: id(za.max(zb)),
            });
        }
        let mut low = 0.;
        // Maximise one common lower bound. Preserve the longitudinal
        // capacity at every cut, checked independently after f32 rounding.
        let mut high = LIMIT;
        for _ in 0..40 {
            let mid = (low + high) * 0.5;
            if balance(levels.len(), &links, mid).is_some() {
                low = mid;
            } else {
                high = mid;
            }
        }
        let values = balance(levels.len(), &links, low).unwrap();
        let mut net = vec![0.; levels.len()];
        let mut changed = 0;
        let mut max_drop = 0f64;
        for (e, f) in links.iter().zip(values) {
            let beam = &mut desc.beams[e.index];
            assert!(f.is_finite() && f > 0.);
            let delta = ((f as f32) as f64 - e.proof) * e.projection;
            net[e.lo] += delta;
            net[e.hi] -= delta;
            max_drop = max_drop.max(1. - f / e.proof);
            if beam.deform != f as f32 {
                changed += 1;
                beam.deform = f as f32;
                if let Some(j) = beam.jbeam.as_mut() {
                    j.deform = beam.deform;
                }
            }
        }
        assert!(
            net.iter().all(|x| x.abs() < 0.01),
            "unbalanced section reaction in N: {net:?}"
        );
        println!("{name} floor {low} changed {changed} max donor loss {max_drop}");
    }
}
