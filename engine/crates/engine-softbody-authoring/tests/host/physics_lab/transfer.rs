//! V3. Independently predict load sharing, sequential release and free
//! motion with unequal mount stiffness, changed capacities and link order.
//! This bracket has no ground contact or gravity and one free 1 kg node.
use crate::invariants_common::{jplain, node, system};
use engine_softbody::explicit_beams::{NODE_IMMOVABLE, STEP};
use glam::Vec3;

fn pull(axis: Vec3, k: [f32; 2], ratings: [f32; 2], reverse: bool) {
    let at = |x: f32| axis * x;
    let nodes = vec![
        node(at(-0.25), 1., NODE_IMMOVABLE),
        node(at(-0.50), 1., NODE_IMMOVABLE),
        node(Vec3::ZERO, 1., 0),
    ];
    let mut links: Vec<_> = (0..2)
        .map(|i| {
            jplain(
                i as u32,
                2,
                k[i],
                300.,
                (i + 1) as f32 * 0.25,
                f32::INFINITY,
                ratings[i],
            )
        })
        .collect();
    if reverse {
        links.reverse();
    }
    let mut s = system(nodes, links);
    let sum = k[0] + k[1];
    // Parallel springs share travel. The first break is at the smaller
    // strength/stiffness ratio. The backup must survive taking the full load.
    let first = usize::from(ratings[1] / k[1] < ratings[0] / k[0]);
    let last = 1 - first;
    let threshold = sum * ratings[first] / k[first];
    let retained = (threshold + ratings[last]) / 2.;
    assert!(threshold < retained);
    let mut prev = 0.;
    let mut released = [false; 2];
    for (stage, target) in [threshold * 0.6, retained, 0., ratings[last] * 1.1]
        .into_iter()
        .enumerate()
    {
        let df = (target - prev) / 2000.;
        for step in 1..=2400 {
            let f = prev + df * step.min(2000) as f32;
            s.nodes[2].force += at(f);
            s.step_nodes();
            for n in &mut s.nodes {
                n.force = Vec3::ZERO;
            }
            s.step_rest();
            for beam in &s.beams {
                let site = beam.a as usize;
                if beam.broken != released[site] {
                    let expected = if site == first {
                        threshold
                    } else {
                        ratings[last]
                    };
                    assert_eq!(stage, if site == first { 1 } else { 3 });
                    // Under a linear ramp the two damping forces share
                    // equally, not in proportion to stiffness. k*x + c*v
                    // differs from static share by (c - 2*c*k/sum)*v,
                    // v = dF/dt / sum. Allow two load steps for sampling.
                    let lag = if site == first {
                        (300. - 600. * k[first] / sum).abs() * df.abs() / (STEP * k[first])
                    } else {
                        0.
                    };
                    assert!(
                        (f - expected).abs() <= lag + 2. * df.abs() + 0.05,
                        "site {site}: {f} vs {expected}"
                    );
                    assert!(beam.broken, "mount healed");
                    released[site] = true;
                }
            }
            if released[last] {
                break;
            }
        }
        assert_eq!(released[first], stage >= 1);
        assert_eq!(released[last], stage == 3);
        if stage < 3 {
            for beam in &s.beams {
                if !beam.broken {
                    let share = if stage == 0 {
                        k[beam.a as usize] / sum
                    } else {
                        1.
                    };
                    assert!(
                        (beam.force.abs() - target * share).abs() < 1.,
                        "wrong load redistribution"
                    );
                }
            }
            let expected = target / if stage == 0 { sum } else { k[last] };
            assert!((s.nodes[2].pos - at(expected)).length() < 1. / k[last]);
        }
        prev = target;
    }
    // Both mounts are gone. A hidden positional constraint or dashpot
    // would change the ballistic trajectory even with both flags set.
    assert!(s.nodes[2].force.length() < 0.01);
    let (x, v) = (s.nodes[2].pos, s.nodes[2].vel);
    assert!(v.dot(axis) > 0.);
    for i in 1..=80 {
        s.step_nodes();
        for n in &mut s.nodes {
            n.force = Vec3::ZERO;
        }
        s.step_rest();
        let distance = v * (i as f32 * STEP);
        let rounding = (x.length() + distance.length()) * (i as f32 + 2.) * f32::EPSILON;
        assert!((s.nodes[2].pos - x - distance).length() <= rounding);
        assert!(s.beams.iter().all(|b| b.broken));
    }
}

#[test]
fn release_follows_extension_and_surviving_load_path() {
    for reverse in [false, true] {
        for axis in [Vec3::X, -Vec3::Y, Vec3::Z] {
            pull(axis, [80_000., 120_000.], [200., 1_000.], reverse);
            pull(axis, [90_000., 60_000.], [1_200., 180.], reverse);
        }
    }
}

#[test]
fn breakaway_chain_modes_and_scale() {
    use crate::invariants_common::{chain, cpu};
    chain::variations(&cpu);
}
