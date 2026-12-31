//! A light spring tip does not bound the work once the heavy rear corners
//! of the actual punch catch up. Predict the first such strike from free
//! drift, independently of the contact candidate list and recorded normal.
//! The isolated prediction is diagnostic. The actual tip and corner share
//! moving nodes, so check their coupled solve. No V7 energy credit.
use super::*;

struct Strike {
    ids: [(usize, usize); 4],
    weights: [f64; 4],
    normal: DVec3,
    bound: f64,
}

// Restricted to isolated interior face crossings on this upright sheet.
// The free endpoint must actually pass the metal, even at zero thickness.
// This is a witness, not a general continuous collision detector.
fn crossing(start: &[ExplicitBeams], free: &[ExplicitBeams], gap: f64) -> Option<Strike> {
    let mut result = None;
    for i in 1..free[1].nodes.len() {
        for face in &start[0].triangles {
            let [a, b, c] = face.nodes.map(|k| (0, k as usize));
            let ids = [a, b, c, (1, i)];
            let points = |t: f64| {
                ids.map(|(b, j)| {
                    let pos = |v: &ExplicitBeams| v.origin.as_dvec3() + v.nodes[j].pos.as_dvec3();
                    pos(&start[b]).lerp(pos(&free[b]), t)
                })
            };
            let normal = |[a, b, c, _]: [DVec3; 4]| (b - a).cross(c - a).normalize();
            let signed = |t| {
                let p = points(t);
                (p[3] - p[0]).dot(normal(p))
            };
            if signed(0.) <= gap || signed(1.) >= 0. {
                continue;
            }
            let (mut lo, mut hi) = (0., 1.);
            for _ in 0..48 {
                let t = (lo + hi) * 0.5;
                if signed(t) > gap {
                    lo = t
                } else {
                    hi = t
                }
            }
            let p = points(hi);
            let n = normal(p);
            let [a, b, c, x] = p;
            let area = (b - a).cross(c - a).length();
            let [r, s, t] = [
                (b - x).cross(c - x),
                (c - x).cross(a - x),
                (a - x).cross(b - x),
            ]
            .map(|q| q.dot(n) / area);
            if r.min(s).min(t) <= 0. {
                continue;
            }
            assert!(
                r.min(s).min(t) > 0.05 && result.is_none(),
                "not an isolated corner strike"
            );
            let weights = [-r, -s, -t, 1.];
            let sep: f64 = points(0.)
                .into_iter()
                .zip(weights)
                .map(|(p, w)| p.dot(n) * w)
                .sum();
            result = Some(Strike {
                ids,
                weights,
                normal: n,
                bound: (sep - gap).max(0.) / f64::from(STEP),
            });
        }
    }
    result
}

#[test]
fn first_rear_strike_matches_reduced_mass() {
    for x in [-0.135, 0.135] {
        for speed in [0.6, 15.] {
            let mut w = world(
                vec![sheet(), puncture::punch(x, 0.026, speed)],
                Quat::IDENTITY,
            );
            // The contact that velocity contact replaced (`Dat::velocity_laws`).
            w.continuous.as_mut().unwrap().velocity_laws = false;
            let mut flight = engine_softbody::torn_patch::TornProbe::new(&w).unwrap();
            // A different tip mass changes the number of simultaneous rows.
            assert_eq!(
                w.vehicles[1].nodes[0].mass, 0.005,
                "the two-row control requires the standard 5 g tip (unset RUBBLE_LAB_PROBE_TIP_G)"
            );
            let mut hit = false;
            for tick in 1..=50 {
                let mut free = w.vehicles.clone();
                for v in &mut free {
                    v.step_nodes()
                }
                let gap = f64::from(w.continuous.as_ref().unwrap().min_gap);
                let Some(row) = crossing(&w.vehicles, &free, gap) else {
                    assert!(flight.step_truss(&mut w).unwrap().is_none());
                    continue;
                };
                assert!(w.vehicles[0].beams.iter().all(|b| !b.broken));
                // A positive contact band alone cannot explain this event.
                let zero = crossing(&w.vehicles, &free, 0.).expect("actual free crossing");
                assert_eq!(zero.ids, row.ids);
                let base = &free[1].nodes[row.ids[3].1];
                assert!(base.mass > 0.24 && total_contact_work(&w) < 0.);
                let closing = |bodies: &[ExplicitBeams]| {
                    row.ids
                        .into_iter()
                        .zip(row.weights)
                        .map(|((b, i), a)| -a * row.normal.dot(bodies[b].nodes[i].vel.as_dvec3()))
                        .sum::<f64>()
                };
                let inv: f64 = row
                    .ids
                    .into_iter()
                    .zip(row.weights)
                    .map(|((b, i), a)| {
                        let node = &free[b].nodes[i];
                        assert!(!node.has(engine_softbody::explicit_beams::NODE_IMMOVABLE));
                        a * a / f64::from(node.mass)
                    })
                    .sum();
                let (pre, u) = (closing(&w.vehicles), closing(&free));
                // J = excess closing / inverse effective mass. Contact
                // work uses the average of pre-kick and final velocity.
                let j = (u - row.bound) / inv;
                let work = -0.5 * j * (pre + row.bound);
                let before = total_contact_work(&w);
                assert!(j > 0. && pre > 0.);
                let old = w.vehicles.clone();
                assert!(flight.step_truss(&mut w).unwrap().is_none());
                let measured = total_contact_work(&w) - before;
                let (coupled, node_work) = verify(&old, &free, &w.vehicles, &row, gap);
                eprintln!("lane {x}, step {tick}, rear mass {} kg, free closure {u:.5} m/s, isolated prediction {work:.5} J, coupled {coupled:.5} J, measured {measured:.5} J",base.mass);
                assert!((node_work - measured).abs() < 0.0001);
                hit = true;
                break;
            }
            assert_eq!(hit, speed > 1.);
        }
    }
}

// The solver turns the face normals while solving. Recover the final
// reaction directions from the two independent punch nodes and the three
// support weights of each from the sheet momentum change. Verify geometry,
// then solve the 2 x 2 system for the *magnitudes*. No DAT rows or counters.
fn verify(
    start: &[ExplicitBeams],
    free: &[ExplicitBeams],
    end: &[ExplicitBeams],
    corner: &Strike,
    gap: f64,
) -> (f64, f64) {
    let dp = |b: usize, i: usize| {
        let n = &end[b].nodes[i];
        (n.vel.as_dvec3() - free[b].nodes[i].vel.as_dvec3()) * f64::from(n.mass)
    };
    let rear = corner.ids[3].1;
    let tool = [dp(1, rear), dp(1, 0)];
    let [a, b] = tool.map(DVec3::normalize);
    let cos = a.dot(b);
    assert!(1. - cos * cos > 0.01);
    let mut weights = [vec![], vec![]];
    for i in 0..free[0].nodes.len() {
        let reaction = -dp(0, i);
        let f = (reaction.dot(a) - reaction.dot(b) * cos) / (1. - cos * cos);
        let g = reaction.dot(b) - f * cos;
        assert!(reaction.distance(a * f + b * g) < 1e-6);
        for (k, j) in [f, g].into_iter().enumerate() {
            if j.abs() > 1e-6 {
                assert!(j > 0.);
                weights[k].push((i, j / tool[k].length()));
            }
        }
    }
    let mut directions = vec![[DVec3::ZERO; 2]; free[0].nodes.len() + free[1].nodes.len()];
    for (k, (i, n)) in [(rear, a), (0, b)].into_iter().enumerate() {
        let w = &weights[k];
        assert_eq!(w.len(), 3);
        assert!(free[0]
            .triangles
            .iter()
            .any(|t| w.iter().all(|&(i, _)| t.nodes.contains(&(i as u32)))));
        assert!((w.iter().map(|(_, q)| q).sum::<f64>() - 1.).abs() < 1e-5);
        if k == 0 {
            assert!(w.iter().all(|&(i, _)| corner.ids.contains(&(0, i))))
        }
        // A row can be fitted on an intermediate contact iterate (neither
        // endpoint). Check that its lever is within one drift of the
        // struck face, and verify the actual signed end gap separately.
        let pos =
            |b: usize, j: usize| start[b].origin.as_dvec3() + start[b].nodes[j].pos.as_dvec3();
        let arm = pos(1, i) - w.iter().map(|&(j, q)| q * pos(0, j)).sum::<DVec3>();
        let drift = |b: usize, j: usize| {
            f64::from(STEP)
                * free[b].nodes[j]
                    .vel
                    .length()
                    .max(end[b].nodes[j].vel.length()) as f64
        };
        assert!(
            arm.cross(n).length()
                <= drift(1, i) + w.iter().map(|&(j, q)| q * drift(0, j)).sum::<f64>()
        );
        assert!(n.z > 0.);
        directions[free[0].nodes.len() + i][k] = n;
        for &(j, q) in w {
            directions[j][k] = -q * n;
        }
    }
    let mut mass = [[0.; 2]; 2];
    let (mut pre, mut rhs, mut bound) = ([0.; 2], [0.; 2], [0.; 2]);
    let mut measured_work = 0.;
    let mut final_gap = [0.; 2];
    for (idx, g) in directions.iter().enumerate() {
        let (b, i) = if idx < free[0].nodes.len() {
            (0, idx)
        } else {
            (1, idx - free[0].nodes.len())
        };
        let velocity = |state: &[ExplicitBeams]| state[b].nodes[i].vel.as_dvec3();
        let node = &free[b].nodes[i];
        if b == 1 && i != 0 && i != rear {
            assert!(dp(b, i).length() < 1e-6, "additional punch contact");
        }
        measured_work += 0.5 * dp(b, i).dot(velocity(start) + velocity(end));
        for k in 0..2 {
            pre[k] -= g[k].dot(velocity(start));
            final_gap[k] += g[k].dot(end[b].nodes[i].pos.as_dvec3() + end[b].origin.as_dvec3());
            rhs[k] -= g[k].dot(velocity(free));
            bound[k] += g[k].dot(start[b].nodes[i].pos.as_dvec3() + start[b].origin.as_dvec3());
            for l in 0..2 {
                mass[k][l] += g[k].dot(g[l]) / f64::from(node.mass);
            }
        }
    }
    for k in 0..2 {
        bound[k] = (bound[k] - gap).max(0.) / f64::from(STEP);
        rhs[k] -= bound[k];
    }
    let [[m, r], [_, v]] = mass;
    let det = m * v - r * r;
    assert!(r > 0. && det > 0.);
    let lambda = [
        (rhs[0] * v - rhs[1] * r) / det,
        (rhs[1] * m - rhs[0] * r) / det,
    ];
    let mut work = 0.;
    for k in 0..2 {
        assert!(lambda[k] > 0.);
        let impulse = tool[k].length();
        eprintln!(
            "row {k}, predicted {} Ns, actual {impulse} Ns, pre {}, bound {}",
            lambda[k], pre[k], bound[k]
        );

        assert!((lambda[k] - impulse).abs() < 0.0001);
        assert!((final_gap[k] - gap).abs() < 1e-6);
        work -= 0.5 * lambda[k] * (pre[k] + bound[k]);
    }
    assert!((work - measured_work).abs() < 0.001);
    // The closing energy available *before* the spring kick is bounded
    // independently. Minimise 1/2 jᵀ M_inv j - preᵀ j over j >= 0.
    // The tip was already separating and r > 0, so its minimiser is
    // zero. Only the corner has incoming normal kinetic energy.
    assert!(pre[0] > 0. && pre[1] < 0.);
    let available = 0.5 * pre[0].powi(2) / m;
    eprintln!("available closing energy {available:.6} J");
    assert!(measured_work >= -available && measured_work <= 0.);
    (work, measured_work)
}

// This fixture tears at a plastic rest-length limit, not at 32% total
// extension. For its rate-independent tensile spring, a yielded member
// keeps T_y / k elastic stretch. Check the whole stock, not a named seam.
#[test]
fn first_tear_follows_plastic_travel() {
    for x in [-0.135, 0.135] {
        let mut w = world(
            vec![sheet(), puncture::punch(x, 0.026, 15.)],
            Quat::IDENTITY,
        );
        let rest = w.vehicles[0].nodes.clone();
        let mut flight = engine_softbody::torn_patch::TornProbe::new(&w).unwrap();
        let mut found = false;
        let mut monotone = vec![true; w.vehicles[0].beams.len()];
        for tick in 1..=180 {
            let prior = w.vehicles[0].beams.clone();
            assert!(flight.step_truss(&mut w).unwrap().is_none());
            let s = &w.vehicles[0];
            for (i, (before, after)) in prior.iter().zip(&s.beams).enumerate() {
                let (a, b) = (before.a as usize, before.b as usize);
                let l0 = rest[a].pos.as_dvec3().distance(rest[b].pos.as_dvec3());
                let l = s.nodes[a]
                    .pos
                    .as_dvec3()
                    .distance(s.nodes[b].pos.as_dvec3());
                let ceiling = l0 * 1.32;
                assert!((f64::from(-before.long_bound) - ceiling).abs() < 1e-7);
                assert_eq!(before.plastic, 0.);
                assert_eq!(before.k, 100000.);
                // Initially 50 N yield at 100 kN/m. Tensile hardening
                // never lowers that threshold. Under monotone plastic
                // travel it grows at most by the rest-length ratio 1.32,
                // so 0.50..0.66 mm remains elastic. Predict the rupture
                // from geometry outside that whole uncertainty interval.
                monotone[i] &= after.rest >= before.rest;
                let tears = l > ceiling + 0.0005 - 1e-7;
                if tears {
                    assert!(monotone[i] && l > ceiling + 0.00066 + 1e-7);
                    let elastic = f64::from(before.tt) / 100000.;
                    let d = s.nodes[a].pos - s.nodes[b].pos;
                    let rate = d.normalize().dot(s.nodes[a].vel - s.nodes[b].vel);
                    assert!(rate > 0.);
                    assert!((f64::from(after.rest) - ceiling).abs() < 1e-7);
                    let mid = (rest[a].pos.x + rest[b].pos.x) * 0.5;
                    eprintln!("lane {x}, tear step {tick}, link {a}–{b}, midpoint {mid} m, extension {:.3} mm, elastic {:.3} mm, plastic limit {:.3} mm",1000.*(l-l0),1000.*elastic,1000.*l0*0.32);
                    found = true;
                }
                assert_eq!(after.broken, tears, "link {i} at tick {tick}");
            }
            if found {
                break;
            }
        }
        assert!(found);
    }
}
