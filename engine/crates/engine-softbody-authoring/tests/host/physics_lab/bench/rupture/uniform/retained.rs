//! V7 component checks. Do not replace the launch acceptance with a projected
//! success. The stock World still has its own moving-contact representation.
use super::*;
mod moving;
use engine_softbody::torn_patch::TornPatch;

fn area([a, b, c]: [DVec3; 3]) -> f64 {
    (b - a).cross(c - a).length() * 0.5
}

#[test]
fn original_sectors_survive_each_uniform_launch() {
    let stock = sheet();
    let patches: Vec<_> = (0..72)
        .map(|f| TornPatch::new(&stock, f).unwrap())
        .collect();
    let rest: Vec<_> = patches
        .iter()
        .map(|p| p.triangles(&stock).unwrap().map(area))
        .collect();
    for &a in rest.iter().flatten() {
        assert!((a - 0.005 / 6.).abs() < 1e-9);
    }
    for x in [-0.135, 0.135] {
        for speed in [0.6, 15.] {
            let mut w = world(
                vec![stock.clone(), puncture::punch(x, 0.026, speed)],
                Quat::IDENTITY,
            );
            let mut surfaces = patches.clone();
            let mut splits = 0;
            let mut minimum = f64::INFINITY;
            let mut opened = false;
            let mut prior = vec![false; stock.beams.len()];
            for _ in 1..=180 {
                w.step();
                let s = &w.vehicles[0];
                let mut kept = 0.;
                let count = s.beams.iter().filter(|b| b.broken).count();
                // Same release positions and the old material topology.
                let before = (count > splits).then(|| {
                    let mut old = s.clone();
                    for (i, b) in old.beams.iter_mut().enumerate() {
                        b.broken = prior[i];
                    }
                    old
                });
                for (i, p) in surfaces.iter_mut().enumerate() {
                    let old = before.as_ref().map(|b| p.triangles(b).unwrap());
                    p.update(s).unwrap();
                    let now = p.triangles(s).unwrap();
                    if let Some(prev) = old {
                        for (x, y) in prev.iter().flatten().zip(now.iter().flatten()) {
                            assert!(x.distance(*y) < 1e-10, "material jumped at release");
                        }
                    }
                    for k in 0..3 {
                        let gap = now[2 * k][1].distance(now[2 * ((k + 1) % 3) + 1][2]);
                        if s.beams[s.tri_breaks[i][k] as usize].broken {
                            opened |= gap > 1e-6;
                        } else {
                            assert!(gap < 1e-10, "weld opened without failure");
                        }
                    }
                    for (k, t) in now.into_iter().enumerate() {
                        assert!(area(t) > 1e-12, "collapsed sector {i} / {k}");
                        kept += rest[i][k];
                    }
                }
                minimum = minimum.min(kept);
                splits = count;
                for (prev, b) in prior.iter_mut().zip(&s.beams) {
                    *prev = b.broken;
                }
            }
            assert_eq!(opened, speed > 1.);
            assert_eq!(splits > 0, speed > 1.);
            assert!((minimum - 0.36).abs() < 1e-7);
            eprintln!("lane {x}, {speed} m/s: original area {minimum} m², {splits} broken links, existing world contact work {} J",total_contact_work(&w));
        }
    }
}

#[test]
fn both_lips_receive_impulse_and_gap_is_free() {
    // The previous coarse control. Load real links until the two middle
    // triangles retire. Do not prescribe an edge, hole or rupture time.
    let mut stock = super::super::sheet(true);
    let mut patches: Vec<_> = (0..6).map(|i| TornPatch::new(&stock, i).unwrap()).collect();
    for n in &mut stock.nodes {
        n.vel.x = n.pos.x.signum() * 5.;
    }
    let mut w = world(vec![stock], Quat::IDENTITY);
    let output = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let mut frames = vec![];
    for j in 0..=100 {
        if j > 0 {
            w.step();
        }

        let s = &w.vehicles[0];
        for p in &mut patches {
            p.update(s).unwrap();
        }
        if output.is_some() {
            let xy = |v: DVec3| [v.x * 1000., v.y * 1000.];
            let world: Vec<_> = s
                .triangles
                .iter()
                .enumerate()
                .filter(|(i, _)| !s.tri_torn(*i))
                .map(|(_, t)| t.nodes.map(|i| xy(s.nodes[i as usize].pos.as_dvec3())))
                .collect();
            let sectors: Vec<_> = patches
                .iter()
                .flat_map(|p| p.triangles(s).unwrap().map(|t| t.map(xy)))
                .collect();
            let broken = s.beams.iter().filter(|b| b.broken).count();
            frames.push(json!({"world":world,"sectors":sectors,"broken":broken}));
        }
    }
    let source = &w.vehicles[0];
    let lost: Vec<_> = (0..6).filter(|&i| source.tri_torn(i)).collect();
    assert_eq!(lost, [2, 3]);
    eprintln!(
        "free tensile release contact work {} J",
        total_contact_work(&w)
    );
    // Independent bench. Transfer each fragment's measured geometry to a
    // resting specimen. Probe exactly where only a released lip can respond.
    let mut strikes = vec![];
    for side in [-1., 0., 1.] {
        let mut s = source.clone();
        for n in &mut s.nodes {
            n.vel = Vec3::ZERO;
        }
        let mut tip = node(Vec3::new(side * 0.20, -0.03, 0.01), 0.005, NODE_CONTACTER);
        tip.vel = -Vec3::Z * 5.;
        let mut hits = vec![];
        let mut response = None;
        for (i, patch) in patches.iter().enumerate() {
            let mut trial = s.clone();
            let mut p = tip;
            if let Some(hit) = patch.strike(&mut trial, &mut p, 0.004).unwrap() {
                hits.push(i);
                response = Some(hit.impulse_ns);
                assert!(lost.contains(&i), "hit an ordinary intact face");
                let mut impulse = (p.vel - tip.vel).as_dvec3() * tip.mass as f64;
                let mut angular = p.pos.as_dvec3().cross(impulse);
                let mut work = 0.5 * tip.mass as f64 * (p.vel.as_dvec3().length_squared() - 25.);
                for n in &trial.nodes {
                    if n.pos.x * side < 0. {
                        assert_eq!(n.vel, Vec3::ZERO, "ghost tether")
                    }
                    let q = n.mass as f64 * n.vel.as_dvec3();
                    impulse += q;
                    angular += n.pos.as_dvec3().cross(q);
                    work += 0.5 * n.vel.as_dvec3().dot(q);
                }
                assert!((hit.time_s - 0.002).abs() < 1e-8);
                assert!(impulse.length() < 1e-8 && angular.length() < 1e-8);
                assert!(hit.impulse_ns > 0. && work < 0. && (work - hit.work_j).abs() < 1e-8);
                eprintln!("side {side}, face {i}, {hit:?}");
            } else {
                assert_eq!(p.vel, tip.vel);
                assert!(p.pos.z < 0.);
            }
        }
        assert_eq!(hits.len(), usize::from(side != 0.));
        strikes.push(json!({"p":[tip.pos.x*1000.,tip.pos.y*1000.],"impulse":response}));
    }
    if let Some(path) = output {
        std::fs::create_dir_all(&path).unwrap();
        let raw = json!({"frames":frames,"strikes":strikes});
        std::fs::write(
            path.join("index.html"),
            include_str!("retained.html").replace("__DATA__", &raw.to_string()),
        )
        .unwrap();
    }
}

#[test]
fn sector_impulse_matches_three_weight_plate() {
    use engine_softbody::explicit_beams::NODE_IMMOVABLE;
    let stock = sheet();
    let i = stock
        .triangles
        .iter()
        .position(|t| {
            t.nodes
                .iter()
                .all(|&j| !stock.nodes[j as usize].has(NODE_IMMOVABLE))
        })
        .unwrap();
    let patch = TornPatch::new(&stock, i).unwrap();
    let ids = stock.triangles[i].nodes;
    let [a, b, c] = ids.map(|j| stock.nodes[j as usize].pos);
    // Weight vector at an off-centre point (5,2,1)/8. The 5 g tip and
    // three 100 g supports see J=5/(200+10*30/64) for inelastic contact.
    let q = (a * 5. + b * 2. + c) / 8.;
    for sign in [-1., 1.] {
        let mut s = stock.clone();
        let mut probe = node(q + Vec3::Z * (sign * 0.01), 0.005, NODE_CONTACTER);
        probe.vel = Vec3::Z * (-sign * 5.);
        let hit = patch.strike(&mut s, &mut probe, 0.004).unwrap().unwrap();
        let expected = 5. / (200. + 10. * 30. / 64.);
        assert!((hit.impulse_ns - expected).abs() < 1e-8);
        for (id, weight) in ids.into_iter().zip([0.625, 0.25, 0.125]) {
            let dv = s.nodes[id as usize].vel;
            assert!((dv.z + sign * (expected as f32) * 10. * weight).abs() < 1e-6);
            assert_eq!((dv.x, dv.y), (0., 0.));
        }
        eprintln!("plate {sign}, {hit:?}");
    }
}
