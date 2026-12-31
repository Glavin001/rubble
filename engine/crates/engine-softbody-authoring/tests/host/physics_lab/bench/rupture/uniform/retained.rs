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
            // The contact that velocity contact replaced (`Dat::velocity_laws`).
            w.continuous.as_mut().unwrap().velocity_laws = false;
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

// Repeat the stock hard launches, then place one independent incident
// point over each sector of the face with two failed links. Keep the
// sheet's shape, masses, beam history and velocity. This exercises
// single-strike response, not the spring-backed probe's coupled response.
#[test]
fn bent_probe() {
    use engine_softbody::explicit_beams::Node;
    use engine_softbody::torn_patch::TornProbe;
    let stock = sheet();
    for x in [-0.135, 0.135] {
        let mut w = world(
            vec![stock.clone(), puncture::punch(x, 0.026, 15.)],
            Quat::IDENTITY,
        );
        // The contact that velocity contact replaced (`Dat::velocity_laws`).
        w.continuous.as_mut().unwrap().velocity_laws = false;
        let mut ps: Vec<_> = (0..72)
            .map(|i| TornPatch::new(&stock, i).unwrap())
            .collect();
        for _ in 1..=180 {
            w.step();
            for p in &mut ps {
                p.update(&w.vehicles[0]).unwrap();
            }
        }
        let s = &w.vehicles[0];
        let k = (0..72)
            .find(|&i| {
                s.tri_breaks[i][..3]
                    .iter()
                    .filter(|&&j| s.beams[j as usize].broken)
                    .count()
                    == 2
            })
            .unwrap();
        let parts = ps[k].triangles(s).unwrap();
        for m in 0..6 {
            let t = parts[m];
            let n = (t[1] - t[0]).cross(t[2] - t[0]).normalize();
            let centre = t.into_iter().sum::<DVec3>() / 3.;
            let mut tip = node((centre + n * 0.001).as_vec3(), 0.005, NODE_CONTACTER);
            tip.vel = -5. * n.as_vec3();
            let mut test = world(vec![s.clone(), system(vec![tip], vec![])], Quat::IDENTITY);
            let mut trial = TornProbe::resume(&test, ps.clone()).unwrap();
            assert!(s.tri_torn(k) && test.vehicles[0].tri_torn(k));
            let mut miss = test.clone();
            miss.vehicles[1].nodes[0].vel *= -1.;
            let mut miss_test = TornProbe::resume(&miss, ps.clone()).unwrap();
            assert!(miss_test.step(&mut miss).unwrap().is_none());
            let mut free = test.clone();
            free.step();
            assert_eq!(free.continuous.as_ref().unwrap().total.contact_work, 0.);
            assert_eq!(free.vehicles[0].positions(), miss.vehicles[0].positions());
            let hit = trial.step_truss(&mut test).unwrap().unwrap();
            assert_eq!((hit.face, hit.sector, hit.tip), (k, m, 0));
            let a = &free.vehicles[0];
            let b = &test.vehicles[0];
            let u = &free.vehicles[1].nodes[0];
            let v = &test.vehicles[1].nodes[0];
            // Free drift and measured impact fraction independently reconstruct
            // a point on the moving surface. At this scale 1 ULP < 30 nm.
            let at = hit.fraction as f32;
            assert!(at > 0. && at < 1.);
            let at_hit = tip.pos.lerp(u.pos, at).as_dvec3();
            let mut pose = s.clone();
            for (i, q) in pose.nodes.iter_mut().enumerate() {
                q.pos = q.pos.lerp(a.nodes[i].pos, at);
            }
            let plane = |p: &ExplicitBeams| {
                let [l, r, h] = ps[k].triangles(p).unwrap()[m];
                let n = (r - l).cross(h - l).normalize();
                ((at_hit - l).dot(n), n)
            };
            let (distance, normal) = plane(&pose);
            assert!(distance.abs() < 2e-7 && normal.dot(n) > 0.);
            // Independently differentiate signed distance to the material
            // plane. Include the motion of its normal. A point-only barycentric
            // reaction would omit torque on the bent lip's supporting nodes.
            let mut approach = normal.dot(u.vel.as_dvec3());
            let mut inv = 1. / u.mass as f64;
            let mut grad = vec![];
            for i in 0..pose.nodes.len() {
                let p = pose.nodes[i].pos;
                let mut g = DVec3::ZERO;
                if !pose.nodes[i].has(engine_softbody::explicit_beams::NODE_IMMOVABLE) {
                    for axis in 0..3 {
                        let d = 1. / 2048.;
                        pose.nodes[i].pos[axis] = p[axis] + d;
                        let r = plane(&pose).0;
                        pose.nodes[i].pos[axis] = p[axis] - d;
                        let l = plane(&pose).0;
                        pose.nodes[i].pos = p;
                        g[axis] = (r - l) / (2. * d as f64);
                    }
                }
                approach += g.dot(a.nodes[i].vel.as_dvec3());
                inv += g.length_squared() / a.nodes[i].mass as f64;
                grad.push(g);
            }
            assert!(approach < 0.);
            let impulse = -approach / inv;
            // 0.49 mm central differences over 100 mm support arms give
            // ~2.4e-5 truncation, coordinate rounding ~6e-5. Allow propagation
            // through the normal and at most three supporting vertices.
            let tolerance = 5e-4 * impulse;
            assert!((hit.impulse_ns - impulse).abs() < tolerance);
            let dp = |x: &Node, y: &Node| (y.vel.as_dvec3() - x.vel.as_dvec3()) * x.mass as f64;
            assert!(dp(u, v).distance(impulse * normal) < tolerance);
            let mut energy = 0.;
            for (j, (p, q)) in a.nodes.iter().zip(&b.nodes).enumerate() {
                assert!(dp(p, q).distance(grad[j] * impulse) < tolerance);
                energy += 0.5 * dp(p, q).dot(p.vel.as_dvec3() + q.vel.as_dvec3());
            }
            energy += 0.5 * dp(u, v).dot(u.vel.as_dvec3() + v.vel.as_dvec3());
            assert!(energy < 0. && (energy - hit.work_j).abs() < 1e-6);
            let [e0, e1, e2] = ps[k].triangles(b).unwrap()[m];
            let gap = (e1 - e0)
                .cross(e2 - e0)
                .normalize()
                .dot(v.pos.as_dvec3() - e0);
            // Endpoint clipping is bounded by a single f32 coordinate spacing
            // on this 0.3 m specimen. The unsupported control fully crosses.
            assert!(gap >= -0.3 * f32::EPSILON as f64);
            let [e0, e1, e2] = ps[k].triangles(a).unwrap()[m];
            assert!(
                (e1 - e0)
                    .cross(e2 - e0)
                    .normalize()
                    .dot(u.pos.as_dvec3() - e0)
                    < -0.001
            );
            eprintln!("gap={gap} lane {x} face {k}/{m} {hit:?}, verified KE change {energy} J");
        }
    }
}

// Same incoming truss. Every member must stay clear of every replaced
// triangle on both the free and the solved drift.
#[test]
fn stock_truss_and_retained_coverage() {
    let stock = sheet();
    for x in [-0.135, 0.135] {
        let mut w = world(
            vec![stock.clone(), puncture::punch(x, 0.026, 15.)],
            Quat::IDENTITY,
        );
        // The contact that velocity contact replaced (`Dat::velocity_laws`).
        w.continuous.as_mut().unwrap().velocity_laws = false;
        let mut trial = engine_softbody::torn_patch::TornProbe::new(&w).unwrap();
        for tick in 1..=180 {
            let status = trial.step_truss(&mut w);
            assert!(matches!(status, Ok(None)), "step {tick}: {status:?}");
        }

        let s = &w.vehicles[0];
        // Derive the widest aperture from opposite copies of the same edge
        // midpoint after the original launch. Do not select a node or lane.
        let mut opening = (0., DVec3::ZERO, DVec3::ZERO);
        for (i, p) in trial
            .patches()
            .iter()
            .enumerate()
            .filter(|(i, _)| s.tri_torn(*i))
        {
            let t = p.triangles(s).unwrap();
            let [a, b, c] = s.triangles[i]
                .nodes
                .map(|k| s.nodes[k as usize].pos.as_dvec3());
            for k in 0..3 {
                let (u, v) = (t[2 * k][1], t[(2 * k + 3) % 6][2]);
                if u.distance(v) > opening.0 {
                    opening = (
                        u.distance(v),
                        (u + v) * 0.5,
                        (b - a).cross(c - a).normalize(),
                    );
                }
            }
        }
        let (span, centre, n) = opening;
        assert!(span > 0.001);
        for sign in [-1., 1.] {
            let axis = sign * n;
            let mut tip = node((centre + 0.005 * axis).as_vec3(), 0.005, NODE_CONTACTER);
            tip.vel = -5. * axis.as_vec3();
            let mut pass = world(vec![s.clone(), system(vec![tip], vec![])], Quat::IDENTITY);
            let mut free = pass.clone();
            let mut sweep =
                engine_softbody::torn_patch::TornProbe::resume(&pass, trial.patches().to_vec())
                    .unwrap();
            for _ in 0..4 {
                free.step();
                let hit = sweep.step_truss(&mut pass);
                assert!(matches!(hit, Ok(None)), "{x} {span} {axis:?} {hit:?}");
                for (a, b) in pass.vehicles.iter().zip(&free.vehicles) {
                    assert_eq!(a.positions(), b.positions());
                    for (u, v) in a.nodes.iter().zip(&b.nodes) {
                        assert_eq!(u.vel, v.vel);
                    }
                }
            }
            assert_eq!(total_contact_work(&pass), 0.);
            assert!((pass.vehicles[1].nodes[0].pos.as_dvec3() - centre).dot(axis) < -0.004);
            eprintln!("lane {x}, opening {span} m, transit {sign}, no impulse");
        }

        // A tool edge spans a surviving lip while its endpoints remain off
        // the material. The isolated-point path must not grade it as clear.
        let i = (0..72).find(|&i| s.tri_torn(i)).unwrap();
        let [a, b, c] = trial.patches()[i].triangles(s).unwrap()[0];
        let mid = (a + b + c) / 3.;
        let normal = (b - a).cross(c - a).normalize();
        let pts = [-1., 1.].map(|sign| {
            node(
                (mid + 0.005 * sign * normal).as_vec3(),
                0.005,
                NODE_CONTACTER,
            )
        });
        let length = pts[0].pos.distance(pts[1].pos);
        let wire = system(pts.to_vec(), vec![jplain(0, 1, 100., 0., length, INF, INF)]);
        let mut target = world(vec![s.clone(), wire], Quat::IDENTITY);
        let mut sweep =
            engine_softbody::torn_patch::TornProbe::resume(&target, trial.patches().to_vec())
                .unwrap();
        assert_eq!(
            sweep.step_truss(&mut target).unwrap_err(),
            "truss may touch retained material; coupled edge sweep required"
        );
    }
}
