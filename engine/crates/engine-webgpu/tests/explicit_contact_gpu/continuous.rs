//! Continuous contact on the GPU (`docs/continuous-contact-design.md`, "The GPU port").

use super::*;

/// The generated sedans head on at 60 km/h each, 25 cm apart (surface and edge contact).
fn sedans_head_on() -> Vec<ExplicitBeams> {
    use engine_softbody_authoring::authoring::rig;
    let built = rig::rig_vehicle("sedan", None, None).expect("rig the generated sedan");
    let files = rig::mod_files(&built);
    let txt: Vec<(String, String)> = files.iter().filter(|(p, _)| p.ends_with(".jbeam")).map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned())).collect();
    let pc = files.iter().find(|(p, _)| p.ends_with(".pc")).map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let d = engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).expect("load");
    let settings = engine_softbody_authoring::vehicle_compare::settings();
    let mut turned = d.clone();
    turned.nodes.iter_mut().for_each(|n| n.position = [-n.position[0], n.position[1], -n.position[2]]);
    let ext = |d: &engine_softbody::desc::SoftVehicleDesc, k: usize| d.nodes.iter().map(|n| n.position[k]).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
    let make = |d: &engine_softbody::desc::SoftVehicleDesc, z: f32, v: f32| {
        let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::new(0.0, 0.02 - ext(d, 1).0, z), Vec3::Z * v, settings).expect("spawn");
        s.surface_contact = true;
        s.edge_contact = true;
        s.finish();
        s
    };
    let speed = 60.0 / 3.6;
    vec![make(&d, -0.125 - ext(&d, 2).1, speed), make(&turned, 0.125 - ext(&turned, 2).0, -speed)]
}

/// Two disconnected faces of *one* vehicle. The small one would cross the larger
/// one within one step. A schedule counter alone would miss a no-op dispatch.
#[test]
fn solo_continuous_stops_a_panel_crossing() {
    let mut panel = vehicle(&[
        Vec3::new(-0.15, 0.0, -0.15),
        Vec3::new(0.15, 0.0, -0.15),
        Vec3::new(0.0, 0.0, 0.3),
        Vec3::new(-0.04, 0.01, -0.04),
        Vec3::new(0.04, 0.01, -0.04),
        Vec3::new(0.0, 0.01, 0.08),
    ]);
    for node in &mut panel.nodes[3..] {
        node.vel = -Vec3::Y * 40.0;
    }
    for nodes in [[0, 1, 2], [3, 4, 5]] {
        panel.triangles.push(Triangle { nodes, wait: 0, idle: 0 });
    }
    panel.two_body_contact = true;
    panel.dissipative_contact = true;
    panel.edge_contact = true;
    panel.finish();
    let gaps = |p: &[Vec3]| {
        let normal = (p[2] - p[0]).cross(p[1] - p[0]).normalize();
        [3, 4, 5].map(|i| (p[i] - p[0]).dot(normal))
    };
    let mut control = ExplicitBeamsWorld::new(vec![panel.clone()]);
    control.frame(1);
    assert!(gaps(&control.vehicles[0].positions()).iter().all(|g| *g < 0.0));
    let mut w = ExplicitBeamsWorld::new(vec![panel]);
    w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    let Some(mut g) = gpu(&w.vehicles) else { return };
    g.set_bit_exact(true);
    g.set_continuous(true).unwrap();
    w.frame(1);
    g.frame(1);
    let cpu = w.continuous.as_ref().unwrap().total;
    let (pairs, counts) = g.continuous_counts().unwrap();
    eprintln!("solo GPU {counts:?}, CPU contact work {} J (CCD share {} J)", cpu.spec_ke, cpu.ccd.ke);
    assert_eq!(cpu.pairs_vt, 3);
    assert_eq!(u64::from(pairs[0]), cpu.pairs_vt + cpu.pairs_ee);
    assert_eq!(g.continuous_schedule(), (true, [1, 1]));
    assert!(g.contact_group_counts().is_empty(), "a solo group has no inter-car scratch");
    assert_eq!(counts[0], 0, "overflow");
    assert_eq!(counts[3], 0, "unresolved");
    let p = &g.positions()[0];
    assert!(gaps(p).iter().all(|g| *g >= 0.0));
    assert_eq!(p, &w.vehicles[0].positions());
}

#[test]
fn solo_continuous_toggle() {
    let fleet = sedans_head_on();
    let Some(mut g) = gpu(&fleet[..1]) else { return };
    g.set_continuous(true).unwrap();
    g.frame(3);
    assert_eq!(g.continuous_schedule(), (true, [3, 3]));
    g.set_continuous(false).unwrap();
    g.frame(2);
    assert_eq!(g.continuous_schedule(), (false, [3, 3]));
    g.set_continuous(true).unwrap();
    g.frame(2);
    assert_eq!(g.continuous_schedule(), (true, [5, 5]));
    g.reset_continuous_schedule();
    assert_eq!(g.continuous_schedule(), (true, [0, 0]));
}

/// Continuous contact through the generated sedans' head-on, GPU == CPU bit for bit every
/// step (the pass's listing, speculative contact, CCD impulses and impact zones), with the
/// split path's tests split off and on.
#[test]
fn continuous_head_on_steps_like_the_cpu() {
    let fleet = sedans_head_on();
    for tests in [false, true] {
        let Some(mut g) = gpu(&fleet) else {
            eprintln!("no GPU: skipped");
            return;
        };
        g.set_bit_exact(true);
        g.set_vehicle_contact(true);
        g.set_group_split(true);
        g.set_group_split_tests(tests);
        g.set_continuous(true).expect("the sedan keeps its clearance");
        let mut w = ExplicitBeamsWorld::new(fleet.clone());
        w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
        for f in 0..80 {
            g.frame(1);
            w.frame(1);
            let pos = g.positions();
            let (_, c) = g.continuous_counts().expect("continuous tables");
            let cpu = w.continuous.as_ref().unwrap().total.ccd;
            for k in 0..2 {
                let d = rms(&pos[k], &w.vehicles[k].positions());
                assert_eq!(d, 0.0, "tests split {tests}, step {f}, sedan {k}: GPU-CPU {d} m; GPU counters {c:?}, CPU impacts {} zones {}", cpu.hits, cpu.zones);
            }
        }
        assert_eq!(g.continuous_schedule(), (true, [80, 80]));
        let cpu = w.continuous.as_ref().unwrap().total;
        let (_, c) = g.continuous_counts().unwrap();
        eprintln!("tests split {tests}: GPU counters {c:?}; CPU impacts {} zones {} unresolved {}", cpu.ccd.hits, cpu.ccd.zones, cpu.ccd.unresolved);
        assert!(cpu.ccd.hits > 0, "the cars met");
    }
}

/// Velocity contact (`set_continuous_velocity`; the CPU's `Dat::velocity` with its warm starts
/// and relisting off, which the GPU's first port has not) through the generated sedans' head-on,
/// GPU == CPU bit for bit every step: the rows, the APGD solve, the rounds and the impact zones,
/// through the first torn triangles (step 26: a break group's beams torn at a frame's end as
/// within a frame, `explicit_beams_numerics.slang`'s gDropsAtFrameEnd).
#[test]
#[ignore = "velocity contact's GPU module (ccvel) is not built: the fan-out ratchet, an owner's decision"]
fn continuous_velocity_head_on_steps_like_the_cpu() {
    let fleet = sedans_head_on();
    let Some(mut g) = gpu(&fleet) else {
        eprintln!("no GPU: skipped");
        return;
    };
    g.set_bit_exact(true);
    g.set_vehicle_contact(true);
    g.set_group_split(true);
    g.set_continuous(true).expect("the sedan keeps its clearance");
    g.set_continuous_velocity(true).expect("velocity contact's module");
    let mut w = ExplicitBeamsWorld::new(fleet.clone());
    let mut d = engine_softbody::explicit_contact::Dat::new(0.08, 0.85);
    (d.velocity, d.warm_starts, d.relist) = (true, false, false);
    w.continuous = Some(d);
    for f in 0..80 {
        g.frame(1);
        w.frame(1);
        let pos = g.positions();
        let (_, c) = g.continuous_counts().expect("continuous tables");
        for k in 0..2 {
            let d = rms(&pos[k], &w.vehicles[k].positions());
            assert_eq!(d, 0.0, "step {f}, sedan {k}: GPU-CPU {d} m; GPU counters {c:?}");
        }
        assert_eq!(c[0], 0, "step {f}: an overflow");
    }
    let cpu = w.continuous.as_ref().unwrap().total.ccd;
    let (_, c) = g.continuous_counts().unwrap();
    eprintln!("velocity: GPU counters {c:?}; CPU impacts {} zones {} unresolved {} rounds {} row iterations {}", cpu.hits, cpu.zones, cpu.unresolved, cpu.rounds, cpu.row_iters);
    assert!(cpu.hits > 0 && cpu.zones > 0, "the cars met");
    assert_eq!([c[1], c[2], c[3], c[6], c[7]].map(|x| x as u64), [cpu.hits, cpu.zones, cpu.unresolved, cpu.rounds, cpu.row_iters], "impacts, zones, unresolved, rounds, APGD iterations");
}

/// The pass's pair list against the CPU's, every step through the hit: as many pairs
/// (point-triangle and edge-edge, between the cars and each car's own) as the CPU lists,
/// nothing overflowed.
#[test]
fn continuous_pairs_list_like_the_cpu() {
    let fleet = sedans_head_on();
    let Some(mut g) = gpu(&fleet) else {
        eprintln!("no GPU: skipped");
        return;
    };
    g.set_bit_exact(true);
    g.set_vehicle_contact(true);
    g.set_group_split(true);
    g.set_continuous(true).expect("the sedan keeps its clearance");
    let mut w = ExplicitBeamsWorld::new(fleet);
    // (Both with their response: the states stay equal, so the listings must too.)
    w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    w.continuous.as_mut().unwrap().keys = Some(Vec::new());
    for f in 0..60 {
        g.frame(1);
        w.frame(1);
        let (pairs, c) = g.continuous_counts().expect("continuous tables");
        let cpu = w.continuous.as_ref().unwrap().last;
        let total: u64 = pairs.iter().map(|&p| u64::from(p)).sum();
        assert_eq!(c[0], 0, "step {f}: the pair list or a grid overflowed");
        if std::env::var("CC_DEBUG_DEAD").is_ok() {
            eprintln!("step {f}: CPU dead triangles {:?}, broken beams {:?}", w.vehicles.iter().map(|v| v.tri_dead.iter().filter(|&&d| d).count()).collect::<Vec<_>>(), w.vehicles.iter().map(|v| v.beams.iter().filter(|b| b.broken).count()).collect::<Vec<_>>());
        }
        if total != cpu.pairs_vt + cpu.pairs_ee {
            // (Which pairs: each side's keys as sorted global node sets.)
            let first: Vec<u32> = w.vehicles.iter().scan(0u32, |a, v| { let o = *a; *a += v.nodes.len() as u32; Some(o) }).collect();
            let norm = |mut k: [u32; 4]| { k.sort_unstable(); k };
            let gk: std::collections::BTreeSet<[u32; 4]> = g.continuous_pair_keys().into_iter().map(norm).collect();
            let ck: std::collections::BTreeSet<[u32; 4]> = w.continuous.as_ref().unwrap().keys.as_ref().unwrap().iter().map(|k| norm(k.map(|(v, i)| first[v] + i))).collect();
            eprintln!("step {f}: only on the GPU {:?}; only on the CPU {:?}", gk.difference(&ck).collect::<Vec<_>>(), ck.difference(&gk).collect::<Vec<_>>());
        }
        assert_eq!(total, cpu.pairs_vt + cpu.pairs_ee, "step {f}: GPU pairs {pairs:?}, CPU vt {} ee {}", cpu.pairs_vt, cpu.pairs_ee);
    }
}

/// The same at the lab's frames (34 steps), 12 frames (0.2 s) through the crash.
#[test]
fn continuous_head_on_lab_frames_like_the_cpu() {
    let fleet = sedans_head_on();
    let Some(mut g) = gpu(&fleet) else {
        eprintln!("no GPU: skipped");
        return;
    };
    g.set_bit_exact(true);
    g.set_vehicle_contact(true);
    g.set_group_split(true);
    g.set_continuous(true).expect("the sedan keeps its clearance");
    let mut w = ExplicitBeamsWorld::new(fleet.clone());
    w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    for f in 0..12 {
        let t = std::time::Instant::now();
        g.frame(34);
        let pos = g.positions();
        let gpu_ms = t.elapsed().as_secs_f64() * 1e3;
        w.frame(34);
        for k in 0..2 {
            let d = rms(&pos[k], &w.vehicles[k].positions());
            assert_eq!(d, 0.0, "frame {f}, sedan {k}: GPU-CPU {d} m");
        }
        let (_, c) = g.continuous_counts().unwrap();
        eprintln!("frame {f}: {gpu_ms:.1} ms (with readback), counters {c:?}");
    }
}

/// Measurement (ignored): wall time a 34-step frame without continuous contact, with its
/// position response and with velocity contact.
#[test]
#[ignore]
fn continuous_cost() {
    let fleet = sedans_head_on();
    for (on, vel) in [(false, false), (true, false), (true, true)] {
        let Some(mut g) = gpu(&fleet) else { return };
        g.set_vehicle_contact(true);
        g.set_group_split(true);
        g.set_continuous(on).expect("the sedan keeps its clearance");
        if g.set_continuous_velocity(vel).is_err() {
            continue;
        }
        let mut ms = Vec::new();
        for _ in 0..8 {
            let t = std::time::Instant::now();
            g.frame(34);
            let _ = g.positions();
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if on {
                let _ = g.continuous_counts();
            }
        }
        let c = g.continuous_counts().map(|c| c.1);
        eprintln!("continuous {on}, velocity {vel}: ms a frame {:?}; counters {c:?}", ms.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>());
    }
}

/// A probe outside its own skin supplies the only overlapping box and all of
/// the listing reach. The receiving face and both reference nodes are at rest.
#[test]
fn continuous_intervehicle_point_without_a_face() {
    let mut target = vehicle(&[
        Vec3::new(-0.15, 0.0, -0.15),
        Vec3::new(0.15, 0.0, -0.15),
        Vec3::new(0.0, 0.0, 0.3),
        Vec3::Y * 0.01,
    ]);
    let mut striker = target.clone();
    target.nodes.pop();
    for node in &mut striker.nodes[..3] {
        node.pos.y += 1.0;
    }
    striker.nodes[3].vel = -Vec3::Y * 40.0;
    striker.nodes[3].flags = NODE_CONTACTER;
    for v in [&mut target, &mut striker] {
        v.two_body_contact = true;
        v.dissipative_contact = true;
        v.edge_contact = true;
        v.triangles.push(Triangle { nodes: [0, 1, 2], wait: 0, idle: 0 });
        v.finish();
    }
    let mut w = ExplicitBeamsWorld::new(vec![target, striker]);
    w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    let Some(mut g) = gpu(&w.vehicles) else { return };
    g.set_bit_exact(true);
    g.set_vehicle_contact(true);
    g.set_group_split(true);
    g.set_continuous(true).unwrap();
    w.frame(1);
    g.frame(1);
    let cpu = w.continuous.as_ref().unwrap().total;
    let (pairs, counts) = g.continuous_counts().unwrap();
    eprintln!("GPU {counts:?}, CPU contact work {} J (CCD share {} J)", cpu.spec_ke, cpu.ccd.ke);
    assert_eq!(cpu.pairs_vt, 1);
    assert_eq!(pairs.iter().sum::<u32>(), 1);
    assert_eq!(counts[0], 0, "overflow");
    assert_eq!(counts[3], 0, "unresolved");
    let p = g.positions();
    for i in 0..2 {
        assert_eq!(p[i], w.vehicles[i].positions());
    }
    let normal = (p[0][2] - p[0][0]).cross(p[0][1] - p[0][0]).normalize();
    assert!((p[1][3] - p[0][0]).dot(normal) >= 0.0);
}

/// Triangles of sheet torn along one side or more, 10 m apart, and at each another
/// body's edge flying across it at one side (the CPU's `dat_torn_tests`). Whole metal stops the
/// edge and the side that broke lets it through, on the GPU as on the CPU.
#[test]
fn continuous_torn_sheet_keeps_its_whole_sides() {
    let cases = [(&[0][..], 2), (&[0], 1), (&[0, 1], 2), (&[0], 0), (&[0, 1, 2], 2)];
    let mut fleet = Vec::new();
    for (n, &(torn, at)) in cases.iter().enumerate() {
        let face = [Vec3::new(-0.2, 0.0, 0.0), Vec3::new(0.2, 0.0, 0.0), Vec3::new(0.0, 0.3, 0.0)];
        let (p, q) = (face[at], face[(at + 1) % 3]);
        let (mid, out) = (0.5 * (p + q) - Vec3::Z * 0.005, (q - p).cross(Vec3::Z).normalize());
        let mut sheet = vehicle(&face);
        let mut edge = vehicle(&[mid - 0.08 * out, mid + 0.08 * out, mid + 0.5 * out - Vec3::Z * 0.4]);
        for n in &mut edge.nodes {
            n.vel = Vec3::Z * 5.0;
        }
        for k in 0..3u32 {
            let long = (face[k as usize] - face[(k as usize + 1) % 3]).length();
            sheet.beams.push(Beam::new(k, (k + 1) % 3, ExplicitKind::Plain, ExplicitType::Deformable, 1.0e4, 0.0, long, 1.0e9, 1.0e9, 0.0));
        }
        (sheet.tri_breaks, sheet.tri_dead) = (vec![[0, 1, 2, u32::MAX]], vec![true]);
        for v in [&mut sheet, &mut edge] {
            v.origin = Vec3::X * 10.0 * n as f32;
            v.two_body_contact = true;
            v.dissipative_contact = true;
            v.edge_contact = true;
            v.triangles.push(Triangle { nodes: [0, 1, 2], wait: 0, idle: 0 });
            v.finish();
        }
        for &k in torn {
            sheet.beams[k].broken = true;
        }
        fleet.extend([sheet, edge]);
    }
    let mut w = ExplicitBeamsWorld::new(fleet);
    w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    let Some(mut g) = gpu(&w.vehicles) else { return };
    g.set_bit_exact(true);
    g.set_vehicle_contact(true);
    g.set_group_split(true);
    g.set_continuous(true).unwrap();
    for _ in 0..12 {
        w.frame(1);
        g.frame(1);
        let (_, counts) = g.continuous_counts().unwrap();
        assert_eq!([counts[0], counts[3]], [0, 0], "overflow, unresolved");
    }
    let (gpu, cpu) = (g.positions(), w.vehicles.iter().map(|v| v.positions()).collect::<Vec<_>>());
    for (n, (torn, at)) in cases.iter().enumerate() {
        let past = |p: &[Vec<Vec3>]| 0.5 * (p[2 * n + 1][0].z + p[2 * n + 1][1].z - p[2 * n][*at].z - p[2 * n][(at + 1) % 3].z);
        let apart = rms(&gpu[2 * n], &cpu[2 * n]).max(rms(&gpu[2 * n + 1], &cpu[2 * n + 1]));
        eprintln!("torn {torn:?}, side {at}: past by {} m on the GPU, {} m on the CPU, nodes {apart} m apart", past(&gpu), past(&cpu));
        let holds = !torn.contains(at);
        assert_eq!((past(&gpu) < 0.0, past(&cpu) < 0.0), (holds, holds), "torn {torn:?}, side {at}");
        assert!(apart < 1.0e-6, "torn {torn:?}, side {at}: the GPU's nodes {apart} m from the CPU's");
    }
}
