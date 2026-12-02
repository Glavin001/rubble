//! Bonded vehicles (`stress_ref::vehicles`) on the GPU, set up as stress-web sets them up:
//! they stand on their wheels in both stress modes, and launched into a rigid barrier at
//! 56 km/h they crumple at the front (parts break off) while the cabin stays together.
//!
//!   cargo test --release -p stress-rubble --features gpu --test vehicles
#![cfg(feature = "gpu")]

use std::collections::BTreeMap;

use stress_gpu::gpu::Gpu;
use stress_gpu::world::GpuWorld;
use stress_ref::capability::Profile;
use stress_ref::math::Vec3;
use stress_rubble::launch::Launcher;
use stress_rubble::scenes::pack_scene;

/// Launched before this frame.
const AT: u64 = 10;

fn kind(scene: &stress_ref::scene::Scene, k: usize) -> String {
    scene.bodies[0].chunks[k].groups.first().cloned().unwrap_or_default()
}

/// The vehicle's chunks on its largest body (by its chunks), from each chunk's body.
fn largest(ids: &[usize], body: &[u32]) -> Vec<usize> {
    let mut on: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for &k in ids {
        on.entry(body[k]).or_default().push(k);
    }
    on.into_values().max_by_key(|v| v.len()).unwrap_or_default()
}

fn resident(gpu: &Gpu, scene: &stress_ref::scene::Scene) -> GpuWorld {
    let p = Profile::BlastParity;
    let mut e = stress_rubble::RubbleEngine::with_device_capacity(Vec3::from_array(scene.gravity), gpu.adapter_info.clone(), gpu.device.clone(), gpu.queue.clone(), stress_rubble::capacity_for(scene)).expect("rubble");
    let (iterations, substeps) = p.engine_policy();
    e.set_policy(iterations, substeps);
    let mut w = GpuWorld::with_resident_engine(gpu, scene, e).expect("world");
    w.redo_fractured_frames = false;
    w.set_impact_islands(true);
    w.apply_profile(p);
    w
}

/// Unlaunched, a second on their wheels (the viaduct's stalled traffic on its deck and the
/// road below too): no bond broken, nothing moved more than 1 cm.
#[test]
fn vehicles_stand_on_their_wheels_in_both_stress_modes() {
    let gpu = Gpu::new().expect("GPU");
    for key in ["vh_car_barrier", "vh_bus_barrier", "bo_viaduct_traffic"] {
        let pack = stress_ref::vehicles::pack(key).unwrap();
        let frames = 60;
        let scene = pack_scene(&pack, key, Profile::Threshold, 1.0);
        let ball = stress_ref::wrecking::BALLS[0];
        let mut w = stress_rubble::threshold::ThresholdWorld::new(&gpu, &scene, ball.radius, ball.mass).expect("threshold world");
        let start = w.chunk_centres(&gpu);
        for _ in 0..frames {
            w.step_frame(&gpu).expect("frame");
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let st = w.poll(&gpu);
        let moved = start.iter().zip(&w.chunk_centres(&gpu)).map(|((a, _), (b, _))| (Vec3::from_array(*a) - Vec3::from_array(*b)).norm()).fold(0.0, f64::max);
        println!("{key} threshold: broken {}, largest move {moved:.2e} m", st.broken);
        assert_eq!((st.error, st.engine_overflow, st.broken), (0, 0, 0), "{key}");
        assert!(moved < 0.01, "{key}: moved {moved} m");

        let scene = pack_scene(&pack, key, Profile::BlastParity, 1.0);
        let mut w = resident(&gpu, &scene);
        for _ in 0..frames {
            w.step_frame(&gpu).expect("frame");
        }
        w.sync(&gpu);
        let o = w.observation();
        let moved = o.bodies.values().flatten().map(|c| Vec3::from_array(c.displacement).norm()).fold(0.0, f64::max);
        println!("{key} blast_parity: broken {}, largest move {moved:.2e} m", o.values["broken_bonds"]);
        assert_eq!(o.values["broken_bonds"], 0.0, "{key}");
        assert!(moved < 0.01, "{key}: moved {moved} m");
    }
}

/// The car launched into the barrier at 56 km/h (threshold): it stops, parts break off
/// its front, and its cabin (floor, sills, pillars, roof, doors and glass) stays one body.
#[test]
fn car_crumples_at_the_front_threshold() {
    let gpu = Gpu::new().expect("GPU");
    let key = "vh_car_barrier";
    let vs = stress_ref::vehicles::scene(key).unwrap();
    let pack = vs.to_pack();
    let scene = pack_scene(&pack, key, Profile::Threshold, 2.0);
    let mut launcher = Launcher::of_pack(&pack).unwrap();
    let ball = stress_ref::wrecking::BALLS[0];
    let mut w = stress_rubble::threshold::ThresholdWorld::new(&gpu, &scene, ball.radius, ball.mass).expect("threshold world");
    let ids = vs.vehicles[0].1.clone();
    let mean = |w: &stress_rubble::threshold::ThresholdWorld| -> Vec3 {
        let c = w.chunk_centres(&gpu);
        ids.iter().fold(Vec3::ZERO, |a, &k| a + Vec3::from_array(c[k].0)) * (1.0 / ids.len() as f64)
    };
    let mut before = Vec3::ZERO;
    let mut hit = 0.0;
    let mut late = Vec3::ZERO;
    for _ in 0..110 {
        if w.frame == AT {
            launcher.arm("", w.frame, w.frame_dt);
        }
        for l in launcher.due(w.frame) {
            w.launch_island(&gpu, 0, &l).expect("launch");
        }
        // Its speed a frame before it reaches the barrier (12 m at 19.6 m/s is 37 frames).
        if w.frame == AT + 30 {
            before = mean(&w);
        }
        w.step_frame(&gpu).expect("frame");
        if w.frame == AT + 31 {
            hit = (mean(&w) - before).norm() * 60.0;
        }
        if w.frame == 100 {
            late = mean(&w);
        }
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let st = w.poll(&gpu);
    assert_eq!((st.error, st.engine_overflow), (0, 0));
    let body = w.fracture.chunk_bodies(&gpu);
    let main = largest(&ids, &body);
    let off: Vec<String> = ids.iter().filter(|k| !main.contains(k)).map(|&k| kind(&scene, k)).collect();
    let broken = w.scene_bonds_intact(&gpu, 0).iter().filter(|&&i| !i).count();
    // Its speed over the last 10 frames.
    let speed = (mean(&w) - late).norm() * 6.0;
    println!("car: {:.1} m/s just before the barrier; broken {broken} of {}; off its largest body ({} of {} parts): {off:?}", hit, scene.bodies[0].bonds.len(), main.len(), ids.len());
    assert!((hit - stress_ref::vehicles::CRASH_SPEED).abs() < 2.0, "arrives at about 56 km/h: {hit} m/s");
    assert!(speed < 1.0, "stopped at the barrier: {speed} m/s");
    assert!(off.iter().any(|k| ["bumper", "rails", "wing"].contains(&k.as_str())), "parts broke off its front: {off:?}");
    for cabin in ["floor", "sill", "pillar", "roof", "door", "glass"] {
        assert!(!off.iter().any(|k| k == cabin), "the cabin stays together: a {cabin} broke off");
    }
}

/// The same crash under blast_parity: parts break off, and the cabin's pillars, roof, doors
/// and glass stay one body.
#[test]
fn car_crumples_at_the_front_blast_parity() {
    let gpu = Gpu::new().expect("GPU");
    let key = "vh_car_barrier";
    let vs = stress_ref::vehicles::scene(key).unwrap();
    let pack = vs.to_pack();
    let scene = pack_scene(&pack, key, Profile::BlastParity, 2.0);
    let mut launcher = Launcher::of_pack(&pack).unwrap();
    let mut w = resident(&gpu, &scene);
    for _ in 0..110 {
        if w.frame == AT {
            launcher.arm("", w.frame, scene.sim.frame_dt);
        }
        for l in launcher.due(w.frame) {
            w.launch_island(&gpu, 0, &l.chunks, l.velocity, l.angular_velocity).expect("launch");
        }
        w.step_frame(&gpu).expect("frame");
    }
    w.sync(&gpu);
    let ids = vs.vehicles[0].1.clone();
    let m = &w.solver.mirror;
    let body: Vec<u32> = (0..scene.bodies[0].chunks.len()).map(|k| m.chunks[0][k].cluster as u32).collect();
    let main = largest(&ids, &body);
    let off: Vec<String> = ids.iter().filter(|k| !main.contains(k)).map(|&k| kind(&scene, k)).collect();
    println!("car blast_parity: broken {}; off its largest body ({} of {} parts): {off:?}", w.observation().values["broken_bonds"], main.len(), ids.len());
    // How much breaks varies with how the contact meets the barrier (the profile's
    // quasi-static solve of the free car): from its four wheels torn off to its whole
    // front and floor (with a 6 m run-up). Parts always break off.
    assert!(w.observation().values["broken_bonds"] > 0.0 && !off.is_empty(), "parts broke off");
    for cabin in ["pillar", "roof", "door", "glass"] {
        assert!(!off.iter().any(|k| k == cabin), "the cabin stays together: a {cabin} broke off");
    }
}

/// V5 (threshold): the car launched alone at the storefront row's middle shop window goes
/// through it into the shop (its strike breaks the window's stallriser and panes before
/// it meets them), and both the shopfront and the car break.
#[test]
fn car_drives_through_the_shop_window_threshold() {
    let gpu = Gpu::new().expect("GPU");
    let key = "rr_vehicles_storefront";
    let vs = stress_ref::vehicles::scene(key).unwrap();
    let pack = vs.to_pack();
    let scene = pack_scene(&pack, key, Profile::Threshold, 2.0);
    let mut launcher = Launcher::of_pack(&pack).unwrap();
    let ball = stress_ref::wrecking::BALLS[0];
    let mut w = stress_rubble::threshold::ThresholdWorld::new(&gpu, &scene, ball.radius, ball.mass).expect("threshold world");
    let car = vs.vehicles.iter().find(|v| v.0 == "car").unwrap().1.clone();
    // The storefront's own chunks come first (then the street, then the vehicles).
    let building = stress_ref::buildings::storefront_row().chunks.len();
    for _ in 0..100 {
        if w.frame == AT {
            assert!(launcher.arm("car", w.frame, w.frame_dt));
        }
        for l in launcher.due(w.frame) {
            w.launch_island(&gpu, 0, &l).expect("launch");
        }
        w.step_frame(&gpu).expect("frame");
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let pos: Vec<Vec3> = w.chunk_centres(&gpu).iter().map(|(c, _)| Vec3::from_array(*c)).collect();
    let intact = w.scene_bonds_intact(&gpu, 0);
    let bonds = &scene.bodies[0].bonds;
    let broken = |pick: &dyn Fn(usize) -> bool| (0..bonds.len()).filter(|&b| pick(bonds[b].a) && pick(bonds[b].b) && !intact[b]).count();
    let (shop, own) = (broken(&|k| k < building), broken(&|k| car.contains(&k)));
    // The facade's outer face is at y = -3.5.
    let face = -0.5 * stress_ref::buildings::StorefrontLayout::DEPTH;
    let deepest = car.iter().map(|&k| pos[k].y).fold(f64::NEG_INFINITY, f64::max);
    println!("car through the shop window: its furthest part {:.1} m inside the facade; broken: shopfront {shop}, car {own}", deepest - face);
    assert!(deepest - face > 2.0, "into the shop: {} m", deepest - face);
    assert!(shop > 10 && own > 5, "both break: shopfront {shop}, car {own}");
}

/// S3 (threshold): the airliner thrown at the apartment block at 70 m/s flies in level,
/// tears through its middle bays (hundreds of bonds within a second of contact) and breaks
/// up itself (its nose comes off).
#[test]
fn airliner_tears_into_the_apartment_block_threshold() {
    let gpu = Gpu::new().expect("GPU");
    let key = "ft_airliner_apartment";
    let vs = stress_ref::vehicles::scene(key).unwrap();
    let pack = vs.to_pack();
    let scene = pack_scene(&pack, key, Profile::Threshold, 2.0);
    let mut launcher = Launcher::of_pack(&pack).unwrap();
    let ball = stress_ref::wrecking::BALLS[0];
    let mut w = stress_rubble::threshold::ThresholdWorld::new(&gpu, &scene, ball.radius, ball.mass).expect("threshold world");
    let jet = vs.vehicles[0].1.clone();
    let building = stress_ref::buildings::apartment_block().chunks.len();
    let mean = |w: &stress_rubble::threshold::ThresholdWorld| -> Vec3 {
        let c = w.chunk_centres(&gpu);
        jet.iter().fold(Vec3::ZERO, |a, &k| a + Vec3::from_array(c[k].0)) * (1.0 / jet.len() as f64)
    };
    let start = mean(&w);
    let mut level = None;
    // Released at once (it is in the air); 40 m at 70 m/s is 34 frames.
    assert!(launcher.arm("airliner", 0, w.frame_dt));
    for l in launcher.due(0) {
        w.launch_island(&gpu, 0, &l).expect("launch");
    }
    for _ in 0..90 {
        w.step_frame(&gpu).expect("frame");
        if w.frame == 30 {
            // In flight, before contact: on its line, at its height.
            let c = mean(&w);
            level = Some(((c.y - start.y) / 0.5, c.z - start.z));
        }
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let intact = w.scene_bonds_intact(&gpu, 0);
    let bonds = &scene.bodies[0].bonds;
    let broken = |pick: &dyn Fn(usize) -> bool| (0..bonds.len()).filter(|&b| pick(bonds[b].a) && pick(bonds[b].b) && !intact[b]).count();
    let (block, own) = (broken(&|k| k < building), broken(&|k| jet.contains(&k)));
    let body = w.fracture.chunk_bodies(&gpu);
    let main = largest(&jet, &body);
    let off: Vec<String> = jet.iter().filter(|k| !main.contains(k)).map(|&k| kind(&scene, k)).collect();
    let (speed, drop) = level.unwrap();
    println!("airliner: {speed:.1} m/s and {drop:.2} m from its height in flight; broken: block {block}, airliner {own}; off it: {off:?}");
    assert!((speed - stress_ref::vehicles::AIRLINER_SPEED).abs() < 1.0 && drop.abs() < 0.5, "flies in level at 70 m/s");
    assert!(block > 300, "tears through the block: {block} bonds");
    assert!(own > 3 && off.iter().any(|k| k == "nose"), "breaks up itself: {off:?}");
}

/// S3 diagnostic (ignored; prints): the airliner into the apartment block, as the take runs
/// it, part by part: where each part of the jet is along the line of attack (m past the
/// facade's outer face) and how fast it goes, and which of the block's members break.
/// Switches: `TRACE_KEY` (default ft_airliner_apartment), `TRACE_HZ`, `TRACE_CONTACT=0/1`, `TRACE_CRUSH=0/1/2`, `TRACE_STRIKE=0/1`, `TRACE_TOI=0/1`,
/// `TRACE_SPEED` (m/s), `TRACE_FRAMES` (default 2.5 s), `TRACE_LOADS=T0,T1` (each frame's contact forces against capacities in [T0, T1] s).
///
///   cargo test --release -p stress-rubble --features gpu --test vehicles airliner_apartment_trace -- --ignored --nocapture
#[test]
#[ignore]
fn airliner_apartment_trace() {
    let gpu = Gpu::new().expect("GPU");
    let key_env = std::env::var("TRACE_KEY").unwrap_or_else(|_| "ft_airliner_apartment".into());
    let key = key_env.as_str();
    let vs = stress_ref::vehicles::scene(key).unwrap();
    let pack = vs.to_pack();
    let mut scene = pack_scene(&pack, key, Profile::Threshold, 2.0);
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    // The lab's switches: physics rate, in-step contact fracture, crushing (2: the cited
    // presets for materials without their own), strike prediction, launch speed.
    if let Some(hz) = var("TRACE_HZ").and_then(|v| v.parse::<f64>().ok()) {
        scene.sim.frame_dt = 1.0 / hz;
    }
    let crush = var("TRACE_CRUSH").map_or(0, |v| v.parse::<u32>().unwrap());
    if crush == 2 {
        for (name, m) in scene.materials.iter_mut() {
            if m.crush.is_none() {
                m.crush = stress_ref::crush::presets::for_material(name.split(['#', '@']).next().unwrap_or(name));
            }
        }
    }
    let options = stress_rubble::threshold::FractureOptions {
        contact: var("TRACE_CONTACT").map(|v| v == "1"),
        crush: crush != 0,
        strike_prediction: var("TRACE_STRIKE").map(|v| v == "1"),
        toi_ccd: var("TRACE_TOI").map(|v| v == "1"),
        ..Default::default()
    };
    let mut launcher = Launcher::of_pack(&pack).unwrap();
    if let Some(speed) = var("TRACE_SPEED").and_then(|v| v.parse::<f64>().ok()) {
        // Along the line of attack (+y), with the lift that brings it to the aim's height
        // over the same 40 m.
        let flight = stress_ref::vehicles::AIRLINER_STANDOFF / speed;
        for l in &mut launcher.launches {
            l.velocity = [0.0, speed, 0.5 * 9.81 * flight];
        }
    }
    let ball = stress_ref::wrecking::BALLS[0];
    let mut w = stress_rubble::threshold::ThresholdWorld::with_options(&gpu, &scene, ball.radius, ball.mass, Profile::Threshold, options).expect("threshold world");
    println!("options: {options:?}, frame_dt {:.5}, launch {:?}", w.frame_dt, launcher.launches[0].velocity);
    let jet = vs.vehicles[0].1.clone();
    let building = stress_ref::buildings::apartment_block().chunks.len();
    type A = stress_ref::buildings::ApartmentLayout;
    let face = A::line_y(0) - 0.5 * A::INFILL;
    let c0 = w.chunk_centres(&gpu);
    // Each jet part named by its kind and its station (x across the facade, at the start).
    let name = |k: usize| -> String {
        let x = c0[k].0[0];
        let kd = kind(&scene, k);
        match kd.as_str() {
            "wing" | "engine" | "pylon" | "tailplane" => format!("{kd}{:+.0}", x),
            _ => kd,
        }
    };
    let mut parts: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for &k in &jet {
        parts.entry(name(k)).or_default().push(k);
    }
    let masses = vs.masses.clone();
    println!("facade outer face y = {face:.2}; columns at x = {:?}", (0..=A::BAYS_X).map(A::line_x).collect::<Vec<_>>());
    assert!(launcher.arm("airliner", 0, w.frame_dt));
    for l in launcher.due(0) {
        w.launch_island(&gpu, 0, &l).expect("launch");
    }
    // 15 lines a simulated second from 0.45 s (contact is at 0.57 s), for 2.5 s.
    let stride = (1.0 / (15.0 * w.frame_dt)).round().max(1.0) as u64;
    let first = (0.45 / w.frame_dt) as u64;
    let frames: u64 = std::env::var("TRACE_FRAMES").ok().and_then(|s| s.parse().ok()).unwrap_or((2.5 / w.frame_dt) as u64);
    let bonds = &scene.bodies[0].bonds;
    let mut prev: Option<Vec<([f64; 3], f64)>> = None;
    let loads_from = var("TRACE_LOADS").map(|v| {
        let t: Vec<f64> = v.split(',').map(|x| x.parse().unwrap()).collect();
        ((t[0] / w.frame_dt).round() as u64, (t[1] / w.frame_dt).round() as u64)
    });
    for _ in 0..frames {
        w.step_frame(&gpu).expect("frame");
        let in_loads = loads_from.is_some_and(|(a, b)| w.frame >= a && w.frame <= b);
        if (w.frame < first || w.frame % stride != 0) && !in_loads {
            continue;
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let c = w.chunk_centres(&gpu);
        let dt = stride as f64 * w.frame_dt;
        let mut line = format!("t{:.3}", w.frame as f64 * w.frame_dt);
        // The jet's momentum along +y and its kinetic energy (centres' motion only).
        let (mut p, mut ke) = (0.0, 0.0);
        for &k in &jet {
            if let Some(pv) = &prev {
                let v = Vec3::from_array(c[k].0) - Vec3::from_array(pv[k].0);
                let v = v * (1.0 / dt);
                p += masses[k] * v.y;
                ke += 0.5 * masses[k] * v.norm().powi(2);
            }
        }
        line += &format!(" | jet p_y {:6.0} kN·s KE {:6.0} kJ |", p / 1e3, ke / 1e3);
        for (n, ks) in &parts {
            let m: f64 = ks.iter().map(|&k| masses[k]).sum();
            let y = ks.iter().map(|&k| masses[k] * c[k].0[1]).sum::<f64>() / m;
            let vy = prev.as_ref().map_or(0.0, |pv| ks.iter().map(|&k| masses[k] * (c[k].0[1] - pv[k].0[1])).sum::<f64>() / m / dt);
            if ["fuselage", "nose", "tail", "fin"].contains(&n.as_str()) {
                let front = ks.iter().map(|&k| c[k].0[1]).fold(f64::NEG_INFINITY, f64::max);
                line += &format!(" {n} {:+.1}m(front {:+.1}) {vy:+.0};", y - face, front - face);
            } else {
                line += &format!(" {n} {:+.1}m {vy:+.0};", y - face);
            }
        }
        if loads_from.is_some_and(|(a, b)| w.frame >= a && w.frame <= b) {
            // `TRACE_LOADS=T0,T1`: every frame in [T0, T1] s, the contact-force rule's inputs
            // (`fr_loads`, `fr_breaks`): each jet part's largest chunk force against the
            // smallest capacity of its chunks' intact bonds, and the block's chunks with the
            // highest force over capacity.
            let n = w.tables.chunks.len();
            let nb = w.tables.bonds.len();
            let loads: Vec<[f32; 4]> = gpu.read_range(&w.fracture.loads, 0, n);
            let alive: Vec<u32> = gpu.read_range(&w.fracture.work, w.fracture.layout.w_alive() as usize, nb);
            let mut cap = vec![f64::INFINITY; n];
            let mut intact_bonds = vec![0usize; n];
            for (i, b) in w.tables.bonds.iter().enumerate() {
                if alive[i] == 0 {
                    continue;
                }
                let c = f32::from_bits(b[2]) as f64;
                for &k in &[b[0] as usize, b[1] as usize] {
                    if k < n {
                        cap[k] = cap[k].min(c);
                        intact_bonds[k] += 1;
                    }
                }
            }
            let mut out = format!("  loads t{:.3}:", w.frame as f64 * w.frame_dt);
            for (nm, ks) in &parts {
                let (mut f, mut c, mut r) = (0.0f64, f64::INFINITY, 0.0f64);
                let mut touching = 0;
                for &k in ks {
                    let l = loads[k][0] as f64;
                    if l > 0.0 {
                        touching += 1;
                    }
                    f = f.max(l);
                    c = c.min(cap[k]);
                    if cap[k].is_finite() {
                        r = r.max(l / cap[k]);
                    }
                }
                if f > 0.0 {
                    out += &format!(" {nm}[{touching}] F {:.2} MN cap {} ratio {r:.2};", f / 1e6, if c.is_finite() { format!("{:.2} MN", c / 1e6) } else { "free".into() });
                }
            }
            // Each part's leading edge (its chunks' boxes' farthest reach along +y, as built:
            // the jet flies level) past the facade.
            let mut fronts = String::new();
            for (nm, ks) in &parts {
                let front = ks
                    .iter()
                    .map(|&k| {
                        let d = &scene.bodies[0].chunks[k];
                        let q = stress_ref::math::Quat::from_wxyz(d.orientation);
                        let reach: f64 = (0..3).map(|a| {
                            let mut e = [0.0; 3];
                            e[a] = d.half_extents[a];
                            q.rotate(Vec3::from_array(e)).y.abs()
                        }).sum();
                        c[k].0[1] + reach
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                if nm.starts_with("wing") || nm.starts_with("engine") || nm.starts_with("pylon") {
                    fronts += &format!(" {nm} {:+.1};", front - face);
                }
            }
            out += &format!("\n    leading edges past the facade:{fronts}");
            let mut heavy: Vec<usize> = (0..building.min(n)).filter(|&k| loads[k][0] > 1e6).collect();
            heavy.sort_by(|&a, &b| loads[b][0].total_cmp(&loads[a][0]));
            out += &format!("\n    block chunks over 1 MN ({}):", heavy.len());
            for &k in heavy.iter().take(10) {
                out += &format!(" {}@x{:+.1},y{:+.1},z{:.1} {:.1} MN/{}", kind(&scene, k), c[k].0[0], c[k].0[1] - face, c[k].0[2], loads[k][0] / 1e6, if cap[k].is_finite() { format!("{:.2}", cap[k] / 1e6) } else { "free".into() });
            }
            let mut block: Vec<(f64, usize)> = (0..building.min(n)).filter(|&k| loads[k][0] > 0.0 && cap[k].is_finite()).map(|k| (loads[k][0] as f64 / cap[k], k)).collect();
            block.sort_by(|a, b| b.0.total_cmp(&a.0));
            out += &format!("\n    block: {} chunks loaded; highest force/capacity:", block.len());
            for &(r, k) in block.iter().take(6) {
                out += &format!(" {}@x{:+.1},y{:+.1},z{:.1} F {:.2} MN cap {:.2} MN ({} bonds) r {r:.2};", kind(&scene, k), c[k].0[0], c[k].0[1] - face, c[k].0[2], loads[k][0] / 1e6, cap[k] / 1e6, intact_bonds[k]);
            }
            println!("{out}");
        }
        if w.frame < first || w.frame % stride != 0 {
            continue; // a loads-only frame: the motion lines keep their stride
        }
        if w.frame % (3 * stride) == 0 {
            let intact = w.scene_bonds_intact(&gpu, 0);
            let mut by: BTreeMap<String, usize> = BTreeMap::new();
            for (b, bd) in bonds.iter().enumerate() {
                if !intact[b] && bd.a < building && bd.b < building {
                    let (ka, kb) = (kind(&scene, bd.a), kind(&scene, bd.b));
                    *by.entry(if ka <= kb { format!("{ka}-{kb}") } else { format!("{kb}-{ka}") }).or_default() += 1;
                }
            }
            let own = bonds.iter().enumerate().filter(|(b, bd)| !intact[*b] && jet.contains(&bd.a) && jet.contains(&bd.b)).count();
            line += &format!("\n      block broken {by:?}; jet's own broken {own}");
        }
        println!("{line}");
        prev = Some(c);
    }
}
