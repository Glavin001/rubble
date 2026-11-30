//! Diagnostic (findings/blast-gpu-standing-loads.md): why `blast_gpu` (vibe-land's GPU stress
//! solver deciding the bonds) breaks nothing on `stress_bench`'s `plate_weight`, and what it
//! adds on the shots. Measures only; changes nothing.
//!
//!   cpu [FRAMES]    the plate's stress-solver graph as `ThresholdWorld` builds it (the
//!                   profile's `apply_profile`), solved by the f64 reference
//!                   (`stress_ref::blast_bond`) under gravity and the 250 kg ball's weight on
//!                   the tip chunk; the root bonds' wrench, stresses, limits and verdicts; the
//!                   same loads through the load path's f64 twin (`stress_ref::load_path`) and
//!                   beam theory. No GPU.
//!   gpu SCENE [FRAMES] [PROFILE]
//!                   the shots set's SCENE in the fracture world under PROFILE (`blast_gpu`
//!                   by default) as `stress_bench --solver fracture-gpu` runs it, each frame
//!                   waited for and read back: the solver's islands and reports, its inputs
//!                   (`accel`), the fracture's chunk loads, the largest stress over its limit,
//!                   and the frame's breaks by cause (the solver's own or the fracture's).
//!
//!                   BLAST_DIAG_BALL_MASS=kg sets the scene's first impactor's mass.
//!                   BLAST_DIAG_BONDS=1 prints each bond the frame breaks: its nodes,
//!                   centroid, normal, area, the solver's wrench and stress that frame.
//!   house [FRAMES]  house_idle's solver graph (as `cpu`), solved to convergence under
//!                   gravity: every bond the solver's stress puts over a limit, with the
//!                   capped-gain stress and the load path's f64 twin on the same bond for
//!                   comparison (run with STRESS_BLAST_SECTION_BENDING=1 for the section
//!                   bending the scorecard's `blast_gpu_section` row runs). No GPU.
//!
//!   cargo build --release -p stress-rubble --features gpu --example blast_standing_loads
#![cfg(feature = "gpu")]

use stress_ref::blast_bond::{bond_damage, bond_stress, AngLin, BlastGraph, BlastMaterial, BlastSolver, BondStress};
use stress_ref::capability::Profile;
use stress_ref::math::Vec3;
use stress_ref::scene::{Scene, Support};
use stress_rubble::threshold::{apply_profile, FractureOptions, ProfileSetup, ThresholdWorld};

const BALL_MASS: f64 = 250.0;

fn scene(name: &str, profile: Profile, seconds: f64) -> Scene {
    let (_, s) = stress_rubble::bench_sets::shots(seconds).into_iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no shots scene {name}"));
    stress_rubble::bench_sets::prepare(s, profile.name(), &[], &[]).0
}

/// The solver's graph and materials for `scene` exactly as `ThresholdWorld::with_options` makes
/// them (its chunk and bond order, then `apply_profile`), without a device.
fn graph_of(scene: &Scene) -> (BlastGraph, Vec<BlastMaterial>, stress_ref::solver::ReferenceSolver, Vec<(usize, usize)>) {
    let world = stress_ref::world::World::new(scene);
    let m = world.solver.clone();
    let mut chunk_of = Vec::new();
    let mut offset = Vec::new();
    for (s, st) in m.structures.iter().enumerate() {
        offset.push(chunk_of.len() as u32);
        chunk_of.extend((0..st.chunks.len()).map(|c| (s, c)));
    }
    let mut t = stress_gpu::fracture::FractureTables::default();
    t.chunks = vec![Default::default(); chunk_of.len()];
    let mut bond_source = Vec::new();
    for cl in &m.clusters {
        for &bi in &cl.bonds {
            let b = &m.bonds[cl.structure][bi];
            if !b.connected() {
                continue;
            }
            let g = &b.geometry;
            t.bonds.push([offset[cl.structure] + g.a as u32, offset[cl.structure] + g.b as u32, 0, 0]);
            bond_source.push((cl.structure, bi));
        }
    }
    let setup = ProfileSetup::new(Profile::BlastGpu, &FractureOptions::default()).expect("setup");
    let inputs = apply_profile(&mut t, &setup, scene, &m, &chunk_of, &bond_source, 1 << 16).expect("apply_profile").expect("blast inputs");
    let (graph, materials) = inputs.graph().expect("graph");
    (graph, materials, m, bond_source)
}

fn root_bonds(g: &BlastGraph) -> Vec<usize> {
    (0..g.bond_count()).filter(|&j| {
        let [a, b] = g.bonds[j].nodes;
        (g.nodes[a].mass > 0.0) != (g.nodes[b].mass > 0.0)
    }).collect()
}

fn tip_node(g: &BlastGraph, at: Vec3) -> usize {
    (0..g.node_count()).filter(|&i| g.nodes[i].mass > 0.0).min_by(|&a, &b| {
        let d = |i: usize| { let p = g.nodes[i].position; (p.x - at.x).powi(2) + (p.y - at.y).powi(2) };
        d(a).partial_cmp(&d(b)).unwrap()
    }).unwrap()
}

/// The largest of a stress's three ratios to the material's fatal limits.
fn ratio(s: &BondStress, m: &BlastMaterial) -> f64 {
    (s.tension / m.tension_fatal).max(s.compression / m.compression_fatal).max(s.shear / m.shear_fatal)
}

fn print_stress(label: &str, s: &BondStress, m: &BlastMaterial) {
    println!("    {label}: normal {:+.4e} shear {:.4e} bend {:.4e} -> tension {:.4e} compression {:.4e} Pa; over fatal (t {:.2e}, c {:.2e}, s {:.2e}): {:.4}", s.normal, s.shear, s.bend, s.tension, s.compression, m.tension_fatal, m.compression_fatal, m.shear_fatal, ratio(s, m));
}

/// The house's bonds over a limit under the solver's converged gravity solve, against the
/// capped gain and the load path's twin (findings/blast-gpu-standing-loads.md, addendum).
fn house(frames: usize) {
    let s = scene("house_idle", Profile::BlastGpu, 0.25);
    let (graph, materials, m, bond_source) = graph_of(&s);
    let s_lp = scene("house_idle", Profile::LoadPath, 0.25);
    let m_lp = stress_ref::world::World::new(&s_lp).solver;
    let g = Vec3::from_array(s.gravity);
    println!("house_idle under blast_gpu: {} nodes ({} static), {} bonds, {} materials; section_bending {}; settings {:?}", graph.node_count(), graph.nodes.iter().filter(|n| n.mass <= 0.0).count(), graph.bond_count(), materials.len(), graph.settings.section_bending, graph.settings);
    for (k, mat) in materials.iter().enumerate() {
        println!("  material {k}: {mat:?}");
    }
    let accel: Vec<AngLin> = (0..graph.node_count()).map(|_| AngLin { ang: Vec3::ZERO, lin: g }).collect();
    let mut capped = graph.clone();
    capped.settings.section_bending = false;
    // The per-frame budget, frame after frame (as the GPU runs it), and the converged solve.
    let mut solver = BlastSolver::new(graph.clone());
    let mut over_budget = Vec::new();
    for f in 0..frames {
        solver.solve(&accel, true);
        let over: Vec<usize> = (0..graph.bond_count()).filter(|&j| ratio(&solver.stress(j), &materials[graph.bonds[j].material]) > 1.0).collect();
        if f < 3 || f + 1 == frames {
            println!("  per-frame budget, frame {f}: {} bonds over a limit {:?}", over.len(), over);
        }
        if f == 0 {
            over_budget = over;
        }
    }
    let mut exact_graph = graph.clone();
    exact_graph.settings.max_iterations = 20_000;
    exact_graph.settings.tolerance = 1e-10;
    let mut exact = BlastSolver::new(exact_graph);
    let rep = exact.solve(&accel, false);
    println!("  converged solve: iterations {:?} converged {:?}", rep.iter().map(|x| x.iterations).collect::<Vec<_>>(), rep.iter().map(|x| x.converged).collect::<Vec<_>>());
    // The load path's twin under gravity (its scene's geometric sections and stiffnesses).
    let st = &m_lp.structures[0];
    assert_eq!(m_lp.structures.len(), 1, "one structure");
    let chunks: Vec<_> = st.chunks.iter().map(|c| stress_ref::load_path::Chunk { centre: c.center, mass: c.mass, inertia: c.inertia, body: 0, support: c.support != Support::None }).collect();
    let bonds: Vec<_> = bond_source.iter().map(|&(si, bi)| { let b = &m_lp.bonds[si][bi]; stress_ref::load_path::Bond::new(b.geometry.a, b.geometry.b, &b.geometry, &b.stiffness) }).collect();
    let net = stress_ref::load_path::Network::new(chunks, bonds);
    let f: Vec<[f64; 6]> = net.chunks.iter().map(|c| { let w = g * c.mass; [w.x, w.y, w.z, 0.0, 0.0, 0.0] }).collect();
    let fixed = net.fixed();
    let alive = vec![true; net.bonds.len()];
    let mut x = vec![[0.0; 6]; net.chunks.len()];
    let (its, rel) = net.solve(&f, &fixed, &alive, &mut x, 1e-12, 200_000);
    println!("  load path twin: f64 CG {its} iterations, residual {rel:.1e}");
    let lp_ratio = |j: usize| {
        let q = net.force(j, &x);
        let rb = &m_lp.bonds[bond_source[j].0][bond_source[j].1];
        let gm = &rb.geometry;
        let bend = q.ang.x.abs() / gm.s_t1 + q.ang.y.abs() / gm.s_t2;
        let tension = q.lin.z / gm.area + bend;
        let compression = -q.lin.z / gm.area + bend;
        let shear = (q.lin.x * q.lin.x + q.lin.y * q.lin.y).sqrt() / gm.area;
        (q, tension, compression, shear, rb.strength.tensile, rb.strength.compressive, gm.s_t1, gm.s_t2)
    };
    let mut worst_lp = (0.0f64, 0usize);
    for j in 0..graph.bond_count() {
        let (_, t, c, _, ft, fc, _, _) = lp_ratio(j);
        let r = (t / ft).max(c / fc);
        if r > worst_lp.0 {
            worst_lp = (r, j);
        }
    }
    println!("  load path twin's largest fibre stress / strength over every bond: {:.4} (bond {})", worst_lp.0, worst_lp.1);
    let over: Vec<usize> = (0..graph.bond_count()).filter(|&j| ratio(&exact.stress(j), &materials[graph.bonds[j].material]) > 1.0).collect();
    println!("  converged: {} bonds over a limit {:?} (per-frame budget's frame 0: {:?})", over.len(), over, over_budget);
    for &j in over.iter().chain(over_budget.iter().filter(|j| !over.contains(j))) {
        let b = &graph.bonds[j];
        let [n0, n1] = b.nodes;
        let mat = &materials[b.material];
        let w = exact.impulse(j);
        println!("  bond {j} (structure bond {:?}): nodes {n0} at {:?} mass {:.2} kg, {n1} at {:?} mass {:.2} kg; centroid {:?} normal {:?} area {:.4e} m^2 (side {:.3} m), node distance {:.4}", bond_source[j], graph.nodes[n0].position, graph.nodes[n0].mass, graph.nodes[n1].position, graph.nodes[n1].mass, b.centroid, graph.normal[j], b.area, b.area.sqrt(), graph.node_distance[j]);
        println!("    converged wrench: force {:?} N, moment {:?} N m", w.lin, w.ang);
        print_stress("solver's stress (section bending)", &exact.stress(j), mat);
        print_stress("same wrench, capped gain", &capped.bond_stress_of(j, w, exact.health[j]), mat);
        print_stress("per-frame budget's frame-0 stress", &BlastSolver::stress(&solver, j), mat);
        let (q, t, c, sh, ft, fc, s1, s2) = lp_ratio(j);
        println!("    load path twin: local force (s1, s2, n) {:?} N, moment (b1, b2, t) {:?} N m; S_t1 {s1:.4e} S_t2 {s2:.4e} m^3; fibre tension {t:.4e} Pa = {:.3} x {ft:.2e}, compression {c:.4e} = {:.3} x {fc:.2e}, shear {sh:.4e}", q.lin, q.ang, t / ft, c / fc);
    }
}

fn cpu(frames: usize) {
    let s = scene("plate_weight", Profile::BlastGpu, 0.25);
    let (graph, materials, m, bond_source) = graph_of(&s);
    // The same plate as the load_path profile sets it up (`Methods::blast_model` off: the
    // bonds' geometric sections and stiffnesses), same chunk and bond order.
    let s_lp = scene("plate_weight", Profile::LoadPath, 0.25);
    let m_lp = stress_ref::world::World::new(&s_lp).solver;
    assert_eq!(m_lp.bonds[0].len(), m.bonds[0].len());
    let g = Vec3::from_array(s.gravity);
    let ball = s.impactors[0].position;
    println!("plate_weight under blast_gpu: {} nodes, {} bonds, {} materials; gravity {:?}; settings {:?}", graph.node_count(), graph.bond_count(), materials.len(), s.gravity, graph.settings);
    println!("  scene.blast authored: {}; methods.blast_model {}", s.blast.is_some(), s.sim.methods.blast_model);
    for (k, mat) in materials.iter().enumerate() {
        println!("  material {k}: {mat:?}");
    }
    let tip = tip_node(&graph, Vec3::new(ball[0], ball[1], 0.0));
    println!("  length scale {:.4} m, mass scale {:.4} kg; tip node {tip} at {:?} mass {:.4} kg", graph.length_scale, graph.mass_scale, graph.nodes[tip].position, graph.nodes[tip].mass);
    let roots = root_bonds(&graph);
    for &j in &roots {
        let b = &graph.bonds[j];
        let rb = &m.bonds[bond_source[j].0][bond_source[j].1];
        let lb = &m_lp.bonds[bond_source[j].0][bond_source[j].1];
        println!("  root bond {j}: nodes {:?} centroid {:?} normal {:?} area {:.4e} node distance {:.4} | S_t1 {:.4e} S_t2 {:.4e} m^3 under blast_model (this profile's scene), {:.4e} {:.4e} geometric (load_path's scene), width {:?}", b.nodes, b.centroid, graph.normal[j], b.area, graph.node_distance[j], rb.geometry.s_t1, rb.geometry.s_t2, lb.geometry.s_t1, lb.geometry.s_t2, lb.geometry.width);
        let a = b.area;
        let blast_gain = (6.0 / a.sqrt()).min(graph.settings.bend_gain_max);
        println!("    bending stress per N m: solver {:.4e} (gain {:.3} / area), square patch 6/a^3 {:.4e}, geometric 1/S {:.4e}: the solver's is {:.2}x below the section's", blast_gain / a, blast_gain, 6.0 / (a * a.sqrt()), 1.0 / lb.geometry.s_t1, (1.0 / lb.geometry.s_t1) / (blast_gain / a));
    }
    // Inputs: gravity on every node; the ball's weight as a force on the tip node.
    let weight = BALL_MASS * g.norm();
    let accel_for = |with_ball: bool| -> Vec<AngLin> {
        (0..graph.node_count()).map(|i| {
            let mut a = g;
            if with_ball && i == tip && graph.nodes[i].mass > 0.0 {
                a += g * (BALL_MASS / graph.nodes[i].mass);
            }
            AngLin { ang: Vec3::ZERO, lin: a }
        }).collect()
    };
    for (label, with_ball) in [("gravity alone", false), ("gravity + the ball's weight on the tip", true)] {
        let accel = accel_for(with_ball);
        println!("\n== {label} (tip input {:?} m/s^2) ==", accel[tip].lin);
        // vibe-land's per-frame budget (native, 16 iterations, warm), frame after frame.
        let mut solver = BlastSolver::new(graph.clone());
        let dt = s.sim.frame_dt;
        for f in 0..frames {
            let reports = solver.solve(&accel, true);
            let mut worst = (0.0f64, 0usize);
            let mut commands = 0;
            let mut broken = 0;
            for j in 0..graph.bond_count() {
                let st = solver.stress(j);
                let mat = &materials[graph.bonds[j].material];
                let r = ratio(&st, mat);
                if r > worst.0 {
                    worst = (r, j);
                }
                let d = solver.damage(j, mat, dt);
                if d.command {
                    commands += 1;
                }
                if d.damage >= solver.health[j] && solver.health[j] > 0.0 {
                    broken += 1;
                }
            }
            if f < 3 || f + 1 == frames || f % 60 == 59 {
                let r = &reports;
                println!("  frame {f}: {} islands, iterations {:?}, converged {:?}, skipped {:?}; largest stress/fatal {:.4} (bond {}), damage commands {commands}, would break {broken}", r.len(), r.iter().map(|x| x.iterations).collect::<Vec<_>>(), r.iter().map(|x| x.converged).collect::<Vec<_>>(), r.iter().map(|x| x.skipped).collect::<Vec<_>>(), worst.0, worst.1);
            }
        }
        // Converged (f64, many iterations): the model's own answer for these loads.
        let mut exact_graph = graph.clone();
        exact_graph.settings.max_iterations = 20_000;
        exact_graph.settings.tolerance = 1e-10;
        let mut exact = BlastSolver::new(exact_graph);
        let rep = exact.solve(&accel, false);
        println!("  converged solve: iterations {:?} converged {:?}", rep.iter().map(|x| x.iterations).collect::<Vec<_>>(), rep.iter().map(|x| x.converged).collect::<Vec<_>>());
        let mut total = AngLin::ZERO;
        for &j in &roots {
            let w = exact.impulse(j);
            let w16 = solver.impulse(j);
            total.lin += w.lin;
            total.ang += w.ang;
            let mat = &materials[graph.bonds[j].material];
            println!("  root bond {j}: converged force {:?} N, moment {:?} N m; per-frame solve after {frames} frames force {:?} moment {:?}", w.lin, w.ang, w16.lin, w16.ang);
            let st = exact.stress(j);
            print_stress("solver's stress (bend gain capped at 3)", &st, mat);
            let d = bond_damage(st, exact.health[j], graph.bonds[j].area, mat, dt, graph.settings.damage_rate);
            println!("    verdict: multiplier {:.4e}, command {}, damage {:.4e} of health {:.4e}", d.multiplier, d.command, d.damage, exact.health[j]);
            let geo = bond_stress(w, graph.normal[j], exact.health[j], graph.node_distance[j], f64::INFINITY, graph.settings.fibres);
            print_stress("same wrench, uncapped square-patch section (6/a^3, a measurement)", &geo, mat);
            let d = bond_damage(geo, exact.health[j], graph.bonds[j].area, mat, dt, graph.settings.damage_rate);
            println!("    verdict uncapped: multiplier {:.4e}, command {}, breaks {}", d.multiplier, d.command, d.multiplier >= 1.0);
        }
        println!("  root bonds' sum: force {:?} N, moment {:?} N m", total.lin, total.ang);
        // Beam theory: the free part's weight and the ball's about the root face (x = 0.1).
        let root_x = graph.bonds[roots[0]].centroid.x;
        let mut moment = 0.0;
        let mut shear = 0.0;
        for n in &graph.nodes {
            if n.mass > 0.0 {
                moment += n.mass * g.norm() * (n.position.x - root_x);
                shear += n.mass * g.norm();
            }
        }
        if with_ball {
            moment += weight * (ball[0] - root_x);
            shear += weight;
        }
        let root_area: f64 = roots.iter().map(|&j| graph.bonds[j].area).sum();
        let (b, h) = (root_area / 0.1, 0.1);
        let section = b * h * h / 6.0;
        println!("  beam theory: root shear {shear:.1} N, root moment {moment:.1} N m (the ball's arm {:.3} m); section {b:.2} x {h:.2} m, S = b h^2/6 = {section:.4e} m^3: bending stress M/S = {:.4e} Pa against tensile {:.2e}", ball[0] - root_x, moment / section, materials[0].tension_fatal);
        // The load path's f64 twin, same loads (the ball's force at its contact point on the
        // tip chunk's top face, as a force and its moment about the chunk's centre).
        let st = &m_lp.structures[0];
        let chunks: Vec<_> = st.chunks.iter().map(|c| stress_ref::load_path::Chunk { centre: c.center, mass: c.mass, inertia: c.inertia, body: 0, support: c.support != Support::None }).collect();
        let bonds: Vec<_> = bond_source.iter().map(|&(si, bi)| { let b = &m_lp.bonds[si][bi]; stress_ref::load_path::Bond::new(b.geometry.a, b.geometry.b, &b.geometry, &b.stiffness) }).collect();
        let net = stress_ref::load_path::Network::new(chunks, bonds);
        let mut f: Vec<[f64; 6]> = net.chunks.iter().map(|c| { let w = g * c.mass; [w.x, w.y, w.z, 0.0, 0.0, 0.0] }).collect();
        if with_ball {
            let contact = Vec3::new(ball[0], ball[1], 1.1);
            let force = g * BALL_MASS;
            let mt = (contact - net.chunks[tip].centre).cross(force);
            for (k, v) in [force.x, force.y, force.z, mt.x, mt.y, mt.z].iter().enumerate() {
                f[tip][k] += v;
            }
        }
        let fixed = net.fixed();
        let alive = vec![true; net.bonds.len()];
        let mut x = vec![[0.0; 6]; net.chunks.len()];
        let (its, rel) = net.solve(&f, &fixed, &alive, &mut x, 1e-12, 200_000);
        println!("  load path (load_path's scene: geometric sections and stiffnesses; f64 direct CG, {its} iterations, residual {rel:.1e}):");
        for &j in &roots {
            let q = net.force(j, &x);
            let rb = &m_lp.bonds[bond_source[j].0][bond_source[j].1];
            let gm = &rb.geometry;
            let sigma = q.lin.z / gm.area + q.ang.x.abs() / gm.s_t1 + q.ang.y.abs() / gm.s_t2;
            println!("    root bond {j}: local force (s1, s2, n) {:?} N, moment (b1, b2, t) {:?} N m; fibre tension N/A + |M1|/S1 + |M2|/S2 = {sigma:.4e} Pa = {:.3} x tensile {:.2e}", q.lin, q.ang, sigma / rb.strength.tensile, rb.strength.tensile);
        }
    }
}

fn gpu(name: &str, frames: usize, profile: Profile) {
    let gpu = stress_gpu::gpu::Gpu::new().expect("GPU");
    let mut s = scene(name, profile, frames as f64 / 60.0);
    // BLAST_DIAG_BALL_MASS=kg: the scene's first impactor's mass (a measurement: a load the
    // solver's model breaks, to see its own breaks reach the fracture's split).
    if let Some(mass) = std::env::var("BLAST_DIAG_BALL_MASS").ok().and_then(|v| v.parse::<f64>().ok()) {
        s.impactors[0].mass = mass;
        println!("(diagnostic) first impactor's mass {mass} kg");
    }
    let mut w = ThresholdWorld::with_first_shot(&gpu, &s, profile).expect("fracture world");
    println!("{name} under {} ({} frames): predict strikes {}, contact sweeps {}", profile.name(), frames, w.strike_prediction(), w.contact_fracture());
    let blast = w.fracture.blast().is_some();
    let (graph, materials) = match w.fracture.blast() {
        Some(b) => (Some(b.solver.graph.clone()), b.solver.materials().to_vec()),
        None => (None, Vec::new()),
    };
    let roots = graph.as_ref().map(root_bonds).unwrap_or_default();
    let tip = graph.as_ref().map(|g| tip_node(g, Vec3::new(0.72, 0.0, 0.0)));
    let (mut by_solver, mut by_fracture) = (0usize, 0usize);
    let mut last_loaded = 0usize;
    for f in 0..frames {
        let before = w.fracture.bonds_intact(&gpu);
        // The solver's wrenches before the frame (a broken bond's are zeroed by its own frame).
        let pre: Vec<AngLin> = w.fracture.blast().map(|b| b.solver.impulses()).unwrap_or_default();
        w.step_frame(&gpu).expect("frame");
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        let after = w.fracture.bonds_intact(&gpu);
        let c = w.fracture.counters(&gpu);
        let loads: Vec<[f32; 4]> = gpu.read_range(&w.fracture.loads, 0, w.tables.chunks.len());
        let loaded: Vec<(usize, f32)> = loads.iter().enumerate().filter(|(_, l)| l[0] > 0.0).map(|(k, l)| (k, l[0])).collect();
        let total_load: f32 = loaded.iter().map(|x| x.1).sum();
        let shot = w.shot_states(&gpu).first().map(|(p, v, _)| (*p, *v));
        let changed = loaded.len() != last_loaded;
        last_loaded = loaded.len();
        let mut line = format!("frame {f}: shot at {:?} moving {:?}; broken {} (counter), error {}, pieces {}, peak utilization {:.4}; chunk loads on {} chunks, sum |F| {:.1} N", shot.map(|x| x.0), shot.map(|x| x.1), c.broken, c.error, c.pieces, c.peak_utilization, loaded.len(), total_load);
        if let (Some(g), Some(b)) = (graph.as_ref(), w.fracture.blast()) {
            let health = b.solver.health();
            let reports = b.solver.reports();
            let accel: Vec<[f32; 4]> = gpu.read_range(&b.solver.buffers.accel, 0, 2 * g.node_count());
            let impulses = b.solver.impulses();
            let (mut fs, mut ff) = (0, 0);
            for j in 0..g.bond_count() {
                if before[j] && !after[j] {
                    if health[j] > 0.0 { ff += 1 } else { fs += 1 }
                }
            }
            if std::env::var("BLAST_DIAG_BONDS").is_ok_and(|v| v == "1") {
                for j in (0..g.bond_count()).filter(|&j| before[j] && !after[j]) {
                    let b = &g.bonds[j];
                    let [n0, n1] = b.nodes;
                    let st = g.bond_stress_of(j, pre[j], b.area);
                    println!("  frame {f} breaks bond {j} ({}): nodes {n0} at {:?} ({:.2} kg), {n1} at {:?} ({:.2} kg); centroid {:?} normal {:?} area {:.4e}; the wrench before this frame (the last frame's solve) force {:?} moment {:?}", if health[j] > 0.0 { "fracture" } else { "solver" }, g.nodes[n0].position, g.nodes[n0].mass, g.nodes[n1].position, g.nodes[n1].mass, b.centroid, g.normal[j], b.area, pre[j].lin, pre[j].ang);
                    print_stress("that wrench's stress at full area", &st, &materials[b.material]);
                }
            }
            by_solver += fs;
            by_fracture += ff;
            let mut worst = (0.0f64, 0usize);
            for j in 0..g.bond_count() {
                if health[j] > 0.0 {
                    let st = g.bond_stress_of(j, impulses[j], health[j]);
                    let r = ratio(&st, &materials[g.bonds[j].material]);
                    if r > worst.0 {
                        worst = (r, j);
                    }
                }
            }
            line += &format!("; solver: {} islands, iterations {:?}, converged {}/{}, skipped {}; largest stress/fatal {:.4} (bond {}); breaks this frame: solver {fs}, fracture {ff}", reports.len(), reports.iter().map(|r| r.iterations).collect::<Vec<_>>(), reports.iter().filter(|r| r.converged).count(), reports.len(), reports.iter().filter(|r| r.skipped).count(), worst.0, worst.1);
            if let Some(t) = tip {
                line += &format!("; tip node {t} input {:?} (load {:?})", &accel[2 * t + 1][..3], loads[t]);
            }
            if name == "plate_weight" && (f < 3 || f + 1 == frames || f % 60 == 59 || changed) {
                println!("{line}");
                for &j in &roots {
                    let st = g.bond_stress_of(j, impulses[j], health[j]);
                    println!("  root bond {j}: health {:.4e} force {:?} moment {:?}", health[j], impulses[j].lin, impulses[j].ang);
                    print_stress("stress", &st, &materials[g.bonds[j].material]);
                }
                continue;
            }
        }
        if f < 3 || f + 1 == frames || f % 60 == 59 || before != after || !blast || changed {
            println!("{line}");
        }
    }
    let c = w.fracture.counters(&gpu);
    println!("end: broken {} (solver {by_solver}, fracture {by_fracture}), pieces {}, error {}, peak utilization {:.4}", c.broken, c.pieces, c.error, c.peak_utilization);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("house") => house(args.get(1).and_then(|v| v.parse().ok()).unwrap_or(15)),
        Some("cpu") => cpu(args.get(1).and_then(|v| v.parse().ok()).unwrap_or(15)),
        Some("gpu") => {
            let name = args.get(1).expect("gpu SCENE [FRAMES] [PROFILE]");
            let frames = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(15);
            let profile = args.get(3).map(|p| Profile::parse(p).expect("a profile")).unwrap_or(Profile::BlastGpu);
            gpu(name, frames, profile)
        }
        _ => eprintln!("usage: blast_standing_loads cpu [FRAMES] | gpu SCENE [FRAMES] [PROFILE]"),
    }
}
