//! Combined B7/B8. The same street pulse and five-level frames as
//! two_buildings.rs. A detached panel can fall onto a rear gallery in B.
//! No cuts, secondary pulses, imposed velocities or timed failures.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::{LoadDesc, Support, TimeFunction},
    snapshot::BondStatus,
    solver::Activity,
    world::{LearnedFrameBins, World},
};
const DT: f64 = 2e-5;
const LAST: usize = 110000;
const M: f64 = 0.5 * 1.0 * 1.4 * 2000.;
fn pose_energy(w: &World) -> f64 {
    w.mechanical_energy() - w.solver.elastic_energy() + w.solver.elastic_energy_at_pose()
}

#[path = "street_cascade/facing.rs"]
mod facing;
#[path = "street_cascade/footprints.rs"]
mod footprints;
#[path = "street_cascade/two_facades.rs"]
mod two_facades;

fn trial(name: &str, offset: f64, speed: f64, reinforced: bool) -> Value {
    simulate(name, offset, speed, reinforced, None)
}

fn simulate(
    name: &str,
    offset: f64,
    speed: f64,
    reinforced: bool,
    facing_layout: Option<facing::Layout>,
) -> Value {
    let refinement = facing_layout.map_or(1, |layout| layout.refinement);
    let dt = DT / refinement as f64;
    let level = 4;
    let mut s = new_scene(
        "two-buildings",
        "Gravity, floor landings and two separate frames",
    );
    s.sim.frame_dt = dt;
    // Reaching the compressive strength exhausts a finite layer, not
    // the entire depth compressed elastically before that event.
    s.sim.methods.fresh_crush_work = true;
    s.sim.methods.midpoint_spin = facing_layout.is_some();
    s.sim.methods.crush_front = facing_layout.is_some();
    s.sim.contact_restitution = 1.;
    s.sim.contact_friction = Some(0.);
    // Same illustrative shear joint as spread.rs, with full-height
    // geometry. A 1.4 tonne and B 3.072 tonne wall rest on paired
    // side bonds. Only the bottom landing of each structure is fixed.
    let mut mat = Material::analytic_test();
    mat.tensile_strength = 1e8;
    mat.compressive_strength = 1e8;
    mat.cohesion = 1e8;
    mat.friction = 0.;
    mat.fracture_energy.shear = 1e-3;
    s.materials.insert("pier".into(), mat.clone());
    mat.cohesion = 2e5;
    s.materials.insert("deck".into(), mat.clone());
    s.materials.insert("panel".into(), mat);
    for (name, x, y, half) in [
        ("A", 0., 0., Vec3::new(0.25, 0.5, 0.7)),
        ("B", 4.5, offset, Vec3::new(0.2, 0.8, 1.2)),
    ] {
        let mut chunks = vec![];
        for n in 0..5 {
            let z = n as f64 * 3.;
            let mut floor = chunk(
                Vec3::new(x, y, z + 0.12),
                Vec3::new(1.1, half.y + 0.3, 0.12),
                "pier",
            );
            if n == 0 {
                floor.support = Support::Fixed;
            }
            chunks.push(floor);
            for side in [-1., 1.] {
                chunks.push(chunk(
                    Vec3::new(x, y + side * (half.y + 0.15), z + 1.62),
                    Vec3::new(half.x, 0.15, 1.38),
                    "pier",
                ));
            }
            chunks.push(chunk(Vec3::new(x, y, z + 1.62), half, "panel"));
        }
        if name == "B" {
            // A rear wing attached to B at its foundation. Three suspended
            // decks are progressively wider below. Piers remain outside
            // the falling path. The vertical clearance is 2.76 m.
            let mut base = chunk(Vec3::new(10.4, y, 0.12), Vec3::new(4.8, 2.3, 0.12), "pier");
            base.support = Support::Fixed;
            chunks.push(base);
            for side in [-1., 1.] {
                chunks.push(chunk(
                    Vec3::new(11.6, y + side * 2.1, 4.74),
                    Vec3::new(2.6, 0.2, 4.5),
                    "pier",
                ));
            }
            for i in 0..3 {
                let h = 1.2 + i as f64 * 0.2;
                let z = 9.12 - 3. * i as f64;
                chunks.push(chunk(
                    Vec3::new(11.6, y, z),
                    Vec3::new(2.6, h, 0.12),
                    "deck",
                ));
                for side in [-1., 1.] {
                    chunks.push(chunk(
                        Vec3::new(11.6, y + side * (1.9 + h) / 2., z),
                        Vec3::new(2.6, (1.9 - h) / 2., 0.12),
                        "pier",
                    ));
                }
            }
        }
        let bonds = auto_bonds(&chunks, |a, b| {
            if a.material == "panel"
                || b.material == "panel"
                || (!reinforced && (a.material == "deck" || b.material == "deck"))
            {
                "panel".into()
            } else {
                "pier".into()
            }
        });
        assert_eq!(bonds.len(), if name == "A" { 28 } else { 43 });
        s.bodies.push(body(name, chunks, bonds));
    }
    let id = 4 * level - 1;
    s.loads.push(LoadDesc::PointForce {
        body: "A".into(),
        chunk: id,
        direction: [1., 0., 0.],
        point: None,
        magnitude: TimeFunction::HalfSine {
            start: 0.002,
            duration: 0.008,
            peak: M * speed * std::f64::consts::FRAC_PI_2 / 0.008,
        },
    });
    assert!(
        s.sim.methods.layer_contact,
        "this control checks the elastic layer ledger"
    );
    assert_eq!(s.bodies.len(), 2);
    if let Some(layout) = facing_layout {
        facing::install(&mut s, id, 0);
        if layout.both {
            facing::install(&mut s, id, 1);
        }
    }
    let count_a = s.bodies[0].chunks.len();
    let mut w = World::new(&s);
    w.solver.endpoint_fracture = facing_layout.is_some_and(|layout| layout.endpoint);
    let mut debris = [facing::Debris::default(), facing::Debris::default()];
    let mut simultaneous = (0, [0usize; 2]);
    let mut footprints = footprints::Footprints::default();
    assert!(matches!(
        s.sim.solve_mode,
        stress_ref::scene::SolveMode::Explicit
    ));
    // A4, B4, rear levels 4, 3, 2 and foundation.
    let probes = [(0, 15), (1, 15), (1, 23), (1, 26), (1, 29), (1, 20)];
    let mut loss = [0; 6];
    let mut hits = [0; 6];
    let mut frames = vec![];
    let mut peak = 0;
    let mut contacts = vec![];
    let mut donors = vec![];
    let mut work = 0.;
    let mut shift = 0.;
    let mut drive = 0.;
    let cached_initial = w.mechanical_energy();
    let initial = pose_energy(&w);
    let mut transfer = 0.;
    let mut activity = vec![];
    let mut last_moving = [vec![], vec![]];
    let mut initial_z = [0.; 6];
    let mut moving = [0; 6];
    let mut landing = std::collections::VecDeque::new();
    let mut delivered = [0.; 6];
    for n in 0..=LAST * refinement {
        let mut event = false;
        if n > 0 {
            let mut ids = [vec![], vec![]];
            for c in &w.solver.clusters {
                if !c.anchored && c.activity == Activity::Active && !c.driven {
                    ids[c.structure].push(c.id);
                }
            }
            peak = peak.max(ids[0].len() + ids[1].len());
            if n == 1 || ids != last_moving {
                activity.push((n, ids.clone()));
                last_moving = ids;
            }
            let velocities: Vec<_> = (0..count_a + s.bodies[1].chunks.len())
                .map(|i| {
                    if i < count_a {
                        w.solver.chunk_velocity(0, i)
                    } else {
                        w.solver.chunk_velocity(1, i - count_a)
                    }
                })
                .collect();
            let LoadDesc::PointForce { magnitude, .. } = &s.loads[0] else {
                unreachable!()
            };
            let pulse = magnitude.eval(w.solver.time) * dt;
            w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, dt));
            if facing_layout.is_some_and(|layout| layout.both) {
                w.learned_bins.as_mut().unwrap().layer_pairs = Some(Vec::new());
            }
            w.step_frame();
            drive += 0.5 * pulse * (velocities[id].0.x + w.solver.chunk_velocity(0, id).0.x);
            assert_eq!(w.solver.substeps, n as u64);
            let bins = w.learned_bins.take().unwrap();
            if facing_layout.is_some() {
                let mut counts = [0; 2];
                for (i, stats) in debris.iter_mut().enumerate() {
                    let (changed, moving) = stats.observe(n, &w, &bins, i);
                    event |= changed;
                    counts[i] = moving;
                }
                if counts.iter().sum::<usize>() > simultaneous.1.iter().sum::<usize>() {
                    simultaneous = (n, counts);
                    event = true;
                }
                footprints.record(&w);
            }
            let mut net = Vec3::ZERO;
            let mut struck = vec![];
            for i in 0..2 {
                for (j, &touch) in bins.contacted[i].iter().enumerate() {
                    let mut impulse = bins.impulse_force[0][i][j];
                    if i == 0 && j == id {
                        impulse.x -= pulse;
                    }
                    net += impulse;
                    if i == 1 {
                        transfer += impulse.x;
                    }
                    if !touch {
                        continue;
                    }
                    let (v, r) = w.solver.chunk_velocity(i, j);
                    let (v0, r0) = velocities[count_a * i + j];
                    work += 0.5 * (impulse.dot(v + v0) + bins.impulse_torque[0][i][j].dot(r + r0));
                    shift += 0.5 * (impulse.dot(v - v0) + bins.impulse_torque[0][i][j].dot(r - r0));
                    struck.push((i, j, impulse.to_array()));
                }
            }
            assert!(net.norm() < 1e-7);
            assert!((shift + work - w.contact.work).abs() < 1e-7);
            for (p, &(i, j)) in probes.iter().enumerate() {
                if hits[p] == 0 && struck.iter().any(|&(a, b, _)| a == i && b == j) {
                    hits[p] = n;
                    if p > 0 {
                        // Confirm the immediate donor and recipient at the same
                        // step. Other contacts can coexist in building A.
                        let (a, b) = probes[p - 1];
                        let give = bins.impulse_force[0][a][b];
                        let take = bins.impulse_force[0][i][j];
                        if let Some(trace) = &bins.layer_pairs {
                            let mut net = Vec3::ZERO;
                            for &([u, v], impulse) in trace {
                                let (from, force_dt) = if u == (i, j) {
                                    (v, impulse)
                                } else if v == (i, j) {
                                    (u, -impulse)
                                } else {
                                    continue;
                                };
                                if force_dt.norm2() == 0. {
                                    continue;
                                }
                                net += force_dt;
                                donors.push((p, n, from, (i, j), force_dt.to_array()));
                                // Only receiver facing can replace the bare
                                // B panel as the first top-deck donor.
                                let facing_donor =
                                    p == 2 && from.0 == 1 && (32..224).contains(&from.1);
                                assert!(from == (a, b) || facing_donor);
                                assert!(bins.contacted[from.0][from.1]);
                            }
                            assert!((net - take).norm() < 1e-7);
                        } else {
                            assert!(bins.contacted[a][b] && (give + take).norm() < 1e-7);
                        }
                        delivered[p] = if p == 1 { take.x } else { -take.z };
                        assert!(delivered[p] > 0.);
                    }
                    event = true;
                    println!("{name} first contact {p} at {n}");
                }
            }
            if event {
                contacts.push((n, struck));
            }
        }
        for (p, &(i, j)) in probes.iter().enumerate() {
            let c = &w.solver.clusters[w.solver.chunks[i][j].cluster];
            let z = w.solver.chunk_position(i, j).z;
            if n == 0 {
                initial_z[p] = z;
            }
            if p == 2
                && facing_layout.is_some_and(|layout| layout.both)
                && (loss[p] == 0 || n <= loss[p] + 10 * refinement)
            {
                // Fixed time window straddling support loss. Preserve both
                // world and frame displacement to expose a spurious jump
                // at the transition from the anchored to the free frame.
                if loss[p] == 0 && landing.len() >= 10 * refinement {
                    landing.pop_front();
                }
                let hid = w.solver.chunks[i][j].u;
                let (v, _) = w.solver.chunk_velocity(i, j);
                landing.push_back(json!({"n":n,"anchored":c.anchored,
                    "depth":initial_z[p]-z, "hidden_z":hid.z,"vz":v.z}));
            }
            if !c.anchored && loss[p] == 0 {
                loss[p] = n;
                event = true;
                println!("{name} release {p} at {n}");
            }
            if p >= 2 && initial_z[p] - z > 0.001 && moving[p] == 0 {
                moving[p] = n;
                event = true;
            }
        }
        if n % (500 * refinement) == 0 || event {
            let snap = w.snapshot();
            let boxes: Vec<_> = snap
                .chunks
                .iter()
                .map(|c| {
                    json!({
                        "id":[c.body,c.chunk], "center":c.center, "half":c.half_extents,
                        "rotation":c.rotation, "anchored":c.anchored, "cluster":c.cluster
                    })
                })
                .collect();
            let broken: Vec<_> = snap
                .bonds
                .iter()
                .filter(|b| b.status == BondStatus::Broken)
                .map(|b| [b.body, b.a, b.b])
                .collect();
            frames.push(json!({
                "n":n, "boxes":boxes, "broken":broken, "work":work,
                "loss":w.contact.dissipated+shift, "stored":w.contact.stored, "drive":drive,
                "modelled_loss":w.contact.modelled,
                "cached_residual":w.mechanical_energy()-cached_initial+w.dissipated_energy()+shift-drive,
                "bond_cached":w.solver.elastic_energy(),"bond_pose":w.solver.elastic_energy_at_pose(),
                "residual":pose_energy(&w)-initial+w.dissipated_energy()+shift-drive,
                "impulse":transfer, "awake":last_moving[0].len()+last_moving[1].len()
            }));
        }
    }
    println!("{name} hit {hits:?}, release {loss:?}, moving {moving:?}, peak {peak}, work {work} J, impulse {transfer}");
    // Evaluate the same 0.1% energy budget as two_buildings.rs.
    // This demonstration preserves failed energy checks as diagnostics.
    let budget = 0.001 * 0.5 * M * speed * speed;
    let loss_j = w.contact.dissipated + shift;
    let residual = pose_energy(&w) - initial + w.dissipated_energy() + shift - drive;
    let energy_ok = loss_j.abs() < budget && residual.abs() < budget;
    println!("{name}: midpoint loss {loss_j}, residual {residual}, budget {budget}, energy pass {energy_ok}");
    println!(
        "{name}: modelled loss {} J, unaccounted {} J",
        w.contact.modelled,
        loss_j - w.contact.modelled
    );
    println!("{name}: simultaneous facing {simultaneous:?}");
    let data = json!({
        "name":name,"facing":debris[0],"receiver_facing":debris[1],"simultaneous_facing":simultaneous,
        "speed":speed,"offset":offset,"reinforced":reinforced,"level":level,"donors":donors,
        "endpoint":w.solver.endpoint_fracture,"landing":landing, "dt":dt,"frames":frames,"contacts":contacts,"activity":activity,"peak":peak,
        "hit":hits,"release":loss,"moving":moving,"delivered":delivered,
        "budget":budget,"energy_ok":energy_ok,"fresh_crush_work":s.sim.methods.fresh_crush_work,
        "midpoint_spin":s.sim.methods.midpoint_spin,"crush_front":s.sim.methods.crush_front,
        "footprints":footprints.report(name,&w)
    });
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join(format!("{name}.json")),
            serde_json::to_vec(&data).unwrap(),
        )
        .unwrap();
    }
    data
}

#[test]
fn through_the_street() {
    let run = trial("cascade", 0., 28., false);
    check_progression(&run, 20);
    assert_eq!(
        run["energy_ok"], true,
        "check late rebound after the last landing"
    );
}
fn check_progression(run: &Value, count_a: usize) {
    let hit = |i: usize| run["hit"][i].as_u64().unwrap();
    let release = |i: usize| run["release"][i].as_u64().unwrap();
    assert!(0 < release(0) && release(0) < hit(1));
    assert!(hit(1) < release(1) && release(1) < hit(2));
    for i in 2..5 {
        let first_mm = run["moving"][i].as_u64().unwrap();
        assert!(hit(i) < release(i) && release(i) < first_mm && first_mm < hit(i + 1));
        let frame = run["frames"]
            .as_array()
            .unwrap()
            .iter()
            .find(|f| f["n"] == hit(i + 1))
            .unwrap();
        // Each deck loses support and drops more than half a storey.
        let index = count_a + 23 + 3 * (i - 2);
        let deck = &frame["boxes"][index];
        assert_eq!(deck["anchored"], false);
        assert!(9.12 - 3. * (i - 2) as f64 - deck["center"][2].as_f64().unwrap() > 1.5);
    }
    assert_eq!(release(5), 0);
}

#[test]
fn controls() {
    let miss = trial("miss", 5., 28., false);
    let light = trial("light", 0., 0.1, false);
    let strong = trial("reinforced", 0., 28., true);
    assert_eq!(miss["energy_ok"], true);
    assert_eq!(strong["energy_ok"], true);
    assert_eq!(light["energy_ok"], true);
    assert_ne!(miss["release"][0], 0);
    assert_eq!(light["release"][0], 0);
    for run in [miss, light] {
        assert_eq!(run["hit"][1], 0);
        for f in run["frames"].as_array().unwrap() {
            assert_eq!(f["impulse"], 0.);
            assert!(f["broken"].as_array().unwrap().iter().all(|b| b[0] == 0));
        }
    }
    assert_ne!(strong["hit"][2], 0);
    assert_ne!(strong["release"][1], 0);
    for i in 2..6 {
        assert_eq!(strong["release"][i], 0);
    }
    for i in 3..6 {
        assert_eq!(strong["hit"][i], 0);
    }
}
