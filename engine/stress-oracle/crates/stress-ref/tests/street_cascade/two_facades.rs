//! Same 2.2 s pulse and recovery as the source-only case. Fully back both
//! panels. Receiver facing must be shed through transfer alone. The first
//! landing can now have many donors. Keep both progression and loss gates.
//! Use the filter `two_facades::both_` for the entering-pose baseline,
//! or `two_facades::endpoint_` for the zero-time fracture check, with
//! the same cargo flags as facing.rs. Both retain failed recordings.
use super::*;
use facing::Layout;

fn run_pair(name: &str, speed: f64, refinement: usize, endpoint: bool) -> Value {
    simulate(
        name,
        0.,
        speed,
        false,
        Some(Layout {
            refinement,
            both: true,
            endpoint,
        }),
    )
}

fn check_light(run: Value) {
    assert_eq!(run["peak"], 0);
    assert_eq!(run["simultaneous_facing"], json!([0, [0, 0]]));
    assert_eq!(run["hit"], json!([0, 0, 0, 0, 0, 0]));
    assert_eq!(run["energy_ok"], true);
}

#[test]
#[ignore = "two fully faced panels, full CPU control"]
fn both_light() {
    check_light(run_pair("both_light", 0.1, 1, false));
}

#[test]
#[ignore = "two fully faced panels, full CPU scene"]
fn both_street() {
    check_dual(&run_pair("both_street", 28., 1, false));
}

#[test]
#[ignore = "two fully faced panels, same gates at half step"]
fn both_refined() {
    check_dual(&run_pair("both_refined", 28., 2, false));
}

#[test]
#[ignore = "endpoint brittle release at the original time step"]
fn endpoint_street() {
    check_dual(&run_pair("endpoint_street", 28., 1, true));
}

#[test]
#[ignore = "endpoint brittle release at half step"]
fn endpoint_refined() {
    check_dual(&run_pair("endpoint_refined", 28., 2, true));
}

#[test]
#[ignore = "light control, endpoint brittle release"]
fn endpoint_light() {
    check_light(run_pair("endpoint_light", 0.1, 1, true));
}

fn check_dual(run: &Value) {
    let hit = run["hit"][1].as_u64().unwrap();
    assert!(hit < run["receiver_facing"]["first_free"].as_u64().unwrap());
    // A single observation across both structures, never the sum of maxima.
    let counts = &run["simultaneous_facing"][1];
    assert_eq!(counts, &json!([70, 192]));
    assert_eq!(run["frames"][0]["boxes"].as_array().unwrap().len(), 314);
    assert!(run["receiver_facing"]["impulse_norm_sum"].as_f64().unwrap() > 0.);
    // A freely moving singleton replaces the anchored frame's local
    // displacement at release. No position jump may stand in for motion.
    // This explicit drift uses the post-kick velocity over one whole dt.
    let window = run["landing"].as_array().unwrap();
    let dt = run["dt"].as_f64().unwrap();
    assert_eq!(window.first().unwrap()["anchored"], true);
    assert_eq!(window.last().unwrap()["anchored"], false);
    for pair in window.windows(2) {
        assert_eq!(pair[1]["n"], pair[0]["n"].as_u64().unwrap() + 1);
        let drop = pair[1]["depth"].as_f64().unwrap() - pair[0]["depth"].as_f64().unwrap();
        let drift = -pair[1]["vz"].as_f64().unwrap() * dt;
        assert!(
            (drop - drift).abs() < 1e-11,
            "vertical handover discontinuity"
        );
    }
    facing::check_facing(run);
}

/// Split primitive only. Explicitly supply a partial partition as a GPU
/// connectivity pass would. This is *not* a load-driven 10k demonstration.
/// One intact column remains on the backing. In common free fall there
/// is no relative load, so every fragment keeps its horizontal velocity
/// and gains precisely g dt downward, with no exchange of momentum.
#[test]
fn ten_thousand_releases_preserve_the_uncut_column_and_free_fall() {
    const COLUMNS: usize = 101;
    const ROWS: usize = 100;
    let mut s = new_scene("partial", "Large simultaneous cut with surviving joints");
    s.sim.frame_dt = DT;
    s.materials.insert("pier".into(), Material::analytic_test());
    let slab = chunk(Vec3::ZERO, Vec3::new(0.2, 10.1, 5.), "pier");
    let mut panel = body("test", vec![slab], vec![]);
    panel.linear_velocity = [3., 0., 0.];
    s.bodies.push(panel);
    facing::install(&mut s, 0, 0);
    let mut w = World::new(&s);
    assert_eq!(w.solver.clusters.len(), 1);
    let mut parts = vec![vec![0]];
    for i in 1..=ROWS * COLUMNS {
        if (i - 1) % COLUMNS == 0 {
            parts[0].push(i);
        } else {
            parts.push(vec![i]);
        }
    }
    w.solver.split_cluster_into(0, parts);
    assert_eq!(w.solver.clusters.len(), 10001);
    assert_eq!(w.solver.handovers.len(), 10000);
    // Independent row-major oracle for membership AND order at both
    // endpoints. The middle of the bond list is interleaved with cuts.
    let kept: Vec<_> = (0..ROWS).map(|i| i * COLUMNS).collect();
    let adj = &w.solver.chunk_bonds[0];
    assert_eq!(adj[0], kept);
    for (edge, incident) in adj[1..].iter().enumerate() {
        if edge % COLUMNS == 0 {
            assert_eq!(incident, &[edge]);
        } else {
            assert!(incident.is_empty());
        }
    }
    let expected = Vec3::new(3., 0., -9.81 * DT);
    w.step_frame();
    assert_eq!(w.solver.substeps, 1);
    assert_eq!(w.solver.clusters.len(), 10001);
    for c in &w.solver.clusters {
        assert!(!c.anchored && !c.driven && c.activity == Activity::Active);
        assert!((c.velocity - expected).norm() < 1e-12, "{:?}", c.velocity);
    }
}

/// Equal simultaneous hits leave zero net impulse on the centre. A
/// single-donor check on the net would miss both. Start at exact touch.
#[test]
fn opposed_hits_preserve_both_donors_even_when_the_net_vanishes() {
    let mut s = new_scene("opposed", "Opposite simultaneous contacts");
    s.gravity = [0.; 3];
    s.sim.frame_dt = DT;
    s.materials.insert("pier".into(), Material::analytic_test());
    for (name, x, vx) in [("left", -1., 1.), ("centre", 0., 0.), ("right", 1., -1.)] {
        let block = chunk(Vec3::new(x, 0., 0.), Vec3::new(0.5, 0.5, 0.5), "pier");
        let mut moving = body(name, vec![block], vec![]);
        moving.linear_velocity = [vx, 0., 0.];
        s.bodies.push(moving);
    }
    let mut w = World::new(&s);
    w.step_frame();
    let mut bins = LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT);
    bins.layer_pairs = Some(Vec::new());
    w.learned_bins = Some(bins);
    w.step_frame();
    assert_eq!(w.solver.substeps, 2);
    let bins = w.learned_bins.unwrap();
    let pairs = bins.layer_pairs.unwrap();
    assert_eq!(pairs.len(), 2);
    assert!(bins.contacted[1][0]);
    assert!(bins.impulse_force[0][1][0].norm() < 1e-10);
    for outer in [0, 2] {
        let expected = bins.impulse_force[0][outer][0];
        assert!(if outer == 0 {
            expected.x < 0.
        } else {
            expected.x > 0.
        });
        let &(ends, impulse) = pairs
            .iter()
            .find(|(ends, _)| ends.contains(&(outer, 0)))
            .unwrap();
        assert!(ends.contains(&(1, 0)));
        let measured = if ends[0].0 == outer {
            impulse
        } else {
            -impulse
        };
        assert!((measured - expected).norm() < 1e-12);
    }
}

/// At t=0 the bond is unloaded. A free end pulls axially away from a
/// fixed cube. The first drift opens it by v dt. Tensile onset is
/// ft L/E = 0.1 mm, final separation 2 Gt/ft = 0.2 mm. A break at
/// the reached endpoint must not advance the separated body again.
#[test]
fn tensile_release_at_the_reached_pose() {
    for (travel, fracture, broken) in [
        (0.00005, true, false),
        (0.00025, false, false),
        (0.00025, true, true),
    ] {
        let mut s = new_scene("pull", "Tensile separation");
        s.gravity = [0.; 3];
        s.sim.frame_dt = 1e-5;
        s.materials.insert("test".into(), Material::analytic_test());
        let half = Vec3::new(0.05, 0.05, 0.05);
        let mut chunks = vec![
            chunk(Vec3::ZERO, half, "test"),
            chunk(Vec3::new(0.1, 0., 0.), half, "test"),
        ];
        chunks[0].support = Support::Fixed;
        let bonds = auto_bonds(&chunks, |_, _| "test".into());
        s.bodies.push(body("couple", chunks, bonds));
        let mut w = World::new(&s);
        w.solver.endpoint_fracture = true;
        w.solver.config.fracture = fracture;
        let speed = travel / s.sim.frame_dt;
        w.solver.chunks[0][1].v = Vec3::new(speed, 0., 0.);
        w.step_frame();
        assert_eq!(w.solver.substeps, 1);
        assert!((w.solver.chunk_position(0, 1).x - (0.1 + travel)).abs() < 1e-12);
        assert!((w.solver.chunk_velocity(0, 1).0.x - speed).abs() < 1e-12);
        assert_eq!(w.solver.broken_bond_count(), usize::from(broken));
        assert_eq!(w.solver.clusters.len(), if broken { 2 } else { 1 });
        if broken {
            // At the endpoint, the frozen elastic potential 1/2 k x²
            // is released. Only Gt A counts as material work, the rest
            // is the separate one-step softening overshoot.
            let released = 0.5 * 1e9 * 0.01 / 0.1 * travel * travel;
            let law = 100. * 0.01;
            for _ in 0..2 {
                let e = &w.solver.energy;
                assert!((e.bond_dissipation - law).abs() < 1e-11);
                assert!((e.softening_overshoot - (released - law)).abs() < 1e-11);
                assert_eq!(e.split_release, 0.);
                w.step_frame();
            }
        } else {
            assert_eq!(w.solver.energy.bond_dissipation, 0.);
        }
    }
}
