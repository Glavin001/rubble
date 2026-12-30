//! B3. One connected span, two receiving seats. Only shear capacity
//! changes between the collapse and rebound runs. No scripted failure.
use serde_json::{json, Value};
use stress_ref::{
    builders::*,
    material::Material,
    math::Vec3,
    scene::Support,
    snapshot::BondStatus,
    world::{LearnedFrameBins, World},
};
const DT: f64 = 1e-5;
const G: f64 = 9.81;
fn trial(height: f64, weak: bool) -> Value {
    let mut s = new_scene("landing", "free span onto two suspended seats");
    s.sim.frame_dt = DT;
    s.sim.contact_restitution = 1.;
    s.sim.contact_friction = Some(0.);
    let mut m = Material::analytic_test();
    m.tensile_strength = 1e8;
    m.compressive_strength = 1e8;
    m.cohesion = 1e8;
    m.friction = 0.;
    m.fracture_energy.shear = 1e-3;
    s.materials.insert("solid".into(), m.clone());
    if weak {
        m.cohesion = 2e5;
    }
    s.materials.insert("seat".into(), m);
    let span: Vec<_> = (-1..=1)
        .map(|i| {
            chunk(
                Vec3::new(0.2 * i as f64, 0., height + 0.2),
                Vec3::new(0.1, 0.08, 0.1),
                "solid",
            )
        })
        .collect();
    let bonds = auto_bonds(&span, |_, _| "solid".into());
    assert_eq!(bonds.len(), 2);
    s.bodies.push(body("span", span, bonds));
    for (name, x) in [("left", -0.2), ("right", 0.2)] {
        let seat: Vec<_> = (-1..=1)
            .map(|i| {
                let mut c = chunk(Vec3::new(x, 0.2 * i as f64, 0.), Vec3::splat(0.1), "seat");
                if i != 0 {
                    c.support = Support::Fixed;
                }
                c
            })
            .collect();
        let bonds = auto_bonds(&seat, |_, _| "seat".into());
        assert_eq!(bonds.len(), 2);
        s.bodies.push(body(name, seat, bonds));
    }
    let mut w = World::new(&s);
    let masses: Vec<Vec<f64>> = w
        .solver
        .structures
        .iter()
        .map(|s| s.chunks.iter().map(|c| c.mass).collect())
        .collect();
    let mut frames = vec![];
    let end = (((2. * height / G).sqrt() + 0.04) / (DT * 100.)).ceil() as usize * 100;
    let mut first = [None; 2];

    let mut released = None;
    let mut work = 0.;

    let mut reaction = [0.; 2];
    let mut seats = [0.; 2];
    let mut span = 0.;
    let mut energy = 0.;
    for n in 0..=end {
        if n > 0 {
            assert!((w.substep_dt() - DT).abs() < 1e-15);
            w.learned_bins = Some(LearnedFrameBins::new(&w.solver, 1, w.solver.time, DT));
            let prev: [_; 9] = std::array::from_fn(|i| w.solver.chunk_velocity(i / 3, i % 3));
            w.step_frame();
            let bins = w.learned_bins.take().unwrap();
            // Force times the velocity midpoint measures contact work, including
            // spin. Keep the solver's end-velocity estimate as a separate diagnostic.
            for (i, (v0, omega0)) in prev.into_iter().enumerate() {
                let (b, c) = (i / 3, i % 3);
                let (v, omega) = w.solver.chunk_velocity(b, c);
                work += 0.5
                    * (bins.impulse_force[0][b][c].dot(v + v0)
                        + bins.impulse_torque[0][b][c].dot(omega + omega0));
            }
            span += bins.impulse_force[0][0].iter().map(|x| x.z).sum::<f64>();
            for i in 0..2 {
                let f = &bins.impulse_force[0][i + 1];
                assert!(
                    f[0].z.abs() < 1e-12 && f[2].z.abs() < 1e-12,
                    "n {n} f {f:?}"
                );
                seats[i] -= f[1].z;
                reaction[i] += (w.solver.reaction_world(i + 1, 0).0.z
                    + w.solver.reaction_world(i + 1, 2).0.z)
                    * DT;
                if f[1].z < 0. {
                    first[i].get_or_insert(n);
                }
            }
        }
        let snap = w.snapshot();
        if n == 0 {
            energy = snap.energy.mechanical;
        }
        let p: Vec<_> = snap.chunks.iter().map(|c| c.center).collect();
        let v: Vec<_> = snap.chunks.iter().map(|c| c.velocity).collect();
        assert_eq!(p.len(), 9);
        let breaks: Vec<_> = snap
            .bonds
            .iter()
            .filter(|b| b.status == BondStatus::Broken)
            .map(|b| [b.body, b.a, b.b])
            .collect();
        assert_eq!(snap.bonds.len(), 6);
        assert!(breaks.iter().all(|b| weak && b[0] != 0));
        if !breaks.is_empty() {
            released.get_or_insert(n);
        }
        let dv = G * DT * n as f64;
        let source: f64 = (0..3).map(|i| masses[0][i] * (v[i][2] + dv)).sum();
        assert!((source - span).abs() < 1e-7);
        for i in 0..2 {
            let target: f64 = (0..3)
                .map(|c| masses[i + 1][c] * (v[3 * (i + 1) + c][2] + dv))
                .sum();
            assert!((target - reaction[i] + seats[i]).abs() < 1e-7);
        }
        assert!((span - seats.iter().sum::<f64>()).abs() < 1e-7);
        if n % 100 == 0 || (height - 0.5 * G * DT * DT * (n * (n + 1)) as f64).abs() < 0.005 {
            let shear: Vec<_> = snap
                .bonds
                .iter()
                .filter(|b| b.body != 0)
                .map(|b| b.shear_stress)
                .collect();
            frames.push(json!({"step":n,"shear":shear,"xyz":p,"vel":v,"broken":breaks,"seats":seats,"span":span,"support":reaction,"energy":snap.energy.mechanical,"work":work,"loss":snap.energy.contact_dissipation}));
        }

        if n == end {
            assert_eq!(first[0].unwrap(), first[1].unwrap());
            assert_eq!(breaks.len(), if weak { 4 } else { 0 });
            if weak {
                assert!(released.unwrap() > first[0].unwrap());
            }
            assert!(snap.energy.mechanical < energy && work.abs() < 0.001 * 38.4 * G * height);
            println!("weak={weak} {height} hit {first:?} failed {released:?} J={span} N s, work {work} J, end-velocity loss {} J",snap.energy.contact_dissipation);
        }
    }
    json!({"height":height,"weak":weak,"masses":masses,"frames":frames})
}

#[test]
fn slab_lands_on_both_seats() {
    let runs = [0.2, 0.125].map(|height| [true, false].map(|weak| trial(height, weak)));
    if let Some(dir) = std::env::var_os("RUBBLE_LAB_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            std::path::Path::new(&dir).join("landing.json"),
            serde_json::to_vec(&runs).unwrap(),
        )
        .unwrap();
    }
}
