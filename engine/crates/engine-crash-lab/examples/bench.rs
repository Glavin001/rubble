//! How long one step takes, for each triangle of sheet and each length of member, while it only
//! springs and while it is being crushed.
use engine_crash::model::Section;
use engine_crash::{Material, Model, Sim};
use std::time::Instant;

/// A sheet of 1800 triangles, 3 m square.
fn sheet(crush: bool) -> Model {
    let mut m = Model::default();
    let (mat, part) = (m.material(Material::mild()), m.part("sheet"));
    let (x, y) = ([3.0, 0.0, 0.0], [0.0, 3.0, 0.0]);
    for i in m.sheet([0.0; 3], x, y, 30, 30, 0.8e-3, mat, part) {
        let p = m.points[i as usize];
        let u = [p[0] - 1.5, p[1] - 1.5];
        m.velocity[i as usize] = if crush {
            let wave = 3.0 * (9.0 * p[0]).sin() * (7.0 * p[1]).cos();
            [-20.0 * u[0], -20.0 * u[1], wave]
        } else {
            [0.0, 0.0, 0.1 * p[0]]
        };
    }
    m
}

/// 400 separate lengths of rail, each pushed together and bent, and far from the others.
fn rails(crush: bool) -> Model {
    let mut m = Model::default();
    let (mat, part) = (m.material(Material::mild()), m.part("rails"));
    let rail = m.section(Section::boxed(0.06, 0.09, 1.5e-3));
    let v = if crush { 8.0 } else { 0.05 };
    for i in 0..400 {
        let o = [(i % 20) as f64 * 0.17, (i / 20) as f64 * 0.17, 0.0];
        let path = [o, [o[0], o[1], 0.2]];
        let (b, _) = m.member(&path, [0.0, 1.0, 0.0], rail, mat, part);
        for (b, way) in b.into_iter().zip([1.0, -1.0]) {
            let b = &mut m.bodies[b as usize];
            (b.mass, b.inertia) = (20.0, [0.5, 0.5, 0.5, 0.0, 0.0, 0.0]);
            b.velocity = [0.0, 0.0, way * v];
            b.spin = [0.0, way * 4.0 * v, 0.0];
        }
    }
    m
}

fn main() {
    for name in ["sheet", "rails"] {
        for crush in [false, true] {
            let m = if name == "sheet" {
                sheet(crush)
            } else {
                rails(crush)
            };
            let mut best = f64::MAX;
            for _ in 0..5 {
                let mut s = Sim::new(&m);
                let dt = 0.5 * s.stable_step();
                (0..100).for_each(|_| s.step(dt));
                let clock = Instant::now();
                (0..400).for_each(|_| s.step(dt));
                best = best.min(clock.elapsed().as_secs_f64() / 400.0);
            }
            let n = if m.members.is_empty() {
                m.tris.len()
            } else {
                m.members.len()
            };
            println!(
                "{name}, {}: {:.1} µs a step, {:.0} ns for each of {n}",
                if crush { "crushing" } else { "springing" },
                best * 1e6,
                best * 1e9 / n as f64
            );
        }
    }
}
