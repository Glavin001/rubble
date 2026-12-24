//! How long one step of sheet metal takes, elastic and while it is being crushed.
use engine_crash::{Material, Model, Sim};
use std::time::Instant;

fn main() {
    for (n, crush) in [(30, false), (30, true)] {
        let mut m = Model::default();
        let (mat, part) = (m.material(Material::mild()), m.part("sheet"));
        let ids = m.sheet(
            [0.0; 3],
            [3.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            n,
            n,
            0.8e-3,
            mat,
            part,
        );
        for &i in &ids {
            let p = m.points[i as usize];
            let u = [p[0] - 1.5, p[1] - 1.5];
            m.velocity[i as usize] = if crush {
                [
                    -20.0 * u[0],
                    -20.0 * u[1],
                    3.0 * (9.0 * p[0]).sin() * (7.0 * p[1]).cos(),
                ]
            } else {
                [0.0, 0.0, 0.1 * p[0]]
            };
        }
        let mut s = Sim::new(&m);
        let dt = 0.5 * s.stable_step();
        for _ in 0..200 {
            s.step(dt);
        }
        let t = Instant::now();
        let steps = 2000;
        for _ in 0..steps {
            s.step(dt);
        }
        let ns = t.elapsed().as_secs_f64() * 1e9 / steps as f64;
        println!(
            "{} triangles, {} points, {}: {:.1} µs a step, {:.1} ns a triangle; {:?}",
            m.tris.len(),
            ids.len(),
            if crush { "crushing" } else { "elastic" },
            ns / 1e3,
            ns / m.tris.len() as f64,
            s.ledger.plastic
        );
    }
}
