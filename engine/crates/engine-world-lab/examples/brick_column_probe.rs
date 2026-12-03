//! A column of the ring's bricks (measurement only): `CO_N` bricks (1 × 0.5 × 0.5 m,
//! density `CO_DENSITY`, default 100) stacked with no gaps on the ring's ground, under the
//! ring's World (`ring_world_def`: dt 1/60, 4 iterations, gravity 10). Each brick's drop
//! and the top's speed over `CO_SECS`, then each contact's depth (negative gap) against
//! the load above it. One factor at a time from the environment:
//! CO_ITERS, CO_FLAGS_OR (bits added to solver.flags, e.g. 32 FLAG_CONTACT_GAP),
//! CO_OFFSET (contact_offset), CO_ALPHA, CO_GAMMA, CO_KSTART, CO_BETA (beta_lin),
//! CO_KMAX (k_max_n), CO_SLEEP (sleep_time; default 1e6, the ring's own: no sleep).
//!
//! cargo run --release -p engine-world-lab --example brick_column_probe

use rubble::brick_ring_drive::{ring_world_def, GROUND};
use rubble::*;

fn env_f(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn main() -> anyhow::Result<()> {
    let n = env_f("CO_N", 40.0) as usize;
    let density = env_f("CO_DENSITY", 100.0);
    let mut def = ring_world_def(n as u32 + 2);
    def.solver.iterations = env_f("CO_ITERS", def.solver.iterations as f32) as u32;
    def.solver.flags |= env_f("CO_FLAGS_OR", 0.0) as u32;
    def.solver.contact_offset = env_f("CO_OFFSET", def.solver.contact_offset);
    def.solver.alpha = env_f("CO_ALPHA", def.solver.alpha);
    def.solver.gamma = env_f("CO_GAMMA", def.solver.gamma);
    def.solver.k_start = env_f("CO_KSTART", def.solver.k_start);
    def.solver.beta_lin = env_f("CO_BETA", def.solver.beta_lin);
    def.solver.k_max_n = env_f("CO_KMAX", def.solver.k_max_n);
    def.solver.sleep_time = env_f("CO_SLEEP", def.solver.sleep_time);
    let p = def.solver;
    println!(
        "solver: dt {:.5} iterations {} flags {:#x} alpha {} gamma {} beta_lin {} beta_ang {} k_start {} k_max_n {:e} k_max_t {:e} contact_offset {} sleep {} / {} / {}",
        p.dt, p.iterations, p.flags, p.alpha, p.gamma, p.beta_lin, p.beta_ang, p.k_start, p.k_max_n, p.k_max_t, p.contact_offset, p.sleep_lin, p.sleep_ang, p.sleep_time
    );
    let mut w = World::new(GpuContext::Default, &def)?;
    let g = w.create_body(&BodyDef { position: [0.0, 0.0, 0.0], ..BodyDef::default() })?;
    let mat = SurfaceMaterial { friction: 0.5, ..Default::default() };
    w.create_box_shape(g, &ShapeDef { material: mat, density: 0.0, ..ShapeDef::default() }, [20.0, 0.5, 20.0])?;
    let defs: Vec<BodyDef> = (0..n).map(|c| BodyDef::dynamic([0.0, GROUND + 0.25 + 0.5 * c as f32, 0.0])).collect();
    let ids = w.create_bodies(&defs)?;
    for id in &ids {
        w.create_box_shape(*id, &ShapeDef { material: mat, density, ..ShapeDef::default() }, [0.5, 0.25, 0.25])?;
    }
    let y0: Vec<f32> = (0..n).map(|c| GROUND + 0.25 + 0.5 * c as f32).collect();
    let dt = w.solver().dt;
    let steps = (env_f("CO_SECS", 6.0) / dt).round() as u32;
    let read = |w: &World| -> Vec<(f32, f32)> {
        let all = w.sim().download_bodies();
        ids.iter().map(|id| {
            let b = all[id.index() as usize];
            (b.position[1], glam::Vec3::from(b.linear_vel).length())
        }).collect()
    };
    for k in 1..=steps {
        w.step()?;
        w.poll_blocking()?;
        if k % 30 == 0 || k == 1 || k == 5 || k == 10 {
            let s = read(&w);
            let top = s[n - 1];
            let vmax = s.iter().map(|x| x.1).fold(0.0f32, f32::max);
            println!("t {:.2}: top drop {:.2} mm, top speed {:.4} m/s, fastest brick {:.4} m/s", k as f32 * dt, 1e3 * (y0[n - 1] - top.0), top.1, vmax);
        }
    }
    let s = read(&w);
    // Contact c: between brick c - 1 (the ground for c = 0) and brick c; depth = -(gap).
    let mass = density * 1.0 * 0.5 * 0.5;
    println!("contact (0 = ground) | load above (N) | depth (mm) | brick drop (mm)");
    let mut depths = Vec::new();
    for c in 0..n {
        let below = if c == 0 { GROUND } else { s[c - 1].0 + 0.25 };
        let depth = below - (s[c].0 - 0.25);
        depths.push(depth);
        if c < 5 || c % 5 == 0 || c + 1 == n {
            println!("{c:3} | {:8.0} | {:7.3} | {:7.2}", mass * 10.0 * (n - c) as f32, 1e3 * depth, 1e3 * (y0[c] - s[c].0));
        }
    }
    let mean = depths.iter().sum::<f32>() / n as f32;
    println!(
        "N {n} density {density}: top drop {:.2} mm, mean depth {:.3} mm a contact (bottom {:.3}, middle {:.3}, top {:.3})",
        1e3 * (y0[n - 1] - s[n - 1].0),
        1e3 * mean,
        1e3 * depths[0],
        1e3 * depths[n / 2],
        1e3 * depths[n - 1]
    );
    Ok(())
}
