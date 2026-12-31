//! What the load path's in-step strike loads a structure's bonds with, against what the
//! reference's explicit run loads them with over the same event (a diagnostic; nothing in
//! the solvers changes). engine/stress-oracle/findings/load-path-strike-overbreak.md.
//!
//!   cargo run --release -p stress-ref --example strike_demand -- SCENE [--frames N]
//!       [--fine-from T] [--fine-to T] [--fine-dt DT] [--out DIR] [--no-reference]
//!       [--transients [--pulse-steps N] [--transient-end T]]
//!
//! SCENE: a scene of the shots or impacts set (`stress-rubble` `scenes::shots`,
//! `scenes::impacts`), as the scorecard's reference runs it (`realtime`).
//!
//! The twin: the fracture world's in-step contact fracture on the load path
//! (fracture.slang `fr_cs_record`, `cs_load`, `fr_cs_solve`, `cs_break`) in f64: the
//! striker's first chunk on its path, the strike impulse `J = m_eff v` (an anchored
//! structure is the engine's static body: `m_eff` is the striker's mass), the Hertz
//! duration `tau` (api.rs `hertz_duration`, the striker's modulus and the chunk's plane
//! strain one), its peak `pi J / (2 tau)` at the contact as a static load, solved through
//! the bonds from rest (`CONTACT_SWEEPS` sweeps tuned to `IMPACT_LOWER`, and converged by
//! conjugate gradients) on top of the standing state (gravity, converged), each bond's
//! failure index (joint.rs `failure_indices` of `stress_measures`).
//!
//! The reference: `stress_ref::world::World` on the same scene, its striker's velocity
//! sampled every `fine-dt` (the contact force), every bond's utilization at each of those
//! samples while `fine-from <= t < fine-to` (frames of `fine-dt` there: the reference's
//! substep is far shorter), and every bond's peak utilization and break time over the
//! run. Writes `bonds.csv` and `force.csv` to `--out`, prints a summary.
//!
//! Also on the twin's increment: the structural response's factor (`gi_factor`, Rayleigh's
//! quotient), the opt-in verdicts of `strike_verdict` (`PulseModel::{Split, Pulse, Energy}`
//! beside `Static`, `Dynamic`), and with `--transients` the linear lattice's own transient
//! under the half-sine (Newmark, `--pulse-steps` steps a pulse; with bonds removed at their
//! strength or by the energy rule as they go), a measurement of what a dynamic strike solve
//! would give.

#[path = "../../stress-rubble/src/bench_sets.rs"]
#[allow(dead_code)]
mod bench_sets;
#[path = "../../stress-rubble/src/scenes.rs"]
#[allow(dead_code)]
mod scenes;
#[path = "../../stress-rubble/src/lost_supports.rs"]
#[allow(dead_code)]
mod lost_supports;
#[path = "strike_demand_parts/plug.rs"]
mod plug;

use plug::{plug_twin, PlugInput};
use std::f64::consts::PI;
use std::io::Write;

use stress_ref::joint::{failure_indices, stress_measures};
use stress_ref::load_path::{Bond, Chunk, Dof, Network, IMPACT_LOWER};
use stress_ref::math::{Mat3, Vec3};
use stress_ref::scene::{ImpactorShape, Scene, Support};
use stress_ref::solver::SolverEvent;
use stress_ref::world::World;

fn arg<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse().ok())
}

/// The striker's first chunk: the least travel along `d` at which the sphere (centre `p`,
/// radius `r`) touches a chunk's oriented box; the chunk, the travel, the contact point.
fn first_touch(w: &World, p: Vec3, d: Vec3, r: f64) -> Option<(usize, usize, f64, Vec3)> {
    let mut best: Option<(usize, usize, f64, Vec3)> = None;
    for (s, st) in w.solver.structures.iter().enumerate() {
        for (c, ch) in st.chunks.iter().enumerate() {
            if !w.solver.chunks[s][c].active {
                continue;
            }
            let centre = w.solver.chunk_position(s, c);
            let rot = w.solver.structures[s].initial_rotation.to_mat3() * ch.rotation;
            let h = ch.half_extents;
            // The closest box point to a sphere centre q, in the world.
            let closest = |q: Vec3| {
                let l = rot.transpose() * (q - centre);
                let cl = Vec3::new(l.x.clamp(-h.x, h.x), l.y.clamp(-h.y, h.y), l.z.clamp(-h.z, h.z));
                centre + rot * cl
            };
            // March along the path (1 mm), then bisect the touching travel.
            let reach = (centre - p).norm() + h.norm() + r;
            let (mut lo, mut hi) = (None::<f64>, None::<f64>);
            let mut t = 0.0;
            while t <= reach {
                let q = p + d * t;
                if (closest(q) - q).norm() <= r {
                    hi = Some(t);
                    lo = Some((t - 1e-3).max(0.0));
                    break;
                }
                t += 1e-3;
            }
            let (Some(mut a), Some(mut b)) = (lo, hi) else { continue };
            for _ in 0..60 {
                let m = 0.5 * (a + b);
                let q = p + d * m;
                if (closest(q) - q).norm() <= r {
                    b = m;
                } else {
                    a = m;
                }
            }
            let q = p + d * b;
            if best.as_ref().is_none_or(|x| b < x.2 - 1e-9) {
                best = Some((s, c, b, closest(q)));
            }
        }
    }
    best
}

fn lin(x: &Dof) -> Vec3 {
    Vec3::new(x[0], x[1], x[2])
}

struct Local6Ext;
impl Local6Ext {
    /// Elementwise `q / k` (a bond force's deformation).
    fn div(q: &stress_ref::bond::Local6, k: &stress_ref::bond::Local6) -> stress_ref::bond::Local6 {
        let f = |a: f64, b: f64| if b != 0.0 { a / b } else { 0.0 };
        stress_ref::bond::Local6 { lin: Vec3::new(f(q.lin.x, k.lin.x), f(q.lin.y, k.lin.y), f(q.lin.z, k.lin.z)), ang: Vec3::new(f(q.ang.x, k.ang.x), f(q.ang.y, k.ang.y), f(q.ang.z, k.ang.z)) }
    }
}

/// `M x` per chunk (translation by its mass, rotation by its inertia).
fn mass_times(net: &Network, x: &[Dof]) -> Vec<Dof> {
    net.chunks
        .iter()
        .zip(x)
        .map(|(c, x)| {
            let th = c.inertia * Vec3::new(x[3], x[4], x[5]);
            [c.mass * x[0], c.mass * x[1], c.mass * x[2], th.x, th.y, th.z]
        })
        .collect()
}

/// The lattice's transient under a half-sine pulse of peak `peak` (a load per chunk) and
/// duration `tau`, from rest (on top of the standing state `x0`, which only enters the
/// bonds' forces): Newmark's average acceleration (undamped), `steps` steps of `dt`, each
/// solved by block-Jacobi conjugate gradients on `K + 4 M / dt^2`. Each bond's largest
/// `eval` index, and whether `eval` broke it at some step. `remove`: 0 every bond stays
/// (linear); 1 a bond whose index reaches 1 is removed after its step; 2 a bond `eval`
/// breaks (the energy rule) is removed after its step (forward: damage committed after
/// each step, as the reference's implicit mode).
#[allow(clippy::too_many_arguments)]
fn transient(net: &Network, fixed: &[bool], peak: &[Dof], x0: &[Dof], tau: f64, dt: f64, steps: usize, remove: u8, eval: &dyn Fn(usize, &stress_ref::bond::Local6) -> (f64, bool)) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
    let n = net.chunks.len();
    let nb = net.bonds.len();
    let mut alive = vec![true; nb];
    let c = 4.0 / (dt * dt);
    let factor = |k: usize, alive: &[bool]| -> Option<[f64; 21]> {
        if fixed[k] {
            return None;
        }
        let mut b = net.block(k, alive);
        let ch = &net.chunks[k];
        for a in 0..3 {
            b[a][a] += c * ch.mass;
            for e in 0..3 {
                b[3 + a][3 + e] += c * ch.inertia.m[a][e];
            }
        }
        stress_ref::load_path::cholesky6(&b)
    };
    let mut factors: Vec<Option<[f64; 21]>> = (0..n).map(|k| factor(k, &alive)).collect();
    let zero = vec![[0.0; 6]; n];
    let dotv = |a: &[Dof], b: &[Dof]| a.iter().zip(b).map(|(p, q)| (0..6).map(|j| p[j] * q[j]).sum::<f64>()).sum::<f64>();
    let (mut x, mut v, mut acc) = (vec![[0.0; 6]; n], vec![[0.0; 6]; n], vec![[0.0; 6]; n]);
    let mut best = vec![0.0f64; nb];
    let mut broke = vec![false; nb];
    let mut when = vec![f64::NAN; nb];
    for step in 1..=steps {
        let t = step as f64 * dt;
        let shape = if t < tau { (PI * t / tau).sin() } else { 0.0 };
        let apply = |x: &[Dof], alive: &[bool]| -> Vec<Dof> {
            let kx = net.residual(&zero, x, alive);
            let mx = mass_times(net, x);
            (0..n).map(|k| if fixed[k] { [0.0; 6] } else { std::array::from_fn(|a| -kx[k][a] + c * mx[k][a]) }).collect()
        };
        let hist: Vec<Dof> = (0..n).map(|k| std::array::from_fn(|a| c * x[k][a] + 4.0 / dt * v[k][a] + acc[k][a])).collect();
        let mh = mass_times(net, &hist);
        let rhs: Vec<Dof> = (0..n).map(|k| if fixed[k] { [0.0; 6] } else { std::array::from_fn(|a| shape * peak[k][a] + mh[k][a]) }).collect();
        let mut y = x.clone();
        let ay = apply(&y, &alive);
        let mut r: Vec<Dof> = (0..n).map(|k| std::array::from_fn(|a| rhs[k][a] - ay[k][a])).collect();
        let pre = |r: &[Dof], f: &[Option<[f64; 21]>]| -> Vec<Dof> { (0..n).map(|k| f[k].as_ref().map_or([0.0; 6], |l| stress_ref::load_path::solve6(l, &r[k]))).collect() };
        let mut z = pre(&r, &factors);
        let mut p = z.clone();
        let mut rz = dotv(&r, &z);
        let norm = dotv(&rhs, &rhs).sqrt().max(1e-300);
        for _ in 0..5000 {
            if dotv(&r, &r).sqrt() <= 1e-10 * norm {
                break;
            }
            let ap = apply(&p, &alive);
            let pap = dotv(&p, &ap);
            if !(pap > 0.0) {
                break;
            }
            let alpha = rz / pap;
            for k in 0..n {
                for a in 0..6 {
                    y[k][a] += alpha * p[k][a];
                    r[k][a] -= alpha * ap[k][a];
                }
            }
            z = pre(&r, &factors);
            let rz2 = dotv(&r, &z);
            let beta = rz2 / rz;
            rz = rz2;
            for k in 0..n {
                for a in 0..6 {
                    p[k][a] = z[k][a] + beta * p[k][a];
                }
            }
        }
        for k in 0..n {
            for a in 0..6 {
                let a1 = c * (y[k][a] - x[k][a]) - 4.0 / dt * v[k][a] - acc[k][a];
                v[k][a] += 0.5 * dt * (acc[k][a] + a1);
                acc[k][a] = a1;
            }
        }
        x = y;
        let mut changed = Vec::new();
        for i in 0..nb {
            if !alive[i] {
                continue;
            }
            let q = net.force(i, x0).add(&net.force(i, &x));
            let (idx, e) = eval(i, &q);
            best[i] = best[i].max(idx);
            let gone = match remove {
                1 => idx >= 1.0,
                2 => e,
                _ => false,
            };
            if e || (remove == 1 && idx >= 1.0) {
                if !broke[i] {
                    when[i] = t;
                }
                broke[i] = true;
            }
            if gone {
                changed.push(i);
            }
        }
        for &i in &changed {
            alive[i] = false;
        }
        for &i in &changed {
            for k in [net.bonds[i].a, net.bonds[i].b] {
                factors[k] = factor(k, &alive);
            }
        }
    }
    (best, broke, when)
}

/// The shape `x` of a load at chunk `k`'s `contact` along `u`: the contact point's
/// displacement along `u` and `x . M x`. A free structure's shape (solved under inertia
/// relief, a chunk pinned) first loses its rigid part: the mass-weighted best translation
/// and small rotation about the centre of mass, so that what is left is deformation.
fn shape_numbers(net: &Network, x: &[Dof], k: usize, contact: Vec3, u: Vec3, anchored: bool) -> (f64, f64) {
    let n = net.chunks.len();
    let mut y: Vec<Dof> = x.to_vec();
    if !anchored {
        let m: f64 = net.chunks.iter().map(|c| c.mass).sum();
        let com = net.chunks.iter().fold(Vec3::ZERO, |a, c| a + c.centre * c.mass) * (1.0 / m);
        let t = (0..n).fold(Vec3::ZERO, |a, i| a + lin(&x[i]) * net.chunks[i].mass) * (1.0 / m);
        let mut inertia = Mat3::ZERO;
        let mut h = Vec3::ZERO;
        for (i, c) in net.chunks.iter().enumerate() {
            let r = c.centre - com;
            inertia += c.inertia + (Mat3::diag(Vec3::splat(r.norm2())) - Mat3::outer(r, r)) * c.mass;
            h = h + r.cross(lin(&x[i]) - t) * c.mass + c.inertia * Vec3::new(x[i][3], x[i][4], x[i][5]);
        }
        let w = inertia.inverse().map_or(Vec3::ZERO, |iv| iv * h);
        for (i, c) in net.chunks.iter().enumerate() {
            let d = t + w.cross(c.centre - com);
            y[i] = [x[i][0] - d.x, x[i][1] - d.y, x[i][2] - d.z, x[i][3] - w.x, x[i][4] - w.y, x[i][5] - w.z];
        }
    }
    let x_hit = lin(&y[k]).dot(u) + Vec3::new(y[k][3], y[k][4], y[k][5]).cross(contact - net.chunks[k].centre).dot(u);
    let inertia: f64 = (0..n).map(|i| { let th = Vec3::new(y[i][3], y[i][4], y[i][5]); net.chunks[i].mass * lin(&y[i]).norm2() + th.dot(net.chunks[i].inertia * th) }).sum();
    (x_hit, inertia)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let name = args.first().cloned().expect("strike_demand SCENE");
    let seconds = arg(&args, "--seconds").unwrap_or(0.5);
    let frames: usize = arg(&args, "--frames").unwrap_or(6);
    let fine_dt: f64 = arg(&args, "--fine-dt").unwrap_or(2e-5);
    let out = std::path::PathBuf::from(arg::<String>(&args, "--out").unwrap_or_else(|| format!("out/strike_demand/{name}")));
    let reference = !args.iter().any(|a| a == "--no-reference");
    std::fs::create_dir_all(&out).expect("out dir");
    let list: Vec<(&'static str, Scene)> = scenes::shots(seconds).into_iter().chain(scenes::impacts(seconds)).chain(scenes::holdouts(seconds)).collect();
    let (_, scene) = list.into_iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no scene {name} in the shots or impacts set"));
    let (mut scene, _) = bench_sets::prepare(scene, "realtime", &[], &[]);
    let frame_dt = scene.sim.frame_dt;
    scene.sim.sample_interval = Some(fine_dt);
    scene.sim.record_peak_utilization = true;
    let shot = scene.impactors[0].clone();
    let ImpactorShape::Sphere { radius } = shot.shape else { panic!("a sphere striker") };
    scene.probes.push(stress_ref::builders::probe("shot_v", stress_ref::scene::ProbeKind::ImpactorVelocity { impactor: shot.name.clone(), axis: { let v = Vec3::from_array(shot.velocity).normalized(); v.to_array() } }));
    let scene = scene.with_derived();
    let mut w = World::new(&scene);

    // ---- The strike as the fracture world's in-step pass takes it ----
    let v0 = Vec3::from_array(shot.velocity);
    let speed = v0.norm();
    let u = v0 * (1.0 / speed);
    let (s, k, travel, contact) = first_touch(&w, Vec3::from_array(shot.position), u, radius).expect("the striker reaches a chunk");
    // The contact normal at the touch (the closest box point towards the sphere's centre).
    let normal_world = (Vec3::from_array(shot.position) + u * travel - contact).normalized();
    let st = w.solver.structures[s].clone();
    let anchored = st.chunks.iter().any(|c| c.support != Support::None);
    let chunks: Vec<Chunk> = st.chunks.iter().map(|c| Chunk { centre: c.center, mass: c.mass, inertia: c.inertia, body: 0, support: c.support != Support::None }).collect();
    let bonds: Vec<Bond> = st.bonds.iter().map(|b| Bond::new(b.geometry.a, b.geometry.b, &b.geometry, &b.stiffness)).collect();
    let net = Network::new(chunks, bonds);
    let n = net.chunks.len();
    let nb = net.bonds.len();
    let alive = vec![true; nb];
    let fixed = net.fixed();
    // Structure frame = world for these scenes (asserted: identity pose).
    // The strike in the structure's frame (the network's).
    let rot = st.initial_rotation.to_mat3();
    let contact = rot.transpose() * (contact - st.initial_position);
    let us = rot.transpose() * u;
    let m_struct: f64 = net.chunks.iter().map(|c| c.mass).sum();
    let m_eff = if anchored {
        shot.mass
    } else {
        let com = net.chunks.iter().fold(Vec3::ZERO, |a, c| a + c.centre * c.mass) * (1.0 / m_struct);
        let mut inertia = Mat3::ZERO;
        for c in &net.chunks {
            let r = c.centre - com;
            inertia += c.inertia + (Mat3::diag(Vec3::splat(r.norm2())) - Mat3::outer(r, r)) * c.mass;
        }
        let rc = (contact - com).cross(us);
        1.0 / (1.0 / shot.mass + 1.0 / m_struct + rc.dot(inertia.inverse().unwrap() * rc))
    };
    let pm = scene.material(&shot.material);
    let cm = scene.material(&st.chunks[k].material);
    let e_chunk = cm.youngs_modulus * scene.sim.stiffness_scale / (1.0 - cm.poisson_ratio * cm.poisson_ratio);
    let e_star = 1.0 / (1.0 / pm.youngs_modulus + 1.0 / e_chunk);
    let j = m_eff * speed;
    let tau = stress_ref::api::hertz_duration(m_eff, radius, e_star, speed);
    let peak = PI * j / (2.0 * tau);
    // Loads: gravity (the standing state), and the strike's peak on its chunk.
    let g = Vec3::from_array(scene.gravity);
    let gravity: Vec<Dof> = net.chunks.iter().map(|c| { let f = g * c.mass; [f.x, f.y, f.z, 0.0, 0.0, 0.0] }).collect();
    let gravity = if anchored { gravity } else { net.relieve(&gravity) };
    let mut strike = vec![[0.0; 6]; n];
    let f = us * peak;
    let t = (contact - net.chunks[k].centre).cross(f);
    strike[k] = [f.x, f.y, f.z, t.x, t.y, t.z];
    let strike_raw = strike.clone();
    let strike = if anchored { strike } else { net.relieve(&strike) };
    let mut x0 = vec![[0.0; 6]; n];
    let (it0, rel0) = net.solve(&gravity, &fixed, &alive, &mut x0, 1e-10, 200_000);
    let mut x_cg = vec![[0.0; 6]; n];
    let (it1, rel1) = net.solve(&strike, &fixed, &alive, &mut x_cg, 1e-10, 200_000);
    let mut x_sw = vec![[0.0; 6]; n];
    let mut d = vec![[0.0; 6]; n];
    net.sweep(&strike, &fixed, &alive, &mut x_sw, &mut d, stress_ref::capability::CONTACT_SWEEPS, IMPACT_LOWER);
    let index = |i: usize, xs: &[&[Dof]]| {
        let mut q = stress_ref::bond::Local6::ZERO;
        for x in xs {
            q = q.add(&net.force(i, x));
        }
        let b = &w.solver.bonds[s][i];
        failure_indices(&b.strength, &stress_measures(&b.geometry, &q), b.weibull).max()
    };
    let twin_standing: Vec<f64> = (0..nb).map(|i| index(i, &[&x0])).collect();
    let twin_sweeps: Vec<f64> = (0..nb).map(|i| index(i, &[&x0, &x_sw])).collect();
    let twin_cg: Vec<f64> = (0..nb).map(|i| index(i, &[&x0, &x_cg])).collect();
    // The structural response's factor (fracture.slang `gi_factor`): Rayleigh's quotient of
    // the solved shape, the half-sine's dynamic load factor at it.
    let (mut work, mut inertia_r) = (0.0, 0.0);
    for kk in 0..n {
        let x = &x_sw[kk];
        work += (0..6).map(|a| strike[kk][a] * x[a]).sum::<f64>();
        let th = Vec3::new(x[3], x[4], x[5]);
        inertia_r += net.chunks[kk].mass * lin(x).norm2() + th.dot(net.chunks[kk].inertia * th);
    }
    let omega_r = stress_ref::impact_response::rayleigh_omega(work, inertia_r);
    let dlf = stress_ref::impact_response::dynamic_factor(omega_r, tau);
    let x_dyn: Vec<Dof> = x_sw.iter().map(|x| x.map(|c| c * dlf)).collect();
    let twin_dyn: Vec<f64> = (0..nb).map(|i| index(i, &[&x0, &x_dyn])).collect();
    // The reference's own break rule under a monotonic deformation (joint.rs: brittle
    // linear softening, `D = 1` once the index reaches the ductility `r = G_f A lambda^2 /
    // psi`): a bond breaks when its elastic energy at the peak reaches `G_f A lambda`.
    let energy_breaks = |i: usize, q: &stress_ref::bond::Local6| -> bool {
        let b = &w.solver.bonds[s][i];
        stress_ref::strike_verdict::energy_breaks(&b.strength, &b.geometry, &b.stiffness, q, b.weibull)
    };
    let force_of = |i: usize, xs: &[&[Dof]]| {
        let mut q = stress_ref::bond::Local6::ZERO;
        for x in xs {
            q = q.add(&net.force(i, x));
        }
        q
    };
    let twin_energy: Vec<bool> = (0..nb).map(|i| energy_breaks(i, &force_of(i, &[&x0, &x_sw]))).collect();
    let twin_dyn_energy: Vec<bool> = (0..nb).map(|i| energy_breaks(i, &force_of(i, &[&x0, &x_dyn]))).collect();
    // The opt-in verdicts (`strike_verdict::breaks`) on the converged increment.
    let depth = stress_ref::strike_verdict::member_depth(&net, &alive, k, contact, us).unwrap_or(0.0);
    let near: Vec<bool> = (0..nb).map(|i| (net.bonds[i].centroid - contact).norm() <= depth).collect();
    // The member's depth along the contact normal (into the member: against the normal)
    // instead of the strike's path: Saint-Venant's distance is the member's thickness under
    // the contact force, which acts along the normal. Differs from the path's on an oblique
    // hit only.
    let un = rot.transpose() * (normal_world * -1.0);
    let depth_n = stress_ref::strike_verdict::member_depth(&net, &alive, k, contact, un).unwrap_or(0.0);
    let near_n: Vec<bool> = (0..nb).map(|i| (net.bonds[i].centroid - contact).norm() <= depth_n).collect();
    println!("member depth along the contact normal {depth_n:.3} m ({} bonds near; normal . path {:.3})", near_n.iter().filter(|&&b| b).count(), un.dot(us));
    use stress_ref::capability::PulseModel;
    let models = [PulseModel::Static, PulseModel::Dynamic, PulseModel::Split, PulseModel::Pulse, PulseModel::Energy];
    let verdicts: Vec<Vec<bool>> = models
        .iter()
        .map(|&pm| {
            (0..nb)
                .map(|i| {
                    let b = &w.solver.bonds[s][i];
                    stress_ref::strike_verdict::breaks(pm, near[i], dlf, &b.strength, &b.geometry, &b.stiffness, b.weibull, &net.force(i, &x0), &net.force(i, &x_cg))
                })
                .collect()
        })
        .collect();
    println!("member depth {depth:.3} m ({} bonds near); verdicts (converged): {}", near.iter().filter(|&&b| b).count(), models.iter().zip(&verdicts).map(|(m, v)| format!("{m:?} {}", v.iter().filter(|&&b| b).count())).collect::<Vec<_>>().join(", "));
    // The linear lattice's own transient (no damage): the half-sine pulse on the struck
    // chunk, Newmark's average acceleration from rest, each bond's peak index over
    // `[0, tau + a quarter of Rayleigh's period]` (`--transient-end` seconds instead).
    let t_end: f64 = arg(&args, "--transient-end").unwrap_or(tau + 0.5 * PI / omega_r.max(1e-9));
    let steps_pulse: usize = arg(&args, "--pulse-steps").unwrap_or(16);
    let dt_n = tau / steps_pulse as f64;
    let n_steps = ((t_end / dt_n).ceil() as usize).min(arg(&args, "--max-steps").unwrap_or(4000));
    let tr_fixed: Vec<bool> = net.chunks.iter().map(|c| c.support).collect();
    let eval = |i: usize, q: &stress_ref::bond::Local6| {
        let b = &w.solver.bonds[s][i];
        (failure_indices(&b.strength, &stress_measures(&b.geometry, q), b.weibull).max(), energy_breaks(i, q))
    };
    let none = || (vec![f64::NAN; nb], vec![false; nb], vec![f64::NAN; nb]);
    let run_tr = args.iter().any(|a| a == "--transients");
    let (tr_peak, tr_energy, _) = if run_tr { transient(&net, &tr_fixed, &strike_raw, &x0, tau, dt_n, n_steps, 0, &eval) } else { none() };
    let (trs_peak, trs_broke, _) = if run_tr { transient(&net, &tr_fixed, &strike_raw, &x0, tau, dt_n, n_steps, 1, &eval) } else { none() };
    let (tre_peak, tre_broke, _) = if run_tr { transient(&net, &tr_fixed, &strike_raw, &x0, tau, dt_n, n_steps, 2, &eval) } else { none() };
    println!("transient: {n_steps} steps of {dt_n:.3e} s to {:.3e} s", n_steps as f64 * dt_n);
    println!("rayleigh omega {omega_r:.1} rad/s (period {:.3e} s), dlf {dlf:.4}", 2.0 * PI / omega_r.max(1e-9));
    // The structure as one spring and mass at the point struck (the converged shape): its
    // stiffness there, the shape's modal mass, and the force a perfectly inelastic meeting
    // of the striker with that mass sets the spring ringing with (`m_s v sqrt(k / (m_s +
    // m_e))`: `J omega` for a light striker, `v sqrt(k m_s)` for a heavy one).
    let x_hit = lin(&x_cg[k]).dot(us) + Vec3::new(x_cg[k][3], x_cg[k][4], x_cg[k][5]).cross(contact - net.chunks[k].centre).dot(us);
    let k_s = peak / x_hit;
    let shape_mass: f64 = (0..n).map(|kk| { let x = &x_cg[kk]; let th = Vec3::new(x[3], x[4], x[5]); net.chunks[kk].mass * lin(x).norm2() + th.dot(net.chunks[kk].inertia * th) }).sum();
    let m_e = shape_mass / (x_hit * x_hit);
    let f_s = shot.mass * speed * (k_s / (shot.mass + m_e)).sqrt();
    println!("point struck: stiffness {k_s:.3e} N/m, modal mass {m_e:.1} kg (omega {:.1} rad/s); inelastic spring force {f_s:.4e} N ({:.3} of the peak)", (k_s / m_e).sqrt(), f_s / peak);

    // ---- The strike's force from the structure's own response (`strike_response`) ----
    // The striker (`m_eff`: on a free structure the striker against its rigid motion)
    // against the point struck's spring and modal mass, through the Hertz contact in
    // series; the far field (beyond the member's depth) loaded by the structure's peak
    // spring force, the near field by the Hertz peak. The rule: the near field by
    // strength, the far field by fracture energy (or, to separate the rule from the
    // force, by strength).
    use stress_ref::strike_response::{contact_stiffness, strike_force, PointResponse};
    let respond = |x: &[Dof]| {
        let (xh, inr) = shape_numbers(&net, x, k, contact, us, anchored);
        PointResponse::from_shape(peak, xh, inr).map(|p| {
            let mu = m_eff * p.modal_mass / (m_eff + p.modal_mass);
            let kc = contact_stiffness(mu, radius, e_star, speed);
            (p, strike_force(m_eff, speed, p, kc), kc)
        })
    };
    let combined_near = |x: &[Dof], factor: f64, far_energy: bool, near: &[bool]| -> Vec<bool> {
        (0..nb)
            .map(|i| {
                let b = &w.solver.bonds[s][i];
                let inc = net.force(i, x);
                let st = net.force(i, &x0);
                if near[i] {
                    stress_ref::strike_verdict::strength_breaks(&b.strength, &b.geometry, &st.add(&inc), b.weibull)
                } else if far_energy {
                    stress_ref::strike_verdict::energy_breaks(&b.strength, &b.geometry, &b.stiffness, &st.add(&inc.scale(factor)), b.weibull)
                } else {
                    stress_ref::strike_verdict::strength_breaks(&b.strength, &b.geometry, &st.add(&inc.scale(factor)), b.weibull)
                }
            })
            .collect()
    };
    let combined = |x: &[Dof], factor: f64, far_energy: bool| combined_near(x, factor, far_energy, &near);
    let resp_cg = respond(&x_cg);
    let factor_cg = resp_cg.map_or(1.0, |r| r.1.structure_peak / peak);
    let v_resp = combined(&x_cg, factor_cg, true);
    let v_resp_strength = combined(&x_cg, factor_cg, false);
    // The two bounds on the force: the structure's response and the rigid structure's
    // Hertz peak (any compliance lowers a contact's force), the lower.
    let v_resp_cap = combined(&x_cg, factor_cg.min(1.0), true);
    let v_resp_n = combined_near(&x_cg, factor_cg.min(1.0), true, &near_n);
    // The near field as the member's thickness along the strike's line (a cylinder of the
    // member's depth in radius, from the face struck through the depth: the plug's
    // Saint-Venant zone measured from the line, not from the point struck).
    let near_line: Vec<bool> = (0..nb).map(|i| { let d = net.bonds[i].centroid - contact; let a = d.dot(us); a >= -1e-9 && a <= depth + 1e-9 && (d - us * a).norm() <= depth + 1e-9 }).collect();
    let v_resp_line = combined_near(&x_cg, factor_cg.min(1.0), true, &near_line);
    println!("near field as the line's cylinder: {} bonds near; combined {}", near_line.iter().filter(|&&b| b).count(), v_resp_line.iter().filter(|&&b| b).count());
    let resp_index: Vec<f64> = (0..nb).map(|i| { let b = &w.solver.bonds[s][i]; failure_indices(&b.strength, &stress_measures(&b.geometry, &net.force(i, &x0).add(&net.force(i, &x_cg).scale(if near[i] { 1.0 } else { factor_cg.min(1.0) }))), b.weibull).max() }).collect();
    println!("capped factor {:.4}: combined {}; with the normal's depth {}", factor_cg.min(1.0), v_resp_cap.iter().filter(|&&b| b).count(), v_resp_n.iter().filter(|&&b| b).count());
    if let Some((p, f, kc)) = resp_cg {
        println!(
            "response (converged): k {:.4e} N/m, m_e {:.1} kg, omega {:.1} rad/s; contact k_c {kc:.3e} N/m (k_c/k {:.1}); structure peak {:.4e} N ({:.4} of the Hertz peak; rigid contact {:.4e}), contact peak {:.4e} N, lock {:.3e} s at {:.3} m/s, ring {:.1} rad/s (quarter period {:.3e} s); combined {} (far by strength {})",
            p.stiffness, p.modal_mass, p.omega(), kc / p.stiffness, f.structure_peak, factor_cg, f.rigid_contact, f.contact_peak, f.lock_time, f.locked_speed, f.ring_omega, 0.5 * PI / f.ring_omega,
            v_resp.iter().filter(|&&b| b).count(), v_resp_strength.iter().filter(|&&b| b).count()
        );
    }
    // The gravity shape's Rayleigh frequency (the converged standing solve: what carrying the
    // standing load's stiffness from frame to frame would give).
    {
        let (mut wk, mut inr) = (0.0, 0.0);
        for kk in 0..n {
            let x = &x0[kk];
            wk += (0..6).map(|a| gravity[kk][a] * x[a]).sum::<f64>();
            let th = Vec3::new(x[3], x[4], x[5]);
            inr += net.chunks[kk].mass * lin(x).norm2() + th.dot(net.chunks[kk].inertia * th);
        }
        println!("gravity shape: Rayleigh omega {:.1} rad/s", stress_ref::impact_response::rayleigh_omega(wk, inr));
    }
    // Convergence: the same numbers on the sweeps' shape (the GPU's solver, from rest) and on
    // conjugate gradients' (block-Jacobi preconditioned) after N iterations, each against the
    // converged shape's verdict.
    let resp_sweeps = stress_ref::capability::response_sweeps(n as u32);
    let mut levels: Vec<(String, Vec<Dof>)> = Vec::new();
    {
        let mut x = vec![[0.0; 6]; n];
        let mut d = vec![[0.0; 6]; n];
        let mut done = 0u32;
        let mut marks = vec![256u32, resp_sweeps, 1024, 2048, 4096, 8192, 16384];
        marks.sort();
        marks.dedup();
        for mark in marks {
            net.sweep(&strike, &fixed, &alive, &mut x, &mut d, mark - done, IMPACT_LOWER);
            done = mark;
            levels.push((format!("sweeps {mark}{}", if mark == resp_sweeps { " (response_sweeps)" } else { "" }), x.clone()));
        }
    }
    for its in [8usize, 16, 32, 64, 128, 256, 512] {
        let mut x = vec![[0.0; 6]; n];
        net.solve(&strike, &fixed, &alive, &mut x, 0.0, its);
        levels.push((format!("cg {its}"), x));
    }
    let mut v_resp_gpu = vec![false; nb];
    println!("{:>28} {:>11} {:>9} {:>8} {:>11} {:>7} {:>9} {:>9}", "shape", "k N/m", "m_e kg", "omega", "F_s N", "factor", "combined", "differ");
    for (label, x) in &levels {
        let r = respond(x);
        let factor = r.map_or(1.0, |r| r.1.structure_peak / peak);
        let v = combined(x, factor, true);
        let differ = (0..nb).filter(|&i| v[i] != v_resp[i]).count();
        if label.contains("response_sweeps") {
            v_resp_gpu = v.clone();
        }
        match r {
            Some((p, f, _)) => println!("{label:>28} {:>11.4e} {:>9.1} {:>8.1} {:>11.4e} {:>7.4} {:>9} {:>9}", p.stiffness, p.modal_mass, p.omega(), f.structure_peak, factor, v.iter().filter(|&&b| b).count(), differ),
            None => println!("{label:>28} (no shape) {:>9} {:>9}", v.iter().filter(|&&b| b).count(), differ),
        }
    }
    // What the struck chunk's bonds can carry before it is free: each bond's capacity
    // along the strike (tension or shear by its orientation, its area).
    let mut capacity = 0.0;
    for &i in &net.list[net.start[k]..net.start[k + 1]] {
        let b = &w.solver.bonds[s][i];
        let along = b.geometry.normal.dot(u).abs();
        let shear = b.strength.cohesion.min(b.strength.shear_cap);
        capacity += b.geometry.area * (along * b.strength.compressive.min(1e12) + (1.0 - along) * shear);
    }
    let c_p = (cm.youngs_modulus * scene.sim.stiffness_scale / cm.density).sqrt();
    println!("{name}: striker {:.2} kg r {radius} m at {speed} m/s; struck structure {s} ({} chunks, {:.0} kg, {}), chunk {k} ({:.2} kg) after {travel:.4} m", shot.mass, n, m_struct, if anchored { "anchored" } else { "free" }, net.chunks[k].mass);
    println!("twin strike: m_eff {m_eff:.3} kg, J {j:.1} N s, E* {:.3e} Pa, tau {:.3e} s, peak {peak:.4e} N; struck chunk's bonds carry at most {capacity:.4e} N along the strike", e_star, tau);
    println!("wave: c = sqrt(E/rho) {c_p:.0} m/s, c tau {:.3} m; CG gravity {it0} its ({rel0:.1e}), strike {it1} its ({rel1:.1e})", c_p * tau);
    let hit = contact;

    // ---- The plug through the member and the striker's in-step outcome (`strike_plug`) ----
    let plug_t = plug_twin(&PlugInput { net: &net, w: &w, s, k, contact, us, un, depth_n, dlf, x0: &x0, x_cg: &x_cg, m_eff, radius, e_star, speed, anchored, shot_mass: shot.mass, chunk_boxes: &st.chunks, target: cm, stiffness_scale: scene.sim.stiffness_scale, pm_modulus: pm.youngs_modulus / (1.0 - pm.poisson_ratio * pm.poisson_ratio), depth_path: depth });

    // ---- The reference over the same event ----
    let mut ref_peak = vec![f64::NAN; nb];
    let mut ref_break = vec![f64::NAN; nb];
    let mut ref_first = vec![f64::NAN; nb];
    let mut ref_util_at_tau = vec![f64::NAN; nb];
    let mut ref_ductility = vec![f64::NAN; nb];
    let mut force_rows: Vec<(f64, f64)> = Vec::new();
    // Each chunk's velocity along the path and along the normal (the world's), at the end of
    // the strike's frame and at the end of the run; the shot's at both.
    let mut ref_frame_v: Option<(Vec<(Vec3, bool)>, Vec3)> = None;
    let mut ref_end_v: Option<(Vec<(Vec3, bool)>, Vec3)> = None;
    let un_world = normal_world * -1.0;
    let snap = |w: &World| -> (Vec<(Vec3, bool)>, Vec3) { ((0..n).map(|c| (w.solver.chunk_velocity(s, c).0, w.solver.chunks[s][c].active)).collect(), w.impactors[0].velocity) };
    if reference {
        let fine_from: f64 = arg(&args, "--fine-from").unwrap_or_else(|| ((travel / speed) / frame_dt).floor() * frame_dt);
        let fine_to: f64 = arg(&args, "--fine-to").unwrap_or(fine_from + frame_dt);
        let mut start_util: Option<Vec<f64>> = None;
        let mut contact_t0: Option<f64> = None;
        let mut frame = 0usize;
        let wall = std::time::Instant::now();
        loop {
            let t = w.solver.time;
            if frame >= frames && t >= fine_to - 1e-12 {
                break;
            }
            let fine = t + 1e-12 >= fine_from && t < fine_to - 1e-12;
            w.scene.sim.frame_dt = if fine { fine_dt } else { frame_dt };
            if !fine {
                // Back on the frame grid after the window.
                let next = ((t / frame_dt) + 1e-9).floor() * frame_dt + frame_dt;
                let rest = next - t;
                if rest < frame_dt - 1e-9 {
                    w.scene.sim.frame_dt = rest;
                }
            }
            if fine && start_util.is_none() {
                start_util = Some(w.solver.bonds[s].iter().map(|b| b.joint.utilization).collect());
            }
            w.step_frame();
            if ref_frame_v.is_none() && w.solver.time >= fine_to - 1e-12 {
                ref_frame_v = Some(snap(&w));
            }
            if !fine && (w.solver.time / frame_dt - (w.solver.time / frame_dt).round()).abs() < 1e-6 {
                frame += 1;
            }
            if fine {
                let base = start_util.as_ref().unwrap();
                // The contact's start: the striker's speed first drops.
                if contact_t0.is_none() && w.impactors[0].velocity.dot(u) < speed - 1e-3 {
                    contact_t0 = Some(w.solver.time);
                }
                for (i, b) in w.solver.bonds[s].iter().enumerate() {
                    if ref_first[i].is_nan() && (b.joint.utilization - base[i]).abs() > 0.05 {
                        ref_first[i] = w.solver.time;
                    }
                    if let Some(t0) = contact_t0 {
                        if ref_util_at_tau[i].is_nan() && w.solver.time >= t0 + tau {
                            ref_util_at_tau[i] = b.peak_utilization;
                        }
                    }
                }
            }
        }
        ref_end_v = Some(snap(&w));
        for (i, b) in w.solver.bonds[s].iter().enumerate() {
            ref_peak[i] = b.peak_utilization;
            ref_ductility[i] = b.joint.ductility;
        }
        for e in &w.solver.events {
            if let SolverEvent::Broken { time, structure, bond, .. } = e {
                if *structure == s && ref_break[*bond].is_nan() {
                    ref_break[*bond] = *time;
                }
            }
        }
        let o = w.observation();
        let series = &o.probes["shot_v"];
        for i in 1..series.t.len() {
            let dt = series.t[i] - series.t[i - 1];
            if dt > 0.0 {
                // Force on the striker along its path (gravity's share taken out).
                let a = (series.v[i] - series.v[i - 1]) / dt - g.dot(u);
                force_rows.push((0.5 * (series.t[i] + series.t[i - 1]), -shot.mass * a));
            }
        }
        let t0 = contact_t0.unwrap_or(f64::NAN);
        let peak_ref = force_rows.iter().map(|r| r.1).fold(0.0, f64::max);
        let pulse: Vec<&(f64, f64)> = force_rows.iter().filter(|r| r.1 > 0.05 * peak_ref).collect();
        let (first, last) = (pulse.first().map_or(f64::NAN, |r| r.0), pulse.last().map_or(f64::NAN, |r| r.0));
        let impulse_first_tau: f64 = force_rows.windows(2).filter(|p| p[0].0 >= t0 - fine_dt && p[0].0 < t0 + 2.0 * tau).map(|p| p[0].1 * (p[1].0 - p[0].0)).sum();
        println!(
            "reference: contact from {t0:.5} s; striker force peak {peak_ref:.4e} N (twin {:.1}x), above 5 % of it from {first:.5} to {last:.5} s; impulse in [t0, t0 + 2 tau] {impulse_first_tau:.1} N s (twin J {j:.1}); exit speed {:.2} m/s after {:.3} s ({:.0} s wall)",
            peak / peak_ref.max(1e-9),
            w.impactors[0].velocity.dot(u),
            w.solver.time,
            wall.elapsed().as_secs_f64()
        );
    }

    // ---- Per bond, by distance from the hit ----
    let mut csv = std::fs::File::create(out.join("bonds.csv")).unwrap();
    let plug_cols: Vec<String> = (0..plug_t.verdicts.len()).flat_map(|j| [format!("plug{j}_near"), format!("plug{j}_broken")]).collect();
    writeln!(csv, "a,b,support_a,support_b,mass_a,mass_b,bond,cx,cy,cz,dist,twin_standing,twin_sweeps,twin_cg,ref_peak,ref_break_t,ref_first_t,ref_peak_at_tau,twin_dyn,twin_energy,twin_dyn_energy,tr_peak,tr_energy,ref_ductility,trs_peak,trs_broke,tre_peak,tre_broke,near,v_static,v_dynamic,v_split,v_pulse,v_energy,v_resp,v_resp_strength,v_resp_gpu,v_resp_cap,v_resp_n,near_n,resp_index,v_resp_line,{}", plug_cols.join(",")).unwrap();
    for i in 0..nb {
        let c = net.bonds[i].centroid;
        let (ba, bb) = (net.bonds[i].a, net.bonds[i].b);
        write!(csv, "{ba},{bb},{},{},{:.4},{:.4},", net.chunks[ba].support as u8, net.chunks[bb].support as u8, net.chunks[ba].mass, net.chunks[bb].mass).unwrap();
        writeln!(csv, "{i},{:.4},{:.4},{:.4},{:.4},{:.5},{:.5},{:.5},{:.5},{:.6},{:.6},{:.5},{:.5},{},{},{:.5},{},{:.4},{:.5},{},{:.5},{},{},{},{},{},{},{},{},{},{},{},{},{},{:.5},{},{}", c.x, c.y, c.z, (c - hit).norm(), twin_standing[i], twin_sweeps[i], twin_cg[i], ref_peak[i], ref_break[i], ref_first[i], ref_util_at_tau[i], twin_dyn[i], twin_energy[i] as u8, twin_dyn_energy[i] as u8, tr_peak[i], tr_energy[i] as u8, ref_ductility[i], trs_peak[i], trs_broke[i] as u8, tre_peak[i], tre_broke[i] as u8, near[i] as u8, verdicts[0][i] as u8, verdicts[1][i] as u8, verdicts[2][i] as u8, verdicts[3][i] as u8, verdicts[4][i] as u8, v_resp[i] as u8, v_resp_strength[i] as u8, v_resp_gpu[i] as u8, v_resp_cap[i] as u8, v_resp_n[i] as u8, near_n[i] as u8, resp_index[i], v_resp_line[i] as u8, plug_t.verdicts.iter().map(|v| format!("{},{}", v.near[i] as u8, v.broken[i] as u8)).collect::<Vec<_>>().join(",")).unwrap();
    }
    // The chunks (the structure's frame): where they are along the strike from the contact
    // and off its line, for the plug's shape.
    let mut ccsv = std::fs::File::create(out.join("chunks.csv")).unwrap();
    let freed_cols: Vec<String> = (0..plug_t.verdicts.len()).map(|j| format!("plug{j}_freed")).collect();
    writeln!(ccsv, "chunk,cx,cy,cz,along,off,mass,support,along_n,off_n,crossed,ref_vu_frame,ref_vn_frame,ref_active_frame,ref_vu_end,ref_vn_end,ref_active_end,{}", freed_cols.join(",")).unwrap();
    let un_s = un;
    for (kk, c) in net.chunks.iter().enumerate() {
        let d = c.centre - hit;
        let a = d.dot(us);
        let an = d.dot(un_s);
        let rv = |r: &Option<(Vec<(Vec3, bool)>, Vec3)>| r.as_ref().map_or((f64::NAN, f64::NAN, 0u8), |(v, _)| (v[kk].0.dot(u), v[kk].0.dot(un_world), v[kk].1 as u8));
        let (fu, fnn, fa) = rv(&ref_frame_v);
        let (eu, en, ea) = rv(&ref_end_v);
        writeln!(ccsv, "{kk},{:.4},{:.4},{:.4},{a:.4},{:.4},{:.4},{},{an:.4},{:.4},{},{fu:.4},{fnn:.4},{fa},{eu:.4},{en:.4},{ea},{}", c.centre.x, c.centre.y, c.centre.z, (d - us * a).norm(), c.mass, c.support as u8, (d - un_s * an).norm(), plug_t.crossed[kk] as u8, plug_t.verdicts.iter().map(|v| (v.freed[kk] as u8).to_string()).collect::<Vec<_>>().join(",")).unwrap();
    }
    for (label, r) in [("end of the strike's frame", &ref_frame_v), ("end of the run", &ref_end_v)] {
        if let Some((_, shot_v)) = r {
            println!("reference at the {label}: shot along the path {:.3} m/s, along the normal {:.3} m/s", shot_v.dot(u), shot_v.dot(un_world));
        }
    }
    println!("plug labels: {}", plug_t.verdicts.iter().enumerate().map(|(j, v)| format!("plug{j} = {}", v.label)).collect::<Vec<_>>().join("; "));
    let _ = plug_t.contact_radius;
    let mut fcsv = std::fs::File::create(out.join("force.csv")).unwrap();
    writeln!(fcsv, "t,force").unwrap();
    for (t, f) in &force_rows {
        writeln!(fcsv, "{t:.7},{f:.5e}").unwrap();
    }
    let twin_broken = twin_sweeps.iter().filter(|&&x| x >= 1.0).count();
    let twin_broken_cg = twin_cg.iter().filter(|&&x| x >= 1.0).count();
    let ref_broken = ref_break.iter().filter(|x| !x.is_nan()).count();
    println!("bonds {nb}: twin breaks {twin_broken} ({twin_broken_cg} converged) in the strike's step; reference broke {ref_broken}");
    let cnt = |v: &[bool]| v.iter().filter(|&&b| b).count();
    println!("variants: dynamic (dlf) {} ; energy rule {} ; dlf + energy {} ; transient strength {} ; transient energy {} ; transient removing at strength {} ; removing by energy {}", twin_dyn.iter().filter(|&&x| x >= 1.0).count(), cnt(&twin_energy), cnt(&twin_dyn_energy), tr_peak.iter().filter(|&&x| x >= 1.0).count(), cnt(&tr_energy), cnt(&trs_broke), cnt(&tre_broke));
    println!("{:>10} {:>6} {:>8} {:>8} {:>8} {:>8} {:>10}", "dist m", "bonds", "twin", "ref", "both", "twin!ref", "ref med pk");
    let edges = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 100.0];
    for e in edges.windows(2) {
        let sel: Vec<usize> = (0..nb).filter(|&i| { let r = (net.bonds[i].centroid - hit).norm(); r >= e[0] && r < e[1] }).collect();
        if sel.is_empty() {
            continue;
        }
        let tw = sel.iter().filter(|&&i| twin_sweeps[i] >= 1.0).count();
        let rf = sel.iter().filter(|&&i| !ref_break[i].is_nan()).count();
        let both = sel.iter().filter(|&&i| twin_sweeps[i] >= 1.0 && !ref_break[i].is_nan()).count();
        let mut pk: Vec<f64> = sel.iter().map(|&i| ref_peak[i]).filter(|x| !x.is_nan()).collect();
        pk.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = pk.get(pk.len() / 2).copied().unwrap_or(f64::NAN);
        println!("{:>4.2}-{:<5.2} {:>6} {:>8} {:>8} {:>8} {:>8} {:>10.3}", e[0], e[1], sel.len(), tw, rf, both, tw - both, med);
    }
    let _ = lin;
}
