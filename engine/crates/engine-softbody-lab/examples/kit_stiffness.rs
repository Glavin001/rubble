//! A car's static stiffness and its body's lowest modes, by one rule for every car (the vehicle
//! kit's rung 5: a twin is compared with its reference before any crash). CPU, linear, seconds.
//!
//! The car's springs at rest, as the solver builds them (plain, bounded, anisotropic beams and
//! couplers; support beams, ropes, shocks and torsion bars left out), on every node but the
//! tyres'. Points are picked by the same rule on every car, from its frame (axles, skin box):
//! a "tower" each side over each axle (30 % of the width out, 55 % of the height up, on the
//! axle) and a "sill" each side mid-wheelbase (40 % out, 15 % up), each the body node nearest
//! it, the right side's the left's mirror. The first car named picks them (the reference); every
//! later car takes its body node nearest the same places, measured from its own axles' middle
//! and skin box, so a twin with no node where its reference has one is judged on the node it
//! has (which nodes, and how far from the place, on stderr).
//!
//! - Torsion: the rear towers held (x, y, z), the front centre held vertically; 1 kN up at the
//!   front left tower and down at the right. kN·m per degree of the front patches' roll.
//! - Bending: the rear towers held (x, y, z), the front towers held vertically; 1 kN down at
//!   each sill. N/mm of the sills' mean deflection.
//! - Racking: every body node in the lowest 35 % of the skin box's height held (x, y, z); 1 kN
//!   forward at each of two roof points (25 % of the width out each side, 98 % of the height up,
//!   mid-wheelbase), the load a frontal crash's deceleration puts on the greenhouse. N/mm of the
//!   roof points' mean travel along the car.
//! - Axial: every body node behind mid-wheelbase held (x, y, z); every body node ahead of the
//!   front axle moved 1 mm rearward together (a rigid plate, as a wall pushes the crushed front;
//!   free across and up). N/mm: the plate's force over its travel, the front stack's stiffness,
//!   whose give a frontal crash hands back as rebound. `KIT_AXIAL_ENERGY=DIR` writes each spring's energy in that case with its ends'
//!   names and places to `DIR/label_axial.txt`: where the stack's give is.
//!   `KIT_TORSION_ENERGY=DIR` does the same for the torsion case (`DIR/label_torsion.txt`). Each
//!   case also writes every node's displacement (`DIR/label_CASE_nodes.txt`): where it twists or gives.
//! - Mass: the total, the centre of mass (ahead of the axles' middle; above the lowest node,
//!   a tyre's bottom) and the inertia about it (the vehicle kit's rung 4).
//! - Modes: the body's nodes (parts named `…body`) free-free, springs to other parts dropped:
//!   the lowest six frequencies of 1 Hz or more, and how many fall under 1 Hz (rigid motions
//!   are six; more is a mechanism).
//!   `KIT_MODE_SHAPES=DIR` writes each car's body modes with their shapes to `DIR/label.json`
//!   (`tools/vehicle-kit/mode_pairs.py` pairs a twin's with its reference's by shape).
//!
//! ```bash
//! RUBBLE_COMPARE_MODS=DIR cargo run --release -p engine-softbody-lab --example kit_stiffness -- label=vehicle,config.pc ...
//! ```
//! `DIR/label/` holds the vehicle (a `fe_convert` output's car folder). Prints one line a car.
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitKind, NODE_TYRE};
use engine_softbody_authoring::vehicle_compare::{Car, CarSpec};
use glam::{DVec3, Vec3};

struct Spring {
    a: usize,
    b: usize,
    d: DVec3,
    k: f64,
    iso: bool,
}

fn springs(s: &ExplicitBeams) -> Vec<Spring> {
    let mut out = Vec::new();
    for b in s.beams.iter().filter(|b| !b.broken) {
        let iso = match b.kind {
            ExplicitKind::Plain
            | ExplicitKind::LimitedSpring
            | ExplicitKind::JbeamPlain
            | ExplicitKind::JbeamBounded
            | ExplicitKind::JbeamAniso => false,
            ExplicitKind::JbeamCoupler => true,
            _ => continue,
        };
        let k = b.k as f64;
        if !(k > 0.0 && k.is_finite()) {
            continue;
        }
        let (a, c) = (b.a as usize, b.b as usize);
        let d = (s.nodes[c].pos - s.nodes[a].pos).as_dvec3();
        let d = if d.length() > 1e-6 { d.normalize() } else { DVec3::X };
        out.push(Spring { a, b: c, d, k, iso });
    }
    out
}

/// ω_max·h at the 2 kHz step of these springs on every node (power iteration on M⁻¹K, damping
/// not counted; the lint's measure, on the springs this rig reads).
fn omega_h(s: &ExplicitBeams, sp: &[Spring]) -> f64 {
    let n = s.nodes.len();
    let m: Vec<f64> = s.nodes.iter().map(|q| (q.mass as f64).max(1e-3)).collect();
    let mut x: Vec<DVec3> = (0..n).map(|i| {
        let h = (i as f64 * 12.9898).sin() * 43758.5453;
        DVec3::new(h.fract(), (h * 1.7).fract(), (h * 2.3).fract()) - 0.5
    }).collect();
    let mut lam = 0.0;
    for _ in 0..400 {
        let mut y = vec![DVec3::ZERO; n];
        for q in sp {
            let du = x[q.a] - x[q.b];
            let f = if q.iso { du * q.k } else { q.d * (q.k * q.d.dot(du)) };
            y[q.a] += f;
            y[q.b] -= f;
        }
        for i in 0..n {
            y[i] /= m[i];
        }
        let norm = y.iter().map(|v| v.length_squared()).sum::<f64>().sqrt();
        let xn = x.iter().map(|v| v.length_squared()).sum::<f64>().sqrt();
        lam = norm / xn.max(1e-30);
        x = y.into_iter().map(|v| v / norm.max(1e-30)).collect();
    }
    lam.sqrt() / 2000.0
}

/// Dense stiffness on the nodes `free` (springs with an end outside dropped).
fn assemble(sp: &[Spring], free: &[usize], nn: usize) -> (Vec<f64>, usize) {
    let mut at = vec![usize::MAX; nn];
    for (k, &i) in free.iter().enumerate() {
        at[i] = k;
    }
    let n = 3 * free.len();
    let mut km = vec![0.0f64; n * n];
    for s in sp {
        let (ia, ib) = (at[s.a], at[s.b]);
        if ia == usize::MAX || ib == usize::MAX {
            continue;
        }
        let dd = s.d.to_array();
        for p in 0..3 {
            for q in 0..3 {
                let v = if s.iso { if p == q { s.k } else { 0.0 } } else { s.k * dd[p] * dd[q] };
                km[(3 * ia + p) * n + 3 * ia + q] += v;
                km[(3 * ib + p) * n + 3 * ib + q] += v;
                km[(3 * ia + p) * n + 3 * ib + q] -= v;
                km[(3 * ib + p) * n + 3 * ia + q] -= v;
            }
        }
    }
    (km, n)
}

/// Cholesky in place (lower); a pivot under `tiny` counts as a mechanism and is clamped.
fn cholesky(l: &mut [f64], n: usize, tiny: f64) -> usize {
    let mut weak = 0;
    for j in 0..n {
        let mut d = l[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if d < tiny {
            weak += 1;
            d = tiny;
        }
        let d = d.sqrt();
        l[j * n + j] = d;
        for i in j + 1..n {
            let mut v = l[i * n + j];
            for k in 0..j {
                v -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = v / d;
        }
    }
    weak
}

fn solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut v = b[i];
        for k in 0..i {
            v -= l[i * n + k] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut v = b[i];
        for k in i + 1..n {
            v -= l[k * n + i] * b[k];
        }
        b[i] = v / l[i * n + i];
    }
}

/// Static solve with the listed (node index into `free`, axis) held: displacement, mechanisms.
fn statics(km: &[f64], n: usize, held: &[(usize, usize)], load: &[(usize, usize, f64)]) -> (Vec<f64>, usize) {
    let mut l = km.to_vec();
    let big = 1e6 * (0..n).map(|i| km[i * n + i]).fold(0.0, f64::max);
    for &(i, ax) in held {
        l[(3 * i + ax) * n + 3 * i + ax] += big;
    }
    let mean = (0..n).map(|i| km[i * n + i]).sum::<f64>() / n as f64;
    let weak = cholesky(&mut l, n, 1e-9 * mean);
    let mut b = vec![0.0; n];
    for &(i, ax, f) in load {
        b[3 * i + ax] += f;
    }
    solve(&l, n, &mut b);
    (b, weak)
}

/// Eigen-pairs of a small symmetric matrix (cyclic Jacobi): values, vectors as columns.
fn jacobi(mut h: Vec<f64>, p: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; p * p];
    (0..p).for_each(|i| v[i * p + i] = 1.0);
    for _ in 0..100 {
        let off: f64 = (0..p).flat_map(|i| (0..p).filter(move |&j| j != i).map(move |j| (i, j))).map(|(i, j)| h[i * p + j].powi(2)).sum();
        if off < 1e-24 {
            break;
        }
        for i in 0..p {
            for j in i + 1..p {
                if h[i * p + j].abs() < 1e-300 {
                    continue;
                }
                let th = 0.5 * (h[j * p + j] - h[i * p + i]) / h[i * p + j];
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let t = if th == 0.0 { 1.0 } else { t };
                let (c, sn) = (1.0 / (t * t + 1.0).sqrt(), t / (t * t + 1.0).sqrt());
                for k in 0..p {
                    let (a, b) = (h[k * p + i], h[k * p + j]);
                    h[k * p + i] = c * a - sn * b;
                    h[k * p + j] = sn * a + c * b;
                }
                for k in 0..p {
                    let (a, b) = (h[i * p + k], h[j * p + k]);
                    h[i * p + k] = c * a - sn * b;
                    h[j * p + k] = sn * a + c * b;
                }
                for k in 0..p {
                    let (a, b) = (v[k * p + i], v[k * p + j]);
                    v[k * p + i] = c * a - sn * b;
                    v[k * p + j] = sn * a + c * b;
                }
            }
        }
    }
    ((0..p).map(|i| h[i * p + i]).collect(), v)
}

/// Lowest modes of K x = w^2 M x (shift-invert subspace iteration, then Rayleigh-Ritz):
/// (Hz, displacement shape per dof), lowest first.
fn modes(km: &[f64], n: usize, mass: &[f64], count: usize) -> Vec<(f64, Vec<f64>)> {
    let ms: Vec<f64> = (0..n).map(|r| mass[r / 3].max(1e-3).sqrt()).collect();
    let sigma = (std::f64::consts::TAU * 0.3).powi(2);
    let mut l = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            l[r * n + c] = km[r * n + c] / (ms[r] * ms[c]);
        }
        l[r * n + r] += sigma;
    }
    let a = l.clone();
    cholesky(&mut l, n, 1e-12);
    let p = (count + 8).min(n);
    let mut x: Vec<Vec<f64>> = (0..p).map(|j| (0..n).map(|i| (((i * 7919 + j * 104729) % 1000) as f64 / 1000.0) - 0.5).collect()).collect();
    for _ in 0..40 {
        for v in x.iter_mut() {
            solve(&l, n, v);
        }
        for j in 0..p {
            for k in 0..j {
                let d: f64 = (0..n).map(|i| x[j][i] * x[k][i]).sum();
                for i in 0..n {
                    x[j][i] -= d * x[k][i];
                }
            }
            let nr = x[j].iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-300);
            x[j].iter_mut().for_each(|v| *v /= nr);
        }
    }
    let ax: Vec<Vec<f64>> = x.iter().map(|xj| (0..n).map(|r| (0..n).map(|c| a[r * n + c] * xj[c]).sum()).collect()).collect();
    let h: Vec<f64> = (0..p * p).map(|q| (0..n).map(|i| x[q / p][i] * ax[q % p][i]).sum()).collect();
    let (lam, v) = jacobi(h, p);
    let mut out: Vec<(f64, Vec<f64>)> = (0..p)
        .map(|k| {
            let hz = (lam[k] - sigma).max(0.0).sqrt() / std::f64::consts::TAU;
            let shape: Vec<f64> = (0..n).map(|i| (0..p).map(|j| v[j * p + k] * x[j][i]).sum::<f64>() / ms[i]).collect();
            (hz, shape)
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    println!("| car | kg | COM ahead of mid-wheelbase, up mm | pitch, yaw, roll kg·m² | torsion kN·m/deg | bending N/mm | racking N/mm | axial N/mm | weak pivots (t, b) | body nodes | body modes < 1 Hz | lowest six ≥ 1 Hz |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    let mut places: Option<Vec<Vec3>> = None;
    for a in args {
        let (label, rest) = a.split_once('=').unwrap_or((&a, &a));
        let (vehicle, pc) = rest.split_once(',').unwrap_or((rest, ""));
        let spec: CarSpec = serde_json::from_value(serde_json::json!({"name": label, "mod": label, "vehicle": vehicle, "pc": pc})).unwrap();
        let car = match Car::load(&spec) {
            Ok(c) => c,
            Err(e) => {
                println!("| {label} | load failed: {e} |");
                continue;
            }
        };
        let s = &car.template;
        let nn = s.nodes.len();
        let f = car.frame;
        let free: Vec<usize> = (0..nn).filter(|&i| s.nodes[i].flags & NODE_TYRE == 0).collect();
        let body: Vec<usize> = car.parts.iter().filter(|(p, _)| p.to_lowercase().ends_with("body")).flat_map(|(_, v)| v.iter().map(|&i| i as usize)).collect();
        let pick_from = if body.is_empty() { &free } else { &body };
        let (w, h) = (f.hi.x - f.lo.x, f.hi.y - f.lo.y);
        // the body node nearest a place given from the axles' middle (x from the centre, y from
        // the skin box's bottom); `free`'s index
        let (cx, mid) = (f.lo.x + 0.5 * w, 0.5 * (f.front_axle + f.rear_axle));
        let at = |q: Vec3| -> usize {
            let t = Vec3::new(cx + q.x, f.lo.y + q.y, mid + q.z);
            let i = *pick_from.iter().min_by(|&&a, &&b| (s.nodes[a].pos - t).length().total_cmp(&(s.nodes[b].pos - t).length())).unwrap();
            free.iter().position(|&j| j == i).unwrap()
        };
        let rel = |i: usize| -> Vec3 {
            let p = s.nodes[free[i]].pos;
            Vec3::new(p.x - cx, p.y - f.lo.y, p.z - mid)
        };
        let places = places.get_or_insert_with(|| {
            // the first car's own: by the rule, the right side the left's mirror
            let half = 0.5 * (f.front_axle - f.rear_axle);
            let l = [rel(at(Vec3::new(0.30 * w, 0.55 * h, half))), rel(at(Vec3::new(0.30 * w, 0.55 * h, -half))), rel(at(Vec3::new(0.40 * w, 0.15 * h, 0.0)))];
            let m = |v: Vec3| Vec3::new(-v.x, v.y, v.z);
            let roof = rel(at(Vec3::new(0.25 * w, 0.98 * h, 0.0)));
            vec![l[0], m(l[0]), l[1], m(l[1]), rel(at(Vec3::new(0.0, 0.55 * h, half))), l[2], m(l[2]), roof, m(roof)]
        });
        let [fl, fr, rl, rr, fc, sl, sr, ol, or] = std::array::from_fn(|k| at(places[k]));
        for (nm, i, q) in [("front L", fl, places[0]), ("front R", fr, places[1]), ("rear L", rl, places[2]), ("rear R", rr, places[3]), ("front centre", fc, places[4]), ("sill L", sl, places[5]), ("sill R", sr, places[6])] {
            eprintln!("{label}: {nm}: {} ({:.0} mm from the place)", car.node_name(free[i]), 1e3 * (rel(i) - q).length());
        }
        let sp = springs(s);
        eprintln!("{label}: omega_max*h {:.3} (these springs, every node)", omega_h(s, &sp));
        let (km, n) = assemble(&sp, &free, nn);
        let rear: Vec<(usize, usize)> = [rl, rr].iter().flat_map(|&i| (0..3).map(move |ax| (i, ax))).collect();
        let (ut, wt) = statics(&km, n, &[rear.clone(), vec![(fc, 1)]].concat(), &[(fl, 1, 1e3), (fr, 1, -1e3)]);
        let px = |i: usize| s.nodes[free[i]].pos.x as f64;
        let arm = (px(fl) - px(fr)).abs();
        let roll = ((ut[3 * fl + 1] - ut[3 * fr + 1]) / arm).atan().to_degrees();
        let torsion = 1e3 * arm / roll / 1e3;
        let (ub, wb) = statics(&km, n, &[rear, vec![(fl, 1), (fr, 1)]].concat(), &[(sl, 1, -1e3), (sr, 1, -1e3)]);
        let defl = -0.5 * (ub[3 * sl + 1] + ub[3 * sr + 1]);
        let bending = 2e3 / (defl * 1e3);
        let floor: Vec<(usize, usize)> = (0..free.len()).filter(|&i| rel(i).y < 0.35 * h && pick_from.contains(&free[i])).flat_map(|i| (0..3).map(move |ax| (i, ax))).collect();
        let (ur, _) = statics(&km, n, &floor, &[(ol, 2, 1e3), (or, 2, 1e3)]);
        let racking = 1e3 / (0.5 * (ur[3 * ol + 2] + ur[3 * or + 2]) * 1e3);
        // `KIT_AXIAL_BACK=M`: hold the body nodes more than M metres behind the nose instead of
        // those behind mid-wheelbase (with `KIT_AXIAL_DEPTH`, the cabin between the two alone)
        let nose0 = pick_from.iter().map(|&i| s.nodes[i].pos.z).fold(f32::MIN, f32::max);
        let held_back = std::env::var("KIT_AXIAL_BACK").ok().and_then(|v| v.parse::<f32>().ok());
        let back: Vec<(usize, usize)> = (0..free.len()).filter(|&i| held_back.map_or(rel(i).z < 0.0, |m| s.nodes[free[i]].pos.z < nose0 - m) && pick_from.contains(&free[i])).flat_map(|i| (0..3).map(move |ax| (i, ax))).collect();
        // `KIT_AXIAL_DEPTH=M`: the plate takes every body node within M metres of the body's
        // front instead of every one ahead of the axle (what a wall reaches at that crush), so
        // two cars are pushed on the same depth of their fronts
        let nose = pick_from.iter().map(|&i| s.nodes[i].pos.z).fold(f32::MIN, f32::max);
        let cut = std::env::var("KIT_AXIAL_DEPTH").ok().and_then(|v| v.parse::<f32>().ok()).map_or(f.front_axle, |d| nose - d);
        let fore: Vec<usize> = (0..free.len()).filter(|&i| s.nodes[free[i]].pos.z > cut && pick_from.contains(&free[i])).collect();
        eprintln!("{label}: axial plate: {} body nodes ahead of {:.0} mm behind the nose", fore.len(), 1e3 * (nose - cut));
        {
            // the plate's nodes: their mass and each one's Σk/m over its springs (the 2 kHz
            // budget the fit shares), median and largest
            let mut skm: Vec<f64> = fore.iter().map(|&i| {
                let g = free[i];
                sp.iter().filter(|q| q.a == g || q.b == g).map(|q| q.k).sum::<f64>() / s.nodes[g].mass as f64
            }).collect();
            skm.sort_by(f64::total_cmp);
            let kg: f64 = fore.iter().map(|&i| s.nodes[free[i]].mass as f64).sum();
            if let Some(&top) = skm.last() {
                eprintln!("{label}: plate nodes {:.1} kg, sum k/m median {:.2e} largest {top:.2e} s^-2", kg, skm[skm.len() / 2]);
            }
            if let Ok(dir) = std::env::var("KIT_NODE_TABLE") {
                // every body node: name, place (as the load points), mass, springs, Σk/m
                let mut out = String::from("name x y z kg springs sum_k_over_m\n");
                for i in 0..free.len() {
                    let g = free[i];
                    if !pick_from.contains(&g) {
                        continue;
                    }
                    let mine: Vec<&Spring> = sp.iter().filter(|q| q.a == g || q.b == g).collect();
                    let (p, m) = (rel(i), s.nodes[g].mass as f64);
                    out += &format!("{} {:.3} {:.3} {:.3} {m:.3} {} {:.4e}\n", car.node_name(g), p.x, p.y, p.z, mine.len(), mine.iter().map(|q| q.k).sum::<f64>() / m);
                }
                std::fs::write(format!("{dir}/{label}_nodes.txt"), out).expect("KIT_NODE_TABLE: write");
            }
        }
        // the plate: each front node's travel along the car held at -1 mm by the same penalty
        // `statics` holds with; the plate's force is those penalty springs' pull
        let big = 1e6 * (0..n).map(|i| km[i * n + i]).fold(0.0, f64::max);
        let plate: Vec<(usize, usize)> = fore.iter().map(|&i| (i, 2)).collect();
        let (ua, _) = statics(&km, n, &[back, plate].concat(), &fore.iter().map(|&i| (i, 2, -big * 1e-3)).collect::<Vec<_>>());
        let force: f64 = fore.iter().map(|&i| big * (-1e-3 - ua[3 * i + 2])).sum();
        let axial = -force; // N per mm (the plate moved 1 mm)
        // `KIT_SIDE=DIR` (a measurement, stderr and files only): the side pole's elastic case.
        // Every body node more than 20 % of the width right of the centre held (x, y, z); a
        // 254 mm plate on the pole's line (1.469 m behind the front axle, S13) takes every left
        // node (door and body) more than 30 % of the width out between 15 % and 85 % of the height and
        // moves them 1 mm inward together. N/mm, and each node's displacement to
        // `DIR/label_side_nodes.txt`; with `KIT_SIDE_ENERGY=DIR` each spring's energy too.
        let mut side_u: Option<Vec<f64>> = None;
        if let Ok(dir) = std::env::var("KIT_SIDE") {
            let zp = f.front_axle - 1.469;
            let held: Vec<(usize, usize)> = (0..free.len()).filter(|&i| rel(i).x < -0.2 * w && pick_from.contains(&free[i])).flat_map(|i| (0..3).map(move |ax| (i, ax))).collect();
            let face: Vec<usize> = (0..free.len()).filter(|&i| {
                let (p, r) = (s.nodes[free[i]].pos, rel(i));
                r.x > 0.3 * w && (p.z - zp).abs() < 0.127 && r.y > 0.15 * h && r.y < 0.85 * h
            }).collect();
            let plate: Vec<(usize, usize)> = face.iter().map(|&i| (i, 0)).collect();
            let (us, _) = statics(&km, n, &[held, plate].concat(), &face.iter().map(|&i| (i, 0, -big * 1e-3)).collect::<Vec<_>>());
            let fs: f64 = face.iter().map(|&i| big * (-1e-3 - us[3 * i])).sum();
            eprintln!("{label}: side plate: {} body nodes, {:.0} N/mm", face.len(), -fs);
            let mut nodes = String::from("name x y z ux uy uz\n");
            for (k, &g) in free.iter().enumerate() {
                let p = rel(k);
                nodes += &format!("{} {:.3} {:.3} {:.3} {:.4e} {:.4e} {:.4e}\n", car.node_name(g), p.x, p.y, p.z, us[3 * k], us[3 * k + 1], us[3 * k + 2]);
            }
            std::fs::write(format!("{dir}/{label}_side_nodes.txt"), nodes).expect("KIT_SIDE: write");
            side_u = Some(us);
        }
        // `KIT_AXIAL_ENERGY=DIR` / `KIT_TORSION_ENERGY=DIR`: each spring's energy in that case
        // with its ends' names and places, to `DIR/label_axial.txt` / `DIR/label_torsion.txt`
        let side_u = side_u.unwrap_or_default();
        for (var, case, u) in [("KIT_AXIAL_ENERGY", "axial", &ua), ("KIT_TORSION_ENERGY", "torsion", &ut), ("KIT_SIDE_ENERGY", "side", &side_u)] {
            if u.is_empty() {
                continue;
            }
            let Ok(dir) = std::env::var(var) else { continue };
            let mut at = vec![usize::MAX; nn];
            for (k, &i) in free.iter().enumerate() {
                at[i] = k;
            }
            let mut out = String::from("energy_j a b ax ay az bx by bz\n");
            for q in sp.iter().filter(|q| at[q.a] != usize::MAX && at[q.b] != usize::MAX) {
                let du = DVec3::from_slice(&u[3 * at[q.b]..3 * at[q.b] + 3]) - DVec3::from_slice(&u[3 * at[q.a]..3 * at[q.a] + 3]);
                let e = 0.5 * q.k * if q.iso { du.length_squared() } else { du.dot(q.d).powi(2) };
                let (pa, pb) = (rel(at[q.a]), rel(at[q.b]));
                out += &format!("{e:.4} {} {} {:.3} {:.3} {:.3} {:.3} {:.3} {:.3}\n", car.node_name(q.a), car.node_name(q.b), pa.x, pa.y, pa.z, pb.x, pb.y, pb.z);
            }
            std::fs::write(format!("{dir}/{label}_{case}.txt"), out).unwrap_or_else(|e| panic!("{var}: write: {e}"));
            // and each node's displacement in that case (where along the car it twists or gives)
            let mut nodes = String::from("name x y z ux uy uz\n");
            for (k, &g) in free.iter().enumerate() {
                let p = rel(k);
                nodes += &format!("{} {:.3} {:.3} {:.3} {:.4e} {:.4e} {:.4e}\n", car.node_name(g), p.x, p.y, p.z, u[3 * k], u[3 * k + 1], u[3 * k + 2]);
            }
            std::fs::write(format!("{dir}/{label}_{case}_nodes.txt"), nodes).unwrap_or_else(|e| panic!("{var}: write: {e}"));
        }
        let mass: Vec<f64> = body.iter().map(|&i| s.nodes[i].mass as f64).collect();
        let (kb, nb) = assemble(&sp, &body, nn);
        let md = modes(&kb, nb, &mass, 12);
        let under = md.iter().filter(|m| m.0 < 1.0).count();
        let six: Vec<String> = md.iter().filter(|m| m.0 >= 1.0).take(6).map(|m| format!("{:.1}", m.0)).collect();
        if let Ok(dir) = std::env::var("KIT_MODE_SHAPES") {
            // the body's nodes (name, position) and every mode >= 1 Hz's shape, for `mode_pairs.py`
            // positions from the axles' middle and the skin box (as the load points), so two cars line up
            let nodes: Vec<_> = body.iter().map(|&i| {
                let p = s.nodes[i].pos;
                serde_json::json!([car.node_name(i), [p.x - cx, p.y - f.lo.y, p.z - mid]])
            }).collect();
            let shapes: Vec<_> = md.iter().filter(|m| m.0 >= 1.0).map(|m| serde_json::json!({"hz": m.0, "shape": m.1})).collect();
            let doc = serde_json::json!({"car": label, "nodes": nodes, "modes": shapes});
            std::fs::write(format!("{dir}/{label}.json"), doc.to_string()).expect("KIT_MODE_SHAPES: write");
        }
        // rung 4: every node's mass (tyres too), the centre of mass from the axles' middle and the
        // ground, the inertia about it (pitch about x, yaw about y, roll about z)
        let kg: f64 = s.nodes.iter().map(|q| q.mass as f64).sum();
        let com = s.nodes.iter().map(|q| q.pos.as_dvec3() * q.mass as f64).sum::<DVec3>() / kg;
        let (mut ip, mut iy, mut ir) = (0.0, 0.0, 0.0);
        for q in &s.nodes {
            let d = q.pos.as_dvec3() - com;
            let m = q.mass as f64;
            ip += m * (d.y * d.y + d.z * d.z);
            iy += m * (d.x * d.x + d.z * d.z);
            ir += m * (d.x * d.x + d.y * d.y);
        }
        let ground = s.nodes.iter().map(|q| q.pos.y).fold(f32::MAX, f32::min) as f64;
        print!("| {label} | {kg:.0} | {:.0}, {:.0} | {ip:.0}, {iy:.0}, {ir:.0} ", 1e3 * (com.z - mid as f64), 1e3 * (com.y - ground));
        println!("| {torsion:.2} | {bending:.0} | {racking:.0} | {axial:.0} | {wt}, {wb} | {} | {under} | {} |", body.len(), six.join(", "));
    }
}
