//! The strike window on the GPU (fracture.slang `fr_sw_*`) against its CPU twin (stress-ref
//! strike_window.rs), on the GPU's own strike: what the window packed against the scene's
//! structures, then the twin run from the packed records, the standing displacements and the
//! striker as the step had them. The two are the same formulas in the same precision, but
//! not the same order of sums, and a hit that shatters a wall is chaotic: the ball through
//! `wall_shot_spall` leaves the twin at 22.5 m/s, and at 24.0 with 3 millionths of its speed
//! added sideways. So the GPU is held to the twin closely over windows cut short, where such a
//! nudge still moves nothing (they end while the striker is being pushed: what the last
//! substeps gave it counts), and over the whole window to the spread of the twin's own outcomes
//! under nudges of that size.
//!
//!   cargo test --release -p stress-rubble --features gpu --test strike_window_gpu
#![cfg(feature = "gpu")]

use stress_gpu::gpu::{with_wgsl_edit, Gpu};
use stress_ref::capability::{ImpactResponse, Profile, PulseModel};
use stress_ref::math::{Quat, Vec3};
use stress_ref::scene::{ImpactorDesc, ImpactorShape, Methods, Scene, Support};
use stress_ref::strike_window::{Motion, Near, Piece, Striker, Tear, Tie, Touch, Window, F, V};
use stress_ref::structure::Structure;
use stress_rubble::threshold::{FractureOptions, ThresholdWorld};

// strike_window.slangh's records (float4s).
use stress_layout::fracture as fr;
const SHAPE: usize = fr::SW_SHAPES_AT as usize;
const MOVER: usize = fr::SW_MOVERS_AT as usize;
const PIECE: usize = fr::SW_HEAD as usize;
const PIECE_WORDS: usize = fr::SW_PIECE as usize;
const SIDE_WORDS: usize = fr::SW_SIDE as usize;
const IS_A: u32 = 0x8000_0000;
const DUCTILE: u32 = 0x4000_0000;
const TOUCH: u32 = 0x2000_0000;
/// The other piece's place in the word that has those bits (`SW_PLACE`).
const PLACE: u32 = 0x0fff_ffff;
const NEVER: F = 1e30;

fn v3(a: [f32; 4]) -> V {
    [a[0], a[1], a[2]]
}
fn norm(a: V) -> f64 {
    a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt()
}
fn sub(a: V, b: V) -> V {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn axes(q: [f32; 4]) -> [V; 3] {
    let m = Quat { w: q[3] as f64, x: q[0] as f64, y: q[1] as f64, z: q[2] as f64 }.to_mat3();
    [0, 1, 2].map(|i| [m.col(i).x as F, m.col(i).y as F, m.col(i).z as F])
}
fn near(what: &str, a: F, b: F, to: F) {
    assert!(a == b || (a - b).abs() <= to * a.abs().max(b.abs()), "{what}: GPU {a}, scene {b}");
}

struct Row {
    broke: usize,
    /// The twin's outcomes, the first as it is, the others nudged: the joints that let go, those
    /// that did on the GPU too, and the striker's velocity.
    twins: Vec<(usize, usize, Vec3)>,
    /// The striker's impact speed, its velocity as the hit left it (GPU), after the engine's
    /// step, and what the step's gravity gives it.
    came: f64,
    left: Vec3,
    after: Vec3,
    fall: Vec3,
}

/// The engine's frame (y up) in the stress side's (z up).
fn up(a: [f32; 4]) -> V {
    [a[0], -a[2], a[1]]
}

/// The scene with its standing loads, its world, and the ball that comes.
fn world(gpu: &Gpu, scene: Scene) -> (Scene, ThresholdWorld, ImpactorDesc) {
    let mut scene = scene.with_derived();
    scene.sim.methods = Methods::established();
    Profile::LoadPath.apply_scene(&mut scene);
    let shot = scene.impactors[0].clone();
    let ImpactorShape::Sphere { radius } = shot.shape else { panic!("a sphere striker") };
    let options = FractureOptions { contact: None, toi_ccd: None, crush: false, strike_prediction: None, strike: None, impact_response: Some(ImpactResponse { pulse: PulseModel::Window, scale_pct: 100 }) };
    let w = ThresholdWorld::with_options(gpu, &scene, radius, shot.mass, Profile::LoadPath, options).expect("fracture world");
    (scene, w, shot)
}

/// The `hit`-th step (from 1) with a strike in it, the twin run once more with each of `nudges`
/// (of the striker's speed) added to the striker's velocity.
fn compare(gpu: &Gpu, name: &str, scene: Scene, hit: usize, nudges: &[V]) -> Row {
    let (scene, mut w, shot) = world(gpu, scene);
    assert!(w.launch(gpu, &shot));
    let mut standing = Vec::new();
    let mut before: Vec<[[f32; 4]; 7]> = Vec::new();
    let mut intact_before = Vec::new();
    let mut hits = 0;
    for _ in 0..60 {
        standing = w.fracture.lp_displacements(gpu);
        before = gpu.read_range(w.engine.sim.body_buffer(), 0, w.tables.body_count() as usize);
        intact_before = w.fracture.bonds_intact(gpu);
        w.step_frame(gpu).expect("frame");
        hits += (w.fracture.counters(gpu).contact_strikes > 0) as usize;
        if hits == hit {
            break;
        }
    }
    let c = w.fracture.counters(gpu);
    assert!(c.contact_strikes > 0, "{name}: a strike");
    assert_eq!(c.error, 0, "{name}: no error bits");
    let tables = w.tables.window.expect("the window's set-up");
    let sw: Vec<[f32; 4]> = gpu.read(&w.fracture.window);
    let (h, t0, t1) = (sw[0][0], sw[0][1], sw[0][2]);
    let (pieces, movers) = (sw[1][0].to_bits() as usize, sw[1][1].to_bits() as usize);
    assert!(movers <= 1, "{name}: one striker");
    let side = |e: usize| PIECE + PIECE_WORDS * tables.pieces as usize + SIDE_WORDS * e;

    // What was packed, against the scene's structures with the features a hit keeps.
    let mut whole = scene.clone();
    for f in ["weibull", "buckling", "damping"] {
        whole.sim.features.set(f, true).unwrap();
    }
    let structures: Vec<Structure> = (0..scene.bodies.len()).map(|i| Structure::from_scene(&whole, i)).collect();
    // Later steps' pieces are fragments on the move: only the first hit's stand as placed.
    let placed = hit == 1;
    let mut place = vec![usize::MAX; w.chunk_of.len()];
    let (mut own, mut motions, mut load, mut chunk) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for j in 0..pieces {
        let r = &sw[PIECE + PIECE_WORDS * j..];
        let k = r[5][3].to_bits() as usize;
        assert_eq!(place[k], usize::MAX, "{name}: chunk {k} packed once");
        place[k] = j;
        chunk.push(k);
        let p = Piece { centre: v3(r[0]), half: v3(r[1]), axes: axes(r[3]), inv_mass: r[0][3], inv_inertia: v3(r[2]), modulus: r[1][3] };
        let (s, c) = w.chunk_of[k];
        let ch = &structures[s].chunks[c];
        let q = Piece::new(ch, structures[s].initial_position, scene.sim.stiffness_scale);
        assert!(!placed || norm(sub(p.centre, q.centre)) < 1e-4, "{name}: piece {k}'s centre {:?} {:?}", p.centre, q.centre);
        assert!(norm(sub(p.half, q.half)) < 1e-5);
        near("modulus", p.modulus, q.modulus, 1e-5);
        let ease = w.tables.ext.chunks[k][0][2];
        near("mass", p.inv_mass, q.inv_mass / ease, 1e-4);
        for i in 0..3 {
            near("inertia", p.inv_inertia[i], q.inv_inertia[i] / ease, 1e-3);
        }
        own.push(p);
        let (g, held) = (scene.gravity, r[5][0] == 1.0);
        assert!(!placed || held == structures[s].chunks.iter().any(|c| c.support != Support::None), "{name}: a standing structure's pieces carry their weight");
        let body = &before[r[5][2].to_bits() as usize];
        let (u, th, v, spin) = if held {
            (v3(standing[k][0]), v3(standing[k][1]), [0.0; 3], [0.0; 3])
        } else {
            let (v, spin, arm) = (up(body[3]), up(body[4]), sub(p.centre, up(body[0])));
            let v = [v[0] + spin[1] * arm[2] - spin[2] * arm[1], v[1] + spin[2] * arm[0] - spin[0] * arm[2], v[2] + spin[0] * arm[1] - spin[1] * arm[0]];
            (v.map(|x| x * t0), spin.map(|x| x * t0), v, spin)
        };
        let n = (1.0 + 0.25 * (th[0] * th[0] + th[1] * th[1] + th[2] * th[2])).sqrt();
        motions.push(Motion { u, q: [0.5 * th[0] / n, 0.5 * th[1] / n, 0.5 * th[2] / n, 1.0 / n], v, w: spin });
        load.push(if held && p.inv_mass > 0.0 { [0, 1, 2].map(|i| g[i] as F / p.inv_mass) } else { [0.0; 3] });
    }
    let (mut ties, mut torn, mut bond_of, mut touches, mut near_by) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for j in 0..pieces {
        let r = &sw[PIECE + PIECE_WORDS * j..];
        let (first, count) = (r[2][3].to_bits() as usize, (r[4][3].to_bits() & 0xffff) as usize);
        for e in first..first + count {
            let o = &sw[side(e)..];
            let tag = o[0][3].to_bits();
            if tag & IS_A == 0 {
                continue;
            }
            if tag & TOUCH != 0 && tag & DUCTILE != 0 {
                if o[0][1] == 0.0 {
                    near_by.push(Near { a: j as u32, b: tag & PLACE, friction: o[0][0], damping: tables.loose, offset: [-1.0; 28] });
                }
                continue;
            }
            if tag & TOUCH != 0 {
                touches.push(Touch { a: j as u32, b: tag & PLACE, ra: v3(o[0]), rb: v3(o[1]), gap: v3(o[2]), normal: v3(o[3]), stiffness: o[1][3], friction: o[2][3], width: o[4][0], damping: tables.loose, slack: F::INFINITY });
                continue;
            }
            let i = o[3][3].to_bits() as usize;
            let (n, t1) = (v3(o[3]), v3(o[2]));
            let t2 = [n[1] * t1[2] - n[2] * t1[1], n[2] * t1[0] - n[0] * t1[2], n[0] * t1[1] - n[1] * t1[0]];
            let t = Tie {
                a: j as u32,
                b: tag & PLACE,
                ra: v3(o[0]),
                rb: v3(o[1]),
                axes: [t1, t2, n],
                ks: o[4][0],
                kn: o[4][1],
                kb: [o[4][2], o[4][3]],
                kt: o[5][0],
                beta: o[1][3],
                area: o[5][1],
                width: [o[6][0], o[6][1]],
                section: [o[6][2], o[6][3]],
                torsion: o[5][2],
                tensile: o[7][0],
                compressive: o[7][1],
                cohesion: o[7][2],
                friction: o[5][3],
                shear_cap: o[7][3],
                g_tension: o[8][0],
                g_shear: o[8][1],
                g_compression: o[8][2],
                ductile: tag & DUCTILE != 0,
                buckling: o[8][3],
                loose_damping: tables.loose,
                m_red: o[2][3],
            };
            let (s, bi) = w.bond_source[i];
            let q = Tie::of(&structures[s].bonds[bi], &structures[s], tables.loose as f64);
            for (what, a, b) in [
                ("ks", t.ks, q.ks), ("kn", t.kn, q.kn), ("kb1", t.kb[0], q.kb[0]), ("kb2", t.kb[1], q.kb[1]), ("kt", t.kt, q.kt), ("beta", t.beta, q.beta),
                ("area", t.area, q.area), ("w1", t.width[0], q.width[0]), ("w2", t.width[1], q.width[1]), ("s1", t.section[0], q.section[0]), ("s2", t.section[1], q.section[1]), ("torsion", t.torsion, q.torsion),
                ("tensile", t.tensile, q.tensile), ("compressive", t.compressive, q.compressive.min(NEVER)), ("cohesion", t.cohesion, q.cohesion.min(NEVER)), ("friction", t.friction, q.friction), ("shear cap", t.shear_cap, q.shear_cap.min(NEVER)),
                ("G tension", t.g_tension, q.g_tension), ("G shear", t.g_shear, q.g_shear), ("G compression", t.g_compression, q.g_compression), ("buckling", t.buckling, q.buckling.min(NEVER)), ("m_red", t.m_red, q.m_red),
            ] {
                near(&format!("{name}: bond {i}'s {what}"), a, b, 2e-4);
            }
            assert!(!placed || norm(sub(t.ra, q.ra)) < 1e-4 && norm(sub(t.rb, q.rb)) < 1e-4 && norm(sub(t.axes[1], q.axes[1])) < 1e-4, "{name}: bond {i}'s frame");
            ties.push(t);
            torn.push(o[9][0] >= 1.0);
            bond_of.push(i);
        }
    }
    let struck: std::collections::BTreeSet<usize> = chunk.iter().map(|&k| w.chunk_of[k].0).collect();
    assert!(!placed || ties.len() == struck.iter().map(|&s| structures[s].bonds.len()).sum::<usize>(), "{name}: every joint of the struck structures");

    // The striker as the step had it (its record at the step's start), moved to the touch.
    let m = &sw[MOVER..];
    let k = &sw[SHAPE..];
    let (inv_mass, inv_inertia) = (m[0][3], m[1][0]);
    // The friction the engine's contact has (its own table's, as the row carries it).
    // Only pieces, on each other: a striker far away.
    if movers == 0 {
        println!("{name}: hit {hit}: pieces only");
    }
    let row = gpu.read_range::<u32>(&w.fracture.atom, (w.fracture.window_atom() + 16 + 4 * (fr::SW_BODIES + 1) + 2 * 128) as usize, 1)[0];
    let friction = f32::from_bits(row);
    let (x0, v0) = (v3(m[0]), v3(m[3]));
    // The engine's table has a striker's Young's modulus, not its plane-strain one (as every
    // in-step strike takes it).
    assert!(movers == 0 || k[3][1] > 0.0);
    near("striker's modulus", if movers == 0 { (scene.material(&shot.material).youngs_modulus * scene.sim.stiffness_scale) as F } else { k[3][1] }, (scene.material(&shot.material).youngs_modulus * scene.sim.stiffness_scale) as F, 1e-3);
    let mut striker = Striker { radius: k[0][3], mass: 1.0 / inv_mass, inertia: 1.0 / inv_inertia, modulus: k[3][1], friction, damping: tables.loose, x: [0, 1, 2].map(|i| x0[i] + v0[i] * t0), v: v0, w: [0.0; 3], cube: None, q: [0.0, 0.0, 0.0, 1.0] };
    if movers == 0 {
        striker = Striker { radius: 0.0, mass: 1.0, inertia: 1.0, modulus: 1.0, friction: 0.0, damping: 0.0, x: [1e6; 3], v: [0.0; 3], w: [0.0; 3], cube: None, q: [0.0, 0.0, 0.0, 1.0] };
    }
    let mut twin = Window::new(own.clone(), ties, motions, load, striker);
    // A joint broken in an earlier step: loose from the start, pushing from what overlaps now.
    for (tear, &i) in twin.tears.iter_mut().zip(&bond_of) {
        if !intact_before[i] {
            *tear = Tear { damage: 1.0, offset: NEVER, ..Tear::default() };
        }
    }
    for t in &touches {
        let slide = sub(t.gap, [0, 1, 2].map(|i| t.normal[i] * (0..3).map(|k| t.gap[k] * t.normal[k]).sum::<F>()));
        if norm(slide) > 0.05 && std::env::var("WINDOW_SHOW").is_ok() {
            let side = |j: u32| { let r = &sw[PIECE + PIECE_WORDS * j as usize..]; let slot = r[5][2].to_bits(); (chunk[j as usize], slot, r[0], r[1], own[j as usize].axes, before[slot as usize]) };
            println!("  slid {:?}\n    a {:?}\n    b {:?}", t, side(t.a), side(t.b));
        }
    }
    if std::env::var("WINDOW_TRACE").is_ok() {
        println!("  {} joints, {} contacts, {} pairs near; room for {} sides", twin.ties.len(), touches.len(), near_by.len(), tables.sides);
    }
    twin.touches = touches;
    twin.near = near_by;
    twin.work = vec![0.0; twin.ties.len() + twin.touches.len()];
    let steps = ((t1 - t0) / h).round() as usize;
    // The striker's place as the GPU keeps it, by its way since the step began: over a metre of
    // it single precision rounds a tenth of a micrometre a substep, which moves the twin's ball
    // by a hundredth of a m/s within 50 substeps of `wall_shot_spall`.
    let start = [0, 1, 2].map(|i| v0[i] * (t0 - h) + v0[i] * h);
    let on = |t: &mut Window, way: &mut V| {
        if movers > 0 { t.striker.x = [0, 1, 2].map(|i| x0[i] + way[i]); }
        t.step(h);
        *way = [0, 1, 2].map(|i| way[i] + t.striker.v[i] * h);
    };
    let mut way = start;
    let energy = twin.kinetic();
    let nudged: Vec<Window> = nudges.iter().map(|n| {
        let mut t = twin.clone();
        t.striker.v = [0, 1, 2].map(|i| t.striker.v[i] + n[i] * norm(v0) as F);
        let mut way = start;
        for _ in 0..steps { on(&mut t, &mut way); }
        t
    }).collect();
    // `WINDOW_TRACE`: how the striker and each struck body move through the hit.
    let bodies: std::collections::BTreeSet<u32> = (0..pieces).map(|j| sw[PIECE + PIECE_WORDS * j + 5][2].to_bits()).collect();
    for n in 0..steps {
        if std::env::var("WINDOW_TRACE").is_ok() && n % std::env::var("WINDOW_TRACE").unwrap().parse::<usize>().unwrap_or(40).max(1) == 0 {
            let along = |v: V| (0..3).map(|i| v[i] * v0[i]).sum::<F>() / norm(v0) as F;
            let share: Vec<String> = bodies.iter().map(|b| {
                let of = |j: &usize| sw[PIECE + PIECE_WORDS * j + 5][2].to_bits() == *b && own[*j].inv_mass > 0.0;
                format!("{:.0}", (0..pieces).filter(of).map(|j| along(twin.motions[j].v) / own[j].inv_mass).sum::<F>())
            }).collect();
            println!("  {:.2} ms: striker {:.2} m/s, the bodies' momenta {} N s, {} joints", (t0 + n as F * h) * 1e3, along(twin.striker.v), share.join(" "), twin.tears.iter().filter(|t| t.damage >= 1.0).count());
        }
        if std::env::var("WINDOW_ONE").is_ok() && n % 12 == 0 {
            for (j, (p, m)) in own.iter().zip(&twin.motions).enumerate() {
                let (x, z) = (p.centre[0] - twin.striker.x[0], p.centre[2] - twin.striker.x[2]);
                if (x - 0.15).abs() < 0.02 && (z - 0.05).abs() < 0.02 {
                    println!("one {:.2} ms: ball at {:.4} ({:.1} m/s), piece {j} moved {:.4} {:.4} {:.4} v {:.1} {:.1} {:.1} w {:.0} {:.0} {:.0} slack {:.4}", n as F * h * 1e3, twin.striker.x[1] - p.centre[1], twin.striker.v[1], m.u[0], m.u[1], m.u[2], m.v[0], m.v[1], m.v[2], m.w[0], m.w[1], m.w[2], twin.slack[j]);
                }
            }
        }
        if std::env::var("WINDOW_RING").ok().and_then(|v| v.parse::<F>().ok()).is_some_and(|at| (n as F * h * 1e3 - at).abs() < 0.5 * h * 1e3) {
            for (p, m) in own.iter().zip(&twin.motions) {
                let (x, z) = (p.centre[0] - twin.striker.x[0], p.centre[2] - twin.striker.x[2]);
                if (x * x + z * z).sqrt() < 0.45 {
                    println!("ring {x:.2} {:.2} {z:.2} v {:.2} {:.2} {:.2} spin {:.0}", p.centre[1], m.v[0], m.v[1], m.v[2], norm(m.w));
                }
            }
        }
        on(&mut twin, &mut way);
    }
    if std::env::var("WINDOW_SHOW").is_ok() {
        println!("{name}: hit {hit}, twin's motion {energy:.0} J to {:.0} J, held {:.1} J, joints' work {:.0} J, contacts' {:.0} J", twin.kinetic(), twin.stored, twin.work[..twin.ties.len()].iter().sum::<f64>(), twin.work[twin.ties.len()..].iter().sum::<f64>());
        let mut most: Vec<usize> = (0..twin.work.len()).collect();
        most.sort_by(|&a, &b| twin.work[b].total_cmp(&twin.work[a]));
        for &i in most.iter().take(12) {
            if let Some(t) = twin.ties.get(i) {
                println!("  joint {} ({} {}): {:.1} J, broken before {}, now {:?}", bond_of[i], chunk[t.a as usize], chunk[t.b as usize], twin.work[i], !intact_before[bond_of[i]], twin.tears[i]);
            } else {
                let t = &twin.touches[i - twin.ties.len()];
                println!("  contact ({} {}): {:.1} J, {t:?}", chunk[t.a as usize], chunk[t.b as usize], twin.work[i]);
            }
        }
    }
    // The pieces' motions at the window's end (an even count of substeps: the first copy).
    let mut worst = (0.0f64, 0usize);
    for j in 0..pieces {
        let v = v3(sw[PIECE + PIECE_WORDS * j + 8]);
        let d = norm(sub(v, twin.motions[j].v));
        if d > worst.0 { worst = (d, j); }
    }
    if std::env::var("WINDOW_SHOW").is_ok() {
        let j = worst.1;
        println!("{name}: worst piece {j} (chunk {}): GPU {:?} twin {:?}", chunk[j], &sw[PIECE + PIECE_WORDS * j + 6..PIECE + PIECE_WORDS * j + 10], twin.motions[j]);
        println!("  striker GPU {:?} twin {:?}; friction {friction}", &m[4..8], twin.striker);
    }
    let let_go: Vec<bool> = twin.tears.iter().map(|s| s.damage >= 1.0).collect();
    let count = |x: &[bool]| x.iter().filter(|b| **b).count();
    let both = torn.iter().zip(&let_go).filter(|(a, b)| **a && **b).count();

    // The striker after its last reactions: its state at the last substep's start, then as
    // the bodies have it after the whole step.
    let last = &m[4 + 4..]; // the copy an odd substep writes
    let first = &m[4..];
    let after = Vec3::from_array(w.shot_states(gpu)[0].1);
    let intact = w.fracture.bonds_intact(gpu);
    let apart: Vec<(usize, bool, bool)> = torn.iter().zip(&bond_of).filter(|(b, &i)| **b == intact[i]).map(|(b, &i)| (i, *b, intact[i])).collect();
    if !apart.is_empty() {
        println!("{name}: joints whose fate differs in the window and the world (joint, torn, intact): {} {:?}", apart.len(), &apart[..apart.len().min(12)]);
    }
    println!(
        "{name:20} t0 {:.2} ms to {:.2} ms, {} substeps of {:.2} us, {pieces} pieces: GPU {} twin {} both {both}; striker v0 {:.2} GPU {:.2} / {:.2} twin {:.2}, after the step {:.2}",
        t0 * 1e3, t1 * 1e3, steps, h * 1e6, count(&torn), count(&let_go), norm(v0), norm(v3(last[2])), norm(v3(first[2])), norm(twin.striker.v), after.norm()
    );
    assert!(!placed || apart.is_empty(), "{name}: joints broken in the world as in the window");
    let v = |r: [f32; 4]| Vec3::new(r[0] as f64, r[1] as f64, r[2] as f64);
    let twins = std::iter::once(&twin).chain(&nudged).map(|t| {
        let gone: Vec<bool> = t.tears.iter().map(|s| s.damage >= 1.0).collect();
        let v = t.striker.v.map(|x| x as f64);
        (count(&gone), torn.iter().zip(&gone).filter(|(a, b)| **a && **b).count(), Vec3::new(v[0], v[1], v[2]))
    }).collect();
    Row { broke: count(&torn), twins, came: norm(v0) as f64, left: v(first[2]), after, fall: Vec3::from_array(scene.gravity) * scene.sim.frame_dt }
}

/// The joints broken in both, at least, of those broken in either.
const JOINTS_AGREE: f64 = 0.9;
/// The striker's speed as the hit left it, GPU against twin, of its impact speed.
const TWIN_SPEED: f64 = 0.01;
/// Its speed after the engine's step against that, weight apart, of its impact speed.
const STEP_KEEPS: f64 = 0.01;
/// What single precision leaves unsaid of the striker's speed over some hundred substeps.
const NUDGE: F = 3e-6;
/// Rounds of substeps the short windows have: in `wall_shot_spall` the ball is still being
/// pushed when 2 and 8 end.
const SHORT_ROUNDS: [u32; 2] = [2, 8];

/// The shader with its window `rounds` rounds long at most.
fn short(wgsl: &str, rounds: u32) -> String {
    let whole = "f32(params_0.sw_steps_0 / u32(6))";
    assert_eq!(wgsl.matches(whole).count(), 1, "the window's length in the shader");
    wgsl.replace(whole, &format!("{rounds}.0f"))
}

/// The bug it caught, put back: the strikers' reactions in the window's last substep were lost, so
/// that a striker kept the momentum of its last push while the pieces got it too.
#[test]
fn caught_lost_last_pushes() {
    let scene = stress_rubble::scenes::shots(0.1).into_iter().find(|(n, _)| *n == "wall_shot_spall").unwrap().1;
    let r = with_wgsl_edit(|set, wgsl| {
        if set != "fracture" { return wgsl.to_string(); }
        // What a tile leaves `fr_sw_leave` once it is done (strike_tiles.slangh `sw_tile_go`).
        let adds: Vec<usize> = wgsl.match_indices("atomicAdd(&(atom_0[a_sw_acc_0(").map(|(i, _)| i).collect();
        assert_eq!(adds.len(), 1, "where the last reactions are kept");
        let value = adds[0] + wgsl[adds[0]..].find("]), ").expect("what is added") + 4;
        let end = value + wgsl[value..].find(");").expect("its end");
        short(&format!("{}u32(0){}", &wgsl[..value], &wgsl[end..]), SHORT_ROUNDS[0])
    }, || compare(&Gpu::new().expect("GPU"), "wall_shot_spall", scene, 1, &[]));
    let off = (r.left - r.twins[0].2).norm();
    println!("with the bug back: left at {:.2} m/s, the twin {:.2}", r.left.norm(), r.twins[0].2.norm());
    assert!(off > TWIN_SPEED * r.came, "the bug is back and {off:.3} m/s apart passes");
}

#[test]
fn the_window_matches_its_twin() {
    let gpu = Gpu::new().expect("GPU");
    let only = std::env::var("WINDOW_SCENES").ok();
    let scenes: Vec<(&str, Scene)> = stress_rubble::scenes::shots(0.1).into_iter().chain(stress_rubble::scenes::impacts(0.1)).chain(stress_rubble::scenes::world_hits(0.1)).collect();
    for (name, scene) in scenes {
        let run = match &only {
            Some(list) => list.split(',').any(|n| n == name),
            None => matches!(name, "wall_shot_spall" | "wall_shot_perforate" | "wall_ball_ram"),
        };
        if !run || scene.impactors.is_empty() {
            continue;
        }
        let hit = std::env::var("WINDOW_HIT").ok().map_or(1, |h| h.parse().unwrap());
        // Cut short: the same joints as in the twin (their single precision may part on a joint
        // at its limit), and the striker left at the same speed.
        for rounds in SHORT_ROUNDS {
            let r = with_wgsl_edit(move |set, wgsl| if set == "fracture" { short(wgsl, rounds) } else { wgsl.to_string() }, || compare(&Gpu::new().expect("GPU"), name, scene.clone(), hit, &[]));
            let (twin, both, left) = r.twins[0];
            assert!(r.broke > 0, "{name}, {rounds} rounds: something breaks");
            assert!(both as f64 >= JOINTS_AGREE * r.broke.max(twin) as f64, "{name}, {rounds} rounds: {} joints on the GPU, {twin} in the twin, {both} in both", r.broke);
            assert!((r.left - left).norm() <= TWIN_SPEED * r.came, "{name}, {rounds} rounds: the hit left the striker {:?} on the GPU, {left:?} in the twin", r.left);
        }
        // All of it, within what the twin itself gives when its striker comes a few last bits off.
        let nudges: Vec<V> = (0..3).flat_map(|i| [NUDGE, -NUDGE].map(|e| [0, 1, 2].map(|k| if k == i { e } else { 0.0 }))).collect();
        let r = compare(&gpu, name, scene, hit, &nudges);
        let span = |of: &dyn Fn(&(usize, usize, Vec3)) -> f64| r.twins.iter().map(of).fold((f64::INFINITY, f64::NEG_INFINITY), |a, x| (a.0.min(x), a.1.max(x)));
        let (few, many) = span(&|t| t.0 as f64);
        let (slow, fast) = span(&|t| t.2.norm());
        println!("{name}: {} joints, twins {few} to {many}; left at {:.2} m/s, twins {slow:.2} to {fast:.2}", r.broke, r.left.norm());
        assert!(r.broke as f64 >= JOINTS_AGREE * few && r.broke as f64 * JOINTS_AGREE <= many, "{name}: {} joints on the GPU, {few} to {many} in the twins", r.broke);
        assert!(r.twins.iter().any(|t| t.1 as f64 >= JOINTS_AGREE * r.broke.max(t.0) as f64), "{name}: {} joints on the GPU, in the twins (joints, in both, left) {:?}", r.broke, r.twins);
        let slack = TWIN_SPEED * r.came;
        assert!(r.left.norm() >= slow - slack && r.left.norm() <= fast + slack, "{name}: the hit left the striker {:?} on the GPU, in the twins (joints, in both, left) {:?}", r.left, r.twins);
        // The engine's step changes that speed by its weight and nothing else.
        let kept = (r.after - r.left - r.fall).norm();
        assert!(kept <= STEP_KEEPS * r.came, "{name}: the hit left the striker {:?}, the step {:?}: {kept:.3} m/s that nothing gave it", r.left, r.after);
        assert!(r.after.dot(r.left) > 0.0, "{name}: turned back by the step");
    }
}

/// How the window's pieces are shared out changes nothing, bit for bit: the kernels settle it by how
/// many groups the device happens to run side by side. One group's tiles have more joints than
/// its memory has places for, forty groups' have not.
#[test]
fn the_tiles_change_nothing() {
    let gpu = Gpu::new().expect("GPU");
    let shader = include_str!("../../stress-gpu/shaders/strike_tiles.slangh");
    let room: usize = shader.split("SW_PULLS = ").nth(1).and_then(|s| s.split(';').next()).unwrap().parse().unwrap();
    let (name, scene) = stress_rubble::scenes::holdouts(0.1).into_iter().find(|(n, _)| *n == "ho_brick_ball_v20").unwrap();
    let after = |groups: u32| {
        let (_, mut w, shot) = world(&gpu, scene.clone());
        assert!(w.launch(&gpu, &shot));
        w.fracture.window_groups(groups);
        let hit = (0..60).any(|_| {
            w.step_frame(&gpu).expect("frame");
            w.fracture.counters(&gpu).contact_strikes > 0
        });
        assert!(hit, "{name}: a strike");
        let room = w.tables.window.expect("the window's set-up").pieces as usize;
        let sw: Vec<[f32; 4]> = gpu.read(&w.fracture.window);
        let (pieces, sides, tiles) = (sw[1][0].to_bits() as usize, sw[1][2].to_bits() as usize, sw[1][3].to_bits() as usize);
        let joints = (0..sides).filter(|e| sw[PIECE + PIECE_WORDS * room + SIDE_WORDS * e][3].to_bits() & TOUCH == 0).count();
        let motions: Vec<_> = (0..pieces).map(|j| [6, 7, 8, 9].map(|r| sw[PIECE + PIECE_WORDS * j + r].map(f32::to_bits))).collect();
        println!("{name}, {groups} group(s): {tiles} tiles, {pieces} pieces, {joints} joints' ends");
        (tiles, joints, motions, w.fracture.bonds_intact(&gpu))
    };
    let (few, many) = (after(1), after(40));
    assert!(few.1 > few.0 * room, "{} tiles have room for {} joints' ends", few.0, few.1);
    assert!(many.0 > 2 * few.0, "{} tiles and {}", few.0, many.0);
    let moved = few.2.iter().zip(&many.2).filter(|(a, b)| a != b).count();
    assert!(moved == 0 && few.2.len() == many.2.len(), "{moved} of {} pieces moved otherwise in {} tiles than in {}", few.2.len(), few.0, many.0);
    assert!(few.3 == many.3, "the same joints let go");
}

/// The window reads the engine's list of swept pairs out of its scratch words: at the places the
/// engine puts them.
#[test]
fn the_engine_s_swept_pairs_are_where_the_window_reads_them() {
    let shader = include_str!("../../stress-gpu/shaders/strike_window.slangh");
    for (name, value) in [("ENGINE_PAIR_COUNT", engine_schema::CCD_PAIR_COUNT), ("ENGINE_PAIR_BASE", engine_schema::CCD_PAIR_BASE), ("ENGINE_PAIR_CAP", engine_schema::CCD_PAIR_CAP)] {
        assert!(shader.contains(&format!("static const uint {name} = {value}u;")), "{name} is {value} in engine-schema");
    }
}

/// The shader's sizes are the host's.
#[test]
fn the_shader_and_the_host_agree_on_the_tiles() {
    let shader = include_str!("../../stress-gpu/shaders/strike_tiles.slangh");
    for (name, value) in [("SW_LANES", fr::SW_LANES), ("SW_TILE", fr::SW_TILE), ("SW_TILES", fr::SW_TILES), ("SW_T", fr::SW_T), ("SW_TILES_MOST", fr::WINDOW_PIECES.div_ceil(fr::SW_TILE).next_multiple_of(32)), ("SW_LAUNCHES", stress_layout::plan::WINDOW_LAUNCHES)] {
        assert!(shader.contains(&format!("static const uint {name} = {value};")), "{name} is {value} in stress-layout");
    }
}

/// WebGPU allows a kernel 10 storage buffers; Chrome refuses one with more.
#[test]
fn every_window_kernel_fits_webgpu() {
    let shader = [include_str!("../../stress-gpu/shaders/strike_window.slangh"), include_str!("../../stress-gpu/shaders/strike_tiles.slangh")].concat();
    let entries: Vec<&str> = shader.lines().filter_map(|l| l.strip_prefix("void fr_sw_")).map(|l| l.split('(').next().unwrap()).collect();
    assert!(entries.len() > 15, "the window's kernels: {entries:?}");
    for entry in entries {
        let n = stress_gpu::reflection::entry_storage("fracture", &format!("fr_sw_{entry}")).expect("a kernel of the fracture's module");
        assert!(n <= 10, "fr_sw_{entry} binds {n} storage buffers");
    }
}
