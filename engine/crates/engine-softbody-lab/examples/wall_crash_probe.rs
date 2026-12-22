//! The lab's offset-wall crash on the CPU reference, measured a World frame at a time
//! (1/60 s): how deep the nodes and the drawn paint go into the wall, and how far the
//! page's drawing between World steps is from the state it stands for.
//!
//! ```bash
//! cargo run --release -p engine-softbody-lab --example wall_crash_probe [-- design]
//! ```
//! The car is the Vehicle Kit midsize sedan, surface contact
//! on, edge contact and continuous contact on (`PROBE_CONTINUOUS=0` turns those two off),
//! `PROBE_KMH` (56) into a rigid wall over `PROBE_OVERLAP` (0.4) of its width from the
//! left (+x), `PROBE_WALL=1` for the page's `wallContact` (off),
//! `PROBE_PROXY=1` for the wall as a fixed World body (a static box otherwise),
//! `PROBE_CONTACT=vel|strict` for the acceptance runs' contact (position contact otherwise),
//! `DAT_ENERGY=1` for contact's work step by step; the lab's preset (`vehicle_lab::Lab::restart`, `"offset"`): its face 1 m
//! ahead of the nose. The wall is the solver's static box here (the World's is a fixed
//! body; the same face).
//!
//! Per frame: the deepest node and paint vertex behind the wall's face (true state), and
//! two ways to draw the frame halfway to the next World step (the page in slow motion
//! draws ~16 frames a step at ×1/16), each against the true state there:
//! - **extrapolated** (the page's `lead`): each node at `p + v · lead`;
//! - **interpolated**: each node halfway between the two World steps' states.
//!
//! Then the crash's energy: kinetic before, after, the beams' stored energy, what the
//! contact response removed, and the rebound (restitution).
mod stock;
use engine_softbody::explicit_beams::{ExplicitBeams, StaticBox, NODE_NO_GROUND};
use engine_softbody::explicit_rigid::{ProxyGeom, ProxySet, ProxyShape, RigidProxy};
use engine_softbody::explicit_contact::{elastic_energy, ExplicitBeamsWorld};

use engine_softbody_authoring::authoring::skin::deform;
use engine_softbody_authoring::vehicle_compare::settings;
use glam::{Quat, Vec3};

fn env(k: &str, d: f32) -> f32 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The deepest any colliding panel's surface was in the wall at a step's end, by the nearest
/// way out past its face, back, side or top: the wall's edge can cut a panel no node of which is in.
#[derive(Default)]
struct Panels {
    deepest: (f32, [u32; 3], u32),
    /// Panel-steps over 1 mm.
    over: u32,
}

impl Panels {
    fn note(&mut self, s: &ExplicitBeams, [x0, top, face, back]: [f32; 4], step: u32) {
        const N: u32 = 16;
        for (t, tri) in s.triangles.iter().enumerate() {
            let k = tri.nodes;
            if s.tri_dead.get(t) == Some(&true) || s.tri_anti_only(t) || k.iter().any(|&i| s.nodes[i as usize].has(NODE_NO_GROUND)) {
                continue;
            }
            let [a, b, c] = k.map(|i| s.nodes[i as usize].pos + s.origin);
            if a.z.max(b.z).max(c.z) <= face || a.x.max(b.x).max(c.x) <= x0 {
                continue;
            }
            let mut deep = 0f32;
            for i in 0..=N {
                for j in 0..=N - i {
                    let p = a + (b - a) * (i as f32 / N as f32) + (c - a) * (j as f32 / N as f32);
                    deep = deep.max((p.z - face).min(back - p.z).min(p.x - x0).min(top - p.y));
                }
            }
            self.over += u32::from(deep > 1e-3);
            if deep > self.deepest.0 {
                self.deepest = (deep, k, step);
            }
        }
    }
}

/// Each step's contact work (`DatStats::contact_work`, `DAT_ENERGY=1`), and the kinetic
/// energy change of holding nodes at the wall and of the car's own surfaces (J).
#[derive(Default)]
struct Ledger {
    steps: Vec<(f64, f64, f64, u32)>,
    work: f64,
}

impl Ledger {
    fn note(&mut self, w: &ExplicitBeamsWorld, step: u32) {
        if let Some(d) = &w.continuous {
            let all = d.total.contact_work;
            self.steps.push((all - self.work, d.last.wall_ke, d.last.ccd.ke - d.last.wall_ke, step));
            self.work = all;
        }
    }

    fn print(mut self) {
        let sum = |f: fn(&(f64, f64, f64, u32)) -> f64| self.steps.iter().map(f).sum::<f64>() * 1e-3;
        println!(
            "LEDGER work done by contact {:.2} kJ (gained in some steps {:.3} kJ); kinetic: at the wall {:.2} kJ, own surfaces {:.2} kJ",
            sum(|l| l.0), sum(|l| l.0.max(0.0)), sum(|l| l.1), sum(|l| l.2)
        );
        self.steps.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let Some(l) = self.steps.last().filter(|l| l.0 > 0.0) {
            println!("LEDGER largest gain {:.4} J at step {}", l.0, l.3);
        }
        for l in self.steps.iter().take(4) {
            println!("LEDGER step {}: work {:.0} J, wall {:.0} J, own surfaces {:.0} J", l.3, l.0, l.1, l.2);
        }
    }
}

fn main() -> Result<(), String> {
    let design = std::env::args().nth(1).unwrap_or_else(|| "kit_midsize".into());
    let l = stock::load(&design)?;
    let desc = l.desc.clone();
    let (probe, _) = ExplicitBeams::from_desc_jbeam_raycast(&desc, Vec3::ZERO, Vec3::ZERO, settings())?;
    let vis = stock::visual(&l,&desc,&probe)?;

    let kmh = env("PROBE_KMH", 56.0);
    let overlap = env("PROBE_OVERLAP", 0.4);
    let continuous = std::env::var("PROBE_CONTINUOUS").map_or(true, |v| v != "0");
    let low = desc.nodes.iter().map(|n| n.position[1]).fold(f32::MAX, f32::min);
    let low = desc.wheels.iter().fold(low, |m, w| {
        let y = |i: u32| desc.nodes[i as usize].position[1];
        m.min(0.5 * (y(w.node1) + y(w.node2)) - w.radius)
    });
    let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(
        &desc,
        Vec3::Y * (0.02 - low),
        Vec3::Z * (kmh / 3.6),
        settings(),
    )?;
    s.surface_contact = true;
    s.edge_contact = continuous;
    // The page's `wallContact` (vehicle_lab setup.rs).
    let wall = std::env::var("PROBE_WALL").is_ok_and(|v| v == "1");
    (s.weighted_split, s.static_guard, s.budgeted_shift) = (wall, wall, wall);
    s.finish();
    let (mut lo, mut hi) = (Vec3::MAX, Vec3::MIN);
    for n in &s.nodes {
        lo = lo.min(n.pos + s.origin);
        hi = hi.max(n.pos + s.origin);
    }
    let wide = hi.x - lo.x;
    let (x0, x1) = (hi.x - overlap * wide, hi.x + 4.0);
    let face = hi.z + 1.0;
    let half = Vec3::new(0.5 * (x1 - x0), 1.25, 0.5);
    let centre = Vec3::new(0.5 * (x0 + x1), half.y, face + half.z);
    // `PROBE_PROXY=1`: the wall as the page has it, a fixed World body the car meets
    // through its rigid proxies, not one of its own static boxes.
    if std::env::var("PROBE_PROXY").is_ok_and(|v| v == "1") {
        let mut set = ProxySet::default();
        set.bodies.push(RigidProxy { body: 0, pos: centre, rot: Quat::IDENTITY, vel: Vec3::ZERO, ang_vel: Vec3::ZERO, inv_mass: 0.0, inv_inertia: Vec3::ZERO, share: 1.0, count: 0 });
        set.shapes.push(ProxyShape::new(0, Vec3::ZERO, Quat::IDENTITY, ProxyGeom::Box { half }, 0, None));
        set.begin_window();
        s.rigid = Some(Box::new(set));
    } else {
        s.boxes.push(StaticBox::centered(centre, half));
    }
    let mut w = ExplicitBeamsWorld::new(vec![s]);
    if continuous {
        // `PROBE_CONTACT=vel` or `strict`: the acceptance runs' velocity contact, or that with
        // deformation required. Unset: position contact, as the lab page has it.
        let mut dat = engine_softbody::explicit_contact::Dat::new(0.08, 0.85);
        let how = std::env::var("PROBE_CONTACT").unwrap_or_default();
        dat.velocity |= how == "vel" || how == "strict";
        dat.require_deformable = how == "strict";
        w.continuous = Some(dat);
    }
    // Depth behind the wall's face of a point in its footprint (0 outside it).
    let depth = |p: Vec3| -> f32 {
        if p.x > x0 && p.x < x1 && p.y < 2.0 * half.y && p.z > face && p.z < face + 2.0 * half.z {
            p.z - face
        } else {
            0.0
        }
    };
    let mass: f32 = w.vehicles[0].nodes.iter().map(|n| n.mass).sum();
    let com_v = |s: &ExplicitBeams| s.nodes.iter().map(|n| n.vel * n.mass).sum::<Vec3>() / mass;
    let ke = |s: &ExplicitBeams| s.nodes.iter().map(|n| 0.5 * n.mass as f64 * n.vel.length_squared() as f64).sum::<f64>();
    // World positions (the origin rebases during the run; skinning commutes with a translation).
    let pos = |s: &ExplicitBeams| s.nodes.iter().map(|n| n.pos + s.origin).collect::<Vec<Vec3>>();
    let paint_at = |nodes: &[Vec3]| deform(&vis, nodes).0;
    let max_err = |a: &[Vec3], b: &[Vec3]| -> (f32, f32) {
        let mut d: Vec<f32> = a.iter().zip(b).map(|(x, y)| x.distance(*y)).collect();
        d.sort_by(f32::total_cmp);
        (d[d.len() - 1], d[d.len() * 99 / 100])
    };
    // How far each paint vertex is from its nearest node (the overlay's "paint far from its
    // nodes"), at rest and at the end.
    let nearest = |nodes: &[Vec3]| -> Vec<f32> {
        paint_at(nodes).iter().map(|q| nodes.iter().map(|n| n.distance_squared(*q)).fold(f32::MAX, f32::min).sqrt()).collect()
    };
    let near0 = nearest(&pos(&w.vehicles[0]));
    let frames = env("PROBE_FRAMES", 60.0) as usize;
    let (per, half_per) = (33usize, 16usize);
    let ke0 = ke(&w.vehicles[0]);
    let u0 = elastic_energy(&w.vehicles[0]);
    let v0 = com_v(&w.vehicles[0]).z;
    println!(
        "{design}: {} nodes, {:.0} kg, {kmh} km/h, overlap {overlap}, continuous {continuous}; {} paint vertices",
        w.vehicles[0].nodes.len(), mass, vis.positions.len()
    );
    println!("frame   t ms  com vz | node in  paint in | extrapolated mid-frame: node max/p99, paint max/p99, paint in | interpolated: node max/p99, paint max/p99, paint in  (mm)");
    // Every step, not only the frame's end: the first node inside and the deepest one, of
    // the nodes that collide [0] and of the panels' stiffening nodes, which meet nothing [1].
    let (mut first, mut deepest) = ([None; 2], [(0f32, 0usize, 0u32); 2]);
    let mut watch = |s: &ExplicitBeams, step: u32| {
        for (i, n) in s.nodes.iter().enumerate() {
            let p = n.pos + s.origin;
            // (By the nearest way out: a node at the wall's side is not deep behind its face.)
            let (d, k) = (depth(p).min(p.x - x0).min(2.0 * half.y - p.y), usize::from(n.has(NODE_NO_GROUND)));
            if d > 0.0 && first[k].is_none() {
                first[k] = Some((step, i, d));
            }
            if d > deepest[k].0 {
                deepest[k] = (d, i, step);
            }
        }
    };
    let (mut ledger, mut panels) = (Ledger::default(), Panels::default());
    let mut step = 0;
    let (mut worst_x, mut worst_i, mut worst_xin, mut worst_iin, mut worst_node, mut worst_paint) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
    for k in 0..frames {
        let s = &w.vehicles[0];
        let (p0, vel0): (Vec<Vec3>, Vec<Vec3>) = (pos(s), s.nodes.iter().map(|n| n.vel).collect());
        let node_in = p0.iter().map(|p| depth(*p)).fold(0.0, f32::max);
        let paint0 = paint_at(&p0);
        let paint_in = paint0.iter().map(|p| depth(*p)).fold(0.0, f32::max);
        let vz = com_v(s).z;
        for _ in 0..half_per {
            w.step();
            step += 1;
            watch(&w.vehicles[0], step);
            ledger.note(&w, step);
            panels.note(&w.vehicles[0], [x0, 2.0 * half.y, face, face + 2.0 * half.z], step);
        }
        let pm = pos(&w.vehicles[0]);
        for _ in half_per..per {
            w.step();
            step += 1;
            watch(&w.vehicles[0], step);
            ledger.note(&w, step);
            panels.note(&w.vehicles[0], [x0, 2.0 * half.y, face, face + 2.0 * half.z], step);
        }
        let p1 = pos(&w.vehicles[0]);
        let lead = half_per as f32 * 0.0005;
        let px: Vec<Vec3> = p0.iter().zip(&vel0).map(|(p, v)| *p + *v * lead).collect();
        let a = half_per as f32 / per as f32;
        let pi: Vec<Vec3> = p0.iter().zip(&p1).map(|(p, q)| p.lerp(*q, a)).collect();
        let paint_m = paint_at(&pm);
        let (paint_x, paint_i) = (paint_at(&px), paint_at(&pi));
        let (nx, nx99) = max_err(&px, &pm);
        let (ni, ni99) = max_err(&pi, &pm);
        let (cx, cx99) = max_err(&paint_x, &paint_m);
        let (ci, ci99) = max_err(&paint_i, &paint_m);
        let xin = paint_x.iter().map(|p| depth(*p)).fold(0.0, f32::max);
        let iin = paint_i.iter().map(|p| depth(*p)).fold(0.0, f32::max);
        worst_x = worst_x.max(cx);
        worst_i = worst_i.max(ci);
        worst_xin = worst_xin.max(xin);
        worst_iin = worst_iin.max(iin);
        worst_node = worst_node.max(node_in);
        worst_paint = worst_paint.max(paint_in);
        let mm = |x: f32| x * 1e3;
        println!(
            "{k:>5} {:>6.1} {vz:>7.2} | {:>7.1} {:>8.1} | {:>6.1}/{:<6.1} {:>6.1}/{:<6.1} {:>7.1} | {:>6.1}/{:<6.1} {:>6.1}/{:<6.1} {:>7.1}",
            k as f32 * per as f32 * 0.5,
            mm(node_in), mm(paint_in), mm(nx), mm(nx99), mm(cx), mm(cx99), mm(xin), mm(ni), mm(ni99), mm(ci), mm(ci99), mm(iin)
        );
    }
    let name = |i: usize| desc.nodes.get(i).map_or("?", |n| n.name.as_str());
    for (k, kind) in ["colliding", "stiffening"].into_iter().enumerate() {
        match first[k] {
            Some((at, i, d)) => {
                let (deep, j, when) = deepest[k];
                println!("ENTRY {kind} node {i} {} at step {at}, {:.4} mm; deepest {j} {} at step {when}, {:.3} mm", name(i), d * 1e3, name(j), deep * 1e3);
            }
            None => println!("ENTRY no {kind} node in {step} steps"),
        }
    }
    let near1 = nearest(&pos(&w.vehicles[0]));
    let mut grow: Vec<f32> = near0.iter().zip(&near1).map(|(a, b)| b - a).collect();
    grow.sort_by(f32::total_cmp);
    let mut n0 = near0.clone();
    n0.sort_by(f32::total_cmp);
    let mut n1 = near1.clone();
    n1.sort_by(f32::total_cmp);
    let q = |v: &[f32], f: f32| v[((v.len() - 1) as f32 * f) as usize] * 1e3;
    println!(
        "PAINT to nearest node (mm): at rest p50 {:.0} p99 {:.0} max {:.0}; at the end p50 {:.0} p99 {:.0} max {:.0}; growth p99 {:.0} max {:.0}",
        q(&n0, 0.5), q(&n0, 0.99), q(&n0, 1.0), q(&n1, 0.5), q(&n1, 0.99), q(&n1, 1.0), q(&grow, 0.99), q(&grow, 1.0)
    );
    let s = &w.vehicles[0];
    let (ke1, u1) = (ke(s), elastic_energy(s));
    let v1 = com_v(s).z;
    let removed = w.continuous.as_ref().map_or(0.0, |d| -d.total.ccd.ke);
    let broken = s.beams.iter().filter(|b| b.broken).count();
    let bent = s.beams.iter().filter(|b| !b.broken && (b.rest - b.rest0).abs() > 1e-3).count();
    println!(
        "WORST true: node {:.1} mm, paint {:.1} mm into the wall; mid-frame drawing error (paint max): extrapolated {:.1} mm (paint {:.1} mm in), interpolated {:.1} mm (paint {:.1} mm in)",
        worst_node * 1e3, worst_paint * 1e3, worst_x * 1e3, worst_xin * 1e3, worst_i * 1e3, worst_iin * 1e3
    );
    println!(
        "ENERGY kinetic {:.1} -> {:.1} kJ, stored in beams {:.1} -> {:.1} kJ, contact response removed {:.2} kJ ({:.2} % of the kinetic before); com vz {v0:.2} -> {v1:.2} m/s (restitution {:.3}); beams broken {broken}, bent {bent}",
        ke0 * 1e-3, ke1 * 1e-3, u0 * 1e-3, u1 * 1e-3, removed * 1e-3, 100.0 * removed / ke0, -v1 / v0
    );
    ledger.print();
    println!("ENTRY panel surfaces: deepest {:.4} mm, {:?} at step {}; {} panel-steps over 1 mm", panels.deepest.0 * 1e3, panels.deepest.1, panels.deepest.2, panels.over);
    Ok(())
}
