//! strike_demand's twin of the plug through the member and the striker's in-step outcome
//! (stress-ref `strike_plug`; engine/stress-oracle/findings/strike-plug-and-passage.md).

use stress_ref::bond::Local6;
use stress_ref::capability::PulseModel;
use stress_ref::load_path::{Dof, Network};
use stress_ref::material::Material;
use stress_ref::math::Vec3;
use stress_ref::strike_plug::{exchange, fracture_energy, hertz_contact_radius, in_cylinder, line_near, near_radius, Exchange};
use stress_ref::structure::ChunkData;
use stress_ref::world::World;

pub struct PlugInput<'a> {
    pub net: &'a Network,
    pub w: &'a World,
    pub s: usize,
    pub k: usize,
    pub contact: Vec3,
    /// The striker's path and the contact normal into the member (the structure's frame).
    pub us: Vec3,
    pub un: Vec3,
    pub depth_n: f64,
    pub dlf: f64,
    pub x0: &'a [Dof],
    pub x_cg: &'a [Dof],
    pub m_eff: f64,
    pub radius: f64,
    pub e_star: f64,
    pub speed: f64,
    pub anchored: bool,
    pub shot_mass: f64,
    pub chunk_boxes: &'a [ChunkData],
    pub target: &'a Material,
    pub stiffness_scale: f64,
    pub pm_modulus: f64,
    pub depth_path: f64,
}

/// One near field's verdict and what it frees.
pub struct PlugVerdict {
    pub label: &'static str,
    pub near: Vec<bool>,
    pub broken: Vec<bool>,
    pub freed: Vec<bool>,
}

pub struct PlugTwin {
    pub contact_radius: f64,
    pub crossed: Vec<bool>,
    pub verdicts: Vec<PlugVerdict>,
}

/// Union-find over the intact bonds: each chunk's piece.
fn pieces(n: usize, net: &Network, broken: &[bool]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (i, b) in net.bonds.iter().enumerate() {
        if !broken[i] {
            let (ra, rb) = (find(&mut parent, b.a), find(&mut parent, b.b));
            if ra != rb {
                parent[ra] = rb;
            }
        }
    }
    (0..n).map(|x| find(&mut parent, x)).collect()
}

/// The chunks no longer joined to the structure's main piece (a support's, or for a free
/// structure the heaviest).
fn freed_of(net: &Network, piece: &[usize], anchored: bool) -> Vec<bool> {
    let n = net.chunks.len();
    if anchored {
        let held: std::collections::HashSet<usize> = (0..n).filter(|&c| net.chunks[c].support).map(|c| piece[c]).collect();
        (0..n).map(|c| !held.contains(&piece[c])).collect()
    } else {
        let mut mass = std::collections::HashMap::new();
        for c in 0..n {
            *mass.entry(piece[c]).or_insert(0.0) += net.chunks[c].mass;
        }
        let main = mass.iter().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|x| *x.0).unwrap_or(0);
        (0..n).map(|c| piece[c] != main).collect()
    }
}

/// Whether a sphere of radius `r` whose centre runs from `a` along `d` for `length` overlaps
/// the chunk's box by more than a part in 10^4 of `r^2` (fracture.slang `il_crossed`), here
/// by sampling the segment at a millimetre.
fn crossed(c: &ChunkData, a: Vec3, d: Vec3, length: f64, r: f64) -> bool {
    let steps = (length / 1e-3).ceil().max(1.0) as usize;
    let h = c.half_extents;
    (0..=steps).any(|i| {
        let q = a + d * (length * i as f64 / steps as f64);
        let l = c.rotation.transpose() * (q - c.center);
        let e = Vec3::new((l.x.abs() - h.x).max(0.0), (l.y.abs() - h.y).max(0.0), (l.z.abs() - h.z).max(0.0));
        e.norm2() < 0.9998 * r * r
    })
}

pub fn plug_twin(p: &PlugInput) -> PlugTwin {
    let net = p.net;
    let n = net.chunks.len();
    let nb = net.bonds.len();
    let bond = |i: usize| &p.w.solver.bonds[p.s][i];
    let a = hertz_contact_radius(p.m_eff, p.radius, p.e_star, p.speed);
    // The force each bond's verdict takes: the standing state plus the increment, scaled
    // by the dynamic factor in the far field.
    let q_of = |i: usize, near: bool| -> Local6 { net.force(i, p.x0).add(&net.force(i, p.x_cg).scale(if near { 1.0 } else { p.dlf })) };
    let verdict = |label: &'static str, near: Vec<bool>| -> PlugVerdict {
        let broken: Vec<bool> = (0..nb).map(|i| { let b = bond(i); stress_ref::strike_verdict::breaks(PulseModel::Pulse, near[i], p.dlf, &b.strength, &b.geometry, &b.stiffness, b.weibull, &net.force(i, p.x0), &net.force(i, p.x_cg)) }).collect();
        let piece = pieces(n, net, &broken);
        let freed = freed_of(net, &piece, p.anchored);
        PlugVerdict { label, near, broken, freed }
    };
    let cen = |i: usize| net.bonds[i].centroid;
    let mut verdicts = vec![
        // pulse as built: the sphere of the depth along the path.
        verdict("pulse (path's depth sphere)", (0..nb).map(|i| (cen(i) - p.contact).norm() <= p.depth_path).collect()),
        // pulse with the depth along the normal.
        verdict("pulse (normal's depth sphere)", (0..nb).map(|i| (cen(i) - p.contact).norm() <= p.depth_n).collect()),
        // The rule: the cylinder of radius H + a along the normal, joined with the sphere.
        verdict("line H + a (PulseLine)", (0..nb).map(|i| line_near(cen(i), p.contact, p.un, p.depth_n, a)).collect()),
    ];
    // Sensitivity (not the rule): the cylinder's radius the striker's, and H alone.
    for (label, r) in [("line r_striker", p.radius), ("line H", p.depth_n), ("line H + r_striker", p.depth_n + p.radius)] {
        verdicts.push(verdict(label, (0..nb).map(|i| (cen(i) - p.contact).norm() <= p.depth_n || in_cylinder(cen(i), p.contact, p.un, p.depth_n, r)).collect()));
    }
    // The chunks the striker crosses pushing through the member along the normal: from
    // touching (its centre `r` before the contact) through the depth and its own diameter.
    let crossed: Vec<bool> = (0..n).map(|c| c == p.k || crossed(&p.chunk_boxes[c], p.contact - p.un * p.radius, p.un, p.depth_n + 2.0 * p.radius, p.radius)).collect();
    let closing = p.speed * p.us.dot(p.un).max(0.0);
    println!("plug twin: depth along the normal {:.3} m, Hertz contact radius {a:.4} m, near radius H + a {:.4} m; striker {:.2} kg closing {closing:.2} m/s along the normal; crossed chunks {}", p.depth_n, near_radius(p.depth_n, a), p.shot_mass, crossed.iter().filter(|&&c| c).count());
    for v in &verdicts {
        let piece = pieces(n, net, &v.broken);
        let work: f64 = (0..nb).filter(|&i| v.broken[i]).map(|i| { let b = bond(i); fracture_energy(&b.strength, &b.geometry, &b.stiffness, &q_of(i, v.near[i]), b.weibull, !v.near[i]) }).sum();
        // The pieces in the striker's path: every piece holding a crossed chunk.
        let path_pieces: std::collections::HashSet<usize> = (0..n).filter(|&c| crossed[c]).map(|c| piece[c]).collect();
        let blocked = (0..n).any(|c| crossed[c] && !v.freed[c]);
        let path_mass: f64 = (0..n).filter(|&c| path_pieces.contains(&piece[c]) && v.freed[c]).map(|c| net.chunks[c].mass).sum();
        let cyl_mass: f64 = (0..n).filter(|&c| v.freed[c] && in_cylinder(net.chunks[c].centre, p.contact, p.un, p.depth_n, near_radius(p.depth_n, a))).map(|c| net.chunks[c].mass).sum();
        let freed_mass: f64 = (0..n).filter(|&c| v.freed[c]).map(|c| net.chunks[c].mass).sum();
        // PulsePlug's rule (the GPU's): the plug is the pieces lying wholly within the
        // cylinder (by their chunks' centres) and holding no support; the striker leaves with
        // all of them when its own chunk is in one and no chunk its path crosses is held
        // elsewhere.
        let rad = near_radius(p.depth_n, a);
        let mut outside = std::collections::HashSet::new();
        for c in 0..n {
            if net.chunks[c].support || !in_cylinder(net.chunks[c].centre, p.contact, p.un, p.depth_n, rad) {
                outside.insert(piece[c]);
            }
        }
        let plug_piece = |c: usize| !outside.contains(&piece[c]);
        let plug_mass: f64 = (0..n).filter(|&c| plug_piece(c)).map(|c| net.chunks[c].mass).sum();
        let plug_chunks = (0..n).filter(|&c| plug_piece(c)).count();
        let goes = plug_piece(p.k) && (0..n).all(|c| !crossed[c] || plug_piece(c));
        let e_rule = exchange(p.shot_mass, closing, plug_mass, work);
        println!("plug rule {:24}: plug {plug_chunks} chunks, {plug_mass:.1} kg; {}", v.label, if goes { format!("goes: out {:.2} m/s, the plug's pieces at it; the structure takes {:.1} N s; KE {:.0} -> {:.0} J", e_rule.out, e_rule.structure_impulse, e_rule.kinetic_before, e_rule.kinetic_after) } else { "no exchange (the striker's chunk or its path is held)".to_string() });
        let e_path = exchange(p.shot_mass, closing, path_mass, work);
        let e_cyl = exchange(p.shot_mass, closing, cyl_mass, work);
        let pr = |e: &Exchange| format!("out {:.2} m/s (after the work {:.2}), structure takes {:.1} N s, KE {:.0} -> {:.0} J (meeting {:.0} J)", e.out, e.after_work, e.structure_impulse, e.kinetic_before, e.kinetic_after, e.meeting_loss);
        println!(
            "plug {:30}: breaks {:5}, freed {:4} chunks ({freed_mass:.1} kg), fracture work {work:.1} J; path {}: {path_mass:.1} kg in {} pieces -> {}; cylinder's freed {cyl_mass:.1} kg -> {}",
            v.label,
            v.broken.iter().filter(|&&b| b).count(),
            v.freed.iter().filter(|&&f| f).count(),
            if blocked { "BLOCKED (a crossed chunk still held)" } else { "clear" },
            path_pieces.len(),
            if blocked { "stops".to_string() } else { pr(&e_path) },
            pr(&e_cyl)
        );
    }
    // impact_local on the same strike (its thickness: the member's depth along the path
    // through a plane member, the normal's depth over the obliquity).
    let cm = p.target;
    let t = stress_ref::impact_local::Target { density: cm.density, youngs_modulus: cm.youngs_modulus * p.stiffness_scale, poisson_ratio: cm.poisson_ratio, tensile: cm.tensile_strength, compressive: cm.compressive_strength, shear: cm.shear_cap.map_or(cm.cohesion, |c| c.min(cm.cohesion)), dif: cm.dif };
    let thick = p.depth_n / p.us.dot(p.un).max(0.1);
    let il = stress_ref::impact_local::strike(&stress_ref::impact_local::Impact { mass: p.shot_mass, reduced_mass: p.m_eff, radius: p.radius, shot_modulus: p.pm_modulus, speed: p.speed, thickness: thick }, &t);
    println!(
        "impact_local: thickness {thick:.3} m; {}; ballistic limit {:.1} m/s ({:.0} J), plug {:.1} kg, residual (Recht-Ipson) {:.2} m/s; fracture work {:.1} m/s off",
        if il.perforate { "perforate" } else if il.spall { "spall" } else if il.crater { "crater" } else if il.damage { "damage" } else { "none" },
        il.ballistic_speed,
        il.ballistic_energy,
        il.plug_mass,
        il.residual_speed,
        p.speed - (p.speed * p.speed - 2.0 * il.ballistic_energy / p.m_eff).max(0.0).sqrt()
    );
    PlugTwin { contact_radius: a, crossed, verdicts }
}
