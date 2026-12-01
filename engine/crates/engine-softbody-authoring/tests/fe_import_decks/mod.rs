//! Synthetic decks for the converter's tests: the committed box car summary
//! (`tests/data/fe_import/box_car/`) with parts, joins, bumpers or a meshed bumper beam added.
//! No real model's data.
#![allow(dead_code)]

use engine_softbody_authoring::authoring::fe_import::summary::Summary;
use std::path::PathBuf;
use std::sync::OnceLock;

pub fn summary() -> &'static Summary {
    static S: OnceLock<Summary> = OnceLock::new();
    S.get_or_init(|| Summary::load(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/fe_import/box_car")).unwrap())
}

/// The box car's summary with parts added (each a line of nodes from `lo` to `hi`, its mass
/// spread on them, a metal shell like the rails) and joins added: synthetic layouts for the
/// classification's rules (no real model's data).
pub fn with_parts(add: &[(i64, &str, f64, [f64; 3], [f64; 3])], joins: &[(i64, i64, &str, [f64; 3])]) -> Summary {
    add_parts(summary(), add, joins)
}

/// [`with_parts`] onto any summary.
pub fn add_parts(base: &Summary, add: &[(i64, &str, f64, [f64; 3], [f64; 3])], joins: &[(i64, i64, &str, [f64; 3])]) -> Summary {
    let mut model = base.model.clone();
    let mut nodes = base.nodes.clone();
    let proto = model.parts[base.part_index[&101]].clone();
    for &(id, name, kg, lo, hi) in add {
        let mut p = proto.clone();
        let n = 12;
        p.id = id;
        p.name = name.into();
        p.mass_kg = kg;
        p.added_mass_kg = 0.0;
        p.node_start = nodes.len();
        p.node_count = n;
        p.tri_start = base.tris.len();
        p.tri_count = 0;
        p.box_lo_m = Some(lo);
        p.box_hi_m = Some(hi);
        p.centroid_m = Some([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (lo[2] + hi[2])]);
        p.area_m2 = None;
        for k in 0..n {
            let t = k as f64 / (n - 1) as f64;
            nodes.push([(lo[0] + t * (hi[0] - lo[0])) as f32, (lo[1] + t * (hi[1] - lo[1])) as f32, (lo[2] + t * (hi[2] - lo[2])) as f32, (kg / n as f64) as f32]);
        }
        model.mass.total_kg += nodes[p.node_start..].iter().map(|x| x[3] as f64).sum::<f64>();
        model.parts.push(p);
    }
    for &(a, b, kind, at) in joins {
        let mut j = model.joins[0].clone();
        (j.a, j.b, j.kind, j.count, j.points_m, j.joint) = (a, b, kind.into(), 1, vec![at], None);
        model.joins.push(j);
    }
    let mut s = Summary::new(model, nodes, base.tris.clone()).unwrap();
    s.welds = base.welds.clone();
    s
}

/// The box car with a bumper at each end, each a steel beam bolted to the rails and a plastic
/// cover ahead of (behind) it, a foam absorber between the two joined to the beam only, and a
/// tow-hook bracket behind (ahead of) the beam joined to it: parts by kind and material set
/// here (no real model's data).
pub fn with_bumpers() -> Summary {
    let s = with_parts(
        &[
            (9401, "front bumper beam", 6.0, [-0.60, 0.30, 1.00], [0.60, 0.36, 1.00]),
            (9402, "front bumper cover", 4.0, [-0.80, 0.20, 1.10], [0.80, 0.50, 1.10]),
            (9403, "front foam absorber", 1.5, [-0.55, 0.33, 1.01], [0.55, 0.33, 1.06]),
            (9404, "front tow hook bracket", 0.5, [-0.10, 0.31, 0.93], [0.10, 0.31, 0.97]),
            (9411, "rear bumper beam", 6.0, [-0.60, 0.30, -3.65], [0.60, 0.36, -3.65]),
            (9412, "rear bumper cover", 4.0, [-0.80, 0.20, -3.75], [0.80, 0.50, -3.75]),
            (9413, "rear foam absorber", 1.5, [-0.55, 0.33, -3.66], [0.55, 0.33, -3.71]),
            (9414, "rear tow hook bracket", 0.5, [-0.10, 0.31, -3.58], [0.10, 0.31, -3.62]),
        ],
        &[
            (9401, 101, "rigid_body", [0.45, 0.31, 0.95]),
            (9401, 102, "rigid_body", [-0.45, 0.31, 0.95]),
            (9402, 9401, "rigid_body", [0.0, 0.33, 1.05]),
            (9403, 9401, "tied_contact", [0.0, 0.33, 1.01]),
            (9404, 9401, "rigid_body", [0.0, 0.31, 0.97]),
            (9411, 103, "rigid_body", [0.55, 0.31, -3.60]),
            (9411, 104, "rigid_body", [-0.55, 0.31, -3.60]),
            (9412, 9411, "rigid_body", [0.0, 0.33, -3.70]),
            (9413, 9411, "tied_contact", [0.0, 0.33, -3.66]),
            (9414, 9411, "rigid_body", [0.0, 0.31, -3.62]),
        ],
    );
    let mut model = s.model.clone();
    for p in model.parts.iter_mut() {
        if p.name.ends_with("bumper cover") {
            // a plastic sheet (polypropylene): not a metal shell, so a cover
            let mut m = p.mat();
            (m.model, m.density, m.e_pa, m.yield_pa, m.flow_pa) = ("PIECEWISE_LINEAR_PLASTICITY".into(), Some(950.0), Some(1.5e9), Some(2.0e7), None);
            p.material = Some(m);
            p.thickness_m = Some(0.003);
        }
        if p.name.ends_with("foam absorber") {
            p.kind = "solid".into();
            let mut m = p.mat();
            (m.model, m.density, m.e_pa, m.yield_pa, m.flow_pa) = ("LOW_DENSITY_FOAM".into(), Some(30.0), Some(1e7), None, None);
            p.material = Some(m);
        }
    }
    let mut out = Summary::new(model, s.nodes.clone(), s.tris.clone()).unwrap();
    out.welds = s.welds.clone();
    out
}

/// The box car with a meshed front bumper beam: a closed box tube across the car (x -0.6 to
/// 0.6), its rear wall at z 0.95 and its front wall at z 1.05 (10 cm of depth), 0.12 m tall,
/// bolted to the rails' ends at its rear wall; nodes every 2 cm along it and 2.4 cm around it.
pub fn with_meshed_beam() -> Summary {
    with_meshed_beam_deep(0.10)
}

/// [`with_meshed_beam`] with the tube `depth` m deep (its front wall at z 0.95 + depth): past
/// `bumper::BEAM_DEPTH_MOST` it is a beam and a radiator support in one group.
pub fn with_meshed_beam_deep(depth: f64) -> Summary {
    let base = with_parts(&[], &[]);
    let mut model = base.model.clone();
    let (mut nodes, mut tris) = (base.nodes.clone(), base.tris.clone());
    let mut p = model.parts[base.part_index[&101]].clone();
    let ring: Vec<[f64; 2]> = {
        let c = [[0.28, 0.95], [0.40, 0.95], [0.40, 0.95 + depth], [0.28, 0.95 + depth]];
        (0..4).flat_map(|k| (0..5).map(move |j| (k, j))).map(|(k, j)| {
            let (a, b, t) = (c[k], c[(k + 1) % 4], j as f64 / 5.0);
            [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
        }).collect()
    };
    let (nx, nr, kg) = (61usize, ring.len(), 6.0);
    p.id = 9501;
    p.name = "front bumper beam".into();
    p.mass_kg = kg;
    p.added_mass_kg = 0.0;
    p.node_start = nodes.len();
    p.node_count = nx * nr;
    p.tri_start = tris.len();
    for i in 0..nx {
        for q in &ring {
            nodes.push([(-0.6 + 0.02 * i as f64) as f32, q[0] as f32, q[1] as f32, (kg / (nx * nr) as f64) as f32]);
        }
    }
    for i in 0..nx - 1 {
        for j in 0..nr {
            let v = |i: usize, j: usize| (p.node_start + i * nr + j % nr) as u32;
            tris.push([v(i, j), v(i + 1, j), v(i + 1, j + 1)]);
            tris.push([v(i, j), v(i + 1, j + 1), v(i, j + 1)]);
        }
    }
    p.tri_count = tris.len() - p.tri_start;
    (p.box_lo_m, p.box_hi_m, p.centroid_m) = (Some([-0.6, 0.28, 0.95]), Some([0.6, 0.40, 0.95 + depth]), Some([0.0, 0.34, 0.95 + 0.5 * depth]));
    p.area_m2 = Some(1.2 * 0.44);
    model.mass.total_kg += kg;
    model.parts.push(p);
    for (x, rail) in [(0.45, 101), (-0.45, 102)] {
        let mut j = model.joins[0].clone();
        (j.a, j.b, j.kind, j.count, j.points_m, j.joint) = (9501, rail, "rigid_body".into(), 1, vec![[x, 0.31, 0.95]], None);
        model.joins.push(j);
    }
    let mut out = Summary::new(model, nodes, tris).unwrap();
    out.welds = base.welds.clone();
    out
}

