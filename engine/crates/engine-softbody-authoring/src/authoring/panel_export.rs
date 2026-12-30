//! Checked export for detachable panels with local collision faces, triangle
//! skinning and independent two-ended fasteners. The caller supplies design
//! targets from before reduction. This strict profile intentionally excludes
//! shared seams, interior-only nodes, wheels and blended binding modes.
use super::{
    skeleton::{BeamType, Skeleton},
    skin::{self, ShowcaseVisual},
};
use engine_softbody::explicit_beams::ExplicitBeams;
use glam::{DMat3, DVec3, Vec3};
use std::collections::{BTreeMap, BTreeSet};

/// Independent design data in the skeleton frame. Inertia is about the
/// component's own centre, including products of inertia (kg m²).
#[derive(Clone)]
pub struct Panel {
    pub part: u16,
    pub kg: f64,
    pub centre_m: DVec3,
    pub inertia: DMat3,
    pub collision: Vec<[u32; 3]>,
}

#[derive(Clone, Copy)]
pub struct Fastener {
    pub ends: [u32; 2],
    pub strength_n: f32,
    pub stiffness_n_m: f32,
}

/// The actual reloaded solver and the precise file it came from. Attachment
/// indices are in design order. The truck writer sorts beams by material.
pub struct CheckedPanels {
    pub truck: String,
    pub solver: ExplicitBeams,
    pub fasteners: Vec<usize>,
}

type Result<T> = std::result::Result<T, String>;

/// Require a connected assembly at rest. After removing exactly the listed
/// fasteners each panel must form one connected, independently drawable body.
pub fn export(
    sk: &Skeleton,
    skin: &ShowcaseVisual,
    panels: &[Panel],
    mounts: &[Fastener],
) -> Result<CheckedPanels> {
    if panels.is_empty()
        || !sk.wheels.is_empty()
        || !sk.straps.is_empty()
        || !sk.shocks.is_empty()
        || sk.collision_breaks.iter().any(Option::is_some)
        || sk.inner_collision > sk.collision.len()
    {
        return Err("expected independent panels with permanent local faces".into());
    }
    let mut owners = BTreeMap::<u16, Vec<usize>>::new();
    for (i, n) in sk.nodes.iter().enumerate() {
        if !n.p.is_finite()
            || !n.mass.is_finite()
            || n.mass <= 0.
            || n.part as usize >= sk.parts.len()
        {
            return Err(format!("node {i} has invalid mass, position or owner"));
        }
        owners.entry(n.part).or_default().push(i);
    }
    let mut expected = BTreeSet::new();
    let mut declared = BTreeSet::new();
    for p in panels {
        if !owners.contains_key(&p.part) || !declared.insert(p.part) || p.collision.is_empty() {
            return Err(format!(
                "panel {} missing, duplicated or without collision",
                p.part
            ));
        }
        for &t in &p.collision {
            if t.iter()
                .any(|&i| sk.nodes.get(i as usize).map(|n| n.part) != Some(p.part))
                || !expected.insert(t)
            {
                return Err(format!(
                    "panel {} has foreign or duplicate face {t:?}",
                    p.part
                ));
            }
        }
    }
    if owners.len() != panels.len() {
        return Err("undeclared panel".into());
    }
    if sk.collision.len() != expected.len() || sk.collision.iter().any(|t| !expected.remove(t)) {
        return Err("collision faces differ from design".into());
    }
    for (i, b) in sk.beams.iter().enumerate() {
        if b.a as usize >= sk.nodes.len()
            || b.b as usize >= sk.nodes.len()
            || b.ty != BeamType::Normal
            || b.group != 0
            || b.damper
        {
            return Err(format!("beam {i} must be an independent normal spring"));
        }
    }
    let truck = sk.to_truck_precise_beams();
    let solver = ExplicitBeams::from_truck(&truck, Vec3::ZERO, Vec3::ZERO, Default::default())?;
    if solver.nodes.len() != sk.nodes.len()
        || solver.beams.len() != sk.beams.len()
        || !solver
            .triangles
            .iter()
            .map(|t| t.nodes)
            .eq(sk.collision.iter().copied())
    {
        return Err("round trip changed the assembly topology".into());
    }
    let mut covered = vec![false; sk.nodes.len()];
    for &t in &sk.collision {
        let [a, b, c] = t.map(|j| {
            covered[j as usize] = true;
            solver.nodes[j as usize].pos
        });
        if (b - a).cross(c - a).length_squared() <= 1e-12 {
            return Err(format!("degenerate collision face {t:?}"));
        }
    }
    if let Some(j) = covered.iter().position(|&x| !x) {
        return Err(format!("panel node {j} has no collision face"));
    }
    for p in panels {
        check_mass(p, &owners[&p.part], &solver)?;
    }
    let fasteners = check_links(sk, &solver, mounts, &owners)?;
    check_skin(sk, &solver, skin)?;
    Ok(CheckedPanels {
        truck,
        solver,
        fasteners,
    })
}

fn check_mass(p: &Panel, ids: &[usize], s: &ExplicitBeams) -> Result<()> {
    let mut mass = 0.;
    let mut centre = DVec3::ZERO;
    for &i in ids {
        let n = &s.nodes[i];
        mass += n.mass as f64;
        centre += n.pos.as_dvec3() * n.mass as f64;
    }
    centre /= mass;
    let mut inertia = DMat3::ZERO;
    for &i in ids {
        let n = &s.nodes[i];
        let r = n.pos.as_dvec3() - centre;
        inertia += (DMat3::IDENTITY * r.length_squared()
            - DMat3::from_cols(r * r.x, r * r.y, r * r.z))
            * n.mass as f64;
    }
    // Refuse accumulated text quantisation outside the panel profile.
    let norm = |m: DMat3| {
        m.to_cols_array()
            .into_iter()
            .map(f64::abs)
            .fold(0., f64::max)
    };
    if !p.kg.is_finite() || p.kg <= 0. || !mass.is_finite() || (mass - p.kg).abs() > 1e-4 * p.kg {
        return Err(format!(
            "panel {} mass {mass} kg, expected {}",
            p.part, p.kg
        ));
    }
    if !p.centre_m.is_finite() || !centre.is_finite() || centre.distance(p.centre_m) > 2e-6 {
        return Err(format!(
            "panel {} centre {centre}, expected {}",
            p.part, p.centre_m
        ));
    }
    if !p.inertia.is_finite()
        || !inertia.is_finite()
        || norm(inertia - p.inertia) > 1e-4 * norm(p.inertia)
    {
        return Err(format!(
            "panel {} inertia {inertia}, expected {}",
            p.part, p.inertia
        ));
    }
    Ok(())
}

fn check_links(
    sk: &Skeleton,
    s: &ExplicitBeams,
    mounts: &[Fastener],
    owners: &BTreeMap<u16, Vec<usize>>,
) -> Result<Vec<usize>> {
    let key = |a, b| if a < b { [a, b] } else { [b, a] };
    let mut cut = BTreeMap::new();
    let mut backing = vec![0; s.nodes.len()];
    let mut graph = vec![vec![]; s.nodes.len()];
    for (i, b) in s.beams.iter().enumerate() {
        let (a, c) = (b.a as usize, b.b as usize);
        if b.broken || !b.k.is_finite() || b.k <= 0. || b.group != 0 {
            return Err(format!("invalid or grouped spring {i}"));
        }
        if sk.nodes[a].part == sk.nodes[c].part
            && b.kind == engine_softbody::explicit_beams::ExplicitKind::Plain
        {
            backing[a] += 1;
            backing[c] += 1;
        }
        graph[a].push(c);
        graph[c].push(a);
        if sk.nodes[a].part != sk.nodes[c].part && cut.insert(key(b.a, b.b), i).is_some() {
            return Err(format!("duplicate cross-panel link {i}"));
        }
    }
    let mut indices = vec![];
    for m in mounts {
        let [a, b] = m.ends;
        let i = cut
            .remove(&key(a, b))
            .ok_or_else(|| format!("missing or duplicate fastener {a}-{b}"))?;
        let strength = s.beams[i].strength;
        if !strength.is_finite() || strength <= 0. || strength != m.strength_n {
            return Err(format!(
                "fastener {a}-{b} strength {strength}, expected {}",
                m.strength_n
            ));
        }
        let b = &s.beams[i];
        // A .truck deformable spring checks breakage only above its gate.
        // A 200 N mount with a 1,000 N gate stays intact at 300 N.
        if !b.gate.is_finite() || b.gate > strength || b.gate <= 0. {
            return Err(format!(
                "fastener {:?} gate {} masks strength {strength}",
                m.ends, b.gate
            ));
        }
        if b.k != m.stiffness_n_m {
            return Err(format!(
                "fastener {:?} stiffness {}, expected {}",
                m.ends, b.k, m.stiffness_n_m
            ));
        }
        indices.push(i);
    }
    if let Some((pair, _)) = cut.first_key_value() {
        return Err(format!("undeclared link across cut {pair:?}"));
    }
    let count = |start: usize, local: bool| {
        let mut seen = BTreeSet::from([start]);
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            for &j in &graph[i] {
                if (!local || sk.nodes[j].part == sk.nodes[i].part) && seen.insert(j) {
                    stack.push(j);
                }
            }
        }
        seen.len()
    };
    if count(0, false) != graph.len() {
        return Err("disconnected assembly at rest".into());
    }
    for (part, ids) in owners {
        if count(ids[0], true) != ids.len() {
            return Err(format!("panel {part} splits after release"));
        }
    }
    // The .truck break exception retains a triangle node with <3 live
    // plain links. In any release order, the final fastener counts as
    // one. Two local links must still back each end.
    for &i in &indices {
        let b = &s.beams[i];
        if !b.kind.is_jbeam() && [b.a, b.b].iter().any(|&j| backing[j as usize] < 2) {
            return Err(format!(
                "fastener {i} has insufficient local backing to release"
            ));
        }
    }
    Ok(indices)
}

fn check_skin(sk: &Skeleton, s: &ExplicitBeams, v: &ShowcaseVisual) -> Result<()> {
    let n = v.positions.len();
    if v.part.len() != n
        || v.bind_nodes.len() != n
        || v.bind_coords.len() != n
        || v.bind_normal.len() != n
        || v.bind_rest.len() != n
        || v.normals.len() != n
        || v.smooth.len() != n
        || v.indices.len() % 3 != 0
        || v.node_count as usize != sk.nodes.len()
        || v.node_rest.len() != sk.nodes.len()
    {
        return Err("invalid panel skin dimensions".into());
    }
    if !v.wt_node.is_empty()
        || v.wt_start.iter().any(|&x| x != 0)
        || v.smooth.iter().any(|&x| x != 0)
        || v.bl_node.iter().flatten().any(|&i| i != u32::MAX)
        || v.alt.iter().any(|&a| a != 0)
        || v.rigid.iter().any(|&k| k != 0)
    {
        return Err("panel export requires local triangle bindings".into());
    }
    let nodes = s.positions();
    for (i, p) in nodes.iter().enumerate() {
        if !p.is_finite()
            || p.distance(sk.pos(i as u32)) > 1e-6
            || !Vec3::from(v.node_rest[i]).is_finite()
            || p.distance(Vec3::from(v.node_rest[i])) > 1e-6
        {
            return Err(format!("skin rest node {i} changed"));
        }
    }
    let faces: BTreeSet<_> = sk.collision.iter().copied().collect();
    for (j, &t) in v.bind_nodes.iter().enumerate() {
        if !faces.contains(&t) || sk.nodes[t[0] as usize].part != v.part[j] {
            return Err(format!(
                "vertex {j} binding {t:?} outside owner {}",
                v.part[j]
            ));
        }
        if (Vec3::from(v.normals[j]).length() - 1.).abs() > 1e-4 {
            return Err(format!("vertex {j} invalid normal"));
        }
        let (coords, normal) =
            skin::frame_coords(&nodes, t, v.positions[j].into(), v.normals[j].into());
        let [a, b, c] = t.map(|i| nodes[i as usize]);
        let lengths = [a.distance(b), a.distance(c)];
        let mismatch = |a: f32, b: f32| !a.is_finite() || !b.is_finite() || (a - b).abs() > 1e-4;
        if coords
            .into_iter()
            .zip(v.bind_coords[j])
            .chain(normal.into_iter().zip(v.bind_normal[j]))
            .chain(lengths.into_iter().zip(v.bind_rest[j]))
            .any(|(a, b)| mismatch(a, b))
        {
            return Err(format!("vertex {j} inconsistent rest frame"));
        }
    }
    let mut visible = BTreeSet::new();
    for (i, tri) in v.indices.chunks_exact(3).enumerate() {
        let part = *v
            .part
            .get(tri[0] as usize)
            .ok_or_else(|| format!("invalid triangle {i}"))?;
        if tri.iter().any(|&j| v.part.get(j as usize) != Some(&part)) {
            return Err(format!("visual triangle {i} crosses panel owners"));
        }
        let [a, b, c] = [tri[0], tri[1], tri[2]].map(|j| Vec3::from(v.positions[j as usize]));
        if (b - a).cross(c - a).length_squared() <= 1e-20 {
            return Err(format!("degenerate visual triangle {i}"));
        }
        visible.insert(part);
    }
    if sk.nodes.iter().any(|n| !visible.contains(&n.part)) {
        return Err("panel missing visual triangles".into());
    }
    Ok(())
}
