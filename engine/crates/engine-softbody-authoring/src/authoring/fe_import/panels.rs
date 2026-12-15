//! Separate thin front components after the frame's load paths have been placed.
use super::classify::{Classification, Group, Host, Kind};
use super::coarse::{BeamKind, BeamRole};
use super::draft::{DBeam, DGroup, Draft};
use super::hardware::{self, Site, SiteKind};
use super::summary::Summary;
use super::{connect, nodes, skin_surface};
use engine_vehiclegen::{crash::Zone, thin_wall::crush};
use glam::DVec3;

/// The source groups structural bolts as rigid connections. A sampled contact
/// seam is a separate tied interface on its own carrier, never a second bolt.
fn hardware_sites(
    s: &Summary,
    cls: &Classification,
    g: usize,
    pi: usize,
) -> Result<Vec<Site>, String> {
    use std::collections::BTreeMap;
    let id = s.model.parts[pi].id;
    let mut points: BTreeMap<(usize, bool), Vec<DVec3>> = BTreeMap::new();
    for j in s.model.joins.iter().filter(|j| j.a == id || j.b == id) {
        let bond = match j.kind.as_str() {
            "rigid_body" => false,
            "tied_contact" => true,
            k => {
                return Err(format!(
                    "{}: unknown panel connection {k}",
                    cls.groups[g].name
                ))
            }
        };
        let other = if j.a == id { j.b } else { j.a };
        let &target = s.part_index.get(&other).ok_or("panel carrier missing")?;
        let Host::Group(to) = cls.host[target] else {
            return Err(format!("{}: join has no carrier", cls.groups[g].name));
        };
        points
            .entry((to, bond))
            .or_default()
            .extend(j.points_m.iter().copied().map(DVec3::from_array));
    }
    let mut out = Vec::new();
    for ((to, bond), pts) in points {
        let mechanism = if bond { "bond" } else { "bolt" };
        for p in hardware::cluster(&pts, 0.12) {
            let name = format!("{}_{mechanism}_{}", cls.groups[g].name, out.len());
            out.push(Site {
                kind: if bond { SiteKind::Bond } else { SiteKind::Bolt },
                g,
                to,
                at: p.to_array(),
                to_at: p.to_array(),
                name,
                from_fe: true,
            });
        }
    }
    if out.len() < 3 {
        return Err(format!(
            "{}: fewer than three distinct mounting points",
            cls.groups[g].name
        ));
    }
    Ok(out)
}

fn separate(
    s: &Summary,
    cls: &mut Classification,
    d: &mut Draft,
    name: &str,
) -> Result<usize, String> {
    if !matches!(name, "fender_l" | "fender_r" | "headlamp_l" | "headlamp_r") {
        return Err(format!("{name}: unsupported front panel"));
    }
    let pi = s
        .model
        .parts
        .iter()
        .position(|p| p.name == name)
        .ok_or_else(|| format!("{name}: front panel missing"))?;
    let fp = &s.model.parts[pi];
    let Host::Group(prev) = cls.host[pi] else {
        return Err(format!("{name}: expected a panel on a carrier"));
    };
    let old = &mut cls.groups[prev];
    if !matches!(old.kind, Kind::Body | Kind::Bumper) || fp.kind != "shell" {
        return Err(format!("{name}: expected a shell on the body or a bumper"));
    }
    let mass_kg = s.part_node_mass(pi);
    old.parts.retain(|&p| p != pi);
    old.joined.retain(|&p| p != pi);
    old.mass_kg -= mass_kg;
    let name = match name {
        "fender_l" => "fender_L",
        "fender_r" => "fender_R",
        x => x,
    }
    .to_string();
    let dc = cls
        .decisions
        .iter_mut()
        .find(|x| x.id == fp.id)
        .ok_or("front panel not classified")?;
    dc.host.clone_from(&name);
    dc.reason = format!(
        "own panel on its source mounts, formerly carried by {}",
        old.name
    );
    let g = cls.groups.len();
    cls.host[pi] = Host::Group(g);
    let kind = Kind::Panel;
    cls.groups.push(Group {
        name: name.clone(),
        kind,
        parts: vec![pi],
        joined: Vec::new(),
        mass_kg,
        cg: fp.centroid(),
        lo: fp.lo(),
        hi: fp.hi(),
        mirror: None,
    });
    let prefix = nodes::prefix(&name, kind);
    d.groups.push(DGroup {
        name,
        kind,
        zone: Zone::FrontUpper,
        mirror: None,
        prefix,
    });
    Ok(pi)
}

fn place(
    d: &mut Draft,
    cls: &Classification,
    g: usize,
    c: &nodes::Cands,
    samples: &[skin_surface::Sample],
) -> Result<(), String> {
    let gr = &cls.groups[g];
    let fender = gr.name.starts_with("fender");
    if let Some(twin) = gr.mirror {
        for (k, t) in d.of(twin).into_iter().enumerate() {
            let mut q = d.p(t);
            q.x = -q.x;
            let i = d.node(
                g,
                format!("{}{k}", d.groups[g].prefix),
                q,
                d.nodes[t].contact,
            );
            if d.rigid.contains(&t) {
                d.rigid.insert(i);
            }
        }
        return Ok(());
    }
    let masks = nodes::panel_masks(c, samples)
        .ok_or_else(|| format!("{}: no visible panel face", gr.name))?;
    let count = if fender { 10 } else { 7 };
    let pts = if fender {
        nodes::panel_fps(c, &[], count, false, &masks, 0.12)
    } else {
        nodes::fps(c, &[], count, false)
    };
    if pts.len() < 4 {
        return Err(format!("{}: insufficient surface nodes", gr.name));
    }
    let pre = d.groups[g].prefix.clone();
    for (k, &p) in pts.iter().enumerate() {
        d.node(g, format!("{pre}{k}"), p, true);
    }
    // B15: the sheet's depth is represented by non-contact bracing behind
    // the face, divided fore/aft on the long fender.
    let mid = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
    for i in 0..2 {
        let near: Vec<_> = pts
            .iter()
            .copied()
            .filter(|p| (p.z >= mid.z) == (i == 0))
            .collect();
        if near.is_empty() {
            return Err(format!("{}: no longitudinal extent", gr.name));
        }
        let c = near.iter().copied().sum::<DVec3>() / near.len() as f64;
        let inward = DVec3::new(-mid.x.signum(), 0., if fender { 0. } else { -1. }).normalize();
        let i = d.node(
            g,
            format!("{pre}rg{i}"),
            c + inward * super::reduce::RIGID_DEPTH[0]
                + DVec3::Y
                    * if fender {
                        0.
                    } else if i == 0 {
                        0.095
                    } else {
                        -0.095
                    },
            false,
        );
        d.rigid.insert(i);
    }
    Ok(())
}

/// Follow Y13, distributing sheet area over the actual truss length.
/// Give bracing half the width of a face strip (B15).
fn yield_strips(d: &mut Draft, s: &Summary, pi: usize, first: usize) -> Result<(), String> {
    let p = &s.model.parts[pi];
    let mat = p.mat();
    let (Some(t), Some(y), Some(e), Some(area)) = (
        p.thickness_m,
        mat.yield_pa.or(mat.flow_pa),
        mat.e_pa,
        p.area_m2,
    ) else {
        return Err(format!("{}: missing panel material", p.name));
    };
    let weight = |b: &DBeam| if b.role == BeamRole::Brace { 0.5 } else { 1.0 };
    let len: f64 = d.beams[first..]
        .iter()
        .map(|b| d.len(b.a, b.b) * weight(b))
        .sum();
    let width = area / len;
    let force = y * t * width * crush::winter_effective_width(width, t, e, y);
    if !(force.is_finite() && force > 0.) {
        return Err(format!("{}: invalid panel section", p.name));
    }
    for b in &mut d.beams[first..] {
        b.yield_n = Some(force * weight(b));
    }
    Ok(())
}

/// P3 supplies an initial rating per site. A tied contact in the kit can
/// mean glue or clips. Use the low edge of the cover clip range for each
/// tied sample until the source gives the actual mechanism and rating.
/// The fit shares both strength and stiffness across the site's links
/// in `bumper::clips::share` after these candidate beams are assembled.
fn mount(d: &mut Draft, site: &Site) -> Result<(), String> {
    let at = DVec3::from_array(site.at);
    let mut panel = d.of(site.g);
    panel.retain(|i| !d.rigid.contains(i));
    panel.sort_by(|&i, &j| d.p(i).distance(at).total_cmp(&d.p(j).distance(at)));
    let mut carrier = d.of(site.to);
    carrier.retain(|&i| {
        !d.rigid.contains(&i)
            && (d.groups[site.to].kind != Kind::Body || !super::skin::is_added(d, i))
            && d.p(i).distance(at) < 0.45
    });
    let mut pairs = Vec::new();
    for &a in panel.iter().take(2) {
        for b in hardware::spread_pick(d, a, &carrier, 3, 0.4, 0.12) {
            pairs.push((a, b));
        }
    }
    if pairs.len() < 3 {
        return Err(format!("{}: too few fastener directions", site.name));
    }
    let br = if site.kind == SiteKind::Bond {
        6000.
    } else {
        12000.
    };

    for (a, b) in pairs {
        if !d.beam(DBeam {
            a,
            b,
            group: site.g,
            kind: BeamKind::Normal,
            role: BeamRole::Mount,
            yield_n: Some(br * 0.8),
            break_n: Some(br),
            k: None,
            break_group: Some(site.name.clone()),
        }) {
            return Err(format!("{}: invalid fastener pair", site.name));
        }
    }
    Ok(())
}

pub fn build(
    s: &Summary,
    names: &[String],
    cls: &mut Classification,
    d: &mut Draft,
    sites: &mut Vec<Site>,
    cands: &mut Vec<Option<nodes::Cands>>,
    topo: &mut Vec<connect::Topo>,
) -> Result<skin_surface::Outer, String> {
    let first = cls.groups.len();
    for name in names {
        let pi = separate(s, cls, d, name)?;
        if let Some(left) = name.strip_suffix("_r").map(|pre| format!("{pre}_l")) {
            let twin = cls
                .groups
                .iter()
                .position(|q| q.kind == Kind::Panel && s.model.parts[q.parts[0]].name == left);
            let Host::Group(g) = cls.host[pi] else {
                unreachable!()
            };
            cls.groups[g].mirror = twin;
            d.groups[g].mirror = twin;
        }
    }
    let surface = skin_surface::outer_samples(s, cls);
    for g in first..cls.groups.len() {
        let pi = cls.groups[g].parts[0];
        let c = nodes::candidates(s, &[pi], 0.025);
        place(d, cls, g, &c, &surface.0[g])?;
        let begin = d.beams.len();
        topo.push(connect::sheet(d, cls, g, &c, None));
        yield_strips(d, s, pi, begin)?;
        for site in hardware_sites(s, cls, g, pi)? {
            mount(d, &site)?;
            sites.push(site);
        }
        cands.push(Some(c));
    }
    Ok(surface)
}

/// A failed surface fit must never silently drop a component's collision
/// geometry. Check the final representation after the normal skin repairs.
pub(super) fn validate(cls: &Classification, d: &Draft) -> Result<(), String> {
    for (g, gr) in cls
        .groups
        .iter()
        .enumerate()
        .filter(|(_, gr)| gr.kind == Kind::Panel)
    {
        let mass: f64 = d.of(g).iter().map(|&i| d.nodes[i].mass).sum();
        if (mass - gr.mass_kg).abs() > 1e-6 {
            return Err(format!(
                "{}: {:.4} kg on panel, {:.4} kg in source",
                gr.name, mass, gr.mass_kg
            ));
        }
        let local = |i: usize| d.nodes[i].group == g;
        if d.tris.iter().any(|t| t.n.iter().any(|&i| (t.group == g) != local(i))) {
            return Err(format!("{}: collision face bridges another owner", gr.name));
        }
        let faces: Vec<_> = d.tris.iter().filter(|t| t.group == g).collect();
        if !faces.iter().any(|t| !t.inner) {
            return Err(format!(
                "{}: no outer collision geometry after fitting",
                gr.name
            ));
        }
        if gr.name.starts_with("headlamp_") {
            let mut edges = std::collections::BTreeMap::new();
            for t in faces {
                let [a, b, c] = t.n;
                for (i, j) in [(a, b), (b, c), (c, a)] {
                    *edges.entry((i.min(j), i.max(j))).or_insert(0) += 1;
                }
            }
            if edges.values().any(|&n| n != 2) {
                return Err(format!("{}: open lamp housing", gr.name));
            }
        }
        for b in &d.beams {
            if local(b.a) != local(b.b)
                && (!b.break_n.is_some_and(|f| f.is_finite() && f > 0.) || b.break_group.is_none())
            {
                return Err(format!(
                    "{}: permanent path via {} to {}",
                    gr.name, d.nodes[b.a].name, d.nodes[b.b].name
                ));
            }
        }
    }
    Ok(())
}
