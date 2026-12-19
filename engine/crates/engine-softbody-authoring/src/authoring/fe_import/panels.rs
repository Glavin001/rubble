//! Separate thin front components after the frame's load paths have been placed.
mod bolt;
pub(super) mod carrier;
mod pickups;

use self::bolt::{bolt_limit, Sheet};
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
) -> Result<Vec<(Site, f64)>, String> {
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
    let fitted_lamp = cls.groups[g].name.starts_with("headlamp_")
        && super::kit_car::contact_skin::fit::enabled(s)
        && points.len() == 1;
    for ((to, bond), pts) in points {
        let mechanism = if bond { "bond" } else { "bolt" };
        let sites = hardware::cluster(&pts, 0.12);
        let (locations, share) = if fitted_lamp && !bond && sites.len() == 1 {
            pickups::individual_bolts(&pts)?
        } else {
            (sites, 1.)
        };
        for p in locations {
            let name = format!("{}_{mechanism}_{}", cls.groups[g].name, out.len());
            out.push((
                Site {
                    kind: if bond { SiteKind::Bond } else { SiteKind::Bolt },
                    g,
                    to,
                    at: p.to_array(),
                    to_at: p.to_array(),
                    name,
                    from_fe: true,
                },
                share,
            ));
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

pub(super) fn lens_tips(side: f64) -> [DVec3; 3] {
    [(0., 0.), (0., 1.), (1., 1.)]
        .map(|(u, v)| engine_vehiclegen::kit::coachwork::headlamp_lens(side, u, v))
}

// A fitted lamp does not share the stock midsize's lens corners. Seed
// both its leading point and its wraparound crest (the lens faces 45°
// outboard). Use only the housing's existing source surface and budget.
pub(super) fn fitted_tips(points: &[DVec3], side: f64) -> Result<Vec<DVec3>, String> {
    let mut tips = vec![];
    for direction in [DVec3::Z, DVec3::Z + side * DVec3::X] {
        let &p = points
            .iter()
            .max_by(|p, q| p.dot(direction).total_cmp(&q.dot(direction)))
            .ok_or("no source points for fitted headlamp")?;
        if tips.iter().all(|q| p.distance(*q) >= nodes::MIN_SEP) {
            tips.push(p);
        }
    }
    Ok(tips)
}

// The front lens is part of the housing assembly. Include its actual
// corners on the candidate surface, keeping the existing plastic section,
// total mass and mount sites. Adding another sheet to the load-bearing
// area here would inflate yield_strips and bolt strengths.
fn lens_corners(s: &Summary, pi: usize, c: &mut nodes::Cands, depth: bool, span: bool) -> Result<Vec<DVec3>, String> {
    let part = &s.model.parts[pi].name;
    let fitted = depth
        && std::env::var("FE_FITTED_COVER").as_deref() == Ok("1")
        && super::kit_car::contact_skin::fit::enabled(s);
    if !part.starts_with("headlamp_") || !(span || fitted) {
        return Ok(Vec::new());
    }
    let side = match part.as_str() {
        "headlamp_l" => 1.,
        "headlamp_r" => -1.,
        _ => return Err("unknown headlamp side".into()),
    };
    if fitted && !span {
        return fitted_tips(&c.grid.pts, side);
    }
    if fitted || s.model.name != "kit_midsize" || !depth {
        return Err("FE_LAMP_TIP=span requires the finished midsize and FE_HOUSING_DEPTH=1".into());
    }
    let corners = lens_tips(side);
    let mut pts = std::mem::take(&mut c.grid.pts);
    pts.extend(corners);
    c.grid = super::summary::Grid::new(pts, 0.025);
    c.w.extend([1.; 3]);
    Ok(corners.to_vec())
}

// A closed housing has a back wall to brace the lens. Use the two depth
// budgets on the source surface, where contact can act on them. A plain
// farthest-point sample can leave the end nodes nearly coplanar. Improve
// the worst B3 direction spread. Fixed supports keep their corners. For
// the original fit keep each sample within half a spacing of its seed.
fn housing_points(c: &nodes::Cands, anchors: &[DVec3]) -> Result<Vec<DVec3>, String> {
    use super::draft::{dir_tensor, spread};
    let mut points = nodes::fps(c, anchors, 9, false);
    if anchors
        .iter()
        .zip(&points)
        .any(|(tip, node)| tip.distance(*node) > 0.025)
    {
        return Err("missing lens extremity in housing surface".into());
    }
    if points.len() != 9 {
        return Err("insufficient separated housing samples".into());
    }
    let score = |pts: &[DVec3]| {
        pts.iter()
            .map(|p| spread(dir_tensor(pts.iter().filter(|q| *q != p).map(|q| *q - *p))).0)
            .fold(1., f64::min)
    };
    let mut best = score(&points);
    // With the lens tips fixed, the remaining samples are
    // free to triangulate depth anywhere on the shell, before bolts and
    // panel members are assigned. Keep only strict improvements on the
    // finite grid. Unseeded housing placement keeps its single local pass.
    loop {
        let previous = best;
        for k in (anchors.len()..points.len()).rev() {
            let seed = points[k];
            let mut pick = seed;
            for &p in &c.grid.pts {
                if (anchors.is_empty() && p.distance(seed) > nodes::MIN_SEP / 2.)
                    || p.y < nodes::GROUND_CLEAR
                    || points
                        .iter()
                        .enumerate()
                        .any(|(i, q)| i != k && p.distance(*q) < nodes::MIN_SEP)
                {
                    continue;
                }
                points[k] = p;
                let next = score(&points);
                if next > best {
                    best = next;
                    pick = p;
                }
            }
            points[k] = pick;
        }
        if anchors.is_empty() || previous == best {
            break;
        }
    }
    if best < connect::SPREAD_MIN {
        return Err(format!(
            "insufficient housing depth, direction spread {best:.4}"
        ));
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::super::summary::Grid;
    use super::*;

    fn wall() -> Vec<DVec3> {
        (0..9)
            .map(|i| DVec3::new((i % 3) as f64, 1. + (i / 3) as f64, 0.) * 0.16)
            .collect()
    }

    fn candidates(pts: Vec<DVec3>) -> nodes::Cands {
        nodes::Cands {
            w: vec![1.; pts.len()],
            grid: Grid::new(pts, 0.05),
        }
    }

    #[test]
    fn housing_spans_both_walls_with_separated_source_samples() {
        let mut pts = wall();
        pts.extend(wall().into_iter().map(|p| p + DVec3::Z * 0.2));
        let c = candidates(pts);
        let fit = housing_points(&c, &[]).unwrap();
        assert_eq!(fit.len(), 9);
        assert_eq!(fit, housing_points(&c, &[]).unwrap());
        assert!(fit.iter().any(|p| p.z == 0.));
        assert!(fit.iter().any(|p| p.z == 0.2));
        for (i, p) in fit.iter().enumerate() {
            assert!(c.grid.pts.contains(p));
            assert!(fit[..i].iter().all(|q| p.distance(*q) >= nodes::MIN_SEP));
        }
    }

    #[test]
    fn lens_corners_occupy_existing_contact_slots_or_fail() {
        let mut pts = wall();
        pts.extend(wall().into_iter().map(|p| p + DVec3::Z * 0.2));
        let c = candidates(pts);
        let anchors = [0, 6, 8].map(|i| c.grid.pts[i]);
        let fit = housing_points(&c, &anchors).unwrap();
        assert_eq!(fit.len(), 9);
        assert_eq!(&fit[..3], &anchors);
        let err = housing_points(&c, &[anchors[0] - DVec3::Z * 0.1]).unwrap_err();
        assert!(err.contains("missing lens extremity"));
    }

    #[test]
    fn fitted_lens_seeds_the_front_and_outer_crest_on_either_side() {
        for side in [-1., 1.] {
            let front = DVec3::new(0.4 * side, 0.65, 0.6);
            let wrap = DVec3::new(0.7 * side, 0.7, 0.5);
            let lug = DVec3::new(0.8 * side, 0.65, 0.1);
            assert_eq!(
                fitted_tips(&[lug, wrap, front], side).unwrap(),
                [front, wrap]
            );
            let close = front + DVec3::X * (side * 0.02) - DVec3::Z * 0.01;
            assert_eq!(fitted_tips(&[lug, close, front], side).unwrap(), [front]);
        }
        assert!(fitted_tips(&[], 1.).is_err());
    }

    #[test]
    fn flat_sheet_cannot_supply_housing_depth() {
        let e = housing_points(&candidates(wall()), &[]).unwrap_err();
        assert!(e.contains("insufficient housing depth"));
    }
}

fn place(
    d: &mut Draft,
    cls: &Classification,
    g: usize,
    c: &nodes::Cands,
    samples: &[skin_surface::Sample],
    anchors: &[DVec3],
    depth: bool,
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
    } else if depth {
        let pts = housing_points(c, anchors).map_err(|e| format!("{}: {e}", gr.name))?;
        let pre = d.groups[g].prefix.clone();
        for (k, p) in pts.into_iter().enumerate() {
            d.node(g, format!("{pre}{k}"), p, true);
        }
        return Ok(());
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
    // Respect N5 before allocating non-contact braces. Retain all the
    // collision samples on a light fender. A single support spans both
    // halves only if the usual sheet and mass checks still pass.
    let shared = fender && gr.mass_kg < (pts.len() + 2) as f64 * super::mass::MIN_NODE_KG;
    for i in 0..if shared { 1 } else { 2 } {
        let near: Vec<_> = pts
            .iter()
            .copied()
            .filter(|p| shared || (p.z >= mid.z) == (i == 0))
            .collect();
        if near.is_empty() {
            return Err(format!("{}: no longitudinal extent", gr.name));
        }
        let c = near.iter().copied().sum::<DVec3>() / near.len() as f64;
        let inward = DVec3::new(-mid.x.signum(), 0., if fender { 0. } else { -1. }).normalize();
        let i = d.node(
            g,
            format!("{pre}rg{i}"),
            c + inward * super::reduce::RIGID_DEPTH[usize::from(shared)]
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
fn yield_strips(d: &mut Draft, s: &Summary, pi: usize, first: usize) -> Result<Sheet, String> {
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
    Ok(Sheet {
        strip_m: width,
        yield_n_per_m: y * t,
    })
}

/// P3 supplies an initial rating per site. A tied contact in the kit can
/// mean glue or clips. Use the low edge of the cover clip range for each
/// tied sample until the source gives the actual mechanism and rating.
/// The fit shares both strength and stiffness across the site's links
/// in `bumper::clips::share` after these candidate beams are assembled.
fn mount(d: &mut Draft, site: &Site, sheet: &Sheet, share: f64) -> Result<(), String> {
    let at = DVec3::from_array(site.at);
    let mut panel = d.of(site.g);
    panel.retain(|i| !d.rigid.contains(i));
    panel.sort_by(|&i, &j| d.p(i).distance(at).total_cmp(&d.p(j).distance(at)));
    // Surface samples are added after structural hardware. A sample
    // on the lower return must never become a second upper tab anchor.
    let wing_tab = d.groups[site.to].name == "bumper_F"
        && d.groups[site.g].name.starts_with("fender_")
        && std::env::var("FE_COVER_WRAP").as_deref() == Ok("1");
    let mut carrier = d.of(site.to);
    carrier.retain(|&i| {
        !d.rigid.contains(&i)
            && (!(wing_tab || d.groups[site.to].kind == Kind::Body) || !super::skin::is_added(d, i))
            && d.p(i).distance(at) < 0.45
    });
    let mut pairs = Vec::new();
    for &a in panel.iter().take(2) {
        for b in hardware::spread_pick(d, a, &carrier, 3, 0.4, 0.12) {
            pairs.push((a, b));
        }
    }
    if pairs.len() < 3 {
        pickups::complete(d, at, &panel, &carrier, &mut pairs);
    }
    if pairs.len() < 3 {
        return Err(format!("{}: too few fastener directions", site.name));
    }
    let br = if site.kind == SiteKind::Bond {
        6000.
    } else if site.kind == SiteKind::Bolt
        && d.groups[site.g].name.starts_with("fender_")
        && std::env::var("FE_FENDER_TAB").as_deref() == Ok("1")
    {
        let ends: Vec<_> = pairs.iter().map(|&(a, _)| d.p(a)).collect();
        bolt_limit(sheet, &ends)
    } else {
        12000. * share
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
    hints: &super::classify::Hints,
    cls: &mut Classification,
    d: &mut Draft,
    sites: &mut Vec<Site>,
    cands: &mut Vec<Option<nodes::Cands>>,
    topo: &mut Vec<connect::Topo>,
) -> Result<skin_surface::Outer, String> {
    let first = cls.groups.len();
    d.lens_span = hints.lens_span;
    let depth = std::env::var("FE_HOUSING_DEPTH").map_or(hints.lens_span, |v| v == "1");
    for name in &hints.front_panels {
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
        let mut c = nodes::candidates(s, &[pi], 0.025);
        let anchors = lens_corners(s, pi, &mut c, depth, d.lens_span)?;
        place(d, cls, g, &c, &surface.0[g], &anchors, depth)?;
        let begin = d.beams.len();
        topo.push(connect::sheet(d, cls, g, &c, None));
        let sheet = yield_strips(d, s, pi, begin)?;
        for (site, share) in hardware_sites(s, cls, g, pi)? {
            mount(d, &site, &sheet, share)?;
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
        if d.tris
            .iter()
            .any(|t| t.n.iter().any(|&i| (t.group == g) != local(i)))
        {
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
