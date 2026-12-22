//! FE_LOCAL_UPPER=1 isolates the upper radiator-to-rail joint on a fitted
//! unibody. With the radiator and reinforcement reduced into one module,
//! the nearest three held nodes can include the front and rear of a crush
//! can. That bridges the can directly to the upper rail. Use only the
//! radiator corner here, sharing the same site proof among three supports.
//! A support is a coarse rail sample inside its envelope, not a new bolt.
use super::{Classification, Draft, Host, Kind, Site, SiteKind, Summary, MIN_BEAM};
use glam::DVec3;

mod flanges;
pub(in super::super) mod rear;

pub(in super::super) struct Fan {
    site: usize,
    pub(super) source: usize,
    pub(super) targets: [usize; 3],
}

// Reserve these pairs before the wider lower fans can claim them. Leave
// the order of the site catalogue and the ordinary path unchanged.
pub(super) fn order<'a>(
    sites: &'a [Site],
    fans: &'a [Fan],
) -> impl Iterator<Item = (&'a Site, Option<&'a Fan>)> {
    fans.iter().map(|f| (&sites[f.site], Some(f))).chain(
        sites
            .iter()
            .enumerate()
            .filter_map(move |(i, s)| (!fans.iter().any(|f| f.site == i)).then_some((s, None))),
    )
}

pub(in super::super) fn resolve(
    s: &Summary,
    cls: &Classification,
    d: &Draft,
    sites: &[Site],
) -> Result<Vec<Fan>, String> {
    if std::env::var("FE_LOCAL_UPPER").as_deref() != Ok("1") {
        if flanges::enabled() {
            return Err("FE_LOCAL_FLANGES requires FE_LOCAL_UPPER".into());
        }
        return Ok(Vec::new());
    }
    if !super::super::kit_car::contact_skin::fit::enabled(s) {
        return Err("FE_LOCAL_UPPER requires a fitted assembly with FE_FITTED_CONTACT".into());
    }
    let mut fans = Vec::new();
    for join in &s.model.joins {
        for (a, b) in [(join.a, join.b), (join.b, join.a)] {
            let (Some(&i), Some(&j)) = (s.part_index.get(&a), s.part_index.get(&b)) else {
                continue;
            };
            let (rad, rail) = (&s.model.parts[i], &s.model.parts[j]);
            if !rad.name.starts_with("radiator_support_") || !rail.name.starts_with("upper_rail_") {
                continue;
            }
            let (Host::Group(g), Host::Group(to)) = (cls.host[i], cls.host[j]) else {
                return Err("Missing upper radiator or rail group".into());
            };
            if join.kind != "rigid_body"
                || join.count != 1
                || join.points_m.len() != 1
                || cls.groups[g].name != "bumper_beam_F"
                || cls.groups[to].kind != Kind::Body
            {
                return Err(
                    "Expected one upper rail fixing per radiator corner on the bolted module"
                        .into(),
                );
            }
            let at = join.points_m[0];
            let found: Vec<_> = sites
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    s.from_fe
                        && s.g == g
                        && s.to == to
                        && s.kind == SiteKind::Bolt
                        && s.at == at
                        && s.to_at == at
                })
                .collect();
            let &[(index, site)] = found.as_slice() else {
                return Err("Missing or ambiguous individual upper rail bolt".into());
            };
            fans.push(plan(d, index, site, rail.lo(), rail.hi())?);
        }
    }
    let [a, b] = fans.as_slice() else {
        return Err("Expected paired radiator-to-upper-rail fixings".into());
    };
    if d.mirror(a.source) != Some(b.source)
        || a.targets
            .iter()
            .any(|&i| !d.mirror(i).is_some_and(|j| b.targets.contains(&j)))
    {
        return Err("Upper support selections must mirror to the opposite rail".into());
    }
    if flanges::enabled() {
        flanges::append(s, d, sites, &mut fans)?;
    }
    Ok(fans)
}

fn plan(d: &Draft, index: usize, site: &Site, low: DVec3, high: DVec3) -> Result<Fan, String> {
    let at = DVec3::from_array(site.at);
    let sources: Vec<_> = d
        .of(site.g)
        .into_iter()
        .filter(|i| {
            !d.rigid.contains(i) && d.p(*i).distance(at) <= super::super::bumper::FRONT_DEPTH
        })
        .collect();
    let &[source] = sources.as_slice() else {
        return Err(format!("{} needs one radiator node at its join", site.name));
    };
    // The body's join sample is almost coincident with the radiator
    // sample. Keep MIN_BEAM, using distinct points along that same rail.
    let candidates: Vec<_> = d
        .of(site.to)
        .into_iter()
        .filter(|&i| {
            let p = d.p(i);
            !d.rigid.contains(&i)
                && p.cmpge(low).all()
                && p.cmple(high).all()
                && (MIN_BEAM..=0.6).contains(&d.len(source, i))
        })
        .collect();
    let targets: [usize; 3] = super::spread_pick(d, source, &candidates, 3, 0.6, MIN_BEAM)
        .try_into()
        .map_err(|_| format!("{} needs three legal upper rail ties", site.name))?;
    let [u, v, w] = targets.map(|i| (d.p(i) - d.p(source)).normalize());
    if u.cross(v).dot(w).abs() < 1e-6 {
        return Err(format!(
            "{} upper rail ties lack a third direction",
            site.name
        ));
    }
    Ok(Fan {
        site: index,
        source,
        targets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authoring::fe_import::{bumper, draft::DGroup, hardware};
    use engine_vehiclegen::crash::Zone;

    const LOW: DVec3 = DVec3::new(0.44, 0.64, -0.28);
    const HIGH: DVec3 = DVec3::new(0.76, 0.92, 0.52);

    fn setup() -> (Draft, Site) {
        let mut d = Draft::default();
        for (name, kind) in [("body", Kind::Body), ("bumper_beam_F", Kind::Bumper)] {
            d.groups.push(DGroup {
                name: name.into(),
                kind,
                zone: Zone::FrontUpper,
                mirror: None,
                prefix: String::new(),
            });
        }
        let at = [0.45, 0.72, 0.51];
        let site = Site {
            at,
            to_at: at,
            name: "upper".into(),
            kind: SiteKind::Bolt,
            g: 1,
            to: 0,
            from_fe: true,
        };
        for (g, name, p) in [
            (1, "radiator", [0.455, 0.712, 0.513]),
            (1, "bar", [0.497, 0.474, 0.665]),
            (1, "rear", [0.472, 0.483, 0.439]),
            (0, "coincident", at),
            (0, "lower", [0.463, 0.491, 0.429]),
            (0, "rail_tip", [0.586, 0.799, 0.318]),
            (0, "rail_low", [0.558, 0.674, 0.164]),
            (0, "rail_high", [0.622, 0.902, 0.037]),
        ] {
            d.node(g, name.into(), DVec3::from_array(p), true);
        }
        (d, site)
    }

    #[test]
    fn reserve_rail_anchors_without_a_direct_bar_tie_or_proof_change() {
        let (mut d, site) = setup();
        let lower = Site {
            name: "lower".into(),
            at: d.p(2).to_array(),
            to_at: d.p(2).to_array(),
            ..site.clone()
        };
        let fan = plan(&d, 1, &site, LOW, HIGH).unwrap();
        let sites = [lower, site];
        hardware::build_with_groups(&mut d, &sites, false, false, &[fan]);
        let ties: Vec<_> = d
            .beams
            .iter()
            .filter(|b| b.break_group.as_deref() == Some("upper"))
            .collect();
        assert_eq!(ties.len(), 3);
        assert!(ties.iter().all(|b| b.a == 0 && (5..=7).contains(&b.b)));
        let proof: f64 = ties
            .iter()
            .map(|b| b.yield_n.unwrap() * (d.p(b.b) - d.p(b.a)).normalize().z.abs())
            .sum();
        assert!((proof - bumper::BOLT_PROOF_N).abs() < 1e-6);
        assert!(d
            .beams
            .iter()
            .any(|b| b.break_group.as_deref() == Some("lower")));
    }

    #[test]
    fn do_not_borrow_a_crash_can_if_the_upper_supports_are_missing() {
        let (mut d, site) = setup();
        d.rigid.insert(7);
        assert!(plan(&d, 0, &site, LOW, HIGH).is_err());
        d.rigid.clear();
        d.move_node(0, DVec3::ZERO);
        assert!(plan(&d, 0, &site, LOW, HIGH).is_err());
    }
}
