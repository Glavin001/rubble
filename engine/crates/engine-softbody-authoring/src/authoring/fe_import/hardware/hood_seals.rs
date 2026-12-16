//! Seat the hood after all skin and web moves. Keep the ordinary stop
//! count (rounding up for a reflected pair), fit the nearest body points
//! below the sheet, and never spend another closure's share of the stops.
use super::{
    support, BeamKind, BeamRole, Draft, Kind, MIN_BEAM, SEALS_MAX, SEALS_MIN, SEAL_INWARD_COS,
    SEAL_REACH,
};
use std::collections::HashSet;

pub(in super::super) fn refit(d: &mut Draft) -> Result<String, String> {
    let g = d
        .groups
        .iter()
        .position(|x| x.kind == Kind::Hood)
        .ok_or("missing hood")?;
    let mut old = HashSet::new();
    for (i, b) in d.beams.iter().enumerate() {
        if b.group != g || b.kind != BeamKind::Support {
            continue;
        }
        if b.role != BeamRole::Stop
            || b.break_group.is_some()
            || d.precomp.contains_key(&i)
            || b.k.is_some()
            || b.yield_n.is_some()
            || b.break_n.is_some()
            || d.nodes[b.a].group != g
            || d.groups[d.nodes[b.b].group].kind != Kind::Body
        {
            return Err("expected plain hood stops against the body".into());
        }
        old.insert(i);
    }
    if !(SEALS_MIN..=SEALS_MAX).contains(&old.len()) {
        return Err(format!("unexpected initial hood seal count {}", old.len()));
    }
    d.remove_beams(&old);
    let mut pairs = Vec::new();
    for a in d.of(g) {
        for (b, node) in d.nodes.iter().enumerate() {
            if d.groups[node.group].kind != Kind::Body || !node.contact || !d.nodes[a].contact {
                continue;
            }
            let arm = d.p(a) - d.p(b);
            let len = arm.length();
            if !(MIN_BEAM..=SEAL_REACH).contains(&len) || arm.y < len * SEAL_INWARD_COS {
                continue;
            }
            if let (Some(x), Some(y)) = (d.mirror(a), d.mirror(b)) {
                if (x, y) < (a, b)
                    || d.nodes[x].group != g
                    || d.nodes[y].group != node.group
                    || !d.nodes[x].contact
                    || !d.nodes[y].contact
                    || d.has(a, b)
                    || d.has(x, y)
                {
                    continue;
                }
                pairs.push((len, a, b, x, y));
            }
        }
    }
    pairs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut used = vec![0; d.nodes.len()];
    let mut count = 0;
    for (_, a, b, x, y) in pairs {
        if count >= old.len() {
            break;
        }
        let twin = (a, b) != (x, y);
        if used[a] + 1 + usize::from(twin && x == a) > 2
            || used[x] >= 2
            || count + 1 + usize::from(twin) > SEALS_MAX
        {
            continue;
        }
        if !support(d, g, a, b, None) || (twin && !support(d, g, x, y, None)) {
            return Err("cannot mirror hood bearing".into());
        }
        used[a] += 1;
        if twin {
            used[x] += 1;
        }
        count += 1 + usize::from(twin);
    }
    if count < old.len() {
        return Err(format!(
            "only {count} inward bearings for {} original hood seals",
            old.len()
        ));
    }
    Ok(format!(
        "Refit {} hood seals to {count} inward bearings after panel alignment",
        old.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::super::super::draft::DGroup;
    use super::*;
    use engine_vehiclegen::crash::Zone;
    use glam::DVec3;

    fn fixture(seats: bool) -> Draft {
        let mut d = Draft::default();
        for (name, kind) in [("body", Kind::Body), ("hood", Kind::Hood)] {
            d.groups.push(DGroup {
                name: name.into(),
                kind,
                zone: Zone::FrontLower,
                mirror: None,
                prefix: String::new(),
            });
        }
        for row in 0..4 {
            for side in [-0.6, 0.6] {
                let p = DVec3::new(side, 0.8, row as f64 * 0.3);
                let lip = d.node(1, format!("lip{row}{side}"), p, true);
                let wrong = d.node(0, format!("high{row}{side}"), p + DVec3::Y * 0.15, true);
                assert!(support(&mut d, 1, lip, wrong, None));
                if seats {
                    d.node(0, format!("low{row}{side}"), p - DVec3::Y * 0.17, true);
                }
            }
        }
        d
    }

    #[test]
    fn refit_keeps_mirrored_stops_on_the_compression_side() {
        let mut d = fixture(true);
        refit(&mut d).unwrap();
        assert_eq!(d.beams.len(), 8);
        for b in &d.beams {
            assert_eq!(b.kind, BeamKind::Support);
            assert!(d.p(b.a).y > d.p(b.b).y);
            assert!(d.has(d.mirror(b.a).unwrap(), d.mirror(b.b).unwrap()));
        }
        assert!(refit(&mut fixture(false))
            .unwrap_err()
            .contains("only 0 inward"));
    }
}
