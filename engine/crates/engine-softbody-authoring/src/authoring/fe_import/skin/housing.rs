//! A lamp is shorter than the skin mesher's minimum open loop. Give its
//! lens and rear housing a closed collision volume on the lamp's own nodes.
//! The front fascia design aims the lens forward and outboard at 45 degrees.
//! Only the lens-facing side carries exterior air load. Both faces collide.

use super::super::classify::Kind;
use super::super::draft::{DTri, Draft};
use super::super::{skin_checks, skin_hull, skin_mesh};
use glam::DVec3;
use std::collections::BTreeSet;

pub(super) fn housing(d: &Draft, g: usize) -> bool {
    d.groups[g].kind == Kind::Panel && d.groups[g].name.starts_with("headlamp_")
}

pub(super) fn patch(d: &mut Draft, g: usize, out: &BTreeSet<usize>) {
    let ids: Vec<_> = d
        .of(g)
        .into_iter()
        .filter(|&i| d.nodes[i].contact && !out.contains(&i))
        .collect();
    let pos: Vec<_> = ids.iter().map(|&i| d.p(i)).collect();
    let Some(corner) = pos.first() else { return };
    let outward = DVec3::new(corner.x.signum(), 0., 1.);
    for t in skin_hull::hull(&pos) {
        let [a, b, c] = t.map(|k| pos[k]);
        let inner = (b - a).cross(c - a).dot(outward) <= 0.;
        d.tris.push(DTri {
            inner,
            n: t.map(|k| ids[k]),
            group: g,
            break_group: None,
        });
    }
}

/// The tip of a wraparound light can lie behind the fender. Choosing
/// whichever vertex is farthest from the exposed samples removes the rear
/// of the housing first, eventually leaving no triangles. Test each single
/// omission, keeping the largest closed collision volume that passes the
/// same checks as the whole skin. The nodes themselves remain contacters.
pub(super) fn seam(d: &mut Draft, named: &[usize], out: &BTreeSet<usize>) -> Option<usize> {
    let g = named
        .iter()
        .map(|&i| d.nodes[i].group)
        .find(|&g| housing(d, g))?;
    let mut previous = Vec::new();
    d.tris.retain(|t| {
        if t.group != g {
            return true;
        }
        previous.push(DTri {
            n: t.n,
            group: t.group,
            inner: t.inner,
            break_group: t.break_group.clone(),
        });
        false
    });
    let base = d.tris.len();
    let mut best: Option<(f64, usize)> = None;
    for i in d.of(g) {
        if !d.nodes[i].contact || out.contains(&i) {
            continue;
        }
        let mut omit = out.clone();
        omit.insert(i);
        d.tris.truncate(base);
        patch(d, g, &omit);
        let patch = &d.tris[base..];
        if patch.len() < 4
            || patch.iter().any(|t| {
                let [a, b, c] = t.n.map(|j| d.p(j));
                skin_mesh::sliver(a, b, c)
            })
        {
            continue;
        }
        let volume: f64 = patch
            .iter()
            .map(|t| {
                let [a, b, c] = t.n.map(|j| d.p(j));
                a.dot(b.cross(c))
            })
            .sum();
        if best.is_some_and(|(v, _)| v >= volume) {
            continue;
        }
        if !skin_checks::failures(d)
            .iter()
            .any(|(_, ids)| ids.iter().any(|&j| d.nodes[j].group == g))
        {
            best = Some((volume, i));
        }
    }
    d.tris.truncate(base);
    d.tris.extend(previous);
    best.map(|(_, i)| i)
}

#[cfg(test)]
mod tests {
    use super::super::super::draft::DGroup;
    use super::*;
    use engine_vehiclegen::crash::Zone;

    #[test]
    fn housing_back_faces_collide_without_exterior_drag() {
        let mut d = Draft::default();
        d.groups.push(DGroup {
            name: "headlamp_l".into(),
            kind: Kind::Panel,
            zone: Zone::FrontUpper,
            mirror: None,
            prefix: "lamp".into(),
        });
        for (i, p) in [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z]
            .into_iter()
            .enumerate()
        {
            d.node(0, format!("lamp{i}"), DVec3::ONE + p * 0.2, true);
        }
        patch(&mut d, 0, &BTreeSet::new());
        assert_eq!(d.tris.len(), 4);
        let desc = skin_checks::desc(&d);
        assert!(desc.triangles.iter().all(|t| t.collision));
        assert!(desc.triangles.iter().any(|t| t.aero[0] > 0.));
        assert!(desc
            .triangles
            .iter()
            .any(|t| t.aero[0] == 0. && t.aero[1] == 0.));
        for face in &d.tris {
            let [a, b, c] = face.n.map(|i| d.p(i));
            assert!((b - a).cross(c - a).dot(a - DVec3::splat(1.05)) > 0.);
        }
    }
}
