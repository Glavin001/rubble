//! Fit the bend in the leading edge between the grille and the lamp.
//! The existing station can lie on the paint while the chord cuts well
//! inside the shoulder. Sample the finished lip on both sides. Move one
//! mirrored station or refit the endpoint heights and depths too, without adding mass points, faces or connectivity.
use super::{commit, lip, DVec3, Draft, MIN_BEAM};

fn miss(a: DVec3, knee: DVec3, b: DVec3, samples: &[DVec3]) -> f64 {
    samples
        .iter()
        .map(|p| {
            let (l, r) = if p.x < knee.x { (a, knee) } else { (knee, b) };
            p.distance(l.lerp(r, (p.x - l.x) / (r.x - l.x)))
        })
        .fold(0., f64::max)
}

fn mirror(p: DVec3) -> DVec3 {
    DVec3::new(-p.x, p.y, p.z)
}

pub(super) fn fit(
    d: &mut Draft,
    g: usize,
    section: &[[DVec3; 3]],
    span: bool,
) -> Result<String, String> {
    let own = d.of(g);
    let mut rim: Vec<_> = own
        .iter()
        .copied()
        .filter(|&i| {
            let p = d.p(i);
            p.x > 0.
                && d.nodes[i].contact
                && !own.iter().any(|&j| {
                    let q = d.p(j);
                    j != i && d.nodes[j].contact && q.x >= p.x && q.z >= p.z
                })
        })
        .collect();
    rim.sort_by(|&i, &j| d.p(i).x.total_cmp(&d.p(j).x));
    let [.., l, i, r] = rim.as_slice() else {
        return Err("need three distinct hood shoulder stations".into());
    };
    let (a, old, b) = (d.p(*l), d.p(*i), d.p(*r));
    let j = d.mirror(*i).ok_or("missing opposite hood shoulder")?;
    if !own.contains(&j) || !d.nodes[j].contact {
        return Err("asymmetric hood shoulder".into());
    }
    // Compare the worst 3-D miss at equal lateral stations, including
    // the fixed endpoints. Real coachwork need not be perfectly symmetric.
    let mut left = Vec::new();
    let mut right = Vec::new();
    for k in 0..=64 {
        let x = a.x + (b.x - a.x) * k as f64 / 64.;
        left.push(lip(section, x).ok_or("missing left hood section")?);
        right.push(mirror(
            lip(section, -x).ok_or("missing right hood section")?,
        ));
    }
    let before = miss(a, old, b, &left).max(miss(a, old, b, &right));
    let mut next: Vec<_> = d.nodes.iter().map(|n| n.pos).collect();
    let mut changed = vec![*i, j];
    if span {
        for (idx, t) in [(*l, 0), (*r, left.len() - 1)] {
            let opposite = d.mirror(idx).ok_or("missing opposite hood endpoint")?;
            if !own.contains(&opposite) || !d.nodes[opposite].contact {
                return Err("asymmetric hood endpoint".into());
            }
            next[idx] = super::round((left[t] + right[t]) * 0.5);
            next[opposite] = mirror(next[idx]);
            changed.extend([idx, opposite]);
        }
    }
    let (a, b) = (next[*l], next[*r]);
    let error = |q| miss(a, q, b, &left).max(miss(a, q, b, &right));

    let mut best = (before, old);
    for (&u, &v) in left.iter().zip(&right) {
        let q = super::round((u + v) * 0.5);
        if q.x <= a.x || q.x >= b.x || a.distance(q) < MIN_BEAM || b.distance(q) < MIN_BEAM {
            continue;
        }
        let e = error(q);
        if e < best.0 {
            best = (e, q)
        }
    }
    if best.0 >= before {
        return Err(format!(
            "no improvement possible on {} ({} mm)",
            d.nodes[*i].name,
            before * 1000.
        ));
    }
    next[*i] = best.1;
    next[j] = mirror(best.1);
    let changes = commit(d, &own, &next, changed)?;
    Ok(format!(
        "hood shoulder fit, maximum sampled lip error {:.2} to {:.2} mm, {}",
        before * 1000.,
        best.0 * 1000.,
        changes.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curved() -> (Draft, Vec<[DVec3; 3]>) {
        let mut d = Draft::default();
        let a = DVec3::new(0.2, 0.8, 0.6);
        let bend = DVec3::new(0.5, 0.8, 0.45);
        let b = DVec3::new(0.6, 0.9, 0.3);
        let mut section = Vec::new();
        for side in ["l", "r"] {
            let reflect = |p| if side == "l" { p } else { mirror(p) };
            for (name, p) in [("inner", a), ("knee", a.lerp(bend, 0.5)), ("outer", b)] {
                d.node(0, format!("{name}{side}"), reflect(p), true);
            }
            section.push([a, bend, b].map(reflect));
        }
        (d, section)
    }

    #[test]
    fn a_point_on_the_paint_can_have_the_wrong_chord() {
        let (mut d, section) = curved();
        assert_eq!(lip(&section, d.p(1).x), Some(d.p(1)));
        let before: Vec<_> = d.of(0).into_iter().map(|i| d.p(i)).collect();
        fit(&mut d, 0, &section, false).unwrap();
        assert_eq!(d.p(1), section[0][1]);
        assert_eq!(d.mirror(1), Some(4));
        assert_eq!(d.nodes.len(), 6);
        for i in [0, 2, 3, 5] {
            assert_eq!(before[i], d.p(i));
        }
    }

    #[test]
    fn matched_endpoints_retain_spacing_and_recover_depth() {
        let (mut d, section) = curved();
        for i in [0, 2, 3, 5] {
            d.move_node(i, d.p(i) - DVec3::Z * 0.02);
        }
        fit(&mut d, 0, &section, true).unwrap();
        for i in 0..3 {
            assert_eq!(d.p(i), section[0][i]);
            assert_eq!(d.mirror(i), Some(i + 3));
        }
    }

    #[test]
    fn incomplete_lip_rejects_the_fit_before_mutating_either_side() {
        let (mut d, section) = curved();
        let before: Vec<_> = d.of(0).into_iter().map(|i| d.p(i)).collect();
        assert!(fit(&mut d, 0, &section[..1], true).is_err());
        for (i, p) in before.into_iter().enumerate() {
            assert_eq!(d.p(i), p);
        }
    }
}
