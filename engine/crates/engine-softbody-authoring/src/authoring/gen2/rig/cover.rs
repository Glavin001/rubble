//! Restore a skin point skipped by a cap across a curved bumper.
//! The collision mesh and load-bearing links share the existing nodes.
//! Split both incident faces together so no T-junction remains.
use super::*;

pub(super) fn refine(r: &mut Rig) {
    for i in 0..r.car.nodes.len() {
        let car = &r.car;
        let part = car.nodes[i].part;
        if !matches!(part, Part::BumperF | Part::BumperR)
            || !r.skin[i]
            || car.tris.iter().any(|t| t.n.contains(&i))
        {
            continue;
        }
        let linked = |j: usize| {
            car.nodes[j].part == part
                && r.skin[j]
                && car
                    .beams
                    .iter()
                    .any(|b| [b.a, b.b] == [i, j] || [b.a, b.b] == [j, i])
        };
        let mut splits = Vec::new();
        for (k, t) in car.tris.iter().enumerate() {
            for j in 0..3 {
                let (a, b, c) = (t.n[j], t.n[(j + 1) % 3], t.n[(j + 2) % 3]);
                if !linked(a) || !linked(b) {
                    continue;
                }
                let d = r.g(b) - r.g(a);
                let p = r.g(i) - r.g(a);
                let f = p.dot(d) / d.length_squared();
                // As in cover_bare, only fill near the original skin.
                if !(0.0 < f && f < 1.0 && (p - f * d).length() < 0.03) {
                    continue;
                }
                splits.push((k, a, b, c));
            }
        }
        let [(k, a, b, c), (l, d, e, f)] = splits[..] else {
            continue;
        };
        if a != e || b != d || c == f {
            continue;
        }
        let mut placed: Vec<_> = car
            .tris
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != k && *index != l)
            .map(|(_, t)| t.clone())
            .collect();
        let patch = [
            (k, [a, i, c]),
            (k, [i, b, c]),
            (l, [d, i, f]),
            (l, [i, e, f]),
        ];
        let normal = |ids: [usize; 3]| {
            let [x, y, z] = ids.map(|u| r.g(u));
            (y - x).cross(z - x)
        };
        if !patch.iter().all(|&(idx, n)| {
            let original = &car.tris[idx];
            if normal(n).dot(normal(original.n)) <= 0.
                || bridge_folds_or_crosses(r, n, false, &placed)
                || near_skin(r, n, &placed)
            {
                return false;
            }
            placed.push(Tri {
                n,
                ..original.clone()
            });
            true
        }) {
            continue;
        }
        for (idx, u, v, w) in [(k, a, b, c), (l, d, e, f)] {
            r.car.tris[idx].n = [u, i, w];
            r.car.tris.push(Tri {
                n: [i, v, w],
                ..r.car.tris[idx].clone()
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn patch(height: f32) -> Rig {
        let mut r = Rig {
            car: Car::default(),
            member: vec![],
            skin: vec![],
            axle_f: 0.,
        };
        let part = Part::BumperF;
        for p in [
            [-0.1, 0., 0.],
            [0.1, 0., 0.],
            [0., 0.1, 0.],
            [0., -0.1, 0.],
            [0., 0., height],
        ] {
            r.node(
                &format!("point{}", r.car.nodes.len()),
                p.into(),
                part,
                None,
                true,
            );
        }
        for j in [0, 1] {
            r.car.beam(4, j, Role::Web, part);
        }
        for (n, group) in [([0, 1, 2], "top"), ([1, 0, 3], "bottom")] {
            r.car.tris.push(Tri {
                n,
                part,
                group: Some(group.into()),
                sub: Some("cover".into()),
                inner: false,
            });
        }
        r
    }

    #[test]
    fn split_preserves_winding_ownership_and_structure() {
        let mut r = patch(0.012);
        for _ in 0..2 {
            refine(&mut r);
            assert_eq!(
                (r.car.nodes.len(), r.car.beams.len(), r.car.tris.len()),
                (5, 2, 4)
            );
            // Each pair retains the directed outer boundary and retirement group.
            for (t, n) in r
                .car
                .tris
                .iter()
                .zip([[0, 4, 2], [1, 4, 3], [4, 1, 2], [4, 0, 3]])
            {
                assert_eq!(t.n, n);
                assert_eq!(
                    t.group.as_deref(),
                    Some(if n[2] == 2 { "top" } else { "bottom" })
                );
                assert_eq!(t.sub.as_deref(), Some("cover"));
                assert_eq!(t.part, Part::BumperF);
                assert!(!t.inner);
            }
        }
    }

    #[test]
    fn leave_ambiguous_or_unsupported_edges_alone() {
        for case in 0..5 {
            let mut r = patch(if case == 0 { 0.04 } else { 0.012 });
            match case {
                1 => {
                    r.car.tris.pop();
                }
                2 => r.car.tris[1].n.swap(0, 1),
                3 => r.car.tris.push(r.car.tris[0].clone()),
                4 => {
                    r.car.beams.pop();
                }
                _ => {}
            }
            let topology = |r: &Rig| r.car.tris.iter().map(|t| t.n).collect::<Vec<_>>();
            let original = topology(&r);
            refine(&mut r);
            assert_eq!(topology(&r), original, "case {case}");
        }
    }
}
