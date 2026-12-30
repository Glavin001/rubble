//! Frictionless normal impact at coincident vertices of ideal elastic skins.
//! Apply a single impulse per independent degree of freedom before solving
//! the remaining constraints. The complete triangle and edge sweep still
//! runs on the resulting paths, including contacts within each object.
use super::{Dat, ExplicitBeams, Rec, Vec3, STEP};
use crate::explicit_beams::ExplicitKind;
use std::collections::{BTreeMap, BTreeSet};

impl Dat {
    /// Recognize the lossless limit of the beam law (both representations
    /// of "unbounded" occur on import). Never infer this from instantaneous
    /// stress. A yielding member below yield remains a yielding member.
    pub(in crate::explicit_contact) fn elastic(&self, v: &ExplicitBeams) -> bool {
        self.ccd_rounds > 0
            && self.penalty == 0.
            && !self.paint
            && !v.triangles.is_empty()
            && v.beams.iter().any(|b| b.k > 0.)
            && v.contact_offset.iter().all(|&h| h == 0.)
            && v.beams
                .iter()
                .filter(|b| {
                    !matches!(
                        b.kind,
                        ExplicitKind::JbeamAeroTri | ExplicitKind::JbeamAeroTri2
                    )
                })
                .all(|b| {
                    matches!(b.kind, ExplicitKind::Plain | ExplicitKind::JbeamPlain)
                        && !b.broken
                        && b.c == 0.
                        && b.strength >= f32::MAX
                        && b.gate >= f32::MAX
                })
    }
}

type Key = (usize, usize);

// Match a vertex on the opposing triangle within coordinate roundoff.
// A barycentric near miss or an edge shared by two incident triangles
// must never be turned into an extra point-mass collision.
fn witness(r: &Rec, x: &[Vec<Vec3>], next: &[Vec<Vec3>], gap: f32) -> Option<(Key, Key, Vec3)> {
    if r.nn != 3 || r.k[0].0 == r.k[3].0 || r.d > 0. {
        return None;
    }
    let [p, q, t, point] = r.k.map(|(a, i)| x[a][i as usize]);
    let mut n = (q - p).cross(t - p).try_normalize()?;
    if r.n.dot(n) < 0. {
        n = -n;
    }
    let (b, l) = r.k[3];
    let l = l as usize;
    for &(a, i) in &r.k[..3] {
        let i = i as usize;
        let delta = point - x[a][i];
        let d = delta.dot(n);
        let eps = 8. * f32::EPSILON * point.abs().max_element().max(1.);
        if d <= eps || (delta - n * d).length() > eps {
            continue;
        }
        // Require an actual point approach within the continuous solver's
        // gap on this step, including any tangential motion.
        let step = (next[b][l] - next[a][i]) - delta;
        if step.dot(n) >= 0. {
            continue;
        }
        let at = (-delta.dot(step) / step.length_squared()).clamp(0., 1.);
        if (delta + step * at).length() <= gap {
            return Some(((a, i), (b, l), n));
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
pub(super) fn impulses(
    recs: &[Rec],
    x: &[Vec<Vec3>],
    next: &mut [Vec<Vec3>],
    v: &mut [Vec<Vec3>],
    im: &[Vec<f32>],
    pre: &[Vec<(Vec3, Vec3)>],
    gap: f32,
    bodies: &[bool],
) -> u64 {
    let mut pairs = BTreeMap::new();
    let mut busy = BTreeSet::new();
    for r in recs {
        if !bodies[r.k[0].0] || !bodies[r.k[3].0] {
            continue;
        }
        if let Some((a, b, n)) = witness(r, x, next, gap) {
            for (i, j) in [(a, b), (b, a)] {
                if pairs
                    .insert(i, (j, if i == a { n } else { -n }))
                    .is_some_and(|(other, _)| other != j)
                {
                    busy.insert(i);
                }
            }
        }
    }
    let mut count = 0;
    for (&left, &(right, n)) in &pairs {
        if left >= right || busy.contains(&left) || busy.contains(&right) {
            continue;
        }
        let ((a, i), (b, l)) = (left, right);
        let u = (v[b][l] - v[a][i]).dot(n);
        let old = (pre[b][l].1 - pre[a][i].1).dot(n);
        let inv = im[a][i] + im[b][l];
        if u >= 0. || old >= 0. || inv == 0. {
            continue;
        }
        // Kick-drift work = J*(u_before_kick + u_after_impulse)/2.
        // Newton reflection of the pre-kick speed makes it zero. Reflecting
        // the free *post-kick* speed instead adds work to a pressed surface.
        let impulse = n * ((-old - u) / inv);
        for (a, i, sign) in [(a, i, -1.), (b, l, 1.)] {
            let dv = impulse * (sign * im[a][i]);
            v[a][i] += dv;
            next[a][i] += dv * STEP;
        }
        count += 1;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    fn impact(inverse_mass: f32, before: f32, kicked: f32, tangent: f32) -> (Vec3, Vec3, u64) {
        let x = vec![vec![Vec3::ZERO, Vec3::X, Vec3::Z], vec![Vec3::Y * 0.001]];
        let mut v = vec![vec![Vec3::ZERO; 3], vec![Vec3::new(tangent, kicked, 0.)]];
        let mut next = x.clone();
        next[1][0] += STEP * v[1][0];
        let pre = vec![
            vec![(Vec3::ZERO, Vec3::ZERO); 3],
            vec![(Vec3::ZERO, Vec3::Y * before)],
        ];
        let record = || {
            Rec::new(
                &[(0, 0), (0, 1), (0, 2)],
                &[1., 0., 0.],
                &[(1, 0)],
                &[1.],
                x[0][0],
                x[1][0],
                &[vec![], vec![]],
            )
        };
        let im = vec![vec![inverse_mass; 3], vec![1.]];
        let count = impulses(
            &[record(), record()],
            &x,
            &mut next,
            &mut v,
            &im,
            &pre,
            0.0005,
            &[true, true],
        );
        (v[0][0], v[1][0], count)
    }

    #[test]
    fn oblique_duplicate_rows_apply_one_normal_impulse() {
        let (a, b, count) = impact(0.5, -4., -5., 0.5);
        assert_eq!(count, 1);
        assert_eq!(2. * a + b, Vec3::new(0.5, -5., 0.));
        assert_eq!(b.y - a.y, 4.);
        assert_eq!(b.x, 0.5);
        assert_eq!(a.x, 0.);
    }

    #[test]
    fn elastic_wall_does_not_return_a_support_force_as_extra_speed() {
        let (a, b, count) = impact(0., -3., -5., 0.);
        assert_eq!((a, b, count), (Vec3::ZERO, Vec3::Y * 3., 1));
        assert_eq!(impact(0., 0., -5., 0.).2, 0);
        assert_eq!(impact(0., -3., 2., 0.).2, 0);
        assert_eq!(impact(0., -3., -3., 12.).2, 0);
    }
}
