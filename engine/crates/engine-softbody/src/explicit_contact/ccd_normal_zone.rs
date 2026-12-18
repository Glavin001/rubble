//! A residual single-pair zone need
//! not become rigid. Project only the approach, conserving its transverse
//! deformation. A fixed supporting plane certifies the entire straight
//! drift. Leave the regular impact-zone solver untouched if any test fails.
use super::super::ccd_vel::{shadow, Warm};
use super::{closest, CcdPair, CcdStats, DVec3, Vec3};
use std::collections::HashSet;

type State = [Vec<Vec3>];

// The minimum of the vertex-pair projections bounds every convex pair.
// Each projection is affine in time, so checking both endpoints suffices.
fn support(nn: usize, x: [DVec3; 4], axis: DVec3) -> f64 {
    let mut gap = f64::INFINITY;
    for a in &x[..nn] {
        for b in &x[nn..] {
            gap = gap.min((*b - *a).dot(axis));
        }
    }
    gap
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project(
    pairs: &[CcdPair],
    x0: &State,
    x1: &mut State,
    vel: &mut State,
    mass: &[Vec<f32>],
    inv: &[Vec<f32>],
    h: f32,
    st: &mut CcdStats,
    collide: &dyn Fn(&State) -> Vec<(usize, f32)>,
    pre: &State,
    warm: &mut Warm,
) -> bool {
    if pre.len() != vel.len() || warm.vf.len() != vel.len() {
        return false;
    }
    let hits = collide(x1);
    if hits.is_empty() {
        return false;
    }
    let (mut end, mut post) = (x1.to_vec(), vel.to_vec());
    let mut used = HashSet::new();
    let mut certified = HashSet::new();
    let mut impulses = Vec::with_capacity(hits.len());
    for &(q, _) in &hits {
        let p = &pairs[q];
        if !(2..=3).contains(&p.nn)
            || p.k
                .iter()
                .any(|&(b, i)| !used.insert((b, i)) || inv[b][i as usize] <= 0.)
        {
            return false;
        }
        let k = p.k.map(|(b, i)| (b, i as usize));
        let x = k.map(|(b, i)| x0[b][i]);
        let (w, _) = closest(p.nn, x);
        // Normalise the two barycentric sums separately in f64. Apply J
        // along the line joining these very points, giving zero net torque.
        let mut w = w.map(f64::from);
        for side in [0..p.nn, p.nn..4] {
            let sum = w[side.clone()].iter().sum::<f64>().abs();
            for v in &mut w[side] {
                *v /= sum;
            }
        }
        let x = x.map(|a| a.as_dvec3());
        let arm = (0..4).map(|i| (x[i] - x[0]) * w[i]).sum::<DVec3>();
        let Some(n) = arm.try_normalize() else {
            return false;
        };
        let start = support(p.nn, x, n);
        let gap = start.min(f64::from(p.xi));
        if gap <= 0. {
            return false;
        }
        let m = k.map(|(b, i)| f64::from(mass[b][i]));
        let v = k.map(|(b, i)| vel[b][i].as_dvec3());
        let speed = (0..4).map(|i| w[i] * v[i].dot(n)).sum::<f64>();
        let eff_inv = (0..4).map(|i| w[i] * w[i] / m[i]).sum::<f64>();
        // Stop exactly at the existing gap, never increase a short gap.
        let impulse = -(speed + (arm.length() - gap) / f64::from(h)) / eff_inv;
        if !(impulse as f32).is_finite() || impulse <= 0. {
            return false;
        }
        let (mut dk, mut work) = (0., 0.);
        let (mut linear, mut angular) = (DVec3::ZERO, DVec3::ZERO);
        let mut radius = 0.0_f64;
        for (j, (b, i)) in k.into_iter().enumerate() {
            let out = (v[j] + n * (impulse * w[j] / m[j])).as_vec3();
            post[b][i] = out;
            end[b][i] += (out - vel[b][i]) * h;
            if !end[b][i].is_finite() {
                return false;
            }
            // Test the actual stored f32 response. A KE drop alone does
            // not rule out positive work over the staggered beam kick.
            let dp = (out.as_dvec3() - v[j]) * m[j];
            let r = x[j] - x[0];
            let drifted = end[b][i].as_dvec3() - x[0];
            radius = radius.max(r.length());
            linear += dp;
            angular += (drifted.cross(out.as_dvec3()) - r.cross(v[j])) * m[j];
            let twice_mid = out.as_dvec3() + v[j];
            dk += dp.dot(twice_mid);
            work += dp.dot(twice_mid + pre[b][i].as_dvec3() - warm.vf[b][i].as_dvec3());
        }
        // A tiny impulse can round away on one side. Limit any
        // imbalance to f32 arithmetic on the impulse itself, not on
        // the whole body's possibly much larger momentum.
        let budget = 8. * f64::from(f32::EPSILON) * impulse;
        if !(dk <= 0.
            && work <= 0.
            && linear.length() <= budget
            && angular.length() <= budget * radius)
            || support(p.nn, k.map(|(b, i)| end[b][i].as_dvec3()), n) < gap
        {
            return false;
        }
        certified.insert(q);
        impulses.push((p.k, impulse as f32));
    }
    if collide(&end).iter().any(|(q, _)| !certified.contains(q))
        || shadow(&post, pre, mass, &warm.vf) > shadow(vel, pre, mass, &warm.vf)
    {
        return false;
    }
    st.zones += hits.len() as u64;
    st.zone_nodes += used.len() as u64;
    warm.touched_next
        .extend(hits.iter().map(|&(q, _)| pairs[q].k));
    // As for the ordinary rows, retain the solved impulse as a
    // warm-start seed only after the entire proposal has passed.
    if std::env::var("DAT_NOWARM").is_err() {
        for (k, impulse) in impulses {
            *warm.next.entry(k).or_default() += impulse;
        }
    }
    x1.clone_from_slice(&end);
    vel.clone_from_slice(&post);
    true
}

#[cfg(test)]
#[path = "ccd_normal_zone_tests.rs"]
mod tests;
