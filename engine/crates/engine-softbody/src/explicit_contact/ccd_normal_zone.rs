//! Project closing motion while preserving transverse deformation.
//! A fixed supporting plane certifies the entire straight drift.
use super::super::ccd_vel::{shadow, Warm};
use super::{closest, CcdPair, CcdStats, DVec3, Vec3};
use std::collections::HashSet;

#[path = "ccd_normal_zone_group.rs"]
mod group;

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

type Node = (usize, usize);

struct Row {
    k: [Node; 4],
    w: [f64; 4],
    n: DVec3,
    gap: f64,
    fixed: [bool; 4],
    inverse: f64,
    closing: f64,
    travel_speed: f64,
}

impl Row {
    fn new(
        p: &CcdPair,
        x0: &State,
        vel: &State,
        mass: &[Vec<f32>],
        inv: &[Vec<f32>],
        h: f32,
    ) -> Option<Self> {
        let k = p.k.map(|(b, i)| (b, i as usize));
        for (i, &node @ (b, j)) in k.iter().enumerate() {
            if k[..i].contains(&node) || !inv[b][j].is_finite() || inv[b][j] < 0. {
                return None;
            }
        }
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
            return None;
        };
        let start = support(p.nn, x, n);
        let gap = start.min(f64::from(p.xi));
        if gap <= 0. {
            return None;
        }
        let m = k.map(|(b, i)| f64::from(mass[b][i]));
        let v = k.map(|(b, i)| vel[b][i].as_dvec3());
        let speed = (0..4).map(|i| w[i] * v[i].dot(n)).sum::<f64>();
        let fixed = k.map(|(b, i)| inv[b][i] == 0.);
        let eff_inv = (0..4)
            .filter(|&i| !fixed[i])
            .map(|i| w[i] * w[i] / m[i])
            .sum::<f64>();
        if !(eff_inv > 0. && eff_inv.is_finite()) {
            return None;
        }
        // Stop exactly at the existing gap, never increase a short gap.
        Some(Self {
            k,
            w,
            n,
            gap,
            fixed,
            inverse: eff_inv,
            travel_speed: (arm.length() - f64::from(p.xi)).max(0.) / f64::from(h),
            closing: -(speed + (arm.length() - gap) / f64::from(h)),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn certify_loaded(
        &self,
        p: &CcdPair,
        impulse: f64,
        pre: &State,
        vel: &State,
        post: &State,
        warm: &Warm,
        loss: &mut Option<super::ContactLoss>,
    ) -> bool {
        // Check complementarity on the actual stored velocities.
        // Dot products use f64. Each f32 velocity write costs at
        // most one ulp per component. Also account for cancellation
        // in v + dv when the normal speed is near zero.
        let normal = |state: &State| -> f64 {
            self.k
                .iter()
                .zip(self.w)
                .map(|(&(b, i), w)| w * self.n.dot(state[b][i].as_dvec3()))
                .sum()
        };
        let speed = normal(post);
        let error = self
            .k
            .iter()
            .zip(self.w)
            .map(|(&(b, i), w)| {
                let u = vel[b][i].as_dvec3();
                let v = post[b][i].as_dvec3();
                w.abs()
                    * (f64::from(f32::EPSILON) * v.abs()
                        + 16. * f64::EPSILON * (u.abs() + (v - u).abs()))
                    .dot(self.n.abs())
            })
            .sum::<f64>();
        let slack = speed + self.travel_speed;
        if !slack.is_finite() || slack < -error || (impulse > 0. && slack > error) {
            return false;
        }
        if warm.measure_rows && impulse > 0. {
            let prior = normal(vel) - normal(&warm.vf);
            let incoming = normal(pre);
            let work = 0.5 * impulse * (incoming + speed + prior);
            if work < loss.map_or(0., |l| l.work) {
                *loss = Some(super::ContactLoss {
                    nodes: p.k,
                    weights: self.w.map(|w| w as f32),
                    split: p.nn,
                    normal: self.n.as_vec3().to_array(),
                    prior,
                    pre: incoming,
                    post: speed,
                    impulse,
                    work,
                });
            }
        }
        true
    }

    // A prescribed moving surface requires a separate boundary work law.
    fn stationary_supports(
        &self,
        x0: &State,
        x1: &State,
        pre: &State,
        free: &State,
        vel: &State,
    ) -> bool {
        self.k.iter().zip(self.fixed).all(|(&(b, j), fixed)| {
            !fixed
                || (vel[b][j] == Vec3::ZERO
                    && x0[b][j] == x1[b][j]
                    && pre[b][j] == Vec3::ZERO
                    && free[b][j] == Vec3::ZERO)
        })
    }

    fn mobile(&self) -> impl Iterator<Item = Node> + '_ {
        self.k
            .into_iter()
            .zip(self.fixed)
            .filter_map(|(k, fixed)| (!fixed).then_some(k))
    }

    // A point on a shared edge can load two different triangles with
    // the exact same Jacobian. Compare the nonzero node vectors, not
    // just the normal or the determinant. Both faces still need their
    // own endpoint certificates. No tolerance for a nearby contact.
    fn same_load(&self, other: &Self) -> bool {
        let matches = |a: &Self, b: &Self| {
            a.k.iter().zip(a.w).all(|(k, w)| {
                w == 0.
                    || b.k
                        .iter()
                        .zip(b.w)
                        .any(|(l, u)| k == l && a.n * w == b.n * u)
            })
        };
        self.closing == other.closing
            && self.inverse == other.inverse
            && matches(self, other)
            && matches(other, self)
    }

    // A = J M^-1 J^T. A shared member contributes to both impulses.
    fn coupling(&self, other: &Self, mass: &[Vec<f32>]) -> f64 {
        let mut sum = 0.;
        for (i, &(b, k)) in self.k.iter().enumerate() {
            if self.fixed[i] {
                continue;
            }
            if let Some(j) = other.k.iter().position(|&node| node == (b, k)) {
                sum += self.w[i] * other.w[j] / f64::from(mass[b][k]);
            }
        }
        sum * self.n.dot(other.n)
    }
}

// Solve A j >= c, j >= 0, j·(A j - c) = 0. A simultaneous hit
// can release the weaker contact without ever pulling on it.
fn two(a: f64, b: f64, c: f64, u: f64, v: f64) -> Option<[f64; 2]> {
    if ![a, b, c, u, v].into_iter().all(f64::is_finite) || a <= 0. || b <= 0. {
        return None;
    }
    if u <= 0. && v <= 0. {
        return Some([0., 0.]);
    }
    let det = a * b - c * c;
    if !(det > f64::EPSILON.sqrt() * a * b) {
        return None;
    }
    if u > 0. && c * (u / a) >= v {
        return Some([u / a, 0.]);
    }
    if v > 0. && c * (v / b) >= u {
        return Some([0., v / b]);
    }
    let j = [(b * u - c * v) / det, (a * v - c * u) / det];
    j.iter().all(|&x| x > 0.).then_some(j)
}

fn solve_group(group: &[usize], rows: &[Row], mass: &[Vec<f32>], moving: bool) -> Option<Vec<f64>> {
    let a = &rows[group[0]];
    if group.len() > 2 {
        return group::solve(group, rows, mass);
    }
    let mut j = vec![0.; group.len()];
    if group.len() == 2 {
        let b = &rows[group[1]];
        if moving && a.same_load(b) {
            // Only the sum is determined. Equal shares preserve
            // symmetry and seed both records without doubling J.
            j[..2].fill(0.5 * a.closing / a.inverse);
        } else {
            let Some(solution) = two(
                a.inverse,
                b.inverse,
                a.coupling(b, mass),
                a.closing,
                b.closing,
            ) else {
                return None;
            };
            j[..2].copy_from_slice(&solution);
        }
    } else {
        j[0] = a.closing / a.inverse;
    }
    Some(j)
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
    solve(
        pairs, x0, x1, vel, mass, inv, h, st, collide, pre, warm, false,
    )
}

// A previous impulse estimate must not determine how much a loaded
// stack separates. Solve simultaneous closed constraints directly from
// free velocities before a separating iterate can empty the hit list.
#[allow(clippy::too_many_arguments)]
pub(super) fn solve(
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
    loaded: bool,
) -> bool {
    if pre.len() != vel.len() || warm.vf.len() != vel.len() {
        return false;
    }
    let hits = collide(x1);
    if hits.is_empty() || (loaded && hits.len() < 2) {
        return false;
    }
    let (mut end, mut post) = (x1.to_vec(), vel.to_vec());
    // A late hit can join two previously independent groups.
    let limit = if loaded {
        crate::normal_system::DENSE_LIMIT
    } else {
        group::LIMIT
    };
    let mut owners = std::collections::BTreeMap::<Node, usize>::new();
    let mut rows = Vec::<Row>::with_capacity(hits.len());
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &(q, _) in &hits {
        let p = &pairs[q];
        if !(2..=3).contains(&p.nn) {
            return false;
        }
        let Some(row) = Row::new(p, x0, vel, mass, inv, h) else {
            return false;
        };
        if loaded
            && (row.fixed.contains(&true) || (row.travel_speed > 0. && row.gap < f64::from(p.xi)))
        {
            return false;
        }
        if !row.stationary_supports(x0, x1, pre, &warm.vf, vel) {
            return false;
        }
        let mut group: Option<usize> = None;
        // Stationary supports cannot transmit motion between rows.
        for node in row.mobile() {
            if let Some(&id) = owners.get(&node) {
                if let Some(g) = group {
                    if g != id {
                        if groups[g].len() + groups[id].len() >= limit {
                            return false;
                        }
                        for index in std::mem::take(&mut groups[id]) {
                            for key in rows[index].mobile() {
                                owners.insert(key, g);
                            }
                            groups[g].push(index);
                        }
                    }
                } else {
                    group = Some(id);
                }
            }
        }
        let id = group.unwrap_or_else(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        if groups[id].len() >= limit {
            return false;
        }
        for key in row.mobile() {
            owners.insert(key, id);
        }
        groups[id].push(rows.len());
        rows.push(row);
    }
    groups.retain(|g| !g.is_empty());
    if loaded && groups.iter().all(|g| g.len() == 1) {
        return false;
    }
    let mut certified = HashSet::new();
    let mut impulses = Vec::with_capacity(hits.len());
    let mut reaction = DVec3::ZERO;
    let mut loss = st.largest_loss;
    for group in &groups {
        // An isolated hit with travel remaining has its own scalar
        // bound. It cannot unload a separate, already touching stack.
        // Keep coupled finite-flight systems on the time-of-impact path.
        if loaded && group.len() > 1 && group.iter().any(|&i| rows[i].travel_speed != 0.) {
            return false;
        }
        let a = &rows[group[0]];
        let Some(j) = solve_group(group, &rows, mass, warm.moving_enabled) else {
            return false;
        };
        let total = j[..group.len()].iter().sum::<f64>();
        if j.iter().any(|&x| !(x as f32).is_finite() || x < 0.) || total <= 0. {
            return false;
        }
        let mut delta = std::collections::BTreeMap::<Node, DVec3>::new();
        let origin = x0[a.k[0].0][a.k[0].1].as_dvec3();
        let (mut linear, mut angular) = (DVec3::ZERO, DVec3::ZERO);
        let mut radius = 0.0_f64;
        for (&index, impulse) in group.iter().zip(j.iter().copied()) {
            let r = &rows[index];
            for (&key @ (b, i), w) in r.k.iter().zip(r.w) {
                if inv[b][i] == 0. {
                    // Book the Jacobian share, never infer a balancing
                    // reaction from the measured change in momentum.
                    let dp = r.n * (impulse * w);
                    let arm = x0[b][i].as_dvec3() - origin;
                    reaction += dp;
                    linear += dp;
                    angular += arm.cross(dp);
                    radius = radius.max(arm.length());
                    continue;
                }
                *delta.entry(key).or_default() += r.n * (impulse * w / f64::from(mass[b][i]));
            }
        }
        let (mut dk, mut work) = (0., 0.);
        for ((b, i), dv) in delta {
            let v = vel[b][i].as_dvec3();
            let out = (v + dv).as_vec3();
            post[b][i] = out;
            end[b][i] += (out - vel[b][i]) * h;
            if !end[b][i].is_finite() {
                return false;
            }
            let m = f64::from(mass[b][i]);
            let dp = (out.as_dvec3() - v) * m;
            let r = x0[b][i].as_dvec3() - origin;
            let drifted = end[b][i].as_dvec3() - origin;
            radius = radius.max(r.length());
            linear += dp;
            angular += (drifted.cross(out.as_dvec3()) - r.cross(v)) * m;
            let twice_mid = out.as_dvec3() + v;
            dk += dp.dot(twice_mid);
            work += dp.dot(twice_mid + pre[b][i].as_dvec3() - warm.vf[b][i].as_dvec3());
        }
        let budget = 8. * f64::from(f32::EPSILON) * total;
        if !(dk <= 0.
            && work <= 0.
            && linear.length() <= budget
            && angular.length() <= budget * radius)
        {
            return false;
        }
        for (&index, impulse) in group.iter().zip(j.iter().copied()) {
            let q = hits[index].0;
            let p = &pairs[q];
            let r = &rows[index];
            if support(p.nn, r.k.map(|(b, i)| end[b][i].as_dvec3()), r.n) < r.gap {
                return false;
            }
            certified.insert(q);
            if loaded && !r.certify_loaded(p, impulse, pre, vel, &post, warm, &mut loss) {
                return false;
            }
            if impulse > 0. {
                impulses.push((p.k, impulse as f32));
            }
        }
    }
    if collide(&end).iter().any(|(q, _)| !certified.contains(q))
        || shadow(&post, pre, mass, &warm.vf) > shadow(vel, pre, mass, &warm.vf)
    {
        return false;
    }
    if warm.measure_rows {
        st.fixed_row_impulse += reaction;
    }
    if loaded {
        st.largest_loss = loss;
        st.rounds += 1;
        st.hits += hits.len() as u64;
        st.exact += groups.len() as u64;
        st.exact_rows += rows.len() as u64;
    } else {
        st.zones += groups.len() as u64;
        st.zone_nodes += rows.iter().flat_map(|r| r.k).collect::<HashSet<_>>().len() as u64;
    }
    warm.touched_next.extend(impulses.iter().map(|&(k, _)| k));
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

#[path = "ccd_independent.rs"]
pub(super) mod independent;
