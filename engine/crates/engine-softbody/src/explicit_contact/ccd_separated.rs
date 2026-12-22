use super::{relin_share, Ctx, VRow, Warm};
use glam::Vec3;

// Each corner difference dotted with a fixed axis is affine in time.
// A bound at both ends therefore applies throughout the drift, and
// convexity extends the bound to every point on both features.
fn separated(nn: usize, a: [Vec3; 4], b: [Vec3; 4], axis: Vec3, gap: f32) -> bool {
    let Some(n) = axis.as_dvec3().try_normalize() else {
        return false;
    };
    gap > 0.
        && [a, b].iter().all(|p| {
            (0..nn).all(|i| {
                (nn..4).all(|j| (p[j].as_dvec3() - p[i].as_dvec3()).dot(n) >= f64::from(gap))
            })
        })
}

impl Ctx<'_> {
    // Rigid projection pins the entire zone when even one member is fixed.
    // On the last round retain a settled, supported solve only with a
    // common separating plane over every row's full drift. The caller
    // also tests all candidates again, including newly redirected hits.
    pub(super) fn supported_drift(&self, rows: &[VRow], end: &[Vec<Vec3>]) -> bool {
        let mut anchored = false;
        for r in rows {
            let pair = &self.pairs[r.q];
            if !matches!(pair.nn, 2 | 3) {
                return false;
            }
            let a = r.k.map(|(b, j)| self.x0[b][j as usize]);
            let b = r.k.map(|(b, j)| end[b][j as usize]);
            for j in 0..4 {
                if self.mi(r.k[j]) == 0. {
                    if a[j] != b[j] {
                        return false;
                    }
                    // Relisting a loaded row may need zero extra impulse.
                    anchored |= r.w[j] != 0.;
                }
            }
            let gap = relin_share() * r.s0.min(pair.xi);
            if separated(pair.nn, a, b, r.n, gap) {
                continue;
            }
            // A small error in the closest-point normal can grow across
            // a wide triangle. Try its plane, with exactly the same bound.
            if pair.nn != 3 {
                return false;
            }
            let n = (a[1] - a[0]).cross(a[2] - a[0]);
            if !separated(3, a, b, n * n.dot(r.n).signum(), gap) {
                return false;
            }
        }
        anchored
    }

    pub(super) fn separate_settled(
        &self,
        rows: &[VRow],
        end: &[Vec<Vec3>],
        vel: &[Vec<Vec3>],
        warm: &mut Warm,
    ) {
        let l: Vec<_> = rows.iter().map(|r| r.l).collect();
        let prec = self.precision(rows, &l, vel);
        let groups = self.clusters(rows);
        let mut blocked = vec![false; rows.len()];
        let mut accepted = Vec::new();
        for (r, group) in rows.iter().zip(groups) {
            if !self.row_settled(r, r.l, vel, &prec) {
                blocked[group] = true;
                continue;
            }
            let a = r.k.map(|(v, i)| self.x0[v][i as usize]);
            let b = r.k.map(|(v, i)| end[v][i as usize]);
            let pair = &self.pairs[r.q];
            let gap = relin_share() * r.s0.min(pair.xi);
            let (weighted, _, actual) = self.end_gaps(r, b);
            if self.sweep_passes(r, a, b, weighted.min(actual), warm)
                && separated(pair.nn, a, b, r.n, gap)
            {
                // Checked by exact endpoint equality on every subsequent relist.
                accepted.push((group, r.q, b));
            } else {
                blocked[group] = true;
            }
        }
        for (group, q, b) in accepted {
            if !blocked[group] {
                warm.separated.push((q, b));
            }
        }
    }
}

#[test]
fn all_corners_must_stay_on_the_same_side() {
    for nn in [2, 3] {
        let mut p = [Vec3::X, Vec3::Y, -Vec3::X, -Vec3::Y];
        p[nn..].iter_mut().for_each(|v| v.z = 1.);
        let mut q = p.map(|v| v + Vec3::X * 10.);
        assert!(separated(nn, p, q, Vec3::Z, 1.));
        q[0].z = 1.25;
        assert!(!separated(nn, p, q, Vec3::Z, 0.5));
        assert!(!separated(nn, q, p, Vec3::Z, 0.5));
    }
}
