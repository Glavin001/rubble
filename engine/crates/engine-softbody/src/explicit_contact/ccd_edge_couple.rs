//! Apply the normal at the crossing, at material points from the crossing.
//! At kick time their lines of action can be offset. Remove the spurious
//! torque with the minimum kinetic-norm change at fixed impulse per body.
//! A pure couple gives no resultant, so sliding cannot receive a net
//! tangential impulse. I is the sum of patch inertias about their own COM.
use super::*;
pub(super) fn balance(ctx: &Ctx<'_>, col: &mut Column) -> bool {
    let mut centers = BTreeMap::<usize, (DVec3, f64)>::new();
    let Some(&key) = col.keys().next() else {
        return false;
    };
    let origin = at(ctx.x0, key).as_dvec3();
    let x = |k| at(ctx.x0, k).as_dvec3() - origin;
    let mut moment = DVec3::ZERO;
    for (&key, &f) in col.iter() {
        let inv = ctx.mi(key) as f64;
        if inv <= 0. {
            return false;
        }
        let center = centers.entry(key.0).or_default();
        center.0 += x(key) / inv;
        center.1 += 1. / inv;
        moment += x(key).cross(f);
    }
    if moment.length_squared() < 1e-28 {
        return true;
    }
    let offset = |k: Node| x(k) - centers[&k.0].0 / centers[&k.0].1;
    let mut inertia = glam::DMat3::ZERO;
    for &k in col.keys() {
        let r = offset(k);
        inertia += (glam::DMat3::IDENTITY * r.length_squared()
            - glam::DMat3::from_cols(r * r.x, r * r.y, r * r.z))
            * (1. / f64::from(ctx.mi(k)));
    }
    let scale = inertia.x_axis.x + inertia.y_axis.y + inertia.z_axis.z;
    if inertia.determinant() <= 32. * f64::EPSILON * scale.powi(3) {
        return false;
    }
    let correction = inertia.inverse() * moment;
    for (&k, f) in col.iter_mut() {
        *f -= correction.cross(offset(k)) / f64::from(ctx.mi(k));
    }
    true
}

#[test]
fn normal_couple_cancels_moment_without_side_force() {
    // The second rod takes +Z at x=2. Its own axis Y cannot
    // absorb that -2Y torque. Only the X rod can supply +2Y.
    for base in [Vec3::ZERO, Vec3::splat(1024.)] {
        let center = base + 2. * Vec3::X + Vec3::Z;
        let x = vec![
            vec![base - Vec3::X, base + Vec3::X],
            vec![center - Vec3::Y, center + Vec3::Y],
        ];
        for inv in [1., 0.5] {
            let im = vec![vec![inv, 1.], vec![1., inv]];
            let ctx = Ctx {
                pairs: &[],
                x0: &x,
                im: &im,
                h: 0.0005,
                iters: 0,
                newton_e: 0.,
                pressure: false,
                precise: false,
                first_sphere: None,
            };
            let z = DVec3::Z;
            let mut col = Column::from([
                ((0, 0), -0.5 * z),
                ((0, 1), -0.5 * z),
                ((1, 0), 0.5 * z),
                ((1, 1), 0.5 * z),
            ]);
            assert!(balance(&ctx, &mut col));
            for (key, f) in [
                ((0, 0), 0.5 * z),
                ((0, 1), -1.5 * z),
                ((1, 0), 0.5 * z),
                ((1, 1), 0.5 * z),
            ] {
                assert!(col[&key].distance(f) < 1e-12);
            }
        }
    }
}
