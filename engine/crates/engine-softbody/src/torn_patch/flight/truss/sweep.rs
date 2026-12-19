//! One moving triangle versus a truss vertex, or two moving segments.
//! The triple product is not generally cubic on a rotating released lip.
use super::{Path, Result, V};

fn vertices(paths: &[Path; 4], t: f64) -> Result<[V; 4]> {
    let mut p = [V::ZERO; 4];
    for (x, k) in p.iter_mut().zip(paths) {
        *x = k.point.mapped(k.at(t))?;
    }
    Ok(p)
}
fn vol([a, b, c, d]: [V; 4]) -> f64 {
    (b - a).cross(c - a).dot(d - a)
}

pub(super) struct Witness {
    pub time: f64,
    pub weights: [f64; 4],
    pub normal: V,
    pub position: V,
}
fn witness(p: [V; 4], edge: bool, t: f64) -> Result<Option<Witness>> {
    let [a, b, c, d] = p;
    // Negative weights on the sheet, positive on the tool. Their
    // weighted positions coincide, so the impulse has zero net moment.
    let (weights, normal, position) = if edge {
        let u = b - a;
        let v = d - c;
        let n = u.cross(v);
        let den = n.length_squared();
        if den <= 1e-18 * u.length_squared() * v.length_squared() {
            return Err("parallel edge contact needs a manifold");
        }
        let s = (c - a).cross(v).dot(n) / den;
        let q = (c - a).cross(u).dot(n) / den;
        ([s - 1., -s, 1. - q, q], n, a + s * u)
    } else {
        let ([u, v, w], _) = super::super::coords([a, b, c], d)?;
        ([-u, -v, -w, 1.], (b - a).cross(c - a), d)
    };
    let split = if edge { 2 } else { 3 };
    if weights[..split].iter().any(|&w| w > 1e-11) || weights[split..].iter().any(|&w| w < -1e-11) {
        return Ok(None);
    }
    Ok(Some(Witness {
        time: t,
        weights,
        normal: normal.normalize(),
        position,
    }))
}

pub(super) fn first(
    paths: &[Path; 4],
    edge: bool,
    previous: Option<(V, V)>,
) -> Result<Option<Witness>> {
    let a = vertices(paths, 0.)?;
    let b = vertices(paths, 1.)?;
    let mut acc = [0.; 4];
    for (m, p) in acc.iter_mut().zip(paths) {
        *m = p.acceleration()?;
    }
    let split = if edge { 2 } else { 3 };
    let mut lo = [V::splat(f64::INFINITY); 2];
    let mut hi = [-lo[0]; 2];
    for i in 0..4 {
        let k = (i >= split) as usize;
        let e = V::splat(acc[i] / 8.);
        lo[k] = lo[k].min(a[i].min(b[i]) - e);
        hi[k] = hi[k].max(a[i].max(b[i]) + e);
    }
    if (lo[1] - hi[0]).max(lo[0] - hi[1]).max_element() > 0. {
        return Ok(None);
    }
    // Bound the second derivative of det(u,v,w). For a vector
    // with |x''|<=m the chord and mean-speed errors are m/8 and m/2.
    let mut limits = [(0., 0., 0.); 3];
    for i in 1..4 {
        let (x, y) = (a[i] - a[0], b[i] - b[0]);
        let m = acc[i] + acc[0];
        limits[i - 1] = (
            x.length().max(y.length()) + m / 8.,
            x.distance(y) + m / 2.,
            m,
        );
    }
    let mut bound = 0.;
    for i in 0..3 {
        let (l, _, m) = limits[i];
        let (u, du, _) = limits[(i + 1) % 3];
        let (v, dv, _) = limits[(i + 2) % 3];
        bound += m * u * v + 2. * l * du * dv;
    }
    let mut intervals = vec![(0., a, 1., b)];
    while let Some((ta, p, tb, q)) = intervals.pop() {
        let (va, vb) = (vol(p), vol(q));
        let curvature = bound * (tb - ta) * (tb - ta);
        let same = va * vb > 0.;
        if same && va.abs().min(vb.abs()) > curvature / 8. {
            continue;
        }
        if (vb - va).abs() <= curvature / 2. {
            if tb - ta < 1e-9 {
                return Err("unresolved grazing or coplanar truss contact");
            }
            let mid = (ta + tb) / 2.;
            let m = vertices(paths, mid)?;
            intervals.push((mid, m, tb, q));
            intervals.push((ta, p, mid, m));
            continue;
        }
        if same {
            continue;
        }
        let (mut left, mut right) = (ta, tb);
        for _ in 0..52 {
            let mid = (left + right) / 2.;
            if vol(vertices(paths, mid)?) * va > 0. {
                left = mid;
            } else {
                right = mid;
            }
        }
        let Some(mut hit) = witness(vertices(paths, right)?, edge, right)? else {
            continue;
        };
        // Face volume is n·(d-a), edge volume is -n·(c-a).
        // Orient toward the incoming side, independent of winding.
        hit.normal *= va.signum() * if edge { -1. } else { 1. };
        if right < 1e-10 {
            // The same released edge can belong to two incident faces.
            // Do not fire again on the root just consumed.
            if previous.is_some_and(|(x, n)| {
                x.distance(hit.position) < 1e-10 && n.dot(hit.normal).abs() > 1. - 1e-10
            }) {
                continue;
            }
            return Err("simultaneous truss impact needs a manifold");
        }
        return Ok(Some(hit));
    }
    Ok(None)
}
