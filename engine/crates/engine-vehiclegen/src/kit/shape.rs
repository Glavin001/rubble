//! Sheet shapes a part is made of: sections swept along a line, panels over a grid, a wheel
//! house's arch. Each returns (vertices, triangles); the winding faces outward of a closed
//! section and along `+normal` of a panel.

use glam::DVec3;

pub type Tri = (Vec<DVec3>, Vec<[u32; 3]>);

/// The frame of a section at each point of a path: (across, deep), both unit and square to
/// the path, `across` as near `side` as the path allows.
fn frames(path: &[DVec3], side: DVec3) -> Vec<(DVec3, DVec3)> {
    (0..path.len())
        .map(|i| {
            let t = (path[(i + 1).min(path.len() - 1)] - path[i.saturating_sub(1)]).normalize_or_zero();
            let u = (side - t * side.dot(t)).normalize_or_zero();
            (u, t.cross(u))
        })
        .collect()
}

/// Rings of `k` points joined into quads, each split in two.
fn skin(rings: usize, k: usize, closed: bool) -> Vec<[u32; 3]> {
    let mut t = Vec::new();
    for r in 0..rings - 1 {
        for j in 0..if closed { k } else { k - 1 } {
            let (a, b) = ((r * k + j) as u32, (r * k + (j + 1) % k) as u32);
            let (c, d) = (a + k as u32, b + k as u32);
            t.push([a, b, c]);
            t.push([b, d, c]);
        }
    }
    t
}

/// A closed rectangular section along `path`: `wide` across (along `side`), `deep` square to
/// it. Open at its ends, as a rail is.
pub fn box_section(path: &[DVec3], side: DVec3, wide: f64, deep: f64) -> Tri {
    let mut v = Vec::new();
    for (p, (u, w)) in path.iter().zip(frames(path, side)) {
        for (a, b) in [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            v.push(*p + u * (a * wide) + w * (b * deep));
        }
    }
    (v, skin(path.len(), 4, true))
}

/// A hat section along `path`, open towards `-deep` (the panel it is welded to closes it):
/// a crown `wide` across, two walls `deep`, two flanges `flange` wide on the panel.
pub fn hat_section(path: &[DVec3], side: DVec3, wide: f64, deep: f64, flange: f64) -> Tri {
    let mut v = Vec::new();
    for (p, (u, w)) in path.iter().zip(frames(path, side)) {
        for (a, b) in [(-0.5 * wide - flange, 0.0), (-0.5 * wide, 0.0), (-0.5 * wide, deep), (0.5 * wide, deep), (0.5 * wide, 0.0), (0.5 * wide + flange, 0.0)] {
            v.push(*p + u * a + w * b);
        }
    }
    (v, skin(path.len(), 6, false))
}

/// A panel over a grid: `f(u, v)` for u and v from 0 to 1, `nu` by `nv` cells.
pub fn patch(nu: usize, nv: usize, f: impl Fn(f64, f64) -> DVec3) -> Tri {
    let mut v = Vec::with_capacity((nu + 1) * (nv + 1));
    for i in 0..=nu {
        for j in 0..=nv {
            v.push(f(i as f64 / nu as f64, j as f64 / nv as f64));
        }
    }
    (v, skin(nu + 1, nv + 1, false))
}

/// A flat panel between four corners (a, b along one edge; d, c along the opposite one),
/// cells no longer than `cell`.
pub fn quad(a: DVec3, b: DVec3, c: DVec3, d: DVec3, cell: f64) -> Tri {
    let nu = ((b - a).length().max((c - d).length()) / cell).ceil().max(1.0) as usize;
    let nv = ((d - a).length().max((c - b).length()) / cell).ceil().max(1.0) as usize;
    patch(nu, nv, |u, v| a.lerp(b, u).lerp(d.lerp(c, u), v))
}

/// A wheel house: the part of a cylinder about the lateral axis through `centre`, radius
/// `r`, from `x0` to `x1` across the car, over the angles `a0` to `a1` (radians from
/// forward, up positive), with its inner wall at `x0` closed down to the chord between the
/// arch's two feet.
pub fn wheel_arch(centre: DVec3, r: f64, x0: f64, x1: f64, a0: f64, a1: f64, cell: f64) -> Tri {
    let na = (r * (a1 - a0).abs() / cell).ceil().max(2.0) as usize;
    let nx = ((x1 - x0).abs() / cell).ceil().max(1.0) as usize;
    let at = |a: f64, x: f64, rr: f64| DVec3::new(x, centre.y + rr * a.sin(), centre.z + rr * a.cos());
    let (mut v, mut t) = patch(na, nx, |u, w| at(a0 + (a1 - a0) * u, x0 + (x1 - x0) * w, r));
    // the inner wall: from the arch's edge at x0 in to the chord
    let nr = (r / cell).ceil().max(1.0) as usize;
    let (y0, y1) = (at(a0, x0, r).y, at(a1, x0, r).y);
    let (wv, wt) = patch(na, nr, |u, w| {
        let rim = at(a0 + (a1 - a0) * u, x0, r);
        let foot = DVec3::new(x0, y0 + (y1 - y0) * u, rim.z);
        rim.lerp(if rim.y > foot.y { foot } else { rim }, w)
    });
    let o = v.len() as u32;
    v.extend(wv);
    t.extend(wt.into_iter().map(|t| t.map(|i| i + o)));
    (v, t)
}

/// Two meshes as one.
pub fn join(mut a: Tri, b: Tri) -> Tri {
    let o = a.0.len() as u32;
    a.0.extend(b.0);
    a.1.extend(b.1.into_iter().map(|t| t.map(|i| i + o)));
    a
}

/// A member's sheet cut in slices of `step` along the car, front to rear: each slice's box
/// (least and most corner) at the slice's middle. Empty slices are left out.
pub fn spine(v: &[DVec3], step: f64) -> Vec<(DVec3, DVec3)> {
    let (z0, z1) = v.iter().fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.z), b.max(p.z)));
    let n = ((z1 - z0) / step).ceil().max(1.0) as usize;
    let mut out = Vec::new();
    for k in 0..=n {
        let z = z1 - (z1 - z0) * k as f64 / n as f64;
        let near = v.iter().filter(|p| (p.z - z).abs() <= 0.5 * step);
        let (lo, hi) = near.fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(a, b), p| (a.min(*p), b.max(*p)));
        if lo.x <= hi.x {
            out.push((DVec3::new(lo.x, lo.y, z), DVec3::new(hi.x, hi.y, z)));
        }
    }
    out
}

/// A mesh's pieces that share no vertex, each a mesh of its own, in the order of their first
/// triangle.
pub fn components(mesh: &Tri) -> Vec<Tri> {
    let (v, t) = mesh;
    let mut root: Vec<usize> = (0..v.len()).collect();
    fn find(r: &mut [usize], mut i: usize) -> usize {
        while r[i] != i {
            r[i] = r[r[i]];
            i = r[i];
        }
        i
    }
    for tri in t {
        let a = find(&mut root, tri[0] as usize);
        for &i in &tri[1..] {
            let b = find(&mut root, i as usize);
            root[b] = a;
        }
    }
    let mut out: Vec<(usize, Tri, Vec<u32>)> = Vec::new();
    for tri in t {
        let r = find(&mut root, tri[0] as usize);
        let k = match out.iter().position(|o| o.0 == r) {
            Some(k) => k,
            None => {
                out.push((r, (Vec::new(), Vec::new()), vec![u32::MAX; v.len()]));
                out.len() - 1
            }
        };
        let (_, (cv, ct), map) = &mut out[k];
        ct.push(tri.map(|i| {
            if map[i as usize] == u32::MAX {
                map[i as usize] = cv.len() as u32;
                cv.push(v[i as usize]);
            }
            map[i as usize]
        }));
    }
    out.into_iter().map(|o| o.1).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kit::Sheet;
    use crate::structure::Grade;

    #[test]
    fn a_box_section_is_closed_along_its_length() {
        let path = [DVec3::new(0.4, 0.4, 0.0), DVec3::new(0.4, 0.4, 0.5), DVec3::new(0.45, 0.5, 1.0)];
        let s = Sheet::steel("rail_l", Grade::Hsla, 1.8e-3, box_section(&path, DVec3::X, 0.06, 0.10));
        // its only free edges are its two end rings
        assert!((s.free_edge_length() - 2.0 * 2.0 * (0.06 + 0.10)).abs() < 0.02, "{}", s.free_edge_length());
        let straight = 2.0 * (0.06 + 0.10) * (0.5 + (0.05f64.powi(2) + 0.1f64.powi(2) + 0.25).sqrt());
        assert!((s.area() - straight).abs() < 0.05 * straight, "{} against {straight}", s.area());
        let m = s.mirrored();
        assert_eq!(m.name, "rail_r");
        assert!((m.area() - s.area()).abs() < 1e-12 && m.bbox().1.x < 0.0);
    }

    #[test]
    fn a_wheel_arch_spans_its_angles() {
        let (v, t) = wheel_arch(DVec3::new(0.0, 0.34, -1.4), 0.40, 0.45, 0.80, 0.0, std::f64::consts::PI, 0.05);
        assert!(!t.is_empty());
        let top = v.iter().map(|p| p.y).fold(f64::MIN, f64::max);
        assert!((top - 0.74).abs() < 0.01, "{top}");
    }
}
