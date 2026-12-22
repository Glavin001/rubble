//! The cover has a through opening behind each headlamp. A skin drawn
//! continuously behind the housing can swallow it when the fascia folds.
use super::*;
use glam::DVec2;
use std::collections::HashMap;

// Work on the unwrapped bumper so the aperture follows the corner.
// The station coordinate runs from 0 to 1 over about a metre of cover.
fn distance(p: DVec2, rim: &[DVec2]) -> f64 {
    let mut inside = false;
    let mut d = f64::INFINITY;
    for (&a, &b) in rim.iter().zip(rim.iter().cycle().skip(1)) {
        let v = b - a;
        let w = p - a;
        d = d.min((w - v * (w.dot(v) / v.length_squared()).clamp(0., 1.)).length_squared());
        if (a.y > p.y) != (b.y > p.y) && w.x < v.x * w.y / v.y {
            inside = !inside;
        }
    }
    // Leave a seating lip under the housing, twice its 4 mm thickness.
    8. + if inside { -d.sqrt() } else { d.sqrt() }
}

pub(super) fn cut(m: Mesh, columns: usize, end: End) -> Mesh {
    let mut rim = vec![];
    for (n, u0, v0, du, dv) in [
        (72, 0., 0., 1., 0.),
        (18, 1., 0., 0., 1.),
        (72, 1., 1., -1., 0.),
        (18, 0., 1., 0., -1.),
    ] {
        for i in 0..n {
            let q = i as f64 / n as f64;
            let (t, h) = end.lamp_profile(u0 + du * q, v0 + dv * q);
            rim.push(DVec2::new(1000. * t, h));
        }
    }
    // panel() stores the inside directly after the outside. Clip each
    // crossing triangle once, then mirror its new edges through the gauge.
    let k = (m.v.len() / 2) as u32;
    let field: Vec<_> = m.v[..k as usize]
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let t = (2. * (i % (columns + 1)) as f64 / columns as f64 - 1.).abs();
            distance(DVec2::new(1000. * t, 1000. * p.y), &rim)
        })
        .collect();
    let mut faces = vec![];
    let mut tris = vec![];
    let mut vertices = m.v.clone();
    let mut cache = HashMap::new();
    for quad in &m.q {
        if quad.iter().all(|i| field[(i % k) as usize] >= 0.) {
            faces.push(*quad);
        } else if quad.iter().all(|&i| i < k) {
            let [a, b, c, d] = *quad;
            for tri in [[a, b, c], [a, c, d]] {
                let mut poly = vec![];
                let mut enter = None;
                let mut leave = None;
                for j in 0..3 {
                    let a = tri[j];
                    let b = tri[(j + 1) % 3];
                    let da = field[a as usize];
                    let db = field[b as usize];
                    if da >= 0. {
                        poly.push([a, a + k]);
                    }
                    if (da >= 0.) != (db >= 0.) {
                        let pair = *cache.entry((a.min(b), a.max(b))).or_insert_with(|| {
                            let id = vertices.len() as u32;
                            for delta in [0, k] {
                                vertices.push(
                                    m.v[(a + delta) as usize]
                                        .lerp(m.v[(b + delta) as usize], da / (da - db)),
                                );
                            }
                            [id, id + 1]
                        });
                        poly.push(pair);
                        if da >= 0. {
                            leave = Some(pair)
                        } else {
                            enter = Some(pair)
                        }
                    }
                }
                if let (Some([x, xx]), Some([y, yy])) = (leave, enter) {
                    faces.push([x, xx, yy, y]);
                }
                for i in 2..poly.len() {
                    tris.push([poly[0][0], poly[i - 1][0], poly[i][0]]);
                    tris.push([poly[0][1], poly[i][1], poly[i - 1][1]]);
                }
            }
        }
    }
    Mesh::from_faces(vertices, faces, tris, Mat::Paint, None, -1)
}

#[test]
fn front_cover_has_two_closed_through_openings() {
    use std::collections::HashSet;
    let end = End { rear: false };
    let mut parts = vec![];
    // Exercise the stock path. Calling the clipper directly hid a solid stock cover.
    super::draw(&mut parts);
    let m = &parts
        .iter()
        .find(|(n, _)| n == "bumper_cover_front_c")
        .unwrap()
        .1;
    let tris = crate::export::split_triangles(m);
    let mut edges = HashMap::<_, Vec<_>>::new();
    let mut used = HashSet::new();
    let mut rays = vec![];
    for s in [-1., 1.] {
        // Projectors are circular in front elevation. Check their centres
        // and clear optical discs on both sides, away from the seating lip.
        for (t, h, radius) in super::PROJECTORS {
            let center = end.skin(s * t, h, 0.);
            rays.push(center);
            for j in 0..8 {
                let (y, x) = (std::f64::consts::TAU * j as f64 / 8.).sin_cos();
                rays.push(center + V::new(x, y, 0.) * radius * 0.00049);
            }
        }
    }
    for &[a, b, c] in &tris {
        used.extend([a, b, c]);
        for (i, j) in [(a, b), (b, c), (c, a)] {
            edges.entry((i.min(j), i.max(j))).or_default().push(i < j);
        }
        let [a, b, c] = [a, b, c].map(|i| m.v[i as usize].truncate());
        for r in &rays {
            let r = r.truncate();
            let d = [(a, b), (b, c), (c, a)].map(|(p, q)| (q - p).perp_dot(r - p));
            assert!(
                d.iter().any(|&v| v > 0.) && d.iter().any(|&v| v < 0.),
                "paint behind the lamp at {r:?}"
            );
        }
    }
    // Each edge has opposite orientations on the two incident faces.
    assert!(edges.values().all(|e| e.len() == 2 && e[0] != e[1]));
    // Euler characteristic of a closed cover with two through holes (-2)
    // and a separate, still closed undertray return (+2).
    assert_eq!(used.len() + tris.len(), edges.len());
}
