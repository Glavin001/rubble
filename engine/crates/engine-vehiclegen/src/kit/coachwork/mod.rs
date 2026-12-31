//! Parametric paint and glass for the frozen mid-size fit. All dimensions here are
//! millimetres, measured aft of the front axle, up from the road and out from centre.
//! Neighbouring stampings sample the same profiles. Only the drawing is replaced,
//! after the assembly has supplied its masses, joints and collision surfaces.
use crate::mesh::{Mat, Mesh};
use glam::DVec3 as V;

mod bay;
mod brightwork;
mod canopy;
mod ends;
pub use ends::headlamp_lens;
mod interior;
mod sides;
mod underside;
mod wheel;

type Parts = Vec<(String, Mesh)>;

fn point(x: f64, h: f64, d: f64) -> V {
    V::new(x, h, -d) * 0.001
}
fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
fn ease(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

/// Shape-preserving cubic Hermite section. Limit tangents at a peak or valley
/// so a long section cannot overshoot its measured crown.
fn profile(t: f64, p: &[(f64, f64)]) -> f64 {
    let n = p.len();
    if t <= p[0].0 {
        return p[0].1;
    }
    if t >= p[n - 1].0 {
        return p[n - 1].1;
    }
    let i = p.partition_point(|q| q.0 <= t) - 1;
    let slope = |j: usize| (p[j + 1].1 - p[j].1) / (p[j + 1].0 - p[j].0);
    let tangent = |j: usize| {
        if j == 0 {
            return slope(0);
        }
        if j == n - 1 {
            return slope(n - 2);
        }
        let (a, b) = (slope(j - 1), slope(j));
        if a * b <= 0. {
            0.
        } else {
            2. * a * b / (a + b)
        }
    };
    let span = p[i + 1].0 - p[i].0;
    let u = (t - p[i].0) / span;
    mix(p[i].1, p[i + 1].1, ease(u))
        + span * u * (1. - u) * ((1. - u) * tangent(i) - u * tangent(i + 1))
}

/// A two-sided stamping with returned edges. Use a local normal, so the same
/// operation works around a bumper corner as on the roof. Wind both mirrors out.
fn panel(n: usize, m: usize, mat: Mat, gauge: f64, out: V, f: impl Fn(f64, f64) -> V) -> Mesh {
    let at = |i: usize, j: usize| (j * (n + 1) + i) as u32;
    let mut v = Vec::with_capacity(2 * (n + 1) * (m + 1));
    for j in 0..=m {
        for i in 0..=n {
            v.push(f(i as f64 / n as f64, j as f64 / m as f64))
        }
    }
    let normal = |i: usize, j: usize| {
        let get = |i, j| v[at(i, j) as usize];
        let u = get((i + 1).min(n), j) - get(i.saturating_sub(1), j);
        let w = get(i, (j + 1).min(m)) - get(i, j.saturating_sub(1));
        u.cross(w).normalize_or_zero()
    };
    let reverse = normal(n / 2, m / 2).dot(out) < 0.;
    let offset = gauge * if reverse { 0.001 } else { -0.001 };
    let k = v.len() as u32;
    let mut inside = Vec::with_capacity(v.len());
    for j in 0..=m {
        for i in 0..=n {
            inside.push(v[at(i, j) as usize] + normal(i, j) * offset)
        }
    }
    v.extend(inside);
    let mut faces = Vec::new();
    for j in 0..m {
        for i in 0..n {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            faces.push([a, b, c, d]);
            faces.push([d + k, c + k, b + k, a + k]);
            for (edge, x, y) in [
                (i == 0, d, a),
                (i + 1 == n, b, c),
                (j == 0, a, b),
                (j + 1 == m, c, d),
            ] {
                if edge {
                    faces.push([x, x + k, y + k, y])
                }
            }
        }
    }
    if reverse {
        for face in &mut faces {
            face.reverse()
        }
    }
    Mesh::from_faces(v, faces, vec![], mat, None, -1)
}

fn put(parts: &mut Parts, name: &str, mesh: Mesh) {
    if let Some((_, m)) = parts.iter_mut().find(|(n, _)| n == name) {
        *m = mesh
    } else {
        parts.push((name.into(), mesh))
    }
}

/// The drawing and the physical assembly must agree on who owns the housing.
/// Keep the door-bound version available for historical comparisons.
pub fn breakaway_mirrors(finished: bool) -> bool {
    std::env::var("FE_MIRRORS").map_or(finished, |value| value == "1")
}

pub fn finish(parts: &mut Parts) {
    finish_with_returns(
        parts,
        std::env::var("FE_LINER_RETURN").as_deref() == Ok("1"),
    );
}

fn finish_with_returns(parts: &mut Parts, on_cover: bool) {
    let mut returns = on_cover.then(Mesh::new);
    for (side, s) in [("l", 1.), ("r", -1.)] {
        sides::draw(parts, side, s, returns.as_mut());
        canopy::side(parts, side, s);
        let (mut base, housing) = brightwork::mirror(s);
        let suffix = side.to_ascii_uppercase();
        if breakaway_mirrors(true) {
            put(parts, &format!("mirror_base_F{suffix}"), base);
            put(parts, &format!("mirror_{suffix}"), housing);
        } else {
            base.add(&housing);
            put(parts, &format!("mirror_{suffix}"), base);
        }
    }
    canopy::draw(parts);
    ends::draw(parts);
    if let Some(returns) = returns {
        let (_, cover) = parts
            .iter_mut()
            .find(|(key, _)| key == "bumper_cover_front_c")
            .expect("front returns need their cover");
        cover.add(&returns);
    }
    interior::draw(parts);
    underside::draw(parts);
    for corner in ["FL", "FR", "RL", "RR"] {
        let side = if corner.ends_with('L') { 1. } else { -1. };
        let at = point(
            side * 805.,
            336.,
            if corner.starts_with('F') { 0. } else { 2790. },
        );
        for (name, mut mesh) in [
            ("rim", wheel::alloy()),
            ("wheel", wheel::tyre()),
            ("hub_caliper", wheel::caliper()),
        ] {
            if side < 0. {
                mesh.mirror_x();
            }
            mesh.transform(None, at);
            put(parts, &format!("{name}_{corner}"), mesh);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    fn battery_follows_its_mount_across_the_axle() {
        for distance in [-394., 122.] {
            let at = point(450., 658., distance);
            let mut parts = vec![(
                "lump_battery".to_owned(),
                crate::mesh::box_(at, V::new(0.13, 0.085, 0.104), Mat::MetalBare, None),
            )];
            underside::draw(&mut parts);
            assert!(parts[0]
                .1
                .v
                .iter()
                .all(|&p| (p - at).abs().cmple(V::new(0.13, 0.086, 0.104)).all()));
        }
    }

    #[test]
    fn closed_positive_shells() {
        let mut parts = vec![
            ("rim_FL".into(), Mesh::new()),
            ("rim_FR".into(), Mesh::new()),
        ];
        finish(&mut parts);
        let mut names = BTreeSet::new();
        for (key, mesh) in &parts {
            assert!(names.insert(key), "{key} repeated");
            assert!(
                !mesh.v.is_empty() && mesh.v.iter().all(|v| v.is_finite()),
                "{key}"
            );
            let mut edges = BTreeMap::new();
            let mut volume = 0.;
            for tri in crate::export::split_triangles(mesh) {
                let [a, b, c] = tri.map(|i| mesh.v[i as usize].as_vec3().as_dvec3());
                let normal = (b - a).cross(c - a);
                assert!(
                    normal.length() > 1e-12,
                    "collapsed triangle in {key} at {a:?}"
                );
                volume += a.dot(normal);
                for j in 0..3 {
                    let (a, b) = (tri[j], tri[(j + 1) % 3]);
                    let pair = edges.entry((a.min(b), a.max(b))).or_insert([0, 0]);
                    pair[usize::from(a < b)] += 1;
                }
            }
            assert!(
                edges.values().all(|p| *p == [1, 1]),
                "open or reversed edge in {key}"
            );
            assert!(volume > 0., "inverted {key}");
        }
    }

    #[test]
    fn front_returns_move_intact_to_their_tray() {
        let build = |on_cover| {
            let mut parts = Vec::new();
            finish_with_returns(&mut parts, on_cover);
            parts.into_iter().collect::<BTreeMap<_, _>>()
        };
        let before = build(false);
        let after = build(true);
        let key = "bumper_cover_front_c";
        let cover = &after[key];
        // Compare actual corners (including gauge and winding) rather
        // than just counts. No material should go missing or be doubled.
        let rubber = |parts: &BTreeMap<String, Mesh>| {
            let mut faces = Vec::new();
            let mut names = vec![key, "wheel_well_l", "wheel_well_r"];
            if std::env::var("FE_LINERS").as_deref() == Ok("1") {
                names.extend(["wheel_liner_FL", "wheel_liner_FR"]);
            }
            for name in names {
                let mesh = &parts[name];
                for (face, &mat) in mesh.q.iter().zip(&mesh.qm) {
                    if mat == Mat::Rubber {
                        faces.push(face.map(|i| mesh.v[i as usize].to_array().map(f64::to_bits)));
                    }
                }
            }
            faces.sort_unstable();
            faces
        };
        assert!(rubber(&before) == rubber(&after));
        for (side, s) in [("l", 1.), ("r", -1.)] {
            let well = &after[&format!("wheel_well_{side}")];
            for column in 0..=5 {
                let x = mix(sides::width(-380., 190.), 694., column as f64 / 5.);
                let p = point(s * x, 190., -380.);
                let here = |q: &V| q.distance(p) < 1e-9;
                assert!(!well.v.iter().any(here));
                for mat in [Mat::TrimBlack, Mat::Rubber] {
                    assert!(
                        cover.q.iter().zip(&cover.qm).any(|(q, &m)| {
                            m == mat && q.iter().any(|&i| here(&cover.v[i as usize]))
                        }),
                        "{side} station {column} {mat:?}"
                    );
                }
            }
            // Only the nose return moves onto the tray. The arch stays
            // with the wheel house or the independently clipped liner.
            let arch = if std::env::var("FE_LINERS").as_deref() == Ok("1") {
                &after[&format!("wheel_liner_F{}", side.to_ascii_uppercase())]
            } else {
                well
            };
            assert!(arch
                .v
                .iter()
                .any(|q| q.distance(point(s * 699., 716., 0.)) < 1e-9));
        }
    }

    #[test]
    fn front_wings_carry_their_own_returns_and_coated_inside() {
        let mut parts = Vec::new();
        finish(&mut parts);
        for (side, sign) in [("l", 1.), ("r", -1.)] {
            let key = format!("fender_{side}");
            let wing = &parts.iter().find(|(name, _)| name == &key).unwrap().1;
            let rows = 73;
            let columns = 145;
            let count = rows * columns;
            assert_eq!(wing.v.len(), 2 * count);
            // Both sides must keep the sheet gauge, even along the roll.
            for i in 0..count {
                assert!(((wing.v[i] - wing.v[i + count]).length() - 0.0012).abs() < 1e-9);
            }
            let at = |row: usize, col: usize| wing.v[row * columns + col];
            for col in 0..columns {
                let lip = at(0, col) - at(4, col);
                let upper = at(72, col) - at(68, col);
                assert!(lip.x * sign < -0.014 && lip.y > 0.);
                assert!(upper.x * sign < -0.025 && upper.y < -0.011);
            }
            let coated = wing.qm.iter().filter(|&&m| m == Mat::TrimBlack).count();
            assert_eq!(coated, (rows - 1) * (columns - 1));
        }
    }

    #[test]
    fn paired_doors_share_a_four_mm_gap_at_every_height() {
        let mut parts = Vec::new();
        finish(&mut parts);
        for side in ["l", "r"] {
            let panel = |row| {
                &parts
                    .iter()
                    .find(|(key, _)| *key == format!("door_{row}_outer_{side}"))
                    .unwrap()
                    .1
                    .v
            };
            let (front, rear) = (panel("front"), panel("rear"));
            for row in 0..=64 {
                let p = front[row * 89 + 88];
                let q = rear[row * 89];
                assert!(((p.z - q.z) - 0.004).abs() < 0.00003, "{side}, row {row}");
                assert!(
                    (p.x - q.x).abs() < 0.00035 && (p.y - q.y).abs() < 0.00035,
                    "{side}, row {row}"
                );
            }
        }
    }
}
