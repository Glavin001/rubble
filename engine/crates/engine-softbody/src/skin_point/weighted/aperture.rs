//! A coarse door triangle spans steel and glass. For an isolated point
//! probe the exact glass material replaces only the part of this triangle
//! over the aperture. Steel beside the window remains an ordinary obstacle.
use super::*;

impl WeightedContact {
    pub(crate) fn aperture(
        bodies: &[ExplicitBeams],
        k: [(usize, u32); 4],
        nn: usize,
        x0: &[Vec<Vec3>],
        x1: &[Vec<Vec3>],
        offsets: &[Vec<Vec3>],
    ) -> bool {
        let (frame, _) = k[0];
        let (tool, i) = k[3];
        if nn != 3 || frame == tool || !k[..3].iter().all(|p| p.0 == frame) {
            return false;
        }
        let Some(car) = bodies.get(frame) else {
            return false;
        };
        let Some(probe) = bodies.get(tool) else {
            return false;
        };
        let i = i as usize;
        if !probe.triangles.is_empty()
            || !probe.nodes[i].has(NODE_CONTACTER)
            || probe.nodes[i].has(NODE_IMMOVABLE)
            || probe.is_retired(i)
            || probe.nodes[i].mass <= 0.
        {
            return false;
        }
        // Multiple weighted carriers need joint earliest-hit selection.
        // Never remove their proxies in isolation.
        if bodies
            .iter()
            .enumerate()
            .any(|(i, b)| i != frame && !b.laminates.is_empty())
        {
            return false;
        }
        let tri = [k[0].1, k[1].1, k[2].1];
        car.laminates.iter().any(|pane| {
            if pane.release.is_none()
                || !pane.supported(car)
                || !pane.beams.iter().any(|&j| {
                    let b = &car.beams[j];
                    tri.contains(&b.a) && tri.contains(&b.b)
                })
            {
                return false;
            }
            let [a, b, c] = tri.map(|t| x0[frame][t as usize].as_dvec3());
            let axis = (b - a).cross(c - a);
            let relative = |x: &[Vec<Vec3>]| {
                let p = x[tool][i].as_dvec3();
                x[frame]
                    .iter()
                    .zip(&offsets[frame])
                    .map(|(q, o)| (*q - *o).as_dvec3() - p)
                    .collect::<Vec<_>>()
            };
            let start = relative(x0);
            let delta = relative(x1)
                .into_iter()
                .zip(&start)
                .map(|(p, q)| p - *q)
                .collect::<Vec<_>>();
            let path = pane
                .vertices
                .iter()
                .map(|v| sweep::chord(v, &start, &delta))
                .collect::<Vec<_>>();
            pane.contains_path(&path, axis.normalize())
        })
    }

    // A projected point can cross internal edges but never a rim.
    // Starting on one face, follow all shared edges whose projected
    // lines could cross the point. Require an unchanged projected winding.
    pub(super) fn contains_path(&self, path: &[Chord], axis: DVec3) -> bool {
        let Some((face, axis)) = self.faces.iter().enumerate().find_map(|(face, t)| {
            let [a, b, c] = t.map(|k| path[k].0);
            let n = axis * (b - a).cross(c - a).dot(axis).signum();
            (a.cross(b).dot(n) >= 0. && b.cross(c).dot(n) >= 0. && c.cross(a).dot(n) >= 0.)
                .then_some((face, n))
        }) else {
            return false;
        };
        let mut queue = vec![face];
        let mut visited = vec![false; self.faces.len()];
        while let Some(f) = queue.pop() {
            if visited[f] {
                continue;
            }
            visited[f] = true;
            let [a, b, c] = self.faces[f];
            let diff = |j: usize, k: usize| {
                let (a, b, e) = path[j];
                let (c, d, g) = path[k];
                (a - c, b - d, e + g)
            };
            if !positive(diff(b, a), diff(c, a), axis) {
                return false;
            }
            for (j, k) in [(a, b), (b, c), (c, a)] {
                if positive(path[j], path[k], axis) || positive(path[k], path[j], axis) {
                    continue;
                }
                let Some(next) = self
                    .faces
                    .iter()
                    .position(|&[a, b, c]| [(a, b), (b, c), (c, a)].contains(&(k, j)))
                else {
                    return false;
                };
                queue.push(next);
            }
        }
        true
    }
}

type Chord = (DVec3, DVec3, f64);

// The three Bernstein coefficients bound the signed area for moving
// endpoints. Subtract the cross product error of both curved paths.
fn positive((a, b, e): Chord, (c, d, g): Chord, n: DVec3) -> bool {
    let error = e * (c.length().max(d.length()) + g) + g * a.length().max(b.length());
    a.cross(c).dot(n) > error
        && b.cross(d).dot(n) > error
        && (a.cross(d) + b.cross(c)).dot(n) > 2. * error
}
