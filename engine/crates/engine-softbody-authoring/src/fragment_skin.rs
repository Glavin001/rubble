//! Opt-in CPU reference for weighted paint on a separating assembly.
//!
//! Call [FragmentSkin::split] when the live beam graph disconnects, with the
//! positions at release and full connected-component IDs in the same order as
//! the weights. Compact GPU pair-list labels alias small fragments and are
//! unsuitable. Components can split repeatedly. No physics state is changed.
//!
//! A mixed binding cannot simply be kept or deleted. It may span a whole
//! panel through tiny weights used only to estimate tangent directions.
//! Assign by total positive position weight, then carry the release offset
//! with the surviving supports. Cut the triangles crossing the new boundary.
//! This leaves open edges. It does not generate cut faces or collision geometry.
use crate::flexskin::{self, Vert};
use glam::{Mat3, Quat, Vec3};

#[derive(Debug)]
struct Release {
    offset: Vec3,
    normal: Vec3,
    frame: Mat3,
    anchors: [usize; 3],
}

// Choose a frame once, from the widest spanning supports still on the
// island. Restricting a pre-split gradient to a line of two nodes instead
// can amplify rounding into arbitrary twist.
fn anchors(v: &Vert, nodes: &[Vec3]) -> [usize; 3] {
    let farthest = |metric: &dyn Fn(Vec3) -> f32| {
        v.w.iter()
            .map(|e| e.0 as usize)
            .max_by(|&i, &j| metric(nodes[i]).total_cmp(&metric(nodes[j])))
            .unwrap()
    };
    let a = farthest(&|p| p.distance_squared(nodes[v.w[0].0 as usize]));
    let b = farthest(&|p| p.distance_squared(nodes[a]));
    let axis = nodes[b] - nodes[a];
    let c = farthest(&|p| axis.cross(p - nodes[a]).length_squared());
    [a, b, c]
}

/// One remaining axis determines swing, but cannot determine twist.
/// A point support carries translation alone.
fn frame(v: &Vert, nodes: &[Vec3], [a, b, c]: [usize; 3]) -> (Vec3, Mat3) {
    let origin = nodes[a];
    let mut delta = Vec3::ZERO;
    for &(i, weight, _, _) in &v.w {
        delta += (nodes[i as usize] - origin) * weight;
    }
    let p = origin + delta;
    let x = (nodes[b] - origin).normalize_or_zero();
    let z = x.cross((nodes[c] - origin).normalize_or_zero());
    if z.length_squared() > 1e-8 {
        let z = z.normalize();
        (p, Mat3::from_cols(x, z.cross(x), z))
    } else {
        (p, Mat3::from_cols(x, Vec3::ZERO, Vec3::ZERO))
    }
}

fn rotation(before: Mat3, now: Mat3) -> Mat3 {
    if before.z_axis != Vec3::ZERO && now.z_axis != Vec3::ZERO {
        return now * before.transpose();
    }
    for (a, b) in [(before.x_axis, now.x_axis), (before.y_axis, now.y_axis)] {
        if a != Vec3::ZERO && b != Vec3::ZERO {
            return Mat3::from_quat(Quat::from_rotation_arc(a, b));
        }
    }
    Mat3::IDENTITY
}

fn evaluate(v: &Vert, release: Option<&Release>, nodes: &[Vec3]) -> (Vec3, Vec3) {
    if let Some(r) = release {
        let (p, basis) = frame(v, nodes, r.anchors);
        let rot = rotation(r.frame, basis);
        (p + rot * r.offset, rot * r.normal)
    } else {
        flexskin::eval(&v.w, v.off, v.nrm, nodes)
    }
}

// Negative extrapolation and gradient-only entries have no ownership
// vote. Ties follow the lowest participating node, independent of labels.
fn owner(v: &Vert, pieces: &[u32]) -> (u32, f64) {
    let mut votes = Vec::<(u32, f64, u32)>::new();
    for &(i, a, _, _) in &v.w {
        if a <= 0.0 {
            continue;
        }
        let id = pieces[i as usize];
        if let Some((_, vote, min)) = votes.iter_mut().find(|e| e.0 == id) {
            *vote += f64::from(a);
            *min = (*min).min(i);
        } else {
            votes.push((id, f64::from(a), i));
        }
    }
    let (id, total, _) = votes
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.2.cmp(&a.2)))
        .unwrap();
    (id, total)
}

pub struct FragmentSkin {
    verts: Vec<Vert>,
    release: Vec<Option<Release>>,
    triangles: Vec<[u32; 3]>,
    owners: Vec<u32>,
    num_nodes: usize,
}

impl FragmentSkin {
    /// Take a mesh with bindings already remapped to the simulation nodes.
    pub fn new(
        verts: Vec<Vert>,
        triangles: Vec<[u32; 3]>,
        num_nodes: usize,
    ) -> Result<Self, String> {
        for (j, v) in verts.iter().enumerate() {
            if !v.w.iter().any(|e| e.1 > 0.)
                || v.w
                    .iter()
                    .any(|&(i, a, u, b)| i as usize >= num_nodes || !Vec3::new(a, u, b).is_finite())
            {
                return Err(format!("invalid supports at vertex {j}"));
            }
        }
        if triangles
            .iter()
            .flatten()
            .any(|&i| i as usize >= verts.len())
        {
            return Err("invalid visual triangle index".into());
        }
        Ok(Self {
            release: (0..verts.len()).map(|_| None).collect(),
            owners: vec![0; verts.len()],
            verts,
            triangles,
            num_nodes,
        })
    }

    /// Evaluate a vertex in the current pose using its surviving island.
    pub fn eval(&self, i: usize, nodes: &[Vec3]) -> (Vec3, Vec3) {
        evaluate(&self.verts[i], self.release[i].as_ref(), nodes)
    }

    /// Current draw list and vertex owners after the last split.
    pub fn draw(&self) -> (&[[u32; 3]], &[u32]) {
        (&self.triangles, &self.owners)
    }

    /// Rebind only vertices spanning newly disconnected islands. Return
    /// the number of additional triangles cut. Removed faces never regrow.
    pub fn split(&mut self, nodes: &[Vec3], pieces: &[u32]) -> Result<usize, String> {
        if nodes.len() != self.num_nodes
            || pieces.len() != self.num_nodes
            || nodes.iter().any(|p| !p.is_finite())
        {
            return Err("expected a complete, finite split pose and per-node component IDs".into());
        }
        for (j, v) in self.verts.iter_mut().enumerate() {
            let first = pieces[v.w[0].0 as usize];
            if v.w.iter().all(|e| pieces[e.0 as usize] == first) {
                self.owners[j] = first;
                continue;
            }
            let (id, total) = owner(v, pieces);
            let (x, normal) = evaluate(v, self.release[j].as_ref(), nodes);
            v.w.retain(|e| pieces[e.0 as usize] == id);
            for e in &mut v.w {
                e.1 = (f64::from(e.1.max(0.)) / total) as f32;
            }
            let anchors = anchors(v, nodes);
            let (p, basis) = frame(v, nodes, anchors);
            self.release[j] = Some(Release {
                offset: x - p,
                normal,
                frame: basis,
                anchors,
            });
            self.owners[j] = id;
        }
        let before = self.triangles.len();
        self.triangles.retain(|t| {
            t[1..]
                .iter()
                .all(|&i| self.owners[i as usize] == self.owners[t[0] as usize])
        });
        Ok(before - self.triangles.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mixed() -> Vert {
        Vert {
            w: vec![
                (0, 0.3, -1., -1.),
                (1, 0.3, 1., 0.),
                (2, 0., 0., 1.),
                (3, 0.4, 0., 0.),
            ],
            off: [0.1, 0.2, 0.3],
            nrm: [0., 0., 1.],
        }
    }

    #[test]
    fn dense_split_preserves_release_pose_and_follows_only_the_winning_piece() {
        let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE];
        let v = mixed();
        let mut other = v.clone();
        other.w[0].1 = 0.1;
        other.w[3].1 = 0.6;
        let mut skin = FragmentSkin::new(
            vec![v.clone(), v.clone(), v.clone(), other],
            vec![[0, 1, 2], [1, 2, 3]],
            4,
        )
        .unwrap();
        let (x, n) = flexskin::eval(&v.w, v.off, v.nrm, &points);
        assert_eq!(skin.split(&points, &[0; 4]).unwrap(), 0);
        assert_eq!(skin.eval(0, &points), (x, n));
        assert_eq!(skin.split(&points, &[7, 7, 7, 8]).unwrap(), 1);
        let (tris, owners) = skin.draw();
        assert_eq!(tris, [[0, 1, 2]]);
        assert_eq!(owners, [7, 7, 7, 8]);
        let (x0, n0) = skin.eval(0, &points);
        assert!(x0.distance(x) < 1e-6 && n0.distance(n) < 1e-6);
        let rot = Quat::from_rotation_y(1.2) * Quat::from_rotation_x(-0.6);
        let shift = Vec3::new(1., -3., 0.1);
        let mut moved = points.map(|q| rot * q + shift);
        moved[3] = Vec3::splat(300.);
        let (p, dir) = skin.eval(0, &moved);
        assert!(p.distance(rot * x + shift) < 1e-5);
        assert!(dir.distance(rot * n) < 1e-5);
        assert_eq!(skin.split(&moved, &[2, 1, 1, 0]).unwrap(), 0);
        let (r, normal) = skin.eval(0, &moved);
        assert!(r.distance(p) < 1e-5 && normal.distance(dir) < 1e-5);
        // A tie on the second split uses the minimum node ID, even
        // when that node has the larger component label.
        assert_eq!(skin.draw().1, [2, 2, 2, 0]);
        moved[1] = Vec3::splat(45.);
        moved[0] += Vec3::Y;
        assert!(skin.eval(0, &moved).0.distance(r + Vec3::Y) < 1e-5);
    }

    #[test]
    fn two_supports_do_not_turn_translation_into_twist() {
        let nodes = [
            Vec3::new(0.07, 0.09, 0.1),
            Vec3::new(0.21, 0.03, 0.22),
            Vec3::Y,
            Vec3::Z,
        ];
        let mut skin = FragmentSkin::new(vec![mixed()], vec![], 4).unwrap();
        skin.split(&nodes, &[0, 0, 1, 1]).unwrap();
        let (x, n) = skin.eval(0, &nodes);
        let shift = Vec3::new(1.1, -4.2, 2.65);
        let mut moved = nodes;
        moved[0] += shift;
        moved[1] += shift;
        let (p, normal) = skin.eval(0, &moved);
        assert!(p.distance(x + shift) < 1e-5 && normal.distance(n) < 1e-5);
    }

    #[test]
    fn gradient_only_and_negative_supports_do_not_own_paint() {
        let mut v = mixed();
        v.w[3].1 = -0.1;
        v.w[0].1 = 0.8;
        let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE];
        let mut skin = FragmentSkin::new(vec![v], vec![], 4).unwrap();
        assert!(skin.split(&points, &[0; 3]).is_err());
        skin.split(&points, &[1, 1, 0, 0]).unwrap();
        assert_eq!(skin.draw().1, [1]);
        let original = skin.eval(0, &points);
        let mut moved = points;
        moved[2] += Vec3::splat(80.);
        moved[3] += Vec3::splat(100.);
        assert_eq!(skin.eval(0, &moved), original);
    }
}
