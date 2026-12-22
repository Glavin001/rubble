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

// Use one rotation frame per island at release. The closest supports
// differ between neighbours in the paint, so choosing axes per vertex
// can swing adjacent offsets apart. Origins still deform independently.
fn anchors(nodes: &[Vec3], pieces: &[u32], id: u32) -> [usize; 3] {
    let members = (0..nodes.len()).filter(|&i| pieces[i] == id);
    let a = members.clone().next().unwrap();
    let farthest = |metric: &dyn Fn(Vec3) -> f32| {
        members
            .clone()
            .rev()
            .max_by(|&i, &j| metric(nodes[i]).total_cmp(&metric(nodes[j])))
            .unwrap()
    };
    let b = farthest(&|p| p.distance_squared(nodes[a]));
    let axis = nodes[b] - nodes[a];
    let c = farthest(&|p| axis.cross(p - nodes[a]).length_squared());
    [a, b, c]
}

/// One remaining axis determines swing, but cannot determine twist.
/// A point support carries translation alone.
fn frame(v: &Vert, nodes: &[Vec3], [a, b, c]: [usize; 3]) -> (Vec3, Mat3) {
    let origin = nodes[a];
    // Normalize only when evaluating the frame. Repeated f32 division in
    // split() used to turn exact equal votes into different winners.
    let total: f64 = v.w.iter().map(|e| f64::from(e.1.max(0.))).sum();
    let mut delta = Vec3::ZERO;
    for &(i, weight, _, _) in &v.w {
        delta += (nodes[i as usize] - origin) * (f64::from(weight.max(0.)) / total) as f32;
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
fn owner(v: &Vert, pieces: &[u32]) -> u32 {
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
    let (id, _, _) = votes
        .into_iter()
        .max_by(|a, b| a.1.total_cmp(&b.1).then(b.2.cmp(&a.2)))
        .unwrap();
    id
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

    /// Rebind vertices losing a position or rotation support. Each label
    /// must identify a single island, including its orientation supports.
    /// Give unrelated nodes outside this sheet distinct labels. Return
    /// the number of additional triangles cut. Removed faces never regrow.
    pub fn split(&mut self, nodes: &[Vec3], pieces: &[u32]) -> Result<usize, String> {
        if nodes.len() != self.num_nodes
            || pieces.len() != self.num_nodes
            || nodes.iter().any(|p| !p.is_finite())
        {
            return Err("expected a complete, finite split pose and per-node component IDs".into());
        }
        let mut frames = std::collections::BTreeMap::new();
        for (j, v) in self.verts.iter_mut().enumerate() {
            let first = pieces[v.w[0].0 as usize];
            let loses_axis = self.release[j]
                .as_ref()
                .is_some_and(|r| r.anchors.iter().any(|&i| pieces[i] != first));
            if !loses_axis && v.w.iter().all(|e| pieces[e.0 as usize] == first) {
                self.owners[j] = first;
                continue;
            }
            let id = owner(v, pieces);
            let (x, normal) = evaluate(v, self.release[j].as_ref(), nodes);
            v.w.retain(|e| pieces[e.0 as usize] == id);
            let anchors = *frames
                .entry(id)
                .or_insert_with(|| anchors(nodes, pieces, id));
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

/// Resolve local paint support on one continuous sheet. A brace can still
/// connect fragments after the sheet between them fails. Use these labels
/// with [FragmentSkin::split] at each failure pose, without waiting for the
/// last brace to break. These labels describe paint support only, never
/// physical debris, collisions or mass.
///
/// The caller supplies the collision triangles of the panel, in skin node
/// order. Do not mix unrelated panels. Off-surface supports (e.g. reinforcement
/// nodes) follow the nearest sheet node in the **rest** pose. A support that
/// loses that structural connection becomes independent.
pub struct SurfacePatches {
    faces: Vec<[u32; 3]>,
    anchor: Vec<usize>,
    neighbors: Vec<Vec<usize>>,
}

impl SurfacePatches {
    pub fn new(rest: &[Vec3], faces: Vec<[u32; 3]>) -> Result<Self, String> {
        if faces.is_empty()
            || rest.len() > u32::MAX as usize
            || rest.iter().any(|p| !p.is_finite())
            || faces.iter().any(|&[a, b, c]| {
                a == b || b == c || a == c || [a, b, c].iter().any(|&i| i as usize >= rest.len())
            })
        {
            return Err("expected finite rest positions and valid panel faces".into());
        }
        let mut sheet: Vec<_> = faces.iter().flatten().map(|&i| i as usize).collect();
        sheet.sort_unstable();
        sheet.dedup();
        let mut anchor: Vec<_> = (0..rest.len()).collect();
        for (i, a) in anchor.iter_mut().enumerate() {
            if sheet.binary_search(&i).is_err() {
                let d = |j: usize| rest[i].distance_squared(rest[j]);
                *a = *sheet
                    .iter()
                    .min_by(|&&j, &&k| d(j).total_cmp(&d(k)))
                    .unwrap();
            }
        }
        // A sheet can tear into two patches whose only remaining
        // connection is one corner. Follow full live edges in that case.
        // Legacy panels already joined only at points at rest keep their
        // original connectivity, so undamaged paint cannot split.
        let neighbors = |overlap: usize| {
            let mut neighbors = vec![vec![]; faces.len()];
            for (i, t) in faces.iter().enumerate() {
                for (j, r) in faces[..i].iter().enumerate() {
                    if t.iter().filter(|k| r.contains(k)).count() >= overlap {
                        neighbors[i].push(j);
                        neighbors[j].push(i);
                    }
                }
            }
            neighbors
        };
        let edge = neighbors(2);
        let mut reached = std::collections::BTreeSet::new();
        let mut stack = vec![0];
        while let Some(i) = stack.pop() {
            if reached.insert(i) {
                stack.extend(&edge[i]);
            }
        }
        let neighbors = if reached.len() == faces.len() {
            edge
        } else {
            neighbors(1)
        };
        let panel = Self {
            faces,
            anchor,
            neighbors,
        };
        let initial = panel.labels(&vec![0; rest.len()], &vec![false; panel.faces.len()])?;
        if initial.iter().any(|&i| i != initial[0]) {
            return Err("expected a single connected panel at rest".into());
        }
        Ok(panel)
    }

    /// Supply full structural component IDs, and one failure flag per face.
    /// Mark faces carried by failed edges as soon as those edges break,
    /// including when the contact pass consumes those changes a step later.
    /// A face spanning different components never joins their paint.
    pub fn labels(&self, pieces: &[u32], dead: &[bool]) -> Result<Vec<u32>, String> {
        self.labels_after(pieces, dead, &vec![0; self.anchor.len()])
    }

    /// For a sequence of release poses pass the previous result (initially
    /// all zeroes). A vertex at the tip of a crack can belong to two face
    /// patches. If one later disappears its support must not rejoin the other.
    pub fn labels_after(
        &self,
        pieces: &[u32],
        dead: &[bool],
        previous: &[u32],
    ) -> Result<Vec<u32>, String> {
        if pieces.len() != self.anchor.len()
            || previous.len() != pieces.len()
            || dead.len() != self.faces.len()
        {
            return Err(
                "expected one component and prior label per node and one flag per panel face"
                    .into(),
            );
        }
        let mut seen: Vec<_> = self
            .faces
            .iter()
            .zip(dead)
            .map(|(&[a, b, c], &gone)| {
                gone || pieces[a as usize] != pieces[b as usize]
                    || pieces[a as usize] != pieces[c as usize]
            })
            .collect();
        let mut choice = vec![usize::MAX; pieces.len()];
        let mut scores = vec![(0, 0); pieces.len()];
        for root in 0..self.faces.len() {
            if seen[root] {
                continue;
            }
            let mut region = vec![root];
            seen[root] = true;
            let mut count = vec![0usize; pieces.len()];
            let mut head = 0;
            while head < region.len() {
                let t = region[head];
                head += 1;
                for i in self.faces[t] {
                    count[i as usize] += 1;
                }
                for &other in &self.neighbors[t] {
                    if !seen[other] {
                        region.push(other);
                        seen[other] = true;
                    }
                }
            }
            // A shared tip has only one physical position. Choose its
            // strongest local fan by incident face count, then total patch
            // size, then lowest source face. Never promote a point to a seam.
            for (i, n) in count.into_iter().enumerate() {
                let score = (n, region.len());
                if n > 0 && score > scores[i] {
                    scores[i] = score;
                    choice[i] = root;
                }
            }
        }
        let mut first = std::collections::BTreeMap::new();
        let mut labels: Vec<_> = choice
            .iter()
            .enumerate()
            .map(|(i, &g)| {
                if g == usize::MAX {
                    i as u32
                } else {
                    *first.entry((g, previous[i])).or_insert(i as u32)
                }
            })
            .collect();
        for (i, &a) in self.anchor.iter().enumerate() {
            if pieces[i] == pieces[a] && previous[i] == previous[a] {
                labels[i] = labels[a];
            }
        }
        Ok(labels)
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
    fn successive_releases_preserve_exact_votes_on_the_packed_grid() {
        let mut v = mixed();
        // Positive supports on each final side total 4327 units. The first
        // two separations remove small influences that would perturb a tie
        // if weights were destructively renormalized after each separation.
        let q = [300, 3369, 76, 3879, 958, 71, 2, 10, 1];
        v.w = q
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                (
                    i as u32,
                    w as f32 / 8192.,
                    (i == 0) as u8 as f32,
                    (i == 1) as u8 as f32,
                )
            })
            .collect();
        let nodes = std::array::from_fn::<_, 9, _>(|i| Vec3::new(1., i as f32, (i % 2) as f32));
        let mut skin = FragmentSkin::new(vec![v], vec![], nodes.len()).unwrap();
        skin.split(&nodes, &[0, 0, 0, 0, 0, 0, 1, 0, 0]).unwrap();
        skin.split(&nodes, &[0, 0, 0, 0, 0, 0, 1, 2, 0]).unwrap();
        skin.split(&nodes, &[4, 3, 4, 4, 3, 4, 1, 2, 4]).unwrap();
        assert_eq!(skin.draw().1, [4]);
    }

    #[test]
    fn losing_an_axis_alone_releases_it_without_a_jump() {
        let mut points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE, 2. * Vec3::Y];
        let mut skin = FragmentSkin::new(vec![mixed()], vec![], 5).unwrap();
        skin.split(&points, &[0, 0, 0, 1, 0]).unwrap();
        assert_eq!(skin.release[0].as_ref().unwrap().anchors, [0, 4, 1]);
        points[4].z += 0.25;
        let (p, n) = skin.eval(0, &points);
        skin.split(&points, &[0, 0, 0, 1, 2]).unwrap();
        points[4] = Vec3::splat(500.);
        let (q, m) = skin.eval(0, &points);
        assert!(q.distance(p) < 1e-6 && m.distance(n) < 1e-6);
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

    #[test]
    fn sheet_opens_while_a_brace_still_connects_both_sides() {
        let points = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::X + Vec3::Z,
            Vec3::Y + Vec3::Z,
            Vec3::Z * 0.95,
        ];
        let sheet = SurfacePatches::new(&points, vec![[0, 1, 2], [1, 2, 3], [3, 4, 5]]).unwrap();
        let v = mixed();
        let mut other = v.clone();
        other.w[0].1 = 0.1;
        other.w[3].1 = 0.6;
        let mut skin = FragmentSkin::new(
            vec![v.clone(), v.clone(), v.clone(), other],
            vec![[0, 1, 2], [1, 2, 3]],
            points.len(),
        )
        .unwrap();
        let initial = skin.eval(0, &points);
        let intact = sheet.labels(&[0; 7], &[false; 3]).unwrap();
        assert_eq!(skin.split(&points, &intact).unwrap(), 0);
        assert_eq!(skin.eval(0, &points), initial);

        // One physical component remains, but its sheet has opened.
        let patches = sheet.labels(&[0; 7], &[false, true, false]).unwrap();
        assert_eq!(patches, [0, 0, 0, 3, 3, 3, 3]);
        assert_eq!(skin.split(&points, &patches).unwrap(), 1);
        assert_eq!(skin.split(&points, &patches).unwrap(), 0);
        let mut moved = points;
        for p in &mut moved[3..] {
            *p += Vec3::X * 10.;
        }
        assert!(skin.eval(0, &moved).0.distance(initial.0) < 1e-6);
        assert!(
            skin.eval(3, &moved)
                .0
                .distance(skin.eval(3, &points).0 + Vec3::X * 10.)
                < 1e-6
        );

        // Component IDs overrule a stale collision face and a nearby
        // reinforcement that physically detached from its sheet anchor.
        let split = sheet.labels(&[0, 0, 0, 1, 1, 1, 0], &[false; 3]).unwrap();
        assert_eq!(split, [0, 0, 0, 3, 3, 3, 6]);
    }

    #[test]
    fn a_crack_releases_at_a_shared_tip_without_regrowing_on_the_next_break() {
        let points = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z, Vec3::ONE];
        let panel = SurfacePatches::new(&points, vec![[0, 1, 2], [1, 2, 3], [2, 3, 4]]).unwrap();
        let pieces = [0; 5];
        assert_eq!(panel.labels(&pieces, &[false; 3]).unwrap(), pieces);
        let split = panel.labels(&pieces, &[false, true, false]).unwrap();
        assert_eq!(split, [0, 0, 0, 3, 3]);
        let next = panel
            .labels_after(&pieces, &[true, true, false], &split)
            .unwrap();
        assert_eq!(next, [0, 1, 2, 3, 3]);
        assert!(panel.labels_after(&pieces, &[true; 3], &[0; 4]).is_err());
    }

    #[test]
    fn reject_disconnected_panels_and_misaligned_damage() {
        let rest = [
            Vec3::ZERO,
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::X + Vec3::Z,
            Vec3::Y + Vec3::Z,
        ];
        assert!(SurfacePatches::new(&rest, vec![[0, 1, 2], [3, 4, 5]]).is_err());
        assert!(SurfacePatches::new(&rest, vec![[0, 1, 6]]).is_err());
        let sheet = SurfacePatches::new(&rest, vec![[0, 1, 2]]).unwrap();
        assert!(sheet.labels(&[0; 6], &[]).is_err());
        assert!(sheet.labels(&[0; 5], &[true]).is_err());
    }
}
