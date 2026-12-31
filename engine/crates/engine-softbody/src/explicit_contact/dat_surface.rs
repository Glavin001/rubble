use super::{ExplicitBeams, Vec3};
use crate::{explicit_beams::{ExplicitKind, NODE_CONTACTER}, explicit_surface::segment_kind};

/// A vehicle's live collision surface: its triangles (not torn, not anti-clip only) and
/// their edges, each once, with the sides of its torn triangles that still hold
/// ([`ExplicitBeams::torn_strips`]): a tear takes the face away, not the metal beside it. Such a
/// side was an edge of the face the step before, so nothing lies across it.
pub(crate) struct Surface {
    pub tris: Vec<[u32; 3]>,
    pub edges: Vec<[u32; 2]>,
    struts: Vec<[u32; 2]>,
    /// The skin's edges followed by the internal members ([`internal_members`]), if any.
    outer: Vec<[u32; 2]>,
    pub nodes: Vec<u32>,
    /// Live vertices plus authored contact points when another vehicle exists.
    /// The self-clearance invariant applies to the live skin alone.
    pub external: Vec<u32>,
    pub projected_shell: bool,
}

pub(crate) fn surface(v: &ExplicitBeams) -> Surface {
    let (mut tris, mut strips) = (Vec::new(), Vec::new());
    for (t, tri) in v.triangles.iter().enumerate().filter(|&(t, _)| !v.tri_anti_only(t)) {
        if v.tri_torn(t) {
            strips.extend(v.torn_strips(t).filter(|e| !e.iter().any(|&i| v.is_retired(i as usize))));
        } else if !tri.nodes.iter().any(|&i| v.is_retired(i as usize)) {
            tris.push(tri.nodes);
        }
    }
    let mut edges: Vec<[u32; 2]> = tris
        .iter()
        .flat_map(|t| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]])
        .chain(strips)
        .map(|[a, b]| [a.min(b), a.max(b)])
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let mut nodes: Vec<u32> = tris.iter().flatten().chain(edges.iter().flatten()).copied().collect();
    nodes.sort_unstable();
    nodes.dedup();
    // An unskinned truss has no triangle edges. Its explicitly contacting
    // axial members can enter a panel sideways without a point-face hit.
    // Never infer wires from an empty *live* skin after a panel tears.
    let mut struts = Vec::new();
    if v.edge_contact && v.triangles.is_empty() {
        let live = |i: u32| !v.is_retired(i as usize) && v.nodes[i as usize].has(NODE_CONTACTER);
        for b in &v.beams {
            if !b.broken && b.a != b.b && segment_kind(b.kind) && live(b.a) && live(b.b) {
                struts.push([b.a.min(b.b), b.a.max(b.b)]);
            }
        }
        struts.sort_unstable();
        struts.dedup();
    }
    Surface {
        tris,
        edges,
        struts,
        outer: Vec::new(),
        external: nodes.clone(),
        projected_shell: false,
        nodes,
    }
}

impl Surface {
    pub(super) fn has_struts(&self) -> bool {
        !self.struts.is_empty()
    }

    /// The points swept against the body's own skin. Internal points (a bumper bar's nodes) hit
    /// other bodies, so they must stay inside their own skin too. One that leaves through it can
    /// end up behind another car's panel and hold the two together (strict's laws only).
    pub(super) fn own_points(&self, laws: bool) -> &[u32] {
        if laws { &self.external } else { &self.nodes }
    }

    /// The thickness (m) of an own pair. An internal point may be authored closer to the skin
    /// than `gap`. It then keeps less than its distance at the `first` step, so a body at rest
    /// carries no contact.
    pub(super) fn own_gap(&self, first: &[Vec3], i: u32, tri: [u32; 3], gap: f32) -> f32 {
        if self.nodes.binary_search(&i).is_ok() {
            return gap;
        }
        let [a, b, c] = tri.map(|j| first[j as usize]);
        let p = first[i as usize];
        let rest = (p - super::closest_on_triangle(p, a, b, c)).length();
        assert!(rest > 1e-5, "continuous contact: internal node {i} lies on its own skin {tri:?} at spawn; the authoring must keep them apart");
        gap.min(0.9 * rest)
    }

    /// Crossed internal braces are permitted in the rest pose. Only the
    /// external sweep uses the struts. Skinned bodies use their live edges, and under strict's
    /// laws their internal members too.
    pub(super) fn contact_edges(&self, own: bool) -> &[[u32; 2]] {
        if own || (self.struts.is_empty() && self.outer.is_empty()) {
            &self.edges
        } else if self.struts.is_empty() {
            &self.outer
        } else {
            &self.struts
        }
    }

    /// Whether external edge `k` is an internal member. Two of them may pass each other. Only
    /// a member through a sheet can hold two bodies together.
    pub(super) fn is_member(&self, k: usize) -> bool {
        !self.outer.is_empty() && k >= self.edges.len()
    }
}

/// The unbroken beams between two contact points of `v`, at least one of them on none of its live
/// triangles, but for those that are edges already (a torn triangle's strips).
/// Such a point is stopped by another body's panel. If the panel's edge could pass through the
/// point's own beams, the panel would end up behind it and hold the bodies together. Not a support:
/// it only pushes two parts apart when they press together, and nothing is there to meet.
fn internal_members(v: &ExplicitBeams, s: &Surface) -> Vec<[u32; 2]> {
    let on = |list: &[u32], i: u32| list.binary_search(&i).is_ok();
    let mut skin: Vec<u32> = s.tris.iter().flatten().copied().collect();
    skin.sort_unstable();
    let mut members: Vec<[u32; 2]> = v
        .beams
        .iter()
        .filter(|b| !b.broken && b.a != b.b && segment_kind(b.kind))
        .filter(|b| !matches!(b.kind, ExplicitKind::Support | ExplicitKind::JbeamSupport))
        .filter(|b| on(&s.external, b.a) && on(&s.external, b.b) && !(on(&skin, b.a) && on(&skin, b.b)))
        .map(|b| [b.a.min(b.b), b.a.max(b.b)])
        .filter(|m| s.edges.binary_search(m).is_err())
        .collect();
    members.sort_unstable();
    members.dedup();
    members
}

pub(super) fn world_surfaces(vehicles: &[ExplicitBeams], dat: &super::Dat) -> Vec<Surface> {
    let mut surf: Vec<Surface> = vehicles.iter().map(surface).collect();
    for (k, (s, v)) in surf.iter_mut().zip(vehicles).enumerate() {
        // A projected envelope and its internal construction nodes
        // must not both resist the same impact. Keep mixed worlds
        // per body. An explicit full-contact request takes priority.
        s.projected_shell = v.projected_shell
            && !v.contact_every_node
            && !v.contact_offset.is_empty()
            && !v.triangles.is_empty()
            && !dat.velocity
            && !dat.paint;
        if s.projected_shell || (vehicles.len() == 1 && !dat.laws()) {
            continue;
        }
        s.external.extend(
            v.contact_points
                .iter()
                .copied()
                .filter(|&i| !v.is_retired(i as usize)),
        );
        s.external.sort_unstable();
        s.external.dedup();
        if dat.laws() && !v.triangles.is_empty() {
            let mut members = internal_members(v, s);
            if let Some(guarded) = dat.guarded.get(k) {
                members.retain(|m| guarded.contains(m));
            }
            if !members.is_empty() {
                s.outer = s.edges.iter().copied().chain(members).collect();
            }
        }
    }
    surf
}

/// The step's surfaces from its start positions `x`, after admitting new internal members.
///
/// Contact prevents a crossing, it cannot repair one. A link between two skin points carries no
/// contact of its own, so another body's panel may already lie across it when a tear takes the
/// skin off one of its ends. Such a link is guarded from the first step that starts clear of it.
pub(super) fn surfaces_at(vehicles: &[ExplicitBeams], dat: &mut super::Dat, x: &[Vec<Vec3>]) -> Vec<Surface> {
    if dat.laws() {
        let before = std::mem::take(&mut dat.guarded);
        let all = world_surfaces(vehicles, dat);
        dat.guarded = (0..all.len())
            .map(|a| {
                let crossed = |[p, q]: [u32; 2]| {
                    let (p, q) = (x[a][p as usize], x[a][q as usize]);
                    all.iter().enumerate().any(|(b, s)| b != a && s.tris.iter().any(|t| {
                        let [i, j, k] = t.map(|i| x[b][i as usize]);
                        seg_crosses(p, q, i, j, k)
                    }))
                };
                let members = all[a].outer.iter().skip(all[a].edges.len()).copied();
                members.filter(|&m| before.get(a).is_some_and(|g| g.contains(&m)) || !crossed(m)).collect()
            })
            .collect();
    }
    world_surfaces(vehicles, dat)
}

/// Whether segment `p q` passes through triangle `a b c` (signed volumes in f64).
pub(crate) fn seg_crosses(p: Vec3, q: Vec3, a: Vec3, b: Vec3, c: Vec3) -> bool {
    let d = |v: Vec3| v.as_dvec3();
    let vol = |w: glam::DVec3, x: glam::DVec3, y: glam::DVec3, z: glam::DVec3| {
        (x - w).cross(y - w).dot(z - w)
    };
    let (p, q, a, b, c) = (d(p), d(q), d(a), d(b), d(c));
    let (sp, sq) = (vol(a, b, c, p), vol(a, b, c, q));
    if sp * sq >= 0.0 {
        return false;
    }
    let (s1, s2, s3) = (vol(p, q, a, b), vol(p, q, b, c), vol(p, q, c, a));
    (s1 > 0.0 && s2 > 0.0 && s3 > 0.0) || (s1 < 0.0 && s2 < 0.0 && s3 < 0.0)
}
