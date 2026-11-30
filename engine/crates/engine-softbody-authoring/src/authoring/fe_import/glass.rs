//! Glass: visual only, bound to its opening's frame, shattering when that frame deforms
//! (rulebook §8 V3, V5; `engine/docs/fe-import.md` "Binding the visual mesh").
//!
//! A pane (a `visual.json` mesh read as glass, one per glazed opening: `fe_visual.py` makes it
//! one smooth closed pane of every laminate layer) carries no structure and has no collision of
//! its own: the car's skin already spans its opening. What it gets, as the generated cars'
//! panes do (`gen2::mesh` deform groups, `gen2::body2` `SCREENS`):
//!
//! - **its ring**: its own part's nodes within [`REACH_M`] of the pane (grown by [`REACH_STEP`]
//!   to [`REACH_MAX_M`] until at least [`MIN_TRIGGERS`] beams join two of them), the frame round
//!   the opening; the coarse car has no node in a pane, so these are its edge's;
//! - **its deform group**, named as the mesh: every beam of the part joining two ring nodes that
//!   can yield or break carries it with [`TRIGGER_RATIO`] (the builder's screens' 0.02, inside
//!   V5's 0.005-0.05). A beam two panes would share goes to the pane nearer its middle. The
//!   pane's flexbody row names the group, so the loader (`flexmesh`, the rule the solver's deform
//!   groups follow: a beam broken, or its rest length moved past the ratio) shatters it: a
//!   tempered pane is dropped and throws its shards, the windscreen (`windshield` in its name)
//!   is laminated and cracks in its frame;
//! - **its binding** over the ring's nodes alone within the glass bound (V3, Σ|A| ≤ 3): the
//!   pane interpolates its frame (any rigid motion exactly), not the part's nodes across the
//!   body, so it does not stretch or crease with the panels; where no such fit exists it binds
//!   as before (the part's nodes) and the report says so.
//!
//! The beams are found from the pane and the part's nodes; where the reduction has no nodes
//! near an opening's edge the ring stays short and the report gives the numbers (no node is
//! added for glass: that would change the physics).

use super::bind::MeshInfo;
use super::coarse::{CoarseCar, DeformGroup};
use crate::glb::Glb;
use glam::DVec3;
use serde::Serialize;

/// The trigger ratio of every pane's beams (V5; `gen2::body2::SCREENS`' 0.02).
pub const TRIGGER_RATIO: f64 = 0.02;
/// V5: at least this many trigger beams a pane.
pub const MIN_TRIGGERS: usize = 12;
/// The ring's first reach from the pane (m), its growth and its limit.
pub const REACH_M: f64 = 0.08;
pub const REACH_STEP: f64 = 0.02;
pub const REACH_MAX_M: f64 = 0.30;

/// One pane's ring.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Ring {
    pub mesh: String,
    /// The deform group (the mesh's name).
    pub group: String,
    /// The coarse part it binds to and whose beams ring it.
    pub part: String,
    /// The ring's nodes (indices into the coarse car's nodes).
    pub nodes: Vec<u32>,
    /// Beams carrying the group (after shared beams went to the nearer pane).
    pub beams: usize,
    pub reach_m: f64,
    pub ratio: f64,
    /// The pane's worst vertex distance to its nearest ring node (m): how far the frame's
    /// nodes are from the pane's edge.
    pub gap_max_m: f64,
    /// V5 met: at least [`MIN_TRIGGERS`] beams.
    pub v5: bool,
    /// The part's nodes by their distance to the pane (m), nearest first: the binding's
    /// pool grows along it where the ring alone gives no fit.
    #[serde(skip)]
    pub by_distance: Vec<(u32, f64)>,
    /// The binding's pool: nodes and reach (m), set by [`bind_pane`].
    pub bound_nodes: usize,
    pub bound_reach_m: f64,
}

/// The binding's pool growth past the ring (m) where its nodes give no fit within the glass
/// bound (a door's window frame alone lies in one plane).
pub const POOL_STEP: f64 = 0.10;

/// The pane bound over its ring's nodes within the glass bound (V3), the pool grown by
/// [`POOL_STEP`] along the part's nodes where that gives no fit (nodes in one plane), up to the
/// part's every node. `rest`: the nodes where the JBeam puts them; `vp`, `vn` the pane's
/// vertices and normals there. None: no fit within the bound at all.
pub fn bind_pane(r: &mut Ring, rest: &[glam::Vec3], vp: &[glam::Vec3], vn: &[glam::Vec3]) -> Option<(Vec<crate::flexskin::Vert>, f64)> {
    let mut reach = r.reach_m;
    loop {
        let ids: Vec<u32> = r.by_distance.iter().filter(|x| x.1 < reach + 1e-9).map(|x| x.0).collect();
        if ids.len() >= crate::flexskin::MIN_NODES {
            let at: Vec<glam::Vec3> = ids.iter().map(|&i| rest[i as usize]).collect();
            if let Ok(f) = crate::flexskin::bind_with(&ids, &at, vp, vn, Some(crate::authoring::gen2::gen3::GLASS_AMP_MAX)) {
                r.bound_nodes = ids.len();
                r.bound_reach_m = reach;
                return Some(f);
            }
        }
        if ids.len() == r.by_distance.len() {
            return None;
        }
        reach += POOL_STEP;
    }
}

/// The pane's vertices, at most about 1,500 of them (evenly through its list).
fn pane_points(m: &crate::glb::Mesh) -> Vec<DVec3> {
    let all: Vec<DVec3> = m.prims.iter().flat_map(|p| p.pos.iter()).map(|q| DVec3::new(q[0] as f64, q[1] as f64, q[2] as f64)).collect();
    let step = (all.len() / 1500).max(1);
    all.into_iter().step_by(step).collect()
}

fn nearest(pts: &[DVec3], x: DVec3) -> f64 {
    pts.iter().map(|p| p.distance(x)).fold(f64::INFINITY, f64::min)
}

/// Find every pane's ring and give its beams the pane's deform group (in `cc`). Meshes that
/// are not glass, or whose part is not the car's, are left to the binding (which reports
/// them). Deterministic: panes in the glb's order, beams in the car's.
pub fn ring_panes(cc: &mut CoarseCar, glb: &Glb, info: &[MeshInfo]) -> Vec<Ring> {
    let mut rings: Vec<(Ring, Vec<DVec3>, Vec<usize>)> = Vec::new();
    for m in &glb.meshes {
        let Some(mi) = info.iter().find(|x| x.name == m.name) else { continue };
        if !mi.is_glass() {
            continue;
        }
        let Some(part) = super::bind::coarse_part(cc, &mi.part).map(str::to_string) else { continue };
        let pts = pane_points(m);
        if pts.is_empty() {
            continue;
        }
        let own: Vec<usize> = (0..cc.nodes.len()).filter(|&i| cc.nodes[i].part == part).collect();
        let d: Vec<(usize, f64)> = own.iter().map(|&i| (i, nearest(&pts, DVec3::from_array(cc.nodes[i].pos)))).collect();
        let index: std::collections::HashMap<&str, usize> = cc.nodes.iter().enumerate().map(|(i, n)| (n.name.as_str(), i)).collect();
        let mut reach = REACH_M;
        let (nodes, beams) = loop {
            let ring: Vec<usize> = d.iter().filter(|x| x.1 < reach).map(|x| x.0).collect();
            let inside = |n: &str| index.get(n).is_some_and(|i| ring.contains(i));
            let beams: Vec<usize> = cc
                .beams
                .iter()
                .enumerate()
                .filter(|(_, b)| inside(&b.a) && inside(&b.b) && (b.yield_n.is_some() || b.break_n.is_some()))
                .map(|(j, _)| j)
                .collect();
            if beams.len() >= MIN_TRIGGERS || reach + REACH_STEP > REACH_MAX_M + 1e-9 {
                break (ring, beams);
            }
            reach += REACH_STEP;
        };
        let gap = pts.iter().map(|p| nodes.iter().map(|&i| p.distance(DVec3::from_array(cc.nodes[i].pos))).fold(f64::INFINITY, f64::min)).fold(0.0, f64::max);
        let ring = Ring {
            mesh: m.name.clone(),
            group: m.name.clone(),
            part,
            nodes: nodes.iter().map(|&i| i as u32).collect(),
            beams: 0,
            reach_m: reach,
            ratio: TRIGGER_RATIO,
            gap_max_m: if gap.is_finite() { gap } else { f64::INFINITY },
            v5: false,
            by_distance: {
                let mut v: Vec<(u32, f64)> = d.iter().map(|&(i, x)| (i as u32, x)).collect();
                v.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                v
            },
            bound_nodes: 0,
            bound_reach_m: 0.0,
        };
        rings.push((ring, pts, beams));
    }
    // A beam two panes want goes to the one nearer its middle.
    let mid = |cc: &CoarseCar, j: usize| {
        let p = |n: &str| DVec3::from_array(cc.nodes.iter().find(|x| x.name == n).unwrap().pos);
        0.5 * (p(&cc.beams[j].a) + p(&cc.beams[j].b))
    };
    let mut owner: std::collections::BTreeMap<usize, (f64, usize)> = Default::default();
    for (k, (_, pts, beams)) in rings.iter().enumerate() {
        for &j in beams {
            let dist = nearest(pts, mid(cc, j));
            let e = owner.entry(j).or_insert((dist, k));
            if dist < e.0 {
                *e = (dist, k);
            }
        }
    }
    for (&j, &(_, k)) in &owner {
        cc.beams[j].deform_group = Some(DeformGroup { name: rings[k].0.group.clone(), trigger_ratio: TRIGGER_RATIO });
        rings[k].0.beams += 1;
    }
    rings
        .into_iter()
        .map(|(mut r, _, _)| {
            r.v5 = r.beams >= MIN_TRIGGERS;
            r
        })
        .collect()
}

/// The report's glass lines: one per pane.
pub fn text(rings: &[Ring]) -> String {
    let mut s = String::new();
    for r in rings {
        s += &format!(
            "  glass {}: part {}, deform group {} on {} ring beams (V5 >= {}: {}) at ratio {}, {} ring nodes within {:.2} m, pane at most {:.3} m from a ring node; bound on {} nodes within {:.2} m\n",
            r.mesh,
            r.part,
            r.group,
            r.beams,
            MIN_TRIGGERS,
            if r.v5 { "met" } else { "NOT met" },
            r.ratio,
            r.nodes.len(),
            r.reach_m,
            r.gap_max_m,
            r.bound_nodes,
            r.bound_reach_m
        );
    }
    s
}
