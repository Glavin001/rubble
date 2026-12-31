//! Contact responses (`Dat::velocity`; `ccd_vel`): the response over the listed pairs
//! and the spheres the vehicles' rigid proxies carry, the listing grown when the response
//! moved nodes past its reach.

use super::{list_pairs, Dat, DatStats, Rec, Surface, STEP};
use crate::explicit_beams::ExplicitBeams;
use glam::Vec3;
use super::super::ccd_vel::support::Geometry;
use super::super::ccd::{CcdPair, Clearance};

// Broad phase and the post-impulse coverage check must use the same bound.
pub(super) fn relative_travel(refs: &[(Vec3, Vec3)], a: usize, b: usize) -> f32 {
    (refs[a].0 - refs[b].0).length().max((refs[a].1 - refs[b].1).length() * STEP)
}

pub(super) fn search_reach(reach: &[f32], a: usize, b: usize, apart: f32) -> f32 {
    4.0 * (reach[a] + reach[b] + apart)
}

impl Dat {
    /// Strict contact's laws: with strict contact, and in velocity contact unless a control turns
    /// them off ([`Self::velocity_laws`]).
    pub(super) fn laws(&self) -> bool {
        self.require_deformable || (self.velocity && self.velocity_laws)
    }

    /// Solve what the iterations leave unsettled directly, one connected group at a time, before anything is held rigid.
    /// A stack pressed between two things that do not move needs it: held rigid it cannot give, so the same step comes
    /// back unsettled for good.
    pub fn solve_stalled_exactly(&mut self, enabled: bool) {
        self.warm.exact = enabled;
    }

    /// Record the rigid projections in each velocity step, across relists.
    /// The subsequent road response is separate.
    pub fn trace_rigid_zones(&mut self, enabled: bool) {
        self.warm.zone_trace = enabled.then(Vec::new);
        self.warm.unsettled.clear();
    }

    /// Individual residuals before fallback across this step's inelastic
    /// row passes. Requires trace_rigid_zones. A residual does not by
    /// itself imply that the final motion crossed or created energy.
    pub fn unsettled_rows(&self) -> &[super::super::UnsettledRow] {
        &self.warm.unsettled
    }

    pub fn rigid_zone_trace(&self) -> &[super::super::ZoneWork] {
        self.warm.zone_trace.as_deref().unwrap_or_default()
    }

    /// Each pair's nodes and normal impulse (N s) at the end of the last step's velocity solve: what
    /// carried load. What the rigid zones moved after it is in [`Self::rigid_zone_trace`].
    pub fn loads(&self) -> impl Iterator<Item = (&[(usize, u32); 4], f32)> {
        self.warm.next.iter().map(|(k, &l)| (k, l)).filter(|x| x.1 > 0.0)
    }

    /// Experimental extra velocity rows for inter-body contacts on
    /// rotating offset skins. Also recognize two identical shared-edge
    /// loads in the normal fallback. Endpoint tests do not certify a full sweep.
    pub fn moving_surface_contact(&mut self, enabled: bool) {
        self.warm.moving_enabled = enabled;
        self.warm.moving_start.clear();
    }

    /// Include witnesses that enter an edge or triangle during the step.
    /// Used only by the moving surface experiment.
    pub fn track_feature_entry(&mut self, enabled: bool) {
        self.warm.feature_entry = enabled;
    }

    /// Use the normal at swept edge contact, with a balanced reaction at the kick.
    /// Only applies with moving surfaces and finite entry enabled.
    pub fn normal_edge_impulse(&mut self, enabled: bool) {
        self.warm.normal_edge_impulse = enabled;
    }

    /// Experimental CPU path. Keep proven separated rows out of rigid impact zones.
    pub fn isolate_settled_contacts(&mut self, enabled: bool) {
        self.warm.isolate_settled = enabled;
    }
    /// Opt-in CPU experiment. Resolve a stalled compressive load using
    /// a direct normal solve and verify even the last round against CCD.
    /// Keep the moving surface experiment independently selectable.
    pub fn refine_pressed_contacts(&mut self, enabled: bool) {
        self.warm.refine_pressed = enabled;
    }

    /// Signed work in joules from just the supplemental rows in the last
    /// velocity step. This is already included in the whole-step meter.
    pub fn moving_surface_work(&self) -> f64 {
        self.warm.moving_work
    }

    pub(super) fn capture_surface(&mut self, cars: &[ExplicitBeams]) {
        if self.warm.moving_enabled {
            assert!(self.velocity && !self.paint && self.penalty == 0. && self.velocity_restitution == 0.,
                "moving surfaces require inelastic velocity contact on structural nodes");
            self.warm.moving_start = cars.iter().map(|v| {
                super::super::edge::contact_surface_positions(v).into_iter().map(|x| v.origin + x).collect()
            }).collect();
        }
    }

    /// Experimental CPU verification of the last settled velocity solve
    /// before the rigid fallback. Keep off for vehicle baselines while
    /// offset crashes still lose excess contact energy.
    pub fn verify_final_sweep(&mut self, enabled: bool) {
        self.warm.verify_last = enabled;
    }

    // Roll over impulse history once per time step. A relist is still
    // part of the same step and must not convert pressure into a bounce.
    pub(super) fn begin_velocity_step(&mut self) {
        if self.surface_impacts {
            assert!((0.0..=1.0).contains(&self.velocity_restitution));
        }
        self.warm.surface_impacts = self.surface_impacts;
        self.warm.measure_rows = self.measure_energy;
        self.warm.pressure = self.pressure;
        self.warm.fixed_face_first = self.fixed_face_first;
        if let Some(log) = &mut self.warm.zone_trace { log.clear(); }
        self.warm.unsettled.clear();
        self.warm.moving_rows.clear();
        self.warm.moving_work = 0.;
        self.warm.prev = std::mem::take(&mut self.warm.next);
        if !self.warm_starts {
            self.warm.prev.clear();
        }
        self.warm.touched_prev = std::mem::take(&mut self.warm.touched_next);
    }

    // The motion envelope starts at the contact boundary. Even a
    // static edge can carry pressure. Preserve the impact configuration.
    pub(super) fn pressure_floor(&self, own: bool) -> f32 {
        if !(self.velocity && (self.pressure || self.laws())) { return 0.; }
        if own { self.self_gap.max(self.min_gap) } else { self.min_gap }
    }
}

/// The response (positions `x1` and velocities `vs` moved): the CCD's `pairs`, the rigid
/// proxies' spheres (velocity contact only), and [`relist`].
#[allow(clippy::too_many_arguments)]
pub(super) fn respond(vehicles: &mut [ExplicitBeams], dat: &mut Dat, recs: &mut Vec<Rec>, own_reach: &mut [f32], surf: &[Surface], off: &[Vec<Vec3>], x0: &[Vec<Vec3>], x1: &mut Vec<Vec<Vec3>>, vs: &mut Vec<Vec<Vec3>>, m: &[Vec<f32>], im: &[Vec<f32>], vpre: &[Vec<Vec3>], reach_v: &[f32], refs: &[(Vec3, Vec3)], pairs: &[CcdPair], offsets: &[Vec<Vec3>], st: &mut DatStats) {
    if !dat.velocity {
        super::super::ccd::resolve(pairs, x0, x1, vs, m, im, STEP, dat.ccd_rounds, dat.soft_zones, (!dat.require_deformable).then_some(dat.zone_rounds), &mut st.ccd, vpre, dat.restitution, None, None, Some(Clearance::Position(surf)), None);
        // The speculative pass and the moving CCD rows can both redirect a
        // node after the node pass tested the wall. Only a new wall reaction
        // requires more moving constraints on this path.
        let walls = super::walls::Walls::new(vehicles, offsets, dat.ground_guard);
        if walls.active() {
            relist(dat, recs, own_reach, surf, off, x0, x1, vs, m, im, vpre, reach_v, refs, pairs, &[], None, &walls, None, st);
        }
        let pushed = walls.pushed.take();
        super::walls::Walls::react(vehicles, pushed);
        return;
    }
    if std::env::var("DAT_ZONE_WHY").is_ok() {
        super::super::ccd::set_beam_hops(vehicles.iter().map(|v| v.beams.iter().map(|b| (b.a, b.b)).collect()).collect());
    }
    // The spheres the vehicles' rigid proxies carry are bodies of the solve too (a
    // fast rigid body into a car): one node each after the vehicles', its centre
    // against the vehicle's collision triangles at its physical radius.
    let balls = sphere_bodies(vehicles);
    // So are the edges and corners of the fixed boxes near them, before the spheres. Only
    // where contact must be deformable: the rigid fallback would freeze whatever touches a
    // wall's edge (Kit, half wall, 108 km/h: contact took 131 kJ, against 72 without).
    let boxes = if dat.laws() { super::walls::edges::walls(vehicles, x0, x1) } else { Vec::new() };
    let nv = x0.len();
    let nb = nv + boxes.len();
    let (mut x0e, mut x1e, mut vse, mut me, mut ime, mut vpe) = (x0.to_vec(), x1.clone(), vs.clone(), m.to_vec(), im.to_vec(), vpre.to_vec());
    for b in &boxes {
        x0e.push(b.corners.to_vec());
        x1e.push(b.corners.to_vec());
        vse.push(vec![Vec3::ZERO; 8]);
        me.push(vec![super::walls::edges::CORNER_MASS; 8]);
        ime.push(vec![1.0 / super::walls::edges::CORNER_MASS; 8]);
        if !vpe.is_empty() {
            vpe.push(vec![Vec3::ZERO; 8]);
        }
    }
    for b in &balls {
        x0e.push(vec![b.c]);
        x1e.push(vec![b.c + b.v * STEP]);
        vse.push(vec![b.v]);
        me.push(vec![b.m]);
        ime.push(vec![1.0 / b.m]);
        if !vpe.is_empty() {
            vpe.push(vec![b.v]);
        }
    }
    dat.warm.first_sphere = (!balls.is_empty()).then_some(nb);
    // Keep the broad-phase search allowance out of the physical radius.
    // (Ordinary velocity contact keeps the bare radius: its rigid zones took 12 kJ, not 7, of a
    // 100 km/h ball strike held at the paint.)
    let paint = if dat.laws() { off } else { &[] };
    let mut extra = sphere_pairs(&balls, surf, paint, &x0e, &x1e, nb, dat.min_gap.max(0.002));
    extra.extend(super::walls::edges::pairs(&boxes, vehicles, surf, &x0e, &x1e, nv, dat.min_gap));
    let mut all: Vec<super::super::ccd::CcdPair> = pairs.iter().cloned().chain(extra.iter().cloned()).collect();
    // The kicked velocities: the impact law's guard's reference (`ccd::resolve`).
    dat.warm.vf = vse.clone();
    if let Some(pane) = dat.weighted_contact.as_mut() {
        assert!(dat.curved_contact.is_none() && dat.velocity_restitution == 1.);
        pane.respond(vehicles, &x0e, &mut x1e, &mut vse);
    } else if dat.curved_contact.is_none() && dat.surface_impacts && dat.velocity_restitution == 1. && dat.penalty == 0. {
        // Let ordinary CCD handle an intervening frame. Test the prefix up
        // to the candidate tap, not the full free flight through the carrier.
        all.retain(|p| !crate::skin_point::WeightedContact::aperture(vehicles,p.k,p.nn,&x0e,&x1e,offsets));
        let blocked = |(point, node): (usize, usize), remaining: f64, end: &[Vec<Vec3>], speed: &[Vec<Vec3>]| {
            // Use the actual skin offset from the contact record. The
            // minimum search gap on a CCD candidate is not material.
            recs.iter().filter(|r| r.len == 4 && r.k.iter().any(|&(body, j)| body == point && j as usize == node))
                .any(|r| {
                    let frame = CcdPair { covered: 0, k: r.k, nn: r.nn, xi: r.d };
                    !crate::skin_point::WeightedContact::aperture(vehicles,r.k,r.nn,&x0e,end,offsets) && frame.blocks_tap(&x0e, end, speed, remaining as f32)
                })
        };
        crate::skin_point::WeightedContact::imported(vehicles, &x0e, &mut x1e, &mut vse, &vpe, offsets, &mut dat.laminate_hits, blocked);
    }
    if let Some(patch) = dat.curved_contact.as_mut() {
        patch.respond(vehicles, &x0e, &mut x1e, &mut vse);
    }
    dat.warm.surface_gap = (dat.surface_impacts && !dat.paint && dat.penalty == 0.
        && off.iter().flatten().all(|v| *v == Vec3::ZERO)).then_some(dat.min_gap);
    dat.warm.point_particles.clear();
    if dat.point_particles && dat.warm.surface_gap.is_some() {
        dat.warm.point_particles.extend(vehicles.iter().map(|v| v.beams.is_empty() && v.triangles.is_empty()));
    }
    dat.warm.support_axes.clear();
    let project = dat.support_projection || (!dat.fixed_face_first && !dat.support_rotation);

    let mut joint = (dat.laws() && !dat.warm.moving_enabled).then(|| joint::Joint::new(&x1e, &vse, st));
    moving(dat, vehicles, recs, off, &x0e, &mut x1e, &mut vse, &ime, &vpe, st, true);
    super::super::ccd::resolve(&all, &x0e, &mut x1e, &mut vse, &me, &ime, STEP, dat.ccd_rounds, dat.soft_zones, (!dat.require_deformable).then_some(dat.zone_rounds), &mut st.ccd, &vpe, dat.velocity_restitution, Some(&mut dat.warm), None, dat.certify_offset_clearance.then_some(Clearance::Offset(off, dat.min_gap)), (project && !dat.paint && !dat.pressure && dat.penalty == 0.).then_some(Geometry { fresh_only: !dat.support_projection, off, gap: dat.min_gap, rotating: dat.support_rotation.then_some(vehicles) }));
    moving(dat, vehicles, recs, off, &x0e, &mut x1e, &mut vse, &ime, &vpe, st, false);
    let walls = super::walls::Walls::new(vehicles, offsets, dat.ground_guard || dat.laws()).returning(if dat.laws() { &vpe } else { &[] });
    let envelope = (std::env::var("DAT_RELIST_ENVELOPE").as_deref() == Ok("1")).then(|| Envelope {
        refs: (0..nv).map(|v| (x1[v][0] - x0[v][0], vs[v][0])).collect(),
        travel: travel(x0, x1),
    });
    relist(dat, recs, own_reach, surf, off, &x0e, &mut x1e, &mut vse, &me, &ime, &vpe, reach_v, refs, &all, &extra, envelope, &walls, joint.as_mut(), st);
    if let Some(j) = &joint {
        j.count(&vse, &vpe, &me, &mut st.ccd);
    }
    let mut pushed = walls.pushed.take();
    for (i, b) in boxes.iter().enumerate() {
        for (&at, &v) in b.corners.iter().zip(&vse[nv + i]).filter(|(_, &v)| v != Vec3::ZERO) {
            let j = v * super::walls::edges::CORNER_MASS;
            st.wall_impulse += j.as_dvec3();
            pushed.extend(b.shape.map(|k| (b.car, k, j, at)));
        }
    }
    super::walls::Walls::react(vehicles, pushed);
    if std::env::var("DAT_MISS").is_ok() {
        miss_dbg(surf, &x0e, &x1e, &all, recs);
    }
    for (i, b) in balls.iter().enumerate() {
        if let Some(r) = vehicles[b.veh].rigid.as_mut() {
            // The velocity solve already applied this impulse. Report it once
            // to the fracture window, outside end_step's pending force sums.
            // A frictionless sphere takes its resultant through the centre.
            let impulse = b.m * (vse[nb + i][0] - b.v);
            let shape = &mut r.shapes[b.shape];
            shape.impulse += impulse;
            // Use the accepted drift, including any relist. Ordinary rows
            // integrate the kick for h, so the difference is zero. A strike
            // after free flight t contributes -t Δv. Its moment about the
            // start centre is (-t Δv) × m v_out = t v_in × J.
            let outgoing = vse[nb + i][0];
            let full = (b.c + b.v * STEP) + (outgoing - b.v) * STEP;
            let split = if dat.surface_impacts { x1e[nb + i][0] - full } else { Vec3::ZERO };
            shape.moment += (b.c - shape.reference).cross(impulse) + split.cross(b.m * outgoing);
            // end_step will add one full drift at the outgoing speed.
            r.bodies[b.body].pos += split;
            shape.peak = shape.peak.max(impulse.length() / STEP);
            r.bodies[b.body].vel = vse[nb + i][0];
        }
    }
    x1e.truncate(nv);
    vse.truncate(nv);
    *x1 = x1e;
    *vs = vse;
}

/// A sphere a vehicle's rigid proxies carry, as a body of velocity contact.
struct Ball {
    veh: usize,
    shape: usize,
    body: usize,
    r: f32,
    c: Vec3,
    v: Vec3,
    m: f32,
}

fn sphere_bodies(vehicles: &[ExplicitBeams]) -> Vec<Ball> {
    let mut out = Vec::new();
    for (veh, v) in vehicles.iter().enumerate() {
        if let Some(rs) = v.rigid.as_ref() {
            for (shape, body, r) in rs.row_spheres() {
                let b = &rs.bodies[body];
                out.push(Ball { veh, shape, body, r, c: b.pos, v: b.vel, m: 1.0 / (b.inv_mass * b.share.max(1.0)) });
            }
        }
    }
    out
}

/// Each sphere's centre (node `nv + i`) against its vehicle's collision triangles near its
/// path: a point-against-triangle pair whose gap is the radius and the surface's paint toward
/// the sphere, as between two cars (`Rec::d`).
fn sphere_pairs(balls: &[Ball], surf: &[Surface], off: &[Vec<Vec3>], x0: &[Vec<Vec3>], x1: &[Vec<Vec3>], nv: usize, search: f32) -> Vec<super::super::ccd::CcdPair> {
    let mut out = Vec::new();
    for (i, b) in balls.iter().enumerate() {
        let (c0, c1) = (x0[nv + i][0], x1[nv + i][0]);
        let v = b.veh;
        // The surface's paint toward the sphere at the pair's closest point.
        let paint = |nn: usize, k: &[u32], at: [Vec3; 4]| -> f32 {
            let (w, gap) = super::super::ccd::closest(nn, at);
            let n = gap.normalize_or_zero();
            k.iter().zip(w).map(|(&i, w)| -w * off.get(v).and_then(|o| o.get(i as usize)).map_or(0.0, |o| o.dot(n)).max(0.0)).sum()
        };
        for t in &surf[v].tris {
            let p0 = t.map(|k| x0[v][k as usize]);
            let reach = (c1 - c0).length() + t.iter().map(|&k| (x1[v][k as usize] - x0[v][k as usize]).length()).fold(0.0f32, f32::max);
            let near = super::super::closest_on_triangle(c0, p0[0], p0[1], p0[2]).distance(c0);
            let xi = b.r + paint(3, t, [p0[0], p0[1], p0[2], c0]);
            if near < xi + search + 2.0 * reach + 0.02 {
                out.push(super::super::ccd::CcdPair { covered: 0, k: [(v, t[0]), (v, t[1]), (v, t[2]), (nv + i, 0)], nn: 3, xi });
            }
        }
        // And against the surface's edges (a window frame's members border no triangle on the
        // opening's side: the ball passed between them and their paint sank into it, 131 mm,
        // once zones no longer held the door rigid): the edge, then the centre as a segment of
        // no length (edge against edge; its impulse lands on the centre twice).
        for e in &surf[v].edges {
            let (p, q) = (x0[v][e[0] as usize], x0[v][e[1] as usize]);
            let reach = (c1 - c0).length() + e.iter().map(|&k| (x1[v][k as usize] - x0[v][k as usize]).length()).fold(0.0f32, f32::max);
            let near = super::closest_segments(p, q, c0, c0).0.distance(c0);
            let xi = b.r + paint(2, e, [p, q, c0, c0]);
            if near < xi + search + 2.0 * reach + 0.02 {
                out.push(super::super::ccd::CcdPair { covered: 0, k: [(v, e[0]), (v, e[1]), (nv + i, 0), (nv + i, 0)], nn: 2, xi });
            }
        }
    }
    out
}

/// The CCD's pairs among the records: within twice the two sides' reach `q` this step.
/// Each pair's gap is `share` of its thickness `r.d` (its nodes' paint offsets along its normal,
/// at least `min_gap`): `xi_share` (half) where the speculative pass holds the rest, the whole of
/// it for velocity contact, which has none (with half, the paint stood 107 mm into the other car
/// at head 100; with all of it 0.8 mm, contact at the drawn surface the authored offsets give).
pub(super) fn ccd_pairs(surf: &[Surface], recs: &[Rec], q: &[Vec<f32>], dat: &Dat, share: f32) -> Vec<super::super::ccd::CcdPair> {
    let side = |r: &Rec, neg: bool| {
        let js = if neg { 0..r.nn } else { r.nn..r.len };
        js.map(|j| q[r.k[j].0][r.k[j].1 as usize]).fold(0.0f32, f32::max)
    };
    let (min_gap, penalty) = (dat.min_gap, dat.penalty);
    // Sustained pressure needs the narrow phase's gap. At low speed a
    // point on the numerical contact boundary can move much less than
    // min_gap in a step. Culling against bare geometry skips its load.
    let floor = dat.pressure_floor(false);
    let mut pairs: Vec<_> = recs.iter()
        .filter(|r| r.len == 4 && r.g - r.d.max(floor) < 2.0 * (side(r, true) + side(r, false)))
        .map(|r| super::super::ccd::CcdPair { covered: 0, k: r.k, nn: r.nn, xi: if penalty > 0.0 { min_gap } else { (share * r.d).max(min_gap) } })
        .collect();
    if surf.iter().any(Surface::has_struts) {
        super::super::ccd::strut::mark(&mut pairs, |v| surf[v].has_struts());
    }
    pairs
}

// A redirected body can translate without changing shape. Test its
// relative reach against the *original* first-node displacement. Along
// with the per-node maximum drift, this only expands either list within
// a step. Otherwise a striker matching a tray's speed can disappear
// just when a newly reached catcher slows that tray again.
struct Envelope {
    refs: Vec<(Vec3, Vec3)>,
    travel: Vec<Vec<f32>>,
}

fn travel(x0: &[Vec<Vec3>], x1: &[Vec<Vec3>]) -> Vec<Vec<f32>> {
    x1.iter().zip(x0).map(|(a, b)| a.iter().zip(b).map(|(p, o)| (*p - *o).length()).collect()).collect()
}

/// Contact moves nodes by impulses, which can carry a node farther than the reach its
/// pairs and records were listed for (a bounce, a push from its neighbours' rows; and the records
/// are listed relative to each vehicle's first node, which the response may move too): it could
/// then meet a pair not listed. Each vehicle's reach the response grew lists the records again,
/// the pairs the final reach adds are listed, and the response runs again from here, until the
/// listing covers the motion (four rounds plus the zone budget for wall reactions).
#[allow(clippy::too_many_arguments)]
fn relist(dat: &mut Dat, recs: &mut Vec<Rec>, own_reach: &mut [f32], surf: &[Surface], off: &[Vec<Vec3>], x0: &[Vec<Vec3>], x1: &mut Vec<Vec<Vec3>>, vs: &mut Vec<Vec<Vec3>>, m: &[Vec<f32>], im: &[Vec<f32>], vpre: &[Vec<Vec3>], reach_v: &[f32], refs: &[(Vec3, Vec3)], listed: &[CcdPair], extra: &[super::super::ccd::CcdPair], mut envelope: Option<Envelope>, walls: &super::walls::Walls, mut joint: Option<&mut joint::Joint>, st: &mut DatStats) {
    // Track the centred work of each static reaction separately from its KE
    // change. The former uses the pre-step velocity and includes prior impulses.
    let constrain = |dat: &Dat, x1: &mut [Vec<Vec3>], vs: &mut [Vec<Vec3>], st: &mut DatStats| {
        let work = |v: &[Vec<Vec3>]| super::super::ccd_vel::shadow(v, vpre, m, &dat.warm.vf);
        let before = dat.laws().then(|| work(vs));
        let changed = walls.constrain(x0, x1, vs, st);
        if let Some(w) = before.filter(|_| changed) {
            st.ccd.work_rows += work(vs) - w;
        }
        changed
    };
    if !dat.relist {
        // No budget for checking the moving contacts after a wall reaction.
        if constrain(dat, x1, vs, st) {
            st.wall_limit += 1;
            st.ccd.unresolved += 1;
        }
        return;
    }
    let mut reach_l = reach_v.to_vec();
    let mut n = listed.len();
    let mut retained = listed.to_vec();
    let mut reference = refs.to_vec();
    // A wall reaction can close a previously checked moving pair. Iterate
    // the same contact constraints within this step using the impact-zone
    // budget. No extra moving solves when no wall impulse was needed.
    for round in 0..4u32.saturating_add(dat.zone_rounds) {
        let wall = match &mut joint {
            Some(j) => j.react(walls, x0, x1, vs, st),
            None => constrain(dat, x1, vs, st),
        };
        if !wall && (!dat.velocity || round >= 4) { return; }
        let fin: Vec<f32> = surf.iter().enumerate().map(|(v, s)| {
            let r0 = envelope.as_ref().map_or_else(|| x1[v][0] - x0[v][0], |e| e.refs[v].0);
            s.external.iter().map(|&i| ((x1[v][i as usize] - x0[v][i as usize]) - r0).length()).fold(0.0f32, f32::max)
        }).collect();
        let mut grew = false;
        for (l, f) in reach_l.iter_mut().zip(&fin) {
            if *f > *l {
                *l = *f;
                grew = true;
            }
        }
        // A wall may arrest the reference node itself. Even if the car's
        // relative reach did not grow, its motion relative to a peer can.
        // Rigid translation does not change a body's internal reach.
        // The previous inter-body search radius was four times the sum
        // of both reaches and the relative reference displacement.
        if dat.velocity && !grew && envelope.is_none() {
            let delta = |i: usize| x1[i][0] - x0[i][0];
            grew = (0..surf.len()).any(|a| (0..a).any(|b| {
                let internal = reach_l[a] + reach_l[b];
                let covered = search_reach(&reach_l, a, b, relative_travel(&reference, a, b));
                (delta(a) - delta(b)).length() + internal > covered
            }));
        }
        if grew || (wall && !dat.velocity) {
            let refs_l = match &envelope {
                Some(e) => &e.refs,
                None => {
                    for (v, r) in reference.iter_mut().enumerate() {
                        *r = (x1[v][0] - x0[v][0], vs[v][0]);
                    }
                    &reference
                }
            };
            let mut own_l = vec![0.0f32; surf.len()];
            *recs = list_pairs(dat, &x0[..surf.len()], surf, off, &reach_l, refs_l, &mut own_l, st);
            for (o, l) in own_reach.iter_mut().zip(own_l) {
                *o = o.max(l);
            }
        }
        let current = travel(x0, x1);
        let q = if let Some(e) = &mut envelope {
            for (peak, now) in e.travel.iter_mut().flatten().zip(current.iter().flatten()) {
                *peak = peak.max(*now);
            }
            &e.travel
        } else {
            &current
        };
        let share = if dat.velocity { 1.0 } else { super::xi_share() };
        let mut more = ccd_pairs(surf, recs, q, dat, share);
        more.extend(extra.iter().cloned());
        if dat.velocity && dat.weighted_contact.is_none() && dat.curved_contact.is_none() && dat.surface_impacts && dat.velocity_restitution == 1. && dat.penalty == 0. {
            more.retain(|p| !crate::skin_point::WeightedContact::aperture(walls.vehicles,p.k,p.nn,x0,x1,walls.offsets));
        }
        let count = more.len();
        if dat.velocity && envelope.is_none() {
            if !wall && ((dat.laws() && !dat.warm.moving_enabled) || (!grew && count <= n)) {
                if !CcdPair::new_closing(&retained, &more, x0, x1, dat.laws()) {
                    return;
                }
            }
            // Keep an earlier constraint available even if its end
            // velocity now matches. A new hit can close it again.
            let keys: std::collections::HashSet<_> = more.iter().map(|p| (p.nn, p.k)).collect();
            more.extend(retained.iter().filter(|p| !keys.contains(&(p.nn, p.k))).cloned());
            retained.clone_from(&more);
        } else if !wall && !grew && count <= n {
            return;
        }
        n = count;
        st.relisted += 1;
        let z0 = st.ccd.zones;
        let support = (!dat.warm.support_axes.is_empty()).then_some(Geometry { fresh_only: false, off, gap: dat.min_gap, rotating: dat.support_rotation.then_some(walls.vehicles) });
        let laws = dat.laws();
        let (e, warm) = if dat.velocity { (dat.velocity_restitution, Some(&mut dat.warm)) } else { (dat.restitution, None) };
        let plane = |v, i| walls.plane(v, i);
        let mut road = (walls.ground && !laws).then_some(super::super::ccd::road::Road {
            plane: &plane, reaction: &mut st.road_impulse, work: &mut st.road_ke, torque: glam::DVec3::ZERO,
        });
        let clearance = if dat.velocity {
            dat.certify_offset_clearance.then_some(Clearance::Offset(off, dat.min_gap))
        } else {
            Some(Clearance::Position(surf))
        };
        if let Some(j) = &joint {
            j.restart(x1, vs, &mut st.ccd);
        }
        super::super::ccd::resolve(&more, x0, x1, vs, m, im, STEP, dat.ccd_rounds, dat.soft_zones, (!dat.require_deformable).then_some(dat.zone_rounds), &mut st.ccd, vpre, e, warm, road.as_mut(), clearance, support);
        moving(dat, walls.vehicles, recs, off, x0, x1, vs, im, vpre, st, false);
        st.ccd.zones_relist += st.ccd.zones - z0;
    }
    // The last moving constraint can press into a box again. Charge an
    // unresolved solve if its wall reaction cannot be checked against peers.
    // Under strict contact's laws it is checked: the two responses agree only in the limit
    // (side 60: one node between the road and a car, at most 0.03 microns a step, 41 steps).
    let before = dat.laws().then(|| x1.clone());
    let kept = |x1: &[Vec<Vec3>]| before.as_ref().is_some_and(|end| retained.iter().all(|p| p.keeps_gap(x0, end, x1)));
    let changed = match &mut joint {
        Some(j) => j.react(walls, x0, x1, vs, st),
        None => constrain(dat, x1, vs, st),
    };
    if changed && !kept(x1) {
        st.wall_limit += 1;
        st.ccd.unresolved += 1;
    }
}

#[path = "dat_joint.rs"]
mod joint;
#[path = "dat_envelope.rs"]
mod envelope;

// Give a reloaded contact its actual moving normal before the held
// offset solve. New impacts go through ordinary CCD first. Recheck
// all listed contacts after that solve and after each relist.
#[allow(clippy::too_many_arguments)]
fn moving(dat: &mut Dat, vehicles: &[ExplicitBeams], recs: &[Rec], off: &[Vec<Vec3>], x0: &[Vec<Vec3>],
          end: &mut [Vec<Vec3>], vel: &mut [Vec<Vec3>], im: &[Vec<f32>], pre: &[Vec<Vec3>],
          st: &mut DatStats, reloading_only: bool) {
    if !dat.warm.moving_enabled { return; }
    let mut candidates: Vec<_> = recs.iter()
        .filter(|r| r.len == 4 && r.k[0].0 != r.k[3].0)
        .filter(|r| !reloading_only || dat.warm.touched_prev.contains(&r.k))
        .map(|r| CcdPair { covered: 0, k: r.k, nn: r.nn, xi: r.d }).collect();
    if !reloading_only && dat.warm.search_skin {
        envelope::extend(vehicles, x0, end, off, &mut candidates);
    }
    let geo = Geometry { fresh_only: false, off, gap: dat.min_gap, rotating: Some(vehicles) };
    super::super::ccd_vel::support::constrain(&candidates, geo, x0, end, vel, im, STEP, pre, &mut dat.warm, &mut st.ccd);
}

/// A measurement (`DAT_MISS=1`): each vehicle node that ends the step on the other side of one of
/// its own triangles' planes, inside it, having started outside on the other side; whether that
/// node–triangle pair was a record and a CCD pair this step.
fn miss_dbg(surf: &[Surface], x0: &[Vec<Vec3>], x1: &[Vec<Vec3>], pairs: &[super::super::ccd::CcdPair], recs: &[Rec]) {
    let vol = |a: Vec3, b: Vec3, c: Vec3, p: Vec3| ((b - a).cross(c - a)).dot(p - a);
    for v in 0..surf.len() {
        for t in &surf[v].tris {
            let (a0, a1) = (t.map(|k| x0[v][k as usize]), t.map(|k| x1[v][k as usize]));
            for &i in &surf[v].nodes {
                if t.contains(&i) {
                    continue;
                }
                let (p0, p1) = (x0[v][i as usize], x1[v][i as usize]);
                let (s0, s1) = (vol(a0[0], a0[1], a0[2], p0), vol(a1[0], a1[1], a1[2], p1));
                if s0 * s1 >= 0.0 {
                    continue;
                }
                // Inside the triangle at the end and at the start (projected), and close.
                let c1 = super::super::closest_on_triangle(p1, a1[0], a1[1], a1[2]);
                let c0 = super::super::closest_on_triangle(p0, a0[0], a0[1], a0[2]);
                let n1 = (a1[1] - a1[0]).cross(a1[2] - a1[0]).normalize_or_zero();
                let n0 = (a0[1] - a0[0]).cross(a0[2] - a0[0]).normalize_or_zero();
                if (p1 - c1).cross(n1).length() > 1e-4 || (p0 - c0).cross(n0).length() > 1e-4 {
                    continue;
                }
                let key = |k: &[(usize, u32); 4]| k.contains(&(v, i)) && t.iter().all(|&j| k.contains(&(v, j)));
                let pair = pairs.iter().find(|q| key(&q.k));
                let rec = recs.iter().find(|r| r.len == 4 && key(&r.k));
                if let Some(q) = pair {
                    use super::super::ccd::{accd, closest};
                    let a: [Vec3; 4] = q.k.map(|(v, i)| x0[v][i as usize]);
                    let dp: [Vec3; 4] = q.k.map(|(v, i)| x1[v][i as usize] - x0[v][i as usize]);
                    let d0 = closest(q.nn, a).1.length();
                    let cl = |t: f32| { let at = [0, 1, 2, 3].map(|j| a[j] + dp[j] * t); let (w, gv) = closest(q.nn, at); let n = gv.normalize_or_zero(); (0..4).map(|j| w[j] * dp[j].dot(n)).sum::<f32>() };
                    let (t1, t2) = (accd(q.nn, a, dp, q.xi), accd(q.nn, a, dp, 0.5 * d0));
                    let samples: Vec<String> = (0..=10).map(|k| { let t = k as f32 / 10.0; let at = [0, 1, 2, 3].map(|j| a[j] + dp[j] * t); format!("{:.2}", closest(q.nn, at).1.length() * 1e3) }).collect();
                    eprintln!("MISS detail nn {} d0 {:.3} mm | accd xi {:?} closing {:?} | accd half {:?} closing {:?} | gap mm over t {:?}", q.nn, d0 * 1e3, t1, t1.map(cl), t2, t2.map(cl), samples);
                }
                eprintln!("MISS car {v} node {i} through {t:?}: start {:.1} mm end {:.1} mm, travel {:.1} mm | record {} (g {:?}, d {:?}) | pair {} (xi {:?})", (p0 - c0).length() * 1e3, (p1 - c1).length() * 1e3, (p1 - p0).length() * 1e3, rec.is_some(), rec.map(|r| r.g), rec.map(|r| r.d), pair.is_some(), pair.map(|q| q.xi));
            }
        }
    }
}

#[cfg(test)]
#[path = "dat_squeeze_tests.rs"]
mod squeeze_tests;
#[cfg(test)]
#[path = "dat_inner_tests.rs"]
mod inner_tests;
#[cfg(test)]
#[path = "dat_torn_tests.rs"]
mod torn_tests;

/// A sphere keeps its radius from the panel's paint, not from its metal, as another car does.
/// Reduced from the steel ball into the generated sedan's door, whose paint is 46 to 55 mm out.
#[cfg(test)]
#[test]
fn a_sphere_stops_at_the_paint() {
    use crate::explicit_beams::ExplicitBeams;
    use crate::desc::{SoftNode, SoftTriangle, SoftVehicleDesc};
    const R: f32 = 0.15;
    let at = [Vec3::new(-0.3, -0.3, 0.), Vec3::new(0.6, -0.3, 0.), Vec3::new(-0.3, 0.6, 0.)];
    let panel = SoftVehicleDesc {
        nodes: at.map(|p| SoftNode { position: p.to_array(), mass: 1., collision: true, contacter: true, ..Default::default() }).to_vec(),
        triangles: vec![SoftTriangle { nodes: [0, 1, 2], ..Default::default() }],
        ..Default::default()
    };
    let surf = [super::surface(&ExplicitBeams::new(&panel, Vec3::ZERO, Vec3::ZERO, Default::default()))];
    // The paint is 30, 60 and 90 mm out, so 60 mm over the centroid. From the metal's side it is
    // behind and does not count.
    let paint = vec![[0.03, 0.06, 0.09].map(|h| h * Vec3::Z).to_vec()];
    for (side, off, gap) in [(1., &paint, 0.06), (-1., &paint, 0.), (1., &vec![], 0.)] {
        let ball = Ball { veh: 0, shape: 0, body: 0, r: R, c: Vec3::Z * side * 0.165, v: Vec3::ZERO, m: 1. };
        let x = vec![at.to_vec(), vec![ball.c]];
        let pairs = sphere_pairs(&[ball], &surf, off, &x, &x, 1, 0.002);
        let face = pairs.iter().find(|p| p.nn == 3).expect("the face");
        assert!((face.xi - R - gap).abs() < 1e-6, "side {side}: kept {} m off", face.xi);
    }
}
