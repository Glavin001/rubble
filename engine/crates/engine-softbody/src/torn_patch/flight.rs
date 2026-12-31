//! First-strike CPU bench. One ordinary sheet and a separate probe body.
//! Once DAT retires a face, each material sector has its own moving
//! trajectory and the probe's normal impulse acts on its actual supports.
mod bend;
mod truss;
use super::{coords, Point, Result, TornPatch, V};
use crate::explicit_beams::{Node, NODE_CONTACTER, NODE_IMMOVABLE, STEP};
use crate::explicit_contact::ExplicitBeamsWorld;
use std::collections::BTreeMap;
pub use truss::TrussStrike;

#[derive(Clone, Debug)]
pub struct SectorStrike {
    pub face: usize,
    pub sector: usize,
    pub tip: usize,
    /// Fraction of this step before impact.
    pub fraction: f64,
    pub impulse_ns: f64,
    /// Kinetic change at impact. The World ledger separately accounts
    /// for the kick over the whole step, including any spring loading.
    pub work_j: f64,
}

/// Track a sheet at index 0 against all contact points on body 1.
/// Construct on intact stock. Supports drifting and rotating sectors, one
/// isolated interior strike, no coupled constraints or contact offsets.
pub struct TornProbe {
    patches: Vec<TornPatch>,
    strikes: Vec<TrussStrike>,
    next: Option<u64>,
}
impl TornProbe {
    pub fn new(w: &ExplicitBeamsWorld) -> Result<Self> {
        Self::validate(w)?;
        let s = &w.vehicles[0];
        Self::resume(
            w,
            (0..s.triangles.len())
                .map(|i| TornPatch::new(s, i))
                .collect::<Result<_>>()?,
        )
    }

    /// Attach a fresh probe to an existing specimen. Carry the original
    /// material bindings across the test, never rebind at the strike.
    pub fn resume(w: &ExplicitBeamsWorld, patches: Vec<TornPatch>) -> Result<Self> {
        Self::validate(w)?;
        let s = &w.vehicles[0];
        if patches.len() != s.triangles.len() {
            return Err("missing retained surfaces");
        }
        for (i, p) in patches.iter().enumerate() {
            if p.face != i {
                return Err("wrong face order");
            }
            let edges = s.tri_breaks.get(i).ok_or("missing sheet bindings")?;
            if edges[3] != u32::MAX
                || edges[..3].iter().any(|&k| k as usize >= s.beams.len())
                || p.sectors.iter().flatten().any(|pt| {
                    pt.ids.iter().any(|&j| j as usize >= s.nodes.len())
                        || pt
                            .arms
                            .is_some_and(|arms| arms.iter().any(|&k| k as usize >= s.beams.len()))
                })
            {
                return Err("retained binding no longer on this sheet");
            }
            p.triangles(s)?;
        }
        Ok(Self {
            patches,
            strikes: vec![],
            next: Some(w.steps),
        })
    }

    fn validate(w: &ExplicitBeamsWorld) -> Result<()> {
        if w.vehicles.len() != 2
            || w.vehicles[0].triangles.is_empty()
            || !w.vehicles[1].triangles.is_empty()
            || !w.vehicles[1].nodes.iter().any(|n| n.has(NODE_CONTACTER))
            || w.vehicles
                .iter()
                .any(|v| v.contact_offset.iter().any(|&x| x != 0.))
        {
            return Err("expected sheet and probe with no collision offsets");
        }
        Ok(())
    }

    /// Advance the actual world, with ordinary self and intact contact.
    /// Stop at the first retained-sector hit. Errors invalidate the trial:
    /// a step may already have advanced and is never rewound.
    pub fn step(&mut self, w: &mut ExplicitBeamsWorld) -> Result<Option<SectorStrike>> {
        self.advance(w, false)
    }

    /// Include all tool vertices and links. After rupture, the zero
    /// restitution path requires certified clearance. The elastic surface
    /// path resolves isolated impacts in time order and rejects competing
    /// DAT responses and any event without a passive separating impulse.
    pub fn step_truss(&mut self, w: &mut ExplicitBeamsWorld) -> Result<Option<SectorStrike>> {
        self.advance(w, true)
    }

    /// Accepted truss events from the most recent step. Only active
    /// once a sheet face has split. Intact stock initially uses DAT.
    pub fn truss_strikes(&self) -> &[TrussStrike] {
        &self.strikes
    }

    /// Visible and collidable material comes from these same bindings.
    pub fn patches(&self) -> &[TornPatch] {
        &self.patches
    }

    fn advance(&mut self, w: &mut ExplicitBeamsWorld, truss: bool) -> Result<Option<SectorStrike>> {
        if self.next.take() != Some(w.steps)
            || w.vehicles.len() != 2
            || !w.contact
            || !w.continuous.as_ref().is_some_and(|d| {
                let elastic_truss = truss
                    && !w.vehicles[1].beams.is_empty()
                    && d.surface_impacts
                    && d.velocity_restitution == 1.;
                d.velocity && d.self_contact && (d.velocity_restitution == 0. || elastic_truss)
            })
        {
            return Err("expected uninterrupted DAT velocity trial");
        }
        self.strikes.clear();
        let sheet = &w.vehicles[0];
        let mut rows = vec![];
        for patch in &mut self.patches {
            // At the beam break even if collision retirement lags a tick.
            patch.update(sheet)?;
            if !sheet.tri_torn(patch.face) && !(truss && patch.cut.contains(&true)) {
                continue;
            }
            for (sector, mut points) in patch.sectors.iter().copied().enumerate() {
                if sector % 2 == 1 {
                    points.swap(1, 2)
                }
                let mut start = [V::ZERO; 3];
                for (x, p) in start.iter_mut().zip(points) {
                    *x = p.position(sheet)? + sheet.origin.as_dvec3();
                }
                rows.push(Row {
                    face: patch.face,
                    sector,
                    points,
                    start,
                });
            }
        }
        if !rows.is_empty() {
            let b = &w.vehicles[1];
            let tips = b
                .nodes
                .iter()
                .enumerate()
                .filter(|(i, n)| n.has(NODE_CONTACTER) && !b.is_retired(*i))
                .map(|(i, n)| (i, n.pos.as_dvec3() + b.origin.as_dvec3()))
                .collect();
            w.torn_flight = Some(Box::new(Flight {
                rows,
                tips,
                sheet_start: sheet
                    .nodes
                    .iter()
                    .map(|n| n.pos.as_dvec3() + sheet.origin.as_dvec3())
                    .collect(),
                full_start: (truss && !b.beams.is_empty()).then(|| {
                    b.nodes
                        .iter()
                        .map(|n| n.pos.as_dvec3() + b.origin.as_dvec3())
                        .collect()
                }),
                pre: w
                    .vehicles
                    .iter()
                    .flat_map(|b| b.nodes.iter().map(|n| n.vel.as_dvec3()))
                    .collect(),
                strikes: vec![],
                result: Err("missing sector pass"),
            }));
        }
        w.step();
        if let Some(f) = w.torn_flight.take() {
            let dat = w.continuous.as_ref().unwrap();
            let response = f.result.clone()?;
            if dat.last.ccd.unresolved != 0 {
                return Err("unresolved intact contact");
            }
            if f.full_start.is_some() && dat.velocity_restitution == 0. {
                f.clear_truss(w)?;
            }
            // A surface rebound may split the drift. A chord through
            // the endpoints then cannot prove continuous clearance.
            if (f.full_start.is_none() || dat.surface_impacts)
                && (dat.last.ccd.hits != 0
                    || dat.last.spec_ke != 0.
                    || dat.retained_impulse_between(0, 1) > 0.)
            {
                return Err("simultaneous DAT contact requires coupled rows");
            }
            self.strikes = f.strikes;
            if let Some(hit) = response {
                return Ok(Some(hit));
            }
        }
        for patch in &mut self.patches {
            patch.update(&w.vehicles[0])?;
        }
        self.next = Some(w.steps);
        Ok(None)
    }
}

#[derive(Clone, Debug)]
struct Row {
    face: usize,
    sector: usize,
    points: [Point; 3],
    start: [V; 3],
}

#[derive(Clone, Debug)]
pub(crate) struct Flight {
    rows: Vec<Row>,
    tips: Vec<(usize, V)>,
    sheet_start: Vec<V>,
    full_start: Option<Vec<V>>,
    pre: Vec<V>,
    strikes: Vec<TrussStrike>,
    result: Result<Option<SectorStrike>>,
}

impl Flight {
    pub(crate) fn respond(&mut self, w: &mut ExplicitBeamsWorld) {
        self.result = self.resolve(w);
    }
    // An axial link stays inside its endpoints' swept box. A material
    // vertex transported at height h has a bounded departure from its
    // chord. A separate box per sector avoids filling an open crack.
    fn clear_truss(&self, w: &ExplicitBeamsWorld) -> Result<()> {
        let sheet = &w.vehicles[0];
        let tool = &w.vehicles[1];
        let start = self.full_start.as_ref().ok_or("missing full tool")?;
        let gap = f64::from(w.continuous.as_ref().unwrap().min_gap);
        let mut lo = V::splat(f64::INFINITY);
        let mut hi = -lo;
        for (&a, n) in start.iter().zip(&tool.nodes) {
            let b = n.pos.as_dvec3() + tool.origin.as_dvec3();
            if !a.is_finite() || !b.is_finite() {
                return Err("invalid truss motion");
            }
            lo = lo.min(a).min(b);
            hi = hi.max(a).max(b);
        }
        for row in &self.rows {
            let mut lower = V::splat(f64::INFINITY);
            let mut upper = -lower;
            let mut ends = [V::ZERO; 3];
            let mut error = 0_f64;
            for ((point, from), dest) in row.points.iter().copied().zip(row.start).zip(&mut ends) {
                let path = bend::Path {
                    point,
                    from: point.ids.map(|i| self.sheet_start[i as usize]),
                    to: point
                        .ids
                        .map(|i| sheet.nodes[i as usize].pos.as_dvec3() + sheet.origin.as_dvec3()),
                };
                let travel = V::splat(path.acceleration()? / 8.);
                let to = point.mapped(path.to)?;
                *dest = to;
                error = error.max(travel.x);
                lower = lower.min(from.min(to) - travel);
                upper = upper.max(from.max(to) + travel);
            }
            if (lower - hi).max(lo - upper).max_element() <= gap {
                // An axis-aligned overlap can be an empty corner. A
                // fixed plane separating both endpoint hulls (expanded
                // by the mapped sector's chord error) proves clearance
                // for all intermediate times, including every tool link.
                let end = |i: usize| tool.nodes[i].pos.as_dvec3() + tool.origin.as_dvec3();
                let clear = |i: usize, j: usize| {
                    let segment = [start[i], start[j], end(i), end(j)];
                    let separate = |axis: V| {
                        let Some(n) = axis.try_normalize() else {
                            return false;
                        };
                        let bound = row
                            .start
                            .into_iter()
                            .chain(ends)
                            .map(|p| p.dot(n))
                            .fold(f64::NEG_INFINITY, f64::max);
                        segment.into_iter().all(|p| p.dot(n) > bound + gap + error)
                    };
                    let splits = |axis: V| separate(axis) || separate(-axis);
                    [row.start, ends].into_iter().any(|tri| {
                        let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
                        splits(normal)
                            || (0..3).any(|k| {
                                let edge = tri[(k + 1) % 3] - tri[k];
                                [normal, start[j] - start[i], end(j) - end(i)]
                                    .into_iter()
                                    .any(|d| splits(d.cross(edge)))
                            })
                    })
                };
                if !(0..tool.nodes.len()).all(|i| clear(i, i))
                    || !tool.beams.iter().all(|b| clear(b.a as usize, b.b as usize))
                {
                    return Err("truss may touch retained material; coupled edge sweep required");
                }
            }
        }
        Ok(())
    }

    fn resolve(&mut self, w: &mut ExplicitBeamsWorld) -> Result<Option<SectorStrike>> {
        if self.full_start.is_some() {
            if w.continuous.as_ref().unwrap().velocity_restitution == 1. {
                self.strikes = truss::solve(self, w)?;
            } else {
                self.clear_truss(w)?;
            }
            return Ok(None);
        }
        let (s, b) = w.vehicles.split_at_mut(1);
        let (sheet, probe) = (&mut s[0], &mut b[0]);
        let mut contact = None;
        for row in &self.rows {
            let mut end = [V::ZERO; 3];
            for (x, p) in end.iter_mut().zip(row.points) {
                *x = p.position(sheet)? + sheet.origin.as_dvec3();
            }
            let paths = row.points.map(|point| bend::Path {
                point,
                from: point.ids.map(|i| self.sheet_start[i as usize]),
                to: point
                    .ids
                    .map(|i| sheet.nodes[i as usize].pos.as_dvec3() + sheet.origin.as_dvec3()),
            });
            for &(i, x) in &self.tips {
                let y = probe.nodes[i].pos.as_dvec3() + probe.origin.as_dvec3();
                let hit = if row.points.iter().any(|p| p.h != 0.) {
                    bend::sweep(paths, x, y)?
                } else {
                    crossing(row.start, end, x, y)?
                };
                if let Some((t, weights, n)) = hit {
                    if contact.is_some() {
                        return Err("multiple sector hits require coupled rows");
                    }
                    contact = Some((row, i, t, weights, n, paths));
                }
            }
        }
        let Some((row, i, t, weights, n, paths)) = contact else {
            return Ok(None);
        };
        let dat = w.continuous.as_ref().unwrap();
        let proposals = |body: &crate::explicit_beams::ExplicitBeams| {
            body.nodes
                .iter()
                .map(|n| n.pos.as_dvec3() + body.origin.as_dvec3())
                .collect::<Vec<_>>()
        };
        let before = proposals(sheet);
        let tips = proposals(probe);
        let tip = &mut probe.nodes[i];
        // Sum all contributions to the same DOF before evaluating J M⁻¹ Jᵀ.
        let mut g = BTreeMap::<usize, V>::new();
        for (path, u) in paths.into_iter().zip(weights) {
            let p = path.point;
            for (id, v) in p.ids.into_iter().zip(p.scatter_at(path.at(t), n * u)) {
                if v != V::ZERO {
                    *g.entry(id as usize).or_default() += v;
                }
            }
        }
        let inv = |p: &Node| {
            if p.has(NODE_IMMOVABLE) {
                0.
            } else {
                1. / f64::from(p.mass)
            }
        };
        let mut denom = inv(tip);
        let mut rel = tip.vel.as_dvec3().dot(n);
        for (&id, &v) in &g {
            if sheet.is_retired(id) {
                return Err("retired lip support");
            }
            let p = &sheet.nodes[id];
            rel -= v.dot(p.vel.as_dvec3());
            denom += v.length_squared() * inv(p);
        }
        let closing = -rel;
        let j = closing / denom;
        if !(j > 0. && j.is_finite() && closing > 0.) {
            return Err("invalid normal approach");
        }
        // Strike at the actual material point. Only the remaining fraction
        // of free drift sees the impulse. This also preserves angular momentum.
        let apply = |node: &mut Node, direction: V| {
            let dv = direction * (j * inv(node));
            node.vel = (node.vel.as_dvec3() + dv).as_vec3();
            node.pos = (node.pos.as_dvec3() + (1. - t) * f64::from(STEP) * dv).as_vec3();
        };
        apply(tip, n);
        for (id, v) in g {
            apply(&mut sheet.nodes[id], -v);
        }
        // DAT sweeps the corrected endpoints. Certify the kink at impact
        // too: the pre-hit piece lies between start and free end. Both
        // pieces fit inside the hull of start, free end and corrected end.
        // A possible competing live contact invalidates this isolated trial.
        let after = proposals(sheet);
        let final_tips = proposals(probe);
        for (k, tri) in sheet.triangles.iter().enumerate() {
            if sheet.tri_torn(k) {
                continue;
            }
            let points = tri.nodes.map(|id| {
                let j = id as usize;
                [self.sheet_start[j], before[j], after[j]]
            });
            let lo = points
                .iter()
                .flatten()
                .copied()
                .fold(V::splat(f64::INFINITY), V::min);
            let hi = points
                .iter()
                .flatten()
                .copied()
                .fold(V::splat(f64::NEG_INFINITY), V::max);
            for &(id, start) in &self.tips {
                let a = start.min(tips[id]).min(final_tips[id]);
                let b = start.max(tips[id]).max(final_tips[id]);
                if (lo - b).max(a - hi).max_element() <= f64::from(dat.min_gap) {
                    // A sloping neighbouring face can have an overlapping
                    // axis-aligned box. A separating axis of the endpoint
                    // hulls certifies the two full trajectories instead.
                    let tri = points.map(|r| r[0]);
                    let normal = (tri[1] - tri[0]).cross(tri[2] - tri[0]);
                    let separate = |axis: V| {
                        let Some(n) = axis.try_normalize() else {
                            return false;
                        };
                        let mut gap = f64::INFINITY;
                        for x in points.iter().flatten() {
                            for y in [start, tips[id], final_tips[id]] {
                                gap = gap.min((y - *x).dot(n));
                            }
                        }
                        gap > f64::from(dat.min_gap)
                    };
                    if !(0..3)
                        .map(|k| normal.cross(tri[(k + 1) % 3] - tri[k]))
                        .chain([normal])
                        .any(|axis| separate(axis) || separate(-axis))
                    {
                        return Err("active face near sector strike needs coupled sweep");
                    }
                }
            }
        }
        Ok(Some(SectorStrike {
            face: row.face,
            sector: row.sector,
            tip: i,
            fraction: t,
            impulse_ns: j,
            work_j: -0.5 * j * closing,
        }))
    }
}

// For linear paths the oriented volume of a point and a triangle is
// cubic. Split at derivative roots before bisection so a second crossing
// cannot conceal an earlier one behind equal endpoint signs.
fn crossing(a: [V; 3], b: [V; 3], x: V, y: V) -> Result<Option<(f64, [f64; 3], V)>> {
    let [e, f, r] = [a[1] - a[0], a[2] - a[0], x - a[0]];
    let (de, df, dr) = (b[1] - b[0] - e, b[2] - b[0] - f, y - b[0] - r);
    let (p, q, s) = (e.cross(f), e.cross(df) + de.cross(f), de.cross(df));
    let (u, v, w) = (
        3. * s.dot(dr),
        2. * (s.dot(r) + q.dot(dr)),
        q.dot(r) + p.dot(dr),
    );
    let mut stops = vec![0., 1.];
    let disc = v * v - 4. * u * w;
    if disc > 0. {
        let h = -0.5 * (v + disc.sqrt().copysign(v));
        for t in [h / u, w / h] {
            if 0. < t && t < 1. {
                stops.push(t)
            }
        }
        stops.sort_by(f64::total_cmp);
    }
    let vol = |t: f64| (e + t * de).cross(f + t * df).dot(r + t * dr);
    for pair in stops.windows(2) {
        let (mut lo, mut hi) = (pair[0], pair[1]);
        let start = vol(lo);
        if start * vol(hi) > 0. {
            continue;
        }
        if start == 0. && vol(hi) == 0. {
            return Err("coplanar sweep requires manifold");
        }
        for _ in 0..52 {
            let mid = (lo + hi) * 0.5;
            if vol(mid) * start > 0. {
                lo = mid
            } else {
                hi = mid
            }
        }
        let t = if start == 0. { pair[0] } else { hi };
        let tri = [0, 1, 2].map(|i| a[i].lerp(b[i], t));
        let (weights, _) = coords(tri, x.lerp(y, t))?;
        if weights.iter().any(|&v| v < -1e-12) {
            continue;
        }
        if weights.iter().any(|&v| v <= 1e-12) || start == 0. {
            return Err("boundary contact requires manifold");
        }
        let normal = (e + t * de).cross(f + t * df).normalize() * start.signum();
        return Ok(Some((t, weights, normal)));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotating_sector_crosses_twice() {
        // Plane z=t*x, moving point x=.1+.5t, z=-3/32+.6t.
        // Volume is -0.5(t-1/4)(t-3/4). Both endpoints lie below.
        let a = [V::ZERO, V::X, V::Y];
        let b = [V::ZERO, V::X + V::Z, V::Y];
        let x = V::new(0.1, 0.1, -3. / 32.);
        let y = x + V::new(0.5, 0., 0.6);
        let (t, weights, n) = crossing(a, b, x, y).unwrap().unwrap();
        assert!((t - 0.25).abs() < 1e-13);
        assert!((weights[1] - 0.225).abs() < 1e-13 && n.z < 0.);
        assert!(crossing(a, b, x + V::Y, y + V::Y).unwrap().is_none());
        assert!(crossing(a, a, V::Z, -V::Z).is_err());
    }
}
