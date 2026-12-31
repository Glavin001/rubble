//! The cabin's holding members and rule Y5 (rulebook Y1, Y4, Y5; section 12.ab): where the
//! members that hold begin and end along the car ([`CabinBounds`], from the body's own panels),
//! and whether each cabin station holds the force the front passes on to it ([`y5`]).

use super::classify::Classification;
use super::cut::CutIndex;
use super::report::Rule;
use super::strength::Measure;
use super::strength_wire::{part_shapes_with, PartShape, StationRow, StrengthReport, ACROSS_NORMAL_COS};
use glam::DVec3;
use serde::Serialize;

/// Where the cabin's holding members begin and end along the car (rulebook Y1, Y4, Y5;
/// §12.ab): the members between the firewall and the rear bulkhead hold ([`Measure::Collapse`]),
/// the others crush ([`Measure::Crush`]). Each boundary is the area-weighted centroid z of the
/// body's largest steel panel lying across the car (its normal within 45° of the car's axis,
/// [`ACROSS_NORMAL_COS`]) at least [`ACROSS_SPAN`] of the car's width across and [`ACROSS_RISE`] tall that is a wall and no
/// frame ([`ACROSS_FILL`]): the firewall the
/// largest such panel between the front axle and the wheelbase's middle (the dash panel), the
/// rear bulkhead the largest between the middle and [`BULKHEAD_BEHIND`] behind the rear axle
/// (a sedan's seat-back panel, a cab's back wall). With no such panel the boundary is the
/// zones' own (`connect::zone_at`: front axle − 0.45 m, rear axle + 0.2 m), stated in `from`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct CabinBounds {
    pub front_z: f64,
    pub rear_z: f64,
    /// What each boundary was taken from: "panel <part index> (<area> m²)" or "zone fallback".
    pub front_from: String,
    pub rear_from: String,
    /// `FE_CABIN_MEASURE=crush`: every member at the crush measure, as before 2026-11-29 (for
    /// measuring the change only; off by default).
    pub crush_only: bool,
}

impl CabinBounds {
    pub fn measure(&self, z: f64) -> Measure {
        if !self.crush_only && z < self.front_z && z > self.rear_z {
            Measure::Collapse
        } else {
            Measure::Crush
        }
    }
}

/// A boundary panel spans at least this share of the car's width.
pub const ACROSS_SPAN: f64 = 0.4;
/// A boundary panel has at least this much steel area (m²; a reinforcement is not a bulkhead).
pub const ACROSS_AREA: f64 = 0.1;
/// A boundary panel stands at least this tall (m): a dash panel or a seat-back panel, a cab's back
/// wall, not a floor's kick-up under the rear seat (0.1-0.2 m).
pub const ACROSS_RISE: f64 = 0.3;
/// A boundary panel fills at least this share of its outline, seen along the car: a wall does (a dash panel nearly all of
/// it), and a roll hoop's tube does not (0.2), though it is as wide, as tall and has 0.44 m² of steel.
pub const ACROSS_FILL: f64 = 0.3;
/// The rear bulkhead may lie up to this far behind the rear axle (m); farther is the tail panel.
pub const BULKHEAD_BEHIND: f64 = 0.3;

/// The cabin's boundaries from the body's own panels (see [`CabinBounds`]).
pub fn cabin_bounds(cls: &Classification, index: &CutIndex, body_mask: &[bool]) -> CabinBounds {
    let m = &index.mesh;
    let np = m.part_steel.len();
    let (mut area, mut seen, mut cz, mut xlo, mut xhi) = (vec![0.0f64; np], vec![0.0f64; np], vec![0.0f64; np], vec![f64::MAX; np], vec![f64::MIN; np]);
    let (mut ylo, mut yhi) = (vec![f64::MAX; np], vec![f64::MIN; np]);
    for (t, tri) in m.triangles.iter().enumerate() {
        let p = m.tri_part[t] as usize;
        let v = tri.map(|i| DVec3::from_array(m.positions[i as usize].map(f64::from)));
        let n = 0.5 * (v[1] - v[0]).cross(v[2] - v[0]);
        let a = n.length();
        area[p] += a;
        seen[p] += n.z.abs();
        cz[p] += a * (v[0].z + v[1].z + v[2].z) / 3.0;
        for q in v {
            xlo[p] = xlo[p].min(q.x);
            xhi[p] = xhi[p].max(q.x);
            ylo[p] = ylo[p].min(q.y);
            yhi[p] = yhi[p].max(q.y);
        }
    }
    // a wide panel is elongated too (a dash panel 1.4 m by 0.5 m): every part by its normal
    let shapes = part_shapes_with(index, f64::INFINITY);
    let mid = 0.5 * (cls.zf + cls.zr);
    let pick = |lo: f64, hi: f64| -> Option<(usize, f64, f64)> {
        (0..np)
            .filter(|&p| body_mask.get(p).copied().unwrap_or(false) && area[p] >= ACROSS_AREA && xhi[p] - xlo[p] >= ACROSS_SPAN * cls.width && yhi[p] - ylo[p] >= ACROSS_RISE)
            .filter(|&p| seen[p] >= ACROSS_FILL * (xhi[p] - xlo[p]) * (yhi[p] - ylo[p]))
            .filter(|&p| matches!(shapes[p], PartShape::Panel(n) if n.z.abs() > ACROSS_NORMAL_COS))
            .map(|p| (p, cz[p] / area[p], area[p]))
            .filter(|&(_, z, _)| z > lo && z <= hi)
            .max_by(|a, b| a.2.total_cmp(&b.2).then(b.0.cmp(&a.0)))
    };
    let (front_z, front_from) = match pick(mid, cls.zf) {
        Some((p, z, a)) => (z, format!("panel {p} ({a:.2} m²)")),
        None => (cls.zf - 0.45, "zone fallback (front axle - 0.45 m)".into()),
    };
    let (rear_z, rear_from) = match pick(cls.zr - BULKHEAD_BEHIND, mid) {
        Some((p, z, a)) => (z, format!("panel {p} ({a:.2} m²)")),
        None => (cls.zr + 0.2, "zone fallback (rear axle + 0.2 m)".into()),
    };
    CabinBounds { front_z, rear_z, front_from, rear_from, crush_only: std::env::var("FE_CABIN_MEASURE").is_ok_and(|v| v == "crush") }
}

/// Rule Y5's margin: a cabin station's collapse capacity is at least this many times the force
/// that reaches it (rulebook §12.ab; the diagnosis's 1.25, `fe-import-cabin.md`).
pub const Y5_MARGIN: f64 = 1.25;

/// Rule Y5 (rulebook §12.ab): every cabin station (between the firewall and the rear bulkhead,
/// [`CabinBounds`]) holds the force the front passes on to it. The front's peak force F is the
/// most the stations ahead of the firewall carry (Σ yield·cos, crush members at P_m: past it the
/// front folds and passes no more); the cabin station at z must decelerate the mass behind it,
/// F × m_behind / m; its capacity is its collapse capacity with the doors through their hinges
/// and latch ([`StationRow::capacity_n`]). Pass: capacity ≥ [`Y5_MARGIN`] × F × m_behind / m at
/// every cabin station.
pub fn y5(rep: &StrengthReport) -> Rule {
    let front = rep.stations.iter().filter(|s| s.z_m >= rep.cabin.front_z).map(|s| s.coarse_n).fold(0.0, f64::max);
    let cab: Vec<&StationRow> = rep.stations.iter().filter(|s| s.measure == Measure::Collapse && s.coarse_beams > 0).collect();
    let worst = cab.iter().map(|s| (s.capacity_n / (Y5_MARGIN * front * s.mass_behind).max(1.0), *s)).min_by(|a, b| a.0.total_cmp(&b.0));
    let value = match worst {
        Some((x, s)) => format!("{x:.2} at z {:.2} ({:.0} kN, doors {:.0}; real sections {:.0} kN; against 1.25 x {:.0} kN x {:.2} behind)", s.z_m, s.capacity_n * 1e-3, s.doors_n * 1e-3, s.real_n * 1e-3, front * 1e-3, s.mass_behind),
        None => "no cabin station".into(),
    };
    Rule {
        id: "Y5".into(),
        quantity: "least cabin station's collapse capacity (doors through hinges and latch) / (1.25 x front's peak crush force x mass share behind it)".into(),
        value,
        band: ">= 1".into(),
        pass: Some(worst.is_some_and(|w| w.0 >= 1.0)),
    }
}
