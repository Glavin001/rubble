//! RUBBLE_RIM_GROUND=1 independently guards a rigid metal rim against the flat ground.
//! RUBBLE_RIM_WALL=1 isolates just the metal stop at upright box faces.
//! This lower bound gives no wall reaction from rubber or air. Use the
//! rigid tyre separately as an upper geometric bound on contact onset.
//! CPU experiment (`RUBBLE_TYRE_WALL=1`). The suspension ray cannot see an
//! upright wall. Guard the two shoulders of a *rigid* cylindrical tyre on
//! a two-node axle against crossing the upright faces of static boxes.
//! Like the node guard this is frictionless and removes only the contact's
//! own closing. RUBBLE_PRESSURE_WALL=1 with RUBBLE_RIM_WALL=1 instead
//! loads the axle from air compression before the rim reaches the face.
//! This is a face test. A corner or thin post that misses both shoulder
//! points requires a separate edge test. No vehicle or moving-body hits.

mod pressure;
pub(super) use pressure::pressure_load;
pub use pressure::PressureWall;
use super::{ExplicitBeams, STEP};
use crate::explicit_beams::{StaticBox, NODE_IMMOVABLE, NODE_NO_GROUND};
use glam::{DVec3, Vec3};

/// Cumulative wall reaction and removed kinetic energy for this drive.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TyreWall {
    pub contacts: u64,
    pub impulse_ns: DVec3,
    pub removed_j: f64,
}

impl TyreWall {
    pub(super) fn enabled(key: &str) -> Option<Self> {
        std::env::var(key)
            .is_ok_and(|v| v == "1")
            .then(Self::default)
    }
}

/// The two initial points set the contact side and torque arm.
/// Only raycast hubs participate. Pressure tyres use their own tread.
pub(crate) fn start(s: &ExplicitBeams) -> Option<Vec<Row>> {
    let drive = s.drive.as_ref()?;
    if !s.surface_contact
        || (drive.rim_ground.is_none()
            && (s.boxes.is_empty() || (drive.tyre_wall.is_none() && drive.rim_wall.is_none())))
    {
        return None;
    }
    Some(
        drive
            .config
            .wheels
            .iter()
            .map(|w| [w.node1, w.node2].map(|i| s.nodes[i as usize].pos))
            .collect(),
    )
}

/// Constrain the velocity *proposal*, after centred damping has added
/// its increment and before beam forces read the new positions. Applying
/// this earlier loses contact when the damping increment closes the gap.
pub(crate) fn guard(s: &mut ExplicitBeams, start: Option<Vec<Row>>) {
    let Some(start) = start else { return };
    let drive = s.drive.as_mut().unwrap();
    for (wheel, x) in drive.config.wheels.iter().zip(start) {
        let idx = [wheel.node1 as usize, wheel.node2 as usize];
        if idx[0] == idx[1]
            || idx.iter().any(|&i| {
                s.retired.get(i).copied().unwrap_or(false)
                    || !s.nodes[i].has(NODE_NO_GROUND)
                    || s.nodes[i].has(NODE_IMMOVABLE)
            })
        {
            continue;
        }
        let mass = idx.map(|i| s.nodes[i].mass);
        let tyre = Tyre {
            x,
            mass,
            radius: wheel.radius,
            half: 0.5 * wheel.width,
        };
        let mut apply = |shape: &Tyre, d, wall, ledger: &mut TyreWall| {
            let v = idx.map(|i| s.nodes[i].vel);
            let Some(dp) = shape.contact(v, d, wall) else {
                return;
            };
            ledger.contacts += 1;
            for k in 0..2 {
                let i = idx[k];
                let n = &mut s.nodes[i];
                n.vel += dp[k] / n.mass;
                // Preserve any independent positional contribution.
                let shift = s.shift_applied.get(i).copied().unwrap_or_default();
                n.pos = x[k] + n.vel * STEP + shift;
                let (u, w) = (v[k].as_dvec3(), n.vel.as_dvec3());
                ledger.removed_j += 0.5 * n.mass as f64 * (u.length_squared() - w.length_squared());
                ledger.impulse_ns += n.mass as f64 * (u - w);
                if let Some(log) = s.contact_force.as_mut() {
                    log.add(i, dp[k] / STEP);
                }
            }
        };
        let metal = wheel.rim.map(|rim| Tyre {
            x,
            mass,
            radius: rim.radius,
            half: rim.half,
        });
        if let (Some(rim), Some(ledger)) = (&metal, drive.rim_ground.as_mut()) {
            let h = s.ground - s.origin.y;
            if h.is_finite() {
                apply(rim, Vec3::NEG_Y, ground(h), ledger);
            }
        }
        let mut rim_wall = metal.as_ref().zip(drive.rim_wall.as_mut());
        if drive.tyre_wall.is_none() && rim_wall.is_none() {
            continue;
        }
        for b in &s.boxes {
            let wall = StaticBox {
                lo: b.lo - s.origin,
                hi: b.hi - s.origin,
            };
            for d in [Vec3::Z, Vec3::NEG_Z, Vec3::X, Vec3::NEG_X] {
                if let Some(ledger) = drive.tyre_wall.as_mut() {
                    apply(&tyre, d, wall, ledger);
                }
                if let Some((rim, ledger)) = &mut rim_wall {
                    apply(rim, d, wall, ledger);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rim {
    pub radius: f32,
    pub half: f32,
}

/// Read the authored rim. A tyre without hub dimensions has no measured stop.
pub(super) fn rim(desc: &super::SoftVehicleDesc, index: usize, tyre: f32) -> Option<Rim> {
    let w = desc
        .pressure_wheels
        .iter()
        .find(|w| w.wheel as usize == index)?;
    let radius = *w.values.get("hubRadius")?;
    let half = 0.5 * w.values.get("hubWidth")?;
    (radius > 0. && radius < tyre && half > 0. && half.is_finite()).then_some(Rim { radius, half })
}

fn ground(h: f32) -> StaticBox {
    StaticBox {
        lo: Vec3::splat(-f32::MAX),
        hi: Vec3::new(f32::MAX, h, f32::MAX),
    }
}

struct Tyre {
    x: [Vec3; 2],
    mass: [f32; 2],
    radius: f32,
    half: f32,
}

pub(crate) type Row = [Vec3; 2];

fn dot(a: Row, b: Row) -> f32 {
    a[0].dot(b[0]) + a[1].dot(b[1])
}

impl Tyre {
    /// Along the inward face normal d the shoulder support is
    /// d·centre + side * d·u + radius * sqrt(1 - (d·u)²), u = axle direction.
    /// Its gradient wrt the axle endpoints sums to d and gives exactly the
    /// moment of the normal impulse at the shoulder, even for a tilted axle.
    fn contact(&self, v: Row, d: Vec3, wall: StaticBox) -> Option<Row> {
        let axle = self.x[1] - self.x[0];
        let length = axle.length();
        if length == 0.0 {
            return None;
        }
        let u = axle / length;
        let c = (self.x[0] + self.x[1]) * 0.5;
        let a = u.dot(d);
        let radial = (d - u * a).normalize_or_zero();
        let plane = wall.lo.dot(d).min(wall.hi.dot(d));
        let ext = self.half * a.abs() + self.radius * radial.dot(d);
        // Compare to floating-point precision of the three terms. A
        // support that rounds to the next float after a moving-origin
        // rebase is still touching. Never push out an existing overlap.
        let error = f32::EPSILON * (c.dot(d).abs() + ext + plane.abs());
        if c.dot(d) + ext - plane > error {
            return None;
        }

        let x = [self.x[0] + v[0] * STEP, self.x[1] + v[1] * STEP];
        let t = (x[1] - x[0]).normalize_or_zero();
        let p = (x[0] + x[1]) * 0.5 + self.radius * (d - t * t.dot(d)).normalize_or_zero();
        let mut rows = [([Vec3::ZERO; 2], 0.0); 2];
        let mut sides = [0.0; 2];
        let mut count = 0;
        for side in [-self.half, self.half] {
            let next = p + t * side;
            let face = next - d * (next.dot(d) - plane);
            if next.dot(d) <= plane || !(face.cmpge(wall.lo) & face.cmple(wall.hi)).all() {
                continue;
            }
            let g = ((d - u * a) * side - self.radius * a * radial) / length;
            let j = [d * 0.5 - g, d * 0.5 + g];
            if dot(j, v) > 0. {
                let at = c + radial * self.radius + u * side;
                let free = (plane - at.dot(d)).max(0.0) / STEP;
                rows[count] = (j, free);
                sides[count] = side;
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        // The linearization above is exact for translation. As the
        // axle turns its support can advance farther. Tighten each
        // constraint by its remaining geometric closure, still applying
        // the impulse at the *initial* shoulder (correct angular reaction).
        // Never tighten past the zero-work bound –J·v. This is a solve
        // for the two impulses, with no position writes or replay.
        let mut dp = self.project(v, &rows[..count]);
        let mut previous = f32::INFINITY;
        loop {
            let next = [0, 1].map(|i| self.x[i] + (v[i] + dp[i] / self.mass[i]) * STEP);
            let next_u = (next[1] - next[0]).normalize_or_zero();
            let next_a = next_u.dot(d);
            let next_radial = (d - next_u * next_a).normalize_or_zero();
            let mut residual = 0.0f32;
            for i in 0..count {
                let extent = sides[i] * next_a + self.radius * next_radial.dot(d);
                let over = (next[0] + next[1]).dot(d) * 0.5 + extent - plane;
                if over > 0. {
                    let (j, bound) = rows[i];
                    let tighter = (bound - over / STEP).max(-dot(j, v));
                    rows[i].1 = tighter;
                    if tighter < bound {
                        residual = residual.max(over);
                    }
                }
            }
            if residual == 0. || residual >= previous {
                return Some(dp);
            }
            previous = residual;
            let candidate = self.project(v, &rows[..count]);
            if candidate == dp {
                return Some(dp);
            }
            dp = candidate;
        }
    }

    /// Solve J v_out ≤ allowed travel / STEP. J M⁻¹ Jᵀ λ = J v_free - bound.
    /// The positive normal reaction is the only impulse, and the work
    /// removed is ½ λ·(J v_free + bound), bounded by the closing energy.
    fn project(&self, v: Row, rows: &[(Row, f32)]) -> Row {
        let inv = |j: Row| [j[0] / self.mass[0], j[1] / self.mass[1]];
        let (first, ga) = rows[0];
        let aa = dot(first, inv(first));
        let a = dot(first, v) - ga;
        let left = || first.map(|j| -(a.max(0.) / aa) * j);
        if rows.len() == 1 {
            return left();
        }
        let (second, gb) = rows[1];
        // Two touching shoulders. Solve the two unilateral constraints
        // together, dropping a shoulder if it would need a tensile reaction.
        let ab = dot(first, inv(second));
        let bb = dot(second, inv(second));
        let b = dot(second, v) - gb;
        if b <= ab * a.max(0.) / aa {
            return left();
        }
        if a <= ab * b.max(0.) / bb {
            return second.map(|j| -(b.max(0.) / bb) * j);
        }
        let det = aa * bb - ab * ab;
        if det <= 0. {
            return left();
        }
        let l = (bb * a - ab * b) / det;
        let r = (aa * b - ab * a) / det;
        [0, 1].map(|i| -l * first[i] - r * second[i])
    }
}

#[cfg(test)]
mod tests;
