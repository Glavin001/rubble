//! Read both sides of each continuous response without approximating wheel
//! loads. Predict only the free kick before contact. This observer never steps
//! a beam, changes a decision, or writes its prediction into the world.
//! Per part, internal impulses cancel in the resultant but their work need
//! not vanish. Windows include self-contact and use the weak trial's event
//! boundaries for both runs. No strong canopy release or return is implied.
use super::*;
use glam::DVec3;

pub(super) struct Free(Vec<Vec<(DVec3, DVec3)>>, Option<footing::Prediction>);

impl Free {
    pub(super) fn speed(&self, b: usize, k: usize) -> f64 {
        self.0[b][k].1.z
    }
    pub(super) fn observe(w: &ExplicitBeamsWorld, approaching: bool) -> Self {
        let mut free = Self(
            w.vehicles
                .iter()
                .map(|b| {
                    assert!(
                        b.rigid.is_none() && !b.drive.as_ref().is_some_and(|d| d.config.see_bodies)
                    );
                    let mut predictor = b.clone();
                    predictor.step_nodes();
                    b.nodes
                        .iter()
                        .zip(predictor.nodes)
                        .map(|(a, z)| (a.vel.as_dvec3(), z.vel.as_dvec3()))
                        .collect()
                })
                .collect(),
            None,
        );
        if approaching {
            free.1 = footing::predict(w, &free);
        }
        free
    }

    pub(super) fn read(self, w: &ExplicitBeamsWorld, pre_work: f64) -> Balance {
        let mut out = Balance::default();
        out.footing = self.1.map(|p| (p, p.discrepancy(&self, w)));
        for (owner, body) in w.vehicles.iter().enumerate() {
            for (k, n) in body.nodes.iter().enumerate() {
                let (incoming, free) = self.0[owner][k];
                let part = if owner == 0 {
                    0
                } else if k < 12 {
                    1
                } else {
                    2
                };
                out.node(part, n.mass as f64, incoming, free, n.vel.as_dvec3());
            }
        }
        let d = w.continuous.as_ref().unwrap();
        out.meter = d.total.contact_work - pre_work;
        assert_eq!(d.velocity_restitution, 0.);
        out.rows = d.last.ccd.work_rows;
        out.row_support = d.last.ccd.fixed_row_impulse;
        out.rounding = d.last.ccd.row_rounding;
        out.bound = d.last.ccd.row_rounding_bound;
        out.zones = d.rigid_zone_trace().iter().map(|z| z.increment()).sum();
        for z in d.rigid_zone_trace() {
            out.zone_error += z.support_impulse();
            for m in &z.members {
                out.zone_error +=
                    f64::from(m.mass) * (m.velocities[3].as_dvec3() - m.velocities[2].as_dvec3());
            }
            if z.members.iter().any(|m| m.fixed) {
                out.pin_support += z.support_impulse();
                out.anchor_work += z.increment();
                out.anchored = true;
            }
        }
        out
    }
}

#[derive(Default, Debug)]
pub(super) struct Balance {
    impulse: [DVec3; 3],
    work: [f64; 3],
    meter: f64,
    rows: f64,
    zones: f64,
    rounding: DVec3,
    bound: f64,
    zone_error: DVec3,
    row_support: DVec3,
    pin_support: DVec3,
    anchor_work: f64,
    anchored: bool,
    pub(super) footing: Option<(footing::Prediction, f64)>,
}

impl Balance {
    // Subtract non-contact work from the kinetic change at every node.
    // Use f64 differences of the recorded endpoints throughout.
    fn node(&mut self, part: usize, m: f64, a: DVec3, b: DVec3, c: DVec3) {
        self.impulse[part] += m * (c - b);
        let dk = 0.5 * m * (c.length_squared() - a.length_squared());
        self.work[part] += dk - 0.5 * m * (b - a).dot(c + a);
    }
    fn strike(&self, k: usize, axis: DVec3) -> bool {
        let [car, other] = [self.impulse[0], self.impulse[k]];
        paired(self.errors())
            && self.meter <= 1e-4
            && other.dot(axis) > 0.1
            && car.dot(axis) < 0.
            && (car + other).length() < 1e-4
    }
    pub(super) fn pier_strike(&self) -> bool {
        // Enforce the same 0.1 mN s bound on each predicted axial
        // reaction and on the complete three-dimensional exchange.
        self.footing.is_some_and(|(p, err)| {
            paired(self.errors())
                && self.meter <= 1e-4
                && self.impulse[1].z > 0.1
                && self.impulse[0].z < 0.
                && !self.anchored
                && (self.row_support.z - p.pier[0]).abs() < 1e-4
                && err < 1e-4
                && (self.impulse[0] + self.impulse[1] + self.row_support).length() < 1e-4
        })
    }
    fn errors(&self) -> (f64, f64) {
        (
            (self.impulse.iter().sum::<DVec3>() + self.row_support + self.pin_support).length(),
            (self.work.iter().sum::<f64>() - self.meter).abs(),
        )
    }
}

#[derive(Default)]
pub(super) struct Audit(Vec<Balance>);

impl Audit {
    pub(super) fn push(&mut self, b: Balance) {
        self.0.push(b);
    }
    pub(super) fn report(
        &self,
        name: &str,
        dir: &std::path::Path,
        first: Option<usize>,
        split: Option<usize>,
        landing: Option<usize>,
    ) -> Option<String> {
        let mut file = std::io::BufWriter::new(
            std::fs::File::create(dir.join(format!("{name}-exchange.jsonl"))).unwrap(),
        );
        for (i, r) in self.0.iter().enumerate() {
            // Errors are the net unpaired impulse (N s) and the absolute
            // discrepancy with the contact work meter (J), respectively.
            let record = json!({
                "step": i+1,
                "carPierCanopyNs": r.impulse.map(|j|j.to_array()),
                "carPierCanopyJ": r.work,
                "meterJ": r.meter,
                "zonesJ": r.zones,
                "rowsJ": r.rows,
                "fixedRowsNs": r.row_support.to_array(),
                "roundingNs":r.rounding.to_array(),
                "roundingBoundNs": r.bound,
                "zoneErrorNs": r.zone_error.to_array(),
                "pinnedZonesNs": r.pin_support.to_array(),
                "anchoredJ": r.anchor_work,
                "anchored": r.anchored,
                "expectedPierNs": r.footing.map(|(p,_)| p.pier),
                "maxMobileErrorNs":r.footing.map(|(_,e)|e),
                "errors": r.errors()
            });
            writeln!(file, "{record}").unwrap();
        }
        let mut pins = self.0.iter().enumerate().filter(|(_, r)| r.anchored);
        if let Some((step, r)) = pins.next() {
            // Separate support accepted by normal rows from a subsequent
            // rigid projection that constrains all moving members as well.
            let total = pins.fold(r.anchor_work, |sum, (_, q)| sum + q.anchor_work);
            println!(
                "PIN {name} first {} fixed rows {:.6?} rigid projection {:.6?} step work {:.6} J total pinned work {total:.6} J",
                step + 1, r.row_support, r.pin_support, r.anchor_work
            );
        }
        let mut failed = vec![];
        let mut start = 0;
        for (phase, end) in [
            ("before", first),
            ("loaded", split),
            ("fall", landing),
            ("return", None),
        ] {
            let end = end.unwrap_or(self.0.len() + 1) - 1;
            if end <= start {
                continue;
            }
            let mut a = Balance::default();
            let mut max_p = 0f64;
            let mut max_w = 0f64;
            let mut peak = 0;
            let mut gain = 0f64;
            let mut gain_step = 0;
            let mut missing = 0;
            let mut fixed = 0;
            for (i, r) in self.0[start..end].iter().enumerate() {
                for k in 0..3 {
                    a.impulse[k] += r.impulse[k];
                    a.work[k] += r.work[k];
                }
                a.meter += r.meter;
                a.zones += r.zones;
                a.rows += r.rows;
                a.rounding += r.rounding;
                a.zone_error += r.zone_error;
                a.bound += r.bound;
                a.row_support += r.row_support;
                a.pin_support += r.pin_support;
                a.anchor_work += r.anchor_work;
                a.anchored |= r.anchored;
                if !paired(r.errors()) {
                    missing += 1;
                    fixed += usize::from(r.anchored);
                }
                if r.meter > gain {
                    gain = r.meter;
                    gain_step = i + start + 1;
                }
                let (p, w) = r.errors();
                if p > max_p {
                    max_p = p;
                    peak = i + start + 1;
                }
                max_w = max_w.max(w);
            }
            println!(
                "AUDIT {name} {phase} {}..{end} peak {max_p:.7} at {peak}, {max_w:.7} J {a:.5?}",
                start + 1
            );
            if missing > 0 {
                failed.push(format!("{phase}: {missing} unverified ({fixed} with anchored projections), peak unpaired {max_p:.7} N s at {peak}, peak work discrepancy {max_w:.7} J"));
            }
            if gain > 1e-4 {
                failed.push(format!(
                    "{phase}: peak contact gain {gain:.7} J at {gain_step}"
                ));
            }
            start = end;
        }
        // Check both sides of the actual first loaded step separately.
        // A cancelling impulse elsewhere in the interval cannot pay this bill.
        if let Some(i) = first {
            let r = &self.0[i - 1];
            println!(
                "PIER {name} {i} predicted {:?}, measured fixed rows {:?}, pinned {:?}",
                r.footing, r.row_support, r.pin_support
            );
            if !r.pier_strike() {
                failed.push(format!("pier first impact at {i} unverified"));
            }
        }
        if let Some(i) = landing.filter(|_| name == "weak") {
            let r = &self.0[i - 1];
            if !r.strike(2, DVec3::Y) {
                failed.push(format!("canopy first impact at {i} unverified"));
            }
        }
        (!failed.is_empty()).then(|| format!("{name} exchange {}", failed.join(", ")))
    }
}

// Same per-step units and tolerances as X1-2. Do not infer a fixed
// foundation's reaction by subtracting two measured sides. A residual
// above this threshold means the exchange is not independently verified.
fn paired((p, w): (f64, f64)) -> bool {
    p < 1e-4 && w < 1e-4
}

#[test]
fn free_kick_excludes_external_work_and_rejects_double_payment() {
    // A 2 kg nose accelerates from 1 to 5 m/s before hitting an identical
    // resting receiver. At a common 2.5 m/s their kinetic change is 11.5 J,
    // of which the 8 N s motor impulse contributes 14 J.
    let mut a = Balance::default();
    a.node(0, 2., DVec3::Z, 5. * DVec3::Z, 2.5 * DVec3::Z);
    a.node(1, 2., DVec3::ZERO, DVec3::ZERO, 2.5 * DVec3::Z);
    a.meter = -2.5;
    assert_eq!(a.work, [-8.75, 6.25, 0.]);
    assert!(a.strike(1, DVec3::Z));
    assert!(!a.strike(2, DVec3::Z));
    assert!(!a.strike(1, -DVec3::Z));
    a.meter = -12.5; // relative kinetic loss at the free speeds
    assert!(!paired(a.errors()));
    a.meter = -2.5;
    a.impulse[1] *= 2.;
    assert!(!paired(a.errors()));
}

#[test]
fn pier_rejects_pinned_residual_even_with_zero_total_error() {
    // A genuine reaction at the footing can coexist with a balanced
    // exchange. Redirecting even part of it into the rigid fallback
    // must not count, even if residual momentum and work stay zero.
    let prediction = footing::Prediction {
        point: [0, 1],
        impulse: [4., 2.],
        pier: [1., 2., 2., 1.],
    };
    let mut b = Balance {
        impulse: [-6. * DVec3::Z, 5. * DVec3::Z, DVec3::ZERO],
        row_support: DVec3::Z,
        footing: Some((prediction, 0.)),
        ..Default::default()
    };
    assert!(b.pier_strike());
    b.row_support = DVec3::ZERO;
    b.pin_support = DVec3::Z;
    b.anchored = true;
    assert!(paired(b.errors()));
    assert!(!b.pier_strike());
    b.pin_support = DVec3::ZERO;
    b.anchored = false;
    b.impulse[1] = 6. * DVec3::Z;
    assert!(paired(b.errors()));
    assert!(!b.pier_strike()); // ignores the fixed corner completely
}
