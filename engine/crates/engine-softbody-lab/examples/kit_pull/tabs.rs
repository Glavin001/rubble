//! CPU experiment. Replace the load of an axial fan with the load of one
//! coincident material-point attachment. Keep the arms for connectivity,
//! release bookkeeping and passive dependants. Preserve the initial rated
//! fan bound and its maximum tangent stiffness. No new mass or velocity.
use super::peel::Probe;
use engine_softbody::{
    desc::SoftVehicleDesc,
    explicit_beams::{ExplicitBeams, ExplicitKind},
    explicit_tab::Tab,
};
use engine_softbody_authoring::authoring::fe_import::draft::{dir_tensor, eig3};
use glam::DVec3;
use serde_json::{json, Value};
use std::path::Path;

#[path = "balance.rs"]
mod balance;

struct Site {
    seat: super::peel::affine::Affine,
    group: i32,
    name: String,
    tab: Tab,
    peak_m: f64,
    peak_n: f64,
    lost: Option<usize>,
    lost_patch: bool,
    loads: Vec<(usize, DVec3, f64, DVec3)>,
    balance: balance::Balance,
    peak_speed: f64,

    rating: [f64; 4],
}

struct Arch {
    probe: Probe,
    sites: Vec<Site>,
}
pub struct Fixture(Vec<Arch>);

fn rate(car: &ExplicitBeams, arms: &[usize], bolt: bool) -> Result<[f64; 4], String> {
    let data: Vec<_> = arms.iter().map(|&i| car.beams[i]).collect();
    if (bolt && arms.len() != 3) || (!bolt && !(1..=2).contains(&arms.len())) {
        return Err("Expected one rated arch fan or a single lamp grip".into());
    }
    let group = data[0].group;
    let stroke = |b: &engine_softbody::explicit_beams::Beam| f64::from(-b.long_bound - b.rest0);
    let travel = stroke(&data[0]);
    if group <= 0
        || data.iter().any(|b| {
            b.group != group
                || b.broken
                || b.kind != ExplicitKind::JbeamPlain
                || b.rest != b.rest0
                || !(b.k > 0. && b.tt > 0. && b.long_bound < 0.)
                || (stroke(b) - travel).abs() > 0.0001
        })
        || car.beams.iter().filter(|b| b.group == group).count() != arms.len()
    {
        return Err("Mixed, damaged or inconsistent tab group".into());
    }
    let mut stiffness = 0.;
    let mut proof = 0.;
    let mut ultimate = 0.;
    let mut axes = Vec::new();
    for b in &data {
        let axis = (car.nodes[b.a as usize].pos - car.nodes[b.b as usize].pos)
            .as_dvec3()
            .normalize();
        if !axis.is_finite() {
            return Err("Invalid tab arm".into());
        }
        axes.push(axis);
        stiffness += f64::from(b.k);
        proof += f64::from(b.tt);
        ultimate += f64::from(b.strength);
    }
    if bolt {
        // Match kit_bumper_sites's bound on any projected force, and
        // use the actual (unequal) spring rates for the tangent tensor.
        let lambda = eig3(dir_tensor(axes.iter().copied())).0[2];
        proof = (lambda * data.iter().map(|b| f64::from(b.tt).powi(2)).sum::<f64>()).sqrt();
        ultimate = (lambda
            * data
                .iter()
                .map(|b| f64::from(b.strength).powi(2))
                .sum::<f64>())
        .sqrt();
        stiffness = tangent(
            &axes,
            &data.iter().map(|b| f64::from(b.k)).collect::<Vec<_>>(),
        );
    }
    Ok([proof, ultimate, stiffness, travel])
}

fn tangent(axes: &[DVec3], rates: &[f64]) -> f64 {
    assert_eq!(axes.len(), rates.len());
    let mut k = [[0.; 3]; 3];
    for (axis, rate) in axes.iter().zip(rates) {
        for i in 0..3 {
            for j in 0..3 {
                k[i][j] += rate * axis[i] * axis[j];
            }
        }
    }
    eig3(k).0[2]
}

#[test]
fn preserve_peak_stiffness_in_force_units() {
    let x = DVec3::X;
    let y = DVec3::Y;
    assert_eq!(tangent(&[x, -x, y], &[100000., 30000., 80000.]), 130000.);
    let q = (x + y).normalize();
    assert!((tangent(&[q, q, y], &[20000., 60000., 0.]) - 80000.).abs() < 1e-6);
}

impl Fixture {
    pub fn install(
        dir: &Path,
        car: &mut ExplicitBeams,
        d: &SoftVehicleDesc,
    ) -> Result<Self, String> {
        let cover = d
            .part("kit_midsize_bumper_F")
            .ok_or("Missing front cover")?;
        let mut links = Vec::new();
        for (i, b) in car.beams.iter().enumerate() {
            if b.kind != ExplicitKind::JbeamPlain || b.broken {
                continue;
            }
            let a = cover.nodes.contains(&b.a);
            if a != cover.nodes.contains(&b.b) {
                let (p, q) = if a { (b.a, b.b) } else { (b.b, b.a) };
                links.push((i, p as usize, q as usize));
            }
        }
        let mut arches = Vec::new();
        for (label, side) in [("l", 1.), ("r", -1.)] {
            let start =
                car.nodes[d.node_index()[&format!("bpfs4{label}")] as usize].pos + car.origin;
            let probe = Probe::new(dir, label, car, d, &links, side, start)?;
            let mut sites = Vec::new();
            for j in 0..3 {
                let arms: Vec<_> = probe.arms(j).collect();
                let rating = rate(car, &arms, j == 0)?;
                let [proof, ultimate, k, travel] = rating;
                let tab = Tab::new(proof, ultimate, k, travel)?;
                let group = car.beams[arms[0]].group;
                let name = d.break_groups[group as usize - 1].clone();
                sites.push(Site {
                    seat: probe.affine(car, j)?,
                    group,
                    name,
                    tab,
                    rating,
                    peak_m: 0.,
                    peak_n: 0.,
                    lost: None,
                    lost_patch: false,
                    loads: Vec::new(),
                    balance: Default::default(),
                    peak_speed: 0.,
                });
            }
            arches.push(Arch { probe, sites });
        }
        for a in &arches {
            for i in 0..3 {
                for j in a.probe.arms(i) {
                    car.beams[j].k = 0.;
                    car.beams[j].c = 0.;
                }
            }
        }
        Ok(Self(arches))
    }

    pub fn stage(&mut self, car: &mut ExplicitBeams, step: usize) -> Result<(), String> {
        for arch in &mut self.0 {
            for s in &mut arch.sites {
                if s.lost.is_some() {
                    continue;
                }
                if s.seat.support_broken(car) {
                    s.lost_patch = true;
                    s.tab.release();
                } else {
                    let p = s.seat.points(car).map_err(|e| format!("{} {e}", s.name))?;
                    s.peak_speed = s.peak_speed.max(p.relative_velocity(car).length());
                    let gap = p.gap();
                    if !gap.is_finite() {
                        return Err(format!("{} invalid gap", s.name));
                    }
                    s.peak_m = s.peak_m.max(gap.length());
                    let r = s.tab.update(gap);
                    let force = r.force_on_a_n.length();
                    s.peak_n = s.peak_n.max(force);
                    if !r.failed {
                        let positions = p.positions();
                        for (j, f) in p.weights(DVec3::X) {
                            let x = positions
                                .iter()
                                .find(|e| e.0 == j)
                                .ok_or("Unknown attachment point")?
                                .1;
                            s.loads.push((j, x, f.x, car.nodes[j].vel.as_dvec3()));
                        }
                        p.apply(car, force)?;
                    }
                }
                if s.tab.response().failed {
                    car.release_tab_group(s.group)?;
                    s.lost = Some(step);
                }
            }
        }
        Ok(())
    }

    // Report actual sampled work separately from the continuous law.
    pub fn observe(&mut self, car: &ExplicitBeams) -> Result<(), String> {
        for s in self.0.iter_mut().flat_map(|a| &mut a.sites) {
            if s.loads.is_empty() {
                continue;
            }
            // The end state belongs to the next force sample. Evaluate the
            // law on a copy so even the last interval has a work balance.
            let mut probe = s.tab.clone();
            let end = if s.seat.support_broken(car) {
                probe.release()
            } else {
                probe.update(s.seat.points(car)?.gap())
            };
            s.balance.sample(car, &s.loads, s.tab.response(), end);
            s.loads.clear();
        }
        Ok(())
    }

    pub fn report(&self, steps: usize) -> Value {
        let rows:Vec<_>=self.0.iter().flat_map(|a| &a.sites).map(|s|{

            json!({"name":s.name,"affine":s.seat.report(),"proofN":s.rating[0],"ultimateN":s.rating[1],"stiffnessNPerM":s.rating[2],
                "travelM":s.rating[3],"peakSpeedMps":s.peak_speed,"peakGapM":s.peak_m,"peakN":s.peak_n,"lostStep":s.lost,
                "failedSupport":s.lost_patch,"energyJ":s.balance.report()})
        }).collect();
        json!({"forceSamples":steps,"sites":rows})
    }
}
