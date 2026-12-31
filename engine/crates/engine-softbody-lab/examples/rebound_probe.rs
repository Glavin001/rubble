//! Where does a car's springback come from? CPU S11 at the crash recorder's
//! cadence. JSON lines, one per jitter. Example from engine/:
//!
//! RUBBLE_SERIES_BAR=1 cargo run --profile fast -p engine-softbody-lab --example rebound_probe -- sedan 56 edge 8
//!
//! Use a local:...pc design with RUBBLE_LOCAL_MODS for kit exports. The optional
//! fifth argument translates spawn height in mm relative to S11 (20 mm above
//! road for the lower of tyre tread and lowest node). A diagnostic only.
//!
//! Changes in stored energy identify where to investigate. They cannot
//! identify how much work actually reached the COM. Yielding, damping and
//! breakage all consume energy. Ledger samples are cumulative from launch.
//! Stop is sampled nearest the interpolated COM zero crossing (within 2 ms).
//! The rear-seat travel ref_dx_m includes rigid-body motion away from the
//! barrier. For permanent shortening use metrics.car.crush_residual.
//! Self/surface work is separate from the estimated position-shift term,
//! the node pass (static boxes, ground, drive and integration residual) and
//! the CCD counter. Never add CCD's kinetic delta to the ledger a second time.
#[path = "rebound_probe/joints.rs"]
mod joints;

use engine_softbody::crash_reference::{self as cr, metrics, Contact, CpuRunner, Jitter, Runner};
use glam::{DVec3, Vec3};
use serde_json::{json, Value};
use std::collections::BTreeMap;

struct Snapshot {
    ledger: Value,
    stored: Vec<f64>,
    broken: Vec<bool>,
}

struct Probe {
    cpu: CpuRunner,
    snapshots: Vec<Snapshot>,
}

// Observe the exact same run as cr::run, including its frame boundaries and
// per-step velocity trace. The ledger is enabled before the first step.
impl Runner for Probe {
    fn sample(&mut self) -> Result<cr::Sample, String> {
        let x = self.cpu.sample()?;
        let v = &self.cpu.0.vehicles[0];
        let l = self.cpu.0.ledger.as_ref().expect("enabled from spawn");
        let stored = engine_softbody::explicit_contact::elastic_terms(v).collect();
        let broken = x.beams[0].iter().map(|b| b.broken).collect();
        let ledger = json!({
            "nodes_ke_j": l.kinetic, "gravity_pe_j": l.gravity_pe, "elastic_j": l.elastic,
            "beam_dissipation_j": l.beam_dissipation(),
            "self_surface_work_j": l.w_self_contact, "contact_shift_estimate_j": l.w_contact_shift,
            "node_pass_vertical_j": l.w_ground_vertical, "node_pass_horizontal_j": l.w_ground_horizontal,
            "ground_shift_estimate_j": l.w_ground_shift, "ccd_removed_j": self.cpu.contact_removed()
        });
        self.snapshots.push(Snapshot {
            ledger,
            stored,
            broken,
        });
        Ok(x)
    }

    fn frame(&mut self, steps: u32) -> Result<(), String> {
        self.cpu.frame(steps)
    }
    fn start_trace(&mut self, sets: &[(usize, Vec<usize>)]) -> bool {
        self.cpu.start_trace(sets)
    }
    fn take_trace(&mut self) -> Vec<Vec<DVec3>> {
        self.cpu.take_trace()
    }
    fn contact_removed(&mut self) -> Option<f64> {
        self.cpu.contact_removed()
    }
    fn continuous_engaged(&mut self) -> Option<bool> {
        self.cpu.continuous_engaged()
    }
}

// Count bridges once, identify the actual endpoint pair of each large change.
// "Surviving" avoids claiming that a disappearing spring propelled the car.
fn unloading(
    t: &cr::Template,
    v: &engine_softbody::explicit_beams::ExplicitBeams,
    stop: &Snapshot,
    back: &Snapshot,
) -> Value {
    let positions: Vec<Vec3> = t.desc.nodes.iter().map(|n| n.position.into()).collect();
    let zones = metrics::assign_zones(t, &v.beams, &positions);
    let mut by_section = BTreeMap::<cr::Section, f64>::new();
    let mut by_group = BTreeMap::<&str, f64>::new();
    let mut broken_j = 0.0;
    let mut drops = Vec::new();
    for (i, z) in zones.iter().enumerate() {
        if back.broken[i] {
            broken_j += stop.stored[i];
            continue;
        }
        let drop = stop.stored[i] - back.stored[i];
        *by_section.entry(z.section).or_default() += drop;
        // Only the primary group contributes here. Counting secondary
        // memberships too would duplicate energy on multi-group beams.
        if let Some(g) = t
            .desc
            .beams
            .get(i)
            .and_then(|b| b.break_group.checked_sub(1))
        {
            if let Some(name) = t.desc.break_groups.get(g as usize) {
                *by_group.entry(name).or_default() += drop;
            }
        }
        if drop > 0.0 {
            drops.push((drop, i));
        }
    }
    drops.sort_by(|a, b| b.0.total_cmp(&a.0));
    let name = |j: u32| t.desc.nodes.get(j as usize).map(|n| &n.name);
    let largest: Vec<_> = drops
        .into_iter()
        .take(12)
        .map(|(drop, i)| {
            let b = &v.beams[i];
            let groups = t.desc.beams.get(i).map(|_| t.desc.beam_group_names(i).1);
            json!({
                "beam": i, "a": name(b.a), "b": name(b.b), "section": zones[i].section,
                "kind": format!("{:?}", b.kind), "break_groups": groups,
                "drop_j": drop, "at_stop_j": stop.stored[i]
            })
        })
        .collect();
    json!({
        "surviving_net_drop_j": by_section, "surviving_by_primary_group_j": by_group,
        "stored_at_stop_in_later_breaks_j": broken_j, "largest_surviving_drops": largest
    })
}

fn analyze(
    report: cr::CrashReport,
    probe: &Probe,
    t: &cr::Template,
    built: &cr::Built,
) -> Result<Value, String> {
    let series = report.series.ok_or("missing time series")?;
    let car = &series.bodies[0];
    let t_ms = &series.t_ms;
    let nearest = |ms: f64| {
        (0..t_ms.len())
            .min_by(|&i, &j| (t_ms[i] - ms).abs().total_cmp(&(t_ms[j] - ms).abs()))
            .unwrap()
    };
    let stop_ms = *report
        .metrics
        .get("car.com.stop_ms")
        .ok_or("COM did not stop")?;
    let stop = nearest(stop_ms);
    let until = 1000.0 * metrics::series::REBOUND_UNTIL_S;
    let back = (stop..t_ms.len())
        .filter(|&i| t_ms[i] >= stop_ms && t_ms[i] <= until)
        .min_by(|&i, &j| car.com.vx[i].total_cmp(&car.com.vx[j]))
        .ok_or("COM did not stop by 200 ms")?;
    let at = |i: usize| {
        json!({
            "ms": t_ms[i], "com_vx":car.com.vx[i], "com_axial_ke_j":0.5 * car.mass_kg * car.com.vx[i].powi(2),
            "ref_dx_m":car.reference.dx[i], "ref_vx":car.reference.vx[i], "box_force_estimate_n": series.box_force_n[i],
            "ledger":probe.snapshots[i].ledger
        })
    };
    let v = &built.fleet[0];
    let tread = v.drive.as_ref().and_then(|d| {
        d.config
            .wheels
            .iter()
            .map(|w| {
                v.origin.y
                    + 0.5 * (v.nodes[w.node1 as usize].pos.y + v.nodes[w.node2 as usize].pos.y)
                    - w.radius
            })
            .min_by(f32::total_cmp)
    });
    Ok(json!({
        "run": report.run, "contact": report.contact,
        "strict": probe.cpu.0.continuous.as_ref().is_some_and(|d| d.require_deformable),
        "rigid_projections": probe.cpu.0.continuous.as_ref().map(|d| d.total.ccd.rigid_projections), "series_bar": v.series_bar,
        "spawn_lowest_tread_m": tread, "mass_kg": car.mass_kg, "ref_nodes": car.ref_nodes,
        "impact": at(nearest(0.0)), "com_stop": at(stop), "com_rebound": at(back),
        "at_200_ms": at(nearest(200.0)), "end": at(t_ms.len()-1),
        "stop_to_rebound": unloading(t, v, &probe.snapshots[stop], &probe.snapshots[back]),
        "joints": joints::report(t,v,&probe.snapshots,t_ms),
        "dat_response_env": std::env::var("DAT_RESPONSE").ok(),
        "metrics": report.metrics
    }))
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(4..=5).contains(&args.len()) {
        return Err("usage: rebound_probe CAR SPEED_KMH CONTACT N_RUNS [HEIGHT_DELTA_MM]".into());
    }
    // `strict`: continuous velocity contact that never falls back to rigid
    // projection (Dat::require_deformable). It panics if a step stays unsolved.
    let strict = args[2] == "strict";
    let contact = Contact::from_name(if strict { "continuous" } else { &args[2] })
        .ok_or("expected discrete, edge, continuous or strict")?;
    let runs: usize = args[3]
        .parse()
        .ok()
        .filter(|n| (1..=8).contains(n))
        .ok_or("expected 1..8 jitters")?;
    let lift = args
        .get(4)
        .map_or("0", String::as_str)
        .parse::<f32>()
        .map_err(|_| "height in mm")?
        / 1000.0;
    if !lift.is_finite() {
        return Err("invalid height".into());
    }
    let s = cr::get("S11").unwrap();
    let (family, base) = s.family().unwrap();
    let sets = [
        ("car".into(), args[0].clone()),
        ("speed".into(), args[1].clone()),
    ];
    let s = s.with_values(&family.parse_onto(base, &sets)?)?;
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s)?;
    for run in 0..runs {
        let mut built = s.build(&templates, Jitter::run(run), contact)?;
        built.layout.bodies[0].at.y += lift;
        built.fleet[0].origin.y += lift;
        let t = &templates[&built.layout.bodies[0].design];
        let mut probe = Probe {
            cpu: CpuRunner::new(&built),
            snapshots: Vec::new(),
        };
        if let Some(dat) = probe.cpu.0.continuous.as_mut().filter(|_| strict) {
            (dat.velocity, dat.require_deformable) = (true, true);
        }
        probe.cpu.0.enable_ledger();
        let report = cr::run(&s, &templates, &built, run, &mut probe, &mut |_| {})?;
        let result = analyze(report, &probe, t, &built)?;
        println!(
            "{}",
            json!({"car":args[0],"speed_kmh":args[1],"height_delta_mm":lift*1000.0,"result":result})
        );
    }
    Ok(())
}

#[test]
fn probe_preserves_crash_recorder_and_accounts_for_unloading() {
    let s = cr::get("S11").unwrap();
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s).unwrap();
    let built = s.build(&templates, Jitter::run(0), Contact::Edge).unwrap();
    let t = &templates[&built.layout.bodies[0].design];
    let baseline = cr::run(
        &s,
        &templates,
        &built,
        0,
        &mut CpuRunner::new(&built),
        &mut |_| {},
    )
    .unwrap();
    let mut probe = Probe {
        cpu: CpuRunner::new(&built),
        snapshots: Vec::new(),
    };
    probe.cpu.0.enable_ledger();
    let report = cr::run(&s, &templates, &built, 0, &mut probe, &mut |_| {}).unwrap();
    assert_eq!(report.metrics, baseline.metrics);
    assert_eq!(report.series, baseline.series);
    let result = analyze(report, &probe, t, &built).unwrap();
    let d = &result["stop_to_rebound"];
    let decrease = result["com_stop"]["ledger"]["elastic_j"].as_f64().unwrap()
        - result["com_rebound"]["ledger"]["elastic_j"]
            .as_f64()
            .unwrap();
    let sum: f64 = d["surviving_net_drop_j"]
        .as_object()
        .unwrap()
        .values()
        .map(|x| x.as_f64().unwrap())
        .sum();
    let accounted = sum + d["stored_at_stop_in_later_breaks_j"].as_f64().unwrap();
    // Same terms in a different summation order.
    assert!(
        (decrease - accounted).abs() < 1e-8,
        "{decrease} J vs {accounted} J"
    );
}
