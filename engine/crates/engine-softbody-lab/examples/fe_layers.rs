//! Converter or contact: which layer a converted car's created energy belongs to.
//!
//! `fe_layers EDGE_DIR VEL_DIR`: each folder holds `energy_probe`'s `probe0.json` ..
//! `probe3.json` of the same car in the same scenario, the first under the crash suite's
//! default contact (`energy_probe ... --contact edge`), the second under velocity contact
//! (`DAT_RESPONSE=vel energy_probe ... --contact continuous`), which has no position step
//! between a car's surfaces. Prints each run's synchronised energy created in a step and the
//! layer (`fe_import::audit::layer`). `tools/fe-import/fleet_accept.py layers MODEL` runs both
//! sets and this.
use engine_softbody_authoring::authoring::fe_import::audit::{layer, Layer};

/// A run counts as creating energy past this (J).
const FLOOR_J: f64 = 1.0;

fn runs(dir: &str) -> Result<Vec<(f64, f64)>, String> {
    let mut out = Vec::new();
    for k in 0..4 {
        let p = format!("{dir}/probe{k}.json");
        let Ok(t) = std::fs::read_to_string(&p) else { continue };
        let v: serde_json::Value = serde_json::from_str(&t).map_err(|e| format!("{p}: {e}"))?;
        out.push((v["sync_step_j"].as_f64().ok_or(format!("{p}: no sync_step_j"))?, v["sync_worst_ms"].as_f64().unwrap_or(0.0)));
    }
    if out.is_empty() {
        return Err(format!("{dir}: no probeK.json"));
    }
    Ok(out)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (Some(edge), Some(vel)) = (a.first(), a.get(1)) else {
        eprintln!("usage: fe_layers EDGE_DIR VEL_DIR");
        std::process::exit(2);
    };
    let run = || -> Result<Layer, String> {
        let (e, v) = (runs(edge)?, runs(vel)?);
        let line = |r: &[(f64, f64)]| r.iter().map(|x| format!("{:.1} J at {:.1} ms", x.0, x.1)).collect::<Vec<_>>().join(", ");
        println!("default contact:  {}", line(&e));
        println!("velocity contact: {}", line(&v));
        let j = |r: &[(f64, f64)]| r.iter().map(|x| x.0).collect::<Vec<f64>>();
        Ok(layer(&j(&e), &j(&v), FLOOR_J))
    };
    match run() {
        Ok(l) => println!(
            "layer: {}",
            match l {
                Layer::None => "none: no run creates energy under either contact",
                Layer::ContactStep => "the contact position step (the solver), on a layout of this car that exposes it: created under the default contact, none under velocity contact. Find the node (energy_probe's `shifted` lines) and what of the conversion put it there (the audits, rulebook 12.ak-12.am)",
                Layer::NotContact => "not the contact step: the same under both contacts (the wheels' drive pass, a beam law, the conversion's own beams). Read energy_probe's ledger at the step",
                Layer::VelocityContact => "velocity contact's own: created only or mostly with it",
            }
        ),
        Err(e) => {
            eprintln!("fe_layers: {e}");
            std::process::exit(1);
        }
    }
}
