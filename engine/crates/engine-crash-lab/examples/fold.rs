//! Puts the folds into a recording that its metal is too coarse to show (`paint/crumple.rs`), for
//! its drawing: `fold REC.json CAR.model.json [OUT.json]`. The metal stays as it was recorded.
use engine_crash::{model::SKIN, Model};
use engine_crash_lab::{paint, record};
use serde_json::Value;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut rec: Value = serde_json::from_slice(&std::fs::read(&args[0]).unwrap()).unwrap();
    let car: Model = serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
    let t = Instant::now();
    let said = record::fold(&mut rec, &car, &|m| {
        let metal = m.material != SKIN;
        metal && paint::layer(&car.parts[m.part as usize]) == paint::SKIN
    });
    println!("{said} in {:.1} s", t.elapsed().as_secs_f64());
    std::fs::write(args.get(2).unwrap_or(&args[0]), rec.to_string()).unwrap();
}
