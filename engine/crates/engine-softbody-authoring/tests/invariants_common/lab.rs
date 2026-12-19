//! Portable Physics Lab experiments. The only simulator input is a Maker.
//! Keep commands, observations, oracles and viewer data together.
use super::*;
use serde_json::{json, Value};

#[path = "../host/physics_lab/bench/visual.rs"]
mod visual;

pub(super) fn band(label: &str, value: f64, min: f64, max: f64, unit: &str) -> Value {
    assert!(value.is_finite() && min <= max);
    json!({"label":label, "value":value, "min":min, "max":max,
           "unit":unit, "pass":(min..=max).contains(&value)})
}

const TAP: &str = "Tether · held";
const SNAP: &str = "Tether · released";

// Two equal free masses. Gravity translates both equally, so the relative
// coordinate is an unforced oscillator of reduced mass m/2 until rupture.
// With zero initial stretch the analytic solution of the discrete step is
// x[n] = h u sin(n theta)/sin(theta), u = initial separating speed.
// Once tension exceeds S, x advances by the last displacement each step.
fn tether(make: Maker, speed: f32, record: bool) -> (Value, Value) {
    let (mass, rest, k, strength) = (1., 0.24, 2000., 60.);
    let mut a = node(-Vec3::X * (rest / 2.), mass, 0);
    let mut b = node(Vec3::X * (rest / 2.), mass, 0);
    a.vel.x = -speed;
    b.vel.x = speed;
    let beam = jplain(0, 1, k, 0., rest, f32::INFINITY, strength);
    let mut sim = make(system(vec![a, b], vec![beam])).expect("requested simulator unavailable");
    let theta = discrete_omega(k as f64, 0., mass as f64 / 2.) * H;
    let amplitude = H * 2. * speed as f64 / theta.sin();
    let stroke = strength as f64 / k as f64;
    let elastic = |i: usize| amplitude * (theta * i as f64).sin();
    let steps = 100;
    let release = (1..=steps).find(|&i| elastic(i) > stroke);
    let (name, compare) = if release.is_some() {
        (SNAP, TAP)
    } else {
        (TAP, SNAP)
    };
    let mut frames = Vec::new();
    let mut errors = 0;
    let mut worst = 0_f64;
    let mut peak = 0_f64;
    let mut centre_error = 0_f64;
    for i in 0..=steps {
        if i > 0 {
            sim.steps(1);
            sim.check_status();
        }
        let p = sim.pos();
        let beams = sim.beams();
        assert_eq!((p.len(), beams.len()), (2, 1));
        assert!(p.iter().all(|v| v.is_finite()));
        let broken = beams[0].0;
        let expected = match release {
            Some(j) if i >= j => elastic(j) + (i - j) as f64 * (elastic(j) - elastic(j - 1)),
            _ => elastic(i),
        };
        let delta = p[1] - p[0];
        let measured = delta.x as f64 - rest as f64;
        worst = worst.max((delta.as_dvec3() - DVec3::X * (expected + rest as f64)).length());
        centre_error = centre_error.max((p[1].x + p[0].x).abs() as f64 / 2.);
        errors += usize::from(broken != release.is_some_and(|j| i >= j));
        if !broken {
            peak = peak.max(measured);
        }
        if record {
            let input = if i == 0 {
                json!({"kind":"Speed","amount":speed,"phase":"Launch","axis":[1,0,0]})
            } else {
                json!({"kind":"Speed","amount":0,"phase":"Free"})
            };
            let broken_ids: &[u32] = if broken { &[0] } else { &[] };
            frames.push(
                json!({"step":i,"input":input,"positions":[p[0].to_array(),p[1].to_array()],
                "grips":[],"yielded":[],"broken":broken_ids,"value":measured*1000.,
                "prediction":expected*1000.}),
            );
        }
    }
    // One percent of the smaller of the available stroke and rupture travel.
    // Bounds every sample, including the free flight. Peak is sampled at 2 kHz.
    let tol = 0.01 * amplitude.min(stroke);
    let peak_expected = (0..release.unwrap_or(steps + 1))
        .map(elastic)
        .fold(0., f64::max);
    let checks = [
        band(
            "Peak stretch while linked",
            peak * 1000.,
            (peak_expected - tol) * 1000.,
            (peak_expected + tol) * 1000.,
            "mm",
        ),
        band("Wrong link states", errors as f64, 0., 0., "steps"),
        band("Worst motion error", worst * 1000., 0., tol * 1000., "mm"),
        band(
            "Horizontal midpoint drift",
            centre_error * 1000.,
            0.,
            tol * 1000.,
            "mm",
        ),
    ];
    let expect = if release.is_some() {
        "The link can stretch 30 mm before breaking. Step back from the break, then watch the gap grow at constant speed. No spring should pull the weights back."
    } else {
        "The link stretches about 16 mm, below its 30 mm limit. Watch the weights turn back even though the rig never reverses them."
    };
    let guide = json!({"question":"Will the link pull the weights back?",
        "mode":"One launch, then free motion",
        "setup":format!("Launch two 1 kg weights apart at {speed} m/s each. Only the link can change their horizontal speed."),
        "expect":expect,"why":"This isolates how a mount holds a part or releases it. The dashed line predicts the gap change from mass, stiffness and breaking load.",
        "check":"Peak stretch while linked","compare":compare,"opposed":true,
        "driver":{"node":1,"label":"Right weight"},"target":{"node":0,"label":"Left weight"},
        "camera":[0.25,0.2],"vector":[1,0,0]});
    let case = json!({"portable":true,"scene":{"name":name,"group":"Free masses","method":"Dynamic · analytical",
        "protocol":{"kind":"Launch"},"description":"A 2,000 N/m link releases above 60 N.",
        "signal":"Gap change","unit":"mm"},"links":[[0,1,"Tether"]],"faces":[],
        "frames":frames,"checks":checks});
    (case, guide)
}

/// Run the same experiments with or without recording. No result is read
/// from disk. The optional legacy report lets the CPU site include both.
pub fn run(make: Maker, backend: &str, data: Option<Value>) {
    run_with(make, backend, data, Vec::new());
}

pub fn run_with(make: Maker, backend: &str, mut data: Option<Value>, extra: Vec<(Value, Value)>) {
    let out = std::env::var_os("RUBBLE_LAB_OUT").map(std::path::PathBuf::from);
    let mut failures = Vec::new();
    if out.is_some() && data.is_none() {
        data = Some(json!({"schema":1,"step_s":STEP,"backend":backend,"cases":[],"guides":{}}));
    }
    let shared = [0.5, 2.]
        .into_iter()
        .map(|speed| tether(make, speed, out.is_some()));
    for (case, guide) in shared.chain(extra) {
        let name = case["scene"]["name"].as_str().unwrap();
        for check in case["checks"].as_array().unwrap() {
            println!("{backend} / {name} / {check}");
            if check["pass"] != true {
                failures.push(format!("{name} / {check}"));
            }
        }
        if let Some(report) = data.as_mut() {
            assert!(report["guides"].get(name).is_none(), "duplicate {name}");
            report["guides"][name] = guide;
            report["cases"].as_array_mut().unwrap().push(case);
        }
    }
    // Save failures for inspection before failing the test.
    if let Some(dir) = out {
        std::fs::create_dir_all(&dir).unwrap();
        let text = serde_json::to_string(&data.unwrap()).unwrap();
        let template = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tools/physics-lab/viewer.html"
        ));
        let marker = "<!--RUBBLE_DATA-->";
        assert_eq!(template.matches(marker).count(), 1);
        let html = visual::embed(template).replace(marker, &text.replace('<', "\\u003c"));
        std::fs::write(dir.join("specimens.json"), text).unwrap();
        std::fs::write(dir.join("index.html"), html).unwrap();
        println!("Inspect {}", dir.join("index.html").display());
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
