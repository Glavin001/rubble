//! The crash reference suite on CUDA (`engine_softbody::crash_reference`,
//! `engine/docs/crash-reference.md`): every scenario, [`RUNS`] jittered runs, its tier 0 and
//! tier 1 criteria. GPU tests run when `ENGINE_CUDA_DEVICE=1`; without it they skip.
//!
//! `CRASH_CONTACT=discrete|edge|continuous` (default edge), `CRASH_RUNS=N`, `CRASH_RUN_FROM=K`
//! (runs K .. K + N, for a scenario whose runs take longer than one container),
//! `CRASH_SKIP=S06,..` (those scenarios' tests pass at once: a sweep runs them apart),
//! `CRASH_REPORTS=DIR` (each run's report as JSON), `CRASH_REPORT_LINES=1` (each run's
//! report without its time histories on stdout, in numbered parts after `CRASH_REPORT_PART
//! ID-contact-run k/n `: how a sweep on Modal reads them back from the log, `tools/crash-reference/sweep.py`).
//!
//! A scenario's test fails on its verdict (`crash_reference::verdict`): an asserted
//! criterion that fails and is not a known failure for the setting, or a known failure
//! recorded for every run that passes in all of them.

use engine_cuda::explicit::crash_runner::CudaRunner;
use engine_cuda::CudaExplicitBeams;
use engine_softbody::crash_reference::{self as cr, Contact, CpuRunner, Jitter, RUNS};

fn gpu() -> bool {
    if std::env::var("ENGINE_CUDA_DEVICE").as_deref() != Ok("1") {
        eprintln!("skipped: set ENGINE_CUDA_DEVICE=1 on an NVIDIA host (built with nvcc)");
        return false;
    }
    assert!(CudaExplicitBeams::available(), "ENGINE_CUDA_DEVICE=1 but no NVIDIA driver/device loaded");
    true
}

fn contact() -> Contact {
    std::env::var("CRASH_CONTACT").ok().and_then(|x| Contact::from_name(&x)).unwrap_or(Contact::Edge)
}

fn scenario(id: &str) {
    if !gpu() {
        return;
    }
    if std::env::var("CRASH_SKIP").is_ok_and(|x| x.split(',').any(|k| k.trim().eq_ignore_ascii_case(id))) {
        eprintln!("{id}: skipped (CRASH_SKIP)");
        return;
    }
    let s = cr::get(id).expect("a registered scenario");
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s).expect("templates");
    let runs = std::env::var("CRASH_RUNS").ok().and_then(|x| x.parse().ok()).unwrap_or(RUNS);
    let mut reports = Vec::new();
    let from: usize = std::env::var("CRASH_RUN_FROM").ok().and_then(|x| x.parse().ok()).unwrap_or(0);
    for run in from..from + runs {
        let built = s.build(&templates, Jitter::run(run), contact()).expect("build");
        let t = std::time::Instant::now();
        let mut g = CudaRunner::new(&built).expect("CUDA");
        let report = cr::run(&s, &templates, &built, run, &mut g, &mut |_| {}).expect("run");
        eprint!("{}", report.table());
        eprintln!("  ({:.1} s on {})", t.elapsed().as_secs_f32(), g.0.device_name());
        if let Ok(dir) = std::env::var("CRASH_REPORTS") {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(format!("{dir}/{}-{}-{run}.json", s.id, report.contact.name()), serde_json::to_string_pretty(&report).unwrap()).unwrap();
        }
        if std::env::var("CRASH_REPORT_LINES").as_deref() == Ok("1") {
            // In parts of at most 1,000 characters (a fan-out's log cut longer lines).
            let text = serde_json::to_string(&cr::CrashReport { series: None, ..report.clone() }).unwrap();
            let chars: Vec<char> = text.chars().collect();
            let parts: Vec<String> = chars.chunks(1000).map(|c| c.iter().collect()).collect();
            for (i, p) in parts.iter().enumerate() {
                println!("CRASH_REPORT_PART {}-{}-{run} {}/{} {p}", s.id, report.contact.name(), i + 1, parts.len());
            }
        }
        reports.push(report);
    }
    let v = cr::verdict(&reports);
    for x in v.known.iter().chain(&v.notes) {
        eprintln!("{x}");
    }
    assert!(v.ok(), "{}", v.failed.join("\n"));
}

/// A solo generated sedan at a static barrier (S11) needs the same continuous
/// self-contact scheduling as either of the two sedans in the head-on (S08).
/// This tests scheduling. `continuous_solo_panel_cuda` tests a physical response.
#[test]
fn continuous_engagement() {
    if !gpu() {
        return;
    }
    for (id, mode) in [("S11", Contact::Edge), ("S11", Contact::Continuous), ("S08", Contact::Continuous)] {
        let s = cr::get(id).unwrap();
        let templates = engine_softbody_authoring::crash_templates::templates_for(&s).unwrap();
        let built = s.build(&templates, Jitter::run(0), mode).unwrap();
        let mut g = CudaRunner::new(&built).unwrap();
        let report = cr::run(&s, &templates, &built, 0, &mut g, &mut |_| {}).unwrap();
        let (enabled, [requested, scheduled]) = g.0.continuous_schedule();
        eprintln!("{id} {mode:?} continuous substeps {scheduled}/{requested}");
        assert_eq!(enabled, mode == Contact::Continuous);
        assert_eq!(requested > 0, enabled);
        assert_eq!(scheduled, requested);
        assert_eq!(report.metrics["all.continuous_engaged"], f64::from(u8::from(enabled)));
        assert_eq!(report.metrics["all.finite"], 1.0);
    }
}

/// The same run on CUDA and on the CPU reference: the same code measures both, so their
/// metrics are printed side by side (CUDA's parity is by tolerance, as `explicit_parity.rs`).
#[test]
fn cuda_beside_cpu_s02() {
    if !gpu() {
        return;
    }
    let s = cr::get("S02").unwrap();
    let templates = engine_softbody_authoring::crash_templates::templates_for(&s).unwrap();
    let built = s.build(&templates, Jitter::run(0), contact()).unwrap();
    let a = cr::run(&s, &templates, &built, 0, &mut CudaRunner::new(&built).unwrap(), &mut |_| {}).unwrap();
    let b = cr::run(&s, &templates, &built, 0, &mut CpuRunner::new(&built), &mut |_| {}).unwrap();
    for (k, v) in &a.metrics {
        eprintln!("{k}: CUDA {v:.4}, CPU {:.4}", b.metrics[k]);
    }
    assert_eq!(a.metrics["all.finite"], 1.0);
}

#[test]
fn s01() {
    scenario("S01");
}

#[test]
fn s02() {
    scenario("S02");
}

#[test]
fn s03() {
    scenario("S03");
}

#[test]
fn s07() {
    scenario("S07");
}

#[test]
fn s08() {
    scenario("S08");
}

#[test]
fn s10() {
    scenario("S10");
}

#[test]
fn s09() {
    scenario("S09");
}

#[test]
fn s11() {
    scenario("S11");
}

#[test]
fn s12() {
    scenario("S12");
}

#[test]
fn s13() {
    scenario("S13");
}

#[test]
fn s14() {
    scenario("S14");
}

#[test]
fn s04() {
    scenario("S04");
}

#[test]
fn s05() {
    scenario("S05");
}

#[test]
fn s06() {
    scenario("S06");
}
