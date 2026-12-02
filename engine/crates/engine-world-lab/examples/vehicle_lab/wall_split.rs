//! `--ab-wall` (measurement only; docs/profiling-metal.md "Wall split"): the frame as it
//! runs now by dispatch class, in wall time (`ExplicitBeamsGpu::profile_wall`).
//! Consecutive launches of one class share one timed pass, the frame's order unchanged;
//! the classes from RUBBLE_WALL_CLASSES (`label`, the default: each launch label its own
//! class; `split`; or `label=class|…`). Three runs of 3 + N frames from the snapshot:
//! untimed (its wall), untimed again (the control), the wall split. The split's end state
//! must equal the untimed run's, bit for bit (an error otherwise, when the control agrees).

use engine_webgpu::{ExplicitBeamsGpu, GpuSnapshot, WallRow, WALL_PASS_COST_MS};

const N: u32 = 10;

/// 3 + N untimed frames from `snap`: the last N frames' mean wall ms and the end state.
fn untimed(x: &mut ExplicitBeamsGpu, snap: &GpuSnapshot) -> (f64, Vec<(&'static str, Vec<u32>)>) {
    x.restore(snap);
    let mut wall = 0.0;
    for i in 0..3 + N {
        let t = std::time::Instant::now();
        x.frame(34);
        x.wait();
        if i >= 3 {
            wall += t.elapsed().as_secs_f64() * 1e3 / f64::from(N);
        }
    }
    (wall, x.state_words())
}

pub fn run(x: &mut ExplicitBeamsGpu, snap: &GpuSnapshot, t: f64) -> anyhow::Result<()> {
    let classes =
        engine_webgpu::wall_classes(&std::env::var("RUBBLE_WALL_CLASSES").unwrap_or_default());
    let (plain1, words) = untimed(x, snap);
    let (plain2, control) = untimed(x, snap);
    x.restore(snap);
    for _ in 0..3 {
        x.frame(34);
        x.wait();
    }
    let mut rows: Vec<WallRow> = Vec::new();
    let (mut span, mut busy, mut passes, mut empty, mut got) = (0.0, 0.0, 0u32, 0u32, 0u32);
    for _ in 0..N {
        let Some(p) = x.profile_wall(34, &classes) else {
            break;
        };
        got += 1;
        span += p.span_ms;
        busy += p.busy_ms;
        passes += p.passes;
        empty += p.empty;
        for r in p.rows {
            match rows.iter_mut().find(|q| q.class == r.class) {
                Some(q) => {
                    q.ms += r.ms;
                    q.passes += r.passes;
                    q.launches += r.launches;
                    q.empty += r.empty;
                }
                None => rows.push(r),
            }
        }
    }
    let split_words = x.state_words();
    x.restore(snap);
    if got < N {
        println!("   wall split at t {t:.1}: no timestamps, or past 2,048 passes a frame");
        return Ok(());
    }
    let f = f64::from(N);
    let (span, busy) = (span / f, busy / f);
    let sum: f64 = rows.iter().map(|r| r.ms).sum::<f64>() / f;
    let passes = f64::from(passes) / f;
    let cost = passes * WALL_PASS_COST_MS;
    let plain = plain1.min(plain2);
    println!("   wall split at t {t:.1}: GPU ms a frame by class ({N} frames; consecutive launches of a class share a timed pass)");
    println!(
        "     {:<34} {:>9} {:>7} {:>9} {:>6} {:>7}",
        "class", "ms/frame", "passes", "launches", "unstmp", "share"
    );
    for r in &rows {
        let ms = r.ms / f;
        println!(
            "     {:<34} {ms:>9.3} {:>7.1} {:>9.1} {:>6.1} {:>6.1}%",
            r.class,
            f64::from(r.passes) / f,
            f64::from(r.launches) / f,
            f64::from(r.empty) / f,
            100.0 * ms / plain
        );
    }
    println!(
        "     {:<34} {sum:>9.3} {passes:>7.1} {:>9} {:>6.1} {:>6.1}%",
        "= classes' sum",
        "",
        f64::from(empty) / f,
        100.0 * sum / plain
    );
    let label = format!(
        "est. timing cost ({:.0} us a pass)",
        WALL_PASS_COST_MS * 1e3
    );
    println!(
        "     {label:<34} {cost:>9.3} {:>7} {:>9} {:>6} {:>6.1}%",
        "",
        "",
        "",
        100.0 * cost / plain
    );
    let explained = sum - cost;
    println!(
        "     wall split: untimed frame (wall) {plain:.3} ms (runs {plain1:.3}, {plain2:.3}); classes less timing cost {explained:.3}; unexplained {:+.3} ms ({:+.1} %); timed span {span:.3}, busy {busy:.3}",
        plain - explained,
        100.0 * (plain - explained) / plain
    );
    // The end states: the wall split against the untimed run (and the untimed control
    // against it: a nondeterministic setting cannot check).
    let (same, control_same) = (split_words == words, control == words);
    let verdict = match (same, control_same) {
        (true, _) => "bit for bit with the untimed run",
        (false, true) => "DIFFERS from the untimed run (the timed passes changed results)",
        (false, false) => "not checkable: two untimed runs differ (use --bit-exact 1)",
    };
    println!(
        "     wall split: end state after {} frames {verdict}",
        3 + N
    );
    if !same && control_same {
        anyhow::bail!("--ab-wall: the wall split changed the end state");
    }
    Ok(())
}
