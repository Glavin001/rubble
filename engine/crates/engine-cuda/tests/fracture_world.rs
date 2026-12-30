//! The fracture world on CUDA (`CudaFractureWorld`, feature `stress`) from a portable
//! fracture world written on the Mac (stress-rubble `fracture_fixture`): a threshold wall
//! shot breaks bonds and splits bodies, and two replays from the file are bit for bit the
//! same every frame (bond states and bodies). `RUBBLE_FRACTURE_FIXTURE` names the file
//! (default `tests/fixtures/wall_shot_spall.threshold.ffx`, then `engine/out/fracture/`;
//! `RUBBLE_FRACTURE_FIXTURES` the folder); without it, or without a
//! device, the test returns early. The sanitizer's check of the stage
//! (`run_cuda_tests.sh --sanitize synccheck --filter fracture_world`).
//!
//! The coverage fixtures beside it (tests/fixtures; engine/tools/destruction-matrix/make.sh
//! writes them) take the paths the wall shot does not: `wall_shot_gated.threshold` frames
//! behind the quiet gate (the merge placed by the frame's list, frames the gate skips, then
//! the strike), `house_breaks.threshold` the host's breaks in gated frames,
//! `crush_wall.threshold` chunk crushing and its events read back through the status ring.
//! Each replays twice, bit for bit, and takes its path. The fixtures go stale when the
//! fracture's, the ingest's or the rigid step's buffer layouts change: regenerate them on
//! the Mac with `engine/tools/destruction-matrix/make.sh ROW` (from engine/; the GPU lock).
//!
//!   cargo test -p engine-cuda --features stress --test fracture_world
#![cfg(feature = "stress")]

use engine_cuda::fracture_world::{CudaFractureWorld, FractureFixture};
use engine_cuda::CudaSim;
use stress_layout::portable::{fnv1a, Portable, FNV_START};

const FRAMES: u32 = 8;

/// The fixtures beside the tests: at the build's path, else beside the working directory
/// (a binary run elsewhere, as on Modal, from the crate's directory with the fixtures
/// shipped there).
fn fixtures_dir() -> String {
    let built = format!("{}/tests/fixtures", env!("CARGO_MANIFEST_DIR"));
    std::env::var("RUBBLE_FRACTURE_FIXTURES").unwrap_or_else(|_| {
        if std::path::Path::new(&built).is_dir() {
            built
        } else {
            "tests/fixtures".into()
        }
    })
}

fn fixture() -> Option<Portable> {
    // The named file, else the copy beside the tests, else the writer's own output.
    let named = std::env::var("RUBBLE_FRACTURE_FIXTURE").ok();
    let dir = env!("CARGO_MANIFEST_DIR");
    let path = named
        .into_iter()
        .chain([
            format!("{}/wall_shot_spall.threshold.ffx", fixtures_dir()),
            format!("{dir}/../../out/fracture/wall_shot_spall.threshold.ffx"),
        ])
        .find(|p| std::path::Path::new(p).exists())?;
    let bytes = std::fs::read(&path).ok()?;
    Some(Portable::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}")))
}

/// Per frame: (bonds broken, pieces, the alive words' hash, the bodies' hash).
fn replay(p: &Portable) -> Vec<(u32, u32, u64, u64)> {
    let mut w = CudaFractureWorld::from_portable(p).expect("the world");
    (0..FRAMES)
        .map(|k| {
            w.step_frame().unwrap_or_else(|e| panic!("frame {k}: {e}"));
            w.wait().unwrap_or_else(|e| panic!("frame {k}: {e}"));
            let c = w.fracture.counters().expect("the counters");
            assert_eq!(c.error, 0, "frame {k}: fracture error bits");
            let alive = fnv1a(FNV_START, &w.fracture.alive_words().expect("alive"));
            let bodies: Vec<u32> = bytemuck::cast_slice(&w.sim.download_bodies()).to_vec();
            (c.broken, c.pieces, alive, fnv1a(FNV_START, &bodies))
        })
        .collect()
}

#[test]
fn a_wall_shot_breaks_and_repeats_bit_for_bit() {
    let Some(p) = fixture() else {
        eprintln!("no portable fracture world (RUBBLE_FRACTURE_FIXTURE): skipped");
        return;
    };
    // The file itself, on any machine.
    let (banks, _) = FractureFixture::read(&p)
        .expect("the fixture")
        .check()
        .expect("every bank");
    assert!(banks > 0);
    if !CudaSim::available() {
        eprintln!("no CUDA device or no device code: skipped");
        return;
    }
    let a = replay(&p);
    let last = a.last().expect("frames");
    assert!(
        last.0 > 0 && last.1 > 0,
        "the shot broke {} bonds into {} pieces",
        last.0,
        last.1
    );
    let b = replay(&p);
    if let Some(k) = (0..a.len()).find(|&k| a[k] != b[k]) {
        panic!(
            "the replays differ first at frame {k}: {:?} against {:?}",
            a[k], b[k]
        );
    }
}

/// Per frame: (bonds broken, chunks crushed, crush events read back, quiet, the alive
/// words' hash, the bodies' hash, the events' hash).
type Frame = (u32, u32, usize, bool, u64, u64, u64);

fn replay_frames(p: &Portable, frames: u32) -> Vec<Frame> {
    let mut w = CudaFractureWorld::from_portable(p).expect("the world");
    (0..frames)
        .map(|k| {
            w.step_frame().unwrap_or_else(|e| panic!("frame {k}: {e}"));
            w.wait().unwrap_or_else(|e| panic!("frame {k}: {e}"));
            let c = w.fracture.counters().expect("the counters");
            assert_eq!(c.error, 0, "frame {k}: fracture error bits");
            let alive = fnv1a(FNV_START, &w.fracture.alive_words().expect("alive"));
            let bodies: Vec<u32> = bytemuck::cast_slice(&w.sim.download_bodies()).to_vec();
            let events = w.take_crush_events();
            let n = events.iter().map(|e| e.1.len() / 24).sum();
            let eh = events.iter().fold(FNV_START, |h, e| fnv1a(h, &e.1));
            let quiet = w.fracture.quiet_skipped().expect("the gate's word");
            (
                c.broken,
                c.crushed,
                n,
                quiet,
                alive,
                fnv1a(FNV_START, &bodies),
                eh,
            )
        })
        .collect()
}

#[test]
fn the_coverage_fixtures_take_their_paths_and_repeat_bit_for_bit() {
    let dir = fixtures_dir();
    let mut ran = 0;
    for (name, frames) in [
        ("wall_shot_gated.threshold", 10),
        ("house_breaks.threshold", 12),
        ("crush_wall.threshold", 8),
        // When present (make.sh writes them; not committed): the other profiles' wall
        // shot, so a sanitizer run covers the load path's, the analytic strike's and the
        // stress solver's kernels too.
        ("wall_shot_spall.load_path", 4),
        ("wall_shot_spall.impact_local", 4),
        ("wall_shot_spall.blast_gpu", 4),
    ] {
        let path = format!("{dir}/{name}.ffx");
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("{path}: absent, skipped");
            continue;
        };
        let p = Portable::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
        FractureFixture::read(&p)
            .expect("the fixture")
            .check()
            .expect("every bank");
        if !CudaSim::available() {
            eprintln!("no CUDA device or no device code: skipped");
            return;
        }
        let a = replay_frames(&p, frames);
        let b = replay_frames(&p, frames);
        if let Some(k) = (0..a.len()).find(|&k| a[k] != b[k]) {
            panic!(
                "{name}: the replays differ first at frame {k}: {:?} against {:?}",
                a[k], b[k]
            );
        }
        let last = a.last().expect("frames");
        match name {
            "wall_shot_gated.threshold" => {
                assert!(
                    a.iter().any(|f| f.3),
                    "{name}: the quiet gate skipped no frame"
                );
                assert!(last.0 > 0, "{name}: the shot broke nothing");
            }
            "house_breaks.threshold" => {
                assert_eq!(a[9].0, 0, "{name}: bonds broke before the host's breaks");
                assert_eq!(a[10].0, 40, "{name}: the host's 40 breaks at frame 10");
            }
            "crush_wall.threshold" => {
                assert!(last.1 > 0, "{name}: no chunk crushed");
                assert_eq!(
                    a.iter().map(|f| f.2).sum::<usize>() as u32,
                    last.1,
                    "{name}: every crush's event read back"
                );
            }
            _ => assert!(last.0 > 0, "{name}: the shot broke nothing"),
        }
        eprintln!("{name}: {frames} frames, last {last:?}");
        ran += 1;
    }
    eprintln!("{ran} coverage fixtures replayed");
}

/// A ball through one wall, then in the next step through a second one (`wall_row2_ball`, the
/// strike window): what each hit leaves of its speed and breaks, as wgpu worked it out from the
/// same file (`fracture_fixture --window`'s trace), and bit for bit in three replays. How far a
/// device's rounding may move the answer is the scene's own spread on wgpu: nine runs, the ball
/// moved by 0 and by 1, 2, 3 and 5 micrometres each way (`--nudge`), then half their width more
/// on either side. (The reference's own answer is held in stress-rubble's `strike_window_gpu`
/// and engine-world's `strike_through`.)
///
/// Slang's CUDA lost records in the window's sort (engine-slang-build
/// `deferred_load_hazards`): the ball left the second wall at 26.98 m/s.
#[test]
fn a_ball_goes_through_two_walls_as_on_wgpu() {
    // Per frame, the least and most of those nine: joints broken in all, the ball's speed after
    // the hit (m/s).
    const WGPU: [([f32; 2], [f32; 2]); 4] = [
        ([0.0, 0.0], [40.0, 40.0]),
        ([333.0, 343.0], [33.0493, 33.0761]),
        ([680.0, 745.0], [20.7142, 23.2888]),
        ([692.0, 763.0], [20.6383, 23.1432]),
    ];
    let within = |x: f32, [least, most]: [f32; 2]| (x - 0.5 * (least + most)).abs() <= most - least;
    let path = format!("{}/wall_row2_ball.window.ffx", fixtures_dir());
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let p = Portable::from_bytes(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    FractureFixture::read(&p)
        .expect("the fixture")
        .check()
        .expect("every bank");
    if !CudaSim::available() {
        eprintln!("no CUDA device or no device code: skipped");
        return;
    }
    let replay = || -> Vec<(u32, f32, u64, u64)> {
        let mut w = CudaFractureWorld::from_portable(&p).expect("the world");
        let mut speed = WGPU[0].1[0];
        (0..WGPU.len())
            .map(|k| {
                w.step_frame().unwrap_or_else(|e| panic!("frame {k}: {e}"));
                let c = w.fracture.counters().expect("the counters");
                assert_eq!(c.error, 0, "frame {k}: fracture error bits");
                let hit = w.fracture.strike_window().expect("the window");
                let struck = hit.expect("the strike window is on");
                if let Some(ball) = struck.strikers.first() {
                    assert!((ball.before[1] - speed).abs() < 1e-3, "frame {k}: the ball came at {:?}, the last hit left it at {speed}", ball.before);
                    speed = ball.after[1];
                }
                let alive = fnv1a(FNV_START, &w.fracture.alive_words().expect("alive"));
                let bodies: Vec<u32> = bytemuck::cast_slice(&w.sim.download_bodies()).to_vec();
                (c.broken, speed, alive, fnv1a(FNV_START, &bodies))
            })
            .collect()
    };
    let a = replay();
    for (k, (got, want)) in a.iter().zip(WGPU).enumerate() {
        eprintln!("frame {k}: {} joints broken, the ball at {:.4} m/s (wgpu {:?} and {:?})", got.0, got.1, want.0, want.1);
        assert!(within(got.1, want.1), "frame {k}: the ball at {} m/s, on wgpu {:?}", got.1, want.1);
        assert!(within(got.0 as f32, want.0), "frame {k}: {} joints, on wgpu {:?}", got.0, want.0);
    }
    for again in 0..2 {
        let b = replay();
        if let Some(k) = (0..a.len()).find(|&k| a[k] != b[k]) {
            panic!("replay {again} differs first at frame {k}: {:?} against {:?}", a[k], b[k]);
        }
    }
}
