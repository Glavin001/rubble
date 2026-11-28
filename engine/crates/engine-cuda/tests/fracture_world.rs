//! The fracture world on CUDA (`CudaFractureWorld`, feature `stress`) from a portable
//! fracture world written on the Mac (stress-rubble `fracture_fixture`): a threshold wall
//! shot breaks bonds and splits bodies, and two replays from the file are bit for bit the
//! same every frame (bond states and bodies). `RUBBLE_FRACTURE_FIXTURE` names the file
//! (default `tests/fixtures/wall_shot_spall.threshold.ffx`, then `engine/out/fracture/`); without it, or without a
//! device, the test returns early. The sanitizer's check of the stage
//! (`run_cuda_tests.sh --sanitize synccheck --filter fracture_world`).
//!
//!   cargo test -p engine-cuda --features stress --test fracture_world
#![cfg(feature = "stress")]

use engine_cuda::fracture_world::{CudaFractureWorld, FractureFixture};
use engine_cuda::CudaSim;
use stress_layout::portable::{fnv1a, Portable, FNV_START};

const FRAMES: u32 = 8;

fn fixture() -> Option<Portable> {
    // The named file, else the copy beside the tests, else the writer's own output.
    let named = std::env::var("RUBBLE_FRACTURE_FIXTURE").ok();
    let dir = env!("CARGO_MANIFEST_DIR");
    let path = named
        .into_iter()
        .chain([
            format!("{dir}/tests/fixtures/wall_shot_spall.threshold.ffx"),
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
