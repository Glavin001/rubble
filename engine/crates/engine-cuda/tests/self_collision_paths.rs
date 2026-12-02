//! Self-collision on CUDA's three paths for a big vehicle, frame by frame from one state:
//! the frame kernel (a workgroup a vehicle), the wide passes without the kept pair list (the
//! grid walk every step) and the wide passes with it (`set_wide_list`), every state word
//! the same. The scene is a generated sedan with anti-clip into a wall: its panels meet, so
//! triangles carry the throttle word a hit leaves (-20000) into the next step. Slang's CUDA
//! prelude once read `asint` of such a word as unsigned, so the kept list (and every path
//! that tests `asint(throttle) > 0`) skipped those triangles on CUDA alone while the wide
//! walk tested them (car-step-floor.md §8; `engine_slang_build::cuda_layout::fix_prelude`).
//!
//! Bit for bit across modules needs strict floats: build with `ENGINE_CUDA_FMAD=0` (the
//! test skips otherwise, saying so). GPU tests run when `ENGINE_CUDA_DEVICE=1`.

use engine_cuda::CudaExplicitBeams;
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings, StaticBox};
use glam::Vec3;

fn gpu() -> bool {
    if std::env::var("ENGINE_CUDA_DEVICE").as_deref() != Ok("1") {
        eprintln!("skipped: set ENGINE_CUDA_DEVICE=1 on an NVIDIA host (built with nvcc)");
        return false;
    }
    if option_env!("ENGINE_CUDA_FMAD") != Some("0") {
        eprintln!("skipped: build with ENGINE_CUDA_FMAD=0 (strict floats: the paths run different modules)");
        return false;
    }
    assert!(CudaExplicitBeams::available(), "ENGINE_CUDA_DEVICE=1 but no NVIDIA driver/device loaded");
    true
}

/// The generated sedan (low resolution) at 30 m/s, 6 m from a wall, anti-clip on.
fn sedan_into_wall() -> ExplicitBeams {
    use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
    let truck = build(&style("sedan").unwrap(), &BuildParams { resolution: Resolution::Low, ..Default::default() })
        .unwrap()
        .truck;
    let vel = Vec3::new(0.0, 0.0, 30.0);
    let settings = ExplicitBeamsSettings { triangle_throttle: false, ..Default::default() };
    let mut s = ExplicitBeams::from_truck_config(&truck, None, Vec3::new(20.0, 0.0, -30.0), vel, settings).expect("spawn");
    let low = s.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    for n in &mut s.nodes {
        n.pos.y += 0.02 - low;
    }
    s.roll_tyres(vel);
    let front = s.nodes.iter().map(|n| n.pos.z).fold(f32::MIN, f32::max);
    s.boxes.push(StaticBox::centered(Vec3::new(20.0, 1.0, front + 7.0), Vec3::new(3.0, 2.0, 1.0)));
    s.anti_clip = true;
    s.fixed_contact = true;
    s.finish();
    s
}

fn first_diff(a: &[(&str, Vec<u32>)], b: &[(&str, Vec<u32>)]) -> Option<String> {
    for ((name, x), (_, y)) in a.iter().zip(b) {
        if let Some(i) = x.iter().zip(y).position(|(p, q)| p != q) {
            let count = x.iter().zip(y).filter(|(p, q)| p != q).count();
            return Some(format!("{name}[{i}] ({:#x} vs {:#x}), {count} words differ", x[i], y[i]));
        }
    }
    None
}

/// Triangles whose throttle word is negative (hit at a recent step): the case under test.
fn hit_triangles(words: &[(&str, Vec<u32>)], tris: usize) -> usize {
    let misc = &words.iter().find(|(n, _)| *n == "misc").expect("misc words").1;
    (0..tris).filter(|t| (misc[(1 + t) * 4] as i32) < 0).count()
}

#[test]
fn frame_kernel_and_wide_passes_with_and_without_the_list_agree() {
    if !gpu() {
        return;
    }
    let car = sedan_into_wall();
    let tris = car.triangles.len();
    let mut g = CudaExplicitBeams::new(std::slice::from_ref(&car)).expect("CUDA");
    g.set_vehicle_contact(false);
    let (mut negative_at_start, mut hit_frames) = (0usize, 0u32);
    for f in 0..50u32 {
        let snap = g.snapshot().unwrap();
        let start = g.state_words().unwrap();
        negative_at_start = negative_at_start.max(hit_triangles(&start, tris));
        let mut ends = Vec::new();
        // (The last two: the engine's default schedule since 2026-12-01, self split and the
        // fused aux work on; car-step-floor.md §8.4.)
        for (label, wide, list, on) in [
            ("frame kernel", false, false, false),
            ("wide, no list", true, false, false),
            ("wide, list", true, true, false),
            ("frame kernel, self split", false, false, true),
            ("wide, list, fused", true, true, true),
        ] {
            g.restore(&snap).unwrap();
            assert_eq!(g.set_wide(wide), wide, "{label}: the wide passes not taken");
            g.set_wide_list(list);
            g.set_self_split(on);
            g.set_wide_fused(on);
            g.frame(34).unwrap();
            ends.push((label, g.state_words().unwrap()));
        }
        for (label, w) in &ends[1..] {
            if let Some(d) = first_diff(&ends[0].1, w) {
                panic!("frame {f}: {label} differs from the frame kernel: {d} ({negative_at_start} triangles hit before)");
            }
        }
        hit_frames += u32::from(hit_triangles(&ends[0].1, tris) > 0);
    }
    eprintln!("50 frames bit for bit on the five paths; frames ending with self hits {hit_frames}, most triangles hit at a frame's start {negative_at_start}");
    assert!(hit_frames > 0 && negative_at_start > 0, "the panels never met: the case is not tested");
}
