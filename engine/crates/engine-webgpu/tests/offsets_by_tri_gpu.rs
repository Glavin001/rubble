//! A member's contact offsets with each collision triangle's normal computed once
//! (`explicit_plan::PERF_OFFSETS_BY_TRI`, the kernel's contactOffsetsByTri) against each node
//! walking its triangles itself (contactOffsets): two generated sedans with contact offsets
//! head-on at 15 m/s each on the self split, every frame from one saved state with the switch
//! off then on, every state word the same. The crash must make what the offsets feed happen:
//! car-against-car hits (the offsets move the contact triangles), self-collision hits, and
//! the raycast wheels on the ground. docs/measurements/car-step-depth.md §7.

use engine_exec::explicit_plan::PERF_OFFSETS_BY_TRI;
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody_authoring::authoring::{build, style, BuildParams, Resolution};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

fn first_diff(a: &[(&str, Vec<u32>)], b: &[(&str, Vec<u32>)]) -> Option<String> {
    for ((name, x), (_, y)) in a.iter().zip(b) {
        if x.len() != y.len() {
            return Some(format!("{name}: lengths {} and {}", x.len(), y.len()));
        }
        if let Some(i) = x.iter().zip(y).position(|(p, q)| p != q) {
            let count = x.iter().zip(y).filter(|(p, q)| p != q).count();
            return Some(format!(
                "{name}[{i}] ({:#x} vs {:#x}), {count} words differ",
                x[i], y[i]
            ));
        }
    }
    None
}

fn sedan(text: &str, at: Vec3, vel: Vec3) -> ExplicitBeams {
    let settings = ExplicitBeamsSettings {
        drag: false,
        turbulence: false,
        ..Default::default()
    };
    // Raycast wheels (the generated cars' wheels: no tyre nodes, the drive state's rays), so
    // the offsets run beside the wheels' own phases as they do on the pages.
    let (mut s, _) = ExplicitBeams::from_truck_raycast(text, None, at, 0.0, vel, settings).expect("spawn");
    if s.contact_offset.is_empty() {
        s.contact_offset = vec![0.04; s.nodes.len()];
    }
    s.finish();
    s
}

#[test]
fn offsets_by_triangle_is_bit_for_bit_in_a_crash() {
    let text = build(
        &style("sedan").unwrap(),
        &BuildParams {
            resolution: Resolution::Low,
            ..Default::default()
        },
    )
    .unwrap()
    .truck;
    let probe = sedan(&text, Vec3::ZERO, Vec3::ZERO);
    let (lo, hi) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(l, h), n| {
        (l.min(n.pos.z), h.max(n.pos.z))
    });
    let gap = hi - lo + 0.4;
    let fleet = vec![
        sedan(&text, Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 15.0)),
        sedan(&text, Vec3::new(0.0, 0.0, gap), Vec3::new(0.0, 0.0, -15.0)),
    ];
    let wheels = fleet.iter().filter(|v| v.drive.is_some()).count();
    let Ok((_, device, queue)) = default_device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let mut gpu = ExplicitBeamsGpu::new(&device, &queue, &fleet);
    gpu.set_bit_exact(true);
    gpu.set_vehicle_contact(true);
    gpu.set_wide(false);
    gpu.set_group_split(true);
    gpu.set_self_split(true);
    let flags = gpu.perf_flags();
    let (mut grouped, mut vv_hits, mut self_hits) = (0u32, 0u32, 0u32);
    for f in 0..40 {
        gpu.wait();
        let snap = gpu.snapshot();
        gpu.set_perf_flags(flags & !PERF_OFFSETS_BY_TRI);
        assert_eq!(gpu.perf_flags() & PERF_OFFSETS_BY_TRI, 0);
        gpu.frame(34);
        gpu.wait();
        let off = gpu.state_words();
        gpu.restore(&snap);
        gpu.set_perf_flags(flags | PERF_OFFSETS_BY_TRI);
        assert_ne!(
            gpu.perf_flags() & PERF_OFFSETS_BY_TRI,
            0,
            "the switch reaches the parameters"
        );
        gpu.frame(34);
        gpu.wait();
        let on = gpu.state_words();
        if let Some(d) = first_diff(&off, &on) {
            panic!("frame {f}: contact offsets by triangle differ at {d}");
        }
        if let Some(e) = gpu.take_contact_errors().into_iter().next() {
            panic!("frame {f}: {e}");
        }
        grouped += u32::from(!gpu.contact_group_sizes().is_empty());
        vv_hits = vv_hits.max(
            gpu.contact_group_counts()
                .iter()
                .map(|g| g.2.iter().map(|m| m[1]).sum::<u32>())
                .max()
                .unwrap_or(0),
        );
        self_hits += gpu.self_hit_counts().iter().sum::<u32>();
    }
    gpu.set_perf_flags(flags);
    eprintln!(
        "40 frames bit for bit: {grouped} with a group, most car-against-car hits a frame {vv_hits}, \
         self hits at frames' last steps {self_hits}, cars with raycast wheels {wheels}"
    );
    assert!(
        grouped > 5 && vv_hits > 0,
        "the cars met ({grouped} frames, {vv_hits} hits)"
    );
    assert!(self_hits > 0, "self-collision hit");
    assert_eq!(wheels, 2, "both cars have raycast wheels");
}
