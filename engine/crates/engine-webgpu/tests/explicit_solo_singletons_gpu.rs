//! Lone vehicles on the solo frame (`set_solo_singletons`, off by default) give the same
//! results bit for bit as contact groups of one on the wgpu host's unsplit contact path:
//! a fleet with a real contact group (two sedans in a rear-end crash) and three sedans
//! parked apart, every node's position and velocity compared after every frame.

use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody::procedural::{car_truck_bare, CarParams};
use engine_webgpu::{default_device, ExplicitBeamsGpu};
use glam::Vec3;

fn settings() -> ExplicitBeamsSettings {
    ExplicitBeamsSettings {
        turbulence: false,
        ..Default::default()
    }
}

fn fleet() -> Vec<ExplicitBeams> {
    let text = car_truck_bare(&CarParams {
        minimass: 10.0,
        ..CarParams::sedan()
    });
    let probe = ExplicitBeams::from_truck(&text, Vec3::ZERO, Vec3::ZERO, settings()).unwrap();
    let low = probe.nodes.iter().map(|n| n.pos.y).fold(f32::MAX, f32::min);
    let (zmin, zmax) = probe.nodes.iter().fold((f32::MAX, f32::MIN), |(a, b), n| {
        (a.min(n.pos.z), b.max(n.pos.z))
    });
    let at = |x: f32, z: f32, v: Vec3| {
        let mut s =
            ExplicitBeams::from_truck(&text, Vec3::new(x, 0.01 - low, z), v, settings()).unwrap();
        s.roll_tyres(v);
        s
    };
    let v = Vec3::new(0.0, 0.0, 10.0);
    vec![
        at(0.0, zmax - zmin + 0.3, Vec3::ZERO),
        at(0.0, 0.0, v),
        at(8.0, 0.0, Vec3::ZERO),
        at(16.0, 0.0, v),
        at(24.0, 0.0, Vec3::ZERO),
    ]
}

#[test]
fn solo_singletons_bit_for_bit_on_wgpu() {
    let f = fleet();
    let Ok((_, device, queue)) = default_device() else {
        eprintln!("no GPU: skipped");
        return;
    };
    let mut off = ExplicitBeamsGpu::new(&device, &queue, &f);
    let mut on = ExplicitBeamsGpu::new(&device, &queue, &f);
    off.set_solo_singletons(false);
    on.set_solo_singletons(true);
    let bits = |a: Vec3| a.to_array().map(f32::to_bits);
    for frame in 0..90 {
        off.frame(34);
        on.frame(34);
        off.wait();
        on.wait();
        let (pa, va) = (off.positions(), off.velocities());
        let (pb, vb) = (on.positions(), on.velocities());
        for v in 0..f.len() {
            let bad = (0..pa[v].len())
                .filter(|&i| bits(pa[v][i]) != bits(pb[v][i]) || bits(va[v][i]) != bits(vb[v][i]))
                .count();
            assert_eq!(bad, 0, "frame {frame}, vehicle {v}: {bad} nodes differ");
        }
    }
    let z = |p: &[Vec3]| p.iter().map(|x| x.z).sum::<f32>() / p.len() as f32;
    let p = on.positions();
    let pushed = z(&p[0]) - z(&f[0].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    let still = z(&p[2]) - z(&f[2].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    assert!(pushed > 0.05, "the front car moved {pushed} m: no crash");
    assert!(still.abs() < 0.02, "the lone parked car moved {still} m");
}
