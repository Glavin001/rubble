//! Lone vehicles on the solo frame (`set_solo_singletons`, off by default) give the same
//! results bit for bit as contact groups of one: a fleet with a real contact group (two
//! sedans in a rear-end crash) and three sedans parked apart, every node's position and
//! velocity compared after every frame, switch off against switch on.

use engine_metal::MetalExplicitBeams;
use engine_softbody::explicit_beams::{ExplicitBeams, ExplicitBeamsSettings};
use engine_softbody::procedural::{car_truck_bare, CarParams};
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
        // A real group: the rear car runs into the front one.
        at(0.0, zmax - zmin + 0.3, Vec3::ZERO),
        at(0.0, 0.0, v),
        // Lone cars, 8 m apart: groups of one, or solo with the switch.
        at(8.0, 0.0, Vec3::ZERO),
        at(16.0, 0.0, v),
        at(24.0, 0.0, Vec3::ZERO),
    ]
}

#[test]
fn solo_singletons_bit_for_bit() {
    let f = fleet();
    let Ok(mut off) = MetalExplicitBeams::new(&f) else {
        eprintln!("no Metal device: skipped");
        return;
    };
    let mut on = MetalExplicitBeams::new(&f).unwrap();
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
    // The pair really met (a contact group, not five lone cars): the parked front car was
    // pushed forward; the parked lone car did not move.
    let z = |p: &[Vec3]| p.iter().map(|x| x.z).sum::<f32>() / p.len() as f32;
    let p = on.positions();
    let pushed = z(&p[0]) - z(&f[0].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    let still = z(&p[2]) - z(&f[2].nodes.iter().map(|n| n.pos).collect::<Vec<_>>());
    assert!(pushed > 0.05, "the front car moved {pushed} m: no crash");
    assert!(still.abs() < 0.02, "the lone parked car moved {still} m");
}
