//! Continuous contact on CUDA (`docs/continuous-contact-design.md`): the generated sedans
//! head on, a 34-step frame's wall time with and without it, and the CUDA run beside the
//! CPU reference's (CUDA here is not bit exact: its parity is by tolerance, as
//! `explicit_parity.rs`). GPU tests run when `ENGINE_CUDA_DEVICE=1`; without it they skip.

use engine_cuda::CudaExplicitBeams;
use engine_softbody::explicit_beams::ExplicitBeams;
use engine_softbody::explicit_contact::ExplicitBeamsWorld;
use glam::Vec3;

fn gpu() -> bool {
    if std::env::var("ENGINE_CUDA_DEVICE").as_deref() != Ok("1") {
        eprintln!("skipped: set ENGINE_CUDA_DEVICE=1 on an NVIDIA host (built with nvcc)");
        return false;
    }
    assert!(CudaExplicitBeams::available(), "ENGINE_CUDA_DEVICE=1 but no NVIDIA driver/device loaded");
    true
}

/// Two nonadjacent triangles in one vehicle, 10 mm apart with 20 mm of
/// unconstrained travel. All six nodes move, so measure the moving plane.
fn panels() -> ExplicitBeams {
    use engine_softbody::explicit_beams::{ExplicitBeamsSettings, Node, Triangle};
    let mut v = ExplicitBeams::empty(ExplicitBeamsSettings {
        fast_inv_sqrt: false,
        drag: false,
        turbulence: false,
        triangle_throttle: true,
        centred_damping: false,
        centred_objective: false,
    });
    v.ground = -1000.0;
    for (scale, y, speed) in [(0.15, 0.0, 0.0), (0.04, 0.01, -40.0)] {
        let first = v.nodes.len() as u32;
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (0.0, 2.0)] {
            v.nodes.push(Node {
                pos: Vec3::new(x * scale, y, z * scale),
                vel: Vec3::Y * speed,
                force: Vec3::ZERO,
                mass: 1.0,
                friction: 1.0,
                flags: 0,
            });
        }
        v.triangles.push(Triangle { nodes: [first, first + 1, first + 2], wait: 0, idle: 0 });
    }
    v.two_body_contact = true;
    v.dissipative_contact = true;
    v.edge_contact = true;
    v.finish();
    v
}

fn gaps(p: &[Vec3]) -> [f32; 3] {
    let normal = (p[2] - p[0]).cross(p[1] - p[0]).normalize();
    [3, 4, 5].map(|i| (p[i] - p[0]).dot(normal))
}

fn panel_reference(continuous: bool) -> ExplicitBeams {
    let mut w = ExplicitBeamsWorld::new(vec![panels()]);
    if continuous {
        w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
    }
    w.frame(1);
    if let Some(dat) = w.continuous {
        assert_eq!(dat.total.pairs_vt, 3);
        assert_eq!(dat.total.ccd.unresolved, 0);
    }
    w.vehicles.pop().unwrap()
}

/// The six free nodes have unit masses. Gravity acts on both runs. The extra
/// impulse and work therefore come only from the self-contact response.
fn panel_balance(velocities: &[Vec3]) {
    let free = panel_reference(false);
    let mut impulse = Vec3::ZERO;
    let mut work = 0.0;
    for (node, &v) in free.nodes.iter().zip(velocities) {
        impulse += v - node.vel;
        work += 0.5 * (v.length_squared() - node.vel.length_squared());
    }
    eprintln!("solo self-contact work {work} J, net impulse {impulse:?} N s");
    assert!(impulse.length() < 1e-4);
    assert!(work <= 0.0);
}

#[test]
fn continuous_solo_panel_control() {
    let free = panel_reference(false);
    let stopped = panel_reference(true);
    assert!(gaps(&free.positions()).iter().all(|g| *g < 0.0));
    assert!(gaps(&stopped.positions()).iter().all(|g| *g >= 0.0));
    panel_balance(&stopped.nodes.iter().map(|n| n.vel).collect::<Vec<_>>());
}

#[test]
fn continuous_solo_panel_cuda() {
    if !gpu() {
        return;
    }
    use engine_exec::explicit_plan::{continuous, BIND_ACC};
    let mut g = CudaExplicitBeams::new(&[panels()]).unwrap();
    g.set_continuous(true).unwrap();
    g.frame(1).unwrap();
    assert_eq!(g.continuous_schedule(), (true, [1, 1]));
    // The host schedule alone would miss a zero-sized indirect dispatch.
    let acc = g.download_words(BIND_ACC).unwrap();
    let base = g.layout().words[continuous::W_CC + 1] as usize;
    // The speculative pass can stop an approach before the impact phase.
    assert!(acc[base] > 0, "no listed pairs");
    let at = base + continuous::CC_VEH_WORDS;
    let counts = &acc[at..at + 8];
    assert_eq!(counts[0], 0, "overflow {counts:?}");
    assert_eq!(counts[3], 0, "unresolved crossings {counts:?}");
    let p = &g.positions().unwrap()[0];
    assert!(gaps(p).iter().all(|g| *g >= 0.0), "{p:?}");
    let v = &g.velocities().unwrap()[0];
    panel_balance(v);
    let cpu = panel_reference(true);
    for (&a, b) in p.iter().zip(cpu.positions()) {
        assert!(a.distance(b) < 1e-6, "CUDA {a:?} vs CPU {b:?}");
    }
    for (&a, b) in v.iter().zip(&cpu.nodes) {
        assert!(a.distance(b.vel) < 1e-4, "CUDA {a:?} vs CPU {:?}", b.vel);
    }
    g.set_continuous(false).unwrap();
    g.frame(2).unwrap();
    assert_eq!(g.continuous_schedule(), (false, [1, 1]));
    assert!(g.continuous_ran(), "disabling the mode erased an earlier pass");
}

/// The generated sedans head on at 60 km/h each, 25 cm apart (surface and edge contact).
fn sedans_head_on() -> Vec<ExplicitBeams> {
    use engine_softbody_authoring::authoring::rig;
    let built = rig::rig_vehicle("sedan", None, None).expect("rig the generated sedan");
    let files = rig::mod_files(&built);
    let txt: Vec<(String, String)> = files.iter().filter(|(p, _)| p.ends_with(".jbeam")).map(|(p, b)| (p.clone(), String::from_utf8_lossy(b).into_owned())).collect();
    let pc = files.iter().find(|(p, _)| p.ends_with(".pc")).map(|(_, b)| String::from_utf8_lossy(b).into_owned());
    let refs: Vec<(&str, &str)> = txt.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    let d = engine_softbody::jbeam::load_jbeam(&refs, pc.as_deref()).expect("load");
    let settings = engine_softbody_authoring::vehicle_compare::settings();
    let mut turned = d.clone();
    turned.nodes.iter_mut().for_each(|n| n.position = [-n.position[0], n.position[1], -n.position[2]]);
    let ext = |d: &engine_softbody::desc::SoftVehicleDesc, k: usize| d.nodes.iter().map(|n| n.position[k]).fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
    let make = |d: &engine_softbody::desc::SoftVehicleDesc, z: f32, v: f32| {
        let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(d, Vec3::new(0.0, 0.02 - ext(d, 1).0, z), Vec3::Z * v, settings).expect("spawn");
        s.surface_contact = true;
        s.edge_contact = true;
        s.finish();
        s
    };
    let speed = 60.0 / 3.6;
    vec![make(&d, -0.125 - ext(&d, 2).1, speed), make(&turned, 0.125 - ext(&turned, 2).0, -speed)]
}

/// A 34-step frame's wall time (with the positions' readback) through the crash, continuous
/// contact off and on, and the cars' distance from the CPU reference's at the end.
#[test]
fn cuda_continuous_head_on_cost() {
    if !gpu() {
        return;
    }
    let fleet = sedans_head_on();
    for on in [false, true] {
        let mut g = CudaExplicitBeams::new(&fleet).unwrap();
        g.set_vehicle_contact(true);
        g.set_group_split(true);
        g.set_continuous(on).expect("the sedan keeps its clearance");
        let mut w = ExplicitBeamsWorld::new(fleet.clone());
        if on {
            w.continuous = Some(engine_softbody::explicit_contact::Dat::new(0.08, 0.85));
        }
        let mut ms = Vec::new();
        let mut pos = Vec::new();
        for _ in 0..8 {
            let t = std::time::Instant::now();
            g.frame(34).unwrap();
            pos = g.positions().unwrap();
            ms.push((t.elapsed().as_secs_f64() * 1e4).round() / 10.0);
            w.frame(34);
        }
        let d: Vec<f32> = (0..2)
            .map(|k| {
                let c = w.vehicles[k].positions();
                (pos[k].iter().zip(&c).map(|(a, b)| a.distance_squared(*b)).sum::<f32>() / c.len() as f32).sqrt()
            })
            .collect();
        eprintln!("CUDA continuous {on}: ms a frame {ms:?}; rms from the CPU after 0.13 s {d:?} m");
        assert!(pos.iter().flatten().all(|p| p.is_finite()));
    }
}
