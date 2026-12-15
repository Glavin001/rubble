//! Generated slack channel tie and buckling strip. Exercise the lab's JBeam loader and the
//! explicit raycast spawn, including a link with passive patch supports.
use engine_softbody::{
    explicit_beams::{ExplicitBeams, ExplicitKind},
    jbeam::load_jbeam,
    BeamKind, SoftVehicleDesc,
};
use glam::Vec3;
use serde_json::{json, Value};

const CHORD: f32 = 0.125;
const DEVELOPED: f32 = 0.15625;
const YIELD: f32 = 64.;
const K: f32 = 8192.;

fn row() -> Value {
    json!({
        "beamType":"|NORMAL", "rubbleTensionOnly":true,
        "beamSpring":K, "beamDamp":0., "beamDeform":YIELD, "beamStrength":"FLT_MAX",
        "beamPrecompression":DEVELOPED/CHORD,
        "deformLimitExpansion":0.05, "rubbleBreakAtExpansion":true
    })
}

fn read(options: Value) -> Result<SoftVehicleDesc, String> {
    channel(json!([["id1:", "id2:"], ["near", "far", options]]))
}

fn channel(beams: Value) -> Result<SoftVehicleDesc, String> {
    let generated = json!({"channel":{
        "slotType":"main",
        "nodes":[["id","posX","posY","posZ"], {"nodeWeight":2},
                 ["near",0.,0.,0.],["far",CHORD,0.,0.]],
        "beams":beams
    }});
    load_jbeam(&[("channel.jbeam", &generated.to_string())], None)
}

fn spawn(desc: &SoftVehicleDesc) -> ExplicitBeams {
    assert_eq!(desc.beams.len(), 1);
    ExplicitBeams::from_desc_jbeam_raycast(desc, Vec3::ZERO, Vec3::ZERO, Default::default())
        .unwrap()
        .0
}

// Prescribed displacement. Sample exactly the production beam pass, so
// rupture and passive extensions run their normal force and break tests.
fn pull(s: &mut ExplicitBeams, distance: f32, speed: f32) -> f32 {
    let a = s.beams[0].a as usize;
    let b = s.beams[0].b as usize;
    s.nodes[a].force = Vec3::ZERO;
    s.nodes[b].force = Vec3::ZERO;
    s.nodes[b].pos = s.nodes[a].pos + distance * Vec3::X;
    s.nodes[b].vel = speed * Vec3::X;
    s.step_rest();
    assert_eq!(s.nodes[a].force, -s.nodes[b].force);
    s.nodes[a].force.x
}

#[test]
fn generated_tie_only_loads_after_take_up_and_tears_after_permanent_set() {
    for passive in [false, true] {
        let mut props = row();
        if passive {
            props["breakGroup"] = json!(["hem", "mount", "rear", "outer"]);
            props["breakGroupType"] = json!(1);
        }
        let desc = read(props).unwrap();
        assert_eq!(desc.beams[0].kind, BeamKind::Rope);
        let mut s = spawn(&desc);
        assert_eq!(s.beams[0].kind, ExplicitKind::JbeamRope);
        assert_eq!(s.beams[0].rest0, DEVELOPED);
        assert_eq!(s.beams[0].long_bound, -(DEVELOPED * 1.05));
        assert_eq!(!s.beam_ext.is_empty(), passive);
        assert!(s.beams[0].strength.is_infinite());
        for (gap, v) in [(CHORD, 0.), (0.04, -20.), (0.08, 35.), (DEVELOPED, 23.)] {
            assert_eq!(pull(&mut s, gap, v), 0.);
            assert_eq!(s.beams[0].rest, DEVELOPED);
            assert!(!s.beams[0].broken);
        }
        let elastic = YIELD / K;
        assert!(pull(&mut s, DEVELOPED + 0.5 * elastic, 0.) > 0.);
        assert_eq!(s.beams[0].force, -YIELD * 0.5);
        assert_eq!(s.beams[0].rest, DEVELOPED);
        // 1.5 proof extensions leave half a proof extension as permanent set.
        assert!(pull(&mut s, DEVELOPED + 1.5 * elastic, 0.) > 0.);
        let extended = DEVELOPED + 0.5 * elastic;
        assert_eq!(s.beams[0].rest, extended);
        assert!(!s.beams[0].broken);
        assert_eq!(pull(&mut s, DEVELOPED, -10.), 0.);
        assert_eq!(s.beams[0].rest, extended);
        assert!(pull(&mut s, extended + 0.5 * elastic, 0.) > 0.);
        assert_eq!(s.beams[0].force, -YIELD * 0.5);
        assert_eq!(pull(&mut s, DEVELOPED + 3. * elastic, 0.), 0.);
        assert!(s.beams[0].broken);
        assert!(s.groups_now.is_empty());
        assert_eq!(pull(&mut s, DEVELOPED + 4. * elastic, 0.), 0.);
    }
}

#[test]
fn metre_range_uses_the_serialized_chord_and_overrides_the_scale() {
    let mut opts = row();
    let developed = 0.1376432_f32;
    opts["precompressionRange"] = json!(developed - CHORD);
    let desc = read(opts).unwrap();
    let mut s = spawn(&desc);
    assert_eq!(s.beams[0].rest, developed);
    assert_eq!(pull(&mut s, developed - 0.00001, 5.), 0.);
    assert!(pull(&mut s, developed + 0.00001, 5.) > 0.);
}

#[test]
fn non_opted_in_precompressed_normal_still_pushes() {
    for explicit_off in [false, true] {
        let mut opts = row();
        if explicit_off {
            opts["rubbleTensionOnly"] = json!(false);
        } else {
            opts.as_object_mut().unwrap().remove("rubbleTensionOnly");
        }
        let d = read(opts).unwrap();
        assert_eq!(d.beams[0].kind, BeamKind::Normal);
        let mut s = spawn(&d);
        assert_eq!(s.beams[0].kind, ExplicitKind::JbeamPlain);
        assert!(pull(&mut s, CHORD, 0.) < 0.);
    }
}

#[test]
fn incompatible_modes_fail_at_import() {
    for (key, value) in [
        ("beamDamp", json!(1.)),
        ("beamSpring", json!(0.)),
        ("beamType", json!("|SUPPORT")),
        ("beamType", json!("|ANISOTROPIC")),
        ("beamPrecompressionTime", json!(0.2)),
        ("beamPrecompression", json!(0.9)),
        ("precompressionRange", json!(-0.01)),
        ("rubbleTensionOnly", json!(1)),
        ("rubbleCrushPlateau", json!(10.)),
    ] {
        let mut opts = row();
        opts.as_object_mut()
            .unwrap()
            .remove("rubbleBreakAtExpansion");
        opts[key] = value;
        let err = read(opts).unwrap_err();
        assert!(err.contains("rubbleTensionOnly"), "{key}: {err}");
    }
}

#[test]
fn slack_tie_does_not_replace_a_normal_link_on_the_same_chord() {
    let d = channel(json!([
        ["id1:","id2:"],
        ["near","far",{"beamType":"|NORMAL","beamSpring":K,"beamDamp":0.}],
        ["far","near",row()]
    ]))
    .unwrap();
    assert_eq!(d.beams.len(), 2);
    assert_eq!(d.beams[0].kind, BeamKind::Normal);
    assert_eq!(d.beams[1].kind, BeamKind::Rope);
    let mut s =
        ExplicitBeams::from_desc_jbeam_raycast(&d, Vec3::ZERO, Vec3::ZERO, Default::default())
            .unwrap()
            .0;
    assert!(pull(&mut s, CHORD + 1. / 256., 0.) > 0.);
    assert_eq!(s.beams[0].force, -32.);
    assert_eq!(s.beams[1].force, 0.);
    assert_eq!(s.beams[1].rest, DEVELOPED);
}

fn strip() -> Value {
    json!({
        "beamType":"|NORMAL","beamSpring":65536., "beamDamp":0.,
        "beamDeform":419., "rubbleTensionYield":2233., "beamStrength":"FLT_MAX",
        "deformLimitExpansion":0.125, "rubbleBreakAtExpansion":true
    })
}

#[test]
fn split_yield_survives_spawn_reversal_and_plastic_tear() {
    for passive in [false, true] {
        let mut opts = strip();
        if passive {
            opts["breakGroup"] = json!(["hem", "mount", "rear", "outer"]);
            opts["breakGroupType"] = json!(1);
        }
        let d = read(opts.clone()).unwrap();
        let jb = d.beams[0].jbeam.unwrap();
        assert_eq!(jb.tension_yield, Some(2233.));
        assert!(jb.crush.is_none());
        // Descriptor JSON intentionally maps infinity to f32::MAX.
        let encoded = spawn(&serde_json::from_str(&d.to_json()).unwrap());
        assert_eq!((encoded.beams[0].tc, encoded.beams[0].tt), (419., 2233.));
        let mut s = spawn(&d);
        assert_eq!(!s.beam_ext.is_empty(), passive);
        assert_eq!(s.beams[0].kind, ExplicitKind::JbeamPlain);
        assert_eq!(
            (s.beams[0].tc, s.beams[0].tt, s.beams[0].gate),
            (419., 2233., 419.)
        );

        // Independent oracle: the existing post-spawn setter on a plain beam.
        opts.as_object_mut().unwrap().remove("rubbleTensionYield");
        let d = read(opts).unwrap();
        assert!(!d.to_json().contains("tension_yield"));
        let mut oracle = spawn(&d);
        assert_eq!(oracle.beams[0].tt, 419.);
        oracle.set_tension_yield(&[(0, 1, 2233.)]).unwrap();
        let sample = |s: &mut ExplicitBeams, oracle: &mut ExplicitBeams, gap| {
            assert_eq!(pull(s, gap, 0.), pull(oracle, gap, 0.));
            assert_eq!(s.beams, oracle.beams);
        };
        let k = s.beams[0].k;
        // Same load magnitude in each direction. Only compression yields.
        sample(&mut s, &mut oracle, CHORD + 931. / k);
        assert_eq!(s.beams[0].rest, CHORD);
        sample(&mut s, &mut oracle, CHORD - 931. / k);
        let shortened = CHORD - 512. / k;
        let tc = s.beams[0].tc;
        assert!(tc > 419.);
        assert_eq!(s.beams[0].rest, shortened);
        assert_eq!(s.beams[0].tt, 2233.);
        sample(&mut s, &mut oracle, shortened + 2233. / k);
        assert_eq!(s.beams[0].rest, shortened);
        // The tear limit measures permanent extension from the original
        // length. Reaching it survives, the next plastic increment tears.
        let limit = CHORD * 1.125;
        sample(&mut s, &mut oracle, limit + 2233. / k);
        assert_eq!(s.beams[0].rest, limit);
        assert_eq!(s.beams[0].tc, tc);
        let tt = s.beams[0].tt;
        assert!(tt > 2233.);
        assert!(!s.beams[0].broken);
        sample(&mut s, &mut oracle, limit + (tt + 1.) / k);
        assert!(s.beams[0].broken);
    }
}

#[test]
fn lower_tensile_yield_or_strength_opens_the_gate_first() {
    for strength in [100.0_f32, 500.] {
        let mut opts = strip();
        opts["rubbleTensionYield"] = json!(128.);
        opts["beamStrength"] = json!(strength);
        let mut s = spawn(&read(opts).unwrap());
        assert_eq!(s.beams[0].gate, strength.min(128.));
        pull(&mut s, CHORD + 192. / 65536., 0.);
        assert_eq!(s.beams[0].broken, strength < 128.);
        if strength > 128. {
            assert_eq!(s.beams[0].rest, CHORD + 64. / 65536.);
        }
    }
}

#[test]
fn split_yield_rejects_invalid_inputs_and_preserves_existing_crush_mode() {
    for (key, value) in [
        ("rubbleTensionYield", json!(-1.)),
        ("rubbleTensionYield", json!(0.)),
        ("rubbleTensionYield", json!(1e50)),
        ("rubbleTensionYield", json!("FLT_MAX")),
        ("beamType", json!("|SUPPORT")),
        ("beamType", json!("|LBEAM")),
        ("beamType", json!("|BOUNDED")),
        ("beamSpring", json!(0.)),
        ("rubbleTensionOnly", json!(true)),
        ("rubbleCrushPlateau", json!(false)),
    ] {
        let mut opts = strip();
        opts[key] = value;
        let err = read(opts).unwrap_err();
        assert!(err.contains("rubbleTensionYield"), "{key}: {err}");
    }
    for tension in [0., 2233.] {
        let mut opts = strip();
        opts["rubbleBreakAtExpansion"] = json!(false);
        opts["rubbleCrushPlateau"] = json!(419.);
        opts["rubbleTensionYield"] = json!(tension);
        let d = read(opts).unwrap();
        let jb = d.beams[0].jbeam.unwrap();
        assert_eq!(jb.tension_yield, None);
        assert_eq!(jb.crush.unwrap().tension, tension);
        let s = spawn(&d);
        assert_eq!(s.beams[0].tt, if tension == 0. { 419. } else { tension });
    }
}
