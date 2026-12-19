//! Three free masses. A break changes the number and frequencies of the
//! modes. Predict each observation directly, without advancing a second sim.
use super::*;
use serde_json::{json, Value};

const N: usize = 160;
const K: f64 = 2000.; // k/m in s^-2
const REST: f64 = 0.25;
const STROKE: f64 = 0.03; // 60 N / 2000 N/m

// Under 0.5 m per coordinate for 160 steps. Budget one f32 epsilon at
// 1 m per step, and the same displacement at the fastest modal frequency
// for velocity. Also check that this budget cannot change the break step.
const DX: f64 = N as f64 * f32::EPSILON as f64;
const DV: f64 = DX * 78.; // ceil(sqrt(3K))
const HELD: &str = "Chain · held";
const SNAP: &str = "Chain · released";

fn angle(lambda: f64) -> f64 {
    (1. - lambda * H * H / 2.).acos()
}

// Modes [1,1,1], [-1,0,1], [-1,2,-1]. Project initial velocity
// [-u,0,0] onto each, then use the discrete sine response to unit speed.
fn intact(u: f64, i: usize) -> [f64; 3] {
    let wave = |lambda| {
        let t = angle(lambda);
        H * (i as f64 * t).sin() / t.sin()
    };
    let c = -u * H * i as f64 / 3.;
    let q = u * wave(K) / 2.;
    let p = u * wave(3. * K) / 6.;
    [c - q - p, c + 2. * p, c + q - p]
}

fn release(u: f64) -> Option<usize> {
    for i in 1..=N {
        let [a, b, _] = intact(u, i);
        assert!((b - a - STROKE).abs() > 2. * DX, "ambiguous release");
        if b - a > STROKE {
            return Some(i);
        }
    }
    None
}

// Check the sampled event against continuous mechanics as well. For the
// overloads both sines are still increasing at the end of the bracket.
// The gentle launch cannot reach threshold even if both peaks coincide.
fn continuous_bracket(u: f64, event: Option<usize>) {
    let w = K.sqrt();
    let z = (3. * K).sqrt();
    let stretch = |t: f64| u / 2. * ((w * t).sin() / w + (z * t).sin() / z);
    if let Some(i) = event {
        let t = i as f64 * 0.0005;
        assert!(z * t < PI / 2.);
        assert!(stretch(t - 0.0005) < STROKE && stretch(t) > STROKE);
    } else {
        assert!(u / 2. * (1. / w + 1. / z) < STROKE);
    }
}

fn displacement(u: f64, j: Option<usize>, i: usize) -> [f64; 3] {
    let Some(j) = j.filter(|&j| j < i) else {
        return intact(u, i);
    };
    // After release the left mass and the centre of the remaining pair
    // coast. Relative stretch oscillates at the reduced mass m/2.
    let a = intact(u, j);
    let b = intact(u, j - 1);
    let d = (i - j) as f64;
    let coast = |l: usize| a[l] + d * (a[l] - b[l]);
    let mid = (coast(1) + coast(2)) / 2.;
    let t = angle(2. * K);
    let r = a[2] - a[1];
    let s = (r * t.cos() - (b[2] - b[1])) / t.sin();
    let stretch = r * (d * t).cos() + s * (d * t).sin();
    [coast(0), mid - stretch / 2., mid + stretch / 2.]
}

struct Sample {
    x: [Vec3; 3],
    v: [Vec3; 3],
    links: [(bool, f32); 2],
}

fn trace(make: Maker, u: f32, mass: f32, axis: Vec3, reverse: bool) -> Vec<Sample> {
    let mut nodes = [-0.25, 0., 0.25].map(|s| node(axis * s, mass, 0));
    nodes[0].vel = -axis * u;
    let mut links = vec![
        jplain(0, 1, 2000. * mass, 0., 0.25, f32::INFINITY, 60. * mass),
        jplain(1, 2, 2000. * mass, 0., 0.25, f32::INFINITY, f32::INFINITY),
    ];
    if reverse {
        links.reverse();
    }
    let mut sim = make(system(nodes.to_vec(), links)).expect("requested simulator unavailable");
    (0..=N)
        .map(|i| {
            if i > 0 {
                sim.steps(1);
            }
            sim.check_status();
            let mut links = sim.beams();
            if reverse {
                links.reverse();
            }
            Sample {
                x: sim.pos().try_into().unwrap(),
                v: sim.vel().try_into().unwrap(),
                links: links.try_into().unwrap(),
            }
        })
        .collect()
}

fn checks(samples: &[Sample], u: f64, axis: Vec3) -> Value {
    use super::lab::band;
    assert_eq!(STEP, 0.0005);
    assert_eq!(samples.len(), N + 1);
    let j = release(u);
    continuous_bracket(u, j);
    let mut errors = 0;
    let (mut dx, mut dv, mut momentum) = (0_f64, 0_f64, 0_f64);
    let mut prev = [0.; 3];
    for (i, f) in samples.iter().enumerate() {
        let a = displacement(u, j, i);
        let mut sum = u;
        for l in 0..3 {
            assert!(f.x[l].is_finite() && f.v[l].is_finite());
            let v = if i == 0 {
                [-u, 0., 0.][l]
            } else {
                (a[l] - prev[l]) / H
            };
            // Uniform free fall cancels. Check axial motion, transverse
            // drift and differential vertical motion for every mass.
            let x_err = f.x[l].as_dvec3()
                - DVec3::Y * f.x[0].y as f64
                - axis.as_dvec3() * ((l as f64 - 1.) * REST + a[l]);
            let v_err = f.v[l].as_dvec3() - DVec3::Y * f.v[0].y as f64 - axis.as_dvec3() * v;
            dx = dx.max(x_err.length());
            dv = dv.max(v_err.length());
            sum += f.v[l].dot(axis) as f64;
        }
        prev = a;
        momentum = momentum.max(sum.abs());
        errors += usize::from(f.links != [(j.is_some_and(|k| i >= k), 0.25), (false, 0.25)]);
    }
    // Summed velocity should be constant. Allow one rounding at 4 m/s
    // for each of three additions per step over the entire experiment.
    json!([
        band(
            "Wrong link states or lengths",
            errors as f64,
            0.,
            0.,
            "steps"
        ),
        band("Largest position error", dx * 1000., 0., DX * 1000., "mm"),
        band("Largest velocity error", dv * 1000., 0., DV * 1000., "mm/s"),
        band(
            "Momentum drift per unit mass",
            momentum,
            0.,
            12. * DX,
            "m/s"
        )
    ])
}

/// Power-of-two scaling preserves the floating-point arithmetic here.
/// Direction, link order and launch speed vary independently of the rating.
pub fn variations(make: Maker) {
    for (u, expected) in [(0.5, None), (2.5, Some(28)), (3., Some(22))] {
        assert_eq!(release(u), expected);
        for (axis, reverse) in [
            (Vec3::X, false),
            (Vec3::X, true),
            (-Vec3::Z, false),
            (-Vec3::Z, true),
        ] {
            let a = trace(make, u as f32, 1., axis, reverse);
            let b = trace(make, u as f32, 2., axis, reverse);
            let grades = checks(&a, u, axis);
            println!("chain {u} m/s {axis:?} reverse={reverse} {grades}");
            assert!(grades.as_array().unwrap().iter().all(|c| c["pass"] == true));
            for (i, (s, t)) in a.iter().zip(&b).enumerate() {
                assert_eq!(s.links, t.links);
                for (p, q) in s.x.iter().chain(&s.v).zip(t.x.iter().chain(&t.v)) {
                    assert_eq!(
                        p.to_array().map(f32::to_bits),
                        q.to_array().map(f32::to_bits),
                        "step {i}"
                    );
                }
            }
        }
    }
}

pub fn cases(make: Maker, record: bool) -> Vec<(Value, Value)> {
    [(HELD, SNAP, 0.5), (SNAP, HELD, 3.)]
        .map(|(name, compare, u)| recording(make, record, name, compare, u))
        .into_iter()
        .collect()
}

fn recording(make: Maker, record: bool, name: &str, compare: &str, u: f64) -> (Value, Value) {
    let samples = trace(make, u as f32, 1., Vec3::X, false);
    let j = release(u);
    let mut frames = Vec::new();
    if record {
        for (i, s) in samples.iter().enumerate() {
            let input = if i == 0 {
                json!({"kind":"Speed","phase":"Launch","amount":u,"axis":[-1,0,0]})
            } else {
                json!({"kind":"Speed","phase":"Free","amount":0})
            };
            let broken: Vec<_> = (0..2).filter(|&l| s.links[l].0).collect();
            let a = displacement(u, j, i);
            frames.push(
                json!({"step":i,"input":input,"positions":s.x.map(|v| v.to_array()),
                    "velocities":s.v.map(|v| v.to_array()),"grips":[],"yielded":[],"broken":broken,
                    "value":(s.x[1].x as f64-s.x[0].x as f64-REST)*1000.,
                    "prediction":(a[1]-a[0])*1000.}),
            );
        }
    }
    let expect = if j.is_some() {
        "At 11 ms the left clip releases. The left weight coasts. Watch the right pair keep stretching and compressing."
    } else {
        "Both springs stay connected. The left gap shrinks again as the other weights take up the motion."
    };
    let guide = json!({"question":"What keeps moving when a clip lets go?",
            "mode":"One launch, then free motion",
            "setup":format!("Three 1 kg weights fall freely. Give only the left one a {u} m/s start to the left. Both links start at 250 mm."),
            "expect":expect,"why":"A broken clip must stop pulling while the surviving spring keeps working. The dashed line predicts the change in spacing across the clip.",
            "check":"Largest position error","compare":compare,
            "driver":{"node":0,"label":"Launched weight"},"target":{"node":1,"label":"Middle weight"},
            "camera":[0.25,0.2],"vector":[-1,0,0]});
    let case = json!({"scene":{"name":name,"group":"Free masses","method":"Dynamic · analytical",
            "protocol":{"kind":"Launch"},"description":"Two 2,000 N/m springs. The left clip releases when stretch exceeds 30 mm (60 N).",
            "signal":"Left gap change","unit":"mm"},"links":[[0,1,"Clip"],[1,2,"Spring"]],"faces":[],
            "frames":frames,"checks":checks(&samples,u,Vec3::X)});
    (case, guide)
}
