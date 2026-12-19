//! Independent first-impact prediction. One of the two struck triangles
//! touches a fixed footing. The fixed node accepts its own share of the
//! impulse, but has zero inverse mass in the compliance calculation.
use super::*;

#[derive(Clone, Copy, Debug)]
pub(super) struct Prediction {
    pub point: [usize; 2],
    pub impulse: [f64; 2],
    pub pier: [f64; 4],
}

const RECEIVERS: [usize; 4] = [0, 4, 5, 9];

pub(super) fn predict(w: &ExplicitBeamsWorld, free: &audit::Free) -> Option<Prediction> {
    let car = &w.vehicles[0];
    let bay = &w.vehicles[1];
    let d = w.continuous.as_ref()?;
    assert_eq!(d.velocity_restitution, 0.);
    assert_eq!(d.min_gap, 0.0005);
    let pier = RECEIVERS.map(|k| (bay.nodes[k].pos + bay.origin).as_dvec3());
    let h = f64::from(STEP);
    let mut points = vec![];
    // An almost planar pier face, along Z. Interpolate the height
    // and lateral lever arms in XY before observing any contact impulse.
    for (k, x) in contact_surface_positions(car).into_iter().enumerate() {
        let p = (x + car.origin).as_dvec3();
        if p.y <= pier[0].y || p.y >= pier[3].y {
            continue;
        }
        let mut weights = [0.; 4];
        let mut inside = false;
        for face in [[2, 1, 0], [1, 2, 3]] {
            let [a, b, c] = face.map(|j| pier[j].truncate());
            let r = p.truncate() - a;
            let det = (b - a).perp_dot(c - a);
            let u = r.perp_dot(c - a) / det;
            let v = (b - a).perp_dot(r) / det;
            if u > 0. && v > 0. && u + v < 1. {
                assert!(bay
                    .triangles
                    .iter()
                    .any(|t| t.nodes == face.map(|j| RECEIVERS[j] as u32)));
                for (j, f) in face.into_iter().zip([1. - u - v, u, v]) {
                    weights[j] = f;
                }
                inside = true;
                break;
            }
        }
        if !inside {
            continue;
        }
        let sum = |f: [f64; 4]| weights.iter().zip(f).map(|(v, x)| v * x).sum::<f64>();
        let gap = sum(pier.map(|p| p.z)) - p.z;
        let approach = free.speed(0, k) - sum(RECEIVERS.map(|j| free.speed(1, j)));
        let excess = approach - (gap - f64::from(d.min_gap)) / h;
        if excess > 0. && gap > f64::from(d.min_gap) {
            points.push((k, weights, excess));
        }
    }
    let [a, b]: [_; 2] = points.try_into().ok()?;
    // Restrict the planar approximation to a near-normal incoming sweep.
    // At this tilt the projected speed correction for the ~0.03 m/s
    // transverse drift is under 1 µm/s.
    for [i, j, k] in [[2, 1, 0], [1, 2, 3]] {
        let n = (pier[j] - pier[i]).cross(pier[k] - pier[i]).normalize();
        if n.truncate().length() > 1e-5 {
            return None;
        }
    }
    let fixed = RECEIVERS.map(|j| bay.nodes[j].has(NODE_IMMOVABLE));
    assert_eq!(fixed, [true, false, false, false]);
    // Solve both contacts together. Each unit impulse changes shared
    // receiver speeds by w/m. The other point samples these at its own w.
    let compliance = |x: [f64; 4], y: [f64; 4]| {
        (1..4)
            .map(|j| x[j] * y[j] / f64::from(bay.nodes[RECEIVERS[j]].mass))
            .sum::<f64>()
    };
    let aa = 1. / f64::from(car.nodes[a.0].mass) + compliance(a.1, a.1);
    let bb = 1. / f64::from(car.nodes[b.0].mass) + compliance(b.1, b.1);
    let ab = compliance(a.1, b.1);
    let det = aa * bb - ab * ab;
    let ja = (bb * a.2 - ab * b.2) / det;
    let jb = (aa * b.2 - ab * a.2) / det;
    if !(ja > 0. && jb > 0.) {
        return None;
    }
    let pier = std::array::from_fn(|j| ja * a.1[j] + jb * b.1[j]);
    (pier[0] > 0.).then_some(Prediction {
        point: [a.0, b.0],
        impulse: [ja, jb],
        pier,
    })
}

impl Prediction {
    pub(super) fn discrepancy(self, free: &audit::Free, w: &ExplicitBeamsWorld) -> f64 {
        let j = |b: usize, k: usize| {
            let n = &w.vehicles[b].nodes[k];
            f64::from(n.mass) * (f64::from(n.vel.z) - free.speed(b, k))
        };
        let bumper = self
            .point
            .into_iter()
            .zip(self.impulse)
            .map(|(k, f)| (j(0, k) + f).abs());
        let pier = RECEIVERS
            .into_iter()
            .zip(self.pier)
            .skip(1)
            .map(|(k, f)| (j(1, k) - f).abs());
        bumper.chain(pier).fold(0., f64::max)
    }
}

#[test]
#[ignore = "X1 stock kit pier, first loaded step only"]
fn first_strike() {
    let sedan = launcher(&stock_kit::template(), 28.8, false)(1.).0;
    let mut w = coupled_world(sedan, bay(3. * service_load()));
    for _ in 0..7 {
        let free = audit::Free::observe(&w, true);
        let before = w.continuous.as_ref().unwrap().total.contact_work;
        w.step();
        assert_eq!(w.mesh_crossings(), 0);
        let observed = free.read(&w, before);
        if observed.footing.is_some() {
            println!("First strike {observed:.7?}");
            assert!(observed.pier_strike());
            return;
        }
        assert_eq!(w.continuous.as_ref().unwrap().last.ccd.hits, 0);
    }
    panic!("Expected a two-point stock-kit impact by step seven");
}
