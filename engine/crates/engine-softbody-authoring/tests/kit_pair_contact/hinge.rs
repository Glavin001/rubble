//! KIT_HINGE_AUDIT=1 follows the road midsize's hood pivot against the
//! local receiver through every 2 kHz tick. KIT_HINGE_STRICT=1 additionally
//! rejects an attached pivot passing through the original triangle of
//! support points with the receiver still on its starting side.
use super::*;

pub(super) fn rolling_launch(world: &mut ExplicitBeamsWorld) {
    // Launch traces record node velocities, not wheel angular speeds.
    assert_eq!(world.vehicles.len(), 2);
    for (i, vehicle) in world.vehicles.iter_mut().enumerate() {
        let speed = vehicle.nodes[0].vel.z;
        assert!(if i == 0 { speed > 0. } else { speed == 0. });
        assert!(vehicle.nodes.iter().all(|n| n.vel == Vec3::Z * speed));
        let drive = vehicle.drive.as_mut().expect("raycast drive");
        if speed != 0. {
            drive.roll(speed);
        }
        for (state, w) in drive.wheels.iter().zip(&drive.config.wheels) {
            assert!((state.omega * w.radius - speed).abs() < 1e-5);
        }
    }
}

fn altitude([p, seat, a, b, c]: [Vec3; 5]) -> (f32, f32) {
    let n = (b - a).cross(c - a).normalize();
    assert!(n.is_finite());
    ((p - a).dot(n), (seat - a).dot(n))
}

pub(super) struct Audit {
    points: [usize; 5],
    sign: f32,
    links: Vec<usize>,
    peak: f32,
    first: Option<usize>,
    crossed: usize,
}

impl Audit {
    pub(super) fn new(car: &SoftVehicleDesc, s: &ExplicitBeams, side: &str) -> Self {
        let points = ["hd0", "b6", "b0", "b26", "b47"].map(|base| {
            let id = format!("{base}{side}");
            car.nodes.iter().position(|n| n.name == id).unwrap()
        });
        let (p, seat) = altitude(points.map(|i| s.nodes[i].pos));
        assert!(p * seat > 0.);
        let name = format!("hood_hinge_{side}");
        let group = car.break_groups.iter().position(|g| g == &name).unwrap() + 1;
        let mut links = Vec::new();
        let mut anchors = Vec::new();
        for (i, beam) in s.beams.iter().enumerate() {
            if beam.group as usize == group {
                let ends = [beam.a as usize, beam.b as usize];
                assert!(ends.contains(&points[0]));
                anchors.extend(ends.into_iter().filter(|&j| j != points[0]));
                links.push(i);
            }
        }
        assert!(points[2..].iter().all(|n| anchors.contains(n)));
        Self {
            points,
            sign: p.signum(),
            links,
            peak: 0.,
            first: None,
            crossed: 0,
        }
    }

    pub(super) fn step(&mut self, s: &ExplicitBeams, elapsed: usize) {
        if self.links.iter().any(|&i| s.beams[i].broken) {
            return;
        }
        let pts = self.points.map(|i| s.nodes[i].pos);
        self.peak = self.peak.max(pts[0].distance(pts[1]));
        let (p, seat) = altitude(pts);
        if self.sign * p < 0. && self.sign * seat > 0. {
            self.first.get_or_insert(elapsed);
            self.crossed += 1;
        }
    }

    pub(super) fn report(&self) -> Value {
        json!({"links":self.links.len(),"peak_attached_gap_mm":1000.*self.peak,
           "first_flip_ms":self.first.map(|t| t as f32 * 0.5),"flipped_steps":self.crossed})
    }

    pub(super) fn check(&self) {
        assert_eq!(
            self.crossed,
            0,
            "attached hood hinge flipped: {}",
            self.report()
        );
    }
}
