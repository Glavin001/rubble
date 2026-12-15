//! KIT_HINGE_AUDIT=1 follows the road midsize's hood pivot against the
//! local receiver through every 2 kHz tick. KIT_HINGE_STRICT=1 additionally
//! rejects an attached pivot passing through the original triangle of
//! support points with the receiver still on its starting side. An
//! alternate plane is a warning unless the one omitted support is also
//! extended beyond its original tensile yield stroke.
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

struct Alternate {
    points: [usize; 5],
    sign: f32,
    opposite: usize,
    name: String,
    rest: f32,
    stroke: f32,
    crossed: usize,
    peak: f32,
    first_critical: Option<usize>,
}

impl Alternate {
    fn observe(&mut self, pts: [Vec3; 5], opposite: Vec3, elapsed: usize) {
        let (p, seat) = altitude(pts);
        if self.sign * p < 0. && self.sign * seat > 0. {
            self.crossed += 1;
            let extension = pts[0].distance(opposite) - self.rest;
            self.peak = self.peak.max(extension);
            // Geometric screen only. Dynamic beam force also depends on
            // velocity and plastic history. Do not infer a releasing pin.
            if extension > self.stroke {
                self.first_critical.get_or_insert(elapsed);
            }
        }
    }

    fn report(&self) -> Value {
        json!({"opposite":self.name,"crossed_steps":self.crossed,
            "peak_crossed_extension_mm":1000.*self.peak,"yield_stroke_mm":1000.*self.stroke,
            "first_over_stroke_ms":self.first_critical.map(|t| t as f32 * 0.5)})
    }
}

pub(super) struct Audit {
    other: Vec<Alternate>,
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
        let mut other = Vec::new();
        let unique = anchors.iter().copied().collect::<BTreeSet<_>>();
        assert_eq!(unique.len(), links.len());
        assert!(matches!(links.len(), 3 | 4));
        if let Some(&fourth) = anchors.iter().find(|i| !points[2..].contains(i)) {
            let pos = |i: usize| Vec3::from_array(car.nodes[i].position);
            for slot in 2..5 {
                let mut plane = points;
                let opposite = std::mem::replace(&mut plane[slot], fourth);
                let (h, backing) = altitude(plane.map(pos));
                if h * backing <= 0. {
                    continue;
                }
                let index = anchors.iter().position(|&n| n == opposite).unwrap();
                let b = &s.beams[links[index]];
                let stroke = b.tt / b.k;
                assert!(stroke > 0. && stroke.is_finite());
                other.push(Alternate {
                    points: plane,
                    sign: h.signum(),
                    opposite,
                    name: car.nodes[opposite].name.clone(),
                    rest: pos(points[0]).distance(pos(opposite)),
                    stroke,
                    crossed: 0,
                    peak: 0.,
                    first_critical: None,
                });
            }
        }
        Self {
            other,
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
        for alt in &mut self.other {
            alt.observe(
                alt.points.map(|i| s.nodes[i].pos),
                s.nodes[alt.opposite].pos,
                elapsed,
            );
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
           "alternate_planes":self.other.iter().map(Alternate::report).collect::<Vec<_>>(),
           "first_flip_ms":self.first.map(|t| t as f32 * 0.5),"flipped_steps":self.crossed})
    }

    pub(super) fn check(&self) {
        assert!(
            self.other.iter().all(|a| a.first_critical.is_none()),
            "alternate hinge plane crossed with overstretched support: {}",
            self.report()
        );
        assert_eq!(
            self.crossed,
            0,
            "attached hood hinge flipped: {}",
            self.report()
        );
    }
}

#[test]
fn an_alternate_crossing_needs_simultaneous_overstretch() {
    let mut alt = Alternate {
        points: [0; 5],
        sign: 1.,
        opposite: 0,
        name: String::new(),
        rest: 1.,
        stroke: 0.125,
        crossed: 0,
        peak: 0.,
        first_critical: None,
    };
    let mut plane = [-Vec3::Z, Vec3::Z, Vec3::ZERO, Vec3::X, Vec3::Y];
    alt.observe(plane, Vec3::Z * 0.125, 0);
    assert_eq!(alt.crossed, 1);
    assert_eq!(alt.first_critical, None);
    plane[1] = -Vec3::Z;
    alt.observe(plane, Vec3::Z, 1);
    assert_eq!(alt.crossed, 1);
    assert_eq!(alt.first_critical, None);
    plane[1] = Vec3::Z;
    alt.observe(plane, Vec3::Z, 2);
    assert_eq!(alt.crossed, 2);
    assert_eq!(alt.first_critical, Some(2));
}
