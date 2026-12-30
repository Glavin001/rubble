//! Sample direct cover clips on every 0.5 ms step from the first opposed
//! kick. A lamp-to-cover chord can open even when the tab sits still.
//! Separate axial stretch, actual plastic rest change and rotation relative
//! to the cabin. Do not include the free-flight distance after release.
use super::*;
use engine_softbody_authoring::vehicle_compare::Fit;

#[derive(Default)]
struct Peaks {
    release: Option<usize>,
    extension: [f32; 2],
    plastic: [f32; 2],
    relative: Vec3,
    angle: f32,
}

fn include(range: &mut [f32; 2], v: f32) {
    assert!(v.is_finite());
    range[0] = range[0].min(v);
    range[1] = range[1].max(v);
}

impl Peaks {
    fn observe(&mut self, step: usize, broken: bool, initial: Vec3, now: Vec3, plastic: f32) {
        if self.release.is_some() {
            return;
        }
        // Count any terminal change in rest length but not the displacement
        // on the step where the link was first marked broken.
        include(&mut self.plastic, plastic * 1000.);
        if broken {
            self.release = Some(step);
            return;
        }
        include(
            &mut self.extension,
            (now.length() - initial.length()) * 1000.,
        );
        self.relative = self.relative.max((now - initial).abs() * 1000.);
        if let Some(axis) = now.try_normalize() {
            let angle = initial
                .normalize()
                .dot(axis)
                .clamp(-1., 1.)
                .acos()
                .to_degrees();
            self.angle = self.angle.max(angle);
        }
    }
}

pub(super) struct Clips(Vec<(usize, Peaks)>);

impl Clips {
    pub(super) fn new(car: &SoftVehicleDesc, s: &ExplicitBeams) -> Option<Self> {
        if env::var("KIT_COVER_LOADS").as_deref() != Ok("1") {
            return None;
        }
        let links: Vec<_> = s
            .beams
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.group > 0 && car.break_groups[b.group as usize - 1].starts_with("bumper_F_bolt_")
            })
            .map(|(j, _)| (j, Peaks::default()))
            .collect();
        assert!(!links.is_empty(), "No direct front clip links");
        Some(Self(links))
    }

    pub(super) fn observe(&mut self, step: usize, s: &ExplicitBeams, rest: &[Vec3], fit: Fit) {
        for (j, p) in &mut self.0 {
            let b = &s.beams[*j];
            let (a, z) = (b.a as usize, b.b as usize);
            let now = fit.r * (s.nodes[a].pos - s.nodes[z].pos).as_dvec3();
            p.observe(
                step,
                b.broken,
                rest[a] - rest[z],
                now.as_vec3(),
                b.rest - b.rest0,
            );
        }
    }

    pub(super) fn report(&self, car: &SoftVehicleDesc, s: &ExplicitBeams, rest: &[Vec3]) -> Value {
        let mut result = json!({});
        for (j, p) in &self.0 {
            let b = &s.beams[*j];
            let (a, z) = (b.a as usize, b.b as usize);
            let key = format!("{}-{}", car.nodes[a].name, car.nodes[z].name);
            assert!(result.get(&key).is_none());
            result[key] = json!({"group":car.break_groups[b.group as usize-1],
                "spawn_axis": (rest[a]-rest[z]).normalize().to_array(), "rest_mm":1000.*b.rest0,
                "release_step_from_kick":p.release, "extension_mm":p.extension,
                "plastic_mm":p.plastic,"max_abs_relative_xyz_mm":p.relative.to_array(),
                "max_swing_deg":p.angle});
        }
        result
    }
}

#[test]
fn swinging_and_released_clips_are_not_plastic_extension() {
    let mut p = Peaks::default();
    p.observe(1, false, Vec3::Y, Vec3::Z, 0.);
    p.observe(2, true, Vec3::Y, Vec3::Y * 2., 0.02);
    p.observe(3, true, Vec3::Y, Vec3::Y * 3., 0.1);
    assert_eq!(p.angle, 90.);
    assert_eq!(p.relative, Vec3::new(0., 1000., 1000.));
    assert_eq!(p.extension, [0.; 2]);
    assert_eq!(p.plastic, [0., 20.]);
    assert_eq!(p.release, Some(2));
}
