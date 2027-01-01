//! Crashes staged after other people's crash videos (`docs/measurements/footage-scenes.md`), on Kit cars:
//! one definition that the films (`engine-softbody-lab`'s `footage`) and the GPU timing
//! (`engine-cuda`'s `crash_pace_cuda --footage`) both build, so a film and its frame times are of the
//! same crash. What the videos do not tell (speeds, masses) is an estimate, and [`Scene::guess`] says so.
//! These are not reference crashes: nothing here was measured on a real car, so they have no criteria.
//!
//! Forward is +Z, up +Y, a car's left +X, as everywhere.
use crate::crash_reference::{Built, Contact, Extent, Layout, Template};
use crate::explicit_beams::{
    Beam, ExplicitBeams, ExplicitBeamsSettings, ExplicitKind, ExplicitType, Node, StaticBox,
    StaticShape, Triangle,
};
use glam::{Quat, Vec3};

/// One car of a scene: where its middle on the ground stands, and how it is turned and moves.
#[derive(Clone, Copy, Debug)]
pub struct Car {
    pub design: &'static str,
    /// Linear RGB.
    pub paint: [f32; 3],
    pub at: Vec3,
    pub turn: Quat,
    pub vel: Vec3,
}

/// A moving solid, a frame of nodes and stiff beams: boxes (centre, half extents) that share one mass and motion.
#[derive(Clone, Debug)]
pub struct Solid {
    pub boxes: Vec<(Vec3, Vec3)>,
    pub kg: f32,
    pub vel: Vec3,
    /// Turning about +Y through `boxes[0]`'s centre (rad/s).
    pub spin: f32,
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub id: &'static str,
    /// The video's id and what its picture shows.
    pub video: &'static str,
    pub shows: &'static str,
    /// What was chosen here because the picture does not tell.
    pub guess: &'static str,
    pub cars: Vec<Car>,
    pub fixed: Vec<StaticShape>,
    pub solid: Option<Solid>,
    /// First contact is due then (s), and the scene ends then.
    pub touch: f32,
    pub secs: f32,
    /// The camera: eye and target.
    pub eye: [f32; 3],
    pub target: [f32; 3],
}

const MIDSIZE: &str = "kit_midsize";
const RALLY: &str = "kit_rally";
/// From the start to the first touch (s).
const LEAD: f32 = 0.08;

fn kmh(v: f32) -> f32 {
    v / 3.6
}

/// A car driven along +Z whose nose is `LEAD` seconds from `z`.
fn driven(design: &'static str, paint: [f32; 3], e: &Extent, x: f32, z: f32, speed: f32) -> Car {
    Car {
        design,
        paint,
        at: Vec3::new(x, 0.0, z - e.hi.z - LEAD * speed),
        turn: Quat::IDENTITY,
        vel: Vec3::Z * speed,
    }
}

fn block(c: [f32; 3], half: [f32; 3], yaw: f32) -> StaticShape {
    StaticShape::oriented_box(c.into(), half.into(), Quat::from_rotation_y(yaw))
}

/// Half-way along a car (m ahead of its origin, which is near the front axle).
fn middle(e: &Extent) -> f32 {
    0.5 * (e.lo.z + e.hi.z)
}

/// Every scene, laid out for these cars.
pub fn all(extent: &dyn Fn(&str) -> Extent) -> Vec<Scene> {
    let (m, r) = (extent(MIDSIZE), extent(RALLY));
    let still = |id, video, shows, guess, cars, fixed, eye, target| Scene {
        id,
        video,
        shows,
        guess,
        cars,
        fixed,
        solid: None,
        touch: LEAD,
        secs: 2.0,
        eye,
        target,
    };
    let side = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
    vec![
        still(
            "lamp_post", "AihJvYpVMJY", "A yellow saloon wrapped round a steel post on a concrete slab",
            "64 km/h, a 32 cm post, 20 cm off the car's middle",
            vec![driven(MIDSIZE, [0.80, 0.42, 0.02], &m, 0.0, -0.16, kmh(64.0))],
            vec![
                StaticShape::cylinder(Vec3::new(0.2, 3.5, 0.0), 0.16, 3.5),
                block([0.2, 0.11, 0.1], [1.2, 0.11, 0.8], 0.0),
            ],
            [4.2, 1.9, 3.6], [0.1, 0.8, -1.2],
        ),
        still(
            "head_on", "AihJvYpVMJY", "A small white car and a red pick-up, nose to nose, most of their width",
            "56 km/h each, 80 % overlap; the Kit has no pick-up, so the sedan stands in for it",
            vec![
                driven(RALLY, [0.72, 0.72, 0.70], &r, 0.0, 0.0, kmh(56.0)),
                Car {
                    design: MIDSIZE, paint: [0.42, 0.012, 0.02],
                    at: Vec3::new(0.2 * r.width(), 0.0, m.hi.z + LEAD * kmh(56.0)),
                    turn: Quat::from_rotation_y(std::f32::consts::PI), vel: Vec3::NEG_Z * kmh(56.0),
                },
            ],
            vec![], [8.4, 3.0, 1.2], [0.1, 0.6, 0.0],
        ),
        Scene {
            id: "nose_dive", video: "AihJvYpVMJY",
            shows: "A red car in the air, nose down, its front already crushed",
            guess: "What threw it is not in the picture: here it lands on its nose at 50 km/h, pitched 50 degrees",
            cars: vec![{
                let turn = Quat::from_rotation_x(50f32.to_radians());
                let vel = Vec3::new(0.0, -kmh(38.0), kmh(32.0));
                // Its lowest corner a lead's fall above the road.
                let corner = |y, z| (turn * Vec3::new(0.0, y, z)).y;
                let low = corner(m.lo.y, m.lo.z).min(corner(m.lo.y, m.hi.z)).min(corner(m.hi.y, m.hi.z));
                Car { design: MIDSIZE, paint: [0.55, 0.012, 0.01], at: Vec3::new(0.0, -low - vel.y * LEAD, -1.5), turn, vel }
            }],
            fixed: vec![], solid: None, touch: LEAD, secs: 2.6, eye: [6.0, 1.5, 2.6], target: [0.0, 1.2, 0.3],
        },
        Scene {
            id: "giant_hammer", video: "AihJvYpVMJY", shows: "Named in the description only: \"a giant hammer\"",
            guess: "A 5 t steel head falling on the cabin at 43 km/h",
            cars: vec![Car { design: MIDSIZE, paint: [0.02, 0.16, 0.42], at: Vec3::ZERO, turn: Quat::IDENTITY, vel: Vec3::ZERO }],
            fixed: vec![],
            solid: Some(Solid {
                boxes: vec![(Vec3::new(0.0, m.hi.y - m.wheel_low.unwrap_or(m.lo.y) + 0.65 + LEAD * 12.0, middle(&m)), Vec3::new(1.3, 0.6, 0.6))],
                kg: 5000.0, vel: Vec3::NEG_Y * 12.0, spin: 0.0,
            }),
            touch: LEAD, secs: 2.0, eye: [5.4, 2.4, 3.6 + middle(&m)], target: [0.0, 0.9, middle(&m)],
        },
        still(
            "steel_column", "hSwxMK4ozII", "A blue saloon stopped by a square steel column left of its middle, bonnet folded up",
            "50 km/h, a 36 cm column 30 cm off the middle",
            vec![driven(MIDSIZE, [0.01, 0.10, 0.50], &m, 0.0, -0.18, kmh(50.0))],
            vec![block([0.3, 3.0, 0.0], [0.18, 3.0, 0.18], 0.0)],
            [-3.8, 1.9, 3.4], [0.1, 0.7, -1.2],
        ),
        still(
            "torn_apart", "hSwxMK4ozII", "A dark red muscle car all but torn in two",
            "160 km/h sideways into a 36 cm post at its middle",
            vec![Car {
                design: MIDSIZE, paint: [0.20, 0.012, 0.012],
                // Its left side leads, its nose toward -X; the post meets it at its middle.
                at: Vec3::new(middle(&m), 0.0, -0.18 - m.hi.x - LEAD * kmh(160.0)),
                turn: side.inverse(), vel: Vec3::Z * kmh(160.0),
            }],
            vec![block([0.0, 3.0, 0.0], [0.18, 3.0, 0.18], 0.0)],
            [5.8, 2.6, 4.6], [0.0, 0.7, -0.4],
        ),
        still(
            "axe", "VNXE0mly2tg", "A black limousine split from the nose by a giant axe head standing on the ground",
            "72 km/h into a fixed blade 1.1 m high, 18 degrees across its edge",
            vec![driven(MIDSIZE, [0.012, 0.014, 0.02], &m, 0.0, 0.0, kmh(72.0))],
            {
                // Two cheeks 3 m long and 7 cm thick that meet in the edge at z = 0.
                let (a, l) = (9f32.to_radians(), 1.5);
                [1.0f32, -1.0].map(|s| block([s * l * a.sin(), 0.55, l * a.cos()], [0.035, 0.55, l], s * a)).to_vec()
            },
            [-3.6, 3.3, 3.0], [0.0, 0.6, -0.9],
        ),
        still(
            "fast_wall", "VNXE0mly2tg", "A car burning at the foot of a concrete wall, its front gone",
            "130 km/h, square on; fire is not simulated",
            vec![driven(MIDSIZE, [0.35, 0.33, 0.30], &m, 0.0, 0.0, kmh(130.0))],
            vec![block([0.0, 1.25, 0.5], [7.0, 1.25, 0.5], 0.0)],
            [5.6, 2.0, -5.2], [0.0, 0.7, -1.8],
        ),
        Scene {
            id: "sweeper", video: "Sb6L84yj99w", shows: "A white estate car beside a red cross of beams that turns on the ground",
            guess: "4 m arms weighing 8 t, 2.6 rad/s, free to slow down",
            cars: vec![Car { design: RALLY, paint: [0.72, 0.72, 0.70], at: Vec3::new(3.4, 0.0, -3.0), turn: Quat::IDENTITY, vel: Vec3::ZERO }],
            fixed: vec![],
            solid: Some(Solid {
                boxes: vec![
                    (Vec3::new(0.0, 0.33, 0.0), Vec3::new(4.0, 0.25, 0.2)),
                    (Vec3::new(0.0, 0.33, 0.0), Vec3::new(0.2, 0.25, 4.0)),
                ],
                kg: 8000.0, vel: Vec3::ZERO, spin: 2.6,
            }),
            touch: 0.25, secs: 2.6, eye: [7.4, 3.8, 3.8], target: [1.8, 0.4, -1.6],
        },
    ]
}

/// A solid's nodes, its skin and the beams that hold it: every pair of nodes, so it keeps its shape.
fn solid(s: &Solid) -> ExplicitBeams {
    let mut b = ExplicitBeams::empty(ExplicitBeamsSettings::default().beamng());
    let about = s.boxes[0].0;
    for &(c, half) in &s.boxes {
        let first = b.nodes.len() as u32;
        for k in 0..8 {
            let sign = |bit: u32| if k >> bit & 1 == 1 { 1.0 } else { -1.0 };
            let pos = c + half * Vec3::new(sign(0), sign(1), sign(2));
            let vel = s.vel + (Vec3::Y * s.spin).cross(pos - about);
            b.nodes.push(Node {
                pos,
                vel,
                force: Vec3::ZERO,
                mass: s.kg / (8 * s.boxes.len()) as f32,
                friction: 0.0,
                flags: 0,
            });
        }
        // Outward, counter-clockwise.
        for q in [
            [0, 4, 6, 2],
            [1, 3, 7, 5],
            [0, 1, 5, 4],
            [2, 6, 7, 3],
            [0, 2, 3, 1],
            [4, 5, 7, 6],
        ] {
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                b.triangles.push(Triangle {
                    nodes: t.map(|n| n + first),
                    wait: 0,
                    idle: 0,
                });
            }
        }
    }
    let n = b.nodes.len() as u32;
    let mass = b.nodes[0].mass;
    // All of a node's beams together ring at a fifth of what the step could carry, and are a tenth damped.
    let k =
        0.04 * mass / (crate::explicit_beams::STEP * crate::explicit_beams::STEP) / (n - 1) as f32;
    let c = 0.2 * (k * mass / (n - 1) as f32).sqrt();
    for i in 0..n {
        for j in i + 1..n {
            let rest = b.nodes[i as usize].pos.distance(b.nodes[j as usize].pos);
            b.beams.push(Beam::new(
                i,
                j,
                ExplicitKind::Plain,
                ExplicitType::Virtual,
                k,
                c,
                rest,
                f32::INFINITY,
                f32::INFINITY,
                0.0,
            ));
        }
    }
    // The cars' contact profile, whole (`from_desc_jbeam`'s `beamng_profile`). With a body that lacks part of it
    // beside one that has it, the GPU parts from this reference at the first touch:
    // `docs/measurements/footage-scenes.md`.
    b.beamng_profile = true;
    b.two_body_contact = true;
    b.anti_clip = true;
    b.fixed_contact = true;
    b.dissipative_contact = true;
    b.exact_friction = true;
    b.finish();
    b
}

impl Scene {
    /// The fleet: the cars in order and then the solid. `surface`: surface contact (the game's pages ship with it off).
    pub fn build(
        &self,
        template: &dyn Fn(&str) -> Template,
        contact: Contact,
        surface: bool,
    ) -> Result<Built, String> {
        let mut fleet = Vec::new();
        for car in &self.cars {
            let t = template(car.design);
            let e = Extent::of(&t.desc);
            let low = e.wheel_low.map_or(e.lo.y, |w| w.min(e.lo.y));
            let mut d = t.desc.clone();
            for n in &mut d.nodes {
                n.position = (car.turn * Vec3::from(n.position)).to_array();
            }
            // Level cars stand on their wheels; one that is pitched is placed by its own corners.
            let level = (car.turn * Vec3::Y).y > 0.999;
            let lift = if level { 0.02 - low } else { 0.0 };
            let (mut s, _) = ExplicitBeams::from_desc_jbeam_raycast(
                &d,
                car.at + Vec3::Y * lift,
                car.vel,
                t.settings,
            )?;
            s.surface_contact = surface;
            if surface && d.wall_contact && !self.fixed.is_empty() {
                (s.weighted_split, s.static_guard, s.budgeted_shift) = (true, true, true);
            }
            s.edge_contact = contact != Contact::Discrete;
            for f in &self.fixed {
                match *f {
                    StaticShape::OrientedBox {
                        centre,
                        half,
                        rotation,
                        ..
                    } if rotation == Quat::IDENTITY => {
                        s.boxes.push(StaticBox::centered(centre, half));
                    }
                    f => s.shapes.push(f),
                }
            }
            s.finish();
            fleet.push(s);
        }
        if let Some(h) = &self.solid {
            let mut s = solid(h);
            s.surface_contact = surface;
            s.edge_contact = contact != Contact::Discrete;
            s.finish();
            fleet.push(s);
        }
        Ok(Built {
            layout: Layout {
                impact_s: self.touch,
                ..Default::default()
            },
            fleet,
            contact,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moving_solid_has_its_mass_and_keeps_its_shape_and_speed_in_free_flight() {
        let s = Solid {
            boxes: vec![(Vec3::Y * 50.0, Vec3::new(1.3, 0.6, 0.6))],
            kg: 5000.0,
            vel: Vec3::X * 12.0,
            spin: 2.6,
        };
        let mut b = solid(&s);
        let mass: f32 = b.nodes.iter().map(|n| n.mass).sum();
        assert!((mass - 5000.0).abs() < 0.1, "{mass} kg");
        let long = |b: &ExplicitBeams| b.nodes[0].pos.distance(b.nodes[7].pos);
        let before = long(&b);
        for _ in 0..2000 {
            b.step();
        }
        assert!(
            (long(&b) / before - 1.0).abs() < 2e-3,
            "{} of {before} m",
            long(&b)
        );
        let v = b.nodes.iter().map(|n| n.vel).sum::<Vec3>() / b.nodes.len() as f32;
        assert!((v.x - 12.0).abs() < 0.05, "{v} m/s");
    }

    #[test]
    fn a_solids_faces_look_outward() {
        let c = Vec3::new(1.0, 2.0, 3.0);
        let b = solid(&Solid {
            boxes: vec![(c, Vec3::new(1.0, 0.5, 0.25))],
            kg: 100.0,
            vel: Vec3::ZERO,
            spin: 0.0,
        });
        assert_eq!(b.triangles.len(), 12);
        for t in &b.triangles {
            let [p, q, r] = t.nodes.map(|n| b.nodes[n as usize].pos + b.origin);
            assert!(
                (q - p).cross(r - p).dot((p + q + r) / 3.0 - c) > 0.0,
                "{:?}",
                t.nodes
            );
        }
    }
}
