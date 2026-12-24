//! What a crash does to the smallest and lightest pieces of a car, far past anything a mesh is
//! made for: the books still balance and nothing is touched that should not be.

use engine_crash::model::{Body, Section, Tie, Tri, SKIN};
use engine_crash::{crossing::in_step, Material, Model, Sim};
use glam::DVec3;

const DT: f64 = 1.0 / 16000.0;

/// Numbers from −1 to 1 that are the same in every run.
struct Dice(u64);
impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
    fn way(&mut self) -> DVec3 {
        DVec3::new(self.roll(), self.roll(), self.roll())
    }
}

/// Energy (J) to start with, the most of it at any time in motion and springing, and the most
/// that came from nowhere or got lost.
fn books(m: &Model, steps: usize) -> [f64; 3] {
    let mut s = Sim::new(m);
    let (mut most, mut gap) = (0.0f64, 0.0f64);
    for _ in 0..steps {
        s.step(DT);
        let l = &s.ledger;
        most = most.max(l.kinetic + l.elastic);
        gap = gap.max(l.gap().abs());
    }
    [s.ledger.start, most, gap]
}
/// All of them together, as shares of what they started with.
fn sum(all: &[[f64; 3]]) -> [f64; 2] {
    let of = |k: usize| all.iter().map(|a| a[k]).sum::<f64>();
    println!(
        "{:.3} J, at most {:.3} J, books off by {:.3} J",
        of(0),
        of(1),
        of(2)
    );
    [of(1) / of(0), of(2) / of(0)]
}

/// Splinters whose corners fly apart so fast that one step draws them to a few times their size,
/// or squashes them flat: a strain that small-strain laws know nothing of.
#[test]
fn a_splinter_thrown_open_keeps_its_books() {
    let mut dice = Dice(7);
    let mut all = Vec::new();
    for k in 0..200 {
        let mut m = Model::default();
        let steel = [Material::mild(), Material::rubber()][k % 2].clone();
        let (steel, part) = (m.material(steel), m.part("splinter"));
        let size = 4e-3 * 4f64.powf(dice.roll() + 0.5);
        let speed = 80.0 * (1.5 + dice.roll());
        let v = [[0.0, 0.0], [1.0, 0.1], [0.4, 0.8]].map(|[x, y]| {
            let i = m.point([x * size, y * size, 0.0]);
            m.velocity[i as usize] = (dice.way() * speed).into();
            i
        });
        m.tris.push(Tri {
            v,
            thick: 0.8e-3,
            material: steel,
            part,
        });
        all.push(books(&m, 100));
    }
    let [most, off] = sum(&all);
    assert!(most < 1.05 && off < 0.2, "{most} {off}");
}

/// A length of rail between two light stations, one of them struck: squashed to a stub, bent back
/// on itself and spun. As soft as the step makes it then, it must not hold energy like rubber.
#[test]
fn a_stub_thrown_about_keeps_its_books() {
    let mut dice = Dice(3);
    let mut all = Vec::new();
    for _ in 0..60 {
        let mut m = Model::default();
        let (steel, part) = (m.material(Material::mild()), m.part("rail"));
        let section = m.section(Section::boxed(0.05, 0.08, 1.5e-3));
        let path = [[0.0; 3], [0.19, 0.0, 0.0]];
        let (ends, _) = m.member(&path, [0.0, 1.0, 0.0], section, steel, part);
        let heavy = &mut m.bodies[ends[0] as usize];
        heavy.mass = 20.0;
        heavy.inertia = [0.1, 0.1, 0.1, 0.0, 0.0, 0.0];
        heavy.velocity = (DVec3::X * 60.0 + dice.way() * 20.0).into();
        heavy.spin = (dice.way() * 100.0).into();
        let light = &mut m.bodies[ends[1] as usize];
        light.velocity = (DVec3::X * -20.0 + dice.way() * 20.0).into();
        light.spin = (dice.way() * 500.0).into();
        all.push(books(&m, 400));
    }
    let [most, off] = sum(&all);
    assert!(most < 1.01 && off < 0.02, "{most} {off}");
}

/// A ring that spins about a round post a hair's breadth inside it never touches it, so nothing
/// slows it: not even though, drawn as a straight way from one step to the next, each corner
/// would cut right through the post.
#[test]
fn a_ring_spins_round_a_post() {
    const N: usize = 48;
    let mut m = Model::default();
    let part = m.part("all");
    let mut bush = |r: f64, kg: f64, spin: f64| {
        m.bodies.push(Body {
            mass: kg,
            inertia: [
                0.6 * kg * r * r,
                kg * r * r,
                0.6 * kg * r * r,
                0.0,
                0.0,
                0.0,
            ],
            spin: [0.0, spin, 0.0],
            ..Default::default()
        });
        let body = m.bodies.len() as u32 - 1;
        let ids: Vec<u32> = (0..2 * N)
            .map(|k| {
                let a = (k / 2) as f64 / N as f64 * std::f64::consts::TAU;
                let y = [-0.05, 0.05][k % 2];
                m.point([r * a.cos(), y, r * a.sin()])
            })
            .collect();
        m.ties.extend(ids.iter().map(|&p| Tie::new(p, body)));
        for k in 0..N {
            let [a, b, c, d] = [0, 1, 2, 3].map(|i| ids[(2 * k + i) % (2 * N)]);
            m.tris.extend([[a, b, c], [b, d, c]].map(|v| Tri {
                v,
                thick: 1e-4,
                material: SKIN,
                part,
            }));
        }
    };
    let flat = 0.1 * (std::f64::consts::PI / N as f64).cos();
    bush(flat - 6e-4, 5.0, 0.0);
    bush(0.1, 5.0, 4000.0);
    let mut s = Sim::new(&m);
    let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
    for _ in 0..40 {
        let from = s.x.clone();
        s.step(DT);
        assert_eq!(in_step(&tris, &from, &s).len(), 0, "{:.3} ms", s.time * 1e3);
    }
    let l = s.ledger;
    println!("{} parts of steps, {l:?}", s.contact.tally.splits);
    assert!(s.contact.tally.splits > 0, "no step was too long for it");
    assert!((l.kinetic / l.start - 1.0).abs() < 1e-9);
}
