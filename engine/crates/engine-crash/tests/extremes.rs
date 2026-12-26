//! What a crash does to the smallest and lightest pieces of a car, far past anything a mesh is
//! made for: the books still balance and nothing is touched that should not be.

use engine_crash::model::{Body, Section, Tie, Tri, SKIN};
use engine_crash::{crossing::Before, Material, Model, Sim};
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

/// Slivers half a metre long and a hair wide, as crumpled covers have them: their edges' lengths
/// say next to nothing of their width, yet it is their width that decides how they are strained.
#[test]
fn a_long_sliver_keeps_its_books() {
    let mut dice = Dice(5);
    let mut all = Vec::new();
    for k in 0..200 {
        let mut m = Model::default();
        let what = [Material::mild(), Material::plastic()][k % 2].clone();
        let (what, part) = (m.material(what), m.part("sliver"));
        let wide = 1e-3 * 10f64.powf(-0.75 + 0.75 * dice.roll());
        let v = [[0.0, 0.0], [0.3, 0.0], [0.5, wide]].map(|[x, y]| {
            let i = m.point([x, y, 0.0]);
            m.velocity[i as usize] = (dice.way() * 1.0).into();
            i
        });
        m.tris.push(Tri {
            v,
            thick: 0.8e-3,
            material: what,
            part,
        });
        all.push(books(&m, 100));
    }
    let [most, off] = sum(&all);
    assert!(most < 1.05 && off < 0.2, "{most} {off}");
}

/// Drawn out metres long a triangle is torn through. Its corners fly on as if it were not there,
/// whatever shape they make.
#[test]
fn a_torn_triangle_is_left_alone() {
    let mut dice = Dice(3);
    let mut torn = 0;
    for _ in 0..60 {
        let mut m = Model::default();
        let (soft, part) = (m.material(Material::styrofoam()), m.part("foam"));
        let v = [[0.0, 0.0], [0.1, 0.01], [0.04, 0.08]].map(|[x, y]| {
            let i = m.point([x, y, 0.0]);
            m.velocity[i as usize] = (dice.way() * 400.0).into();
            i
        });
        m.tris.push(Tri {
            v,
            thick: 3e-3,
            material: soft,
            part,
        });
        let mut s = Sim::new(&m);
        let mut was: Option<(Vec<DVec3>, f64)> = None;
        for _ in 0..160 {
            s.step(DT);
            let long = s.x[1].distance(s.x[0]).max(s.x[2].distance(s.x[0]));
            if let Some((v, gap)) = &was {
                assert_eq!(&s.v, v, "something still pulls");
                let off = s.ledger.gap() - gap;
                assert!(off.abs() < 1e-5 * s.ledger.start, "{off} J from nowhere");
            } else if long > 2.1 && s.ledger.elastic == 0.0 {
                torn += 1;
                was = Some((s.v.clone(), s.ledger.gap()));
            }
        }
    }
    assert!(torn > 20, "only {torn} torn");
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
    for _ in 0..40 {
        let was = Before::of(&s);
        s.step(DT);
        assert_eq!(was.crossed(&s).len(), 0, "{:.3} ms", s.time * 1e3);
    }
    let l = s.ledger;
    println!("{} parts of steps, {l:?}", s.contact.tally.splits);
    assert!(s.contact.tally.splits > 0, "no step was too long for it");
    assert!((l.kinetic / l.start - 1.0).abs() < 1e-9);
}

/// A rigid thing keeps its shape however fast it spins, however hard it is struck and into
/// however many parts that splits its steps: its corners stay where it has them. A splinter's
/// once strayed by millimetres, for good, and split every step of the crash. And its books are kept:
/// a part of a step's pushes meets it turned, which was once booked as if it stood as before.
#[test]
fn a_rattling_splinter_keeps_its_shape_and_books() {
    let mut m = Model::default();
    let part = m.part("all");
    let mut brick = |half: [f64; 3], kg: f64, v: [f64; 3], spin: [f64; 3], at: [f64; 3]| {
        let [x, y, z] = half.map(|h| h * h * kg / 3.0);
        m.bodies.push(Body {
            at,
            mass: kg,
            inertia: [y + z, x + z, x + y, 0.0, 0.0, 0.0],
            velocity: v,
            spin,
            ..Default::default()
        });
        let body = m.bodies.len() as u32 - 1;
        let corner = |k: usize, c: usize| at[c] + half[c] * [-1.0, 1.0][k >> c & 1];
        let ids: Vec<u32> = (0..8)
            .map(|k| m.point([0, 1, 2].map(|c| corner(k, c))))
            .collect();
        m.ties.extend(ids.iter().map(|&p| Tie::new(p, body)));
        for [a, b, c, d] in [
            [0, 2, 1, 3],
            [4, 5, 6, 7],
            [0, 1, 4, 5],
            [2, 6, 3, 7],
            [0, 4, 2, 6],
            [1, 3, 5, 7],
        ] {
            m.tris.extend([[a, b, c], [b, d, c]].map(|v| Tri {
                v: v.map(|i| ids[i]),
                thick: 1e-3,
                material: SKIN,
                part,
            }));
        }
    };
    let still = [0.0; 3];
    for side in [-1.0, 1.0] {
        brick([0.1, 0.01, 0.1], 5.0, still, still, [0.0, side * 0.04, 0.0]);
    }
    let whirl = [900.0, 300.0, 2500.0];
    brick([0.02, 0.004, 0.007], 0.05, [2.0, 60.0, 1.0], whirl, still);
    let mut s = Sim::new(&m);
    let (mut most, mut gap) = (0.0f64, 0.0f64);
    for _ in 0..800 {
        let was = Before::of(&s);
        s.step(DT);
        assert_eq!(was.crossed(&s).len(), 0, "{:.3} ms", s.time * 1e3);
        gap = gap.max((s.ledger.gap() / s.ledger.start).abs());
        for (f, i) in (s.frames.all.iter()).flat_map(|f| f.points.iter().map(move |&i| (f, i))) {
            let place = f.x + glam::DMat3::from_quat(f.turn) * (s.frames.home[i as usize] - f.home);
            most = most.max(s.x[i as usize].distance(place));
        }
    }
    let splits = s.contact.tally.splits;
    println!("{splits} parts of steps, corners off by {most:.1e} m at most, books by {gap:.1e}");
    assert!(splits > 0, "no step was split");
    assert!(most < 1e-12, "{most:e} m");
    // So much is the way it tumbles between blows.
    assert!(gap < 5e-4, "{gap:e}");
}
