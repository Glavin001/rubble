//! Glass: when it breaks, and that nothing is lost or made when it does.

use engine_crash::{crossing::in_step, Material, Model, Sim};
use glam::DVec3;

/// A pane `size` (m) square in the plane z = 0, `n` cells a side, and its points.
fn pane(m: &mut Model, glass: Material, size: f64, n: usize, thick: f64) -> Vec<u32> {
    let (glass, part) = (m.material(glass), m.part("pane"));
    let (o, u, v) = ([-0.5 * size; 2], [size, 0.0, 0.0], [0.0, size, 0.0]);
    m.sheet([o[0], o[1], 0.0], u, v, n, n, thick, glass, part)
}
/// A steel ball of `kg`, near enough, that is about to strike at `speed` along z.
fn ball(m: &mut Model, kg: f64, speed: f64) -> Vec<u32> {
    let part = m.part("ball");
    let side = 0.08;
    let (body, ids) = m.block([0.01, 0.02, -0.6 * side], [side; 3], kg, 1e-3, part);
    m.bodies[body as usize].velocity = [0.0, 0.0, speed];
    ids
}
/// The most energy that ever came from nowhere or was lost (J). A push that ends within a step is
/// not in the books until the next: what is off for one step only does not count.
#[derive(Default)]
struct Worst(f64, f64);
impl Worst {
    fn read(&mut self, s: &Sim) {
        let gap = s.ledger.gap().abs();
        self.1 = self.1.max(gap.min(std::mem::replace(&mut self.0, gap)));
    }
}
fn tris(m: &Model) -> Vec<[u32; 3]> {
    m.tris.iter().map(|t| t.v).collect()
}

/// A clamped strip whose tip is pressed down slowly breaks where a beam's surface at the clamp
/// comes to the strength of the glass: 6FL/(bt²).
#[test]
fn a_strip_breaks_at_its_strength() {
    for glass in [Material::tempered(), Material::laminated()] {
        let (len, wide, thick, nx) = (0.4, 0.04, 4e-3, 20);
        let mut m = Model::default();
        let breaks = glass.breaks.unwrap();
        let (glass, part) = (m.material(glass), m.part("strip"));
        let (u, v) = ([len, 0.0, 0.0], [0.0, wide, 0.0]);
        let ids = m.sheet([0.0; 3], u, v, nx, 2, thick, glass, part);
        let at = |x: usize| [0, 1, 2].map(|j| ids[j * (nx + 1) + x]);
        // Two rows of points hold its slope.
        m.fixed.extend([at(0), at(1)].concat());
        let tip = at(nx);
        let mut s = Sim::new(&m);
        let (dt, speed) = (0.9 * s.stable_step(), 0.2);
        let mut force = 0.0f64;
        while s.panes.since.iter().all(|t| *t == f64::INFINITY) {
            assert!(s.time < 1.0, "it never broke");
            s.step_with(dt, |_, v| {
                v.iter_mut().for_each(|v| *v *= 0.9999);
                tip.iter().for_each(|&i| v[i as usize].z = -speed);
            });
            force = tip.iter().map(|&i| s.sheet_force(i).z).sum();
        }
        // The stress is that in the middle of the first cells that bend.
        let arm = len * (1.0 - 1.5 / nx as f64);
        let stress = 6.0 * force * arm / (wide * thick * thick);
        println!("{}: {:.1} MPa", s.materials[0].name, stress / 1e6);
        assert!((stress / breaks.pa - 1.0).abs() < 0.05, "{stress:e}");
        for (t, &when) in m.tris.iter().zip(&s.panes.since) {
            // All of one, and of the other only what is at the clamp.
            let near = t.v.iter().all(|&i| m.points[i as usize][0] < 0.15 * len);
            assert!(breaks.film == 0.0 || when == f64::INFINITY || near);
            assert!(breaks.film > 0.0 || when < f64::INFINITY);
        }
    }
}

/// A block goes through a free pane. The pane falls to dice; momentum and spin are what they were
/// to the last digit, no energy comes or goes unseen, and nothing passes through the block.
#[test]
fn a_shattered_pane_keeps_all_it_had() {
    let mut m = Model::default();
    let glass = pane(&mut m, Material::tempered(), 0.8, 8, 4e-3);
    ball(&mut m, 3.0, 20.0);
    m.lumps.push((glass[3], 0.2));
    let mut s = Sim::new(&m);
    let tris = tris(&m);
    let (p, l) = s.momentum();
    let (mut worst, mut broke) = (Worst::default(), 0.0);
    while s.time < 0.05 {
        let (from, on) = (s.x.clone(), s.frames.on.clone());
        let whole = s.contact.awake(&tris);
        s.step(1.0 / 16000.0);
        assert!(in_step(&whole, &from, &s).is_empty());
        let left = s.contact.awake(&tris);
        assert!(s.contact.overlooked(&left, &on, &s.x).is_empty());
        worst.read(&s);
        if broke == 0.0 && left.len() != tris.len() {
            broke = s.time;
        }
    }
    let (l1, worst) = (s.ledger, worst.1);
    println!(
        "broke at {:.2} ms, worst gap {worst:.3} J, {l1:?}",
        broke * 1e3
    );
    assert!(broke > 0.0 && broke < 2e-3, "{broke}");
    assert!(worst < 1e-3 * l1.start, "{worst}");
    let (p1, l1) = s.momentum();
    assert!((p1 - p).length() < 1e-9 * p.length(), "{p1} {p}");
    assert!((l1 - l).length() < 1e-9 * p.length(), "{l1} {l}");
}

/// The same with a windscreen: it cracks and gives, and stays in one piece.
#[test]
fn a_cracked_pane_stays_whole() {
    let mut m = Model::default();
    let n = 8;
    let glass = pane(&mut m, Material::laminated(), 0.8, n, 5e-3);
    let rim = |k: &usize| [k / (n + 1), k % (n + 1)].iter().any(|&c| c == 0 || c == n);
    m.fixed
        .extend((0..glass.len()).filter(rim).map(|k| glass[k]));
    ball(&mut m, 4.5, 11.0);
    let mut s = Sim::new(&m);
    let tris = tris(&m);
    let mut worst = Worst::default();
    while s.time < 0.06 {
        let from = s.x.clone();
        s.step(1.0 / 16000.0);
        assert!(in_step(&tris, &from, &s).is_empty());
        worst.read(&s);
    }
    let cracked = s.panes.since.iter().filter(|t| t.is_finite()).count();
    let deep = glass.iter().map(|&i| s.x[i as usize].z).fold(0.0, f64::max);
    let (l, worst) = (s.ledger, worst.1);
    println!(
        "{cracked} of {} cracked, {:.0} mm deep, worst gap {worst:.3} J, {l:?}",
        2 * n * n,
        deep * 1e3
    );
    assert!(cracked > 8);
    assert!(worst < 1e-3 * l.start, "{worst}");
    // It stopped the block, and stays bent.
    assert!(deep > 0.01 && deep < 0.3, "{deep}");
    assert!(l.plastic > 0.5 * l.start);
}

/// A pane that is joined to a steel sheet along an edge and tied to a post along another falls to
/// dice. The sheet stays as it was, and the post keeps nothing of the glass.
#[test]
fn what_was_joined_to_a_pane_stays() {
    let mut m = Model::default();
    let (steel, glass) = (
        m.material(Material::mild()),
        m.material(Material::tempered()),
    );
    let (n, part, other) = (4, m.part("pane"), m.part("sheet"));
    let ids = m.sheet(
        [0.0; 3],
        [0.4, 0.0, 0.0],
        [0.0, 0.4, 0.0],
        n,
        n,
        4e-3,
        glass,
        part,
    );
    // The steel goes on from the pane's right edge, square to it.
    let edge: Vec<u32> = (0..=n).map(|j| ids[j * (n + 1) + n]).collect();
    let mut grid = Vec::new();
    for &i in &edge {
        let [x, y, _] = m.points[i as usize];
        grid.extend([i, m.point([x, y, 0.1]), m.point([x, y, 0.2])]);
    }
    m.grid(&grid, 2, n, false, 1e-3, steel, other);
    let (post, _) = m.block([-0.1, 0.2, 0.0], [0.1; 3], 5.0, 1e-3, other);
    let tied: Vec<u32> = (0..=n).map(|j| ids[j * (n + 1)]).collect();
    m.ties
        .extend(tied.iter().map(|&i| engine_crash::model::Tie::new(i, post)));
    // The middle of the pane is struck.
    m.velocity[ids[2 * (n + 1) + 2] as usize] = [0.0, 0.0, 60.0];
    let mut s = Sim::new(&m);
    let (p, l) = s.momentum();
    let mut worst = Worst::default();
    while s.time < 0.02 {
        s.step(1.0 / 16000.0);
        worst.read(&s);
    }
    let (books, worst) = (s.ledger, worst.1);
    println!("worst gap {worst:.3} J, {books:?}");
    assert!(m
        .tris
        .iter()
        .zip(&s.panes.since)
        .all(|(t, when)| when.is_finite() == (t.part == part)));
    assert!(tied.iter().all(|&i| s.inv[i as usize] > 0.0));
    assert!(worst < 1e-3 * books.start, "{worst}");
    // The pane takes all of the blow itself, in numbers of 32 bits: seven digits.
    let (p1, l1) = s.momentum();
    assert!((p1 - p).length() < 1e-8 * p.length() && (l1 - l).length() < 1e-8 * p.length());
    // Its own shape, but for what it springs.
    for (a, b) in grid
        .iter()
        .zip(&grid[1..])
        .filter(|(a, b)| *a / 3 == *b / 3)
    {
        let was = DVec3::from(m.points[*a as usize]).distance(m.points[*b as usize].into());
        assert!((s.x[*a as usize].distance(s.x[*b as usize]) / was - 1.0).abs() < 0.05);
    }
}

/// Dice that fall on the road bounce a little and then lie still.
#[test]
fn dice_come_to_rest_on_the_road() {
    let mut m = Model::default();
    // It breaks at a tap.
    let mut weak = Material::tempered();
    weak.breaks.as_mut().unwrap().pa = 2e6;
    let glass = pane(&mut m, weak, 0.6, 4, 4e-3);
    for &i in &glass {
        let p = &mut m.points[i as usize];
        *p = [p[0], p[1] + 0.8, 0.3 * p[1]];
        m.velocity[i as usize] = [3.0, 0.0, 0.0];
    }
    m.velocity[glass[12] as usize] = [3.0, 0.0, 5.0];
    let (steel, part) = (m.material(Material::mild()), m.part("ground"));
    let road = m.sheet(
        [-99.0, 0.0, 99.0],
        [198.0, 0.0, 0.0],
        [0.0, 0.0, -198.0],
        1,
        1,
        2e-3,
        steel,
        part,
    );
    m.fixed.extend(road);
    let mut s = Sim::new(&m);
    s.gravity = DVec3::Y * -9.81;
    let mut high = 0.0f64;
    while s.time < 3.0 {
        s.step(1.0 / 16000.0);
        let up = glass.iter().map(|&i| s.x[i as usize].y).fold(0.0, f64::max);
        if s.time > 0.6 {
            high = high.max(up);
        }
        assert!(
            glass.iter().all(|&i| s.x[i as usize].y > 0.0),
            "one fell through"
        );
    }
    let fast = glass
        .iter()
        .map(|&i| s.v[i as usize].length())
        .fold(0.0, f64::max);
    println!(
        "came back up {:.0} mm, still going at {fast:.4} m/s, {:?}",
        high * 1e3,
        s.ledger
    );
    assert!(high < 0.2, "{high}");
    assert!(fast < 1e-2, "{fast}");
}
