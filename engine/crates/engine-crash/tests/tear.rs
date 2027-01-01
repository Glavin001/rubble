//! Sheets that tear: when, where, and that nothing is lost or made by it.

use engine_crash::{
    crossing::{standing, Before},
    model::{Anchor, Body, Mount, Spot, Tie, Tri},
    Material, Model, Sim,
};
use glam::DVec3;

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
/// How many pieces the sheets are in.
fn pieces(s: &Sim) -> usize {
    let mut up: Vec<usize> = (0..s.x.len()).collect();
    fn top(up: &[usize], mut i: usize) -> usize {
        while up[i] != i {
            i = up[i];
        }
        i
    }
    for t in &s.tris {
        for c in [1, 2] {
            let (a, b) = (top(&up, t.v[0] as usize), top(&up, t.v[c] as usize));
            up[a.max(b)] = a.min(b);
        }
    }
    let mut all: Vec<usize> = (s.tris.iter()).map(|t| top(&up, t.v[0] as usize)).collect();
    all.sort_unstable();
    all.dedup();
    all.len()
}
fn step(s: &mut Sim, dt: f64) {
    let was = Before::of(s);
    s.step(dt);
    sound(&was, s);
}
/// Nothing went through anything in the last step, nor stands in anything after it.
fn sound(was: &Before, s: &Sim) {
    let (crossed, missed) = (was.crossed(s), was.overlooked(s));
    assert!(crossed.is_empty(), "{:.3} ms: {crossed:?}", s.time * 1e3);
    assert!(missed.is_empty(), "{:.3} ms: {missed:?}", s.time * 1e3);
    let through = standing(&s.faces(), &s.x);
    assert!(through.is_empty(), "{:.3} ms: {through:?}", s.time * 1e3);
}

/// A flat test piece in the plane z = 0: a strip `long` by `wide` of `nx` by `ny` cells, with ends
/// half as wide again on both sides of it. The points across each row, from end to end.
fn piece(
    m: &mut Model,
    steel: Material,
    [long, wide]: [f64; 2],
    [nx, ny]: [usize; 2],
) -> Vec<Vec<u32>> {
    let (steel, part) = (m.material(steel), m.part("strip"));
    let cell = long / nx as f64;
    // The ends widen over as far as they are wide.
    let ends = ((wide / cell).round() as usize).max(1);
    let mut grid = Vec::new();
    for j in 0..=ny {
        for i in 0..=nx + 2 * ends {
            let out = (ends as f64 - i as f64).max(i as f64 - (nx + ends) as f64);
            let wide = wide * (1.0 + 0.5 * out.max(0.0) / ends as f64);
            let x = (i as f64 - (0.5 * nx as f64 + ends as f64)) * cell;
            grid.push(m.point([x, wide * (j as f64 / ny as f64 - 0.5), 0.0]));
        }
    }
    let across = nx + 2 * ends + 1;
    m.grid(&grid, across - 1, ny, false, 1e-3, steel, part);
    (0..across)
        .map(|i| (0..=ny).map(|j| grid[j * across + i]).collect())
        .collect()
}

/// Two weights fly apart and tear the strip between them in two. Momentum and spin are what they
/// were to the last digit, no energy comes or goes unseen, and nothing passes through anything.
#[test]
fn a_strip_torn_in_flight_keeps_all_it_had() {
    let (s, waist) = torn_in_flight(|_, _| ());
    // Right across, and where it is narrowest.
    assert_eq!(pieces(&s), 2);
    assert_eq!(s.tears.all.len(), waist.len());
    assert!(s.tears.all.iter().all(|t| waist.contains(&t.from)));
}

/// Nor does it matter that things hang where it tears: one for good, one by a weld, one on a rubber
/// mount, and one that all but the last point across are glued to. Each stays with one side.
#[test]
fn a_strip_tears_where_things_hang_on_it() {
    let thing = |m: &mut Model, i: u32, kg: f64| {
        let [x, y, z] = m.points[i as usize];
        m.bodies.push(Body {
            at: [x, y, z + 0.02],
            mass: kg,
            inertia: [1e-4 * kg, 2e-4 * kg, 1.5e-4 * kg, 0.0, 0.0, 0.0],
            spin: [3.0, -8.0, 5.0],
            ..Default::default()
        });
        m.bodies.len() as u32 - 1
    };
    let apart = |(s, waist): (Sim, Vec<u32>), hung: usize| {
        let from = |i: &&u32| s.tears.all.iter().any(|t| t.from == **i);
        assert_eq!(waist[..hung].iter().filter(from).count(), hung);
        assert!(pieces(&s) >= 2);
    };
    let some = torn_in_flight(|m, waist| {
        let body = thing(m, waist[0], 0.4);
        m.ties.push(Tie::new(waist[0], body));
        let body = thing(m, waist[1], 0.2);
        let hold = Spot {
            at: m.points[waist[1] as usize],
            normal: [0.0, 0.0, 1.0],
            pull: 4e3,
            shear: 6e3,
            open: [1e-3; 2],
            rate: 0.0,
        };
        m.ties.push(Tie {
            hold: Some(hold),
            ..Tie::new(waist[1], body)
        });
        let body = thing(m, waist[2], 0.3);
        m.mounts.push(Mount {
            ends: [Anchor::Point(waist[2]), Anchor::Body(body)],
            at: m.points[waist[2] as usize],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            stiff: [2e5, 2e5, 2e5, 0.0, 0.0, 0.0],
            drag: [10.0, 10.0, 10.0, 0.0, 0.0, 0.0],
            loss: 0.0,
            rubs: [0.0; 6],
            most: [1e5; 6],
            tough: 1e3,
            slack: [0.0; 6],
            travel: [Mount::FIRM; 6],
            air: None,
        });
    });
    apart(some, 3);
    let one = torn_in_flight(|m, waist| {
        let body = thing(m, waist[1], 0.5);
        for &i in &waist[..3] {
            m.ties.push(Tie {
                glued: true,
                ..Tie::new(i, body)
            });
        }
    });
    apart(one, 0);
}

/// Tear a strip in flight that `hang` has put something on, at the points across its waist.
fn torn_in_flight(hang: impl FnOnce(&mut Model, &[u32])) -> (Sim, Vec<u32>) {
    let mut m = Model::default();
    let rows = piece(&mut m, Material::mild(), [0.3, 0.1], [9, 3]);
    // Narrowest at one place, for there would be nothing to choose between two.
    let waist = rows.len() / 3;
    for &i in &rows[waist] {
        m.points[i as usize][1] *= 0.85;
    }
    for (row, sign) in [(rows.first(), -1.0), (rows.last(), 1.0)] {
        for &i in row.unwrap() {
            m.lumps.push((i, 5.0));
            m.velocity[i as usize] = [25.0 * sign, 1.0 * sign, 2.0];
        }
    }
    hang(&mut m, &rows[waist]);
    let mut s = Sim::new(&m);
    // What the halves carry, not the sum of it: they fly apart.
    let (p, l) = s.momentum();
    let carried: f64 = s.mass.iter().zip(&s.v).map(|(m, v)| m * v.length()).sum();
    let kg: f64 = s.mass.iter().sum();
    let mut worst = Worst::default();
    // What the books are off by halves with this.
    let dt = 0.45 * s.stable_step();
    while s.time < 0.01 {
        let (before, torn) = (s.momentum(), s.tears.all.len());
        step(&mut s, dt);
        worst.read(&s);
        if s.tears.all.len() > torn {
            let now = s.momentum();
            let off = (now.0 - before.0).length() + (now.1 - before.1).length();
            assert!(off < 1e-11 * carried, "{off}");
        }
    }
    let (books, worst) = (s.ledger, worst.1);
    println!(
        "{} tears, {} pieces, worst gap {worst:.3} J, {books:?}",
        s.tears.all.len(),
        pieces(&s)
    );
    for t in &s.tears.all {
        let [x, y, _] = m.points[t.from as usize];
        println!("  {:.3} ms at {x:.3}, {y:.3}", t.time * 1e3);
    }
    assert!((s.mass.iter().sum::<f64>() / kg - 1.0).abs() < 1e-12);
    assert!(worst < 1e-3 * books.plastic, "{worst}");
    let (p1, l1) = s.momentum();
    assert!((p1 - p).length() < 1e-9 * carried, "{p1} {p}");
    assert!((l1 - l).length() < 1e-9 * carried, "{l1} {l}");
    (s, rows[waist].clone())
}

/// The lid of a hood: two sheets that share their edges, folded so flat that they nearly touch,
/// are pulled apart until the lining tears off along the fold, which is held. What leaves a corner that both had
/// stays on its own side.
#[test]
fn a_hem_tears_open_without_a_crossing() {
    let mut m = Model::default();
    let (steel, part) = (m.material(Material::mild()), m.part("hem"));
    let (nx, ny, cell) = (3, 3, 0.05);
    // How far out, and how high, either sheet is so many rows from the fold.
    let sheet = |m: &mut Model, thick: f64, high: f64, fold: Option<&[u32]>| -> Vec<Vec<u32>> {
        let mut grid = Vec::new();
        for j in 0..=ny {
            for i in 0..=nx {
                let bump = 1.0 + 0.3 * ((i * 7 + j * 3) % 5) as f64;
                let at = [
                    i as f64 * cell,
                    j as f64 * cell,
                    high * (j as f64).min(1.0) * bump,
                ];
                grid.push(match fold {
                    Some(f) if j == 0 => f[i],
                    _ => m.point(at),
                });
            }
        }
        m.grid(&grid, nx, ny, false, thick, steel, part);
        grid.chunks(nx + 1).map(<[u32]>::to_vec).collect()
    };
    let outer = sheet(&mut m, 1.2e-3, 0.0, None);
    let inner = sheet(&mut m, 0.5e-3, 2.5e-3, Some(&outer[0]));
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    let mut worst = Worst::default();
    while s.time < 0.01 {
        let was = Before::of(&s);
        s.step_with(dt, |_, v| {
            outer
                .iter()
                .flatten()
                .for_each(|&i| v[i as usize] = DVec3::ZERO);
            for &i in &inner[ny] {
                v[i as usize] = DVec3::new(0.0, 8.0, 8.0);
            }
        });
        sound(&was, &s);
        worst.read(&s);
    }
    println!(
        "{} tears, {} pieces, {:?}",
        s.tears.all.len(),
        pieces(&s),
        s.ledger
    );
    assert!(s.tears.all.len() > nx, "{}", s.tears.all.len());
    assert!(worst.1 < 1e-3 * s.ledger.plastic, "{}", worst.1);
}

/// How much further apart two marks 80 mm apart on the flat test piece of the standards are when it
/// parts, as a share, with `n` cells across.
fn stretch(mut what: Material, n: usize) -> f64 {
    let mut m = Model::default();
    let name = what.name.clone();
    // Pulled so slowly that its speed does not matter.
    what.flow.rate = 0.0;
    let rows = piece(&mut m, what, [0.16, 0.02], [8 * n, n]);
    // The middle is a tenth of a millimetre narrower, so that it is there that it parts.
    for (row, by) in [(0, 1.5), (4 * n, 0.995), (8 * n, 1.5)] {
        for &i in &rows[row] {
            m.points[i as usize][1] *= by;
        }
    }
    let mut s = Sim::new(&m);
    let marks = [2 * n, 6 * n].map(|r| rows[r][0] as usize);
    let apart = |s: &Sim| s.x[marks[0]].distance(s.x[marks[1]]);
    let (was, dt) = (apart(&s), 0.9 * s.stable_step());
    while pieces(&s) < 2 {
        assert!(s.time < 0.12, "{name} never parts");
        s.step_with(dt, |_, v| {
            rows[0].iter().for_each(|&i| v[i as usize] = DVec3::ZERO);
            let far = rows.last().unwrap().iter();
            far.for_each(|&i| v[i as usize] = DVec3::X);
        });
    }
    let all = apart(&s) / was - 1.0;
    println!(
        "{name}, {n} across: {:.1} % at {:.1} mm",
        all * 100.0,
        was * 1e3
    );
    all
}

/// The flat test piece of the standards, 20 mm wide for 120 mm between wider ends and with marks
/// 80 mm apart, pulled until it parts between them:
/// mild steel must stretch at least 38 % between the marks (SSAB Form 04, sold as DC04 and better,
/// yield up to 210 MPa, strength 270 to 350), and the stronger a grade is the less. How fine the
/// triangles are changes that by less than a seventh.
#[test]
fn a_test_piece_stretches_as_its_grade_does() {
    let grades = [
        ("mild", 180e6, 300e6),
        ("590 MPa", 350e6, 590e6),
        ("980 MPa", 600e6, 980e6),
    ];
    let all = grades.map(|g| [1, 2].map(|n| stretch(Material::steel(g.0, g.1, g.2), n)));
    assert!(all[0].iter().all(|&s| s > 0.38), "{all:?}");
    assert!(all[0][0] > all[1][0] && all[1][0] > all[2][0], "{all:?}");
    assert!(
        all.iter().all(|[a, b]| (a / b - 1.0).abs() < 1.0 / 7.0),
        "{all:?}"
    );
}

/// The plastic of a bumper parts too, though nothing in it hardens: it gives in one place, and does
/// not stretch like cloth for ever.
#[test]
fn a_bumpers_plastic_parts() {
    let all = [1, 2].map(|n| stretch(Material::plastic(), n));
    assert!(all.iter().all(|s| (0.02..0.66).contains(s)), "{all:?}");
}

/// A sheet is drawn until it tears, and again with a speck of tiny triangles in one of its cells.
/// The step is far too long for those and they are weaker than their metal, so they are drawn like a
/// hole. The metal is the same all over, and so the sheet should stretch as far as it did. It does
/// but for a speck so small that much of the cell round it is weak too: that costs a third, and
/// judged by its own strain alone it would cost two.
#[test]
fn a_speck_of_small_triangles_does_not_tear_a_sheet() {
    let (n, cell) = (6, 0.2);
    let stretch = |speck: Option<f64>, step: Option<f64>| {
        let mut m = Model::default();
        let (steel, part) = (m.material(Material::mild()), m.part("sheet"));
        let mut grid = Vec::new();
        for j in 0..=n {
            for i in 0..=n {
                // Narrowest in the middle, for it has to part somewhere.
                let out = (i as f64 / n as f64 - 0.5).abs();
                let across = (j as f64 / n as f64 - 0.5) * (1.0 + 0.1 * out);
                grid.push(m.point([i as f64 * cell, across * n as f64 * cell, 0.0]));
            }
        }
        m.grid(&grid, n, n, false, 1e-3, steel, part);
        if let Some(side) = speck {
            // Two cells from the middle, where the sheet is not the first to go.
            let at = |i: usize, j: usize| grid[j * (n + 1) + i];
            let corners = [at(1, 2), at(2, 2), at(2, 3), at(1, 3)];
            m.tris.retain(|t| !t.v.iter().all(|i| corners.contains(i)));
            let middle: DVec3 = corners
                .iter()
                .map(|&i| DVec3::from(m.points[i as usize]) / 4.0)
                .sum();
            let round = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
            let inner = round.map(|[x, y]| m.point((middle + side * DVec3::new(x, y, 0.0)).into()));
            let mut add = |v: [u32; 3]| {
                m.tris.push(Tri {
                    v,
                    thick: 1e-3,
                    material: steel,
                    part,
                })
            };
            add([inner[0], inner[1], inner[2]]);
            add([inner[0], inner[2], inner[3]]);
            for k in 0..4 {
                let next = (k + 1) % 4;
                add([corners[k], corners[next], inner[next]]);
                add([corners[k], inner[next], inner[k]]);
            }
        }
        let mut s = Sim::new(&m);
        let dt = step.unwrap_or(0.9 * s.stable_step());
        let ends: Vec<[u32; 2]> = grid.chunks(n + 1).map(|r| [r[0], r[n]]).collect();
        while s.tears.all.is_empty() {
            assert!(s.time < 0.05, "it never tears");
            s.step_with(dt, |_, v| {
                for [a, b] in &ends {
                    (v[*a as usize], v[*b as usize]) = (DVec3::ZERO, DVec3::X * 20.0);
                }
            });
        }
        let long = s.x[ends[0][1] as usize].x - s.x[ends[0][0] as usize].x;
        let most = s.strain().into_iter().fold(0.0, f32::max);
        println!(
            "tears at {:.1} % longer, the most strained {most:.2}",
            100.0 * (long / (n as f64 * cell) - 1.0)
        );
        (long, dt)
    };
    let (whole, dt) = stretch(None, Some(1.0 / 16e3));
    for (side, within) in [(0.03, 0.1), (0.012, 0.35)] {
        let (specked, _) = stretch(Some(side), Some(dt));
        let off = (specked - whole) / (whole - n as f64 * cell);
        assert!(off.abs() < within, "{side} m: {off}");
    }
}

/// A thin panel is drawn out one way and pressed together as much the other, which is what shear
/// does to it. It is far too thin to be pressed: it bends out into folds, and hangs as strips along
/// the way it is drawn (Wagner 1929). Strips of mild steel, which may narrow, neck at about twice
/// its hardening exponent. The triangles are too small for the step and so weaker than the metal: they
/// let themselves be pressed flat, and would go on so for ever.
#[test]
fn a_weakened_panel_tears_when_it_is_sheared() {
    let (n, cell, mild, pace) = (3, 0.02, Material::mild(), 40.0);
    let strip = 2.0 * mild.necks.unwrap();
    let mut m = Model::default();
    let (steel, part) = (m.material(mild), m.part("panel"));
    let at = |i: usize, j: usize| [i as f64 * cell, j as f64 * cell, 0.0];
    let all = (0..=n).flat_map(|j| (0..=n).map(move |i| (i, j)));
    let grid: Vec<u32> = all.map(|(i, j)| m.point(at(i, j))).collect();
    m.grid(&grid, n, n, false, 0.8e-3, steel, part);
    let mut s = Sim::new(&m);
    let (from, dt) = (s.x.clone(), 1.0 / 16e3);
    while s.tears.all.is_empty() {
        assert!(pace * s.time < 2.0 * strip, "it never tears");
        let [now, next] = [s.time, s.time + dt].map(|t| pace * t);
        s.step_with(dt, |_, v| {
            for (v, x) in v.iter_mut().zip(&from) {
                let by = |way: f64| ((way * next).exp() - (way * now).exp()) / dt;
                *v = DVec3::new(x.x * by(1.0), x.y * by(-1.0), 0.0);
            }
        });
    }
    let panel = pace * s.time / strip;
    println!("the panel tears at {panel:.2} of what a strip necks at");
    assert!((0.9..1.1).contains(&panel), "{panel}");
}

/// One triangle alone, its corners flying apart: a shred that has parted from all others. Nothing in
/// it is an edge to part along, and yet it is no rubber: it is drawn as far as its metal goes and
/// then holds nothing. Its corners fly on with all the mass, momentum and spin that there were, and
/// what the books are off by is the step's alone: it halves with it.
#[test]
fn a_shred_does_not_stretch_for_ever() {
    let [whole, half] = [0.45, 0.225].map(shred_torn);
    assert!(half < 0.6 * whole, "{whole} J, {half} J");
}
/// The most that the books of such a shred are off by (J), in steps of this share of the longest.
fn shred_torn(share: f64) -> f64 {
    let mut m = Model::default();
    let (steel, part) = (m.material(Material::mild()), m.part("shred"));
    let v = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.05, 0.08, 0.0]].map(|p| m.point(p));
    m.tris.push(Tri {
        v,
        thick: 0.8e-3,
        material: steel,
        part,
    });
    for (i, to) in v
        .into_iter()
        .zip([[-120.0, 0.0, 9.0], [120.0, 5.0, 0.0], [0.0, 1.0, 0.0]])
    {
        m.velocity[i as usize] = to;
        m.lumps.push((i, 0.1));
    }
    // Something else that stays, a metre below.
    let far = [[0.0, 0.0, -1.0], [0.1, 0.0, -1.0], [0.0, 0.1, -1.0]].map(|p| m.point(p));
    m.fixed.extend(far);
    m.tris.push(Tri {
        v: far,
        ..m.tris[0]
    });
    let mut s = Sim::new(&m);
    let (was, kg) = (s.momentum(), s.mass.iter().sum::<f64>());
    let carried: f64 = s.mass.iter().zip(&s.v).map(|(m, v)| m * v.length()).sum();
    let (dt, mut worst) = (share * s.stable_step(), Worst::default());
    let mut long = None;
    while s.time < 0.01 {
        step(&mut s, dt);
        worst.read(&s);
        if s.panes.fell(0) && long.is_none() {
            long = Some(s.x[0].distance(s.x[1]) / 0.1);
        }
    }
    let long = long.expect("it never parts");
    println!("parts {long:.2} times as long, {:?}", s.ledger);
    // Kept from narrowing, and narrowing freely.
    let n = Material::mild().necks.unwrap();
    assert!((0.9 * n..2.1 * n).contains(&long.ln()), "{long}");
    let now = s.momentum();
    assert!((now.0 - was.0).length() + (now.1 - was.1).length() < 1e-9 * carried);
    assert!((s.mass.iter().sum::<f64>() / kg - 1.0).abs() < 1e-12);
    assert!(worst.1 < 1e-2 * s.ledger.plastic, "{}", worst.1);
    worst.1
}
