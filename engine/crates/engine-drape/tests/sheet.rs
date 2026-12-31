//! What a sheet has to do whatever car it is on: against geometry and the properties of its metal.

use engine_drape::{Cage, Clear, Guard, Metal, Panel, Sheet, Wheel};
use glam::{Quat, Vec3};

const STEEL: Metal = Metal {
    e: 210e9,
    nu: 0.3,
    yields: 200e6,
    thick: 0.7e-3,
    necks: Some(0.2),
};
/// A bumper cover's.
const PLASTIC: Metal = Metal {
    e: 1.5e9,
    nu: 0.4,
    yields: 30e6,
    thick: 3e-3,
    necks: None,
};
const CELL: f32 = 0.03;
/// How many of those the cage's cells are long.
const OF: u32 = 8;

/// A flat grid of `n` by `m` squares, each `size` large and cut in two.
fn grid(n: u32, m: u32, size: f32) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let at = |i: u32, j: u32| i * (m + 1) + j;
    let (mut x, mut t) = (Vec::new(), Vec::new());
    for i in 0..=n {
        for j in 0..=m {
            x.push(Vec3::new(i as f32 * size, 1.0, j as f32 * size));
            if i < n && j < m {
                let q = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
                if (i + j) % 2 == 0 {
                    t.extend([[q[0], q[1], q[2]], [q[0], q[2], q[3]]]);
                } else {
                    t.extend([[q[0], q[1], q[3]], [q[1], q[2], q[3]]]);
                }
            }
        }
    }
    (x, t)
}

/// A flat panel of 0.96 by 0.48 m on a cage of 24 cm.
fn panel(metal: Metal) -> Panel {
    broad(metal, 2)
}

/// One so many cells of the cage wide.
fn broad(metal: Metal, wide: u32) -> Panel {
    let (x, t) = grid(4 * OF, wide * OF, CELL);
    let cage = grid(4, wide, OF as f32 * CELL);
    Panel {
        room: vec![[1.0; 2]; x.len()],
        x,
        t,
        metal,
        cage: Cage {
            x: cage.0,
            t: cage.1,
        },
    }
}

/// The car is drawn out by the share `by` along x, in so many frames.
fn draw(s: &mut Sheet, p: &Panel, from: f32, by: f32, frames: usize) {
    for k in 1..=frames {
        let by = from + (by - from) * k as f32 / frames as f32;
        let long = |x: &Vec3| *x * Vec3::new(1.0 + by, 1.0, 1.0);
        let x: Vec<Vec3> = p.cage.x.iter().map(long).collect();
        s.step(&x, &[], 24);
    }
}

/// How far out of flat it is at most (m).
fn high(s: &Sheet) -> f32 {
    s.x.iter().map(|x| (x.y - 1.0).abs()).fold(0.0, f32::max)
}

#[test]
fn a_car_that_only_moves_moves_its_panels_with_it() {
    let p = panel(STEEL);
    let mut s = Sheet::new(&p);
    let was = s.x.clone();
    let turn = Quat::from_euler(glam::EulerRot::XYZ, 0.7, -1.9, 0.4);
    let go = Vec3::new(9.0, 2.0, -4.0);
    for k in 1..=40 {
        let u = k as f32 / 40.0;
        let r = Quat::IDENTITY.slerp(turn, u);
        let x: Vec<Vec3> = p.cage.x.iter().map(|x| r * *x + go * u).collect();
        assert!(!s.step(&x, &[], 4));
    }
    let off = |(x, w): (&Vec3, &Vec3)| x.distance(turn * *w + go);
    let far = s.x.iter().zip(&was).map(off).fold(0.0, f32::max);
    assert!(far < 1e-4, "{far}");
}

#[test]
fn a_pressed_sheet_keeps_its_length_in_folds() {
    for by in [-0.03, -0.06, -0.10] {
        let p = panel(STEEL);
        let mut s = Sheet::new(&p);
        draw(&mut s, &p, 0.0, by, 6);
        let [whole, left] = s.whole();
        println!(
            "{by}: {whole:.3} of its surface, its cage {left:.3}, {:.0} mm high",
            1e3 * high(&s)
        );
        assert!((left - 1.0 - by).abs() < 1e-3);
        assert!((whole - 1.0).abs() < 0.02, "{by}: {whole}");
    }
}

/// The folds are as long as those of a box of the same steel, 0.98 (t c²)^⅓ from one line to the next
/// (Abramowicz and Jones 1984): 49 mm for 0.7 mm steel in a panel 43 cm broad, once they are packed. The first that
/// such a sheet shows, while it still springs back, are longer (Hetényi).
#[test]
fn its_folds_are_as_long_as_steels() {
    let half = folds(2);
    println!("{:.0} mm from line to line", 1e3 * half);
    assert!((0.049..0.115).contains(&half));
}

/// A panel is held by its edges, so a broader one folds along fewer, longer lines: by the same formula 1.36
/// times as long for one twice as wide.
#[test]
fn a_broader_panel_folds_in_longer_waves() {
    let [one, two] = [2, 4].map(folds);
    println!("{:.0} mm, twice as wide {:.0} mm", 1e3 * one, 1e3 * two);
    assert!((1.1..1.7).contains(&(two / one)));
}

/// How far it is from fold to fold on a panel pressed 0.15 shorter (m).
fn folds(wide: u32) -> f32 {
    let p = broad(STEEL, wide);
    let mut s = Sheet::new(&p);
    draw(&mut s, &p, 0.0, -0.15, 8);
    // How often a line along the panel crosses the middle.
    let row = (wide * OF) as usize + 1;
    let mut lines = 0;
    for j in 2..row - 2 {
        let up: Vec<bool> = (0..=4 * OF as usize)
            .map(|i| s.x[i * row + j].y > 1.0)
            .collect();
        lines += up.windows(2).filter(|w| w[0] != w[1]).count();
    }
    0.96 / (lines as f32 / (row - 4) as f32)
}

#[test]
fn steel_stays_creased_and_plastic_comes_back() {
    let left = |m: Metal| {
        let p = panel(m);
        let mut s = Sheet::new(&p);
        draw(&mut s, &p, 0.0, -0.03, 6);
        s.creased()
    };
    let (steel, plastic) = (left(STEEL), left(PLASTIC));
    println!("bent for good: steel {steel:.2} rad/m, plastic {plastic:.3}");
    assert!(steel > 1.0 && plastic < 0.2 * steel);
}

#[test]
fn it_tears_past_what_its_metal_takes_and_not_before() {
    let torn = |by: f32| {
        let p = panel(STEEL);
        let mut s = Sheet::new(&p);
        draw(&mut s, &p, 0.0, by, 12);
        let [whole, left] = s.whole();
        println!(
            "drawn by {by}: {} points torn, {whole:.3} of its surface, its cage {left:.3}",
            s.torn.len()
        );
        (s.torn.len(), whole)
    };
    // Mild steel is drawn by a fifth before it necks, e^0.2 = 1.22 times.
    assert_eq!(torn(0.20).0, 0);
    // Its two sides keep the length that they had when it did, and the tear is as wide as the rest.
    let (points, whole) = torn(0.50);
    assert!(points > 0 && whole < 1.32, "{whole}");
}

#[test]
fn a_tear_ends_where_the_metal_is_whole() {
    let p = panel(STEEL);
    let mut s = Sheet::new(&p);
    for k in 1..=12 {
        let by = 0.45 * k as f32 / 12.0;
        // Drawn out along one long side only.
        let out = |x: &Vec3| *x + Vec3::X * ((x.x - 0.48).max(0.0) * by * (1.0 - x.z / 0.48) * 2.0);
        let x: Vec<Vec3> = p.cage.x.iter().map(out).collect();
        s.step(&x, &[], 24);
    }
    println!("{} points torn", s.torn.len());
    assert!(!s.torn.is_empty());
    // At the other long side it holds together, and no triangle has been drawn over the gap.
    assert!(s.torn.iter().all(|&i| p.x[s.root(i as usize)].z < 0.47));
    let long = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| s.x[i as usize]);
        [a.distance(b), b.distance(c), c.distance(a)]
    };
    // But for the one that a tear ends in.
    let over =
        s.t.iter()
            .filter(|t| long(t).iter().any(|l| *l > 2.0 * 1.42 * CELL));
    assert!(over.count() < 2);
}

#[test]
fn it_stays_out_of_what_is_in_its_way() {
    let mut p = panel(STEEL);
    p.room = vec![[1.0, 0.006]; p.x.len()];
    let mut s = Sheet::new(&p);
    let lid = Guard::Block {
        middle: Vec3::new(0.3, 2.004, 0.15),
        half: Vec3::new(9.0, 1.0, 9.0),
    };
    for k in 1..=6 {
        let by = Vec3::new(1.0 - 0.015 * k as f32, 1.0, 1.0);
        let x: Vec<Vec3> = p.cage.x.iter().map(|x| *x * by).collect();
        s.step(&x, &[lid], 24);
    }
    // It faces up here; it may go 6 mm down, and 4 mm up to the lid.
    let ends = |a: (f32, f32), x: &Vec3| (a.0.min(x.y), a.1.max(x.y));
    let (lo, hi) = s.x.iter().fold((9.0, 0.0), ends);
    println!("{lo} to {hi}");
    assert!(hi < 1.00401 && lo > 0.99399 && hi - lo > 0.005);
}

/// Whichever corner of the cage is drawn out of a panel, nothing of that panel is left behind or flung off: a point
/// that lay on that very corner goes with it or with the others. Where the panel's own triangles are as large as the
/// cage's, one at a corner that comes off can be on the other side of the tear.
#[test]
fn what_tears_off_goes_with_one_side_or_the_other() {
    let mut p = panel(STEEL);
    (p.x, p.t) = (p.cage.x.clone(), p.cage.t.clone());
    p.room.truncate(p.x.len());
    let away = Vec3::new(0.0, 0.0, -40.0);
    let mut torn = 0;
    for corner in 0..p.cage.x.len() {
        for way in [Vec3::Y, Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z] {
            let mut s = Sheet::new(&p);
            for k in 1..=10 {
                let u = k as f32 / 10.0;
                let mut x: Vec<Vec3> = p.cage.x.iter().map(|x| *x + away * u).collect();
                x[corner] += way * 0.4 * u;
                s.step(&x, &[], 6);
            }
            torn += s.torn.len();
            let from = |i: usize| s.x[i].distance(p.x[s.root(i)] + away);
            let most = (0..s.x.len()).map(from).fold(0.0, f32::max);
            assert!(
                most < 1.0,
                "corner {corner} drawn along {way}: a point is left {most:.1} m behind"
            );
        }
    }
    assert!(torn > 0);
}

/// A wheel that stands in the way of the end of a panel, which lies 6 cm to one side of its middle, comes `by`
/// closer. It turns, and so does its axle by a tenth of a radian.
fn driven(s: &mut Sheet, p: &Panel, by: f32) -> Wheel {
    let mut wheel = Wheel {
        middle: Vec3::new(0.96 + 0.33, 0.94, 0.24),
        axle: Vec3::Y,
        half: 0.1,
        radius: 0.325,
    };
    for k in 0..=12 {
        let u = k as f32 / 12.0;
        wheel.middle.x = 0.96 + 0.33 - by * u;
        wheel.axle = Quat::from_rotation_z(0.1 * u) * Vec3::Y;
        s.step(&p.cage.x, &[Guard::Wheel(wheel)], 24);
    }
    wheel
}

/// The nodes of the car do not know of the wheel, and go on into it. The sheet slides off its side.
#[test]
fn a_wheel_that_is_driven_into_a_sheet_bends_it_aside() {
    let p = panel(STEEL);
    let mut s = Sheet::new(&p);
    let wheel = driven(&mut s, &p, 0.2);
    let deep = |s: &Sheet| s.x.iter().map(|x| -wheel.off(*x).0).fold(0.0, f32::max);
    let would = deep(&Sheet::new(&p));
    let [whole, _] = s.whole();
    let sides =
        s.t.iter()
            .flat_map(|t| [0, 1, 2].map(|k| [t[k], t[(k + 1) % 3]].map(|i| i as usize)));
    let drawn = sides.map(|[a, b]| s.x[a].distance(s.x[b]) / p.x[a].distance(p.x[b]));
    let drawn = drawn.fold(0.0, f32::max);
    println!(
        "{:.1} mm in the wheel, {:.0} without it; {whole:.3} of its surface, drawn to {drawn:.2} at most",
        1e3 * deep(&s),
        1e3 * would
    );
    assert!(would > 0.02 && deep(&s) < 2e-3);
    assert!((whole - 1.0).abs() < 0.03 && drawn < 1.5 && s.torn.is_empty());
    // It hangs together: only what is by the wheel has gone from its place.
    let away = |(x, w): (&Vec3, &Vec3)| w.x < 0.5 && x.distance(*w) > 0.03;
    assert!(!s.x.iter().zip(&p.x).any(away));
}

#[test]
fn a_wheel_that_stays_away_changes_nothing() {
    let p = panel(STEEL);
    let away = Guard::Wheel(Wheel {
        middle: Vec3::new(0.5, 9.0, 0.2),
        axle: Vec3::X,
        half: 0.1,
        radius: 0.325,
    });
    let one = |guards: &[Guard]| {
        let mut s = Sheet::new(&p);
        for k in 1..=6 {
            let by = Vec3::new(1.0 - 0.015 * k as f32, 1.0, 1.0);
            let x: Vec<Vec3> = p.cage.x.iter().map(|x| *x * by).collect();
            s.step(&x, guards, 24);
        }
        s.x
    };
    assert_eq!(one(&[]), one(&[away]));
}

/// What is no sheet goes aside as a whole: a beam of a car whose end would be by the axle.
#[test]
fn a_beam_that_ends_in_a_wheel_is_put_aside_whole() {
    let (mut x, t) = grid(30, 4, 0.03);
    let wheel = Wheel {
        middle: Vec3::new(1.3, 0.97, 0.06),
        axle: Vec3::Y,
        half: 0.1,
        radius: 0.325,
    };
    let mut clear = Clear::new([&t[..]].into_iter());
    clear.put(&mut x, &[wheel]);
    assert_eq!(x, grid(30, 4, 0.03).0);
    let mut last = x.clone();
    for k in 1..=30 {
        let wheel = Wheel {
            middle: wheel.middle - Vec3::X * 0.01 * k as f32,
            ..wheel
        };
        let mut now = x.clone();
        clear.put(&mut now, &[wheel]);
        assert!(now.iter().all(|p| wheel.off(*p).0 > -2e-3), "{k}");
        let long = |t: &[u32; 3]| now[t[0] as usize].distance(now[t[1] as usize]);
        assert!(t.iter().all(|t| long(t) < 0.03 * 2.5), "{k}");
        // What is far from it stays.
        assert!(now[..5 * 10] == x[..5 * 10], "{k}");
        last = now;
    }
    assert!(last != x);
}

/// It is built elsewhere than it stands at first, and what is on the way there is not in its way.
#[test]
fn what_stands_between_where_a_sheet_is_built_and_where_it_is_does_nothing() {
    let p = panel(STEEL);
    let there = Vec3::new(0.0, 0.0, -3.0);
    let x: Vec<Vec3> = p
        .cage
        .x
        .iter()
        .map(|x| *x * Vec3::new(0.93, 1.0, 1.0) + there)
        .collect();
    let wheel = Guard::Wheel(Wheel {
        middle: Vec3::new(0.5, 0.5, -3.5),
        axle: Vec3::X,
        half: 0.1,
        radius: 0.325,
    });
    let wall = Guard::Block {
        middle: 0.5 * there + Vec3::new(0.5, 0.5, 0.0),
        half: Vec3::splat(0.9),
    };
    let mut s = Sheet::new(&p);
    s.step(&x, &[wheel, wall], 24);
    let far = s.off().fold(0.0, f32::max);
    assert!(far < 0.031, "{far} m from its place");
}

/// A long part that comes to stand across a wheel gets out of it by about as much as the wheel is wide.
#[test]
fn a_part_that_lies_across_a_wheel_is_not_thrown_away() {
    let (built, t) = grid(80, 4, 0.03);
    let mut clear = Clear::new([&t[..]].into_iter());
    let mut most = 0.0f32;
    for k in 0..=40 {
        let wheel = Wheel {
            middle: Vec3::new(1.2, 1.6 - 0.015 * k as f32, 0.06),
            axle: Quat::from_rotation_z(0.4) * Vec3::X,
            half: 0.1,
            radius: 0.325,
        };
        let mut now = built.clone();
        clear.put(&mut now, &[wheel]);
        let far = now.iter().zip(&built).map(|(a, b)| a.distance(*b));
        most = far.fold(most, f32::max);
        assert!(k == 0 || now.iter().all(|p| wheel.off(*p).0 > -5e-3), "{k}");
    }
    assert!(most > 0.1 && most < 0.65, "{most}");
}
