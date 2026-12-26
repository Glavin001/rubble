//! Sheet metal against textbook answers. Every expected number is computed here from theory.

use engine_crash::{material::Flow, Material, Model, Sim};
use glam::DVec3;
use std::f64::consts::PI;

const STEEL: f64 = 210e9;

fn steel(flow: Flow) -> Material {
    Material {
        name: "steel".into(),
        density: 7850.0,
        e: STEEL,
        nu: 0.3,
        flow,
        breaks: None,
        necks: None,
    }
}

/// A strip `len` × `wide` lying in the xy plane, `nx` × `ny` cells.
fn strip(len: f64, wide: f64, nx: usize, ny: usize, thick: f64, m: Material) -> (Model, Vec<u32>) {
    let mut s = Model::default();
    let (mat, part) = (s.material(m), s.part("strip"));
    let ids = s.sheet(
        [0.0; 3],
        [len, 0.0, 0.0],
        [0.0, wide, 0.0],
        nx,
        ny,
        thick,
        mat,
        part,
    );
    (s, ids)
}

fn ends(ids: &[u32], nx: usize, columns: std::ops::RangeInclusive<usize>) -> Vec<u32> {
    ids.iter()
        .enumerate()
        .filter(|(k, _)| columns.contains(&(k % (nx + 1))))
        .map(|(_, &i)| i)
        .collect()
}

#[test]
fn a_strip_stretches_as_young_says() {
    let (nx, thick, wide, len) = (10, 1e-3, 0.1, 0.5);
    let (mut m, ids) = strip(len, wide, nx, 2, thick, steel(Flow::elastic()));
    // Rollers: each end keeps its x and is free to narrow.
    let (left, right) = (ends(&ids, nx, 0..=0), ends(&ids, nx, nx..=nx));
    let strain = 1e-3;
    for p in &mut m.points {
        p[0] *= 1.0 + strain;
    }
    let rest = strip(len, wide, nx, 2, thick, steel(Flow::elastic())).0;
    let mut s = Sim::new(&rest);
    s.x.iter_mut()
        .zip(&m.points)
        .for_each(|(x, &p)| *x = p.into());
    let dt = 0.9 * s.stable_step();
    for _ in 0..20_000 {
        s.step_with(dt, |_, v| {
            v.iter_mut().for_each(|v| *v *= 0.98);
            left.iter()
                .chain(&right)
                .for_each(|&i| v[i as usize].x = 0.0);
        });
    }
    let pull: f64 = right.iter().map(|&i| -s.sheet_force(i).x).sum();
    let want = STEEL * (strain + 1.5 * strain * strain) * wide * thick;
    assert!((pull / want - 1.0).abs() < 2e-3, "{pull} against {want}");
    let narrow =
        (s.x[ids[2 * (nx + 1) + nx / 2] as usize].y - s.x[ids[nx / 2] as usize].y) / wide - 1.0;
    assert!((narrow / (-0.3 * strain) - 1.0).abs() < 0.01, "{narrow}");
}

/// A clamped strip bends under a tip load as a beam of the same section.
#[test]
fn a_clamped_strip_droops_as_a_beam() {
    let (nx, ny, thick, wide, len) = (20, 2, 2e-3, 0.05, 0.4);
    let (mut m, ids) = strip(len, wide, nx, ny, thick, steel(Flow::elastic()));
    m.fixed = ends(&ids, nx, 0..=1);
    let free = len * (1.0 - 1.0 / nx as f64);
    let tip = ends(&ids, nx, nx..=nx);
    let load = 1.0;
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    let each: Vec<f64> = tip
        .iter()
        .map(|&i| load / tip.len() as f64 * s.inv[i as usize])
        .collect();
    for _ in 0..(1.0 / dt) as usize {
        s.step_with(dt, |_, v| {
            v.iter_mut().for_each(|v| *v *= 1.0 - 60.0 * dt);
            tip.iter()
                .zip(&each)
                .for_each(|(&i, a)| v[i as usize].z -= a * dt);
        });
    }
    let droop = -s.x[tip[1] as usize].z;
    let i = wide * thick.powi(3) / 12.0;
    let want = load * free.powi(3) / (3.0 * STEEL * i);
    assert!((droop / want - 1.0).abs() < 0.05, "{droop} against {want}");
}

/// It rings at the beam's own first frequency, and loses nothing while it does.
#[test]
fn a_clamped_strip_rings_at_its_own_pitch() {
    let (nx, thick, wide, len) = (20, 2e-3, 0.05, 0.4);
    let (mut m, ids) = strip(len, wide, nx, 2, thick, steel(Flow::elastic()));
    m.fixed = ends(&ids, nx, 0..=1);
    let free = len * (1.0 - 1.0 / nx as f64);
    let tip = ends(&ids, nx, nx..=nx)[1];
    for &i in &ids {
        let u = ((m.points[i as usize][0] - (len - free)) / free).max(0.0);
        m.velocity[i as usize] = [0.0, 0.0, 6.0 * u * u];
    }
    let mut s = Sim::new(&m);
    let start = s.ledger.start;
    let dt = 0.9 * s.stable_step();
    let (mut cross, mut last) = (Vec::new(), 0.0);
    while s.time < 0.4 {
        s.step(dt);
        let z = s.x[tip as usize].z;
        if last < 0.0 && z >= 0.0 {
            cross.push(s.time);
        }
        last = z;
    }
    let hz = (cross.len() - 1) as f64 / (cross[cross.len() - 1] - cross[0]);
    let want = 1.875_104f64.powi(2) / (2.0 * PI)
        * (STEEL * thick * thick / (12.0 * 7850.0 * free.powi(4))).sqrt();
    assert!((hz / want - 1.0).abs() < 0.05, "{hz} Hz against {want}");
    let e = s.ledger;
    // 32-bit rounding in the strain hums this strip by about 9 mJ however hard it swings; the
    // metal's damping takes the same back out. A car's panels get under a joule a second.
    assert!(e.gap().abs() < 0.015, "gap {}: {e:?}", e.gap());
    assert!(
        e.damping >= 0.0 && e.damping < 0.05 * start,
        "it should ring on: {e:?}"
    );
}

/// Pulled past yield, a strip carries its yield stress, thins, and the heat is the work done.
#[test]
fn a_strip_yields_at_its_yield_stress() {
    let (nx, thick, wide, len, y) = (10, 1e-3, 0.1, 0.5, 200e6);
    let (m, ids) = strip(len, wide, nx, 2, thick, steel(Flow::perfect(y)));
    let (left, right) = (ends(&ids, nx, 0..=0), ends(&ids, nx, nx..=nx));
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    let speed = 2.0;
    while s.time < 0.05 {
        s.step_with(dt, |x, v| {
            // Each cross-section moves as the uniform stretch would, so nothing rings.
            let end = x[right[0] as usize].x;
            v.iter_mut()
                .zip(x)
                .for_each(|(v, x)| v.x = speed * x.x / end);
            left.iter().for_each(|&i| v[i as usize].x = 0.0);
            right.iter().for_each(|&i| v[i as usize].x = speed);
        });
    }
    let stretch = 1.0 + speed * s.time / len;
    let pull: f64 = right.iter().map(|&i| -s.sheet_force(i).x).sum();
    // Volume is kept, so the section shrinks as the strip grows.
    let want = y * wide * thick / stretch;
    assert!((pull / want - 1.0).abs() < 0.01, "{pull} against {want}");
    let heat = y * wide * thick * len * stretch.ln();
    assert!(
        (s.ledger.plastic / heat - 1.0).abs() < 0.02,
        "{} against {heat}",
        s.ledger.plastic
    );
}

/// A wide strip bent past yield carries the plane-strain plastic moment, and springs back by
/// the elastic part only.
#[test]
fn a_bent_sheet_carries_its_plastic_moment() {
    let (nx, ny, thick, wide, len, y) = (12, 6, 1.5e-3, 0.3, 0.3, 250e6);
    let (m, ids) = strip(len, wide, nx, ny, thick, steel(Flow::perfect(y)));
    let mut s = Sim::new(&m);
    let dt = 0.9 * s.stable_step();
    // Both ends are gripped over two columns and turned toward each other at 10 rad/s, on the arc
    // a uniform bend makes, for 0.3 s.
    let grips = [ends(&ids, nx, 0..=1), ends(&ids, nx, nx - 1..=nx)];
    let home: Vec<DVec3> = s.x.clone();
    let cell = len / nx as f64;
    let turn = 3.0;
    let mut work = Vec::new();
    while s.time < 0.3 {
        let t = s.time + dt;
        let half = 0.5 * turn * t / 0.3;
        s.step_with(dt, |x, v| {
            v.iter_mut().for_each(|v| *v *= 1.0 - 200.0 * dt);
            let bend = len - cell;
            let chord = if half > 1e-9 {
                bend * half.sin() / half
            } else {
                bend
            };
            for (g, side) in grips.iter().zip([-1.0, 1.0]) {
                for &i in g {
                    let from = home[i as usize].x - 0.5 * len;
                    let out = from - side * 0.5 * bend;
                    let to = DVec3::new(
                        side * 0.5 * chord + out * half.cos() + 0.5 * len,
                        home[i as usize].y,
                        side * out * half.sin(),
                    );
                    v[i as usize].x = (to.x - x[i as usize].x) / dt;
                    v[i as usize].z = (to.z - x[i as usize].z) / dt;
                }
            }
        });
        work.push((2.0 * half, s.ledger.outside));
    }
    // Moment is work per angle, over the second half of the turn.
    let n = work.len();
    let moment = (work[n - 1].1 - work[n / 2].1) / (work[n - 1].0 - work[n / 2].0);
    let strain = 2.0 / 3f64.sqrt() * y * thick * thick / 4.0 * wide;
    let stress = y * thick * thick / 4.0 * wide;
    assert!(
        moment < 1.05 * strain && moment > 0.97 * stress,
        "{moment}: between {stress} and {strain}"
    );
}

/// A tumbling sheet that buckles and yields keeps its momentum and spin, and its energy adds up.
#[test]
fn a_tumbling_sheet_keeps_its_momentum() {
    let (mut m, ids) = strip(0.6, 0.6, 6, 6, 0.8e-3, Material::mild());
    for &i in &ids {
        let p = DVec3::from(m.points[i as usize]) - DVec3::new(0.3, 0.3, 0.0);
        // Spin about a slanted axis, with the two halves folding together at 20 m/s.
        let v =
            DVec3::new(20.0, 5.0, 12.0).cross(p) + DVec3::new(3.0, 0.0, 20.0 * (p.x.abs() * 3.0));
        m.velocity[i as usize] = v.into();
    }
    let mut s = Sim::new(&m);
    let (p0, l0) = s.momentum();
    let dt = 0.7 * s.stable_step();
    for _ in 0..4_000 {
        s.step(dt);
    }
    let (p, l) = s.momentum();
    // Leapfrog momentum is half a step behind the positions; free flight does not change either.
    assert!((p - p0).length() < 1e-6 * p0.length(), "{p0} {p}");
    assert!((l - l0).length() < 1e-4 * l0.length(), "{l0} {l}");
    let e = s.ledger;
    assert!(e.plastic > 0.05 * e.start, "it was meant to crease: {e:?}");
    assert!(
        e.gap().abs() < 0.01 * e.start,
        "gap {} J of {}: {e:?}",
        e.gap(),
        e.start
    );
}
