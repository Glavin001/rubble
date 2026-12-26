//! Things struck far harder than they can spring back from.
use engine_crash::model::{Tri, SKIN};
use engine_crash::{Material, Model, Sim};
use glam::DVec3;

const DT: f64 = 1.0 / 16_000.0;

/// The most a flat sheet can spring back at (m/s): it holds half its pressure at yield squared
/// over its stiffness in each m³, hemmed in on all sides.
fn spring(m: &Material) -> f64 {
    let hemmed = (1.0 - m.nu) / (1.0 - 2.0 * m.nu);
    let (pressure, stiff) = (
        m.flow.at(0.0).0 as f64 * hemmed,
        m.e * hemmed / (1.0 + m.nu),
    );
    pressure / (stiff * m.density).sqrt()
}

/// A plate of 0.4 m about to be thrown flat at a wall at `speed`, and its points.
fn plate(what: &Material, speed: f64) -> (Model, Vec<u32>) {
    let mut m = Model::default();
    let (wall, stuff) = (m.part("wall"), m.material(what.clone()));
    let far = [[-5.0, -5.0], [5.0, -5.0], [5.0, 5.0], [-5.0, 5.0]];
    let w = far.map(|[x, y]| m.point([x, y, 0.0]));
    m.fixed.extend(w);
    for v in [[w[0], w[1], w[2]], [w[0], w[2], w[3]]] {
        m.tris.push(Tri {
            v,
            thick: 1e-3,
            material: SKIN,
            part: wall,
        });
    }
    let part = m.part("plate");
    let (o, x, y) = ([-0.2, -0.2, 0.01], [0.4, 0.0, 0.0], [0.0, 0.4, 0.0]);
    let plate = m.sheet(o, x, y, 3, 3, 1e-3, stuff, part);
    for &i in &plate {
        m.velocity[i as usize] = [0.0, 0.0, -speed];
    }
    (m, plate)
}

/// How fast it comes back, and the books.
fn thrown(what: &Material, speed: f64) -> (f64, Sim) {
    let (m, plate) = plate(what, speed);
    let mut s = Sim::new(&m);
    for _ in 0..(0.012 / speed / DT) as usize + 60 {
        s.step(DT);
    }
    let kg: f64 = plate.iter().map(|&i| s.mass[i as usize]).sum();
    let mv: f64 = plate
        .iter()
        .map(|&i| s.mass[i as usize] * s.v[i as usize].z)
        .sum();
    (mv / kg, s)
}

/// Softly a plate bounces as it came. Hard, it comes back at what its metal can hold and no
/// faster, and what that leaves is booked as dents.
#[test]
fn a_plate_bounces_no_harder_than_it_can_spring() {
    for what in [Material::mild(), Material::plastic()] {
        let most = spring(&what);
        for share in [0.2, 0.5, 3.0, 10.0] {
            let speed = share * most;
            let (back, s) = thrown(&what, speed);
            let l = s.ledger;
            println!(
                "{} at {speed:.1} m/s comes back at {back:.1}, may at {most:.1}; dents {:.2} of {:.2} J, contact {:.1e}, gap {:.1e}",
                what.name, l.dented, l.start, l.contact, l.gap()
            );
            assert!(back > 0.0 && back < 1.02 * most.min(speed), "{back} m/s");
            if share < 1.0 {
                assert!(back > 0.9 * speed, "{back} of {speed} m/s");
                assert!(l.dented < 0.05 * l.start);
            } else {
                assert!(l.dented > 0.8 * l.start);
            }
            assert!(l.gap().abs() < 1e-5 * l.start && l.contact.abs() < 1e-6 * l.start);
        }
    }
}

/// A scrap of bumper caught between two engines that meet at 200 km/h each: neither the engines
/// nor the scrap may leave as if they were made of rubber.
#[test]
fn a_scrap_between_engines_is_not_shot_out() {
    let mut m = Model::default();
    let (steel, plastic) = (
        m.material(Material::mild()),
        m.material(Material::plastic()),
    );
    let (part, scrap) = (m.part("engines"), m.part("scrap"));
    let speed = 200.0 / 3.6;
    for way in [-1.0, 1.0] {
        // Neither square on nor in line, so the scrap has somewhere to go.
        let at = [0.31 * way, 0.04 * way, 0.03 * way];
        let (b, _) = m.block(at, [0.6, 0.5, 0.55], 245.0, 1e-3, part);
        let b = &mut m.bodies[b as usize];
        (b.velocity, b.metal) = ([-speed * way, 0.0, 0.0], Some(steel));
    }
    let (o, x, y) = ([0.0, -0.1, -0.1], [0.0, 0.2, 0.0], [0.0, 0.0, 0.2]);
    let caught = m.sheet(o, x, y, 2, 2, 3e-3, plastic, scrap);
    let mut s = Sim::new(&m);
    let mut top = 0.0f64;
    for _ in 0..800 {
        s.step(DT);
        let fast = caught.iter().map(|&i| s.v[i as usize].length());
        top = fast.fold(top, f64::max);
        let l = s.ledger;
        assert!(l.gap().abs() < 1e-3 * l.start, "energy from nowhere: {l:?}");
    }
    let l = s.ledger;
    let apart = (s.frames.all[1].v - s.frames.all[0].v).dot(DVec3::X);
    println!("scrap at most {top:.0} m/s, engines part at {apart:.1} m/s; {l:?}");
    // It may go as fast as the engines come together, and what it springs by besides.
    let most = 2.0 * speed + 2.0 * spring(&m.materials[plastic as usize]);
    assert!(top < most, "{top:.0} of {most:.0} m/s");
    assert!((0.0..0.2 * 2.0 * speed).contains(&apart), "{apart} m/s");
    assert!(l.contact.abs() < 1e-6 * l.start);
}

/// What has bounced away and falls back is not touched before it is there again, however often it
/// comes: a spring that kept a last bit of a blow would push it from where it turned back.
#[test]
fn nothing_pushes_through_the_air() {
    for speed in [0.7, 1.3, 2.9] {
        let (m, plate) = plate(&Material::mild(), speed);
        let mut s = Sim::new(&m);
        s.gravity.z = -200.0;
        let (mut high, mut turns, mut was) = (0.0f64, 0, 0.0);
        while s.time < 0.15 {
            let low = |s: &Sim| plate.iter().map(|&i| s.x[i as usize].z).fold(1.0, f64::min);
            let far = low(&s) > 2.5e-3;
            s.step(DT);
            high = high.max(low(&s));
            let up = s.v[plate[0] as usize].z;
            turns += (far && was > 0.0 && up <= 0.0) as u32;
            was = up;
            let push: f64 = s.contact.pressed(DT).iter().map(|p| p.2).sum();
            assert!(
                !far || low(&s) < 2.5e-3 || push == 0.0,
                "{push:.2} N from {:.1} mm away",
                low(&s) * 1e3
            );
        }
        println!(
            "at {speed} m/s it turned back {turns} times, up to {:.1} mm away",
            high * 1e3
        );
        assert!(turns > 2);
    }
}

/// A rigid piece that hangs on nothing lands on its corners, and they yield: from a metre up it
/// comes back a few centimetres, and lies still soon. One that is held springs.
#[test]
fn scrap_does_not_bounce_for_ever() {
    let mut m = Model::default();
    let steel = m.material(Material::mild());
    let (floor, part) = (m.part("floor"), m.part("scrap"));
    let (ground, _) = m.block([0.0, 0.0, -0.05], [2.0, 2.0, 0.1], 1.0, 1e-3, floor);
    m.bodies[ground as usize].fixed = true;
    let (scrap, _) = m.block([0.0, 0.0, 1.0], [0.12, 0.08, 0.03], 0.25, 1e-3, part);
    let b = &mut m.bodies[scrap as usize];
    (b.spin, b.metal) = ([3.0, 5.0, 1.0], Some(steel));
    let mut s = Sim::new(&m);
    s.gravity = DVec3::new(0.0, 0.0, -10.0);
    let (mut struck, mut high) = (false, 0.0f64);
    while s.time < 1.5 {
        s.step(DT);
        let f = &s.frames.all[1];
        struck |= f.v.z > 0.0;
        high = if struck { high.max(f.x.z) } else { high };
    }
    let l = s.ledger;
    println!(
        "back up to {:.0} mm, {:.1e} J left; {l:?}",
        high * 1e3,
        l.kinetic
    );
    assert!(high < 0.15, "{high}");
    assert!(l.kinetic < 1e-3, "{}", l.kinetic);
    assert!(l.gap().abs() < 1e-3 * l.outside.abs() && l.contact.abs() < 1e-3);
}
