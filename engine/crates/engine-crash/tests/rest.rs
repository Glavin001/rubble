//! What has come to rest stays there.

use engine_crash::model::{Anchor, Mount};
use engine_crash::{Material, Model, Sim};

const DT: f64 = 1.0 / 8000.0;

/// A block of steel.
fn block(m: &mut Model, at: [f64; 3], size: [f64; 3], kg: f64) -> u32 {
    let steel = m.material(Material::mild());
    let part = m.part("block");
    let b = m.block(at, size, kg, 1e-3, part).0;
    m.bodies[b as usize].metal = Some(steel);
    b
}

/// A block lies on the floor, pressed down by a spring that pulls it sideways too, with less than
/// friction holds. Something light is jammed against its side, so hard that only stops keep the
/// two apart, one every few steps. Each jolts the block; and it still must not walk.
#[test]
fn what_is_jammed_does_not_walk() {
    let mut m = Model::default();
    let floor = block(&mut m, [0.0, -0.1, 0.0], [4.0, 0.2, 4.0], 1.0);
    m.bodies[floor as usize].fixed = true;
    let lies = block(&mut m, [0.0, 0.0507, 0.0], [0.2, 0.1, 0.2], 3.0);
    // Leaning, so that it pushes a little down as well.
    let jams = block(&mut m, [0.1107, 0.07, 0.02], [0.02, 0.05, 0.05], 0.05);
    // Long soft springs: what they pull with hardly changes.
    let mut pull = |body: u32, at: [f64; 3], force: [f64; 3]| {
        let soft = 1e4;
        m.mounts.push(Mount {
            stiff: [soft, soft, soft, 0.0, 0.0, 0.0],
            drag: [10.0; 6],
            slack: [
                -force[0] / soft,
                -force[1] / soft,
                -force[2] / soft,
                0.0,
                0.0,
                0.0,
            ],
            ..Mount::rubber(
                [Anchor::Body(body), Anchor::Body(floor)],
                at,
                soft,
                Mount::FIRM,
                Mount::FIRM,
            )
        });
    };
    let (jam, down) = (3000.0, 4000.0);
    pull(jams, [0.1107, 0.07, 0.02], [-jam, 0.0, 0.0]);
    pull(lies, [0.0, 0.05, 0.0], [jam - 400.0, -down, 300.0]);
    let mut s = Sim::new(&m);
    s.gravity.y = -9.81;
    let run = |s: &mut Sim, t: f64| (0..(t / DT) as usize).for_each(|_| s.step(DT));
    run(&mut s, 0.2);
    let (at, stops) = (s.frames.all[1].x, s.contact.tally.stopped);
    run(&mut s, 0.4);
    let far = s.frames.all[1].x.distance(at);
    let stops = s.contact.tally.stopped - stops;
    println!("went {:.2} mm in 0.4 s; {stops} stops", far * 1e3);
    assert!(stops > 3200, "nothing jolts it");
    // Rubbed only before the stops, it goes 13 mm.
    assert!(far < 1e-3);
}

/// A heavy block is squeezed onto the floor so slowly that it sinks a little of the gap kept with
/// every step, and a damper takes what it then swings with. Whatever holds it up may not work for
/// that: opened again each time it had sunk, it made 4 W for as long as it was squeezed, and a pair
/// in a wreck 400.
#[test]
fn what_is_squeezed_makes_nothing() {
    let mut m = Model::default();
    let floor = block(&mut m, [0.0, -0.1, 0.0], [4.0, 0.2, 4.0], 1.0);
    m.bodies[floor as usize].fixed = true;
    // It starts nearer than the gap that is kept, a tenth of a millimetre, and has given nothing.
    let at = [0.0, 0.02503, 0.0];
    let lies = block(&mut m, at, [0.1, 0.05, 0.1], 140.0);
    let (soft, force) = (1e5, 14e3);
    m.mounts.push(Mount {
        stiff: [soft, soft, soft, 0.0, 0.0, 0.0],
        drag: [1e4; 6],
        slack: [0.0, force / soft, 0.0, 0.0, 0.0, 0.0],
        ..Mount::rubber(
            [Anchor::Body(lies), Anchor::Body(floor)],
            at,
            soft,
            Mount::FIRM,
            Mount::FIRM,
        )
    });
    let mut s = Sim::new(&m);
    let made: Vec<f64> = (0..5)
        .map(|_| {
            (0..1600).for_each(|_| s.step(DT));
            -s.ledger.contact
        })
        .collect();
    let gap = s.frames.all[1].x.y - 0.025;
    println!("made {made:.4?} J, held {:.1} microns apart", gap * 1e6);
    assert!(gap > 2e-5, "it sank");
    assert!((made[4] - made[0]).abs() < 0.02, "{made:?}");
}

/// A car's corner dropped on its strut goes as far as that lets it, is thrown back by the stop,
/// and settles; nothing is made or lost. A strut that is too weak for that lets go.
#[test]
fn a_strut_stops_at_its_travel() {
    let corner = |most: f64| {
        let mut m = Model::default();
        let hub = block(&mut m, [0.0, 0.0, 0.0], [0.2; 3], 40.0);
        m.bodies[hub as usize].fixed = true;
        let car = block(&mut m, [0.0, 1.0, 0.0], [0.5; 3], 400.0);
        m.bodies[car as usize].velocity = [0.0, -3.0, 0.0];
        let f = Mount::FIRM;
        m.mounts.push(Mount {
            stiff: [f, 27e3, f, f, f, f],
            most: [f, most, f, f, f, f],
            travel: [f, 0.1, f, f, f, f],
            slack: [0.0, 400.0 * 9.81 / 27e3, 0.0, 0.0, 0.0, 0.0],
            ..Mount::rubber(
                [Anchor::Body(hub), Anchor::Body(car)],
                [0.0, 0.7, 0.0],
                f,
                f,
                200.0,
            )
        });
        let mut s = Sim::new(&m);
        s.gravity.y = -9.81;
        let (mut far, mut gap): (f64, f64) = (0.0, 0.0);
        while s.time < 0.3 && !s.mounts[0].broken {
            s.step(DT);
            far = far.max(s.mounts[0].pose()[1].abs());
            gap = gap.max(s.ledger.gap().abs() / s.ledger.start);
        }
        (far, gap, s)
    };
    let (far, gap, s) = corner(Mount::FIRM);
    println!(
        "went {far:.4} m, books off by {gap:.1e}, now {:?}",
        s.mounts[0].pose()
    );
    assert!((0.1..0.105).contains(&far) && gap < 1e-2);
    let (far, gap, s) = corner(40e3);
    println!(
        "a weak one went {far:.4} m, gap {gap:.1e}, worked {:.0} J",
        s.mounts[0].worked
    );
    assert!(s.mounts[0].broken && gap < 1e-2);
}
