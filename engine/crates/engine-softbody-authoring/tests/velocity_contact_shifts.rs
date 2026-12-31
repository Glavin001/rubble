//! Velocity contact over twenty crashes that differ by millimetres. Moving one car 1 mm changes
//! the largest gain in a step from nothing to tens of joules, so no single crash shows whether
//! contact creates energy. Two cars, the 100 km/h head-on and the 60 km/h offset, the second car
//! 0 to 4 mm further over. Each crash runs 0.6 s, then both cars reverse for 1 s.
//!
//! `kit_offset_2mm` holds the 37.7 J step traced on 2026-12-30: a contact between a headlamp
//! support and the other car's fender kept its push after a rigid block changed its speed.
//! Write its offset as `0.9 + 0.002`. The literal `0.902` is the next f32, 60 nm away, and that
//! crash's worst step is 2.7 J.
//!
//! A pair may stay hooked by its own bent metal, but not by contact. One that has not driven apart is
//! towed: a pull that a recovery winch has must free it, under the same checks.
//!
//! The launches and timing are `production_reverse`'s, so the 0 mm runs match it. Contact here is
//! whatever velocity contact does by default. Add `-- --nocapture` to see every row.
use engine_softbody::explicit_beams::{ExplicitBeams, STEP};
use engine_softbody::explicit_contact::{Dat, ExplicitBeamsWorld};
use engine_softbody::explicit_drive::DriveInput;
use glam::Vec3;

#[path = "stock_kit/launch.rs"]
mod launch;
#[path = "continuous_backs_apart/historical_launch.rs"]
mod legacy;
mod stock_kit;

const CRASH: usize = 1200;
const REVERSE: usize = 2000;
/// The most contact may add in one step (J). Zero is the physics; this allows for rounding.
const GAIN: f64 = 0.01;
/// Reported, not graded (J).
const NOTABLE: f64 = 0.001;
/// Two touching cars are at most about 4.7 m apart, centre to centre.
const APART: f32 = 6.0;
/// A heavy recovery winch pulls 90 kN (N); how fast the tow gets there (N/s).
const WINCH: f32 = 90e3;
const TOW_RATE: f32 = 90e3;

/// Contact's work and failures over some steps.
#[derive(Default)]
struct Tally {
    peak: f64,
    at: usize,
    gained: f64,
    notable: usize,
    net: f64,
    crossed_steps: usize,
    unresolved: u64,
    blocks: u64,
}

impl Tally {
    fn step(&mut self, w: &mut ExplicitBeamsWorld, step: usize) {
        let before = w.continuous.as_ref().unwrap().total.contact_work;
        w.step();
        let d = w.continuous.as_ref().unwrap();
        let work = d.total.contact_work - before;
        assert!(work.is_finite(), "step {step}");
        if work > self.peak {
            (self.peak, self.at) = (work, step);
        }
        self.gained += work.max(0.);
        self.notable += usize::from(work > NOTABLE);
        self.net += work;
        self.unresolved += d.last.ccd.unresolved;
        self.blocks += d.last.ccd.rigid_projections;
        self.crossed_steps += usize::from(w.mesh_crossings() > 0);
    }

    fn row(&self) -> String {
        format!(
            "peak {:.6} J at step {}, gains {:.6} J ({} steps over {NOTABLE} J), removed {:.3} kJ, \
             steps with crossings {}, unresolved {}, rigid blocks {}",
            self.peak,
            self.at,
            self.gained,
            self.notable,
            -self.net / 1e3,
            self.crossed_steps,
            self.unresolved,
            self.blocks
        )
    }
}

fn kit(kmh: f32, offset: f32) -> (ExplicitBeams, ExplicitBeams) {
    let car = stock_kit::template();
    let spawn = launch::launcher(&car, kmh, false);
    let mut peer = spawn(-1.).0;
    peer.origin.x += offset;
    (spawn(1.).0, peer)
}

fn centre(s: &ExplicitBeams) -> Vec3 {
    let m: f32 = s.nodes.iter().map(|n| n.mass).sum();
    s.origin + s.nodes.iter().map(|n| n.pos * n.mass).sum::<Vec3>() / m
}

/// Pull the cars straight apart, the same on every kilogram so that the pull itself bends nothing, harder
/// and harder to [`WINCH`] and then one second at that. How far apart they end.
fn tow(name: &str, w: &mut ExplicitBeamsWorld, t: &mut Tally) -> f32 {
    for car in &mut w.vehicles {
        car.set_drive_input(DriveInput::default());
    }
    let mass = [0, 1].map(|v| w.vehicles[v].nodes.iter().map(|n| n.mass).sum::<f32>());
    let ramp = (WINCH / TOW_RATE / STEP) as usize;
    let mut distance = 0.;
    for step in 1..=ramp + (1. / STEP) as usize {
        let line = centre(&w.vehicles[1]) - centre(&w.vehicles[0]);
        distance = line.length();
        let pull = (TOW_RATE * STEP * step as f32).min(WINCH);
        if step % 200 == 0 || distance > APART {
            println!(
                "{name} · towed with {:.0} kN · {distance:.2} m apart",
                pull / 1e3
            );
        }
        if distance > APART {
            break;
        }
        for (v, way) in [(0, -1.), (1, 1.)] {
            for n in &mut w.vehicles[v].nodes {
                n.force += line / distance * (way * pull * n.mass / mass[v]);
            }
        }
        t.step(w, CRASH + REVERSE + step);
    }
    distance
}

fn crash(name: &str, (a, b): (ExplicitBeams, ExplicitBeams)) {
    assert_eq!((engine_softbody::STEP_DIV, STEP), (1, 0.0005));
    let mut w = ExplicitBeamsWorld::new(vec![a, b]);
    let mut contact = Dat::new(0.08, 0.85);
    contact.velocity = true;
    contact.measure_energy = true;
    assert!(contact.self_contact);
    w.continuous = Some(contact);
    w.enable_ledger();
    let start = w.ledger.as_ref().unwrap().kinetic;
    assert_eq!(w.mesh_crossings(), 0, "crossed before the crash");

    let (mut hit, mut back) = (Tally::default(), Tally::default());
    for step in 1..=CRASH {
        hit.step(&mut w, step);
    }
    for car in &mut w.vehicles {
        car.set_drive_input(DriveInput {
            forward: -1.,
            ..Default::default()
        });
    }
    for step in CRASH + 1..=CRASH + REVERSE {
        back.step(&mut w, step);
    }
    let mut distance = centre(&w.vehicles[0]).distance(centre(&w.vehicles[1]));
    let mut towed = Tally::default();
    if distance <= APART {
        println!("{name} · hooked · {distance:.2} m apart after reverse");
        distance = tow(name, &mut w, &mut towed);
    }
    let work = w.continuous.as_ref().unwrap().total.contact_work;
    let ledger = w.ledger.as_ref().unwrap().w_continuous;
    println!(
        "{name} · crash · {} · {:.2}% of {:.1} kJ",
        hit.row(),
        -100. * hit.net / start,
        start / 1e3
    );
    println!("{name} · reverse · {} · {distance:.2} m apart", back.row());

    let mut wrong = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            wrong.push(what);
        }
    };
    // The step meter against the independent one, as in `continuous_backs_apart`.
    check(
        (work - ledger).abs() < 0.01,
        format!("meters disagree: {work} and {ledger} J"),
    );
    for (when, t) in [("crash", &hit), ("reverse", &back), ("tow", &towed)] {
        check(
            t.peak <= GAIN,
            format!("{when}: contact added {:.6} J in step {}", t.peak, t.at),
        );
        check(
            t.crossed_steps == 0,
            format!("{when}: crossed in {} steps", t.crossed_steps),
        );
        check(
            t.unresolved == 0,
            format!("{when}: {} unresolved contacts", t.unresolved),
        );
        check(t.blocks == 0, format!("{when}: {} rigid blocks", t.blocks));
    }
    check(
        distance > APART,
        format!("only {distance:.2} m apart after reverse and a tow"),
    );
    assert!(wrong.is_empty(), "{name}: {}", wrong.join("; "));
}

macro_rules! crashes {
    ($($name:ident: $cars:path, $kmh:literal, $offset:expr;)*) => {$(
        #[test]
        fn $name() {
            crash(stringify!($name), $cars($kmh, $offset));
        }
    )*};
}
crashes! {
    kit_head_on_0mm: kit, 100., 0.;
    kit_head_on_1mm: kit, 100., 0.001;
    kit_head_on_2mm: kit, 100., 0.002;
    kit_head_on_3mm: kit, 100., 0.003;
    kit_head_on_4mm: kit, 100., 0.004;
    kit_offset_0mm: kit, 60., 0.9;
    kit_offset_1mm: kit, 60., 0.9 + 0.001;
    kit_offset_2mm: kit, 60., 0.9 + 0.002;
    kit_offset_3mm: kit, 60., 0.9 + 0.003;
    kit_offset_4mm: kit, 60., 0.9 + 0.004;
    legacy_head_on_0mm: legacy::generated, 100., 0.;
    legacy_head_on_1mm: legacy::generated, 100., 0.001;
    legacy_head_on_2mm: legacy::generated, 100., 0.002;
    legacy_head_on_3mm: legacy::generated, 100., 0.003;
    legacy_head_on_4mm: legacy::generated, 100., 0.004;
    legacy_offset_0mm: legacy::generated, 60., 0.9;
    legacy_offset_1mm: legacy::generated, 60., 0.9 + 0.001;
    legacy_offset_2mm: legacy::generated, 60., 0.9 + 0.002;
    legacy_offset_3mm: legacy::generated, 60., 0.9 + 0.003;
    legacy_offset_4mm: legacy::generated, 60., 0.9 + 0.004;
}
