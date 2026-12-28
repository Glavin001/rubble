//! Crashes a built car (see the `car` example): `crash CAR.model.json [wall pole headon ...]
//! [speed=KMH] [rate=HZ] [run=N] [ms=T] [cores=N] [frames=N] [check=N] [out=DIR] [pulse=FILE]
//! [rest=1] [tow=G from=T by=M] [joints=1] [calm=HZ]`. How many cores makes no difference to the
//! result. With `calm` it takes so many steps a second while metal hardly bends ([`Pace`]).
//!
//! With `check=1` the independent checker is asked after every step whether anything crossed, or
//! after every `check`th, and at every moment recorded whether anything stands in anything else;
//! without, nobody is. With `rest=1` it goes on until the wrecks lie still, or for `ms` if they
//! never do. It is as heavy as the car that was tested so, unless `all=KG` tells how heavy it is with
//! two people of `each=KG` in it, or `empty=1` that nobody is. `tow` then drags them back the way they came with so many times their weight until
//! each has gone `by` metres; without `rest`, from time `from` (ms) to the end. `joints=1` lists the
//! joints that came apart and the mounts that broke, and when.
use engine_crash::{
    contact::Tally,
    crew::Crew,
    crossing::{standing, Before},
    model::{Anchor, Tri},
    pace::Pace,
    Ledger, Model, Sim,
};
use engine_crash_lab::{
    barrier,
    car::laden::{laden, Load},
    car::people::Place,
    car::RATE,
    crash::{self, Crash},
    pulse::{smooth, Pulse, REAL_56},
    record::Recording,
    wreck::{self, Rest, Wreck},
};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};
use std::iter::repeat_n;
use std::path::Path;
use std::time::Instant;

/// The time between two pictures at most (s): the page shows thirty a second, so nothing goes
/// faster on it than it did.
const PICTURE: f64 = 1.0 / 30.0;

struct Options(Vec<String>);
impl Options {
    fn text(&self, k: &str) -> Option<&str> {
        let named = |a: &String| a.split_once('=').is_some_and(|(n, _)| n == k);
        let of = self.0.iter().find(|a| named(a))?;
        Some(&of[k.len() + 1..])
    }
    fn num(&self, k: &str, d: f64) -> f64 {
        self.text(k).map_or(d, |v| v.parse().unwrap())
    }
}

/// What the independent checker found.
#[derive(Default)]
struct Checked {
    /// Steps between looks; 0 for none.
    every: usize,
    steps: usize,
    crossed: usize,
    missed: usize,
    /// Pairs built into one another, as an engine and its mounts; and those that have stood
    /// through each other since, from when on (s). Triangles go by the points they were made of.
    joined: BTreeSet<[[u32; 3]; 2]>,
    through: BTreeMap<[[u32; 3]; 2], f64>,
    moments: usize,
}

impl Checked {
    /// What stands through what now?
    fn stand(&mut self, s: &Sim) {
        for p in stand(&s.contact.awake(&s.faces()), &s.x) {
            let p = p.map(|t| t.map(|i| s.made(i)));
            if !self.joined.contains(&p) {
                self.through.entry(p).or_insert(s.time);
            }
        }
        self.moments += 1;
    }
}

/// Which triangles go through each other.
fn stand<'a>(tris: &'a [[u32; 3]], x: &[DVec3]) -> impl Iterator<Item = [[u32; 3]; 2]> + 'a {
    let all = standing(tris, x).into_iter();
    all.map(|p| p.map(|t| tris[t as usize]))
}

struct Run<'a> {
    set: &'a Crash,
    s: Sim,
    /// The time between two readings (s), which is the shortest step's; how long the next step
    /// is (s), and how many readings there were before the last.
    dt: f64,
    pace: Pace,
    long: f64,
    had: Option<usize>,
    /// How many points there were after the last step.
    torn: usize,
    film: Recording,
    pulse: Pulse,
    /// The books as the wrecks began to be dragged apart, which is no part of the crash.
    crashed: Option<Ledger>,
    /// How fast the cart goes the way it looks, if there is one, and the first car that way.
    cart: Option<[Pulse; 2]>,
    /// The points of what it is thrown at, and how hard that is pushed at each step (N).
    barrier: Vec<u32>,
    force: Vec<f64>,
    /// The same of its load cells: of a pole's by their height, of a wall's by [`region`].
    cells: BTreeMap<String, (Vec<u32>, Vec<f64>)>,
    checked: Checked,
    /// When they first touched (s).
    touch: Option<f64>,
    /// The time spent stepping, and the most energy unaccounted for.
    spent: f64,
    worst: f64,
    /// The most energy contact itself has made (J); it should make none.
    made: f64,
    last: (usize, f64, Tally),
    /// How many spots each joint had, and when it lost its last.
    seams: Vec<(usize, Option<f64>)>,
    /// When each mount broke.
    mounts: Vec<Option<f64>>,
    tracks: Vec<Track>,
}

/// Bodies followed by a name, with the time, speed forwards and place of each step.
type Track = (String, Vec<u32>, Vec<(f64, f64, f64)>);

/// When what was followed is printed (ms after the first touch).
const PRINT: [f64; 19] = [
    5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0,
    90.0, 100.0, 120.0,
];

/// When a barrier's cells are printed (ms after the first touch).
const CELL_AT: [f64; 14] = [
    10., 15., 20., 25., 30., 35., 40., 45., 50., 55., 60., 70., 80., 100.,
];

/// Which of a barrier's load cells its point at `p` is, or which part of a wall: before the
/// rails, between or outside them, and under, at or over their height.
fn region(barrier: Option<&str>, [x, y, _]: [f64; 3]) -> Option<String> {
    let of = |v: f64, at: [f64; 2], names: [&'static str; 3]| {
        names[at.iter().filter(|&&a| v > a).count()]
    };
    match barrier? {
        "pole" => Some(format!("{:4.0} mm up", y * 1e3)),
        "wall" => Some(format!(
            "{} {}",
            of(y, [0.33, 0.58], ["1 low", "2 rails' height", "3 high"]),
            of(x.abs(), [0.375, 0.625], ["middle", "rails", "outside"]),
        )),
        _ => None,
    }
}

impl<'a> Run<'a> {
    fn new(set: &'a Crash, o: &Options) -> Self {
        let m = &set.model;
        let mut s = Sim::new(m);
        s.gravity.y = -9.81;
        s.air = 1.2;
        s.crew = Crew::new(o.num("cores", 1.0) as usize);
        let dt = 1.0 / o.num("rate", RATE);
        s.fit(dt);
        let note = "The Kit's midsize sedan in the new solver";
        let mut film = Recording::new(&set.title, note, m);
        film.view = set.view.clone();
        film.paint_cars();
        set.cars.iter().for_each(|c| film.car(&c.points));
        let tris: Vec<[u32; 3]> = m.tris.iter().map(|t| t.v).collect();
        let name = |t: &Tri| &m.parts[t.part as usize];
        let own = |t: &&Tri| set.barrier.is_some_and(|b| name(t).starts_with(b));
        let barrier: BTreeSet<u32> = m.tris.iter().filter(own).flat_map(|t| t.v).collect();
        let barrier: Vec<u32> = barrier.into_iter().collect();
        let mut cells: BTreeMap<String, (Vec<u32>, Vec<f64>)> = BTreeMap::new();
        for &p in &barrier {
            if let Some(cell) = region(set.barrier, m.points[p as usize]) {
                cells.entry(cell).or_default().0.push(p);
            }
        }
        Run {
            checked: Checked {
                every: o.num("check", 0.0) as usize,
                joined: stand(&tris, &s.x).collect(),
                ..Default::default()
            },
            pulse: Pulse::new(m, set.seat, -set.cars[0].back, dt).unwrap(),
            crashed: None,
            cart: set.cart.map(|(body, way)| {
                let car = Pulse::new(m, set.seat, way, dt).unwrap();
                [Pulse::on(vec![body], way, dt), car]
            }),
            barrier,
            force: Vec::new(),
            cells,
            last: (0, 0.0, s.contact.tally),
            seams: s.joints.seams.iter().map(|j| (j.holds(), None)).collect(),
            mounts: vec![None; s.mounts.len()],
            tracks: Vec::new(),
            touch: None,
            spent: 0.0,
            worst: 0.0,
            made: 0.0,
            set,
            s,
            dt,
            pace: Pace::new(dt, dt.max(1.0 / o.num("calm", f64::MAX))),
            long: dt,
            had: None,
            torn: set.model.points.len(),
            film,
        }
    }
    fn frame(&mut self) {
        self.film.frame(&self.s);
        let c = &mut self.checked;
        if c.every > 0 {
            c.stand(&self.s);
        }
    }
    /// How many readings there have been before now.
    fn read(&self) -> usize {
        (self.s.time / self.dt + 0.01) as usize
    }
    /// Whether every so manieth reading is due: one is now, or was since the last step began.
    fn passed(&self, every: usize) -> bool {
        self.had.is_none_or(|had| had / every < self.read() / every)
    }
    /// One step. False if energy came from nowhere.
    fn step(&mut self) -> bool {
        let look = self.checked.every > 0 && self.passed(self.checked.every);
        self.had = Some(self.read());
        let (s, c) = (&mut self.s, &mut self.checked);
        if self.crashed.is_none() {
            self.pulse.read(s);
            self.cart.iter_mut().flatten().for_each(|p| p.read(s));
        }
        let dt = self.long;
        let was = look.then(|| Before::of(s));
        let t = Instant::now();
        s.step(dt);
        self.spent += t.elapsed().as_secs_f64();
        let given = |f, &i: &u32| f + s.contact.given[i as usize];
        let push = self.barrier.iter().fold(DVec3::ZERO, given);
        let force = |push: DVec3| -push.dot(self.set.cars[0].back) / dt;
        let read = ((s.time / self.dt).round() as usize).saturating_sub(self.force.len());
        self.force.extend(repeat_n(force(push), read));
        for (points, all) in self.cells.values_mut() {
            all.extend(repeat_n(
                force(points.iter().fold(DVec3::ZERO, given)),
                read,
            ));
        }
        // Tyres that slide on the ground rub too.
        let met = match self.set.barrier {
            Some(_) => push != DVec3::ZERO,
            None => s.ledger.friction + s.ledger.pressed > 1.0,
        };
        if met && self.touch.is_none() {
            self.touch = Some(s.time);
        }
        for (_, on, seen) in &mut self.tracks {
            let of = |b: &u32| {
                let f = &s.frames.all[s.frames.parts[*b as usize].frame as usize];
                let r = f.stands * (DVec3::from(self.set.model.bodies[*b as usize].at) - f.home);
                (f.v + f.spin.cross(r)).z
            };
            let v = on.iter().map(of).sum::<f64>() / on.len() as f64;
            let z = seen.last().map_or(0.0, |l| l.2 + v * dt);
            seen.push((s.time, v, z));
        }
        for (j, (_, gone)) in s.joints.seams.iter().zip(&mut self.seams) {
            if j.holds() == 0 && gone.is_none() {
                *gone = Some(s.time);
            }
        }
        for (h, gone) in s.mounts.iter().zip(&mut self.mounts) {
            if h.broken && gone.is_none() {
                *gone = Some(s.time);
            }
        }
        let torn = s.x.len() - self.torn;
        if let Some(was) = was {
            c.steps += 1;
            c.crossed += was.crossed(s).len();
            for (v, gap) in was.overlooked(s) {
                c.missed += 1;
                let of = v.map(|i| s.made(i));
                println!(
                    "overlooked at {:.4} ms: {v:?}, made as {of:?}, {gap:e} m apart, at {}",
                    s.time * 1e3,
                    s.x[v[0] as usize]
                );
            }
        }
        if torn > 0 {
            self.torn = s.x.len();
            let new = s.tears.all.iter().rev().take(torn);
            let ours = new.filter(|t| self.barrier.contains(&s.made(t.from)));
            self.barrier
                .extend(ours.map(|t| t.new).collect::<Vec<u32>>());
        }
        if look {
            c.stand(s);
        }
        let l = s.ledger;
        self.worst = self.worst.max(l.gap().abs());
        self.made = self.made.max(-l.contact);
        l.kinetic.is_finite() && l.gap().abs() < 0.5 * l.start
    }
    fn report(&mut self) {
        let (s, c) = (&self.s, &self.checked);
        let (l, t, busy) = (s.ledger, s.contact.tally, s.contact.busy());
        let (steps, spent, was) = self.last;
        let n = (s.steps as usize - steps).max(1) as f64;
        let checked = if c.every > 0 {
            format!(
                "crossed {}, overlooked {}, through each other {}",
                c.crossed,
                c.missed,
                c.through.len()
            )
        } else {
            "crossings not checked".into()
        };
        println!(
            "{:6.1} ms: moving {:6.1} bent {:6.1} sprung {:5.1} rubbed {:5.1} dented {:5.1} rung {:5.1} contact {:6.2} gap {:6.2} kJ; {:4.0} µs a step, {:.0} pressing, {:.0} stops, {:.1} rounds, {} splits, {busy:?}, let go {:?}, {checked}",
            s.time * 1e3, l.kinetic / 1e3, l.plastic / 1e3, (l.elastic + l.pressed) / 1e3, l.friction / 1e3, l.dented / 1e3, l.damping / 1e3, l.contact / 1e3, l.gap() / 1e3,
            (self.spent - spent) / n * 1e6, (t.pressing - was.pressing) as f64 / n, (t.stopped - was.stopped) as f64 / n, (t.rounds - was.rounds) as f64 / n, t.splits, s.joints.torn
        );
        self.last = (s.steps as usize, self.spent, t);
    }
    /// What every body is part of.
    fn names(&self) -> Vec<String> {
        let m = &self.set.model;
        let mut on: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); m.bodies.len()];
        for l in &m.members {
            l.ends.iter().for_each(|&e| {
                on[e as usize].insert(l.part);
            });
        }
        // What is no member goes by the sheets on it, and by its skin if it has none.
        for skin in [false, true] {
            let mut of = vec![None; m.points.len()];
            for t in m
                .tris
                .iter()
                .filter(|t| (t.material == engine_crash::model::SKIN) == skin)
            {
                t.v.iter().for_each(|&p| of[p as usize] = Some(t.part));
            }
            let lone: Vec<bool> = on.iter().map(|o| o.is_empty()).collect();
            for t in m.ties.iter().filter(|t| lone[t.body as usize]) {
                on[t.body as usize].extend(of[t.point as usize]);
            }
        }
        let name = |o: &BTreeSet<u16>| {
            let all: Vec<&str> = o.iter().map(|&p| &*m.parts[p as usize]).collect();
            all.join("+")
        };
        on.iter().map(name).collect()
    }
    /// The joints that came apart whole, in the order they did.
    fn joints(&self, touch: f64) {
        let (m, names) = (&self.set.model, self.names());
        let gone = self.s.joints.seams.iter().zip(&self.seams);
        let mut gone: Vec<_> = gone
            .filter_map(|(j, g)| Some((g.1?, g.0, j.bodies)))
            .collect();
        gone.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!(
            "  {} of {} joints came apart:",
            gone.len(),
            self.seams.len()
        );
        for (at, spots, on) in gone {
            let [x, y, z] = m.bodies[on[0] as usize].at;
            let [a, b] = on.map(|b| format!("{b} {}", names[b as usize]));
            let at = (at - touch) * 1e3;
            println!("  {at:6.1} ms at {x:5.2} {y:5.2} {z:5.2}, {spots:2} spots: {a} | {b}");
        }
        let broken = self.s.mounts.iter().zip(&self.mounts);
        let mut broken: Vec<_> = broken.filter_map(|(h, g)| Some(((*g)?, h.what))).collect();
        broken.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("  {} of {} mounts broke:", broken.len(), self.mounts.len());
        for (at, what) in broken {
            let [x, y, z] = what.at;
            let on = what.ends.map(|e| match e {
                Anchor::Body(b) => format!("{b} {}", names[b as usize]),
                Anchor::Point(p) => format!("point {p}"),
            });
            let (at, [a, b]) = ((at - touch) * 1e3, on);
            println!("  {at:6.1} ms at {x:5.2} {y:5.2} {z:5.2}: {a} | {b}");
        }
    }
    /// Each pane that broke, when it first did, and how much of it.
    fn glass(&self, touch: f64) {
        let (m, panes) = (&self.set.model, &self.s.panes);
        let mut all: BTreeMap<u16, (f64, f64, f64, bool)> = BTreeMap::new();
        for (k, t) in m.tris.iter().enumerate() {
            if (m.materials.get(t.material as usize)).is_some_and(|m| m.breaks.is_some()) {
                let [a, b, c] = t.v.map(|i| DVec3::from(m.points[i as usize]));
                let area = 0.5 * (b - a).cross(c - a).length();
                let of = all.entry(t.part).or_insert((f64::MAX, 0.0, 0.0, false));
                of.1 += area;
                if panes.since[k].is_finite() {
                    *of = (of.0.min(panes.since[k]), of.1, of.2 + area, panes.fell(k));
                }
            }
        }
        for (part, (at, whole, broke, fell)) in all.into_iter().filter(|(_, a)| a.2 > 0.0) {
            let (name, at) = (&m.parts[part as usize], (at - touch) * 1e3);
            let how = if fell { "fell to dice" } else { "cracked" };
            println!(
                "  {name}: {:.0} % {how}, from {at:.1} ms",
                100.0 * broke / whole
            );
        }
    }
    /// The parts whose sheets tore, when they first did, and at how many points.
    fn tears(&self, touch: f64) {
        let m = &self.set.model;
        let mut all: BTreeMap<u16, (f64, usize)> = BTreeMap::new();
        for t in &self.s.tears.all {
            let part = m.tris[t.tris[0] as usize].part;
            all.entry(part).or_insert((t.time, 0)).1 += 1;
        }
        let mut all: Vec<_> = all.into_iter().collect();
        all.sort_by_key(|b| std::cmp::Reverse(b.1 .1));
        let line = |(p, (at, n)): (u16, (f64, usize))| {
            format!(
                "{} {n} from {:.0} ms",
                m.parts[p as usize],
                (at - touch) * 1e3
            )
        };
        let all: Vec<String> = all.into_iter().map(line).collect();
        println!(
            "  torn at {} points: {}",
            self.s.tears.all.len(),
            all.join(", ")
        );
    }
    /// How fast some parts went forwards and how far (m/s, m), at [`PRINT`].
    fn tracks(&self, touch: f64) {
        println!(
            "  {:28} {}",
            "forwards (m/s, m) at ms",
            PRINT.map(|t| format!("{t:5.0}")).join(" ")
        );
        for (name, on, seen) in &self.tracks {
            let at = |ms: f64| {
                let k = seen.partition_point(|s| s.0 < touch + ms / 1e3);
                &seen[k.min(seen.len() - 1)]
            };
            let row = |f: &dyn Fn(&(f64, f64, f64)) -> f64| {
                PRINT.map(|t| format!("{:5.1}", f(at(t)))).join(" ")
            };
            println!("  {:24} x{:2} {}", name, on.len(), row(&|s| s.1));
            println!(
                "  {:28} {}",
                "",
                PRINT
                    .map(|t| format!("{:5.2}", at(t).2 - at(0.0).2))
                    .join(" ")
            );
        }
    }
    /// From where to where along the car what strikes its side reaches, when they meet: only there
    /// can it have a dent.
    fn facing(&self, along: DVec3) -> [f64; 2] {
        let m = &self.set.model;
        let on =
            |t: &&Tri| (self.set.barrier).is_some_and(|b| m.parts[t.part as usize].starts_with(b));
        let all = m.tris.iter().filter(on).flat_map(|t| t.v);
        let all = all.map(|i| DVec3::from(m.points[i as usize]).dot(along));
        all.fold([f64::MAX, f64::MIN], |[a, b], x| [a.min(x), b.max(x)])
    }
    fn wrecks(&self) -> Vec<Wreck> {
        let of = |c| Wreck::of(&self.s, &self.set.model, c);
        self.set.cars.iter().map(of).collect()
    }

    /// The whole crash, `ms` long at most, `frames` moments of it recorded.
    fn go(&mut self, o: &Options) {
        let end = o.num("ms", 1e3 * self.set.time) / 1e3;
        let steps = (end / self.dt).ceil() as usize;
        let every = (steps / o.num("frames", 60.0) as usize).max(1);
        let (tow, from) = (9.81 * o.num("tow", 0.0), o.num("from", f64::MAX) / 1e3);
        let mut rest = (o.num("rest", 0.0) > 0.0).then(|| Rest::new(&self.s));
        let (mut wrecks, mut next) = (Vec::new(), 0.0);
        while self.read() <= steps {
            self.long = self.pace.next(&self.s);
            let due = match rest {
                Some(_) => self.s.time >= next,
                None => self.passed(every),
            };
            if due {
                self.frame();
                next = self.s.time + self.apart();
            }
            if self.passed((steps / 15).max(1)) {
                self.report();
            }
            if rest.is_none() && self.s.time > from {
                if wrecks.is_empty() {
                    wrecks = self.wrecks();
                    self.film.mark(self.s.time, "Pulled apart");
                    self.crashed = Some(self.s.ledger);
                }
                wreck::tow(&mut self.s, &wrecks, tow, self.long);
            }
            if !self.step() {
                println!("energy from nowhere at {:.2} ms", self.s.time * 1e3);
                return;
            }
            if let Some(rest) = &mut rest {
                let now = rest.moving(&self.s, &self.set.model, &self.set.cars);
                if let Some(now) = now {
                    let ms = self.s.time * 1e3;
                    println!("{ms:6.0} ms: {:.1} % of the wrecks moves", 100.0 * now);
                }
                if rest.over() {
                    break;
                }
            }
        }
        if let Some(rest) = rest {
            self.settled(rest.over(), tow, o.num("by", 2.5));
        }
    }
    /// How long until the next picture (s): the longer after the first touch, the less happens.
    fn apart(&self) -> f64 {
        let since = self.touch.map_or(0.0, |t| self.s.time - t);
        (0.025 * since).clamp(1e-3, PICTURE)
    }
    /// Notes how they lie, and drags them `by` metres apart.
    fn settled(&mut self, still: bool, tow: f64, by: f64) {
        self.report();
        let wrecks = self.wrecks();
        let at = self.s.time - self.touch.unwrap_or(0.0);
        let word = if still {
            format!("{at:.1} s after they touched")
        } else {
            format!("not quite, {at:.1} s after they touched")
        };
        // It has been still for as long as it takes to be sure of it.
        let (since, name) = match still {
            true => (Rest::LOOKS as f64 * Rest::EVERY, "At rest"),
            false => (0.0, "Nearly still"),
        };
        self.film.mark(self.s.time - since, name);
        println!("came to rest: {word}");
        self.film.fact("Came to rest", word);
        let lost: Vec<String> = wrecks.iter().map(|w| format!("{:.0}", w.lost)).collect();
        println!("came off (kg): {}", lost.join(", "));
        self.film
            .fact("Came off each", format!("{} kg", lost.join(" and ")));
        self.frame();
        if tow == 0.0 {
            return;
        }
        let from: Vec<f64> = wrecks.iter().map(|w| w.backed(&self.s)).collect();
        let (start, mut next) = (self.s.time, self.s.time + PICTURE);
        // As long as it takes at a twentieth of that pull.
        let most = (2.0 * by / (0.05 * tow)).sqrt();
        self.film.mark(start, "Pulled apart");
        self.crashed = Some(self.s.ledger);
        loop {
            self.long = self.pace.next(&self.s);
            let gone = wrecks.iter().zip(&from).map(|(w, f)| w.backed(&self.s) - f);
            let gone = gone.fold(f64::MAX, f64::min);
            if gone > by || self.s.time - start > most {
                let took = self.s.time - start;
                println!("dragged {gone:.2} m each in {took:.2} s");
                let how = format!("{gone:.1} m each, at {:.1} g", tow / 9.81);
                self.film.fact("Dragged apart", how);
                break;
            }
            if self.s.time >= next {
                self.frame();
                next += PICTURE;
            }
            wreck::tow(&mut self.s, &wrecks, tow, self.long);
            if !self.step() {
                println!("energy from nowhere at {:.2} ms", self.s.time * 1e3);
                break;
            }
        }
        self.frame();
        self.report();
    }

    /// Prints how it went, and saves what was asked for.
    fn end(mut self, name: &str, o: &Options) {
        let s = &self.s;
        println!(
            "{:.1} s for {:.0} ms: {:.0} µs a step; energy off by {:.2} % at worst, contact made {:.2} kJ",
            self.spent,
            s.time * 1e3,
            self.spent * 1e6 / s.steps as f64,
            100.0 * self.worst / s.ledger.start,
            1e-3 * self.made
        );
        // Two builds that do the same print the same.
        let bits = s.x.iter().chain(&s.v).flat_map(|p| p.to_array());
        let sum = bits.fold(0u64, |h, v| {
            (h ^ v.to_bits())
                .wrapping_mul(0x100_0000_01b3)
                .rotate_left(17)
        });
        println!("ends as {sum:016x}");
        let spent = s.clock.spent();
        let each = spent.map(|(n, t)| format!("{n} {:.0}", t * 1e6 / s.steps as f64));
        println!(
            "renewed {:?} tally {:?}",
            s.contact.renewed(),
            s.contact.tally
        );
        println!("µs a step: {}", each.collect::<Vec<_>>().join(", "));
        let touch = self.touch.unwrap_or(0.0);
        let r = self.pulse.reading(touch);
        let read = [r.crush, r.stop * 1e3, r.rebound, r.peak];
        println!(
            "seat of the first car, from {:.1} ms: most slowed at {:.1} ms",
            touch * 1e3,
            r.peak_at * 1e3
        );
        self.glass(touch);
        self.tears(touch);
        if let Some(out) = self.set.struck {
            let w = self.wrecks();
            let facing = self.facing(out.cross(DVec3::Y));
            // The heights NHTSA's side tests measure at (m).
            for high in [0.295, 0.501, 0.616, 0.932, 1.398] {
                let line = w[0].dents(s, &self.set.model, out, high);
                let struck = line.iter().filter(|p| facing[0] <= p.0 && p.0 <= facing[1]);
                let most = struck.max_by(|a, b| a.1.total_cmp(&b.1));
                let Some(&(at, deep)) = most else {
                    continue; // as at the roof, which is too far in
                };
                let every = line.iter().step_by(3);
                let every: Vec<_> = every
                    .map(|(x, d)| format!("{x:.2}:{:.0}", d * 1e3))
                    .collect();
                let mm = high * 1e3;
                println!(
                    "  dented {mm:.0} mm up (m): {deep:.3}, at {at:.2} along; mm: {}",
                    every.join(" ")
                );
            }
        }
        if let (Some([cart, car]), Some((body, way))) = (&self.cart, self.set.cart) {
            for ms in [50.0, 100.0, 150.0] {
                let [lost, won] = [cart, car].map(|p| p.gained(touch, ms / 1e3));
                println!(
                    "  {ms:.0} ms on the car gains, the cart loses (m/s): {won:.2}, {:.2}",
                    -lost
                );
            }
            let slow = |p: &Pulse| p.slowing().iter().fold(0.0f64, |m, g| m.max(g.abs()));
            println!(
                "  sped up, slowed most (g): {:.1}, {:.1}",
                slow(car),
                slow(cart)
            );
            let home = &self.set.model.points;
            let mut face = barrier::pressed(s, home, &self.barrier, body, way);
            let most = |a: &[f64; 3], b: &[f64; 3]| a[0].total_cmp(&b[0]);
            let [deep, _, at] = face.iter().copied().max_by(most).unwrap_or_default();
            println!("  its face is pressed in (m): {deep:.3}, {at:.2} m left of its middle");
            face.sort_by(|a, b| a[1].total_cmp(&b[1]).then(a[2].total_cmp(&b[2])));
            for row in face.chunk_by(|a, b| b[1] - a[1] < 0.01) {
                print!(
                    "  {:.0} mm up, from its right to its left (mm):",
                    row[0][1] * 1e3
                );
                // Its foremost sheet, not the plates behind it.
                for spot in row.chunk_by(|a, b| b[2] - a[2] < 0.01) {
                    let deep = spot.iter().fold(0.0f64, |d, p| d.max(p[0]));
                    print!(" {:.0}:{:.0}", spot[0][2] * 1e3, deep * 1e3);
                }
                println!();
            }
        }
        // What stood does not stop.
        let read = REAL_56.iter().zip(read).filter(|_| self.cart.is_none());
        for ((what, real, scatter), v) in read {
            let beside = if name == "wall" && o.num("speed", 56.0) == 56.0 {
                format!("; real cars {real} ± {scatter}")
            } else {
                String::new()
            };
            println!("  {what}: {v:.3}{beside}");
        }
        let force = smooth(std::mem::take(&mut self.force), self.dt);
        if self.set.barrier.is_some() {
            let most = (0..force.len()).max_by(|&a, &b| force[a].total_cmp(&force[b]));
            let (k, at) = most.map_or((0, 0.0), |k| (k, k as f64 * self.dt - touch));
            let (kn, ms) = (force[k] / 1e3, at * 1e3);
            println!("  pushes the barrier with (kN): {kn:.0}, at {ms:.1} ms");
        }
        for (cell, (_, force)) in std::mem::take(&mut self.cells) {
            let force = smooth(force, self.dt);
            let at = |ms: f64| force.get(((touch + ms / 1e3) / self.dt) as usize);
            let all =
                CELL_AT.map(|ms| at(ms).map_or("    -".into(), |n| format!("{:5.0}", n / 1e3)));
            println!("  {cell:24} (kN): {}", all.join(""));
        }
        for (&pair, at) in self.checked.through.iter().take(20) {
            let [p, q] = pair.map(|v| {
                let t = self
                    .set
                    .model
                    .tris
                    .iter()
                    .find(|t| t.v == v)
                    .expect("it is one of them");
                format!("{} {v:?}", self.set.model.parts[t.part as usize])
            });
            println!("  {p} stood through {q} from {:.1} ms", at * 1e3);
        }
        if !self.tracks.is_empty() {
            self.tracks(touch);
        }
        if o.num("joints", 0.0) > 0.0 {
            self.joints(touch);
        }
        if let Some(to) = o.text("pulse") {
            let slow = self.pulse.slowing();
            let line = |k: usize| {
                let t = k as f64 * self.dt - touch;
                let (v, g, n) = (self.pulse.speed[k], slow[k], force[k]);
                format!("{:.3} {v:.3} {g:.3} {n:.0}\n", t * 1e3)
            };
            let each = (0..slow.len()).step_by(16).map(line);
            std::fs::write(to, each.collect::<String>()).unwrap();
        }
        if let Some(dir) = o.text("out") {
            let l = self.crashed.unwrap_or(s.ledger);
            let (c, film) = (&self.checked, &mut self.film);
            let share = |e: f64| format!("{:.0} %", 100.0 * e / l.start);
            film.fact("Bent metal", share(l.plastic));
            film.fact("Metal struck flat", share(l.dented));
            film.fact("Friction", share(l.friction));
            film.fact(
                "Energy unaccounted for",
                format!("{:.1} % at worst", 100.0 * self.worst / l.start),
            );
            if c.every > 0 {
                let how = format!("{} in {} steps checked", c.crossed, c.steps);
                film.fact("Passed through", how);
                let how = format!("{} pairs, of {} looks", c.through.len(), c.moments);
                film.fact("Stand through each other", how);
            }
            let file = Path::new(dir).join(format!("{}.json", self.set.name));
            film.save(&file).unwrap();
        }
    }
}

fn main() {
    let o = Options(std::env::args().skip(1).collect());
    let empty: Model = serde_json::from_slice(&std::fs::read(&o.0[0]).unwrap()).unwrap();
    for name in o.0[1..].iter().filter(|a| !a.contains('=')) {
        let car = match (o.num("empty", 0.0), o.text("all")) {
            (0.0, None) => laden(empty.clone(), &crash::load(name)),
            (0.0, Some(_)) => {
                let two = [Place::Left, Place::Right].map(|p| (o.num("each", 75.0), p));
                laden(
                    empty.clone(),
                    &Load {
                        riders: two.to_vec(),
                        all: o.num("all", 0.0),
                    },
                )
            }
            _ => empty.clone(),
        };
        let set = crash::crash(name, &car, o.num("speed", 56.0), o.num("run", 0.0) as u32);
        let m = &set.model;
        let (tris, lengths) = (m.tris.len(), m.members.len());
        println!("{}: {tris} triangles, {lengths} lengths", set.title);
        let mut run = Run::new(&set, &o);
        if let Some(names) = o.text("tracks") {
            let of = run.names();
            for one in names.split(',') {
                let on = (0..).zip(&of).filter(|(_, n)| n.starts_with(one));
                let on: Vec<u32> = on.map(|(b, _)| b).collect();
                assert!(!on.is_empty(), "nothing is called {one}");
                run.tracks.push((one.into(), on, Vec::new()));
            }
        }
        run.go(&o);
        run.end(name, &o);
    }
}
