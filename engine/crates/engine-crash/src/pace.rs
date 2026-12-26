//! Steps as long as what happens allows.
//!
//! A step can carry only so much stiffness ([`crate::sheet`]), so in a long one metal is softer
//! than it should be and what bends comes out wrong. Nothing else needs steps that short: contact
//! lets nothing through in steps of any length, and what slides, rolls or rocks does so as well
//! in long ones. So steps may be long while metal hardly bends and nothing hits it.
//!
//! Metal that gets softer holds what energy it had but pushes less, and what it held in place
//! moves. So steps grow slowly against how fast a wreck shakes, and it follows without a jerk.
//! They are short again at once when something happens.
//!
//! **Not where metal can tear.** What a long step makes softer is also drawn further than the metal
//! would be, and [`crate::tear`] cannot tell. The wrecks of a head-on at 70 km/h tore at 65 places
//! after they had stopped, with steps of half a millisecond, and nowhere with even ones.

use crate::sim::Sim;

/// Things are quiet when a second of what metal takes up and contact pushes with would add no more
/// than this to all that metal has taken up (J/J per s). Past twice that they are not.
const QUIET: f64 = 0.05;
/// How long that is watched for (s).
const WATCH: f64 = 0.01;
/// How much longer the next step may be, and how long that has to last (s): twice in 36 ms.
const GROW: f64 = 1.1;
const LAST: f64 = 0.005;

#[derive(Clone, Copy, Debug)]
pub struct Pace {
    /// The shortest and the longest step, and the last one's length (s).
    short: f64,
    long: f64,
    now: f64,
    /// When that was chosen (s).
    since: f64,
    /// When it was last asked (s), what metal had taken up by then and what contact had done (J).
    time: f64,
    bent: f64,
    pushed: f64,
    /// How fast those have been going (W).
    power: f64,
}

impl Pace {
    pub fn new(short: f64, long: f64) -> Self {
        Pace {
            short,
            long,
            now: short,
            since: 0.0,
            time: 0.0,
            bent: 0.0,
            pushed: 0.0,
            power: 0.0,
        }
    }

    /// How long the next step should be (s).
    pub fn next(&mut self, s: &Sim) -> f64 {
        let l = &s.ledger;
        let (bent, pushed) = (l.plastic + l.dented - s.eased, l.push_work);
        let took = s.time - self.time;
        if took > 0.0 {
            let power = (bent - self.bent + (pushed - self.pushed).abs()) / took;
            self.power += (power - self.power) * (took / WATCH).min(1.0);
        }
        (self.time, self.bent, self.pushed) = (s.time, bent, pushed);
        let quiet = QUIET * bent;
        if self.power > 2.0 * quiet {
            self.now = self.short;
            self.since = s.time;
        } else if self.power <= quiet && self.now < self.long && s.time > self.since + LAST {
            self.now = (self.now * GROW).min(self.long);
            self.since = s.time;
        }
        self.now
    }
}
