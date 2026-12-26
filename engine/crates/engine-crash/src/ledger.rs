//! Where the energy is and where it went. Every force's work is counted as force · distance
//! with the step's mean velocity, so the parts add up to the change of motion exactly.

#[derive(Clone, Copy, Debug, Default)]
pub struct Ledger {
    /// Energy of motion now (J).
    pub kinetic: f64,
    /// Held elastically by the metal now.
    pub elastic: f64,
    /// Held by surfaces pressed into each other's thickness now.
    pub pressed: f64,
    /// Turned to heat by plastic flow so far.
    pub plastic: f64,
    /// Turned to heat by the metal's own damping so far.
    pub damping: f64,
    /// Turned to heat in metal that was struck flat, harder than it can spring back from.
    pub dented: f64,
    /// Turned to heat by friction so far.
    pub friction: f64,
    /// Taken by contact so far beyond what it holds: the right amount is nothing. Positive is
    /// lost, negative created.
    pub contact: f64,
    /// Put in from outside so far: gravity, driven points.
    pub outside: f64,
    /// The metal's own work on the points so far (minus is energy taken from motion).
    pub metal_work: f64,
    /// Contact's pushing work on the points so far.
    pub push_work: f64,
    /// All of it at the start.
    pub start: f64,
}

impl Ledger {
    /// Energy unaccounted for (J): positive is created, negative lost. Stepping error only.
    pub fn gap(&self) -> f64 {
        self.kinetic
            + self.elastic
            + self.pressed
            + self.plastic
            + self.damping
            + self.dented
            + self.friction
            + self.contact
            - self.outside
            - self.start
    }
}
