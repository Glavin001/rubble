//! How hard things rub.

use crate::grip::Grip;
use crate::model::Model;

/// Coulomb's coefficient for metal on metal, and for what nobody says otherwise of.
const METAL: f64 = 0.3;

/// The friction coefficient at each point.
pub struct Rough(pub Vec<f64>);

impl Rough {
    /// Of a model whose simulation has so many points.
    pub fn new(m: &Model, points: usize) -> Rough {
        let mut each = vec![METAL; points];
        for t in &m.tris {
            if let Some(&(_, much)) = m.rough.iter().find(|r| r.0 == t.part) {
                t.v.iter().for_each(|&i| each[i as usize] = much);
            }
        }
        Rough(each)
    }
    /// Of a pair: what grips more does so on whatever it touches.
    pub fn of(&self, pair: &Grip) -> f64 {
        pair.v.iter().fold(0.0, |m, &i| self.0[i as usize].max(m))
    }
}
