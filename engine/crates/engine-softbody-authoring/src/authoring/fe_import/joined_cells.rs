//! A joined part's closed cells in the strength cuts (a measurement switch, off by default).
//!
//! A component joined on to the body or frame (bolted, riveted, a rigid join:
//! [`super::classify::Group::joined`]) gives the group its geometry and mass but no section
//! steel ([`super::strength_wire`]), since a bolted part passes along the car at most what its
//! joins hold (rulebook §12, Y1). That drops a bolted member whole: a kit's front subframe,
//! joined to the rails at its mounts, carried nothing at any gauge (its front arm's chord
//! 0.3 kN; doubling its gauge moved no crash number), where its reference's subframe arms carry
//! most of the front's strength.
//!
//! `FE_JOINED_CELLS=1`: a joined part's closed cells count as the group's own steel (a bolted
//! member in compression bears on its mounts and on the members ahead and behind it); its
//! open strips and panels do not (a fender passes nothing along the car).

use super::strength::Piece;
use std::cell::RefCell;

thread_local! {
    static JOINED: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
}

fn on() -> bool {
    std::env::var("FE_JOINED_CELLS").is_ok_and(|v| v == "1")
}

/// Clear `joined` from a group's part mask, as before, unless the switch is on: then they stay
/// in it and are remembered, so [`keep`] drops only their strips.
pub fn clear(mask: &mut [bool], joined: &[usize]) {
    for &p in joined {
        if on() {
            JOINED.with(|j| {
                let mut j = j.borrow_mut();
                if j.len() < mask.len() {
                    j.resize(mask.len(), false);
                }
                j[p] = true;
            });
        } else {
            mask[p] = false;
        }
    }
}

/// Forget the joined parts (a new car's strength pass).
pub fn reset() {
    JOINED.with(|j| j.borrow_mut().clear());
}

/// The cut's pieces without a joined part's strips (unchanged with the switch off).
pub fn keep(pieces: Vec<Piece>) -> Vec<Piece> {
    JOINED.with(|j| {
        let j = j.borrow();
        if j.is_empty() {
            return pieces;
        }
        pieces
            .into_iter()
            .filter(|p| p.cell || !j.get(p.part).copied().unwrap_or(false))
            .collect()
    })
}
