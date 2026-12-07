//! How two parts are fastened.

use glam::DVec3;

/// The kind of a fastening. The back end writes each as the neutral summary's own kind
/// ([`JoinKind::summary_kind`]); its strength is the reduction's for that kind and the
/// sheets it joins, not a number given here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoinKind {
    /// a row of spot welds or a seam weld: one point a weld
    Weld,
    /// a hinge's pivot: one point a hinge
    Hinge,
    /// a latch and its striker
    Latch,
    /// a bolt, or a clip that holds like one
    Bolt,
    /// glued or clipped all round: the part goes with what holds it
    Bond,
}

impl JoinKind {
    pub fn summary_kind(self) -> &'static str {
        match self {
            JoinKind::Weld => "spotweld",
            JoinKind::Hinge => "joint",
            JoinKind::Latch => "extra_nodes",
            JoinKind::Bolt => "rigid_body",
            JoinKind::Bond => "tied_contact",
        }
    }
}

/// A fastening between two sheets, by their names, at its places.
#[derive(Clone, Debug)]
pub struct Join {
    pub a: String,
    pub b: String,
    pub kind: JoinKind,
    pub points: Vec<DVec3>,
}

impl Join {
    pub fn new(a: impl Into<String>, b: impl Into<String>, kind: JoinKind, points: Vec<DVec3>) -> Join {
        Join { a: a.into(), b: b.into(), kind, points }
    }
    /// A weld seam from `from` to `to`, a weld every `pitch` m (a production spot-weld row's
    /// pitch is 30 to 60 mm; the part table gives each seam's).
    pub fn seam(a: impl Into<String>, b: impl Into<String>, line: &[DVec3], pitch: f64) -> Join {
        let mut points = Vec::new();
        let mut carry = 0.0;
        for w in line.windows(2) {
            let len = (w[1] - w[0]).length();
            let mut s = carry;
            while s <= len {
                points.push(w[0] + (w[1] - w[0]) * (s / len.max(1e-9)));
                s += pitch;
            }
            carry = s - len;
        }
        Join::new(a, b, JoinKind::Weld, points)
    }
}
