//! Commands come from the rig at the same step as the response. A force
//! command is external only. A prescribed position can carry zero reaction
//! without ever releasing the grip. A launch is an initial condition.
use super::*;

#[derive(Clone, Copy, Serialize, PartialEq, Debug)]
pub(super) enum Control {
    Force,      // N
    Travel,     // mm at the highlighted grip
    Stroke,     // mm, mean of the four platen corners
    Shortening, // mm across both grips
    Twist,      // degrees at the end of the tube
    Swing,      // degrees of the driven leaf
    Speed,      // initial m/s, per body for opposed launches
}

#[derive(Clone, Copy, Serialize, PartialEq, Debug)]
pub(super) enum Phase {
    Raise,
    Hold,
    Lower,
    Off,
    Drive,
    Return,
    Released,
    Pulse,
    Launch,
    Free,
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Input {
    pub kind: Control,
    pub phase: Phase,
    pub amount: f32,
    // Magnitude of the axial reaction at a driven grip, if the primary
    // signal is something else. Absent as soon as a grip is released.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reaction_n: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reaction_nm: Option<f32>,
    // Actual force direction or launch axis. Straight grip travel uses the
    // guide's initial axis, reversed for the driven return.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub axis: Option<[f32; 3]>,
    // An independent, one-step transverse force while both ends stay held.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pulse: Option<(usize, [f32; 3])>,
}

impl Input {
    pub fn new(kind: Control, amount: f32, phase: Phase) -> Self {
        assert!(amount.is_finite() && amount >= 0.);
        Self {
            kind,
            phase,
            amount,
            reaction_n: None,
            reaction_nm: None,
            axis: None,
            pulse: None,
        }
    }

    pub fn with_reaction(mut self, force: f32) -> Self {
        assert!(force.is_finite());
        self.reaction_n = Some(force.abs());
        self
    }

    pub fn travel(m: f32, phase: Phase) -> Self {
        Self::new(Control::Travel, m.abs() * 1000., phase)
    }

    pub fn along(mut self, axis: Vec3) -> Self {
        assert!(axis.is_finite() && axis.length_squared() > 0.);
        self.axis = Some(axis.normalize().to_array());
        self
    }

    pub fn force(axis: Vec3, signed: f32, phase: Phase) -> Self {
        Self::new(Control::Force, signed.abs(), phase).along(if signed < 0. { -axis } else { axis })
    }

    pub fn ramp(axis: Vec3, signed: f32, start: f32, target: f32, held: bool) -> Self {
        let phase = if held {
            if target == 0. {
                Phase::Off
            } else {
                Phase::Hold
            }
        } else if (target - start) * signed < 0. {
            Phase::Lower
        } else {
            Phase::Raise
        };
        Self::force(axis, signed, phase)
    }

    pub fn launch(velocity: Vec3) -> Self {
        Self::new(Control::Speed, velocity.length(), Phase::Launch).along(velocity)
    }

    pub fn free() -> Self {
        Self::new(Control::Speed, 0., Phase::Free)
    }
}

#[test]
fn distinguish_clamp_release_from_a_prescribed_return() {
    let r = structures::wall(true, true);
    let j = r
        .frames
        .iter()
        .position(|f| f.input.phase == Phase::Released)
        .unwrap();
    let held = &r.frames[j - 1];
    assert_eq!(held.input.amount, 50.);
    assert_eq!(held.input.phase, Phase::Hold);
    assert!(held.grips.contains(&24));
    assert!(held.input.reaction_n.unwrap() > 0.);
    assert!(r.frames[j..].iter().all(|f| f.input.reaction_n.is_none()));
    assert_eq!(r.frames[j].step, held.step + 1);
    assert!(r.frames[j..]
        .iter()
        .all(|f| f.input.phase == Phase::Released && !f.grips.contains(&24)));
    assert!(r.frames.last().unwrap().value > 1.);
}

#[test]
fn preserve_the_one_step_side_load() {
    let r = structures::column(true, true);
    let j = r
        .frames
        .iter()
        .position(|f| f.input.phase == Phase::Pulse)
        .unwrap();
    // Two 50000 N/m halves compressed by 25 mm each. The damping
    // contribution is small on the last step of the smooth ramp.
    assert!((r.frames[j - 1].input.reaction_n.unwrap() - 1250.).abs() < 1.);
    assert_eq!(r.frames[j].input.pulse, Some((1, [40., 0., 0.])));
    assert_eq!([j - 1, j, j + 1].map(|k| r.frames[k].step), [800, 801, 802]);
    assert!(r.frames[j + 1].input.pulse.is_none());
}
