//! The order car-to-car hits are applied in, as measured options that CHANGE RESULTS
//! ([`super::FramePlanner::set_contact_order`]; the `grouporder` modules,
//! explicit_beams_fleet_order.slang; docs/measurements/contact-order-options.md). Off by
//! default: turning one on is the owner's decision.

/// [`FramePlanner::set_contact_order`]'s modes: owners greedily coloured in member order.
pub const CONTACT_ORDER_COLOUR: u32 = 1;
/// Every owner's hits in one round (every hit two-body; otherwise today's levels).
pub const CONTACT_ORDER_SIMULTANEOUS: u32 = 2;
/// Today's levels, those past the cap K (`<< 3`) deferred to the next substep.
pub const CONTACT_ORDER_CAP: u32 = 3;
/// Today's levels, those past K applied together at level K (every hit two-body).
pub const CONTACT_ORDER_CAP_TAIL: u32 = 4;
/// Today's levels found in one pass over the members (no relaxation rounds): the same levels,
/// the same results bit for bit, fewer barriers.
pub const CONTACT_ORDER_CHAIN: u32 = 6;
pub(super) const CONTACT_ORDER_MASK: u32 = 0x1ff << 16;

/// `RUBBLE_CONTACT_ORDER`: `colour`, `simultaneous`, `cap:K`, `captail:K` (a measurement
/// that changes results; unset or anything else: 0, today's levels).
pub fn contact_order_from(s: &str) -> Option<u32> {
    let (mode, k) = s.split_once(':').map_or((s, 0), |(m, k)| (m, k.parse::<u32>().unwrap_or(0)));
    let k = k.min(63);
    match mode {
        "colour" | "color" => Some(CONTACT_ORDER_COLOUR),
        "simultaneous" | "jacobi" => Some(CONTACT_ORDER_SIMULTANEOUS),
        "cap" if k > 0 => Some(CONTACT_ORDER_CAP | k << 3),
        "captail" if k > 0 => Some(CONTACT_ORDER_CAP_TAIL | k << 3),
        // (Controls: today's rule over the members in reverse order; today's rule by the
        // option's code, which must give today's results bit for bit.)
        "reverse" => Some(5),
        "chain" => Some(CONTACT_ORDER_CHAIN),
        "off" | "0" => Some(0),
        _ => None,
    }
}

/// [`contact_order_from`] of `RUBBLE_CONTACT_ORDER` (0 unset).
pub fn contact_order_default() -> u32 {
    std::env::var("RUBBLE_CONTACT_ORDER").ok().and_then(|v| contact_order_from(&v)).unwrap_or(0)
}

