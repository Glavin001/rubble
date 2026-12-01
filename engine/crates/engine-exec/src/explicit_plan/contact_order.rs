//! A group's levels in one pass ([`super::FramePlanner::set_contact_order`]; the
//! `grouporder` modules, explicit_beams_fleet_order.slang;
//! docs/measurements/contact-order-options.md): the levels the rounds find, the same results
//! bit for bit, fewer barriers. (Other orders of the hits, which change results, were measured
//! and removed: the doc keeps their numbers.)

/// [`super::FramePlanner::set_contact_order`]: today's levels found in one pass over the
/// members (no relaxation rounds): the same levels, the same results bit for bit.
pub const CONTACT_ORDER_CHAIN: u32 = 1;
pub(super) const CONTACT_ORDER_MASK: u32 = 7 << 16;

/// `RUBBLE_CONTACT_ORDER` and the `order=` A/B switch: `chain` (the levels in one pass) or
/// `off` (the rounds).
pub fn contact_order_from(s: &str) -> Option<u32> {
    match s {
        "chain" => Some(CONTACT_ORDER_CHAIN),
        "off" | "0" => Some(0),
        _ => None,
    }
}

/// [`contact_order_from`] of `RUBBLE_CONTACT_ORDER`: the levels in one pass by default
/// (bit for bit with the rounds; contact-order-options.md, "Decision"); `off` the rounds.
pub fn contact_order_default() -> u32 {
    std::env::var("RUBBLE_CONTACT_ORDER").ok().and_then(|v| contact_order_from(&v)).unwrap_or(CONTACT_ORDER_CHAIN)
}
