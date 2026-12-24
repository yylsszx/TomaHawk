//! Comms web — the link layer that ties the per-unit neural networks together.
//!
//! Every unit belongs to its side's tactical datalink web: it can reach the
//! side's fused force picture while a relay (any same-side unit, or a
//! long-horizon node like an EWR/AEW airfield) is within comms range, and the
//! link degrades with distance and enemy electronic-warfare pressure. The
//! health value feeds the per-unit neural network as an input — a cut-off
//! unit stops trusting the shared picture and fights on local sensors alone.
//!
//! Pure measurement: this module never mutates game state and never draws
//! randomness, so the tick stays deterministic. It computes link health from
//! positions and emitter state only.

/// Ship-to-ship datalink reach (NM→m callers convert; kept in metres here).
pub const COMMS_RANGE_M: f64 = 320.0 * 1852.0;
/// A long-horizon node (EWR/AEW/AFB) alone extends the web far beyond
/// ship-to-ship reach.
pub const COMMS_RELAY_RANGE_M: f64 = 640.0 * 1852.0;
/// Local jamming degrades a link even in range.
const JAM_RANGE_M: f64 = 150.0 * 1852.0;
const JAM_PENALTY: f64 = 0.22;

const fn clamp01(v: f64) -> f64 {
    if v > 1.0 {
        1.0
    } else if v < 0.0 {
        0.0
    } else {
        v
    }
}

/// The view of one unit needed for a link computation.
pub struct LinkNode<'a> {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    pub is_relay: bool,
    pub jamming: Option<&'a JammingState>,
}

/// Enemy electronic-attack state as seen by the link layer.
pub struct JammingState {
    pub active: bool,
    pub strength: f64,
    pub range_m: f64,
}

/// Link quality 0..1 for `unit` given the alive same-side nodes and the
/// enemy jammers. Pure function of positions and states.
pub fn link_quality(unit_x: f64, unit_y: f64, nodes: &[LinkNode], jammers: &[LinkNode]) -> f64 {
    let mut best: f64 = -1.0;
    let mut saw_local = false;
    for node in nodes {
        let dx = node.x - unit_x;
        let dy = node.y - unit_y;
        let dist = (dx * dx + dy * dy).sqrt();
        let reach = if node.is_relay { COMMS_RELAY_RANGE_M } else { COMMS_RANGE_M };
        if dist <= reach {
            // Full strength next to the node, fading to 0 at the boundary.
            let quality = 1.0 - dist / reach;
            if quality > best {
                best = quality;
            }
            if dist <= COMMS_RANGE_M / 2.0 {
                saw_local = true;
            }
        }
    }
    if best == -1.0 {
        // No node in reach at all: the unit is off the net (a lone survivor
        // has no one to talk to either).
        return 0.0;
    }
    let mut health = if saw_local { 1.0 } else { best };
    // Enemy electronic attack within jamming range erodes the link.
    let mut jammers_in_range = 0usize;
    for jammer in jammers {
        let j = jammer.jamming;
        let Some(j) = j else { continue };
        if !j.active || j.strength <= 0.0 || j.range_m <= 0.0 {
            continue;
        }
        let dx = jammer.x - unit_x;
        let dy = jammer.y - unit_y;
        if (dx * dx + dy * dy).sqrt() <= JAM_RANGE_M {
            jammers_in_range += 1;
        }
    }
    if jammers_in_range > 0 {
        health *= 1.0 - (jammers_in_range as f64 * JAM_PENALTY).min(0.6);
    }
    clamp01(health)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: u32, x: f64, y: f64, is_relay: bool) -> LinkNode<'static> {
        LinkNode { id, x, y, is_relay, jamming: None }
    }

    #[test]
    fn lone_unit_is_off_the_net() {
        let q = link_quality(0.0, 0.0, &[], &[]);
        assert_eq!(q, 0.0);
    }

    #[test]
    fn unit_next_to_a_fleet_node_has_full_link() {
        let nodes = [node(1, 100.0, 0.0, false)];
        let q = link_quality(0.0, 0.0, &nodes, &[]);
        assert_eq!(q, 1.0);
    }

    #[test]
    fn link_fades_with_distance_and_reach() {
        // Quality = 1 - dist/reach. Within half-range it is full (saw_local);
        // beyond it the fade value is returned directly.
        let near = [node(1, COMMS_RANGE_M * 0.25, 0.0, false)];
        let far = [node(1, COMMS_RANGE_M * 0.75, 0.0, false)];
        let edge = [node(1, COMMS_RANGE_M * 0.999, 0.0, false)];
        let q_near = link_quality(0.0, 0.0, &near, &[]);
        let q_far = link_quality(0.0, 0.0, &far, &[]);
        let q_edge = link_quality(0.0, 0.0, &edge, &[]);
        assert!(q_near == 1.0, "within local half-range the link is full");
        assert!((q_far - 0.25).abs() < 1e-9, "mid-range link fades linearly, got {q_far}");
        assert!(q_far < q_near, "farther is weaker");
        assert!(q_edge < 0.05, "at the boundary the link is nearly gone");
    }

    #[test]
    fn relays_reach_far_beyond_ship_to_ship() {
        // A relay at 1.5x ship reach still connects (relay reach is 2x):
        // quality = 1 - 1.5R/2R = 0.25.
        let relay = [node(1, COMMS_RANGE_M * 1.5, 0.0, true)];
        let ship = [node(1, COMMS_RANGE_M * 1.5, 0.0, false)];
        let q = link_quality(0.0, 0.0, &relay, &[]);
        assert!((q - 0.25).abs() < 1e-9, "relay link quality, got {q}");
        assert_eq!(link_quality(0.0, 0.0, &ship, &[]), 0.0, "non-relay out of ship range is off the net");
    }

    #[test]
    fn jamming_erodes_but_cannot_kill_the_link() {
        let nodes = [node(1, 100.0, 0.0, false)];
        let mut jammers = [node(9, 500.0, 0.0, false)];
        jammers[0].jamming = Some(&JammingState { active: true, strength: 0.6, range_m: 90.0 * 1852.0 });
        let q = link_quality(0.0, 0.0, &nodes, &jammers);
        assert!(q < 1.0 && q >= 0.4, "jamming erodes the link but is capped: q={q}");
    }
}
