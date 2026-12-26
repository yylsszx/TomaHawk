// Comms web — the link layer that interconnects the per-unit neural networks.
//
// A unit reaches its side's fused force picture while a relay (any same-side
// unit; long-horizon nodes EWR/AWAC/AFB double the reach) is within comms
// range; the link degrades with distance and enemy jamming. The health value
// (0..1) is an INPUT to every unit's neural network: a cut-off unit stops
// trusting the shared picture and fights on local sensors alone; an
// aggressive brain with a live link hunts contacts it cannot locally see
// (the hunt branch in movement.js).
//
// Pure measurement — no mutation, no RNG — so the tick stays deterministic.
// Constants mirror rust/game-kernel/src/comms.rs (the WASM twin).

import { NM } from "./constants.js";

export const COMMS_RANGE_M = 320 * NM;
export const COMMS_RELAY_RANGE_M = 640 * NM;
const JAM_RANGE_M = 150 * NM;
const JAM_PENALTY = 0.22;

const clamp01 = (v) => (v > 1 ? 1 : v < 0 ? 0 : v);

function isRelayNode(ship) {
  return ship.hull === "EWR" || ship.hull === "AWAC" || ship.hull === "AFB" || ship.isAirfield;
}

/// Link health 0..1 for `ship` given the alive same-side nodes and enemy
/// jammers. Pure function of positions and emitter state.
export function commsLinkHealth(sim, ship) {
  if (!ship?.alive) return 0;
  const nodes = sim._shipsBySide?.get(ship.side) ?? sim.ships.filter((s) => s.alive && s.side === ship.side);
  let best = -1;
  let sawLocal = false;
  for (const node of nodes) {
    if (!node.alive || node.id === ship.id) continue;
    const dx = (Number.isFinite(node.x) ? node.x : 0) - (Number.isFinite(ship.x) ? ship.x : 0);
    const dy = (Number.isFinite(node.y) ? node.y : 0) - (Number.isFinite(ship.y) ? ship.y : 0);
    const dist = Math.hypot(dx, dy);
    const reach = isRelayNode(node) ? COMMS_RELAY_RANGE_M : COMMS_RANGE_M;
    if (dist <= reach) {
      const quality = 1 - dist / reach;
      if (quality > best) best = quality;
      if (dist <= COMMS_RANGE_M / 2) sawLocal = true;
    }
  }
  if (best === -1) return 0; // off the net (a lone survivor has no one to talk to)
  let health = sawLocal ? 1 : best;
  // Enemy electronic attack within jamming range erodes the link — from
  // EVERY other side (multi-faction).
  let jammers = 0;
  for (const [side, list] of sim._shipsBySide ?? new Map()) {
    if (side === ship.side) continue;
    for (const enemy of list) {
      if (!enemy.alive || !enemy.jammerActive) continue;
      if (!(enemy.jammerStrength > 0) || !(enemy.jammerRangeM > 0)) continue;
      if (Math.hypot(enemy.x - ship.x, enemy.y - ship.y) <= JAM_RANGE_M) jammers++;
    }
  }
  if (jammers > 0) health *= 1 - Math.min(0.6, jammers * JAM_PENALTY);
  return clamp01(health);
}
