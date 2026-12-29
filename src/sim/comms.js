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
  const sx = Number.isFinite(ship.x) ? ship.x : 0;
  const sy = Number.isFinite(ship.y) ? ship.y : 0;
  const nodes = sim._shipsBySide?.get(ship.side) ?? sim.ships.filter((s) => s.alive && s.side === ship.side);
  // Squared distances during the scan; the winning link's distance is
  // recovered with one sqrt (identical ordering: distance is monotonic in
  // its square for non-negative values).
  let bestRatioSq = Infinity; // (dist / reach)^2 of the best link
  let sawLocal = false;
  const localSq = (COMMS_RANGE_M / 2) * (COMMS_RANGE_M / 2);
  for (const node of nodes) {
    if (!node.alive || node.id === ship.id) continue;
    const dx = (Number.isFinite(node.x) ? node.x : 0) - sx;
    const dy = (Number.isFinite(node.y) ? node.y : 0) - sy;
    const distSq = dx * dx + dy * dy;
    const reach = isRelayNode(node) ? COMMS_RELAY_RANGE_M : COMMS_RANGE_M;
    const reachSq = reach * reach;
    if (distSq > reachSq) continue;
    // quality = 1 - dist/reach is maximised by the smallest dist/reach;
    // the ratio's square is compared (monotonic), one sqrt for the winner.
    const ratioSq = distSq / reachSq;
    if (ratioSq < bestRatioSq) bestRatioSq = ratioSq;
    if (distSq <= localSq) sawLocal = true;
  }
  if (bestRatioSq === Infinity) return 0; // off the net (a lone survivor has no one to talk to)
  let health = sawLocal ? 1 : 1 - Math.sqrt(bestRatioSq);
  // Enemy electronic attack within jamming range erodes the link — from
  // EVERY other side (multi-faction). The jammer list is shared for the
  // sim-second (pure read; same answer for every unit evaluated that second).
  const jammers = activeJammers(sim);
  let jamCount = 0;
  for (const enemy of jammers) {
    if (enemy.side === ship.side) continue;
    const dx = enemy.x - sx;
    const dy = enemy.y - sy;
    if (dx * dx + dy * dy <= JAM_RANGE_M * JAM_RANGE_M) jamCount++;
  }
  if (jamCount > 0) health *= 1 - Math.min(0.6, jamCount * JAM_PENALTY);
  return clamp01(health);
}

const jammerCache = new WeakMap(); // sim -> { at, list }

function activeJammers(sim) {
  const key = Math.floor(sim.time);
  let entry = jammerCache.get(sim);
  if (!entry || entry.at !== key) {
    const list = [];
    if (sim._shipsBySide) {
      for (const [side, ships] of sim._shipsBySide) {
        for (const enemy of ships) {
          if (enemy.alive && enemy.jammerActive && enemy.jammerStrength > 0 && enemy.jammerRangeM > 0) list.push(enemy);
        }
      }
    } else {
      for (const enemy of sim.ships) {
        if (enemy.alive && enemy.jammerActive && enemy.jammerStrength > 0 && enemy.jammerRangeM > 0) list.push(enemy);
      }
    }
    entry = { at: key, list };
    jammerCache.set(sim, entry);
  }
  return entry.list;
}
