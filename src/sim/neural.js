// Per-unit micro neural network — the JS implementation that DRIVES behaviour.
//
// Every unit carries a feed-forward network (16 inputs -> 20 hidden -> 8
// outputs) whose weights derive deterministically from the scenario seed,
// the hull and the unit id: every unit is unique, but the same scenario always
// produces the same brains (the determinism invariant holds bit-for-bit — no
// RNG at evaluation time; piecewise-linear activations: leaky ReLU +
// hard sigmoid, no transcendentals anywhere).
//
// ## Trained output biases
// The offline evolutionary trainer (scripts/train-neural.mjs) fights
// populations of output-layer bias deltas in headless battles and ships the
// best genome as src/sim/neural-weights.json. At runtime the delta for the
// hull (fallback "default") is added to the output pre-activation — that IS
// the trained part of the network, exactly what training a bias term means.
// A missing/zero table is fully neutral: every head sits at its neutral 0.5
// and all doctrine formulas below reproduce their legacy constants exactly
// (the neutral contract, pinned by tests).
//
// ## How the heads are consumed (bounded, test-safe)
// movement.js decideShip and combat.js planOffensiveFires read `ship._nnOut`
// via nnHead(); every modulation formula is chosen so neutral (0.5) equals
// the legacy constant. The bounds keep the regression-locked guarantees
// (patrol bearing within the 50° budget, retreat speed floor 0.86×flank,
// standoff bands) intact for ANY head values.
//
// ## Comms interconnection
// Input slot 10 is the comms-web link health (comms.js): a cut-off unit stops
// trusting the side's shared picture; an aggressive brain with a live link
// hunts a fused contact it cannot locally see (the hunt branch in movement.js).
//
// The Rust kernel (rust/game-kernel nn.rs) keeps the same derivation for the
// WASM migration path; this module is the behaviour-authoritative twin.

import { NM } from "./constants.js";
import { MISSILES, missileDisplayRole } from "./missiles.js";
import { offensiveMissileCount } from "./ships.js";
import { commsLinkHealth } from "./comms.js";
import trainedTable from "./neural-weights.json" with { type: "json" };

export const NN_INPUTS = 16;
export const NN_HIDDEN = 20;
export const NN_OUTPUTS = 8;
const LEAK = 0.01;
const WEIGHT_SCALE = 0.8;

// Output head order (0..1; SPEED_BIAS is rebased to [-1,1] at consumption).
export const NN_OUTPUT_INDEX = Object.freeze({
  aggression: 0,
  speedBias: 1,
  huntUrgency: 2,
  caution: 3,
  stationKeep: 4,
  evasionUrgency: 5,
  commsTrust: 6,
  posture: 7
});

// --- trained bias table ------------------------------------------------------

let trainedBiases = trainedTable?.biases ?? {};

/// Override the trained table (the offline trainer's hook; the game itself
/// only ever uses the shipped JSON).
export function setTrainedBiases(table) {
  trainedBiases = table ?? {};
}

function trainedDeltaFor(hull) {
  const row = trainedBiases[hull] ?? trainedBiases.default;
  if (!Array.isArray(row)) return null;
  return row;
}

// --- deterministic derivation (SplitMix32) ------------------------------------

/// Proper SplitMix32: the state ADVANCES each draw (u32 wrap-around ops only).
function SplitMix32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x9e3779b9) >>> 0;
    let z = state;
    z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
    z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
    return (z ^ (z >>> 16)) >>> 0;
  };
}

function brainSeed(scenarioSeed, hull, unitId) {
  // FNV-1a over the seed string, separator, hull, separator, unit id.
  let h = 2166136261 >>> 0;
  const mix = (part) => {
    for (let i = 0; i < part.length; i++) {
      h ^= part.charCodeAt(i);
      h = Math.imul(h, 16777619) >>> 0;
    }
  };
  mix(String(scenarioSeed >>> 0));
  mix("\u0001");
  mix(String(hull ?? ""));
  mix("\u0002");
  mix(String(unitId ?? ""));
  return h >>> 0;
}

function createBrain(scenarioSeed, hull, unitId) {
  const next = SplitMix32(brainSeed(scenarioSeed, hull, unitId));
  const weight = () => (next() / 2147483647) * WEIGHT_SCALE - WEIGHT_SCALE;
  const w1 = new Float64Array(NN_INPUTS * NN_HIDDEN);
  const b1 = new Float64Array(NN_HIDDEN);
  const w2 = new Float64Array(NN_HIDDEN * NN_OUTPUTS);
  const b2 = new Float64Array(NN_OUTPUTS);
  for (let i = 0; i < w1.length; i++) w1[i] = weight();
  for (let i = 0; i < b1.length; i++) b1[i] = weight();
  for (let i = 0; i < w2.length; i++) w2[i] = weight();
  for (let i = 0; i < b2.length; i++) b2[i] = weight();
  return { w1, b1, w2, b2, trained: trainedDeltaFor(hull) };
}

const hardSigmoid = (x) => (x <= -2 ? 0 : x >= 2 ? 1 : (x + 2) / 4);

function evaluateBrain(brain, inputs) {
  const hidden = new Float64Array(NN_HIDDEN);
  for (let j = 0; j < NN_HIDDEN; j++) {
    // Fixed accumulation order: bias then inputs in index order.
    let sum = brain.b1[j];
    for (let i = 0; i < NN_INPUTS; i++) sum += brain.w1[i * NN_HIDDEN + j] * inputs[i];
    hidden[j] = sum > 0 ? sum : LEAK * sum;
  }
  const out = new Float64Array(NN_OUTPUTS);
  for (let k = 0; k < NN_OUTPUTS; k++) {
    let sum = brain.b2[k];
    for (let j = 0; j < NN_HIDDEN; j++) sum += hidden[j] * brain.w2[j * NN_OUTPUTS + k];
    // The trained output-bias delta enters here — the network's own bias
    // term, adjusted by the offline trainer.
    if (brain.trained) sum += brain.trained[k] ?? 0;
    out[k] = hardSigmoid(sum);
  }
  return out;
}

// --- input assembly (pure state inspection; every lane finite) ----------------

const clamp01 = (v) => (v > 1 ? 1 : v < 0 ? 0 : v);
const clampAbs1 = (v) => (v > 1 ? 1 : v < -1 ? -1 : v);
const fin = (v, fallback) => (Number.isFinite(v) ? v : fallback);

export function neuralInputs(sim, ship, context) {
  const { commsHealth, sharedHostile, incomingCount, nearestHostile, enemyForceRatio, axis } = context;
  const maxHp = Math.max(1, Math.ceil(ship.damageResist ?? 3));
  const healthFrac = clamp01(1 - fin(ship.damage, 0) / maxHp);
  const offensive = clamp01(offensiveMissileCount(ship, false) / 96);
  let defensive = 0;
  for (const [id, count] of Object.entries(ship.loadout ?? {})) {
    if (count > 0 && missileDisplayRole(id) === "anti_air") defensive += count;
  }
  const defensiveFrac = clamp01(defensive / 96);
  const ownTracks = clamp01(context.ownHostileTracks / 4);
  const sharedFrac = sharedHostile ? 1 : 0;
  const range = nearestHostile ? clamp01(fin(nearestHostile.rangeM, Infinity) / (400 * NM)) : 1;
  const bearing = nearestHostile
    ? fin(Math.atan2(fin(nearestHostile.track.y, ship.y) - ship.y, fin(nearestHostile.track.x, ship.x) - ship.x), ship.heading) - fin(ship.heading, 0)
    : 0;
  const quality = nearestHostile ? clamp01(fin(nearestHostile.track.quality, 0)) : 0;
  const incoming = clamp01(fin(incomingCount, 0) / 8);
  const fuel = ship.domain === "air" && ship.enduranceS > 0
    ? clamp01(fin(ship.fuelS, ship.enduranceS) / ship.enduranceS)
    : 1;
  const formationError = ship.station
    ? clamp01(Math.hypot(fin(ship.station.x, ship.x) - ship.x, fin(ship.station.y, ship.y) - ship.y) / (10 * NM))
    : 0;
  const axisAgreement = clampAbs1(Math.cos(fin(ship.heading, 0) - fin(axis, ship.heading ?? 0)));
  const enemyRatio = clamp01(fin(enemyForceRatio, 0.5));
  return [
    healthFrac,
    offensive,
    defensiveFrac,
    ownTracks,
    sharedFrac,
    range,
    clampAbs1(Math.sin(fin(bearing, 0))),
    clampAbs1(Math.cos(fin(bearing, 0))),
    quality,
    incoming,
    clamp01(fin(commsHealth, 0)),
    fuel,
    formationError,
    axisAgreement,
    enemyRatio,
    clamp01(1 - enemyRatio)
  ];
}

// --- the per-second layer ------------------------------------------------------

const NN_FRESH_HOSTILE_MAX_AGE_S = 60;
const MAX_HP_FLOOR = 1;

export function evaluateUnitNeural(sim, ship) {
  if (!ship._brain) ship._brain = createBrain(sim.seed >>> 0, ship.hull, ship.id);
  // Context: own nearest hostile track, incoming threats, comms health, the
  // side's freshest fused contact and the fleet axis. Pure inspection.
  let nearestHostile = null;
  let nearestRange = Infinity;
  let ownHostileTracks = 0;
  for (const track of ship.tracks.values()) {
    if (!track || track.side === ship.side || (track.quality ?? 0) <= 0.18) continue;
    ownHostileTracks++;
    const range = Math.hypot(fin(track.x, ship.x) - ship.x, fin(track.y, ship.y) - ship.y);
    if (range < nearestRange) {
      nearestRange = range;
      nearestHostile = { rangeM: range, track };
    }
  }
  let incomingCount = 0;
  for (const missile of sim._missilesByTarget?.get(ship.id) ?? []) {
    if (missile.alive && missile.side !== ship.side && missile.targetId === ship.id) incomingCount++;
  }
  let sharedHostile = null;
  let freshestAge = Infinity;
  const fused = sim.forcePicture?.get(ship.side);
  if (fused) {
    for (const track of fused.values()) {
      const age = Number.isFinite(track.age) ? track.age : Infinity;
      if (age <= NN_FRESH_HOSTILE_MAX_AGE_S && age < freshestAge) {
        freshestAge = age;
        sharedHostile = track;
      }
    }
  }
  const ownHull = Math.max(MAX_HP_FLOOR, Math.ceil(ship.damageResist ?? 3));
  const sideTotals = sideHullTotals(sim, ship.side);
  const enemyRatio = sideTotals.both > 0 ? sideTotals.enemy / sideTotals.both : 0.5;
  const context = {
    commsHealth: commsLinkHealth(sim, ship),
    sharedHostile,
    incomingCount,
    nearestHostile,
    ownHostileTracks,
    enemyForceRatio: enemyRatio,
    axis: sim.fleetCommand?.get(ship.side)?.axis,
    ownHullFraction: ownHull
  };
  const inputs = neuralInputs(sim, ship, context);
  ship._nnCtx = context;
  ship._nnOut = evaluateBrain(ship._brain, inputs);
  // UI telemetry (the info popover's 神经态势 bars) reads this — same values
  // that drive the behaviour.
  ship._nnTelemetry = {
    commsHealth: context.commsHealth,
    heads: [
      { key: "aggression", value: ship._nnOut[NN_OUTPUT_INDEX.aggression] },
      { key: "hunt", value: ship._nnOut[NN_OUTPUT_INDEX.huntUrgency] },
      { key: "caution", value: ship._nnOut[NN_OUTPUT_INDEX.caution] },
      { key: "station", value: ship._nnOut[NN_OUTPUT_INDEX.stationKeep] },
      { key: "evasion", value: ship._nnOut[NN_OUTPUT_INDEX.evasionUrgency] }
    ]
  };
}

const sideHullCache = new WeakMap();
function sideHullTotals(sim, side) {
  // Cached per second (pure read; hull totals change on damage/death between
  // ticks and one-second staleness is irrelevant to a ratio input).
  const key = Math.floor(sim.time);
  let entry = sideHullCache.get(sim);
  if (!entry || entry.at !== key) {
    const totals = new Map();
    for (const ship of sim.ships) {
      if (!ship.alive) continue;
      totals.set(ship.side, (totals.get(ship.side) ?? 0) + Math.max(MAX_HP_FLOOR, Math.ceil(ship.damageResist ?? 3)));
    }
    entry = { at: key, totals };
    sideHullCache.set(sim, entry);
  }
  let own = 0;
  let enemy = 0;
  for (const [s, hp] of entry.totals) {
    if (s === side) own = hp;
    else enemy += hp;
  }
  return { enemy, both: enemy + own };
}

/// Neutral-head accessor for the doctrine consumers: 0.5 when the brain has
/// not run (fixtures, first decision second) so every legacy constant holds.
export function nnHead(ship, index) {
  const nn = ship?._nnOut;
  if (!nn) return 0.5;
  const v = nn[index];
  return Number.isFinite(v) ? v : 0.5;
}
