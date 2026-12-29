// Per-unit micro neural network — the behaviour-authoritative JavaScript
// implementation, twin of the Rust inference kernel (rust/neural-kernel,
// loaded through src/engine/kernel-neural.js).
//
// ## The network
// Every unit carries a feed-forward network — 20 tactical inputs -> 64 -> 32
// -> 8 doctrine heads (3,688 f64 weights) — evaluated once per decision
// second. The weight vector is
//
//     w(unit) = TRAINED + PERSONALITY * delta(seed, hull, unit id)
//
// TRAINED is the fleet's learned skill (src/sim/neural-weights.json, produced
// by the offline trainer scripts/train-neural.mjs); PERSONALITY (0.15) is a
// deterministic per-unit perturbation drawn from SplitMix32 seeded by
// FNV-1a(scenario seed, hull, unit id). So every unit is unique, every unit
// inherits the trained doctrine, and the same scenario always produces the
// same brains (the determinism invariant holds bit-for-bit: no RNG at
// evaluation time, piecewise-linear activations only — leaky ReLU and hard
// sigmoid, no transcendentals anywhere in the network).
//
// ## The neutral contract
// With no trained table every weight is just the personality perturbation
// and every head sits at 0.5 (within the small personality spread); with
// the personality scale at 0 they are exactly 0.5. Every doctrine formula
// that consumes a head is written so 0.5 reproduces its legacy constant
// exactly, and every modulation is bounded so the regression-locked
// guarantees (patrol bearing budget, retreat speed floor, standoff bands,
// interceptor limits) hold for any head values.
//
// ## How the heads are consumed
// movement.js decideShip and combat.js planOffensiveFires / planDefensiveFires
// read `ship._nnOut` via nnHead(): aggression (fire cadence, raid sizing,
// stand-off distance, the hunt branch), speedBias (sprint/loiter),
// huntUrgency (patrol reach, hunting shared contacts), caution (defensive
// engagement thresholds), stationKeep (holding station vs prosecuting),
// evasionUrgency (break manoeuvre), commsTrust (how much a remote CEC track
// must outshine the local one), posture (patrol bearing bend).
//
// ## Inputs
// Lanes 0-16 are the unit's own situation (health, magazines, tracks, the
// nearest hostile in bearing/range/quality, incoming threats, comms web
// health, fuel, formation error, fleet-axis agreement, enemy force ratio,
// domain and hull size, nearest friendly); lanes 17-19 are the side's battle
// intensity (offensive missiles in flight, incoming raid size, time). See
// neuralInputs for the exact normalisation.
//
// ## Comms interconnection
// Input lane 10 is the comms-web link health (comms.js): a cut-off unit
// stops trusting the side's shared picture; an aggressive brain with a live
// link hunts a fused contact it cannot locally see (the hunt branch in
// movement.js).

import { NM } from "./constants.js";
import { missileDisplayRole } from "./missiles.js";
import { offensiveMissileCount } from "./ships.js";
import { commsLinkHealth } from "./comms.js";
import { neuralKernelForward } from "../engine/kernel-neural.js";
import {
  NN_INPUTS,
  NN_H1,
  NN_H2,
  NN_OUTPUTS,
  NN_PARAMS,
  NN_W1,
  NN_B1,
  NN_W2,
  NN_B2,
  NN_W3,
  NN_B3,
  NN_LEAK
} from "./neural-shape.js";
import trainedTable from "./neural-weights.json" with { type: "json" };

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

export { NN_INPUTS, NN_H1, NN_H2, NN_OUTPUTS, NN_PARAMS };

// --- trained weights + personality --------------------------------------------

export const NN_PERSONALITY = 0.15;
export const NN_FRESH_HOSTILE_MAX_AGE_S = 60;

let personalityScale = NN_PERSONALITY;
let trainedWeights = parseTrained(trainedTable);
// Optional per-side override (the offline trainer fights the trained brain
// against the reference brain in one battle). The game never sets it.
let trainedBySide = null;

function parseTrained(table) {
  const row = table?.weights?.default;
  if (!Array.isArray(row) || row.length !== NN_PARAMS) return null;
  const w = new Float64Array(NN_PARAMS);
  for (let i = 0; i < NN_PARAMS; i++) {
    const v = row[i];
    w[i] = typeof v === "number" && Number.isFinite(v) ? v : 0;
  }
  return w;
}

/// Replace the trained weight vector (the offline trainer's hook; the game
/// itself only ever uses the shipped JSON). `null` = reference brain. With a
/// `side`, the override applies to that side's units only.
export function setTrainedWeights(weights, side) {
  const w = weights ? Float64Array.from(weights) : null;
  if (side) {
    trainedBySide ??= new Map();
    trainedBySide.set(side, w);
    return;
  }
  trainedWeights = w;
  trainedBySide = null;
}

export function getTrainedWeights() {
  return trainedWeights;
}

/// Per-unit perturbation scale (tests pin the neutral contract at 0).
export function setPersonalityScale(scale) {
  personalityScale = scale;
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

export function brainSeed(scenarioSeed, hull, unitId) {
  // FNV-1a over the seed string, separators, hull and unit id.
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

/// Build a unit's weight vector: trained skill + personality perturbation.
export function createBrain(scenarioSeed, hull, unitId, side) {
  const seed = brainSeed(scenarioSeed, hull, unitId);
  const next = SplitMix32(seed);
  const w = new Float64Array(NN_PARAMS);
  const t = (side && trainedBySide?.has(side) ? trainedBySide.get(side) : trainedWeights);
  const p = personalityScale;
  for (let i = 0; i < NN_PARAMS; i++) {
    const delta = (next() / 4294967295) * 2 - 1; // SplitMix32 yields a full u32: [-1, 1]
    w[i] = (t ? t[i] : 0) + delta * p;
  }
  return { w, seed };
}

// --- forward pass (the kernel's bit-identical twin) ----------------------------

const hidden1 = new Float64Array(NN_H1);
const hidden2 = new Float64Array(NN_H2);
const hardSigmoid = (x) => (x <= -2 ? 0 : x >= 2 ? 1 : (x + 2) / 4);

/// Evaluate one brain. `x` is NN_INPUTS f64 at `xOffset`, the NN_OUTPUTS
/// heads are written to `out` at `outOffset`. Accumulation order is fixed
/// (bias, then inputs in index order) and must mirror rust/neural-kernel.
export function evaluateBrainJS(w, x, xOffset, out, outOffset) {
  for (let j = 0; j < NN_H1; j++) hidden1[j] = w[NN_B1 + j];
  for (let i = 0; i < NN_INPUTS; i++) {
    const xi = x[xOffset + i];
    const row = NN_W1 + i * NN_H1;
    for (let j = 0; j < NN_H1; j++) hidden1[j] += w[row + j] * xi;
  }
  for (let j = 0; j < NN_H1; j++) {
    const v = hidden1[j];
    hidden1[j] = v > 0 ? v : NN_LEAK * v;
  }
  for (let k = 0; k < NN_H2; k++) hidden2[k] = w[NN_B2 + k];
  for (let j = 0; j < NN_H1; j++) {
    const hj = hidden1[j];
    const row = NN_W2 + j * NN_H2;
    for (let k = 0; k < NN_H2; k++) hidden2[k] += w[row + k] * hj;
  }
  for (let k = 0; k < NN_H2; k++) {
    const v = hidden2[k];
    hidden2[k] = v > 0 ? v : NN_LEAK * v;
  }
  const o0 = outOffset;
  for (let o = 0; o < NN_OUTPUTS; o++) out[o0 + o] = w[NN_B3 + o];
  for (let k = 0; k < NN_H2; k++) {
    const hk = hidden2[k];
    const row = NN_W3 + k * NN_OUTPUTS;
    for (let o = 0; o < NN_OUTPUTS; o++) out[o0 + o] += w[row + o] * hk;
  }
  for (let o = 0; o < NN_OUTPUTS; o++) out[o0 + o] = hardSigmoid(out[o0 + o]);
}

/// Convenience wrapper (allocates): heads for one brain on one input vector.
export function evaluateBrain(w, inputs) {
  const out = new Float64Array(NN_OUTPUTS);
  evaluateBrainJS(w, inputs, 0, out, 0);
  return out;
}

// --- input assembly (pure state inspection; every lane finite) ----------------

const clamp01 = (v) => (v > 1 ? 1 : v < 0 ? 0 : v);
const clampAbs1 = (v) => (v > 1 ? 1 : v < -1 ? -1 : v);
const fin = (v, fallback) => (Number.isFinite(v) ? v : fallback);
const MAX_HP_FLOOR = 1;

export const NN_INPUT_NAMES = Object.freeze([
  "health", "offensive", "defensive", "ownTracks", "sharedContact",
  "range", "sinBearing", "cosBearing", "quality", "incoming",
  "commsHealth", "fuel", "formationError", "axisAgreement", "enemyRatio",
  "isAir", "hullSize", "friendlyNearest", "sideOffensiveInFlight", "sideIncoming"
]);

/// Write the NN_INPUTS normalised lanes into `out` at `offset`.
export function neuralInputs(sim, ship, context, out, offset) {
  const { commsHealth, sharedHostile, incomingCount, nearestHostile, enemyForceRatio, axis, sideOffensive, sideIncoming } = context;
  const maxHp = Math.max(MAX_HP_FLOOR, Math.ceil(ship.damageResist ?? 3));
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
  const isAir = ship.domain === "air" ? 1 : 0;
  const hullSize = clamp01(maxHp / 6);
  const friendlyNearest = fin(context.friendlyNearestM, Infinity);
  const o = offset;
  out[o] = healthFrac;
  out[o + 1] = offensive;
  out[o + 2] = defensiveFrac;
  out[o + 3] = ownTracks;
  out[o + 4] = sharedFrac;
  out[o + 5] = range;
  out[o + 6] = clampAbs1(Math.sin(fin(bearing, 0)));
  out[o + 7] = clampAbs1(Math.cos(fin(bearing, 0)));
  out[o + 8] = quality;
  out[o + 9] = incoming;
  out[o + 10] = clamp01(fin(commsHealth, 0));
  out[o + 11] = fuel;
  out[o + 12] = formationError;
  out[o + 13] = axisAgreement;
  out[o + 14] = enemyRatio;
  out[o + 15] = isAir;
  out[o + 16] = hullSize;
  out[o + 17] = Number.isFinite(friendlyNearest) ? clamp01(friendlyNearest / (160 * NM)) : 1;
  out[o + 18] = clamp01(fin(sideOffensive, 0) / 48);
  out[o + 19] = clamp01(fin(sideIncoming, 0) / 32);
}

// --- per-second shared context (pure read; one computation per sim-second) -----

const layerCache = new WeakMap(); // sim -> { at, hullTotals, freshest, missiles }

function sideHullTotals(sim, side) {
  // Hull totals change on damage/death between ticks; one-second staleness is
  // irrelevant to a ratio input and keeps the scan to once per second.
  const key = Math.floor(sim.time);
  let entry = layerCache.get(sim);
  if (!entry || entry.at !== key) {
    entry = { at: key, hullTotals: null, freshest: null, missiles: null };
    layerCache.set(sim, entry);
  }
  if (!entry.hullTotals) {
    const totals = new Map();
    for (const ship of sim.ships) {
      if (!ship.alive) continue;
      totals.set(ship.side, (totals.get(ship.side) ?? 0) + Math.max(MAX_HP_FLOOR, Math.ceil(ship.damageResist ?? 3)));
    }
    entry.hullTotals = totals;
  }
  let own = 0;
  let enemy = 0;
  for (const [s, hp] of entry.hullTotals) {
    if (s === side) own = hp;
    else enemy += hp;
  }
  return { enemy, both: enemy + own };
}

/// The side's freshest fused hostile track (age <= 60 s), shared by every
/// unit of that side for the second.
function freshestSharedHostile(sim, side) {
  const entry = layerCache.get(sim);
  if (!entry || entry.at !== Math.floor(sim.time)) return null;
  if (!entry.freshest) {
    entry.freshest = new Map();
    if (sim.forcePicture) {
      for (const [s, fused] of sim.forcePicture) {
        let best = null;
        let freshestAge = Infinity;
        for (const track of fused.values()) {
          // Ships and aircraft only: missile tracks ("M-") are not something
          // a unit hunts.
          if (String(track.id ?? "").startsWith("M-")) continue;
          const age = Number.isFinite(track.age) ? track.age : Infinity;
          if (age <= NN_FRESH_HOSTILE_MAX_AGE_S && age < freshestAge) {
            freshestAge = age;
            best = track;
          }
        }
        entry.freshest.set(s, best);
      }
    }
  }
  return entry.freshest.get(side) ?? null;
}

/// Per-side missile intensity: offensive missiles in flight and hostile
/// missiles inbound on the side's units.
function sideMissileIntensity(sim, side) {
  const entry = layerCache.get(sim);
  if (!entry || entry.at !== Math.floor(sim.time)) return { offensive: 0, incoming: 0 };
  if (!entry.missiles) {
    const table = new Map();
    for (const side of entry.hullTotals?.keys() ?? []) table.set(side, { offensive: 0, incoming: 0 });
    for (const missile of sim._aliveMissiles ?? sim.missiles) {
      if (!missile.alive) continue;
      const own = table.get(missile.side);
      if (own && missile.launchRole === "anti_ship") own.offensive++;
      const targetSide = sim._shipById?.get(missile.targetId)?.side;
      if (targetSide && targetSide !== missile.side) {
        let row = table.get(targetSide);
        if (!row) table.set(targetSide, (row = { offensive: 0, incoming: 0 }));
        row.incoming++;
      }
    }
    entry.missiles = table;
  }
  return entry.missiles.get(side) ?? { offensive: 0, incoming: 0 };
}

function nearestFriendlyRange(sim, ship) {
  let best = Infinity;
  for (const other of sim._shipsBySide?.get(ship.side) ?? sim.ships) {
    if (!other.alive || other.id === ship.id) continue;
    const dx = fin(other.x, 0) - fin(ship.x, 0);
    const dy = fin(other.y, 0) - fin(ship.y, 0);
    const d = dx * dx + dy * dy;
    if (d < best) best = d;
  }
  return Number.isFinite(best) ? Math.sqrt(best) : Infinity;
}

/// Assemble the tactical context of one unit (pure inspection).
export function neuralContext(sim, ship) {
  // Own hostile tracks: squared distances during the scan (one sqrt for the
  // winner) — this loop is the hot spot of the context assembly.
  let nearestHostile = null;
  let nearestRangeSq = Infinity;
  let ownHostileTracks = 0;
  const sx = fin(ship.x, 0);
  const sy = fin(ship.y, 0);
  for (const track of ship.tracks.values()) {
    if (!track || track.side === ship.side || (track.quality ?? 0) <= 0.18) continue;
    ownHostileTracks++;
    const dx = fin(track.x, sx) - sx;
    const dy = fin(track.y, sy) - sy;
    const rangeSq = dx * dx + dy * dy;
    if (rangeSq < nearestRangeSq) {
      nearestRangeSq = rangeSq;
      nearestHostile = track;
    }
  }
  const nearest = nearestHostile
    ? { rangeM: Math.sqrt(nearestRangeSq), track: nearestHostile }
    : null;
  let incomingCount = 0;
  for (const missile of sim._missilesByTarget?.get(ship.id) ?? []) {
    if (missile.alive && missile.side !== ship.side && missile.targetId === ship.id) incomingCount++;
  }
  const totals = sideHullTotals(sim, ship.side);
  const intensity = sideMissileIntensity(sim, ship.side);
  return {
    commsHealth: commsLinkHealth(sim, ship),
    sharedHostile: freshestSharedHostile(sim, ship.side),
    incomingCount,
    nearestHostile: nearest,
    ownHostileTracks,
    enemyForceRatio: totals.both > 0 ? totals.enemy / totals.both : 0.5,
    axis: sim.fleetCommand?.get(ship.side)?.axis,
    friendlyNearestM: nearestFriendlyRange(sim, ship),
    sideOffensive: intensity.offensive,
    sideIncoming: intensity.incoming
  };
}

// --- the per-second layer --------------------------------------------------------

const MAX_BATCH = 1024;
const batchInputs = new Float64Array(MAX_BATCH * NN_INPUTS);
const batchOutputs = new Float64Array(MAX_BATCH * NN_OUTPUTS);
const batchBrains = new Array(MAX_BATCH);
const batchShips = new Array(MAX_BATCH);

/// A unit's brain, rebuilt when missing or malformed (a JSON-round-tripped
/// save carries no brain: it is regenerated deterministically).
function ensureBrain(sim, ship) {
  const brain = ship._brain;
  if (brain && brain.w instanceof Float64Array && brain.w.length === NN_PARAMS) return brain;
  ship._brain = createBrain(sim.seed >>> 0, ship.hull, ship.id, ship.side);
  return ship._brain;
}

/// Evaluate one unit now (context + forward pass + telemetry). Used by
/// tests and by evaluateNeuralLayer for every due unit.
export function evaluateUnitNeural(sim, ship) {
  if (!ship.alive) return;
  ensureBrain(sim, ship);
  const context = neuralContext(sim, ship);
  neuralInputs(sim, ship, context, batchInputs, 0);
  if (!(ship._nnOut instanceof Float64Array) || ship._nnOut.length !== NN_OUTPUTS) ship._nnOut = new Float64Array(NN_OUTPUTS);
  if (!neuralKernelForward([ship._brain], batchInputs, 1, batchOutputs)) {
    evaluateBrainJS(ship._brain.w, batchInputs, 0, batchOutputs, 0);
  }
  ship._nnOut.set(batchOutputs.subarray(0, NN_OUTPUTS));
  ship._nnCtx = context;
  writeTelemetry(ship, context);
}

function writeTelemetry(ship, context) {
  // UI telemetry (the info popover's 神经态势 bars) reads this — the same
  // values that drive the behaviour. Mutated in place: no per-second garbage.
  const t = ship._nnTelemetry ?? (ship._nnTelemetry = {
    commsHealth: 0,
    heads: [
      { key: "aggression", value: 0 },
      { key: "hunt", value: 0 },
      { key: "caution", value: 0 },
      { key: "station", value: 0 },
      { key: "evasion", value: 0 }
    ]
  });
  const out = ship._nnOut;
  t.commsHealth = context.commsHealth;
  t.heads[0].value = out[NN_OUTPUT_INDEX.aggression];
  t.heads[1].value = out[NN_OUTPUT_INDEX.huntUrgency];
  t.heads[2].value = out[NN_OUTPUT_INDEX.caution];
  t.heads[3].value = out[NN_OUTPUT_INDEX.stationKeep];
  t.heads[4].value = out[NN_OUTPUT_INDEX.evasionUrgency];
}

/// The per-decision-second layer: every alive unit whose second is due gets
/// its brain evaluated, as one batched kernel call when the kernel is up.
/// Deterministic: fixed ship order, no RNG in evaluation.
export function evaluateNeuralLayer(sim) {
  const ships = sim._aliveShips ?? sim.ships;
  let n = 0;
  for (const ship of ships) {
    if (!ship.alive) continue;
    if (ship._nnNextAt != null && sim.time < ship._nnNextAt) continue;
    ship._nnNextAt = sim.time + 1;
    ensureBrain(sim, ship);
    const context = neuralContext(sim, ship);
    neuralInputs(sim, ship, context, batchInputs, n * NN_INPUTS);
    ship._nnCtx = context;
    batchBrains[n] = ship._brain;
    batchShips[n] = ship;
    n++;
    if (n === MAX_BATCH) {
      flushBatch(sim, n);
      n = 0;
    }
  }
  if (n > 0) flushBatch(sim, n);
}

function flushBatch(sim, n) {
  if (!neuralKernelForward(batchBrains, batchInputs, n, batchOutputs)) {
    for (let i = 0; i < n; i++) evaluateBrainJS(batchBrains[i].w, batchInputs, i * NN_INPUTS, batchOutputs, i * NN_OUTPUTS);
  }
  const done = n;
  // Write the heads back to the units of this batch in order.
  for (let i = 0; i < done; i++) {
    const ship = batchShips[i];
    if (!(ship._nnOut instanceof Float64Array) || ship._nnOut.length !== NN_OUTPUTS) ship._nnOut = new Float64Array(NN_OUTPUTS);
    ship._nnOut.set(batchOutputs.subarray(i * NN_OUTPUTS, i * NN_OUTPUTS + NN_OUTPUTS));
    writeTelemetry(ship, ship._nnCtx);
  }
}

/// Neutral-head accessor for the doctrine consumers: 0.5 when the brain has
/// not run (fixtures, first decision second) so every legacy constant holds.
export function nnHead(ship, index) {
  const nn = ship?._nnOut;
  if (!nn) return 0.5;
  const v = nn[index];
  return Number.isFinite(v) ? v : 0.5;
}
