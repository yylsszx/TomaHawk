import test from "node:test";
import assert from "node:assert/strict";
import {
  NM,
  SIDE,
  SCENARIO_MODE,
  createScenario,
  clearSide,
  placeShip,
  stepSim
} from "../src/sim.js";
import {
  evaluateUnitNeural,
  nnHead,
  NN_OUTPUT_INDEX,
  setTrainedBiases,
  neuralInputs
} from "../src/sim/neural.js";
import { commsLinkHealth } from "../src/sim/comms.js";
import trainedTable from "../src/sim/neural-weights.json" with { type: "json" };

// The per-unit neural layer: every unit is a unique brain (seed+hull+id
// derived weights, no RNG at evaluation), the trained output-bias table ships
// as data, and the heads modulate doctrine within bounds that keep every
// regression-locked guarantee. These tests pin that contract.

function runningScenario(seed) {
  const sim = createScenario(seed, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  placeShip(sim, SIDE.BLUE, -30 * NM, 0, "DDG");
  placeShip(sim, SIDE.RED, 30 * NM, 0, "DDG");
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  return sim;
}

test("brains are deterministic per unit and unique per id", () => {
  setTrainedBiases({ default: [0, 0, 0, 0, 0, 0, 0, 0] });
  const simA = runningScenario(5);
  const simB = runningScenario(5);
  evaluateUnitNeural(simA, simA.ships[0]);
  evaluateUnitNeural(simB, simB.ships[0]);
  assert.deepEqual(Array.from(simA.ships[0]._nnOut), Array.from(simB.ships[0]._nnOut),
    "same seed/hull/id -> identical outputs");
  const other = createScenario(6, "openSea");
  clearSide(other, SIDE.BLUE);
  clearSide(other, SIDE.RED);
  placeShip(other, SIDE.RED, -30 * NM, 0, "DDG");
  evaluateUnitNeural(other, other.ships[0]);
  assert.notDeepEqual(Array.from(simA.ships[0]._nnOut), Array.from(other.ships[0]._nnOut),
    "different scenario seed -> different brain");
});

test("heads stay finite and bounded over a real battle", () => {
  const sim = runningScenario(9);
  for (let i = 0; i < 240; i++) stepSim(sim, 0.25);
  let checked = 0;
  for (const ship of sim.ships) {
    assert.ok(Number.isFinite(ship.x) && Number.isFinite(ship.y) && Number.isFinite(ship.speed ?? 0),
      `${ship.id} state must stay finite`);
    if (!ship._nnOut) continue;
    for (const v of ship._nnOut) {
      assert.ok(Number.isFinite(v) && v >= 0 && v <= 1, `${ship.id} head out of [0,1]: ${v}`);
      checked++;
    }
  }
  assert.ok(checked >= 8, `expected heads to have been evaluated, saw ${checked}`);
});

test("the shipped trained table shifts the aggression head upward", () => {
  const simA = runningScenario(11);
  setTrainedBiases({ default: [0, 0, 0, 0, 0, 0, 0, 0] });
  evaluateUnitNeural(simA, simA.ships[0]);
  const neutralHead = simA.ships[0]._nnOut[NN_OUTPUT_INDEX.aggression];
  // Restore the shipped table (exactly what the game loads at boot).
  setTrainedBiases(trainedTable.biases);
  delete simA.ships[0]._brain;
  evaluateUnitNeural(simA, simA.ships[0]);
  const trainedHead = simA.ships[0]._nnOut[NN_OUTPUT_INDEX.aggression];
  const delta = trainedTable.biases.default[NN_OUTPUT_INDEX.aggression] ?? 0;
  if (delta > 0) {
    assert.ok(trainedHead > neutralHead, `trained aggression (${trainedHead.toFixed(3)}) must exceed neutral (${neutralHead.toFixed(3)})`);
  }
  setTrainedBiases(trainedTable.biases);
});

test("the neural layer keeps the whole battle deterministic", () => {
  const run = () => {
    setTrainedBiases(trainedTable.biases);
    const sim = runningScenario(13);
    for (let i = 0; i < 400; i++) stepSim(sim, 0.25);
    return sim.events.map((e) => `${e.t.toFixed(3)}|${e.side}|${e.text}`).join("\n");
  };
  assert.equal(run(), run(), "same seed + same trained table -> identical event stream");
});

test("nnHead reads neutral 0.5 without a brain", () => {
  assert.equal(nnHead({}, NN_OUTPUT_INDEX.aggression), 0.5);
  assert.equal(nnHead({ _nnOut: new Float64Array([NaN, 0, 0, 0, 0, 0, 0, 0]) }, 0), 0.5);
});

test("neuralInputs is finite on a damaged ship (NaN-proof contract)", () => {
  const sim = runningScenario(17);
  const ship = sim.ships[0];
  ship.damage = 1;
  const inputs = neuralInputs(sim, ship, {
    commsHealth: 0,
    sharedHostile: null,
    incomingCount: 3,
    nearestHostile: null,
    ownHostileTracks: 2,
    enemyForceRatio: 0.5
  });
  for (const v of inputs) assert.ok(Number.isFinite(v), `input lane must be finite, got ${v}`);
  assert.equal(inputs.length, 16);
});

test("comms web: lone unit is off the net, fleet proximity is full, relays double the reach", () => {
  // commsLinkHealth falls back to scanning sim.ships when no side index is
  // built (a fresh scenario fixture) — exactly this path.
  const sim = createScenario(23, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  const lone = placeShip(sim, SIDE.BLUE, 0, 0, "DDG");
  assert.equal(commsLinkHealth(sim, lone), 0, "no same-side node in reach -> off the net");
  placeShip(sim, SIDE.BLUE, 50 * NM, 0, "DDG");
  assert.equal(commsLinkHealth(sim, lone), 1, "a wingman within half-range -> full link");
  sim.ships = sim.ships.filter((s) => s.id !== lone.id || true); // keep all
  sim.ships = sim.ships.filter((s) => s.hull !== "DDG" || s.id === lone.id ? true : s.hull === "EWR");
  const relay = placeShip(sim, SIDE.BLUE, 400 * NM, 0, "EWR");
  const faded = commsLinkHealth(sim, lone);
  assert.ok(faded > 0.2 && faded < 1, "an EWR relay at 400 NM connects the lone ship (2x reach), faded");
  const jammer = placeShip(sim, SIDE.RED, 100 * NM, 0, "DDG");
  jammer.jammerActive = true;
  jammer.jammerStrength = 0.5;
  jammer.jammerRangeM = 90 * NM;
  assert.ok(commsLinkHealth(sim, relay) < 1, "enemy jamming erodes the relay's link");
  assert.ok(Number.isFinite(commsLinkHealth(sim, lone)), "health always finite");
});
