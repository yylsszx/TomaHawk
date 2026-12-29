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
  createBrain,
  evaluateBrain,
  evaluateBrainJS,
  evaluateUnitNeural,
  getTrainedWeights,
  nnHead,
  neuralInputs,
  NN_INPUTS,
  NN_OUTPUTS,
  NN_OUTPUT_INDEX,
  NN_PARAMS,
  setPersonalityScale,
  setTrainedWeights,
  brainSeed
} from "../src/sim/neural.js";
import { commsLinkHealth } from "../src/sim/comms.js";
import {
  forceDisableNeuralKernel,
  neuralKernelActive,
  neuralKernelForward,
  __neuralKernelInternals
} from "../src/engine/kernel-neural.js";
import { NN_LEAK, NN_B3 } from "../src/sim/neural-shape.js";

// The per-unit neural layer: every unit is a unique brain (trained skill +
// seed/hull/id personality, no RNG at evaluation), the trained weight vector
// ships as data, and the heads modulate doctrine within bounds that keep
// every regression-locked guarantee. The Rust kernel must be bit-identical
// to the JavaScript twin. These tests pin that contract.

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

function eventDigest(sim) {
  return sim.events.map((e) => `${e.t.toFixed(3)}|${e.side}|${e.text}`).join("\n");
}

function bigBattle(seed) {
  // Mixed 8v8 at +-60 NM: contacts, raids, intercepts, evasive manoeuvres,
  // hunting and retreat all happen inside 2400 ticks.
  const sim = createScenario(seed, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  for (let i = 0; i < 8; i++) {
    const y = (i - 4) * 8 * NM;
    placeShip(sim, SIDE.BLUE, -60 * NM, y, i === 5 ? "FFG" : i === 2 ? "CCG" : "DDG");
    placeShip(sim, SIDE.RED, 60 * NM, -y, i === 5 ? "FFG" : i === 2 ? "CCG" : "DDG");
  }
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  return sim;
}

const bits = (f64) => {
  const u = new Uint32Array(f64.buffer, f64.byteOffset, f64.length * 2);
  return Array.from(u);
};

test("brains are deterministic per unit, unique per id and shaped 20-64-32-8", () => {
  const a = createBrain(5, "DDG", "B-1");
  const b = createBrain(5, "DDG", "B-1");
  assert.equal(a.w.length, NN_PARAMS);
  assert.deepEqual(Array.from(a.w.subarray(0, 64)), Array.from(b.w.subarray(0, 64)), "same seed/hull/id -> identical weights");
  assert.equal(a.seed, brainSeed(5, "DDG", "B-1"));
  const other = createBrain(5, "DDG", "B-2");
  assert.notDeepEqual(Array.from(a.w.subarray(0, 64)), Array.from(other.w.subarray(0, 64)), "different id -> different brain");
  const inputs = new Float64Array(NN_INPUTS).fill(0.3);
  const outA = evaluateBrain(a.w, inputs);
  const outB = evaluateBrain(b.w, inputs);
  assert.deepEqual(bits(outA), bits(outB), "same brain -> bit-identical heads");
  for (const v of outA) assert.ok(Number.isFinite(v) && v >= 0 && v <= 1);
});

test("neutral contract: reference brain with no personality sits every head at exactly 0.5", () => {
  const shipped = getTrainedWeights();
  setTrainedWeights(null);
  setPersonalityScale(0);
  try {
    const sim = runningScenario(11);
    for (let i = 0; i < 600; i++) stepSim(sim, 0.25);
    let checked = 0;
    for (const ship of sim.ships) {
      if (!ship._nnOut) continue;
      for (const v of ship._nnOut) {
        assert.equal(v, 0.5, `${ship.id} head must be exactly neutral`);
        checked++;
      }
    }
    assert.ok(checked >= 16, `expected heads to have been evaluated, saw ${checked}`);
  } finally {
    setPersonalityScale(0.15);
    setTrainedWeights(shipped);
  }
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

test("the shipped trained weights drive every brain (the trained skill)", () => {
  const trained = getTrainedWeights();
  assert.ok(trained, "src/sim/neural-weights.json must ship a trained weight vector");
  assert.equal(trained.length, NN_PARAMS);
  // The trained vector differs from the reference (zero) vector.
  let norm = 0;
  for (let i = 0; i < NN_PARAMS; i++) norm += trained[i] * trained[i];
  assert.ok(norm > 0, "trained weights must be non-zero");
  // A unit's brain is trained skill + personality: it is neither the raw
  // trained vector nor the reference.
  const sim = runningScenario(31);
  evaluateUnitNeural(sim, sim.ships[0]);
  const w = sim.ships[0]._brain.w;
  let trainedDist = 0;
  for (let i = 0; i < NN_PARAMS; i++) trainedDist += Math.abs(w[i] - trained[i]);
  assert.ok(trainedDist > 0, "personality perturbs the trained vector per unit");
});

test("the neural layer keeps the whole battle deterministic", () => {
  const run = () => {
    const sim = runningScenario(13);
    for (let i = 0; i < 400; i++) stepSim(sim, 0.25);
    return eventDigest(sim);
  };
  assert.equal(run(), run(), "same seed + same trained weights -> identical event stream");
});

test("nnHead reads neutral 0.5 without a brain", () => {
  assert.equal(nnHead({}, NN_OUTPUT_INDEX.aggression), 0.5);
  assert.equal(nnHead({ _nnOut: new Float64Array([NaN, 0, 0, 0, 0, 0, 0, 0]) }, 0), 0.5);
});

test("neuralInputs is finite on a damaged ship (NaN-proof contract) and has 20 lanes", () => {
  const sim = runningScenario(17);
  const ship = sim.ships[0];
  ship.damage = 1;
  const out = new Float64Array(NN_INPUTS).fill(-7);
  neuralInputs(sim, ship, {
    commsHealth: 0,
    sharedHostile: null,
    incomingCount: 3,
    nearestHostile: null,
    ownHostileTracks: 2,
    enemyForceRatio: 0.5,
    axis: undefined,
    friendlyNearestM: NaN,
    sideOffensive: 5,
    sideIncoming: 0
  }, out, 0);
  assert.equal(out.length, NN_INPUTS);
  for (const v of out) assert.ok(Number.isFinite(v) && v >= -1 && v <= 1, `input lane must be finite and normalised, got ${v}`);
  // Lanes written at an offset too (the batch path).
  const wide = new Float64Array(NN_INPUTS * 2).fill(-7);
  neuralInputs(sim, ship, {
    commsHealth: 1, sharedHostile: { x: 0, y: 0 }, incomingCount: 0, nearestHostile: null,
    ownHostileTracks: 0, enemyForceRatio: 0.5, axis: 0, friendlyNearestM: 10 * NM, sideOffensive: 0, sideIncoming: 0
  }, wide, NN_INPUTS);
  assert.equal(wide[0], -7, "the first lane of the previous row is untouched");
  assert.notEqual(wide[NN_INPUTS], -7, "the offset row is written");
});

test("comms web: lone unit is off the net, fleet proximity is full, relays double the reach", () => {
  const sim = createScenario(23, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  const lone = placeShip(sim, SIDE.BLUE, 0, 0, "DDG");
  assert.equal(commsLinkHealth(sim, lone), 0, "no same-side node in reach -> off the net");
  placeShip(sim, SIDE.BLUE, 50 * NM, 0, "DDG");
  assert.equal(commsLinkHealth(sim, lone), 1, "a wingman within half-range -> full link");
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

test("the Rust neural kernel is bit-identical to the JavaScript twin", () => {
  assert.ok(neuralKernelActive(), "the Rust neural kernel should load under Node (npm run wasm:neural)");
  assert.equal(__neuralKernelInternals().slotBytes, NN_PARAMS * 8);
  // Deterministic pseudo-random brains and inputs (no Math.random so a
  // failure is reproducible).
  let s = 12345;
  const rnd = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const n = 1100; // > MAX_BATCH (1024): exercises the kernel mirror's chunking
  const inputs = new Float64Array(n * NN_INPUTS);
  for (let i = 0; i < inputs.length; i++) inputs[i] = rnd() * 2 - 1;
  const brains = [];
  for (let i = 0; i < n; i++) brains.push(createBrain(1000 + i, i % 3 === 0 ? "DDG" : "FFG", `K-${i}`));
  const kernelOut = new Float64Array(n * NN_OUTPUTS);
  assert.ok(neuralKernelForward(brains, inputs, n, kernelOut), "kernel serves the batch");
  const twinOut = new Float64Array(n * NN_OUTPUTS);
  for (let i = 0; i < n; i++) evaluateBrainJS(brains[i].w, inputs, i * NN_INPUTS, twinOut, i * NN_OUTPUTS);
  assert.deepEqual(bits(kernelOut), bits(twinOut), "every head of every brain bit-identical");
  // Saturating and extreme inputs too (hard sigmoid rails, leaky ReLU floor).
  const extreme = new Float64Array(NN_INPUTS * 3);
  for (let i = 0; i < NN_INPUTS; i++) { extreme[i] = 1e300; extreme[NN_INPUTS + i] = -1e300; extreme[2 * NN_INPUTS + i] = 0; }
  const three = brains.slice(0, 3);
  const kOut = new Float64Array(3 * NN_OUTPUTS);
  neuralKernelForward(three, extreme, 3, kOut);
  const jOut = new Float64Array(3 * NN_OUTPUTS);
  for (let i = 0; i < 3; i++) evaluateBrainJS(three[i].w, extreme, i * NN_INPUTS, jOut, i * NN_OUTPUTS);
  assert.deepEqual(bits(kOut), bits(jOut), "extreme inputs bit-identical");
  for (const v of kOut) assert.ok(Number.isFinite(v) && v >= 0 && v <= 1);
  // A brain whose hidden layer stays negative exercises the leaky floor.
  const floorBrain = { w: new Float64Array(NN_PARAMS) };
  for (let i = 0; i < NN_PARAMS; i++) floorBrain.w[i] = i < NN_B3 ? 0 : -0.5;
  const zeros = new Float64Array(NN_INPUTS);
  const fK = new Float64Array(NN_OUTPUTS);
  neuralKernelForward([floorBrain], zeros, 1, fK);
  const fJ = evaluateBrain(floorBrain.w, zeros);
  assert.deepEqual(bits(fK), bits(fJ));
  for (const v of fJ) assert.equal(v, (-0.5 + 2) / 4, "b3 alone flows through zero hidden layers");
  assert.ok(NN_LEAK > 0);
});

test("A/B: the battle is identical with the Rust kernel on and off", () => {
  const run = () => {
    const sim = bigBattle(411);
    for (let i = 0; i < 1200; i++) stepSim(sim, 0.25);
    return eventDigest(sim);
  };
  assert.ok(neuralKernelActive(), "kernel on for the first run");
  const on = run();
  let headsKernel = 0;
  {
    const sim = bigBattle(411);
    for (let i = 0; i < 40; i++) stepSim(sim, 0.25);
    for (const ship of sim.ships) if (ship._nnOut) headsKernel += ship._nnOut[NN_OUTPUT_INDEX.aggression];
  }
  forceDisableNeuralKernel();
  assert.equal(neuralKernelActive(), false);
  const off = run();
  let headsTwin = 0;
  {
    const sim = bigBattle(411);
    for (let i = 0; i < 40; i++) stepSim(sim, 0.25);
    for (const ship of sim.ships) if (ship._nnOut) headsTwin += ship._nnOut[NN_OUTPUT_INDEX.aggression];
  }
  assert.equal(on, off, "kernel and twin must produce the same event stream");
  assert.equal(headsKernel, headsTwin, "and the same heads");
  assert.ok(on.length > 0, "the battle produced events");
});
