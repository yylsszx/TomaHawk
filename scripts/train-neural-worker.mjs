// Worker for the offline neural trainer (scripts/train-neural.mjs): runs
// headless battles of the trained brain (Blue) against the reference brain
// (Red) and reports the per-seed fitness. One battle at a time per message so
// the parent can balance the two cores with fine-grained work units.
//
// Message in : { id, weights: Float64Array(NN_PARAMS), seed, ticks, layout }
// Message out: { id, fitness, dealt, taken, kills, losses, ticksRun, ended }

import { parentPort } from "node:worker_threads";
import { createScenario, clearSide, placeShip, stepSim, SIDE, SCENARIO_MODE, NM } from "../src/sim.js";
import { setTrainedWeights, NN_PARAMS } from "../src/sim/neural.js";

const KILL_VALUE = 40;
const DEALT_WEIGHT = 0.2;

export function buildBattle(seed, layout) {
  const sim = createScenario(seed, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  if (layout === "ddg") {
    for (let i = 0; i < 8; i++) {
      const y = (i - 4) * 8 * NM;
      placeShip(sim, SIDE.BLUE, -60 * NM, y, "DDG");
      placeShip(sim, SIDE.RED, 60 * NM, -y, "DDG");
    }
  } else if (layout === "green") {
    // Three-sided: the trained brain (Blue) against two reference fleets.
    for (let i = 0; i < 6; i++) {
      const y = (i - 3) * 8 * NM;
      placeShip(sim, SIDE.BLUE, -60 * NM, y, i === 4 ? "FFG" : "DDG");
      placeShip(sim, SIDE.RED, 60 * NM, -y, i === 4 ? "FFG" : "DDG");
      placeShip(sim, SIDE.GREEN, 0, 120 * NM + y, i === 4 ? "FFG" : "DDG");
    }
  } else {
    // Symmetric mixed 8v8 at +-60 NM / 8 NM spacing: contacts, raids,
    // intercepts, evasions, hunting and retreat all happen inside 2400 ticks.
    for (let i = 0; i < 8; i++) {
      const y = (i - 4) * 8 * NM;
      const hull = i === 5 ? "FFG" : i === 2 ? "CCG" : "DDG";
      placeShip(sim, SIDE.BLUE, -60 * NM, y, hull);
      placeShip(sim, SIDE.RED, 60 * NM, -y, hull);
    }
  }
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  return sim;
}

export function scoreBattle(sim) {
  let dealt = 0;
  let taken = 0;
  let kills = 0;
  let losses = 0;
  for (const ship of sim.ships) {
    const dmg = Math.max(0, ship.damage ?? 0);
    if (ship.side === SIDE.BLUE) {
      taken += dmg;
      if (!ship.alive) losses++;
    } else {
      dealt += dmg;
      if (!ship.alive) kills++;
    }
  }
  const dealtScore = dealt + KILL_VALUE * kills;
  const takenScore = taken + KILL_VALUE * losses;
  // Margin over the reference brain, plus a small term that rewards dealing
  // damage at all (so "run away and lose nothing" never beats parity).
  return { fitness: dealtScore - takenScore + DEALT_WEIGHT * dealtScore, dealt, taken, kills, losses };
}

export function runBattle(weights, seed, ticks, layout) {
  setTrainedWeights(weights && weights.length === NN_PARAMS ? weights : null, SIDE.BLUE);
  setTrainedWeights(null, SIDE.RED);
  setTrainedWeights(null, SIDE.GREEN);
  const sim = buildBattle(seed, layout);
  let ticksRun = 0;
  for (; ticksRun < ticks && !sim.ended; ticksRun++) stepSim(sim, 0.25);
  const score = scoreBattle(sim);
  return { ...score, ticksRun, ended: sim.ended ?? null };
}

if (parentPort) parentPort.on("message", (msg) => {
  try {
    const result = runBattle(msg.weights, msg.seed, msg.ticks, msg.layout);
    parentPort.postMessage({ id: msg.id, ...result });
  } catch (error) {
    parentPort.postMessage({ id: msg.id, error: String(error?.stack ?? error) });
  }
});
