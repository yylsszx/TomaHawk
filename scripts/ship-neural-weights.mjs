// Evaluate a trained weight vector against the reference brain on held-out
// battles and, if it wins, write it to src/sim/neural-weights.json.
//
//   node scripts/ship-neural-weights.mjs --best /tmp/nn-train/best.json [--force]
//
// The report separates the training seeds (seen by the optimiser) from the
// held-out seeds (never seen) and from a different force mix (pure DDG), so
// the shipped number is honest about generalisation. Without --force the
// script refuses to ship a vector that does not beat the reference on the
// held-out set.

import { readFile, writeFile } from "node:fs/promises";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { runBattle } from "./train-neural-worker.mjs";
import { createScenario, clearSide, placeShip, stepSim, SIDE, SCENARIO_MODE, NM } from "../src/sim.js";
import { setTrainedWeights } from "../src/sim/neural.js";
import { NN_PARAMS } from "../src/sim/neural-shape.js";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
// Accepts both `--key value` and `--key=value`.
const args = {};
{
  const argv = process.argv.slice(2);
  for (let i = 0; i < argv.length; i++) {
    if (!argv[i].startsWith("--")) continue;
    const [key, inline] = argv[i].slice(2).split("=");
    if (inline !== undefined) args[key] = inline;
    else if (argv[i + 1] !== undefined && !argv[i + 1].startsWith("--")) args[key] = argv[++i];
    else args[key] = "true";
  }
}
const bestPath = resolve(args.best ?? "/tmp/nn-train/best.json");
const best = JSON.parse(await readFile(bestPath, "utf8"));
const theta = Float64Array.from(best.weights);
if (theta.length !== NN_PARAMS) throw new Error(`expected ${NN_PARAMS} weights, got ${theta.length}`);

const TRAIN_SEEDS = [31, 77];
const HELD_SEEDS = [113, 21, 5, 311, 404];
const SETS = [
  { name: "training seeds, mixed 8v8", seeds: TRAIN_SEEDS, layout: "mixed" },
  { name: "held-out seeds, mixed 8v8", seeds: HELD_SEEDS, layout: "mixed" },
  { name: "held-out seeds, pure DDG 8v8", seeds: HELD_SEEDS, layout: "ddg" },
  { name: "held-out seeds, three-sided", seeds: HELD_SEEDS.slice(0, 3), layout: "green" }
];

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
const round = (v) => +v.toFixed(1);
const report = [];
let heldMargin = 0;
let heldWeight = 0;
for (const set of SETS) {
  const rows = [];
  for (const seed of set.seeds) {
    const r = runBattle(theta, seed, 2400, set.layout);
    rows.push({ seed, ...r });
  }
  const summary = {
    set: set.name,
    fitness: round(mean(rows.map((r) => r.fitness))),
    margin: round(mean(rows.map((r) => (r.dealt + 40 * r.kills) - (r.taken + 40 * r.losses)))),
    dealt: round(mean(rows.map((r) => r.dealt))),
    taken: round(mean(rows.map((r) => r.taken))),
    kills: round(mean(rows.map((r) => r.kills))),
    losses: round(mean(rows.map((r) => r.losses))),
    rows
  };
  report.push(summary);
  console.log(`${set.name}: margin ${summary.margin} (dealt ${summary.dealt} + ${summary.kills} kills vs taken ${summary.taken} + ${summary.losses} losses), fitness ${summary.fitness}`);
  for (const r of rows) console.log(`  seed ${r.seed}: dealt ${r.dealt} taken ${r.taken} kills ${r.kills} losses ${r.losses} ticks ${r.ticksRun}`);
  if (set.name.startsWith("held-out")) {
    heldMargin += summary.margin * rows.length;
    heldWeight += rows.length;
  }
}
heldMargin /= heldWeight;
console.log(`\nheld-out mean margin: ${heldMargin.toFixed(1)} (positive = the trained brain beats the reference doctrine)`);

// Battle tempo with the trained brain on BOTH sides (what the player sees):
// total kills and damage in the battle versus the legacy doctrine on both sides.
const tempo = (weights) => {
  const kills = [], damage = [];
  for (const seed of HELD_SEEDS) {
    // Both sides trained: score the whole battle's kills and damage.
    setTrainedWeights(weights, SIDE.BLUE);
    setTrainedWeights(weights, SIDE.RED);
    setTrainedWeights(weights, SIDE.GREEN);
    const sim = createScenario(seed, "openSea");
    clearSide(sim, SIDE.BLUE);
    clearSide(sim, SIDE.RED);
    for (let i = 0; i < 8; i++) {
      const y = (i - 4) * 8 * NM;
      const hull = i === 5 ? "FFG" : i === 2 ? "CCG" : "DDG";
      placeShip(sim, SIDE.BLUE, -60 * NM, y, hull);
      placeShip(sim, SIDE.RED, 60 * NM, -y, hull);
    }
    sim.mode = SCENARIO_MODE.RUNNING;
    sim.paused = false;
    for (let i = 0; i < 2400 && !sim.ended; i++) stepSim(sim, 0.25);
    let k = 0, d = 0;
    for (const ship of sim.ships) { d += ship.damage ?? 0; if (!ship.alive) k++; }
    kills.push(k);
    damage.push(d);
  }
  return { kills: mean(kills), damage: mean(damage) };
};
const tempoTrained = tempo(theta);
const tempoReference = tempo(null);
console.log(`battle tempo (both sides, held-out seeds): trained ${tempoTrained.kills.toFixed(1)} kills / ${tempoTrained.damage.toFixed(0)} damage vs legacy ${tempoReference.kills.toFixed(1)} kills / ${tempoReference.damage.toFixed(0)} damage`);

if (heldMargin <= 0 && args.force !== "true") {
  console.log("\nNOT shipped: the trained brain does not beat the reference on held-out battles (use --force to ship anyway).");
  process.exit(2);
}

const doc = {
  version: 2,
  description: "Trained weight vector for the per-unit neural networks (src/sim/neural.js): the 20-64-32-8 brain's 3,688 weights and biases, produced by the evolution-strategies trainer scripts/train-neural.mjs (trained vs the reference doctrine). Every unit's brain is this vector plus its own personality perturbation (personality).",
  topology: { inputs: 20, hidden1: 64, hidden2: 32, outputs: 8 },
  personality: 0.15,
  training: {
    method: "OpenAI-style evolution strategies (antithetic pairs, Adam), fitness = margin vs the reference brain",
    generations: best.generation ?? null,
    trainingFitness: best.fitness ?? null,
    heldOutMargin: +heldMargin.toFixed(2),
    report: report.map(({ rows, ...rest }) => rest),
    tempo: { trained: tempoTrained, legacy: tempoReference }
  },
  weights: { default: Array.from(theta) }
};
await writeFile(resolve(root, "src/sim/neural-weights.json"), JSON.stringify(doc, null, 1) + "\n");
console.log(`\nwrote src/sim/neural-weights.json (${(JSON.stringify(doc).length / 1024).toFixed(0)} KB)`);
