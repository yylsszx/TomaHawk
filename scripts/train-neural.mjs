// Offline evolutionary trainer for the per-unit neural networks.
//
//   npm run train:nn           (or: node scripts/train-neural.mjs [gens] [pop])
//
// ## What is trained
// The output-layer bias deltas (src/sim/neural.js — the `trained` row that
// enters the head pre-activation). A genome is the "default" row: 8 deltas
// applied to every unit's brain. Weights themselves stay seed-derived (the
// determinism invariant); training adjusts the network's bias terms, exactly
// what "training a bias" means.
//
// ## Fitness
// Average over three fixed seeds of a headless 8v8 DDG peer battle (700
// ticks): total damage inflicted across the theatre plus a per-kill bonus —
// selected FOR decisive, aggressive fighting (both sides share the genome, so
// the selection pressure is pure combat effectiveness, not side bias).
//
// ## Determinism
// Battles are the deterministic sim itself; mutations draw from a seeded LCG.
// The same run always converges to the same genome. The winner is written to
// src/sim/neural-weights.json — the shipped, trained behaviour — and only
// replaces the neutral zeros if it actually scores better than neutral.

import { createScenario, clearSide, placeShip, stepSim, SIDE, SCENARIO_MODE, NM } from "../src/sim.js";
import { setTrainedBiases } from "../src/sim/neural.js";
import { writeFile, readFile } from "node:fs/promises";

const SEEDS = [31, 77, 113];
const TICKS = 2400;
const GENERATIONS = Number(process.argv[2] ?? 12);
const POPULATION = Number(process.argv[3] ?? 10);
const GENE_BOUND = 1.5;
const MUTATION_SIGMA = 0.22;
const KILL_BONUS = 40;

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function buildBattle(seed) {
  // A decisive geometry: mixed 8v8 at +-60 NM / 8 NM spacing measured to
  // produce a real damage gradient by t=600 s (kills 5-7) — the training
  // signal. (Tighter stacks at +-42/6 NM saw everything intercepted and the
  // fitness went flat.)
  const sim = createScenario(seed, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  for (let i = 0; i < 8; i++) {
    const y = (i - 4) * 8 * NM;
    placeShip(sim, SIDE.BLUE, -60 * NM, y, i === 5 ? "FFG" : "DDG");
    placeShip(sim, SIDE.RED, 60 * NM, -y, i === 5 ? "CCG" : "DDG");
  }
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  return sim;
}

function battleFitness(seed) {
  const sim = buildBattle(seed);
  for (let i = 0; i < TICKS && !sim.ended; i++) stepSim(sim, 0.25);
  let totalDamage = 0;
  let kills = 0;
  for (const ship of sim.ships) {
    totalDamage += Math.max(0, ship.damage ?? 0);
    if (!ship.alive) kills++;
  }
  return totalDamage + KILL_BONUS * kills;
}

function genomeFitness(genome) {
  setTrainedBiases({ default: genome.slice() });
  let sum = 0;
  for (const seed of SEEDS) sum += battleFitness(seed);
  return sum / SEEDS.length;
}

function mutate(rng, base) {
  // Gaussian-ish (sum of 3 uniforms), clipped to the gene bound.
  return base.map((gene) => {
    const u = rng() + rng() + rng() - 1.5;
    return Math.max(-GENE_BOUND, Math.min(GENE_BOUND, gene + u * MUTATION_SIGMA));
  });
}

const neutral = [0, 0, 0, 0, 0, 0, 0, 0];
const HEAD_NAMES = ["aggr", "speed", "hunt", "caution", "station", "evasion", "trust", "posture"];

console.log(`training: 3-resolution coordinate descent (steps 1.5 / 0.75 / 0.375 over all 8 genes, both signs), fitness = avg of seeds ${SEEDS} (${TICKS} ticks each)\n`);

// The hard-sigmoid output slope is 1/4, so a gene step of s shifts its head
// by s/4 — coarse probes use the full gene bound to make the behavioural
// signal visible, then refine.
let best = { genome: neutral.slice(), fitness: genomeFitness(neutral) };
console.log(`  neutral            fitness ${best.fitness.toFixed(1)}`);

for (const step of [1.5, 0.75, 0.375]) {
  for (let gene = 0; gene < 8; gene++) {
    for (const sign of [1, -1]) {
      const genome = best.genome.slice();
      genome[gene] = Math.max(-GENE_BOUND, Math.min(GENE_BOUND, genome[gene] + sign * step));
      if (genome[gene] === best.genome[gene]) continue;
      const fitness = genomeFitness(genome);
      if (fitness > best.fitness) {
        best = { genome, fitness };
        console.log(`  step ${step} ${HEAD_NAMES[gene]} ${sign > 0 ? "+" : "-"} -> ${fitness.toFixed(1)} * genome [${genome.map((g) => g.toFixed(2)).join(", ")}]`);
      }
    }
  }
  console.log(`  after step ${step}: best ${best.fitness.toFixed(1)}`);
}

const neutralFitness = genomeFitness(neutral);
console.log(`\nbest fitness ${best.fitness.toFixed(1)} vs neutral ${neutralFitness.toFixed(1)} (${best.fitness >= neutralFitness ? "+" : ""}${(((best.fitness - neutralFitness) / neutralFitness) * 100).toFixed(1)}%)\n`);

const row = best.fitness > neutralFitness ? best.genome.map((g) => +g.toFixed(4)) : neutral;
const doc = {
  version: 1,
  description: "Trained output-layer bias deltas for the per-unit neural networks (src/sim/neural.js), produced by the offline evolutionary trainer (scripts/train-neural.mjs). The 'default' row applies to any hull without its own row. All-zero deltas are neutral: every head sits at 0.5 and doctrine formulas reproduce their legacy constants exactly.",
  biases: {
    default: row
  }
};
await writeFile(new URL("../src/sim/neural-weights.json", import.meta.url), JSON.stringify(doc, null, 2) + "\n");
console.log(`wrote src/sim/neural-weights.json (${best.fitness > neutralFitness ? "trained genome" : "kept neutral — training did not beat the baseline"})`);
