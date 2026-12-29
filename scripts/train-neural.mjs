// Offline trainer for the per-unit neural networks — evolution strategies
// over the full trained weight vector.
//
//   npm run train:nn -- [--gens N] [--pairs N] [--minutes M] [--sigma S]
//                       [--lr L] [--seeds a,b] [--val-seeds a,b,c]
//                       [--out dir] [--init-scale S] [--resume file]
//
// ## What is trained
// Every parameter of the shared network (3,688 weights and biases of the
// 20 -> 64 -> 32 -> 8 brain in src/sim/neural.js). A unit's brain is the
// trained vector plus its own small personality perturbation, so the trained
// vector is the fleet's learned skill and every unit stays unique. Battles
// are the deterministic simulation itself; mutations come from a seeded RNG,
// so the same run converges to the same brain.
//
// ## Fitness
// The trained brain (Blue) fights the reference brain (Red: no trained
// weights, i.e. the legacy doctrine) in a symmetric mixed 8v8. Fitness is the
// margin — damage dealt + 40 per kill, minus damage taken + 40 per loss —
// plus a fifth of the damage dealt so that "run away and lose nothing" never
// beats parity. Averaged over the training seeds (common random numbers: every
// candidate fights the same battles).
//
// ## Optimiser
// OpenAI-style evolution strategies: antithetic Gaussian perturbations of the
// weight vector (+/- sigma), the gradient estimate g = mean(eps * (F+ - F-))
// / (2 sigma), an Adam step, and a mild pull toward zero (the legacy
// doctrine). Every --val-every generations the current vector is validated
// on held-out seeds (and the pure-DDG layout); the best validated vector is
// the one that ships.
//
// ## Output
// --out/best.json (the best validated weight vector), --out/state.json
// (resumable optimizer state), --out/log.txt. Nothing in src/ is touched;
// `node scripts/ship-neural-weights.mjs --out dir` writes the shipped
// src/sim/neural-weights.json after the held-out evaluation.

import { Worker } from "node:worker_threads";
import { cpus } from "node:os";
import { mkdirSync, writeFileSync, appendFileSync, readFileSync, existsSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { NN_PARAMS, NN_B3, NN_OUTPUTS } from "../src/sim/neural-shape.js";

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
const GENS = Number(args.gens ?? 400);
const PAIRS = Number(args.pairs ?? 16);
const MINUTES = Number(args.minutes ?? 150);
const SIGMA = Number(args.sigma ?? 0.08);
const LR = Number(args.lr ?? 0.02);
const WEIGHT_DECAY = Number(args["weight-decay"] ?? 0.002);
const SEEDS = String(args.seeds ?? "31,77").split(",").map(Number);
const VAL_SEEDS = String(args["val-seeds"] ?? "113,21,5").split(",").map(Number);
const VAL_LAYOUTS = String(args["val-layouts"] ?? "mixed,ddg").split(",");
const TICKS = Number(args.ticks ?? 2400);
const VAL_EVERY = Number(args["val-every"] ?? 10);
const INIT_SCALE = Number(args["init-scale"] ?? 0);
const OUT = resolve(args.out ?? "/tmp/nn-train");
const RESUME = args.resume ? resolve(args.resume) : null;
mkdirSync(OUT, { recursive: true });

const logPath = resolve(OUT, "log.txt");
const log = (line) => {
  const stamped = `${new Date().toISOString().slice(11, 19)} ${line}`;
  console.log(stamped);
  appendFileSync(logPath, stamped + "\n");
};

// --- worker pool ---------------------------------------------------------------

const WORKERS = Math.max(1, cpus().length);
const workers = [];
const waiting = []; // idle worker indices
const pending = new Map(); // id -> resolve
let nextJobId = 1;

function spawnWorker() {
  const worker = new Worker(resolve(root, "scripts/train-neural-worker.mjs"));
  worker.on("message", (msg) => {
    const resolveJob = pending.get(msg.id);
    pending.delete(msg.id);
    workers.indexOf(worker);
    waiting.push(workers.indexOf(worker));
    if (msg.error) resolveJob.reject(new Error(msg.error));
    else resolveJob.resolve(msg);
  });
  worker.on("error", (error) => {
    log(`worker error: ${error?.stack ?? error}`);
    process.exit(1);
  });
  workers.push(worker);
  waiting.push(workers.length - 1);
}
for (let i = 0; i < WORKERS; i++) spawnWorker();

function runJob(weights, seed, layout) {
  return new Promise((resolveJob, reject) => {
    const id = nextJobId++;
    const w = Float64Array.from(weights);
    pending.set(id, { resolve: resolveJob, reject });
    const workerIndex = waiting.shift();
    if (workerIndex === undefined) throw new Error("no idle worker");
    workers[workerIndex].postMessage({ id, weights: w, seed, ticks: TICKS, layout }, [w.buffer]);
  });
}

/// Run many candidates concurrently (the pool drains them as workers free up).
async function evaluateAll(jobs) {
  const results = new Array(jobs.length);
  let next = 0;
  const pump = async () => {
    while (next < jobs.length) {
      const index = next++;
      const { weights, seed, layout } = jobs[index];
      results[index] = await runJob(weights, seed, layout);
    }
  };
  await Promise.all(Array.from({ length: WORKERS }, pump));
  return results;
}

// --- seeded RNG + Gaussian -------------------------------------------------------

function lcg(seed) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}
const rng = lcg(Number(args["rng-seed"] ?? 20261229));
const gauss = () => {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
};

// --- optimizer state ----------------------------------------------------------------

let theta, m, v, adamT, generation, best, elapsedBefore = 0;
if (RESUME && existsSync(RESUME)) {
  const state = JSON.parse(readFileSync(RESUME, "utf8"));
  theta = Float64Array.from(state.theta);
  m = Float64Array.from(state.m);
  v = Float64Array.from(state.v);
  adamT = state.adamT;
  generation = state.generation;
  best = state.best;
  elapsedBefore = state.elapsedMs ?? 0;
  log(`resumed from ${RESUME} at generation ${generation} (best val ${best?.fitness?.toFixed(1)})`);
} else {
  theta = new Float64Array(NN_PARAMS);
  if (args["init-from"]) {
    // Warm start from a previous run's vector (best.json / state.json).
    const source = JSON.parse(readFileSync(resolve(args["init-from"]), "utf8"));
    theta = Float64Array.from(source.weights ?? source.theta);
    if (theta.length !== NN_PARAMS) throw new Error(`init-from: expected ${NN_PARAMS} weights, got ${theta.length}`);
    log(`warm start from ${args["init-from"]} (${source.generation != null ? "generation " + source.generation : "vector"})`);
  } else if (INIT_SCALE > 0) {
    for (let i = 0; i < NN_PARAMS; i++) theta[i] = (rng() * 2 - 1) * INIT_SCALE;
  }
  m = new Float64Array(NN_PARAMS);
  v = new Float64Array(NN_PARAMS);
  adamT = 0;
  generation = 0;
  best = null;
}
const BETA1 = 0.9;
const BETA2 = 0.999;
const ADAM_EPS = 1e-8;

function saveState(elapsedMs) {
  writeFileSync(resolve(OUT, "state.json"), JSON.stringify({
    generation, adamT, elapsedMs,
    theta: Array.from(theta), m: Array.from(m), v: Array.from(v),
    best: best ? { fitness: best.fitness, generation: best.generation, theta: Array.from(best.theta) } : null
  }));
}

function saveBest() {
  writeFileSync(resolve(OUT, "best.json"), JSON.stringify({
    version: 2,
    fitness: best.fitness,
    generation: best.generation,
    weights: Array.from(best.theta)
  }, null, 1));
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);

// --- stage 1: output-bias coordinate descent ---------------------------------------------
// The brain -> doctrine coupling is threshold-y (a hunt branch, stand-off
// bands, interceptor thresholds), so the fitness has cliffs: random
// perturbations of the whole weight vector at sigma >= 0.01 are almost always
// catastrophic while sigma = 0.001 changes nothing. The output biases are the
// network's direct lever on the heads (a bias step of s shifts its head by
// s/4), so a cheap low-dimensional search over them finds the decisive
// doctrine first; the evolution-strategies stage then fine-tunes every weight
// from that point with a small sigma.
const HEAD_NAMES = ["aggression", "speedBias", "huntUrgency", "caution", "stationKeep", "evasionUrgency", "commsTrust", "posture"];

async function biasSearch(start) {
  const current = Float64Array.from(start);
  const score = async (w) => {
    const jobs = SEEDS.map((seed) => ({ weights: w, seed, layout: "mixed" }));
    return mean((await evaluateAll(jobs)).map((r) => r.fitness));
  };
  let currentScore = await score(current);
  log(`bias search: start fitness ${currentScore.toFixed(1)}`);
  for (const step of [1.5, 0.75, 0.375, 0.1875, 0.09375]) {
    for (let gene = 0; gene < NN_OUTPUTS; gene++) {
      for (const sign of [1, -1]) {
        const candidate = Float64Array.from(current);
        const next = candidate[NN_B3 + gene] + sign * step;
        if (Math.abs(next) > 3) continue;
        candidate[NN_B3 + gene] = next;
        const value = await score(candidate);
        if (value > currentScore) {
          currentScore = value;
          current.set(candidate);
          log(`  step ${step} ${HEAD_NAMES[gene]} ${sign > 0 ? "+" : "-"} -> ${value.toFixed(1)} biases [${Array.from(current.subarray(NN_B3, NN_PARAMS)).map((b) => b.toFixed(3)).join(", ")}]`);
        }
      }
    }
  }
  log(`bias search: done, fitness ${currentScore.toFixed(1)}`);
  return current;
}

if (args["bias-search"] === "true" || args["bias-search"] === "1") {
  theta = await biasSearch(theta);
}

// --- training loop ----------------------------------------------------------------------

const started = Date.now();
log(`training ${NN_PARAMS} parameters: ${PAIRS} antithetic pairs x ${SEEDS.length} seeds, sigma ${SIGMA}, lr ${LR}, ${WORKERS} workers, validation on seeds ${VAL_SEEDS} (${VAL_LAYOUTS}) every ${VAL_EVERY} generations; stop at gen ${GENS} or ${MINUTES} min`);

let running = true;
for (const signal of ["SIGINT", "SIGTERM"]) process.on(signal, () => { running = false; });

async function validate(current) {
  const jobs = [];
  for (const layout of VAL_LAYOUTS) for (const seed of VAL_SEEDS) jobs.push({ weights: current, seed, layout });
  const results = await evaluateAll(jobs);
  const fitness = mean(results.map((r) => r.fitness));
  const kills = mean(results.map((r) => r.kills));
  const losses = mean(results.map((r) => r.losses));
  return { fitness, kills, losses };
}

while (running && generation < GENS) {
  const elapsed = elapsedBefore + (Date.now() - started);
  if (elapsed >= MINUTES * 60 * 1000) break;
  const t0 = Date.now();
  // Antithetic pairs.
  const eps = new Array(PAIRS);
  const jobs = [];
  for (let i = 0; i < PAIRS; i++) {
    const e = new Float64Array(NN_PARAMS);
    for (let k = 0; k < NN_PARAMS; k++) e[k] = gauss();
    eps[i] = e;
    const plus = new Float64Array(NN_PARAMS);
    const minus = new Float64Array(NN_PARAMS);
    for (let k = 0; k < NN_PARAMS; k++) {
      plus[k] = theta[k] + SIGMA * e[k];
      minus[k] = theta[k] - SIGMA * e[k];
    }
    for (const seed of SEEDS) {
      jobs.push({ weights: plus, seed, layout: "mixed", pair: i, sign: 1 });
      jobs.push({ weights: minus, seed, layout: "mixed", pair: i, sign: -1 });
    }
  }
  const results = await evaluateAll(jobs);
  const plusF = new Array(PAIRS).fill(0);
  const minusF = new Array(PAIRS).fill(0);
  for (let i = 0; i < jobs.length; i++) {
    const { pair, sign } = jobs[i];
    if (sign > 0) plusF[pair] += results[i].fitness / SEEDS.length;
    else minusF[pair] += results[i].fitness / SEEDS.length;
  }
  // Gradient estimate and Adam step.
  const g = new Float64Array(NN_PARAMS);
  for (let i = 0; i < PAIRS; i++) {
    const diff = (plusF[i] - minusF[i]) / (2 * SIGMA * PAIRS);
    const e = eps[i];
    for (let k = 0; k < NN_PARAMS; k++) g[k] += e[k] * diff;
  }
  let gNorm = 0;
  for (let k = 0; k < NN_PARAMS; k++) gNorm += g[k] * g[k];
  gNorm = Math.sqrt(gNorm);
  adamT++;
  const bc1 = 1 - Math.pow(BETA1, adamT);
  const bc2 = 1 - Math.pow(BETA2, adamT);
  const lr = LR * (0.5 * (1 + Math.cos(Math.PI * Math.min(1, generation / GENS))));
  for (let k = 0; k < NN_PARAMS; k++) {
    m[k] = BETA1 * m[k] + (1 - BETA1) * g[k];
    v[k] = BETA2 * v[k] + (1 - BETA2) * g[k] * g[k];
    theta[k] = theta[k] * (1 - WEIGHT_DECAY) - lr * (m[k] / bc1) / (Math.sqrt(v[k] / bc2) + ADAM_EPS);
  }
  generation++;
  const meanPlus = mean(plusF);
  const meanMinus = mean(minusF);
  let val = "";
  if (generation % VAL_EVERY === 0 || generation === 1) {
    const result = await validate(theta);
    if (!best || result.fitness > best.fitness) {
      best = { fitness: result.fitness, kills: result.kills, losses: result.losses, generation, theta: Float64Array.from(theta) };
      saveBest();
      val = ` | VAL ${result.fitness.toFixed(1)} (kills ${result.kills.toFixed(1)} losses ${result.losses.toFixed(1)}) *best*`;
    } else {
      val = ` | VAL ${result.fitness.toFixed(1)} (kills ${result.kills.toFixed(1)} losses ${result.losses.toFixed(1)})`;
    }
  }
  const thetaNorm = Math.sqrt(theta.reduce((a, b) => a + b * b, 0));
  log(`gen ${String(generation).padStart(4)} F+ ${meanPlus.toFixed(1).padStart(7)} F- ${meanMinus.toFixed(1).padStart(7)} |g| ${gNorm.toExponential(2)} |theta| ${thetaNorm.toFixed(2)} lr ${lr.toFixed(4)} ${((Date.now() - t0) / 1000).toFixed(1)}s best ${best ? best.fitness.toFixed(1) + "@" + best.generation : "-"}${val}`);
  if (generation % VAL_EVERY === 0) saveState(elapsedBefore + (Date.now() - started));
}

// Final validation of the last vector too (it may beat the saved best).
if (best && generation % VAL_EVERY !== 0) {
  const result = await validate(theta);
  if (result.fitness > best.fitness) {
    best = { fitness: result.fitness, kills: result.kills, losses: result.losses, generation, theta: Float64Array.from(theta) };
    saveBest();
  }
  log(`final vector VAL ${result.fitness.toFixed(1)}; best ${best.fitness.toFixed(1)} @ gen ${best.generation}`);
}
saveState(elapsedBefore + (Date.now() - started));
log(`done: ${generation} generations; best validated fitness ${best ? best.fitness.toFixed(1) + " (gen " + best.generation + ")" : "none"}`);
await Promise.all(workers.map((w) => w.terminate()));
process.exit(0);
