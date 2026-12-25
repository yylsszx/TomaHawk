// A/B performance measurement for the kernel combat service (missile
// saturation counts). Runs the SAME sustained battle with the Rust count
// path on and off and reports per-tick cost for both.
//
//   node scripts/bench-kernel-combat.mjs

import { createScenario, clearSide, placeShip, stepSim, SIDE, SCENARIO_MODE, NM } from "../src/sim.js";
import { forceDisableKernelCounts, kernelCountsActive } from "../src/engine/kernel-combat.js";

function buildSustained(seed, perSide) {
  const sim = createScenario(seed, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  for (let i = 0; i < perSide; i++) {
    const y = (i - perSide / 2) * 5 * NM;
    const blue = placeShip(sim, SIDE.BLUE, -14 * NM, y, i % 3 === 2 ? "FFG" : "DDG");
    const red = placeShip(sim, SIDE.RED, 14 * NM, -y, i % 3 === 2 ? "FFG" : "DDG");
    for (const ship of [blue, red]) {
      ship.damageResist = 1e9;
      for (const key of Object.keys(ship.loadout)) ship.loadout[key] = 9999;
    }
  }
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  return sim;
}

function medianMsPerTick(perSide, ticks = 800) {
  const warm = buildSustained(99, perSide);
  for (let i = 0; i < 150; i++) stepSim(warm, 0.25);
  const samples = [];
  for (let run = 0; run < 3; run++) {
    const sim = buildSustained(7 + run, perSide);
    const start = process.hrtime.bigint();
    for (let i = 0; i < ticks; i++) stepSim(sim, 0.25);
    samples.push(Number(process.hrtime.bigint() - start) / 1e6 / ticks);
    if (sim.missiles.length > 3000) break;
  }
  samples.sort((a, b) => a - b);
  return samples[Math.floor(samples.length / 2)];
}

function run(label) {
  const perSide6 = medianMsPerTick(6);
  const perSide12 = medianMsPerTick(12);
  console.log(`${label}`);
  console.log(`  6 ships/side:  ${perSide6.toFixed(3)} ms/tick`);
  console.log(`  12 ships/side: ${perSide12.toFixed(3)} ms/tick`);
  return { perSide6, perSide12 };
}

console.log("kernel combat counts:", kernelCountsActive() ? "RUST/WASM" : "JS fallback");
const kernelOn = run("[Rust/WASM counts]");
forceDisableKernelCounts();
console.log("kernel combat counts: disabled -> JS grid path");
const js = run("[JS grid path]");
const speed6 = js.perSide6 / kernelOn.perSide6;
const speed12 = js.perSide12 / kernelOn.perSide12;
console.log(`\nspeedup (6/side):  ${speed6.toFixed(2)}x`);
console.log(`speedup (12/side): ${speed12.toFixed(2)}x`);
