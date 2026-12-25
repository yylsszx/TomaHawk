import test from "node:test";
import assert from "node:assert/strict";
import {
  NM,
  SIDE,
  SCENARIO_MODE,
  createScenario,
  clearSide,
  placeShip,
  stepSim,
  serializeScenario
} from "../src/sim.js";
import { forceDisableKernelCounts, kernelCountsActive } from "../src/engine/kernel-combat.js";

// A/B determinism test for the kernel combat service: the same battle run
// with the Rust/WASM saturation counts ON and OFF must produce identical
// event streams and identical end state. The counts feed interceptor PK and
// CIWS saturation models (missileInterceptHitChance concurrentThreats,
// pointDefense terminalCount), so any divergence in the count path changes
// RNG decisions and the event stream diverges loudly.
//
// The battle layout is chosen to hammer the count paths: dense close-range
// missile traffic (interceptor concurrency counts) and clustered defenders
// whose CIWS bubbles overlap (terminal-only counts with mid-tick deaths —
// the exact live-state semantics the kernel re-syncs per query).

function eventDigest(sim) {
  return sim.events.map((e) => `${e.t.toFixed(3)}|${e.side}|${e.text}`).join("\n");
}

function runBattle(ticks) {
  const sim = createScenario(411, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  // Two clusters, 4 ships each, close enough that saturation counts see
  // each other's raid traffic; bottomless magazines keep the pressure on
  // for the full window so counts are queried every tick.
  const spots = [-8, -4, 0, 4];
  for (const [i, dx] of spots.entries()) {
    const blue = placeShip(sim, SIDE.BLUE, dx * NM, -3 * NM, i === 3 ? "FFG" : "DDG");
    const red = placeShip(sim, SIDE.RED, dx * NM + 2 * NM, 3 * NM, i === 3 ? "FFG" : "DDG");
    for (const ship of [blue, red]) {
      ship.damageResist = 1e9;
      for (const key of Object.keys(ship.loadout)) ship.loadout[key] = 9999;
    }
  }
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  let sawInFlight = 0;
  for (let i = 0; i < ticks; i++) {
    stepSim(sim, 0.25);
    sawInFlight = Math.max(sawInFlight, sim._aliveMissiles?.length ?? sim.missiles.length);
  }
  return { sim, sawInFlight };
}

test("kernel saturation counts are bit-identical to the JS grid path", () => {
  // Kernel ON (default when the wasm loads).
  const on = kernelCountsActive();
  assert.ok(on, "the kernel combat service should be active under Node");

  const a = runBattle(900);
  assert.ok(a.sawInFlight >= 30, `battle should generate heavy missile traffic, saw ${a.sawInFlight}`);

  // Same battle, kernel counts disabled: the original grid walk serves
  // every query.
  forceDisableKernelCounts();
  assert.equal(kernelCountsActive(), false, "disable switch works");
  const b = runBattle(900);

  // The strongest possible equivalence check: full event stream and full
  // serialized state, byte-for-byte.
  assert.equal(eventDigest(a.sim), eventDigest(b.sim), "event streams must be identical");
  assert.equal(
    JSON.stringify(serializeScenario(a.sim)),
    JSON.stringify(serializeScenario(b.sim)),
    "serialized end state must be identical"
  );
  assert.equal(a.sim.time, b.sim.time);
  assert.equal(a.sim.rng.seed, b.sim.rng.seed, "RNG must have drawn identically");
});

test("kernel counts match the JS grid walk on randomized missile layouts", async () => {
  // Direct lane-level differential: sync a missile swarm into the kernel's
  // lane buffer, count via the kernel, and compare against the exact
  // grid-walk predicate over the same live objects. (The whole-sim test
  // above proves it end-to-end; this pins the count itself across edge
  // geometries.)
  const assert2 = (await import("node:assert/strict")).default;
  // A FRESH module instance so the disable flag from the previous test does
  // not apply (the wasm loads again from disk; counts are pure functions).
  const fresh = await import(`../src/engine/kernel-combat.js?fresh=${Date.now()}`);
  if (!fresh.kernelCountsActive()) {
    // Kernel not loadable in this environment: the whole-sim A/B above is
    // the authoritative check; nothing more to pin here.
    return;
  }

  // Deterministic layout sweep: clustered, scattered, boundary-exact.
  let state = 123456789;
  const rnd = () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 42949967296;
  };
  for (let trial = 0; trial < 30; trial++) {
    // Sync mirrors updateMissiles' entry pass: only alive missiles get
    // lanes (dead ones never enter the old grid either).
    const missiles = [];
    for (let i = 0; i < 40 + trial; i++) {
      missiles.push({
        x: (rnd() * 2 - 1) * 60 * NM,
        y: (rnd() * 2 - 1) * 60 * NM,
        side: rnd() < 0.5 ? "Blue" : "Red",
        alive: rnd() < 0.85,
        terminal: rnd() < 0.4
      });
    }
    fresh.syncMissileLanesKernel(missiles);
    const x = (rnd() * 2 - 1) * 60 * NM;
    const y = (rnd() * 2 - 1) * 60 * NM;
    const radiusM = (1 + rnd() * 20) * NM;
    const friendlySide = rnd() < 0.5 ? "Blue" : "Red";
    const terminalOnly = rnd() < 0.5;

    // Kernel count.
    const wasm = fresh.countHostileMissilesKernel(x, y, radiusM, friendlySide, terminalOnly);
    assert2.notEqual(wasm, null, `trial ${trial}: kernel path`);

    // Reference: the exact grid-walk predicate over the same live objects.
    let expected = 0;
    const r2 = radiusM * radiusM;
    for (const m of missiles) {
      const dx = m.x - x;
      const dy = m.y - y;
      if (dx * dx + dy * dy <= r2 && m.alive && m.side !== friendlySide && (!terminalOnly || m.terminal)) {
        expected++;
      }
    }
    assert2.equal(wasm, expected, `trial ${trial}: count`);
  }
});
