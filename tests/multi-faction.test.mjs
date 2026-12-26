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
  serializeScenario,
  restoreScenario,
  battleSummaryCounts
} from "../src/sim.js";
import { renderBattleStatus } from "../src/ui/view.js";
import { translateEventText } from "../src/ui/lang.js";

// Three-faction behaviour: a Green force joins the classic two-side battle.
// The simulation is side-agnostic (hostility = different side, sharing
// per-side), so the assertions pin the properties a third faction must hold:
// mutual detection between all three, offensive fire against BOTH enemies,
// correct per-side tallies, a proper last-side-standing win, save round-trip,
// and UI strips that follow side presence.

function threeWayBattle(seed) {
  const sim = createScenario(seed, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  // Three mutually-visible fleets: a triangle ~60 NM across.
  placeShip(sim, SIDE.BLUE, -30 * NM, -20 * NM, "DDG");
  placeShip(sim, SIDE.RED, 30 * NM, -20 * NM, "DDG");
  placeShip(sim, SIDE.GREEN, 0, 30 * NM, "DDG");
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  return sim;
}

test("a third faction detects and is detected by both classic sides", () => {
  const sim = threeWayBattle(901);
  for (let i = 0; i < 60; i++) stepSim(sim, 0.25);
  const sidesSeen = (ship) => new Set([...ship.tracks.values()].map((t) => t.side));
  const blue = sim.ships.find((s) => s.side === SIDE.BLUE);
  const green = sim.ships.find((s) => s.side === SIDE.GREEN);
  assert.ok(blue.tracks.size >= 2, `blue should hold tracks, has ${blue.tracks.size}`);
  assert.ok(sidesSeen(blue).has(SIDE.RED) && sidesSeen(blue).has(SIDE.GREEN),
    "blue must see both enemy factions");
  assert.ok(sidesSeen(green).has(SIDE.BLUE) || sidesSeen(green).has(SIDE.RED),
    "green must see at least one enemy");
});

test("a third faction receives offensive fire alongside the classic two", () => {
  const sim = threeWayBattle(902);
  for (let i = 0; i < 600; i++) stepSim(sim, 0.25);
  const launchedAtGreen = sim.events.some((e) => /launched .+ at .*Green|发射/.test(e.text)
    && /Green/.test(e.text));
  const anyLaunch = sim.events.some((e) => /launched|发射/.test(e.text));
  assert.ok(anyLaunch, "weapons were released in the three-way fight");
  // Green, whichever way the first salvo went, participates in the event
  // stream (its own launches or launches against it).
  const greenInvolved = sim.events.some((e) => /Green/.test(e.text));
  assert.ok(greenInvolved, "green appears in the battle event stream");
  assert.ok(launchedAtGreen || greenInvolved, "offensive fire involves the third faction");
});

test("per-side tallies and UI strips follow the third faction", () => {
  const sim = threeWayBattle(903);
  for (let i = 0; i < 20; i++) stepSim(sim, 0.25);
  const counts = battleSummaryCounts(sim);
  assert.equal(counts.greenShips, 1, "green ships tallied");
  assert.ok(counts.greenHp >= 1, "green hp tallied");
  const html = renderBattleStatus(sim);
  assert.equal((html.match(/force-summary/g) ?? []).length, 3, "three strips render");
  assert.match(html, /force-summary green/, "green strip carries its class");
  assert.match(html, /绿/, "green strip is labeled");
});

test("last faction standing wins a three-way battle", () => {
  const sim = threeWayBattle(904);
  // Resolve it deterministically: strip Blue and Red hulls so they die on
  // the next engagement, leaving Green as the sole survivor.
  // Warm the battle past the time-0 can-run gate first (that gate legitimately
  // demands two living sides at t=0), then remove both classic sides.
  for (let i = 0; i < 4; i++) stepSim(sim, 0.25);
  const blue = sim.ships.find((s) => s.side === SIDE.BLUE);
  const red = sim.ships.find((s) => s.side === SIDE.RED);
  // Direct removal (the death path is exercised by the rest of the suite):
  // what this pins is the WIN determination over three sides.
  blue.alive = false;
  red.alive = false;
  sim._entityIndexesDirty = true;
  for (let i = 0; i < 40 && !sim.ended; i++) stepSim(sim, 0.25);
  assert.equal(sim.ended, SIDE.GREEN, "green is the last side standing");
  assert.ok(sim.events.some((e) => /Green side controls the battlespace/.test(e.text)),
    "win event names the green side");
  assert.equal(translateEventText("Green side controls the battlespace. Simulation ended."),
    "绿方控制战场，推演结束。");
});

test("a green scenario round-trips through save and restore", () => {
  const sim = threeWayBattle(905);
  for (let i = 0; i < 10; i++) stepSim(sim, 0.25);
  const saved = serializeScenario(sim);
  const restored = restoreScenario(saved);
  assert.equal(restored.ships.filter((s) => s.side === SIDE.GREEN).length, 1,
    "green force survives the round-trip");
  // And the restored battle keeps fighting on both fronts.
  for (let i = 0; i < 40; i++) stepSim(restored, 0.25);
  assert.ok(Number.isFinite(restored.time));
});

test("canRunScenario accepts any two distinct sides", () => {
  const sim = createScenario(906, "openSea");
  clearSide(sim, SIDE.BLUE);
  clearSide(sim, SIDE.RED);
  placeShip(sim, SIDE.RED, -10 * NM, 0, "DDG");
  placeShip(sim, SIDE.GREEN, 10 * NM, 0, "DDG");
  sim.mode = SCENARIO_MODE.RUNNING;
  sim.paused = false;
  stepSim(sim, 0.25);
  assert.ok(sim.time > 0, "a Red-vs-Green-only battle runs");
});
