import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { interceptTime } from "../src/sim/math.js";

// Differential test: the Rust game-kernel's missile flight kinematics vs the
// JavaScript reference (the combat.js updateMissiles motion section). The same
// missile state advanced by both engines must agree to the last bit — this is
// the determinism contract that lets the kernel take over module-by-module.

const NM = 1852;

async function loadKernel() {
  const bytes = await readFile(new URL("../src/wasm/game-kernel.wasm", import.meta.url));
  const { instance } = await WebAssembly.instantiate(bytes, {});
  const k = instance.exports;
  assert.equal(k.gk_abi_version(), 1, "kernel ABI version");
  return { k, memory: k.memory };
}

function writeLanes(ctx, lanes, values) {
  const ptr = ctx.k.gk_alloc(lanes);
  const view = new Float64Array(ctx.memory.buffer, ptr, lanes);
  for (let i = 0; i < values.length; i++) view[i] = values[i];
  return { ptr, view };
}

// The JS reference motion: the same statements combat.js runs per tick
// (aimpoint → steering → drag → travel). Transcribed with the same
// evaluation order and constants as the Rust kernel's advance_missile —
// which itself mirrors combat.js — so the differential pins all three.
function jsAdvance(missile, spec, target, dt) {
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const wrapAngle = (rad) => {
    let r = rad;
    while (r > Math.PI) r -= 2 * Math.PI;
    while (r < -Math.PI) r += 2 * Math.PI;
    return r;
  };
  const leadTime = interceptTime(missile.x, missile.y, missile.speed, target.x, target.y, target.vx, target.vy);
  const leadX = leadTime > 0 ? target.x + target.vx * leadTime : target.x;
  const leadY = leadTime > 0 ? target.y + target.vy * leadTime : target.y;
  const losAngle = Math.atan2(leadY - missile.y, leadX - missile.x);
  const losRate = wrapAngle(losAngle - missile.losAngle) / Math.max(dt, 1e-3);
  const baseTurn = (spec.maxTurnRateDps ?? 12) * Math.PI / 180;
  const authority = missile.terminal ? 1.25 : 1.0;
  const availableTurn = baseTurn * (missile.terminal ? 1.5 : 1.0) * authority;
  const maxTurn = availableTurn * dt;
  const headingDelta = clamp(wrapAngle(losAngle - missile.heading), -maxTurn, maxTurn);
  const heading = wrapAngle(missile.heading + headingDelta);
  const dragFactor = 1 - (missile.flownM / (100 * NM)) * (missile.seaSkimming ? 0.008 : 0.004);
  const maneuverBleed = 1 - 0.12 * clamp(Math.abs(headingDelta) / (availableTurn * dt), 0, 1);
  const speed = missile.launchSpeedMps * dragFactor * maneuverBleed;
  const requested = speed * dt;
  const rangeLeft = Math.max(0, spec.rangeM - missile.flownM);
  const travel = Math.min(requested, rangeLeft);
  const x = missile.x + Math.cos(heading) * travel;
  const y = missile.y + Math.sin(heading) * travel;
  const flown = missile.flownM + travel;
  const dist = Math.hypot(target.x - x, target.y - y);
  const terminal = !missile.terminal && dist < spec.seekerRangeM ? true : missile.terminal;
  return {
    x, y, heading, speed, flownM: flown, terminal, losAngle, losRate,
    aimX: leadX, aimY: leadY,
    // Carried state the next tick consumes (a real missile object keeps
    // these; the pure-function form must return them too).
    launchSpeedMps: missile.launchSpeedMps,
    seaSkimming: missile.seaSkimming
  };
}

test("kernel missile kinematics match the JavaScript reference bit-for-bit", async () => {
  const ctx = await loadKernel();
  // Deterministic scenario matrix: head-on closure, crossing target, stern
  // chase, terminal-phase close-in, sea-skimmer at range, slow target.
  const cases = [
    { m: { x: 0, y: 0, heading: 0.2, speed: 800, launchSpeedMps: 800, flownM: 0, terminal: 0, seaSkimming: 0, losAngle: 0.1 }, t: { x: 50000, y: 3000, vx: -300, vy: 0 } },
    { m: { x: 100000, y: 0, heading: -1.4, speed: 600, launchSpeedMps: 600, flownM: 40 * NM, terminal: 0, seaSkimming: 1, losAngle: -0.9 }, t: { x: 0, y: 40000, vx: 0, vy: 200 } },
    { m: { x: 0, y: 0, heading: 3.0, speed: 250, launchSpeedMps: 250, flownM: 80 * NM, terminal: 0, seaSkimming: 0, losAngle: 3.05 }, t: { x: -20000, y: -1500, vx: 15, vy: -2 } },
    { m: { x: 5 * NM, y: 2 * NM, heading: -2.5, speed: 900, launchSpeedMps: 900, flownM: 110 * NM, terminal: 1, seaSkimming: 0, losAngle: -2.45 }, t: { x: 0, y: 0, vx: 0, vy: 0 } },
    { m: { x: -30000, y: 8000, heading: 0.01, speed: 300, launchSpeedMps: 300, flownM: 12 * NM, terminal: 0, seaSkimming: 1, losAngle: 0.2 }, t: { x: 25000, y: 9000, vx: 8, vy: 1 } }
  ];
  const dt = 0.25;
  const spec = { seekerRangeM: 8 * NM, maxTurnRateDps: 12, rangeM: 120 * NM, speedMps: 800 };
  for (const [index, scenario] of cases.entries()) {
    const { m, t } = scenario;
    // JS reference
    const js = jsAdvance(
      { ...m, losAngle: m.losAngle },
      spec,
      t,
      dt
    );
    // Rust kernel
    const input = [m.x, m.y, m.heading, m.speed, m.launchSpeedMps, m.flownM, m.terminal, m.seaSkimming, m.losAngle, t.x, t.y, t.vx, t.vy, dt];
    const specLanes = [spec.seekerRangeM, spec.maxTurnRateDps];
    const inBuf = writeLanes(ctx, 14, input);
    const specBuf = writeLanes(ctx, 2, specLanes);
    const outBuf = writeLanes(ctx, 7, new Array(7).fill(0));
    const ok = ctx.k.gk_test_advance_missile(inBuf.ptr, specBuf.ptr, outBuf.ptr);
    assert.equal(ok, 1, `case ${index}: kernel call`);
    const out = Array.from(outBuf.view);
    // Bit-level comparisons on every output lane.
    assert.equal(out[0], js.x, `case ${index} x`);
    assert.equal(out[1], js.y, `case ${index} y`);
    assert.equal(out[2], js.heading, `case ${index} heading`);
    assert.equal(out[3], js.speed, `case ${index} speed`);
    assert.equal(out[4], js.flownM, `case ${index} flownM`);
    assert.equal(out[5] !== 0, Boolean(js.terminal), `case ${index} terminal`);
    assert.equal(out[6], js.losRate, `case ${index} losRate`);
  }
});

test("kernel missile kinematics agree across a multi-tick flight", async () => {
  const ctx = await loadKernel();
  const spec = { seekerRangeM: 8 * NM, maxTurnRateDps: 12, rangeM: 120 * NM, speedMps: 800 };
  const target = { x: 60000, y: 5000, vx: -100, vy: 40 };
  // Both chains start from identical state and advance 60 ticks; every tick's
  // outputs must match bit-for-bit, so an accumulated divergence anywhere in
  // the kinematics fails loudly at the first differing lane.
  let js = { x: 0, y: 0, heading: 0.1, speed: 800, launchSpeedMps: 800, flownM: 0, terminal: false, seaSkimming: false, losAngle: 0.0 };
  let state = { x: 0, y: 0, heading: 0.1, speed: 800, launchSpeedMps: 800, flownM: 0, terminal: 0, seaSkimming: 0, losAngle: 0.0 };
  for (let i = 0; i < 60; i++) {
    js = jsAdvance(js, spec, target, 0.25);
    const input = [state.x, state.y, state.heading, state.speed, state.launchSpeedMps, state.flownM, state.terminal, state.seaSkimming, state.losAngle, target.x, target.y, target.vx, target.vy, 0.25];
    const specLanes = [spec.seekerRangeM, spec.maxTurnRateDps];
    const inBuf = writeLanes(ctx, 14, input);
    const specBuf = writeLanes(ctx, 2, specLanes);
    const outBuf = writeLanes(ctx, 8, new Array(8).fill(0));
    ctx.k.gk_test_advance_missile(inBuf.ptr, specBuf.ptr, outBuf.ptr);
    const out = Array.from(outBuf.view);
    assert.equal(out[0], js.x, `tick ${i} x`);
    assert.equal(out[1], js.y, `tick ${i} y`);
    assert.equal(out[2], js.heading, `tick ${i} heading`);
    assert.equal(out[3], js.speed, `tick ${i} speed`);
    assert.equal(out[4], js.flownM, `tick ${i} flownM`);
    assert.equal(out[5] !== 0, Boolean(js.terminal), `tick ${i} terminal`);
    assert.equal(out[7], js.losAngle, `tick ${i} losAngle`);
    state = {
      x: out[0], y: out[1], heading: out[2], speed: out[3], flownM: out[4],
      terminal: out[5], seaSkimming: state.seaSkimming,
      losAngle: out[7], losRate: out[6], launchSpeedMps: state.launchSpeedMps
    };
  }
});
