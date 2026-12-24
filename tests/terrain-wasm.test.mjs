import test from "node:test";
import assert from "node:assert/strict";
import {
  MAP_HALF_HEIGHT_M,
  MAP_HALF_WIDTH_M,
  TACTICAL_MAPS,
  __terrainJs,
  firstLandCollisionFraction,
  isLandPoint,
  isWaterPoint,
  segmentCrossesLand,
  terrainCollision
} from "../src/world/terrain.js";
import { getTerrainWasm } from "../src/world/terrain-wasm.js";

// Differential test for the Rust/WASM terrain kernel: every public geometry
// query must return bit-identical results to the reference JavaScript
// implementation on the real East China Sea data (60k+ vertices), across the
// clearances and segment lengths the simulation actually produces. This is
// the guard for the kernel's determinism contract — see rust/terrain-kernel.

// Deterministic LCG so a failure always reproduces.
function makeRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

const CLEARANCES = [0, 100, 500, 926, 1852, 3704];

test("the terrain WASM kernel is active", () => {
  assert.ok(getTerrainWasm(), "terrain.wasm should load under Node");
});

test("kernel and JavaScript agree on point queries across the East China Sea", () => {
  const map = TACTICAL_MAPS.eastChinaSea;
  const js = __terrainJs;
  const rng = makeRng(20261224);
  let waterChecks = 0;
  let landChecks = 0;
  for (let i = 0; i < 1200; i++) {
    const point = {
      x: (rng() * 2 - 1) * MAP_HALF_WIDTH_M,
      y: (rng() * 2 - 1) * MAP_HALF_HEIGHT_M
    };
    for (const clearanceM of CLEARANCES) {
      assert.equal(
        isWaterPoint(point, map, clearanceM),
        js.isWaterPoint(point, map, clearanceM),
        `isWaterPoint divergence at ${JSON.stringify(point)} clearance ${clearanceM}`
      );
      waterChecks++;
    }
    assert.equal(isLandPoint(point, map), js.isLandPoint(point, map), `isLandPoint divergence at ${JSON.stringify(point)}`);
    landChecks++;
  }
  assert.ok(waterChecks === 1200 * CLEARANCES.length);
  assert.ok(landChecks === 1200);
});

test("kernel and JavaScript agree on segment collisions across the East China Sea", () => {
  const map = TACTICAL_MAPS.eastChinaSea;
  const js = __terrainJs;
  const rng = makeRng(97531);
  for (let i = 0; i < 600; i++) {
    // Mix segment lengths: full-theater routes, tactical legs, and the short
    // sub-926 m steps the movement integrator produces near coasts.
    const span = [10000000, 2000000, 300000, 900, 400][i % 5];
    const start = {
      x: (rng() * 2 - 1) * MAP_HALF_WIDTH_M,
      y: (rng() * 2 - 1) * MAP_HALF_HEIGHT_M
    };
    const end = {
      x: start.x + (rng() * 2 - 1) * span,
      y: start.y + (rng() * 2 - 1) * span
    };
    for (const clearanceM of [0, 500, 1852]) {
      const wasmCollision = terrainCollision(start, end, map, clearanceM);
      const jsCollision = js.terrainCollision(start, end, map, clearanceM);
      assert.equal(wasmCollision === null, jsCollision === null, `collision null-state divergence for ${JSON.stringify(start)} -> ${JSON.stringify(end)} clearance ${clearanceM}`);
      if (wasmCollision !== null) {
        assert.equal(wasmCollision.fraction, jsCollision.fraction, `collision fraction divergence for ${JSON.stringify(start)} -> ${JSON.stringify(end)} clearance ${clearanceM}`);
      }
      assert.equal(
        firstLandCollisionFraction(start, end, map, clearanceM),
        wasmCollision === null ? null : wasmCollision.fraction
      );
      assert.equal(segmentCrossesLand(start, end, map, clearanceM), wasmCollision !== null);
    }
  }
});

test("kernel resolves the exact first crossing on a synthetic multi-island map", () => {
  const square = (left, right) => [
    [left, -2],
    [right, -2],
    [right, 2],
    [left, 2],
    [left, -2]
  ];
  const map = { landRings: [square(-6, -4), square(4, 6)], coastlines: [] };
  const fraction = firstLandCollisionFraction({ x: -10, y: 0 }, { x: 10, y: 0 }, map, 0);
  assert.ok(fraction > 0.19 && fraction < 0.21, `expected first crossing near 0.2, got ${fraction}`);

  // Start inside land: the collision fraction is exactly zero, not null.
  const inside = terrainCollision({ x: -5, y: 0 }, { x: 10, y: 0 }, map, 0);
  assert.equal(inside.fraction, 0);

  // A water ring over land overrides it (lakes/inland seas win over the ring).
  const withWaterRing = {
    landRings: [square(-6, -4)],
    waterRings: [[[6, -2], [8, -2], [8, 2], [6, 2], [6, -2]]],
    coastlines: []
  };
  assert.equal(isWaterPoint({ x: 7, y: 0 }, withWaterRing, 0), true);
  assert.equal(isWaterPoint({ x: 7, y: 0 }, withWaterRing, 0), __terrainJs.isWaterPoint({ x: 7, y: 0 }, withWaterRing, 0));
  assert.equal(terrainCollision({ x: 5, y: 0 }, { x: 9, y: 0 }, withWaterRing, 0), null);
  assert.equal(
    terrainCollision({ x: 5, y: 0 }, { x: 9, y: 0 }, withWaterRing, 0),
    __terrainJs.terrainCollision({ x: 5, y: 0 }, { x: 9, y: 0 }, withWaterRing, 0)
  );
});

test("open sea resolves without consulting any land data", () => {
  assert.equal(isWaterPoint({ x: 12345678, y: -2345678 }, "openSea", 500), true);
  assert.equal(isLandPoint({ x: 12345678, y: -2345678 }, TACTICAL_MAPS.openSea), false);
  assert.equal(terrainCollision({ x: 0, y: 0 }, { x: 5e6, y: 5e6 }, "openSea", 250), null);
});
