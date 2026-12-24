// Rust/WASM terrain kernel loader.
//
// The kernel (built from rust/terrain-kernel, shipped as
// src/world/wasm/terrain.wasm) implements the same geometry queries as the
// JavaScript fallback in terrain.js and returns bit-identical results (see the
// kernel's crate docs and tests/terrain-wasm.test.mjs for the identity
// guarantees). This module loads the binary once — fetch in the browser,
// readFile under Node — and exposes a small API over the flat-memory FFI.
//
// If the module cannot be loaded for any reason, terrain.js keeps using its
// JavaScript implementation and every result is unchanged.

let wasmApi = null;

function createApi(instanceExports) {
  const {
    memory,
    terrain_alloc: alloc,
    terrain_init: init,
    terrain_is_water: isWaterFn,
    terrain_is_land: isLandFn,
    terrain_collision: collisionFn
  } = instanceExports;

  // One allocation holds every input section of an index build, so the arena
  // never moves while JS holds a view into it. The view is created after the
  // allocation call returns (any memory growth during the call detaches
  // older buffers, and this one is fresh).
  function writeF64(values) {
    const byteOffset = alloc(values.length);
    const view = new Float64Array(memory.buffer, byteOffset, values.length);
    view.set(values);
    return byteOffset;
  }

  function flattenRings(rings, flat, counts) {
    for (const ring of rings) {
      counts.push(ring.length);
      for (const vertex of ring) {
        flat.push(vertex[0], vertex[1]);
      }
    }
  }

  return {
    buildIndex(landRings, waterRings, sampleAngles) {
      const landFlat = [];
      const landCounts = [];
      flattenRings(landRings, landFlat, landCounts);
      const waterFlat = [];
      const waterCounts = [];
      flattenRings(waterRings, waterFlat, waterCounts);
      // The angle unit vectors are computed with JS Math.cos/Math.sin and
      // passed in as data, so the kernel never evaluates a transcendental
      // function of its own (see the bit-identity notes in lib.rs).
      const cos = sampleAngles.map((angle) => Math.cos(angle));
      const sin = sampleAngles.map((angle) => Math.sin(angle));
      const total = landFlat.length + waterFlat.length + cos.length + sin.length
        + landCounts.length + waterCounts.length;
      const buffer = new Float64Array(total);
      buffer.set(landFlat, 0);
      let o = landFlat.length;
      buffer.set(waterFlat, o);
      o += waterFlat.length;
      const cosOffset = o;
      buffer.set(cos, o);
      o += cos.length;
      const sinOffset = o;
      buffer.set(sin, o);
      o += sin.length;
      const landCountsOffset = o;
      buffer.set(landCounts, o);
      o += landCounts.length;
      const waterCountsOffset = o;
      buffer.set(waterCounts, o);
      const base = writeF64(buffer);
      const ptr = (index) => base + index * 8;
      return init(
        ptr(0),
        landFlat.length,
        ptr(landCountsOffset),
        landRings.length,
        ptr(landFlat.length),
        waterFlat.length,
        ptr(waterCountsOffset),
        waterRings.length,
        ptr(cosOffset),
        ptr(sinOffset)
      );
    },
    isWater: (handle, x, y, clearanceM) => isWaterFn(handle, x, y, clearanceM) === 1,
    isLand: (handle, x, y) => isLandFn(handle, x, y) === 1,
    // Returns the first-collision fraction, or -1 when the segment stays in water.
    collision: (handle, sx, sy, ex, ey, clearanceM) =>
      collisionFn(handle, sx, sy, ex, ey, clearanceM)
  };
}

async function loadKernel() {
  try {
    const isNode = typeof process !== "undefined" && typeof process.versions?.node === "string";
    const wasmUrl = new URL("./wasm/terrain.wasm", import.meta.url);
    const bytes = isNode
      ? await (await import("node:fs/promises")).readFile(wasmUrl)
      : await (await fetch(wasmUrl)).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    wasmApi = createApi(instance.exports);
  } catch {
    // No kernel (or a broken one): the JavaScript implementation in
    // terrain.js remains the active path and every result is unchanged.
    wasmApi = null;
  }
}

await loadKernel();

export function getTerrainWasm() {
  return wasmApi;
}
