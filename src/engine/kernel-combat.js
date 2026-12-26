// Missile saturation counts served by the standalone WebAssembly count
// kernel (src/engine/count-kernel.wat -> src/wasm/count-kernel.wasm, built
// by scripts/build-count-kernel.mjs). Replaces the per-tick missile grid
// (buildMissileGrid + countNearbyHostileMissiles in combat.js) with an
// incrementally-synced flat lane buffer + native scan.
//
// ## Bit-identity
// The count is an integer sum of an order-independent predicate
// (dx²+dy² ≤ r², alive, hostile, terminal-only) — the JS source documents
// the count as order-independent (deterministic). The kernel evaluates the
// exact same predicate with the same IEEE-754 terms, so the integer is
// bit-identical for any layout. The JS grid walk stays in combat.js as the
// fallback (and as the oracle the A/B test in tests/kernel-ab.test.mjs runs
// against).
//
// ## Incremental live-state sync
// The old grid held live object refs: bucket walks read live positions at
// query time, so mid-loop advances and mid-tick deaths were visible to later
// queries. The lane buffer reproduces exactly that:
//   - once per tick (updateMissiles entry, where the grid was built) all
//     alive missiles are assigned slots and their lanes written;
//   - each missile's lanes are refreshed at the end of its own loop
//     iteration (position advance / terminal flips become visible to later
//     missiles' interceptor queries, exactly as live reads were);
//   - deaths mark their slot dead through the single deactivateMissile
//     chokepoint (it only fires on alive missiles, so the slot is always
//     this tick's).
// Queries then need zero sync work: a pure scan of the live lanes.
//
// Side codes: Blue = 0, Red = 1, Green = 2 (third faction).

let service = null;
let disabled = false;
let view = null; // Float64Array over the module's memory, created once
const slotOf = new WeakMap(); // missile object -> this tick's lane slot
let liveCount = 0;
const LANES_CAPACITY = (64 * 65536) / 8; // 64 pages of f64 lanes
const SIDE_CODES = { Blue: 0, Red: 1, Green: 2 };

async function loadCountKernel() {
  try {
    const isNode = typeof process !== "undefined" && typeof process.versions?.node === "string";
    const url = new URL("../wasm/count-kernel.wasm", import.meta.url);
    const bytes = isNode
      ? await (await import("node:fs/promises")).readFile(url)
      : await (await fetch(url)).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    if (typeof instance.exports.gk_count_hostile !== "function") return null;
    return { exports: instance.exports, memory: instance.exports.memory };
  } catch {
    return null;
  }
}

await (async () => {
  // Process-level kill switch (ops/benchmarking: TOMAHAWK_NO_COUNT_KERNEL=1
  // keeps every count on the JavaScript grid path).
  if (typeof process !== "undefined" && process.env?.TOMAHAWK_NO_COUNT_KERNEL === "1") {
    disabled = true;
    return;
  }
  service = await loadCountKernel();
})();

/// Test/A-B control: permanently disable the kernel count path for this
/// process (the original JS grid walk then serves every query).
export function forceDisableKernelCounts() {
  disabled = true;
  service = null;
  view = null;
  liveCount = 0;
}

export function kernelCountsActive() {
  return service !== null && !disabled;
}

function writeSlot(slot, m) {
  const b = slot * 5;
  view[b] = m.x;
  view[b + 1] = m.y;
  view[b + 2] = SIDE_CODES[m.side] ?? 1;
  view[b + 3] = m.alive ? 1 : 0;
  view[b + 4] = m.terminal ? 1 : 0;
}

/// Entry sync — called where the old grid was built (updateMissiles entry).
/// Assigns this tick's slots over the alive missiles of the live list.
export function syncMissileLanesKernel(missiles) {
  if (!service || disabled) return;
  if (!view) view = new Float64Array(service.memory.buffer, 0, LANES_CAPACITY);
  liveCount = 0;
  for (const m of missiles) {
    if (!m.alive) continue;
    slotOf.set(m, liveCount);
    writeSlot(liveCount, m);
    liveCount++;
    if (liveCount * 5 >= LANES_CAPACITY) break; // absurd raid: stop syncing
  }
}

/// Per-missile refresh — the last statement of each missile's loop body in
/// updateMissiles. Keeps position/terminal lanes live so later missiles'
/// interceptor queries see them exactly as the old grid's live reads did.
export function updateMissileLanesKernel(m) {
  if (!service || disabled || !view || liveCount === 0) return;
  const slot = slotOf.get(m);
  if (slot === undefined || slot >= liveCount) return;
  const b = slot * 5;
  view[b] = m.x;
  view[b + 1] = m.y;
  view[b + 4] = m.terminal ? 1 : 0;
}

/// Death hook — called from the deactivateMissile chokepoint (only ever
/// reached for alive missiles, so the slot is always this tick's).
export function markMissileDeadKernel(m) {
  if (!service || disabled || !view || liveCount === 0) return;
  const slot = slotOf.get(m);
  if (slot === undefined || slot >= liveCount) return;
  view[slot * 5 + 3] = 0;
}

/// Count live hostile missiles within `radiusM` of (x, y) over the live
/// lane buffer. Returns the integer count, or null when the kernel path is
/// unavailable (the caller then uses the JS grid walk).
export function countHostileMissilesKernel(x, y, radiusM, friendlySide, terminalOnly) {
  if (!service || disabled || !view) return null;
  if (liveCount === 0) return 0;
  const friendlyCode = SIDE_CODES[friendlySide] ?? 1;
  return service.exports.gk_count_hostile(0, liveCount, x, y, radiusM, friendlyCode, terminalOnly ? 1 : 0);
}

/// Test access to the internals for lane-level differential checks.
export function __kernelCombatInternals() {
  return { liveCount };
}
