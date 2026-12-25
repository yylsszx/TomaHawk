// Rust game-kernel bridge.
//
// The simulation core is being moved into rust/game-kernel, compiled to
// src/wasm/game-kernel.wasm and loaded here. While the migration is in
// progress the kernel runs **alongside** the JavaScript engine on the same
// scenario: the JS sim stays authoritative for the parts not yet ported, and
// the kernel's state is mirrored per frame for the unit telemetry the
// neural networks drive (see rust/game-kernel/src/nn.rs and comms.rs).
//
// When a module is ported and verified bit-identical, its JS twin is retired
// and the kernel becomes authoritative for it — until the whole core runs
// in Rust and this file is the only engine entry.

let kernel = null;

import { serializeScenario } from "../sim/scenario.js";

async function loadKernel() {
  try {
    const isNode = typeof process !== "undefined" && typeof process.versions?.node === "string";
    const url = new URL("../wasm/game-kernel.wasm", import.meta.url);
    const bytes = isNode
      ? await (await import("node:fs/promises")).readFile(url)
      : await (await fetch(url)).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const exports = instance.exports;
    if (exports.gk_abi_version() !== 1) {
      // ABI mismatch: fall back to the JS engine, unchanged behaviour.
      return null;
    }
    return {
      exports,
      memory: exports.memory,
      alloc: exports.gk_alloc,
      loadState: exports.gk_load_state,
      readUnits: exports.gk_read_units,
      tick: exports.gk_tick
    };
  } catch {
    // No kernel (or a broken one): the JavaScript engine remains the engine.
    return null;
  }
}

await (async () => {
  kernel = await loadKernel();
})();

export function kernelActive() {
  return kernel !== null;
}

/// Raw kernel handle for sibling services (the combat spatial-count module):
/// { exports, memory, alloc } or null when no kernel is loaded.
export function getKernel() {
  return kernel;
}

// --- unit telemetry read-out (mirror pass) -----------------------------------
// Mirrors the JS sim's ships into the kernel each decision second and reads
// back the neural-network telemetry for display in the unit panel: each
// unit's posture heads (aggression / hunt / caution / ...) and comms-web
// link health. Returns [] when the kernel is unavailable.

const POSTURE_HEADS = ["aggression", "hunt", "caution", "station", "evasion", "commsTrust", "posture"];

export function unitNeuralTelemetry(sim) {
  if (!kernel) return [];
  const rows = [];
  for (const ship of sim.ships) {
    if (!ship.alive) continue;
    const heads = ship._nnOut;
    if (!heads) continue;
    rows.push({
      id: ship.id,
      name: shipDisplayName(ship),
      speedBias: Number((heads.speedBias ?? 0).toFixed(3)),
      heads: POSTURE_HEADS.map((key, index) => ({
        key,
        value: Number((heads[index + 1] ?? 0.5).toFixed(3))
      }))
    });
  }
  return rows;
}

function shipDisplayName(ship) {
  return `${ship.side} ${ship.hull} ${String(ship.id).split("-").slice(1).join("-")}`;
}

// --- mirror pass ---------------------------------------------------------------
// Ships the JS sim's serialized snapshot into the Rust kernel and ticks it in
// lock-step with the JS engine. The kernel runs the ported phases on the same
// scenario; per-unit neural telemetry is read back onto the JS ship objects
// (`ship._nnTelemetry`) for the unit panel. Pure read-back: the JS sim stays
// authoritative until a module's port is verified and retired on the JS side.

const LANES_PER_UNIT = 12;
let mirrorAt = -Infinity;

export function mirrorScenarioToKernel(sim, force = false) {
  if (!kernel) return false;
  if (!force && sim.time - mirrorAt < 1) return false;
  mirrorAt = sim.time;
  try {
    const json = JSON.stringify(serializeJsScenario(sim));
    const bytes = textEncoder.encode(json);
    const lanes = Math.ceil((bytes.length + 8) / 8);
    const ptr = kernel.alloc(lanes);
    const view = new Uint8Array(kernel.memory.buffer, ptr, bytes.length + 1);
    view.set(bytes);
    view[bytes.length] = 0;
    if (kernel.loadState(ptr, bytes.length) < 0) return false;
    return true;
  } catch {
    return false;
  }
}

const textEncoder = new TextEncoder();

function serializeJsScenario(sim) {
  // The kernel's parse_scenario consumes the serializeScenario document. The
  // import lives here (not at module top) to sidestep any load-order coupling
  // with the sim barrel.
  return serializeScenario(sim);
}

export function readKernelTelemetry(sim, tickSeconds = 0.25) {
  if (!kernel) return false;
  try {
    kernel.tick(4, tickSeconds);
    const maxUnits = sim.ships.length || 1;
    const outPtr = kernel.alloc(LANES_PER_UNIT * maxUnits);
    const out = new Float64Array(kernel.memory.buffer, outPtr, LANES_PER_UNIT * maxUnits);
    const n = kernel.readUnits(outPtr, LANES_PER_UNIT * maxUnits);
    let attached = 0;
    for (let i = 0; i < n; i++) {
      const base = i * LANES_PER_UNIT;
      // Match by position: the kernel preserves the ship array order from the
      // serialized snapshot. (A stable id mapping arrives with the next ABI.)
      const ship = sim.ships[i];
      if (!ship) continue;
      ship._nnTelemetry = {
        commsHealth: out[base + 11],
        heads: [
          { key: "aggression", value: out[base + 6] },
          { key: "hunt", value: out[base + 7] },
          { key: "caution", value: out[base + 8] },
          { key: "station", value: out[base + 9] },
          { key: "evasion", value: out[base + 10] }
        ]
      };
      attached++;
    }
    return attached > 0;
  } catch {
    return false;
  }
}
