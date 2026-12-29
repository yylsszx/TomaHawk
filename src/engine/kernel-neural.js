// Per-unit neural network inference served by the Rust WebAssembly kernel
// (rust/neural-kernel -> src/wasm/neural-kernel.wasm, built by
// `npm run wasm:neural`). The whole per-decision-second layer — every alive
// unit's 20 -> 64 -> 32 -> 8 network (3,688 weights each) — is one batched
// call: inputs are copied into a lane buffer, each unit's weight vector lives
// in its own arena slot (written once when the brain is created, recycled
// when the unit is garbage-collected), and the kernel writes the heads back.
//
// ## Bit-identity
// The kernel evaluates the same accumulations in the same order as the
// JavaScript twin (`evaluateBrainJS` in src/sim/neural.js) with the same
// IEEE-754 operations, so every head is bit-identical whether or not the
// kernel is available. tests/neural.test.mjs checks this on random inputs and
// over a whole battle, and proves the event stream is identical with the
// kernel disabled. The twin stays the oracle and the fallback.
//
// ## Memory map (bytes, laid out here, only addressed by the kernel)
//   module memory  the kernel's own initial pages (Rust: 1 MiB stack; WAT: 16 KiB scratch)
//   base          inputs   MAX_BATCH * 20 f64
//   +IN_BYTES     outputs  MAX_BATCH *  8 f64
//   +OUT_BYTES    slots    MAX_BATCH *  4 i32 (byte offsets into the arena)
//   ARENA_OFF     weight arena, one NN_PARAMS-f64 block per slot, grows on demand

import {
  NN_INPUTS,
  NN_OUTPUTS,
  NN_PARAMS
} from "../sim/neural-shape.js";

const MAX_BATCH = 1024;
const IN_BYTES = MAX_BATCH * NN_INPUTS * 8;
const OUT_BYTES = MAX_BATCH * NN_OUTPUTS * 8;
// The module's own initial memory comes first: the Rust build reserves its
// first 1 MiB for the stack (the stack pointer starts at 1 MiB and grows
// down), the WAT twin keeps a 16 KiB hidden-layer scratch at the bottom. Every
// region the mirror lays out therefore starts AFTER the initial memory, and
// grows upward from there:
//   base + 0          inputs   MAX_BATCH * 20 f64
//   base + IN_BYTES   outputs  MAX_BATCH *  8 f64
//   base + OUT_BYTES  slots    MAX_BATCH *  4 i32
//   base (page-up)    weight arena, one NN_PARAMS-f64 block per slot
const SCRATCH_BYTES = 16384;
const SLOT_BYTES = NN_PARAMS * 8;
const PAGE = 65536;
let INPUT_OFF = 0;
let OUT_OFF = 0;
let SLOTS_OFF = 0;
let ARENA_OFF = 0;

let service = null;
let disabled = false;
let f64 = null; // Float64Array over the whole linear memory
let i32 = null; // Int32Array over the same buffer
let pages = 0;
let nextSlot = 0;
let base = 0; // byte offset of the mirror's first region (after the module's memory)
const freeSlots = [];
const slotOf = new WeakMap(); // brain object -> arena slot index
const registry = typeof FinalizationRegistry === "function"
  ? new FinalizationRegistry((slot) => {
    // The unit (and its brain) was collected: hand the slot back. Slot
    // numbering never influences results — it is only where a weight vector
    // lives — so collection timing cannot affect determinism.
    freeSlots.push(slot);
  })
  : null;

async function loadNeuralKernel() {
  try {
    const isNode = typeof process !== "undefined" && typeof process.versions?.node === "string";
    const url = new URL("../wasm/neural-kernel.wasm", import.meta.url);
    const bytes = isNode
      ? await (await import("node:fs/promises")).readFile(url)
      : await (await fetch(url)).arrayBuffer();
    const { instance } = await WebAssembly.instantiate(bytes, {});
    const exports = instance.exports;
    if (typeof exports.nn_forward !== "function" || typeof exports.memory !== "object") return null;
    // Layout handshake: the kernel and the JS twin must agree on the shape.
    if (exports.nn_params() !== NN_PARAMS || exports.nn_abi_version() !== 2) return null;
    return { exports, memory: exports.memory };
  } catch {
    return null;
  }
}

await (async () => {
  // Process-level kill switch (benchmarking / A-B tests):
  // TOMAHAWK_NO_NEURAL_KERNEL=1 keeps every evaluation on the JavaScript twin.
  if (typeof process !== "undefined" && process.env?.TOMAHAWK_NO_NEURAL_KERNEL === "1") {
    disabled = true;
    return;
  }
  service = await loadNeuralKernel();
})();

/// Test/A-B control: permanently disable the kernel for this process (the
/// JavaScript twin then serves every evaluation — same bits).
export function forceDisableNeuralKernel() {
  disabled = true;
  service = null;
  f64 = null;
  i32 = null;
}

export function neuralKernelActive() {
  return service !== null && !disabled;
}

function ensureCapacity(bytes) {
  const needed = Math.ceil(bytes / PAGE);
  if (needed <= pages) return;
  const grown = service.memory.grow(needed - pages);
  if (grown < 0) throw new Error("neural-kernel: out of linear memory");
  pages = service.memory.buffer.byteLength / PAGE;
  // Growing detaches the old buffer: re-create every view.
  f64 = new Float64Array(service.memory.buffer);
  i32 = new Int32Array(service.memory.buffer);
}

/// Write a brain's weight vector into the arena (once per brain).
function acquireSlot(brain) {
  let slot = slotOf.get(brain);
  if (slot !== undefined) return slot;
  slot = freeSlots.pop();
  if (slot === undefined) slot = nextSlot++;
  ensureCapacity(ARENA_OFF + (slot + 1) * SLOT_BYTES);
  f64.set(brain.w, (ARENA_OFF + slot * SLOT_BYTES) / 8);
  slotOf.set(brain, slot);
  if (registry) registry.register(brain, slot);
  return slot;
}

/// Run `n` brains over `inputs` (n*NN_INPUTS f64) into `outs`
/// (n*NN_OUTPUTS f64). Returns false when the kernel is unavailable — the
/// caller then evaluates with the JavaScript twin.
export function neuralKernelForward(brains, inputs, n, outs) {
  if (!service || disabled) return false;
  if (f64 === null) {
    base = Math.ceil(service.memory.buffer.byteLength / PAGE) * PAGE + SCRATCH_BYTES;
    INPUT_OFF = base;
    OUT_OFF = base + IN_BYTES;
    SLOTS_OFF = OUT_OFF + OUT_BYTES;
    ARENA_OFF = (SLOTS_OFF + MAX_BATCH * 4 + PAGE - 1) & ~(PAGE - 1);
    pages = service.memory.buffer.byteLength / PAGE;
    f64 = new Float64Array(service.memory.buffer);
    i32 = new Int32Array(service.memory.buffer);
    ensureCapacity(ARENA_OFF + SLOT_BYTES);
  }
  let done = 0;
  while (done < n) {
    const count = Math.min(MAX_BATCH, n - done);
    f64.set(inputs.subarray(done * NN_INPUTS, (done + count) * NN_INPUTS), INPUT_OFF / 8);
    for (let i = 0; i < count; i++) {
      // Acquire first, then write: acquiring may grow the memory, which
      // detaches the old views (a write into a detached view is a silent
      // no-op, so the slot pointer must land in the re-created one).
      const slotOffset = ARENA_OFF + acquireSlot(brains[done + i]) * SLOT_BYTES;
      i32[SLOTS_OFF / 4 + i] = slotOffset;
    }
    service.exports.nn_forward(count, INPUT_OFF, SLOTS_OFF, OUT_OFF);
    outs.set(f64.subarray(OUT_OFF / 8, OUT_OFF / 8 + count * NN_OUTPUTS), done * NN_OUTPUTS);
    done += count;
  }
  return true;
}

/// Test access to the internals.
export function __neuralKernelInternals() {
  return { pages, nextSlot, freeSlots: freeSlots.length, arenaOffset: ARENA_OFF, slotBytes: SLOT_BYTES };
}

/// Test access: copy `length` f64 lanes of linear memory starting at `byteOffset`.
export function __neuralKernelRead(byteOffset, length) {
  return Array.from(f64.subarray(byteOffset / 8, byteOffset / 8 + length));
}
