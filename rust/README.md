# Kernels (Rust → WebAssembly)

## Neural inference kernel (`rust/neural-kernel`)

The per-unit neural networks (`src/sim/neural.js`) are 20 → 64 → 32 → 8
feed-forward brains — 3,688 f64 weights per unit — that every alive unit
evaluates once per decision second. The forward pass is a pure multiply-
accumulate loop over thousands of weights per unit, which is exactly the
shape of work WebAssembly does well, so it lives in Rust: `rust/neural-kernel`
compiles to `src/wasm/neural-kernel.wasm` and is loaded by
`src/engine/kernel-neural.js`, which batches a whole sim-second of units into
one call and keeps each unit's weight vector in its own arena slot (written
once when the brain is created, recycled when the unit is collected).

The brain weights themselves come from JS: `w(unit) = trained + personality
× delta(seed, hull, id)`, where *trained* is the shared vector evolved by
`scripts/train-neural.mjs` (shipped as `src/sim/neural-weights.json`) and
*personality* (0.15) keeps every unit unique. The kernel only evaluates.

### Bit-identity

The simulation is deterministic whether or not the kernel is available, so
the kernel returns exactly the same f64 bits as the JavaScript twin
(`evaluateBrainJS`): bias first, then the inputs in index order, IEEE-754
`+ - * /` only (wasm has no fused multiply-add), the same leaky-ReLU and
hard-sigmoid literals. `tests/neural.test.mjs` checks the kernel against the
twin on 1,100 brains, on saturating inputs and over a whole battle, and proves
the event stream is identical with the kernel disabled
(`TOMAHAWK_NO_NEURAL_KERNEL=1`).

### Rebuilding

```bash
npm run wasm:neural
```

prefers `cargo build --release --target wasm32-unknown-unknown` and falls back
to the toolchain-free WAT twin `src/engine/neural-kernel.wat` (assembled with
wabt) when the Rust toolchain is unavailable; both builds are bit-identical
to the twin. Memory layout: the module's own initial pages come first (the
Rust build reserves 1 MiB for its stack), then the input, output and slot
lanes, then the weight arena, which grows on demand.

### Training

```bash
npm run train:nn -- --minutes 165 --out /tmp/nn-train   # evolution strategies, ~19 s/generation on 2 cores
node scripts/ship-neural-weights.mjs --best /tmp/nn-train/best.json  # held-out evaluation + ship
```

The trainer evolves all 3,688 parameters with antithetic evolution
strategies (Adam) against the reference doctrine: the trained brain fights
the legacy brain in symmetric 8v8 battles and the fitness is the damage/kill
margin. It validates every 10 generations on held-out seeds and ships the
best validated vector only if it beats the reference out of sample.

## Terrain kernel (Rust → WebAssembly)

`rust/terrain-kernel` is a bit-identical Rust port of the terrain geometry
kernel that `src/world/terrain.js` implements in JavaScript. The compiled
module ships in the repository as `src/world/wasm/terrain.wasm` and is loaded
by `src/world/terrain-wasm.js`; the JavaScript implementation stays in place as
the fallback and as the oracle for the differential test
(`tests/terrain-wasm.test.mjs`).

## What it accelerates

- `isWaterPoint` / `isLandPoint` — placement validation and the per-tick
  movement water checks on the East China Sea map.
- `terrainCollision` / `segmentCrossesLand` / `firstLandCollisionFraction` —
  route planning around land (the dominant browser-side cost when surface
  ships repeatedly replan near coasts).

Measured on the blocked-route benchmark (`npm run bench:terrain`, A/B with the
kernel disabled): first route plan **~3.8x faster**, sustained coastal
navigation **~2.3x faster**. Results are bit-identical to the JavaScript
implementation, so battle replays and the determinism invariant are unchanged.

## The bit-identity contract

The simulation is deterministic and must stay deterministic across a JS-only
and a WASM-enabled host, so the kernel is written to return *exactly* the same
floating-point answers as the JavaScript implementation:

- Only IEEE-754 operations that are exactly defined in both languages are used
  (`+ - * /`, `sqrt`, `abs`, `floor`, `ceil`, comparisons); wasm codegen does
  not contract expressions by default and the crate enables no fast-math.
- `Math.hypot` is replicated with the scaled algorithm V8 implements
  (`w * sqrt(1 + (z/w)^2)`), not Rust's `f64::hypot`.
- The eight water-sample angle unit vectors (`Math.cos`/`Math.sin` results)
  are passed in from JS as data, so the kernel never evaluates a transcendental
  function.
- Control flow (early returns, sampling order, offset order, cache checks)
  mirrors `terrain.js` statement-for-statement; grid-cell iteration order is
  reproduced even though every output is order-insensitive.
- `tests/terrain-wasm.test.mjs` runs the kernel and the JavaScript reference
  side by side across the full East China Sea dataset and asserts identical
  booleans and collision fractions.

## Rebuilding the binary

Requires Rust with the `wasm32-unknown-unknown` target (e.g.
`rustup target add wasm32-unknown-unknown`). Then:

```bash
npm run rust:build
```

or directly:

```bash
cargo build --release --target wasm32-unknown-unknown \
  --manifest-path rust/terrain-kernel/Cargo.toml
cp rust/terrain-kernel/target/wasm32-unknown-unknown/release/terrain_kernel.wasm \
  src/world/wasm/terrain.wasm
```

The crate has no dependencies. After rebuilding, run `npm test` — the
differential test will fail loudly if a rebuilt kernel diverges from the
JavaScript reference in any bit.
