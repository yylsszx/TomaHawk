# Terrain kernel (Rust → WebAssembly)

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
