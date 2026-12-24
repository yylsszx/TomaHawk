//! Tomahawk game kernel — the full simulation core in Rust, compiled to
//! WebAssembly and loaded by the browser as the game engine.
//!
//! ## Architecture
//! - `nn` — per-unit micro neural networks (unique brains, seed-derived).
//! - `comms` — the datalink web that interconnects the brains.
//! - `rng` — the deterministic scenario RNG (bit-identical to the JS `Rng`).
//! - `state` — units, missiles, the world, scenario lifecycle.
//! - `tick` — the per-step phase pipeline (mirrors the JS `stepSim` order).
//! - `sensors`, `movement`, `combat` — the domain subsystems.
//!
//! ## Determinism contract
//! The kernel is a pure function of (scenario, seed, command stream): the
//! same inputs always produce bit-identical state and event streams. All
//! floating-point operations are exactly-defined IEEE-754 (`+ - * / sqrt`
//! and comparisons); no fused multiply-add, no fast-math. The RNG draws in
//! fixed phase order. This is the invariant the regression suite locks, and
//! the reason the JS implementation is kept alongside as the differential
//! oracle until each module is verified bit-identical.

pub mod nn;
pub mod comms;
pub mod rng;
pub mod state;
pub mod json;
pub mod missiles;
pub mod tick;
pub mod ffi;

/// Kernel ABI version — the JS glue refuses to load a mismatched binary.
pub const ABI_VERSION: u32 = 1;
