// Per-unit neural network inference kernel (Rust -> WebAssembly).
//
// Every unit's brain is a 20 -> 64 -> 32 -> 8 feed-forward network (leaky
// ReLU hidden layers, hard-sigmoid outputs, 3,688 f64 weights per unit —
// see src/sim/neural-shape.js for the layout). The simulation evaluates
// every alive unit once per decision second, so the whole layer is one
// batched call into this kernel.
//
// # Bit-identity contract
//
// The simulation is deterministic and must stay deterministic whether or
// not the kernel is available, so the kernel returns *exactly* the same
// f64 bits as the JavaScript twin (`evaluateBrainJS` in src/sim/neural.js):
//
// - only IEEE-754 operations that are exactly defined (`+ - * /`,
//   comparisons); no transcendentals, no fast-math, wasm has no fused
//   multiply-add, so `acc += w * x` is always two rounded operations;
// - every accumulator adds its terms in the same order as the twin: the
//   bias first, then the inputs in index order (the loops are written
//   input-outer / neuron-inner for cache locality — per neuron that is the
//   identical addition sequence);
// - activations are the same piecewise-linear functions with the same
//   literals (leak 0.01, hard sigmoid (x + 2) / 4).
//
// tests/neural.test.mjs runs the kernel against the twin on random inputs
// and over a whole battle (every unit, every head, bit-for-bit), and an A/B
// test proves the event stream is identical with the kernel disabled.
//
// # Memory
//
// Linear memory is laid out by the JavaScript mirror
// (src/engine/kernel-neural.js); the kernel only reads and writes the
// byte offsets it is handed:
//   inputs : n * NN_INPUTS f64
//   slots  : n i32 byte offsets, each pointing at one unit's weight vector
//   outputs: n * NN_OUTPUTS f64

#![no_std]

use core::ptr::{read_unaligned, write_unaligned};

/// The crate is no_std with panic=abort: a trap is the only sound abort on
/// wasm32-unknown-unknown. Nothing in the kernel can panic (every access is
/// bounds-checked by the caller's memory map).
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

pub const IN: usize = 20;
pub const H1: usize = 64;
pub const H2: usize = 32;
pub const OUT: usize = 8;

pub const W1: usize = 0;
pub const B1: usize = IN * H1; // 1280
pub const W2: usize = B1 + H1; // 1344
pub const B2: usize = W2 + H1 * H2; // 3392
pub const W3: usize = B2 + H2; // 3424
pub const B3: usize = W3 + H2 * OUT; // 3680
pub const PARAMS: usize = B3 + OUT; // 3688

const LEAK: f64 = 0.01;

/// Number of f64 weights in one brain (lets the mirror assert the layout
/// matches src/sim/neural-shape.js before the first call).
#[no_mangle]
pub extern "C" fn nn_params() -> i32 {
    PARAMS as i32
}

#[no_mangle]
pub extern "C" fn nn_abi_version() -> i32 {
    2
}

#[inline(always)]
fn load(off: usize) -> f64 {
    unsafe { read_unaligned(off as *const f64) }
}

#[inline(always)]
fn leaky(v: f64) -> f64 {
    if v > 0.0 {
        v
    } else {
        LEAK * v
    }
}

#[inline(always)]
fn hard_sigmoid(x: f64) -> f64 {
    if x <= -2.0 {
        0.0
    } else if x >= 2.0 {
        1.0
    } else {
        (x + 2.0) / 4.0
    }
}

/// Evaluate `n` brains. `in_ptr` points at n*IN f64 inputs, `slots_ptr` at
/// n i32 byte offsets (one weight vector per brain), `out_ptr` at an
/// n*OUT f64 destination.
///
/// # Safety
/// The caller guarantees every offset is in bounds of linear memory.
#[no_mangle]
pub unsafe extern "C" fn nn_forward(n: i32, in_ptr: i32, slots_ptr: i32, out_ptr: i32) {
    let n = n.max(0) as usize;
    let slots = unsafe { core::slice::from_raw_parts(slots_ptr as *const i32, n) };
    let mut h1 = [0f64; H1];
    let mut h2 = [0f64; H2];
    let mut out = [0f64; OUT];

    for s in 0..n {
        let x = in_ptr as usize + s * IN * 8;
        let w = slots[s] as usize;

        // Hidden layer 1: bias, then the inputs in index order.
        for j in 0..H1 {
            h1[j] = load(w + (B1 + j) * 8);
        }
        for i in 0..IN {
            let xi = load(x + i * 8);
            let row = w + (W1 + i * H1) * 8;
            for j in 0..H1 {
                h1[j] += load(row + j * 8) * xi;
            }
        }
        for j in 0..H1 {
            h1[j] = leaky(h1[j]);
        }

        // Hidden layer 2: bias, then hidden-1 neurons in index order.
        for k in 0..H2 {
            h2[k] = load(w + (B2 + k) * 8);
        }
        for j in 0..H1 {
            let hj = h1[j];
            let row = w + (W2 + j * H2) * 8;
            for k in 0..H2 {
                h2[k] += load(row + k * 8) * hj;
            }
        }
        for k in 0..H2 {
            h2[k] = leaky(h2[k]);
        }

        // Output heads: bias, then hidden-2 neurons in index order.
        for o in 0..OUT {
            out[o] = load(w + (B3 + o) * 8);
        }
        for k in 0..H2 {
            let hk = h2[k];
            let row = w + (W3 + k * OUT) * 8;
            for o in 0..OUT {
                out[o] += load(row + o * 8) * hk;
            }
        }
        let dst = out_ptr as usize + s * OUT * 8;
        for o in 0..OUT {
            write_unaligned((dst + o * 8) as *mut f64, hard_sigmoid(out[o]));
        }
    }
}
