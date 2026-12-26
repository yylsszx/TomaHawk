//! Per-unit micro neural network — every unit is a unique brain.
//!
//! ## Design
//! Each unit carries a feed-forward network (16 inputs → 20 hidden → 8
//! outputs). Weights are derived deterministically from the scenario seed,
//! the hull designation and the unit id, so every unit is unique, but the same
//! scenario always produces the same brains — the simulation's determinism
//! invariant holds bit-for-bit.
//!
//! ## Interconnection
//! The networks are *not* isolated: input slots carry the comms-web state
//! (link health, the side's fused hostile picture received through the net)
//! and the outputs modulate doctrine posture. A cut-off unit stops trusting
//! the shared picture and fights on local sensors alone; an aggressive brain
//! with a live link hunts contacts it cannot locally see.
//!
//! ## Determinism guarantees
//! - No RNG at evaluation time; weights are drawn once at unit creation from
//!   a u32 SplitMix-style generator (bit-identical to any reimplementation).
//! - Only exactly-defined IEEE-754 ops (`+ - * /`, comparisons). No fused
//!   multiply-add, no fast-math, no reassociation (wasm codegen does not
//!   contract by default).
//! - Activations are leaky ReLU / hard sigmoid — piecewise-linear, no
//!   transcendental functions anywhere in the network.

/// Network topology, fixed for every unit; only weights differ.
pub const NN_INPUTS: usize = 16;
pub const NN_HIDDEN: usize = 20;
pub const NN_OUTPUTS: usize = 8;
const LEAK: f64 = 0.01;
const WEIGHT_SCALE: f64 = 0.8; // weights uniform in [-0.8, 0.8]

/// Deterministic u32 PRNG (SplitMix-style): identical outputs for identical
/// seeds in any conforming implementation.
struct SplitMix {
    state: u32,
}

impl SplitMix {
    fn new(seed: u32) -> Self {
        SplitMix { state: seed }
    }
    fn next_u32(&mut self) -> u32 {
        let mut z = self.state.wrapping_add(0x9e3779b9);
        self.state = z; // advance the state — SplitMix draws must differ
        z = (z.wrapping_mul(0x85ebca6b)) ^ (z >> 16);
        z = z.wrapping_mul(0x85ebca6b);
        z ^= z >> 13;
        z = z.wrapping_mul(0xc2b2ae35);
        z ^ (z >> 16)
    }
    /// Uniform in [-scale, +scale].
    fn next_weight(&mut self) -> f64 {
        (self.next_u32() as f64 / 2147483647.0) * WEIGHT_SCALE - WEIGHT_SCALE
    }
}

/// Mix the scenario seed, hull and unit id into one u32 (FNV-1a over the
/// string parts, seeded by the numeric seed).
fn brain_seed(scenario_seed: u32, hull: &str, unit_id: &str) -> u32 {
    let mut h: u32 = 2166136261;
    let mut mix = |part: &str| {
        for &b in part.as_bytes() {
            h ^= b as u32;
            h = h.wrapping_mul(16777619);
        }
    };
    mix(&scenario_seed.to_string());
    mix("\u{1}");
    mix(hull);
    mix("\u{2}");
    mix(unit_id);
    h
}

/// A unit brain. Flat weight vectors; `w1[i * NN_HIDDEN + j]` connects input i
/// to hidden j, `w2[j * NN_OUTPUTS + k]` connects hidden j to output k.
pub struct Brain {
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
}

impl Brain {
    pub fn new(scenario_seed: u32, hull: &str, unit_id: &str) -> Brain {
        let seed = brain_seed(scenario_seed, hull, unit_id);
        let mut rng = SplitMix::new(seed);
        let mut w1 = vec![0.0; NN_INPUTS * NN_HIDDEN];
        let mut b1 = vec![0.0; NN_HIDDEN];
        let mut w2 = vec![0.0; NN_HIDDEN * NN_OUTPUTS];
        let mut b2 = vec![0.0; NN_OUTPUTS];
        for weight in w1.iter_mut() {
            *weight = rng.next_weight();
        }
        for bias in b1.iter_mut() {
            *bias = rng.next_weight();
        }
        for weight in w2.iter_mut() {
            *weight = rng.next_weight();
        }
        for bias in b2.iter_mut() {
            *bias = rng.next_weight();
        }
        Brain { w1, b1, w2, b2 }
    }

    /// Forward pass over exactly-defined IEEE-754 operations. Inputs must be
    /// finite; the caller (game state) guarantees this.
    pub fn evaluate(&self, inputs: &[f64; NN_INPUTS]) -> [f64; NN_OUTPUTS] {
        let mut hidden = [0.0f64; NN_HIDDEN];
        for j in 0..NN_HIDDEN {
            // Accumulation order fixed: bias then inputs in index order —
            // bit-identical to the reference implementation.
            let mut sum = self.b1[j];
            for i in 0..NN_INPUTS {
                sum += self.w1[i * NN_HIDDEN + j] * inputs[i];
            }
            // Leaky ReLU.
            hidden[j] = if sum > 0.0 { sum } else { LEAK * sum };
        }
        let mut out = [0.0f64; NN_OUTPUTS];
        for k in 0..NN_OUTPUTS {
            let mut sum = self.b2[k];
            for j in 0..NN_HIDDEN {
                sum += hidden[j] * self.w2[j * NN_OUTPUTS + k];
            }
            // Hard sigmoid: piecewise-linear sigmoid approximation.
            out[k] = if sum <= -2.0 {
                0.0
            } else if sum >= 2.0 {
                1.0
            } else {
                (sum + 2.0) / 4.0
            };
        }
        out
    }
}

/// Output head order (0..1 unless noted). Heads 0-5 modulate doctrine
/// posture inside decide-ship; 6-7 are carried for display/telemetry.
pub mod heads {
    pub const AGGRESSION: usize = 0;
    pub const SPEED_BIAS: usize = 1; // rebased to [-1, 1] by the caller
    pub const HUNT_URGENCY: usize = 2;
    pub const CAUTION: usize = 3;
    pub const STATION_KEEP: usize = 4;
    pub const EVASION_URGENCY: usize = 5;
    pub const COMMS_TRUST: usize = 6;
    pub const POSTURE: usize = 7;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brains_are_deterministic_per_unit() {
        let a = Brain::new(7, "DDG", "DDG-3");
        let b = Brain::new(7, "DDG", "DDG-3");
        let c = Brain::new(7, "DDG", "DDG-4");
        let d = Brain::new(8, "DDG", "DDG-3");
        let inputs = [0.5f64; NN_INPUTS];
        assert_eq!(a.evaluate(&inputs), b.evaluate(&inputs));
        assert_ne!(a.evaluate(&inputs), c.evaluate(&inputs), "different ids must give different brains");
        assert_ne!(a.evaluate(&inputs), d.evaluate(&inputs), "different seeds must give different brains");
    }

    #[test]
    fn outputs_are_bounded() {
        let brain = Brain::new(42, "CCG", "CCG-1");
        let mut v = -3.0;
        while v <= 3.0 {
            let mut inputs = [0.0f64; NN_INPUTS];
            for slot in inputs.iter_mut() {
                *slot = v;
            }
            for out in brain.evaluate(&inputs).iter() {
                assert!(*out >= 0.0 && *out <= 1.0, "hard-sigmoid outputs must be in [0,1]");
                assert!(out.is_finite());
            }
            v += 0.25;
        }
    }
}
