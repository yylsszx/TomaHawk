// Shape of the per-unit neural network — shared by the JS twin
// (src/sim/neural.js) and the Rust inference kernel
// (rust/neural-kernel -> src/wasm/neural-kernel.wasm via
// src/engine/kernel-neural.js). No dependencies: both sides import these
// constants so the weight layout can never drift between them.
//
// Weight vector layout (f64, NN_PARAMS = 3,688 per unit):
//   w1[NN_INPUTS * NN_H1]  input  i -> hidden1 j   at w1[i * NN_H1 + j]
//   b1[NN_H1]
//   w2[NN_H1 * NN_H2]      hidden1 j -> hidden2 k at w2[j * NN_H2 + k]
//   b2[NN_H2]
//   w3[NN_H2 * NN_OUTPUTS] hidden2 k -> output  o at w3[k * NN_OUTPUTS + o]
//   b3[NN_OUTPUTS]

export const NN_INPUTS = 20;
export const NN_H1 = 64;
export const NN_H2 = 32;
export const NN_OUTPUTS = 8;

export const NN_W1 = 0;
export const NN_B1 = NN_W1 + NN_INPUTS * NN_H1; // 1280
export const NN_W2 = NN_B1 + NN_H1; // 1344
export const NN_B2 = NN_W2 + NN_H1 * NN_H2; // 3392
export const NN_W3 = NN_B2 + NN_H2; // 3424
export const NN_B3 = NN_W3 + NN_H2 * NN_OUTPUTS; // 3680
export const NN_PARAMS = NN_B3 + NN_OUTPUTS; // 3688

export const NN_LEAK = 0.01;
