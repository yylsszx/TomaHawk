;; Per-unit neural network inference kernel — toolchain-free WAT twin of
;; rust/neural-kernel (src/lib.rs). Both evaluate the 20 -> 64 -> 32 -> 8
;; brain with the same accumulations in the same order (bias first, then the
;; inputs in index order; IEEE-754 + - * / only, no fused multiply-add in
;; wasm) so every head is bit-identical to the JavaScript twin
;; (evaluateBrainJS in src/sim/neural.js) and to the Rust build.
;;
;; Built by scripts/build-neural-kernel.mjs when the Rust toolchain is not
;; available (`npm run wasm:neural` prefers cargo and falls back to this file).
;;
;; Linear memory is laid out by src/engine/kernel-neural.js:
;;   [0, 16 KiB)  scratch of this kernel: h1 at f64 0..64, h2 at 64..96, heads at 96..104
;;   in_ptr       n * 20 f64 inputs
;;   slots_ptr    n i32 byte offsets, one weight vector per brain
;;   out_ptr      n *  8 f64 outputs
;; Weight vector layout (f64 indices): w1 0..1280, b1 1280..1344,
;; w2 1344..3392, b2 3392..3424, w3 3424..3680, b3 3680..3688.
;;
;; Generated statement-by-statement (every line is a balanced expression) so
;; the structure is easy to audit against the Rust source.

(module
  (memory (export "memory") 1)
  (global $IN i32 (i32.const 20))
  (global $H1 i32 (i32.const 64))
  (global $H2 i32 (i32.const 32))
  (global $OUT i32 (i32.const 8))
  (global $W1 i32 (i32.const 0))
  (global $B1 i32 (i32.const 1280))
  (global $W2 i32 (i32.const 1344))
  (global $B2 i32 (i32.const 3392))
  (global $W3 i32 (i32.const 3424))
  (global $B3 i32 (i32.const 3680))
  (global $H1_OFF i32 (i32.const 0))
  (global $H2_OFF i32 (i32.const 64))
  (global $O_OFF i32 (i32.const 96))
  (global $LEAK f64 (f64.const 0.01))

  (func (export "nn_params") (result i32) (i32.const 3688))
  (func (export "nn_abi_version") (result i32) (i32.const 2))

  (func $leaky (param $v f64) (result f64)
    (if (result f64) (f64.gt (local.get $v) (f64.const 0))
      (then (local.get $v))
      (else (f64.mul (global.get $LEAK) (local.get $v)))))

  (func $hard_sigmoid (param $x f64) (result f64)
    (if (result f64) (f64.le (local.get $x) (f64.const -2))
      (then (f64.const 0))
      (else
        (if (result f64) (f64.ge (local.get $x) (f64.const 2))
          (then (f64.const 1))
          (else (f64.div (f64.add (local.get $x) (f64.const 2)) (f64.const 4)))))))

  (func (export "nn_forward") (param $n i32) (param $in i32) (param $slots i32) (param $out i32)
    (local $s i32) (local $x i32) (local $w i32) (local $i i32) (local $j i32) (local $k i32) (local $o i32)
    (local $xi f64) (local $hj f64) (local $hk f64) (local $v f64) (local $addr i32) (local $row i32)

    (local.set $s (i32.const 0))
    (block $samples_end
      (loop $samples
        (br_if $samples_end (i32.ge_s (local.get $s) (local.get $n)))
        (local.set $x (i32.add (local.get $in) (i32.mul (i32.mul (local.get $s) (global.get $IN)) (i32.const 8))))
        (local.set $w (i32.load (i32.add (local.get $slots) (i32.mul (local.get $s) (i32.const 4)))))

        (local.set $j (i32.const 0))
        (block $b1_end
          (loop $b1
            (br_if $b1_end (i32.ge_s (local.get $j) (global.get $H1)))
            (local.set $addr (i32.mul (i32.add (global.get $H1_OFF) (local.get $j)) (i32.const 8)))
            (local.set $v (f64.load (i32.add (local.get $w) (i32.mul (i32.add (global.get $B1) (local.get $j)) (i32.const 8)))))
            (f64.store (local.get $addr) (local.get $v))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $b1)))
        (local.set $i (i32.const 0))
        (block $i_end
          (loop $i_loop
            (br_if $i_end (i32.ge_s (local.get $i) (global.get $IN)))
            (local.set $xi (f64.load (i32.add (local.get $x) (i32.mul (local.get $i) (i32.const 8)))))
            (local.set $row (i32.add (global.get $W1) (i32.mul (local.get $i) (global.get $H1))))
        (local.set $j (i32.const 0))
        (block $j_end
          (loop $j_loop
            (br_if $j_end (i32.ge_s (local.get $j) (global.get $H1)))
            (local.set $addr (i32.mul (i32.add (global.get $H1_OFF) (local.get $j)) (i32.const 8)))
            (local.set $v (f64.load (i32.add (local.get $w) (i32.mul (i32.add (local.get $row) (local.get $j)) (i32.const 8)))))
                (f64.store (local.get $addr) (f64.add (f64.load (local.get $addr)) (f64.mul (local.get $v) (local.get $xi))))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $j_loop)))
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br $i_loop)))
        (local.set $j (i32.const 0))
        (block $l1_end
          (loop $l1
            (br_if $l1_end (i32.ge_s (local.get $j) (global.get $H1)))
            (local.set $addr (i32.mul (i32.add (global.get $H1_OFF) (local.get $j)) (i32.const 8)))
            (local.set $v (f64.load (local.get $addr)))
            (f64.store (local.get $addr) (call $leaky (local.get $v)))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $l1)))
        (local.set $k (i32.const 0))
        (block $b2_end
          (loop $b2
            (br_if $b2_end (i32.ge_s (local.get $k) (global.get $H2)))
            (local.set $addr (i32.mul (i32.add (global.get $H2_OFF) (local.get $k)) (i32.const 8)))
            (local.set $v (f64.load (i32.add (local.get $w) (i32.mul (i32.add (global.get $B2) (local.get $k)) (i32.const 8)))))
            (f64.store (local.get $addr) (local.get $v))
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $b2)))
        (local.set $j (i32.const 0))
        (block $j2_end
          (loop $j2_loop
            (br_if $j2_end (i32.ge_s (local.get $j) (global.get $H1)))
            (local.set $addr (i32.mul (i32.add (global.get $H1_OFF) (local.get $j)) (i32.const 8)))
            (local.set $hj (f64.load (local.get $addr)))
            (local.set $row (i32.add (global.get $W2) (i32.mul (local.get $j) (global.get $H2))))
        (local.set $k (i32.const 0))
        (block $k_end
          (loop $k_loop
            (br_if $k_end (i32.ge_s (local.get $k) (global.get $H2)))
            (local.set $addr (i32.mul (i32.add (global.get $H2_OFF) (local.get $k)) (i32.const 8)))
            (local.set $v (f64.load (i32.add (local.get $w) (i32.mul (i32.add (local.get $row) (local.get $k)) (i32.const 8)))))
                (f64.store (local.get $addr) (f64.add (f64.load (local.get $addr)) (f64.mul (local.get $v) (local.get $hj))))
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $k_loop)))
            (local.set $j (i32.add (local.get $j) (i32.const 1)))
            (br $j2_loop)))
        (local.set $k (i32.const 0))
        (block $l2_end
          (loop $l2
            (br_if $l2_end (i32.ge_s (local.get $k) (global.get $H2)))
            (local.set $addr (i32.mul (i32.add (global.get $H2_OFF) (local.get $k)) (i32.const 8)))
            (local.set $v (f64.load (local.get $addr)))
            (f64.store (local.get $addr) (call $leaky (local.get $v)))
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $l2)))
        (local.set $o (i32.const 0))
        (block $b3_end
          (loop $b3
            (br_if $b3_end (i32.ge_s (local.get $o) (global.get $OUT)))
            (local.set $addr (i32.mul (i32.add (global.get $O_OFF) (local.get $o)) (i32.const 8)))
            (local.set $v (f64.load (i32.add (local.get $w) (i32.mul (i32.add (global.get $B3) (local.get $o)) (i32.const 8)))))
            (f64.store (local.get $addr) (local.get $v))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $b3)))
        (local.set $k (i32.const 0))
        (block $k3_end
          (loop $k3_loop
            (br_if $k3_end (i32.ge_s (local.get $k) (global.get $H2)))
            (local.set $addr (i32.mul (i32.add (global.get $H2_OFF) (local.get $k)) (i32.const 8)))
            (local.set $hk (f64.load (local.get $addr)))
            (local.set $row (i32.add (global.get $W3) (i32.mul (local.get $k) (global.get $OUT))))
        (local.set $o (i32.const 0))
        (block $o_end
          (loop $o_loop
            (br_if $o_end (i32.ge_s (local.get $o) (global.get $OUT)))
            (local.set $addr (i32.mul (i32.add (global.get $O_OFF) (local.get $o)) (i32.const 8)))
            (local.set $v (f64.load (i32.add (local.get $w) (i32.mul (i32.add (local.get $row) (local.get $o)) (i32.const 8)))))
                (f64.store (local.get $addr) (f64.add (f64.load (local.get $addr)) (f64.mul (local.get $v) (local.get $hk))))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $o_loop)))
            (local.set $k (i32.add (local.get $k) (i32.const 1)))
            (br $k3_loop)))
        (local.set $o (i32.const 0))
        (block $hs_end
          (loop $hs
            (br_if $hs_end (i32.ge_s (local.get $o) (global.get $OUT)))
            (local.set $addr (i32.mul (i32.add (global.get $O_OFF) (local.get $o)) (i32.const 8)))
            (local.set $v (f64.load (local.get $addr)))
            (local.set $v (call $hard_sigmoid (local.get $v)))
            (local.set $addr (i32.add (local.get $out) (i32.mul (i32.add (i32.mul (local.get $s) (global.get $OUT)) (local.get $o)) (i32.const 8))))
            (f64.store (local.get $addr) (local.get $v))
            (local.set $o (i32.add (local.get $o) (i32.const 1)))
            (br $hs)))
        (local.set $s (i32.add (local.get $s) (i32.const 1)))
        (br $samples)))))

