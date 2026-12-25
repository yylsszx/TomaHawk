;; Missile saturation count kernel — a standalone WebAssembly module.
;;
;; ## Why a standalone module
;; combat.js's buildMissileGrid + countNearbyHostileMissiles sit on every
;; tick: the grid is rebuilt from all live missiles each tick (Maps, buckets,
;; array churn — a steady GC load) and then walked per defender for the CIWS
;; and interceptor saturation models. This module replaces that machinery
;; with a flat-field native scan: one lane buffer, one call per query.
;;
;; ## Bit-identity
;; The JS count is an integer sum of an order-independent predicate, and the
;; JS source documents the count as order-independent (deterministic). This
;; implementation evaluates the exact same predicate with the same IEEE-754
;; terms (dx = m.x - x; dy = m.y - y; r2 = radius*radius; dx*dx+dy*dy <= r2,
;; alive, hostile side, terminal-only), so the integer is bit-identical for
;; any layout (NaN lanes compare false under f64.le exactly as `<=` in JS).
;; No RNG, no state mutation. The whole-sim A/B test
;; (tests/kernel-ab.test.mjs) proves it end-to-end: the same battle with this
;; module and with the JS grid walk must produce identical event streams and
;; identical end state.
;;
;; ## Buffer protocol
;; The caller (src/engine/kernel-combat.js) holds a persistent Float64Array
;; view over this module's memory (64 pages = 524288 lanes) and writes per
;; missile 5 lanes: [x, y, sideCode, alive, terminal] at byte offset i*40.
;; Fields are re-synced per query so mid-tick deaths and mid-loop advances
;; are visible exactly as the old grid-ref walk saw them.
;;
;; Side codes: Blue = 0, Red = 1 (the caller maps the strings).

(module
  (memory (export "memory") 64)

  (func (export "gk_count_hostile")
    (param $fields i32)      ;; byte offset of the lane buffer
    (param $count i32)       ;; number of missile records
    (param $x f64)
    (param $y f64)
    (param $radius f64)
    (param $friendly i32)    ;; side code of the querying side
    (param $terminal_only i32)
    (result i32)

    (local $i i32)
    (local $n i32)
    (local $base i32)
    (local $dx f64)
    (local $dy f64)
    (local $r2 f64)
    (local $alive i32)
    (local $sidecode i32)
    (local $terminal i32)

    (local.set $r2 (f64.mul (local.get $radius) (local.get $radius)))
    (local.set $i (i32.const 0))
    (local.set $n (i32.const 0))

    (block $done
      (loop $loop
        (br_if $done (i32.ge_s (local.get $i) (local.get $count)))

        ;; base = i * 5 lanes * 8 bytes = i * 40
        (local.set $base (i32.mul (local.get $i) (i32.const 40)))

        ;; dx = m.x - x ; dy = m.y - y  (same terms as the JS predicate)
        (local.set $dx
          (f64.sub
            (f64.load offset=0 (i32.add (local.get $fields) (local.get $base)))
            (local.get $x)))
        (local.set $dy
          (f64.sub
            (f64.load offset=8 (i32.add (local.get $fields) (local.get $base)))
            (local.get $y)))

        ;; Boolean lanes: alive != 0, side code, terminal != 0.
        (local.set $alive
          (f64.ne
            (f64.load offset=24 (i32.add (local.get $fields) (local.get $base)))
            (f64.const 0)))
        (local.set $sidecode
          (i32.trunc_f64_s
            (f64.load offset=16 (i32.add (local.get $fields) (local.get $base)))))
        (local.set $terminal
          (f64.ne
            (f64.load offset=32 (i32.add (local.get $fields) (local.get $base)))
            (f64.const 0)))

        ;; The JS predicate, as one boolean:
        ;;   in_range && alive && hostile && (!terminal_only || terminal)
        (if
          (i32.and
            (f64.le
              (f64.add
                (f64.mul (local.get $dx) (local.get $dx))
                (f64.mul (local.get $dy) (local.get $dy)))
              (local.get $r2))
            (i32.and
              (local.get $alive)
              (i32.and
                (i32.ne (local.get $sidecode) (local.get $friendly))
                (i32.or
                  (i32.eqz (local.get $terminal_only))
                  (local.get $terminal)))))
          (then
            (local.set $n (i32.add (local.get $n) (i32.const 1)))))

        (local.set $i (i32.add (local.get $i) (i32.const 1)))
        (br $loop)))

    (local.get $n)))
