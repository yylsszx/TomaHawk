//! FFI boundary — the C ABI the JS glue drives.
//!
//! ## Protocol (v1)
//! State crosses the boundary as **flat f64 lanes** with a shared string
//! pool: the JS side writes lanes into linear memory via `gk_alloc`, then
//! calls `gk_load_state`. The kernel answers queries (render snapshot,
//! events, unit telemetry) through output lanes the JS side reads back.
//! Strings (unit ids, hull names, event text) travel through a `\n`-joined
//! pool with per-row indices, so no string marshalling happens per frame.
//!
//! This keeps the crate dependency-free (no serde/wasm-bindgen) while the
//! browser app stays a thin renderer around the kernel.

use crate::state::*;
use crate::missiles::MissileSpec;
use std::cell::RefCell;

thread_local! {
    static SIM: RefCell<Option<Sim>> = RefCell::new(None);
    static ARENA: RefCell<Vec<f64>> = RefCell::new(Vec::new());
}

/// Bump-allocate `values` f64 slots; returns the byte address. One
/// allocation per state load, so the arena never moves under a live view.
#[no_mangle]
pub extern "C" fn gk_alloc(values: i32) -> i32 {
    let n = values.max(0) as usize;
    ARENA.with(|arena| {
        let mut arena = arena.borrow_mut();
        let offset = arena.len();
        arena.resize(offset + n, 0.0);
        (arena.as_ptr() as usize + offset * 8) as i32
    })
}

/// Kernel ABI version handshake: the JS glue checks this before loading.
#[no_mangle]
pub extern "C" fn gk_abi_version() -> i32 {
    crate::ABI_VERSION as i32
}

/// Differential-test entry: advance one missile one tick. `in_ptr` points at
/// 14 packed f64 lanes (x, y, heading, speed, launchSpeed, flownM, terminal,
/// seaSkimming, losAngle, targetX, targetY, targetVx, targetVy, dt); spec
/// parameters (seekerRangeM, maxTurnRateDps) follow in `spec_ptr` (2 lanes).
/// Writes the advanced state (x, y, heading, speed, flownM, terminal, losRate,
/// losAngle) to `out_ptr` (8 lanes) and returns 1, or 0 on invalid input.
#[no_mangle]
pub unsafe extern "C" fn gk_test_advance_missile(in_ptr: i32, spec_ptr: i32, out_ptr: i32) -> i32 {
    let input = std::slice::from_raw_parts(in_ptr as *const f64, 14);
    let spec_lanes = std::slice::from_raw_parts(spec_ptr as *const f64, 2);
    let out = std::slice::from_raw_parts_mut(out_ptr as *mut f64, 8);
    for lane in input.iter() {
        if !lane.is_finite() {
            return 0;
        }
    }
    let missile = Missile {
        id: String::new(),
        side: Side::Blue,
        launcher_id: String::new(),
        target_id: String::new(),
        missile_id: String::new(),
        launch_role: LaunchRole::AntiAir,
        x: input[0],
        y: input[1],
        heading: input[2],
        speed: input[3],
        launch_speed_mps: input[4],
        max_range_m: f64::INFINITY,
        flown_m: input[5],
        altitude_m: 0.0,
        terminal: input[6] != 0.0,
        alive: true,
        medium: Medium::Air,
        depth_m: 0.0,
        aim_x: 0.0,
        aim_y: 0.0,
        los_angle: input[8],
        los_rate: 0.0,
        sea_skimming: input[7] != 0.0,
    };
    let spec = MissileSpec {
        seeker_range_m: spec_lanes[0],
        max_turn_rate_dps: spec_lanes[1],
        // range_m drives the travel clamp; the differential test pins it to
        // the JS spec's range (120 NM), the same value jsAdvance uses.
        range_m: 120.0 * crate::missiles::NM,
        ..MissileSpec::default()
    };
    let advanced = crate::missiles::advance_missile(
        missile,
        &spec,
        input[9],
        input[10],
        input[11],
        input[12],
        input[13],
    );
    out[0] = advanced.x;
    out[1] = advanced.y;
    out[2] = advanced.heading;
    out[3] = advanced.speed;
    out[4] = advanced.flown_m;
    out[5] = if advanced.terminal { 1.0 } else { 0.0 };
    out[6] = advanced.los_rate;
    out[7] = advanced.los_angle;
    1
}

/// Load a scenario snapshot. `json_ptr/len` point at a UTF-8 JSON string in
/// linear memory (written by the glue after `gk_alloc`). Returns a sim handle
/// (0 = the single slot) or -1 on parse failure.
///
/// The JSON shape is the same document `serializeScenario` writes in JS —
/// the kernel parses it with the compact reader in `json.rs`.
#[no_mangle]
pub unsafe extern "C" fn gk_load_state(json_ptr: i32, json_len: i32) -> i32 {
    let bytes = std::slice::from_raw_parts(json_ptr as *const u8, json_len.max(0) as usize);
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(_) => return -1,
    };
    let sim = match crate::json::parse_scenario(text) {
        Some(sim) => sim,
        None => return -1,
    };
    SIM.with(|slot| {
        *slot.borrow_mut() = Some(sim);
    });
    0
}

/// Advance the loaded sim by `steps` fixed ticks of `dt` seconds. Returns
/// the number of ticks actually run (0 if no sim is loaded).
#[no_mangle]
pub extern "C" fn gk_tick(steps: i32, dt: f64) -> i32 {
    SIM.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(sim) = slot.as_mut() else {
            return 0;
        };
        let steps = steps.max(0) as usize;
        let mut ran = 0;
        for _ in 0..steps {
            crate::tick::step(sim, dt);
            ran += 1;
        }
        ran as i32
    })
}

/// Read the unit state back for rendering: writes, per alive unit, 12 f64
/// lanes (x, y, heading, speed, damage, trackCount, plus the 6 neural
/// posture heads) into `out_ptr` (capacity `capacity` lanes) and returns the
/// number of units written. The JS renderer copies these into its overlay.
#[no_mangle]
pub unsafe extern "C" fn gk_read_units(out_ptr: i32, capacity: i32) -> i32 {
    const LANES_PER_UNIT: usize = 12;
    let max_units = ((capacity as i64) / (LANES_PER_UNIT as i64)).max(0) as usize;
    let out = std::slice::from_raw_parts_mut(out_ptr as *mut f64, max_units * LANES_PER_UNIT);
    SIM.with(|slot| {
        let slot = slot.borrow();
        let Some(sim) = slot.as_ref() else {
            return 0;
        };
        let mut written = 0usize;
        for unit in sim.units.iter() {
            if written >= max_units {
                break;
            }
            if !unit.alive {
                continue;
            }
            let base = written * LANES_PER_UNIT;
            out[base] = unit.x;
            out[base + 1] = unit.y;
            out[base + 2] = unit.heading;
            out[base + 3] = unit.speed;
            out[base + 4] = unit.damage;
            out[base + 5] = unit.tracks.len() as f64;
            out[base + 6] = unit.nn_outputs[crate::nn::heads::AGGRESSION];
            out[base + 7] = unit.nn_outputs[crate::nn::heads::HUNT_URGENCY];
            out[base + 8] = unit.nn_outputs[crate::nn::heads::CAUTION];
            out[base + 9] = unit.nn_outputs[crate::nn::heads::STATION_KEEP];
            out[base + 10] = unit.nn_outputs[crate::nn::heads::EVASION_URGENCY];
            out[base + 11] = unit.comms_health;
            written += 1;
        }
        written as i32
    })
}
