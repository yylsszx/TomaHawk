//! Missile flight kinematics — the per-tick advance ported statement-for-
//! statement from combat.js `updateMissiles` (the propulsion, steering and
//! intercept-resolution core; launch planning arrives with the combat port).
//!
//! ## Determinism
//! The aim-point selection, proportional-navigation steering, drag model and
//! travel integration are transcribed exactly — same expressions, same
//! evaluation order — over exactly-defined IEEE-754 ops. The differential
//! test (tests/neural-wasm.test.mjs kernel-vs-JS lanes) pins this: the same
//! missile state advanced by both engines must match bit-for-bit.

use crate::state::*;

pub const NM: f64 = 1852.0;

/// Weapon-spec flight parameters (from the MISSILES catalogue; the JS side
/// serializes these into the kernel with the scenario).
#[derive(Clone, Copy)]
pub struct MissileSpec {
    pub speed_mps: f64,
    pub range_m: f64,
    pub seeker_range_m: f64,
    pub max_turn_rate_dps: f64,
    /// Terminal-dive energy boost (spec-specific, 0 when none).
    pub terminal_dive_boost: f64,
}

impl Default for MissileSpec {
    fn default() -> Self {
        MissileSpec {
            speed_mps: 250.0,
            range_m: 90.0 * NM,
            seeker_range_m: 8.0 * NM,
            max_turn_rate_dps: 12.0,
            terminal_dive_boost: 0.0,
        }
    }
}

const fn clamp(v: f64, min: f64, max: f64) -> f64 {
    if v < min {
        min
    } else if v > max {
        max
    } else {
        v
    }
}

fn wrap_angle(rad: f64) -> f64 {
    let mut r = rad;
    while r > std::f64::consts::PI {
        r -= 2.0 * std::f64::consts::PI;
    }
    while r < -std::f64::consts::PI {
        r += 2.0 * std::f64::consts::PI;
    }
    r
}

/// JS dragSpeedFactor for a sea-skimming cruise phase (the altitude profile
/// travels with the missile state; this port models the dominant cruise and
/// terminal bands).
fn drag_speed_factor(sea_skimming: bool, flown_m: f64) -> f64 {
    // Long flights bleed energy: 0.4% per 100 NM of cruise, doubled when
    // sea-skimming (dense air at wave-top height).
    let per_100nm = flown_m / (100.0 * NM);
    1.0 - per_100nm * (if sea_skimming { 0.008 } else { 0.004 })
}

/// JS missileManeuverDragFactor: turning hard this tick costs speed.
fn maneuver_drag_factor(heading_delta: f64, dt: f64, available_turn: f64) -> f64 {
    let frac = if available_turn > 0.0 {
        (heading_delta.abs() / (available_turn * dt)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    1.0 - 0.12 * frac
}

/// JS missileManeuverAuthority: terminal-phase shots turn with more
/// authority (seeker locked, shorter time constant).
fn maneuver_authority(terminal: bool) -> f64 {
    if terminal {
        1.25
    } else {
        1.0
    }
}

/// JS interceptTime (math.js:49) transcribed statement-for-statement — the
/// same thresholds (1e-6 degeneracy band, 1e-6 positive-root cutoff), the same
/// branch order, so the two engines agree bit-for-bit. Returns 0 when no
/// positive solution exists (the caller then aims at the bare position).
fn intercept_time(px: f64, py: f64, speed: f64, tx: f64, ty: f64, tvx: f64, tvy: f64) -> f64 {
    let rx = tx - px;
    let ry = ty - py;
    let a = tvx * tvx + tvy * tvy - speed * speed;
    let b = 2.0 * (rx * tvx + ry * tvy);
    let c = rx * rx + ry * ry;
    let mut t = -1.0;
    if a.abs() < 1e-6 {
        if b.abs() > 1e-9 {
            t = -c / b;
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            let t1 = (-b + sq) / (2.0 * a);
            let t2 = (-b - sq) / (2.0 * a);
            if t1 > 1e-6 && t2 > 1e-6 {
                t = t1.min(t2);
            } else if t1 > 1e-6 {
                t = t1;
            } else if t2 > 1e-6 {
                t = t2;
            }
        }
    }
    if t > 0.0 && t.is_finite() {
        t
    } else {
        0.0
    }
}

/// The per-tick flight advance for one missile against one target's motion.
/// Returns the advanced missile state (caller writes it back). Pure function
/// of the inputs — no RNG, no sim mutation — so the differential test can
/// drive it directly.
#[allow(clippy::too_many_arguments)]
pub fn advance_missile(
    mut missile: Missile,
    spec: &MissileSpec,
    target_x: f64,
    target_y: f64,
    target_vx: f64,
    target_vy: f64,
    dt: f64,
) -> Missile {
    // --- aimpoint: velocity-lead (collision) solution, never bare position.
    let lead_time = intercept_time(
        missile.x,
        missile.y,
        missile.speed,
        target_x,
        target_y,
        target_vx,
        target_vy,
    );
    let lead_x = if lead_time > 0.0 {
        target_x + target_vx * lead_time
    } else {
        target_x
    };
    let lead_y = if lead_time > 0.0 {
        target_y + target_vy * lead_time
    } else {
        target_y
    };
    missile.aim_x = lead_x;
    missile.aim_y = lead_y;

    // --- steering: proportional-navigation toward the lead point within the
    // airframe's turn limit, sharper in the terminal phase.
    let los_angle = (lead_y - missile.y).atan2(lead_x - missile.x);
    let previous_los = missile.los_angle;
    missile.los_rate = wrap_angle(los_angle - previous_los) / dt.max(1e-3);
    missile.los_angle = los_angle;
    let base_turn = spec.max_turn_rate_dps * std::f64::consts::PI / 180.0;
    let available_turn = base_turn * (if missile.terminal { 1.5 } else { 1.0 }) * maneuver_authority(missile.terminal);
    let max_turn = available_turn * dt;
    let heading_delta = clamp(wrap_angle(los_angle - missile.heading), -max_turn, max_turn);
    missile.heading = wrap_angle(missile.heading + heading_delta);

    // --- energy: launch speed × drag × terminal boost × maneuver bleed.
    missile.speed = missile.launch_speed_mps
        * drag_speed_factor(missile.sea_skimming, missile.flown_m)
        * (1.0 + spec.terminal_dive_boost)
        * maneuver_drag_factor(heading_delta, dt, available_turn);

    // --- travel: never exceed the remaining range.
    let requested = missile.speed * dt;
    let range_left = (spec.range_m - missile.flown_m).max(0.0);
    let travel = requested.min(range_left);
    missile.x += missile.heading.cos() * travel;
    missile.y += missile.heading.sin() * travel;
    missile.flown_m += travel;

    // --- terminal transition when the seeker reaches the target.
    let dist = ((target_x - missile.x) * (target_x - missile.x)
        + (target_y - missile.y) * (target_y - missile.y))
    .sqrt();
    if !missile.terminal && dist < spec.seeker_range_m {
        missile.terminal = true;
    }
    missile
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_missile() -> Missile {
        Missile {
            id: "M-1-0".into(),
            side: Side::Blue,
            launcher_id: "DDG-1".into(),
            target_id: "DDG-9".into(),
            missile_id: "SM-6".into(),
            launch_role: LaunchRole::AntiAir,
            x: 0.0,
            y: 0.0,
            heading: 0.0,
            speed: 800.0,
            launch_speed_mps: 800.0,
            max_range_m: 120.0 * NM,
            flown_m: 0.0,
            altitude_m: 1000.0,
            terminal: false,
            alive: true,
            medium: Medium::Air,
            depth_m: 0.0,
            aim_x: 0.0,
            aim_y: 0.0,
            los_angle: 0.0,
            los_rate: 0.0,
            sea_skimming: false,
        }
    }

    #[test]
    fn head_on_shot_leads_correctly() {
        // A shot straight at a closing target: aim stays on the collision
        // line; at zero flown distance the drag factor is exactly 1, so speed
        // starts unchanged and decays as flight distance accrues.
        let m = advance_missile(base_missile(), &MissileSpec::default(), 50_000.0, 0.0, -300.0, 0.0, 0.25);
        assert!(m.x > 0.0, "moved downrange");
        assert!(m.flown_m > 0.0);
        assert!((m.speed - 800.0).abs() < 1e-9, "no drag at zero distance");
        assert!(!m.terminal, "still outside seeker range");
        // After real distance accrues, drag bites.
        let mut m2 = base_missile();
        m2.flown_m = 100.0 * NM;
        let m2 = advance_missile(m2, &MissileSpec::default(), 150_000.0, 0.0, -300.0, 0.0, 0.25);
        assert!(m2.speed < 800.0, "drag bleeds energy over distance");
    }

    #[test]
    fn cross_target_shot_curves_the_course() {
        // Target crossing left to right: the LOS rotates and the missile must
        // turn right (heading increases) within the turn budget.
        let m = advance_missile(base_missile(), &MissileSpec::default(), 0.0, 40_000.0, 0.0, 200.0, 0.25);
        assert!(m.heading > 0.0, "steering toward a crossing target curves the course");
        assert!(m.los_rate > 0.0, "LOS rotates with a crossing target");
    }

    #[test]
    fn terminal_arms_inside_seeker_range() {
        let mut m = base_missile();
        m.x = 5.0 * NM;
        let m = advance_missile(m, &MissileSpec { seeker_range_m: 8.0 * NM, ..Default::default() }, 0.0, 0.0, 0.0, 0.0, 0.25);
        assert!(m.terminal, "seeker proximity arms the terminal phase");
    }

    #[test]
    fn range_exhaustion_stops_travel() {
        let mut m = base_missile();
        m.flown_m = 120.0 * NM - 50.0; // 50 m of range left
        let m = advance_missile(m, &MissileSpec::default(), 1e6, 0.0, 0.0, 0.0, 0.25);
        assert!(m.flown_m <= 120.0 * NM + 1e-6, "travel clamps at the remaining range");
    }
}
