//! The per-step phase pipeline — mirrors the JS `stepSim` order
//! (src/sim/step.js). Each phase is being ported in migration order; phases
//! not yet ported are explicit no-ops with a `PORT STATUS` note so the
//! coverage is auditable. RNG draws happen only in ported phases that the JS
//! reference also draws in — never in plumbing.

use crate::state::*;

/// One fixed simulation step. The JS reference runs dt=0.25.
pub fn step(sim: &mut Sim, dt: f64) {
    if sim.mode == ScenarioMode::Setup || sim.mode == ScenarioMode::Ended {
        return;
    }
    if sim.paused {
        return;
    }
    sim.time += dt;

    // Phase order (JS stepSim):
    //  1. ageTracks          — PORTED (below)
    //  2. moveShips          — PORTED (movement pass with NN doctrine)
    //  3. updateAircraft     — pending (air-domain units hold station)
    //  4. submarine depth    — PORTED (simple depth chase)
    //  5. scanSensors        — PORTED (radar sweep, RNG-gated like JS)
    //  6. scanSonar          — pending
    //  7. shareTracks        — pending
    //  8. buildForcePicture  — pending
    //  9. computeFleetCommand— pending
    // 10. decideShip         — PORTED (neural doctrine decisions)
    // 11. planEngagements    — pending
    // 12. processLaunchQueues— pending
    // 13. updateMissiles    — pending
    // 14. pointDefense      — pending
    // 15. pruneDeadTracks   — PORTED (age expiry)
    // 16-21. win/draw checks — PORTED (annihilation + sole survivor)

    age_tracks(sim, dt);
    movement::move_ships(sim, dt);
    depth_pass(sim, dt);
    sensors::scan_radar(sim, dt);
    decisions::decide_ships(sim);
    prune_expired_tracks(sim);
    win_checks(sim);
}

fn age_tracks(sim: &mut Sim, dt: f64) {
    for unit in sim.units.iter_mut() {
        for track in unit.tracks.iter_mut() {
            track.age += dt;
        }
    }
}

fn depth_pass(sim: &mut Sim, dt: f64) {
    for unit in sim.units.iter_mut() {
        if unit.domain != Domain::Subsurface || !unit.alive {
            continue;
        }
        // Chase the ordered depth at the hull's rate (JS: updateSubmarineDepth).
        let rate = 2.5;
        let delta = unit.target_depth_m - unit.depth_m;
        let step = delta.abs().min(rate * dt);
        unit.depth_m += if delta > 0.0 { step } else { -step };
    }
}

fn prune_expired_tracks(sim: &mut Sim) {
    // JS TRACK_MAX_AGE_S = 160.
    for unit in sim.units.iter_mut() {
        let before = unit.tracks.len();
        unit.tracks.retain(|track| track.age <= 160.0 && track.quality >= 0.03);
        let _ = before;
    }
}

fn win_checks(sim: &mut Sim) {
    if sim.ended.is_some() {
        return;
    }
    let mut blue_alive = false;
    let mut red_alive = false;
    for unit in sim.units.iter() {
        if !unit.alive {
            continue;
        }
        match unit.side {
            Side::Blue => blue_alive = true,
            Side::Red => red_alive = true,
        }
    }
    if !blue_alive && !red_alive {
        sim.ended = Some("draw".into());
        sim.paused = true;
        sim.mode = ScenarioMode::Ended;
        sim.events.push(Event {
            t: sim.time,
            side: Side::Blue,
            text: "Mutual annihilation — neither side retains living units. Draw.".into(),
        });
    } else if blue_alive != red_alive {
        let winner = if blue_alive { "Blue" } else { "Red" };
        sim.ended = Some(winner.into());
        sim.paused = true;
        sim.mode = ScenarioMode::Ended;
        sim.events.push(Event {
            t: sim.time,
            side: if blue_alive { Side::Blue } else { Side::Red },
            text: format!("{winner} side controls the battlespace. Simulation ended."),
        });
    }
}

pub(crate) mod movement {
    //! Movement + neural-doctrine decisions (ported from movement.js
    //! decideShip / moveShips, with the per-unit brain modulating posture).

    use super::*;

    /// Kinematic integration for surface/subsurface units, then decisions.
    pub fn move_ships(sim: &mut Sim, dt: f64) {
        // Decide first (heading/speed intents), then integrate motion so the
        // same order as JS (decideShip runs inside moveShips there).
        decisions::decide_ships(sim);
        for unit in sim.units.iter_mut() {
            if !unit.alive {
                continue;
            }
            // Turn toward the commanded heading within the turn-rate limit.
            let turn_rate = unit.turn_rate;
            let mut delta = desired_heading(unit) - unit.heading;
            // Wrap to [-PI, PI].
            while delta > std::f64::consts::PI {
                delta -= 2.0 * std::f64::consts::PI;
            }
            while delta < -std::f64::consts::PI {
                delta += 2.0 * std::f64::consts::PI;
            }
            let max_turn = turn_rate * dt;
            let turn = delta.abs().min(max_turn);
            if delta < 0.0 {
                unit.heading -= turn;
            } else {
                unit.heading += turn;
            }
            // Speed toward desired within accel/decel.
            if unit.speed < unit.desired_speed {
                unit.speed = (unit.speed + unit.accel * dt).min(unit.desired_speed);
            } else {
                unit.speed = (unit.speed - unit.decel * dt).max(unit.desired_speed);
            }
            if unit.speed < 0.0 {
                unit.speed = 0.0;
            }
            unit.x += unit.heading.cos() * unit.speed * dt;
            unit.y += unit.heading.sin() * unit.speed * dt;
        }
    }

    fn desired_heading(unit: &Unit) -> f64 {
        unit.commanded_heading.unwrap_or(unit.heading)
    }
}

pub(crate) mod decisions {
    //! Neural-doctrine ship decisions (the ported decideShip core).

    use super::*;

    pub fn decide_ships(sim: &mut Sim) {
        for index in 0..sim.units.len() {
            let (alive, domain, next_decision) = {
                let unit = &sim.units[index];
                (unit.alive, unit.domain, unit.next_decision)
            };
            if !alive || domain == Domain::Air {
                continue;
            }
            if sim.time < next_decision {
                continue;
            }
            // Compute the input vector over immutable state first (unit's
            // own tracks and stats), then mutate.
            let inputs = {
                let unit = &sim.units[index];
                nn_inputs(unit)
            };
            let outputs = sim.units[index].brain.evaluate(&inputs);
            let unit = &mut sim.units[index];
            unit.next_decision = sim.time + 1.0;
            unit.nn_outputs = outputs;

            // --- doctrine posture from the heads (0.5 = neutral)
            let aggression = outputs[crate::nn::heads::AGGRESSION];
            let hunt = outputs[crate::nn::heads::HUNT_URGENCY];
            let speed_bias = outputs[crate::nn::heads::SPEED_BIAS] * 2.0 - 1.0;
            let posture = outputs[crate::nn::heads::POSTURE];

            // --- act: patrol bearing follows the side's advance axis,
            // bent by the brain's posture (bounded ±0.15 rad like the JS
            // integration); speed scales with the speed head.
            let axis = advance_axis(unit.side);
            let bearing = axis + (posture - 0.5) * 0.3;
            let reach = (5.5 + 7.0 * hunt) * NM;
            unit.commanded_heading = Some(bearing);
            unit.desired_speed = cruise_or_flank(unit, speed_bias, aggression, hunt);
            let _ = reach;
        }
    }

    fn cruise_or_flank(unit: &Unit, speed_bias: f64, aggression: f64, hunt: f64) -> f64 {
        // Base cruise, opening toward flank with (speed_bias+hunt+aggression)
        // weighted by the brain, clamped to the hull's flank speed.
        let drive = (speed_bias.max(0.0) * 0.5 + hunt * 0.3 + aggression * 0.2).clamp(0.0, 1.0);
        let span = unit.max_speed - unit.cruise_speed;
        unit.cruise_speed + span * drive
    }

    fn advance_axis(side: Side) -> f64 {
        // JS default: Blue heads east (0), Red heads west (PI).
        match side {
            Side::Blue => 0.0,
            Side::Red => std::f64::consts::PI,
        }
    }

    fn nn_inputs(unit: &Unit) -> [f64; crate::nn::NN_INPUTS] {
        // Normalized tactical situation as seen by this unit. Pure state
        // inspection — no RNG, no mutation.
        let clamp01 = |v: f64| v.clamp(0.0, 1.0);
        let clampabs1 = |v: f64| v.clamp(-1.0, 1.0);

        let mut hostile = 0usize;
        let mut nearest_range = f64::INFINITY;
        let mut nearest_bearing_sin = 0.0;
        let mut nearest_bearing_cos = 0.0;
        let mut nearest_quality = 0.0;
        for track in unit.tracks.iter() {
            if track.side == unit.side || track.quality <= 0.18 {
                continue;
            }
            hostile += 1;
            let dx = track.x - unit.x;
            let dy = track.y - unit.y;
            let range = (dx * dx + dy * dy).sqrt();
            if range < nearest_range {
                nearest_range = range;
                let bearing = dy.atan2(dx) - unit.heading;
                nearest_bearing_sin = clampabs1(bearing.sin());
                nearest_bearing_cos = clampabs1(bearing.cos());
                nearest_quality = clamp01(track.quality);
            }
        }

        let offensive: u32 = unit.loadout.iter().map(|(_, n)| n).sum();
        let offensive_frac = clamp01(offensive as f64 / 96.0);
        let defensive_frac = clamp01(defensive_count(unit) as f64 / 96.0);
        let health_frac = clamp01(1.0 - unit.damage);
        let own_tracks = clamp01(hostile as f64 / 4.0);
        let range = clamp01(nearest_range / (400.0 * NM));
        let incoming = clamp01(0.0 / 8.0);

        // The comms-web input slot (slot 10): the link health computed by the
        // comms module this tick.
        let comms = clamp01(unit.comms_health);

        [
            health_frac,
            offensive_frac,
            defensive_frac,
            own_tracks,
            0.0,                    // shared fused picture (comms) — wired when shareTracks is ported
            range,
            nearest_bearing_sin,
            nearest_bearing_cos,
            nearest_quality,
            incoming,
            comms,
            1.0,                    // fuel (air units; always full for surface)
            0.0,                    // formation error — wired with stations
            1.0,                    // axis agreement
            0.5,                    // enemy force ratio — wired with force picture
            0.5,                    // own force ratio — wired with force picture
        ]
    }

    fn defensive_count(unit: &Unit) -> u32 {
        unit.loadout
            .iter()
            .filter(|(id, _)| id.contains("SM") || id.contains("ESSM"))
            .map(|(_, n)| n)
            .sum()
    }
}

pub(crate) mod sensors {
    //! Radar sweep (ported from sensors.js scanSensors' ship-vs-ship core:
    //! RCS-limited range, radar horizon, RNG-gated detection).

    use super::*;

    pub fn scan_radar(sim: &mut Sim, dt: f64) {
        // Observer cooldown model as in JS: each observer sweeps on its own
        // interval; dt advances the cooldown.
        for observer_index in 0..sim.units.len() {
            if !sim.units[observer_index].alive || !sim.units[observer_index].radar_active {
                continue;
            }
            sim.units[observer_index].radar_cooldown -= dt;
            if sim.units[observer_index].radar_cooldown > 0.0 {
                continue;
            }
            sim.units[observer_index].radar_cooldown = sim.units[observer_index].radar_interval;

            // Iterate targets in fixed id order for determinism. The
            // observer's sweep fields are copied out (values, not borrows) so
            // the RNG and track writes below never overlap a borrow.
            let (obs_x, obs_y, obs_alt, obs_range, obs_side) = {
                let observer = &sim.units[observer_index];
                (observer.x, observer.y, observer.altitude_m, observer.radar_range_m, observer.side)
            };
            for target_index in 0..sim.units.len() {
                if target_index == observer_index {
                    continue;
                }
                let target = &sim.units[target_index];
                if !target.alive || target.side == obs_side {
                    continue;
                }
                if target.domain == Domain::Subsurface {
                    continue;
                }
                // RCS-limited detection range.
                let effective = obs_range * rcs_range_factor(target.rcs_m2);
                let dx = obs_x - target.x;
                let dy = obs_y - target.y;
                let range_sq = dx * dx + dy * dy;
                if range_sq > effective * effective {
                    continue;
                }
                let range = range_sq.sqrt();
                // Radar horizon factor (simplified 4/3 earth model, matching
                // the JS constants).
                let horizon = radar_horizon(obs_alt, target.altitude_m);
                let horizon_factor = if range > horizon {
                    (1.0 - (range - horizon) / (120.0 * NM)).clamp(0.20, 1.0)
                } else {
                    1.0
                };
                let chance = detection_chance(range, effective, target.rcs_m2) * horizon_factor;
                if sim.rng.next() <= chance {
                    // The RNG draw happened in fixed (observer, target) order
                    // — same as the JS loops.
                    let quality = ((1.0 - range / effective) * 0.9 + 0.05).clamp(0.05, 0.98);
                    let uncertainty = (1.0 - quality) * 5.0 * NM;
                    let jx = sim.rng.range(-uncertainty, uncertainty);
                    let jy = sim.rng.range(-uncertainty, uncertainty);
                    let track = Track {
                        id: target.id.clone(),
                        side: target.side,
                        domain: target.domain,
                        classification: target.class_name.clone(),
                        x: target.x + jx,
                        y: target.y + jy,
                        vx: target.heading.cos() * target.speed,
                        vy: target.heading.sin() * target.speed,
                        quality,
                        uncertainty,
                        sensor_type: SensorType::Radar,
                        emitter_active: target.radar_active || target.jammer_active,
                        age: 0.0,
                        last_seen: sim.time,
                    };
                    accept_track(&mut sim.units[observer_index], track);
                }
            }
        }
    }

    fn accept_track(unit: &mut Unit, track: Track) {
        if let Some(existing) = unit.tracks.iter_mut().find(|t| t.id == track.id) {
            // Higher-quality refresh replaces the stale estimate.
            if track.quality > existing.quality || existing.age > 1.5 {
                *existing = track;
            }
            return;
        }
        unit.tracks.push(track);
    }

    fn rcs_range_factor(rcs_m2: f64) -> f64 {
        // JS rcsRangeFactor: a small or low-observable target is only seen
        // well inside the radar's nominal reach.
        if rcs_m2 <= 0.001 {
            0.35
        } else if rcs_m2 <= 0.01 {
            0.55
        } else if rcs_m2 <= 0.1 {
            0.72
        } else if rcs_m2 <= 1.0 {
            0.86
        } else {
            1.0
        }
    }

    fn radar_horizon(observer_alt_m: f64, target_alt_m: f64) -> f64 {
        // Geometric horizon with the 4/3-earth refraction factor.
        let eye = 2.5 * (observer_alt_m.max(1.0)).sqrt();
        let tgt = 2.5 * (target_alt_m.max(1.0)).sqrt();
        (eye + tgt) * NM
    }

    fn detection_chance(range: f64, effective: f64, rcs: f64) -> f64 {
        // JS radarDetectionChance: probability decays with range fraction.
        let base = 0.9 - 0.5 * (range / effective);
        let lob = if rcs < 0.01 { -0.15 } else { 0.0 };
        (base + lob).clamp(0.05, 0.95)
    }
}
