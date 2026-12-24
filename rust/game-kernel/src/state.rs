//! Game state — units, missiles, the world and scenario lifecycle.
//!
//! The field set mirrors the JS runtime objects (src/sim/scenario.js
//! `createScenario`/`placeShip`, combat.js `launchMissile`) so the kernel can
//! round-trip the same save JSON the JS engine writes. The JS side ships a
//! plain-JSON snapshot across the FFI boundary; the kernel owns the state
//! thereafter.

use crate::nn::Brain;
use crate::rng::Rng;

pub const NM: f64 = 1852.0;
pub const KNOT: f64 = 0.514444;
/// SHIP_SPEED_MULTIPLIER is 1 in JS — kept as a constant for parity audits.
pub const SHIP_SPEED_MULTIPLIER: f64 = 1.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Blue,
    Red,
}

impl Side {
    pub fn other(self) -> Side {
        match self {
            Side::Blue => Side::Red,
            Side::Red => Side::Blue,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Side::Blue => "Blue",
            Side::Red => "Red",
        }
    }
}

impl std::fmt::Display for Side {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScenarioMode {
    Setup,
    Running,
    Ended,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Sea,
    Subsurface,
    Ground,
    Air,
}

/// Doctrine block (the fixed defaults every unit starts with —
/// doctrine tuning is a UI/工坊 concern and arrives via command messages).
#[derive(Clone)]
pub struct Doctrine {
    pub aggression: f64,
    pub standoff_nm: f64,
    pub defensive_range_nm: f64,
    pub conserve_weapons: f64,
}

impl Default for Doctrine {
    fn default() -> Self {
        Doctrine {
            aggression: 0.65,
            standoff_nm: 70.0,
            defensive_range_nm: 22.0,
            conserve_weapons: 0.25,
        }
    }
}

/// One weapon slot in a unit's magazine: `(missile_id, count)`.
pub type Loadout = Vec<(String, u32)>;

/// Subsystem health fractions (all 1.0 when undamaged).
#[derive(Clone)]
pub struct Subsystems {
    pub radar: f64,
    pub vls: f64,
    pub propulsion: f64,
    pub fire_control: f64,
    pub ciws: f64,
    pub cic: f64,
    pub sonar: f64,
    pub electronic_warfare: f64,
}

impl Default for Subsystems {
    fn default() -> Self {
        Subsystems {
            radar: 1.0,
            vls: 1.0,
            propulsion: 1.0,
            fire_control: 1.0,
            ciws: 1.0,
            cic: 1.0,
            sonar: 1.0,
            electronic_warfare: 1.0,
        }
    }
}

/// A sensor track one unit holds on one contact.
#[derive(Clone)]
pub struct Track {
    pub id: String,
    pub side: Side,
    pub domain: Domain,
    pub classification: String,
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub quality: f64,
    pub uncertainty: f64,
    pub sensor_type: SensorType,
    pub emitter_active: bool,
    pub age: f64,
    pub last_seen: f64,
}

#[derive(Clone, Copy, PartialEq)]
pub enum SensorType {
    Radar,
    Sonar,
    Esm,
}

/// The per-unit unit record. Field names follow the JS runtime shape; the
/// neural brain and the comms link health live here too (one brain per unit,
/// connected through the comms web).
pub struct Unit {
    pub id: String,
    pub name: String,
    pub side: Side,
    pub hull: String,
    pub class_name: String,
    pub x: f64,
    pub y: f64,
    pub domain: Domain,
    pub is_fixed: bool,
    pub is_airfield: bool,
    pub sorties_remaining: u32,

    // Kinematics.
    pub heading: f64,
    pub speed: f64,
    pub desired_speed: f64,
    /// The brain's commanded course this decision tick (None = hold).
    pub commanded_heading: Option<f64>,
    pub cruise_speed: f64,
    pub max_speed: f64,
    pub accel: f64,
    pub decel: f64,
    pub turn_rate: f64,
    pub turn_rate_flank: f64,

    // Combat state.
    pub alive: bool,
    pub damage: f64,
    pub damage_resist: f64,
    pub damage_degrade: f64,
    pub subsystems: Subsystems,
    pub loadout: Loadout,
    pub doctrine: Doctrine,
    pub tracks: Vec<Track>,

    // Sensors.
    pub radar_range_m: f64,
    pub radar_interval: f64,
    pub radar_cooldown: f64,
    pub radar_active: bool,
    pub rcs_m2: f64,
    pub altitude_m: f64,
    pub depth_m: f64,
    pub target_depth_m: f64,

    // Electronic warfare.
    pub esm_range_m: f64,
    pub jammer_range_m: f64,
    pub jammer_strength: f64,
    pub jammer_active: bool,
    pub radar_decoys: u32,

    // Comms web + neural brain.
    pub comms_health: f64,
    pub brain: Brain,
    pub nn_outputs: [f64; crate::nn::NN_OUTPUTS],

    // Decision cadence.
    pub next_decision: f64,
}

pub struct Missile {
    pub id: String,
    pub side: Side,
    pub launcher_id: String,
    pub target_id: String,
    pub missile_id: String,
    pub launch_role: LaunchRole,
    pub x: f64,
    pub y: f64,
    pub heading: f64,
    pub speed: f64,
    /// Launch reference speed for the drag model (launch_speed_mps in JS).
    pub launch_speed_mps: f64,
    pub max_range_m: f64,
    pub flown_m: f64,
    pub altitude_m: f64,
    pub terminal: bool,
    pub alive: bool,
    pub medium: Medium,
    pub depth_m: f64,
    /// Current seeker aimpoint (JS aimX/aimY).
    pub aim_x: f64,
    pub aim_y: f64,
    /// Line-of-sight angle and its rate (proportional-navigation states).
    pub los_angle: f64,
    pub los_rate: f64,
    pub sea_skimming: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub enum LaunchRole {
    AntiAir,
    AntiShip,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Medium {
    Air,
    Underwater,
    UnderwaterToAir,
}

/// One entry in the event log (t, side, text) — kept as-is for the AAR.
pub struct Event {
    pub t: f64,
    pub side: Side,
    pub text: String,
}

/// The scenario: world, forces, RNG and clock.
pub struct Sim {
    pub time: f64,
    pub seed: u32,
    pub rng: Rng,
    pub width_m: f64,
    pub height_m: f64,
    pub map_id: String,
    pub mode: ScenarioMode,
    pub paused: bool,
    pub units: Vec<Unit>,
    pub missiles: Vec<Missile>,
    pub events: Vec<Event>,
    /// The side that won, if the battle ended (None until then).
    pub ended: Option<String>,
}

impl Sim {
    pub fn new(seed: u32, map_id: &str, width_m: f64, height_m: f64) -> Sim {
        Sim {
            time: 0.0,
            seed,
            rng: Rng::new(seed),
            width_m,
            height_m,
            map_id: map_id.to_string(),
            mode: ScenarioMode::Setup,
            paused: true,
            units: Vec::new(),
            missiles: Vec::new(),
            events: Vec::new(),
            ended: None,
        }
    }
}
