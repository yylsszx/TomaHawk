// Core units, enumerations, and presentation constants shared across the
// simulation. No dependencies — this is the lowest layer of the sim.

export const NM = 1852;
export const KNOT = 0.514444;
// Ship movement now runs at true real-world speed (1x). Time compression for
// playability is handled by the sim-rate control in the UI, not by inflating
// the platform's physical speed. Kept exported so saved scenarios and external
// tooling that reference the constant continue to resolve.
// 1.5: surface/subsurface forces steam half again as fast so a contested
// theater actually closes — at 1.0 a 70 NM standoff gap at 24 kt took ~3
// sim-hours of watching nothing happen. Deterministic (a constant, applied
// at makeShip), and missile/aircraft performance is untouched.
export const SHIP_SPEED_MULTIPLIER = 1.5;
export const SIDE = Object.freeze({ BLUE: "Blue", RED: "Red", GREEN: "Green" });

// All factions in deployment order. The simulation is side-count agnostic —
// hostility is `side !== own`, sharing is per-side — so a third (or nth)
// faction works wherever this list replaces the old Blue/Red pairs. Blue/Red
// behaviour is unchanged (same order, same values first).
export const ALL_SIDES = Object.freeze([SIDE.BLUE, SIDE.RED, SIDE.GREEN]);

// Deterministic fallback bearings when a side has no enemy centroid to read:
// Blue steams east (0), Red west (PI) — unchanged — and Green north (PI/2).
// Used by patrol/retreat fallbacks and sector assignment.
export const SIDE_BEARING = Object.freeze({
  [SIDE.BLUE]: 0,
  [SIDE.RED]: Math.PI,
  [SIDE.GREEN]: Math.PI / 2
});
export const SIDE_RETREAT_BEARING = Object.freeze({
  [SIDE.BLUE]: Math.PI,
  [SIDE.RED]: 0,
  [SIDE.GREEN]: -Math.PI / 2
});

// Rules of engagement weapon-control states (AEGIS-style).
export const WEAPON_STATE = Object.freeze({ FREE: "free", TIGHT: "tight", HOLD: "hold" });
// Fleet command roles assigned dynamically each planning cycle.
export const FLEET_ROLE = Object.freeze({ OTC: "OTC", AAWC: "AAWC", UNIT: "UNIT" });
export const SCENARIO_MODE = Object.freeze({ SETUP: "setup", RUNNING: "running", ENDED: "ended" });
export const VISUAL_CONFIG = Object.freeze({
  missileMinPx: 1.5,
  missileMaxPx: 6.5,
  missileLabelPx: 6,
  shipLabelPx: 9,
  rangeLabelPx: 8,
  uiBasePx: 8,
  logPx: 7
});
