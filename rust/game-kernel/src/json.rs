//! Minimal JSON reader for the save-format subset the kernel consumes.
//!
//! The kernel stays dependency-free (no serde): this is a small recursive
//! descent reader over the exact document `serializeScenario` (JS) writes.
//! It parses: objects, arrays, strings (with escapes), numbers (f64), bools,
//! null. Enough for save files and unit specs; not a general JSON tool.

use crate::nn::Brain;
use crate::state::*;
use crate::rng::Rng;

pub struct Json<'a> {
    bytes: &'a [u8],
    pos: usize,
}

pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Num(v) => Some(*v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(items) => Some(items),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// UTF-8 sequence length from the lead byte (falls back to 1 for invalid
/// continuations, which then fail the utf8 check downstream).
fn utf8_len(lead: u8) -> usize {
    match lead {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1,
    }
}

impl<'a> Json<'a> {
    pub fn parse(text: &'a str) -> Option<Value> {
        let mut parser = Json { bytes: text.as_bytes(), pos: 0 };
        parser.skip_ws();
        let value = parser.value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return None;
        }
        Some(value)
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn value(&mut self) -> Option<Value> {
        match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => self.string().map(Value::Str),
            b't' => self.literal("true", Value::Bool(true)),
            b'f' => self.literal("false", Value::Bool(false)),
            b'n' => self.literal("null", Value::Null),
            _ => self.number(),
        }
    }

    fn literal(&mut self, word: &str, value: Value) -> Option<Value> {
        if self.bytes[self.pos..].starts_with(word.as_bytes()) {
            self.pos += word.len();
            Some(value)
        } else {
            None
        }
    }

    fn number(&mut self) -> Option<Value> {
        let start = self.pos;
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
        {
            self.pos += 1;
        }
        if start == self.pos {
            return None;
        }
        let text = std::str::from_utf8(&self.bytes[start..self.pos]).ok()?;
        text.parse::<f64>().ok().map(Value::Num)
    }

    fn string(&mut self) -> Option<String> {
        if self.peek()? != b'"' {
            return None;
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(byte) = self.peek() {
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let escape = self.peek()?;
                    self.pos += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.bytes.get(self.pos..self.pos + 4)?).ok()?;
                            let code = u32::from_str_radix(hex, 16).ok()?;
                            self.pos += 4;
                            out.push(char::from_u32(code)?);
                        }
                        _ => return None,
                    }
                }
                _ => {
                    // Copy the raw UTF-8 sequence (1-4 bytes) verbatim.
                    let len = utf8_len(byte);
                    let end = self.pos + len;
                    let slice = self.bytes.get(self.pos..end)?;
                    out.push_str(std::str::from_utf8(slice).ok()?);
                    self.pos = end;
                }
            }
        }
        None
    }

    fn array(&mut self) -> Option<Value> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek()? == b']' {
            self.pos += 1;
            return Some(Value::Arr(items));
        }
        loop {
            self.skip_ws();
            items.push(self.value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Some(Value::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn object(&mut self) -> Option<Value> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek()? == b'}' {
            self.pos += 1;
            return Some(Value::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            if self.peek()? != b':' {
                return None;
            }
            self.pos += 1;
            self.skip_ws();
            let value = self.value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Some(Value::Obj(entries));
                }
                _ => return None,
            }
        }
    }
}

/// Parse a scenario JSON document (the serializeScenario format) into a Sim.
/// Unknown fields are ignored; the kernel fills defaults for optional ones.
pub fn parse_scenario(text: &str) -> Option<Sim> {
    let root = Json::parse(text)?;
    let seed = root.get("seed")?.as_f64()? as u32;
    let rng_state = root.get("rngState").and_then(Value::as_f64).unwrap_or(seed as f64) as u32;
    let time = root.get("time").and_then(Value::as_f64).unwrap_or(0.0);
    let width_m = root.get("widthM").and_then(Value::as_f64).unwrap_or(200000000.0);
    let height_m = root.get("heightM").and_then(Value::as_f64).unwrap_or(100000000.0);
    let map_id = root.get("mapId").and_then(Value::as_str).unwrap_or("openSea").to_string();
    let mode = match root.get("mode").and_then(Value::as_str).unwrap_or("setup") {
        "running" => ScenarioMode::Running,
        "ended" => ScenarioMode::Ended,
        _ => ScenarioMode::Setup,
    };
    let paused = root.get("paused").and_then(Value::as_bool).unwrap_or(true);

    let mut sim = Sim::new(seed, &map_id, width_m, height_m);
    sim.rng = Rng::new(rng_state);
    sim.time = time;
    sim.mode = mode;
    sim.paused = paused;
    if let Some(ended) = root.get("ended").and_then(Value::as_str) {
        sim.ended = Some(ended.to_string());
    }

    // Units.
    if let Some(ships) = root.get("ships").and_then(Value::as_arr) {
        for ship in ships {
            if let Some(unit) = parse_unit(ship, seed) {
                sim.units.push(unit);
            }
        }
    }
    Some(sim)
}

fn parse_unit(ship: &Value, scenario_seed: u32) -> Option<Unit> {
    let id = ship.get("id")?.as_str()?.to_string();
    let side = match ship.get("side")?.as_str()? {
        "Blue" => Side::Blue,
        _ => Side::Red,
    };
    let hull = ship.get("hull").and_then(Value::as_str).unwrap_or("DDG").to_string();
    let class_name = ship
        .get("className")
        .and_then(Value::as_str)
        .unwrap_or("Unknown")
        .to_string();
    let domain = match ship.get("domain").and_then(Value::as_str).unwrap_or("sea") {
        "subsurface" => Domain::Subsurface,
        "ground" => Domain::Ground,
        "air" => Domain::Air,
        _ => Domain::Sea,
    };

    // Kinematics (ship catalog constants for DDG when the save omits them —
    // the full class table arrives with the ships.rs port).
    let cruise_speed = ship.get("cruiseSpeed").and_then(Value::as_f64).unwrap_or(16.0 * KNOT);
    let max_speed = ship.get("maxSpeed").and_then(Value::as_f64).unwrap_or(31.0 * KNOT);
    let accel = ship.get("accel").and_then(Value::as_f64).unwrap_or(0.12);
    let decel = ship.get("decel").and_then(Value::as_f64).unwrap_or(0.22);
    let turn_rate = ship.get("turnRate").and_then(Value::as_f64).unwrap_or(2.6 * std::f64::consts::PI / 180.0);
    let radar_range_m = ship.get("radarRangeM").and_then(Value::as_f64).unwrap_or(190.0 * NM);

    let loadout = ship
        .get("loadout")
        .and_then(Value::get_obj)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|(id, count)| count.as_f64().map(|c| (id.clone(), c as u32)))
                .collect::<Loadout>()
        })
        .unwrap_or_default();

    let alive = ship.get("alive").and_then(Value::as_bool).unwrap_or(true);
    let damage = ship.get("damage").and_then(Value::as_f64).unwrap_or(0.0);
    let x = ship.get("x").and_then(Value::as_f64).unwrap_or(0.0);
    let y = ship.get("y").and_then(Value::as_f64).unwrap_or(0.0);
    let heading = ship.get("heading").and_then(Value::as_f64).unwrap_or(if side == Side::Blue { std::f64::consts::PI } else { 0.0 });
    let speed = ship.get("speed").and_then(Value::as_f64).unwrap_or(0.0);
    let rcs = ship.get("rcsM2").and_then(Value::as_f64).unwrap_or(10000.0);
    let desired_speed = ship.get("desiredSpeed").and_then(Value::as_f64).unwrap_or(cruise_speed);

    let mut unit = Unit {
        brain: Brain::new(scenario_seed, &hull, &id),
        nn_outputs: [0.5; crate::nn::NN_OUTPUTS],
        comms_health: 1.0,
        id,
        name: format!("{} {}", side.as_str(), hull),
        side,
        hull,
        class_name,
        x,
        y,
        domain,
        is_fixed: ship.get("isFixed").and_then(Value::as_bool).unwrap_or(false),
        is_airfield: ship.get("isAirfield").and_then(Value::as_bool).unwrap_or(false),
        sorties_remaining: ship.get("sortiesRemaining").and_then(Value::as_f64).unwrap_or(24.0) as u32,
        heading,
        speed,
        desired_speed,
        commanded_heading: None,
        cruise_speed,
        max_speed,
        accel,
        decel,
        turn_rate,
        turn_rate_flank: turn_rate * 0.7,
        alive,
        damage,
        damage_resist: ship.get("damageResist").and_then(Value::as_f64).unwrap_or(2.0),
        damage_degrade: ship.get("damageDegrade").and_then(Value::as_f64).unwrap_or(0.3),
        subsystems: Subsystems::default(),
        loadout,
        doctrine: Doctrine::default(),
        tracks: Vec::new(),
        radar_range_m,
        radar_interval: ship.get("radarInterval").and_then(Value::as_f64).unwrap_or(4.0),
        radar_cooldown: 0.0,
        radar_active: ship.get("radarActive").and_then(Value::as_bool).unwrap_or(true),
        rcs_m2: rcs,
        altitude_m: ship.get("altitudeM").and_then(Value::as_f64).unwrap_or(0.0),
        depth_m: ship.get("depthM").and_then(Value::as_f64).unwrap_or(0.0),
        target_depth_m: ship.get("targetDepthM").and_then(Value::as_f64).unwrap_or(0.0),
        esm_range_m: ship.get("esmRangeM").and_then(Value::as_f64).unwrap_or(260.0 * NM),
        jammer_range_m: ship.get("jammerRangeM").and_then(Value::as_f64).unwrap_or(90.0 * NM),
        jammer_strength: ship.get("jammerStrength").and_then(Value::as_f64).unwrap_or(0.48),
        jammer_active: ship.get("jammerActive").and_then(Value::as_bool).unwrap_or(false),
        radar_decoys: ship.get("radarDecoys").and_then(Value::as_f64).unwrap_or(8.0) as u32,
        next_decision: 0.0,
    };
    // Restore tracks.
    if let Some(tracks) = ship.get("tracks").and_then(Value::as_arr) {
        for entry in tracks {
            if let Some(track) = parse_track(entry) {
                unit.tracks.push(track);
            }
        }
    }
    Some(unit)
}

fn parse_track(entry: &Value) -> Option<Track> {
    // Tracks serialize as [id, side, classification, x, y, vx, vy, quality,
    // uncertainty, sensor, age, lastSeen] arrays or objects; the object form
    // is the internal one the JS debugger writes.
    let id = entry.get("id")?.as_str()?.to_string();
    let side = match entry.get("side")?.as_str()? {
        "Blue" => Side::Blue,
        _ => Side::Red,
    };
    let domain = match entry.get("domain").and_then(Value::as_str).unwrap_or("sea") {
        "subsurface" => Domain::Subsurface,
        "ground" => Domain::Ground,
        "air" => Domain::Air,
        _ => Domain::Sea,
    };
    Some(Track {
        id,
        side,
        domain,
        classification: entry.get("classification").and_then(Value::as_str).unwrap_or("unknown").to_string(),
        x: entry.get("x")?.as_f64()?,
        y: entry.get("y")?.as_f64()?,
        vx: entry.get("vx").and_then(Value::as_f64).unwrap_or(0.0),
        vy: entry.get("vy").and_then(Value::as_f64).unwrap_or(0.0),
        quality: entry.get("quality").and_then(Value::as_f64).unwrap_or(0.5),
        uncertainty: entry.get("uncertainty").and_then(Value::as_f64).unwrap_or(100.0),
        sensor_type: match entry.get("sensorType").and_then(Value::as_str).unwrap_or("radar") {
            "sonar" => SensorType::Sonar,
            "esm" => SensorType::Esm,
            _ => SensorType::Radar,
        },
        emitter_active: entry.get("emitterActive").and_then(Value::as_bool).unwrap_or(false),
        age: entry.get("age").and_then(Value::as_f64).unwrap_or(0.0),
        last_seen: entry.get("lastSeen").and_then(Value::as_f64).unwrap_or(0.0),
    })
}

impl Value {
    /// Object entries accessor (helper for the loadout map).
    fn get_obj(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Obj(entries) => Some(entries),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_json() {
        let doc = r#"{"a": 1.5, "b": [true, null, "x"], "c": {"d": -2e-3}}"#;
        let v = Json::parse(doc).unwrap();
        assert_eq!(v.get("a").unwrap().as_f64().unwrap(), 1.5);
        assert_eq!(v.get("b").unwrap().as_arr().unwrap().len(), 3);
        assert_eq!(v.get("c").unwrap().get("d").unwrap().as_f64().unwrap(), -0.002);
    }

    #[test]
    fn parses_unicode_escapes() {
        let v = Json::parse(r#"{"k": "战斧 \u00e9"}"#).unwrap();
        assert_eq!(v.get("k").unwrap().as_str().unwrap(), "战斧 \u{e9}");
    }

    #[test]
    fn scenario_roundtrip_minimal() {
        let doc = r#"{
            "version": 2, "seed": 7, "rngState": 7, "time": 0,
            "widthM": 200000000, "heightM": 100000000, "mapId": "openSea",
            "mode": "running", "paused": false, "ended": null,
            "ships": [
                {"id": "DDG-3", "side": "Blue", "hull": "DDG", "x": -1e6, "y": 0, "heading": 3.14159, "speed": 0, "alive": true, "loadout": {"SM-6": 12}},
                {"id": "DDG-4", "side": "Red", "hull": "DDG", "x": 1e6, "y": 0, "heading": 0, "speed": 0, "alive": true, "loadout": {}}
            ]
        }"#;
        let sim = parse_scenario(doc).unwrap();
        assert_eq!(sim.units.len(), 2);
        assert_eq!(sim.units[0].side, Side::Blue);
        assert_eq!(sim.units[0].loadout.len(), 1);
        assert_eq!(sim.units[0].loadout[0].0, "SM-6");
        assert_eq!(sim.units[0].loadout[0].1, 12);
        assert_eq!(sim.mode, ScenarioMode::Running);
    }
}
