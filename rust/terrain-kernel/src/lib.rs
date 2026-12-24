//! Terrain geometry kernel for Tomahawk — a bit-identical Rust port of the
//! JavaScript implementation in `src/world/terrain.js`.
//!
//! ## Why this exists
//! The terrain queries (point-in-water, land collision along a segment) sit on
//! the hot path of every movement tick and every route replan on the East
//! China Sea map. This crate compiles the exact same algorithms to WebAssembly
//! for a large speed-up, while preserving the simulation's determinism
//! invariant: every exported query returns *bit-identical* results to the JS
//! implementation for the same inputs.
//!
//! ## How bit-identity is guaranteed
//! - Only IEEE-754 operations that are exactly defined in both languages are
//!   used (`+ - * /`, `sqrt`, `abs`, `floor`, `ceil`, comparisons). No fused
//!   multiply-add, no fast-math, no reassociation (wasm codegen does not
//!   contract by default; verified by the differential test in
//!   `tests/terrain-wasm.test.mjs`).
//! - `Math.hypot` is replicated with the exact scaled algorithm V8 implements
//!   (`w * sqrt(1 + (z/w)^2)`, empirically confirmed bit-identical on millions
//!   of random samples) rather than Rust's `f64::hypot`, which is not required
//!   to match V8.
//! - The eight water-sample angles' `cos`/`sin` unit vectors are *passed in
//!   from JS* (computed once with `Math.cos`/`Math.sin`) instead of being
//!   recomputed here, so no transcendental function is ever evaluated in Rust.
//! - Every control-flow short-circuit (early returns, offset loop order,
//!   sampling order, cache checks before land checks) mirrors the JS source
//!   statement-for-statement. Grid-cell iteration order is reproduced exactly
//!   (outer x, inner y, bucket push order), even though all outputs are
//!   order-insensitive (booleans, min-fractions), so both are safe.
//!
//! ## ABI
//! Flat `f64` input arrays are written by the JS glue into linear memory
//! through `terrain_alloc` (a bump arena of `f64` units; one allocation per
//! index build, so the arena never moves while JS holds a view). `terrain_init`
//! returns a handle (index into a registry); all queries take the handle.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

const TERRAIN_GRID_CELL_M: f64 = 44448.0; // 24 * 1852 — land-ring spatial cell size
const WATER_MASK_CELL_M: f64 = 926.0; // 0.5 * 1852 — safe-water mask cell size
const WATER_MASK_CAP: usize = 20000;
const WATER_SAMPLE_COUNT: usize = 8;
const SHORT_SEGMENT_SAMPLES: usize = 8;

// A tiny multiply-mix hasher: the grid and mask keys are two/three small i32s,
// and SipHash (the default) costs real time on a ~200k-insert index build and
// on every mask lookup. Only exact-key LOOKUPS ever run against these maps —
// iteration order is never relied upon — so any collision-safe hash preserves
// results. This keeps the crate dependency-free.
#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // fmix64 finalizer (MurmurHash3) for avalanching the mixed state.
        let mut z = self.0.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = self.0.wrapping_mul(31).wrapping_add(byte as u64);
        }
    }
    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.0 = self.0.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(value as u32 as u64);
    }
    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.0 = self.0.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(value as u64);
    }
    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = self.0.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(value);
    }
    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

type FastBuild = BuildHasherDefault<FastHasher>;
type FastMap<K, V> = HashMap<K, V, FastBuild>;

#[derive(Clone, Copy)]
struct Bounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

struct RingEntry {
    /// Flat polygon coordinates `[x0, y0, x1, y1, ...]`.
    coords: Vec<f64>,
    bbox: Bounds,
}

struct EdgeEntry {
    sx: f64,
    sy: f64,
    ex: f64,
    ey: f64,
    bbox: Bounds,
}

type MaskKey = (i32, i32, i32);

struct TerrainIndex {
    ring_entries: Vec<RingEntry>,
    water_ring_entries: Vec<RingEntry>,
    /// land-ring spatial cells: grid key -> ring entry ids in push order.
    cells: FastMap<(i32, i32), Vec<u32>>,
    /// land-ring edges, in source order.
    edge_entries: Vec<EdgeEntry>,
    edge_cells: FastMap<(i32, i32), Vec<u32>>,
    ring_query_marks: Vec<u32>,
    edge_query_marks: Vec<u32>,
    query_stamp: u32,
    safe_water_mask: FastMap<MaskKey, bool>,
    /// Insertion order of the mask keys (JS `Map` evicts the oldest first).
    mask_order: VecDeque<MaskKey>,
    /// cos/sin unit vectors of the water-sample angles, passed from JS.
    sample_cos: [f64; WATER_SAMPLE_COUNT],
    sample_sin: [f64; WATER_SAMPLE_COUNT],
    /// Reused id scratch so range queries stop allocating per call.
    scratch_ids: Vec<u32>,
}

// --- pure geometry helpers ----------------------------------------------------

/// JS `Math.hypot(x, y)` as implemented by V8 (scaled algorithm). Do not
/// replace with `f64::hypot`.
fn js_hypot(x: f64, y: f64) -> f64 {
    let ax = x.abs();
    let ay = y.abs();
    let (w, z) = if ax > ay { (ax, ay) } else { (ay, ax) };
    if w == 0.0 {
        return 0.0;
    }
    let t = z / w;
    w * (1.0 + t * t).sqrt()
}

fn grid_coordinate(value: f64) -> i32 {
    (value / TERRAIN_GRID_CELL_M).floor() as i32
}

fn bounds_overlap(a: &Bounds, b: &Bounds) -> bool {
    a.max_x >= b.min_x && a.min_x <= b.max_x && a.max_y >= b.min_y && a.min_y <= b.max_y
}

/// Ray-cast point-in-polygon, statement-identical to the JS `pointInRing`.
fn point_in_ring(x: f64, y: f64, entry: &RingEntry) -> bool {
    let bbox = &entry.bbox;
    if x < bbox.min_x || x > bbox.max_x || y < bbox.min_y || y > bbox.max_y {
        return false;
    }
    let n = entry.coords.len() / 2;
    let mut inside = false;
    let mut j = n.wrapping_sub(1); // j starts at the last vertex
    for i in 0..n {
        let ax = entry.coords[2 * i];
        let ay = entry.coords[2 * i + 1];
        let bx = entry.coords[2 * j];
        let by = entry.coords[2 * j + 1];
        // JS: (ay > y) !== (by > y) && x < ((bx-ax)*(y-ay))/(by-ay) + ax
        // The && short-circuit keeps the division from evaluating when the
        // first comparison is false, exactly like JS.
        let crosses = (ay > y) != (by > y) && x < ((bx - ax) * (y - ay)) / (by - ay) + ax;
        if crosses {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Statement-identical to JS `segmentIntersectionFraction`.
fn segment_intersection_fraction(px: f64, py: f64, qx: f64, qy: f64, edge: &EdgeEntry) -> f64 {
    let rx = qx - px;
    let ry = qy - py;
    let sx = edge.ex - edge.sx;
    let sy = edge.ey - edge.sy;
    let denominator = rx * sy - ry * sx;
    if denominator.abs() < 1e-9 {
        return f64::INFINITY;
    }
    let qpx = edge.sx - px;
    let qpy = edge.sy - py;
    let t = (qpx * sy - qpy * sx) / denominator;
    let u = (qpx * ry - qpy * rx) / denominator;
    if t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0 {
        t
    } else {
        f64::INFINITY
    }
}

fn ring_bounds(coords: &[f64]) -> Bounds {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut i = 0;
    while i + 1 < coords.len() {
        let x = coords[i];
        let y = coords[i + 1];
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
        i += 2;
    }
    Bounds { min_x, max_x, min_y, max_y }
}

// --- index construction -------------------------------------------------------

fn build_spatial_cells(bboxes: &[Bounds]) -> FastMap<(i32, i32), Vec<u32>> {
    let mut cells: FastMap<(i32, i32), Vec<u32>> = FastMap::default();
    for (entry_index, bbox) in bboxes.iter().enumerate() {
        let x0 = grid_coordinate(bbox.min_x);
        let x1 = grid_coordinate(bbox.max_x);
        let y0 = grid_coordinate(bbox.min_y);
        let y1 = grid_coordinate(bbox.max_y);
        for x in x0..=x1 {
            for y in y0..=y1 {
                cells.entry((x, y)).or_insert_with(Vec::new).push(entry_index as u32);
            }
        }
    }
    cells
}

fn build_edge_entries(ring_entries: &[RingEntry]) -> Vec<EdgeEntry> {
    let mut edges = Vec::new();
    for entry in ring_entries {
        let n = entry.coords.len() / 2;
        let mut j = n.wrapping_sub(1);
        for i in 0..n {
            let ex = entry.coords[2 * i];
            let ey = entry.coords[2 * i + 1];
            let sx = entry.coords[2 * j];
            let sy = entry.coords[2 * j + 1];
            edges.push(EdgeEntry {
                sx,
                sy,
                ex,
                ey,
                bbox: Bounds {
                    min_x: sx.min(ex),
                    max_x: sx.max(ex),
                    min_y: sy.min(ey),
                    max_y: sy.max(ey),
                },
            });
            j = i;
        }
    }
    edges
}

/// Collect candidate ids from the spatial cells overlapping `bounds`, in the
/// JS iteration order (outer x, inner y, bucket push order, stamp dedup).
/// `marks` must be as long as the entry set the cells were built over.
fn collect_ids(
    cells: &FastMap<(i32, i32), Vec<u32>>,
    marks: &mut [u32],
    stamp: u32,
    bounds: &Bounds,
    ids: &mut Vec<u32>,
) {
    ids.clear();
    let x0 = grid_coordinate(bounds.min_x);
    let x1 = grid_coordinate(bounds.max_x);
    let y0 = grid_coordinate(bounds.min_y);
    let y1 = grid_coordinate(bounds.max_y);
    for x in x0..=x1 {
        for y in y0..=y1 {
            if let Some(bucket) = cells.get(&(x, y)) {
                for &id in bucket {
                    if marks[id as usize] == stamp {
                        continue;
                    }
                    marks[id as usize] = stamp;
                    ids.push(id);
                }
            }
        }
    }
}

impl TerrainIndex {
    /// Advance the shared query stamp, resetting both mark arrays on wrap —
    /// exactly the JS bookkeeping in `indexedEntriesInBounds`.
    fn advance_stamp(&mut self) -> u32 {
        self.query_stamp = self.query_stamp.wrapping_add(1);
        if self.query_stamp == 0 {
            self.ring_query_marks.iter_mut().for_each(|m| *m = 0);
            self.edge_query_marks.iter_mut().for_each(|m| *m = 0);
            self.query_stamp = 1;
        }
        self.query_stamp
    }

    /// Ring entries whose bbox overlaps `bounds` (land rings). JS
    /// `entriesInBounds`/`indexedEntriesInBounds` over `cells`.
    fn ring_ids_in_bounds(&mut self, bounds: &Bounds) -> Vec<u32> {
        let stamp = self.advance_stamp();
        let cells = std::mem::take(&mut self.cells);
        let mut marks = std::mem::take(&mut self.ring_query_marks);
        let mut ids = std::mem::take(&mut self.scratch_ids);
        collect_ids(&cells, &mut marks, stamp, bounds, &mut ids);
        self.cells = cells;
        self.ring_query_marks = marks;
        ids.retain(|&id| bounds_overlap(&self.ring_entries[id as usize].bbox, bounds));
        let out = std::mem::take(&mut ids);
        self.scratch_ids = ids;
        out
    }

    /// Edge entries whose bbox overlaps `bounds` (land ring edges). JS
    /// `indexedEntriesInBounds` over `edgeEntries`/`edgeCells`.
    fn edge_ids_in_bounds(&mut self, bounds: &Bounds) -> Vec<u32> {
        let stamp = self.advance_stamp();
        let cells = std::mem::take(&mut self.edge_cells);
        let mut marks = std::mem::take(&mut self.edge_query_marks);
        let mut ids = std::mem::take(&mut self.scratch_ids);
        collect_ids(&cells, &mut marks, stamp, bounds, &mut ids);
        self.edge_cells = cells;
        self.edge_query_marks = marks;
        ids.retain(|&id| bounds_overlap(&self.edge_entries[id as usize].bbox, bounds));
        let out = std::mem::take(&mut ids);
        self.scratch_ids = ids;
        out
    }

    fn point_in_water_ring(&self, x: f64, y: f64) -> bool {
        for entry in &self.water_ring_entries {
            if point_in_ring(x, y, entry) {
                return true;
            }
        }
        false
    }

    fn is_land_point(&self, x: f64, y: f64) -> bool {
        // Water rings take priority: a point inside a water ring is never land.
        if self.point_in_water_ring(x, y) {
            return false;
        }
        let key = (grid_coordinate(x), grid_coordinate(y));
        if let Some(bucket) = self.cells.get(&key) {
            for &id in bucket {
                if point_in_ring(x, y, &self.ring_entries[id as usize]) {
                    return true;
                }
            }
        }
        false
    }

    fn water_mask_cell_is_clear(&mut self, x: f64, y: f64, clearance: f64) -> bool {
        let cell_x = (x / WATER_MASK_CELL_M).floor() as i32;
        let cell_y = (y / WATER_MASK_CELL_M).floor() as i32;
        let clearance_key = 0.0f64.max(clearance).ceil() as i32;
        let key: MaskKey = (cell_x, cell_y, clearance_key);
        if let Some(&clear) = self.safe_water_mask.get(&key) {
            return clear;
        }
        let bounds = Bounds {
            min_x: cell_x as f64 * WATER_MASK_CELL_M - clearance_key as f64,
            max_x: (cell_x + 1) as f64 * WATER_MASK_CELL_M + clearance_key as f64,
            min_y: cell_y as f64 * WATER_MASK_CELL_M - clearance_key as f64,
            max_y: (cell_y + 1) as f64 * WATER_MASK_CELL_M + clearance_key as f64,
        };
        let clear = self.ring_ids_in_bounds(&bounds).is_empty();
        // Bound the mask exactly like the JS version: evict the oldest entry
        // at the cap so a long coastal run cannot grow it without limit.
        if self.safe_water_mask.len() >= WATER_MASK_CAP {
            if let Some(oldest) = self.mask_order.pop_front() {
                self.safe_water_mask.remove(&oldest);
            }
        }
        self.safe_water_mask.insert(key, clear);
        self.mask_order.push_back(key);
        clear
    }

    fn is_water_point(&mut self, x: f64, y: f64, clearance: f64) -> bool {
        if self.water_mask_cell_is_clear(x, y, clearance) {
            return true;
        }
        if self.is_land_point(x, y) {
            return false;
        }
        if !(clearance > 0.0) {
            return true;
        }
        for k in 0..WATER_SAMPLE_COUNT {
            let sample_x = x + self.sample_cos[k] * clearance;
            let sample_y = y + self.sample_sin[k] * clearance;
            if self.is_land_point(sample_x, sample_y) {
                return false;
            }
        }
        true
    }

    /// Returns the first-collision fraction, or -1.0 when the segment stays in
    /// water. Mirrors JS `terrainCollision` statement-for-statement.
    fn terrain_collision(&mut self, sx: f64, sy: f64, ex: f64, ey: f64, clearance: f64) -> f64 {
        if self.ring_entries.is_empty() {
            return -1.0;
        }
        // pointClear(p, clr) in JS is a closure over the index: water ring OR
        // safe-water mask; the || short-circuit is preserved.
        let point_clear = |index: &mut TerrainIndex, px: f64, py: f64, clr: f64| -> bool {
            index.point_in_water_ring(px, py) || index.water_mask_cell_is_clear(px, py, clr)
        };
        let dx = ex - sx;
        let dy = ey - sy;
        let segment_length = js_hypot(dx, dy);
        if segment_length <= WATER_MASK_CELL_M {
            let mut short_segment_blocked = false;
            for sample in 0..=SHORT_SEGMENT_SAMPLES {
                let fraction = sample as f64 / SHORT_SEGMENT_SAMPLES as f64;
                let px = sx + dx * fraction;
                let py = sy + dy * fraction;
                if point_clear(self, px, py, clearance) && self.is_water_point(px, py, clearance) {
                    continue;
                }
                short_segment_blocked = true;
                break;
            }
            if !short_segment_blocked {
                return -1.0;
            }
        }
        let bounds = Bounds {
            min_x: sx.min(ex) - clearance,
            max_x: sx.max(ex) + clearance,
            min_y: sy.min(ey) - clearance,
            max_y: sy.max(ey) + clearance,
        };
        let candidates = self.ring_ids_in_bounds(&bounds);
        let edge_candidates = self.edge_ids_in_bounds(&bounds);
        let use_offsets = clearance > 0.0;
        let offset_count = if use_offsets { 1 + WATER_SAMPLE_COUNT } else { 1 };
        let mut first = f64::INFINITY;
        for k in 0..offset_count {
            let (off_x, off_y) = if k == 0 {
                (0.0, 0.0)
            } else {
                (
                    self.sample_cos[k - 1] * clearance,
                    self.sample_sin[k - 1] * clearance,
                )
            };
            let shifted_sx = sx + off_x;
            let shifted_sy = sy + off_y;
            let shifted_ex = ex + off_x;
            let shifted_ey = ey + off_y;
            if !point_clear(self, shifted_sx, shifted_sy, 0.0) {
                for &id in &candidates {
                    if point_in_ring(shifted_sx, shifted_sy, &self.ring_entries[id as usize]) {
                        // JS returns { fraction: 0, ring } here; only the
                        // fraction is ever consumed.
                        return 0.0;
                    }
                }
            }
            for &id in &edge_candidates {
                let fraction = segment_intersection_fraction(
                    shifted_sx,
                    shifted_sy,
                    shifted_ex,
                    shifted_ey,
                    &self.edge_entries[id as usize],
                );
                if fraction < first {
                    first = fraction;
                }
            }
        }
        if first.is_finite() {
            first
        } else {
            -1.0
        }
    }
}

// --- registry & FFI -----------------------------------------------------------

// The JS host is single-threaded and drives this module synchronously, so
// thread-local storage is a sound and simple registry.
thread_local! {
    static REGISTRY: RefCell<Vec<TerrainIndex>> = RefCell::new(Vec::new());
    static ARENA: RefCell<Vec<f64>> = RefCell::new(Vec::new());
}

/// Bump-allocate `values` f64 slots in linear memory and return the byte
/// address. One allocation per index build (the JS glue writes all input
/// sections into a single allocation), so the arena never reallocates while JS
/// holds a view into it. The returned address is the arena's *current* data
/// pointer plus the new section's offset — not an offset from linear-memory
/// zero, since the Vec's backing storage is heap-allocated inside linear
/// memory and may live anywhere in it.
#[no_mangle]
pub extern "C" fn terrain_alloc(values: i32) -> i32 {
    let n = values.max(0) as usize;
    ARENA.with(|arena| {
        let mut arena = arena.borrow_mut();
        let offset = arena.len();
        arena.resize(offset + n, 0.0);
        (arena.as_ptr() as usize + offset * 8) as i32
    })
}

/// Build a terrain index from flat input arrays previously written into the
/// arena and return its handle.
///
/// All pointers are byte offsets into linear memory; all arrays are `f64`
/// (ring vertex counts travel as exact small integers in f64 form). The
/// water-sample angle unit vectors come from JS so no trigonometry is
/// evaluated here.
#[no_mangle]
pub unsafe extern "C" fn terrain_init(
    land_ptr: i32,
    land_len: i32,
    land_counts_ptr: i32,
    land_rings: i32,
    water_ptr: i32,
    water_len: i32,
    water_counts_ptr: i32,
    water_rings: i32,
    cos_ptr: i32,
    sin_ptr: i32,
) -> i32 {
    let land = std::slice::from_raw_parts(land_ptr as *const f64, land_len.max(0) as usize);
    let water = std::slice::from_raw_parts(water_ptr as *const f64, water_len.max(0) as usize);
    let land_counts =
        std::slice::from_raw_parts(land_counts_ptr as *const f64, land_rings.max(0) as usize);
    let water_counts =
        std::slice::from_raw_parts(water_counts_ptr as *const f64, water_rings.max(0) as usize);
    let cos = std::slice::from_raw_parts(cos_ptr as *const f64, WATER_SAMPLE_COUNT);
    let sin = std::slice::from_raw_parts(sin_ptr as *const f64, WATER_SAMPLE_COUNT);

    let split_rings = |flat: &[f64], counts: &[f64]| -> Vec<RingEntry> {
        let mut entries = Vec::with_capacity(counts.len());
        let mut offset = 0usize;
        for &count in counts {
            let n = (count as i64).max(0) as usize;
            let end = (offset + 2 * n).min(flat.len());
            let coords = flat[offset..end].to_vec();
            entries.push(RingEntry { bbox: ring_bounds(&coords), coords });
            offset = end;
        }
        entries
    };

    let ring_entries = split_rings(land, land_counts);
    let water_ring_entries = split_rings(water, water_counts);

    let cells = build_spatial_cells(&ring_entries.iter().map(|e| e.bbox).collect::<Vec<_>>());
    let edge_entries = build_edge_entries(&ring_entries);
    let edge_cells = build_spatial_cells(&edge_entries.iter().map(|e| e.bbox).collect::<Vec<_>>());

    let index = TerrainIndex {
        ring_query_marks: vec![0u32; ring_entries.len()],
        edge_query_marks: vec![0u32; edge_entries.len()],
        ring_entries,
        water_ring_entries,
        cells,
        edge_entries,
        edge_cells,
        query_stamp: 0,
        safe_water_mask: FastMap::default(),
        scratch_ids: Vec::new(),
        mask_order: VecDeque::new(),
        sample_cos: [
            cos[0], cos[1], cos[2], cos[3], cos[4], cos[5], cos[6], cos[7],
        ],
        sample_sin: [
            sin[0], sin[1], sin[2], sin[3], sin[4], sin[5], sin[6], sin[7],
        ],
    };

    REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        registry.push(index);
        (registry.len() - 1) as i32
    })
}

#[no_mangle]
pub extern "C" fn terrain_is_water(handle: i32, x: f64, y: f64, clearance: f64) -> i32 {
    REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        let index = &mut registry[handle as usize];
        if index.is_water_point(x, y, clearance) {
            1
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "C" fn terrain_is_land(handle: i32, x: f64, y: f64) -> i32 {
    REGISTRY.with(|registry| {
        if registry.borrow()[handle as usize].is_land_point(x, y) {
            1
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "C" fn terrain_collision(
    handle: i32,
    sx: f64,
    sy: f64,
    ex: f64,
    ey: f64,
    clearance: f64,
) -> f64 {
    REGISTRY.with(|registry| {
        let mut registry = registry.borrow_mut();
        let index = &mut registry[handle as usize];
        index.terrain_collision(sx, sy, ex, ey, clearance)
    })
}
