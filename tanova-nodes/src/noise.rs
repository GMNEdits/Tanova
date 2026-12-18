//! Deterministic procedural noise with standalone and inline plate modes.
//!
//! Standalone evaluation emits noise at the requested format. When a plate is
//! wired to port 0 the node inherits that plate's format and bounds, preserves
//! non-RGBA AOV planes by `Arc`, and blends the generated noise using `mix`,
//! the optional port 1 mask, and the `replace` mode.

use std::sync::Arc;

use crate::constant::{DEFAULT_HEIGHT, DEFAULT_WIDTH};
use crate::util::{
    bool_knob, color_knob, float_knob, format_color, format_float, int_knob, raster_input,
    text_knob,
};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, MemoryGovernor, NodeCartridgeDescriptor, NodeError,
    NodeTrait, Packet,
};
use tanova_render::ops::{MergeOp, merge_pixel, uniform_mask_value};
use tanova_render::{
    Channel, ChannelPlane, Format, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    mask_value,
};

const DEFAULT_TYPE: &str = "fbm";
const DEFAULT_OUTPUT: &str = "rgba";
const DEFAULT_SIZE: f32 = 64.0;
const DEFAULT_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
const DEFAULT_BG_COLOR: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

const SALT_VALUE: u64 = 0x243F_6A88_85A3_08D3;
const SALT_CELL: u64 = 0x1319_8A2E_0370_7344;
const INV_24: f32 = 1.0 / 16_777_216.0;
const INV_21: f32 = 1.0 / 2_097_152.0;

/// Default knob values for a fresh [`NoiseNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(15);
    knobs.insert("type", KnobValue::Text(DEFAULT_TYPE.into()));
    knobs.insert("size", KnobValue::Float(f64::from(DEFAULT_SIZE)));
    knobs.insert("zoffset", KnobValue::Float(0.0));
    knobs.insert("octaves", KnobValue::Int(4));
    knobs.insert("lacunarity", KnobValue::Float(2.0));
    knobs.insert("gain", KnobValue::Float(0.5));
    knobs.insert("gamma", KnobValue::Float(1.0));
    knobs.insert("color", KnobValue::Color(DEFAULT_COLOR));
    knobs.insert("bg_color", KnobValue::Color(DEFAULT_BG_COLOR));
    knobs.insert("output", KnobValue::Text(DEFAULT_OUTPUT.into()));
    knobs.insert("replace", KnobValue::Bool(true));
    knobs.insert("format_width", KnobValue::Int(DEFAULT_WIDTH));
    knobs.insert("format_height", KnobValue::Int(DEFAULT_HEIGHT));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

/// Deterministic procedural noise cartridge.
#[derive(Debug, Clone)]
pub struct NoiseNode {
    knobs: KnobTable,
}

impl Default for NoiseNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl NoiseNode {
    /// Creates a node with default knobs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a node over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    /// Borrows the node's knobs.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoiseType {
    Fbm,
    Turbulence,
    Cellular,
}

impl NoiseType {
    fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "turbulence" => Self::Turbulence,
            "cellular" => Self::Cellular,
            _ => Self::Fbm,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Fbm => "fbm",
            Self::Turbulence => "turbulence",
            Self::Cellular => "cellular",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NoiseOutput {
    Rgba,
    Rgb,
    Alpha,
}

impl NoiseOutput {
    fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "rgb" => Self::Rgb,
            "alpha" => Self::Alpha,
            _ => Self::Rgba,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Rgba => "rgba",
            Self::Rgb => "rgb",
            Self::Alpha => "alpha",
        }
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

fn finite_color(color: [f32; 4], fallback: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|index| finite_or(color[index], fallback[index]))
}

#[derive(Debug, Clone, Copy)]
struct NoiseOp {
    noise_type: NoiseType,
    size: f32,
    zoffset: f32,
    octaves: i64,
    lacunarity: f32,
    gain: f32,
    gamma: f32,
    color: [f32; 4],
    bg_color: [f32; 4],
    output: NoiseOutput,
    replace: bool,
    width: i64,
    height: i64,
    invert_mask: bool,
    mix: f32,
}

impl NoiseOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        Self {
            noise_type: NoiseType::parse(&text_knob(knobs, "type", DEFAULT_TYPE)),
            size: finite_or(float_knob(knobs, "size", DEFAULT_SIZE), DEFAULT_SIZE).max(1.0),
            zoffset: finite_or(float_knob(knobs, "zoffset", 0.0), 0.0),
            octaves: int_knob(knobs, "octaves", 4).clamp(1, 10),
            lacunarity: finite_or(float_knob(knobs, "lacunarity", 2.0), 2.0).clamp(1.0, 4.0),
            gain: finite_or(float_knob(knobs, "gain", 0.5), 0.5).clamp(0.0, 1.0),
            gamma: finite_or(float_knob(knobs, "gamma", 1.0), 1.0).clamp(0.01, 10.0),
            color: finite_color(color_knob(knobs, "color", DEFAULT_COLOR), DEFAULT_COLOR),
            bg_color: finite_color(
                color_knob(knobs, "bg_color", DEFAULT_BG_COLOR),
                DEFAULT_BG_COLOR,
            ),
            output: NoiseOutput::parse(&text_knob(knobs, "output", DEFAULT_OUTPUT)),
            replace: bool_knob(knobs, "replace", true),
            width: int_knob(knobs, "format_width", DEFAULT_WIDTH),
            height: int_knob(knobs, "format_height", DEFAULT_HEIGHT),
            invert_mask: bool_knob(knobs, "invert_mask", false),
            mix: finite_or(float_knob(knobs, "mix", 1.0), 1.0).clamp(0.0, 1.0),
        }
    }

    /// `true` when `color == bg_color`, so `generated_pixel` is uniform
    /// regardless of the noise value and the output can be filled without
    /// evaluating any lattice hashes.
    fn uniform_color(&self) -> Option<[f32; 4]> {
        if self.color == self.bg_color {
            Some(match self.output {
                NoiseOutput::Rgba => self.color,
                NoiseOutput::Rgb => [self.color[0], self.color[1], self.color[2], 1.0],
                NoiseOutput::Alpha => [0.0, 0.0, 0.0, self.color[3]],
            })
        } else {
            None
        }
    }

    fn dimensions(&self, ctx: &EvalContext) -> (u32, u32) {
        if ctx.knobs().is_none()
            && (self.width, self.height) == (DEFAULT_WIDTH, DEFAULT_HEIGHT)
            && let Some(format) = ctx.project_format()
        {
            return (format.width, format.height);
        }
        (
            self.width.clamp(1, 8192) as u32,
            self.height.clamp(1, 8192) as u32,
        )
    }

    /// Kept for direct cartridge callers and unit tests; `evaluate` uses
    /// [`sample_pixel_precomputed`] instead for the per-row precompute.
    #[allow(dead_code)]
    fn sample_at_world_center(&self, world_x: f32, world_y: f32, scale: f32) -> f32 {
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let effective_size = self.size * scale;
        let inv_size = 1.0 / effective_size;
        let x = world_x * inv_size;
        let y = world_y * inv_size;
        let z = self.zoffset;
        let raw = fractal_noise(
            self.noise_type,
            x,
            y,
            z,
            self.octaves,
            self.lacunarity,
            self.gain,
        );
        let clamped = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shaped = clamped.powf(1.0 / self.gamma);
        if shaped.is_finite() {
            shaped.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    fn generated_pixel(&self, noise: f32) -> [f32; 4] {
        let n = if noise.is_finite() {
            noise.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match self.output {
            NoiseOutput::Rgba => {
                let mut rgba = [0.0f32; 4];
                for (channel, value) in rgba.iter_mut().enumerate() {
                    *value =
                        self.bg_color[channel] + (self.color[channel] - self.bg_color[channel]) * n;
                }
                rgba
            }
            NoiseOutput::Rgb => {
                let mut rgba = [0.0f32, 0.0, 0.0, 1.0];
                for (channel, value) in rgba.iter_mut().take(3).enumerate() {
                    *value =
                        self.bg_color[channel] + (self.color[channel] - self.bg_color[channel]) * n;
                }
                rgba
            }
            NoiseOutput::Alpha => [0.0, 0.0, 0.0, n],
        }
    }

    fn mask_coverage(&self, raw: f32, has_mask: bool) -> f32 {
        let coverage = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.invert_mask && has_mask {
            1.0 - coverage
        } else {
            coverage
        }
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn hash_lattice(x: i64, y: i64, z: i64, salt: u64) -> u64 {
    let mut hash = salt;
    hash ^= (x as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(17);
    hash ^= (y as u64)
        .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        .rotate_left(31);
    hash ^= (z as u64)
        .wrapping_mul(0x1656_67B1_9E37_79F9)
        .rotate_left(47);
    splitmix64(hash)
}

fn unit_value(hash: u64) -> f32 {
    ((hash >> 40) as f32) * INV_24
}

fn lattice_value(x: i64, y: i64, z: i64, salt: u64) -> f32 {
    unit_value(hash_lattice(x, y, z, salt))
}

fn quintic(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[allow(dead_code)]
fn value_noise(x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let iz = z.floor() as i64;
    let fx = x - ix as f32;
    let fy = y - iy as f32;
    let fz = z - iz as f32;
    let u = quintic(fx);
    let v = quintic(fy);
    let w = quintic(fz);

    let x1 = ix.wrapping_add(1);
    let y1 = iy.wrapping_add(1);
    let z1 = iz.wrapping_add(1);
    let c000 = lattice_value(ix, iy, iz, SALT_VALUE);
    let c100 = lattice_value(x1, iy, iz, SALT_VALUE);
    let c010 = lattice_value(ix, y1, iz, SALT_VALUE);
    let c110 = lattice_value(x1, y1, iz, SALT_VALUE);
    let c001 = lattice_value(ix, iy, z1, SALT_VALUE);
    let c101 = lattice_value(x1, iy, z1, SALT_VALUE);
    let c011 = lattice_value(ix, y1, z1, SALT_VALUE);
    let c111 = lattice_value(x1, y1, z1, SALT_VALUE);

    let x00 = lerp(c000, c100, u);
    let x10 = lerp(c010, c110, u);
    let x01 = lerp(c001, c101, u);
    let x11 = lerp(c011, c111, u);
    let y0 = lerp(x00, x10, v);
    let y1 = lerp(x01, x11, v);
    lerp(y0, y1, w).clamp(0.0, 1.0)
}

fn cellular_hash(cx: i64, cy: i64, cz: i64) -> u64 {
    hash_lattice(cx, cy, cz, SALT_CELL)
}

fn cellular_noise(x: f32, y: f32, z: f32) -> f32 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let iz = z.floor() as i64;
    let mut min_dist = 3.0f32;
    for dz in -1..=1 {
        let cz = iz.wrapping_add(dz);
        for dy in -1..=1 {
            let cy = iy.wrapping_add(dy);
            for dx in -1..=1 {
                let cx = ix.wrapping_add(dx);
                let hash = cellular_hash(cx, cy, cz);
                let ox = ((hash & 0x1F_FFFF) as f32) * INV_21;
                let oy = (((hash >> 21) & 0x1F_FFFF) as f32) * INV_21;
                let oz = (((hash >> 42) & 0x1F_FFFF) as f32) * INV_21;
                let px = cx as f32 + ox;
                let py = cy as f32 + oy;
                let pz = cz as f32 + oz;
                let ddx = px - x;
                let ddy = py - y;
                let ddz = pz - z;
                let dist = (ddx * ddx + ddy * ddy + ddz * ddz).sqrt();
                if dist < min_dist {
                    min_dist = dist;
                }
            }
        }
    }
    if min_dist.is_finite() {
        (1.0 - min_dist.clamp(0.0, 1.0)).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[allow(dead_code)]
fn fractal_noise(
    noise_type: NoiseType,
    x: f32,
    y: f32,
    z: f32,
    octaves: i64,
    lacunarity: f32,
    gain: f32,
) -> f32 {
    let mut amplitude = 1.0f32;
    let mut frequency = 1.0f32;
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    for _ in 0..octaves {
        let sample = match noise_type {
            NoiseType::Fbm | NoiseType::Turbulence => {
                value_noise(x * frequency, y * frequency, z * frequency)
            }
            NoiseType::Cellular => cellular_noise(x * frequency, y * frequency, z * frequency),
        };
        let shaped = match noise_type {
            NoiseType::Turbulence => (2.0 * sample - 1.0).abs(),
            NoiseType::Fbm | NoiseType::Cellular => sample,
        };
        sum += shaped * amplitude;
        norm += amplitude;
        amplitude *= gain;
        frequency *= lacunarity;
    }
    if norm > 1e-12 && sum.is_finite() {
        (sum / norm).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn make_buffer(
    values: Vec<f32>,
    governor: Option<&MemoryGovernor>,
) -> Result<TileBuffer, NodeError> {
    if let Some(first) = values.first().copied()
        && values
            .iter()
            .all(|value| value.to_bits() == first.to_bits())
    {
        return Ok(TileBuffer::new_uniform(first));
    }
    TileBuffer::from_vec(values, governor)
}

fn insert_channel_tile(
    raster: &mut Raster2D,
    channel: Channel,
    tile: TileCoord,
    values: Vec<f32>,
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    let buffer = Arc::new(make_buffer(values, governor)?);
    if let Some(plane) = raster.channel_mut(&channel) {
        plane.insert(tile, buffer);
    } else {
        let mut plane = ChannelPlane::new();
        plane.insert(tile, buffer);
        raster.insert_channel(channel, plane);
    }
    Ok(())
}

fn insert_rgba_tile(
    raster: &mut Raster2D,
    tile: TileCoord,
    values: [Vec<f32>; 4],
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    let channels = [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ];
    let [red, green, blue, alpha] = values;
    for (channel, plane_values) in channels.into_iter().zip([red, green, blue, alpha]) {
        insert_channel_tile(raster, channel, tile, plane_values, governor)?;
    }
    Ok(())
}

/// Precomputed per-octave parameters for `value_noise`, computed once per
/// evaluation so the hot pixel loop only does per-pixel work.
#[derive(Clone, Copy)]
pub(crate) struct OctaveData {
    pub(crate) frequency: f32,
    pub(crate) amplitude: f32,
    pub(crate) iz: i64,
    pub(crate) z1: i64,
    pub(crate) w: f32,
}

/// Per-row precomputed y-dependent values for one octave of `value_noise`.
/// Computed once per row so the inner pixel loop only computes x-dependent
/// values (`ix`, `x1`, `fx`, `u`).
#[derive(Clone, Copy)]
pub(crate) struct RowOctave {
    pub(crate) iy: i64,
    pub(crate) y1: i64,
    pub(crate) v: f32,
}

impl NoiseOp {
    /// Builds per-octave precomputed data from the op's parameters.
    pub(crate) fn octave_data(&self) -> Vec<OctaveData> {
        let mut amplitude = 1.0f32;
        let mut frequency = 1.0f32;
        let mut data = Vec::with_capacity(self.octaves as usize);
        for _ in 0..self.octaves {
            let z_scaled = self.zoffset * frequency;
            let iz = z_scaled.floor() as i64;
            let z1 = iz.wrapping_add(1);
            let w = quintic(z_scaled - iz as f32);
            data.push(OctaveData {
                frequency,
                amplitude,
                iz,
                z1,
                w,
            });
            amplitude *= self.gain;
            frequency *= self.lacunarity;
        }
        data
    }

    /// Builds per-row precomputed data for all octaves at a given world y.
    pub(crate) fn row_data(
        &self,
        world_y: f32,
        inv_size: f32,
        octaves: &[OctaveData],
    ) -> Vec<RowOctave> {
        let y = world_y * inv_size;
        octaves
            .iter()
            .map(|od| {
                let y_scaled = y * od.frequency;
                let iy = y_scaled.floor() as i64;
                let y1 = iy.wrapping_add(1);
                let v = quintic(y_scaled - iy as f32);
                RowOctave { iy, y1, v }
            })
            .collect()
    }

    /// Evaluates fractal noise using precomputed octave and row data.
    ///
    /// Only the x-dependent lattice hashes are computed per pixel, matching
    /// `fractal_noise` bit-for-bit for `Fbm` and `Turbulence`. `Cellular`
    /// falls back to the original `cellular_noise` path.
    pub(crate) fn fractal_noise_precomputed(
        &self,
        x: f32,
        y_scaled_per_octave: &[f32],
        row: &[RowOctave],
        octaves: &[OctaveData],
    ) -> f32 {
        let mut sum = 0.0f32;
        let mut norm = 0.0f32;
        for (oct_idx, od) in octaves.iter().enumerate() {
            let ro = row[oct_idx];
            let y_scaled = y_scaled_per_octave[oct_idx];
            let x_scaled = x * od.frequency;
            let ix = x_scaled.floor() as i64;
            let x1 = ix.wrapping_add(1);
            let fx = x_scaled - ix as f32;
            let u = quintic(fx);

            let sample = match self.noise_type {
                NoiseType::Fbm | NoiseType::Turbulence => {
                    let c000 = lattice_value(ix, ro.iy, od.iz, SALT_VALUE);
                    let c100 = lattice_value(x1, ro.iy, od.iz, SALT_VALUE);
                    let c010 = lattice_value(ix, ro.y1, od.iz, SALT_VALUE);
                    let c110 = lattice_value(x1, ro.y1, od.iz, SALT_VALUE);
                    let c001 = lattice_value(ix, ro.iy, od.z1, SALT_VALUE);
                    let c101 = lattice_value(x1, ro.iy, od.z1, SALT_VALUE);
                    let c011 = lattice_value(ix, ro.y1, od.z1, SALT_VALUE);
                    let c111 = lattice_value(x1, ro.y1, od.z1, SALT_VALUE);

                    let x00 = lerp(c000, c100, u);
                    let x10 = lerp(c010, c110, u);
                    let x01 = lerp(c001, c101, u);
                    let x11 = lerp(c011, c111, u);
                    let y0 = lerp(x00, x10, ro.v);
                    let y1 = lerp(x01, x11, ro.v);
                    lerp(y0, y1, od.w).clamp(0.0, 1.0)
                }
                NoiseType::Cellular => {
                    let z_scaled = self.zoffset * od.frequency;
                    cellular_noise(x_scaled, y_scaled, z_scaled)
                }
            };
            let shaped = match self.noise_type {
                NoiseType::Turbulence => (2.0 * sample - 1.0).abs(),
                NoiseType::Fbm | NoiseType::Cellular => sample,
            };
            sum += shaped * od.amplitude;
            norm += od.amplitude;
        }
        if norm > 1e-12 {
            (sum / norm).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Evaluates fractal noise at a pixel using precomputed per-row data.
    /// `inv_size` and `octaves` are invariant across the whole evaluation;
    /// `row` and `y_scaled_per_octave` are invariant across a row.
    pub(crate) fn sample_pixel_precomputed(
        &self,
        world_x: f32,
        inv_size: f32,
        row: &[RowOctave],
        y_scaled_per_octave: &[f32],
        octaves: &[OctaveData],
    ) -> f32 {
        let x = world_x * inv_size;
        let raw = self.fractal_noise_precomputed(x, y_scaled_per_octave, row, octaves);
        let clamped = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let shaped = clamped.powf(1.0 / self.gamma);
        if shaped.is_finite() {
            shaped.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

impl NodeTrait for NoiseNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let op = NoiseOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        let scale = ctx.proxy_scale();
        let governor = ctx.governor();
        // Uniform-color collapse: when color == bg_color the generated pixel
        // is independent of the noise value, so skip lattice hashing.
        let uniform_fill = op.uniform_color();

        if let Some(input) = raster_input(inputs, 0) {
            if op.mix <= 0.0 {
                return Ok(inputs[0].clone());
            }
            let mask = raster_input(inputs, 1);
            let has_mask = mask.is_some();
            let mut output = input.clone();
            if input.channel(&Channel::RgbaAlpha).is_none() {
                let mut alpha = ChannelPlane::new();
                for tile in input.bbox.tile_coords() {
                    alpha.insert(tile, Arc::new(TileBuffer::new_uniform(1.0)));
                }
                output.insert_channel(Channel::RgbaAlpha, alpha);
            }
            let roi = crate::blur::raster_roi(ctx, output.format.to_bbox());
            // Precompute octave data once per evaluation; row data per row.
            let inv_size = {
                let s = if scale.is_finite() && scale > 0.0 {
                    scale
                } else {
                    1.0
                };
                1.0 / (op.size * s)
            };
            let octaves = op.octave_data();
            for tile in tanova_render::tile_coords_for_roi(output.bbox, roi) {
                let bounds = tile.to_bbox();
                let region = bounds.intersection(&input.bbox);
                let uniform_mask = uniform_mask_value(mask, tile, region)
                    .map(|raw| op.mask_coverage(raw, has_mask));
                if uniform_mask == Some(0.0) {
                    continue;
                }

                let mut values: [Vec<f32>; 4] =
                    std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS));
                // When color == bg_color the generated pixel is constant, so
                // skip lattice hashing entirely.
                let constant_generated = uniform_fill;
                for y in 0..TILE_SIZE as i32 {
                    let world_y = bounds.min_y + y;
                    let y_world = world_y as f32 + 0.5;
                    let y_scaled_per_octave: Vec<f32> = octaves
                        .iter()
                        .map(|od| y_world * inv_size * od.frequency)
                        .collect();
                    let row = op.row_data(y_world, inv_size, &octaves);
                    for x in 0..TILE_SIZE as i32 {
                        let world_x = bounds.min_x + x;
                        let generated = if let Some(rgba) = constant_generated {
                            rgba
                        } else {
                            let noise = op.sample_pixel_precomputed(
                                world_x as f32 + 0.5,
                                inv_size,
                                &row,
                                &y_scaled_per_octave,
                                &octaves,
                            );
                            op.generated_pixel(noise)
                        };
                        let input_rgba = input.sample_rgba(world_x, world_y);
                        let mask_coverage =
                            op.mask_coverage(mask_value(mask, world_x, world_y), has_mask);
                        let blended = if op.replace {
                            let weight = (op.mix * mask_coverage).clamp(0.0, 1.0);
                            std::array::from_fn(|channel| {
                                input_rgba[channel]
                                    + (generated[channel] - input_rgba[channel]) * weight
                            })
                        } else {
                            merge_pixel(MergeOp::Over, input_rgba, generated, mask_coverage, op.mix)
                        };
                        for (plane_values, value) in values.iter_mut().zip(blended) {
                            plane_values.push(value);
                        }
                    }
                }
                insert_rgba_tile(&mut output, tile, values, governor)?;
            }
            return Ok(crate::util::raster_packet(output));
        }

        let (width, height) = op.dimensions(ctx);
        let format = Format::new("Noise", width, height, 1.0).scaled(scale);
        let mut output = Raster2D::for_format(format);
        let roi = crate::blur::raster_roi(ctx, output.format.to_bbox());
        let inv_size = {
            let s = if scale.is_finite() && scale > 0.0 {
                scale
            } else {
                1.0
            };
            1.0 / (op.size * s)
        };
        let octaves = op.octave_data();
        for tile in tanova_render::tile_coords_for_roi(output.bbox, roi) {
            let bounds = tile.to_bbox();
            if let Some(rgba) = uniform_fill {
                for (channel, value) in [
                    Channel::RgbaRed,
                    Channel::RgbaGreen,
                    Channel::RgbaBlue,
                    Channel::RgbaAlpha,
                ]
                .into_iter()
                .zip(rgba)
                {
                    output
                        .channels
                        .entry(channel)
                        .or_default()
                        .insert(tile, Arc::new(TileBuffer::new_uniform(value)));
                }
                continue;
            }
            let mut values: [Vec<f32>; 4] =
                std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS));
            for y in 0..TILE_SIZE as i32 {
                let world_y = bounds.min_y + y;
                let y_world = world_y as f32 + 0.5;
                let y_scaled_per_octave: Vec<f32> = octaves
                    .iter()
                    .map(|od| y_world * inv_size * od.frequency)
                    .collect();
                let row = op.row_data(y_world, inv_size, &octaves);
                for x in 0..TILE_SIZE as i32 {
                    let world_x = bounds.min_x + x;
                    let noise = op.sample_pixel_precomputed(
                        world_x as f32 + 0.5,
                        inv_size,
                        &row,
                        &y_scaled_per_octave,
                        &octaves,
                    );
                    let generated = op.generated_pixel(noise);
                    for (plane_values, value) in values.iter_mut().zip(generated) {
                        plane_values.push(value);
                    }
                }
            }
            insert_rgba_tile(&mut output, tile, values, governor)?;
        }
        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = NoiseOp::from_knobs(&self.knobs);
        format!(
            "Noise {{\n inputs 0\n type {}\n size {}\n zoffset {}\n octaves {}\n lacunarity {}\n gain {}\n gamma {}\n color {{{}}}\n bg_color {{{}}}\n output {}\n replace {}\n format_width {}\n format_height {}\n invert_mask {}\n mix {}\n}}",
            op.noise_type.name(),
            format_float(op.size),
            format_float(op.zoffset),
            op.octaves,
            format_float(op.lacunarity),
            format_float(op.gain),
            format_float(op.gamma),
            format_color(op.color),
            format_color(op.bg_color),
            op.output.name(),
            op.replace,
            op.width,
            op.height,
            op.invert_mask,
            format_float(op.mix),
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Noise",
        default_knobs,
        factory: || Arc::new(NoiseNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::{ProjectFormat, ProxyScale, Time};

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn uniform_raster(bbox: tanova_render::BBox, color: [f32; 4]) -> Raster2D {
        let mut raster =
            Raster2D::new(Format::new("test", 256, 256, 1.0), bbox, Default::default());
        for (channel, value) in [
            (Channel::RgbaRed, color[0]),
            (Channel::RgbaGreen, color[1]),
            (Channel::RgbaBlue, color[2]),
            (Channel::RgbaAlpha, color[3]),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            raster.insert_channel(channel, plane);
        }
        raster
    }

    #[test]
    fn standalone_noise_types_are_deterministic_finite_and_varied() {
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(64, 48));
        for (noise_type, knobs_override) in [
            ("fbm", default_knobs()),
            ("turbulence", default_knobs()),
            ("cellular", default_knobs()),
        ] {
            let mut knobs = knobs_override;
            knobs.insert("type", KnobValue::Text(noise_type.into()));
            knobs.insert("octaves", KnobValue::Int(2));
            let node = NoiseNode::from_knobs(knobs);
            let first = node.evaluate(&ctx, &[]).expect("noise should evaluate");
            let second = node.evaluate(&ctx, &[]).expect("noise should evaluate");
            let first_raster = first.get::<Raster2D>().expect("raster");
            let second_raster = second.get::<Raster2D>().expect("raster");
            let mut min_value = f32::INFINITY;
            let mut max_value = f32::NEG_INFINITY;
            for y in 0..48 {
                for x in 0..64 {
                    let sample = first_raster.sample_rgba(x, y);
                    assert_eq!(sample, second_raster.sample_rgba(x, y));
                    for channel in sample {
                        assert!(channel.is_finite());
                        assert!((0.0..=1.0).contains(&channel));
                    }
                    min_value = min_value.min(sample[0]);
                    max_value = max_value.max(sample[0]);
                }
            }
            assert!(
                max_value - min_value > 0.05,
                "{noise_type} should vary spatially"
            );
        }
    }

    #[test]
    fn zoffset_changes_output_and_proxy_centers_match_world_coordinates() {
        let mut base_knobs = default_knobs();
        base_knobs.insert("size", KnobValue::Float(8.0));
        base_knobs.insert("octaves", KnobValue::Int(1));
        let base_op = NoiseOp::from_knobs(&base_knobs);
        let first = base_op.sample_at_world_center(9.5, 12.5, 1.0);
        let repeat = base_op.sample_at_world_center(9.5, 12.5, 1.0);
        assert_eq!(first, repeat);

        let mut shifted_knobs = base_knobs.clone();
        shifted_knobs.insert("zoffset", KnobValue::Float(3.25));
        let shifted_op = NoiseOp::from_knobs(&shifted_knobs);
        let shifted = shifted_op.sample_at_world_center(9.5, 12.5, 1.0);
        assert_ne!(first, shifted);
        assert_eq!(shifted, shifted_op.sample_at_world_center(9.5, 12.5, 1.0));

        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(16, 16));
        ctx.insert(ProxyScale(0.5));
        let proxy = NoiseNode::from_knobs(base_knobs.clone())
            .evaluate(&ctx, &[])
            .expect("proxy noise");
        let raster = proxy.get::<Raster2D>().expect("raster");
        let expected = base_op.sample_at_world_center(1.0, 1.0, 1.0);
        let actual = raster.sample_rgba(0, 0)[0];
        assert!((actual - expected).abs() < 1e-5);
    }

    #[test]
    fn inline_mode_honors_mask_override_overlay_zero_copy_and_aovs() {
        let bbox = tanova_render::BBox::new(0, 0, 256, 256);
        let mut input = uniform_raster(bbox, [0.2, 0.3, 0.4, 1.0]);
        let depth = Arc::new(TileBuffer::new_uniform(42.0));
        let mut depth_plane = ChannelPlane::new();
        depth_plane.insert(TileCoord::new(0, 0), Arc::clone(&depth));
        input.insert_channel(Channel::DepthZ, depth_plane);

        let mut knobs = default_knobs();
        knobs.insert("replace", KnobValue::Bool(false));
        knobs.insert("mix", KnobValue::Float(0.5));
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));

        let mask = uniform_raster(bbox, [1.0, 1.0, 1.0, 1.0]);
        let output = NoiseNode::from_knobs(knobs.clone())
            .evaluate(&ctx, &[packet(input.clone()), packet(mask.clone())])
            .expect("inline noise");
        let raster = output.get::<Raster2D>().expect("raster");
        let op = NoiseOp::from_knobs(&knobs);
        let generated = op.generated_pixel(op.sample_at_world_center(10.5, 10.5, 1.0));
        let actual = raster.sample_rgba(10, 10);
        for channel in 0..4 {
            let base = [0.2, 0.3, 0.4, 1.0][channel];
            let expected = base + (generated[channel] - base) * 0.5;
            assert!((actual[channel] - expected).abs() < 1e-5);
        }
        assert!(Arc::ptr_eq(
            &depth,
            raster
                .channel(&Channel::DepthZ)
                .expect("depth")
                .get(&TileCoord::new(0, 0))
                .expect("depth tile")
        ));

        let mut pass_knobs = knobs.clone();
        pass_knobs.insert("mix", KnobValue::Float(0.0));
        let passthrough = NoiseNode::from_knobs(pass_knobs)
            .evaluate(&ctx, &[packet(input.clone()), packet(mask.clone())])
            .expect("zero mix");
        let passthrough_raster = passthrough.get::<Raster2D>().expect("raster");
        let input_red = input
            .channel(&Channel::RgbaRed)
            .expect("red")
            .get(&TileCoord::new(0, 0))
            .expect("red tile");
        let out_red = passthrough_raster
            .channel(&Channel::RgbaRed)
            .expect("red")
            .get(&TileCoord::new(0, 0))
            .expect("red tile");
        assert!(Arc::ptr_eq(input_red, out_red));
        assert_eq!(
            passthrough.estimated_bytes(),
            packet(input.clone()).estimated_bytes()
        );

        let mut inverted_mask = Raster2D::new(
            Format::new("mask", 256, 256, 1.0),
            tanova_render::BBox::new(0, 0, 8, 8),
            Default::default(),
        );
        let mut alpha_plane = ChannelPlane::new();
        alpha_plane.set_outside_value(1.0);
        inverted_mask.insert_channel(Channel::RgbaAlpha, alpha_plane);
        let mut invert_knobs = default_knobs();
        invert_knobs.insert("replace", KnobValue::Bool(false));
        invert_knobs.insert("invert_mask", KnobValue::Bool(true));
        let inverted = NoiseNode::from_knobs(invert_knobs)
            .evaluate(&ctx, &[packet(input.clone()), packet(inverted_mask)])
            .expect("inverted mask noise");
        let inverted_raster = inverted.get::<Raster2D>().expect("raster");
        let inside = inverted_raster.sample_rgba(2, 2);
        let outside = inverted_raster.sample_rgba(100, 100);
        assert_eq!(outside, [0.2, 0.3, 0.4, 1.0]);
        assert_ne!(inside, [0.2, 0.3, 0.4, 1.0]);
    }

    #[test]
    fn alpha_output_writes_noise_to_alpha_and_keeps_rgb_uniform() {
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(32, 24));
        let mut knobs = default_knobs();
        knobs.insert("output", KnobValue::Text("alpha".into()));
        knobs.insert("octaves", KnobValue::Int(2));
        let packet = NoiseNode::from_knobs(knobs)
            .evaluate(&ctx, &[])
            .expect("alpha noise");
        let raster = packet.get::<Raster2D>().expect("raster");
        let mut min_alpha = f32::INFINITY;
        let mut max_alpha = f32::NEG_INFINITY;
        for y in 0..24 {
            for x in 0..32 {
                let rgba = raster.sample_rgba(x, y);
                assert_eq!([rgba[0], rgba[1], rgba[2]], [0.0, 0.0, 0.0]);
                assert!(rgba[3].is_finite());
                assert!((0.0..=1.0).contains(&rgba[3]));
                min_alpha = min_alpha.min(rgba[3]);
                max_alpha = max_alpha.max(rgba[3]);
            }
        }
        assert!(max_alpha - min_alpha > 0.05);
    }
}
