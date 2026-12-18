//! Deterministic zero-mean film-style grain with masked, animation-safe tiles.
//!
//! Grain is generated from a fixed SplitMix64 lattice hash keyed by the seed,
//! the quantized frame time, world pixel coordinates, and channel. The
//! response follows luminance so highlights and shadows can be tuned
//! independently, and the node preserves alpha and non-RGBA AOV planes.

use std::sync::Arc;

use crate::util::{bool_knob, float_knob, format_float, int_knob, raster_input, text_knob};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, MemoryGovernor, NodeCartridgeDescriptor, NodeError,
    NodeTrait, Packet,
};
use tanova_render::ops::uniform_mask_value;
use tanova_render::{
    BBox, Channel, ChannelPlane, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    mask_value, world_to_tile,
};

const DEFAULT_PRESET: &str = "custom";
const DEFAULT_SEED: i64 = 134;
const DEFAULT_SIZE: f32 = 1.5;
const DEFAULT_INTENSITY: f32 = 0.05;
const DEFAULT_RED_INTENSITY: f32 = 0.8;
const DEFAULT_GREEN_INTENSITY: f32 = 1.0;
const DEFAULT_BLUE_INTENSITY: f32 = 1.4;
const DEFAULT_SATURATION: f32 = 1.0;

const NOISE_DOMAIN: u64 = 0x6A09_E667_F3BC_C909;
const MONO_CHANNEL: u32 = 0x100;
const RGB_CHANNEL_BASE: u32 = 0x200;
const INV_24: f32 = 1.0 / 16_777_216.0;

/// Default knob values for a fresh [`GrainNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(16);
    knobs.insert("preset", KnobValue::Text(DEFAULT_PRESET.into()));
    knobs.insert("seed", KnobValue::Int(DEFAULT_SEED));
    knobs.insert("animate", KnobValue::Bool(true));
    knobs.insert("size", KnobValue::Float(f64::from(DEFAULT_SIZE)));
    knobs.insert("intensity", KnobValue::Float(f64::from(DEFAULT_INTENSITY)));
    knobs.insert(
        "red_intensity",
        KnobValue::Float(f64::from(DEFAULT_RED_INTENSITY)),
    );
    knobs.insert(
        "green_intensity",
        KnobValue::Float(f64::from(DEFAULT_GREEN_INTENSITY)),
    );
    knobs.insert(
        "blue_intensity",
        KnobValue::Float(f64::from(DEFAULT_BLUE_INTENSITY)),
    );
    knobs.insert(
        "saturation",
        KnobValue::Float(f64::from(DEFAULT_SATURATION)),
    );
    knobs.insert("shadows", KnobValue::Float(1.0));
    knobs.insert("midtones", KnobValue::Float(1.0));
    knobs.insert("highlights", KnobValue::Float(0.5));
    knobs.insert("black_level", KnobValue::Float(0.0));
    knobs.insert("apply_only_through_alpha", KnobValue::Bool(true));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

/// Deterministic grain cartridge.
#[derive(Debug, Clone)]
pub struct GrainNode {
    knobs: KnobTable,
}

impl Default for GrainNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl GrainNode {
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

#[derive(Debug, Clone, Copy)]
struct GrainPreset {
    name: &'static str,
    size_scale: f32,
    balance: [f32; 3],
    softness: f32,
}

impl GrainPreset {
    fn custom() -> Self {
        Self {
            name: "custom",
            size_scale: 1.0,
            balance: [1.0, 1.0, 1.0],
            softness: 1.0,
        }
    }

    fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "fine_100" => Self {
                name: "fine_100",
                size_scale: 0.6,
                balance: [0.95, 1.0, 1.05],
                softness: 1.0,
            },
            "medium_250" => Self {
                name: "medium_250",
                size_scale: 1.0,
                balance: [1.0, 1.0, 1.0],
                softness: 1.0,
            },
            "coarse_500" => Self {
                name: "coarse_500",
                size_scale: 1.8,
                balance: [1.05, 1.0, 0.95],
                softness: 1.15,
            },
            "digital_sensor" => Self {
                name: "digital_sensor",
                size_scale: 0.85,
                balance: [1.0, 1.0, 1.0],
                softness: 0.75,
            },
            _ => Self::custom(),
        }
    }
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

#[derive(Debug, Clone, Copy)]
struct GrainOp {
    preset: GrainPreset,
    seed: i64,
    animate: bool,
    size: f32,
    intensity: f32,
    red_intensity: f32,
    green_intensity: f32,
    blue_intensity: f32,
    saturation: f32,
    shadows: f32,
    midtones: f32,
    highlights: f32,
    black_level: f32,
    apply_only_through_alpha: bool,
    invert_mask: bool,
    mix: f32,
}

impl GrainOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        Self {
            preset: GrainPreset::parse(&text_knob(knobs, "preset", DEFAULT_PRESET)),
            seed: int_knob(knobs, "seed", DEFAULT_SEED),
            animate: bool_knob(knobs, "animate", true),
            size: finite_or(float_knob(knobs, "size", DEFAULT_SIZE), DEFAULT_SIZE).clamp(0.5, 16.0),
            intensity: finite_or(
                float_knob(knobs, "intensity", DEFAULT_INTENSITY),
                DEFAULT_INTENSITY,
            )
            .clamp(0.0, 2.0),
            red_intensity: finite_or(
                float_knob(knobs, "red_intensity", DEFAULT_RED_INTENSITY),
                DEFAULT_RED_INTENSITY,
            )
            .clamp(0.0, 2.0),
            green_intensity: finite_or(
                float_knob(knobs, "green_intensity", DEFAULT_GREEN_INTENSITY),
                DEFAULT_GREEN_INTENSITY,
            )
            .clamp(0.0, 2.0),
            blue_intensity: finite_or(
                float_knob(knobs, "blue_intensity", DEFAULT_BLUE_INTENSITY),
                DEFAULT_BLUE_INTENSITY,
            )
            .clamp(0.0, 2.0),
            saturation: finite_or(
                float_knob(knobs, "saturation", DEFAULT_SATURATION),
                DEFAULT_SATURATION,
            )
            .clamp(0.0, 1.0),
            shadows: finite_or(float_knob(knobs, "shadows", 1.0), 1.0).clamp(0.0, 2.0),
            midtones: finite_or(float_knob(knobs, "midtones", 1.0), 1.0).clamp(0.0, 2.0),
            highlights: finite_or(float_knob(knobs, "highlights", 0.5), 0.5).clamp(0.0, 2.0),
            black_level: finite_or(float_knob(knobs, "black_level", 0.0), 0.0).clamp(0.0, 0.5),
            apply_only_through_alpha: bool_knob(knobs, "apply_only_through_alpha", true),
            invert_mask: bool_knob(knobs, "invert_mask", false),
            mix: finite_or(float_knob(knobs, "mix", 1.0), 1.0).clamp(0.0, 1.0),
        }
    }

    fn effective_size(&self, proxy_scale: f32) -> f32 {
        let scale = if proxy_scale.is_finite() {
            proxy_scale.clamp(0.1, 1.0)
        } else {
            1.0
        };
        (self.size * self.preset.size_scale * self.preset.softness * scale).max(0.5)
    }

    fn channel_balance(&self, channel: usize) -> f32 {
        let intensity = match channel {
            0 => self.red_intensity,
            1 => self.green_intensity,
            _ => self.blue_intensity,
        };
        self.preset.balance[channel] * intensity
    }

    fn mono_balance(&self) -> f32 {
        (self.channel_balance(0) + self.channel_balance(1) + self.channel_balance(2)) / 3.0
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

    fn apply_pixel(
        &self,
        rgba: [f32; 4],
        coverage: f32,
        seed: u64,
        world_x: i32,
        world_y: i32,
        effective_size: f32,
    ) -> [f32; 3] {
        let original = [rgba[0], rgba[1], rgba[2]];
        let alpha_scale = if self.apply_only_through_alpha {
            if rgba[3].is_finite() {
                rgba[3].clamp(0.0, 1.0)
            } else {
                0.0
            }
        } else {
            1.0
        };
        let weight = (self.mix * coverage * alpha_scale).clamp(0.0, 1.0);
        if weight <= 0.0 {
            return original;
        }

        let red = rgba[0].max(0.0);
        let green = rgba[1].max(0.0);
        let blue = rgba[2].max(0.0);
        let luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
        let luma = if luma.is_finite() { luma } else { 0.0 };
        let tone = luma.clamp(0.0, 1.0);
        let shadow_weight = 1.0 - smoothstep(0.0, 0.5, tone);
        let highlight_weight = smoothstep(0.5, 1.0, tone);
        let midtone_weight = (1.0 - shadow_weight - highlight_weight).clamp(0.0, 1.0);
        let response = (shadow_weight * self.shadows
            + midtone_weight * self.midtones
            + highlight_weight * self.highlights
            + self.black_level * shadow_weight)
            .max(0.0);
        let amplitude = self.intensity * response * weight;
        if amplitude <= 0.0 {
            return original;
        }

        let saturation = self.saturation;
        let mono_noise = if saturation < 1.0 {
            grain_sample(seed, world_x, world_y, effective_size, MONO_CHANNEL)
        } else {
            0.0
        };
        let mono_balance = self.mono_balance();
        let mut output = original;
        for (channel, value) in output.iter_mut().enumerate() {
            let channel_noise = if saturation > 0.0 {
                grain_sample(
                    seed,
                    world_x,
                    world_y,
                    effective_size,
                    RGB_CHANNEL_BASE + channel as u32,
                )
            } else {
                0.0
            };
            let noise = mono_noise * (1.0 - saturation) + channel_noise * saturation;
            let balance =
                mono_balance * (1.0 - saturation) + self.channel_balance(channel) * saturation;
            let delta = noise * amplitude * balance;
            let grained = rgba[channel] + delta;
            *value = if grained.is_finite() {
                grained
            } else if rgba[channel].is_finite() {
                rgba[channel]
            } else {
                0.0
            };
        }
        output
    }
}

fn smoothstep(edge0: f32, edge1: f32, value: f32) -> f32 {
    if edge1 <= edge0 {
        return if value >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((value - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn base_seed(seed: i64, frame: i64) -> u64 {
    let mut hash = NOISE_DOMAIN;
    hash = splitmix64(hash ^ (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    hash = splitmix64(hash ^ (frame as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
    hash
}

fn hash_value(seed: u64, world_x: i64, world_y: i64, channel: u32, sample: u32) -> u64 {
    let mut hash = seed;
    hash ^= (world_x as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(17);
    hash ^= (world_y as u64)
        .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        .rotate_left(29);
    hash ^= u64::from(channel)
        .wrapping_mul(0x1656_67B1_9E37_79F9)
        .rotate_left(41);
    hash ^= u64::from(sample)
        .wrapping_mul(0x27D4_EB2F_1656_67B1)
        .rotate_left(53);
    splitmix64(hash)
}

fn unit_value(hash: u64) -> f32 {
    ((hash >> 40) as f32) * INV_24
}

fn gaussian_sample(seed: u64, x: i64, y: i64, channel: u32) -> f32 {
    let mut sum = 0.0f32;
    for sample in 0..3 {
        let unit = unit_value(hash_value(seed, x, y, channel, sample));
        sum += 2.0 * unit - 1.0;
    }
    if sum.is_finite() { sum } else { 0.0 }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn grain_sample(seed: u64, world_x: i32, world_y: i32, effective_size: f32, channel: u32) -> f32 {
    if effective_size <= 1.0 {
        return gaussian_sample(seed, i64::from(world_x), i64::from(world_y), channel);
    }
    let sx = (world_x as f32 + 0.5) / effective_size;
    let sy = (world_y as f32 + 0.5) / effective_size;
    let fx_floor = sx.floor();
    let fy_floor = sy.floor();
    let tx = sx - fx_floor;
    let ty = sy - fy_floor;
    let x0 = fx_floor as i64;
    let y0 = fy_floor as i64;
    let x1 = x0.wrapping_add(1);
    let y1 = y0.wrapping_add(1);
    let n00 = gaussian_sample(seed, x0, y0, channel);
    let n10 = gaussian_sample(seed, x1, y0, channel);
    let n01 = gaussian_sample(seed, x0, y1, channel);
    let n11 = gaussian_sample(seed, x1, y1, channel);
    let top = lerp(n00, n10, tx);
    let bottom = lerp(n01, n11, tx);
    lerp(top, bottom, ty)
}

fn frame_number(ctx: &EvalContext, animate: bool) -> i64 {
    if !animate {
        return 0;
    }
    ctx.time()
        .filter(|time| time.is_finite())
        .map_or(0, |time| time.round() as i64)
}

fn uniform_alpha_value(input: &Raster2D, tile: TileCoord, region: BBox) -> Option<f32> {
    if region.is_empty() {
        return Some(0.0);
    }
    let Some(plane) = input.channel(&Channel::RgbaAlpha) else {
        return Some(1.0);
    };
    match plane.get(&tile) {
        Some(buffer) => buffer.is_uniform(),
        None => Some(0.0),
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

impl NodeTrait for GrainNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("in"))?;
        let op = GrainOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        if op.mix <= 0.0 || op.intensity <= 0.0 {
            return Ok(inputs[0].clone());
        }

        let mask = raster_input(inputs, 1);
        let has_mask = mask.is_some();
        let governor = ctx.governor();
        let frame = frame_number(ctx, op.animate);
        let seed = base_seed(op.seed, frame);
        let effective_size = op.effective_size(ctx.proxy_scale());
        let mut output = input.clone();
        let roi = crate::blur::raster_roi(ctx, input.format.to_bbox());
        for tile in tanova_render::tile_coords_for_roi(input.bbox, roi) {
            let bounds = tile.to_bbox();
            let region = bounds.intersection(&input.bbox);
            let uniform_mask =
                uniform_mask_value(mask, tile, region).map(|raw| op.mask_coverage(raw, has_mask));
            if uniform_mask == Some(0.0) {
                continue;
            }
            if op.apply_only_through_alpha && uniform_alpha_value(input, tile, region) == Some(0.0)
            {
                continue;
            }

            // Cache per-tile TileBuffer references for direct reads, avoiding
            // per-pixel `Raster2D::sample_rgba` and `mask_value` HashMap
            // lookups.
            let input_red = input
                .channel(&Channel::RgbaRed)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_green = input
                .channel(&Channel::RgbaGreen)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_blue = input
                .channel(&Channel::RgbaBlue)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_alpha = input
                .channel(&Channel::RgbaAlpha)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let input_has_alpha = input.channels.contains_key(&Channel::RgbaAlpha);

            let mask_plane = mask
                .and_then(|m| {
                    m.channel(&Channel::RgbaAlpha)
                        .or_else(|| m.channel(&Channel::RgbaRed))
                })
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let mask_bbox = mask.map(|m| m.bbox).unwrap_or_default();
            let mask_edge = mask.map(|m| m.edge_mode).unwrap_or_default();

            let lx_offset = bounds.min_x as u32;
            let ly_offset = bounds.min_y as u32;

            let read_input = |wx: i32, wy: i32| -> [f32; 4] {
                let lx = wx.wrapping_sub(lx_offset as i32) as u32;
                let ly = wy.wrapping_sub(ly_offset as i32) as u32;
                let r = input_red.map_or(0.0, |b| b.get(lx, ly));
                let g = input_green.map_or(0.0, |b| b.get(lx, ly));
                let b = input_blue.map_or(0.0, |b| b.get(lx, ly));
                let a = if input_has_alpha {
                    input_alpha.map_or(0.0, |b| b.get(lx, ly))
                } else {
                    1.0
                };
                [r, g, b, a]
            };

            let read_mask = |wx: i32, wy: i32| -> f32 {
                let Some(buffer) = mask_plane else {
                    return 1.0;
                };
                let Some((rx, ry)) = mask_edge.resolve_coord(wx, wy, mask_bbox) else {
                    return 0.0;
                };
                let (tc, lx, ly) = world_to_tile(rx, ry);
                if tc != tile {
                    return mask_value(mask, wx, wy);
                }
                buffer.get(lx, ly)
            };

            let mut red = Vec::with_capacity(TILE_PIXELS);
            let mut green = Vec::with_capacity(TILE_PIXELS);
            let mut blue = Vec::with_capacity(TILE_PIXELS);
            for y in 0..TILE_SIZE as i32 {
                let world_y = bounds.min_y + y;
                for x in 0..TILE_SIZE as i32 {
                    let world_x = bounds.min_x + x;
                    let rgba = read_input(world_x, world_y);
                    let coverage = op.mask_coverage(read_mask(world_x, world_y), has_mask);
                    let grained =
                        op.apply_pixel(rgba, coverage, seed, world_x, world_y, effective_size);
                    red.push(grained[0]);
                    green.push(grained[1]);
                    blue.push(grained[2]);
                }
            }
            insert_channel_tile(&mut output, Channel::RgbaRed, tile, red, governor)?;
            insert_channel_tile(&mut output, Channel::RgbaGreen, tile, green, governor)?;
            insert_channel_tile(&mut output, Channel::RgbaBlue, tile, blue, governor)?;
        }
        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = GrainOp::from_knobs(&self.knobs);
        format!(
            "Grain {{\n preset {}\n seed {}\n animate {}\n size {}\n intensity {}\n red_intensity {}\n green_intensity {}\n blue_intensity {}\n saturation {}\n shadows {}\n midtones {}\n highlights {}\n black_level {}\n apply_only_through_alpha {}\n invert_mask {}\n mix {}\n}}",
            op.preset.name,
            op.seed,
            op.animate,
            format_float(op.size),
            format_float(op.intensity),
            format_float(op.red_intensity),
            format_float(op.green_intensity),
            format_float(op.blue_intensity),
            format_float(op.saturation),
            format_float(op.shadows),
            format_float(op.midtones),
            format_float(op.highlights),
            format_float(op.black_level),
            op.apply_only_through_alpha,
            op.invert_mask,
            format_float(op.mix),
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Grain",
        default_knobs,
        factory: || Arc::new(GrainNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::{MemoryGovernor, Time};

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn uniform_raster(bbox: BBox, color: [f32; 4]) -> Raster2D {
        let mut raster = Raster2D::new(
            tanova_render::Format::new("test", 256, 256, 1.0),
            bbox,
            Default::default(),
        );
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

    fn raster_with_depth(bbox: BBox, color: [f32; 4]) -> (Raster2D, Arc<TileBuffer>) {
        let mut raster = uniform_raster(bbox, color);
        let depth = Arc::new(TileBuffer::new_uniform(17.0));
        let mut plane = ChannelPlane::new();
        for tile in bbox.tile_coords() {
            plane.insert(tile, Arc::clone(&depth));
        }
        raster.insert_channel(Channel::DepthZ, plane);
        (raster, depth)
    }

    #[test]
    fn grain_is_deterministic_and_animates_by_frame() {
        let bbox = BBox::new(0, 0, 256, 256);
        let (input, depth) = raster_with_depth(bbox, [0.5, 0.5, 0.5, 1.0]);
        let mut ctx_one = EvalContext::new();
        ctx_one.insert(Time(1.0));
        let mut ctx_two = EvalContext::new();
        ctx_two.insert(Time(2.0));

        let first = GrainNode::new()
            .evaluate(&ctx_one, &[packet(input.clone())])
            .expect("grain");
        let repeat = GrainNode::new()
            .evaluate(&ctx_one, &[packet(input.clone())])
            .expect("grain");
        let second_frame = GrainNode::new()
            .evaluate(&ctx_two, &[packet(input.clone())])
            .expect("grain");
        let first_raster = first.get::<Raster2D>().expect("raster");
        let repeat_raster = repeat.get::<Raster2D>().expect("raster");
        let second_raster = second_frame.get::<Raster2D>().expect("raster");
        let sample_points = [(0, 0), (13, 7), (128, 192), (255, 255)];
        let mut frame_difference = false;
        for (x, y) in sample_points {
            let a = first_raster.sample_rgba(x, y);
            let b = repeat_raster.sample_rgba(x, y);
            let c = second_raster.sample_rgba(x, y);
            assert_eq!(a, b);
            if a != c {
                frame_difference = true;
            }
        }
        assert!(frame_difference);
        assert!(Arc::ptr_eq(
            &depth,
            first_raster
                .channel(&Channel::DepthZ)
                .expect("depth")
                .get(&TileCoord::new(0, 0))
                .expect("depth tile")
        ));

        let mut fixed_knobs = default_knobs();
        fixed_knobs.insert("animate", KnobValue::Bool(false));
        let fixed = GrainNode::from_knobs(fixed_knobs);
        let one = fixed
            .evaluate(&ctx_one, &[packet(input.clone())])
            .expect("fixed grain");
        let two = fixed
            .evaluate(&ctx_two, &[packet(input)])
            .expect("fixed grain");
        let one_raster = one.get::<Raster2D>().expect("raster");
        let two_raster = two.get::<Raster2D>().expect("raster");
        for (x, y) in sample_points {
            assert_eq!(one_raster.sample_rgba(x, y), two_raster.sample_rgba(x, y));
        }
    }

    #[test]
    fn grain_is_zero_mean_and_respects_saturation_and_channel_balance() {
        let bbox = BBox::new(0, 0, 256, 256);
        let input = uniform_raster(bbox, [0.5, 0.5, 0.5, 1.0]);
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));

        let grained = GrainNode::new()
            .evaluate(&ctx, &[packet(input.clone())])
            .expect("grain");
        let raster = grained.get::<Raster2D>().expect("raster");
        let mut sums = [0.0f64; 3];
        let mut samples = 0.0f64;
        for y in 0..64 {
            for x in 0..64 {
                let rgba = raster.sample_rgba(x, y);
                for channel in 0..3 {
                    sums[channel] += f64::from(rgba[channel] - 0.5);
                }
                samples += 1.0;
            }
        }
        for sum in sums {
            let mean = sum / samples;
            assert!(mean.abs() < 0.01, "grain mean drifted to {mean}");
        }

        let mut mono_knobs = default_knobs();
        mono_knobs.insert("saturation", KnobValue::Float(0.0));
        let mono = GrainNode::from_knobs(mono_knobs)
            .evaluate(&ctx, &[packet(input.clone())])
            .expect("mono grain");
        let mono_raster = mono.get::<Raster2D>().expect("raster");
        for (x, y) in [(0, 0), (37, 91), (200, 15), (255, 255)] {
            let rgba = mono_raster.sample_rgba(x, y);
            let dr = rgba[0] - 0.5;
            let dg = rgba[1] - 0.5;
            let db = rgba[2] - 0.5;
            assert!((dr - dg).abs() < 1e-6);
            assert!((dr - db).abs() < 1e-6);
        }

        let mut channel_knobs = default_knobs();
        channel_knobs.insert("saturation", KnobValue::Float(1.0));
        channel_knobs.insert("red_intensity", KnobValue::Float(2.0));
        channel_knobs.insert("green_intensity", KnobValue::Float(0.0));
        channel_knobs.insert("blue_intensity", KnobValue::Float(0.0));
        let channel = GrainNode::from_knobs(channel_knobs)
            .evaluate(&ctx, &[packet(input)])
            .expect("channel grain");
        let channel_raster = channel.get::<Raster2D>().expect("raster");
        let mut red_changed = false;
        for (x, y) in [(0, 0), (17, 29), (140, 200), (250, 10)] {
            let rgba = channel_raster.sample_rgba(x, y);
            assert_eq!(rgba[1], 0.5);
            assert_eq!(rgba[2], 0.5);
            if rgba[0] != 0.5 {
                red_changed = true;
            }
        }
        assert!(red_changed);
    }

    #[test]
    fn grain_alpha_mask_and_zero_copy_paths_work() {
        let bbox = BBox::new(0, 0, 256, 256);
        let governor = MemoryGovernor::new(0);
        let mut ctx = EvalContext::new();
        ctx.insert(governor.clone());
        ctx.insert(Time(1.0));

        let transparent = uniform_raster(bbox, [0.25, 0.5, 0.75, 0.0]);
        let skipped = GrainNode::new()
            .evaluate(&ctx, &[packet(transparent.clone())])
            .expect("transparent grain");
        let skipped_raster = skipped.get::<Raster2D>().expect("raster");
        assert_eq!(skipped_raster.sample_rgba(10, 10), [0.25, 0.5, 0.75, 0.0]);
        assert_eq!(governor.allocated_bytes(), 0);

        let mut dense_alpha_values = vec![0.0f32; TILE_PIXELS];
        for y in 0..TILE_SIZE as usize {
            for x in 0..TILE_SIZE as usize {
                if x < 32 {
                    dense_alpha_values[y * TILE_SIZE as usize + x] = 1.0;
                }
            }
        }
        let mut partial = uniform_raster(bbox, [0.5, 0.5, 0.5, 1.0]);
        let mut alpha_plane = ChannelPlane::new();
        alpha_plane.insert(
            TileCoord::new(0, 0),
            Arc::new(TileBuffer::from_vec(dense_alpha_values, None).expect("dense alpha")),
        );
        partial.insert_channel(Channel::RgbaAlpha, alpha_plane);
        let mut alpha_ctx = EvalContext::new();
        alpha_ctx.insert(Time(1.0));
        let mut strong_knobs = default_knobs();
        strong_knobs.insert("intensity", KnobValue::Float(1.0));
        let partial_out = GrainNode::from_knobs(strong_knobs)
            .evaluate(&alpha_ctx, &[packet(partial)])
            .expect("partial alpha grain");
        let partial_raster = partial_out.get::<Raster2D>().expect("raster");
        assert_eq!(partial_raster.sample_rgba(100, 100), [0.5, 0.5, 0.5, 0.0]);
        let mut opaque_changed = false;
        for y in 0..16 {
            for x in 0..16 {
                if partial_raster.sample_rgba(x, y)[0] != 0.5 {
                    opaque_changed = true;
                }
            }
        }
        assert!(opaque_changed);

        let mut zero_mix_knobs = default_knobs();
        zero_mix_knobs.insert("mix", KnobValue::Float(0.0));
        let zero_mix = GrainNode::from_knobs(zero_mix_knobs)
            .evaluate(&ctx, &[packet(transparent.clone())])
            .expect("zero mix");
        let zero_mix_raster = zero_mix.get::<Raster2D>().expect("raster");
        assert!(Arc::ptr_eq(
            transparent
                .channel(&Channel::RgbaRed)
                .expect("red")
                .get(&TileCoord::new(0, 0))
                .expect("tile"),
            zero_mix_raster
                .channel(&Channel::RgbaRed)
                .expect("red")
                .get(&TileCoord::new(0, 0))
                .expect("tile")
        ));

        let mut zero_intensity_knobs = default_knobs();
        zero_intensity_knobs.insert("intensity", KnobValue::Float(0.0));
        let zero_intensity = GrainNode::from_knobs(zero_intensity_knobs)
            .evaluate(&ctx, &[packet(transparent.clone())])
            .expect("zero intensity");
        let zero_intensity_raster = zero_intensity.get::<Raster2D>().expect("raster");
        assert!(Arc::ptr_eq(
            transparent
                .channel(&Channel::RgbaRed)
                .expect("red")
                .get(&TileCoord::new(0, 0))
                .expect("tile"),
            zero_intensity_raster
                .channel(&Channel::RgbaRed)
                .expect("red")
                .get(&TileCoord::new(0, 0))
                .expect("tile")
        ));

        let gray = uniform_raster(bbox, [0.5, 0.5, 0.5, 1.0]);
        let mask = uniform_raster(bbox, [1.0, 1.0, 1.0, 1.0]);
        let mut plain_ctx = EvalContext::new();
        plain_ctx.insert(Time(1.0));
        let mut invert_without_mask = default_knobs();
        invert_without_mask.insert("invert_mask", KnobValue::Bool(true));
        let no_mask_out = GrainNode::from_knobs(invert_without_mask.clone())
            .evaluate(&plain_ctx, &[packet(gray.clone())])
            .expect("no mask inverted");
        let ordinary_out = GrainNode::new()
            .evaluate(&plain_ctx, &[packet(gray.clone())])
            .expect("ordinary");
        let no_mask_raster = no_mask_out.get::<Raster2D>().expect("raster");
        let ordinary_raster = ordinary_out.get::<Raster2D>().expect("raster");
        assert_eq!(
            no_mask_raster.sample_rgba(12, 34),
            ordinary_raster.sample_rgba(12, 34)
        );

        let with_mask_out = GrainNode::from_knobs(invert_without_mask)
            .evaluate(&plain_ctx, &[packet(gray.clone()), packet(mask)])
            .expect("masked inverted");
        let with_mask_raster = with_mask_out.get::<Raster2D>().expect("raster");
        assert_eq!(with_mask_raster.sample_rgba(12, 34), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn grain_handles_extreme_hdr_and_negative_pixels_finitely() {
        let bbox = BBox::new(0, 0, 256, 256);
        let input = uniform_raster(bbox, [100.0, -0.25, 2.5, 1.0]);
        let mut knobs = default_knobs();
        knobs.insert("intensity", KnobValue::Float(2.0));
        knobs.insert("shadows", KnobValue::Float(2.0));
        knobs.insert("midtones", KnobValue::Float(2.0));
        knobs.insert("highlights", KnobValue::Float(2.0));
        knobs.insert("black_level", KnobValue::Float(0.5));
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));
        let output = GrainNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(input)])
            .expect("hdr grain");
        let raster = output.get::<Raster2D>().expect("raster");
        for (x, y) in [(0, 0), (13, 77), (200, 200), (255, 255)] {
            let rgba = raster.sample_rgba(x, y);
            assert!(rgba.into_iter().all(f32::is_finite));
            assert_eq!(rgba[3], 1.0);
        }
    }
}
