//! `Keyer`: luminance / saturation / channel keying with a four-point range.
//!
//! Port 0 is the image, port 1 is an optional mask. The matte is built from a
//! scalar key metric, soft-clipped through `range_a`..`range_d`, optionally
//! inverted, and written either to alpha (RGB is inherited by `Arc` clone) or
//! across all four RGBA channels.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::ops::{uniform_mask_value, uniform_rgba};
use tanova_render::{
    Channel, ChannelPlane, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    is_rgba_channel, mask_value, parallel_map_ordered,
};

use crate::util::{bool_knob, float_knob, format_float, raster_input, text_knob};

/// Default key metric.
pub const DEFAULT_OPERATION: &str = "luminance";

/// Default lower ramp start.
pub const DEFAULT_RANGE_A: f32 = 0.0;

/// Default lower ramp end.
pub const DEFAULT_RANGE_B: f32 = 1.0;

/// Default upper ramp start.
pub const DEFAULT_RANGE_C: f32 = 1.0;

/// Default upper ramp end.
pub const DEFAULT_RANGE_D: f32 = 1.0;

/// Default output mode.
pub const DEFAULT_OUTPUT: &str = "alpha";

/// Default blend amount.
pub const DEFAULT_MIX: f32 = 1.0;

/// Default knob values for a fresh [`KeyerNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(8);
    knobs.insert("operation", KnobValue::Text(DEFAULT_OPERATION.to_string()));
    knobs.insert("range_a", KnobValue::Float(DEFAULT_RANGE_A as f64));
    knobs.insert("range_b", KnobValue::Float(DEFAULT_RANGE_B as f64));
    knobs.insert("range_c", KnobValue::Float(DEFAULT_RANGE_C as f64));
    knobs.insert("range_d", KnobValue::Float(DEFAULT_RANGE_D as f64));
    knobs.insert("invert", KnobValue::Bool(false));
    knobs.insert("output", KnobValue::Text(DEFAULT_OUTPUT.to_string()));
    knobs.insert("mix", KnobValue::Float(DEFAULT_MIX as f64));
    knobs
}

/// A Nuke-style luminance / saturation / channel keyer cartridge.
#[derive(Debug, Clone)]
pub struct KeyerNode {
    knobs: KnobTable,
}

impl Default for KeyerNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl KeyerNode {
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

fn sanitize(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

enum KeyOperation {
    Luminance,
    Saturation,
    Red,
    Green,
    Blue,
    Max,
    Min,
}

struct KeyerOp {
    operation: KeyOperation,
    range: [f64; 4],
    invert: bool,
    rgba_output: bool,
    mix: f32,
}

impl KeyerOp {
    fn from_knobs(knobs: &KnobTable) -> Result<Self, NodeError> {
        let operation = text_knob(knobs, "operation", DEFAULT_OPERATION);
        let operation = match operation.trim().to_ascii_lowercase().as_str() {
            "luminance" => KeyOperation::Luminance,
            "saturation" => KeyOperation::Saturation,
            "red" => KeyOperation::Red,
            "green" => KeyOperation::Green,
            "blue" => KeyOperation::Blue,
            "max" => KeyOperation::Max,
            "min" => KeyOperation::Min,
            _ => {
                return Err(NodeError::InvalidKnob {
                    knob: "operation".into(),
                    reason: format!("unknown Keyer operation {operation:?}"),
                });
            }
        };
        let output = text_knob(knobs, "output", DEFAULT_OUTPUT);
        let rgba_output = match output.trim().to_ascii_lowercase().as_str() {
            "alpha" => false,
            "rgba" => true,
            _ => {
                return Err(NodeError::InvalidKnob {
                    knob: "output".into(),
                    reason: format!("unknown Keyer output {output:?}"),
                });
            }
        };
        let [a, b, c, d] = [
            float_knob(knobs, "range_a", DEFAULT_RANGE_A),
            float_knob(knobs, "range_b", DEFAULT_RANGE_B),
            float_knob(knobs, "range_c", DEFAULT_RANGE_C),
            float_knob(knobs, "range_d", DEFAULT_RANGE_D),
        ]
        .map(|value| f64::from(sanitize(value)));
        let b = b.max(a);
        let c = c.max(b);
        Ok(Self {
            operation,
            range: [a, b, c, d.max(c)],
            invert: bool_knob(knobs, "invert", false),
            rgba_output,
            mix: sanitize(float_knob(knobs, "mix", DEFAULT_MIX)).clamp(0.0, 1.0),
        })
    }

    /// Applies the four-point trapezoidal range to one key value.
    fn range(&self, value: f64) -> f32 {
        let [a, b, c, d] = self.range;
        let value = if value <= a {
            0.0
        } else if value < b {
            (value - a) / (b - a)
        } else if d <= c + 1e-6 || value <= c {
            // Equal upper points create an open-top ramp.
            1.0
        } else if value < d {
            1.0 - (value - c) / (d - c)
        } else {
            0.0
        };
        value as f32
    }

    /// Builds the matte for one sanitized pixel.
    fn matte(&self, rgb: [f32; 3]) -> f32 {
        let [r, g, b] = rgb.map(|value| f64::from(sanitize(value)));
        let value = match self.operation {
            KeyOperation::Luminance => 0.2126 * r + 0.7152 * g + 0.0722 * b,
            KeyOperation::Saturation => {
                let high = r.max(g).max(b);
                let low = r.min(g).min(b).max(0.0);
                if high > 1e-6 {
                    (high - low) / high
                } else {
                    0.0
                }
            }
            KeyOperation::Red => r,
            KeyOperation::Green => g,
            KeyOperation::Blue => b,
            KeyOperation::Max => r.max(g).max(b),
            KeyOperation::Min => r.min(g).min(b),
        };
        let matte = self.range(value);
        if self.invert { 1.0 - matte } else { matte }
    }
}

enum KeyerTile {
    Uniform {
        alpha: f32,
        rgb: Option<[f32; 3]>,
    },
    Dense {
        alpha: Vec<f32>,
        rgb: Option<[Vec<f32>; 3]>,
    },
}

/// Blends one channel toward the matte, keeping every value finite.
fn blend_channel(original: f32, matte: f32, weight: f32) -> f32 {
    let original = sanitize(original);
    let weight = f64::from(weight);
    (f64::from(original) * (1.0 - weight) + f64::from(matte) * weight) as f32
}

impl NodeTrait for KeyerNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("in"))?;
        let mask = raster_input(inputs, 1);
        let op = KeyerOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs))?;

        if op.mix <= 0.0 {
            return Ok(inputs[0].clone());
        }
        let rgba_output = op.rgba_output;

        let mut output = Raster2D::new(input.format.clone(), input.bbox, input.edge_mode);
        for (channel, plane) in &input.channels {
            if !is_rgba_channel(channel) {
                output.insert_channel(channel.clone(), plane.clone());
            }
        }
        if !rgba_output {
            // `alpha` mode keeps the original RGB planes, shared by `Arc`.
            for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
                if let Some(plane) = input.channel(&channel) {
                    output.insert_channel(channel, plane.clone());
                }
            }
        }

        let tiles = input.bbox.tile_coords();
        let compute = |tile: &TileCoord| -> Result<(TileCoord, KeyerTile), NodeError> {
            let region = tile.to_bbox().intersection(&input.bbox);
            if let (Some([r, g, b, base_alpha]), Some(mask_factor)) = (
                uniform_rgba(input, *tile, region),
                uniform_mask_value(mask, *tile, region),
            ) {
                let matte = op.matte([r, g, b]);
                let weight = op.mix * sanitize(mask_factor).clamp(0.0, 1.0);
                let alpha = blend_channel(base_alpha, matte, weight).clamp(0.0, 1.0);
                let rgb = rgba_output.then(|| {
                    [
                        blend_channel(r, matte, weight),
                        blend_channel(g, matte, weight),
                        blend_channel(b, matte, weight),
                    ]
                });
                return Ok((*tile, KeyerTile::Uniform { alpha, rgb }));
            }

            let bounds = tile.to_bbox();
            let mut alpha = Vec::with_capacity(TILE_PIXELS);
            let mut rgb: Option<[Vec<f32>; 3]> =
                rgba_output.then(|| std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS)));
            for y in 0..TILE_SIZE as i32 {
                for x in 0..TILE_SIZE as i32 {
                    let world_x = bounds.min_x + x;
                    let world_y = bounds.min_y + y;
                    let [r, g, b, base_alpha] = input.sample_rgba(world_x, world_y);
                    let matte = op.matte([r, g, b]);
                    let weight =
                        op.mix * sanitize(mask_value(mask, world_x, world_y)).clamp(0.0, 1.0);
                    alpha.push(blend_channel(base_alpha, matte, weight).clamp(0.0, 1.0));
                    if let Some(rgb) = rgb.as_mut() {
                        rgb[0].push(blend_channel(r, matte, weight));
                        rgb[1].push(blend_channel(g, matte, weight));
                        rgb[2].push(blend_channel(b, matte, weight));
                    }
                }
            }
            Ok((*tile, KeyerTile::Dense { alpha, rgb }))
        };

        let results = parallel_map_ordered(&tiles, compute)?;
        let mut alpha_plane = ChannelPlane::new();
        let mut red_plane = ChannelPlane::new();
        let mut green_plane = ChannelPlane::new();
        let mut blue_plane = ChannelPlane::new();
        for (tile, result) in results {
            match result {
                KeyerTile::Uniform { alpha, rgb } => {
                    alpha_plane.insert(tile, Arc::new(TileBuffer::new_uniform(alpha)));
                    if let Some([r, g, b]) = rgb {
                        red_plane.insert(tile, Arc::new(TileBuffer::new_uniform(r)));
                        green_plane.insert(tile, Arc::new(TileBuffer::new_uniform(g)));
                        blue_plane.insert(tile, Arc::new(TileBuffer::new_uniform(b)));
                    }
                }
                KeyerTile::Dense { alpha, rgb } => {
                    alpha_plane.insert(
                        tile,
                        Arc::new(TileBuffer::from_vec_or_uniform(alpha, ctx.governor())?),
                    );
                    if let Some([r, g, b]) = rgb {
                        red_plane.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(r, ctx.governor())?),
                        );
                        green_plane.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(g, ctx.governor())?),
                        );
                        blue_plane.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(b, ctx.governor())?),
                        );
                    }
                }
            }
        }
        if rgba_output {
            output.insert_channel(Channel::RgbaRed, red_plane);
            output.insert_channel(Channel::RgbaGreen, green_plane);
            output.insert_channel(Channel::RgbaBlue, blue_plane);
        }
        output.insert_channel(Channel::RgbaAlpha, alpha_plane);

        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        format!(
            "Keyer {{\n operation \"{}\"\n range_a {}\n range_b {}\n range_c {}\n range_d {}\n invert {}\n output \"{}\"\n mix {}\n}}",
            text_knob(&self.knobs, "operation", DEFAULT_OPERATION),
            format_float(float_knob(&self.knobs, "range_a", DEFAULT_RANGE_A)),
            format_float(float_knob(&self.knobs, "range_b", DEFAULT_RANGE_B)),
            format_float(float_knob(&self.knobs, "range_c", DEFAULT_RANGE_C)),
            format_float(float_knob(&self.knobs, "range_d", DEFAULT_RANGE_D)),
            bool_knob(&self.knobs, "invert", false),
            text_knob(&self.knobs, "output", DEFAULT_OUTPUT),
            format_float(float_knob(&self.knobs, "mix", DEFAULT_MIX)),
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(KeyerNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Keyer",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{Format, Raster2D};

    fn uniform_plane(value: f32) -> ChannelPlane {
        let mut plane = ChannelPlane::new();
        plane.insert(
            TileCoord::new(0, 0),
            Arc::new(TileBuffer::new_uniform(value)),
        );
        plane
    }

    fn uniform_raster(rgba: [f32; 4], aovs: &[(Channel, f32)]) -> Raster2D {
        let mut raster = Raster2D::for_format(Format::new("keyer", 4, 4, 1.0));
        for (channel, value) in [
            (Channel::RgbaRed, rgba[0]),
            (Channel::RgbaGreen, rgba[1]),
            (Channel::RgbaBlue, rgba[2]),
            (Channel::RgbaAlpha, rgba[3]),
        ] {
            raster.insert_channel(channel, uniform_plane(value));
        }
        for (channel, value) in aovs {
            raster.insert_channel(channel.clone(), uniform_plane(*value));
        }
        raster
    }

    /// One pixel per value, written through a dense tile so the sampled path runs.
    fn raster(pixels: &[[f32; 4]]) -> Raster2D {
        let mut raster = Raster2D::for_format(Format::new("keyer", pixels.len() as u32, 1, 1.0));
        for (x, rgba) in pixels.iter().enumerate() {
            for (channel, value) in [
                (Channel::RgbaRed, rgba[0]),
                (Channel::RgbaGreen, rgba[1]),
                (Channel::RgbaBlue, rgba[2]),
                (Channel::RgbaAlpha, rgba[3]),
            ] {
                raster
                    .set_pixel(channel, x as i32, 0, value, None)
                    .expect("fixture pixel");
            }
        }
        raster
    }

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn evaluate(knobs: KnobTable, inputs: &[Packet]) -> Raster2D {
        let output = KeyerNode::from_knobs(knobs)
            .evaluate(&EvalContext::new(), inputs)
            .expect("keyer should evaluate");
        output.get::<Raster2D>().cloned().expect("raster")
    }

    fn tile(raster: &Raster2D, channel: &Channel) -> Arc<TileBuffer> {
        Arc::clone(
            raster
                .channel(channel)
                .expect("plane")
                .get(&TileCoord::new(0, 0))
                .expect("tile"),
        )
    }

    fn sweep(mut knobs: KnobTable, values: &[f32]) -> Vec<f32> {
        knobs.insert("operation", KnobValue::Text("red".into()));
        let pixels: Vec<[f32; 4]> = values.iter().map(|&v| [v, 0.0, 0.0, 1.0]).collect();
        let output = evaluate(knobs, &[packet(raster(&pixels))]);
        (0..values.len())
            .map(|x| output.sample(&Channel::RgbaAlpha, x as i32, 0))
            .collect()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "pixel {index}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn luminance_writes_alpha_and_shares_rgb_and_aovs() {
        let input = uniform_raster([0.5, 0.5, 0.5, 1.0], &[(Channel::DepthZ, 9.0)]);
        let red = tile(&input, &Channel::RgbaRed);
        let depth = tile(&input, &Channel::DepthZ);

        let output = evaluate(default_knobs(), &[packet(input)]);

        assert!((output.sample(&Channel::RgbaAlpha, 0, 0) - 0.5).abs() < 1e-5);
        assert!(Arc::ptr_eq(&red, &tile(&output, &Channel::RgbaRed)));
        assert!(Arc::ptr_eq(&depth, &tile(&output, &Channel::DepthZ)));
    }

    #[test]
    fn saturation_is_finite_on_negative_and_super_bright_hdr() {
        let pixels = [
            [1.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5, 1.0],
            [-2.5, 0.0, 25.0, 1.0],
        ];
        let mut knobs = default_knobs();
        knobs.insert("operation", KnobValue::Text("saturation".into()));
        let output = evaluate(knobs, &[packet(raster(&pixels))]);
        let alpha: Vec<f32> = (0..3)
            .map(|x| output.sample(&Channel::RgbaAlpha, x, 0))
            .collect();
        assert_close(&alpha, &[1.0, 0.0, 1.0]);
        assert!(alpha.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn every_channel_operation_extracts_its_metric() {
        let pixel = [[0.2, 0.5, 0.8, 1.0]];
        for (operation, expected) in [
            ("red", 0.2),
            ("green", 0.5),
            ("blue", 0.8),
            ("max", 0.8),
            ("min", 0.2),
        ] {
            let mut knobs = default_knobs();
            knobs.insert("operation", KnobValue::Text(operation.into()));
            let output = evaluate(knobs, &[packet(raster(&pixel))]);
            let alpha = output.sample(&Channel::RgbaAlpha, 0, 0);
            assert!((alpha - expected).abs() < 1e-5, "{operation}: {alpha}");
        }
    }

    #[test]
    fn default_range_is_an_open_top_ramp() {
        let ramp = sweep(default_knobs(), &[0.0, 0.25, 1.0, 2.0]);
        assert_close(&ramp, &[0.0, 0.25, 1.0, 1.0]);
    }

    #[test]
    fn four_point_range_is_a_band_pass() {
        let mut knobs = default_knobs();
        for (name, value) in [
            ("range_a", 0.2),
            ("range_b", 0.6),
            ("range_c", 0.8),
            ("range_d", 0.95),
        ] {
            knobs.insert(name, KnobValue::Float(value));
        }
        let band = sweep(knobs, &[0.1, 0.4, 0.7, 0.875, 0.99]);
        assert_close(&band, &[0.0, 0.5, 1.0, 0.5, 0.0]);
    }

    #[test]
    fn invert_flips_the_matte() {
        let mut knobs = default_knobs();
        knobs.insert("invert", KnobValue::Bool(true));
        assert_close(&sweep(knobs, &[0.25, 1.0]), &[0.75, 0.0]);
    }

    #[test]
    fn rgba_output_writes_the_matte_to_every_channel() {
        let input = uniform_raster([0.2, 0.4, 0.6, 0.5], &[]);
        let luma = 0.2126 * 0.2 + 0.7152 * 0.4 + 0.0722 * 0.6;

        let mut knobs = default_knobs();
        knobs.insert("output", KnobValue::Text("rgba".into()));
        let output = evaluate(knobs, &[packet(input)]);

        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let value = output.sample(&channel, 0, 0);
            assert!((value - luma).abs() < 1e-5, "{channel:?}: {value}");
        }
    }

    #[test]
    fn mix_and_mask_blend_against_the_original_alpha() {
        let input = uniform_raster([0.4, 0.4, 0.4, 0.2], &[]);
        let source_alpha = tile(&input, &Channel::RgbaAlpha);
        let mask = uniform_raster([1.0, 1.0, 1.0, 0.5], &[]);

        let output = evaluate(default_knobs(), &[packet(input), packet(mask)]);
        // matte 0.4, weight 0.5 -> 0.2 + (0.4 - 0.2) * 0.5
        assert!((output.sample(&Channel::RgbaAlpha, 0, 0) - 0.3).abs() < 1e-5);
        assert!(!Arc::ptr_eq(
            &source_alpha,
            &tile(&output, &Channel::RgbaAlpha)
        ));

        let mut knobs = default_knobs();
        knobs.insert("mix", KnobValue::Float(0.0));
        let input = uniform_raster([0.4, 0.4, 0.4, 0.2], &[]);
        let untouched = evaluate(knobs, &[packet(input.clone())]);
        assert!(Arc::ptr_eq(
            &tile(&input, &Channel::RgbaAlpha),
            &tile(&untouched, &Channel::RgbaAlpha)
        ));
    }

    #[test]
    fn keyer_rejects_invalid_enum_choices_and_keeps_extreme_ranges_finite() {
        let image = [packet(raster(&[[f32::MAX / 2.0, 0.0, 0.0, 1.0]]))];
        for name in ["operation", "output"] {
            let mut knobs = default_knobs();
            knobs.insert(name, KnobValue::Text("invalid".into()));
            assert!(matches!(
                KeyerNode::from_knobs(knobs).evaluate(&EvalContext::new(), &image),
                Err(NodeError::InvalidKnob { knob, .. }) if knob == name
            ));
        }
        let mut knobs = default_knobs();
        knobs.insert("operation", KnobValue::Text("red".into()));
        knobs.insert("output", KnobValue::Text("rgba".into()));
        knobs.insert("range_a", KnobValue::Float(-f64::from(f32::MAX)));
        knobs.insert("range_b", KnobValue::Float(f64::from(f32::MAX)));
        assert_eq!(evaluate(knobs, &image).sample_rgba(0, 0), [0.75; 4]);
    }

    #[test]
    fn serializes_every_knob() {
        let text = KeyerNode::new().serialize_to_tcl();
        for token in [
            "operation \"luminance\"",
            "range_a 0.0",
            "range_b 1.0",
            "range_c 1.0",
            "range_d 1.0",
            "invert false",
            "output \"alpha\"",
            "mix 1.0",
        ] {
            assert!(text.contains(token), "missing {token} in {text}");
        }
    }
}
