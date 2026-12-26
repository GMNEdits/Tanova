//! Nuke-style ColorCorrect cartridge with governed tiles and zero-copy AOVs.
use crate::util::{float_knob, raster_input};
use std::sync::Arc;
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::ops::{uniform_mask_value, uniform_rgba};
use tanova_render::{Channel, ChannelPlane, TILE_PIXELS, TILE_SIZE, TileBuffer};
/// Default knob values for a fresh cartridge.
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::new();
    knobs.insert("saturation", KnobValue::Float(1.0));
    knobs.insert("contrast", KnobValue::Float(1.0));
    knobs.insert("gamma", KnobValue::Float(1.0));
    knobs.insert("gain", KnobValue::Float(1.0));
    knobs.insert("offset", KnobValue::Float(0.0));
    knobs.insert("unpremult", KnobValue::Bool(false));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}
/// Nuke-style `ColorCorrect` image operation.
#[derive(Debug, Clone)]
pub struct ColorCorrectNode {
    knobs: KnobTable,
}
impl Default for ColorCorrectNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}
impl ColorCorrectNode {
    /// Creates a node with default knobs.
    pub fn new() -> Self {
        Self::default()
    }
    /// Creates a node over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }
    /// Borrows the stored knobs; evaluation honors live context overrides.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}
/// Parsed parameters; pixel evaluation never accesses a knob table.
#[derive(Debug, Clone, Copy)]
pub struct ColorCorrectOp {
    pub saturation: f32,
    pub contrast: f32,
    pub gamma: f32,
    pub gain: f32,
    pub offset: f32,
    pub unpremult: bool,
    pub mix: f32,
    inverse_gamma: f32,
}
fn finite_rgb(value: f64) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
    }
}

impl ColorCorrectOp {
    pub fn from_knobs(knobs: &KnobTable) -> Self {
        let gamma = float_knob(knobs, "gamma", 1.0);
        Self {
            saturation: float_knob(knobs, "saturation", 1.0),
            contrast: float_knob(knobs, "contrast", 1.0),
            gamma,
            gain: float_knob(knobs, "gain", 1.0),
            offset: float_knob(knobs, "offset", 0.0),
            unpremult: crate::util::bool_knob(knobs, "unpremult", false),
            mix: float_knob(knobs, "mix", 1.0),
            inverse_gamma: if gamma > 1e-6 { 1.0 / gamma } else { 1.0 },
        }
    }
    pub fn apply_pixel(&self, rgba: [f32; 4], mask: f32) -> [f32; 4] {
        let alpha = rgba[3];
        let mix = (self.mix * mask).clamp(0.0, 1.0);
        // Exact endpoints: mix 0.0 returns the original pixel; mix 1.0 returns
        // the processed result directly (no round-trip drift).
        if mix <= 0.0 {
            return rgba;
        }

        let unpremultiply = self.unpremult;
        let alpha_invalid = alpha == 0.0 || !alpha.is_finite();
        let mut work = [rgba[0], rgba[1], rgba[2]];
        if unpremultiply {
            if alpha_invalid {
                work = [0.0, 0.0, 0.0];
            } else {
                work = std::array::from_fn(|c| {
                    let q = rgba[c] / alpha;
                    if q.is_finite() { q } else { rgba[c] }
                });
            }
        }

        let luma = 0.2126 * work[0] + 0.7152 * work[1] + 0.0722 * work[2];
        let mut graded = work;
        for value in &mut graded {
            let saturated = f64::from(luma)
                + (f64::from(*value) - f64::from(luma)) * f64::from(self.saturation);
            let mut corrected = 0.18 + (saturated - 0.18) * f64::from(self.contrast);
            if corrected > 0.0 && self.gamma > 1e-6 {
                // Bound the power before gain so even a zero gain stays finite.
                corrected = corrected
                    .powf(f64::from(self.inverse_gamma))
                    .min(f64::from(f32::MAX));
            }
            corrected = corrected * f64::from(self.gain) + f64::from(self.offset);
            if unpremultiply && !alpha_invalid {
                corrected *= f64::from(alpha);
            }
            *value = finite_rgb(corrected);
        }

        // Always repremultiply: `offset`/`gain` can never leak RGB onto
        // transparent or non-finite alpha pixels because the processed RGB is
        // forced to `[0, 0, 0]` there.
        if unpremultiply && alpha_invalid {
            graded = [0.0; 3];
        }

        if mix >= 1.0 {
            return [graded[0], graded[1], graded[2], alpha];
        }
        let mut out = rgba;
        for c in 0..3 {
            out[c] = finite_rgb(
                f64::from(rgba[c]) * (1.0 - f64::from(mix)) + f64::from(graded[c]) * f64::from(mix),
            );
        }
        out
    }
}
impl NodeTrait for ColorCorrectNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let mask = raster_input(inputs, 1);
        let op = ColorCorrectOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        // Untouched alpha and AOV tiles retain their original Arcs.
        let mut output = input.clone();
        let active = [true, true, true, false];
        let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        if op.mix == 0.0 || !active.iter().any(|&enabled| enabled) {
            return Ok(crate::util::raster_packet(output));
        }
        let roi = crate::blur::raster_roi(ctx, input.format.to_bbox());
        for tile in tanova_render::tile_coords_for_roi(input.bbox, roi) {
            let region = tile.to_bbox().intersection(&input.bbox);
            let uniform =
                uniform_rgba(input, tile, region).zip(uniform_mask_value(mask, tile, region));
            if let Some((rgba, factor)) = uniform {
                let out = op.apply_pixel(rgba, factor);
                for c in 0..4 {
                    if active[c] {
                        planes[c].insert(tile, Arc::new(TileBuffer::new_uniform(out[c])));
                    }
                }
                continue;
            }
            // Gather all active planes in one pass: sample and evaluate each pixel once.
            let mut values: [Vec<f32>; 4] = std::array::from_fn(|c| {
                if active[c] {
                    Vec::with_capacity(TILE_PIXELS)
                } else {
                    Vec::new()
                }
            });
            let bounds = tile.to_bbox();
            for y in 0..TILE_SIZE {
                for x in 0..TILE_SIZE {
                    let wx = bounds.min_x + x as i32;
                    let wy = bounds.min_y + y as i32;
                    let rgba = input.sample_rgba(wx, wy);
                    let factor = tanova_render::mask_value(mask, wx, wy);
                    let out = op.apply_pixel(rgba, factor);
                    for c in 0..4 {
                        if active[c] {
                            values[c].push(out[c]);
                        }
                    }
                }
            }
            for c in 0..4 {
                if active[c] {
                    let buffer =
                        TileBuffer::from_vec(std::mem::take(&mut values[c]), ctx.governor())?;
                    planes[c].insert(tile, Arc::new(buffer));
                }
            }
        }
        for (c, channel) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .enumerate()
        {
            if active[c] {
                output.insert_channel(channel, std::mem::take(&mut planes[c]));
            }
        }
        Ok(crate::util::raster_packet(output))
    }
    fn serialize_to_tcl(&self) -> String {
        let op = ColorCorrectOp::from_knobs(&self.knobs);
        format!(
            "ColorCorrect {{\n saturation {}\n contrast {}\n gamma {}\n gain {}\n offset {}\n unpremult {}\n mix {}\n}}",
            crate::util::format_float(op.saturation),
            crate::util::format_float(op.contrast),
            crate::util::format_float(op.gamma),
            crate::util::format_float(op.gain),
            crate::util::format_float(op.offset),
            op.unpremult,
            crate::util::format_float(op.mix)
        )
    }
}
fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(ColorCorrectNode::new())
}
inventory::submit! { NodeCartridgeDescriptor { kind: "ColorCorrect", default_knobs, factory } }

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::MemoryGovernor;
    use tanova_render::{BBox, Format, Raster2D, TileCoord};
    fn input(color: [f32; 4]) -> Packet {
        let mut raster = Raster2D::new(
            Format::new("test", 256, 256, 1.0),
            BBox::new(0, 0, 256, 256),
            Default::default(),
        );
        for (c, v) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
            Channel::DepthZ,
        ]
        .into_iter()
        .zip(color.into_iter().chain([42.0]))
        {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(v)));
            raster.insert_channel(c, plane);
        }
        let mut p = Packet::new();
        p.insert(raster);
        p
    }
    #[test]
    fn saturation_and_negative_gamma_are_safe() {
        let mut knobs = default_knobs();
        knobs.insert("saturation", KnobValue::Float(0.0));
        let p = ColorCorrectNode::from_knobs(knobs)
            .evaluate(&EvalContext::new(), &[input([1.0, 0.0, 0.0, 0.5])])
            .unwrap();
        for c in &p.get::<Raster2D>().unwrap().sample_rgba(0, 0)[..3] {
            assert!((*c - 0.2126).abs() < 1e-6);
        }
        let mut knobs = default_knobs();
        knobs.insert("gamma", KnobValue::Float(2.2));
        let p = ColorCorrectNode::from_knobs(knobs)
            .evaluate(&EvalContext::new(), &[input([-0.5, -0.2, -1.0, 0.0])])
            .unwrap();
        for (actual, expected) in p
            .get::<Raster2D>()
            .unwrap()
            .sample_rgba(0, 0)
            .into_iter()
            .zip([-0.5, -0.2, -1.0, 0.0])
        {
            assert!(actual.is_finite());
            assert!((actual - expected).abs() < 1e-6);
        }
    }
    #[test]
    fn correction_order_unpremult_and_mask_mix() {
        let mut knobs = default_knobs();
        knobs.insert("unpremult", KnobValue::Bool(true));
        knobs.insert("contrast", KnobValue::Float(2.0));
        knobs.insert("gamma", KnobValue::Float(2.0));
        knobs.insert("gain", KnobValue::Float(1.5));
        knobs.insert("offset", KnobValue::Float(0.1));
        knobs.insert("mix", KnobValue::Float(0.5));
        let rgba = [0.25, 0.25, 0.25, 0.5];
        let corrected = ((0.18_f32 + (0.5 - 0.18) * 2.0).sqrt() * 1.5 + 0.1) * 0.5;
        let result = ColorCorrectOp::from_knobs(&knobs).apply_pixel(rgba, 0.5);
        assert!((result[0] - (0.25 + (corrected - 0.25) * 0.25)).abs() < 1e-6);
        assert_eq!(result[3], rgba[3]);
        assert_eq!(
            ColorCorrectOp::from_knobs(&knobs).apply_pixel(rgba, -1.0),
            rgba
        );
        knobs.insert("gamma", KnobValue::Float(0.0));
        assert!(
            ColorCorrectOp::from_knobs(&knobs)
                .apply_pixel(rgba, 1.0)
                .into_iter()
                .all(f32::is_finite)
        );
    }
    #[test]
    fn uniform_costs_zero() {
        let governor = MemoryGovernor::new(0);
        let mut ctx = EvalContext::new();
        ctx.insert(governor.clone());
        let p = ColorCorrectNode::new()
            .evaluate(&ctx, &[input([0.2, 0.4, 0.8, 0.5])])
            .unwrap();
        assert_eq!(governor.allocated_bytes(), 0);
        assert!(
            p.get::<Raster2D>()
                .unwrap()
                .channels
                .values()
                .all(|p| p.iter().all(|(_, b)| b.is_uniform().is_some()))
        );
    }

    #[test]
    fn color_correct_culls_tiles_to_viewport_roi() {
        use tanova_kernel::{EvalContext, ViewportRoi};
        use tanova_render::{Channel, Format, Raster2D, TileBuffer};

        let format = Format::new("CC_ROI", 512, 512, 1.0);
        let mut src = Raster2D::for_format(format);
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = tanova_render::ChannelPlane::new();
            for tile in src.bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.5)));
            }
            src.insert_channel(channel, plane);
        }

        let mut knobs = default_knobs();
        knobs.insert("gain", KnobValue::Color([2.0, 2.0, 2.0, 1.0]));
        let node = ColorCorrectNode::from_knobs(knobs);

        let mut ctx = EvalContext::new();
        ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
        });
        let out = node
            .evaluate(&ctx, &[crate::util::raster_packet(src)])
            .expect("color_correct roi evaluate");
        let raster = out.get::<Raster2D>().expect("output raster");
        let red_plane = raster.channel(&Channel::RgbaRed).expect("red plane");
        assert_eq!(
            red_plane.len(),
            1,
            "only the single 256x256 tile inside ViewportRoi should be evaluated"
        );
    }
}
