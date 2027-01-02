//! Nuke-style ColorCorrect cartridge with governed tiles and zero-copy AOVs.
use crate::util::{float_knob, raster_input};
use std::sync::Arc;
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::ops::{try_mask_value, uniform_mask_value, uniform_rgba};
use tanova_render::{
    BBox, Channel, ChannelPlane, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    parallel_map_ordered, tile_coords_for_roi,
};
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
    apply_gamma: bool,
    saturation_f64: f64,
    contrast_f64: f64,
    gain_f64: f64,
    offset_f64: f64,
    inverse_gamma_f64: f64,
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
        let saturation = float_knob(knobs, "saturation", 1.0);
        let contrast = float_knob(knobs, "contrast", 1.0);
        let gamma = float_knob(knobs, "gamma", 1.0);
        let gain = float_knob(knobs, "gain", 1.0);
        let offset = float_knob(knobs, "offset", 0.0);
        let apply_gamma = gamma > 1e-6 && (gamma - 1.0).abs() > 1e-6;
        Self {
            saturation,
            contrast,
            gamma,
            gain,
            offset,
            unpremult: crate::util::bool_knob(knobs, "unpremult", false),
            mix: float_knob(knobs, "mix", 1.0),
            apply_gamma,
            saturation_f64: f64::from(saturation),
            contrast_f64: f64::from(contrast),
            gain_f64: f64::from(gain),
            offset_f64: f64::from(offset),
            inverse_gamma_f64: if gamma > 1e-6 {
                1.0 / f64::from(gamma)
            } else {
                1.0
            },
        }
    }
    #[inline]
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
        let luma_f64 = f64::from(luma);
        let mut graded = work;
        for value in &mut graded {
            let saturated = luma_f64 + (f64::from(*value) - luma_f64) * self.saturation_f64;
            let mut corrected = 0.18 + (saturated - 0.18) * self.contrast_f64;
            if self.apply_gamma && corrected > 0.0 {
                corrected = corrected.powf(self.inverse_gamma_f64);
            }
            // Bound the power before gain so even a zero gain stays finite.
            corrected = corrected.min(f64::from(f32::MAX));
            corrected = corrected * self.gain_f64 + self.offset_f64;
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

    /// RGB-only full-mix path matching `apply_pixel([r, g, b, alpha], 1.0)`
    /// bit-for-bit when unpremult and masking are inactive.
    #[inline(always)]
    pub fn apply_rgb_full_mix(&self, rgb: [f32; 3]) -> [f32; 3] {
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let luma_f64 = f64::from(luma);
        let mut graded = rgb;
        for value in &mut graded {
            let saturated = luma_f64 + (f64::from(*value) - luma_f64) * self.saturation_f64;
            let mut corrected = 0.18 + (saturated - 0.18) * self.contrast_f64;
            if self.apply_gamma && corrected > 0.0 {
                corrected = corrected.powf(self.inverse_gamma_f64);
            }
            corrected = corrected.min(f64::from(f32::MAX));
            corrected = corrected * self.gain_f64 + self.offset_f64;
            *value = finite_rgb(corrected);
        }
        graded
    }
}

#[derive(Clone, Copy)]
enum TileSamples<'a> {
    Dense(&'a [f32]),
    Const(f32),
}

type GovernedTileBuffers = [Option<Arc<TileBuffer>>; 4];

impl TileSamples<'_> {
    fn at(self, index: usize) -> f32 {
        match self {
            Self::Dense(values) => values[index],
            Self::Const(value) => value,
        }
    }
}

fn bbox_contains(outer: BBox, inner: BBox) -> bool {
    inner.is_empty()
        || (outer.min_x <= inner.min_x
            && outer.min_y <= inner.min_y
            && outer.max_x >= inner.max_x
            && outer.max_y >= inner.max_y)
}

fn plane_tile_samples<'a>(
    raster: &'a Raster2D,
    channel: &Channel,
    tile: TileCoord,
    implicit_inside: f32,
) -> Result<TileSamples<'a>, NodeError> {
    let Some(plane) = raster.channels.get(channel) else {
        return Ok(TileSamples::Const(implicit_inside));
    };
    match plane.get(&tile) {
        Some(buffer) => match buffer.try_as_dense_slice()? {
            Some(values) => Ok(TileSamples::Dense(values)),
            None => match buffer.is_uniform() {
                Some(value) => Ok(TileSamples::Const(value)),
                None => Err(NodeError::Other(
                    "tile without uniform value or dense slice".into(),
                )),
            },
        },
        None => Ok(TileSamples::Const(0.0)),
    }
}

fn mask_tile_samples<'a>(
    mask: Option<&'a Raster2D>,
    tile: TileCoord,
) -> Result<TileSamples<'a>, NodeError> {
    let Some(raster) = mask else {
        return Ok(TileSamples::Const(1.0));
    };
    if raster.channels.contains_key(&Channel::RgbaAlpha) {
        return plane_tile_samples(raster, &Channel::RgbaAlpha, tile, 0.0);
    }
    if raster.channels.contains_key(&Channel::RgbaRed) {
        return plane_tile_samples(raster, &Channel::RgbaRed, tile, 0.0);
    }
    Ok(TileSamples::Const(1.0))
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
        let tiles = tile_coords_for_roi(input.bbox, roi);
        let compute_tile =
            |&tile: &TileCoord| -> Result<(TileCoord, GovernedTileBuffers), NodeError> {
                let region = tile.to_bbox().intersection(&input.bbox);
                let uniform =
                    uniform_rgba(input, tile, region).zip(uniform_mask_value(mask, tile, region));
                if let Some((rgba, factor)) = uniform {
                    let out = op.apply_pixel(rgba, factor);
                    let buffers = std::array::from_fn(|c| {
                        if active[c] {
                            Some(Arc::new(TileBuffer::new_uniform(out[c])))
                        } else {
                            None
                        }
                    });
                    return Ok((tile, buffers));
                }

                let tile_bounds = tile.to_bbox();
                let interior = bbox_contains(input.bbox, tile_bounds)
                    && match mask {
                        Some(mask_raster) => bbox_contains(mask_raster.bbox, tile_bounds),
                        None => true,
                    };
                let finish = |r_out: Vec<f32>,
                              g_out: Vec<f32>,
                              b_out: Vec<f32>|
                 -> Result<GovernedTileBuffers, NodeError> {
                    let r_buffer = if active[0] {
                        Some(Arc::new(TileBuffer::from_vec_or_uniform(
                            r_out,
                            ctx.governor(),
                        )?))
                    } else {
                        None
                    };
                    let g_buffer = if active[1] {
                        Some(Arc::new(TileBuffer::from_vec_or_uniform(
                            g_out,
                            ctx.governor(),
                        )?))
                    } else {
                        None
                    };
                    let b_buffer = if active[2] {
                        Some(Arc::new(TileBuffer::from_vec_or_uniform(
                            b_out,
                            ctx.governor(),
                        )?))
                    } else {
                        None
                    };
                    Ok([r_buffer, g_buffer, b_buffer, None])
                };
                if interior {
                    let planes = [
                        plane_tile_samples(input, &Channel::RgbaRed, tile, 0.0)?,
                        plane_tile_samples(input, &Channel::RgbaGreen, tile, 0.0)?,
                        plane_tile_samples(input, &Channel::RgbaBlue, tile, 0.0)?,
                        plane_tile_samples(input, &Channel::RgbaAlpha, tile, 1.0)?,
                    ];
                    let mask_samples = mask_tile_samples(mask, tile)?;
                    let mut r_out = if active[0] {
                        vec![0.0f32; TILE_PIXELS]
                    } else {
                        Vec::new()
                    };
                    let mut g_out = if active[1] {
                        vec![0.0f32; TILE_PIXELS]
                    } else {
                        Vec::new()
                    };
                    let mut b_out = if active[2] {
                        vec![0.0f32; TILE_PIXELS]
                    } else {
                        Vec::new()
                    };
                    if mask.is_none()
                        && op.mix >= 1.0
                        && !op.unpremult
                        && active[0]
                        && active[1]
                        && active[2]
                    {
                        if let (
                            TileSamples::Dense(r_in),
                            TileSamples::Dense(g_in),
                            TileSamples::Dense(b_in),
                        ) = (planes[0], planes[1], planes[2])
                        {
                            for index in 0..TILE_PIXELS {
                                let rgb =
                                    op.apply_rgb_full_mix([r_in[index], g_in[index], b_in[index]]);
                                r_out[index] = rgb[0];
                                g_out[index] = rgb[1];
                                b_out[index] = rgb[2];
                            }
                            return Ok((tile, finish(r_out, g_out, b_out)?));
                        }
                    }
                    for index in 0..TILE_PIXELS {
                        let rgba = [
                            planes[0].at(index),
                            planes[1].at(index),
                            planes[2].at(index),
                            planes[3].at(index),
                        ];
                        let out = op.apply_pixel(rgba, mask_samples.at(index));
                        if active[0] {
                            r_out[index] = out[0];
                        }
                        if active[1] {
                            g_out[index] = out[1];
                        }
                        if active[2] {
                            b_out[index] = out[2];
                        }
                    }
                    return Ok((tile, finish(r_out, g_out, b_out)?));
                }

                // Boundary tiles may cross the input or mask bbox, so preserve
                // the exact edge-mode sampling path.
                let mut r_out = if active[0] {
                    Vec::with_capacity(TILE_PIXELS)
                } else {
                    Vec::new()
                };
                let mut g_out = if active[1] {
                    Vec::with_capacity(TILE_PIXELS)
                } else {
                    Vec::new()
                };
                let mut b_out = if active[2] {
                    Vec::with_capacity(TILE_PIXELS)
                } else {
                    Vec::new()
                };
                let bounds = tile.to_bbox();
                for y in 0..TILE_SIZE {
                    for x in 0..TILE_SIZE {
                        let wx = bounds.min_x + x as i32;
                        let wy = bounds.min_y + y as i32;
                        let rgba = input.try_sample_rgba(wx, wy)?;
                        let factor = try_mask_value(mask, wx, wy)?;
                        let out = op.apply_pixel(rgba, factor);
                        if active[0] {
                            r_out.push(out[0]);
                        }
                        if active[1] {
                            g_out.push(out[1]);
                        }
                        if active[2] {
                            b_out.push(out[2]);
                        }
                    }
                }
                Ok((tile, finish(r_out, g_out, b_out)?))
            };
        let results = parallel_map_ordered(&tiles, compute_tile)?;
        for (tile, buffers) in results {
            for (c, buffer) in buffers.into_iter().enumerate() {
                if let Some(buffer) = buffer {
                    planes[c].insert(tile, buffer);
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
    fn gamma_one_skips_powf_and_preserves_hdr_safety() {
        let mut knobs = default_knobs();
        knobs.insert("gamma", KnobValue::Float(1.0));
        knobs.insert("gain", KnobValue::Float(0.0));
        knobs.insert("offset", KnobValue::Float(0.5));
        let op = ColorCorrectOp::from_knobs(&knobs);
        assert!(!op.apply_gamma);

        let reference = |rgba: [f32; 4]| -> [f32; 4] {
            let luma = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2];
            let luma_f64 = f64::from(luma);
            let mut out = rgba;
            for c in 0..3 {
                let saturated =
                    luma_f64 + (f64::from(rgba[c]) - luma_f64) * f64::from(op.saturation);
                let mut corrected = 0.18 + (saturated - 0.18) * f64::from(op.contrast);
                if corrected > 0.0 {
                    corrected = corrected.powf(1.0).min(f64::from(f32::MAX));
                }
                corrected = corrected * f64::from(op.gain) + f64::from(op.offset);
                out[c] = finite_rgb(corrected);
            }
            out
        };
        for rgba in [
            [0.18, 0.35, 0.65, 1.0],
            [1.0, 0.25, 0.0, 0.5],
            [0.25, 0.5, 0.75, f32::INFINITY],
        ] {
            let actual = op.apply_pixel(rgba, 1.0);
            let expected = reference(rgba);
            assert_eq!(
                actual.map(f32::to_bits),
                expected.map(f32::to_bits),
                "{rgba:?}"
            );
        }
        let inf_alpha = op.apply_pixel([0.25, 0.5, 0.75, f32::INFINITY], 1.0);
        assert_eq!(&inf_alpha[..3], &[0.5, 0.5, 0.5]);
        assert!(inf_alpha[..3].iter().all(|v| v.is_finite()));

        let mut hdr_knobs = knobs.clone();
        hdr_knobs.insert("saturation", KnobValue::Float(f64::from(f32::MAX)));
        hdr_knobs.insert("contrast", KnobValue::Float(f64::from(f32::MAX)));
        let hdr_op = ColorCorrectOp::from_knobs(&hdr_knobs);
        assert!(!hdr_op.apply_gamma);
        let hdr = hdr_op.apply_pixel([f32::MAX, 0.0, 0.0, 1.0], 1.0);
        assert_eq!(hdr[0], 0.5);
        assert!(hdr[..3].iter().all(|v| v.is_finite()));
        let inf_rgb = hdr_op.apply_pixel([f32::INFINITY, 0.0, 0.0, 1.0], 1.0);
        assert!(inf_rgb.iter().all(|v| v.is_finite()));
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
        knobs.insert("gain", KnobValue::Float(2.0));
        let node = ColorCorrectNode::from_knobs(knobs);

        let mut ctx = EvalContext::new();
        ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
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

    #[test]
    fn viewport_roi_uses_reference_height_for_mismatched_masks() {
        use tanova_kernel::{EvalContext, ViewportRoi};
        use tanova_render::{Channel, ChannelPlane, Format, Raster2D, TileBuffer};

        let main_format = Format::new("CC_MAIN", 512, 512, 1.0);
        let mask_format = Format::new("CC_MASK", 1024, 1024, 1.0);
        let mut main = Raster2D::for_format(main_format);
        let mut mask = Raster2D::for_format(mask_format);
        let tile = TileCoord::new(0, 1);
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.25)));
            main.insert_channel(channel, plane);
        }
        let mut mask_plane = ChannelPlane::new();
        for mask_tile in mask.bbox.tile_coords() {
            mask_plane.insert(mask_tile, Arc::new(TileBuffer::new_uniform(1.0)));
        }
        mask.insert_channel(Channel::RgbaAlpha, mask_plane);

        let mut knobs = default_knobs();
        knobs.insert("gain", KnobValue::Float(2.0));
        let node = ColorCorrectNode::from_knobs(knobs);
        let mut ctx = EvalContext::new();
        ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        });
        let mut main_packet = Packet::new();
        main_packet.insert(main);
        let mut mask_packet = Packet::new();
        mask_packet.insert(mask);
        let out = node
            .evaluate(&ctx, &[main_packet, mask_packet])
            .expect("mismatched-height color_correct evaluate");
        let raster = out.get::<Raster2D>().expect("output raster");
        assert_eq!(raster.sample_rgba(0, 256), [0.5, 0.5, 0.5, 0.25]);
    }

    fn parity_raster(
        format: Format,
        bbox: BBox,
        dense_pattern: impl Fn(i32, i32) -> [f32; 4],
        uniform_color: [f32; 4],
    ) -> Raster2D {
        use tanova_render::{ChannelPlane, EdgeMode};

        let mut raster = Raster2D::new(format.clone(), bbox, EdgeMode::BlackOutside);
        let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        let stride = TILE_SIZE as usize;
        for tile in format.to_bbox().tile_coords() {
            if (tile.tx + tile.ty).rem_euclid(2) == 0 {
                let mut values: [Vec<f32>; 4] =
                    std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS));
                let (ox, oy) = tile.origin_world();
                for y in 0..stride {
                    for x in 0..stride {
                        let pixel = dense_pattern(ox + x as i32, oy + y as i32);
                        for (channel, value) in values.iter_mut().zip(pixel) {
                            channel.push(value);
                        }
                    }
                }
                for (plane, values) in planes.iter_mut().zip(values) {
                    plane.insert(
                        tile,
                        Arc::new(TileBuffer::from_vec(values, None).expect("dense parity tile")),
                    );
                }
            } else {
                for (plane, value) in planes.iter_mut().zip(uniform_color) {
                    plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
                }
            }
        }
        for (channel, plane) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .zip(planes)
        {
            raster.insert_channel(channel, plane);
        }
        raster
    }

    fn assert_color_correct_parity(knobs: &KnobTable, input: &Raster2D, mask: Option<&Raster2D>) {
        let mut input_packet = Packet::new();
        input_packet.insert(input.clone());
        let inputs = match mask {
            Some(mask) => {
                let mut mask_packet = Packet::new();
                mask_packet.insert(mask.clone());
                vec![input_packet, mask_packet]
            }
            None => vec![input_packet],
        };
        let out = ColorCorrectNode::from_knobs(knobs.clone())
            .evaluate(&EvalContext::new(), &inputs)
            .expect("color_correct parity evaluate");
        let raster = out.get::<Raster2D>().expect("parity output raster");
        let op = ColorCorrectOp::from_knobs(knobs);
        for y in input.bbox.min_y..input.bbox.max_y {
            for x in input.bbox.min_x..input.bbox.max_x {
                let expected = op.apply_pixel(
                    input.sample_rgba(x, y),
                    try_mask_value(mask, x, y).expect("mask sample"),
                );
                let actual = raster.sample_rgba(x, y);
                assert_eq!(
                    actual.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "pixel ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn parallel_direct_slice_matches_pixel_reference_across_dense_uniform_and_cropped_tiles() {
        let format = Format::new("parity", 512, 512, 1.0);
        let dense = |x: i32, y: i32| {
            [
                ((x * 7 + y * 3).rem_euclid(97)) as f32 / 97.0,
                ((x * 5 + y * 11).rem_euclid(89)) as f32 / 89.0,
                ((x * 13 + y * 2).rem_euclid(83)) as f32 / 83.0,
                0.25 + ((x + y).rem_euclid(61)) as f32 / 122.0,
            ]
        };
        let mask_dense = |x: i32, y: i32| {
            [
                0.5,
                0.5,
                0.5,
                ((x * 3 + y * 5).rem_euclid(53)) as f32 / 53.0,
            ]
        };
        let mut knobs = default_knobs();
        knobs.insert("saturation", KnobValue::Float(0.7));
        knobs.insert("contrast", KnobValue::Float(1.3));
        knobs.insert("gamma", KnobValue::Float(1.4));
        knobs.insert("gain", KnobValue::Float(1.1));
        knobs.insert("offset", KnobValue::Float(0.02));
        knobs.insert("unpremult", KnobValue::Bool(true));
        knobs.insert("mix", KnobValue::Float(0.8));

        let full_mask = parity_raster(
            format.clone(),
            format.to_bbox(),
            mask_dense,
            [0.5, 0.5, 0.5, 0.35],
        );
        let full = parity_raster(
            format.clone(),
            format.to_bbox(),
            dense,
            [0.25, 0.5, 0.75, 0.8],
        );
        assert_color_correct_parity(&knobs, &full, None);
        assert_color_correct_parity(&knobs, &full, Some(&full_mask));

        let cropped = parity_raster(
            format.clone(),
            BBox::new(37, 53, 461, 477),
            dense,
            [0.15, 0.35, 0.55, 0.65],
        );
        let cropped_mask = parity_raster(
            format.clone(),
            BBox::new(64, 32, 448, 480),
            mask_dense,
            [0.5, 0.5, 0.5, 0.55],
        );
        assert_color_correct_parity(&knobs, &cropped, None);
        assert_color_correct_parity(&knobs, &cropped, Some(&cropped_mask));

        let mixed = parity_raster(
            format,
            BBox::new(0, 0, 300, 300),
            dense,
            [0.3, 0.4, 0.5, 0.6],
        );
        assert_color_correct_parity(&knobs, &mixed, Some(&full_mask));

        let mut fast_knobs = default_knobs();
        fast_knobs.insert("saturation", KnobValue::Float(0.7));
        fast_knobs.insert("contrast", KnobValue::Float(1.3));
        fast_knobs.insert("gamma", KnobValue::Float(1.0));
        fast_knobs.insert("gain", KnobValue::Float(1.1));
        fast_knobs.insert("offset", KnobValue::Float(0.02));
        fast_knobs.insert("unpremult", KnobValue::Bool(false));
        fast_knobs.insert("mix", KnobValue::Float(1.0));
        let fast_format = Format::new("parity fast", 512, 512, 1.0);
        let fast_dense = parity_raster(
            fast_format.clone(),
            fast_format.to_bbox(),
            dense,
            [0.25, 0.5, 0.75, 0.8],
        );
        assert_color_correct_parity(&fast_knobs, &fast_dense, None);
    }
}
