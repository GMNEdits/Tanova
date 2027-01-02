//! Thresholded RGB bloom with Gaussian tile aprons and unchanged base alpha.

use std::sync::Arc;

use crate::util::{bool_knob, float_knob, format_float, raster_input};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::tile::try_extract_padded_tile;
use tanova_render::{
    BBox, BlurParams, Channel, ChannelPlane, EvalContextGpu, Raster2D, TILE_PIXELS, TILE_SIZE,
    TileBuffer, TileCoord, blur_padded_rgba_serial, is_rgba_channel, parallel_map_ordered,
};

const RGB: [Channel; 3] = [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue];
const RGBA: [Channel; 4] = [
    Channel::RgbaRed,
    Channel::RgbaGreen,
    Channel::RgbaBlue,
    Channel::RgbaAlpha,
];

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(5);
    knobs.insert("tolerance", KnobValue::Float(0.5));
    knobs.insert("brightness", KnobValue::Float(1.0));
    knobs.insert("size", KnobValue::Float(10.0));
    knobs.insert("effect_only", KnobValue::Bool(false));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

#[derive(Debug, Clone)]
pub struct GlowNode {
    knobs: KnobTable,
}

impl Default for GlowNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl GlowNode {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }
}

struct GlowOp {
    tolerance: f32,
    brightness: f32,
    size: f32,
    effect_only: bool,
    mix: f32,
}

impl GlowOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        Self {
            tolerance: float_knob(knobs, "tolerance", 0.5),
            brightness: float_knob(knobs, "brightness", 1.0),
            size: float_knob(knobs, "size", 10.0),
            effect_only: bool_knob(knobs, "effect_only", false),
            mix: float_knob(knobs, "mix", 1.0),
        }
    }

    fn extract_highlights(
        &self,
        input: &Raster2D,
        ctx: &EvalContext,
    ) -> Result<Option<Raster2D>, NodeError> {
        let mut highlights = Raster2D::new(input.format.clone(), input.bbox, input.edge_mode);
        let mut planes: [ChannelPlane; 3] = std::array::from_fn(|_| ChannelPlane::new());
        let sources = RGB.map(|channel| input.channel(&channel));
        let tiles = input.bbox.tile_coords();
        let capacity = ctx
            .gpu()
            .map(|engine| engine.batch_tile_capacity().max(1))
            .unwrap_or(8)
            .max(1);
        let extract_tile = |&tile: &TileCoord| -> Result<[Option<TileBuffer>; 3], NodeError> {
            let (ox, oy) = tile.origin_world();
            let region = tile.to_bbox().intersection(&input.bbox);
            let stride = TILE_SIZE as usize;
            let mut buffers: [Option<TileBuffer>; 3] = [None, None, None];
            for (result, plane) in buffers.iter_mut().zip(sources) {
                let Some(source) = plane.and_then(|plane| plane.get(&tile)) else {
                    // Missing RGB is black and is thresholded like explicit zero.
                    let value = (0.0 - self.tolerance).max(0.0);
                    *result = (value > 0.0).then(|| TileBuffer::new_uniform(value));
                    continue;
                };
                let Some(src) = source.try_as_dense_slice()? else {
                    let value = (source.try_get(0, 0)? - self.tolerance).max(0.0);
                    *result = (value > 0.0).then(|| TileBuffer::new_uniform(value));
                    continue;
                };
                let mut values = None;
                for y in region.min_y..region.max_y {
                    let start = (y - oy) as usize * stride + (region.min_x - ox) as usize;
                    let end = start + region.width() as usize;
                    for (offset, &sample) in src[start..end].iter().enumerate() {
                        let value = (sample - self.tolerance).max(0.0);
                        if value > 0.0 {
                            values.get_or_insert_with(|| vec![0.0; TILE_PIXELS])[start + offset] =
                                value;
                        }
                    }
                }
                if let Some(values) = values {
                    *result = Some(TileBuffer::from_vec_or_uniform(values, ctx.governor())?);
                }
            }
            Ok(buffers)
        };
        for chunk in tiles.chunks(capacity) {
            let results = parallel_map_ordered(chunk, extract_tile)?;
            for (tile, buffers) in chunk.iter().copied().zip(results) {
                for (plane, buffer) in planes.iter_mut().zip(buffers) {
                    if let Some(buffer) = buffer {
                        plane.insert(tile, Arc::new(buffer));
                    }
                }
            }
        }
        let any = planes.iter().any(|plane| !plane.is_empty());
        for (channel, plane) in RGB.into_iter().zip(planes) {
            highlights.insert_channel(channel, plane);
        }
        Ok(any.then_some(highlights))
    }

    fn composite(&self, mut base: [f32; 4], glow: [f32; 3], mask: f32) -> [f32; 4] {
        let mix = (self.mix * mask).clamp(0.0, 1.0);
        if mix == 0.0 {
            return base;
        }
        for (base, highlight) in base[..3].iter_mut().zip(glow) {
            let bloom = highlight * self.brightness;
            *base = if self.effect_only {
                if mix == 1.0 {
                    bloom
                } else {
                    *base * (1.0 - mix) + bloom * mix
                }
            } else {
                *base + bloom * mix
            };
        }
        base
    }
}

enum BloomTile {
    Uniform([f32; 3]),
    GpuPending(Vec<[f32; 4]>),
    Gpu(Vec<f32>),
    Cpu(Vec<[f32; 4]>),
}

impl BloomTile {
    fn new(
        highlights: &Raster2D,
        tile: TileCoord,
        radius: u32,
        sigma: f32,
        ctx: &EvalContext,
    ) -> Result<Self, NodeError> {
        let footprint = tile.to_bbox().pad(radius as i32);
        let uniform =
            RGB.map(|channel| crate::blur::uniform_padded_channel(highlights, &channel, footprint));
        if let [Some(r), Some(g), Some(b)] = uniform {
            return Ok(Self::Uniform([r, g, b]));
        }

        let [red, green, blue] = [
            try_extract_padded_tile(
                &highlights.channels[&Channel::RgbaRed],
                tile,
                radius,
                highlights.bbox,
                highlights.edge_mode,
            )?,
            try_extract_padded_tile(
                &highlights.channels[&Channel::RgbaGreen],
                tile,
                radius,
                highlights.bbox,
                highlights.edge_mode,
            )?,
            try_extract_padded_tile(
                &highlights.channels[&Channel::RgbaBlue],
                tile,
                radius,
                highlights.bbox,
                highlights.edge_mode,
            )?,
        ];
        let uniform = [&red, &green, &blue].map(|values| {
            let first = values[0];
            values.iter().all(|&value| value == first).then_some(first)
        });
        if let [Some(r), Some(g), Some(b)] = uniform {
            return Ok(Self::Uniform([r, g, b]));
        }

        let padded = red
            .into_iter()
            .zip(green)
            .zip(blue)
            .map(|((r, g), b)| [r, g, b, 0.0]);
        let padded: Vec<_> = padded.collect();
        if radius == 0 {
            Ok(Self::Cpu(padded))
        } else if ctx.gpu().is_some() {
            Ok(Self::GpuPending(padded))
        } else {
            let params = BlurParams::new(radius, sigma, TILE_SIZE + 2 * radius, false);
            Ok(Self::Cpu(blur_padded_rgba_serial(&padded, &params)))
        }
    }

    fn sample(&self, index: usize) -> [f32; 3] {
        match self {
            Self::Uniform(value) => *value,
            Self::Cpu(pixels) => {
                let [r, g, b, _] = pixels[index];
                [r, g, b]
            }
            Self::Gpu(pixels) => {
                let i = index * 4;
                [pixels[i], pixels[i + 1], pixels[i + 2]]
            }
            Self::GpuPending(_) => [0.0; 3],
        }
    }
}

fn tile_samples(
    plane: Option<&ChannelPlane>,
    tile: TileCoord,
    missing_plane: f32,
) -> Result<(Option<&[f32]>, f32), NodeError> {
    match plane {
        None => Ok((None, missing_plane)),
        Some(plane) => match plane.get(&tile) {
            None => Ok((None, 0.0)),
            Some(buffer) => {
                let dense = buffer.try_as_dense_slice()?;
                Ok((dense, buffer.is_uniform().unwrap_or(0.0)))
            }
        },
    }
}

fn output_with_aovs(input: &Raster2D, bbox: BBox) -> Raster2D {
    let mut output = Raster2D::new(input.format.clone(), bbox, input.edge_mode);
    for (channel, plane) in &input.channels {
        if !is_rgba_channel(channel) {
            output.insert_channel(channel.clone(), plane.clone());
        }
    }
    for channel in RGBA {
        output.insert_channel(channel, ChannelPlane::new());
    }
    output
}

impl NodeTrait for GlowNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[tanova_kernel::PortId],
    ) -> Vec<(tanova_kernel::PortId, EvalContext)> {
        let op = GlowOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        let radius = (op.size.clamp(0.0, 250.0) * ctx.proxy_scale()).ceil() as i32;
        crate::blur::spatial_input_contexts(ctx, connected_ports, Some((radius, radius)))
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let op = GlowOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        if op.mix <= 0.0 || (!op.effect_only && op.brightness <= 0.0) {
            return Ok(inputs[0].clone());
        }

        let mut packet = Packet::new();
        // Zero highlights with `effect_only`: still run the mask-aware
        // composite with `bloom = [0, 0, 0]` so base alpha is preserved, a
        // `0.0` mask returns the input untouched, and a `0.5` mask blends
        // halfway toward black. An empty (all-zero) highlights raster makes
        // `BloomTile` report zero bloom everywhere.
        let highlights = match op.extract_highlights(input, ctx)? {
            Some(h) => h,
            None => {
                if !op.effect_only {
                    return Ok(inputs[0].clone());
                }
                let mut empty = Raster2D::new(input.format.clone(), input.bbox, input.edge_mode);
                for channel in RGB {
                    empty.insert_channel(channel, ChannelPlane::new());
                }
                empty
            }
        };

        let mask = raster_input(inputs, 1);
        let size = op.size.clamp(0.0, 250.0) * ctx.proxy_scale();
        let radius = size.ceil() as u32;
        let sigma = (size / 3.0).max(1e-5);
        let bbox = input.bbox.pad(radius as i32);
        let mut output = output_with_aovs(input, bbox);

        let roi = crate::blur::effective_roi(ctx, input.format.to_bbox());
        let tiles = tanova_render::tile_coords_for_roi(bbox, roi);
        let chunk_capacity = ctx
            .gpu()
            .map(|engine| engine.batch_tile_capacity().max(1))
            .unwrap_or(8)
            .max(1);
        let mask_plane = mask.and_then(|mask| {
            mask.channel(&Channel::RgbaAlpha)
                .or_else(|| mask.channel(&Channel::RgbaRed))
        });
        let base_planes = RGBA.map(|channel| input.channel(&channel));
        let mask_bounds = mask.map(|mask| mask.bbox);
        for chunk in tiles.chunks(chunk_capacity) {
            let bloom = |&tile: &TileCoord| BloomTile::new(&highlights, tile, radius, sigma, ctx);
            let mut blooms = if chunk.len() >= 2 {
                parallel_map_ordered(chunk, bloom)?
            } else {
                chunk.iter().map(bloom).collect::<Result<Vec<_>, _>>()?
            };
            if radius > 0
                && let Some(engine) = ctx.gpu()
            {
                let params = BlurParams::new(radius, sigma, TILE_SIZE + 2 * radius, false);
                let pending_indices: Vec<usize> = blooms
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, tile)| {
                        matches!(tile, BloomTile::GpuPending(_)).then_some(idx)
                    })
                    .collect();
                if !pending_indices.is_empty() {
                    let padded_refs: Vec<&[[f32; 4]]> = pending_indices
                        .iter()
                        .filter_map(|&idx| match &blooms[idx] {
                            BloomTile::GpuPending(padded) => Some(padded.as_slice()),
                            _ => None,
                        })
                        .collect();
                    let gpu_outputs = engine.blur_tiles(&padded_refs, &params)?;
                    if gpu_outputs.len() != pending_indices.len() {
                        return Err(NodeError::Other(format!(
                            "glow blur batch returned {} tile results for {} tiles",
                            gpu_outputs.len(),
                            pending_indices.len()
                        )));
                    }
                    for (idx, pixels) in pending_indices.into_iter().zip(gpu_outputs) {
                        blooms[idx] = BloomTile::Gpu(pixels);
                    }
                }
            }
            let jobs: Vec<_> = chunk.iter().copied().zip(&blooms).collect();
            let results = parallel_map_ordered(&jobs, |&(tile, glow)| {
                let region = tile.to_bbox().intersection(&bbox);
                let overlap = region.intersection(&input.bbox);
                let base = [
                    tile_samples(base_planes[0], tile, 0.0)?,
                    tile_samples(base_planes[1], tile, 0.0)?,
                    tile_samples(base_planes[2], tile, 0.0)?,
                    tile_samples(base_planes[3], tile, 1.0)?,
                ];
                let mask_samples = tile_samples(mask_plane, tile, 1.0)?;
                let uniform_mask = match mask_bounds {
                    Some(bounds) if region.intersection(&bounds).is_empty() => Some(0.0),
                    Some(bounds) if region.intersection(&bounds) != region => None,
                    _ => mask_samples.0.is_none().then_some(mask_samples.1),
                };
                let uniform_base = if overlap.is_empty() {
                    Some([0.0; 4])
                } else if overlap == region && base.iter().all(|samples| samples.0.is_none()) {
                    Some(base.map(|samples| samples.1))
                } else {
                    None
                };
                if let (Some(base), BloomTile::Uniform(glow), Some(mask)) =
                    (uniform_base, glow, uniform_mask)
                {
                    return Ok(op.composite(base, *glow, mask).map(TileBuffer::new_uniform));
                }

                let (ox, oy) = tile.origin_world();
                let mut first = None;
                let mut uniform = [true; 4];
                let mut values: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0; TILE_PIXELS]);
                for y in region.min_y..region.max_y {
                    for x in region.min_x..region.max_x {
                        let index = (y - oy) as usize * TILE_SIZE as usize + (x - ox) as usize;
                        let base = if overlap.contains(x, y) {
                            base.map(|(dense, uniform)| dense.map_or(uniform, |slice| slice[index]))
                        } else {
                            [0.0; 4]
                        };
                        let mask = if mask_bounds.is_none_or(|bounds| bounds.contains(x, y)) {
                            mask_samples.0.map_or(mask_samples.1, |slice| slice[index])
                        } else {
                            0.0
                        };
                        let rgba = op.composite(base, glow.sample(index), mask);
                        let first = first.get_or_insert(rgba);
                        for (c, value) in rgba.into_iter().enumerate() {
                            values[c][index] = value;
                            uniform[c] &= value.to_bits() == first[c].to_bits();
                        }
                    }
                }
                let first = first.ok_or_else(|| {
                    NodeError::ExecutionFailed("nonempty output tile".to_string())
                })?;
                let [r, g, b, a] = values;
                let buffer = |c: usize, values| {
                    if uniform[c] {
                        Ok(TileBuffer::new_uniform(first[c]))
                    } else {
                        TileBuffer::from_vec(values, ctx.governor())
                    }
                };
                Ok([buffer(0, r)?, buffer(1, g)?, buffer(2, b)?, buffer(3, a)?])
            })?;
            for ((tile, _), buffers) in jobs.into_iter().zip(results) {
                for (channel, buffer) in RGBA.into_iter().zip(buffers) {
                    output
                        .channels
                        .entry(channel)
                        .or_default()
                        .insert(tile, Arc::new(buffer));
                }
            }
        }
        packet.insert(output);
        crate::util::stamp_raster_bytes(&mut packet);
        Ok(packet)
    }

    fn serialize_to_tcl(&self) -> String {
        let op = GlowOp::from_knobs(&self.knobs);
        format!(
            "Glow {{\n tolerance {}\n brightness {}\n size {}\n effect_only {}\n mix {}\n}}",
            format_float(op.tolerance),
            format_float(op.brightness),
            format_float(op.size),
            op.effect_only,
            format_float(op.mix),
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Glow", default_knobs, factory: || Arc::new(GlowNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::MemoryGovernor;
    use tanova_render::Format;

    #[test]
    fn below_threshold_bypasses_or_emits_transparent_uniform_tiles() {
        let mut input = Raster2D::for_format(Format::new("test", 8, 8, 1.0));
        input.set_pixel(Channel::RgbaRed, 2, 2, 0.5, None).unwrap();
        let tile = TileCoord::new(0, 0);
        let red = input.channels[&Channel::RgbaRed]
            .get(&tile)
            .unwrap()
            .clone();
        let mut packet = Packet::new();
        packet.insert(input);
        // The padded apron is transparent outside the input bbox while the
        // interior alpha is implicitly opaque, so the alpha plane is dense.
        let governor = MemoryGovernor::new(4 * 1024 * 1024);
        let mut ctx = EvalContext::new();
        ctx.insert(governor.clone());

        let output = GlowNode::new()
            .evaluate(&ctx, std::slice::from_ref(&packet))
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        assert!(Arc::ptr_eq(
            &red,
            raster.channels[&Channel::RgbaRed].get(&tile).unwrap()
        ));

        let mut knobs = default_knobs();
        knobs.insert("effect_only", KnobValue::Bool(true));
        let output = GlowNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        assert_eq!(raster.bbox, BBox::new(-10, -10, 18, 18));
        // Zero highlights + `effect_only` zeroes RGB but preserves the base
        // alpha, which is implicitly opaque inside the bbox.
        assert_eq!(raster.sample_rgba(2, 2), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn highlight_spreads_across_a_tile_boundary_and_preserves_depth_and_alpha() {
        let mut input = Raster2D::for_format(Format::new("test", 256, 16, 1.0));
        let tile = TileCoord::new(0, 0);
        let depth = Arc::new(TileBuffer::new_uniform(42.0));
        let mut plane = ChannelPlane::new();
        plane.insert(tile, Arc::clone(&depth));
        input.insert_channel(Channel::DepthZ, plane);
        input
            .set_pixel(Channel::RgbaRed, 255, 8, 2.0, None)
            .unwrap();
        let mut packet = Packet::new();
        packet.insert(input);
        let mut knobs = default_knobs();
        knobs.insert("size", KnobValue::Float(3.0));
        let output = GlowNode::from_knobs(knobs)
            .evaluate(&EvalContext::new(), &[packet])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        assert_eq!(raster.bbox, BBox::new(-3, -3, 259, 19));
        let center = raster.sample_rgba(255, 8);
        let inner = raster.sample_rgba(254, 8);
        let halo = raster.sample_rgba(256, 8);
        let outer = raster.sample_rgba(257, 8);
        assert!(center[0] > 2.0);
        assert!(inner[0] > outer[0] && outer[0] > 0.0);
        assert_eq!(halo, [inner[0], 0.0, 0.0, 0.0]);
        assert_eq!(center[3], 1.0);
        assert!(Arc::ptr_eq(
            &depth,
            raster.channels[&Channel::DepthZ].get(&tile).unwrap()
        ));
    }
}
