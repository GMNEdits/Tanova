//! Sample a source raster using a normalized UV coordinate raster.

use std::sync::Arc;

use crate::util::{bool_knob, float_knob, format_float, raster_input, raster_packet, text_knob};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    PortId,
};
use tanova_render::ops::{SampleFilter, mask_value, uniform_mask_value, uniform_rgba};
use tanova_render::{
    BBox, Channel, ChannelPlane, EdgeMode, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    tile_coords_for_roi, world_to_tile,
};

const RGBA: [Channel; 4] = [
    Channel::RgbaRed,
    Channel::RgbaGreen,
    Channel::RgbaBlue,
    Channel::RgbaAlpha,
];

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(7);
    knobs.insert("uv_channels", KnobValue::Text("rg".into()));
    knobs.insert("flip_v", KnobValue::Bool(false));
    knobs.insert("unpremult_uv", KnobValue::Bool(false));
    knobs.insert("filter", KnobValue::Text("bilinear".into()));
    knobs.insert("edge_mode", KnobValue::Text("black".into()));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

#[derive(Debug, Clone)]
pub struct STMapNode {
    knobs: KnobTable,
}

impl Default for STMapNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl STMapNode {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }
}

// Repeat is local to this cartridge because the raster edge modes have no
// periodic wrap variant. The other modes use the raster coordinate resolver.
#[derive(Clone, Copy)]
enum SamplingEdge {
    Raster(EdgeMode),
    Repeat,
}

impl SamplingEdge {
    fn resolve(self, x: i64, y: i64, bbox: BBox) -> Option<(i32, i32)> {
        if bbox.is_empty() {
            return None;
        }
        match self {
            Self::Repeat => {
                let wrap = |coord: i64, min: i32, max: i32| {
                    let min = i64::from(min);
                    (min + (coord - min).rem_euclid(i64::from(max) - min)) as i32
                };
                Some((
                    wrap(x, bbox.min_x, bbox.max_x),
                    wrap(y, bbox.min_y, bbox.max_y),
                ))
            }
            Self::Raster(EdgeMode::ClampToEdge) => Some((
                x.clamp(i64::from(bbox.min_x), i64::from(bbox.max_x) - 1) as i32,
                y.clamp(i64::from(bbox.min_y), i64::from(bbox.max_y) - 1) as i32,
            )),
            Self::Raster(EdgeMode::Mirror) => {
                let phase = |coord: i64, min: i32, max: i32| {
                    let min = i64::from(min);
                    let size = i64::from(max) - min;
                    let offset = (coord - min).rem_euclid(2 * size);
                    (min + offset.min(2 * size - 1 - offset)) as i32
                };
                Some((
                    phase(x, bbox.min_x, bbox.max_x),
                    phase(y, bbox.min_y, bbox.max_y),
                ))
            }
            Self::Raster(edge) => {
                edge.resolve_coord(i32::try_from(x).ok()?, i32::try_from(y).ok()?, bbox)
            }
        }
    }

    fn limit_coordinate(self, coordinate: f64, min: i32, max: i32) -> f64 {
        // Keep nearest-tap tie behavior in the original coordinate space.
        // Reduce only extreme UV values before converting taps to integers.
        if coordinate.abs() <= (1_i64 << 52) as f64 {
            return coordinate;
        }
        let min = f64::from(min);
        let max = f64::from(max);
        match self {
            Self::Repeat => min + (coordinate - min).rem_euclid(max - min),
            Self::Raster(EdgeMode::Mirror) => {
                min + (coordinate - min).rem_euclid(2.0 * (max - min))
            }
            Self::Raster(_) => coordinate.clamp(min - 8.0, max + 8.0),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Raster(EdgeMode::ClampToEdge) => "clamp",
            Self::Raster(EdgeMode::Mirror) => "mirror",
            Self::Repeat => "repeat",
            Self::Raster(_) => "black",
        }
    }
}

struct STMapOp {
    ba: bool,
    flip_v: bool,
    unpremult_uv: bool,
    filter: SampleFilter,
    edge: SamplingEdge,
    invert_mask: bool,
    mix: f32,
}

impl STMapOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        let edge = match text_knob(knobs, "edge_mode", "black").as_str() {
            "clamp" => SamplingEdge::Raster(EdgeMode::ClampToEdge),
            "repeat" => SamplingEdge::Repeat,
            "mirror" => SamplingEdge::Raster(EdgeMode::Mirror),
            _ => SamplingEdge::Raster(EdgeMode::BlackOutside),
        };
        let mix = float_knob(knobs, "mix", 1.0);
        Self {
            ba: matches!(knobs.get("uv_channels"), Some(KnobValue::Text(value)) if value == "ba"),
            flip_v: bool_knob(knobs, "flip_v", false),
            unpremult_uv: bool_knob(knobs, "unpremult_uv", false),
            filter: SampleFilter::from_name(&text_knob(knobs, "filter", "bilinear"))
                .unwrap_or(SampleFilter::Bilinear),
            edge,
            invert_mask: bool_knob(knobs, "invert_mask", false),
            mix: if mix.is_finite() {
                mix.clamp(0.0, 1.0)
            } else {
                1.0
            },
        }
    }

    fn warped(&self, sampler: &mut SrcSampler, uv: [f32; 4]) -> [f32; 4] {
        let [mut u, mut v] = if self.ba {
            [uv[2], uv[3]]
        } else {
            [uv[0], uv[1]]
        }
        .map(f64::from);
        if self.unpremult_uv {
            let alpha = f64::from(uv[3]);
            if !alpha.is_finite() || alpha <= 1e-6 {
                return [0.0; 4];
            }
            u /= alpha;
            v /= alpha;
        }
        // Copy format info out of the sampler (all `Copy`) before borrowing it
        // mutably for the cached sample below.
        let format_bbox = sampler.format_bbox;
        let format_width = sampler.format_width;
        let format_height = sampler.format_height;
        if format_width == 0
            || format_height == 0
            || format_bbox.is_empty()
            || !u.is_finite()
            || !v.is_finite()
        {
            return [0.0; 4];
        }
        if self.flip_v {
            v = 1.0 - v;
        }
        let x = f64::from(format_bbox.min_x) + u * f64::from(format_width) - 0.5;
        let y = f64::from(format_bbox.min_y) + v * f64::from(format_height) - 0.5;
        self.sample(sampler, x, y)
    }

    fn sample(&self, sampler: &mut SrcSampler, x: f64, y: f64) -> [f32; 4] {
        sampler.sample_op(x, y, self.edge, self.filter)
    }
}

fn filter_taps(coord: f64, filter: SampleFilter) -> ([(i64, f64); 8], usize) {
    let mut taps = [(0, 0.0); 8];
    let nearest = coord.round();
    // Keep integer centers exact, matching the other spatial cartridges.
    if (coord - nearest).abs() < 1e-6 || filter == SampleFilter::Impulse {
        taps[0] = (nearest as i64, 1.0);
        return (taps, 1);
    }
    let radius = i64::from(filter.tap_radius());
    let start = coord.floor() as i64 - radius + 1;
    let len = (2 * radius) as usize;
    let mut total = 0.0;
    for (offset, tap) in taps[..len].iter_mut().enumerate() {
        let index = start + offset as i64;
        let weight = f64::from(filter.kernel((coord - index as f64) as f32));
        *tap = (index, weight);
        total += weight;
    }
    if total.abs() <= 1e-6 {
        taps[0] = (nearest as i64, 1.0);
        return (taps, 1);
    }
    for (_, weight) in &mut taps[..len] {
        *weight /= total;
    }
    (taps, len)
}

/// Cached 4-channel source sampler for `src` pixel reads.
///
/// Looks up the four channel planes of `src` once and keeps a 1-entry tile
/// cache so sampling resolved world coordinates avoids per-pixel `HashMap`
/// lookups when consecutive pixels fall in the same `256x256` tile.
struct SrcSampler<'a> {
    planes: [Option<&'a ChannelPlane>; 4],
    outside: [f32; 4],
    has_alpha: bool,
    bbox: BBox,
    format_bbox: BBox,
    format_width: u32,
    format_height: u32,
    edge_mode: EdgeMode,
    cache_coord: Option<TileCoord>,
    cache: [Option<&'a TileBuffer>; 4],
}

impl<'a> SrcSampler<'a> {
    fn new(src: &'a Raster2D) -> Self {
        let planes = [
            src.channel(&Channel::RgbaRed),
            src.channel(&Channel::RgbaGreen),
            src.channel(&Channel::RgbaBlue),
            src.channel(&Channel::RgbaAlpha),
        ];
        let outside = [
            src.channel_outside_value(&Channel::RgbaRed),
            src.channel_outside_value(&Channel::RgbaGreen),
            src.channel_outside_value(&Channel::RgbaBlue),
            src.channel_outside_value(&Channel::RgbaAlpha),
        ];
        let has_alpha = src.channels.contains_key(&Channel::RgbaAlpha);
        Self {
            planes,
            outside,
            has_alpha,
            bbox: src.bbox,
            format_bbox: src.format.to_bbox(),
            format_width: src.format.width,
            format_height: src.format.height,
            edge_mode: src.edge_mode,
            cache_coord: None,
            cache: [None, None, None, None],
        }
    }

    /// Fills the 1-entry tile cache for `tc`, performing up to four channel
    /// plane `HashMap` lookups on a miss and zero on subsequent hits.
    fn fill_cache(&mut self, tc: TileCoord) {
        if self.cache_coord == Some(tc) {
            return;
        }
        self.cache_coord = Some(tc);
        for (i, plane) in self.planes.iter().enumerate() {
            self.cache[i] = plane.and_then(|p| p.get(&tc)).map(Arc::as_ref);
        }
    }

    /// Reads a cached pixel at local `(lx, ly)` assuming the tile is already
    /// filled. No `HashMap` lookups.
    fn read_at(&self, lx: u32, ly: u32) -> [f32; 4] {
        [
            self.cache[0].map_or(0.0, |b| b.get(lx, ly)),
            self.cache[1].map_or(0.0, |b| b.get(lx, ly)),
            self.cache[2].map_or(0.0, |b| b.get(lx, ly)),
            if self.has_alpha {
                self.cache[3].map_or(0.0, |b| b.get(lx, ly))
            } else {
                1.0
            },
        ]
    }

    /// Samples a resolved world pixel, replicating [`Raster2D::sample_rgba`]
    /// exactly but with cached tile reads.
    fn sample_at(&mut self, x: i32, y: i32) -> [f32; 4] {
        match self.edge_mode.resolve_coord(x, y, self.bbox) {
            Some((rx, ry)) => {
                let (tc, lx, ly) = world_to_tile(rx, ry);
                self.fill_cache(tc);
                self.read_at(lx, ly)
            }
            None => [
                self.outside[0],
                self.outside[1],
                self.outside[2],
                if self.has_alpha { self.outside[3] } else { 0.0 },
            ],
        }
    }

    /// Samples through an arbitrary [`SamplingEdge`] and [`SampleFilter`],
    /// replicating [`STMapOp::sample`] exactly but with cached tile reads.
    /// Includes a dedicated Impulse fast path (single lookup).
    fn sample_op(&mut self, x: f64, y: f64, edge: SamplingEdge, filter: SampleFilter) -> [f32; 4] {
        let x = edge.limit_coordinate(x, self.bbox.min_x, self.bbox.max_x);
        let y = edge.limit_coordinate(y, self.bbox.min_y, self.bbox.max_y);
        let (xs, nx) = filter_taps(x, filter);
        let (ys, ny) = filter_taps(y, filter);

        // Impulse fast path: a single tap, a single resolved lookup.
        if nx == 1 && ny == 1 {
            return self.sample_resolved(xs[0].0, ys[0].0, edge);
        }

        let mut result = [0.0_f64; 4];
        for &(fy, wy) in &ys[..ny] {
            for &(fx, wx) in &xs[..nx] {
                let weight = wx * wy;
                if weight != 0.0 {
                    if let Some((rx, ry)) = edge.resolve(fx, fy, self.bbox) {
                        let (tc, lx, ly) = world_to_tile(rx, ry);
                        self.fill_cache(tc);
                        let vals = self.read_at(lx, ly);
                        for (sum, value) in result.iter_mut().zip(vals) {
                            *sum += f64::from(value) * weight;
                        }
                    }
                }
            }
        }
        result.map(|value| value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32)
    }

    /// Resolves `(x, y)` through `edge` and reads the cached tile.
    fn sample_resolved(&mut self, x: i64, y: i64, edge: SamplingEdge) -> [f32; 4] {
        match edge.resolve(x, y, self.bbox) {
            Some((rx, ry)) => {
                let (tc, lx, ly) = world_to_tile(rx, ry);
                self.fill_cache(tc);
                self.read_at(lx, ly)
            }
            None => [
                self.outside[0],
                self.outside[1],
                self.outside[2],
                if self.has_alpha { self.outside[3] } else { 0.0 },
            ],
        }
    }
}

impl NodeTrait for STMapNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        crate::blur::spatial_input_contexts(ctx, connected_ports, None)
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let src = raster_input(inputs, 0).ok_or(NodeError::MissingInput("src"))?;
        let Some(uv) = raster_input(inputs, 1) else {
            return Ok(inputs[0].clone());
        };
        let op = STMapOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        if op.mix <= 0.0 {
            return Ok(inputs[0].clone());
        }
        let mask = raster_input(inputs, 2);
        let weight = |factor: f32| {
            let factor = if factor.is_finite() {
                factor.clamp(0.0, 1.0)
            } else {
                0.0
            };
            op.mix
                * if op.invert_mask && mask.is_some() {
                    1.0 - factor
                } else {
                    factor
                }
        };
        let roi = crate::blur::raster_roi(ctx, uv.bbox);
        let mut output = Raster2D::new(uv.format.clone(), uv.bbox, EdgeMode::BlackOutside);
        for tile in tile_coords_for_roi(uv.bbox, roi) {
            let bounds = tile.to_bbox();
            let region = bounds.intersection(&uv.bbox);
            let uniform_weight = uniform_mask_value(mask, tile, region).map(weight);
            // One `SrcSampler` per tile: all src reads in this tile share the
            // 1-entry tile cache, eliminating per-pixel `HashMap` lookups.
            let mut sampler = SrcSampler::new(src);
            let uniform_warp =
                uniform_rgba(uv, tile, region).map(|rgba| op.warped(&mut sampler, rgba));
            let solid = match uniform_weight {
                Some(0.0) => uniform_rgba(src, tile, region),
                Some(1.0) => uniform_warp,
                _ => None,
            };
            if let Some(rgba) = solid {
                for (channel, value) in RGBA.into_iter().zip(rgba) {
                    output
                        .channels
                        .entry(channel)
                        .or_default()
                        .insert(tile, Arc::new(TileBuffer::new_uniform(value)));
                }
                continue;
            }
            // Cache per-tile TileBuffer references for direct reads, avoiding
            // per-pixel `Raster2D::sample_rgba` HashMap lookups.
            // All pixels in `region` lie inside `uv.bbox` and map to this
            // output tile's local coordinates.
            let uv_red = uv
                .channel(&Channel::RgbaRed)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let uv_green = uv
                .channel(&Channel::RgbaGreen)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let uv_blue = uv
                .channel(&Channel::RgbaBlue)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let uv_alpha = uv
                .channel(&Channel::RgbaAlpha)
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let uv_has_alpha = uv.channels.contains_key(&Channel::RgbaAlpha);

            let mask_plane = mask
                .and_then(|m| {
                    m.channel(&Channel::RgbaAlpha)
                        .or_else(|| m.channel(&Channel::RgbaRed))
                })
                .and_then(|p| p.get(&tile))
                .map(Arc::as_ref);
            let mask_bbox = mask.map(|m| m.bbox).unwrap_or_default();
            let mask_edge = mask.map(|m| m.edge_mode).unwrap_or(EdgeMode::BlackOutside);

            let lx_offset = bounds.min_x as u32;
            let ly_offset = bounds.min_y as u32;

            let read_uv = |wx: i32, wy: i32| -> [f32; 4] {
                let lx = wx.wrapping_sub(lx_offset as i32) as u32;
                let ly = wy.wrapping_sub(ly_offset as i32) as u32;
                let r = uv_red.map_or(0.0, |b| b.get(lx, ly));
                let g = uv_green.map_or(0.0, |b| b.get(lx, ly));
                let b = uv_blue.map_or(0.0, |b| b.get(lx, ly));
                let a = if uv_has_alpha {
                    uv_alpha.map_or(0.0, |b| b.get(lx, ly))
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
                    // Mask tile differs from output tile; fall back to the
                    // full raster lookup for correctness.
                    return mask_value(mask, wx, wy);
                }
                buffer.get(lx, ly)
            };

            let first = {
                let wx = region.min_x;
                let wy = region.min_y;
                let mix = uniform_weight.unwrap_or_else(|| weight(read_mask(wx, wy)));
                if mix <= 0.0 {
                    sampler.sample_at(wx, wy)
                } else {
                    let uv_rgba = read_uv(wx, wy);
                    let warped = uniform_warp.unwrap_or_else(|| op.warped(&mut sampler, uv_rgba));
                    if mix >= 1.0 {
                        warped
                    } else {
                        let base = sampler.sample_at(wx, wy);
                        std::array::from_fn(|index| {
                            let mix = f64::from(mix);
                            (f64::from(base[index]) * (1.0 - mix) + f64::from(warped[index]) * mix)
                                as f32
                        })
                    }
                }
            };
            let mut values = first.map(|value| vec![value; TILE_PIXELS]);
            for y in region.min_y..region.max_y {
                let row = (y - bounds.min_y) as usize * TILE_SIZE as usize;
                for x in region.min_x..region.max_x {
                    let index = row + (x - bounds.min_x) as usize;
                    let wx = x;
                    let wy = y;
                    let mix = uniform_weight.unwrap_or_else(|| weight(read_mask(wx, wy)));
                    let rgba = if mix <= 0.0 {
                        sampler.sample_at(wx, wy)
                    } else {
                        let uv_rgba = read_uv(wx, wy);
                        let warped =
                            uniform_warp.unwrap_or_else(|| op.warped(&mut sampler, uv_rgba));
                        if mix >= 1.0 {
                            warped
                        } else {
                            let base = sampler.sample_at(wx, wy);
                            std::array::from_fn(|index| {
                                let mix = f64::from(mix);
                                (f64::from(base[index]) * (1.0 - mix)
                                    + f64::from(warped[index]) * mix)
                                    as f32
                            })
                        }
                    };
                    for (plane, value) in values.iter_mut().zip(rgba) {
                        plane[index] = value;
                    }
                }
            }
            for (channel, values) in RGBA.into_iter().zip(values) {
                let buffer = TileBuffer::from_vec_or_uniform(values, ctx.governor())?;
                output
                    .channels
                    .entry(channel)
                    .or_default()
                    .insert(tile, Arc::new(buffer));
            }
        }
        Ok(raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = STMapOp::from_knobs(&self.knobs);
        format!(
            "STMap {{\n uv_channels {}\n flip_v {}\n unpremult_uv {}\n filter {}\n edge_mode {}\n invert_mask {}\n mix {}\n}}",
            if op.ba { "ba" } else { "rg" },
            op.flip_v,
            op.unpremult_uv,
            op.filter.as_str(),
            op.edge.name(),
            op.invert_mask,
            format_float(op.mix),
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "STMap", default_knobs, factory: || Arc::new(STMapNode::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::{ClipOutputToFormat, MemoryGovernor, ViewportRoi};
    use tanova_render::Format;

    fn raster(width: u32, height: u32) -> Raster2D {
        Raster2D::for_format(Format::new("test", width, height, 1.0))
    }

    fn pixel(raster: &mut Raster2D, x: i32, y: i32, rgba: [f32; 4]) {
        for (channel, value) in RGBA.into_iter().zip(rgba) {
            raster.set_pixel(channel, x, y, value, None).unwrap();
        }
    }

    fn ramp() -> Raster2D {
        let mut src = raster(4, 2);
        for y in 0..2 {
            for x in 0..4 {
                // Deliberately omit the alpha plane.
                src.set_pixel(Channel::RgbaRed, x, y, (1 + x + 4 * y) as f32, None)
                    .unwrap();
            }
        }
        src
    }

    fn eval(knobs: &[(&str, KnobValue)], inputs: &[Packet], ctx: &EvalContext) -> Packet {
        let mut table = default_knobs();
        for (name, value) in knobs {
            table.insert(*name, value.clone());
        }
        STMapNode::from_knobs(table).evaluate(ctx, inputs).unwrap()
    }

    #[test]
    fn identity_at_pixel_centers_matches_all_filters() {
        let mut uv = raster(4, 2);
        for y in 0..2 {
            for x in 0..4 {
                pixel(
                    &mut uv,
                    x,
                    y,
                    [(x as f32 + 0.5) / 4.0, (y as f32 + 0.5) / 2.0, 0.0, 1.0],
                );
            }
        }
        let inputs = [raster_packet(ramp()), raster_packet(uv)];
        let src = inputs[0].get::<Raster2D>().unwrap();
        for filter in SampleFilter::ALL {
            let packet = eval(
                &[("filter", KnobValue::Text(filter.as_str().into()))],
                &inputs,
                &EvalContext::new(),
            );
            let output = packet.get::<Raster2D>().unwrap();
            for y in 0..2 {
                for x in 0..4 {
                    assert_eq!(
                        output.sample_rgba(x, y),
                        src.sample_rgba(x, y),
                        "{filter:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn flip_ba_and_premultiplied_uv_preserve_expected_coordinates() {
        let mut uv = raster(2, 1);
        pixel(&mut uv, 0, 0, [0.125, 0.25, 0.375, 0.25]);
        let mut inputs = [raster_packet(ramp()), raster_packet(uv)];
        for (knob, expected) in [
            (("flip_v", KnobValue::Bool(true)), 5.0),
            (("uv_channels", KnobValue::Text("ba".into())), 2.0),
        ] {
            let output = eval(&[knob], &inputs, &EvalContext::new());
            assert_eq!(
                output.get::<Raster2D>().unwrap().sample_rgba(0, 0),
                [expected, 0.0, 0.0, 1.0]
            );
        }
        pixel(
            inputs[1].get_mut::<Raster2D>().unwrap(),
            0,
            0,
            [0.1875, 0.125, 0.0, 0.5],
        );
        let packet = eval(
            &[("unpremult_uv", KnobValue::Bool(true))],
            &inputs,
            &EvalContext::new(),
        );
        let output = packet.get::<Raster2D>().unwrap();
        assert_eq!(output.bbox, BBox::new(0, 0, 2, 1));
        assert_eq!(output.format.width, 2);
        assert_eq!(output.sample_rgba(0, 0), [2.0, 0.0, 0.0, 1.0]);
        assert_eq!(output.sample_rgba(1, 0), [0.0; 4]);
    }

    #[test]
    fn edge_modes_and_nonfinite_uv_have_exact_results() {
        let mut uv = raster(2, 1);
        pixel(&mut uv, 0, 0, [-0.375, 0.25, 0.0, 1.0]); // x = -2
        pixel(&mut uv, 1, 0, [f32::NAN, 0.25, 0.0, 1.0]);
        let inputs = [raster_packet(ramp()), raster_packet(uv)];
        for (mode, expected) in [
            ("black", [0.0; 4]),
            ("clamp", [1.0, 0.0, 0.0, 1.0]),
            ("repeat", [3.0, 0.0, 0.0, 1.0]),
            ("mirror", [2.0, 0.0, 0.0, 1.0]),
        ] {
            let packet = eval(
                &[("edge_mode", KnobValue::Text(mode.into()))],
                &inputs,
                &EvalContext::new(),
            );
            let output = packet.get::<Raster2D>().unwrap();
            assert_eq!(output.sample_rgba(0, 0), expected, "{mode}");
            assert_eq!(output.sample_rgba(1, 0), [0.0; 4], "{mode}");
        }
    }

    #[test]
    fn optional_uv_mask_and_mix_use_correct_ports_and_passthrough() {
        let mut src = raster_packet(ramp());
        src.insert("passthrough marker");
        let ctx = EvalContext::new();
        assert_eq!(
            eval(&[], std::slice::from_ref(&src), &ctx).get::<&str>(),
            Some(&"passthrough marker")
        );
        let mut uv = raster(2, 1);
        pixel(&mut uv, 0, 0, [0.875, 0.25, 0.0, 1.0]);
        pixel(&mut uv, 1, 0, [0.875, 0.25, 0.0, 1.0]);
        let mut mask = raster(2, 1);
        pixel(&mut mask, 0, 0, [0.0; 4]);
        pixel(&mut mask, 1, 0, [1.0; 4]);
        let inputs = [src, raster_packet(uv), raster_packet(mask)];
        let knobs = [
            ("invert_mask", KnobValue::Bool(true)),
            ("mix", KnobValue::Float(0.5)),
        ];
        let packet = eval(&knobs, &inputs, &ctx);
        let raster = packet.get::<Raster2D>().unwrap();
        assert_eq!(raster.sample_rgba(0, 0), [2.5, 0.0, 0.0, 1.0]);
        assert_eq!(raster.sample_rgba(1, 0), [2.0, 0.0, 0.0, 1.0]);
        let unmasked = eval(&knobs, &inputs[..2], &ctx);
        assert_eq!(
            unmasked.get::<Raster2D>().unwrap().sample_rgba(0, 0),
            [2.5, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            eval(&[("mix", KnobValue::Float(0.0))], &inputs, &ctx).get::<&str>(),
            Some(&"passthrough marker")
        );
    }

    #[test]
    fn roi_keeps_source_unclipped_and_culls_output_tiles() {
        // Top-down Viewer ROI y=0..1 with format_height=512 maps to bottom-up
        // row 511..512, outside the 512x1 source's only row 0, so the output
        // tile is culled and row 0 reads transparent black.
        let mut ctx = EvalContext::new();
        ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 1,
            max_y: 1,
            format_height: 512,
        });
        ctx.insert(ClipOutputToFormat);
        ctx.insert(MemoryGovernor::new(0));
        let ports = [PortId(0), PortId(1), PortId(2)];
        let inputs = STMapNode::new().upstream_inputs(&ctx, &ports);
        assert_eq!(inputs.len(), 3);
        for ((port, upstream), expected) in inputs.iter().zip(ports) {
            assert_eq!(*port, expected);
            assert!(upstream.viewport_roi().is_none());
            assert!(!upstream.contains::<ClipOutputToFormat>());
        }
        let mut src = raster(512, 1);
        src.set_pixel(Channel::RgbaRed, 300, 0, 9.0, None).unwrap();
        let mut uv = raster(512, 1);
        let tile = tanova_render::TileCoord::new(0, 0);
        uv.channels
            .entry(Channel::RgbaRed)
            .or_default()
            .insert(tile, Arc::new(TileBuffer::new_uniform(300.5 / 512.0)));
        uv.channels
            .entry(Channel::RgbaGreen)
            .or_default()
            .insert(tile, Arc::new(TileBuffer::new_uniform(0.5)));
        let packet = eval(
            &[],
            &[raster_packet(src.clone()), raster_packet(uv.clone())],
            &ctx,
        );
        let output = packet.get::<Raster2D>().unwrap();
        // RGB culled (row 0 outside bottom-up ROI); alpha defaults opaque.
        assert_eq!(output.sample_rgba(0, 0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(output.channel(&Channel::RgbaRed).map_or(0, |p| p.len()), 0);
        assert_eq!(output.estimated_bytes(), 0);

        // Top-down ROI y=511..512 with format_height=512 maps to bottom-up row
        // 0..1, so the source tile is evaluated and the warped pixel is read.
        let mut ctx = EvalContext::new();
        ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 511,
            max_x: 1,
            max_y: 512,
            format_height: 512,
        });
        ctx.insert(ClipOutputToFormat);
        ctx.insert(MemoryGovernor::new(0));
        let packet = eval(&[], &[raster_packet(src), raster_packet(uv)], &ctx);
        let output = packet.get::<Raster2D>().unwrap();
        assert_eq!(output.sample_rgba(0, 0), [9.0, 0.0, 0.0, 1.0]);
        assert_eq!(output.channel(&Channel::RgbaRed).unwrap().len(), 1);
    }

    #[test]
    fn bilinear_samples_fractional_centers_and_dense_tiles_obey_governor() {
        let mut uv = raster(2, 1);
        pixel(&mut uv, 0, 0, [0.25, 0.25, 0.0, 1.0]);
        pixel(&mut uv, 1, 0, [0.5, 0.25, 0.0, 1.0]);
        let inputs = [raster_packet(ramp()), raster_packet(uv)];
        let packet = eval(&[], &inputs, &EvalContext::new());
        let output = packet.get::<Raster2D>().unwrap();
        assert_eq!(output.sample_rgba(0, 0), [1.5, 0.0, 0.0, 1.0]);
        assert_eq!(output.sample_rgba(1, 0), [2.5, 0.0, 0.0, 1.0]);
        let mut ctx = EvalContext::new();
        ctx.insert(MemoryGovernor::new(0));
        assert!(matches!(
            STMapNode::new().evaluate(&ctx, &inputs),
            Err(NodeError::MemoryExceeded { .. })
        ));
    }

    #[test]
    fn requires_source() {
        assert!(matches!(
            STMapNode::new().evaluate(&EvalContext::new(), &[]),
            Err(NodeError::MissingInput("src"))
        ));
    }
}
