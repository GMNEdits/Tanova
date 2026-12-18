//! Sample a source raster using a normalized UV coordinate raster.

use std::sync::Arc;

use crate::util::{bool_knob, float_knob, format_float, raster_input, raster_packet, text_knob};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    PortId,
};
use tanova_render::ops::{SampleFilter, mask_value, uniform_mask_value, uniform_rgba};
use tanova_render::{
    BBox, Channel, EdgeMode, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, tile_coords_for_roi,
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

    fn warped(&self, src: &Raster2D, uv: [f32; 4]) -> [f32; 4] {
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
        let format = src.format.to_bbox();
        if src.format.width == 0
            || src.format.height == 0
            || src.bbox.is_empty()
            || !u.is_finite()
            || !v.is_finite()
        {
            return [0.0; 4];
        }
        if self.flip_v {
            v = 1.0 - v;
        }
        let x = f64::from(format.min_x) + u * f64::from(src.format.width) - 0.5;
        let y = f64::from(format.min_y) + v * f64::from(src.format.height) - 0.5;
        self.sample(src, x, y)
    }

    fn sample(&self, src: &Raster2D, x: f64, y: f64) -> [f32; 4] {
        let x = self
            .edge
            .limit_coordinate(x, src.bbox.min_x, src.bbox.max_x);
        let y = self
            .edge
            .limit_coordinate(y, src.bbox.min_y, src.bbox.max_y);
        let sample = |x, y| {
            self.edge
                .resolve(x, y, src.bbox)
                .map_or([0.0; 4], |(x, y)| src.sample_rgba(x, y))
        };
        let (xs, nx) = filter_taps(x, self.filter);
        let (ys, ny) = filter_taps(y, self.filter);
        if nx == 1 && ny == 1 {
            return sample(xs[0].0, ys[0].0);
        }

        let mut result = [0.0_f64; 4];
        for &(y, wy) in &ys[..ny] {
            for &(x, wx) in &xs[..nx] {
                let weight = wx * wy;
                if weight != 0.0 {
                    for (sum, value) in result.iter_mut().zip(sample(x, y)) {
                        *sum += f64::from(value) * weight;
                    }
                }
            }
        }
        result.map(|value| value.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32)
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
        let roi = ctx
            .viewport_roi()
            .map(|roi| BBox::new(roi.min_x, roi.min_y, roi.max_x, roi.max_y));
        let mut output = Raster2D::new(uv.format.clone(), uv.bbox, EdgeMode::BlackOutside);
        for tile in tile_coords_for_roi(uv.bbox, roi) {
            let bounds = tile.to_bbox();
            let region = bounds.intersection(&uv.bbox);
            let uniform_weight = uniform_mask_value(mask, tile, region).map(weight);
            let uniform_warp = uniform_rgba(uv, tile, region).map(|rgba| op.warped(src, rgba));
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
            let pixel = |wx, wy| {
                let mix = uniform_weight.unwrap_or_else(|| weight(mask_value(mask, wx, wy)));
                if mix <= 0.0 {
                    src.sample_rgba(wx, wy)
                } else {
                    let warped =
                        uniform_warp.unwrap_or_else(|| op.warped(src, uv.sample_rgba(wx, wy)));
                    if mix >= 1.0 {
                        warped
                    } else {
                        let base = src.sample_rgba(wx, wy);
                        std::array::from_fn(|index| {
                            let mix = f64::from(mix);
                            (f64::from(base[index]) * (1.0 - mix) + f64::from(warped[index]) * mix)
                                as f32
                        })
                    }
                }
            };
            let first = pixel(region.min_x, region.min_y);
            let mut values = first.map(|value| vec![value; TILE_PIXELS]);
            for y in region.min_y..region.max_y {
                let row = (y - bounds.min_y) as usize * TILE_SIZE as usize;
                for x in region.min_x..region.max_x {
                    let index = row + (x - bounds.min_x) as usize;
                    for (plane, value) in values.iter_mut().zip(pixel(x, y)) {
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
        let mut ctx = EvalContext::new();
        ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 1,
            max_y: 1,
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
        let packet = eval(&[], &[raster_packet(src), raster_packet(uv)], &ctx);
        let output = packet.get::<Raster2D>().unwrap();
        assert_eq!(output.sample_rgba(0, 0), [9.0, 0.0, 0.0, 1.0]);
        assert_eq!(output.channel(&Channel::RgbaRed).unwrap().len(), 1);
        assert_eq!(output.estimated_bytes(), 0);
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
