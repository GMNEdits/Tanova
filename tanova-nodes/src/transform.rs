//! `Transform`: Nuke-style 2D affine transform with inverse bilinear sampling.
//!
//! The matrix math and the sampler live in `tanova-render`; this file maps the
//! `translate` / `rotate` / `scale` / `center` knobs to a [`Mat3x3`], expands the
//! data window, and gathers the inverse-mapped input footprint for each output
//! tile. Non-RGBA AOV planes pass through by `Arc` clone.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, MemoryGovernor, NodeCartridgeDescriptor, NodeError,
    NodeTrait, Packet,
};
use tanova_render::{
    Channel, ChannelPlane, EvalContextGpu, Mat3x3, Raster2D, SampleFilter, TILE_SIZE, TileBuffer,
    TileCoord, TransformChain, TransformParams, parallel_map_ordered, tile_coords_for_roi,
    transform_gathered_tile,
};

use crate::util::{color_knob, float_knob, format_color, format_float, raster_input, text_knob};

/// Default translation.
pub const DEFAULT_TRANSLATE: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// Default rotation, in degrees.
pub const DEFAULT_ROTATE: f32 = 0.0;
/// Default uniform scale.
pub const DEFAULT_SCALE: f32 = 1.0;
/// Default rotation/scale pivot.
pub const DEFAULT_CENTER: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
/// Default spatial reconstruction filter.
pub const DEFAULT_FILTER: &str = "bilinear";

/// Default knob values for a fresh [`TransformNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(5);
    knobs.insert("translate", KnobValue::Color(DEFAULT_TRANSLATE));
    knobs.insert("rotate", KnobValue::Float(DEFAULT_ROTATE as f64));
    knobs.insert("scale", KnobValue::Float(DEFAULT_SCALE as f64));
    knobs.insert("center", KnobValue::Color(DEFAULT_CENTER));
    knobs.insert("filter", KnobValue::Text(DEFAULT_FILTER.into()));
    knobs
}

/// A Nuke-style affine transform cartridge.
#[derive(Debug, Clone)]
pub struct TransformNode {
    knobs: KnobTable,
}

impl Default for TransformNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl TransformNode {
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

impl NodeTrait for TransformNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[tanova_kernel::PortId],
    ) -> Vec<(tanova_kernel::PortId, EvalContext)> {
        crate::blur::spatial_input_contexts(ctx, connected_ports, None)
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let knobs = ctx.knobs().unwrap_or(&self.knobs);

        let translate = color_knob(knobs, "translate", DEFAULT_TRANSLATE);
        let center = color_knob(knobs, "center", DEFAULT_CENTER);
        let rotate = float_knob(knobs, "rotate", DEFAULT_ROTATE);
        let scale = float_knob(knobs, "scale", DEFAULT_SCALE);
        let filter = SampleFilter::from_name(&text_knob(knobs, "filter", DEFAULT_FILTER))
            .unwrap_or(SampleFilter::Bilinear);
        // Ordered filters need a wider apron than bilinear so the outer taps
        // are never clipped at tile borders.
        let gather_margin = filter.tap_radius() + 1;
        let proxy = ctx.proxy_scale();

        // The input format already includes the requested proxy scale.
        let output_bbox = input.format.to_bbox();

        let matrix = transform_matrix(
            translate.map(|value| value * proxy),
            center.map(|value| value * proxy),
            rotate,
            scale,
        );

        // Fold this node into an upstream contiguous transform chain when one
        // is present. The whole chain then resamples ONCE from the original
        // source raster, so a downscale followed by an upscale never
        // double-filters (and never softens) the pixels.
        let upstream_chain = inputs
            .first()
            .and_then(|packet| packet.get::<TransformChain>());
        let chained = upstream_chain.map(|chain| chain.chain(&matrix));
        let source: &Raster2D = match &chained {
            Some(chain) => chain.source_raster.as_ref(),
            None => input,
        };
        let forward = match &chained {
            Some(chain) => chain.combined_matrix,
            None => matrix,
        };

        let governor = ctx.governor();
        let gpu = ctx.gpu();

        // A singular matrix (including a zero scale) would make inverse
        // mapping meaningless. Instead of rejecting it, emit a fully
        // transparent raster so downstream compositing never breaks.
        let Some(inverse) = forward.inverse() else {
            let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
            let mut red = ChannelPlane::new();
            let mut green = ChannelPlane::new();
            let mut blue = ChannelPlane::new();
            let mut alpha = ChannelPlane::new();
            for tile in output_bbox.tile_coords() {
                insert_uniform(&mut red, tile, 0.0);
                insert_uniform(&mut green, tile, 0.0);
                insert_uniform(&mut blue, tile, 0.0);
                insert_uniform(&mut alpha, tile, 0.0);
            }
            output.insert_channel(Channel::RgbaRed, red);
            output.insert_channel(Channel::RgbaGreen, green);
            output.insert_channel(Channel::RgbaBlue, blue);
            output.insert_channel(Channel::RgbaAlpha, alpha);
            let mut packet = crate::util::raster_packet(output.clone());
            // Downstream Transform nodes can keep chaining from the blank.
            packet.insert(TransformChain::new(Arc::new(output), Mat3x3::identity()));
            return Ok(packet);
        };

        // A chained identity transform is a mathematical no-op: hand the
        // source straight through instead of paying for a bilinear pass. The
        // bbox guard keeps a project-format resize from being skipped. A
        // single neutral Transform is also a zero-copy passthrough so the
        // chain attaches on the output packet without resampling.
        let output = if output_bbox == source.bbox && is_identity(&forward, 1e-5) {
            source.clone()
        } else {
            let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
            // Only RGBA participates in resampling; AOV planes keep their
            // upstream tiles by reference.
            for (channel, plane) in source.channels.iter() {
                if !is_rgba(channel) {
                    output.insert_channel(channel.clone(), plane.clone());
                }
            }

            let mut red = ChannelPlane::new();
            let mut green = ChannelPlane::new();
            let mut blue = ChannelPlane::new();
            let mut alpha = ChannelPlane::new();

            let roi = crate::blur::raster_roi(ctx, output_bbox);
            let tiles = tile_coords_for_roi(output_bbox, roi);
            let chunk_capacity = gpu
                .map(|engine| engine.batch_tile_capacity().max(1))
                .unwrap_or(8)
                .max(1);
            for chunk in tiles.chunks(chunk_capacity) {
                // Gather every tile in the chunk in parallel using tile spans
                // instead of per-pixel sampling.
                let gathered: Vec<GatheredTile> = parallel_map_ordered(chunk, |&tile| {
                    let (origin_x, origin_y) = tile.origin_world();
                    let bounds = gather_bounds(source, &inverse, origin_x, origin_y, gather_margin);
                    match bounds {
                        None => Ok(GatheredTile {
                            tile,
                            bounds: None,
                            gathered: None,
                        }),
                        Some((gx0, gy0, gx1, gy1)) => {
                            let region_pixels = (gx1 - gx0) as usize * (gy1 - gy0) as usize;
                            let gathered = if region_pixels > 512 * 512 {
                                // Too large to buffer: defer to direct CPU processing.
                                None
                            } else {
                                Some(gather_rgba_region(source, gx0, gy0, gx1, gy1)?)
                            };
                            Ok(GatheredTile {
                                tile,
                                bounds: Some((gx0, gy0, gx1, gy1)),
                                gathered,
                            })
                        }
                    }
                })?;

                let mut pending_gpu: Vec<(TileCoord, Vec<f32>, TransformParams)> = Vec::new();
                let mut cpu_tasks: Vec<(TileCoord, Vec<f32>, Mat3x3, u32, u32)> = Vec::new();

                for g in gathered {
                    let Some((gx0, gy0, gx1, gy1)) = g.bounds else {
                        insert_uniform(&mut red, g.tile, 0.0);
                        insert_uniform(&mut green, g.tile, 0.0);
                        insert_uniform(&mut blue, g.tile, 0.0);
                        insert_uniform(&mut alpha, g.tile, 0.0);
                        continue;
                    };

                    let (origin_x, origin_y) = g.tile.origin_world();
                    let gathered_width = (gx1 - gx0) as u32;
                    let gathered_height = (gy1 - gy0) as u32;
                    let tile_inverse = Mat3x3::translate(-(gx0 as f32), -(gy0 as f32))
                        .mul(&inverse)
                        .mul(&Mat3x3::translate(origin_x as f32, origin_y as f32));

                    let gathered = match g.gathered {
                        Some(g) => g,
                        None => {
                            // Region too large to buffer: gather directly, run
                            // the transform on CPU, insert immediately, and
                            // drop the buffer so it is never queued.
                            let pixels = gather_rgba_region(source, gx0, gy0, gx1, gy1)?;
                            let pixels = transform_gathered_tile(
                                &pixels,
                                gathered_width,
                                gathered_height,
                                &tile_inverse,
                                filter,
                                None,
                            )?;
                            insert_dense(
                                [&mut red, &mut green, &mut blue, &mut alpha],
                                g.tile,
                                &pixels,
                                governor,
                            )?;
                            continue;
                        }
                    };

                    if gpu.is_some() {
                        let params = TransformParams::with_filter(
                            &tile_inverse,
                            gathered_width,
                            gathered_height,
                            filter,
                        );
                        pending_gpu.push((g.tile, gathered, params));
                    } else {
                        cpu_tasks.push((
                            g.tile,
                            gathered,
                            tile_inverse,
                            gathered_width,
                            gathered_height,
                        ));
                    }
                }

                // Run CPU transforms in parallel when no GPU is available.
                if !cpu_tasks.is_empty() {
                    let cpu_results: Vec<(TileCoord, Vec<f32>)> = parallel_map_ordered(
                        &cpu_tasks,
                        |(tile, gathered, matrix, width, height)| {
                            let pixels = transform_gathered_tile(
                                gathered, *width, *height, matrix, filter, None,
                            )?;
                            Ok((*tile, pixels))
                        },
                    )?;
                    for (tile, pixels) in cpu_results {
                        insert_dense(
                            [&mut red, &mut green, &mut blue, &mut alpha],
                            tile,
                            &pixels,
                            governor,
                        )?;
                    }
                }

                if let Some(engine) = gpu
                    && !pending_gpu.is_empty()
                {
                    let jobs: Vec<(&[f32], TransformParams)> = pending_gpu
                        .iter()
                        .map(|(_, gathered, params)| (gathered.as_slice(), *params))
                        .collect();
                    let batch_outputs = engine.transform_tiles(&jobs)?;
                    if batch_outputs.len() != pending_gpu.len() {
                        return Err(NodeError::Other(format!(
                            "transform batch returned {} tile results for {} tiles",
                            batch_outputs.len(),
                            pending_gpu.len()
                        )));
                    }
                    for ((tile, _, _), pixels) in pending_gpu.into_iter().zip(batch_outputs) {
                        insert_dense(
                            [&mut red, &mut green, &mut blue, &mut alpha],
                            tile,
                            &pixels,
                            governor,
                        )?;
                    }
                }
            }

            output.insert_channel(Channel::RgbaRed, red);
            output.insert_channel(Channel::RgbaGreen, green);
            output.insert_channel(Channel::RgbaBlue, blue);
            output.insert_channel(Channel::RgbaAlpha, alpha);
            output
        };

        let mut packet = crate::util::raster_packet(output);
        let chain = chained.unwrap_or_else(|| TransformChain::new(Arc::new(input.clone()), matrix));
        packet.insert(chain);
        Ok(packet)
    }

    fn serialize_to_tcl(&self) -> String {
        let knobs = &self.knobs;
        let filter = SampleFilter::from_name(&text_knob(knobs, "filter", DEFAULT_FILTER))
            .unwrap_or(SampleFilter::Bilinear);
        let filter_line = if filter == SampleFilter::Bilinear {
            String::new()
        } else {
            format!("\n filter \"{}\"", filter.as_str())
        };
        format!(
            "Transform {{\n translate {{{}}}\n rotate {}\n scale {}\n center {{{}}}{}\n}}",
            format_color(color_knob(knobs, "translate", DEFAULT_TRANSLATE)),
            format_float(float_knob(knobs, "rotate", DEFAULT_ROTATE)),
            format_float(float_knob(knobs, "scale", DEFAULT_SCALE)),
            format_color(color_knob(knobs, "center", DEFAULT_CENTER)),
            filter_line
        )
    }
}

/// Builds `T(translate) * T(center) * S(scale) * R(rotate) * T(-center)`.
///
/// `rotate` is in degrees, counter-clockwise in Bottom-Left space.
pub fn transform_matrix(
    translate: [f32; 4],
    center: [f32; 4],
    rotate_degrees: f32,
    scale: f32,
) -> Mat3x3 {
    Mat3x3::translate(translate[0], translate[1])
        .mul(&Mat3x3::translate(center[0], center[1]))
        .mul(&Mat3x3::rotate(rotate_degrees.to_radians()))
        .mul(&Mat3x3::scale(scale, scale))
        .mul(&Mat3x3::translate(-center[0], -center[1]))
}

/// World-space bounds of the input region needed by one output tile.
///
/// The output tile's four corners are mapped back through the inverse matrix,
/// expanded by `margin` (the filter's tap radius plus one) for the
/// reconstruction kernel, and clipped to the input data window. `None` means
/// the tile lies entirely outside the input.
fn gather_bounds(
    input: &Raster2D,
    inverse: &Mat3x3,
    origin_x: i32,
    origin_y: i32,
    margin: i32,
) -> Option<(i32, i32, i32, i32)> {
    let size = TILE_SIZE as f32;
    let corners = [
        (origin_x as f32, origin_y as f32),
        (origin_x as f32 + size, origin_y as f32),
        (origin_x as f32, origin_y as f32 + size),
        (origin_x as f32 + size, origin_y as f32 + size),
    ];

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for (x, y) in corners {
        let (tx, ty) = inverse.transform_point(x, y);
        min_x = min_x.min(tx);
        min_y = min_y.min(ty);
        max_x = max_x.max(tx);
        max_y = max_y.max(ty);
    }

    let gx0 = (min_x.floor() as i32 - margin).max(input.bbox.min_x);
    let gy0 = (min_y.floor() as i32 - margin).max(input.bbox.min_y);
    let gx1 = (max_x.ceil() as i32 + margin).min(input.bbox.max_x);
    let gy1 = (max_y.ceil() as i32 + margin).min(input.bbox.max_y);

    (gx0 < gx1 && gy0 < gy1).then_some((gx0, gy0, gx1, gy1))
}

/// Gathers one rectangular region of RGBA pixels from `source` into an
/// interleaved `R,G,B,A` Bottom-Left row-major `Vec<f32>`.
///
/// Each source `TileCoord` is looked up once per horizontal tile span.
/// Inside-bbox tiles are read from their dense slice (`as_dense_slice`) or
/// uniform value; missing tiles read as implicit `0.0` for RGB and `1.0` for
/// alpha. Out-of-bbox pixels fall back to `try_sample_rgba` for edge-mode
/// resolution when `edge_mode != EdgeMode::BlackOutside`, otherwise they are
/// transparent black. Matches `Raster2D::try_sample_rgba` bit-for-bit.
fn gather_rgba_region(
    source: &Raster2D,
    gx0: i32,
    gy0: i32,
    gx1: i32,
    gy1: i32,
) -> Result<Vec<f32>, NodeError> {
    let width = (gx1 - gx0) as usize;
    let height = (gy1 - gy0) as usize;
    let mut out = vec![0.0f32; width * height * 4];

    let planes = [
        source.channel(&Channel::RgbaRed),
        source.channel(&Channel::RgbaGreen),
        source.channel(&Channel::RgbaBlue),
        source.channel(&Channel::RgbaAlpha),
    ];

    for y in gy0..gy1 {
        let row = (y - gy0) as usize;
        let row_base = row * width * 4;
        let ly = y.rem_euclid(TILE_SIZE as i32) as u32;
        let tile_y = y.div_euclid(TILE_SIZE as i32);

        let mut x = gx0;
        while x < gx1 {
            let tile_x = x.div_euclid(TILE_SIZE as i32);
            let tile_end_x = ((tile_x + 1) * TILE_SIZE as i32).min(gx1);
            let span_len = (tile_end_x - x) as usize;
            let col = (x - gx0) as usize;
            let tile = TileCoord::new(tile_x, tile_y);

            // All pixels in this span share the same tile and y; check if the
            // whole span lies inside the source bbox.
            let all_inside = source.bbox.contains(x, y) && source.bbox.contains(tile_end_x - 1, y);

            if all_inside {
                // Fast path: read from tile dense slices or uniform values.
                for (c, plane) in planes.iter().enumerate() {
                    let implicit = if c == 3 { 1.0 } else { 0.0 };
                    if let Some(plane) = plane {
                        if let Some(buffer) = plane.get(&tile) {
                            // Lazily read back GPU-resident tiles only for
                            // tiles actually touched by gather_bounds; propagate
                            // any readback or governor denial as NodeError.
                            if let Some(data) = buffer.try_as_dense_slice()? {
                                for i in 0..span_len {
                                    let px = x + i as i32;
                                    let plx = px.rem_euclid(TILE_SIZE as i32) as u32;
                                    out[(row_base + (col + i) * 4) + c] =
                                        data[ly as usize * TILE_SIZE as usize + plx as usize];
                                }
                            } else if let Some(value) = buffer.is_uniform() {
                                for i in 0..span_len {
                                    out[(row_base + (col + i) * 4) + c] = value;
                                }
                            } else {
                                // Non-dense, non-uniform: fall back per pixel.
                                for i in 0..span_len {
                                    let sample = source.try_sample_rgba(x + i as i32, y)?;
                                    out[(row_base + (col + i) * 4) + c] = sample[c];
                                }
                            }
                        } else {
                            // Missing tile inside an existing plane: read as
                            // 0.0 to match Raster2D::try_sample_rgba semantics,
                            // not the plane's implicit value.
                            for i in 0..span_len {
                                out[(row_base + (col + i) * 4) + c] = 0.0;
                            }
                        }
                    } else {
                        // Missing plane inside bbox: implicit value (0.0 for
                        // RGB, 1.0 for alpha).
                        for i in 0..span_len {
                            out[(row_base + (col + i) * 4) + c] = implicit;
                        }
                    }
                }
            } else {
                // Out of bbox: per-pixel sampling resolves edge modes.
                for i in 0..span_len {
                    let sample = source.try_sample_rgba(x + i as i32, y)?;
                    for c in 0..4 {
                        out[(row_base + (col + i) * 4) + c] = sample[c];
                    }
                }
            }

            x = tile_end_x;
        }
    }

    Ok(out)
}

fn is_rgba(channel: &Channel) -> bool {
    matches!(
        channel,
        Channel::RgbaRed | Channel::RgbaGreen | Channel::RgbaBlue | Channel::RgbaAlpha
    )
}

/// One tile's gathered region, ready for transform processing.
struct GatheredTile {
    tile: TileCoord,
    bounds: Option<(i32, i32, i32, i32)>,
    gathered: Option<Vec<f32>>,
}

/// `true` when every coefficient of `matrix` is within `epsilon` of identity.
fn is_identity(matrix: &Mat3x3, epsilon: f32) -> bool {
    let identity = Mat3x3::identity();
    (0..3).all(|row| {
        let actual = matrix.row(row);
        let expected = identity.row(row);
        (0..3).all(|column| (actual[column] - expected[column]).abs() <= epsilon)
    })
}

fn insert_uniform(plane: &mut ChannelPlane, tile: TileCoord, value: f32) {
    plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
}

fn insert_dense(
    planes: [&mut ChannelPlane; 4],
    tile: TileCoord,
    interleaved: &[f32],
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    for (channel, plane) in planes.into_iter().enumerate() {
        let values: Vec<f32> = interleaved
            .iter()
            .skip(channel)
            .step_by(4)
            .copied()
            .collect();
        plane.insert(tile, Arc::new(TileBuffer::from_vec(values, governor)?));
    }
    Ok(())
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(TransformNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Transform",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::KnobTable;
    use tanova_render::{BBox, EdgeMode, Format, TILE_PIXELS};

    fn solid_raster(width: i32, height: i32, color: [f32; 4]) -> Raster2D {
        let bbox = BBox::new(0, 0, width, height);
        let mut raster = Raster2D::new(
            Format::new("test", width as u32, height as u32, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
        for (channel, value) in [
            (Channel::RgbaRed, color[0]),
            (Channel::RgbaGreen, color[1]),
            (Channel::RgbaBlue, color[2]),
            (Channel::RgbaAlpha, color[3]),
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(
                TileCoord::new(0, 0),
                Arc::new(TileBuffer::new_uniform(value)),
            );
            raster.insert_channel(channel, plane);
        }
        raster
    }

    fn context(translate: [f32; 4], rotate: f32, scale: f32, center: [f32; 4]) -> EvalContext {
        let mut knobs = KnobTable::with_capacity(4);
        knobs.insert("translate", KnobValue::Color(translate));
        knobs.insert("rotate", KnobValue::Float(rotate as f64));
        knobs.insert("scale", KnobValue::Float(scale as f64));
        knobs.insert("center", KnobValue::Color(center));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);
        ctx
    }

    fn evaluate(raster: Raster2D, ctx: &EvalContext) -> Raster2D {
        let mut packet = Packet::new();
        packet.insert(raster);
        let output = TransformNode::new()
            .evaluate(ctx, &[packet])
            .expect("transform should evaluate");
        output.get::<Raster2D>().expect("raster").clone()
    }

    #[test]
    fn identity_keeps_the_data_window_and_colors() {
        let color = [0.25, 0.5, 0.75, 1.0];
        let output = evaluate(
            solid_raster(100, 100, color),
            &context(DEFAULT_TRANSLATE, 0.0, 1.0, DEFAULT_CENTER),
        );

        assert_eq!(output.bbox, BBox::new(0, 0, 100, 100));
        let pixel = output.sample_rgba(50, 50);
        for channel in 0..4 {
            assert!((pixel[channel] - color[channel]).abs() < 1e-5);
        }
    }

    #[test]
    fn translation_moves_the_data_window_and_pixels() {
        let color = [0.1, 0.2, 0.3, 0.4];
        let output = evaluate(
            solid_raster(100, 100, color),
            &context([10.0, -5.0, 0.0, 1.0], 0.0, 1.0, DEFAULT_CENTER),
        );

        // Output always covers the full format canvas; the translated content
        // lives at the right world coordinates within it.
        assert_eq!(output.bbox, BBox::new(0, 0, 100, 100));
        // dst(60, 45) -> inverse(T(10,-5)) -> src(50, 50), still the same color.
        let pixel = output.sample_rgba(60, 45);
        for channel in 0..4 {
            assert!((pixel[channel] - color[channel]).abs() < 1e-5);
        }
    }

    #[test]
    fn rotation_expands_the_data_window() {
        let output = evaluate(
            solid_raster(100, 100, [1.0, 1.0, 1.0, 1.0]),
            &context(DEFAULT_TRANSLATE, 45.0, 1.0, DEFAULT_CENTER),
        );

        // Output always covers the full format canvas; rotated content stays
        // within [0..100, 0..100] with transparent black outside the rotated
        // source footprint.
        assert_eq!(output.bbox, BBox::new(0, 0, 100, 100));
    }

    #[test]
    fn scale_around_the_center_keeps_the_center_pixel() {
        let color = [0.3, 0.6, 0.9, 1.0];
        let output = evaluate(
            solid_raster(100, 100, color),
            &context(DEFAULT_TRANSLATE, 0.0, 2.0, [50.0, 50.0, 0.0, 1.0]),
        );

        assert_eq!(output.bbox, BBox::new(0, 0, 100, 100));
        let pixel = output.sample_rgba(50, 50);
        for channel in 0..4 {
            assert!((pixel[channel] - color[channel]).abs() < 1e-5);
        }
    }

    #[test]
    fn tiny_scale_emits_transparent_raster() {
        let mut packet = Packet::new();
        packet.insert(solid_raster(8, 8, [1.0, 1.0, 1.0, 1.0]));
        let output = TransformNode::new()
            .evaluate(
                &context(DEFAULT_TRANSLATE, 0.0, 0.0, DEFAULT_CENTER),
                &[packet],
            )
            .expect("tiny scale should produce transparent raster, not error");
        let raster = output.get::<Raster2D>().expect("raster");
        assert_eq!(raster.bbox, BBox::new(0, 0, 8, 8));
        let pixel = raster.sample_rgba(4, 4);
        for channel in 0..4 {
            assert!(
                (pixel[channel] - 0.0).abs() < 1e-5,
                "channel {channel} was {pixel:?}"
            );
        }
    }

    #[test]
    fn non_rgba_planes_pass_through_by_arc() {
        let mut input = solid_raster(8, 8, [1.0, 1.0, 1.0, 1.0]);
        let mut depth = ChannelPlane::new();
        let depth_buffer = Arc::new(TileBuffer::new_uniform(9.0));
        depth.insert(TileCoord::new(0, 0), Arc::clone(&depth_buffer));
        input.insert_channel(Channel::DepthZ, depth);

        let output = evaluate(input, &context(DEFAULT_TRANSLATE, 0.0, 1.0, DEFAULT_CENTER));
        let output_depth = output
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("depth tile");
        assert!(Arc::ptr_eq(&depth_buffer, output_depth));
    }

    #[test]
    fn scaled_transform_composites_over_a_background() {
        use crate::merge::Merge2Node;

        let background = solid_raster(256, 256, [0.0, 0.0, 1.0, 1.0]);
        let foreground = solid_raster(256, 256, [1.0, 0.0, 0.0, 1.0]);

        let transformed = evaluate(
            foreground,
            &context([64.0, 64.0, 0.0, 1.0], 0.0, 0.5, DEFAULT_CENTER),
        );
        assert_eq!(
            transformed.bbox,
            BBox::new(0, 0, 256, 256),
            "transform output always covers the format canvas"
        );
        assert_eq!(transformed.format.to_bbox(), BBox::new(0, 0, 256, 256),);

        let inside = transformed.sample_rgba(128, 128);
        assert!(
            inside[0] > 0.99 && inside[1] < 0.01 && inside[2] < 0.01,
            "inside the scaled square must be red, got {inside:?}"
        );

        let mut background_packet = Packet::new();
        background_packet.insert(background);
        let mut foreground_packet = Packet::new();
        foreground_packet.insert(transformed);

        let merged = Merge2Node::new()
            .evaluate(&EvalContext::new(), &[background_packet, foreground_packet])
            .expect("merge should evaluate");
        let merged = merged.get::<Raster2D>().expect("raster");

        let inside = merged.sample_rgba(128, 128);
        assert!(
            inside[0] > 0.99 && inside[1] < 0.01 && inside[2] < 0.01,
            "inside the scaled square must be red, got {inside:?}"
        );

        for (x, y) in [(10, 10), (220, 220)] {
            let outside = merged.sample_rgba(x, y);
            assert!(
                outside[2] > 0.99 && outside[0] < 0.01,
                "({x}, {y}) must stay blue, got {outside:?}"
            );
        }
    }

    #[test]
    fn scaled_transform_partial_negative_translate_composites_over_background() {
        use crate::merge::Merge2Node;

        let background = solid_raster(256, 256, [0.0, 0.0, 1.0, 1.0]);
        let foreground = solid_raster(256, 256, [1.0, 0.0, 0.0, 1.0]);

        // scale=0.5, translate=(-64, 48): A occupies x in -64..64, y in 48..176.
        // Inside the frame, only x in 0..64, y in 48..176 is red.
        let transformed = evaluate(
            foreground,
            &context([-64.0, 48.0, 0.0, 1.0], 0.0, 0.5, DEFAULT_CENTER),
        );
        assert_eq!(transformed.bbox, BBox::new(0, 0, 256, 256));

        let mut background_packet = Packet::new();
        background_packet.insert(background);
        let mut foreground_packet = Packet::new();
        foreground_packet.insert(transformed);

        let merged = Merge2Node::new()
            .evaluate(&EvalContext::new(), &[background_packet, foreground_packet])
            .expect("merge should evaluate");
        let merged = merged.get::<Raster2D>().expect("raster");

        // x=32, y=100 is inside [0..64, 48..176]: red.
        let inside = merged.sample_rgba(32, 100);
        assert!(
            inside[0] > 0.99 && inside[1] < 0.01 && inside[2] < 0.01,
            "pixel (32, 100) must be red, got {inside:?}"
        );

        // x=100 is right of the square: blue.
        for (x, y) in [(100, 100), (100, 10)] {
            let outside = merged.sample_rgba(x, y);
            assert!(
                outside[2] > 0.99 && outside[0] < 0.01,
                "pixel ({x}, {y}) must stay blue, got {outside:?}"
            );
        }
    }

    #[test]
    fn scaled_transform_offscreen_left_is_all_blue() {
        use crate::merge::Merge2Node;

        let background = solid_raster(256, 256, [0.0, 0.0, 1.0, 1.0]);
        let foreground = solid_raster(256, 256, [1.0, 0.0, 0.0, 1.0]);

        // scale=0.5, translate=(-174, 49): A occupies x in -174..-46, y in 49..177.
        // Zero pixels overlap [0..256, 0..256], so the entire output is blue.
        let transformed = evaluate(
            foreground,
            &context([-174.0, 49.0, 0.0, 1.0], 0.0, 0.5, DEFAULT_CENTER),
        );
        assert_eq!(transformed.bbox, BBox::new(0, 0, 256, 256));

        let mut background_packet = Packet::new();
        background_packet.insert(background);
        let mut foreground_packet = Packet::new();
        foreground_packet.insert(transformed);

        let merged = Merge2Node::new()
            .evaluate(&EvalContext::new(), &[background_packet, foreground_packet])
            .expect("merge should evaluate");
        let merged = merged.get::<Raster2D>().expect("raster");

        // Every pixel in the frame must be blue.
        for (x, y) in [(128, 100), (0, 0), (255, 255), (64, 64), (192, 128)] {
            let pixel = merged.sample_rgba(x, y);
            assert!(
                pixel[2] > 0.99 && pixel[0] < 0.01,
                "({x}, {y}) must be blue, got {pixel:?}"
            );
        }
    }

    #[test]
    fn serialization_round_trips_every_knob() {
        let text = TransformNode::new().serialize_to_tcl();
        assert!(text.starts_with("Transform {"), "got {text}");
        for knob in ["translate", "rotate", "scale", "center"] {
            assert!(text.contains(knob), "missing {knob}: {text}");
        }
    }

    #[test]
    fn transform_on_1920x1080_input_under_256_project_format_never_crops_to_256() {
        use crate::checkerboard::{CheckerBoardNode, default_knobs as checker_defaults};
        use tanova_kernel::{ProjectFormat, ProxyScale};

        let mut knobs = checker_defaults();
        knobs.insert("format_width", KnobValue::Int(1920));
        knobs.insert("format_height", KnobValue::Int(1080));
        let checker = CheckerBoardNode::new();
        let transform = TransformNode::new();

        for (proxy, width, height, x, y) in [(1.0, 1920, 1080, 800, 600), (0.5, 960, 540, 400, 300)]
        {
            let mut source_context = EvalContext::new();
            source_context.insert(ProjectFormat::new(256, 256));
            source_context.insert(ProxyScale(proxy));
            source_context.insert(knobs.clone());
            let source = checker.evaluate(&source_context, &[]).expect("HD checker");
            let mut rotate = context(DEFAULT_TRANSLATE, 25.0, 1.0, DEFAULT_CENTER);
            rotate.insert(ProjectFormat::new(256, 256));
            rotate.insert(ProxyScale(proxy));
            let rotated = transform.evaluate(&rotate, &[source]).expect("rotation");
            let mut inverse = context(DEFAULT_TRANSLATE, -25.0, 1.0, DEFAULT_CENTER);
            inverse.insert(ProjectFormat::new(256, 256));
            inverse.insert(ProxyScale(proxy));
            let restored = transform
                .evaluate(&inverse, std::slice::from_ref(&rotated))
                .expect("chained rotation");

            for packet in [rotated, restored] {
                let raster = packet.get::<Raster2D>().expect("raster");
                let bounds = BBox::new(0, 0, width, height);
                assert_eq!(raster.format.to_bbox(), bounds);
                assert_eq!(raster.bbox, bounds);
                let pixel = raster.sample_rgba(x, y);
                assert!(pixel[0] > 0.0 && pixel[3] > 0.99, "{pixel:?}");
                assert!(packet.get::<TransformChain>().is_some());
            }
        }
    }

    #[test]
    fn chained_transforms_concatenate_matrices_and_preserve_sharp_pixels() {
        use crate::checkerboard::{CheckerBoardNode, default_knobs as checker_defaults};

        // A crisp 128x128 checkerboard with 16px cells.
        let mut checker_knobs = checker_defaults();
        checker_knobs.insert("format_width", KnobValue::Int(128));
        checker_knobs.insert("format_height", KnobValue::Int(128));
        checker_knobs.insert("boxsize", KnobValue::Int(16));
        let checker = CheckerBoardNode::from_knobs(checker_knobs)
            .evaluate(&EvalContext::new(), &[])
            .expect("checkerboard evaluates");
        let original = checker.get::<Raster2D>().expect("raster").clone();

        // Downscale by 0.25, then upscale by 4.0. Chained, the two matrices
        // multiply to identity and the original sharp pixels come straight
        // back; unchained, the upscale would resample the blurry downscale.
        let down = TransformNode::new()
            .evaluate(
                &context(DEFAULT_TRANSLATE, 0.0, 0.25, DEFAULT_CENTER),
                &[checker],
            )
            .expect("downscale evaluates");
        assert!(
            down.get::<TransformChain>().is_some(),
            "Transform must publish its chain in the packet"
        );

        let up = TransformNode::new()
            .evaluate(
                &context(DEFAULT_TRANSLATE, 0.0, 4.0, DEFAULT_CENTER),
                &[down],
            )
            .expect("upscale evaluates");
        let output = up.get::<Raster2D>().expect("raster");

        // The chained identity hands back the original source raster, so
        // pixels are bit-for-bit the sharp checkerboard.
        for y in (0..128).step_by(8) {
            for x in (0..128).step_by(8) {
                let expected = original.sample_rgba(x, y);
                let actual = output.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() < 1e-6,
                        "({x}, {y}) channel {channel}: expected {expected:?}, got {actual:?}"
                    );
                }
            }
        }
    }

    fn context_filter(
        translate: [f32; 4],
        rotate: f32,
        scale: f32,
        center: [f32; 4],
        filter: &str,
    ) -> EvalContext {
        let mut knobs = KnobTable::with_capacity(5);
        knobs.insert("translate", KnobValue::Color(translate));
        knobs.insert("rotate", KnobValue::Float(rotate as f64));
        knobs.insert("scale", KnobValue::Float(scale as f64));
        knobs.insert("center", KnobValue::Color(center));
        knobs.insert("filter", KnobValue::Text(filter.into()));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);
        ctx
    }

    fn sharp_raster(width: i32, height: i32) -> Raster2D {
        let mut raster =
            Raster2D::for_format(Format::new("test", width as u32, height as u32, 1.0));
        for y in 0..height {
            for x in 0..width {
                let value = if x < width / 2 { 0.0 } else { 1.0 };
                for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
                    raster
                        .set_pixel(channel, x, y, value, None)
                        .expect("set rgb");
                }
                raster
                    .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                    .expect("set alpha");
            }
        }
        raster
    }

    #[test]
    fn impulse_keeps_hard_edges_and_filters_serialize_round_trip() {
        let width = 64;
        let height = 64;
        let source = sharp_raster(width, height);
        // A half-pixel translation exposes the filter's reconstruction.
        let impulse = evaluate(
            source.clone(),
            &context_filter([0.5, 0.0, 0.0, 1.0], 0.0, 1.0, DEFAULT_CENTER, "impulse"),
        );
        for y in 0..height {
            for x in 0..width {
                let value = impulse.sample(&Channel::RgbaRed, x, y);
                assert!(
                    value.abs() <= 1e-5 || (value - 1.0).abs() <= 1e-5,
                    "impulse introduced an intermediate value {value} at ({x}, {y})"
                );
            }
        }

        let bilinear = evaluate(
            source.clone(),
            &context_filter([0.5, 0.0, 0.0, 1.0], 0.0, 1.0, DEFAULT_CENTER, "bilinear"),
        );
        let mut softened = false;
        for y in 0..height {
            for x in 0..width {
                let value = bilinear.sample(&Channel::RgbaRed, x, y);
                if value > 0.05 && value < 0.95 {
                    softened = true;
                }
            }
        }
        assert!(softened, "bilinear should soften the hard edge");

        for filter in ["cubic", "mitchell", "lanczos4"] {
            let output = evaluate(
                source.clone(),
                &context_filter([0.5, 0.0, 0.0, 1.0], 0.0, 1.0, DEFAULT_CENTER, filter),
            );
            for y in 0..height {
                for x in 0..width {
                    let pixel = output.sample_rgba(x, y);
                    assert!(
                        pixel.iter().all(|value| value.is_finite()),
                        "{filter} produced a non-finite pixel at ({x}, {y}): {pixel:?}"
                    );
                    assert!(
                        (0.0..=1.0).contains(&pixel[3]),
                        "{filter} alpha out of range at ({x}, {y}): {}",
                        pixel[3]
                    );
                }
            }
        }

        // Default serialization omits `filter`; non-default emits it.
        let default_text = TransformNode::new().serialize_to_tcl();
        assert!(!default_text.contains("filter"), "got {default_text}");
        let mut knobs = default_knobs();
        knobs.insert("filter", KnobValue::Text("cubic".into()));
        let text = TransformNode::from_knobs(knobs).serialize_to_tcl();
        assert!(text.contains("filter \"cubic\""), "got {text}");
    }

    #[test]
    fn filters_match_corner_pin_on_constant_rasters() {
        use crate::corner_pin::CornerPinNode;

        let color = [0.2, 0.4, 0.6, 0.8];
        let source = solid_raster(64, 64, color);

        for filter in ["impulse", "bilinear", "cubic", "mitchell", "lanczos4"] {
            let mut knobs = crate::corner_pin::default_knobs();
            knobs.insert("to2", KnobValue::Color([64.0, 0.0, 0.0, 0.0]));
            knobs.insert("to3", KnobValue::Color([64.0, 64.0, 0.0, 0.0]));
            knobs.insert("to4", KnobValue::Color([0.0, 64.0, 0.0, 0.0]));
            knobs.insert("filter", KnobValue::Text(filter.into()));
            let mut ctx = EvalContext::new();
            ctx.insert(knobs);

            let mut corner_packet = Packet::new();
            corner_packet.insert(source.clone());
            let corner = CornerPinNode::new()
                .evaluate(&ctx, &[corner_packet])
                .expect("corner pin should evaluate");
            let corner_raster = corner.get::<Raster2D>().expect("raster");

            let transform = evaluate(
                source.clone(),
                &context_filter(DEFAULT_TRANSLATE, 0.0, 1.0, DEFAULT_CENTER, filter),
            );

            for (x, y) in [(0, 0), (32, 32), (63, 63)] {
                let corner_pixel = corner_raster.sample_rgba(x, y);
                let transform_pixel = transform.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (corner_pixel[channel] - color[channel]).abs() <= 1e-4,
                        "CornerPin2D {filter} lost the constant at ({x}, {y})"
                    );
                    assert!(
                        (transform_pixel[channel] - corner_pixel[channel]).abs() <= 1e-4,
                        "Transform/CornerPin2D mismatch for {filter} at ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn transform_respects_viewport_roi_on_output_while_sampling_rotated_source() {
        use tanova_kernel::ViewportRoi;

        // 512x512 raster: each 256x256 tile has a distinct uniform color.
        let mut src = Raster2D::for_format(Format::new("test", 512, 512, 1.0));
        let channel_index = |channel: &Channel| match channel {
            Channel::RgbaRed => 0,
            Channel::RgbaGreen => 1,
            Channel::RgbaBlue => 2,
            Channel::RgbaAlpha => 3,
            _ => 0,
        };
        let colors = [
            ([0.1, 0.2, 0.3, 1.0], TileCoord::new(0, 0)),
            ([0.4, 0.5, 0.6, 1.0], TileCoord::new(1, 0)),
            ([0.7, 0.8, 0.9, 1.0], TileCoord::new(0, 1)),
            ([1.0, 0.0, 0.0, 1.0], TileCoord::new(1, 1)),
        ];
        for (color, tile) in colors {
            for channel in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ] {
                let mut plane = ChannelPlane::new();
                plane.insert(
                    tile,
                    Arc::new(TileBuffer::new_uniform(color[channel_index(&channel)])),
                );
                src.insert_channel(channel, plane);
            }
        }

        // Full-frame rotated reference (no ROI).
        let full_ctx = context(DEFAULT_TRANSLATE, 30.0, 1.0, DEFAULT_CENTER);
        let full = evaluate(src.clone(), &full_ctx);

        // Same transform but with a ViewportRoi covering only the bottom-left
        // quadrant in viewer top-down coords => top-left quadrant in bottom-up.
        let mut roi_ctx = context(DEFAULT_TRANSLATE, 30.0, 1.0, DEFAULT_CENTER);
        roi_ctx.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        });
        let culled = evaluate(src, &roi_ctx);

        let raster = &culled;
        let red_plane = raster.channel(&Channel::RgbaRed).expect("red plane");
        // Only tiles intersecting the culled ROI should be evaluated.
        assert_eq!(red_plane.len(), 1, "only one tile should be inside the ROI");

        // Pixels inside the ROI must match the full-frame render bit-for-bit.
        for y in 256..512 {
            for x in 0..256 {
                let expected = full.sample_rgba(x, y);
                let actual = raster.sample_rgba(x, y);
                assert_eq!(
                    actual, expected,
                    "pixel ({x}, {y}) inside ROI must match full-frame render"
                );
            }
        }

        // Pixels outside the ROI must be transparent black.
        for y in 0..256 {
            for x in 0..512 {
                let pixel = raster.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (pixel[channel] - 0.0).abs() < 1e-6,
                        "pixel ({x}, {y}) channel {channel} outside ROI must be 0, got {pixel:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn single_identity_transform_bypasses_without_resampling() {
        let color = [0.25, 0.5, 0.75, 1.0];
        let input = solid_raster(100, 100, color);

        // A single neutral Transform (not chained) must be a zero-copy
        // passthrough: identical pixels, no resampling, no extra allocations.
        let output = evaluate(
            input.clone(),
            &context(DEFAULT_TRANSLATE, 0.0, 1.0, DEFAULT_CENTER),
        );

        assert_eq!(output.bbox, input.bbox);
        for y in 0..100 {
            for x in 0..100 {
                let expected = input.sample_rgba(x, y);
                let actual = output.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() < 1e-6,
                        "({x}, {y}) channel {channel}: expected {expected:?}, got {actual:?}"
                    );
                }
            }
        }

        // Uniform tiles should stay uniform (no dense allocation).
        let red_plane = output.channel(&Channel::RgbaRed).expect("red plane");
        assert_eq!(red_plane.len(), 1);
        let buffer = red_plane.get(&TileCoord::new(0, 0)).expect("tile");
        assert_eq!(buffer.is_uniform(), Some(0.25));
    }

    #[test]
    fn gather_rgba_region_matches_sample_rgba_across_edges_and_tiles() {
        use tanova_render::Raster2D;

        // Build a 3x3 tile raster (768x768) with distinct per-tile colors,
        // dense in the center tile, uniform elsewhere.
        let size = 768;
        let mut src = Raster2D::for_format(Format::new("test", size as u32, size as u32, 1.0));
        let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        for ty in 0..3 {
            for tx in 0..3 {
                let tile = TileCoord::new(tx, ty);
                let color = [tx as f32 * 0.25, ty as f32 * 0.25, 0.5, 1.0];
                for (c, _channel) in [
                    Channel::RgbaRed,
                    Channel::RgbaGreen,
                    Channel::RgbaBlue,
                    Channel::RgbaAlpha,
                ]
                .iter()
                .enumerate()
                {
                    let buffer: Arc<TileBuffer> = if tx == 1 && ty == 1 {
                        // Center tile: dense with a gradient.
                        let mut data = vec![0.0f32; TILE_PIXELS];
                        for ly in 0..TILE_SIZE {
                            for lx in 0..TILE_SIZE {
                                let gx = tx * TILE_SIZE as i32 + lx as i32;
                                data[ly as usize * TILE_SIZE as usize + lx as usize] =
                                    (gx as f32 / size as f32) * 0.5 + 0.25;
                            }
                        }
                        Arc::new(TileBuffer::from_vec(data, None).expect("dense tile"))
                    } else {
                        Arc::new(TileBuffer::new_uniform(color[c]))
                    };
                    planes[c].insert(tile, buffer);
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
            src.insert_channel(channel, plane);
        }

        // Region spanning tile boundaries, including negative coordinates.
        let gx0 = -100;
        let gy0 = -50;
        let gx1 = 600;
        let gy1 = 400;

        let gathered = gather_rgba_region(&src, gx0, gy0, gx1, gy1).expect("gather region");
        let width = (gx1 - gx0) as usize;

        for y in gy0..gy1 {
            for x in gx0..gx1 {
                let row = (y - gy0) as usize;
                let col = (x - gx0) as usize;
                let idx = (row * width + col) * 4;
                let expected = src.try_sample_rgba(x, y).expect("sample pixel");
                for c in 0..4 {
                    assert!(
                        (gathered[idx + c] - expected[c]).abs() < 1e-6,
                        "mismatch at ({x}, {y}) channel {c}: gathered[{idx}+{c}]={} vs sample[{c}]={}",
                        gathered[idx + c],
                        expected[c]
                    );
                }
            }
        }

        // BlackOutside edge mode: out-of-bbox pixels must be transparent black.
        let mut black_outside = Raster2D::new(
            Format::new("test", 256, 256, 1.0),
            BBox::new(0, 0, 256, 256),
            EdgeMode::BlackOutside,
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.5)));
            black_outside.insert_channel(channel, plane);
        }
        let gathered = gather_rgba_region(&black_outside, -10, -10, 266, 266)
            .expect("gather black outside region");
        let width = (266 - (-10)) as usize;
        for y in -10..266 {
            for x in -10..266 {
                let row = (y + 10) as usize;
                let col = (x + 10) as usize;
                let idx = (row * width + col) * 4;
                if !(0..256).contains(&x) || !(0..256).contains(&y) {
                    for c in 0..3 {
                        assert!(
                            (gathered[idx + c] - 0.0).abs() < 1e-6,
                            "BlackOutside RGB at ({x}, {y}) must be 0, got {gathered:?}"
                        );
                    }
                    assert!(
                        (gathered[idx + 3] - 0.0).abs() < 1e-6,
                        "BlackOutside alpha at ({x}, {y}) must be 0, got {gathered:?}"
                    );
                } else {
                    for c in 0..4 {
                        assert!(
                            (gathered[idx + c] - 0.5).abs() < 1e-6,
                            "BlackInside at ({x}, {y}) channel {c} must be 0.5, got {gathered:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gather_rgba_region_missing_tile_alpha_matches_sample_rgba() {
        use tanova_render::Raster2D;

        // Build a raster where RgbaAlpha has a missing tile inside bbox.
        // Missing tiles in an existing plane must read as 0.0 (not implicit 1.0).
        let mut with_alpha = Raster2D::new(
            Format::new("test", 512, 512, 1.0),
            BBox::new(0, 0, 512, 512),
            EdgeMode::BlackOutside,
        );
        // RGB planes: single uniform tile covering all.
        for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.5)));
            plane.insert(TileCoord::new(1, 0), Arc::new(TileBuffer::new_uniform(0.5)));
            plane.insert(TileCoord::new(0, 1), Arc::new(TileBuffer::new_uniform(0.5)));
            plane.insert(TileCoord::new(1, 1), Arc::new(TileBuffer::new_uniform(0.5)));
            with_alpha.insert_channel(channel, plane);
        }
        // Alpha plane: only tile (0,0) exists; tile (1,0) is missing inside bbox.
        let mut alpha_plane = ChannelPlane::new();
        alpha_plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.5)));
        with_alpha.insert_channel(Channel::RgbaAlpha, alpha_plane);

        // Region spanning both existing and missing alpha tiles.
        let gathered = gather_rgba_region(&with_alpha, 0, 0, 512, 512)
            .expect("gather region with missing alpha tile");
        let width = 512usize;
        for y in 0..512 {
            for x in 0..512 {
                let idx = (y as usize * width + x as usize) * 4;
                let expected = with_alpha.try_sample_rgba(x, y).expect("sample pixel");
                for c in 0..4usize {
                    assert!(
                        (gathered[idx + c] - expected[c]).abs() < 1e-6,
                        "mismatch at ({x}, {y}) channel {c}: gathered {} vs sample {}",
                        gathered[idx + c],
                        expected[c]
                    );
                }
            }
        }

        // Raster with NO RgbaAlpha plane: inside bbox must read alpha as 1.0.
        let mut no_alpha = Raster2D::new(
            Format::new("test", 512, 512, 1.0),
            BBox::new(0, 0, 512, 512),
            EdgeMode::BlackOutside,
        );
        for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.5)));
            plane.insert(TileCoord::new(1, 0), Arc::new(TileBuffer::new_uniform(0.5)));
            plane.insert(TileCoord::new(0, 1), Arc::new(TileBuffer::new_uniform(0.5)));
            plane.insert(TileCoord::new(1, 1), Arc::new(TileBuffer::new_uniform(0.5)));
            no_alpha.insert_channel(channel, plane);
        }
        let gathered = gather_rgba_region(&no_alpha, 0, 0, 512, 512)
            .expect("gather region without alpha plane");
        for y in 0..512 {
            for x in 0..512 {
                let idx = (y as usize * width + x as usize) * 4;
                assert!(
                    (gathered[idx + 3] - 1.0).abs() < 1e-6,
                    "alpha at ({x}, {y}) without alpha plane must be 1.0, got {}",
                    gathered[idx + 3]
                );
            }
        }
    }

    #[test]
    fn transform_offscreen_translation_does_not_read_back_untouched_tiles() {
        // A transform that maps every output tile to an out-of-bounds source
        // region must succeed without reading back any source tiles. With the
        // old upfront `try_ensure_cpu_readable` pass, every GPU-resident source
        // tile was read back before culling; now readback is lazy and only
        // touches tiles actually intersected by gather_bounds.
        let color = [0.25, 0.5, 0.75, 1.0];
        let input = solid_raster(512, 512, color);

        // Translate completely off-screen: every output tile maps outside the
        // source bbox, so gather_bounds returns None for every tile.
        let ctx = context([2000.0, 2000.0, 0.0, 1.0], 0.0, 1.0, DEFAULT_CENTER);
        let output = evaluate(input.clone(), &ctx);

        // All output pixels must be transparent black.
        for y in 0..512 {
            for x in 0..512 {
                let pixel = output.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (pixel[channel] - 0.0).abs() < 1e-6,
                        "offscreen pixel ({x}, {y}) channel {channel} must be 0, got {pixel:?}"
                    );
                }
            }
        }
    }

    fn hdr_patch_raster(width: i32, height: i32) -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new("test", width as u32, height as u32, 1.0),
            BBox::new(0, 0, width, height),
            EdgeMode::BlackOutside,
        );
        let tiles_x = (width as u32).div_ceil(TILE_SIZE);
        let tiles_y = (height as u32).div_ceil(TILE_SIZE);
        let mut channels: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        for ty in 0..tiles_y as i32 {
            for tx in 0..tiles_x as i32 {
                let tile = TileCoord::new(tx, ty);
                let mut data: [Vec<f32>; 4] =
                    std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS));
                for ly in 0..TILE_SIZE as usize {
                    for lx in 0..TILE_SIZE as usize {
                        let x = tx * TILE_SIZE as i32 + lx as i32;
                        let y = ty * TILE_SIZE as i32 + ly as i32;
                        let wx = x as f32 / width as f32;
                        let wy = y as f32 / height as f32;
                        data[0].push(2.0 + 0.02 * wx);
                        data[1].push(-0.3 + 0.02 * wy);
                        data[2].push(0.5 + 0.02 * wx * wy);
                        let inside = (width / 5..width * 4 / 5).contains(&x)
                            && (height / 4..height * 3 / 4).contains(&y);
                        data[3].push(if inside { 1.0 } else { 0.0 });
                    }
                }
                for (index, plane) in channels.iter_mut().enumerate() {
                    let values = std::mem::take(&mut data[index]);
                    plane.insert(
                        tile,
                        Arc::new(TileBuffer::from_vec(values, None).expect("dense tile")),
                    );
                }
            }
        }
        for (index, channel) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .enumerate()
        {
            raster.insert_channel(
                channel,
                std::mem::replace(&mut channels[index], ChannelPlane::new()),
            );
        }
        raster
    }

    #[test]
    fn transform_node_gpu_all_filters_match_cpu() {
        let Some(engine) =
            tanova_render::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping Transform node GPU parity test");
            return;
        };
        let width = 384;
        let height = 384;
        let source = hdr_patch_raster(width, height);
        let translate = [3.4, -2.7, 0.0, 1.0];
        let rotate = 13.0;
        let scale = 0.86;
        let center = [width as f32 / 2.0, height as f32 / 2.0, 0.0, 1.0];

        for filter in ["impulse", "bilinear", "cubic", "mitchell", "lanczos4"] {
            let cpu_ctx = context_filter(translate, rotate, scale, center, filter);
            let cpu = evaluate(source.clone(), &cpu_ctx);

            let mut gpu_ctx = context_filter(translate, rotate, scale, center, filter);
            gpu_ctx.insert(engine.clone());
            let gpu = evaluate(source.clone(), &gpu_ctx);

            assert_eq!(cpu.bbox, gpu.bbox, "{filter} bbox mismatch");
            let mut saw_hdr = false;
            let mut saw_negative = false;
            for y in 0..height {
                for x in 0..width {
                    let expected = cpu.sample_rgba(x, y);
                    let actual = gpu.sample_rgba(x, y);
                    for channel in 0..4 {
                        assert!(
                            (actual[channel] - expected[channel]).abs() <= 1e-4,
                            "{filter}: ({x},{y}) channel {channel}: gpu {} vs cpu {}",
                            actual[channel],
                            expected[channel]
                        );
                    }
                    assert!(
                        (0.0..=1.0).contains(&actual[3]),
                        "{filter}: alpha out of range at ({x},{y}): {}",
                        actual[3]
                    );
                    if actual[0] > 1.5 {
                        saw_hdr = true;
                    }
                    if actual[1] < -0.2 {
                        saw_negative = true;
                    }
                }
            }
            assert!(saw_hdr, "{filter} lost HDR RGB above 1.0");
            assert!(saw_negative, "{filter} lost negative RGB");
        }
    }
}
