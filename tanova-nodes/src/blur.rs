//! `Blur`: Nuke-style Gaussian blur with BBox expansion and apron sampling.
//!
//! The pixel convolution lives in `tanova-render` (`blur.wgsl` with a matching
//! CPU fallback); this file only maps the `size` knob to a radius, grows the
//! data window, and streams padded RGBA tiles through the engine. Non-RGBA AOV
//! planes pass through by `Arc` clone.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, MemoryGovernor, NodeCartridgeDescriptor, NodeError,
    NodeTrait, Packet,
};
use tanova_render::tile::try_extract_padded_tile;
use tanova_render::{
    BBox, BlurParams, Channel, ChannelPlane, EdgeMode, EvalContextGpu, Raster2D, TILE_SIZE,
    TileBuffer, TileCoord, TileRange, blur_padded_planes_serial, is_rgba_channel,
    parallel_map_ordered,
};

use crate::util::{float_knob, format_float, raster_input};

/// Default blur size; below [`MIN_BLUR_SIZE`] the node bypasses untouched.
pub const DEFAULT_SIZE: f32 = 0.0;

/// Sizes under this threshold are a no-op, matching Nuke's disabled blur.
pub const MIN_BLUR_SIZE: f32 = 0.1;

/// Largest radius whose padded storage buffer stays inside a 128 MiB binding.
pub const MAX_BLUR_RADIUS: u32 = 1024;

/// Default knob values for a fresh [`BlurNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(1);
    knobs.insert("size", KnobValue::Float(DEFAULT_SIZE as f64));
    knobs
}

/// A Nuke-style Gaussian blur cartridge.
#[derive(Debug, Clone)]
pub struct BlurNode {
    knobs: KnobTable,
}

impl Default for BlurNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl BlurNode {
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

/// Converts top-down Viewer coordinates to the raster engine's bottom-up space.
///
/// The top-down ROI is referenced to the viewer's raster height rather than
/// the consumer's own format height, so mismatched-height inputs are culled in
/// the same world-space rows the consumer samples.
pub(crate) fn raster_roi(ctx: &EvalContext, format: BBox) -> Option<BBox> {
    ctx.viewport_roi().map(|roi| {
        let reference_height = if roi.format_height == 0 {
            format.max_y.max(0)
        } else {
            roi.format_height.min(i32::MAX as u32) as i32
        };
        BBox::new(
            roi.min_x,
            reference_height.saturating_sub(roi.max_y),
            roi.max_x,
            reference_height.saturating_sub(roi.min_y),
        )
    })
}

pub(crate) fn effective_roi(ctx: &EvalContext, format: BBox) -> Option<BBox> {
    raster_roi(ctx, format).or_else(|| ctx.clip_output_to_format().then_some(format))
}

pub(crate) fn spatial_input_contexts(
    ctx: &EvalContext,
    ports: &[tanova_kernel::PortId],
    apron: Option<(i32, i32)>,
) -> Vec<(tanova_kernel::PortId, EvalContext)> {
    let mut upstream = ctx.clone();
    upstream.remove::<tanova_kernel::ClipOutputToFormat>();
    match (ctx.viewport_roi(), apron) {
        (Some(roi), Some((x, y))) => {
            upstream.insert(tanova_kernel::ViewportRoi {
                min_x: roi.min_x.saturating_sub(x),
                min_y: roi.min_y.saturating_sub(y),
                max_x: roi.max_x.saturating_add(x),
                max_y: roi.max_y.saturating_add(y),
                format_height: roi.format_height,
            });
        }
        _ => {
            upstream.remove::<tanova_kernel::ViewportRoi>();
        }
    }
    ports.iter().map(|&port| (port, upstream.clone())).collect()
}

impl NodeTrait for BlurNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[tanova_kernel::PortId],
    ) -> Vec<(tanova_kernel::PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let radius = (float_knob(knobs, "size", DEFAULT_SIZE).clamp(0.0, 250.0) * ctx.proxy_scale())
            .ceil() as i32;
        spatial_input_contexts(ctx, connected_ports, Some((radius, radius)))
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let size = float_knob(knobs, "size", DEFAULT_SIZE);

        // Clamp size to a safe range so negative or huge values never panic
        // or hang during convolution.
        let size = size.clamp(0.0, 250.0) * ctx.proxy_scale();

        // Zero-radius bypass: hand the upstream packet back untouched so the
        // cached `Arc<TileBuffer>` handles stay shared.
        if size < MIN_BLUR_SIZE {
            return Ok(inputs[0].clone());
        }

        let radius = size.ceil() as u32;
        if radius > MAX_BLUR_RADIUS {
            return Err(NodeError::InvalidKnob {
                knob: "size".to_string(),
                reason: format!("blur radius {radius} exceeds the {MAX_BLUR_RADIUS}-pixel maximum"),
            });
        }
        let sigma = (size / 3.0).max(1e-5);
        let output_bbox = input.bbox.pad(radius as i32);

        let governor = ctx.governor();
        let gpu = ctx.gpu();

        let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
        // Non-RGBA AOVs (DepthZ, custom planes) never enter the convolution.
        for (channel, plane) in input.channels.iter() {
            if !is_rgba_channel(channel) {
                output.insert_channel(channel.clone(), plane.clone());
            }
        }

        let padded_width = TILE_SIZE + 2 * radius;
        let padded_pixels = (padded_width * padded_width) as usize;

        let mut red = ChannelPlane::new();
        let mut green = ChannelPlane::new();
        let mut blue = ChannelPlane::new();
        let mut alpha = ChannelPlane::new();

        let roi = effective_roi(ctx, input.format.to_bbox());
        let tiles = tanova_render::tile_coords_for_roi(output_bbox, roi);
        let compute_tile = |&tile: &TileCoord| {
            let channels = [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ];
            let footprint = tile.to_bbox().pad(radius as i32);
            let uniform = channels.map(|channel| {
                if channel == Channel::RgbaAlpha && input.channel(&channel).is_none() {
                    let overlap = footprint.intersection(&input.bbox);
                    if overlap.is_empty() {
                        Some(0.0)
                    } else if overlap == footprint {
                        Some(1.0)
                    } else {
                        None
                    }
                } else {
                    uniform_padded_channel(input, &channel, footprint)
                }
            });
            if let [Some(r), Some(g), Some(b), Some(a)] = uniform {
                return Ok(BlurTile::Uniform([r, g, b, a]));
            }
            let red_values = padded_channel(input, &Channel::RgbaRed, tile, radius, padded_pixels)?;
            let green_values =
                padded_channel(input, &Channel::RgbaGreen, tile, radius, padded_pixels)?;
            let blue_values =
                padded_channel(input, &Channel::RgbaBlue, tile, radius, padded_pixels)?;
            let alpha_values =
                padded_channel(input, &Channel::RgbaAlpha, tile, radius, padded_pixels)?;

            // A constant apron stays constant under a normalized Gaussian, so
            // uniform tiles skip the convolution entirely.
            if let [
                Some(red_value),
                Some(green_value),
                Some(blue_value),
                Some(alpha_value),
            ] = [
                uniform_value(&red_values),
                uniform_value(&green_values),
                uniform_value(&blue_values),
                uniform_value(&alpha_values),
            ] {
                return Ok(BlurTile::Uniform([
                    red_value,
                    green_value,
                    blue_value,
                    alpha_value,
                ]));
            }

            let params = BlurParams::new(radius, sigma, padded_width, true);
            let planes = [&red_values[..], &green_values, &blue_values, &alpha_values];
            if gpu.is_some() {
                let padded: Vec<_> = (0..padded_pixels)
                    .map(|index| planes.map(|plane| plane[index]))
                    .collect();
                Ok(BlurTile::GpuPending(padded))
            } else {
                Ok(BlurTile::Cpu(blur_padded_planes_serial(planes, &params)))
            }
        };

        let chunk_capacity = gpu
            .map(|engine| engine.batch_tile_capacity().max(1))
            .unwrap_or(8)
            .max(1);
        for chunk in tiles.chunks(chunk_capacity) {
            let mut results = if chunk.len() >= 2 {
                parallel_map_ordered(chunk, compute_tile)?
            } else {
                chunk
                    .iter()
                    .map(compute_tile)
                    .collect::<Result<Vec<_>, _>>()?
            };

            if let Some(engine) = gpu {
                let params = BlurParams::new(radius, sigma, padded_width, true);
                let pending_indices: Vec<usize> = results
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, tile)| {
                        matches!(tile, BlurTile::GpuPending(_)).then_some(idx)
                    })
                    .collect();
                if !pending_indices.is_empty() {
                    let padded_refs: Vec<&[[f32; 4]]> = pending_indices
                        .iter()
                        .filter_map(|&idx| match &results[idx] {
                            BlurTile::GpuPending(padded) => Some(padded.as_slice()),
                            _ => None,
                        })
                        .collect();
                    let gpu_outputs = engine.blur_tiles(&padded_refs, &params)?;
                    if gpu_outputs.len() != pending_indices.len() {
                        return Err(NodeError::Other(format!(
                            "blur batch returned {} tile results for {} tiles",
                            gpu_outputs.len(),
                            pending_indices.len()
                        )));
                    }
                    for (idx, pixels) in pending_indices.into_iter().zip(gpu_outputs) {
                        results[idx] = BlurTile::Gpu(pixels);
                    }
                }
            }
            for (tile, result) in chunk.iter().copied().zip(results) {
                let planes = [&mut red, &mut green, &mut blue, &mut alpha];
                match result {
                    BlurTile::Uniform(values) => {
                        for (plane, value) in planes.into_iter().zip(values) {
                            insert_uniform(plane, tile, value);
                        }
                    }
                    BlurTile::Gpu(pixels) => insert_dense(planes, tile, &pixels, governor)?,
                    BlurTile::GpuPending(_) => {
                        return Err(NodeError::Other(
                            "internal error: unresolved GPU blur tile".to_string(),
                        ));
                    }
                    BlurTile::Cpu(pixels) => {
                        for (plane, values) in planes.into_iter().zip(pixels) {
                            let buffer = TileBuffer::from_vec_or_uniform(values, governor)?;
                            plane.insert(tile, Arc::new(buffer));
                        }
                    }
                }
            }
        }

        output.insert_channel(Channel::RgbaRed, red);
        output.insert_channel(Channel::RgbaGreen, green);
        output.insert_channel(Channel::RgbaBlue, blue);
        output.insert_channel(Channel::RgbaAlpha, alpha);

        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let size = float_knob(&self.knobs, "size", DEFAULT_SIZE);
        format!("Blur {{\n size {}\n}}", format_float(size))
    }
}

enum BlurTile {
    Uniform([f32; 4]),
    GpuPending(Vec<[f32; 4]>),
    Gpu(Vec<f32>),
    Cpu([Vec<f32>; 4]),
}

/// Proves an apron constant from tile metadata before allocating a gather.
pub(crate) fn uniform_padded_channel(
    raster: &Raster2D,
    channel: &Channel,
    footprint: BBox,
) -> Option<f32> {
    let Some(plane) = raster.channel(channel) else {
        return Some(0.0);
    };
    let overlap = footprint.intersection(&raster.bbox);
    let (region, mut uniform) = if overlap == footprint {
        (overlap, None)
    } else if raster.edge_mode == EdgeMode::BlackOutside || raster.bbox.is_empty() {
        (overlap, Some(0.0))
    } else if raster.edge_mode == EdgeMode::ClampToEdge {
        let (x0, y0) =
            raster
                .edge_mode
                .resolve_coord(footprint.min_x, footprint.min_y, raster.bbox)?;
        let (x1, y1) = raster.edge_mode.resolve_coord(
            footprint.max_x - 1,
            footprint.max_y - 1,
            raster.bbox,
        )?;
        (BBox::new(x0, y0, x1 + 1, y1 + 1), None)
    } else {
        // A reflected footprint can cover disconnected spans. Proving the
        // entire data window constant also proves those spans constant.
        (raster.bbox, None)
    };
    for tile in TileRange::from_bbox(region) {
        let value = plane
            .get(&tile)
            .map_or(Some(0.0), |buffer| buffer.is_uniform())?;
        match uniform {
            Some(first) if value != first => return None,
            Some(_) => {}
            None => uniform = Some(value),
        }
    }
    uniform.or(Some(0.0))
}

/// Extracts one channel's apron-padded tile, filling missing planes with the
/// same defaults the display path uses (black RGB, opaque alpha).
fn padded_channel(
    input: &Raster2D,
    channel: &Channel,
    tile: TileCoord,
    apron: u32,
    padded_pixels: usize,
) -> Result<Vec<f32>, NodeError> {
    match input.channel(channel) {
        Some(plane) => try_extract_padded_tile(plane, tile, apron, input.bbox, input.edge_mode),
        None => {
            if *channel == Channel::RgbaAlpha {
                // Missing alpha plane: implicit opaque (`1.0`) strictly inside
                // `input.bbox`, transparent black (`0.0`) on the exterior apron
                // for `BlackOutside` — not `1.0` across the whole padded tile.
                let padded_width = (padded_pixels as f64).sqrt() as u32;
                let (origin_x, origin_y) = tile.origin_world();
                let start_x = origin_x.saturating_sub(apron as i32);
                let start_y = origin_y.saturating_sub(apron as i32);
                let bbox = input.bbox;
                let mut out = vec![0.0f32; padded_pixels];
                for py in 0..padded_width {
                    let y = start_y + py as i32;
                    for px in 0..padded_width {
                        let x = start_x + px as i32;
                        if bbox.contains(x, y) {
                            out[(py * padded_width + px) as usize] = 1.0;
                        }
                    }
                }
                Ok(out)
            } else {
                Ok(vec![0.0; padded_pixels])
            }
        }
    }
}

fn uniform_value(values: &[f32]) -> Option<f32> {
    let first = *values.first()?;
    values.iter().all(|value| *value == first).then_some(first)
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
        plane.insert(
            tile,
            Arc::new(TileBuffer::from_vec_or_uniform(values, governor)?),
        );
    }
    Ok(())
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(BlurNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Blur",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::KnobTable;
    use tanova_render::{BBox, EdgeMode, Format, TILE_PIXELS};

    fn uniform_raster(width: i32, height: i32, value: f32, edge_mode: EdgeMode) -> Raster2D {
        let bbox = BBox::new(0, 0, width, height);
        let mut raster = Raster2D::new(
            Format::new("test", width as u32, height as u32, 1.0),
            bbox,
            edge_mode,
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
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

    fn context_with_size(size: f32) -> EvalContext {
        let mut knobs = KnobTable::with_capacity(1);
        knobs.insert("size", KnobValue::Float(size as f64));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);
        ctx
    }

    #[test]
    fn zero_radius_bypass_is_a_pointer_clone() {
        let tile = TileCoord::new(0, 0);
        let data: Vec<f32> = (0..TILE_PIXELS)
            .map(|index| index as f32 / TILE_PIXELS as f32)
            .collect();
        let buffer = Arc::new(TileBuffer::from_vec(data, None).expect("dense tile"));

        let mut plane = ChannelPlane::new();
        plane.insert(tile, Arc::clone(&buffer));
        let bbox = BBox::new(0, 0, TILE_SIZE as i32, TILE_SIZE as i32);
        let mut raster = Raster2D::new(
            Format::new("test", TILE_SIZE, TILE_SIZE, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
        raster.insert_channel(Channel::RgbaRed, plane);

        let mut packet = Packet::new();
        packet.insert(raster);

        let output = BlurNode::new()
            .evaluate(&EvalContext::new(), &[packet])
            .expect("zero-radius blur should bypass");
        let output_raster = output.get::<Raster2D>().expect("raster");
        let output_buffer = output_raster
            .channel(&Channel::RgbaRed)
            .and_then(|plane| plane.get(&tile))
            .expect("red tile");

        assert!(
            Arc::ptr_eq(&buffer, output_buffer),
            "zero-radius blur must reuse the upstream tile instead of copying it"
        );
    }

    #[test]
    fn blur_expands_the_data_window_by_the_radius() {
        let input = uniform_raster(100, 100, 0.75, EdgeMode::ClampToEdge);
        let mut packet = Packet::new();
        packet.insert(input);

        let output = BlurNode::new()
            .evaluate(&context_with_size(10.0), &[packet])
            .expect("blur should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        assert_eq!(
            raster.bbox,
            BBox::new(-10, -10, 110, 110),
            "size 10 must pad the data window by ten pixels on every side"
        );
        // A constant image stays constant under a normalized Gaussian.
        let pixel = raster.sample_rgba(50, 50);
        for (channel, value) in pixel.iter().enumerate() {
            assert!((value - 0.75).abs() < 1e-4, "channel {channel} was {value}");
        }
    }

    #[test]
    fn non_rgba_planes_pass_through_by_arc() {
        let mut input = uniform_raster(8, 8, 0.5, EdgeMode::BlackOutside);
        let mut depth = ChannelPlane::new();
        let depth_buffer = Arc::new(TileBuffer::new_uniform(9.0));
        depth.insert(TileCoord::new(0, 0), Arc::clone(&depth_buffer));
        input.insert_channel(Channel::DepthZ, depth);

        let mut packet = Packet::new();
        packet.insert(input);
        let output = BlurNode::new()
            .evaluate(&context_with_size(1.0), &[packet])
            .expect("blur should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");
        let output_depth = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("depth tile");

        assert!(Arc::ptr_eq(&depth_buffer, output_depth));
    }

    #[test]
    fn blur_spreads_a_bright_pixel_into_its_neighbours() {
        let bbox = BBox::new(0, 0, 8, 8);
        let mut raster =
            Raster2D::new(Format::new("test", 8, 8, 1.0), bbox, EdgeMode::BlackOutside);
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.0)));
            raster.insert_channel(channel, plane);
        }
        raster
            .set_pixel(Channel::RgbaRed, 4, 4, 1.0, None)
            .expect("red impulse");
        raster
            .set_pixel(Channel::RgbaAlpha, 4, 4, 1.0, None)
            .expect("alpha impulse");

        let mut packet = Packet::new();
        packet.insert(raster);
        let output = BlurNode::new()
            .evaluate(&context_with_size(1.0), &[packet])
            .expect("blur should evaluate");
        let blurred = output.get::<Raster2D>().expect("raster");

        let center = blurred.sample_rgba(4, 4);
        let neighbour = blurred.sample_rgba(5, 4);
        assert!(center[0] < 1.0, "the impulse must lose energy: {center:?}");
        assert!(
            center[0] > 0.9,
            "most energy stays at the center: {center:?}"
        );
        assert!(
            neighbour[0] > 0.0 && neighbour[0] < center[0],
            "the impulse must bleed into the neighbour: {neighbour:?}"
        );
        assert!(
            (center[3] - center[0]).abs() < 1e-6,
            "alpha must blur identically to RGB: {center:?}"
        );
        assert!(
            (neighbour[3] - neighbour[0]).abs() < 1e-6,
            "blurred alpha must match blurred RGB in the neighbour: {neighbour:?}"
        );
    }

    #[test]
    fn serialization_writes_the_size_knob() {
        let text = BlurNode::new().serialize_to_tcl();
        assert!(text.starts_with("Blur {"), "got {text}");
        assert!(text.contains("size"), "got {text}");
    }
}
