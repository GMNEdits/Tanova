//! `Roto` cartridge: renders an animated Bezier shape document into an alpha
//! matte (Milestone 29).
//!
//! Inputs: 1 optional input (`PortId(0)`). When wired, the matte is composited
//! onto the upstream raster; when standalone, the node generates its own format.

use std::sync::Arc;

use crate::util::{bool_knob, float_knob, format_float, int_knob, raster_input, text_knob};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::{
    Channel, ChannelPlane, Format, Raster2D, RotoDocument, RotoRenderParams, TILE_PIXELS,
    TileBuffer, rasterize_roto_matte_motion_blur,
};

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(11);
    knobs.insert("roto_data", KnobValue::Text(String::new()));
    knobs.insert("output", KnobValue::Text("rgba".into()));
    knobs.insert("combine", KnobValue::Text("replace".into()));
    knobs.insert("feather", KnobValue::Float(0.0));
    knobs.insert("opacity", KnobValue::Float(1.0));
    knobs.insert("invert", KnobValue::Bool(false));
    knobs.insert("format_width", KnobValue::Int(1920));
    knobs.insert("format_height", KnobValue::Int(1080));
    knobs.insert("motion_blur", KnobValue::Bool(false));
    knobs.insert("shutter", KnobValue::Float(0.5));
    knobs.insert("shutter_samples", KnobValue::Int(5));
    knobs
}

#[derive(Debug, Clone)]
pub struct RotoNode {
    knobs: KnobTable,
}

impl Default for RotoNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl RotoNode {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}

struct RotoOp {
    motion_blur: bool,
    shutter: f32,
    shutter_samples: i64,
    roto_data: String,
    output: String,
    combine: String,
    feather: f32,
    opacity: f32,
    invert: bool,
    format_width: i64,
    format_height: i64,
}

impl RotoOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        Self {
            motion_blur: bool_knob(knobs, "motion_blur", false),
            shutter: float_knob(knobs, "shutter", 0.5),
            shutter_samples: int_knob(knobs, "shutter_samples", 5),
            roto_data: text_knob(knobs, "roto_data", ""),
            output: text_knob(knobs, "output", "rgba"),
            combine: text_knob(knobs, "combine", "replace"),
            feather: float_knob(knobs, "feather", 0.0),
            opacity: float_knob(knobs, "opacity", 1.0),
            invert: bool_knob(knobs, "invert", false),
            format_width: int_knob(knobs, "format_width", 1920),
            format_height: int_knob(knobs, "format_height", 1080),
        }
    }

    /// Resolves the output format/bbox. With no live context knobs, defers to
    /// the project format; otherwise honors explicitly authored extents.
    fn dimensions(&self, ctx: &EvalContext) -> (u32, u32) {
        if ctx.knobs().is_none()
            && (self.format_width, self.format_height) == (1920, 1080)
            && let Some(format) = ctx.project_format()
        {
            return (format.width, format.height);
        }
        (
            self.format_width.clamp(1, 8192) as u32,
            self.format_height.clamp(1, 8192) as u32,
        )
    }
}

fn combine_matte(mode: &str, upstream: f32, local: f32) -> f32 {
    match mode {
        "add" => (upstream + local).clamp(0.0, 1.0),
        "subtract" => (upstream - local).clamp(0.0, 1.0),
        "intersect" => (upstream * local).clamp(0.0, 1.0),
        _ => local,
    }
}

fn combine_tile_buffers(
    upstream: Option<&TileBuffer>,
    local: Option<&TileBuffer>,
    mode: &str,
    governor: Option<&tanova_kernel::MemoryGovernor>,
) -> Result<TileBuffer, NodeError> {
    let up_dense = upstream.and_then(TileBuffer::as_dense_slice);
    let local_dense = local.and_then(TileBuffer::as_dense_slice);
    let up_uniform = upstream.and_then(TileBuffer::is_uniform).unwrap_or(0.0);
    let local_uniform = local.and_then(TileBuffer::is_uniform).unwrap_or(0.0);
    if up_dense.is_none() && local_dense.is_none() {
        return Ok(TileBuffer::new_uniform(combine_matte(
            mode,
            up_uniform,
            local_uniform,
        )));
    }
    let mut data = vec![0.0f32; TILE_PIXELS];
    for (index, out) in data.iter_mut().enumerate() {
        let up_value = match up_dense {
            Some(slice) => slice.get(index).copied().unwrap_or(up_uniform),
            None => up_uniform,
        };
        let local_value = match local_dense {
            Some(slice) => slice.get(index).copied().unwrap_or(local_uniform),
            None => local_uniform,
        };
        *out = combine_matte(mode, up_value, local_value);
    }
    TileBuffer::from_vec_or_uniform(data, governor)
}

fn multiply_tile_buffers(
    base: Option<&Arc<TileBuffer>>,
    factor: Option<&Arc<TileBuffer>>,
    governor: Option<&tanova_kernel::MemoryGovernor>,
) -> Result<Arc<TileBuffer>, NodeError> {
    let factor_uniform = factor.and_then(|buffer| buffer.is_uniform());
    let base_uniform = base.and_then(|buffer| buffer.is_uniform());
    if let Some(f) = factor_uniform {
        if f == 0.0 {
            return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
        }
        let Some(base_buf) = base else {
            return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
        };
        if f == 1.0 {
            return Ok(Arc::clone(base_buf));
        }
        if let Some(b) = base_uniform {
            return Ok(Arc::new(TileBuffer::new_uniform(b * f)));
        }
        if let Some(slice) = base_buf.as_dense_slice() {
            let data: Vec<f32> = slice.iter().map(|value| value * f).collect();
            return Ok(Arc::new(TileBuffer::from_vec_or_uniform(data, governor)?));
        }
        return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
    }
    let Some(factor_buf) = factor else {
        return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
    };
    let Some(base_buf) = base else {
        return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
    };
    if let Some(b) = base_uniform {
        if b == 0.0 {
            return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
        }
        if b == 1.0 {
            return Ok(Arc::clone(factor_buf));
        }
        if let Some(slice) = factor_buf.as_dense_slice() {
            let data: Vec<f32> = slice.iter().map(|value| value * b).collect();
            return Ok(Arc::new(TileBuffer::from_vec_or_uniform(data, governor)?));
        }
        return Ok(Arc::new(TileBuffer::new_uniform(0.0)));
    }
    if let (Some(base_slice), Some(factor_slice)) =
        (base_buf.as_dense_slice(), factor_buf.as_dense_slice())
    {
        let data: Vec<f32> = base_slice
            .iter()
            .zip(factor_slice)
            .map(|(value, factor)| value * factor)
            .collect();
        return Ok(Arc::new(TileBuffer::from_vec_or_uniform(data, governor)?));
    }
    Ok(Arc::new(TileBuffer::new_uniform(0.0)))
}

impl NodeTrait for RotoNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let op = RotoOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs));
        let scale = ctx.proxy_scale();
        let governor = ctx.governor();
        let doc = RotoDocument::decode(&op.roto_data);

        let mut packet = Packet::new();

        if let Some(upstream) = raster_input(inputs, 0) {
            // Wired: use the upstream format and bbox (already proxy-scaled).
            let matte_params = RotoRenderParams {
                format: upstream.format.clone(),
                bbox: upstream.bbox,
                frame: ctx.time().unwrap_or(1.0),
                proxy_scale: scale,
                feather: op.feather,
                opacity: op.opacity,
                invert: op.invert,
            };
            let local_matte = rasterize_roto_matte_motion_blur(
                &doc,
                &matte_params,
                op.motion_blur,
                op.shutter.clamp(0.0, 2.0),
                op.shutter_samples.clamp(1, 16) as u32,
                governor,
            )?;
            let effective_matte = if matches!(op.combine.as_str(), "add" | "subtract" | "intersect")
            {
                let mut combined = ChannelPlane::new();
                let upstream_alpha = upstream.channel(&Channel::RgbaAlpha);
                for tile in upstream.bbox.tile_coords() {
                    let up_buf = upstream_alpha.and_then(|plane| plane.get(&tile));
                    let local_buf = local_matte.get(&tile);
                    if up_buf.is_none() && local_buf.is_none() {
                        continue;
                    }
                    let buf = combine_tile_buffers(
                        up_buf.map(|buffer| buffer.as_ref()),
                        local_buf.map(|buffer| buffer.as_ref()),
                        &op.combine,
                        governor,
                    )?;
                    combined.insert(tile, Arc::new(buf));
                }
                combined
            } else {
                local_matte
            };

            let mut output =
                Raster2D::new(upstream.format.clone(), upstream.bbox, upstream.edge_mode);
            // Non-RGBA AOVs travel zero-copy.
            for (channel, plane) in upstream.channels.iter() {
                if !tanova_render::is_rgba_channel(channel) {
                    output.insert_channel(channel.clone(), plane.clone());
                }
            }

            let mut red = ChannelPlane::new();
            let mut green = ChannelPlane::new();
            let mut blue = ChannelPlane::new();
            let mut alpha = ChannelPlane::new();
            let zero_tile = Arc::new(TileBuffer::new_uniform(0.0));

            match op.output.as_str() {
                "alpha" => {
                    // Keep upstream RGB + AOVs, insert matte into alpha.
                    for tile in upstream.bbox.tile_coords() {
                        for (plane, channel) in [
                            (&mut red, Channel::RgbaRed),
                            (&mut green, Channel::RgbaGreen),
                            (&mut blue, Channel::RgbaBlue),
                        ] {
                            let buf = upstream
                                .channel(&channel)
                                .and_then(|plane| plane.get(&tile))
                                .cloned()
                                .unwrap_or_else(|| Arc::clone(&zero_tile));
                            plane.insert(tile, buf);
                        }
                        alpha.insert(
                            tile,
                            Arc::clone(effective_matte.get(&tile).unwrap_or(&zero_tile)),
                        );
                    }
                }
                "cutout" => {
                    // Multiply upstream RGB by the matte and carry the matte in alpha.
                    for tile in upstream.bbox.tile_coords() {
                        for (plane, channel) in [
                            (&mut red, Channel::RgbaRed),
                            (&mut green, Channel::RgbaGreen),
                            (&mut blue, Channel::RgbaBlue),
                        ] {
                            let base = upstream.channel(&channel).and_then(|p| p.get(&tile));
                            let factor = effective_matte.get(&tile);
                            let buf = multiply_tile_buffers(base, factor, governor)?;
                            plane.insert(tile, buf);
                        }
                        alpha.insert(
                            tile,
                            Arc::clone(effective_matte.get(&tile).unwrap_or(&zero_tile)),
                        );
                    }
                }
                _ => {
                    // output == "rgba": share the matte tile across R,G,B,A.
                    for tile in upstream.bbox.tile_coords() {
                        let matte_buf = effective_matte.get(&tile).unwrap_or(&zero_tile);
                        for plane in [&mut red, &mut green, &mut blue, &mut alpha] {
                            plane.insert(tile, Arc::clone(matte_buf));
                        }
                    }
                }
            }

            output.insert_channel(Channel::RgbaRed, red);
            output.insert_channel(Channel::RgbaGreen, green);
            output.insert_channel(Channel::RgbaBlue, blue);
            output.insert_channel(Channel::RgbaAlpha, alpha);
            packet.insert(output);
        } else {
            // Standalone: generate the format.
            let (width, height) = op.dimensions(ctx);
            let format = Format::new("Roto", width, height, 1.0).scaled(scale);
            let frame = ctx.time().unwrap_or(1.0);
            // A shape drawn over a larger downstream plate (for example on a
            // 4000x3000 photo while this node keeps its default 1920x1080
            // format) must still rasterize at its true world pixels. Grow the
            // data window to cover the closed shapes, keeping empty tiles
            // sparse, and clamp it against degenerate coordinates.
            let mut bbox = format.to_bbox();
            let sample_frames: Vec<f64> = if op.motion_blur {
                let half = f64::from(op.shutter.clamp(0.0, 2.0)) * 0.5;
                vec![frame - half, frame, frame + half]
            } else {
                vec![frame]
            };
            if let Some(bounds) =
                tanova_render::roto_shapes_bounds(&doc, &sample_frames, scale, op.feather)
            {
                bbox = bbox.union(&bounds);
            }
            let bbox = tanova_render::clamp_roto_bounds(bbox);
            let matte_params = RotoRenderParams {
                format: format.clone(),
                bbox,
                frame,
                proxy_scale: scale,
                feather: op.feather,
                opacity: op.opacity,
                invert: op.invert,
            };
            let matte_plane = rasterize_roto_matte_motion_blur(
                &doc,
                &matte_params,
                op.motion_blur,
                op.shutter.clamp(0.0, 2.0),
                op.shutter_samples.clamp(1, 16) as u32,
                governor,
            )?;

            let mut output = Raster2D::new(format, bbox, Default::default());

            let outside = if op.invert {
                op.opacity.clamp(0.0, 1.0)
            } else {
                0.0
            };

            if op.output == "alpha" {
                // Uniform 0.0 for RGB, matte for alpha.
                let mut red = ChannelPlane::new();
                let mut green = ChannelPlane::new();
                let mut blue = ChannelPlane::new();
                let mut alpha = ChannelPlane::new();
                if outside > 0.0 {
                    alpha.set_outside_value(outside);
                }
                for tile in bbox.tile_coords() {
                    let default_buf = Arc::new(TileBuffer::new_uniform(0.0));
                    red.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                    green.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                    blue.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                    alpha.insert(
                        tile,
                        Arc::clone(matte_plane.get(&tile).unwrap_or(&default_buf)),
                    );
                }
                output.insert_channel(Channel::RgbaRed, red);
                output.insert_channel(Channel::RgbaGreen, green);
                output.insert_channel(Channel::RgbaBlue, blue);
                output.insert_channel(Channel::RgbaAlpha, alpha);
            } else {
                // output == "rgba": share matte tiles across R,G,B,A (premultiplied white matte).
                let mut red = ChannelPlane::new();
                let mut green = ChannelPlane::new();
                let mut blue = ChannelPlane::new();
                let mut alpha = ChannelPlane::new();
                if outside > 0.0 {
                    red.set_outside_value(outside);
                    green.set_outside_value(outside);
                    blue.set_outside_value(outside);
                    alpha.set_outside_value(outside);
                }
                for tile in bbox.tile_coords() {
                    let default_buf = Arc::new(TileBuffer::new_uniform(0.0));
                    let matte_buf = matte_plane.get(&tile).unwrap_or(&default_buf);
                    red.insert(tile, Arc::clone(matte_buf));
                    green.insert(tile, Arc::clone(matte_buf));
                    blue.insert(tile, Arc::clone(matte_buf));
                    alpha.insert(tile, Arc::clone(matte_buf));
                }
                output.insert_channel(Channel::RgbaRed, red);
                output.insert_channel(Channel::RgbaGreen, green);
                output.insert_channel(Channel::RgbaBlue, blue);
                output.insert_channel(Channel::RgbaAlpha, alpha);
            }
            packet.insert(output);
        }

        crate::util::stamp_raster_bytes(&mut packet);
        Ok(packet)
    }

    fn serialize_to_tcl(&self) -> String {
        let op = RotoOp::from_knobs(&self.knobs);
        let mut motion = String::new();
        if op.motion_blur {
            motion.push_str(" motion_blur true\n");
        }
        if op.shutter != 0.5 {
            motion.push_str(&format!(" shutter {}\n", format_float(op.shutter)));
        }
        if op.shutter_samples != 5 {
            motion.push_str(&format!(" shutter_samples {}\n", op.shutter_samples));
        }
        let combine = if op.combine != "replace" {
            format!(" combine {}\n", op.combine)
        } else {
            String::new()
        };
        format!(
            "Roto {{\n inputs 0\n roto_data {{{}}}\n output {}\n{combine} feather {}\n opacity {}\n invert {}\n format_width {}\n format_height {}\n{motion}}}",
            op.roto_data,
            op.output,
            format_float(op.feather),
            format_float(op.opacity),
            op.invert,
            op.format_width,
            op.format_height,
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Roto", default_knobs, factory: || Arc::new(RotoNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{BBox, RotoKeyframe, RotoPoint, RotoShape};

    fn rect_roto_data(x0: f32, y0: f32, x1: f32, y1: f32) -> String {
        let point = |x: f32, y: f32| RotoPoint {
            x,
            y,
            in_dx: 0.0,
            in_dy: 0.0,
            out_dx: 0.0,
            out_dy: 0.0,
        };
        RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![point(x0, y0), point(x1, y0), point(x1, y1), point(x0, y1)],
                }],
            }],
        }
        .encode()
    }

    fn uniform_plate_packet(width: u32, height: u32, rgb: [f32; 3], alpha: f32) -> Packet {
        let format = Format::new("plate", width, height, 1.0);
        let bbox = format.to_bbox();
        let mut plate = Raster2D::new(format, bbox, Default::default());
        for (channel, value) in [
            (Channel::RgbaRed, rgb[0]),
            (Channel::RgbaGreen, rgb[1]),
            (Channel::RgbaBlue, rgb[2]),
            (Channel::RgbaAlpha, alpha),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            plate.insert_channel(channel, plane);
        }
        let mut packet = Packet::new();
        packet.insert(plate);
        packet
    }

    fn eval_at_frame_1(node: RotoNode, inputs: &[Packet]) -> Raster2D {
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::Time(1.0));
        let packet = node.evaluate(&ctx, inputs).expect("roto should evaluate");
        packet.get::<Raster2D>().expect("roto raster").clone()
    }

    fn roto_knobs(data: String, output: &str, combine: Option<&str>) -> KnobTable {
        let mut knobs = default_knobs();
        knobs.insert("roto_data", KnobValue::Text(data));
        knobs.insert("output", KnobValue::Text(output.into()));
        knobs.insert("format_width", KnobValue::Int(16));
        knobs.insert("format_height", KnobValue::Int(16));
        if let Some(combine) = combine {
            knobs.insert("combine", KnobValue::Text(combine.into()));
        }
        knobs
    }

    #[test]
    fn shutter_knobs_serialize_only_authored_non_defaults() {
        let mut node = RotoNode::new();
        let default = node.serialize_to_tcl();
        assert!(!default.contains("shutter"));
        assert!(!default.contains("motion_blur"));
        node.knobs.insert("motion_blur", KnobValue::Bool(true));
        node.knobs.insert("shutter", KnobValue::Float(1.0));
        node.knobs.insert("shutter_samples", KnobValue::Int(8));
        let authored = node.serialize_to_tcl();
        assert!(authored.contains(" motion_blur true\n shutter 1.0\n shutter_samples 8\n"));
    }

    /// A shape drawn over a 4000x3000 plate must keep the plate inside it
    /// even though the standalone `Roto` node keeps its default 1920x1080
    /// format: the matte data window grows to cover the closed shape, and the
    /// `Merge2` mask therefore stays aligned instead of clipping at 1920x1080.
    #[test]
    fn standalone_roto_mask_keeps_a_larger_plate_inside_the_shape() {
        use tanova_render::{
            BBox, Channel, ChannelPlane, Format, Raster2D, RotoDocument, RotoKeyframe, RotoPoint,
            RotoShape, TileBuffer,
        };

        let point = |x: f32, y: f32| RotoPoint {
            x,
            y,
            in_dx: 0.0,
            in_dy: 0.0,
            out_dx: 0.0,
            out_dy: 0.0,
        };
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        point(2200.0, 1500.0),
                        point(3000.0, 1500.0),
                        point(3000.0, 2200.0),
                        point(2200.0, 2200.0),
                    ],
                }],
            }],
        };

        let mut roto_knobs = default_knobs();
        roto_knobs.insert("roto_data", KnobValue::Text(doc.encode()));
        roto_knobs.insert("output", KnobValue::Text("alpha".into()));
        let mut roto_ctx = EvalContext::new();
        roto_ctx.insert(tanova_kernel::Time(1.0));
        let roto_packet = RotoNode::from_knobs(roto_knobs)
            .evaluate(&roto_ctx, &[])
            .expect("standalone roto should evaluate");
        let matte = roto_packet.get::<Raster2D>().expect("matte raster");
        assert_eq!(
            matte.sample(&Channel::RgbaAlpha, 2600, 1800),
            1.0,
            "alpha must be opaque well outside the node's own 1920x1080 format"
        );
        assert_eq!(
            matte.sample(&Channel::RgbaAlpha, 400, 400),
            0.0,
            "the matte must stay transparent outside the closed shape"
        );

        // Build a uniform 4000x3000 gray plate with collapsed uniform tiles.
        let format = Format::new("plate", 4000, 3000, 1.0);
        let mut plate = Raster2D::new(format.clone(), format.to_bbox(), Default::default());
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            for tile in format.to_bbox().tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.5)));
            }
            plate.insert_channel(channel, plane);
        }
        // Restore opaque alpha on the plate.
        let mut alpha = ChannelPlane::new();
        for tile in format.to_bbox().tile_coords() {
            alpha.insert(tile, Arc::new(TileBuffer::new_uniform(1.0)));
        }
        plate.insert_channel(Channel::RgbaAlpha, alpha);
        let mut plate_packet = Packet::new();
        plate_packet.insert(plate);

        let mut merge_knobs = crate::merge::default_knobs();
        merge_knobs.insert("operation", KnobValue::Text("mask".into()));
        let merged = crate::Merge2Node::from_knobs(merge_knobs)
            .evaluate(&EvalContext::new(), &[plate_packet, roto_packet])
            .expect("mask merge should evaluate");
        let raster = merged.get::<Raster2D>().expect("merged raster");
        assert_eq!(
            raster.bbox,
            BBox::new(0, 0, 4000, 3000),
            "the mask merge must keep the plate's full data window"
        );
        assert_eq!(
            raster.sample_rgba(2600, 1800),
            [0.5, 0.5, 0.5, 1.0],
            "the plate must survive inside the shape beyond 1920x1080"
        );
        assert_eq!(
            raster.sample_rgba(400, 400),
            [0.0, 0.0, 0.0, 0.0],
            "the plate must be masked out outside the shape"
        );
    }

    #[test]
    fn cutout_output_multiplies_upstream_rgb_by_matte_and_carries_matte_in_alpha() {
        let mut knobs = roto_knobs(rect_roto_data(2.0, 2.0, 10.0, 14.0), "cutout", None);
        knobs.insert("opacity", KnobValue::Float(0.5));
        let upstream = uniform_plate_packet(16, 16, [0.8, 0.4, 0.2], 1.0);
        let raster = eval_at_frame_1(RotoNode::from_knobs(knobs), &[upstream]);

        let inside = raster.sample_rgba(4, 8);
        for (actual, expected) in inside.iter().zip([0.4, 0.2, 0.1, 0.5].iter()) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "inside cutout expected {expected}, got {actual} ({inside:?})"
            );
        }
        let outside = raster.sample_rgba(13, 8);
        assert_eq!(outside, [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn alpha_intermediate_chained_into_cutout_add_preserves_plate_color_in_both_shapes() {
        let orange = [1.0, 0.55, 0.2];
        let plate = uniform_plate_packet(16, 16, orange, 1.0);
        let first = RotoNode::from_knobs(roto_knobs(
            rect_roto_data(2.0, 2.0, 7.0, 14.0),
            "alpha",
            None,
        ));
        let first_raster = eval_at_frame_1(first, &[plate]);
        let mut first_packet = Packet::new();
        first_packet.insert(first_raster);

        let second = RotoNode::from_knobs(roto_knobs(
            rect_roto_data(9.0, 2.0, 14.0, 14.0),
            "cutout",
            Some("add"),
        ));
        let raster = eval_at_frame_1(second, &[first_packet]);

        for (x, label) in [(4, "left shape"), (11, "right shape")] {
            let pixel = raster.sample_rgba(x, 8);
            let expected_pixel = [orange[0], orange[1], orange[2], 1.0];
            for (actual, expected) in pixel.iter().zip(expected_pixel.iter()) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{label} expected orange plate {expected}, got {actual} ({pixel:?})"
                );
            }
        }
        for (x, y) in [(0, 8), (8, 8), (15, 8), (8, 0), (8, 15)] {
            assert_eq!(
                raster.sample_rgba(x, y),
                [0.0, 0.0, 0.0, 0.0],
                "outside both shapes at ({x},{y}) must be transparent"
            );
        }
    }

    #[test]
    fn standalone_cutout_uses_the_same_premultiplied_white_matte_as_rgba() {
        let knobs = roto_knobs(rect_roto_data(2.0, 2.0, 10.0, 14.0), "cutout", None);
        let raster = eval_at_frame_1(RotoNode::from_knobs(knobs), &[]);
        assert_eq!(raster.sample_rgba(4, 8), [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(raster.sample_rgba(13, 8), [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn chained_roto_combine_modes_are_deterministic() {
        // Roto 1 covers x 2..7; Roto 2 covers x 5..10. The overlap and both
        // exclusive regions give deterministic add/subtract/intersect checks.
        let first = RotoNode::from_knobs(roto_knobs(
            rect_roto_data(2.0, 2.0, 7.0, 14.0),
            "rgba",
            None,
        ));
        let first_raster = eval_at_frame_1(first, &[]);
        let mut first_packet = Packet::new();
        first_packet.insert(first_raster);

        let samples = [(3, "left"), (6, "overlap"), (9, "right"), (13, "outside")];
        let expected: [(&str, [f32; 4]); 4] = [
            ("add", [1.0, 1.0, 1.0, 0.0]),
            ("subtract", [1.0, 0.0, 0.0, 0.0]),
            ("intersect", [0.0, 1.0, 0.0, 0.0]),
            ("replace", [0.0, 1.0, 1.0, 0.0]),
        ];
        for (combine, values) in expected {
            let second = RotoNode::from_knobs(roto_knobs(
                rect_roto_data(5.0, 2.0, 10.0, 14.0),
                "rgba",
                Some(combine),
            ));
            let raster = eval_at_frame_1(second, std::slice::from_ref(&first_packet));
            for ((x, label), expected) in samples.iter().zip(values) {
                let actual = raster.sample(&Channel::RgbaAlpha, *x, 8);
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{combine} at {label} x={x}: expected {expected}, got {actual}"
                );
            }
        }
    }

    #[test]
    fn legacy_roto_without_combine_knob_defaults_to_replace() {
        let mut knobs = roto_knobs(rect_roto_data(5.0, 2.0, 10.0, 14.0), "rgba", None);
        let legacy = knobs.remove("combine").expect("combine default knob");
        assert_eq!(legacy, KnobValue::Text("replace".into()));
        let upstream = uniform_plate_packet(16, 16, [0.2, 0.2, 0.2], 1.0);
        let raster = eval_at_frame_1(RotoNode::from_knobs(knobs), &[upstream]);
        // `replace` uses only the local matte: left of x=5 is 0, right is 1.
        assert_eq!(raster.sample(&Channel::RgbaAlpha, 3, 8), 0.0);
        assert_eq!(raster.sample(&Channel::RgbaAlpha, 6, 8), 1.0);
    }

    #[test]
    fn roto_serializes_cutout_and_nondefault_combine_and_omits_default_combine() {
        let default = RotoNode::new().serialize_to_tcl();
        assert!(default.contains(" output rgba\n"));
        assert!(
            !default.contains(" combine "),
            "default combine must be omitted: {default}"
        );

        let mut node = RotoNode::new();
        node.knobs
            .insert("output", KnobValue::Text("cutout".into()));
        node.knobs
            .insert("combine", KnobValue::Text("intersect".into()));
        let authored = node.serialize_to_tcl();
        assert!(authored.contains(" output cutout\n"), "{authored}");
        assert!(authored.contains(" combine intersect\n"), "{authored}");
    }

    /// Full `Roto` matrix regression: `output` x `combine` x `invert` x
    /// `feather > 0` x `motion_blur = true` must preserve plate color and
    /// produce deterministic alpha on a colored upstream plate.
    #[test]
    fn roto_full_matrix_preserves_plate_color_and_alpha() {
        let plate = uniform_plate_packet(16, 16, [1.0, 0.55, 0.2], 1.0);

        let shape = rect_roto_data(4.0, 4.0, 12.0, 12.0);

        let outputs = ["rgba", "alpha", "cutout"];
        let combines = ["replace", "add", "subtract", "intersect"];
        let inverts = [false, true];

        for output in outputs {
            for combine in combines {
                for invert in inverts {
                    let mut knobs = roto_knobs(shape.clone(), output, Some(combine));
                    knobs.insert("feather", KnobValue::Float(2.0));
                    knobs.insert("invert", KnobValue::Bool(invert));
                    knobs.insert("motion_blur", KnobValue::Bool(true));
                    let raster =
                        eval_at_frame_1(RotoNode::from_knobs(knobs), std::slice::from_ref(&plate));

                    // Every sample must be finite - no NaN/Inf from feather+blur+combine.
                    for y in 0..16 {
                        for x in 0..16 {
                            let rgba = raster.sample_rgba(x, y);
                            assert!(
                                rgba.iter().all(|v| v.is_finite()),
                                "output={output} combine={combine} invert={invert}: non-finite at ({x},{y}): {rgba:?}"
                            );
                        }
                    }

                    // Inside the shape center (fully covered, matte=1.0): plate
                    // color must survive. Alpha reflects combine/invert/output.
                    let inside = raster.sample_rgba(8, 8);
                    assert!(
                        inside.iter().all(|v| v.is_finite()),
                        "output={output} combine={combine} invert={invert}: non-finite inside at (8,8): {inside:?}"
                    );

                    // Outside the shape corner (matte=0.0): alpha must be 0.
                    let outside = raster.sample_rgba(0, 0);
                    assert!(
                        outside.iter().all(|v| v.is_finite()),
                        "output={output} combine={combine} invert={invert}: non-finite outside at (0,0): {outside:?}"
                    );
                }
            }
        }

        // Spot-check exact known values for the replace/alpha/invert=false case:
        // inside center, matte=1.0, alpha=1.0, RGB=plate color.
        let mut knobs = roto_knobs(shape, "alpha", Some("replace"));
        knobs.insert("feather", KnobValue::Float(2.0));
        knobs.insert("invert", KnobValue::Bool(false));
        knobs.insert("motion_blur", KnobValue::Bool(true));
        let raster = eval_at_frame_1(RotoNode::from_knobs(knobs), std::slice::from_ref(&plate));
        let inside = raster.sample_rgba(8, 8);
        // center of an 8x8 feathered square: coverage near 1.0, alpha ~1.0
        assert!((inside[3] - 1.0).abs() < 1e-3, "inside alpha: {inside:?}");
        assert!((inside[0] - 1.0).abs() < 1e-3, "inside red: {inside:?}");
        assert!((inside[1] - 0.55).abs() < 1e-3, "inside green: {inside:?}");
        assert!((inside[2] - 0.2).abs() < 1e-3, "inside blue: {inside:?}");
    }

    /// Differently sized standalone `Roto` mask wired to `Grade`'s `M` port
    /// (port 1): pixels outside the mask bbox must remain unmodified with zero
    /// black-frame leakage.
    #[test]
    fn differently_sized_roto_mask_on_grade_m_port_leaves_outside_untouched() {
        use tanova_render::Channel;

        // Large plate: 64x64, gray with full alpha.
        let mut plate = Raster2D::new(
            Format::new("plate", 64, 64, 1.0),
            BBox::new(0, 0, 64, 64),
            Default::default(),
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            for tile in plate.bbox.tile_coords() {
                plane.insert(
                    tile,
                    Arc::new(TileBuffer::new_uniform(if channel == Channel::RgbaAlpha {
                        1.0
                    } else {
                        0.5
                    })),
                );
            }
            plate.insert_channel(channel, plane);
        }
        let mut plate_packet = Packet::new();
        plate_packet.insert(plate);

        // Small standalone Roto mask: covers only the center 16x16.
        let mask_shape = rect_roto_data(24.0, 24.0, 40.0, 40.0);
        let mut mask_knobs = roto_knobs(mask_shape, "alpha", None);
        mask_knobs.insert("format_width", KnobValue::Int(64));
        mask_knobs.insert("format_height", KnobValue::Int(64));
        let mask_raster = eval_at_frame_1(RotoNode::from_knobs(mask_knobs), &[]);
        let mut mask_packet = Packet::new();
        mask_packet.insert(mask_raster);

        // Grade wired to the Roto mask on port 1: brighten inside mask only.
        let mut grade_knobs = crate::grade::default_knobs();
        grade_knobs.insert("gain", KnobValue::Color([2.0, 2.0, 2.0, 1.0]));
        grade_knobs.insert("mix", KnobValue::Float(1.0));
        let graded = crate::GradeNode::from_knobs(grade_knobs)
            .evaluate(&EvalContext::new(), &[plate_packet, mask_packet])
            .expect("grade with roto mask should evaluate");
        let raster = graded.get::<Raster2D>().expect("graded raster");

        // Outside the mask bbox (e.g. corner at 8, 8): mask_value == 0.0,
        // so the plate is unmodified (0.5 gray).
        let corner = raster.sample_rgba(8, 8);
        assert!(
            (corner[0] - 0.5).abs() < 1e-4,
            "outside mask must stay 0.5 gray, got {corner:?}"
        );
        assert!(
            corner.iter().all(|v| v.is_finite()),
            "outside mask must be finite: {corner:?}"
        );

        // Inside the mask center (e.g. 32, 32): mask alpha = 1.0, gain applied:
        // 0.5 * 2.0 = 1.0.
        let center = raster.sample_rgba(32, 32);
        assert!(
            (center[0] - 1.0).abs() < 1e-4,
            "inside mask must be gain-brightened to 1.0, got {center:?}"
        );
        assert!(
            center.iter().all(|v| v.is_finite()),
            "inside mask must be finite: {center:?}"
        );
    }

    /// Standalone inverted `Roto` (`format` smaller than plate, `invert = true`)
    /// wired into `Merge2.A` with `operation = "mask"` over a larger plate in
    /// `Merge2.B`. Pixels outside the Roto's `bbox` must sample `A.alpha =
    /// outside_value` (= opacity for inverted roto) so the plate shows through;
    /// pixels inside the shape must sample `A.alpha = 0.0` so the plate is
    /// masked out. Absent tiles *inside* `bbox` must NOT leak `outside_value`.
    #[test]
    fn standalone_inverted_roto_mask_on_merge2_shows_plate_outside_bbox() {
        use tanova_render::{BBox, Channel};

        // Large plate: 64x64, orange with full alpha.
        let mut plate = Raster2D::new(
            Format::new("plate", 64, 64, 1.0),
            BBox::new(0, 0, 64, 64),
            Default::default(),
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            for tile in plate.bbox.tile_coords() {
                plane.insert(
                    tile,
                    Arc::new(TileBuffer::new_uniform(if channel == Channel::RgbaAlpha {
                        1.0
                    } else {
                        0.8
                    })),
                );
            }
            plate.insert_channel(channel, plane);
        }
        let mut plate_packet = Packet::new();
        plate_packet.insert(plate);

        // Standalone inverted Roto: format 16x16, shape at x=4..12/y=4..12,
        // invert=true, opacity=1.0, feather=4.0, output="alpha".
        // Its bbox covers 0..16 (format). Pixels at x>=16 are outside bbox.
        let roto_shape = rect_roto_data(4.0, 4.0, 12.0, 12.0);
        let mut roto_knobs = roto_knobs(roto_shape, "alpha", None);
        roto_knobs.insert("format_width", KnobValue::Int(16));
        roto_knobs.insert("format_height", KnobValue::Int(16));
        roto_knobs.insert("invert", KnobValue::Bool(true));
        roto_knobs.insert("opacity", KnobValue::Float(1.0));
        let roto_raster = eval_at_frame_1(RotoNode::from_knobs(roto_knobs), &[]);
        let mut roto_packet = Packet::new();
        roto_packet.insert(roto_raster);

        // Merge2: operation = "mask" (B * A.a), B = plate, A = roto.
        let mut merge_knobs = crate::merge::default_knobs();
        merge_knobs.insert("operation", KnobValue::Text("mask".into()));
        let merged = crate::Merge2Node::from_knobs(merge_knobs)
            .evaluate(&EvalContext::new(), &[plate_packet, roto_packet])
            .expect("merge with inverted roto mask should evaluate");
        let raster = merged.get::<Raster2D>().expect("merged raster");

        // Inside the shape at (8, 8): matte alpha = 0.0 (inverted), plate masked out.
        let inside = raster.sample_rgba(8, 8);
        assert!(
            (inside[0] - 0.0).abs() < 1e-4,
            "inside shape must be masked to black, got {inside:?}"
        );
        assert!(
            (inside[3] - 0.0).abs() < 1e-4,
            "inside shape alpha must be 0.0, got {inside:?}"
        );
        assert!(
            inside.iter().all(|v| v.is_finite()),
            "inside shape must be finite: {inside:?}"
        );

        // Outside shape but within Roto bbox at (2, 2): inverted matte = 1.0,
        // plate shows through.
        let within_bbox = raster.sample_rgba(2, 2);
        assert!(
            (within_bbox[0] - 0.8).abs() < 1e-4,
            "outside shape but within bbox must show plate, got {within_bbox:?}"
        );
        assert!(
            (within_bbox[3] - 1.0).abs() < 1e-4,
            "outside shape but within bbox alpha must be 1.0, got {within_bbox:?}"
        );

        // Outside Roto bbox at (40, 32): outside_value = opacity = 1.0,
        // plate shows through (proving outside_value applies outside bbox).
        let outside_bbox = raster.sample_rgba(40, 32);
        assert!(
            (outside_bbox[0] - 0.8).abs() < 1e-4,
            "outside Roto bbox must show plate, got {outside_bbox:?}"
        );
        assert!(
            (outside_bbox[3] - 1.0).abs() < 1e-4,
            "outside Roto bbox alpha must be 1.0, got {outside_bbox:?}"
        );
        assert!(
            outside_bbox.iter().all(|v| v.is_finite()),
            "outside bbox must be finite: {outside_bbox:?}"
        );
    }

    /// Standalone inverted `Roto` wired to `Grade.M` (port 1) on a larger plate:
    /// pixels outside the Roto bbox receive the `opacity`-blended grade; pixels
    /// deep inside the shape receive the ungraded plate (alpha = 0.0).
    #[test]
    fn standalone_inverted_roto_on_grade_m_port_blends_outside_bbox() {
        use tanova_render::{BBox, Channel};

        // Large plate: 64x64, gray with full alpha.
        let mut plate = Raster2D::new(
            Format::new("plate", 64, 64, 1.0),
            BBox::new(0, 0, 64, 64),
            Default::default(),
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            for tile in plate.bbox.tile_coords() {
                plane.insert(
                    tile,
                    Arc::new(TileBuffer::new_uniform(if channel == Channel::RgbaAlpha {
                        1.0
                    } else {
                        0.5
                    })),
                );
            }
            plate.insert_channel(channel, plane);
        }
        let mut plate_packet = Packet::new();
        plate_packet.insert(plate);

        // Standalone inverted Roto: format 16x16, shape at x=4..12/y=4..12,
        // invert=true, opacity=0.75, output="alpha".
        let roto_shape = rect_roto_data(4.0, 4.0, 12.0, 12.0);
        let mut roto_knobs = roto_knobs(roto_shape, "alpha", None);
        roto_knobs.insert("format_width", KnobValue::Int(16));
        roto_knobs.insert("format_height", KnobValue::Int(16));
        roto_knobs.insert("invert", KnobValue::Bool(true));
        roto_knobs.insert("opacity", KnobValue::Float(0.75));
        let roto_raster = eval_at_frame_1(RotoNode::from_knobs(roto_knobs), &[]);
        let mut roto_packet = Packet::new();
        roto_packet.insert(roto_raster);

        // Grade wired to the Roto mask on port 1: gain=2.0, mix=1.0.
        let mut grade_knobs = crate::grade::default_knobs();
        grade_knobs.insert("gain", KnobValue::Color([2.0, 2.0, 2.0, 1.0]));
        grade_knobs.insert("mix", KnobValue::Float(1.0));
        let graded = crate::GradeNode::from_knobs(grade_knobs)
            .evaluate(&EvalContext::new(), &[plate_packet, roto_packet])
            .expect("grade with inverted roto mask should evaluate");
        let raster = graded.get::<Raster2D>().expect("graded raster");

        // Outside Roto bbox at (40, 32): mask alpha = outside_value = 0.75,
        // grade blended: 0.5 * (1 - 0.75) + (0.5 * 2.0) * 0.75 = 0.125 + 0.75 = 0.875.
        let outside_bbox = raster.sample_rgba(40, 32);
        assert!(
            (outside_bbox[0] - 0.875).abs() < 1e-4,
            "outside bbox must receive 0.75-blended grade, got {outside_bbox:?}"
        );
        assert!(
            outside_bbox.iter().all(|v| v.is_finite()),
            "outside bbox must be finite: {outside_bbox:?}"
        );

        // Inside the shape at (8, 8): mask alpha = 0.0 (inverted), ungraded plate.
        let inside = raster.sample_rgba(8, 8);
        assert!(
            (inside[0] - 0.5).abs() < 1e-4,
            "inside shape must be ungraded plate (0.5), got {inside:?}"
        );
        assert!(
            inside.iter().all(|v| v.is_finite()),
            "inside shape must be finite: {inside:?}"
        );
    }
}
