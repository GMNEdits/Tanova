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
    Channel, ChannelPlane, Format, Raster2D, RotoDocument, RotoRenderParams, TileBuffer,
    rasterize_roto_matte_motion_blur,
};

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(10);
    knobs.insert("roto_data", KnobValue::Text(String::new()));
    knobs.insert("output", KnobValue::Text("rgba".into()));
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
            let matte_plane = rasterize_roto_matte_motion_blur(
                &doc,
                &matte_params,
                op.motion_blur,
                op.shutter.clamp(0.0, 2.0),
                op.shutter_samples.clamp(1, 16) as u32,
                governor,
            )?;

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

            for tile in upstream.bbox.tile_coords() {
                let default_buf = Arc::new(TileBuffer::new_uniform(0.0));
                if op.output == "alpha" {
                    // Keep upstream RGB + AOVs, insert matte into alpha.
                    for (plane, channel) in [
                        (&mut red, Channel::RgbaRed),
                        (&mut green, Channel::RgbaGreen),
                        (&mut blue, Channel::RgbaBlue),
                    ] {
                        if let Some(buf) = upstream.channel(&channel).and_then(|p| p.get(&tile)) {
                            plane.insert(tile, Arc::clone(buf));
                        } else {
                            plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                        }
                    }
                    alpha.insert(
                        tile,
                        Arc::clone(matte_plane.get(&tile).unwrap_or(&default_buf)),
                    );
                } else {
                    // output == "rgba": share the matte tile across R,G,B,A.
                    let default_buf = Arc::new(TileBuffer::new_uniform(0.0));
                    let matte_buf = matte_plane.get(&tile).unwrap_or(&default_buf);
                    for plane in [&mut red, &mut green, &mut blue, &mut alpha] {
                        plane.insert(tile, Arc::clone(matte_buf));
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
            let bbox = format.to_bbox();
            let matte_params = RotoRenderParams {
                format: format.clone(),
                bbox,
                frame: ctx.time().unwrap_or(1.0),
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

            if op.output == "alpha" {
                // Uniform 0.0 for RGB, matte for alpha.
                let mut red = ChannelPlane::new();
                let mut green = ChannelPlane::new();
                let mut blue = ChannelPlane::new();
                let mut alpha = ChannelPlane::new();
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
        format!(
            "Roto {{\n inputs 0\n roto_data {{{}}}\n output {}\n feather {}\n opacity {}\n invert {}\n format_width {}\n format_height {}\n{motion}}}",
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
}
