//! `ChromaKey`: screen-color keying cartridge.
//!
//! The optional mask on port 1 is applied after matte refinement.
//! Non-RGBA AOV planes pass through by shared tile handles.

use std::sync::Arc;

use crate::util::{
    bool_knob, color_knob, float_knob, format_color, format_float, raster_input, text_knob,
};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    PortId,
};
use tanova_render::{
    chroma_key_raster::{ChromaKeyParams, ChromaKeyView, ChromaMaskMode},
    rasterize_chroma_key,
};

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(12);
    knobs.insert("screen_color", KnobValue::Color([0.05, 0.70, 0.15, 1.0]));
    knobs.insert("screen_gain", KnobValue::Float(1.0));
    knobs.insert("screen_balance", KnobValue::Float(0.5));
    knobs.insert("clip_black", KnobValue::Float(0.0));
    knobs.insert("clip_white", KnobValue::Float(1.0));
    knobs.insert("dilate", KnobValue::Float(0.0));
    knobs.insert("softness", KnobValue::Float(0.0));
    knobs.insert("despill", KnobValue::Float(1.0));
    knobs.insert("despill_bias", KnobValue::Float(0.5));
    knobs.insert("premultiply", KnobValue::Bool(true));
    knobs.insert("view", KnobValue::Text("final".into()));
    knobs.insert("mask_mode", KnobValue::Text("cut_inside".into()));
    knobs
}

#[derive(Debug, Clone)]
pub struct ChromaKeyNode {
    knobs: KnobTable,
}

impl Default for ChromaKeyNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl ChromaKeyNode {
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

struct ChromaKeyOp {
    screen_color: [f32; 4],
    screen_gain: f32,
    screen_balance: f32,
    clip_black: f32,
    clip_white: f32,
    dilate: f32,
    softness: f32,
    despill: f32,
    despill_bias: f32,
    premultiply: bool,
    view: ChromaKeyView,
    mask_mode: ChromaMaskMode,
}

impl ChromaKeyOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        let view = match text_knob(knobs, "view", "final").as_str() {
            "status" => ChromaKeyView::Status,
            "alpha" => ChromaKeyView::Alpha,
            "despilled" => ChromaKeyView::Despilled,
            "source" => ChromaKeyView::Source,
            _ => ChromaKeyView::Final,
        };
        let mask_mode = match text_knob(knobs, "mask_mode", "cut_inside").as_str() {
            "keep_inside" => ChromaMaskMode::KeepInside,
            "holdout" => ChromaMaskMode::Holdout,
            _ => ChromaMaskMode::CutInside,
        };
        Self {
            screen_color: color_knob(knobs, "screen_color", [0.05, 0.70, 0.15, 1.0]),
            screen_gain: float_knob(knobs, "screen_gain", 1.0),
            screen_balance: float_knob(knobs, "screen_balance", 0.5),
            clip_black: float_knob(knobs, "clip_black", 0.0),
            clip_white: float_knob(knobs, "clip_white", 1.0),
            dilate: float_knob(knobs, "dilate", 0.0),
            softness: float_knob(knobs, "softness", 0.0),
            despill: float_knob(knobs, "despill", 1.0),
            despill_bias: float_knob(knobs, "despill_bias", 0.5),
            premultiply: bool_knob(knobs, "premultiply", true),
            view,
            mask_mode,
        }
    }
}

impl NodeTrait for ChromaKeyNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let mask = raster_input(inputs, 1);
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let op = ChromaKeyOp::from_knobs(knobs);

        // Source view: pass the input through unchanged.
        if op.view == ChromaKeyView::Source {
            return Ok(inputs[0].clone());
        }

        let params = ChromaKeyParams {
            screen_color: [op.screen_color[0], op.screen_color[1], op.screen_color[2]],
            screen_gain: op.screen_gain,
            screen_balance: op.screen_balance,
            clip_black: op.clip_black,
            clip_white: op.clip_white,
            dilate: op.dilate,
            softness: op.softness,
            despill: op.despill,
            despill_bias: op.despill_bias,
            premultiply: op.premultiply,
            view: op.view,
            mask_mode: op.mask_mode,
            proxy_scale: ctx.proxy_scale(),
        };

        let raster = rasterize_chroma_key(input, mask, &params, ctx.governor())?;

        Ok(crate::util::raster_packet(raster))
    }

    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let source = matches!(knobs.get("view"), Some(KnobValue::Text(view)) if view == "source");
        connected_ports
            .iter()
            .copied()
            .filter(|port| !source || *port == PortId(0))
            .map(|port| (port, ctx.clone()))
            .collect()
    }

    fn serialize_to_tcl(&self) -> String {
        let knobs = &self.knobs;
        let op = ChromaKeyOp::from_knobs(knobs);
        let (view_str, mask_str) = (
            match op.view {
                ChromaKeyView::Final => "final",
                ChromaKeyView::Status => "status",
                ChromaKeyView::Alpha => "alpha",
                ChromaKeyView::Despilled => "despilled",
                ChromaKeyView::Source => "source",
            },
            match op.mask_mode {
                ChromaMaskMode::KeepInside => "keep_inside",
                ChromaMaskMode::CutInside => "cut_inside",
                ChromaMaskMode::Holdout => "holdout",
            },
        );
        format!(
            "ChromaKey {{\n screen_color {{{}}}\n screen_gain {}\n screen_balance {}\n clip_black {}\n clip_white {}\n dilate {}\n softness {}\n despill {}\n despill_bias {}\n premultiply {}\n view {}\n mask_mode {}\n}}",
            format_color(op.screen_color),
            format_float(op.screen_gain),
            format_float(op.screen_balance),
            format_float(op.clip_black),
            format_float(op.clip_white),
            format_float(op.dilate),
            format_float(op.softness),
            format_float(op.despill),
            format_float(op.despill_bias),
            op.premultiply,
            view_str,
            mask_str,
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(ChromaKeyNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "ChromaKey",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{
        BBox, Channel, ChannelPlane, Format, Raster2D, TILE_SIZE, TileBuffer, TileCoord,
    };

    fn solid_raster(color: [f32; 4]) -> Raster2D {
        let bbox = BBox::new(0, 0, TILE_SIZE as i32, TILE_SIZE as i32);
        let mut raster =
            Raster2D::new(Format::new("tile", 256, 256, 1.0), bbox, Default::default());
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

    fn context_with_knobs() -> EvalContext {
        let mut knobs = KnobTable::with_capacity(1);
        knobs.insert("screen_color", KnobValue::Color([0.05, 0.70, 0.15, 1.0]));
        knobs.insert("screen_gain", KnobValue::Float(1.0));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);
        ctx
    }

    #[test]
    fn missing_main_input_is_reported() {
        let result = ChromaKeyNode::new().evaluate(&EvalContext::new(), &[]);
        assert!(matches!(result, Err(NodeError::MissingInput("main"))));
    }

    #[test]
    fn green_screen_produces_zero_alpha() {
        let input = solid_raster([0.05, 0.70, 0.15, 1.0]);
        let mut packet = Packet::new();
        packet.insert(input);

        let output = ChromaKeyNode::new()
            .evaluate(&context_with_knobs(), &[packet])
            .expect("chroma key should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        // Exact screen color should key to fully transparent.
        let pixel = raster.sample_rgba(128, 128);
        assert!(
            pixel[3] < 0.01,
            "alpha should be ~0 for screen color, got {pixel:?}"
        );
    }

    #[test]
    fn non_screen_color_produces_full_alpha() {
        let input = solid_raster([1.0, 0.0, 0.0, 1.0]);
        let mut packet = Packet::new();
        packet.insert(input);

        let output = ChromaKeyNode::new()
            .evaluate(&context_with_knobs(), &[packet])
            .expect("chroma key should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        // Pure red against green screen should be fully opaque.
        let pixel = raster.sample_rgba(128, 128);
        assert!(
            pixel[3] > 0.99,
            "alpha should be ~1 for non-screen color, got {pixel:?}"
        );
    }

    #[test]
    fn source_view_passes_input_through() {
        let input = solid_raster([0.25, 0.5, 0.75, 1.0]);
        let mut packet = Packet::new();
        packet.insert(input);
        packet.insert(123_u64);

        let mut knobs = KnobTable::with_capacity(1);
        knobs.insert("view", KnobValue::Text("source".into()));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);

        let output = ChromaKeyNode::new()
            .evaluate(&ctx, &[packet])
            .expect("chroma key should evaluate");
        assert_eq!(output.get::<u64>(), Some(&123));
        let raster = output.get::<Raster2D>().expect("raster");

        let pixel = raster.sample_rgba(128, 128);
        assert!((pixel[0] - 0.25).abs() < 1e-4);
        assert!((pixel[1] - 0.5).abs() < 1e-4);
        assert!((pixel[2] - 0.75).abs() < 1e-4);
        assert!((pixel[3] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn chromakey_node_preserves_non_rgba_aovs_by_arc() {
        let tile = TileCoord::new(0, 0);
        let mut input = solid_raster([0.05, 0.70, 0.15, 1.0]);
        let depth = Arc::new(TileBuffer::new_uniform(12.5));
        let crypto = Arc::new(TileBuffer::new_uniform(0.7));

        let mut depth_plane = ChannelPlane::new();
        depth_plane.insert(tile, Arc::clone(&depth));
        let mut crypto_plane = ChannelPlane::new();
        crypto_plane.insert(tile, Arc::clone(&crypto));
        input.insert_channel(Channel::DepthZ, depth_plane);
        input.insert_channel(Channel::Custom("crypto.R".into()), crypto_plane);

        let mut packet = Packet::new();
        packet.insert(input);
        let output = ChromaKeyNode::new()
            .evaluate(&context_with_knobs(), &[packet])
            .expect("chroma key should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        let output_depth = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&tile))
            .expect("DepthZ plane");
        let output_crypto = raster
            .channel(&Channel::Custom("crypto.R".into()))
            .and_then(|plane| plane.get(&tile))
            .expect("crypto.R plane");
        assert!(
            Arc::ptr_eq(output_depth, &depth),
            "DepthZ must pass through by Arc, not be copied"
        );
        assert!(
            Arc::ptr_eq(output_crypto, &crypto),
            "Custom AOV must pass through by Arc, not be copied"
        );
    }
}
