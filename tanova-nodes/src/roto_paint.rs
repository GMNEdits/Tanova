//! `RotoPaint` cartridge: rasterizes a pure-Rust paint stroke document over an
//! optional background (Milestone 58.1).
//!
//! Inputs: 2 optional ports (`PortId(0)` = `bg`, `PortId(1)` = `bg2`). When
//! `bg` is wired, the painted result uses its format and bbox; when standalone
//! the node creates a transparent format-sized canvas matching `Roto`.

use std::sync::Arc;

use crate::util::{
    color_knob, float_knob, format_color, format_float, int_knob, raster_input, raster_packet,
    text_knob,
};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    PortId,
};
use tanova_render::{
    Channel, ChannelPlane, Format, PaintDocument, Raster2D, TileBuffer, rasterize_paint_document,
};

/// Default knob values for a fresh [`RotoPaintNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(14);
    knobs.insert("paint_data", KnobValue::Text(String::new()));
    knobs.insert("tool", KnobValue::Text("brush".into()));
    knobs.insert("brush_color", KnobValue::Color([1.0, 1.0, 1.0, 1.0]));
    knobs.insert("brush_size", KnobValue::Float(24.0));
    knobs.insert("brush_hardness", KnobValue::Float(0.5));
    knobs.insert("brush_opacity", KnobValue::Float(1.0));
    knobs.insert("brush_spacing", KnobValue::Float(0.25));
    knobs.insert("clone_offset", KnobValue::Color([0.0, 0.0, 0.0, 0.0]));
    knobs.insert("lifetime", KnobValue::Text("single".into()));
    knobs.insert("lifetime_start", KnobValue::Int(1));
    knobs.insert("lifetime_end", KnobValue::Int(100));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs.insert("format_width", KnobValue::Int(1920));
    knobs.insert("format_height", KnobValue::Int(1080));
    knobs
}

/// A paint document rasterizer with two optional upstream inputs.
#[derive(Debug, Clone)]
pub struct RotoPaintNode {
    knobs: KnobTable,
}

impl Default for RotoPaintNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl RotoPaintNode {
    /// Creates a node with default knobs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a node over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    /// Borrows the node's knob table.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}

struct RotoPaintOp {
    paint_data: String,
    tool: String,
    brush_color: [f32; 4],
    brush_size: f32,
    brush_hardness: f32,
    brush_opacity: f32,
    brush_spacing: f32,
    clone_offset: [f32; 4],
    lifetime: String,
    lifetime_start: i64,
    lifetime_end: i64,
    mix: f32,
    format_width: i64,
    format_height: i64,
}

impl RotoPaintOp {
    fn from_knobs(knobs: &KnobTable) -> Self {
        Self {
            paint_data: text_knob(knobs, "paint_data", ""),
            tool: text_knob(knobs, "tool", "brush"),
            brush_color: color_knob(knobs, "brush_color", [1.0, 1.0, 1.0, 1.0]),
            brush_size: float_knob(knobs, "brush_size", 24.0),
            brush_hardness: float_knob(knobs, "brush_hardness", 0.5),
            brush_opacity: float_knob(knobs, "brush_opacity", 1.0),
            brush_spacing: float_knob(knobs, "brush_spacing", 0.25),
            clone_offset: color_knob(knobs, "clone_offset", [0.0, 0.0, 0.0, 0.0]),
            lifetime: text_knob(knobs, "lifetime", "single"),
            lifetime_start: int_knob(knobs, "lifetime_start", 1),
            lifetime_end: int_knob(knobs, "lifetime_end", 100),
            mix: float_knob(knobs, "mix", 1.0),
            format_width: int_knob(knobs, "format_width", 1920),
            format_height: int_knob(knobs, "format_height", 1080),
        }
    }

    /// Resolves standalone output dimensions, deferring to the project format
    /// when the live knob table is absent and the extents are untouched.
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

/// Builds a zero-dense transparent RGBA canvas covering `format`.
fn transparent_canvas(format: Format) -> Raster2D {
    let bbox = format.to_bbox();
    let mut raster = Raster2D::new(format, bbox, Default::default());
    for channel in [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ] {
        let mut plane = ChannelPlane::new();
        for tile in bbox.tile_coords() {
            plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
        }
        raster.insert_channel(channel, plane);
    }
    raster
}

/// Escapes text for a double-quoted TCL string.
fn escape_quoted(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            '\r' => escaped.push_str("\\r"),
            other if other.is_control() => escaped.push('?'),
            other => escaped.push(other),
        }
    }
    escaped
}

impl NodeTrait for RotoPaintNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let op = RotoPaintOp::from_knobs(knobs);
        let doc = PaintDocument::decode(&op.paint_data);
        let frame = ctx.time().unwrap_or(1.0).round() as i64;
        if doc.has_active_clone_at(frame) && op.mix > 0.0 {
            crate::blur::spatial_input_contexts(ctx, connected_ports, None)
        } else {
            connected_ports
                .iter()
                .map(|&port| (port, ctx.clone()))
                .collect()
        }
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let op = RotoPaintOp::from_knobs(knobs);
        let doc = PaintDocument::decode(&op.paint_data);
        let frame = ctx.time().unwrap_or(1.0).round() as i64;
        let scale = ctx.proxy_scale();
        let reveal_source = raster_input(inputs, 1);

        if let Some(base) = raster_input(inputs, 0) {
            let has_active_strokes = doc.active_strokes_at(frame).next().is_some();
            if op.mix <= 0.0 || !has_active_strokes {
                return Ok(inputs[0].clone());
            }
            let output = rasterize_paint_document(
                base,
                reveal_source,
                &doc,
                frame,
                scale,
                op.mix,
                ctx.governor(),
            )?;
            return Ok(raster_packet(output));
        }

        let (width, height) = op.dimensions(ctx);
        let format = Format::new("RotoPaint", width, height, 1.0).scaled(scale);
        let base = transparent_canvas(format);
        let output = rasterize_paint_document(
            &base,
            reveal_source,
            &doc,
            frame,
            scale,
            op.mix,
            ctx.governor(),
        )?;
        Ok(raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = RotoPaintOp::from_knobs(&self.knobs);
        format!(
            "RotoPaint {{\n inputs 0\n paint_data \"{}\"\n tool \"{}\"\n brush_color {{{}}}\n brush_size {}\n brush_hardness {}\n brush_opacity {}\n brush_spacing {}\n clone_offset {{{}}}\n lifetime \"{}\"\n lifetime_start {}\n lifetime_end {}\n mix {}\n format_width {}\n format_height {}\n}}",
            escape_quoted(&op.paint_data),
            escape_quoted(&op.tool),
            format_color(op.brush_color),
            format_float(op.brush_size),
            format_float(op.brush_hardness),
            format_float(op.brush_opacity),
            format_float(op.brush_spacing),
            format_color(op.clone_offset),
            escape_quoted(&op.lifetime),
            op.lifetime_start,
            op.lifetime_end,
            format_float(op.mix),
            op.format_width,
            op.format_height,
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "RotoPaint",
        default_knobs,
        factory: || Arc::new(RotoPaintNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{PaintLifetimeMode, PaintStroke, PaintTool, StrokeLifetime, TileCoord};

    fn uniform_plate(width: u32, height: u32, rgba: [f32; 4]) -> Raster2D {
        let format = Format::new("plate", width, height, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, Default::default());
        for (channel, value) in [
            (Channel::RgbaRed, rgba[0]),
            (Channel::RgbaGreen, rgba[1]),
            (Channel::RgbaBlue, rgba[2]),
            (Channel::RgbaAlpha, rgba[3]),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            raster.insert_channel(channel, plane);
        }
        raster
    }

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn brush_doc(points: Vec<[f32; 2]>, frame: i64) -> String {
        PaintDocument {
            strokes: vec![PaintStroke {
                id: 1,
                tool: PaintTool::Brush,
                visible: true,
                lifetime: StrokeLifetime::SingleFrame(frame),
                points,
                color: [1.0, 0.25, 0.5, 1.0],
                size: 12.0,
                hardness: 1.0,
                opacity: 1.0,
                spacing: 0.25,
                clone_offset: [0.0, 0.0],
            }],
        }
        .encode()
    }

    fn context_with_time_and_knobs(knobs: KnobTable, time: f64) -> EvalContext {
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::Time(time));
        ctx.insert(knobs);
        ctx
    }

    fn eval(node: &RotoPaintNode, knobs: KnobTable, frame: f64, inputs: &[Packet]) -> Packet {
        let ctx = context_with_time_and_knobs(knobs, frame);
        node.evaluate(&ctx, inputs).expect("roto paint evaluates")
    }

    #[test]
    fn default_knobs_match_milestone_contract() {
        assert_eq!(PaintTool::from_name("brush"), Some(PaintTool::Brush));
        assert_eq!(
            PaintLifetimeMode::from_name("single"),
            Some(PaintLifetimeMode::SingleFrame)
        );
        let knobs = default_knobs();
        assert_eq!(knobs.len(), 14);
        assert_eq!(
            knobs.get("paint_data"),
            Some(&KnobValue::Text(String::new()))
        );
        assert_eq!(knobs.get("tool"), Some(&KnobValue::Text("brush".into())));
        assert_eq!(
            knobs.get("brush_color"),
            Some(&KnobValue::Color([1.0, 1.0, 1.0, 1.0]))
        );
        assert_eq!(knobs.get("brush_size"), Some(&KnobValue::Float(24.0)));
        assert_eq!(knobs.get("brush_hardness"), Some(&KnobValue::Float(0.5)));
        assert_eq!(knobs.get("brush_opacity"), Some(&KnobValue::Float(1.0)));
        assert_eq!(knobs.get("brush_spacing"), Some(&KnobValue::Float(0.25)));
        assert_eq!(
            knobs.get("clone_offset"),
            Some(&KnobValue::Color([0.0, 0.0, 0.0, 0.0]))
        );
        assert_eq!(
            knobs.get("lifetime"),
            Some(&KnobValue::Text("single".into()))
        );
        assert_eq!(knobs.get("lifetime_start"), Some(&KnobValue::Int(1)));
        assert_eq!(knobs.get("lifetime_end"), Some(&KnobValue::Int(100)));
        assert_eq!(knobs.get("mix"), Some(&KnobValue::Float(1.0)));
        assert_eq!(knobs.get("format_width"), Some(&KnobValue::Int(1920)));
        assert_eq!(knobs.get("format_height"), Some(&KnobValue::Int(1080)));
    }

    #[test]
    fn wired_inactive_or_zero_mix_returns_input_packet_zero_copy() {
        let node = RotoPaintNode::new();
        let base = uniform_plate(32, 32, [0.2, 0.4, 0.6, 1.0]);
        let base_red = Arc::clone(
            base.channel(&Channel::RgbaRed)
                .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
                .expect("base red tile"),
        );
        let input = packet(base);

        let mut empty_knobs = default_knobs();
        empty_knobs.insert("paint_data", KnobValue::Text(String::new()));
        let output = eval(&node, empty_knobs, 1.0, std::slice::from_ref(&input));
        let raster = output.get::<Raster2D>().expect("empty output raster");
        assert!(Arc::ptr_eq(
            &base_red,
            raster
                .channel(&Channel::RgbaRed)
                .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
                .expect("output red tile")
        ));

        let mut inactive_knobs = default_knobs();
        inactive_knobs.insert(
            "paint_data",
            KnobValue::Text(brush_doc(vec![[8.0, 8.0]], 5)),
        );
        let output = eval(
            &node,
            inactive_knobs.clone(),
            4.0,
            std::slice::from_ref(&input),
        );
        let raster = output.get::<Raster2D>().expect("inactive output raster");
        assert_eq!(raster.sample_rgba(8, 8), [0.2, 0.4, 0.6, 1.0]);
        assert!(Arc::ptr_eq(
            &base_red,
            raster
                .channel(&Channel::RgbaRed)
                .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
                .expect("output red tile")
        ));

        let active_on_5 = eval(&node, inactive_knobs, 5.0, std::slice::from_ref(&input));
        let raster = active_on_5.get::<Raster2D>().expect("active output raster");
        assert_eq!(raster.sample_rgba(8, 8), [1.0, 0.25, 0.5, 1.0]);

        let mut zero_mix = default_knobs();
        zero_mix.insert(
            "paint_data",
            KnobValue::Text(brush_doc(vec![[8.0, 8.0]], 5)),
        );
        zero_mix.insert("mix", KnobValue::Float(0.0));
        let output = eval(&node, zero_mix, 5.0, std::slice::from_ref(&input));
        let raster = output.get::<Raster2D>().expect("zero mix raster");
        assert_eq!(raster.sample_rgba(8, 8), [0.2, 0.4, 0.6, 1.0]);
        assert!(Arc::ptr_eq(
            &base_red,
            raster
                .channel(&Channel::RgbaRed)
                .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
                .expect("output red tile")
        ));
    }

    #[test]
    fn standalone_creates_format_sized_transparent_canvas_and_paints_brush() {
        let node = RotoPaintNode::new();
        let mut knobs = default_knobs();
        knobs.insert("format_width", KnobValue::Int(64));
        knobs.insert("format_height", KnobValue::Int(48));
        knobs.insert(
            "paint_data",
            KnobValue::Text(brush_doc(vec![[20.0, 16.0]], 5)),
        );
        let output = eval(&node, knobs.clone(), 5.0, &[]);
        let raster = output.get::<Raster2D>().expect("standalone raster");
        assert_eq!(raster.format.width, 64);
        assert_eq!(raster.format.height, 48);
        assert_eq!(raster.bbox, raster.format.to_bbox());
        assert_eq!(raster.sample_rgba(20, 16), [1.0, 0.25, 0.5, 1.0]);
        assert_eq!(raster.sample_rgba(0, 0), [0.0, 0.0, 0.0, 0.0]);

        let mut empty = default_knobs();
        empty.insert("format_width", KnobValue::Int(32));
        empty.insert("format_height", KnobValue::Int(24));
        let transparent = eval(&node, empty, 1.0, &[]);
        let raster = transparent.get::<Raster2D>().expect("transparent raster");
        assert_eq!(raster.format.width, 32);
        assert_eq!(raster.format.height, 24);
        assert_eq!(raster.sample_rgba(16, 12), [0.0, 0.0, 0.0, 0.0]);

        let mut project_ctx = EvalContext::new();
        project_ctx.insert(tanova_kernel::ProjectFormat::new(80, 40));
        let packet = node.evaluate(&project_ctx, &[]).expect("project format");
        let raster = packet.get::<Raster2D>().expect("project raster");
        assert_eq!(raster.format.width, 80);
        assert_eq!(raster.format.height, 40);

        let mut proxy_ctx = EvalContext::new();
        proxy_ctx.insert(tanova_kernel::Time(5.0));
        proxy_ctx.insert(tanova_kernel::ProxyScale(0.5));
        proxy_ctx.insert(knobs);
        let packet = node.evaluate(&proxy_ctx, &[]).expect("proxy raster");
        let raster = packet.get::<Raster2D>().expect("proxy raster");
        assert_eq!(raster.format.width, 32);
        assert_eq!(raster.format.height, 24);
        assert_eq!(raster.sample_rgba(10, 8), [1.0, 0.25, 0.5, 1.0]);
    }

    #[test]
    fn two_input_reveal_uses_bg2_and_keeps_depth_zero_copy() {
        let node = RotoPaintNode::new();
        let mut background = uniform_plate(32, 32, [0.1, 0.2, 0.3, 1.0]);
        let depth_tile = Arc::new(TileBuffer::new_uniform(7.5));
        let mut depth = ChannelPlane::new();
        depth.insert(TileCoord::new(0, 0), Arc::clone(&depth_tile));
        background.insert_channel(Channel::DepthZ, depth);
        let bg2 = uniform_plate(32, 32, [0.8, 0.6, 0.4, 1.0]);

        let doc = PaintDocument {
            strokes: vec![PaintStroke {
                id: 1,
                tool: PaintTool::Brush,
                visible: true,
                lifetime: StrokeLifetime::AllFrames,
                points: vec![[10.0, 10.0]],
                color: [0.0, 0.0, 1.0, 1.0],
                size: 8.0,
                hardness: 1.0,
                opacity: 1.0,
                spacing: 0.25,
                clone_offset: [0.0, 0.0],
            }],
        };
        let mut reveal_doc = doc.clone();
        let reveal = PaintStroke {
            id: 2,
            tool: PaintTool::Reveal,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[20.0, 20.0]],
            size: 8.0,
            hardness: 1.0,
            ..PaintStroke::default()
        };
        reveal_doc.strokes.push(reveal);

        let mut knobs = default_knobs();
        knobs.insert("paint_data", KnobValue::Text(reveal_doc.encode()));
        let output = eval(&node, knobs, 1.0, &[packet(background), packet(bg2)]);
        let raster = output.get::<Raster2D>().expect("two-input raster");
        assert_eq!(raster.sample_rgba(20, 20), [0.8, 0.6, 0.4, 1.0]);
        assert_eq!(raster.sample_rgba(10, 10), [0.0, 0.0, 1.0, 1.0]);
        let output_depth = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("output depth tile");
        assert!(Arc::ptr_eq(&depth_tile, output_depth));
        assert_eq!(raster.sample(&Channel::DepthZ, 0, 0), 7.5);
    }

    #[test]
    fn mix_half_blends_painted_result_with_background() {
        let node = RotoPaintNode::new();
        let base = uniform_plate(32, 32, [0.4, 0.4, 0.4, 1.0]);
        let mut knobs = default_knobs();
        knobs.insert(
            "paint_data",
            KnobValue::Text(brush_doc(vec![[8.0, 8.0]], 1)),
        );
        knobs.insert("mix", KnobValue::Float(0.5));
        let output = eval(&node, knobs, 1.0, &[packet(base)]);
        let raster = output.get::<Raster2D>().expect("mixed raster");
        let pixel = raster.sample_rgba(8, 8);
        for (actual, expected) in pixel.iter().zip([0.7, 0.325, 0.45, 1.0]) {
            assert!(
                (actual - expected).abs() < 1e-5,
                "mix half pixel: {pixel:?}"
            );
        }
    }

    #[test]
    fn clone_strokes_request_spatial_input_contexts_and_strip_roi() {
        let node = RotoPaintNode::new();
        let clone_doc = PaintDocument {
            strokes: vec![PaintStroke {
                id: 1,
                tool: PaintTool::Clone,
                visible: true,
                lifetime: StrokeLifetime::SingleFrame(3),
                points: vec![[4.0, 4.0]],
                color: [0.0; 4],
                size: 4.0,
                hardness: 1.0,
                opacity: 1.0,
                spacing: 0.25,
                clone_offset: [-2.0, 0.0],
            }],
        };
        let mut knobs = default_knobs();
        knobs.insert("paint_data", KnobValue::Text(clone_doc.encode()));
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::Time(3.0));
        ctx.insert(knobs.clone());
        ctx.insert(tanova_kernel::ClipOutputToFormat);
        ctx.insert(tanova_kernel::ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 8,
            max_y: 8,
            format_height: 32,
        });
        let upstream = node.upstream_inputs(&ctx, &[PortId(0), PortId(1)]);
        assert_eq!(upstream.len(), 2);
        for (port, upstream_ctx) in upstream {
            assert!(port == PortId(0) || port == PortId(1));
            assert!(
                !upstream_ctx.clip_output_to_format(),
                "clone upstream must drop output clip"
            );
            assert!(upstream_ctx.viewport_roi().is_none());
        }

        let brush_knobs = default_knobs();
        let mut brush_ctx = context_with_time_and_knobs(brush_knobs, 3.0);
        brush_ctx.insert(tanova_kernel::ClipOutputToFormat);
        let forwarded = node.upstream_inputs(&brush_ctx, &[PortId(0)]);
        assert_eq!(forwarded.len(), 1);
        assert!(forwarded[0].1.clip_output_to_format());
    }

    #[test]
    fn serialize_to_tcl_emits_valid_roto_paint_block_with_non_defaults() {
        let default_node = RotoPaintNode::new();
        let text = default_node.serialize_to_tcl();
        assert!(text.starts_with("RotoPaint {"));
        assert!(text.contains(" inputs 0\n"));
        assert!(text.contains(" paint_data \"\"\n"));
        assert!(text.contains(" tool \"brush\"\n"));
        assert!(text.contains(" brush_color {1 1 1 1}\n"));
        assert!(text.contains(" lifetime_start 1\n"));
        assert!(text.contains(" lifetime_end 100\n"));
        assert!(text.ends_with('}'));

        let mut knobs = default_knobs();
        knobs.insert(
            "paint_data",
            KnobValue::Text(brush_doc(vec![[5.0, 6.0]], 2)),
        );
        knobs.insert("tool", KnobValue::Text("eraser".into()));
        knobs.insert("brush_color", KnobValue::Color([0.1, 0.2, 0.3, 0.4]));
        knobs.insert("brush_size", KnobValue::Float(48.5));
        knobs.insert("brush_hardness", KnobValue::Float(0.25));
        knobs.insert("brush_opacity", KnobValue::Float(0.5));
        knobs.insert("brush_spacing", KnobValue::Float(0.75));
        knobs.insert("clone_offset", KnobValue::Color([2.0, 3.0, 0.0, 0.0]));
        knobs.insert("lifetime", KnobValue::Text("range".into()));
        knobs.insert("lifetime_start", KnobValue::Int(5));
        knobs.insert("lifetime_end", KnobValue::Int(9));
        knobs.insert("mix", KnobValue::Float(0.25));
        knobs.insert("format_width", KnobValue::Int(640));
        knobs.insert("format_height", KnobValue::Int(480));
        let authored = RotoPaintNode::from_knobs(knobs).serialize_to_tcl();
        assert!(authored.contains(" tool \"eraser\"\n"));
        assert!(authored.contains(" brush_color {0.1 0.2 0.3 0.4}\n"));
        assert!(authored.contains(" brush_size 48.5\n"));
        assert!(authored.contains(" brush_hardness 0.25\n"));
        assert!(authored.contains(" brush_opacity 0.5\n"));
        assert!(authored.contains(" brush_spacing 0.75\n"));
        assert!(authored.contains(" clone_offset {2 3 0 0}\n"));
        assert!(authored.contains(" lifetime \"range\"\n"));
        assert!(authored.contains(" lifetime_start 5\n"));
        assert!(authored.contains(" lifetime_end 9\n"));
        assert!(authored.contains(" mix 0.25\n"));
        assert!(authored.contains(" format_width 640\n"));
        assert!(authored.contains(" format_height 480\n"));
        assert!(authored.contains("paint_data \"p1|1:b:1:s2:"));
    }
}
