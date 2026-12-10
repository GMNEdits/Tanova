//! `NoOp`: a labelled single-input passthrough used to mark pipeline stages
//! without changing a single pixel. It hands the upstream packet straight back
//! so every channel, AOV, and GPU tile `Arc` is shared rather than copied.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};

/// Default knob values for a fresh [`NoOpNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(1);
    knobs.insert("label", KnobValue::Text(String::new()));
    knobs
}

/// A 1-in/1-out named marker: its `evaluate` is a pure zero-copy passthrough of
/// `PortId(0)`.
#[derive(Debug, Clone)]
pub struct NoOpNode {
    knobs: KnobTable,
}

impl Default for NoOpNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl NoOpNode {
    /// Creates a marker with default knobs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a marker over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    /// Borrows the marker's knobs.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }

    /// The marker's optional label, defaulting to empty.
    pub fn label(&self) -> &str {
        match self.knobs.get("label") {
            Some(KnobValue::Text(value)) => value,
            _ => "",
        }
    }
}

impl NodeTrait for NoOpNode {
    fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        // Pure passthrough: cloning the packet keeps every `Arc` tile shared,
        // so RGBA and arbitrary AOVs are never copied.
        Ok(inputs.first().cloned().unwrap_or_default())
    }

    fn serialize_to_tcl(&self) -> String {
        format!("NoOp {{\n label \"{}\"\n}}", escape_tcl_text(self.label()))
    }
}

/// Escapes text for a double-quoted TCL string.
fn escape_tcl_text(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(character),
        }
    }
    escaped
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(NoOpNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "NoOp",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use tanova_render::{
        BBox, Channel, ChannelPlane, EdgeMode, Format, Raster2D, TileBuffer, TileCoord,
    };

    use super::*;

    fn raster_with_rgba_and_depth() -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new("test", 8, 8, 1.0),
            BBox::new(0, 0, 8, 8),
            EdgeMode::BlackOutside,
        );
        for (channel, value) in [
            (Channel::RgbaRed, 0.25),
            (Channel::RgbaGreen, 0.5),
            (Channel::RgbaBlue, 0.75),
            (Channel::RgbaAlpha, 1.0),
            (Channel::DepthZ, 2.5),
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

    #[test]
    fn noop_defaults_to_an_empty_label() {
        assert_eq!(NoOpNode::new().label(), "");
    }

    #[test]
    fn noop_passthrough_shares_rgba_and_depth_tiles_by_arc() {
        let input = raster_with_rgba_and_depth();
        let depth_tile = input
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .cloned()
            .expect("depth tile");
        let red_tile = input
            .channel(&Channel::RgbaRed)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .cloned()
            .expect("red tile");

        let mut packet = Packet::new();
        packet.insert(input);
        let output = NoOpNode::new()
            .evaluate(&EvalContext::new(), &[packet])
            .expect("noop should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        let output_depth = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("output depth tile");
        let output_red = raster
            .channel(&Channel::RgbaRed)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("output red tile");
        assert!(Arc::ptr_eq(&depth_tile, output_depth));
        assert!(Arc::ptr_eq(&red_tile, output_red));
        assert_eq!(raster.sample(&Channel::DepthZ, 0, 0), 2.5);
    }

    #[test]
    fn noop_with_no_inputs_returns_default_packet() {
        let output = NoOpNode::new()
            .evaluate(&EvalContext::new(), &[])
            .expect("noop should evaluate");
        assert!(output.is_empty());
    }

    #[test]
    fn noop_serializes_and_escapes_the_label() {
        let text = NoOpNode::new().serialize_to_tcl();
        assert_eq!(text, "NoOp {\n label \"\"\n}");

        let mut knobs = default_knobs();
        knobs.insert("label", KnobValue::Text("Plate \"In\"\\A".to_string()));
        let text = NoOpNode::from_knobs(knobs).serialize_to_tcl();
        assert!(text.contains("label \"Plate \\\"In\\\"\\\\A\""), "{text}");
    }
}
