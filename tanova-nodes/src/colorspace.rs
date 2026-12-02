//! Maskable color-space conversion.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::{ColorSpace, Raster2D, colorspace_raster};

use crate::util::{float_knob, format_float, raster_input, text_knob};

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(3);
    for name in ["in_space", "out_space"] {
        knobs.insert(name, KnobValue::Text("Linear".into()));
    }
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

pub(crate) fn parse_space(knobs: &KnobTable, name: &str) -> Result<ColorSpace, NodeError> {
    let value = text_knob(knobs, name, "Linear");
    ColorSpace::from_name(&value).ok_or_else(|| NodeError::InvalidKnob {
        knob: name.into(),
        reason: format!("Unknown color space: {value}"),
    })
}

pub(crate) fn escape_path(path: &str) -> String {
    path.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
        .replace('\t', "\\t")
}

pub(crate) fn serialize_media_space(knobs: &KnobTable) -> String {
    let value = text_knob(knobs, "colorspace", "Linear");
    match ColorSpace::from_name(&value) {
        Some(ColorSpace::Linear) => String::new(),
        _ => format!("\n colorspace \"{}\"", escape_path(&value)),
    }
}

#[derive(Debug, Clone)]
pub struct ColorspaceNode {
    knobs: KnobTable,
}

impl Default for ColorspaceNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl ColorspaceNode {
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

impl NodeTrait for ColorspaceNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let mask = raster_input(inputs, 1);
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let from = parse_space(knobs, "in_space")?;
        let to = parse_space(knobs, "out_space")?;
        let mix = float_knob(knobs, "mix", 1.0);
        let result: Raster2D = colorspace_raster(input, mask, from, to, mix, ctx.governor())?;
        let mut packet = Packet::new();
        packet.insert(result);
        Ok(packet)
    }

    fn serialize_to_tcl(&self) -> String {
        format!(
            "Colorspace {{\n in_space \"{}\"\n out_space \"{}\"\n mix {}\n}}",
            escape_path(&text_knob(&self.knobs, "in_space", "Linear")),
            escape_path(&text_knob(&self.knobs, "out_space", "Linear")),
            format_float(float_knob(&self.knobs, "mix", 1.0))
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(ColorspaceNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor { kind: "Colorspace", default_knobs, factory }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConstantNode;

    #[test]
    fn colorspace_node_round_trips_linear_to_logc3_and_back_with_tcl_serialization() {
        let ctx = EvalContext::new();
        let mut constant = crate::constant::default_knobs();
        constant.insert("format_width", KnobValue::Int(8));
        constant.insert("format_height", KnobValue::Int(8));
        constant.insert("color", KnobValue::Color([0.18, 0.4, 0.8, 1.0]));
        let source = ConstantNode::from_knobs(constant)
            .evaluate(&ctx, &[])
            .expect("constant");
        let mut encoding = default_knobs();
        encoding.insert("out_space", KnobValue::Text("LogC3".into()));
        let encoder = ColorspaceNode::from_knobs(encoding);
        assert_eq!(
            encoder.serialize_to_tcl(),
            "Colorspace {\n in_space \"Linear\"\n out_space \"LogC3\"\n mix 1.0\n}"
        );
        let encoded = encoder
            .evaluate(&ctx, std::slice::from_ref(&source))
            .expect("encode");
        let mut decoding = default_knobs();
        decoding.insert("in_space", KnobValue::Text("LogC3".into()));
        let actual = ColorspaceNode::from_knobs(decoding)
            .evaluate(&ctx, &[encoded])
            .expect("decode");
        let original = source
            .get::<Raster2D>()
            .expect("source raster")
            .sample_rgba(0, 0);
        assert!((original[0] - 0.18).abs() < 1e-6);
        for (a, b) in actual
            .get::<Raster2D>()
            .expect("result")
            .sample_rgba(0, 0)
            .into_iter()
            .zip(original)
        {
            assert!((a - b).abs() < 1e-4);
        }
    }
}
