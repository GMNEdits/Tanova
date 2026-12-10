//! EdgeBlur cartridge for the shared matte render engine.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    PortId, ProxyScale,
};
use tanova_render::matte_ops::{EdgeBlurChannels, EdgeBlurParams, edge_blur_raster};

use crate::blur::spatial_input_contexts;
use crate::util::{float_knob, format_float, raster_input, raster_packet, text_knob};

const DEFAULT_SIZE: f32 = 3.0;
const DEFAULT_EDGE_WIDTH: f32 = 2.0;
const DEFAULT_EDGE_MULT: f32 = 1.0;
const DEFAULT_CHANNELS: &str = "rgba";
const DEFAULT_MIX: f32 = 1.0;

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(5);
    knobs.insert("size", KnobValue::Float(DEFAULT_SIZE as f64));
    knobs.insert("edge_width", KnobValue::Float(DEFAULT_EDGE_WIDTH as f64));
    knobs.insert("edge_mult", KnobValue::Float(DEFAULT_EDGE_MULT as f64));
    knobs.insert("channels", KnobValue::Text(DEFAULT_CHANNELS.into()));
    knobs.insert("mix", KnobValue::Float(DEFAULT_MIX as f64));
    knobs
}

#[derive(Debug, Clone)]
pub struct EdgeBlurNode {
    knobs: KnobTable,
}

impl Default for EdgeBlurNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl EdgeBlurNode {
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

impl NodeTrait for EdgeBlurNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let size = float_knob(knobs, "size", DEFAULT_SIZE);
        let width = float_knob(knobs, "edge_width", DEFAULT_EDGE_WIDTH);
        let size = if size.is_finite() {
            size.clamp(0.0, 100.0)
        } else {
            0.0
        };
        let width = if width.is_finite() {
            width.clamp(0.0, 50.0)
        } else {
            0.0
        };
        let radius = size.max(width);
        let scale = ctx.proxy_scale();
        let apron = (radius * scale).ceil() as i32;
        // The filter samples across the viewport edge. The mask is a
        // pointwise blend and only needs the original viewport.
        let mut inputs = spatial_input_contexts(ctx, connected_ports, Some((apron, apron)));
        for (port, context) in &mut inputs {
            if *port != PortId(0) {
                *context = ctx.clone();
            }
        }
        inputs
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("in"))?;
        let mask = raster_input(inputs, 1);
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let channels_name = text_knob(knobs, "channels", DEFAULT_CHANNELS);
        let channels =
            EdgeBlurChannels::from_name(&channels_name).ok_or_else(|| NodeError::InvalidKnob {
                knob: "channels".into(),
                reason: format!("unknown channel selection {channels_name:?}"),
            })?;
        let params = EdgeBlurParams {
            edge_width: float_knob(knobs, "edge_width", DEFAULT_EDGE_WIDTH),
            edge_mult: float_knob(knobs, "edge_mult", DEFAULT_EDGE_MULT),
            channels,
            size: float_knob(knobs, "size", DEFAULT_SIZE),
            mix: float_knob(knobs, "mix", DEFAULT_MIX),
            proxy_scale: ProxyScale(ctx.proxy_scale()),
        };
        edge_blur_raster(input, mask, &params, ctx.governor()).map(raster_packet)
    }

    fn serialize_to_tcl(&self) -> String {
        format!(
            "EdgeBlur {{\n size {}\n edge_width {}\n edge_mult {}\n channels \"{}\"\n mix {}\n}}",
            format_float(float_knob(&self.knobs, "size", DEFAULT_SIZE)),
            format_float(float_knob(&self.knobs, "edge_width", DEFAULT_EDGE_WIDTH)),
            format_float(float_knob(&self.knobs, "edge_mult", DEFAULT_EDGE_MULT)),
            text_knob(&self.knobs, "channels", DEFAULT_CHANNELS).escape_default(),
            format_float(float_knob(&self.knobs, "mix", DEFAULT_MIX)),
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(EdgeBlurNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "EdgeBlur",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::erode::tests::{alpha, mask, plate, tile};
    use tanova_render::{Channel, Raster2D};

    #[test]
    fn require_main_input_validate_channels_and_serialize() {
        let ctx = EvalContext::new();
        assert!(matches!(
            EdgeBlurNode::new().evaluate(&ctx, &[]),
            Err(NodeError::MissingInput("in"))
        ));
        let mut knobs = default_knobs();
        knobs.insert("channels", KnobValue::Text("invalid".into()));
        assert!(matches!(
            EdgeBlurNode::from_knobs(knobs.clone()).evaluate(&ctx, &[plate()]),
            Err(NodeError::InvalidKnob { knob, .. }) if knob == "channels"
        ));
        knobs.insert("channels", KnobValue::Text("rgb".into()));
        knobs.insert("size", KnobValue::Float(4.5));
        knobs.insert("edge_width", KnobValue::Float(1.5));
        knobs.insert("edge_mult", KnobValue::Float(0.5));
        knobs.insert("mix", KnobValue::Float(0.25));
        assert_eq!(
            EdgeBlurNode::from_knobs(knobs).serialize_to_tcl(),
            "EdgeBlur {\n size 4.5\n edge_width 1.5\n edge_mult 0.5\n channels \"rgb\"\n mix 0.25\n}"
        );
    }

    #[test]
    fn edge_blur_softens_only_edges_with_proxy_mask_and_shared_channels() {
        let input = plate();
        let ctx = EvalContext::new();
        let node = EdgeBlurNode::new();
        let output = node
            .evaluate(&ctx, std::slice::from_ref(&input))
            .expect("blur");
        assert!((0.0..1.0).contains(&alpha(&output, 8)) && alpha(&output, 8) > 0.0);
        let original = input.get::<Raster2D>().expect("raster");
        let filtered = output.get::<Raster2D>().expect("raster");
        assert_ne!(original.sample_rgba(8, 4)[0], filtered.sample_rgba(8, 4)[0]);
        assert_eq!(original.sample_rgba(12, 4), filtered.sample_rgba(12, 4));
        assert!(Arc::ptr_eq(
            tile(&input, Channel::DepthZ),
            tile(&output, Channel::DepthZ)
        ));

        let mut proxy = EvalContext::new();
        proxy.insert(ProxyScale(0.5));
        let half = node
            .evaluate(&proxy, std::slice::from_ref(&input))
            .expect("proxy");
        assert!(alpha(&output, 6) > 0.0);
        assert_eq!(alpha(&half, 6), 0.0);

        let mut knobs = default_knobs();
        knobs.insert("mix", KnobValue::Float(0.5));
        let masked = EdgeBlurNode::from_knobs(knobs.clone())
            .evaluate(&ctx, &[input.clone(), mask()])
            .expect("masked blur");
        assert_eq!(alpha(&masked, 7), alpha(&output, 7) * 0.25);
        assert_eq!(alpha(&masked, 8), 1.0);

        knobs.insert("channels", KnobValue::Text("rgb".into()));
        let rgb = EdgeBlurNode::from_knobs(knobs)
            .evaluate(&ctx, std::slice::from_ref(&input))
            .expect("RGB blur");
        assert!(Arc::ptr_eq(
            tile(&input, Channel::RgbaAlpha),
            tile(&rgb, Channel::RgbaAlpha)
        ));
    }
}
