//! Erode cartridge for the shared matte render engine.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    PortId, ProxyScale,
};
use tanova_render::matte_ops::{ErodeChannels, ErodeMode, ErodeParams, erode_raster};

use crate::blur::spatial_input_contexts;
use crate::util::{float_knob, format_float, raster_input, raster_packet, text_knob};

const DEFAULT_MODE: &str = "filter";
const DEFAULT_CHANNELS: &str = "alpha";
const DEFAULT_SIZE: f32 = 0.0;
const DEFAULT_MIX: f32 = 1.0;

pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(4);
    knobs.insert("mode", KnobValue::Text(DEFAULT_MODE.into()));
    knobs.insert("channels", KnobValue::Text(DEFAULT_CHANNELS.into()));
    knobs.insert("size", KnobValue::Float(DEFAULT_SIZE as f64));
    knobs.insert("mix", KnobValue::Float(DEFAULT_MIX as f64));
    knobs
}

#[derive(Debug, Clone)]
pub struct ErodeNode {
    knobs: KnobTable,
}

impl Default for ErodeNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl ErodeNode {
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

impl NodeTrait for ErodeNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let size = float_knob(knobs, "size", DEFAULT_SIZE);
        let radius = if size.is_finite() {
            size.abs().min(50.0)
        } else {
            0.0
        };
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
        let mode_name = text_knob(knobs, "mode", DEFAULT_MODE);
        let mode = ErodeMode::from_name(&mode_name).ok_or_else(|| NodeError::InvalidKnob {
            knob: "mode".into(),
            reason: format!("unknown Erode mode {mode_name:?}"),
        })?;
        let channels_name = text_knob(knobs, "channels", DEFAULT_CHANNELS);
        let channels =
            ErodeChannels::from_name(&channels_name).ok_or_else(|| NodeError::InvalidKnob {
                knob: "channels".into(),
                reason: format!("unknown channel selection {channels_name:?}"),
            })?;
        let params = ErodeParams {
            mode,
            channels,
            size: float_knob(knobs, "size", DEFAULT_SIZE),
            mix: float_knob(knobs, "mix", DEFAULT_MIX),
            proxy_scale: ProxyScale(ctx.proxy_scale()),
        };
        erode_raster(input, mask, &params, ctx.governor()).map(raster_packet)
    }

    fn serialize_to_tcl(&self) -> String {
        format!(
            "Erode {{\n mode \"{}\"\n channels \"{}\"\n size {}\n mix {}\n}}",
            text_knob(&self.knobs, "mode", DEFAULT_MODE).escape_default(),
            text_knob(&self.knobs, "channels", DEFAULT_CHANNELS).escape_default(),
            format_float(float_knob(&self.knobs, "size", DEFAULT_SIZE)),
            format_float(float_knob(&self.knobs, "mix", DEFAULT_MIX)),
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(ErodeNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Erode",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use tanova_kernel::ViewportRoi;
    use tanova_render::{Channel, Format, Raster2D, TileBuffer, TileCoord};

    pub(crate) fn plate() -> Packet {
        let mut image = Raster2D::for_format(Format::new("matte test", 32, 8, 1.0));
        for y in 0..8 {
            for x in 0..32 {
                for (channel, value) in [
                    (Channel::RgbaAlpha, f32::from((8..24).contains(&x))),
                    (Channel::RgbaRed, if x % 2 == 0 { 0.2 } else { 1.8 }),
                    (Channel::DepthZ, 2.0),
                ] {
                    image
                        .set_pixel(channel, x, y, value, None)
                        .expect("test pixel");
                }
            }
        }
        raster_packet(image)
    }

    pub(crate) fn mask() -> Packet {
        let mut image = Raster2D::for_format(Format::new("mask", 32, 8, 1.0));
        image
            .set_pixel(Channel::RgbaAlpha, 7, 4, 0.5, None)
            .expect("mask pixel");
        raster_packet(image)
    }

    pub(crate) fn tile(packet: &Packet, channel: Channel) -> &Arc<TileBuffer> {
        packet
            .get::<Raster2D>()
            .expect("raster")
            .channel(&channel)
            .expect("plane")
            .get(&TileCoord::new(0, 0))
            .expect("tile")
    }

    pub(crate) fn alpha(packet: &Packet, x: i32) -> f32 {
        packet.get::<Raster2D>().expect("raster").sample_rgba(x, 4)[3]
    }

    #[test]
    fn require_main_input_validate_choices_and_serialize() {
        let ctx = EvalContext::new();
        assert!(matches!(
            ErodeNode::new().evaluate(&ctx, &[]),
            Err(NodeError::MissingInput("in"))
        ));
        let input = [plate()];
        for knob in ["mode", "channels"] {
            let mut knobs = default_knobs();
            knobs.insert(knob, KnobValue::Text("unknown".into()));
            assert!(matches!(
                ErodeNode::from_knobs(knobs).evaluate(&ctx, &input),
                Err(NodeError::InvalidKnob { knob: key, .. }) if key == knob
            ));
        }
        let mut knobs = default_knobs();
        knobs.insert("mode", KnobValue::Text("gaussian".into()));
        knobs.insert("channels", KnobValue::Text("rgba".into()));
        knobs.insert("size", KnobValue::Float(-1.5));
        knobs.insert("mix", KnobValue::Float(0.5));
        assert_eq!(
            ErodeNode::from_knobs(knobs).serialize_to_tcl(),
            "Erode {\n mode \"gaussian\"\n channels \"rgba\"\n size -1.5\n mix 0.5\n}",
        );
    }

    #[test]
    fn erode_scales_signed_radius_and_blends_mask_with_shared_depth() {
        let input = plate();
        let ctx = EvalContext::new();
        let mut knobs = default_knobs();
        knobs.insert("size", KnobValue::Float(-2.0));
        let output = ErodeNode::from_knobs(knobs.clone())
            .evaluate(&ctx, std::slice::from_ref(&input))
            .expect("erode");
        assert_eq!(alpha(&output, 8), 0.0);
        assert_eq!(alpha(&output, 12), 1.0);

        knobs.insert("size", KnobValue::Float(4.0));
        let node = ErodeNode::from_knobs(knobs.clone());
        let full = node
            .evaluate(&ctx, std::slice::from_ref(&input))
            .expect("dilate");
        let mut proxy = EvalContext::new();
        proxy.insert(ProxyScale(0.5));
        let half = node
            .evaluate(&proxy, std::slice::from_ref(&input))
            .expect("proxy");
        assert_eq!(alpha(&full, 5), 1.0);
        assert_eq!(alpha(&half, 5), 0.0);
        assert_eq!(alpha(&half, 6), 1.0);

        proxy.insert(ViewportRoi {
            min_x: 4,
            min_y: 3,
            max_x: 12,
            max_y: 7,
            format_height: 32,
        });
        let inputs = node.upstream_inputs(&proxy, &[PortId(0), PortId(1)]);
        assert_eq!(inputs[0].1.viewport_roi().expect("main ROI").min_x, 2);
        assert_eq!(inputs[1].1.viewport_roi(), proxy.viewport_roi());

        knobs.insert("mix", KnobValue::Float(0.5));
        let masked = ErodeNode::from_knobs(knobs)
            .evaluate(&ctx, &[input.clone(), mask()])
            .expect("masked expand");
        assert_eq!(alpha(&masked, 7), 0.25);
        assert_eq!(alpha(&masked, 6), 0.0);
        for channel in [Channel::RgbaRed, Channel::DepthZ] {
            assert!(Arc::ptr_eq(
                tile(&input, channel.clone()),
                tile(&masked, channel)
            ));
        }
    }
}
