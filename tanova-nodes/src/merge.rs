//! `Merge2`: Nuke's B/A compositing node.
//!
//! Port order is strict: port 0 is `B` (background spine), port 1 is `A`
//! (foreground), port 2 is an optional mask. Non-RGBA AOV planes are inherited
//! from `B` by `Arc` clone.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::{EvalContextGpu, MergeOp, MergeRequest, merge_raster};

use crate::util::{bool_knob, float_knob, format_float, raster_input, text_knob};

/// Default operation name.
pub const DEFAULT_OPERATION: &str = "over";

/// Default data-window rule.
pub const DEFAULT_BBOX: &str = "union";

/// Default blend amount.
pub const DEFAULT_MIX: f32 = 1.0;

/// Default knob values for a fresh [`Merge2Node`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(4);
    knobs.insert("operation", KnobValue::Text(DEFAULT_OPERATION.to_string()));
    knobs.insert("bbox", KnobValue::Text(DEFAULT_BBOX.to_string()));
    knobs.insert("mix", KnobValue::Float(DEFAULT_MIX as f64));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs
}

/// A Nuke-style B/A merge cartridge.
#[derive(Debug, Clone)]
pub struct Merge2Node {
    knobs: KnobTable,
}

impl Default for Merge2Node {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl Merge2Node {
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

impl NodeTrait for Merge2Node {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let background = raster_input(inputs, 0).ok_or(NodeError::MissingInput("B"))?;
        let foreground = raster_input(inputs, 1).ok_or(NodeError::MissingInput("A"))?;
        let mask = raster_input(inputs, 2);
        let knobs = ctx.knobs().unwrap_or(&self.knobs);

        let operation = MergeOp::from_name(&text_knob(knobs, "operation", DEFAULT_OPERATION))
            .unwrap_or(MergeOp::Over);
        // The background defines the canvas; the `bbox` knob only changes the
        // output data window so the format (and proxy resolution) is preserved.
        let bbox_mode = text_knob(knobs, "bbox", DEFAULT_BBOX);
        let output_bbox = match bbox_mode.trim().to_ascii_lowercase().as_str() {
            "intersection" => background.bbox.intersection(&foreground.bbox),
            "b" | "background" => background.bbox,
            "a" | "foreground" => foreground.bbox,
            _ => background.bbox.union(&foreground.bbox),
        };
        let mix = float_knob(knobs, "mix", DEFAULT_MIX);
        let invert_mask = bool_knob(knobs, "invert_mask", false);

        let raster = merge_raster(
            MergeRequest {
                background,
                foreground,
                mask,
                operation,
                output_bbox,
                mix,
                invert_mask,
            },
            ctx.governor(),
            ctx.gpu(),
        )?;

        Ok(crate::util::raster_packet(raster))
    }

    fn serialize_to_tcl(&self) -> String {
        let operation = text_knob(&self.knobs, "operation", DEFAULT_OPERATION);
        let bbox = text_knob(&self.knobs, "bbox", DEFAULT_BBOX);
        let invert_mask = bool_knob(&self.knobs, "invert_mask", false);
        let invert_line = if invert_mask {
            "\n invert_mask true"
        } else {
            ""
        };
        format!(
            "Merge2 {{\n operation \"{}\"\n bbox \"{}\"{}\n mix {}\n}}",
            operation,
            bbox,
            invert_line,
            format_float(float_knob(&self.knobs, "mix", DEFAULT_MIX))
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(Merge2Node::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Merge2",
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

    fn raster(color: [f32; 4], depth: Option<f32>) -> Raster2D {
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
        if let Some(depth) = depth {
            let mut plane = ChannelPlane::new();
            plane.insert(
                TileCoord::new(0, 0),
                Arc::new(TileBuffer::new_uniform(depth)),
            );
            raster.insert_channel(Channel::DepthZ, plane);
        }
        raster
    }

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    #[test]
    fn over_merges_a_onto_b_and_keeps_b_depth() {
        let background = raster([0.0, 0.0, 0.0, 1.0], Some(12.0));
        let foreground = raster([0.5, 0.25, 0.0, 1.0], None);

        let output = Merge2Node::new()
            .evaluate(
                &EvalContext::new(),
                &[packet(background), packet(foreground)],
            )
            .expect("merge should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        assert_eq!(raster.sample(&Channel::RgbaRed, 0, 0), 0.5);
        assert_eq!(raster.sample(&Channel::RgbaAlpha, 0, 0), 1.0);
        assert_eq!(raster.sample(&Channel::DepthZ, 0, 0), 12.0);
    }

    #[test]
    fn merge_preserves_background_format_under_smaller_project_format() {
        let mut background = Raster2D::for_format(Format::new("wide", 512, 256, 1.0));
        background
            .set_pixel(Channel::RgbaRed, 400, 100, 0.75, None)
            .expect("red");
        background
            .set_pixel(Channel::RgbaAlpha, 400, 100, 1.0, None)
            .expect("alpha");
        let mut b = Packet::new();
        b.insert(background);
        let mut a = Packet::new();
        a.insert(Raster2D::for_format(Format::new("small", 256, 256, 1.0)));
        let mut context = EvalContext::new();
        context.insert(tanova_kernel::ProjectFormat::new(256, 256));

        let result = Merge2Node::new()
            .evaluate(&context, &[b, a])
            .expect("merge");
        let raster = result.get::<Raster2D>().expect("raster");
        assert_eq!(raster.format.to_bbox(), BBox::new(0, 0, 512, 256));
        assert_eq!(raster.bbox, raster.format.to_bbox());
        assert_eq!(raster.sample_rgba(400, 100), [0.75, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn missing_b_or_a_is_reported() {
        assert!(matches!(
            Merge2Node::new().evaluate(&EvalContext::new(), &[]),
            Err(NodeError::MissingInput("B"))
        ));

        let background = raster([0.0; 4], None);
        assert!(matches!(
            Merge2Node::new().evaluate(&EvalContext::new(), &[packet(background)]),
            Err(NodeError::MissingInput("A"))
        ));
    }

    #[test]
    fn serialization_lists_the_nuke_knobs() {
        let text = Merge2Node::new().serialize_to_tcl();
        assert_eq!(
            text,
            "Merge2 {\n operation \"over\"\n bbox \"union\"\n mix 1.0\n}"
        );
    }

    /// Builds a solid raster of `format` size with an explicit data window.
    fn raster_bbox(width: u32, height: u32, bbox: BBox, color: [f32; 4]) -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new("t", width, height, 1.0),
            bbox,
            Default::default(),
        );
        for (channel, value) in [
            (Channel::RgbaRed, color[0]),
            (Channel::RgbaGreen, color[1]),
            (Channel::RgbaBlue, color[2]),
            (Channel::RgbaAlpha, color[3]),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            raster.insert_channel(channel, plane);
        }
        raster
    }

    fn context_with(bbox: &str, invert_mask: bool) -> EvalContext {
        let mut knobs = KnobTable::with_capacity(4);
        knobs.insert("operation", KnobValue::Text("over".into()));
        knobs.insert("bbox", KnobValue::Text(bbox.into()));
        knobs.insert("mix", KnobValue::Float(1.0));
        knobs.insert("invert_mask", KnobValue::Bool(invert_mask));
        let mut context = EvalContext::new();
        context.insert(knobs);
        context
    }

    fn evaluate_with(
        background: Raster2D,
        foreground: Raster2D,
        mask: Option<Raster2D>,
        bbox: &str,
        invert_mask: bool,
    ) -> Raster2D {
        let mut inputs = vec![packet(background), packet(foreground)];
        if let Some(mask) = mask {
            inputs.push(packet(mask));
        }
        let output = Merge2Node::new()
            .evaluate(&context_with(bbox, invert_mask), &inputs)
            .expect("merge should evaluate");
        output.get::<Raster2D>().expect("raster").clone()
    }

    #[test]
    fn cropped_merge_bbox_masks_pixels_in_the_viewer_upload() {
        let full = BBox::new(0, 0, 256, 256);
        let crop = BBox::new(64, 64, 192, 192);
        let background = raster_bbox(256, 256, full, [0.18, 0.35, 0.65, 1.0]);
        let foreground = raster_bbox(256, 256, crop, [1.0, 0.3, 0.1, 1.0]);
        for (name, expected) in [
            ("union", full),
            ("intersection", crop),
            ("B", full),
            ("A", crop),
        ] {
            let output = evaluate_with(background.clone(), foreground.clone(), None, name, false);
            assert_eq!(output.bbox, expected, "{name}");
            assert_eq!(output.format, background.format);
            let upload = output.to_top_left_rgba8(full);
            assert_eq!(upload[3], if expected == full { 255 } else { 0 }, "{name}");
            if expected == crop {
                assert_eq!(&upload[..4], &[0; 4], "{name}");
                assert_eq!(output.sample_rgba(32, 32), [0.0; 4]);
            }
            assert_eq!(output.sample_rgba(128, 128), [1.0, 0.3, 0.1, 1.0]);
        }
    }

    #[test]
    fn merge2_bbox_modes_and_invert_mask_work_accurately() {
        let background_bbox = BBox::new(0, 0, 512, 256);
        let foreground_bbox = BBox::new(64, 32, 320, 288);
        let background = raster_bbox(512, 256, background_bbox, [0.0, 0.0, 0.0, 1.0]);
        let foreground = raster_bbox(256, 256, foreground_bbox, [1.0, 1.0, 1.0, 1.0]);

        let union = evaluate_with(background.clone(), foreground.clone(), None, "union", false);
        assert_eq!(union.bbox, background_bbox.union(&foreground_bbox));
        assert_eq!(union.format.to_bbox(), background_bbox);

        let intersection = evaluate_with(
            background.clone(),
            foreground.clone(),
            None,
            "intersection",
            false,
        );
        assert_eq!(
            intersection.bbox,
            background_bbox.intersection(&foreground_bbox)
        );

        let background_mode =
            evaluate_with(background.clone(), foreground.clone(), None, "B", false);
        assert_eq!(background_mode.bbox, background_bbox);

        let foreground_mode =
            evaluate_with(background.clone(), foreground.clone(), None, "a", false);
        assert_eq!(foreground_mode.bbox, foreground_bbox);

        // Empty intersection must not panic and yields an empty data window.
        let far = raster_bbox(256, 256, BBox::new(600, 600, 856, 856), [1.0; 4]);
        let empty = evaluate_with(background.clone(), far, None, "intersection", false);
        assert!(empty.bbox.is_empty());

        let cropped = raster_bbox(512, 256, BBox::new(30, 20, 50, 40), [1.0; 4]);
        let union = evaluate_with(cropped.clone(), foreground.clone(), None, "union", false);
        assert_eq!(union.bbox, cropped.bbox.union(&foreground.bbox));
        assert_eq!(union.format, background.format);
        let intersection = evaluate_with(
            cropped.clone(),
            foreground.clone(),
            None,
            "intersection",
            false,
        );
        assert!(intersection.bbox.is_empty());
        assert_eq!(intersection.format, background.format);

        // invert_mask flips the sampled mask only when a mask is connected.
        let mask = raster_bbox(512, 256, background_bbox, [0.0, 0.0, 0.0, 0.25]);
        let plain = evaluate_with(
            background.clone(),
            foreground.clone(),
            Some(mask.clone()),
            "B",
            false,
        );
        let inverted = evaluate_with(
            background.clone(),
            foreground.clone(),
            Some(mask),
            "B",
            true,
        );
        let plain_red = plain.sample_rgba(128, 128)[0];
        let inverted_red = inverted.sample_rgba(128, 128)[0];
        assert!(
            (plain_red - 0.25).abs() < 1e-5,
            "0.25 mask should blend 25%%, got {plain_red}"
        );
        assert!(
            (inverted_red - 0.75).abs() < 1e-5,
            "inverted mask should blend 75%%, got {inverted_red}"
        );

        // Without a mask, invert_mask stays a no-op (mask factor is 1.0).
        let no_mask = evaluate_with(background, foreground, None, "B", true);
        assert_eq!(no_mask.sample_rgba(128, 128)[0], 1.0);
    }
}
