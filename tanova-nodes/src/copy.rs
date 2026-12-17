//! `Copy`: Nuke's channel copy node.
//!
//! Port 0 is `B` (the destination spine), port 1 is `A` (the source), and port
//! 2 is an optional mask. Every channel on `B` that is not the destination is
//! inherited by `Arc` plane clone, and a full-window channel copy reuses `A`'s
//! plane verbatim, so copying a matte never touches pixels.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::ops::uniform_mask_value;
use tanova_render::{
    BBox, Channel, ChannelPlane, EdgeMode, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer, TileCoord,
    mask_value, parallel_map_ordered,
};

use crate::util::{bool_knob, float_knob, format_float, raster_input, text_knob};

/// Default source channel on `A`.
pub const DEFAULT_FROM: &str = "alpha";

/// Default destination channel on `B`.
pub const DEFAULT_TO: &str = "alpha";

/// Default data-window rule.
pub const DEFAULT_BBOX: &str = "B";

/// Default blend amount.
pub const DEFAULT_MIX: f32 = 1.0;

/// Default knob values for a fresh [`CopyNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(5);
    knobs.insert("from0", KnobValue::Text(DEFAULT_FROM.to_string()));
    knobs.insert("to0", KnobValue::Text(DEFAULT_TO.to_string()));
    knobs.insert("bbox", KnobValue::Text(DEFAULT_BBOX.to_string()));
    knobs.insert("mix", KnobValue::Float(DEFAULT_MIX as f64));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs
}

/// A Nuke-style `Copy` channel cartridge.
#[derive(Debug, Clone)]
pub struct CopyNode {
    knobs: KnobTable,
}

impl Default for CopyNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl CopyNode {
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

/// A channel selector: a real plane or a constant (`black` / `white`).
#[derive(Debug, Clone)]
enum Selector {
    Channel(Channel),
    Constant(f32),
}

impl Selector {
    fn parse(text: &str) -> Self {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Self::Constant(0.0);
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "red" | "r" => Self::Channel(Channel::RgbaRed),
            "green" | "g" => Self::Channel(Channel::RgbaGreen),
            "blue" | "b" => Self::Channel(Channel::RgbaBlue),
            "alpha" | "a" => Self::Channel(Channel::RgbaAlpha),
            "depth.z" | "depth" | "z" => Self::Channel(Channel::DepthZ),
            "black" | "zero" | "0" => Self::Constant(0.0),
            "white" | "one" | "1" => Self::Constant(1.0),
            // Anything else names a custom AOV plane (e.g. `matte.A`).
            _ => Self::Channel(Channel::Custom(trimmed.to_string())),
        }
    }

    fn channel(&self) -> Option<&Channel> {
        match self {
            Self::Channel(channel) => Some(channel),
            Self::Constant(_) => None,
        }
    }
}

struct CopyOp {
    from: Selector,
    to: Channel,
    bbox: String,
    mix: f32,
    invert_mask: bool,
}

impl CopyOp {
    fn from_knobs(knobs: &KnobTable) -> Result<Self, NodeError> {
        let mix = sanitize(float_knob(knobs, "mix", DEFAULT_MIX)).clamp(0.0, 1.0);
        let to_name = text_knob(knobs, "to0", DEFAULT_TO);
        let to = Selector::parse(&to_name)
            .channel()
            .cloned()
            .ok_or_else(|| NodeError::InvalidKnob {
                knob: "to0".into(),
                reason: format!("expected a destination channel, got {to_name:?}"),
            })?;
        Ok(Self {
            from: Selector::parse(&text_knob(knobs, "from0", DEFAULT_FROM)),
            to,
            bbox: text_knob(knobs, "bbox", DEFAULT_BBOX),
            mix,
            invert_mask: bool_knob(knobs, "invert_mask", false),
        })
    }

    /// Resolves the output data window while keeping `B`'s format.
    fn output_bbox(&self, background: &Raster2D, foreground: &Raster2D) -> Result<BBox, NodeError> {
        Ok(match self.bbox.trim().to_ascii_lowercase().as_str() {
            "b" | "background" => background.bbox,
            "union" => background.bbox.union(&foreground.bbox),
            "intersection" => background.bbox.intersection(&foreground.bbox),
            "a" | "foreground" => foreground.bbox,
            _ => {
                return Err(NodeError::InvalidKnob {
                    knob: "bbox".into(),
                    reason: format!("unknown Copy data window {:?}", self.bbox),
                });
            }
        })
    }

    fn weight(&self, mask_value: f32, has_mask: bool) -> f32 {
        let coverage = sanitize(mask_value).clamp(0.0, 1.0);
        self.mix
            * if self.invert_mask && has_mask {
                1.0 - coverage
            } else {
                coverage
            }
    }
}

enum CopyTile {
    Uniform(f32),
    Dense(Vec<f32>),
}

fn sanitize(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn sample_plane(raster: &Raster2D, channel: &Channel, x: i32, y: i32) -> f32 {
    // A missing alpha plane is implicit opaque inside the data window.
    if *channel == Channel::RgbaAlpha && raster.channel(channel).is_none() {
        return if raster.bbox.contains(x, y) { 1.0 } else { 0.0 };
    }
    raster.sample(channel, x, y)
}

fn sample_source(raster: &Raster2D, selector: &Selector, x: i32, y: i32) -> f32 {
    match selector {
        Selector::Constant(value) => *value,
        Selector::Channel(channel) => sample_plane(raster, channel, x, y),
    }
}

/// Copies raw channel values, including depth stored in an alpha plane.
fn blend(base: f32, source: f32, factor: f32) -> f32 {
    let base = f64::from(sanitize(base));
    let source = f64::from(sanitize(source));
    let factor = f64::from(factor);
    (base * (1.0 - factor) + source * factor) as f32
}

fn bbox_contains(outer: BBox, inner: BBox) -> bool {
    inner.is_empty()
        || (outer.min_x <= inner.min_x
            && outer.min_y <= inner.min_y
            && outer.max_x >= inner.max_x
            && outer.max_y >= inner.max_y)
}

/// Uniform value of `selector` over `region`, or `None` when the tile must be
/// sampled per pixel.
fn uniform_source(
    raster: &Raster2D,
    selector: &Selector,
    tile: TileCoord,
    region: BBox,
) -> Option<f32> {
    match selector {
        Selector::Constant(value) => Some(*value),
        Selector::Channel(channel) => {
            if region.is_empty() {
                return Some(0.0);
            }
            if region.intersection(&raster.bbox).is_empty() {
                let implicit_alpha =
                    *channel == Channel::RgbaAlpha && raster.channel(channel).is_none();
                if implicit_alpha {
                    return Some(0.0);
                }
                if raster.edge_mode == EdgeMode::BlackOutside {
                    return Some(raster.channel_outside_value(channel));
                }
                return None;
            }
            if !bbox_contains(raster.bbox, region) {
                return None;
            }
            match raster.channel(channel) {
                Some(plane) => plane.get(&tile).and_then(|buffer| buffer.is_uniform()),
                None => Some(if *channel == Channel::RgbaAlpha {
                    1.0
                } else {
                    0.0
                }),
            }
        }
    }
}

impl NodeTrait for CopyNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let background = raster_input(inputs, 0).ok_or(NodeError::MissingInput("B"))?;
        let foreground = raster_input(inputs, 1).ok_or(NodeError::MissingInput("A"))?;
        let mask = raster_input(inputs, 2);
        let op = CopyOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs))?;

        let output_bbox = op.output_bbox(background, foreground)?;

        // A zero blend is `B` unchanged; sharing the whole packet avoids a copy.
        if op.mix <= 0.0 && output_bbox == background.bbox {
            return Ok(inputs[0].clone());
        }

        // For identical windows an unmasked copy hands off A's plane.
        if op.mix >= 1.0
            && mask.is_none()
            && output_bbox == background.bbox
            && foreground.bbox == background.bbox
            && let Selector::Channel(source) = &op.from
            && let Some(plane) = foreground.channel(source)
        {
            let mut output = background.clone();
            output.insert_channel(op.to, plane.clone());
            return Ok(crate::util::raster_packet(output));
        }

        let mut output =
            Raster2D::new(background.format.clone(), output_bbox, background.edge_mode);
        for (channel, plane) in &background.channels {
            if *channel != op.to {
                output.insert_channel(channel.clone(), plane.clone());
            }
        }

        let destination = &op.to;
        let background_selector = Selector::Channel(destination.clone());
        let tiles = output_bbox.tile_coords();
        let compute = |tile: &TileCoord| -> Result<(TileCoord, CopyTile), NodeError> {
            let region = tile.to_bbox().intersection(&output_bbox);
            let uniform = uniform_source(background, &background_selector, *tile, region)
                .zip(uniform_source(foreground, &op.from, *tile, region))
                .zip(uniform_mask_value(mask, *tile, region));

            if let Some(((base, source), mask_factor)) = uniform {
                let weight = op.weight(mask_factor, mask.is_some());
                return Ok((*tile, CopyTile::Uniform(blend(base, source, weight))));
            }

            let bounds = tile.to_bbox();
            let mut values = Vec::with_capacity(TILE_PIXELS);
            for y in 0..TILE_SIZE as i32 {
                for x in 0..TILE_SIZE as i32 {
                    let world_x = bounds.min_x + x;
                    let world_y = bounds.min_y + y;
                    let base = sample_plane(background, destination, world_x, world_y);
                    let source = sample_source(foreground, &op.from, world_x, world_y);
                    let weight = op.weight(mask_value(mask, world_x, world_y), mask.is_some());
                    values.push(blend(base, source, weight));
                }
            }
            Ok((*tile, CopyTile::Dense(values)))
        };

        let results = parallel_map_ordered(&tiles, compute)?;
        let mut plane = ChannelPlane::new();
        for (tile, result) in results {
            let buffer = match result {
                CopyTile::Uniform(value) => TileBuffer::new_uniform(value),
                CopyTile::Dense(values) => TileBuffer::from_vec_or_uniform(values, ctx.governor())?,
            };
            plane.insert(tile, Arc::new(buffer));
        }
        output.insert_channel(op.to, plane);

        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let invert_line = if bool_knob(&self.knobs, "invert_mask", false) {
            "\n invert_mask true"
        } else {
            ""
        };
        format!(
            "Copy {{\n from0 \"{}\"\n to0 \"{}\"\n bbox \"{}\"{}\n mix {}\n}}",
            text_knob(&self.knobs, "from0", DEFAULT_FROM),
            text_knob(&self.knobs, "to0", DEFAULT_TO),
            text_knob(&self.knobs, "bbox", DEFAULT_BBOX),
            invert_line,
            format_float(float_knob(&self.knobs, "mix", DEFAULT_MIX)),
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(CopyNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Copy",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{ChannelPlane, Format, TileBuffer, TileCoord};

    fn uniform_plane(value: f32) -> ChannelPlane {
        let mut plane = ChannelPlane::new();
        plane.insert(
            TileCoord::new(0, 0),
            Arc::new(TileBuffer::new_uniform(value)),
        );
        plane
    }

    fn raster(bbox: BBox, rgba: [f32; 4], aovs: &[(Channel, f32)]) -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new("test", 256, 256, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
        for (channel, value) in [
            (Channel::RgbaRed, rgba[0]),
            (Channel::RgbaGreen, rgba[1]),
            (Channel::RgbaBlue, rgba[2]),
            (Channel::RgbaAlpha, rgba[3]),
        ] {
            raster.insert_channel(channel, uniform_plane(value));
        }
        for (channel, value) in aovs {
            raster.insert_channel(channel.clone(), uniform_plane(*value));
        }
        raster
    }

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn evaluate(knobs: KnobTable, inputs: &[Packet]) -> Raster2D {
        let output = CopyNode::from_knobs(knobs)
            .evaluate(&EvalContext::new(), inputs)
            .expect("copy should evaluate");
        output.get::<Raster2D>().cloned().expect("raster")
    }

    fn tile(raster: &Raster2D, channel: &Channel) -> Arc<TileBuffer> {
        Arc::clone(
            raster
                .channel(channel)
                .expect("plane")
                .get(&TileCoord::new(0, 0))
                .expect("tile"),
        )
    }

    #[test]
    fn copies_alpha_plane_with_zero_dense_allocation() {
        let background = raster(BBox::new(0, 0, 4, 4), [0.0, 0.0, 0.0, 0.25], &[]);
        let foreground = raster(BBox::new(0, 0, 4, 4), [1.0, 1.0, 1.0, 0.75], &[]);
        let background_red = tile(&background, &Channel::RgbaRed);
        let foreground_alpha = tile(&foreground, &Channel::RgbaAlpha);

        let output = evaluate(default_knobs(), &[packet(background), packet(foreground)]);

        assert_eq!(output.sample(&Channel::RgbaAlpha, 1, 1), 0.75);
        assert!(Arc::ptr_eq(
            &foreground_alpha,
            &tile(&output, &Channel::RgbaAlpha)
        ));
        // Untouched RGB on `B` is shared, not re-allocated.
        assert!(Arc::ptr_eq(
            &background_red,
            &tile(&output, &Channel::RgbaRed)
        ));
    }

    #[test]
    fn copies_depth_to_alpha_and_alpha_to_custom_aov() {
        let background = raster(BBox::new(0, 0, 4, 4), [0.0, 0.0, 0.0, 0.25], &[]);
        let foreground = raster(
            BBox::new(0, 0, 4, 4),
            [1.0, 1.0, 1.0, 0.75],
            &[(Channel::DepthZ, 7.0)],
        );
        let depth = tile(&foreground, &Channel::DepthZ);

        let mut knobs = default_knobs();
        knobs.insert("from0", KnobValue::Text("depth.Z".into()));
        let output = evaluate(knobs, &[packet(background), packet(foreground)]);
        assert_eq!(output.sample(&Channel::RgbaAlpha, 1, 1), 7.0);
        assert!(Arc::ptr_eq(&depth, &tile(&output, &Channel::RgbaAlpha)));
        // `B`'s original alpha plane is replaced, RGB stays shared.
        assert_eq!(output.sample(&Channel::RgbaRed, 1, 1), 0.0);

        let background = raster(BBox::new(0, 0, 4, 4), [0.0, 0.0, 0.0, 0.25], &[]);
        let foreground = raster(BBox::new(0, 0, 4, 4), [1.0, 1.0, 1.0, 0.75], &[]);
        let source_alpha = tile(&foreground, &Channel::RgbaAlpha);
        let mut knobs = default_knobs();
        knobs.insert("to0", KnobValue::Text("matte.A".into()));
        let output = evaluate(knobs, &[packet(background), packet(foreground)]);
        let custom = Channel::Custom("matte.A".into());
        assert_eq!(output.sample(&custom, 1, 1), 0.75);
        assert!(Arc::ptr_eq(&source_alpha, &tile(&output, &custom)));
        assert_eq!(output.sample(&Channel::RgbaAlpha, 1, 1), 0.25);
    }

    #[test]
    fn bbox_modes_choose_the_output_window() {
        let background = raster(BBox::new(0, 0, 4, 4), [0.0, 0.0, 0.0, 0.25], &[]);
        let foreground = raster(BBox::new(2, 0, 6, 4), [1.0, 1.0, 1.0, 0.75], &[]);
        let alpha = |bbox: &str| {
            let mut knobs = default_knobs();
            knobs.insert("bbox", KnobValue::Text(bbox.into()));
            evaluate(
                knobs,
                &[packet(background.clone()), packet(foreground.clone())],
            )
        };

        let b = alpha("B");
        assert_eq!(b.bbox, BBox::new(0, 0, 4, 4));
        // Outside `A` the source samples as black, so a full mix copies zero.
        assert_eq!(b.sample(&Channel::RgbaAlpha, 0, 1), 0.0);
        assert_eq!(b.sample(&Channel::RgbaAlpha, 2, 1), 0.75);

        let a = alpha("A");
        assert_eq!(a.bbox, BBox::new(2, 0, 6, 4));
        assert_eq!(a.sample(&Channel::RgbaAlpha, 2, 1), 0.75);
        assert_eq!(a.sample(&Channel::RgbaAlpha, 5, 1), 0.75);

        let union = alpha("union");
        assert_eq!(union.bbox, BBox::new(0, 0, 6, 4));
        assert_eq!(union.sample(&Channel::RgbaAlpha, 0, 1), 0.0);
        assert_eq!(union.sample(&Channel::RgbaAlpha, 5, 1), 0.75);

        let intersection = alpha("intersection");
        assert_eq!(intersection.bbox, BBox::new(2, 0, 4, 4));
        assert_eq!(intersection.sample(&Channel::RgbaAlpha, 2, 1), 0.75);
    }

    #[test]
    fn mix_and_inverted_mask_blend_toward_the_background() {
        let background = raster(BBox::new(0, 0, 4, 4), [0.0, 0.0, 0.0, 0.0], &[]);
        let foreground = raster(BBox::new(0, 0, 4, 4), [1.0, 1.0, 1.0, 1.0], &[]);
        let mask = raster(BBox::new(0, 0, 4, 4), [1.0, 1.0, 1.0, 1.0], &[]);

        let mut knobs = default_knobs();
        knobs.insert("mix", KnobValue::Float(0.5));
        let half = evaluate(
            knobs,
            &[
                packet(background.clone()),
                packet(foreground.clone()),
                packet(mask.clone()),
            ],
        );
        assert_eq!(half.sample(&Channel::RgbaAlpha, 1, 1), 0.5);

        let mut knobs = default_knobs();
        knobs.insert("invert_mask", KnobValue::Bool(true));
        let inverted = evaluate(
            knobs,
            &[
                packet(background.clone()),
                packet(foreground.clone()),
                packet(mask),
            ],
        );
        assert_eq!(inverted.sample(&Channel::RgbaAlpha, 1, 1), 0.0);

        let mut knobs = default_knobs();
        knobs.insert("mix", KnobValue::Float(0.0));
        let zero = evaluate(knobs, &[packet(background.clone()), packet(foreground)]);
        assert!(Arc::ptr_eq(
            &tile(&background, &Channel::RgbaAlpha),
            &tile(&zero, &Channel::RgbaAlpha)
        ));
    }

    #[test]
    fn missing_source_alpha_is_implicitly_opaque() {
        let background = raster(BBox::new(0, 0, 4, 4), [0.0, 0.0, 0.0, 0.0], &[]);
        let mut foreground = raster(BBox::new(0, 0, 4, 4), [1.0, 1.0, 1.0, 0.0], &[]);
        foreground.channels.shift_remove(&Channel::RgbaAlpha);
        let output = evaluate(default_knobs(), &[packet(background), packet(foreground)]);
        assert_eq!(output.sample(&Channel::RgbaAlpha, 1, 1), 1.0);
    }

    #[test]
    fn implicit_alpha_stops_at_the_source_window_even_if_clamped() {
        let background = raster(BBox::new(0, 0, 264, 4), [0.0, 0.0, 0.0, 0.25], &[]);
        let mut foreground = raster(BBox::new(1, 0, 3, 4), [1.0, 1.0, 1.0, 0.0], &[]);
        foreground.channels.shift_remove(&Channel::RgbaAlpha);
        foreground.edge_mode = EdgeMode::ClampToEdge;
        let output = evaluate(default_knobs(), &[packet(background), packet(foreground)]);
        for (x, expected) in [(0, 0.0), (1, 1.0), (2, 1.0), (3, 0.0), (256, 0.0)] {
            assert_eq!(output.sample(&Channel::RgbaAlpha, x, 1), expected);
        }
    }

    #[test]
    fn copy_options_accept_every_ui_choice_and_reject_constant_destinations() {
        let inputs = [
            packet(raster(BBox::new(0, 0, 1, 1), [0.0, 0.0, 0.0, 0.25], &[])),
            packet(raster(BBox::new(0, 0, 1, 1), [1.0, 1.0, 1.0, 0.75], &[])),
        ];
        for (knob, choices) in [
            (
                "from0",
                &["alpha", "red", "green", "blue", "depth.Z", "black", "white"][..],
            ),
            ("to0", &["alpha", "red", "green", "blue", "depth.Z"][..]),
            ("bbox", &["B", "union", "intersection", "A"][..]),
        ] {
            for &value in choices {
                let mut knobs = default_knobs();
                knobs.insert(knob, KnobValue::Text(value.into()));
                CopyNode::from_knobs(knobs)
                    .evaluate(&EvalContext::new(), &inputs)
                    .expect("valid UI choice");
            }
        }
        for value in ["", "black", "white"] {
            let mut knobs = default_knobs();
            knobs.insert("to0", KnobValue::Text(value.into()));
            assert!(matches!(
                CopyNode::from_knobs(knobs).evaluate(&EvalContext::new(), &inputs),
                Err(NodeError::InvalidKnob { knob, .. }) if knob == "to0"
            ));
        }
    }

    #[test]
    fn blended_copy_preserves_raw_alpha_and_extreme_signed_hdr() {
        let background = raster(BBox::new(0, 0, 4, 4), [-f32::MAX, 0.0, 0.0, 1.0], &[]);
        let foreground = raster(BBox::new(0, 0, 4, 4), [f32::MAX, 0.0, 0.0, 7.0], &[]);
        let inputs = [packet(background), packet(foreground)];
        let mut knobs = default_knobs();
        knobs.insert("mix", KnobValue::Float(0.5));
        let alpha = evaluate(knobs.clone(), &inputs);
        assert_eq!(alpha.sample(&Channel::RgbaAlpha, 0, 0), 4.0);
        knobs.insert("from0", KnobValue::Text("red".into()));
        knobs.insert("to0", KnobValue::Text("red".into()));
        knobs.insert("mix", KnobValue::Float(0.75));
        let red = evaluate(knobs, &inputs);
        assert_eq!(red.sample(&Channel::RgbaRed, 0, 0), f32::MAX * 0.5);
    }

    #[test]
    fn preserves_non_rgba_aovs_by_arc_clone() {
        let background = raster(
            BBox::new(0, 0, 4, 4),
            [0.0, 0.0, 0.0, 0.25],
            &[
                (Channel::DepthZ, 42.0),
                (Channel::Custom("spec.R".into()), 3.0),
            ],
        );
        let foreground = raster(BBox::new(0, 0, 4, 4), [1.0, 1.0, 1.0, 0.75], &[]);
        let depth = tile(&background, &Channel::DepthZ);
        let spec = tile(&background, &Channel::Custom("spec.R".into()));

        let output = evaluate(default_knobs(), &[packet(background), packet(foreground)]);

        assert_eq!(output.sample(&Channel::DepthZ, 1, 1), 42.0);
        assert!(Arc::ptr_eq(&depth, &tile(&output, &Channel::DepthZ)));
        assert!(Arc::ptr_eq(
            &spec,
            &tile(&output, &Channel::Custom("spec.R".into()))
        ));
    }

    #[test]
    fn serializes_only_connected_invert_mask() {
        let node = CopyNode::new();
        let text = node.serialize_to_tcl();
        assert!(!text.contains("invert_mask"), "{text}");

        let mut knobs = default_knobs();
        knobs.insert("invert_mask", KnobValue::Bool(true));
        let text = CopyNode::from_knobs(knobs).serialize_to_tcl();
        assert!(text.contains("invert_mask true"), "{text}");
    }

    /// `Copy` with mismatched source/destination data windows and formats must
    /// route channels cleanly with zero `NaN`s across every `bbox` rule.
    #[test]
    fn mismatched_windows_and_formats_route_cleanly_without_nan() {
        // `B` (destination): 64x48 plate with a red ramp.
        let mut background = Raster2D::new(
            Format::new("plate", 64, 48, 1.0),
            BBox::new(0, 0, 64, 48),
            EdgeMode::BlackOutside,
        );
        for y in 0..48 {
            for x in 0..64 {
                background
                    .set_pixel(Channel::RgbaRed, x, y, x as f32 / 64.0, None)
                    .unwrap();
                background
                    .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                    .unwrap();
            }
        }

        // `A` (source): 32x24 plate offset inside `B` (at 16, 12).
        let mut foreground = Raster2D::new(
            Format::new("matte", 32, 24, 1.0),
            BBox::new(16, 12, 48, 36),
            EdgeMode::BlackOutside,
        );
        for y in 12..36 {
            for x in 16..48 {
                foreground
                    .set_pixel(Channel::RgbaAlpha, x, y, 0.5, None)
                    .unwrap();
            }
        }

        for bbox in ["union", "intersection", "B", "A"] {
            let mut knobs = default_knobs();
            knobs.insert("bbox", KnobValue::Text(bbox.into()));
            let output = evaluate(
                knobs.clone(),
                &[packet(background.clone()), packet(foreground.clone())],
            );

            let expected = match bbox {
                "B" => BBox::new(0, 0, 64, 48),
                "A" => BBox::new(16, 12, 48, 36),
                "union" => BBox::new(0, 0, 64, 48),
                "intersection" => BBox::new(16, 12, 48, 36),
                _ => unreachable!(),
            };
            assert_eq!(output.bbox, expected, "{bbox} output window");
            assert_eq!(output.format, background.format, "{bbox} format preserved");

            // Every sample must be finite: no NaN from mismatched windows.
            for y in output.bbox.min_y..output.bbox.max_y {
                for x in output.bbox.min_x..output.bbox.max_x {
                    let rgba = output.sample_rgba(x, y);
                    assert!(
                        rgba.iter().all(|v| v.is_finite()),
                        "{bbox}: non-finite at ({x}, {y}): {rgba:?}"
                    );
                }
            }

            // Inside `A` (at (24, 24), inside every output bbox), alpha is
            // copied from source with mix=1.0 and no mask connected.
            let inside = output.sample(&Channel::RgbaAlpha, 24, 24);
            assert!(
                (inside - 0.5).abs() < 1e-6,
                "{bbox}: inside-A alpha at (24, 24) = {inside}"
            );
        }
    }
}
