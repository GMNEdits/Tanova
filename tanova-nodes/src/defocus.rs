//! `Defocus`: optical circular-disk blur with an optional mask and mix.
//!
//! The pixel convolution lives in `tanova-render` (`defocus_raster` with an
//! anti-aliased elliptical disk kernel); this file only maps the `defocus`,
//! `aspect`, and `mix` knobs to a `DefocusOp`, pulls the optional mask on
//! `PortId(1)`, and streams padded RGBA tiles through the engine. Non-RGBA AOV
//! planes pass through by `Arc` clone.

use std::sync::Arc;

use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::{DefocusOp, EvalContextGpu, Raster2D, defocus_raster_with_roi_and_gpu};

use crate::util::{float_knob, format_float, raster_input};

/// Default knob values for a fresh [`DefocusNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(3);
    knobs.insert("defocus", KnobValue::Float(4.0));
    knobs.insert("aspect", KnobValue::Float(1.0));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

/// A Nuke-style `Defocus` cartridge: circular disk blur with optional mask.
#[derive(Debug, Clone)]
pub struct DefocusNode {
    knobs: KnobTable,
}

impl Default for DefocusNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl DefocusNode {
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

impl NodeTrait for DefocusNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[tanova_kernel::PortId],
    ) -> Vec<(tanova_kernel::PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let radius = (float_knob(knobs, "defocus", 4.0).clamp(0.0, 24.0) * ctx.proxy_scale())
            .clamp(0.0, 24.0);
        let aspect = float_knob(knobs, "aspect", 1.0).clamp(0.25, 4.0);
        let rx = ((radius * aspect).ceil() as i32).min(24);
        let ry = radius.ceil() as i32;
        crate::blur::spatial_input_contexts(ctx, connected_ports, Some((rx, ry)))
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;
        let mask = inputs.get(1).and_then(|packet| packet.get::<Raster2D>());
        let knobs = ctx.knobs().unwrap_or(&self.knobs);

        let defocus = float_knob(knobs, "defocus", 4.0);
        let aspect = float_knob(knobs, "aspect", 1.0);
        let mix = float_knob(knobs, "mix", 1.0);

        // Guard against non-finite knob values before passing to the raster.
        if !defocus.is_finite() || !aspect.is_finite() || !mix.is_finite() {
            return Ok(crate::util::raster_packet(input.clone()));
        }

        let op = DefocusOp {
            radius: defocus.min(24.0) * ctx.proxy_scale(),
            aspect,
            mix,
        };

        let governor = ctx.governor();
        let roi = crate::blur::effective_roi(ctx, input.format.to_bbox());
        let output = defocus_raster_with_roi_and_gpu(input, mask, &op, roi, governor, ctx.gpu())?;

        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let defocus = float_knob(&self.knobs, "defocus", 4.0);
        let aspect = float_knob(&self.knobs, "aspect", 1.0);
        let mix = float_knob(&self.knobs, "mix", 1.0);
        format!(
            "Defocus {{\n defocus {}\n aspect {}\n mix {}\n}}",
            format_float(defocus),
            format_float(aspect),
            format_float(mix)
        )
    }
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(DefocusNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Defocus",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use tanova_kernel::KnobTable;
    use tanova_render::{BBox, Channel, ChannelPlane, EdgeMode, Format, TileBuffer, TileCoord};

    fn uniform_raster(width: i32, height: i32, value: f32, edge_mode: EdgeMode) -> Raster2D {
        let bbox = BBox::new(0, 0, width, height);
        let mut raster = Raster2D::new(
            Format::new("test", width as u32, height as u32, 1.0),
            bbox,
            edge_mode,
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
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

    fn spatial_dag(operators: &[&str]) -> (tanova_kernel::Dag, tanova_kernel::NodeId) {
        use tanova_kernel::{Dag, NodeId, PortId};
        crate::ensure_linked();
        let mut dag = Dag::new();
        let checker = NodeId(1);
        dag.add_node(checker, "CheckerBoard2").expect("checker");
        for knob in ["format_width", "format_height"] {
            dag.set_knob(checker, knob, KnobValue::Int(256))
                .expect("format");
        }
        let mut target = checker;
        for (index, kind) in operators.iter().enumerate() {
            let next = NodeId(index as u64 + 2);
            dag.add_node(next, *kind).expect("spatial cartridge");
            dag.connect(target, next, PortId(0)).expect("connection");
            target = next;
            match *kind {
                "Blur" => dag
                    .set_knob(next, "size", KnobValue::Float(6.0))
                    .expect("blur"),
                "Transform" => dag
                    .set_knob(next, "translate", KnobValue::Color([64.0, 64.0, 0.0, 1.0]))
                    .expect("translate"),
                _ => {}
            }
        }
        (dag, target)
    }

    fn assert_pixels_match(a: &Raster2D, b: &Raster2D, region: tanova_render::BBox) {
        for y in region.min_y..region.max_y {
            for x in region.min_x..region.max_x {
                for (actual, expected) in a.sample_rgba(x, y).into_iter().zip(b.sample_rgba(x, y)) {
                    assert!(
                        (actual - expected).abs() <= 1e-6,
                        "({x}, {y}): {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn defocus_and_blur_with_clip_output_to_format_allocate_one_tile_on_256x256_and_preserve_chained_aprons()
     {
        use tanova_kernel::{ClipOutputToFormat, MemoryGovernor, RenderEpoch, ViewportRoi};
        use tanova_render::{BBox, Channel, TileCoord};
        let (mut dag, target) = spatial_dag(&["Defocus"]);
        let epoch = RenderEpoch::new();
        let governor = MemoryGovernor::new(2 * 1024 * 1024);
        let mut clipped_ctx = EvalContext::new();
        clipped_ctx.insert(ClipOutputToFormat);
        let clipped = dag
            .evaluate_pull(target, &clipped_ctx, &governor, &epoch, epoch.current())
            .expect("clipped pull within 2 MiB");
        let clipped = clipped.get::<Raster2D>().expect("clipped raster");
        assert_eq!(clipped.channels[&Channel::RgbaRed].len(), 1);
        assert!(
            clipped.channels[&Channel::RgbaRed]
                .get(&TileCoord::new(0, 0))
                .is_some()
        );
        assert!(governor.allocated_bytes() <= 2 * 1024 * 1024);

        let (mut dag, target) = spatial_dag(&["Defocus"]);
        let full_governor = MemoryGovernor::new(64 * 1024 * 1024);
        let full = dag
            .evaluate_pull(
                target,
                &EvalContext::new(),
                &full_governor,
                &epoch,
                epoch.current(),
            )
            .expect("full pull");
        let full = full.get::<Raster2D>().expect("full raster");
        assert_eq!(full.channels[&Channel::RgbaRed].len(), 9);
        assert!(full_governor.allocated_bytes() > governor.allocated_bytes());
        eprintln!(
            "Defocus held bytes: full={}, clipped={}",
            full_governor.allocated_bytes(),
            governor.allocated_bytes()
        );
        assert_pixels_match(clipped, full, BBox::new(0, 0, 256, 256));

        let (mut dag, target) = spatial_dag(&["Blur", "Defocus"]);
        let mut roi = EvalContext::new();
        roi.insert(ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 128,
            max_y: 128,
            format_height: 256,
        });
        let clipped = dag
            .evaluate_pull(target, &roi, &full_governor, &epoch, epoch.current())
            .expect("ROI chain");
        let full = dag
            .evaluate_pull(
                target,
                &EvalContext::new(),
                &full_governor,
                &epoch,
                epoch.current(),
            )
            .expect("full chain");
        let clipped = clipped.get::<Raster2D>().expect("clipped raster");
        let full = full.get::<Raster2D>().expect("full raster");
        assert_pixels_match(clipped, full, BBox::new(0, 128, 128, 256));
        // Request the bottom strip separately. Tiles may contain pixels beyond
        // their requested ROI, but only the requested pixels are guaranteed.
        roi.insert(ViewportRoi {
            min_x: 0,
            min_y: 128,
            max_x: 128,
            max_y: 256,
            format_height: 256,
        });
        let bottom = dag
            .evaluate_pull(target, &roi, &full_governor, &epoch, epoch.current())
            .expect("bottom ROI");
        assert_pixels_match(
            bottom.get::<Raster2D>().expect("bottom raster"),
            full,
            BBox::new(0, 0, 128, 128),
        );
    }

    #[test]
    fn transform_and_corner_pin_clear_upstream_roi_so_warps_stay_uncropped() {
        use tanova_kernel::{ClipOutputToFormat, MemoryGovernor, RenderEpoch, ViewportRoi};
        use tanova_render::BBox;
        let epoch = RenderEpoch::new();
        let governor = MemoryGovernor::new(64 * 1024 * 1024);
        for warp in ["Transform", "CornerPin2D"] {
            let (mut dag, target) = spatial_dag(&["Defocus", warp]);
            if warp == "CornerPin2D" {
                for (knob, x, y) in [
                    ("to1", 64.0, 64.0),
                    ("to2", 320.0, 64.0),
                    ("to3", 320.0, 320.0),
                    ("to4", 64.0, 320.0),
                ] {
                    dag.set_knob(target, knob, KnobValue::Color([x, y, 0.0, 0.0]))
                        .expect("translate pin");
                }
            }
            let mut roi = EvalContext::new();
            roi.insert(ClipOutputToFormat);
            roi.insert(ViewportRoi {
                min_x: 0,
                min_y: 0,
                max_x: 128,
                max_y: 128,
                format_height: 256,
            });
            let visible = dag
                .evaluate_pull(target, &roi, &governor, &epoch, epoch.current())
                .expect("ROI warp");
            let full = dag
                .evaluate_pull(
                    target,
                    &EvalContext::new(),
                    &governor,
                    &epoch,
                    epoch.current(),
                )
                .expect("full warp");
            let visible = visible.get::<Raster2D>().expect("visible raster");
            let full = full.get::<Raster2D>().expect("full raster");
            assert_pixels_match(visible, full, BBox::new(0, 0, 128, 128));
            assert_pixels_match(visible, full, BBox::new(0, 128, 128, 256));
        }
    }

    #[test]
    fn clip_output_to_format_does_not_poison_unclipped_dag_cache() {
        use tanova_kernel::{ClipOutputToFormat, MemoryGovernor, RenderEpoch};
        let (mut dag, target) = spatial_dag(&["Defocus"]);
        let epoch = RenderEpoch::new();
        let governor = MemoryGovernor::new(64 * 1024 * 1024);
        let full = EvalContext::new();
        let mut clip = full.clone();
        clip.insert(ClipOutputToFormat);
        assert_ne!(
            dag.compute_op_hash(target, &clip).expect("clip hash"),
            dag.compute_op_hash(target, &full).expect("full hash")
        );
        let clipped = dag
            .evaluate_pull(target, &clip, &governor, &epoch, epoch.current())
            .expect("clipped");
        let full = dag
            .evaluate_pull(target, &full, &governor, &epoch, epoch.current())
            .expect("unclipped");
        assert_eq!(
            clipped
                .get::<Raster2D>()
                .expect("clipped")
                .sample_rgba(-1, 64),
            [0.0; 4]
        );
        assert!(
            full.get::<Raster2D>()
                .expect("unclipped")
                .sample_rgba(-1, 64)[3]
                > 0.0
        );
    }

    #[test]
    fn defocus_cartridge_blurs_and_respects_mask_and_aovs() {
        // Build a sharp impulse pixel at the center of a 16x16 image.
        let mut input = Raster2D::new(
            Format::new("test", 16, 16, 1.0),
            BBox::new(0, 0, 16, 16),
            EdgeMode::BlackOutside,
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.0)));
            input.insert_channel(channel, plane);
        }
        input.set_pixel(Channel::RgbaRed, 8, 8, 1.0, None).unwrap();
        input
            .set_pixel(Channel::RgbaAlpha, 8, 8, 1.0, None)
            .unwrap();

        // DepthZ AOV must pass through untouched.
        let mut depth = ChannelPlane::new();
        let depth_tile = Arc::new(TileBuffer::new_uniform(42.0));
        depth.insert(TileCoord::new(0, 0), depth_tile.clone());
        input.insert_channel(Channel::DepthZ, depth);

        let mut packet = Packet::new();
        packet.insert(input.clone());

        let mut knobs = KnobTable::with_capacity(3);
        knobs.insert("defocus", KnobValue::Float(3.0));
        knobs.insert("aspect", KnobValue::Float(1.0));
        knobs.insert("mix", KnobValue::Float(1.0));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);

        let node = DefocusNode::new();
        let output = node
            .evaluate(&ctx, &[packet.clone()])
            .expect("defocus should evaluate");
        let raster = output.get::<Raster2D>().expect("raster");

        // The center pixel loses energy (blur spreads it out).
        let center = raster.sample_rgba(8, 8);
        assert!(
            center[0] > 0.0,
            "the impulse must keep some energy at center: {center:?}"
        );
        assert!(
            center[0] < 1.0,
            "the impulse must lose energy to the blur: {center:?}"
        );

        // Energy bleeds into neighbours (circular disk).
        let neighbour = raster.sample_rgba(9, 8);
        assert!(
            neighbour[0] > 0.0 && neighbour[0] <= center[0] + 1e-6,
            "the impulse must bleed into the neighbour: {neighbour:?}"
        );
        assert!(
            raster.sample_rgba(11, 8)[0] > 0.0,
            "disk reaches along the axis"
        );
        assert!(raster.sample_rgba(8, 11)[0] > 0.0);
        assert_eq!(
            raster.sample_rgba(11, 11)[0],
            0.0,
            "disk excludes square-kernel corners"
        );
        assert!((raster.sample_rgba(10, 8)[0] - raster.sample_rgba(8, 10)[0]).abs() < 1e-6);

        // DepthZ AOV passes through untouched.
        let depth_after = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("depth tile");
        assert_eq!(depth_after.is_uniform().unwrap_or(0.0), 42.0);
        assert!(Arc::ptr_eq(&depth_tile, depth_after));

        // Alpha is zero on the left half and one on the right half. Red
        // stays one everywhere to verify alpha takes precedence for masking.
        let mut mask = uniform_raster(16, 16, 1.0, EdgeMode::BlackOutside);
        for y in 0..16 {
            for x in 0..8 {
                mask.set_pixel(Channel::RgbaAlpha, x, y, 0.0, None).unwrap();
            }
        }
        let mut mask_packet = Packet::new();
        mask_packet.insert(mask);
        let masked = node.evaluate(&ctx, &[packet, mask_packet]).unwrap();
        let masked = masked.get::<Raster2D>().unwrap();
        assert!(raster.sample_rgba(7, 8)[0] > 0.0);
        assert_eq!(
            masked.sample_rgba(7, 8),
            input.sample_rgba(7, 8),
            "zero mask preserves input"
        );
        assert_eq!(
            masked.sample_rgba(8, 8),
            center,
            "opaque mask applies disk blur"
        );
        assert!(Arc::ptr_eq(
            &depth_tile,
            masked
                .channel(&Channel::DepthZ)
                .unwrap()
                .get(&TileCoord::new(0, 0))
                .unwrap()
        ));

        // Output bbox expands by the radius.
        assert!(
            raster.bbox.width() >= 8,
            "output bbox must expand for blur: {:?}",
            raster.bbox
        );
    }

    #[test]
    fn defocus_zero_radius_is_bypass() {
        let input = uniform_raster(8, 8, 0.5, EdgeMode::BlackOutside);
        let mut packet = Packet::new();
        packet.insert(input.clone());

        let mut knobs = KnobTable::with_capacity(3);
        knobs.insert("defocus", KnobValue::Float(0.0));
        knobs.insert("aspect", KnobValue::Float(1.0));
        knobs.insert("mix", KnobValue::Float(1.0));
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);

        let node = DefocusNode::new();
        let output = node
            .evaluate(&ctx, &[packet])
            .expect("zero-radius should bypass");
        let output_raster = output.get::<Raster2D>().expect("raster");
        assert_eq!(
            output_raster.sample_rgba(4, 4),
            [0.5, 0.5, 0.5, 0.5],
            "zero-radius defocus must pass through unchanged"
        );
    }

    #[test]
    fn serialization_writes_the_knobs() {
        let text = DefocusNode::new().serialize_to_tcl();
        assert!(text.starts_with("Defocus {"), "got {text}");
        assert!(text.contains("defocus"), "got {text}");
        assert!(text.contains("aspect"), "got {text}");
        assert!(text.contains("mix"), "got {text}");
    }
}
