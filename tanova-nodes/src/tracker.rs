//! `Tracker`: 2D point tracking and motion-compensating warp.
//!
//! The node exposes four trackers with reference/current positions, pattern and
//! search apertures, and per-track transform component switches. Enabled track
//! positions are scaled for the active proxy resolution and solved through
//! [`tanova_render::solve_tracker_matrix`], then applied to the input with the
//! same inverse-sampled perspective warp used by `CornerPin2D`. `none` mode is
//! a zero-copy packet passthrough, and `match_move`/`stabilize` identity
//! matrices also return the upstream packet untouched.

use std::sync::Arc;

use tanova_kernel::{
    AnimationCurve, Dag, EvalContext, InterpMode, KnobTable, KnobValue, NodeCartridgeDescriptor,
    NodeError, NodeId, NodeTrait, Packet, PortId, Time, UndoableCommand,
};
use tanova_render::{
    BBox, EvalContextGpu, Mat3x3, SampleFilter, TrackPointSample, TrackerSimilarityParams,
    TrackerTransformMode, perspective_warp_raster_with_gpu, solve_tracker_matrix,
    solve_tracker_similarity,
};

use crate::util::{
    bool_knob, color_knob, float_knob, format_color, format_float, raster_input, text_knob,
};

/// Default transform mode.
pub const DEFAULT_TRANSFORM: &str = "none";
/// Default spatial reconstruction filter.
pub const DEFAULT_FILTER: &str = "bilinear";
/// Default tracking scalar channel.
pub const DEFAULT_TRACK_CHANNEL: &str = "luminance";
/// Default pattern update mode.
pub const DEFAULT_PATTERN_MODE: &str = "keyframe";
/// Default minimum ZNCC confidence.
pub const DEFAULT_MIN_CONFIDENCE: f64 = 0.5;
/// Default per-track reference/current positions in logical pixels.
pub const DEFAULT_TRACK_POSITIONS: [[f32; 2]; 4] = [
    [128.0, 128.0],
    [384.0, 128.0],
    [384.0, 384.0],
    [128.0, 384.0],
];
/// Default pattern half extents in logical pixels.
pub const DEFAULT_PATTERN_HALF_SIZE: [f32; 2] = [16.0, 16.0];
/// Default search half extents in logical pixels.
pub const DEFAULT_SEARCH_HALF_SIZE: [f32; 2] = [40.0, 40.0];

/// Default knob values for a fresh [`TrackerNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(6 + 4 * 10);
    knobs.insert("transform", KnobValue::Text(DEFAULT_TRANSFORM.into()));
    knobs.insert("reference_frame", KnobValue::Float(1.0));
    knobs.insert("filter", KnobValue::Text(DEFAULT_FILTER.into()));
    knobs.insert(
        "track_channel",
        KnobValue::Text(DEFAULT_TRACK_CHANNEL.into()),
    );
    knobs.insert("pattern_mode", KnobValue::Text(DEFAULT_PATTERN_MODE.into()));
    knobs.insert("min_confidence", KnobValue::Float(DEFAULT_MIN_CONFIDENCE));
    for (index, position) in DEFAULT_TRACK_POSITIONS.iter().enumerate() {
        let track = index + 1;
        let position = [position[0], position[1], 0.0, 0.0];
        knobs.insert(format!("track{track}_enable"), KnobValue::Bool(index == 0));
        knobs.insert(format!("track{track}"), KnobValue::Color(position));
        knobs.insert(format!("track{track}_ref"), KnobValue::Color(position));
        knobs.insert(format!("track{track}_t"), KnobValue::Bool(true));
        knobs.insert(format!("track{track}_r"), KnobValue::Bool(false));
        knobs.insert(format!("track{track}_s"), KnobValue::Bool(false));
        knobs.insert(
            format!("track{track}_pattern"),
            KnobValue::Color([
                DEFAULT_PATTERN_HALF_SIZE[0],
                DEFAULT_PATTERN_HALF_SIZE[1],
                0.0,
                0.0,
            ]),
        );
        knobs.insert(
            format!("track{track}_search"),
            KnobValue::Color([
                DEFAULT_SEARCH_HALF_SIZE[0],
                DEFAULT_SEARCH_HALF_SIZE[1],
                0.0,
                0.0,
            ]),
        );
        knobs.insert(format!("track{track}_confidence"), KnobValue::Float(1.0));
    }
    knobs
}

/// A single-input 2D tracker cartridge.
#[derive(Debug, Clone)]
pub struct TrackerNode {
    knobs: KnobTable,
}

impl Default for TrackerNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl TrackerNode {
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

impl NodeTrait for TrackerNode {
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let mode =
            TrackerTransformMode::from_name(&text_knob(knobs, "transform", DEFAULT_TRANSFORM))
                .unwrap_or(TrackerTransformMode::None);
        if mode == TrackerTransformMode::None {
            connected_ports
                .iter()
                .map(|&port| (port, ctx.clone()))
                .collect()
        } else {
            crate::blur::spatial_input_contexts(ctx, connected_ports, None)
        }
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let first = inputs.first().ok_or(NodeError::MissingInput("main"))?;
        let knobs = ctx.knobs().unwrap_or(&self.knobs);
        let mode =
            TrackerTransformMode::from_name(&text_knob(knobs, "transform", DEFAULT_TRANSFORM))
                .unwrap_or(TrackerTransformMode::None);
        if mode == TrackerTransformMode::None {
            return Ok(first.clone());
        }
        let input = raster_input(inputs, 0).ok_or(NodeError::MissingInput("main"))?;

        let scale = ctx.proxy_scale();
        let mut points = Vec::with_capacity(4);
        for (index, &default_position) in DEFAULT_TRACK_POSITIONS.iter().enumerate() {
            let track = index + 1;
            if !bool_knob(knobs, &format!("track{track}_enable"), index == 0) {
                continue;
            }
            let default_color = [default_position[0], default_position[1], 0.0, 0.0];
            let current = color_knob(knobs, &format!("track{track}"), default_color);
            let reference = color_knob(knobs, &format!("track{track}_ref"), default_color);
            points.push(TrackPointSample {
                reference: [reference[0] * scale, reference[1] * scale],
                current: [current[0] * scale, current[1] * scale],
                use_translate: bool_knob(knobs, &format!("track{track}_t"), true),
                use_rotate: bool_knob(knobs, &format!("track{track}_r"), false),
                use_scale: bool_knob(knobs, &format!("track{track}_s"), false),
            });
        }

        let Some(matrix) = solve_tracker_matrix(&points, mode) else {
            return Ok(first.clone());
        };
        if is_near_identity(&matrix) {
            return Ok(first.clone());
        }

        let fw = input.format.width as f32;
        let fh = input.format.height as f32;
        let from = [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]];
        let mut to = from;
        for (index, corner) in from.iter().enumerate() {
            if let Some(mapped) = matrix.project_point(corner[0], corner[1]) {
                if mapped[0].is_finite() && mapped[1].is_finite() {
                    to[index] = mapped;
                }
            }
        }
        let output_bbox = output_bbox(from, to, fw, fh);
        let filter = SampleFilter::from_name(&text_knob(knobs, "filter", DEFAULT_FILTER))
            .unwrap_or(SampleFilter::Bilinear);
        let output = perspective_warp_raster_with_gpu(
            input,
            &matrix,
            output_bbox,
            filter,
            ctx.governor(),
            ctx.gpu(),
        )?;
        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let knobs = &self.knobs;
        let mut out = String::from("Tracker {\n");
        out.push_str(&format!(
            " transform \"{}\"\n",
            escape_text(&text_knob(knobs, "transform", DEFAULT_TRANSFORM))
        ));
        out.push_str(&format!(
            " reference_frame {}\n",
            format_float(float_knob(knobs, "reference_frame", 1.0))
        ));
        out.push_str(&format!(
            " filter \"{}\"\n",
            escape_text(&text_knob(knobs, "filter", DEFAULT_FILTER))
        ));
        out.push_str(&format!(
            " track_channel \"{}\"\n",
            escape_text(&text_knob(knobs, "track_channel", DEFAULT_TRACK_CHANNEL))
        ));
        out.push_str(&format!(
            " pattern_mode \"{}\"\n",
            escape_text(&text_knob(knobs, "pattern_mode", DEFAULT_PATTERN_MODE))
        ));
        out.push_str(&format!(
            " min_confidence {}\n",
            format_float(float_knob(knobs, "min_confidence", 0.5))
        ));
        for (index, &default_position) in DEFAULT_TRACK_POSITIONS.iter().enumerate() {
            let track = index + 1;
            let default_color = [default_position[0], default_position[1], 0.0, 0.0];
            let current = color_knob(knobs, &format!("track{track}"), default_color);
            let reference = color_knob(knobs, &format!("track{track}_ref"), default_color);
            let pattern = color_knob(
                knobs,
                &format!("track{track}_pattern"),
                [
                    DEFAULT_PATTERN_HALF_SIZE[0],
                    DEFAULT_PATTERN_HALF_SIZE[1],
                    0.0,
                    0.0,
                ],
            );
            let search = color_knob(
                knobs,
                &format!("track{track}_search"),
                [
                    DEFAULT_SEARCH_HALF_SIZE[0],
                    DEFAULT_SEARCH_HALF_SIZE[1],
                    0.0,
                    0.0,
                ],
            );
            out.push_str(&format!(
                " track{track}_enable {}\n",
                bool_text(bool_knob(
                    knobs,
                    &format!("track{track}_enable"),
                    index == 0
                ))
            ));
            out.push_str(&format!(" track{track} {{{}}}\n", format_color(current)));
            out.push_str(&format!(
                " track{track}_ref {{{}}}\n",
                format_color(reference)
            ));
            out.push_str(&format!(
                " track{track}_t {}\n",
                bool_text(bool_knob(knobs, &format!("track{track}_t"), true))
            ));
            out.push_str(&format!(
                " track{track}_r {}\n",
                bool_text(bool_knob(knobs, &format!("track{track}_r"), false))
            ));
            out.push_str(&format!(
                " track{track}_s {}\n",
                bool_text(bool_knob(knobs, &format!("track{track}_s"), false))
            ));
            out.push_str(&format!(
                " track{track}_pattern {{{}}}\n",
                format_color(pattern)
            ));
            out.push_str(&format!(
                " track{track}_search {{{}}}\n",
                format_color(search)
            ));
            out.push_str(&format!(
                " track{track}_confidence {}\n",
                format_float(float_knob(knobs, &format!("track{track}_confidence"), 1.0))
            ));
        }
        out.push('}');
        out
    }
}

fn bool_text(value: bool) -> &'static str {
    if value { "true" } else { "false" }
}

fn escape_text(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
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

fn is_near_identity(matrix: &Mat3x3) -> bool {
    const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for (row_index, expected_row) in IDENTITY.iter().enumerate() {
        let row = matrix.row(row_index);
        for (column, expected) in expected_row.iter().enumerate() {
            if !row[column].is_finite() || (row[column] - expected).abs() > 1e-4 {
                return false;
            }
        }
    }
    true
}

/// Union of source and transformed quads plus a pixel margin, bounded by the
/// format's drag limits and by a 4096px allocation window on each axis.
fn output_bbox(from: [[f32; 2]; 4], to: [[f32; 2]; 4], fw: f32, fh: f32) -> BBox {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for corner in from.iter().chain(to.iter()) {
        if corner[0].is_finite() && corner[1].is_finite() {
            min_x = min_x.min(corner[0]);
            min_y = min_y.min(corner[1]);
            max_x = max_x.max(corner[0]);
            max_y = max_y.max(corner[1]);
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return BBox::new(0, 0, fw as i32, fh as i32);
    }
    min_x -= 1.0;
    min_y -= 1.0;
    max_x += 1.0;
    max_y += 1.0;
    let axis = |min: f32, max: f32, size: f32| {
        let low = -(size as i32);
        let high = (2.0 * size).min(i32::MAX as f32) as i32;
        let mut start = (min.floor() as i32).clamp(low, high);
        let mut end = (max.ceil() as i32).clamp(low, high);
        if i64::from(end) - i64::from(start) > 4096 {
            start = ((size * 0.5 - 2048.0).floor() as i32).clamp(start, end - 4096);
            end = start + 4096;
        }
        (start, end)
    };
    let (min_x, max_x) = axis(min_x, max_x, fw);
    let (min_y, max_y) = axis(min_y, max_y, fh);
    BBox::new(min_x, min_y, max_x, max_y)
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(TrackerNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Tracker",
        default_knobs,
        factory,
    }
}

/// Export target solved from a [`TrackerNode`]'s track curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrackerExportKind {
    /// Bake match-move similarity into a `Transform` node.
    TransformMatchMove,
    /// Bake stabilize similarity into a `Transform` node.
    TransformStabilize,
    /// Bake projective match into a `CornerPin2D` node.
    CornerPinMatchMove,
    /// Bake projective stabilize into a `CornerPin2D` node.
    CornerPinStabilize,
}

impl TrackerExportKind {
    /// Target cartridge kind for this export.
    pub fn node_kind(self) -> &'static str {
        match self {
            Self::TransformMatchMove | Self::TransformStabilize => "Transform",
            Self::CornerPinMatchMove | Self::CornerPinStabilize => "CornerPin2D",
        }
    }
}

fn tracker_export_frames(dag: &Dag, tracker_node: NodeId, enabled: &[usize]) -> Vec<f64> {
    let mut frames: Vec<f64> = Vec::new();
    // For cloned Trackers, animation curves live on the clone root. Resolve
    // the root so exported frames include the inherited keyframes, while
    // knobs continue to be resolved with the selected Tracker's ID so its
    // expression overrides apply.
    let source_node = dag
        .resolve_clone_root(tracker_node)
        .ok()
        .and_then(|root_id| dag.node(root_id))
        .or_else(|| dag.node(tracker_node));
    if let Some(node) = source_node {
        for &track in enabled {
            // Include both current (trackN) and reference (trackN_ref) curve
            // keys so that animating only the reference position still
            // produces a correct bake interval.
            for knob_name in [format!("track{track}"), format!("track{track}_ref")] {
                if let Some(curves) = node.curves.get(&knob_name) {
                    for curve in curves {
                        for key in &curve.keys {
                            if key.frame.is_finite() {
                                frames.push(key.frame);
                            }
                        }
                    }
                }
            }
        }
    }
    frames.sort_by(|a, b| a.total_cmp(b));
    frames.dedup_by(|a, b| (*a - *b).abs() <= 1e-6);
    if frames.is_empty() {
        frames.push(dag.current_frame());
    }
    frames
}

fn tracker_export_points(knobs: &KnobTable) -> Vec<TrackPointSample> {
    let mut points = Vec::with_capacity(4);
    for (index, &default_position) in DEFAULT_TRACK_POSITIONS.iter().enumerate() {
        let track = index + 1;
        if !bool_knob(knobs, &format!("track{track}_enable"), index == 0) {
            continue;
        }
        let default_color = [default_position[0], default_position[1], 0.0, 0.0];
        let current = color_knob(knobs, &format!("track{track}"), default_color);
        let reference = color_knob(knobs, &format!("track{track}_ref"), default_color);
        points.push(TrackPointSample {
            reference: [reference[0], reference[1]],
            current: [current[0], current[1]],
            use_translate: bool_knob(knobs, &format!("track{track}_t"), true),
            use_rotate: bool_knob(knobs, &format!("track{track}_r"), false),
            use_scale: bool_knob(knobs, &format!("track{track}_s"), false),
        });
    }
    points
}

fn color_curve_key(curves: &mut [AnimationCurve; 4], frame: f64, value: [f64; 4]) {
    for (channel, curve) in curves.iter_mut().enumerate() {
        curve.set_key(frame, value[channel], InterpMode::Linear);
    }
}

fn finish_color_curves(curves: [AnimationCurve; 4]) -> Vec<AnimationCurve> {
    curves.into_iter().collect()
}

fn set_curve_command(node: NodeId, name: &str, curves: Vec<AnimationCurve>) -> UndoableCommand {
    UndoableCommand::SetKnobCurve {
        node,
        name: name.to_string(),
        curves,
        previous: Vec::new(),
    }
}

/// Builds one atomic undo batch that adds a `Transform` or `CornerPin2D` node
/// and bakes the tracker's enabled track curves into that node.
///
/// The frame union is every keyframe across enabled tracks' `track{i}` curves,
/// or the DAG's current frame when no keys exist. `format_size` is the logical
/// project format `(width, height)` used to map the four corner-pin handles.
pub fn build_tracker_export_batch(
    dag: &Dag,
    tracker_node: NodeId,
    new_node_id: NodeId,
    kind: TrackerExportKind,
    format_size: (u32, u32),
) -> Result<UndoableCommand, NodeError> {
    let node = dag
        .node(tracker_node)
        .ok_or(NodeError::UnknownNode(tracker_node.0))?;
    if node.kind != "Tracker" {
        return Err(NodeError::Other(format!(
            "node #{} is {} and cannot be exported as a Tracker",
            tracker_node.0, node.kind
        )));
    }
    if dag.node(new_node_id).is_some() {
        return Err(NodeError::NodeAlreadyExists(new_node_id.0));
    }
    let Some(snapshot) = dag.snapshot_node(tracker_node) else {
        return Err(NodeError::UnknownNode(tracker_node.0));
    };
    // For cloned Trackers, track enable flags live on the clone root. Resolve
    // the root so enabled tracks are read correctly, while knob resolution
    // continues to use the selected Tracker's ID for expression overrides.
    let enable_source = dag
        .resolve_clone_root(tracker_node)
        .ok()
        .and_then(|root_id| dag.node(root_id))
        .or_else(|| dag.node(tracker_node));
    let mut enabled = Vec::new();
    for index in 0..4 {
        let track = index + 1;
        if let Some(source) = &enable_source {
            if bool_knob(&source.knobs, &format!("track{track}_enable"), index == 0) {
                enabled.push(track);
            }
        }
    }
    let frames = tracker_export_frames(dag, tracker_node, &enabled);

    let mut resolved_tables = Vec::with_capacity(frames.len());
    for &frame in &frames {
        let mut ctx = EvalContext::new();
        ctx.insert(Time(frame));
        resolved_tables.push(dag.resolve_node_knobs(tracker_node, &ctx)?);
    }

    let mut commands = Vec::new();
    let node_kind = kind.node_kind();
    commands.push(UndoableCommand::AddNode {
        id: new_node_id,
        kind: node_kind.to_string(),
        x: snapshot.x + 180.0,
        y: snapshot.y + 60.0,
    });

    let filter_value = text_knob(&resolved_tables[0], "filter", DEFAULT_FILTER);
    commands.push(UndoableCommand::SetKnob {
        node: new_node_id,
        knob: "filter".to_string(),
        value: KnobValue::Text(filter_value),
        previous: KnobValue::Text(DEFAULT_FILTER.to_string()),
    });

    match kind {
        TrackerExportKind::TransformMatchMove | TrackerExportKind::TransformStabilize => {
            let stabilize = matches!(kind, TrackerExportKind::TransformStabilize);
            let mut translate_curves: [AnimationCurve; 4] =
                std::array::from_fn(|_| AnimationCurve::new());
            let mut center_curves: [AnimationCurve; 4] =
                std::array::from_fn(|_| AnimationCurve::new());
            let mut rotate_curve = AnimationCurve::new();
            let mut scale_curve = AnimationCurve::new();
            let mut previous_rotation: Option<f64> = None;
            for (&frame, knobs) in frames.iter().zip(resolved_tables.iter()) {
                let points = tracker_export_points(knobs);
                let params = solve_tracker_similarity(&points).unwrap_or(TrackerSimilarityParams {
                    translate: [0.0, 0.0],
                    rotate_deg: 0.0,
                    scale: 1.0,
                    center: [0.0, 0.0],
                });
                let mut rotation = f64::from(params.rotate_deg);
                if let Some(previous) = previous_rotation {
                    while rotation - previous > 180.0 {
                        rotation -= 360.0;
                    }
                    while rotation - previous < -180.0 {
                        rotation += 360.0;
                    }
                }
                previous_rotation = Some(rotation);
                let translate = [
                    f64::from(params.translate[0]),
                    f64::from(params.translate[1]),
                ];
                let center = [f64::from(params.center[0]), f64::from(params.center[1])];
                let scale = f64::from(params.scale);
                if stabilize {
                    color_curve_key(
                        &mut translate_curves,
                        frame,
                        [-translate[0], -translate[1], 0.0, 1.0],
                    );
                    color_curve_key(
                        &mut center_curves,
                        frame,
                        [center[0] + translate[0], center[1] + translate[1], 0.0, 1.0],
                    );
                    rotate_curve.set_key(frame, -rotation, InterpMode::Linear);
                    let inverse_scale = if scale.abs() > 1e-9 { 1.0 / scale } else { 1.0 };
                    scale_curve.set_key(frame, inverse_scale, InterpMode::Linear);
                } else {
                    color_curve_key(
                        &mut translate_curves,
                        frame,
                        [translate[0], translate[1], 0.0, 1.0],
                    );
                    color_curve_key(&mut center_curves, frame, [center[0], center[1], 0.0, 1.0]);
                    rotate_curve.set_key(frame, rotation, InterpMode::Linear);
                    scale_curve.set_key(frame, scale, InterpMode::Linear);
                }
            }
            commands.push(set_curve_command(
                new_node_id,
                "translate",
                finish_color_curves(translate_curves),
            ));
            commands.push(set_curve_command(
                new_node_id,
                "center",
                finish_color_curves(center_curves),
            ));
            commands.push(set_curve_command(new_node_id, "rotate", vec![rotate_curve]));
            commands.push(set_curve_command(new_node_id, "scale", vec![scale_curve]));
        }
        TrackerExportKind::CornerPinMatchMove | TrackerExportKind::CornerPinStabilize => {
            let mode = if matches!(kind, TrackerExportKind::CornerPinMatchMove) {
                TrackerTransformMode::CornerPinMatch
            } else {
                TrackerTransformMode::CornerPinStabilize
            };
            let width = f64::from(format_size.0.max(1));
            let height = f64::from(format_size.1.max(1));
            let format_corners = [[0.0f64, 0.0], [width, 0.0], [width, height], [0.0, height]];
            let mut corner_curves: [[AnimationCurve; 4]; 4] =
                std::array::from_fn(|_| std::array::from_fn(|_| AnimationCurve::new()));
            for (&frame, knobs) in frames.iter().zip(resolved_tables.iter()) {
                let points = tracker_export_points(knobs);
                let matrix = solve_tracker_matrix(&points, mode);
                for (corner_index, corner) in format_corners.iter().enumerate() {
                    let mapped = matrix
                        .as_ref()
                        .and_then(|matrix| matrix.project_point(corner[0] as f32, corner[1] as f32))
                        .filter(|mapped| mapped[0].is_finite() && mapped[1].is_finite())
                        .unwrap_or([corner[0] as f32, corner[1] as f32]);
                    color_curve_key(
                        &mut corner_curves[corner_index],
                        frame,
                        [f64::from(mapped[0]), f64::from(mapped[1]), 0.0, 0.0],
                    );
                }
            }
            for (corner_index, curves) in corner_curves.into_iter().enumerate() {
                commands.push(set_curve_command(
                    new_node_id,
                    &format!("to{}", corner_index + 1),
                    finish_color_curves(curves),
                ));
            }
            commands.push(UndoableCommand::SetKnob {
                node: new_node_id,
                knob: "invert".to_string(),
                value: KnobValue::Bool(false),
                previous: KnobValue::Bool(false),
            });
        }
    }

    Ok(UndoableCommand::Batch(commands))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_render::{
        BBox, Channel, ChannelPlane, EdgeMode, Format, Raster2D, TILE_PIXELS, TILE_SIZE,
        TileBuffer, TileCoord, TrackPatchConfig, shared_test_engine, track_patch_between_rasters,
    };

    fn pattern_value(x: f64, y: f64) -> f64 {
        let a = (x * 0.19 + y * 0.07).sin() * (y * 0.15 - x * 0.04).cos();
        let b = (x * 0.06 - y * 0.11 + 0.7).sin() * (x * 0.08 + y * 0.05 + 1.3).cos();
        let c = (-((x - 140.0).powi(2) + (y - 120.0).powi(2)) / 900.0).exp();
        0.5 + 0.22 * a + 0.20 * b + 0.25 * c
    }

    fn patterned_raster(
        name: &str,
        width: u32,
        height: u32,
        shift_x: f64,
        shift_y: f64,
    ) -> Raster2D {
        patterned_raster_step(name, width, height, shift_x, shift_y, 1.0)
    }

    fn patterned_raster_step(
        name: &str,
        width: u32,
        height: u32,
        shift_x: f64,
        shift_y: f64,
        step: f64,
    ) -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new(name, width, height, 1.0),
            BBox::new(0, 0, width as i32, height as i32),
            EdgeMode::BlackOutside,
        );
        let tile_side = TILE_SIZE as usize;
        let tiles_x = width.div_ceil(TILE_SIZE) as usize;
        let tiles_y = height.div_ceil(TILE_SIZE) as usize;
        let mut tiles: Vec<Vec<f32>> = Vec::new();
        for _ in 0..tiles_x.saturating_mul(tiles_y) {
            tiles.push(vec![0.0; TILE_PIXELS]);
        }
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                let tx = (x as u32 / TILE_SIZE) as usize;
                let ty = (y as u32 / TILE_SIZE) as usize;
                let lx = (x as u32 % TILE_SIZE) as usize;
                let ly = (y as u32 % TILE_SIZE) as usize;
                let value =
                    pattern_value(f64::from(x) * step - shift_x, f64::from(y) * step - shift_y)
                        as f32;
                tiles[ty * tiles_x + tx][ly * tile_side + lx] = value;
            }
        }
        for (index, data) in tiles.into_iter().enumerate() {
            let tx = (index % tiles_x) as i32;
            let ty = (index / tiles_x) as i32;
            let coord = TileCoord::new(tx, ty);
            let buffer = Arc::new(
                TileBuffer::from_vec_or_uniform(data, None).expect("pattern tile fits budget"),
            );
            for channel in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ] {
                let mut plane = ChannelPlane::new();
                plane.insert(coord, Arc::clone(&buffer));
                raster.insert_channel(channel, plane);
            }
        }
        raster
    }

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn input_context(knobs: KnobTable) -> EvalContext {
        let mut ctx = EvalContext::new();
        ctx.insert(knobs);
        ctx
    }

    #[test]
    fn default_knobs_cover_all_tracks_and_modes() {
        let knobs = default_knobs();
        assert_eq!(
            knobs.get("transform"),
            Some(&KnobValue::Text("none".into()))
        );
        assert_eq!(knobs.get("reference_frame"), Some(&KnobValue::Float(1.0)));
        assert_eq!(
            knobs.get("filter"),
            Some(&KnobValue::Text("bilinear".into()))
        );
        assert_eq!(
            knobs.get("track_channel"),
            Some(&KnobValue::Text("luminance".into()))
        );
        assert_eq!(
            knobs.get("pattern_mode"),
            Some(&KnobValue::Text("keyframe".into()))
        );
        assert_eq!(knobs.get("min_confidence"), Some(&KnobValue::Float(0.5)));
        for (index, position) in DEFAULT_TRACK_POSITIONS.iter().enumerate() {
            let track = index + 1;
            assert_eq!(
                knobs.get(&format!("track{track}_enable")),
                Some(&KnobValue::Bool(index == 0))
            );
            let color = KnobValue::Color([position[0], position[1], 0.0, 0.0]);
            assert_eq!(knobs.get(&format!("track{track}")), Some(&color));
            assert_eq!(knobs.get(&format!("track{track}_ref")), Some(&color));
            assert_eq!(
                knobs.get(&format!("track{track}_t")),
                Some(&KnobValue::Bool(true))
            );
            assert_eq!(
                knobs.get(&format!("track{track}_r")),
                Some(&KnobValue::Bool(false))
            );
            assert_eq!(
                knobs.get(&format!("track{track}_s")),
                Some(&KnobValue::Bool(false))
            );
            assert_eq!(
                knobs.get(&format!("track{track}_pattern")),
                Some(&KnobValue::Color([16.0, 16.0, 0.0, 0.0]))
            );
            assert_eq!(
                knobs.get(&format!("track{track}_search")),
                Some(&KnobValue::Color([40.0, 40.0, 0.0, 0.0]))
            );
            assert_eq!(
                knobs.get(&format!("track{track}_confidence")),
                Some(&KnobValue::Float(1.0))
            );
        }
    }

    #[test]
    fn transform_none_is_zero_copy_arc_passthrough() {
        let source = patterned_raster("source", 128, 128, 0.0, 0.0);
        let tile = source
            .channel(&Channel::RgbaRed)
            .expect("red plane")
            .get(&TileCoord::new(0, 0))
            .expect("red tile")
            .clone();
        let node = TrackerNode::new();
        let output = node
            .evaluate(&input_context(default_knobs()), &[packet(source)])
            .expect("passthrough");
        let raster = output.get::<Raster2D>().expect("raster");
        let output_tile = raster
            .channel(&Channel::RgbaRed)
            .expect("red plane")
            .get(&TileCoord::new(0, 0))
            .expect("red tile");
        assert!(
            Arc::ptr_eq(&tile, output_tile),
            "transform=none must forward the input tile without copying"
        );
    }

    #[test]
    fn missing_input_reports_missing_main() {
        let node = TrackerNode::new();
        let error = node
            .evaluate(&input_context(default_knobs()), &[])
            .expect_err("missing input must fail");
        assert_eq!(error, NodeError::MissingInput("main"));
    }

    #[test]
    fn upstream_inputs_forward_plain_context_only_for_none() {
        use tanova_kernel::{ClipOutputToFormat, Time};

        let node = TrackerNode::new();
        let mut ctx = EvalContext::new();
        ctx.insert(Time(4.0));
        ctx.insert(ClipOutputToFormat);
        let ports = [PortId(0)];
        let plain = TrackerNode::new().upstream_inputs(&ctx, &ports);
        assert_eq!(plain.len(), 1);
        assert!(plain[0].1.contains::<ClipOutputToFormat>());

        let mut knobs = default_knobs();
        knobs.insert("transform", KnobValue::Text("match_move".into()));
        ctx.insert(knobs);
        let spatial = node.upstream_inputs(&ctx, &ports);
        assert_eq!(spatial.len(), 1);
        assert!(!spatial[0].1.contains::<ClipOutputToFormat>());
    }

    #[test]
    fn match_move_and_stabilize_track_features_cpu_and_gpu() {
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0);
        let shift = [7.25f32, -4.5f32];
        let current = patterned_raster(
            "current",
            256,
            256,
            f64::from(shift[0]),
            f64::from(shift[1]),
        );
        let tracked = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &current,
            [128.0, 128.0],
            &TrackPatchConfig::default(),
        )
        .expect("track patch");
        assert!(
            (tracked.position[0] - (128.0 + shift[0])).abs() < 0.15,
            "{tracked:?}"
        );
        assert!(
            (tracked.position[1] - (128.0 + shift[1])).abs() < 0.15,
            "{tracked:?}"
        );
        assert!(tracked.confidence > 0.9, "{tracked:?}");

        let make_knobs = |mode: &str| {
            let mut knobs = default_knobs();
            knobs.insert("transform", KnobValue::Text(mode.into()));
            knobs.insert("track1_ref", KnobValue::Color([128.0, 128.0, 0.0, 0.0]));
            knobs.insert(
                "track1",
                KnobValue::Color([tracked.position[0], tracked.position[1], 0.0, 0.0]),
            );
            knobs
        };
        let node = TrackerNode::new();

        let engine = shared_test_engine().expect("GPU shader/pipeline compilation failed");
        for (mode, input, expected) in [
            ("match_move", &reference, &current),
            ("stabilize", &current, &reference),
        ] {
            let knobs = make_knobs(mode);
            let cpu_ctx = input_context(knobs.clone());
            let cpu = node
                .evaluate(&cpu_ctx, &[packet(input.clone())])
                .expect("cpu transform");
            let cpu_raster = cpu.get::<Raster2D>().expect("cpu raster");
            for (x, y) in [(120, 120), (128, 128), (140, 132), (160, 100)] {
                let expected_pixel = expected.sample_rgba(x, y);
                let actual_pixel = cpu_raster.sample_rgba(x, y);
                for column in 0..3 {
                    assert!(
                        (actual_pixel[column] - expected_pixel[column]).abs() < 0.06,
                        "{mode} CPU ({x}, {y}) col {column}: expected {expected_pixel:?}, got {actual_pixel:?}"
                    );
                }
            }
            if let Some(engine) = engine.as_ref() {
                let mut gpu_ctx = input_context(knobs);
                gpu_ctx.insert(engine.clone());
                assert!(gpu_ctx.gpu().is_some());
                let gpu = node
                    .evaluate(&gpu_ctx, &[packet(input.clone())])
                    .expect("gpu transform");
                let gpu_raster = gpu.get::<Raster2D>().expect("gpu raster");
                assert_eq!(cpu_raster.bbox, gpu_raster.bbox, "{mode} bbox");
                for (x, y) in [(120, 120), (128, 128), (140, 132), (160, 100)] {
                    let cpu_pixel = cpu_raster.sample_rgba(x, y);
                    let gpu_pixel = gpu_raster.sample_rgba(x, y);
                    for column in 0..4 {
                        assert!(
                            (cpu_pixel[column] - gpu_pixel[column]).abs() < 2e-3,
                            "{mode} GPU parity ({x}, {y}) col {column}: {cpu_pixel:?} vs {gpu_pixel:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn corner_pin_modes_follow_projective_tracks_and_preserve_aovs() {
        let source = patterned_raster("source", 256, 256, 0.0, 0.0);
        let tile = TileCoord::new(0, 0);
        let depth_tile = Arc::new(TileBuffer::new_uniform(17.0));
        let mut depth = ChannelPlane::new();
        depth.insert(tile, Arc::clone(&depth_tile));
        let mut source = source;
        source.insert_channel(Channel::DepthZ, depth);

        let refs = [
            [32.0f32, 32.0f32],
            [224.0, 36.0],
            [220.0, 224.0],
            [36.0, 216.0],
        ];
        let curs = [
            [42.0f32, 26.0f32],
            [236.0, 44.0],
            [228.0, 238.0],
            [26.0, 222.0],
        ];
        let make_knobs = |mode: &str| {
            let mut knobs = default_knobs();
            knobs.insert("transform", KnobValue::Text(mode.into()));
            for index in 0..4 {
                let track = index + 1;
                knobs.insert(format!("track{track}_enable"), KnobValue::Bool(true));
                knobs.insert(
                    format!("track{track}_ref"),
                    KnobValue::Color([refs[index][0], refs[index][1], 0.0, 0.0]),
                );
                knobs.insert(
                    format!("track{track}"),
                    KnobValue::Color([curs[index][0], curs[index][1], 0.0, 0.0]),
                );
                knobs.insert(format!("track{track}_t"), KnobValue::Bool(true));
                knobs.insert(format!("track{track}_r"), KnobValue::Bool(true));
                knobs.insert(format!("track{track}_s"), KnobValue::Bool(true));
            }
            knobs
        };
        let node = TrackerNode::new();
        let match_ctx = input_context(make_knobs("corner_pin_match"));
        let matched = node
            .evaluate(&match_ctx, &[packet(source.clone())])
            .expect("corner pin match");
        let matched_raster = matched.get::<Raster2D>().expect("matched raster");
        assert!(Arc::ptr_eq(
            &depth_tile,
            matched_raster
                .channel(&Channel::DepthZ)
                .expect("depth plane")
                .get(&tile)
                .expect("depth tile")
        ));
        let samples = [
            [64.0f32, 64.0f32],
            [192.0, 64.0],
            [192.0, 192.0],
            [64.0, 192.0],
        ];
        for sample in samples {
            let expected = source.sample_rgba(sample[0] as i32, sample[1] as i32);
            let actual = matched_raster.sample_rgba(sample[0] as i32, sample[1] as i32);
            for column in 0..3 {
                assert!(
                    (actual[column] - expected[column]).abs() < 0.5,
                    "corner match at {sample:?}: expected {expected:?}, got {actual:?}"
                );
            }
        }
        let stabilize_ctx = input_context(make_knobs("corner_pin_stabilize"));
        let stabilized = node
            .evaluate(&stabilize_ctx, &[matched])
            .expect("corner pin stabilize");
        let stabilized_raster = stabilized.get::<Raster2D>().expect("stabilized raster");
        assert!(Arc::ptr_eq(
            &depth_tile,
            stabilized_raster
                .channel(&Channel::DepthZ)
                .expect("depth plane")
                .get(&tile)
                .expect("depth tile")
        ));
        for sample in samples {
            let original = source.sample_rgba(sample[0] as i32, sample[1] as i32);
            let round_trip = stabilized_raster.sample_rgba(sample[0] as i32, sample[1] as i32);
            for column in 0..3 {
                assert!(
                    (round_trip[column] - original[column]).abs() < 0.08,
                    "stabilize round-trip at {sample:?}: expected {original:?}, got {round_trip:?}"
                );
            }
        }
    }

    #[test]
    fn proxy_scale_scales_track_points() {
        use tanova_kernel::ProxyScale;

        let full_source = patterned_raster("full", 256, 256, 0.0, 0.0);
        let mut half_source = patterned_raster_step("half", 128, 128, 0.0, 0.0, 2.0);
        half_source.format = half_source.format.clone().with_logical_size((256, 256));

        let mut knobs = default_knobs();
        knobs.insert("transform", KnobValue::Text("stabilize".into()));
        knobs.insert("track1_ref", KnobValue::Color([128.0, 128.0, 0.0, 0.0]));
        knobs.insert("track1", KnobValue::Color([136.0, 123.0, 0.0, 0.0]));
        let node = TrackerNode::new();
        let full_ctx = input_context(knobs.clone());
        let full = node
            .evaluate(&full_ctx, &[packet(full_source)])
            .expect("full eval");
        let full_raster = full.get::<Raster2D>().expect("full raster");
        let mut half_ctx = input_context(knobs);
        half_ctx.insert(ProxyScale(0.5));
        let half = node
            .evaluate(&half_ctx, &[packet(half_source)])
            .expect("half eval");
        let half_raster = half.get::<Raster2D>().expect("half raster");
        assert_eq!(
            (half_raster.format.width, half_raster.format.height),
            (128, 128)
        );
        for (x, y) in [(60, 64), (72, 48), (96, 96), (110, 80)] {
            let full_pixel = full_raster.sample_rgba(x, y);
            let half_pixel = half_raster.sample_rgba(x / 2, y / 2);
            for column in 0..4 {
                assert!(
                    (full_pixel[column] - half_pixel[column]).abs() < 2e-3,
                    "proxy parity ({x}, {y}) col {column}: {full_pixel:?} vs {half_pixel:?}"
                );
            }
        }
    }

    #[test]
    fn serialization_contains_every_tracker_knob() {
        let mut knobs = default_knobs();
        knobs.insert("transform", KnobValue::Text("match_move".into()));
        knobs.insert("reference_frame", KnobValue::Float(12.0));
        knobs.insert("track2_enable", KnobValue::Bool(true));
        knobs.insert("track2", KnobValue::Color([402.0, 140.0, 0.0, 0.0]));
        knobs.insert("track2_r", KnobValue::Bool(true));
        knobs.insert("track2_s", KnobValue::Bool(true));
        knobs.insert("track2_confidence", KnobValue::Float(0.875));
        let text = TrackerNode::from_knobs(knobs).serialize_to_tcl();
        assert!(text.starts_with("Tracker {"), "got {text}");
        for expected in [
            "transform \"match_move\"",
            "reference_frame 12.0",
            "filter \"bilinear\"",
            "track_channel \"luminance\"",
            "pattern_mode \"keyframe\"",
            "min_confidence 0.5",
            "track1_enable true",
            "track2_enable true",
            "track2 {402 140 0 0}",
            "track2_ref {384 128 0 0}",
            "track2_t true",
            "track2_r true",
            "track2_s true",
            "track2_pattern {16 16 0 0}",
            "track2_search {40 40 0 0}",
            "track2_confidence 0.875",
            "track4_enable false",
        ] {
            assert!(text.contains(expected), "missing `{expected}` in:\n{text}");
        }
    }

    fn exported_curve_keys(frames: &[(f64, [f32; 2])]) -> Vec<AnimationCurve> {
        let mut x = AnimationCurve::new();
        let mut y = AnimationCurve::new();
        let mut z = AnimationCurve::new();
        let mut w = AnimationCurve::new();
        for &(frame, position) in frames {
            x.set_key(frame, f64::from(position[0]), InterpMode::Linear);
            y.set_key(frame, f64::from(position[1]), InterpMode::Linear);
            z.set_key(frame, 0.0, InterpMode::Linear);
            w.set_key(frame, 0.0, InterpMode::Linear);
        }
        vec![x, y, z, w]
    }

    fn export_test_dag(transform_mode: &str) -> (Dag, NodeId) {
        use tanova_kernel::ProjectFormat;
        let mut dag = Dag::new();
        dag.set_project_format(Some(ProjectFormat::new(256, 256)));
        let tracker = NodeId(1);
        dag.add_node_at(tracker, "Tracker", 10.0, 20.0)
            .expect("add Tracker");
        dag.set_knob(tracker, "transform", KnobValue::Text(transform_mode.into()))
            .expect("set transform");
        let refs = [
            [32.0f32, 32.0f32],
            [224.0, 36.0],
            [220.0, 224.0],
            [36.0, 216.0],
        ];
        let currents = [
            [(36.0f32, 30.0f32), (44.0, 26.0), (52.0, 22.0)],
            [(230.0, 38.0), (236.0, 42.0), (242.0, 46.0)],
            [(224.0, 230.0), (230.0, 238.0), (236.0, 246.0)],
            [(30.0, 220.0), (26.0, 226.0), (22.0, 232.0)],
        ];
        for index in 0..4 {
            let track = index + 1;
            dag.set_knob(
                tracker,
                format!("track{track}_enable"),
                KnobValue::Bool(true),
            )
            .expect("enable track");
            dag.set_knob(
                tracker,
                format!("track{track}_ref"),
                KnobValue::Color([refs[index][0], refs[index][1], 0.0, 0.0]),
            )
            .expect("set ref");
            dag.set_knob(tracker, format!("track{track}_t"), KnobValue::Bool(true))
                .expect("t");
            dag.set_knob(tracker, format!("track{track}_r"), KnobValue::Bool(true))
                .expect("r");
            dag.set_knob(tracker, format!("track{track}_s"), KnobValue::Bool(true))
                .expect("s");
            let frames = [
                (1.0, [currents[index][0].0, currents[index][0].1]),
                (2.0, [currents[index][1].0, currents[index][1].1]),
                (3.0, [currents[index][2].0, currents[index][2].1]),
            ];
            dag.apply_command(UndoableCommand::SetKnobCurve {
                node: tracker,
                name: format!("track{track}"),
                curves: exported_curve_keys(&frames),
                previous: Vec::new(),
            })
            .expect("set track curve");
        }
        (dag, tracker)
    }

    #[test]
    fn tracker_export_all_four_kinds_match_tracker_node_output() {
        let source = patterned_raster("source", 256, 256, 0.0, 0.0);
        let cases = [
            (
                "match_move",
                TrackerExportKind::TransformMatchMove,
                "Transform",
            ),
            (
                "stabilize",
                TrackerExportKind::TransformStabilize,
                "Transform",
            ),
            (
                "corner_pin_match",
                TrackerExportKind::CornerPinMatchMove,
                "CornerPin2D",
            ),
            (
                "corner_pin_stabilize",
                TrackerExportKind::CornerPinStabilize,
                "CornerPin2D",
            ),
        ];
        for (mode, kind, expected_kind) in cases {
            let (mut dag, tracker) = export_test_dag(mode);
            dag.set_knob(tracker, "filter", KnobValue::Text("cubic".into()))
                .expect("set filter");
            let new_id = NodeId(9);
            let batch = build_tracker_export_batch(&dag, tracker, new_id, kind, (256, 256))
                .expect("build export batch");
            let applied = dag.apply_command(batch.clone()).expect("apply export");
            assert_eq!(dag.node(new_id).expect("new node").kind, expected_kind);
            let exported = dag.snapshot_node(new_id).expect("new snapshot");
            assert!((exported.x - 190.0).abs() < 1e-4);
            assert!((exported.y - 80.0).abs() < 1e-4);
            assert_eq!(
                dag.node(new_id).and_then(|node| node.knobs.get("filter")),
                Some(&KnobValue::Text("cubic".into()))
            );

            for frame in [1.0f64, 2.0, 3.0] {
                let mut ctx = EvalContext::new();
                ctx.insert(Time(frame));
                let tracker_knobs = dag
                    .resolve_node_knobs(tracker, &ctx)
                    .expect("resolve tracker");
                ctx.insert(tracker_knobs);
                let tracker_raster = TrackerNode::new()
                    .evaluate(&ctx, &[packet(source.clone())])
                    .expect("evaluate tracker")
                    .get::<Raster2D>()
                    .expect("tracker raster")
                    .clone();
                let mut export_ctx = EvalContext::new();
                export_ctx.insert(Time(frame));
                let export_knobs = dag
                    .resolve_node_knobs(new_id, &export_ctx)
                    .expect("resolve exported");
                export_ctx.insert(export_knobs);
                let exported_raster = if expected_kind == "Transform" {
                    crate::transform::TransformNode::new()
                        .evaluate(&export_ctx, &[packet(source.clone())])
                        .expect("evaluate Transform")
                        .get::<Raster2D>()
                        .expect("transform raster")
                        .clone()
                } else {
                    crate::corner_pin::CornerPinNode::new()
                        .evaluate(&export_ctx, &[packet(source.clone())])
                        .expect("evaluate CornerPin2D")
                        .get::<Raster2D>()
                        .expect("corner raster")
                        .clone()
                };
                for (x, y) in [(80, 80), (128, 128), (176, 132), (150, 100)] {
                    let expected = tracker_raster.sample_rgba(x, y);
                    let actual = exported_raster.sample_rgba(x, y);
                    for column in 0..4 {
                        assert!(
                            (actual[column] - expected[column]).abs() < 0.08,
                            "{mode} ({x},{y}) frame {frame} col {column}: expected {expected:?}, got {actual:?}"
                        );
                    }
                }
            }

            dag.undo_command(&applied)
                .expect("single undo export batch");
            assert!(
                dag.node(new_id).is_none(),
                "{mode} export must undo in a single step"
            );
        }
    }

    #[test]
    fn tracker_export_unwraps_rotation_across_half_turn() {
        use tanova_kernel::ProjectFormat;
        let mut dag = Dag::new();
        dag.set_project_format(Some(ProjectFormat::new(256, 256)));
        let tracker = NodeId(1);
        dag.add_node_at(tracker, "Tracker", 0.0, 0.0)
            .expect("add Tracker");
        dag.set_knob(tracker, "transform", KnobValue::Text("match_move".into()))
            .expect("mode");
        // Two tracks rotating around (128,128): 170 deg at frame 1, 190 deg at frame 2.
        let center = (128.0f64, 128.0f64);
        let base = [(-60.0f64, -40.0), (60.0, 40.0)];
        for (index, offset) in base.iter().enumerate() {
            let track = index + 1;
            dag.set_knob(
                tracker,
                format!("track{track}_enable"),
                KnobValue::Bool(true),
            )
            .expect("enable");
            dag.set_knob(
                tracker,
                format!("track{track}_ref"),
                KnobValue::Color([
                    (center.0 + offset.0) as f32,
                    (center.1 + offset.1) as f32,
                    0.0,
                    0.0,
                ]),
            )
            .expect("ref");
            dag.set_knob(tracker, format!("track{track}_t"), KnobValue::Bool(true))
                .expect("t");
            dag.set_knob(tracker, format!("track{track}_r"), KnobValue::Bool(true))
                .expect("r");
            let mut x = AnimationCurve::new();
            let mut y = AnimationCurve::new();
            for (frame, degrees) in [(1.0f64, 170.0f64), (2.0, 190.0)] {
                let radians = degrees.to_radians();
                let x_value = center.0 + offset.0 * radians.cos() - offset.1 * radians.sin();
                let y_value = center.1 + offset.0 * radians.sin() + offset.1 * radians.cos();
                x.set_key(frame, x_value, InterpMode::Linear);
                y.set_key(frame, y_value, InterpMode::Linear);
            }
            dag.apply_command(UndoableCommand::SetKnobCurve {
                node: tracker,
                name: format!("track{track}"),
                curves: vec![x, y],
                previous: Vec::new(),
            })
            .expect("curve");
        }
        let batch = build_tracker_export_batch(
            &dag,
            tracker,
            NodeId(7),
            TrackerExportKind::TransformMatchMove,
            (256, 256),
        )
        .expect("batch");
        dag.apply_command(batch).expect("apply");
        let mut ctx = EvalContext::new();
        ctx.insert(Time(2.0));
        let knobs = dag.resolve_node_knobs(NodeId(7), &ctx).expect("knobs");
        let rotate = match knobs.get("rotate") {
            Some(KnobValue::Float(value)) => *value,
            other => panic!("expected rotate curve value, got {other:?}"),
        };
        assert!(
            (rotate - 190.0).abs() < 0.5,
            "rotation must unwrap continuously, got {rotate}"
        );
    }
}
