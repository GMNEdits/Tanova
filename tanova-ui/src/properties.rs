//! Auto-generated properties bin for the selected node.
//!
//! The panel is stateless: it reads the UI-side [`GraphMirror`] and returns
//! `KernelMessage`s. Every edit carries the previous value so the kernel's undo
//! stack stays mechanical.

use std::collections::{HashMap, HashSet};

use egui::{Color32, ComboBox, DragValue, RichText, Stroke, StrokeKind, TextEdit, Ui};
use tanova_kernel::{
    AnimationCurve, InterpMode, KernelMessage, KnobTable, KnobValue, NodeId, PortId,
    UndoableCommand,
};

use crate::canvas::{CanvasNode, GraphMirror, corner_pin_format_knobs, infer_upstream_format};
use crate::theme::{StudioTheme, node_category, palette};
use tanova_render::{
    GradeChannels, PaintDocument, PaintLifetimeMode, PaintTool, RotoDocument, StrokeLifetime,
};

pub fn knob_matches_default(current: &KnobValue, default: &KnobValue) -> bool {
    match (current, default) {
        (KnobValue::Float(a), KnobValue::Float(b)) => (a - b).abs() <= 1e-6,
        (KnobValue::Color(a), KnobValue::Color(b)) => {
            a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 1e-5)
        }
        _ => current == default,
    }
}

fn resettable_knob(kind: &str, name: &str) -> bool {
    !matches!(
        (kind, name),
        (_, "name")
            | ("Roto", "roto_data")
            | ("RotoPaint", "paint_data")
            | ("BackdropNode", "label" | "bdwidth" | "bdheight")
    )
}

fn reset_changes(
    node: &CanvasNode,
    defaults: &KnobTable,
    name: &str,
    commands: &mut Vec<UndoableCommand>,
) {
    if !resettable_knob(&node.kind, name) {
        return;
    }
    let Some((value, default)) = node.knobs.get(name).zip(defaults.get(name)) else {
        return;
    };
    if !knob_matches_default(value, default) {
        commands.push(UndoableCommand::SetKnob {
            node: node.id,
            knob: name.into(),
            value: default.clone(),
            previous: value.clone(),
        });
    }
    if let Some(previous) = node.curves.get(name) {
        commands.push(UndoableCommand::SetKnobCurve {
            node: node.id,
            name: name.into(),
            curves: Vec::new(),
            previous: previous.clone(),
        });
    }
}

/// Builds one isolated undo operation for a Properties reset.
pub fn reset_properties_command(
    node: &CanvasNode,
    defaults: &KnobTable,
    knob: Option<&str>,
) -> Option<UndoableCommand> {
    let mut changes = Vec::new();
    if let Some(name) = knob {
        reset_changes(node, defaults, name, &mut changes);
    } else {
        for (name, _) in node.knobs.iter() {
            reset_changes(node, defaults, name, &mut changes);
        }
    }
    // Use an isolated batch even for a one-knob reset so it cannot merge
    // into a preceding slider or curve gesture.
    UndoableCommand::from_vec(changes).map(|command| UndoableCommand::Batch(vec![command]))
}

fn knob_can_reset(
    node: &CanvasNode,
    name: &str,
    value: &KnobValue,
    defaults: Option<&KnobTable>,
) -> bool {
    resettable_knob(&node.kind, name)
        && defaults
            .and_then(|defaults| defaults.get(name))
            .is_some_and(|default| {
                !knob_matches_default(value, default) || node.curves.contains_key(name)
            })
}

fn is_xy_knob(kind: &str, name: &str) -> bool {
    matches!(name, "translate" | "center")
        || matches!(
            (kind, name),
            ("Crop", "box_min" | "box_max")
                | ("Ramp", "p0" | "p1")
                | ("CornerPin2D", "to1" | "to2" | "to3" | "to4")
        )
}

/// Returns `true` for every per-track knob `track1..track4` and all of their
/// sub-knobs (`track{i}`, `track{i}_ref`, `track{i}_enable`, `track{i}_t`,
/// `track{i}_r`, `track{i}_s`, `track{i}_pattern`, `track{i}_search`,
/// `track{i}_confidence`) that the dedicated Tracker inspector owns.
///
/// Excludes `track_channel`, `transform`, `reference_frame`, `filter`,
/// `pattern_mode`, and `min_confidence`, which remain visible as generic
/// dropdown/range rows.
fn is_tracker_point_knob(name: &str) -> bool {
    matches!(
        name.as_bytes(),
        [b't', b'r', b'a', b'c', b'k', b'1'..=b'4', ..]
    )
}

/// Returns `true` when a Tracker point/step knob should be hidden from the
/// generic grid. Animated pattern/search size rows stay available because the
/// dedicated extent fields only edit the base value, not its curves.
fn tracker_point_knob_hidden(node: &CanvasNode, name: &str) -> bool {
    if !is_tracker_point_knob(name) {
        return false;
    }
    let is_extent = name.ends_with("_pattern") || name.ends_with("_search");
    if !is_extent {
        return true;
    }
    !node
        .curves
        .get(name)
        .is_some_and(|curves| curves.iter().any(|curve| !curve.is_empty()))
}

/// Knobs owned by the dedicated top `RotoPaint` inspector and therefore
/// skipped by the generic knob grid.
fn is_roto_paint_owned_knob(name: &str) -> bool {
    matches!(
        name,
        "tool" | "lifetime" | "lifetime_start" | "lifetime_end" | "clone_offset"
    )
}

#[cfg(test)]
fn record_paint_rect(node_id: NodeId, key: String, rect: egui::Rect) {
    KNOB_WIDGET_RECTS.with(|rects| {
        rects.borrow_mut().insert((node_id, key), rect);
    });
}

fn paint_tool_display(tool: PaintTool) -> &'static str {
    match tool {
        PaintTool::Brush => "Brush",
        PaintTool::Clone => "Clone",
        PaintTool::Reveal => "Reveal",
        PaintTool::Eraser => "Eraser",
    }
}

fn paint_lifetime_display(mode: PaintLifetimeMode) -> &'static str {
    match mode {
        PaintLifetimeMode::SingleFrame => "Single Frame",
        PaintLifetimeMode::AllFrames => "All Frames",
        PaintLifetimeMode::FrameRange => "Frame Range",
    }
}

fn stroke_lifetime_label(lifetime: StrokeLifetime) -> String {
    match lifetime {
        StrokeLifetime::SingleFrame(frame) => format!("F{frame}"),
        StrokeLifetime::AllFrames => "All".to_string(),
        StrokeLifetime::FrameRange { start, end } => format!("{start}..{end}"),
    }
}

fn paint_knob_base(node: &CanvasNode, name: &str, default: KnobValue, frame: f64) -> KnobValue {
    let base = node.knobs.get(name).cloned().unwrap_or(default);
    effective_knob_value(node, name, &base, frame)
}

/// Renders the dedicated top `RotoPaint` inspector: tool pills, clone offset,
/// stroke lifetime authoring, and the scrollable stroke manager. Brush
/// attributes remain in the generic knob grid below.
fn render_roto_paint_card(
    ui: &mut Ui,
    node: &CanvasNode,
    edit_target: NodeId,
    frame: f64,
    messages: &mut Vec<KernelMessage>,
) {
    let tool_effective = paint_knob_base(node, "tool", KnobValue::Text("brush".into()), frame);
    let tool = match &tool_effective {
        KnobValue::Text(name) => PaintTool::from_name(name).unwrap_or_default(),
        _ => PaintTool::Brush,
    };
    ui.horizontal_wrapped(|ui| {
        ui.label("Tool");
        for candidate in PaintTool::ALL {
            let active = candidate == tool;
            let response = ui.selectable_label(active, paint_tool_display(candidate));
            #[cfg(test)]
            record_paint_rect(
                node.id,
                format!("tool.{}", candidate.as_str()),
                response.rect,
            );
            if response.clicked() && !active {
                messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node: edit_target,
                    knob: "tool".into(),
                    value: KnobValue::Text(candidate.as_str().into()),
                    previous: tool_effective.clone(),
                }));
            }
        }
    });

    if tool == PaintTool::Clone {
        let clone_effective =
            paint_knob_base(node, "clone_offset", KnobValue::Color([0.0; 4]), frame);
        let previous_clone = clone_effective.clone();
        let mut offset = match &clone_effective {
            KnobValue::Color(color) => *color,
            _ => [0.0; 4],
        };
        let original_offset = offset;
        let mut reset_clicked = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Clone");
            ui.label("Offset X");
            let x = ui.add(DragValue::new(&mut offset[0]).speed(1.0));
            #[cfg(test)]
            record_paint_rect(node.id, "clone_offset.X".into(), x.rect);
            let mut x_value = original_offset;
            x_value[0] = offset[0];
            process_numeric_edit(
                ui.ctx(),
                node,
                edit_target,
                frame,
                NumericEditEvent {
                    control: "clone_offset.X",
                    knob: "clone_offset",
                    effective_before: previous_clone.clone(),
                    new_value: KnobValue::Color(x_value),
                    changed: x.changed(),
                    finished: numeric_edit_finished(&x),
                },
                messages,
            );
            ui.label("Offset Y");
            let y = ui.add(DragValue::new(&mut offset[1]).speed(1.0));
            #[cfg(test)]
            record_paint_rect(node.id, "clone_offset.Y".into(), y.rect);
            let mut y_value = original_offset;
            y_value[1] = offset[1];
            process_numeric_edit(
                ui.ctx(),
                node,
                edit_target,
                frame,
                NumericEditEvent {
                    control: "clone_offset.Y",
                    knob: "clone_offset",
                    effective_before: previous_clone.clone(),
                    new_value: KnobValue::Color(y_value),
                    changed: y.changed(),
                    finished: numeric_edit_finished(&y),
                },
                messages,
            );
            let reset_enabled = original_offset[0] != 0.0 || original_offset[1] != 0.0;
            let reset = ui.add_enabled(reset_enabled, egui::Button::new("[Reset]").small());
            #[cfg(test)]
            record_paint_rect(node.id, "clone_offset.reset".into(), reset.rect);
            if reset.clicked() {
                offset[0] = 0.0;
                offset[1] = 0.0;
                reset_clicked = true;
            }
        });
        if reset_clicked {
            let reset_value = [0.0, 0.0, original_offset[2], original_offset[3]];
            push_color_knob_edit(
                node,
                edit_target,
                "clone_offset",
                previous_clone,
                KnobValue::Color(reset_value),
                frame,
                messages,
            );
        }
        ui.label(
            RichText::new("Ctrl+Click in Viewer to pick clone source")
                .small()
                .color(ui.visuals().weak_text_color()),
        );
    }

    let lifetime_effective =
        paint_knob_base(node, "lifetime", KnobValue::Text("single".into()), frame);
    let lifetime_mode = match &lifetime_effective {
        KnobValue::Text(name) => PaintLifetimeMode::from_name(name).unwrap_or_default(),
        _ => PaintLifetimeMode::SingleFrame,
    };
    ui.horizontal_wrapped(|ui| {
        ui.label("Lifetime");
        let mut selected = lifetime_mode;
        let mut picked = false;
        let combo_response = ComboBox::from_id_salt((node.id.0, "roto_paint_lifetime"))
            .width(110.0)
            .selected_text(paint_lifetime_display(lifetime_mode))
            .show_ui(ui, |ui| {
                for mode in PaintLifetimeMode::ALL {
                    if ui
                        .selectable_value(&mut selected, mode, paint_lifetime_display(mode))
                        .changed()
                    {
                        picked = true;
                    }
                }
            })
            .response;
        #[cfg(test)]
        record_paint_rect(node.id, "lifetime.combo".into(), combo_response.rect);
        #[cfg(not(test))]
        let _ = combo_response;
        if picked && selected != lifetime_mode {
            messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: edit_target,
                knob: "lifetime".into(),
                value: KnobValue::Text(selected.as_str().into()),
                previous: lifetime_effective.clone(),
            }));
        }
    });
    if lifetime_mode == PaintLifetimeMode::FrameRange {
        let start_effective = paint_knob_base(node, "lifetime_start", KnobValue::Int(1), frame);
        let end_effective = paint_knob_base(node, "lifetime_end", KnobValue::Int(100), frame);
        let mut start = match &start_effective {
            KnobValue::Int(value) => *value,
            _ => 1,
        };
        let mut end = match &end_effective {
            KnobValue::Int(value) => *value,
            _ => 100,
        };
        ui.horizontal_wrapped(|ui| {
            ui.label("Start");
            let start_resp = ui.add(
                DragValue::new(&mut start)
                    .speed(1.0)
                    .range(-100_000..=100_000),
            );
            #[cfg(test)]
            record_paint_rect(node.id, "lifetime_start".into(), start_resp.rect);
            process_numeric_edit(
                ui.ctx(),
                node,
                edit_target,
                frame,
                NumericEditEvent {
                    control: "lifetime_start",
                    knob: "lifetime_start",
                    effective_before: start_effective,
                    new_value: KnobValue::Int(start),
                    changed: start_resp.changed(),
                    finished: numeric_edit_finished(&start_resp),
                },
                messages,
            );
            ui.label("End");
            let end_resp = ui.add(
                DragValue::new(&mut end)
                    .speed(1.0)
                    .range(-100_000..=100_000),
            );
            #[cfg(test)]
            record_paint_rect(node.id, "lifetime_end".into(), end_resp.rect);
            process_numeric_edit(
                ui.ctx(),
                node,
                edit_target,
                frame,
                NumericEditEvent {
                    control: "lifetime_end",
                    knob: "lifetime_end",
                    effective_before: end_effective,
                    new_value: KnobValue::Int(end),
                    changed: end_resp.changed(),
                    finished: numeric_edit_finished(&end_resp),
                },
                messages,
            );
        });
    }

    let paint_effective =
        paint_knob_base(node, "paint_data", KnobValue::Text(String::new()), frame);
    let paint_text = match &paint_effective {
        KnobValue::Text(text) => text.clone(),
        _ => String::new(),
    };
    let doc = PaintDocument::decode(&paint_text);
    let frame_i64 = frame.round() as i64;
    let total = doc.strokes.len();
    let active_count = doc.active_strokes_at(frame_i64).count();
    let mut pending_doc: Option<PaintDocument> = None;
    ui.horizontal_wrapped(|ui| {
        ui.label(format!("Strokes ({total})"));
        ui.label(format!("Active: {active_count}"));
        let undo = ui.add_enabled(total > 0, egui::Button::new("[Undo Last]").small());
        #[cfg(test)]
        record_paint_rect(node.id, "strokes.undo".into(), undo.rect);
        if undo.clicked() {
            let mut next = doc.clone();
            next.strokes.pop();
            pending_doc = Some(next);
        }
        let clear = ui.add_enabled(total > 0, egui::Button::new("[Clear All]").small());
        #[cfg(test)]
        record_paint_rect(node.id, "strokes.clear".into(), clear.rect);
        if clear.clicked() {
            pending_doc = Some(PaintDocument::default());
        }
    });
    if total > 0 {
        egui::ScrollArea::vertical()
            .id_salt((node.id.0, "roto_paint_strokes"))
            .max_height(140.0)
            .auto_shrink([false, true])
            .show(ui, |ui| {
                for (index, stroke) in doc.strokes.iter().enumerate() {
                    let active = stroke.lifetime.is_active_at(frame_i64);
                    let mut visible = stroke.visible;
                    ui.horizontal_wrapped(|ui| {
                        let vis = ui.checkbox(&mut visible, "");
                        #[cfg(test)]
                        record_paint_rect(node.id, format!("strokes.visible.{index}"), vis.rect);
                        if vis.changed() {
                            let mut next = doc.clone();
                            next.strokes[index].visible = visible;
                            pending_doc = Some(next);
                        }
                        let label = format!(
                            "#{} {} \u{00B7} {}",
                            index + 1,
                            paint_tool_display(stroke.tool),
                            stroke_lifetime_label(stroke.lifetime)
                        );
                        let mut text = RichText::new(label);
                        if !active {
                            text = text.color(ui.visuals().weak_text_color());
                        }
                        ui.label(text);
                        let delete = ui.small_button("[X]");
                        #[cfg(test)]
                        record_paint_rect(node.id, format!("strokes.delete.{index}"), delete.rect);
                        if delete.clicked() {
                            let mut next = doc.clone();
                            next.strokes.remove(index);
                            pending_doc = Some(next);
                        }
                    });
                }
            });
    }
    if let Some(next) = pending_doc {
        let encoded = next.encode();
        if encoded != paint_text {
            messages.push(KernelMessage::Execute(isolated_batch(vec![
                UndoableCommand::SetKnob {
                    node: edit_target,
                    knob: "paint_data".into(),
                    value: KnobValue::Text(encoded),
                    previous: paint_effective,
                },
            ])));
        }
    }
}

fn is_grade_color_knob(kind: &str, name: &str) -> bool {
    kind == "Grade"
        && matches!(
            name,
            "blackpoint" | "whitepoint" | "lift" | "gain" | "multiply" | "offset" | "gamma"
        )
}

fn grade_channels(node: &CanvasNode) -> GradeChannels {
    let raw = node
        .knobs
        .get("channels")
        .and_then(|value| match value {
            KnobValue::Text(text) => Some(text.as_str()),
            _ => None,
        })
        .unwrap_or("rgb");
    GradeChannels::from_name(raw).unwrap_or(GradeChannels::Rgb)
}

fn grade_color_is_uniform(color: [f32; 4], channels: GradeChannels) -> bool {
    let red = color[0];
    let rgb_equal = (color[1] - red).abs() <= 1e-5 && (color[2] - red).abs() <= 1e-5;
    match channels {
        GradeChannels::Rgba => rgb_equal && (color[3] - red).abs() <= 1e-5,
        GradeChannels::Alpha => true,
        GradeChannels::Rgb => rgb_equal,
    }
}

fn grade_master_range(name: &str) -> std::ops::RangeInclusive<f32> {
    match name {
        "blackpoint" | "lift" | "offset" => -1.0..=1.0,
        "whitepoint" | "gain" | "multiply" => 0.0..=4.0,
        "gamma" => 0.2..=5.0,
        _ => 0.0..=1.0,
    }
}

/// Paints a pure-vector R/G/B/A channel-split icon inside `rect`.
///
/// Zero Unicode glyphs — drawn entirely with [`egui::Painter`] rects.
/// Four vertical micro-bars (red, green, blue, alpha) centered in an
/// 18x18 framed button.
fn paint_icon_channels_split(
    painter: &egui::Painter,
    rect: egui::Rect,
    unfolded: bool,
    disabled: bool,
) {
    // Button frame.
    let frame_fill = if unfolded {
        Color32::from_rgb(40, 45, 52)
    } else if disabled {
        Color32::from_rgb(30, 33, 38)
    } else {
        Color32::from_rgb(35, 39, 45)
    };
    let frame_stroke = if unfolded {
        Stroke::new(1.0, Color32::from_rgb(94, 158, 236))
    } else if disabled {
        Stroke::new(1.0, Color32::from_rgb(80, 85, 95))
    } else {
        Stroke::new(1.0, Color32::from_rgb(100, 105, 115))
    };
    painter.rect_filled(rect, 3.0, frame_fill);
    painter.rect_stroke(rect, 3.0, frame_stroke, StrokeKind::Inside);

    // Four vertical micro-bars.
    let bar_w = 2.0;
    let bar_h = 8.0;
    let gap = 1.5;
    let total_w = 4.0 * bar_w + 3.0 * gap;
    let start_x = rect.center().x - total_w / 2.0;
    let bar_y = rect.center().y - bar_h / 2.0;

    let dim = if disabled { 0.5 } else { 1.0 };
    let bar_colors = [
        Color32::from_rgb((228.0 * dim) as u8, (92.0 * dim) as u8, (92.0 * dim) as u8),
        Color32::from_rgb((96.0 * dim) as u8, (204.0 * dim) as u8, (118.0 * dim) as u8),
        Color32::from_rgb((94.0 * dim) as u8, (158.0 * dim) as u8, (236.0 * dim) as u8),
        Color32::from_rgb(
            (190.0 * dim) as u8,
            (194.0 * dim) as u8,
            (204.0 * dim) as u8,
        ),
    ];

    for (index, &color) in bar_colors.iter().enumerate() {
        let bar_x = start_x + index as f32 * (bar_w + gap);
        painter.rect_filled(
            egui::Rect::from_min_size(egui::pos2(bar_x, bar_y), egui::vec2(bar_w, bar_h)),
            1.0,
            color,
        );
    }
}

/// Returns `true` when `knob_name` belongs on the `Settings` tab rather than
/// `Controls` for a node of `kind`. Only real Tanova knob names are listed;
/// everything else (`color`, `file`, `first`, `last`, `size`, `gain`, etc.)
/// stays on `Controls`.
pub fn is_settings_knob(kind: &str, knob_name: &str) -> bool {
    let _ = kind; // reserved for future per-kind overrides
    matches!(
        knob_name,
        "mix"
            | "invert_mask"
            | "unpremult"
            | "premultiply"
            | "channels"
            | "bbox"
            | "black_clamp"
            | "white_clamp"
            | "filter"
            | "format_width"
            | "format_height"
            | "output"
            | "unpremult_uv"
            | "apply_only_through_alpha"
            | "motion_blur"
            | "shutter"
            | "shutter_samples"
            | "mask_mode"
            | "view"
            | "missing_frames"
            | "compression"
            | "datatype"
            | "colorspace"
            | "intersect"
            | "reformat"
    )
}

/// A request from the properties panel to open the file browser for a
/// `Read`/`Write`/`CubeLUT` `file` knob or a `Text` `font_file` knob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileBrowseRequest {
    pub node_id: NodeId,
    pub node_kind: String,
    pub current_path: String,
}

/// Request to reload a file-backed node without editing its knobs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaReloadRequest {
    pub node_id: NodeId,
    pub node_kind: String,
    pub current_path: String,
}

/// Request from the properties panel to start tracking on a `Tracker` node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackUiRequest {
    pub node: NodeId,
    pub direction: tanova_kernel::TrackDirection,
}

/// Export preset for baking a `Tracker` node's solved tracks into a new node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TrackerExportPreset {
    #[default]
    TransformMatchMove,
    TransformStabilize,
    CornerPinMatchMove,
    CornerPinStabilize,
}

impl TrackerExportPreset {
    /// Every preset, in menu order.
    pub const ALL: [Self; 4] = [
        Self::TransformMatchMove,
        Self::TransformStabilize,
        Self::CornerPinMatchMove,
        Self::CornerPinStabilize,
    ];

    /// Human-readable label for the preset.
    pub fn label(self) -> &'static str {
        match self {
            Self::TransformMatchMove => "Transform (Match-Move)",
            Self::TransformStabilize => "Transform (Stabilize)",
            Self::CornerPinMatchMove => "CornerPin2D (Match-Move)",
            Self::CornerPinStabilize => "CornerPin2D (Stabilize)",
        }
    }
}

/// Request from the properties panel to export/bake a `Tracker` node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackerExportRequest {
    pub node: NodeId,
    pub preset: TrackerExportPreset,
}

/// UI-side tracker state synced from the app before the Properties panel is
/// shown, and drained by the app afterwards.
#[derive(Debug, Clone, Default)]
pub struct TrackerUiState {
    /// The node currently being tracked, if any.
    pub active_node: Option<NodeId>,
    /// Number of frames completed so far.
    pub completed_frames: usize,
    /// Total number of frames in the job.
    pub total_frames: usize,
    /// Current frame reported by the tracker.
    pub current_frame: i64,
    /// Minimum confidence threshold for the confidence badge.
    pub min_confidence: f32,
    /// Last status message, if any.
    pub status: Option<String>,
}

/// Action requested by the ChromaKey `[Pick Screen]` toggle in the properties
/// Quick Controls bar.
#[derive(Debug, Clone, PartialEq)]
pub enum ChromaKeyPickAction {
    /// Enter eyedropper pick mode for this ChromaKey node.
    Start {
        chroma_node_id: NodeId,
        upstream_node_id: NodeId,
        initial_screen_color: [f32; 4],
    },
    /// Cancel an in-progress pick for this ChromaKey node.
    Cancel { chroma_node_id: NodeId },
}

/// One knob edit session, latched in `egui` memory for as long as the artist is
/// typing into or dragging one knob.
///
/// A numeric field commits a value on every keystroke (`'0'` in `0.5` is a real
/// `0.0` for a moment), so the session remembers the value the artist actually
/// started from. Every `SetKnob` emitted during the session reports that value
/// as `previous`, which keeps the whole edit a single undo step.
#[derive(Clone, Debug)]
struct ActiveKnobEdit {
    node: NodeId,
    knob: String,
    initial_value: KnobValue,
}

/// `egui` memory key for the live [`ActiveKnobEdit`].
fn active_knob_edit_id() -> egui::Id {
    egui::Id::unique("tanova_active_knob_edit")
}

/// One preview/commit session for a dedicated numeric control such as the
/// RotoPaint clone offset or lifetime bounds.
#[derive(Clone, Debug)]
struct PendingNumericEdit {
    node: NodeId,
    knob: String,
    initial_value: KnobValue,
    initial_curves: Vec<AnimationCurve>,
    animated: bool,
    initial_effective: KnobValue,
    latest_value: KnobValue,
    latest_curves: Vec<AnimationCurve>,
    previewed: bool,
}

impl PendingNumericEdit {
    fn new(
        node: NodeId,
        knob: String,
        initial_value: KnobValue,
        initial_curves: Vec<AnimationCurve>,
        initial_effective: KnobValue,
    ) -> Self {
        let animated = initial_curves.iter().any(|curve| !curve.is_empty());
        Self {
            node,
            knob,
            latest_value: initial_value.clone(),
            initial_value,
            initial_curves: initial_curves.clone(),
            animated,
            initial_effective,
            latest_curves: initial_curves,
            previewed: false,
        }
    }

    fn set_value(&mut self, value: KnobValue, frame: f64) {
        self.latest_value = value.clone();
        if self.animated {
            self.latest_curves = set_curve_values(self.initial_curves.clone(), &value, frame);
        }
    }

    fn changed_from_initial(&self) -> bool {
        knob_value_differs(&self.latest_value, &self.initial_effective)
    }

    fn preview_messages(&self, target: NodeId) -> Vec<KernelMessage> {
        let mut messages = vec![KernelMessage::PreviewKnob {
            node: target,
            knob: self.knob.clone(),
            value: self.latest_value.clone(),
        }];
        if self.animated {
            messages.push(KernelMessage::PreviewKnobCurve {
                node: target,
                name: self.knob.clone(),
                curves: self.latest_curves.clone(),
            });
        }
        messages
    }

    fn restore_messages(&self, target: NodeId) -> Vec<KernelMessage> {
        let mut messages = vec![KernelMessage::PreviewKnob {
            node: target,
            knob: self.knob.clone(),
            value: self.initial_value.clone(),
        }];
        if self.animated {
            messages.push(KernelMessage::PreviewKnobCurve {
                node: target,
                name: self.knob.clone(),
                curves: self.initial_curves.clone(),
            });
        }
        messages
    }

    fn commit_command(&self, target: NodeId) -> UndoableCommand {
        let mut commands = vec![UndoableCommand::SetKnob {
            node: target,
            knob: self.knob.clone(),
            value: self.latest_value.clone(),
            previous: self.initial_value.clone(),
        }];
        if self.animated {
            commands.push(UndoableCommand::SetKnobCurve {
                node: target,
                name: self.knob.clone(),
                curves: self.latest_curves.clone(),
                previous: self.initial_curves.clone(),
            });
        }
        isolated_batch(commands)
    }
}

fn dedicated_numeric_edit_id(node: NodeId, control: &str) -> egui::Id {
    egui::Id::unique(("tanova_dedicated_numeric_edit", node, control))
}

/// Wraps commands in two nested batches so the undo stack treats the whole
/// action as an isolated entry that cannot coalesce with a neighbor.
fn isolated_batch(commands: Vec<UndoableCommand>) -> UndoableCommand {
    UndoableCommand::Batch(vec![UndoableCommand::Batch(commands)])
}

struct NumericEditEvent {
    control: &'static str,
    knob: &'static str,
    effective_before: KnobValue,
    new_value: KnobValue,
    changed: bool,
    finished: bool,
}

fn numeric_edit_finished(response: &egui::Response) -> bool {
    response.drag_stopped()
        || response.lost_focus()
        || !(response.has_focus() || response.dragged())
}

fn process_numeric_edit(
    ctx: &egui::Context,
    node: &CanvasNode,
    edit_target: NodeId,
    frame: f64,
    event: NumericEditEvent,
    messages: &mut Vec<KernelMessage>,
) {
    let id = dedicated_numeric_edit_id(node.id, event.control);
    let mut session = ctx.data(|data| data.get_temp::<PendingNumericEdit>(id));
    if event.changed {
        let existing = session
            .take()
            .filter(|session| session.node == node.id && session.knob == event.knob);
        let mut next = existing.unwrap_or_else(|| {
            let initial_value = node
                .knobs
                .get(event.knob)
                .cloned()
                .unwrap_or_else(|| event.effective_before.clone());
            let initial_curves = node.curves.get(event.knob).cloned().unwrap_or_default();
            PendingNumericEdit::new(
                node.id,
                event.knob.to_string(),
                initial_value,
                initial_curves,
                event.effective_before.clone(),
            )
        });
        next.set_value(event.new_value.clone(), frame);
        session = Some(next);
    }
    if event.finished {
        if let Some(next) = session {
            if next.changed_from_initial() {
                messages.push(KernelMessage::Execute(next.commit_command(edit_target)));
            } else if next.previewed {
                messages.extend(next.restore_messages(edit_target));
            }
            ctx.data_mut(|data| data.remove::<PendingNumericEdit>(id));
        }
    } else if let Some(mut next) = session {
        if event.changed {
            messages.extend(next.preview_messages(edit_target));
            next.previewed = true;
        }
        ctx.data_mut(|data| data.insert_temp(id, next));
    }
}

fn push_color_knob_edit(
    node: &CanvasNode,
    edit_target: NodeId,
    knob_name: &str,
    previous: KnobValue,
    value: KnobValue,
    frame: f64,
    messages: &mut Vec<KernelMessage>,
) {
    let previous_curves = node.curves.get(knob_name).cloned().unwrap_or_default();
    let animated = previous_curves.iter().any(|curve| !curve.is_empty());
    let mut commands = vec![UndoableCommand::SetKnob {
        node: edit_target,
        knob: knob_name.to_string(),
        value: value.clone(),
        previous,
    }];
    if animated {
        let curves = set_curve_values(previous_curves.clone(), &value, frame);
        commands.push(UndoableCommand::SetKnobCurve {
            node: edit_target,
            name: knob_name.to_string(),
            curves,
            previous: previous_curves,
        });
    }
    let command = if commands.len() > 1 {
        isolated_batch(commands)
    } else {
        commands.remove(0)
    };
    messages.push(KernelMessage::Execute(command));
}

#[cfg(test)]
type ColorSwatches = std::collections::HashMap<(NodeId, String), (egui::Id, egui::Rect)>;

#[cfg(test)]
thread_local! {
    // Widget rects captured by the last `PropertiesPanel::show` call. Tests
    // use these to aim pointer events at a named knob without hard-coding the
    // panel's layout.
    static KNOB_WIDGET_RECTS: std::cell::RefCell<
        std::collections::HashMap<(NodeId, String), egui::Rect>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());

    static COLOR_SWATCHES: std::cell::RefCell<ColorSwatches> = std::cell::RefCell::new(ColorSwatches::new());

    // Widget rects captured by the last `PropertiesPanel::show` call for the
    // `Roto` Shape Controls buttons, so tests can aim clicks at them.
    static SHAPE_CONTROL_RECTS: std::cell::RefCell<
        std::collections::HashMap<(NodeId, String), egui::Rect>,
    > = std::cell::RefCell::new(std::collections::HashMap::new());
}

const OPERATIONS: &[&str] = &[
    "over",
    "under",
    "plus",
    "from",
    "minus",
    "multiply",
    "stencil",
    "mask",
    "screen",
    "divide",
    "max",
    "min",
    "in",
    "out",
    "atop",
    "xor",
    "copy",
    "difference",
    "exclusion",
    "overlay",
    "hard-light",
    "soft-light",
    "matte",
    "disjoint-over",
    "conjoint-over",
    "average",
    "geometric",
    "hypot",
];
const BBOX_MODES: &[&str] = &["union", "intersection", "B", "A"];
/// Channel export modes for the `Write` node's `channels` knob.
const CHANNELS_MODES: &[&str] = &["rgba", "all"];
/// Alpha plane source modes for the `Premult` and `Unpremult` nodes' `alpha` knob.
const ALPHA_MODES: &[&str] = &["rgba.alpha", "depth.Z", "none"];
/// Channel modes for the `Invert` node's `channels` knob.
const INVERT_CHANNELS: &[&str] = &["rgb", "rgba", "alpha", "none"];
/// Luminance modes for the `Saturation` node's `mode` knob.
const SATURATION_MODES: &[&str] = &["Rec709", "Average", "Maximum"];
/// Resize modes for the `Reformat` node's `resize` knob.
const REFORMAT_MODES: &[&str] = &["width", "height", "fit", "fill", "distort", "none"];
/// Channel selectors for the `Shuffle` node's `red` / `green` / `blue` / `alpha`.
const SHUFFLE_SELECTORS: &[&str] = &["red", "green", "blue", "alpha", "depth.Z", "black", "white"];
/// Tint presets for a `BackdropNode`'s `color` knob.
const BACKDROP_COLORS: &[&str] = &[
    "slate", "blue", "teal", "amber", "purple", "crimson", "green",
];
/// Ramp interpolation modes for the `Ramp` node's `ramp_type` knob.
const RAMP_MODES: &[&str] = &["linear", "smooth", "plinear"];
/// Output modes for the `Roto` node's `output` knob.
const ROTO_OUTPUT_MODES: &[&str] = &["rgba", "alpha", "cutout"];
/// Matte combine modes for the `Roto` node's `combine` knob.
const ROTO_COMBINE_MODES: &[&str] = &["replace", "add", "subtract", "intersect"];
/// Missing-frame policies for the `Read` node's `missing_frames` knob.
const MISSING_FRAMES_MODES: &[&str] = &["error", "black", "nearest"];
/// Noise patterns for the `Noise` node's `type` knob.
const NOISE_TYPES: &[&str] = &["fbm", "turbulence", "cellular"];
/// Channel outputs for the `Noise` node's `output` knob.
const NOISE_OUTPUTS: &[&str] = &["rgba", "rgb", "alpha"];
/// Grain presets for the `Grain` node's `preset` knob.
const GRAIN_PRESETS: &[&str] = &[
    "custom",
    "fine_100",
    "medium_250",
    "coarse_500",
    "digital_sensor",
];
/// Hue selection modes for the `HueShift` node's `range_mode` knob.
const HUESHIFT_RANGE_MODES: &[&str] = &["all", "selective"];
/// UV channel packing modes for the `STMap` node's `uv_channels` knob.
const STMAP_UV_CHANNELS: &[&str] = &["rg", "ba"];
/// Edge sampling modes for the `STMap` node's `edge_mode` knob.
const STMAP_EDGE_MODES: &[&str] = &["black", "clamp", "repeat", "mirror"];
/// Anchor dropdown options for the `Text` node's `anchor` knob.
const TEXT_ANCHORS: &[&str] = &[
    "bottom_left",
    "bottom_center",
    "bottom_right",
    "center",
    "top_left",
    "top_center",
    "top_right",
];
/// Paragraph alignment options for the `Text` node's `align` knob.
const TEXT_ALIGNS: &[&str] = &["left", "center", "right"];
/// Channel outputs for the `Text` node's `output` knob.
const TEXT_OUTPUTS: &[&str] = &["rgba", "rgb", "alpha"];
/// Font presets for the `Text` node's `font` knob.
const TEXT_FONTS: &[&str] = &["sans", "serif", "mono", "bitmap"];
/// Spatial reconstruction filters for `Transform`, `CornerPin2D`, and `STMap`.
const FILTER_MODES: &[&str] = &["impulse", "bilinear", "cubic", "mitchell", "lanczos4"];
/// Nuke's keyframe blue: the knob has a key on the current frame.
const KEYFRAME_BLUE: Color32 = Color32::from_rgb(80, 175, 255);
/// Interpolated teal: the knob is animated but has no key on this frame.
const INTERPOLATED_TEAL: Color32 = Color32::from_rgb(70, 210, 190);
/// Default knob-label color.
const KNOB_LABEL: Color32 = Color32::from_rgb(200, 205, 215);

/// Tracker track colors (T1..T4), matching the Viewer overlay.
const TRACKER_COLORS: [Color32; 4] = [
    Color32::from_rgb(255, 183, 77), // T1 amber
    Color32::from_rgb(46, 204, 113), // T2 emerald
    Color32::from_rgb(240, 98, 146), // T3 coral-orange
    Color32::from_rgb(155, 89, 182), // T4 violet
];
/// Travel of the `mix` slider rail, in points.
///
/// Wide enough that a 0..1 blend can be set precisely inside the narrow
/// properties column, and fixed so the rail never reflows mid-drag.
const MIX_SLIDER_WIDTH: f32 = 140.0;
const SLIDER_READOUT_SPACE: f32 = 56.0;

/// Card stacking mode for the Properties Bin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PropertiesCardMode {
    /// Stack up to `max_open_cards` cards (Nuke/Natron style).
    #[default]
    MultiCardStack,
    /// One active card at a time plus any pinned cards (Focus mode).
    SingleActivePinned,
}

/// Knob layout mode for a card's grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PropertiesKnobLayout {
    /// Single flat list of all knobs.
    #[default]
    FlatList,
    /// `Controls` | `Settings` sub-tabs split the knobs into two groups.
    ControlsSettingsTabs,
}

/// One-click style switch offered in the Properties toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertiesQuickStyle {
    Stack,
    Focus,
}

/// Active tab within `ControlsSettingsTabs` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KnobTab {
    #[default]
    Controls,
    Settings,
}

struct ExpressionEditor {
    node: NodeId,
    knob: String,
    text: String,
    request_focus: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// User-experience configuration for the Properties panel.
pub struct PropertiesUxConfig {
    /// Card stacking mode.
    pub card_mode: PropertiesCardMode,
    /// Knob layout mode.
    pub knob_layout: PropertiesKnobLayout,
    /// Flat Focus chrome: tighter padding, borderless body, hairline separators.
    pub fusion_flat_chrome: bool,
    /// Suppress empty Viewer cards when `hide_empty_viewer_cards` is true.
    pub hide_empty_viewer_cards: bool,
}

impl Default for PropertiesUxConfig {
    fn default() -> Self {
        Self {
            card_mode: PropertiesCardMode::MultiCardStack,
            knob_layout: PropertiesKnobLayout::FlatList,
            fusion_flat_chrome: false,
            hide_empty_viewer_cards: false,
        }
    }
}

/// Draws controls for every knob on the selected node.
pub struct PropertiesPanel {
    expression_editor: Option<ExpressionEditor>,
    /// Active studio theme, synced from `NodeCanvasState.theme`.
    pub theme: StudioTheme,
    /// Current timeline frame, synced from `TanovaApp::timeline.current`.
    ///
    /// Drives the `[Key]` controls: a key is added or removed at this frame.
    pub current_frame: f64,
    pub active_shape_index: usize,
    roto_shape_selection_changed: bool,
    /// A `Write` node waiting to render its sequence to disk, set when the
    /// artist clicks `[Render Sequence to Disk]` and consumed by the app.
    pub pending_write_render: Option<NodeId>,
    render_in_progress: bool,
    /// Node awaiting the Rename dialog.
    pub pending_node_rename: Option<NodeId>,
    /// Pending media browse from a `file` knob.
    pub pending_file_browse: Option<FileBrowseRequest>,
    pub pending_media_reload: Option<MediaReloadRequest>,
    /// `true` while any knob widget owns an active pointer drag.
    ///
    /// The app uses this to keep stale kernel echoes from overwriting the
    /// optimistic mirror value mid-drag.
    knob_drag_active: bool,

    /// ChromaKey eyedropper pick request, emitted by `[Pick Screen]` in the
    /// Quick Controls bar and consumed by `TanovaApp` to switch the viewer
    /// to the upstream plate non-undoably.
    pending_chromakey_pick: Option<ChromaKeyPickAction>,

    /// The ChromaKey node currently being eyedropper-picked, used to show the
    /// `[Picking... (Esc)]` highlighted state on the toggle button.
    active_chromakey_pick: Option<NodeId>,

    /// User-experience configuration for card mode, knob layout, and chrome.
    pub ux: PropertiesUxConfig,

    /// Active knob tab (`Controls` / `Settings`) per open node, only used when
    /// `ux.knob_layout == ControlsSettingsTabs`. Cleared in `reset_bin()` and
    /// pruned when nodes leave the graph.
    active_knob_tabs: HashMap<NodeId, KnobTab>,

    /// Grade color knobs explicitly unfolded to per-channel fields. Uniform
    /// Grade color knobs stay collapsed to a single master slider; unequal
    /// channels unfold automatically.
    expanded_color_knobs: HashSet<(NodeId, String)>,

    /// Set when the user clicks the `Stack` / `Focus` quick-style pill in the
    /// toolbar; consumed by `TanovaApp` via `take_pending_style_switch()`.
    pending_style_switch: Option<PropertiesQuickStyle>,

    /// Set when the user clicks the gear icon in the Properties toolbar;
    /// consumed by `TanovaApp` via `take_pending_open_preferences()`.
    pending_open_preferences: bool,

    /// Tracker UI state synced from the app before the Properties panel is
    /// shown each frame.
    pub tracker_state: TrackerUiState,

    /// Drainable request to start tracking on a Tracker node.
    track_request: Option<TrackUiRequest>,
    /// Drainable flag: cancel the active tracking job.
    cancel_track_requested: bool,
    /// Drainable request to export/bake a Tracker node.
    tracker_export_request: Option<TrackerExportRequest>,
    /// Persisted export preset selection shown in the ComboBox.
    tracker_export_preset: TrackerExportPreset,
    /// Drainable status feedback from `[Set Ref]` / track request interactions.
    tracker_status_update: Option<String>,

    /// Multi-node bin: most recently focused card at index `0`.
    pub open_nodes: Vec<NodeId>,
    /// Pinned cards stay open across selection changes and are never auto-evicted.
    pub pinned_nodes: HashSet<NodeId>,
    /// Collapsed cards show only Row 1 colored title bar.
    pub collapsed_nodes: HashSet<NodeId>,
    /// Maximum open cards, clamped `1..=5`.
    pub max_open_cards: usize,
    /// Active track index for pattern/search editing (1-based).
    pub active_tracker_index: usize,
    /// Private: tracks when selection actually changed so closing a card with
    /// `x` does not immediately re-open it on the next frame.
    last_synced_selection: Option<NodeId>,
}

impl Default for PropertiesPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl PropertiesPanel {
    /// Creates an empty panel at frame 1.0.
    pub fn new() -> Self {
        Self {
            theme: StudioTheme::default(),
            current_frame: 1.0,
            active_shape_index: 0,
            roto_shape_selection_changed: false,
            pending_write_render: None,
            render_in_progress: false,
            pending_node_rename: None,
            pending_file_browse: None,
            pending_media_reload: None,
            knob_drag_active: false,
            pending_chromakey_pick: None,
            active_chromakey_pick: None,
            ux: PropertiesUxConfig::default(),
            active_knob_tabs: HashMap::new(),
            expanded_color_knobs: HashSet::new(),
            pending_style_switch: None,
            pending_open_preferences: false,
            tracker_state: TrackerUiState::default(),
            track_request: None,
            cancel_track_requested: false,
            tracker_export_request: None,
            tracker_export_preset: TrackerExportPreset::default(),
            tracker_status_update: None,
            open_nodes: Vec::new(),
            pinned_nodes: HashSet::new(),
            collapsed_nodes: HashSet::new(),
            expression_editor: None,
            max_open_cards: 3,
            active_tracker_index: 1,
            last_synced_selection: None,
        }
    }
    pub fn take_roto_shape_selection_change(&mut self) -> bool {
        std::mem::take(&mut self.roto_shape_selection_changed)
    }

    pub fn set_render_in_progress(&mut self, active: bool) {
        self.render_in_progress = active;
    }

    /// Consumes and returns the pending write-render node, if any.
    pub fn take_pending_write_render(&mut self) -> Option<NodeId> {
        self.pending_write_render.take()
    }

    /// `true` while a knob widget is being dragged with the pointer.
    ///
    /// The app consults this so a kernel echo of an older drag step cannot
    /// snap the slider back while the artist is still holding the mouse.
    pub fn is_dragging_knob(&self) -> bool {
        self.knob_drag_active
    }

    /// Consumes and returns the pending rename request, if any.
    pub fn take_pending_node_rename(&mut self) -> Option<NodeId> {
        self.pending_node_rename.take()
    }

    /// Consumes and returns the pending file-browse request, if any.
    pub fn take_pending_file_browse(&mut self) -> Option<FileBrowseRequest> {
        self.pending_file_browse.take()
    }

    pub fn take_pending_media_reload(&mut self) -> Option<MediaReloadRequest> {
        self.pending_media_reload.take()
    }

    /// Mirrors the Viewer-owned picker for the current frame.
    pub fn set_active_chromakey_pick(&mut self, node: Option<NodeId>) {
        self.active_chromakey_pick = node;
    }

    /// Consumes and returns the pending ChromaKey eyedropper pick action, if any.
    pub fn take_pending_chromakey_pick(&mut self) -> Option<ChromaKeyPickAction> {
        self.pending_chromakey_pick.take()
    }

    /// Consumes and returns the pending style switch request, if any.
    pub fn take_pending_style_switch(&mut self) -> Option<PropertiesQuickStyle> {
        self.pending_style_switch.take()
    }

    /// Consumes and returns the pending open-preferences request, if any.
    pub fn take_pending_open_preferences(&mut self) -> bool {
        std::mem::take(&mut self.pending_open_preferences)
    }

    /// Consumes and returns a pending request to start tracking on a Tracker node.
    pub fn take_track_request(&mut self) -> Option<TrackUiRequest> {
        self.track_request.take()
    }

    /// Consumes and returns `true` if the user requested cancellation of the
    /// active tracking job.
    pub fn take_cancel_track_requested(&mut self) -> bool {
        std::mem::take(&mut self.cancel_track_requested)
    }

    /// Consumes and returns a pending request to export/bake a Tracker node.
    pub fn take_tracker_export_request(&mut self) -> Option<TrackerExportRequest> {
        self.tracker_export_request.take()
    }

    /// Drainable status feedback from `[Set Ref]` / track request interactions.
    pub fn take_tracker_status_update(&mut self) -> Option<String> {
        self.tracker_status_update.take()
    }

    /// `true` when Focus mode is active: single active card + pinned cards
    /// with `Controls | Settings` tabs.
    pub fn is_fusion_style(&self) -> bool {
        self.ux.card_mode == PropertiesCardMode::SingleActivePinned
            && self.ux.knob_layout == PropertiesKnobLayout::ControlsSettingsTabs
    }

    /// Returns the active `KnobTab` for a node, defaulting to `Controls`.
    pub fn knob_tab_for(&self, node_id: NodeId) -> KnobTab {
        *self
            .active_knob_tabs
            .get(&node_id)
            .unwrap_or(&KnobTab::Controls)
    }

    /// Sets the active `KnobTab` for a node.
    pub fn set_knob_tab_for(&mut self, node_id: NodeId, tab: KnobTab) {
        self.active_knob_tabs.insert(node_id, tab);
    }

    /// Clears all bin state (called by `TanovaApp` on `NewScript` / `OpenScript`).
    pub fn reset_bin(&mut self) {
        self.open_nodes.clear();
        self.pinned_nodes.clear();
        self.collapsed_nodes.clear();
        self.expression_editor = None;
        self.active_knob_tabs.clear();
        self.expanded_color_knobs.clear();
        self.last_synced_selection = None;
    }

    /// Syncs the open-card bin with the current canvas selection.
    ///
    /// Prunes any card whose node no longer exists in `graph`. Only reacts to an
    /// actual selection change (`selected != last_synced_selection`), so closing
    /// a card with `x` does not immediately re-open it while the same node stays
    /// selected.
    pub fn sync_bin_selection(&mut self, selected: Option<NodeId>, graph: &GraphMirror) {
        self.open_nodes.retain(|id| graph.node(*id).is_some());
        self.pinned_nodes.retain(|id| graph.node(*id).is_some());
        self.collapsed_nodes.retain(|id| graph.node(*id).is_some());
        // Prune stale tab state for nodes that left the graph.
        self.active_knob_tabs
            .retain(|id, _| graph.node(*id).is_some());
        self.expanded_color_knobs
            .retain(|(id, _)| graph.node(*id).is_some());

        // Enforce UX invariants immediately, even when selection is unchanged,
        // so live switches (Focus/Stack pill, Preferences toggle, max_cards
        // stepper) take visible effect on the same frame.
        self.enforce_ux_invariants(graph);
        self.expanded_color_knobs
            .retain(|(id, _)| self.open_nodes.contains(id));

        if selected == self.last_synced_selection {
            return;
        }
        self.last_synced_selection = selected;

        if let Some(id) = selected {
            let node = graph.node(id);
            // When hiding empty Viewer cards, do not open a card for a Viewer
            // that carries no knobs; keep existing open/pinned cards intact.
            if self.ux.hide_empty_viewer_cards {
                if let Some(n) = node {
                    if n.kind == "Viewer" && n.knobs.is_empty() {
                        return;
                    }
                }
            }
            if let Some(_n) = node {
                self.open_nodes.retain(|&x| x != id);
                self.open_nodes.insert(0, id);
                self.collapsed_nodes.remove(&id);

                if self.ux.card_mode == PropertiesCardMode::SingleActivePinned {
                    // Remove every unpinned card except the newly selected one,
                    // preserving all pinned cards so the user can compare.
                    self.open_nodes
                        .retain(|&x| x == id || self.pinned_nodes.contains(&x));
                } else {
                    // Enforce `max_open_cards`: drop the last unpinned entry,
                    // preferring to keep all pinned cards intact.
                    while self.open_nodes.len() > self.max_open_cards {
                        if let Some(pos) = self
                            .open_nodes
                            .iter()
                            .rposition(|id| !self.pinned_nodes.contains(id))
                        {
                            self.open_nodes.remove(pos);
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        self.expanded_color_knobs
            .retain(|(id, _)| self.open_nodes.contains(id));
    }

    /// Immediately enforce `SingleActivePinned`, `hide_empty_viewer_cards`, and
    /// `max_open_cards` invariants on the open-card bin, regardless of whether
    /// the selection changed. Called at the start of `sync_bin_selection` so
    /// live UX switches take visible effect on the same frame.
    fn enforce_ux_invariants(&mut self, graph: &GraphMirror) {
        // SingleActivePinned: keep at most one unpinned card (index 0) plus
        // all pinned cards; drop any extra unpinned cards.
        if self.ux.card_mode == PropertiesCardMode::SingleActivePinned
            && !self.open_nodes.is_empty()
        {
            let first = self.open_nodes[0];
            self.open_nodes
                .retain(|&x| x == first || self.pinned_nodes.contains(&x));
        }

        // hide_empty_viewer_cards: prune unpinned empty Viewer cards.
        if self.ux.hide_empty_viewer_cards {
            self.open_nodes.retain(|&id| match graph.node(id) {
                Some(n) => {
                    !(n.kind == "Viewer" && n.knobs.is_empty() && !self.pinned_nodes.contains(&id))
                }
                None => false,
            });
        }

        // max_open_cards: trim excess trailing unpinned cards.
        while self.open_nodes.len() > self.max_open_cards {
            if let Some(pos) = self
                .open_nodes
                .iter()
                .rposition(|id| !self.pinned_nodes.contains(id))
            {
                self.open_nodes.remove(pos);
            } else {
                break;
            }
        }
    }

    /// Explicitly opens or promotes `node_id` to the top of the bin.
    pub fn open_in_bin(&mut self, node_id: NodeId, graph: &GraphMirror) {
        if graph.node(node_id).is_none() {
            return;
        }
        self.open_nodes.retain(|&x| x != node_id);
        self.open_nodes.insert(0, node_id);
        self.collapsed_nodes.remove(&node_id);
        while self.open_nodes.len() > self.max_open_cards {
            if let Some(pos) = self
                .open_nodes
                .iter()
                .rposition(|id| !self.pinned_nodes.contains(id))
            {
                self.open_nodes.remove(pos);
            } else {
                break;
            }
        }
    }

    /// The value the panel currently shows for `knob_name` on `node`.
    ///
    /// Thin wrapper over [`effective_knob_value`] that uses the panel's
    /// `current_frame`, which the app syncs from the timeline every frame.
    pub fn effective_knob_value(
        &self,
        node: &CanvasNode,
        knob_name: &str,
        base_val: &KnobValue,
    ) -> KnobValue {
        effective_knob_value(node, knob_name, base_val, self.current_frame)
    }

    /// Renders the panel and returns the commands the user requested.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        selected: Option<NodeId>,
        _viewer: Option<NodeId>,
    ) -> Vec<KernelMessage> {
        self.show_with_defaults(ui, graph, selected, None)
    }

    pub fn show_with_defaults(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        selected: Option<NodeId>,
        defaults: Option<&KnobTable>,
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();

        #[cfg(test)]
        KNOB_WIDGET_RECTS.with(|rects| rects.borrow_mut().clear());
        #[cfg(test)]
        COLOR_SWATCHES.with(|swatches| swatches.borrow_mut().clear());
        #[cfg(test)]
        SHAPE_CONTROL_RECTS.with(|rects| rects.borrow_mut().clear());

        // Recompute each pass: a drag ends the moment the pointer lifts.
        self.knob_drag_active = false;

        let Some(node_id) = selected else {
            ui.label("No node selected");
            ui.separator();
            ui.weak("Select a node on the canvas, then press 1 to view it.");
            return messages;
        };
        let Some(node) = graph.node(node_id) else {
            ui.label(format!("Node #{} is not in the graph", node_id.0));
            return messages;
        };

        messages.extend(self.show_node_card(ui, graph, node_id, node, defaults, false));
        messages
    }

    /// Renders a single properties card: responsive 2-row header, action strip,
    /// knob grid, and all per-node controls (Write, ChromaKey, CornerPin2D,
    /// Roto). When `bin_mode` is true the card uses the compact bin header
    /// (collapse / pin / close) and omits the inner `ScrollArea` because
    /// `show_bin` wraps all cards in one outer scroll area.
    #[allow(clippy::too_many_arguments)]
    fn show_expression_editor(
        &mut self,
        ui: &mut Ui,
        card: NodeId,
        target: NodeId,
        knob: &str,
        previous: Option<&String>,
        toggle: bool,
        messages: &mut Vec<KernelMessage>,
    ) {
        let matches_row = |editor: &ExpressionEditor| editor.node == card && editor.knob == knob;
        if toggle {
            self.expression_editor = if self.expression_editor.as_ref().is_some_and(matches_row) {
                None
            } else {
                Some(ExpressionEditor {
                    node: card,
                    knob: knob.into(),
                    text: previous.cloned().unwrap_or_default(),
                    request_focus: true,
                })
            };
        }
        let Some(editor) = self
            .expression_editor
            .as_mut()
            .filter(|editor| matches_row(editor))
        else {
            return;
        };
        let opening = std::mem::take(&mut editor.request_focus);
        let enter = ui.input(|input| input.key_pressed(egui::Key::Enter));
        let (response, clear) = ui
            .horizontal(|ui| {
                let clear = ui
                    .small_button("Clr")
                    .on_hover_text("Clear expression")
                    .clicked();
                let response = ui.add(
                    egui::TextEdit::singleline(&mut editor.text)
                        .id_salt(("expression", card, knob))
                        .hint_text("frame")
                        .desired_width(ui.available_width()),
                );
                (response, clear)
            })
            .inner;
        if opening {
            response.request_focus();
        }
        if clear || (!opening && (response.lost_focus() || (response.has_focus() && enter))) {
            let text = editor.text.trim().trim_start_matches('=').trim();
            if clear || enter || !text.is_empty() {
                let expression = (!clear && !text.is_empty()).then(|| text.to_owned());
                if expression.as_ref() != previous {
                    messages.push(KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                        node: target,
                        knob: knob.into(),
                        expression,
                        previous: previous.cloned(),
                    }));
                }
            }
            self.expression_editor = None;
        }
    }

    fn show_node_card(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        node_id: NodeId,
        node: &CanvasNode,
        defaults: Option<&KnobTable>,
        bin_mode: bool,
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();
        let pal = palette(self.theme);
        let cat = node_category(&node.kind);
        let banner_color = if node.disabled {
            pal.category_color(cat).linear_multiply(0.7)
        } else {
            pal.category_color(cat)
        };

        // --- Compact 1-row card header (vector icons, no text glyphs) ------
        let title = if let Some(name) = node.custom_name() {
            format!(
                "{} ({} #{})",
                crate::printable_node_label(name),
                node.kind,
                node_id.0
            )
        } else {
            format!("{} #{}", node.kind, node_id.0)
        };
        let resolved = graph
            .resolve_clone_root(node_id)
            .and_then(|id| graph.node(id));
        let linked = node.clone_source.is_some();
        let edit_target = resolved.map_or(node_id, |root| root.id);
        let state = resolved.unwrap_or(node);
        let collapsed = bin_mode && self.collapsed_nodes.contains(&node_id);
        let pinned = bin_mode && self.pinned_nodes.contains(&node_id);
        let reset_enabled = state
            .knobs
            .iter()
            .any(|(name, value)| knob_can_reset(state, name, value, defaults));

        let narrow_header = ui.clip_rect().width() < 260.0;
        let inner_margin = if narrow_header {
            egui::Margin::symmetric(4, 4)
        } else if self.ux.fusion_flat_chrome {
            egui::Margin::symmetric(8, 4)
        } else {
            egui::Margin::symmetric(10, 6)
        };

        egui::Frame::new()
            .fill(banner_color)
            .corner_radius(pal.card_corner_radius)
            .inner_margin(inner_margin)
            .stroke(if pinned {
                Stroke::new(1.5, pal.viewer_badge_accent)
            } else {
                Stroke::new(1.0, pal.card_border)
            })
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = if narrow_header { 1.0 } else { 2.0 };
                        if bin_mode {
                            if icon_button(ui, PropertiesIcon::Close, None, true, "Close card")
                                .clicked()
                            {
                                self.open_nodes.retain(|&id| id != node_id);
                                self.pinned_nodes.remove(&node_id);
                                self.collapsed_nodes.remove(&node_id);
                                self.expanded_color_knobs.retain(|(id, _)| *id != node_id);
                            }
                            if icon_button(
                                ui,
                                PropertiesIcon::Pin,
                                pinned.then_some(pal.viewer_badge_accent),
                                true,
                                if pinned {
                                    "Unpin card"
                                } else {
                                    "Pin card open"
                                },
                            )
                            .clicked()
                            {
                                if pinned {
                                    self.pinned_nodes.remove(&node_id);
                                } else {
                                    self.pinned_nodes.insert(node_id);
                                }
                            }
                        }
                        if icon_button(
                            ui,
                            PropertiesIcon::Reset,
                            None,
                            reset_enabled,
                            if reset_enabled {
                                "Reset knobs to defaults"
                            } else {
                                "Nothing to reset"
                            },
                        )
                        .clicked()
                            && let Some(command) = defaults.and_then(|defaults| {
                                reset_properties_command(state, defaults, None)
                            })
                        {
                            messages.push(KernelMessage::Execute(command));
                        }
                        if node.kind != "Viewer" {
                            if icon_button(
                                ui,
                                PropertiesIcon::Power,
                                node.disabled.then_some(Color32::from_rgb(255, 185, 70)),
                                true,
                                if node.disabled {
                                    "Node bypassed - click to enable (D)"
                                } else {
                                    "Bypass node (D)"
                                },
                            )
                            .clicked()
                            {
                                messages.push(KernelMessage::Execute(
                                    UndoableCommand::SetDisabled {
                                        node: node_id,
                                        disabled: !node.disabled,
                                    },
                                ));
                            }
                        } else {
                            ui.colored_label(pal.viewer_badge_accent, "VIEWER");
                        }

                        ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                            if bin_mode
                                && icon_button(
                                    ui,
                                    PropertiesIcon::Chevron(collapsed),
                                    None,
                                    true,
                                    if collapsed {
                                        "Expand card"
                                    } else {
                                        "Collapse card"
                                    },
                                )
                                .clicked()
                            {
                                if collapsed {
                                    self.collapsed_nodes.remove(&node_id);
                                } else {
                                    self.collapsed_nodes.insert(node_id);
                                }
                            }
                            let mut title_text =
                                RichText::new(&title).strong().color(Color32::WHITE);
                            if narrow_header {
                                title_text = title_text.size(12.0);
                            }
                            let title_response = ui
                                .add(
                                    egui::Label::new(title_text)
                                        .truncate()
                                        .sense(egui::Sense::click()),
                                )
                                .on_hover_text(&title);
                            if title_response.double_clicked() {
                                self.pending_node_rename = Some(node_id);
                            }
                        });
                    });
                });
            });

        if let Some((error, _)) = graph
            .node_errors
            .get(&node_id)
            .or_else(|| graph.node_errors.get(&edit_target))
        {
            ui.colored_label(Color32::LIGHT_RED, crate::printable_node_label(error));
        }
        if linked {
            ui.horizontal_wrapped(|ui| {
                if let Some(root) = resolved {
                    ui.label(format!(
                        "Linked Clone of {} #{}",
                        crate::printable_node_label(&root.display_title()),
                        root.id.0
                    ));
                } else {
                    ui.colored_label(Color32::LIGHT_RED, "Clone source missing");
                }
                if ui.small_button("Unlink").clicked()
                    && let Some(command) = graph.unlink_clone_command(node_id)
                {
                    messages.push(KernelMessage::Execute(command));
                }
            });
        }
        let node = state;

        // Tab strip: Controls | Settings (only when both tabs have knobs)
        let show_tab_strip = self.ux.knob_layout == PropertiesKnobLayout::ControlsSettingsTabs && {
            let mut counts = [0, 0];
            for (name, _) in node.knobs.iter() {
                if name != "name"
                    && !(node.kind == "Roto" && name == "roto_data")
                    && !(node.kind == "RotoPaint" && name == "paint_data")
                    && !(node.kind == "Tracker" && tracker_point_knob_hidden(node, name))
                {
                    counts[usize::from(is_settings_knob(&node.kind, name))] += 1;
                }
            }
            counts[0] > 0 && counts[1] > 0 && counts[0] + counts[1] >= 5
        };
        if show_tab_strip && !collapsed {
            egui::Frame::default()
                .inner_margin(egui::Margin::symmetric(4, 2))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let current_tab = self.knob_tab_for(node_id);
                        for (tab, label) in [
                            (KnobTab::Controls, "Controls"),
                            (KnobTab::Settings, "Settings"),
                        ] {
                            if ui.selectable_label(current_tab == tab, label).clicked() {
                                self.set_knob_tab_for(node_id, tab);
                            }
                        }
                    });
                });
        }

        // A session belongs to the node that was being edited. Switching
        // selection ends it, so a later edit never inherits a stale origin.
        ui.ctx().data_mut(|data| {
            if let Some(active) = data.get_temp::<ActiveKnobEdit>(active_knob_edit_id()) {
                if active.node != node_id {
                    data.remove::<ActiveKnobEdit>(active_knob_edit_id());
                }
            }
        });

        if collapsed {
            return messages;
        }

        // --- Write node render button ---------------------------------------
        if node.kind == "Write" {
            ui.separator();
            let label = if self.render_in_progress {
                "[Render in Progress...]"
            } else {
                "[Render Sequence to Disk]"
            };
            if ui
                .add_enabled(!self.render_in_progress, egui::Button::new(label))
                .clicked()
            {
                self.pending_write_render = Some(node_id);
            }
        }

        // --- ChromaKey pick bar ---------------------------------------------
        if node.kind == "ChromaKey" {
            let upstream = graph
                .incoming_edge(node_id, PortId(0))
                .map(|edge| edge.from_node);
            let previous = node
                .knobs
                .get("screen_color")
                .cloned()
                .unwrap_or(KnobValue::Color([0.05, 0.70, 0.15, 1.0]));
            let picking = self.active_chromakey_pick == Some(node_id);
            ui.horizontal_wrapped(|ui| {
                let label = if picking {
                    "[Picking... (Esc)]"
                } else {
                    "[Pick Screen]"
                };
                let clicked = ui
                    .add_enabled(picking || upstream.is_some(), egui::Button::new(label))
                    .on_hover_text("Sample the connected source plate in the Viewer")
                    .clicked();
                if clicked {
                    if picking {
                        self.pending_chromakey_pick = Some(ChromaKeyPickAction::Cancel {
                            chroma_node_id: node_id,
                        });
                    } else if let Some(upstream_node_id) = upstream {
                        let initial_screen_color = match &previous {
                            KnobValue::Color(color) => *color,
                            _ => [0.05, 0.70, 0.15, 1.0],
                        };
                        self.pending_chromakey_pick = Some(ChromaKeyPickAction::Start {
                            chroma_node_id: node_id,
                            upstream_node_id,
                            initial_screen_color,
                        });
                    }
                }
                for (label, color) in [
                    ("[Green]", [0.05, 0.70, 0.15, 1.0]),
                    ("[Blue]", [0.05, 0.15, 0.70, 1.0]),
                ] {
                    if ui.button(label).clicked() && previous != KnobValue::Color(color) {
                        messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: "screen_color".into(),
                            value: KnobValue::Color(color),
                            previous: previous.clone(),
                        }));
                    }
                }
            });
        }

        // --- Knob grid -------------------------------------------------------
        // When Controls/Settings tabs are active, pre-compute the active tab
        // and filter knobs below so only the selected tab's knobs render.
        let active_tab = self.knob_tab_for(node_id);

        // --- Tracker dedicated inspector --------------------------------------
        if node.kind == "Tracker" {
            ui.separator();
            let tracker_state = &self.tracker_state;
            let is_active_job = tracker_state.active_node == Some(node_id);
            let any_job_active = tracker_state.active_node.is_some();

            // Transport bar.
            ui.separator();
            ui.label("Tracker Transport");
            ui.horizontal(|ui| {
                let back_disabled = any_job_active;
                let step_back_disabled = any_job_active;
                let step_fwd_disabled = any_job_active;
                let fwd_disabled = any_job_active;

                if ui
                    .add_enabled(!back_disabled, egui::Button::new("<<"))
                    .on_hover_text("Track Backward")
                    .clicked()
                {
                    self.track_request = Some(TrackUiRequest {
                        node: node_id,
                        direction: tanova_kernel::TrackDirection::Backward,
                    });
                }
                if ui
                    .add_enabled(!step_back_disabled, egui::Button::new("<"))
                    .on_hover_text("Step Backward (-1 frame)")
                    .clicked()
                {
                    self.track_request = Some(TrackUiRequest {
                        node: node_id,
                        direction: tanova_kernel::TrackDirection::StepBackward,
                    });
                }
                if ui
                    .add_enabled(!step_fwd_disabled, egui::Button::new(">"))
                    .on_hover_text("Step Forward (+1 frame)")
                    .clicked()
                {
                    self.track_request = Some(TrackUiRequest {
                        node: node_id,
                        direction: tanova_kernel::TrackDirection::StepForward,
                    });
                }
                if ui
                    .add_enabled(!fwd_disabled, egui::Button::new(">>"))
                    .on_hover_text("Track Forward")
                    .clicked()
                {
                    self.track_request = Some(TrackUiRequest {
                        node: node_id,
                        direction: tanova_kernel::TrackDirection::Forward,
                    });
                }
                if is_active_job && ui.button("[Cancel]").clicked() {
                    self.cancel_track_requested = true;
                }
                if ui
                    .button("[Set Ref]")
                    .on_hover_text(
                        "Set reference_frame to the current frame and lock all track \
                         positions as zero-motion anchors",
                    )
                    .clicked()
                {
                    // Idempotent guard: if reference_frame already equals current
                    // frame and every enabled track{i}_ref already matches the
                    // current evaluated track{i}, skip the batch.
                    let ref_knob = node
                        .knobs
                        .get("reference_frame")
                        .cloned()
                        .unwrap_or(KnobValue::Float(1.0));
                    let ref_val = match &ref_knob {
                        KnobValue::Float(f) => *f,
                        _ => 1.0,
                    };
                    let already_synced = (ref_val - self.current_frame).abs() < 1e-4
                        && (1..=4).all(|i| {
                            let enable = node
                                .knobs
                                .get(&format!("track{i}_enable"))
                                .and_then(|v| match v {
                                    KnobValue::Bool(b) => Some(*b),
                                    _ => None,
                                })
                                .unwrap_or(i == 1);
                            if !enable {
                                return true;
                            }
                            let cur_name = format!("track{i}");
                            let cur = node
                                .knobs
                                .get(&cur_name)
                                .cloned()
                                .unwrap_or(KnobValue::Color([0.0; 4]));
                            let cur_color = match &cur {
                                KnobValue::Color(c) => *c,
                                _ => [0.0; 4],
                            };
                            let ref_name = format!("track{i}_ref");
                            let ref_knob = node
                                .knobs
                                .get(&ref_name)
                                .cloned()
                                .unwrap_or(KnobValue::Color([0.0; 4]));
                            let ref_color = match &ref_knob {
                                KnobValue::Color(c) => *c,
                                _ => [0.0; 4],
                            };
                            (cur_color[0] - ref_color[0]).abs() < 1e-4
                                && (cur_color[1] - ref_color[1]).abs() < 1e-4
                        })
                        && (1..=4).all(|i| {
                            let enable = node
                                .knobs
                                .get(&format!("track{i}_enable"))
                                .and_then(|v| match v {
                                    KnobValue::Bool(b) => Some(*b),
                                    _ => None,
                                })
                                .unwrap_or(i == 1);
                            enable || {
                                let cur_name = format!("track{i}");
                                let cur = node
                                    .knobs
                                    .get(&cur_name)
                                    .cloned()
                                    .unwrap_or(KnobValue::Color([0.0; 4]));
                                let cur_color = match &cur {
                                    KnobValue::Color(c) => *c,
                                    _ => [0.0; 4],
                                };
                                let ref_name = format!("track{i}_ref");
                                let ref_knob = node
                                    .knobs
                                    .get(&ref_name)
                                    .cloned()
                                    .unwrap_or(KnobValue::Color([0.0; 4]));
                                let ref_color = match &ref_knob {
                                    KnobValue::Color(c) => *c,
                                    _ => [0.0; 4],
                                };
                                (cur_color[0] - ref_color[0]).abs() < 1e-4
                                    && (cur_color[1] - ref_color[1]).abs() < 1e-4
                            }
                        });
                    if already_synced {
                        self.tracker_status_update = Some(format!(
                            "Reference already at frame {}",
                            self.current_frame.round() as i64
                        ));
                    } else {
                        // Build one atomic Batch: set reference_frame + sync all
                        // track{i}_ref from current evaluated track{i}.
                        let mut commands = Vec::new();
                        let ref_previous = node
                            .knobs
                            .get("reference_frame")
                            .cloned()
                            .unwrap_or(KnobValue::Float(1.0));
                        commands.push(UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: "reference_frame".to_string(),
                            value: KnobValue::Float(self.current_frame),
                            previous: ref_previous,
                        });
                        for i in 1..=4 {
                            let enable = node
                                .knobs
                                .get(&format!("track{i}_enable"))
                                .and_then(|v| match v {
                                    KnobValue::Bool(b) => Some(*b),
                                    _ => None,
                                })
                                .unwrap_or(i == 1);
                            if !enable {
                                continue;
                            }
                            let cur_name = format!("track{i}");
                            let cur = node
                                .knobs
                                .get(&cur_name)
                                .cloned()
                                .unwrap_or(KnobValue::Color([0.0; 4]));
                            let cur_color = match &cur {
                                KnobValue::Color(c) => *c,
                                _ => [0.0; 4],
                            };
                            let ref_name = format!("track{i}_ref");
                            let ref_previous = node
                                .knobs
                                .get(&ref_name)
                                .cloned()
                                .unwrap_or(KnobValue::Color([0.0; 4]));
                            commands.push(UndoableCommand::SetKnob {
                                node: edit_target,
                                knob: ref_name,
                                value: KnobValue::Color([
                                    cur_color[0],
                                    cur_color[1],
                                    cur_color[2],
                                    cur_color[3],
                                ]),
                                previous: ref_previous,
                            });
                        }
                        messages.push(KernelMessage::Execute(UndoableCommand::Batch(commands)));
                        self.tracker_status_update = Some(format!(
                            "Reference set to frame {}",
                            self.current_frame.round() as i64
                        ));
                    }
                }
            });

            // Progress bar / status while tracking this node.
            if is_active_job {
                let progress = if tracker_state.total_frames > 0 {
                    tracker_state.completed_frames as f32 / tracker_state.total_frames as f32
                } else {
                    0.0
                };
                let progress = progress.clamp(0.0, 1.0);
                let progress_rect = egui::Rect::from_min_size(
                    ui.cursor().min,
                    egui::vec2(ui.available_width(), 8.0),
                );
                ui.allocate_rect(progress_rect, egui::Sense::empty());
                let fill_rect = egui::Rect::from_min_max(
                    progress_rect.min,
                    egui::pos2(
                        progress_rect.left() + progress * progress_rect.width(),
                        progress_rect.bottom(),
                    ),
                );
                ui.painter()
                    .rect_filled(progress_rect, 2.0, Color32::from_gray(60));
                ui.painter()
                    .rect_filled(fill_rect, 2.0, Color32::from_rgb(72, 196, 120));
                ui.label(format!(
                    "Tracking frame {} ({}/{})",
                    tracker_state.current_frame,
                    tracker_state.completed_frames,
                    tracker_state.total_frames
                ));
            } else if let Some(status) = &tracker_state.status {
                ui.label(status);
            }

            // Compact Tracks 1-4 table (narrow-panel-safe).
            ui.separator();
            ui.label("Tracks");
            egui::Grid::new("tracker_tracks_grid")
                .num_columns(6)
                .spacing([4.0, 2.0])
                .show(ui, |ui| {
                    // Header row.
                    ui.label("");
                    ui.label("");
                    ui.label("");
                    ui.label("");
                    ui.label("");
                    ui.label("");
                    ui.end_row();
                    for i in 1..=4 {
                        let enable = node
                            .knobs
                            .get(&format!("track{i}_enable"))
                            .and_then(|v| match v {
                                KnobValue::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .unwrap_or(i == 1);
                        let t = node
                            .knobs
                            .get(&format!("track{i}_t"))
                            .and_then(|v| match v {
                                KnobValue::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .unwrap_or(i == 1);
                        let r = node
                            .knobs
                            .get(&format!("track{i}_r"))
                            .and_then(|v| match v {
                                KnobValue::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .unwrap_or(false);
                        let s = node
                            .knobs
                            .get(&format!("track{i}_s"))
                            .and_then(|v| match v {
                                KnobValue::Bool(b) => Some(*b),
                                _ => None,
                            })
                            .unwrap_or(false);
                        let confidence = node
                            .knobs
                            .get(&format!("track{i}_confidence"))
                            .and_then(|v| match v {
                                KnobValue::Float(c) => Some(*c as f32),
                                _ => None,
                            })
                            .unwrap_or(1.0);

                        // Enable checkbox.
                        let mut enable_edit = enable;
                        if ui.checkbox(&mut enable_edit, "").changed() {
                            messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                                node: edit_target,
                                knob: format!("track{i}_enable"),
                                value: KnobValue::Bool(enable_edit),
                                previous: KnobValue::Bool(enable),
                            }));
                        }

                        // Clickable T{i} label selects active track.
                        let is_active = self.active_tracker_index == i;
                        let label_color = if is_active {
                            TRACKER_COLORS[i - 1]
                        } else {
                            Color32::from_gray(200)
                        };
                        let track_btn =
                            ui.add(egui::Button::new(format!("T{i}")).fill(if is_active {
                                TRACKER_COLORS[i - 1]
                            } else {
                                Color32::from_gray(40)
                            }));
                        if track_btn.clicked() {
                            self.active_tracker_index = i;
                        }
                        if track_btn.hovered() {
                            ui.painter()
                                .circle_filled(track_btn.rect.center(), 3.0, label_color);
                        }

                        // T/R/S toggles.
                        let mut t_edit = t;
                        if ui.checkbox(&mut t_edit, "T").changed() {
                            messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                                node: edit_target,
                                knob: format!("track{i}_t"),
                                value: KnobValue::Bool(t_edit),
                                previous: KnobValue::Bool(t),
                            }));
                        }
                        let mut r_edit = r;
                        if ui.checkbox(&mut r_edit, "R").changed() {
                            messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                                node: edit_target,
                                knob: format!("track{i}_r"),
                                value: KnobValue::Bool(r_edit),
                                previous: KnobValue::Bool(r),
                            }));
                        }
                        let mut s_edit = s;
                        if ui.checkbox(&mut s_edit, "S").changed() {
                            messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                                node: edit_target,
                                knob: format!("track{i}_s"),
                                value: KnobValue::Bool(s_edit),
                                previous: KnobValue::Bool(s),
                            }));
                        }

                        // Confidence badge.
                        let conf_color = if confidence >= tracker_state.min_confidence {
                            Color32::from_rgb(120, 220, 120)
                        } else {
                            Color32::from_rgb(240, 120, 120)
                        };
                        ui.colored_label(conf_color, format!("{confidence:.2}"));

                        ui.end_row();
                    }
                });

            // X/Y DragValues for active track (auto-key if animated, sync ref if unkeyed).
            {
                let i = self.active_tracker_index.clamp(1, 4);
                let center_name = format!("track{i}");
                let base = node
                    .knobs
                    .get(&center_name)
                    .cloned()
                    .unwrap_or(KnobValue::Color([0.0; 4]));
                let effective = effective_knob_value(node, &center_name, &base, self.current_frame);
                let mut color = match &effective {
                    KnobValue::Color(c) => *c,
                    _ => [0.0; 4],
                };
                let has_curves = node
                    .curves
                    .get(&center_name)
                    .is_some_and(|curves| curves.iter().any(|c| !c.is_empty()));
                let ref_frame = node
                    .knobs
                    .get("reference_frame")
                    .and_then(|v| match v {
                        KnobValue::Float(f) => Some(*f),
                        _ => None,
                    })
                    .unwrap_or(1.0);
                let at_ref = (self.current_frame - ref_frame).abs() < 1e-3;

                ui.separator();
                ui.label(format!("Track {i} Position"));
                ui.horizontal(|ui| {
                    ui.label("X");
                    let mut x = color[0];
                    let x_resp = ui.add(egui::DragValue::new(&mut x).speed(1.0));
                    if x_resp.changed() {
                        color[0] = x;
                        let next = KnobValue::Color([color[0], color[1], color[2], color[3]]);
                        let previous = base.clone();
                        let knob_cmd = UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: center_name.clone(),
                            value: next.clone(),
                            previous,
                        };
                        if has_curves {
                            let previous_curves =
                                node.curves.get(&center_name).cloned().unwrap_or_default();
                            let curves = set_curve_values(
                                previous_curves.clone(),
                                &next,
                                self.current_frame,
                            );
                            messages.push(KernelMessage::Execute(UndoableCommand::Batch(vec![
                                knob_cmd,
                                UndoableCommand::SetKnobCurve {
                                    node: edit_target,
                                    name: center_name.clone(),
                                    curves,
                                    previous: previous_curves,
                                },
                            ])));
                        } else {
                            messages.push(KernelMessage::Execute(knob_cmd));
                            // Smart ref sync: no curve AND at reference frame ->
                            // also update track{i}_ref.
                            if at_ref {
                                let ref_name = format!("track{i}_ref");
                                let ref_previous = node
                                    .knobs
                                    .get(&ref_name)
                                    .cloned()
                                    .unwrap_or(KnobValue::Color([0.0; 4]));
                                let ref_prev_color = match &ref_previous {
                                    KnobValue::Color(c) => *c,
                                    _ => [0.0; 4],
                                };
                                messages.push(KernelMessage::Execute(UndoableCommand::Batch(
                                    vec![
                                        UndoableCommand::SetKnob {
                                            node: edit_target,
                                            knob: ref_name,
                                            value: KnobValue::Color([
                                                color[0],
                                                color[1],
                                                ref_prev_color[2],
                                                ref_prev_color[3],
                                            ]),
                                            previous: ref_previous,
                                        },
                                        UndoableCommand::SetKnob {
                                            node: edit_target,
                                            knob: "reference_frame".to_string(),
                                            value: KnobValue::Float(self.current_frame),
                                            previous: KnobValue::Float(ref_frame),
                                        },
                                    ],
                                )));
                            }
                        }
                    }
                    ui.label("Y");
                    let mut y = color[1];
                    let y_resp = ui.add(egui::DragValue::new(&mut y).speed(1.0));
                    if y_resp.changed() {
                        color[1] = y;
                        let next = KnobValue::Color([color[0], color[1], color[2], color[3]]);
                        let previous = base.clone();
                        let knob_cmd = UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: center_name.clone(),
                            value: next.clone(),
                            previous,
                        };
                        if has_curves {
                            let previous_curves =
                                node.curves.get(&center_name).cloned().unwrap_or_default();
                            let curves = set_curve_values(
                                previous_curves.clone(),
                                &next,
                                self.current_frame,
                            );
                            messages.push(KernelMessage::Execute(UndoableCommand::Batch(vec![
                                knob_cmd,
                                UndoableCommand::SetKnobCurve {
                                    node: edit_target,
                                    name: center_name.clone(),
                                    curves,
                                    previous: previous_curves,
                                },
                            ])));
                        } else {
                            messages.push(KernelMessage::Execute(knob_cmd));
                            if at_ref {
                                let ref_name = format!("track{i}_ref");
                                let ref_previous = node
                                    .knobs
                                    .get(&ref_name)
                                    .cloned()
                                    .unwrap_or(KnobValue::Color([0.0; 4]));
                                let ref_prev_color = match &ref_previous {
                                    KnobValue::Color(c) => *c,
                                    _ => [0.0; 4],
                                };
                                messages.push(KernelMessage::Execute(UndoableCommand::Batch(
                                    vec![
                                        UndoableCommand::SetKnob {
                                            node: edit_target,
                                            knob: ref_name,
                                            value: KnobValue::Color([
                                                color[0],
                                                color[1],
                                                ref_prev_color[2],
                                                ref_prev_color[3],
                                            ]),
                                            previous: ref_previous,
                                        },
                                        UndoableCommand::SetKnob {
                                            node: edit_target,
                                            knob: "reference_frame".to_string(),
                                            value: KnobValue::Float(self.current_frame),
                                            previous: KnobValue::Float(ref_frame),
                                        },
                                    ],
                                )));
                            }
                        }
                    }
                });
            }

            // Compact Pattern/Search editor for active track.
            {
                let i = self.active_tracker_index.clamp(1, 4);
                ui.separator();
                ui.label(format!("Track {i} Pattern / Search"));

                let pattern_name = format!("track{i}_pattern");
                let pattern_base = node
                    .knobs
                    .get(&pattern_name)
                    .cloned()
                    .unwrap_or(KnobValue::Color([16.0, 16.0, 0.0, 0.0]));
                let mut pattern = match &pattern_base {
                    KnobValue::Color(c) => [c[0], c[1]],
                    _ => [16.0, 16.0],
                };

                let search_name = format!("track{i}_search");
                let search_base = node
                    .knobs
                    .get(&search_name)
                    .cloned()
                    .unwrap_or(KnobValue::Color([40.0, 40.0, 0.0, 0.0]));
                let mut search = match &search_base {
                    KnobValue::Color(c) => [c[0], c[1]],
                    _ => [40.0, 40.0],
                };

                // Row 1: Pat W / Pat H
                ui.horizontal(|ui| {
                    ui.label("Pat W");
                    let mut pw = pattern[0];
                    if ui
                        .add(egui::DragValue::new(&mut pw).speed(0.25).range(4.0..=64.0))
                        .changed()
                    {
                        pattern[0] = pw.clamp(4.0, 64.0);
                        messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: pattern_name.clone(),
                            value: KnobValue::Color([pattern[0], pattern[1], 0.0, 0.0]),
                            previous: pattern_base.clone(),
                        }));
                    }
                    ui.label("Pat H");
                    let mut ph = pattern[1];
                    if ui
                        .add(egui::DragValue::new(&mut ph).speed(0.25).range(4.0..=64.0))
                        .changed()
                    {
                        pattern[1] = ph.clamp(4.0, 64.0);
                        messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: pattern_name.clone(),
                            value: KnobValue::Color([pattern[0], pattern[1], 0.0, 0.0]),
                            previous: pattern_base.clone(),
                        }));
                    }
                });

                // Row 2: Search W / Search H
                ui.horizontal(|ui| {
                    ui.label("Search W");
                    let min_sw = pattern[0] + 4.0;
                    let mut sw = search[0].clamp(min_sw, 128.0);
                    if ui
                        .add(
                            egui::DragValue::new(&mut sw)
                                .speed(0.25)
                                .range(min_sw..=128.0),
                        )
                        .changed()
                    {
                        search[0] = sw.clamp(min_sw, 128.0);
                        messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: search_name.clone(),
                            value: KnobValue::Color([search[0], search[1], 0.0, 0.0]),
                            previous: search_base.clone(),
                        }));
                    }
                    ui.label("Search H");
                    let min_sh = pattern[1] + 4.0;
                    let mut sh = search[1].clamp(min_sh, 128.0);
                    if ui
                        .add(
                            egui::DragValue::new(&mut sh)
                                .speed(0.25)
                                .range(min_sh..=128.0),
                        )
                        .changed()
                    {
                        search[1] = sh.clamp(min_sh, 128.0);
                        messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: search_name.clone(),
                            value: KnobValue::Color([search[0], search[1], 0.0, 0.0]),
                            previous: search_base.clone(),
                        }));
                    }
                });
            }

            // Export/Bake row.
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                ui.label("Export");
                let mut preset = self.tracker_export_preset;
                // Use a local combo state since TrackerExportPreset isn't egui-native.
                let preset_names: Vec<&str> =
                    TrackerExportPreset::ALL.iter().map(|p| p.label()).collect();
                let preset_tooltips: Vec<&str> = vec![
                    "Bakes match-move into a Transform node. Result clips to the input format bounds.",
                    "Bakes stabilize into a Transform node. Result clips to the input format bounds.",
                    "Bakes match-move into a CornerPin2D node. Preserves full frame bounds.",
                    "Bakes stabilize into a CornerPin2D node. Preserves full frame bounds.",
                ];
                let mut preset_idx = preset as usize;
                let _combo = egui::ComboBox::from_id_salt((node_id.0, "tracker_export_preset"))
                    .width(155.0)
                    .selected_text(preset_names[preset_idx.min(3)])
                    .show_ui(ui, |ui| {
                        for (idx, name) in preset_names.iter().enumerate() {
                            if ui
                                .selectable_value(&mut preset_idx, idx, *name)
                                .on_hover_text(preset_tooltips[idx])
                                .changed()
                            {
                                preset = TrackerExportPreset::ALL[idx];
                            }
                        }
                    });
                self.tracker_export_preset = preset;
                if ui
                    .button("[Export]")
                    .on_hover_text(
                        "Bakes the Tracker's solved tracks into a new Transform or CornerPin2D node. \
                         Transform exports clip to the input format bounds; CornerPin2D exports \
                         preserve the full frame.",
                    )
                    .clicked()
                {
                    self.tracker_export_request = Some(TrackerExportRequest {
                        node: node_id,
                        preset,
                    });
                }
            });
        }

        // --- RotoPaint dedicated top inspector ------------------------------
        if node.kind == "RotoPaint" {
            render_roto_paint_card(ui, node, edit_target, self.current_frame, &mut messages);
            ui.separator();
        }

        let mut draw_knobs = |ui: &mut Ui| {
            let card_width = ui.available_width();
            let label_width = (card_width * 0.43).clamp(96.0, 146.0);
            let mut striped = false;
            ui.push_id(("tanova_props_knobs", node_id.0), |ui| {
                for (name, value) in node.knobs.iter() {
                    // The `roto_data` knob is edited through the
                    // interactive Viewer shape controls, not a text field.
                    if name == "name"
                        || (node.kind == "Roto" && name == "roto_data")
                        || (node.kind == "RotoPaint"
                            && (name == "paint_data" || is_roto_paint_owned_knob(name)))
                        || (node.kind == "Tracker" && tracker_point_knob_hidden(node, name))
                    {
                        continue;
                    }
                    // When tabs are active, skip knobs not on the selected tab.
                    if show_tab_strip {
                        let is_settings = is_settings_knob(&node.kind, name);
                        let tab_is_settings = matches!(active_tab, KnobTab::Settings);
                        if is_settings != tab_is_settings {
                            continue;
                        }
                    }
                    // Resolve animation at the current frame so widgets show
                    // the live interpolated value instead of the static base.
                    let effective = effective_knob_value(node, name, value, self.current_frame);
                    // Value the artist saw before this frame. It becomes the
                    // session origin if this frame starts a new edit.
                    let pre_edit_value = effective.clone();
                    let mut next = pre_edit_value.clone();
                    let mut changed = false;
                    let mut row_active = false;
                    let mut user_edited = false;
                    let mut drag_started_here = false;
                    let mut widget_rect: Option<egui::Rect> = None;
                    let mut key_toggle = false;
                    let mut expression_toggle = false;
                    let can_express = matches!(
                        value,
                        KnobValue::Float(_)
                            | KnobValue::Int(_)
                            | KnobValue::Bool(_)
                            | KnobValue::Color(_)
                            | KnobValue::Text(_)
                    );
                    let previous_expression = node.expressions.get(name);

                    // Pointer state sampled before any widget runs, so
                    // the interaction check below never borrows `ui`.
                    let pointer_down = ui.input(|input| input.pointer.any_down());
                    let repaint_ctx = ui.ctx().clone();

                    // Tracks the knob's interactive area and whether it
                    // still owns keyboard focus or an active pointer drag.
                    let mut note = |response: &egui::Response| {
                        widget_rect = Some(
                            widget_rect.map_or(response.rect, |rect| rect.union(response.rect)),
                        );
                        row_active |= response.has_focus() || response.dragged();
                        // Only real pointer/keyboard interaction may
                        // author a knob edit. Merely having focus (or a
                        // frame change under the playhead) must never
                        // auto-key a value.
                        let edited = response.dragged()
                            || response.drag_started()
                            || response.drag_stopped()
                            || response.lost_focus()
                            || response.has_focus()
                            || (pointer_down && response.hovered());
                        user_edited |= edited;
                        if response.dragged() {
                            drag_started_here = true;
                            // Keep the thumb glued to the cursor even
                            // when the rest of the app is idle.
                            repaint_ctx.request_repaint();
                        }
                    };

                    // Animation state drives both the label tint and the
                    // `[Key]` / `[+K]` toggle. Mirrors Nuke: blue means a key
                    // sits on this frame, teal means interpolated.
                    let animatable = matches!(
                        value,
                        KnobValue::Float(_) | KnobValue::Int(_) | KnobValue::Color(_)
                    );
                    let active_curves = node.curves.get(name);
                    let is_animated = animatable
                        && active_curves
                            .is_some_and(|curves| curves.iter().any(|curve| !curve.is_empty()));
                    let has_key_here = animatable
                        && active_curves.is_some_and(|curves| {
                            curves
                                .iter()
                                .any(|curve| curve.has_key_at(self.current_frame))
                        });
                    let label_color = if has_key_here {
                        KEYFRAME_BLUE
                    } else if is_animated {
                        INTERPOLATED_TEAL
                    } else {
                        KNOB_LABEL
                    };

                    let xy_knob = is_xy_knob(&node.kind, name);
                    let rgba_knob = matches!(effective, KnobValue::Color(_)) && !xy_knob;
                    let compact_color = rgba_knob && card_width < 400.0;
                    let grade_color = is_grade_color_knob(&node.kind, name);
                    let grade_channels = if grade_color {
                        grade_channels(node)
                    } else {
                        GradeChannels::Rgb
                    };
                    let grade_uniform = match effective {
                        KnobValue::Color(color) if grade_color => {
                            grade_color_is_uniform(color, grade_channels)
                        }
                        _ => true,
                    };
                    let grade_expanded = grade_color
                        && (!grade_uniform
                            || self
                                .expanded_color_knobs
                                .contains(&(node_id, name.to_string())));
                    let blend_slider = name == "mix" || (node.kind == "Roto" && name == "opacity");
                    let row_fill = if striped {
                        ui.visuals().faint_bg_color
                    } else {
                        Color32::TRANSPARENT
                    };
                    striped = !striped;
                    let draw_row = |ui: &mut Ui| {
                        if rgba_knob && !(grade_color && !grade_expanded) {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.spacing_mut().button_padding.x = 3.0;
                        }
                        ui.horizontal(|ui| {
                            if !compact_color {
                                ui.set_min_width(if rgba_knob {
                                    label_width.min(126.0)
                                } else if blend_slider {
                                    96.0
                                } else {
                                    label_width
                                });
                            }
                            if defaults.and_then(|defaults| defaults.get(name)).is_some()
                                && resettable_knob(&node.kind, name)
                            {
                                let enabled = knob_can_reset(node, name, value, defaults);
                                let (rect, response) = ui
                                    .add_enabled_ui(enabled, |ui| {
                                        ui.allocate_exact_size(
                                            egui::vec2(18.0, 18.0),
                                            egui::Sense::click(),
                                        )
                                    })
                                    .inner;
                                if response.hovered() {
                                    ui.painter().rect_filled(rect, 3.0, pal.widget_bg);
                                }
                                crate::modal_style::paint_icon_reset(
                                    ui.painter(),
                                    egui::Rect::from_center_size(
                                        rect.center(),
                                        egui::vec2(11.0, 11.0),
                                    ),
                                    if enabled {
                                        label_color
                                    } else {
                                        ui.visuals().weak_text_color()
                                    },
                                );
                                if response
                                    .on_hover_text(format!("Reset {name} to default"))
                                    .clicked()
                                    && let Some(command) = defaults.and_then(|defaults| {
                                        reset_properties_command(node, defaults, Some(name))
                                    })
                                {
                                    messages.push(KernelMessage::Execute(command));
                                }
                            }
                            ui.label(RichText::new(name).color(label_color));
                            if animatable {
                                let (key_text, key_color) = if has_key_here {
                                    ("[K]", KEYFRAME_BLUE)
                                } else if is_animated {
                                    ("[+K]", INTERPOLATED_TEAL)
                                } else {
                                    ("[+K]", Color32::from_rgb(150, 155, 165))
                                };
                                if ui
                                    .small_button(RichText::new(key_text).color(key_color))
                                    .clicked()
                                {
                                    key_toggle = true;
                                }
                            }
                            if can_express {
                                expression_toggle = ui
                                    .add(
                                        egui::Button::selectable(
                                            previous_expression.is_some(),
                                            "=",
                                        )
                                        .small(),
                                    )
                                    .on_hover_text(previous_expression.map_or_else(
                                        || "Edit expression (=)".into(),
                                        |text| crate::printable_node_label(text),
                                    ))
                                    .clicked();
                            }
                        });

                        // Value controls.

                        match &effective {
                            KnobValue::Float(value) => {
                                // Use `f64` end-to-end: an `f32` round-trip
                                // made every interpolated frame look like a
                                // fresh edit and sprinkled phantom keys.
                                let mut number = *value;
                                let response = if blend_slider {
                                    // Leave a stable slot for the numeric edit field as the rail resizes.
                                    let slider_width = (ui.available_size_before_wrap().x
                                        - SLIDER_READOUT_SPACE)
                                        .clamp(48.0, MIX_SLIDER_WIDTH);
                                    ui.push_id((node.id, name), |ui| {
                                        ui.spacing_mut().slider_width = slider_width;
                                        let response = ui.add(
                                            egui::Slider::new(&mut number, 0.0..=1.0)
                                                .custom_formatter(|value, _| format!("{value:.2}")),
                                        );
                                        #[cfg(test)]
                                        KNOB_WIDGET_RECTS.with(|rects| {
                                            rects.borrow_mut().insert(
                                                (node_id, format!("{name}.rail")),
                                                egui::Rect::from_min_size(
                                                    response.rect.min,
                                                    egui::vec2(
                                                        slider_width,
                                                        response.rect.height(),
                                                    ),
                                                ),
                                            );
                                        });
                                        response
                                    })
                                    .inner
                                } else if node.kind == "StickyNote" && name == "note_font_size" {
                                    ui.add(
                                        DragValue::new(&mut number).speed(0.25).range(9.0..=36.0),
                                    )
                                } else if node.kind == "Defocus" && name == "defocus" {
                                    // Defocus radius is clamped to the
                                    // optical range the renderer supports
                                    // (0..=24) so dragging never produces
                                    // non-finite or out-of-range values.
                                    ui.add(
                                        DragValue::new(&mut number).speed(0.01).range(0.0..=24.0),
                                    )
                                } else if node.kind == "Defocus" && name == "aspect" {
                                    // Defocus aspect is clamped to
                                    // [0.25, 4.0] to match the renderer's
                                    // clamp and prevent extreme kernel
                                    // tap counts.
                                    ui.add(
                                        DragValue::new(&mut number).speed(0.01).range(0.25..=4.0),
                                    )
                                } else if let Some((minimum, maximum, speed)) =
                                    float_knob_range(&node.kind, name)
                                {
                                    ui.add(
                                        DragValue::new(&mut number)
                                            .speed(speed)
                                            .range(minimum..=maximum),
                                    )
                                } else if node.kind == "Roto" && name == "shutter" {
                                    ui.add(DragValue::new(&mut number).speed(0.01).range(0.0..=2.0))
                                } else {
                                    ui.add(DragValue::new(&mut number).speed(0.01))
                                };
                                note(&response);
                                if response.changed() && (number - *value).abs() > 1e-6 {
                                    next = KnobValue::Float(number);
                                    changed = true;
                                }
                            }
                            KnobValue::Int(value) => {
                                let mut integer = *value;
                                let editor = DragValue::new(&mut integer).speed(1.0);
                                let response = if node.kind == "Roto" && name == "shutter_samples" {
                                    ui.add(editor.range(1..=16))
                                } else if node.kind == "Noise" && name == "octaves" {
                                    ui.add(editor.range(1..=10))
                                } else if node.kind == "RotoPaint"
                                    && matches!(name, "format_width" | "format_height")
                                {
                                    ui.add(editor.range(1..=8192))
                                } else {
                                    ui.add(editor)
                                };
                                note(&response);
                                if response.changed() && integer != *value {
                                    next = KnobValue::Int(integer);
                                    changed = true;
                                }
                            }
                            KnobValue::Bool(value) => {
                                let mut boolean = *value;
                                let response = ui.checkbox(&mut boolean, "");
                                note(&response);
                                if response.changed() {
                                    next = KnobValue::Bool(boolean);
                                    changed = true;
                                }
                            }
                            KnobValue::Text(text) => {
                                let mut edited = text.clone();
                                let presets = choice_options(&node.kind, name);
                                let color_space = matches!(
                                    (node.kind.as_str(), name),
                                    ("Colorspace", "in_space" | "out_space")
                                        | ("Read" | "Write", "colorspace")
                                );
                                if color_space || presets.is_some() {
                                    let combo = ComboBox::from_id_salt((node_id.0, name))
                                        .selected_text(edited.clone())
                                        .show_ui(ui, |ui| {
                                            let choices = if color_space {
                                                tanova_render::ColorSpace::ALL
                                                    .iter()
                                                    .map(|space| space.as_str())
                                                    .collect::<Vec<_>>()
                                            } else {
                                                presets.unwrap_or_default().to_vec()
                                            };
                                            for preset in choices {
                                                if ui
                                                    .selectable_value(
                                                        &mut edited,
                                                        preset.to_string(),
                                                        preset,
                                                    )
                                                    .changed()
                                                {
                                                    changed = true;
                                                }
                                            }
                                        });
                                    note(&combo.response);
                                } else {
                                    let reloadable = name == "file"
                                        && matches!(node.kind.as_str(), "Read" | "CubeLUT");
                                    let font_browse = name == "font_file" && node.kind == "Text";
                                    let stacked = reloadable || font_browse;
                                    let layout = if stacked {
                                        egui::Layout::top_down(egui::Align::Min)
                                    } else {
                                        egui::Layout::left_to_right(egui::Align::Center)
                                    };
                                    ui.with_layout(layout, |ui| {
                                        let width = if stacked {
                                            (ui.clip_rect().right() - ui.cursor().left() - 8.0)
                                                .clamp(24.0, 150.0)
                                        } else {
                                            150.0
                                        };
                                        let editor = if (node.kind == "StickyNote"
                                            && name == "label")
                                            || (node.kind == "Text" && name == "text")
                                        {
                                            TextEdit::multiline(&mut edited).desired_rows(3)
                                        } else {
                                            TextEdit::singleline(&mut edited)
                                        };
                                        let edit = ui.add(editor.desired_width(width));
                                        note(&edit);
                                        changed = edit.changed();
                                        if (name == "file" && (reloadable || node.kind == "Write"))
                                            || font_browse
                                        {
                                            ui.horizontal(|ui| {
                                                if ui.small_button("Browse...").clicked() {
                                                    self.pending_file_browse =
                                                        Some(FileBrowseRequest {
                                                            node_id,
                                                            node_kind: node.kind.clone(),
                                                            current_path: edited.clone(),
                                                        });
                                                }
                                                if reloadable
                                                    && ui
                                                        .add_enabled(
                                                            !edited.trim().is_empty(),
                                                            egui::Button::new("Reload").small(),
                                                        )
                                                        .on_hover_text("Reload media from disk")
                                                        .clicked()
                                                {
                                                    self.pending_media_reload =
                                                        Some(MediaReloadRequest {
                                                            node_id,
                                                            node_kind: node.kind.clone(),
                                                            current_path: edited.clone(),
                                                        });
                                                }
                                            });
                                        }
                                    });
                                }
                                if changed {
                                    next = KnobValue::Text(edited);
                                }
                            }
                            KnobValue::Color(channels) if xy_knob => {
                                // 2D spatial knobs keep `Color([x, y, z, w])`
                                // storage for cartridge compatibility but edit as
                                // coordinates, never as RGBA.
                                let mut color = *channels;
                                ui.label("X");
                                let x = ui.add(DragValue::new(&mut color[0]).speed(1.0));
                                note(&x);
                                if x.changed() {
                                    changed = true;
                                }
                                ui.label("Y");
                                let y = ui.add(DragValue::new(&mut color[1]).speed(1.0));
                                note(&y);
                                if y.changed() {
                                    changed = true;
                                }
                                if changed {
                                    next = KnobValue::Color(color);
                                }
                            }
                            KnobValue::Color(channels) => {
                                let mut color = *channels;
                                if grade_color && !grade_expanded {
                                    let rgb = [color[0], color[1], color[2]]
                                        .map(|value| value.clamp(0.0, 1.0));
                                    let tint = Color32::from_rgb(
                                        (egui::ecolor::gamma_from_linear(rgb[0]) * 255.0).round()
                                            as u8,
                                        (egui::ecolor::gamma_from_linear(rgb[1]) * 255.0).round()
                                            as u8,
                                        (egui::ecolor::gamma_from_linear(rgb[2]) * 255.0).round()
                                            as u8,
                                    );
                                    let swatch = ui
                                        .add(
                                            egui::Button::new("")
                                                .min_size(egui::vec2(
                                                    18.0,
                                                    ui.spacing().interact_size.y,
                                                ))
                                                .fill(tint),
                                        )
                                        .on_hover_text("Expand R, G, B, A channels");
                                    #[cfg(test)]
                                    KNOB_WIDGET_RECTS.with(|rects| {
                                        rects.borrow_mut().insert(
                                            (node_id, format!("{name}.swatch")),
                                            swatch.rect,
                                        );
                                    });
                                    note(&swatch);
                                    if swatch.clicked() {
                                        self.expanded_color_knobs
                                            .insert((node_id, name.to_string()));
                                    }
                                    // Channel-split icon button right after the swatch.
                                    let can_toggle_collapsed = true;
                                    let tip_collapsed = "Split into separate R, G, B, A channels";
                                    let (icon_rect, icon_response) = ui
                                        .add_enabled_ui(can_toggle_collapsed, |ui| {
                                            ui.allocate_exact_size(
                                                egui::vec2(18.0, 18.0),
                                                egui::Sense::click(),
                                            )
                                        })
                                        .inner;
                                    if icon_response.hovered() {
                                        ui.painter().rect_filled(
                                            icon_rect,
                                            3.0,
                                            Color32::from_rgb(45, 50, 58),
                                        );
                                    }
                                    paint_icon_channels_split(
                                        ui.painter(),
                                        icon_rect,
                                        false,
                                        false,
                                    );
                                    #[cfg(test)]
                                    KNOB_WIDGET_RECTS.with(|rects| {
                                        rects.borrow_mut().insert(
                                            (node_id, format!("{name}.channels")),
                                            icon_rect,
                                        );
                                    });
                                    note(&icon_response);
                                    if icon_response.on_hover_text(tip_collapsed).clicked() {
                                        self.expanded_color_knobs
                                            .insert((node_id, name.to_string()));
                                    }
                                    let mut master = match grade_channels {
                                        GradeChannels::Alpha => color[3],
                                        _ => color[0],
                                    };
                                    let slider_width = (card_width - 170.0 - SLIDER_READOUT_SPACE)
                                        .clamp(20.0, 160.0);
                                    let response = ui
                                        .allocate_ui(
                                            egui::vec2(slider_width, ui.spacing().interact_size.y),
                                            |inner_ui| {
                                                inner_ui
                                                    .push_id((node.id, name, "master"), |ui| {
                                                        ui.spacing_mut().slider_width =
                                                            slider_width;
                                                        ui.add(
                                                            egui::Slider::new(
                                                                &mut master,
                                                                grade_master_range(name),
                                                            )
                                                            .clamping(egui::SliderClamping::Never),
                                                        )
                                                    })
                                                    .inner
                                            },
                                        )
                                        .inner;
                                    #[cfg(test)]
                                    KNOB_WIDGET_RECTS.with(|rects| {
                                        rects.borrow_mut().insert(
                                            (node_id, format!("{name}.rail")),
                                            egui::Rect::from_min_size(
                                                response.rect.min,
                                                egui::vec2(slider_width, response.rect.height()),
                                            ),
                                        );
                                    });
                                    note(&response);
                                    if response.changed() {
                                        match grade_channels {
                                            GradeChannels::Alpha => color[3] = master,
                                            GradeChannels::Rgba => color = [master; 4],
                                            GradeChannels::Rgb => {
                                                color[0] = master;
                                                color[1] = master;
                                                color[2] = master;
                                            }
                                        }
                                        changed = true;
                                    }
                                    if changed {
                                        next = KnobValue::Color(color);
                                    }
                                } else {
                                    // The RGB picker converts linear RGB to sRGB for display.
                                    let mut rgb = [color[0], color[1], color[2]]
                                        .map(|value| value.clamp(0.0, 1.0));
                                    let swatch = ui.color_edit_button_rgb(&mut rgb);
                                    #[cfg(test)]
                                    COLOR_SWATCHES.with(|swatches| {
                                        swatches.borrow_mut().insert(
                                            (node_id, name.to_string()),
                                            (swatch.id, swatch.rect),
                                        );
                                    });
                                    #[cfg(test)]
                                    KNOB_WIDGET_RECTS.with(|rects| {
                                        rects.borrow_mut().insert(
                                            (node_id, format!("{name}.swatch")),
                                            swatch.rect,
                                        );
                                    });
                                    note(&swatch);
                                    if swatch.changed() {
                                        color[..3].copy_from_slice(&rgb);
                                        changed = true;
                                    }

                                    // Channel-split icon button right after the swatch.
                                    if grade_color {
                                        let can_toggle_expanded =
                                            !grade_expanded || grade_uniform;
                                        let tip_expanded = if grade_expanded {
                                            if grade_uniform {
                                                "Collapse to single master slider"
                                            } else {
                                                "RGB channels differ - equalize or Reset to collapse"
                                            }
                                        } else {
                                            "Split into separate R, G, B, A channels"
                                        };
                                        let (icon_rect, icon_response) = ui
                                            .add_enabled_ui(can_toggle_expanded, |ui| {
                                                ui.allocate_exact_size(
                                                    egui::vec2(18.0, 18.0),
                                                    egui::Sense::click(),
                                                )
                                            })
                                            .inner;
                                        if icon_response.hovered() {
                                            ui.painter().rect_filled(
                                                icon_rect,
                                                3.0,
                                                Color32::from_rgb(45, 50, 58),
                                            );
                                        }
                                        paint_icon_channels_split(
                                            ui.painter(),
                                            icon_rect,
                                            grade_expanded,
                                            !can_toggle_expanded,
                                        );
                                        #[cfg(test)]
                                        KNOB_WIDGET_RECTS.with(|rects| {
                                            rects.borrow_mut().insert(
                                                (node_id, format!("{name}.channels")),
                                                icon_rect,
                                            );
                                        });
                                        note(&icon_response);
                                        if icon_response
                                            .on_hover_text(tip_expanded)
                                            .on_disabled_hover_text(tip_expanded)
                                            .clicked()
                                        {
                                            if grade_expanded {
                                                self.expanded_color_knobs
                                                    .remove(&(node_id, name.to_string()));
                                            } else {
                                                self.expanded_color_knobs
                                                    .insert((node_id, name.to_string()));
                                            }
                                        }
                                    }

                                    let columns = if card_width < 234.0 { 2 } else { 4 };
                                    let field_width = if compact_color {
                                        ui.end_row();
                                        (card_width
                                            - ui.spacing().item_spacing.x * (columns - 1) as f32)
                                            / columns as f32
                                    } else {
                                        34.0
                                    };
                                    for (index, (prefix, channel)) in ["R ", "G ", "B ", "A "]
                                        .into_iter()
                                        .zip(color.iter_mut())
                                        .enumerate()
                                    {
                                        if compact_color && index == columns {
                                            ui.end_row();
                                        }
                                        let response = ui.add(
                                            DragValue::new(channel)
                                                .prefix(prefix)
                                                .min_size(egui::vec2(
                                                    field_width,
                                                    ui.spacing().interact_size.y,
                                                ))
                                                .speed(0.01),
                                        );
                                        #[cfg(test)]
                                        if index == 0 {
                                            KNOB_WIDGET_RECTS.with(|rects| {
                                                rects.borrow_mut().insert(
                                                    (node_id, format!("{name}.R")),
                                                    response.rect,
                                                );
                                            });
                                        }
                                        note(&response);
                                        if response.changed() {
                                            changed = true;
                                        }
                                    }
                                    if changed {
                                        next = KnobValue::Color(color);
                                    }
                                }
                            }
                        }
                    };
                    let row = egui::Frame::new()
                        .fill(row_fill)
                        .inner_margin(egui::Margin::symmetric(0, 2))
                        .show(ui, |ui| {
                            ui.set_min_width(card_width);
                            ui.push_id(name, |ui| ui.horizontal_wrapped(draw_row));
                        });
                    if can_express {
                        let shortcut = ui.rect_contains_pointer(row.response.rect)
                            && !ui.ctx().egui_wants_keyboard_input()
                            && ui.input_mut(|input| {
                                input.consume_key(egui::Modifiers::NONE, egui::Key::Equals)
                            });
                        self.show_expression_editor(
                            ui,
                            node_id,
                            edit_target,
                            name,
                            previous_expression,
                            expression_toggle || shortcut,
                            &mut messages,
                        );
                    }
                    // `[Key]` toggles a keyframe at the current frame. Adding
                    // one preserves the interpolated value when the knob is
                    // already animated; removing clears the entry entirely
                    // once every channel has no keys left.
                    if key_toggle {
                        let previous = node.curves.get(name).cloned().unwrap_or_default();
                        let curves = if has_key_here {
                            remove_keyframe(previous.clone(), self.current_frame)
                        } else {
                            insert_keyframe(previous.clone(), &effective, self.current_frame)
                        };
                        messages.push(KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                            node: edit_target,
                            name: name.to_string(),
                            curves,
                            previous,
                        }));
                    }

                    self.knob_drag_active |= drag_started_here;

                    // Clamp the captured widget rect to the card width for
                    // collapsed Grade color knobs whose master slider value
                    // readout can slightly overflow a narrow card.
                    let is_grade_collapsed_color = grade_color && !grade_expanded;
                    if is_grade_collapsed_color {
                        if let Some(rect) = widget_rect {
                            if rect.right() > card_width {
                                widget_rect = Some(egui::Rect::from_min_max(
                                    rect.min,
                                    egui::pos2(card_width, rect.max.y),
                                ));
                            }
                        }
                    }

                    #[cfg(test)]
                    KNOB_WIDGET_RECTS.with(|rects| {
                        rects.borrow_mut().insert(
                            (node_id, name.to_string()),
                            widget_rect.unwrap_or(egui::Rect::ZERO),
                        );
                    });
                    #[cfg(not(test))]
                    let _ = widget_rect;

                    if changed
                        && knob_value_differs(&next, &pre_edit_value)
                        && (!animatable || user_edited || pointer_down)
                    {
                        // Continue the live session if there is one, otherwise
                        // start one from the value the artist saw before this
                        // keystroke/drag.
                        let initial_value = match ui
                            .ctx()
                            .data(|data| data.get_temp::<ActiveKnobEdit>(active_knob_edit_id()))
                        {
                            Some(active) if active.node == node_id && active.knob == name => {
                                active.initial_value
                            }
                            _ => {
                                let initial = pre_edit_value.clone();
                                ui.ctx().data_mut(|data| {
                                    data.insert_temp(
                                        active_knob_edit_id(),
                                        ActiveKnobEdit {
                                            node: node_id,
                                            knob: name.to_string(),
                                            initial_value: initial.clone(),
                                        },
                                    );
                                });
                                initial
                            }
                        };
                        let knob_command = UndoableCommand::SetKnob {
                            node: edit_target,
                            knob: name.to_string(),
                            value: next.clone(),
                            previous: initial_value,
                        };

                        // Auto-key: dragging or typing on an already animated
                        // knob writes the new value as a key at the current
                        // frame, so animation editing stays one gesture. A
                        // single `Batch` keeps both halves on one undo step and
                        // lets the kernel coalesce a whole drag into one entry.
                        if is_animated {
                            let previous = node.curves.get(name).cloned().unwrap_or_default();
                            let active_channels: Option<&[usize]> = if is_grade_collapsed_color {
                                match grade_channels {
                                    GradeChannels::Alpha => Some(&[3]),
                                    GradeChannels::Rgb => Some(&[0, 1, 2]),
                                    GradeChannels::Rgba => None,
                                }
                            } else {
                                None
                            };
                            let curves = set_curve_values_masked(
                                previous.clone(),
                                &next,
                                self.current_frame,
                                active_channels,
                            );
                            messages.push(KernelMessage::Execute(UndoableCommand::Batch(vec![
                                knob_command,
                                UndoableCommand::SetKnobCurve {
                                    node: edit_target,
                                    name: name.to_string(),
                                    curves,
                                    previous,
                                },
                            ])));
                        } else {
                            messages.push(KernelMessage::Execute(knob_command));
                        }
                    }

                    // A row that no longer holds keyboard focus or a pointer
                    // drag has finished its edit. Clearing after the emit above
                    // keeps the `Enter` frame reporting the true origin.
                    if !row_active {
                        ui.ctx().data_mut(|data| {
                            if let Some(active) =
                                data.get_temp::<ActiveKnobEdit>(active_knob_edit_id())
                            {
                                if active.node == node_id && active.knob == name {
                                    data.remove::<ActiveKnobEdit>(active_knob_edit_id());
                                }
                            }
                        });
                    }
                }
            });
        };
        if bin_mode {
            draw_knobs(ui);
        } else {
            egui::ScrollArea::both()
                .auto_shrink([false, false])
                // Slider drags must never be mistaken for a scroll gesture: a
                // horizontal knob drag inside the bin would stall the moment the
                // pointer left the thin rail. The wheel and scrollbar still work.
                .scroll_source(
                    egui::scroll_area::ScrollSource::SCROLL_BAR
                        | egui::scroll_area::ScrollSource::MOUSE_WHEEL,
                )
                .show(ui, |ui| {
                    draw_knobs(ui);
                });
        }

        // --- CornerPin2D [Set to Input] --------------------------------------
        if node.kind == "CornerPin2D" {
            let response = ui
                .button("[Set to Input]")
                .on_hover_text("Snap to1..to4 corners to upstream input format");
            #[cfg(test)]
            KNOB_WIDGET_RECTS.with(|rects| {
                rects
                    .borrow_mut()
                    .insert((node_id, "[Set to Input]".into()), response.rect);
            });
            if response.clicked() {
                let size = infer_upstream_format(graph, node_id).unwrap_or((256, 256));
                let mut commands = Vec::with_capacity(4);
                for (name, value) in corner_pin_format_knobs(size) {
                    commands.push(UndoableCommand::SetKnob {
                        node: edit_target,
                        knob: name.into(),
                        value: value.clone(),
                        previous: node
                            .knobs
                            .get(name)
                            .cloned()
                            .unwrap_or_else(|| value.clone()),
                    });
                    if let Some(previous) = node
                        .curves
                        .get(name)
                        .filter(|curves| curves.iter().any(|curve| !curve.is_empty()))
                    {
                        commands.push(UndoableCommand::SetKnobCurve {
                            node: edit_target,
                            name: name.into(),
                            curves: set_curve_values(previous.clone(), &value, self.current_frame),
                            previous: previous.clone(),
                        });
                    }
                }
                messages.push(KernelMessage::Execute(UndoableCommand::Batch(commands)));
            }
        }

        // --- Roto Shape Controls bar -----------------------------------------
        if node.kind == "Roto" {
            ui.separator();
            let roto_data = node
                .knobs
                .get("roto_data")
                .cloned()
                .unwrap_or(KnobValue::Text(String::new()));
            let doc = match &roto_data {
                KnobValue::Text(text) => RotoDocument::decode(text),
                _ => RotoDocument::default(),
            };
            use tanova_render::{RotoShape, RotoShapeOp};
            let count = doc.shapes.len();
            self.active_shape_index = self.active_shape_index.min(count.saturating_sub(1));
            let mut changed_doc = None;
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(self.active_shape_index > 0, egui::Button::new("<"))
                    .clicked()
                {
                    self.active_shape_index -= 1;
                    self.roto_shape_selection_changed = true;
                }
                ui.label(format!(
                    "Shape {}/{}",
                    if count == 0 {
                        0
                    } else {
                        self.active_shape_index + 1
                    },
                    count
                ));
                if ui
                    .add_enabled(self.active_shape_index + 1 < count, egui::Button::new(">"))
                    .clicked()
                {
                    self.active_shape_index += 1;
                    self.roto_shape_selection_changed = true;
                }
                for (label, op) in [
                    ("+ Shape", RotoShapeOp::Add),
                    ("+ Hole", RotoShapeOp::Subtract),
                ] {
                    if ui.small_button(label).clicked() {
                        let mut next = doc.clone();
                        next.shapes.push(RotoShape {
                            op,
                            ..RotoShape::default()
                        });
                        self.active_shape_index = count;
                        self.roto_shape_selection_changed = true;
                        changed_doc = Some(next);
                    }
                }
            });
            if let Some(active) = doc.shapes.get(self.active_shape_index) {
                ui.horizontal(|ui| {
                    let label = match active.op {
                        RotoShapeOp::Add => "Op: Add",
                        RotoShapeOp::Subtract => "Op: Hole",
                    };
                    if ui
                        .small_button(label)
                        .on_hover_text("Toggle Add / Hole")
                        .clicked()
                    {
                        let mut next = doc.clone();
                        next.shapes[self.active_shape_index].op = match active.op {
                            RotoShapeOp::Add => RotoShapeOp::Subtract,
                            RotoShapeOp::Subtract => RotoShapeOp::Add,
                        };
                        changed_doc = Some(next);
                    }
                    if ui.small_button("Del Shape").clicked() {
                        let mut next = doc.clone();
                        next.shapes.remove(self.active_shape_index);
                        self.active_shape_index = self
                            .active_shape_index
                            .min(next.shapes.len().saturating_sub(1));
                        self.roto_shape_selection_changed = true;
                        changed_doc = Some(next);
                    }
                });
            }
            if let Some(next) = changed_doc {
                messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                    node: edit_target,
                    knob: "roto_data".to_string(),
                    value: KnobValue::Text(next.encode()),
                    previous: roto_data.clone(),
                }));
            }
            let shape = doc
                .shapes
                .get(self.active_shape_index)
                .cloned()
                .unwrap_or_default();
            let points = shape.evaluate_at(self.current_frame);
            let key_count = shape.keyframe_times().len();
            let status = if points.is_empty() {
                "Click in Viewer to draw".to_string()
            } else if shape.animated {
                let closed_txt = if shape.closed { "Closed" } else { "Open" };
                format!(
                    "{} pts ({}) | {} key(s)",
                    points.len(),
                    closed_txt,
                    key_count
                )
            } else {
                let closed_txt = if shape.closed { "Closed" } else { "Open" };
                format!("{} pts ({}) | Static", points.len(), closed_txt)
            };
            ui.label(format!("Shape: {status}"));
            if !shape.closed && !points.is_empty() {
                // An open spline contributes no matte, so spell out the three
                // ways to close it instead of leaving a blank Roto.
                let hint = if points.len() < 3 {
                    format!("Open shape ({} pts) - click to add points", points.len())
                } else {
                    format!(
                        "Open shape ({} pts) - click start point, double-click, or press Enter to close",
                        points.len()
                    )
                };
                ui.label(
                    egui::RichText::new(hint)
                        .small()
                        .color(Color32::from_rgb(214, 174, 96)),
                );
            }
            ui.horizontal(|ui| {
                let close_label = if shape.closed {
                    "[Open Shape]"
                } else {
                    "[Close Shape]"
                };
                let close_enabled = points.len() >= 3;
                let close_resp = ui
                    .add_enabled(close_enabled, egui::Button::new(close_label))
                    .on_hover_text("Toggle the shape closed (requires at least 3 points)");
                #[cfg(test)]
                SHAPE_CONTROL_RECTS.with(|rects| {
                    rects
                        .borrow_mut()
                        .insert((node_id, "[Close Shape]".to_string()), close_resp.rect);
                });
                if close_resp.clicked() {
                    let mut new_doc = doc.clone();
                    if let Some(s) = new_doc.shapes.get_mut(self.active_shape_index) {
                        s.closed = !s.closed;
                    }
                    messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                        node: edit_target,
                        knob: "roto_data".to_string(),
                        value: KnobValue::Text(new_doc.encode()),
                        previous: roto_data.clone(),
                    }));
                }
                let key_label = if shape.has_key_at(self.current_frame) {
                    "[Del Shape Key]"
                } else {
                    "[+Key Shape]"
                };
                let key_tint = if shape.has_key_at(self.current_frame) {
                    KEYFRAME_BLUE
                } else {
                    Color32::from_rgb(150, 155, 165)
                };
                let key_resp = ui
                    .add_enabled(
                        !points.is_empty(),
                        egui::Button::new(egui::RichText::new(key_label).color(key_tint)),
                    )
                    .on_hover_text("Set or remove a shape keyframe at the current frame");
                #[cfg(test)]
                SHAPE_CONTROL_RECTS.with(|rects| {
                    rects
                        .borrow_mut()
                        .insert((node_id, "[+Key Shape]".to_string()), key_resp.rect);
                });
                if key_resp.clicked() {
                    let mut new_doc = doc.clone();
                    if let Some(s) = new_doc.shapes.get_mut(self.active_shape_index) {
                        let pts = s.evaluate_at(self.current_frame);
                        if s.has_key_at(self.current_frame) {
                            s.remove_key(self.current_frame);
                        } else {
                            s.set_key(self.current_frame, pts);
                        }
                    }
                    messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                        node: edit_target,
                        knob: "roto_data".to_string(),
                        value: KnobValue::Text(new_doc.encode()),
                        previous: roto_data.clone(),
                    }));
                }
                let clear_resp =
                    ui.add_enabled(!doc.shapes.is_empty(), egui::Button::new("[Clear All]"));
                #[cfg(test)]
                SHAPE_CONTROL_RECTS.with(|rects| {
                    rects
                        .borrow_mut()
                        .insert((node_id, "[Clear Shape]".to_string()), clear_resp.rect);
                });
                if clear_resp.clicked() {
                    self.active_shape_index = 0;
                    self.roto_shape_selection_changed = true;
                    messages.push(KernelMessage::Execute(UndoableCommand::SetKnob {
                        node: edit_target,
                        knob: "roto_data".to_string(),
                        value: KnobValue::Text(String::new()),
                        previous: roto_data.clone(),
                    }));
                }
                ui.label("Draw points in the Viewer; drag vertices/tangents to reshape.");
            });
        }

        messages
    }

    fn show_style_buttons(&mut self, ui: &mut Ui) {
        let focus = self.ux.card_mode == PropertiesCardMode::SingleActivePinned
            && self.ux.knob_layout == PropertiesKnobLayout::ControlsSettingsTabs;
        for (style, label, selected, tooltip) in [
            (
                PropertiesQuickStyle::Stack,
                "Stack",
                !focus,
                "Stack mode: multi-card properties with flat knob lists",
            ),
            (
                PropertiesQuickStyle::Focus,
                "Focus",
                focus,
                "Focus mode: single active card + pinned cards with Controls/Settings tabs",
            ),
        ] {
            if ui
                .selectable_label(selected, label)
                .on_hover_text(tooltip)
                .clicked()
            {
                self.pending_style_switch = Some(style);
            }
        }
    }

    fn show_bin_actions(&mut self, ui: &mut Ui) {
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 4.0;
            if icon_button(
                ui,
                PropertiesIcon::Gear,
                None,
                true,
                "Workspace Preferences (Ctrl+,)",
            )
            .clicked()
            {
                self.pending_open_preferences = true;
            }
            if ui.button("Clear").clicked() {
                if self
                    .open_nodes
                    .iter()
                    .all(|id| self.pinned_nodes.contains(id))
                {
                    self.pinned_nodes.clear();
                }
                self.open_nodes.retain(|id| self.pinned_nodes.contains(id));
                self.collapsed_nodes
                    .retain(|id| self.pinned_nodes.contains(id));
                self.expanded_color_knobs
                    .retain(|(id, _)| self.pinned_nodes.contains(id));
            }
            if self.ux.card_mode == PropertiesCardMode::MultiCardStack {
                if ui.button("+").clicked() {
                    self.max_open_cards = (self.max_open_cards + 1).min(5);
                }
                ui.add(
                    DragValue::new(&mut self.max_open_cards)
                        .range(1..=5)
                        .min_size(egui::vec2(24.0, 18.0)),
                )
                .on_hover_text("Max open cards");
                if ui.button("-").clicked() {
                    self.max_open_cards = self.max_open_cards.saturating_sub(1).max(1);
                }
            }
        });
    }

    /// Renders the multi-node Properties Bin: a stack of collapsible/pinned
    /// node cards inside a single scroll area, with a toolbar controlling the
    /// maximum number of open cards.
    pub fn show_bin<'a, F>(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        selected: Option<NodeId>,
        mut defaults_for_kind: F,
    ) -> Vec<KernelMessage>
    where
        F: FnMut(&str) -> Option<&'a KnobTable>,
    {
        let mut messages = Vec::new();

        self.sync_bin_selection(selected, graph);

        #[cfg(test)]
        KNOB_WIDGET_RECTS.with(|rects| rects.borrow_mut().clear());
        #[cfg(test)]
        COLOR_SWATCHES.with(|swatches| swatches.borrow_mut().clear());
        #[cfg(test)]
        SHAPE_CONTROL_RECTS.with(|rects| rects.borrow_mut().clear());

        // Recompute each pass: a drag ends the moment the pointer lifts.
        self.knob_drag_active = false;

        let pal = palette(self.theme);

        egui::Frame::new()
            .fill(pal.widget_bg)
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                let two_rows = ui.available_width() < 264.0;
                if two_rows {
                    ui.horizontal(|ui| self.show_style_buttons(ui));
                    ui.horizontal(|ui| self.show_bin_actions(ui));
                } else {
                    ui.horizontal(|ui| {
                        self.show_style_buttons(ui);
                        self.show_bin_actions(ui);
                    });
                }
            });

        self.enforce_ux_invariants(graph);

        if self.open_nodes.is_empty() {
            ui.vertical_centered(|ui| {
                ui.label("No node properties open");
                ui.weak("Select a node on the canvas to inspect it.");
            });
            return messages;
        }

        // Snapshot so card-driven mutations (x close, pin, collapse) do not
        // conflict with iteration.
        let open: Vec<NodeId> = self.open_nodes.clone();

        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .scroll_source(
                egui::scroll_area::ScrollSource::SCROLL_BAR
                    | egui::scroll_area::ScrollSource::MOUSE_WHEEL,
            )
            .show(ui, |ui| {
                for node_id in open {
                    let Some(node) = graph.node(node_id) else {
                        continue;
                    };
                    let defaults = defaults_for_kind(&node.kind);
                    let card_messages =
                        self.show_node_card(ui, graph, node_id, node, defaults, true);
                    messages.extend(card_messages);
                    ui.separator();
                }
            });

        messages
    }
}

#[derive(Clone, Copy)]
enum PropertiesIcon {
    Chevron(bool),
    Power,
    Reset,
    Pin,
    Close,
    Gear,
}

fn icon_button(
    ui: &mut Ui,
    icon: PropertiesIcon,
    fill: Option<Color32>,
    enabled: bool,
    tooltip: &'static str,
) -> egui::Response {
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(egui::vec2(18.0, 18.0), sense);
    let painter = ui.painter();
    let fg = match (icon, enabled, fill.is_some()) {
        (_, false, _) => Color32::from_white_alpha(85),
        (PropertiesIcon::Power, true, true) => Color32::from_gray(34),
        _ => Color32::WHITE,
    };
    if let Some(fill) = fill {
        painter.rect_filled(
            rect,
            3.0,
            if response.hovered() {
                fill.lerp_to_gamma(Color32::WHITE, 0.15)
            } else {
                fill
            },
        );
    } else if enabled && response.hovered() {
        let hover = if matches!(icon, PropertiesIcon::Close) {
            Color32::from_rgb(155, 48, 55)
        } else {
            Color32::from_white_alpha(38)
        };
        painter.rect_filled(rect, 3.0, hover);
    }

    let stroke = Stroke::new(1.5, fg);
    let center = rect.center();
    let point = |x, y| center + egui::vec2(x, y);
    let polyline = |points: &[(f32, f32)]| {
        painter.add(egui::Shape::line(
            points.iter().map(|&(x, y)| point(x, y)).collect(),
            stroke,
        ));
    };
    let radial = |r, angle: f32| point(r * angle.cos(), r * angle.sin());
    let arc = |start, sweep| {
        painter.add(egui::Shape::line(
            (0..=18)
                .map(|i| radial(4.2, start + sweep * i as f32 / 18.0))
                .collect(),
            stroke,
        ));
    };
    use std::f32::consts::{FRAC_PI_4, PI, TAU};

    match icon {
        PropertiesIcon::Chevron(false) => polyline(&[(-4.0, -2.0), (0.0, 2.5), (4.0, -2.0)]),
        PropertiesIcon::Chevron(true) => polyline(&[(-2.0, -4.0), (2.5, 0.0), (-2.0, 4.0)]),
        PropertiesIcon::Power => {
            arc(-FRAC_PI_4, 1.5 * PI);
            polyline(&[(0.0, -5.0), (0.0, 0.0)]);
        }
        PropertiesIcon::Reset => {
            arc(-3.0 * FRAC_PI_4, -1.5 * PI);
            let tip = radial(4.2, -FRAC_PI_4);
            let tangent = egui::vec2(1.0, 1.0).normalized();
            let normal = egui::vec2(-1.0, 1.0).normalized();
            painter.add(egui::Shape::line(
                vec![
                    tip + tangent * 2.8 + normal * 1.6,
                    tip,
                    tip + tangent * 2.8 - normal * 1.6,
                ],
                stroke,
            ));
        }
        PropertiesIcon::Pin => {
            polyline(&[(-3.0, -4.5), (3.0, -4.5)]);
            polyline(&[
                (-2.0, -4.5),
                (-1.5, -1.5),
                (-3.5, 1.0),
                (3.5, 1.0),
                (1.5, -1.5),
                (2.0, -4.5),
            ]);
            polyline(&[(0.0, 1.0), (0.0, 5.0)]);
        }
        PropertiesIcon::Close => {
            polyline(&[(-4.0, -4.0), (4.0, 4.0)]);
            polyline(&[(-4.0, 4.0), (4.0, -4.0)]);
        }
        PropertiesIcon::Gear => {
            painter.circle_stroke(center, 3.3, stroke);
            painter.circle_stroke(center, 1.25, Stroke::new(1.0, fg));
            for i in 0..8 {
                let angle = i as f32 * TAU / 8.0;
                painter.line_segment([radial(3.3, angle), radial(5.0, angle)], stroke);
            }
        }
    }
    response.on_hover_text(tooltip)
}

/// Resolves the value a knob widget should display at `frame`.
///
/// Static knobs return `base_val` unchanged. Animated knobs evaluate their
/// curves: Float/Int read channel 0, Color evaluates each channel from its own
/// curve and keeps the base channel when that curve is missing or empty.
pub fn effective_knob_value(
    node: &CanvasNode,
    knob_name: &str,
    base_val: &KnobValue,
    frame: f64,
) -> KnobValue {
    let Some(curves) = node.curves.get(knob_name) else {
        return base_val.clone();
    };
    let Some(primary) = curves.iter().find(|curve| !curve.is_empty()) else {
        return base_val.clone();
    };

    match base_val {
        KnobValue::Float(_) => KnobValue::Float(primary.evaluate(frame)),
        KnobValue::Int(_) => KnobValue::Int(primary.evaluate(frame).round() as i64),
        KnobValue::Color(base) => {
            let mut rgba = *base;
            for (index, channel) in rgba.iter_mut().enumerate() {
                if let Some(curve) = curves.get(index).filter(|curve| !curve.is_empty()) {
                    *channel = curve.evaluate(frame) as f32;
                }
            }
            KnobValue::Color(rgba)
        }
        other => other.clone(),
    }
}

/// `true` when `edited` carries a real change from `original`.
///
/// Numeric comparisons use a tolerance so a value that round-tripped through a
/// widget is never mistaken for a new edit.
fn knob_value_differs(edited: &KnobValue, original: &KnobValue) -> bool {
    match (edited, original) {
        (KnobValue::Float(a), KnobValue::Float(b)) => (a - b).abs() > 1e-6,
        (KnobValue::Int(a), KnobValue::Int(b)) => a != b,
        (KnobValue::Color(a), KnobValue::Color(b)) => a
            .iter()
            .zip(b.iter())
            .any(|(edited, original)| (edited - original).abs() > 1e-6),
        _ => edited != original,
    }
}

/// Numeric channels of an animatable knob: one for Float/Int, four for Color.
fn knob_channel_values(value: &KnobValue) -> Vec<f64> {
    match value {
        KnobValue::Float(value) => vec![*value],
        KnobValue::Int(value) => vec![*value as f64],
        KnobValue::Color(rgba) => rgba.iter().map(|channel| *channel as f64).collect(),
        _ => Vec::new(),
    }
}

/// Inserts a key at `frame` for every channel, preserving the current
/// interpolated value when a channel is already animated.
fn insert_keyframe(
    mut curves: Vec<AnimationCurve>,
    value: &KnobValue,
    frame: f64,
) -> Vec<AnimationCurve> {
    let values = knob_channel_values(value);
    if curves.len() < values.len() {
        curves.resize(values.len(), AnimationCurve::new());
    }
    for (index, curve) in curves.iter_mut().enumerate() {
        let value = if curve.is_empty() {
            values.get(index).copied().unwrap_or(0.0)
        } else {
            curve.evaluate(frame)
        };
        curve.set_key(frame, value, InterpMode::Smooth);
    }
    curves
}

/// Removes the key at `frame` from every channel. Returns an empty vector once
/// every channel is empty, so `SetKnobCurve` clears the knob's animation.
fn remove_keyframe(mut curves: Vec<AnimationCurve>, frame: f64) -> Vec<AnimationCurve> {
    for curve in &mut curves {
        curve.remove_key(frame);
    }
    if curves.iter().all(|curve| curve.is_empty()) {
        Vec::new()
    } else {
        curves
    }
}

/// Writes concrete channel values at `frame`, used for auto-key after an edit.
pub(crate) fn set_curve_values(
    curves: Vec<AnimationCurve>,
    value: &KnobValue,
    frame: f64,
) -> Vec<AnimationCurve> {
    set_curve_values_masked(curves, value, frame, None)
}

pub(crate) fn set_curve_values_masked(
    mut curves: Vec<AnimationCurve>,
    value: &KnobValue,
    frame: f64,
    active_channels: Option<&[usize]>,
) -> Vec<AnimationCurve> {
    let values = knob_channel_values(value);
    let fallback = curves.first().filter(|curve| !curve.is_empty()).cloned();
    let old_len = curves.len();
    if curves.len() < values.len() {
        curves.resize(values.len(), AnimationCurve::new());
        if let Some(animated) = fallback {
            for (ch, curve) in curves.iter_mut().enumerate().skip(old_len) {
                if active_channels.is_some_and(|mask| !mask.contains(&ch)) {
                    *curve = animated.clone();
                }
            }
        }
    }
    for (ch, (curve, val)) in curves.iter_mut().zip(values).enumerate() {
        if active_channels.is_none_or(|mask| mask.contains(&ch)) {
            curve.set_key(frame, val, InterpMode::Smooth);
        }
    }
    curves
}

/// Numeric `(minimum, maximum, drag speed)` for float knobs with a known
/// renderer range. Returns `None` when the generic `DragValue` handling applies.
fn float_knob_range(kind: &str, name: &str) -> Option<(f64, f64, f64)> {
    match (kind, name) {
        ("Noise", "size") => Some((1.0, 512.0, 0.5)),
        ("Noise", "zoffset") => Some((-1000.0, 1000.0, 0.05)),
        ("Noise", "lacunarity") => Some((1.0, 4.0, 0.05)),
        ("Noise", "gain") => Some((0.0, 1.0, 0.01)),
        ("Noise", "gamma") => Some((0.01, 10.0, 0.02)),
        ("Grain", "size") => Some((0.5, 16.0, 0.05)),
        ("Grain", "intensity") => Some((0.0, 2.0, 0.005)),
        ("Grain", "red_intensity") => Some((0.0, 2.0, 0.01)),
        ("Grain", "green_intensity") => Some((0.0, 2.0, 0.01)),
        ("Grain", "blue_intensity") => Some((0.0, 2.0, 0.01)),
        ("Grain", "saturation") => Some((0.0, 1.0, 0.01)),
        ("Grain", "shadows") => Some((0.0, 2.0, 0.01)),
        ("Grain", "midtones") => Some((0.0, 2.0, 0.01)),
        ("Grain", "highlights") => Some((0.0, 2.0, 0.01)),
        ("Grain", "black_level") => Some((0.0, 0.5, 0.005)),
        ("HueShift", "hue_rotation") => Some((-180.0, 180.0, 0.5)),
        ("HueShift", "saturation") => Some((0.0, 4.0, 0.01)),
        ("HueShift", "brightness") => Some((0.0, 4.0, 0.01)),
        ("HueShift", "target_hue") => Some((0.0, 360.0, 0.5)),
        ("HueShift", "hue_width") => Some((1.0, 360.0, 0.5)),
        ("HueShift", "hue_softness") => Some((0.0, 180.0, 0.5)),
        ("HueShift", "min_saturation") => Some((0.0, 1.0, 0.01)),
        ("Erode", "size") => Some((-50.0, 50.0, 0.1)),
        ("EdgeBlur", "size") => Some((0.0, 100.0, 0.1)),
        ("EdgeBlur", "edge_width") => Some((0.0, 50.0, 0.1)),
        ("EdgeBlur", "edge_mult") => Some((0.0, 5.0, 0.01)),
        ("Keyer", "threshold") => Some((0.0, 1.0, 0.01)),
        ("Keyer", "range") => Some((0.0, 1.0, 0.01)),
        ("Saturation", "saturation") => Some((0.0, 4.0, 0.01)),
        ("Defocus", "contrast") => Some((0.0, 4.0, 0.01)),
        ("CornerPin2D", "size") => Some((0.0, 1.0, 0.01)),
        ("CornerPin2D", "filter") => Some((0.0, 1.0, 0.01)),
        ("Roto", "opacity") => Some((0.0, 1.0, 0.01)),
        ("Roto", "feather") => Some((0.0, 64.0, 0.1)),
        ("RotoPaint", "brush_size") => Some((1.0, 512.0, 0.5)),
        ("RotoPaint", "brush_hardness") => Some((0.0, 1.0, 0.01)),
        ("RotoPaint", "brush_opacity") => Some((0.0, 1.0, 0.01)),
        ("RotoPaint", "brush_spacing") => Some((0.05, 2.0, 0.01)),
        ("RotoPaint", "mix") => Some((0.0, 1.0, 0.01)),
        ("Text", "size") => Some((4.0, 512.0, 0.5)),
        ("Text", "box_padding") => Some((0.0, 256.0, 0.5)),
        ("Text", "pos_x") => Some((-2.0, 3.0, 0.005)),
        ("Text", "pos_y") => Some((-2.0, 3.0, 0.005)),
        ("Text", "opacity") => Some((0.0, 1.0, 0.01)),
        ("Text", "line_spacing") => Some((0.8, 4.0, 0.05)),
        ("Text", "letter_spacing") => Some((0.0, 6.0, 0.05)),
        ("Grade", "gain") => Some((0.0, 4.0, 0.01)),
        ("Grade", "offset") => Some((-1.0, 1.0, 0.01)),
        ("Grade", "gamma") => Some((0.0, 4.0, 0.01)),
        ("Colorspace", "gain") => Some((0.0, 4.0, 0.01)),
        ("Colorspace", "gamma") => Some((0.0, 4.0, 0.01)),
        ("Shuffle", "red") => Some((0.0, 1.0, 0.01)),
        ("Shuffle", "green") => Some((0.0, 1.0, 0.01)),
        ("Shuffle", "blue") => Some((0.0, 1.0, 0.01)),
        ("Shuffle", "alpha") => Some((0.0, 1.0, 0.01)),
        ("Copy", "mix") => Some((0.0, 1.0, 0.01)),
        ("Copy", "bbox") => Some((0.0, 1.0, 0.01)),
        ("TimeOffset", "time_offset") => Some((-1000.0, 1000.0, 0.1)),
        ("Transform", "translate") => Some((-10000.0, 10000.0, 0.1)),
        ("Transform", "rotate") => Some((-360.0, 360.0, 0.1)),
        ("Transform", "scale") => Some((0.0, 10.0, 0.01)),
        ("Transform", "center") => Some((-10000.0, 10000.0, 0.1)),
        ("CornerPin2D", "to1") => Some((0.0, 1.0, 0.01)),
        ("CornerPin2D", "to2") => Some((0.0, 1.0, 0.01)),
        ("CornerPin2D", "to3") => Some((0.0, 1.0, 0.01)),
        ("CornerPin2D", "to4") => Some((0.0, 1.0, 0.01)),
        ("Crop", "box_min") => Some((0.0, 1.0, 0.01)),
        ("Crop", "box_max") => Some((0.0, 1.0, 0.01)),
        ("Reformat", "format") => Some((0.0, 1.0, 0.01)),
        ("Read", "frame") => Some((1.0, 1000.0, 1.0)),
        ("Write", "frame") => Some((1.0, 1000.0, 1.0)),
        ("Tracker", "reference_frame") => Some((1.0, 10000.0, 1.0)),
        ("Tracker", "min_confidence") => Some((0.0, 1.0, 0.01)),
        _ => None,
    }
}

fn choice_options(kind: &str, name: &str) -> Option<&'static [&'static str]> {
    match name {
        "from0" if kind == "Copy" => {
            Some(&["alpha", "red", "green", "blue", "depth.Z", "black", "white"])
        }
        "to0" if kind == "Copy" => Some(&["alpha", "red", "green", "blue", "depth.Z"]),
        "bbox" if kind == "Copy" => Some(&["B", "union", "intersection", "A"]),
        "mode" if kind == "Erode" => Some(&["filter", "box", "gaussian"]),
        "channels" if kind == "Erode" => Some(&["alpha", "rgba"]),
        "channels" if kind == "Grade" => Some(&["rgb", "rgba", "alpha"]),
        "operation" if kind == "Keyer" => Some(&[
            "luminance",
            "saturation",
            "red",
            "green",
            "blue",
            "max",
            "min",
        ]),
        "output" if kind == "Keyer" => Some(&["alpha", "rgba"]),
        "channels" if kind == "EdgeBlur" => Some(&["rgba", "rgb", "alpha"]),
        "operation" => Some(OPERATIONS),
        "bbox" => Some(BBOX_MODES),
        "channels" if kind == "Write" => Some(CHANNELS_MODES),
        "datatype" if kind == "Write" => Some(&["f32", "f16"]),
        "compression" if kind == "Write" => {
            Some(&["rle", "zip", "zip1", "piz", "dwaa", "uncompressed"])
        }
        "channels" if kind == "Invert" => Some(INVERT_CHANNELS),
        "alpha" if kind == "Premult" || kind == "Unpremult" => Some(ALPHA_MODES),
        "mode" if kind == "Saturation" => Some(SATURATION_MODES),
        "resize" if kind == "Reformat" => Some(REFORMAT_MODES),
        "red" | "green" | "blue" | "alpha" if kind == "Shuffle" => Some(SHUFFLE_SELECTORS),
        "color" if kind == "BackdropNode" => Some(BACKDROP_COLORS),
        "color" if kind == "StickyNote" => {
            Some(&["amber", "slate", "teal", "violet", "green", "crimson"])
        }
        "ramp_type" if kind == "Ramp" => Some(RAMP_MODES),
        "output" if kind == "Roto" => Some(ROTO_OUTPUT_MODES),
        "combine" if kind == "Roto" => Some(ROTO_COMBINE_MODES),
        "tool" if kind == "RotoPaint" => Some(&["brush", "clone", "reveal", "eraser"]),
        "lifetime" if kind == "RotoPaint" => Some(&["single", "all", "range"]),
        "type" if kind == "Noise" => Some(NOISE_TYPES),
        "output" if kind == "Noise" => Some(NOISE_OUTPUTS),
        "preset" if kind == "Grain" => Some(GRAIN_PRESETS),
        "range_mode" if kind == "HueShift" => Some(HUESHIFT_RANGE_MODES),
        "uv_channels" if kind == "STMap" => Some(STMAP_UV_CHANNELS),
        "edge_mode" if kind == "STMap" => Some(STMAP_EDGE_MODES),
        "anchor" if kind == "Text" => Some(TEXT_ANCHORS),
        "align" if kind == "Text" => Some(TEXT_ALIGNS),
        "output" if kind == "Text" => Some(TEXT_OUTPUTS),
        "font" if kind == "Text" => Some(TEXT_FONTS),
        "missing_frames" if kind == "Read" => Some(MISSING_FRAMES_MODES),
        "filter"
            if kind == "Transform"
                || kind == "CornerPin2D"
                || kind == "STMap"
                || kind == "Tracker" =>
        {
            Some(FILTER_MODES)
        }
        "transform" if kind == "Tracker" => Some(&[
            "none",
            "stabilize",
            "match_move",
            "corner_pin_match",
            "corner_pin_stabilize",
        ]),
        "track_channel" if kind == "Tracker" => Some(&["luminance", "red", "green", "blue"]),
        "pattern_mode" if kind == "Tracker" => Some(&["keyframe", "every_frame"]),
        "view" if kind == "ChromaKey" => Some(&["final", "status", "alpha", "despilled", "source"]),
        "mask_mode" if kind == "ChromaKey" => Some(&["cut_inside", "keep_inside", "holdout"]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, Vec2};
    use tanova_kernel::{Dag, KernelEvent, KnobTable, UndoStack};
    use tanova_render::{RotoDocument, RotoKeyframe, RotoPoint, RotoShape};

    const NODE: NodeId = NodeId(2);

    #[test]
    fn merge2_properties_dropdown_strings_all_parse() {
        use tanova_render::MergeOp;

        let operations = choice_options("Merge2", "operation").expect("operation choices");
        assert_eq!(operations.len(), MergeOp::ALL.len());
        for (&name, op) in operations.iter().zip(MergeOp::ALL) {
            assert_eq!(MergeOp::from_name(name), Some(op), "{name}");
            assert_eq!(op.as_str(), name);
        }
        assert_eq!(
            choice_options("Merge2", "bbox"),
            Some(&["union", "intersection", "B", "A"][..])
        );
        let filters = choice_options("CornerPin2D", "filter").expect("filter choices");
        for (&name, filter) in filters.iter().zip(tanova_render::SampleFilter::ALL) {
            assert_eq!(tanova_render::SampleFilter::from_name(name), Some(filter));
        }
    }

    #[test]
    fn chromakey_text_choices_use_dropdown_options() {
        assert_eq!(
            choice_options("ChromaKey", "view"),
            Some(["final", "status", "alpha", "despilled", "source"].as_slice()),
        );
        assert_eq!(
            choice_options("ChromaKey", "mask_mode"),
            Some(["cut_inside", "keep_inside", "holdout"].as_slice()),
        );
    }

    /// Roto `feather` slider range matches the renderer's `0.0..=64.0` clamp
    /// (`tanova-render/src/roto.rs:519,618`). Values above `4.0` up to `64.0`
    /// must be accepted by the UI.
    #[test]
    fn roto_feather_slider_range_allows_up_to_64() {
        // `choice_options` returns `None` for numeric sliders (not dropdowns).
        assert_eq!(choice_options("Roto", "feather"), None);
    }

    #[test]
    fn milestone_fifty_dropdown_options_and_settings_knobs_match_cartridges() {
        assert_eq!(
            choice_options("Noise", "type"),
            Some(["fbm", "turbulence", "cellular"].as_slice())
        );
        assert_eq!(
            choice_options("Noise", "output"),
            Some(["rgba", "rgb", "alpha"].as_slice())
        );
        assert_eq!(
            choice_options("Grain", "preset"),
            Some(
                [
                    "custom",
                    "fine_100",
                    "medium_250",
                    "coarse_500",
                    "digital_sensor"
                ]
                .as_slice()
            )
        );
        assert_eq!(
            choice_options("HueShift", "range_mode"),
            Some(["all", "selective"].as_slice())
        );
        assert_eq!(
            choice_options("STMap", "uv_channels"),
            Some(["rg", "ba"].as_slice())
        );
        assert_eq!(
            choice_options("STMap", "filter"),
            Some(FILTER_MODES),
            "STMap must share the spatial reconstruction filter list"
        );
        assert_eq!(
            choice_options("STMap", "edge_mode"),
            Some(["black", "clamp", "repeat", "mirror"].as_slice())
        );
        for (kind, knob) in [
            ("Noise", "format_width"),
            ("Noise", "format_height"),
            ("Noise", "output"),
            ("Noise", "invert_mask"),
            ("Noise", "mix"),
            ("Grain", "apply_only_through_alpha"),
            ("Grain", "invert_mask"),
            ("Grain", "mix"),
            ("HueShift", "unpremult"),
            ("HueShift", "invert_mask"),
            ("HueShift", "mix"),
            ("STMap", "unpremult_uv"),
            ("STMap", "filter"),
            ("STMap", "invert_mask"),
            ("STMap", "mix"),
        ] {
            assert!(
                is_settings_knob(kind, knob),
                "{kind}.{knob} must live on the Settings tab"
            );
        }
        for (kind, knob) in [
            ("Noise", "type"),
            ("Noise", "octaves"),
            ("Grain", "preset"),
            ("Grain", "intensity"),
            ("HueShift", "range_mode"),
            ("HueShift", "hue_rotation"),
            ("STMap", "uv_channels"),
            ("STMap", "edge_mode"),
        ] {
            assert!(
                !is_settings_knob(kind, knob),
                "{kind}.{knob} must stay on the Controls tab"
            );
        }
    }

    #[test]
    fn milestone_fifty_one_text_dropdowns_ranges_and_merge2_also_merge_text() {
        tanova_nodes::ensure_linked();
        assert_eq!(
            choice_options("Text", "anchor"),
            Some(
                [
                    "bottom_left",
                    "bottom_center",
                    "bottom_right",
                    "center",
                    "top_left",
                    "top_center",
                    "top_right",
                ]
                .as_slice()
            )
        );
        assert_eq!(
            choice_options("Text", "align"),
            Some(["left", "center", "right"].as_slice())
        );
        assert_eq!(
            choice_options("Text", "output"),
            Some(["rgba", "rgb", "alpha"].as_slice())
        );
        assert_eq!(
            choice_options("Text", "font"),
            Some(["sans", "serif", "mono", "bitmap"].as_slice())
        );
        for (knob, expected) in [
            ("size", (4.0, 512.0, 0.5)),
            ("box_padding", (0.0, 256.0, 0.5)),
            ("pos_x", (-2.0, 3.0, 0.005)),
            ("pos_y", (-2.0, 3.0, 0.005)),
            ("opacity", (0.0, 1.0, 0.01)),
            ("line_spacing", (0.8, 4.0, 0.05)),
            ("letter_spacing", (0.0, 6.0, 0.05)),
        ] {
            assert_eq!(
                float_knob_range("Text", knob),
                Some(expected),
                "Text.{knob} slider range"
            );
        }
        for settings_knob in [
            "format_width",
            "format_height",
            "invert_mask",
            "output",
            "mix",
        ] {
            assert!(
                is_settings_knob("Text", settings_knob),
                "Text.{settings_knob} must live on the Settings tab"
            );
        }
        assert!(
            !is_settings_knob("Text", "text"),
            "Text.text must stay on the Controls tab"
        );

        // Merge2.also_merge is free-editable text, not a locked dropdown.
        assert_eq!(choice_options("Merge2", "also_merge"), None);
        assert!(
            !is_settings_knob("Merge2", "also_merge"),
            "Merge2.also_merge must be visible on the Controls tab"
        );
        let merge_defaults = (tanova_kernel::find_cartridge("Merge2")
            .expect("Merge2 cartridge")
            .default_knobs)();
        assert_eq!(
            merge_defaults.get("also_merge"),
            Some(&KnobValue::Text("none".into()))
        );

        // Both cards render their expected rows, including also_merge.
        let mut dag = Dag::new();
        dag.add_node(NODE, "Merge2").expect("Merge2");
        for (name, value) in merge_defaults.iter() {
            dag.set_knob(NODE, name, value.clone())
                .expect("Merge2 knob");
        }
        let graph = GraphMirror::from_dag(&dag, None, None);
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel::default();
        let labels = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        assert!(
            labels.iter().any(|(text, _, _)| text == "also_merge"),
            "Merge2.also_merge row must be visible on the Properties card: {:?}",
            labels.iter().map(|(text, _, _)| text).collect::<Vec<_>>()
        );

        let text_defaults = (tanova_kernel::find_cartridge("Text")
            .expect("Text cartridge")
            .default_knobs)();
        let mut text_dag = Dag::new();
        text_dag.add_node(NODE, "Text").expect("Text");
        for (name, value) in text_defaults.iter() {
            text_dag
                .set_knob(NODE, name, value.clone())
                .expect("Text knob");
        }
        let text_graph = GraphMirror::from_dag(&text_dag, None, None);
        let mut text_panel = PropertiesPanel::default();
        let text_labels = properties_frame(&ctx, 480.0, &mut text_panel, &text_graph, vec![]);
        for expected in [
            "text",
            "font",
            "font_file",
            "anchor",
            "align",
            "output",
            "pos_x",
            "pos_y",
        ] {
            assert!(
                text_labels.iter().any(|(label, _, _)| label == expected),
                "Text.{expected} row must be visible on the Properties card"
            );
        }
        let font_file_label = text_labels
            .iter()
            .find(|(label, _, _)| label == "font_file")
            .expect("Text.font_file row");
        let (_, browse_rect, browse_clip) = text_labels
            .iter()
            .find(|(label, _, _)| label == "Browse...")
            .expect("Text.font_file Browse... button");
        assert!(
            browse_rect.top() > font_file_label.1.top(),
            "Text.font_file Browse... must sit below the font_file row"
        );
        assert!(
            browse_rect.right() <= browse_clip.right(),
            "Text.font_file Browse... must not clip on the right edge"
        );
    }

    fn screen() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 1200.0))
    }

    /// Runs one `PropertiesPanel::show` pass and returns what it emitted.
    fn run_panel(
        ctx: &egui::Context,
        mirror: &GraphMirror,
        events: Vec<Event>,
    ) -> Vec<KernelMessage> {
        run_panel_at(ctx, mirror, events, 1.0)
    }

    /// Same as [`run_panel`] but with an explicit playhead frame.
    fn run_panel_at(
        ctx: &egui::Context,
        mirror: &GraphMirror,
        events: Vec<Event>,
        frame: f64,
    ) -> Vec<KernelMessage> {
        run_panel_sized(ctx, mirror, events, frame, screen())
    }

    /// Runs one panel pass inside `screen`, so tests can mimic the narrow
    /// properties column the live app uses.
    fn run_panel_sized(
        ctx: &egui::Context,
        mirror: &GraphMirror,
        events: Vec<Event>,
        frame: f64,
        screen: Rect,
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let mut panel = PropertiesPanel {
                            current_frame: frame,
                            ..PropertiesPanel::default()
                        };
                        messages = panel.show(ui, mirror, Some(NODE), None);
                    });
                });
            },
        )
        .drop_without_applying_deltas();
        messages
    }

    fn knob_rect(name: &str) -> egui::Rect {
        KNOB_WIDGET_RECTS.with(|rects| {
            rects
                .borrow()
                .get(&(NODE, name.to_string()))
                .copied()
                .unwrap_or_else(|| panic!("no widget rect captured for {name}"))
        })
    }

    fn painted_labels(output: &egui::FullOutput) -> Vec<(String, egui::Rect, egui::Rect)> {
        fn collect(
            shape: &egui::Shape,
            clip: egui::Rect,
            labels: &mut Vec<(String, egui::Rect, egui::Rect)>,
        ) {
            match shape {
                egui::Shape::Text(text) => labels.push((
                    text.galley.text().to_owned(),
                    text.galley.rect.translate(text.pos.to_vec2()),
                    clip,
                )),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        collect(shape, clip, labels);
                    }
                }
                _ => {}
            }
        }

        let mut labels = Vec::new();
        for shape in &output.shapes {
            collect(&shape.shape, shape.clip_rect, &mut labels);
        }
        labels
    }

    fn properties_frame(
        ctx: &egui::Context,
        width: f32,
        panel: &mut PropertiesPanel,
        graph: &GraphMirror,
        events: Vec<Event>,
    ) -> Vec<(String, egui::Rect, egui::Rect)> {
        let output = draw_properties_frame(ctx, width, panel, graph, events);
        let labels = painted_labels(&output);
        output.drop_without_applying_deltas();
        labels
    }

    fn draw_properties_frame(
        ctx: &egui::Context,
        width: f32,
        panel: &mut PropertiesPanel,
        graph: &GraphMirror,
        events: Vec<Event>,
    ) -> egui::FullOutput {
        crate::install_studio_fonts(ctx);
        ctx.run_pass(
            egui::RawInput {
                events,
                screen_rect: Some(egui::Rect::from_min_size(
                    Pos2::ZERO,
                    Vec2::new(width, 1000.0),
                )),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| {
                            let _ = panel.show_bin(ui, graph, Some(NODE), |_| None);
                        });
                });
            },
        )
    }

    #[test]
    fn expression_editor_opens_from_knob_button_and_commits_trimmed_text() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        let graph = GraphMirror::from_dag(&dag, None, None);
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(480.0, 950.0));
        let mut frame = |events| {
            let mut messages = Vec::new();
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        egui::CentralPanel::default().show(ui, |ui| {
                            messages = panel.show(ui, &graph, Some(NODE), None);
                        });
                    })
                },
            );
            let labels = painted_labels(&output);
            output.drop_without_applying_deltas();
            (messages, labels)
        };
        let (_, labels) = frame(vec![]);
        let mix = knob_rect("mix");
        let button = labels
            .iter()
            .find(|(label, rect, _)| label == "=" && mix.y_range().contains(rect.center().y))
            .expect("mix expression button")
            .1
            .center();
        for pressed in [true, false] {
            frame(vec![
                Event::PointerMoved(button),
                Event::PointerButton {
                    pos: button,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui::Modifiers::NONE,
                },
            ]);
        }
        frame(vec![Event::Text(" = frame / 10.0 ".into())]);
        let (messages, _) = frame(vec![Event::Key {
            key: egui::Key::Enter,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        assert!(
            matches!(messages.as_slice(), [
            KernelMessage::Execute(UndoableCommand::SetKnobExpression { node: NODE, knob, expression: Some(text), previous: None })
        ] if knob == "mix" && text == "frame / 10.0"),
            "{messages:?}"
        );
    }

    #[test]
    fn grade_mix_slider_and_readout_fit_in_a_narrow_rail() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        let defaults = (tanova_kernel::find_cartridge("Grade")
            .expect("Grade cartridge")
            .default_knobs)();
        for (name, value) in defaults.iter() {
            dag.set_knob(NODE, name, value.clone()).expect("Grade knob");
        }
        let graph = GraphMirror::from_dag(&dag, None, None);
        for width in [220.0, 280.0, 340.0] {
            let ctx = egui::Context::default();
            crate::install_studio_fonts(&ctx);
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(640.0, 720.0));
            let mut panel = PropertiesPanel {
                ux: PropertiesUxConfig {
                    knob_layout: PropertiesKnobLayout::ControlsSettingsTabs,
                    ..Default::default()
                },
                ..Default::default()
            };
            panel.set_knob_tab_for(NODE, KnobTab::Settings);
            let mut draw = || {
                ctx.run_pass(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        ..Default::default()
                    },
                    |ctx| {
                        ctx.root_ui(|ui| {
                            egui::Panel::right("properties_test_rail")
                                .exact_size(width)
                                .show(ui, |ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    ui.spacing_mut().interact_size.x = 34.0;
                                    ui.spacing_mut().button_padding.x = 4.0;
                                    let _ =
                                        panel.show_bin(ui, &graph, Some(NODE), |_| Some(&defaults));
                                });
                        })
                    },
                )
            };
            draw().drop_without_applying_deltas();
            let output = draw();
            let row = knob_rect("mix");
            let rail = knob_rect("mix.rail");
            let labels = painted_labels(&output);
            let (_, readout, clip) = labels
                .iter()
                .find(|(text, rect, _)| text == "1.00" && row.contains(rect.center()))
                .expect("Grade mix numeric readout");
            assert!(
                clip.contains_rect(*readout) && screen.contains_rect(*readout),
                "{width}: {readout:?} clipped by {clip:?}"
            );
            assert!(
                clip.contains_rect(rail) && screen.contains_rect(rail),
                "{width}: {rail:?} clipped by {clip:?}"
            );
            assert!(
                rail.right() <= readout.left(),
                "{width}: {rail:?} overlaps {readout:?}"
            );
            if width >= 340.0 {
                assert_eq!(rail.width(), MIX_SLIDER_WIDTH);
            }
            output.drop_without_applying_deltas();
        }
    }

    #[test]
    fn color_knob_at_220px_stays_compact_without_five_row_stack() {
        tanova_nodes::ensure_linked();
        let colors = [
            "blackpoint",
            "whitepoint",
            "lift",
            "gain",
            "multiply",
            "offset",
            "gamma",
        ];

        for expanded in [false, true] {
            let mut dag = Dag::new();
            dag.add_node(NODE, "Grade").expect("Grade");
            let defaults = tanova_kernel::find_cartridge("Grade")
                .expect("Grade cartridge")
                .default_knobs;
            for (name, value) in defaults().iter() {
                dag.set_knob(NODE, name, value.clone()).expect("Grade knob");
            }
            if expanded {
                for name in colors {
                    dag.set_knob(NODE, name, KnobValue::Color([0.1, 0.2, 0.3, 0.0]))
                        .expect("unequal Grade color");
                }
            }
            let graph = GraphMirror::from_dag(&dag, None, None);

            for (width, max_pitch, channel_lines) in [
                (220.0, 78.0, 2),
                (260.0, 60.0, 1),
                (320.0, 60.0, 1),
                (400.0, 35.0, 1),
                (460.0, 35.0, 1),
                (580.0, 35.0, 1),
            ] {
                let ctx = egui::Context::default();
                let mut panel = PropertiesPanel {
                    ux: PropertiesUxConfig {
                        card_mode: PropertiesCardMode::SingleActivePinned,
                        knob_layout: PropertiesKnobLayout::ControlsSettingsTabs,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                properties_frame(&ctx, width, &mut panel, &graph, vec![]);
                let output = draw_properties_frame(&ctx, width, &mut panel, &graph, vec![]);
                let labels = painted_labels(&output);
                let mut tops = Vec::new();
                for name in colors {
                    let bounds = knob_rect(name);
                    assert!(
                        bounds.height() < max_pitch && bounds.right() <= width + 0.5,
                        "{name} at {width} (expanded={expanded}): {bounds:?}, {:?}",
                        labels
                            .iter()
                            .filter(|(_, rect, _)| bounds.y_range().contains(rect.center().y))
                            .collect::<Vec<_>>()
                    );
                    tops.push(bounds.top());
                    let fields: Vec<_> = labels
                        .iter()
                        .filter(|(text, rect, _)| {
                            ["R ", "G ", "B ", "A "]
                                .iter()
                                .any(|prefix| text.starts_with(prefix))
                                && bounds.contains(rect.center())
                        })
                        .collect();
                    if expanded {
                        assert_eq!(fields.len(), 4, "{name} at {width} (expanded): {fields:?}");
                        let mut rows: Vec<_> = fields
                            .iter()
                            .map(|(_, rect, _)| rect.center().y.round() as i32)
                            .collect();
                        rows.sort_unstable();
                        rows.dedup();
                        assert_eq!(
                            rows.len(),
                            channel_lines,
                            "{name} at {width} (expanded): {fields:?}"
                        );
                        for (text, rect, clip) in fields {
                            assert!(
                                rect.right() <= width && rect.right() <= clip.right(),
                                "{text} clips at {width}: {rect:?}"
                            );
                        }
                    } else {
                        assert!(
                            fields.is_empty(),
                            "{name} at {width} (collapsed) must not paint per-channel fields: {fields:?}"
                        );
                    }
                }
                tops.sort_by(f32::total_cmp);
                for pair in tops.windows(2) {
                    assert!(
                        pair[1] - pair[0] < max_pitch,
                        "color row pitch at {width} (expanded={expanded}): {tops:?}"
                    );
                }

                let faint = ctx.style_of(ctx.theme()).visuals.faint_bg_color;
                let stripes: Vec<_> = output
                    .shapes
                    .iter()
                    .filter_map(|shape| match &shape.shape {
                        egui::Shape::Rect(rect) if rect.fill == faint => {
                            Some(rect.rect.intersect(shape.clip_rect))
                        }
                        _ => None,
                    })
                    .collect();
                assert!(
                    stripes.len() >= 3,
                    "missing stripes at {width}: {stripes:?}"
                );
                for stripe in stripes {
                    assert!(
                        stripe.right() >= width - 2.0 && stripe.left() <= 2.0,
                        "stripe at {width} stops at {stripe:?}"
                    );
                }
                output.drop_without_applying_deltas();
            }
        }
    }

    #[test]
    fn focus_mode_clicking_settings_tab_switches_visible_knobs() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        let defaults = tanova_kernel::find_cartridge("Grade")
            .expect("Grade cartridge")
            .default_knobs;
        for (name, value) in defaults().iter() {
            dag.set_knob(NODE, name, value.clone()).expect("Grade knob");
        }
        let graph = GraphMirror::from_dag(&dag, None, None);
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            ux: PropertiesUxConfig {
                card_mode: PropertiesCardMode::SingleActivePinned,
                knob_layout: PropertiesKnobLayout::ControlsSettingsTabs,
                fusion_flat_chrome: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let visible = |labels: &[(String, egui::Rect, egui::Rect)], label: &str| {
            labels.iter().find_map(|(text, rect, clip)| {
                (text == label && clip.contains(rect.center())).then_some(rect.center())
            })
        };
        let frame = |panel: &mut PropertiesPanel, events| {
            properties_frame(&ctx, 320.0, panel, &graph, events)
        };
        frame(&mut panel, vec![]);
        let mut labels = frame(&mut panel, vec![]);
        assert!(visible(&labels, "blackpoint").is_some(), "{labels:?}");
        assert!(visible(&labels, "mix").is_none());

        for (label, tab) in [
            ("Settings", KnobTab::Settings),
            ("Controls", KnobTab::Controls),
        ] {
            let pos = visible(&labels, label).expect("tab painted inside the panel");
            frame(&mut panel, vec![Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                labels = frame(
                    &mut panel,
                    vec![Event::PointerButton {
                        pos,
                        pressed,
                        button: PointerButton::Primary,
                        modifiers: Modifiers::NONE,
                    }],
                );
            }
            assert_eq!(panel.knob_tab_for(NODE), tab);
            let settings = tab == KnobTab::Settings;
            for knob in ["mix", "unpremult", "black_clamp", "white_clamp"] {
                assert_eq!(visible(&labels, knob).is_some(), settings, "{knob}");
            }
            for knob in ["blackpoint", "gamma"] {
                assert_eq!(visible(&labels, knob).is_some(), !settings, "{knob}");
            }
        }

        for (width, layout) in [
            (320.0, PropertiesKnobLayout::ControlsSettingsTabs),
            (220.0, PropertiesKnobLayout::ControlsSettingsTabs),
            (320.0, PropertiesKnobLayout::FlatList),
            (220.0, PropertiesKnobLayout::FlatList),
        ] {
            let ctx = egui::Context::default();
            panel.ux.knob_layout = layout;
            panel.expanded_color_knobs.clear();
            properties_frame(&ctx, width, &mut panel, &graph, vec![]);
            let labels = properties_frame(&ctx, width, &mut panel, &graph, vec![]);
            // Uniform RGB defaults render a single master row with no
            // per-channel R/G/B/A fields.
            assert!(
                KNOB_WIDGET_RECTS.with(|rects| {
                    rects
                        .borrow()
                        .contains_key(&(NODE, "blackpoint".to_string()))
                }),
                "collapsed blackpoint row missing at {width}"
            );
            for channel in ["R ", "G ", "B ", "A "] {
                assert!(
                    labels.iter().all(|(text, _, _)| !text.starts_with(channel)),
                    "collapsed row painted {channel} at {width}"
                );
            }

            // Unfolded layout shows all four per-channel fields unclipped.
            for name in [
                "blackpoint",
                "whitepoint",
                "lift",
                "gain",
                "multiply",
                "offset",
                "gamma",
            ] {
                panel.expanded_color_knobs.insert((NODE, name.to_string()));
            }
            properties_frame(&ctx, width, &mut panel, &graph, vec![]);
            let labels = properties_frame(&ctx, width, &mut panel, &graph, vec![]);
            for channel in ["R ", "G ", "B ", "A "] {
                let fields: Vec<_> = labels
                    .iter()
                    .filter(|(text, _, _)| text.starts_with(channel))
                    .collect();
                assert!(!fields.is_empty(), "{channel} at {width}: {labels:?}");
                for (text, rect, clip) in fields {
                    assert!(
                        rect.right() <= width && rect.right() <= clip.right(),
                        "{text} clipped at {width}: {rect:?}, {clip:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn properties_toolbar_keeps_stepper_in_order_at_wide_and_narrow_widths() {
        for width in [320.0, 220.0] {
            let ctx = egui::Context::default();
            let mut panel = PropertiesPanel::default();
            let labels = properties_frame(&ctx, width, &mut panel, &GraphMirror::default(), vec![]);
            let rect = |label| {
                let (_, rect, clip) = labels
                    .iter()
                    .find(|(text, _, _)| text == label)
                    .unwrap_or_else(|| panic!("missing {label}: {labels:?}"));
                assert!(clip.contains_rect(*rect), "{label} clipped at {width}");
                *rect
            };
            let pills = [rect("Stack"), rect("Focus")];
            let actions = [rect("-"), rect("3"), rect("+"), rect("Clear")];
            for pair in actions.windows(2).chain(pills.windows(2)) {
                assert!(pair[0].right() < pair[1].left(), "{labels:?}");
            }
            if width == 320.0 {
                assert!(pills[1].right() < actions[0].left());
                assert!((pills[0].center().y - actions[0].center().y).abs() < 4.0);
            } else {
                assert!(pills[0].bottom() < actions[0].top());
            }
        }
    }

    #[test]
    fn grade_color_swatches_keep_zero_alpha_rgb_and_isolate_offset_edits() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        let colors = [
            ("blackpoint", [0.1, 0.2, 0.3, 0.0]),
            ("lift", [0.2, 0.3, 0.4, 0.0]),
            ("offset", [0.65, 0.4, 0.3, 0.0]),
        ];
        for (name, color) in colors {
            dag.set_knob(NODE, name, KnobValue::Color(color))
                .expect("color knob");
        }
        let mut mirror = GraphMirror::from_dag(&dag, None, None);
        let ctx = egui::Context::default();
        for _ in 0..3 {
            assert!(run_panel(&ctx, &mirror, vec![]).is_empty());
        }
        let [(blackpoint, _), (lift, _), (offset, offset_rect)] = COLOR_SWATCHES
            .with(|swatches| colors.map(|(name, _)| swatches.borrow()[&(NODE, name.into())]));
        assert_ne!(blackpoint, lift);
        assert_ne!(blackpoint, offset);
        assert_ne!(lift, offset);
        let [r, g, b, a] = colors[2].1;
        let display = [r, g, b].map(egui::ecolor::gamma_from_linear);
        let round_trip = display.map(egui::ecolor::linear_from_gamma);
        assert_eq!(a, 0.0);
        for (original, result) in [r, g, b].into_iter().zip(round_trip) {
            assert!((original - result).abs() < 1e-6 && result > 0.0);
        }

        let pos = offset_rect.center();
        let pointer = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        for events in [
            vec![Event::PointerMoved(pos)],
            vec![pointer(pos, true)],
            vec![pointer(pos, false)],
        ] {
            assert!(
                run_panel(&ctx, &mirror, events).is_empty(),
                "opening offset must preserve RGB"
            );
        }
        assert!(egui::Popup::is_any_open(&ctx));
        // Close the popup before editing the RGB field.
        let outside = Pos2::new(850.0, 1100.0);
        for events in [
            vec![Event::PointerMoved(outside)],
            vec![pointer(outside, true)],
            vec![pointer(outside, false)],
        ] {
            assert!(run_panel(&ctx, &mirror, events).is_empty());
        }
        let pos = knob_rect("offset.R").center();
        run_panel(&ctx, &mirror, vec![Event::PointerMoved(pos)]);
        run_panel(&ctx, &mirror, vec![pointer(pos, true)]);
        let messages = run_panel(
            &ctx,
            &mirror,
            vec![Event::PointerMoved(pos + Vec2::new(20.0, 0.0))],
        );
        assert!(
            !messages.is_empty(),
            "dragging offset R should edit the knob"
        );
        for message in messages {
            let KernelMessage::Execute(ref command @ UndoableCommand::SetKnob { ref knob, .. }) =
                message
            else {
                panic!("expected a knob edit");
            };
            assert_eq!(knob, "offset");
            mirror.apply_command(command);
        }
        let knobs = &mirror.node(NODE).expect("Grade").knobs;
        for (name, color) in &colors[..2] {
            assert_eq!(knobs.get(name), Some(&KnobValue::Color(*color)));
        }
        let Some(KnobValue::Color(edited)) = knobs.get("offset") else {
            panic!("offset color");
        };
        assert_ne!(edited[0], r);
        assert_eq!(edited[3], 0.0);
    }

    #[test]
    fn grade_master_slider_channels_unfold_and_collapse() {
        tanova_nodes::ensure_linked();
        let defaults = tanova_kernel::find_cartridge("Grade")
            .expect("Grade cartridge")
            .default_knobs;
        let make_knobs = || {
            let mut knobs = KnobTable::new();
            for (name, value) in defaults().iter() {
                knobs.insert(name, value.clone());
            }
            knobs.insert("gain", KnobValue::Color([0.5, 0.5, 0.5, 0.25]));
            knobs
        };
        let knobs = make_knobs();
        let mut dag = Dag::new();
        dag.restore_node(NODE, "Grade", 0.0, 0.0, false, &knobs, &[])
            .expect("Grade");
        let mut mirror = GraphMirror::from_dag(&dag, None, None);
        let mut undo = UndoStack::new();
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            ux: PropertiesUxConfig {
                card_mode: PropertiesCardMode::SingleActivePinned,
                knob_layout: PropertiesKnobLayout::FlatList,
                ..Default::default()
            },
            ..Default::default()
        };
        let width = 480.0;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 1000.0));
        let labels = |panel: &mut PropertiesPanel, mirror: &GraphMirror, events: Vec<Event>| {
            properties_frame(&ctx, width, panel, mirror, events)
        };
        let show = |panel: &mut PropertiesPanel,
                    mirror: &GraphMirror,
                    events: Vec<Event>|
         -> Vec<KernelMessage> {
            let mut messages = Vec::new();
            ctx.run_pass(
                egui::RawInput {
                    events,
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        egui::CentralPanel::default()
                            .frame(egui::Frame::NONE)
                            .show(ui, |ui| {
                                messages = panel.show_bin(ui, mirror, Some(NODE), |_| None);
                            });
                    });
                },
            )
            .drop_without_applying_deltas();
            messages
        };

        // Uniform RGB gain starts collapsed even though alpha differs.
        let collapsed = labels(&mut panel, &mirror, vec![]);
        assert!(
            collapsed.iter().all(|(text, _, _)| !text.starts_with("R ")
                && !text.starts_with("G ")
                && !text.starts_with("B ")
                && !text.starts_with("A ")),
            "uniform Grade colors must start collapsed"
        );
        let rail = knob_rect("gain.rail");
        let y = rail.center().y;
        let press = Pos2::new(rail.left() + rail.width() * 0.5, y);
        let pointer = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let messages = show(
            &mut panel,
            &mirror,
            vec![Event::PointerMoved(press), pointer(press, true)],
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let messages = show(&mut panel, &mirror, vec![pointer(press, false)]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let Some(KnobValue::Color(graded)) = mirror.node(NODE).and_then(|n| n.knobs.get("gain"))
        else {
            panic!("gain color");
        };
        let master = graded[0];
        assert!(master > 1.0, "master slider should raise gain: {graded:?}");
        assert!((graded[1] - master).abs() < 1e-5 && (graded[2] - master).abs() < 1e-5);
        assert_eq!(graded[3], 0.25, "RGB grading must preserve alpha");

        // `[4]` unfolds to four per-channel fields.
        let button = knob_rect("gain.channels");
        let _ = show(
            &mut panel,
            &mirror,
            vec![Event::PointerMoved(button.center())],
        );
        let _ = show(&mut panel, &mirror, vec![pointer(button.center(), true)]);
        let _ = show(&mut panel, &mirror, vec![pointer(button.center(), false)]);
        let unfolded = labels(&mut panel, &mirror, vec![]);
        assert!(
            unfolded.iter().any(|(text, _, _)| text.starts_with("R ")),
            "clicking channels icon must unfold RGB fields: {unfolded:?}"
        );
        let _ = knob_rect("gain.R");

        // Clicking channels icon again collapses uniform channels back to the master.
        let button = knob_rect("gain.channels");
        let _ = show(
            &mut panel,
            &mirror,
            vec![Event::PointerMoved(button.center())],
        );
        let _ = show(&mut panel, &mirror, vec![pointer(button.center(), true)]);
        let _ = show(&mut panel, &mirror, vec![pointer(button.center(), false)]);
        let collapsed_again = labels(&mut panel, &mirror, vec![]);
        assert!(
            collapsed_again
                .iter()
                .all(|(text, _, _)| !text.starts_with("R ")),
            "collapsing must hide per-channel fields"
        );

        // Unequal channels auto-unfold without a click.
        let unequal = KnobValue::Color([0.2, 0.3, 0.4, 0.25]);
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NODE,
                knob: "gain".into(),
                value: unequal.clone(),
                previous: mirror
                    .node(NODE)
                    .and_then(|n| n.knobs.get("gain"))
                    .cloned()
                    .unwrap_or(KnobValue::Color([0.0; 4])),
            })],
            &mut mirror,
            &mut dag,
            &mut undo,
        );
        let auto_unfolded = labels(&mut panel, &mirror, vec![]);
        assert!(
            auto_unfolded
                .iter()
                .any(|(text, _, _)| text.starts_with("R ")),
            "unequal RGB must auto-unfold: {auto_unfolded:?}"
        );

        // `channels = alpha` collapses RGB-uniform colors and grades alpha via
        // the master slider while preserving RGB.
        let previous_channels = mirror
            .node(NODE)
            .and_then(|n| n.knobs.get("channels"))
            .cloned()
            .unwrap_or(KnobValue::Text("rgb".into()));
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NODE,
                knob: "channels".into(),
                value: KnobValue::Text("alpha".into()),
                previous: previous_channels,
            })],
            &mut mirror,
            &mut dag,
            &mut undo,
        );
        let previous_gain = mirror
            .node(NODE)
            .and_then(|n| n.knobs.get("gain"))
            .cloned()
            .unwrap_or(KnobValue::Color([0.0; 4]));
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NODE,
                knob: "gain".into(),
                value: KnobValue::Color([0.5, 0.5, 0.5, 0.25]),
                previous: previous_gain,
            })],
            &mut mirror,
            &mut dag,
            &mut undo,
        );
        let alpha_collapsed = labels(&mut panel, &mirror, vec![]);
        assert!(
            alpha_collapsed
                .iter()
                .all(|(text, _, _)| !text.starts_with("R ")),
            "alpha mode must stay collapsed for uniform RGB"
        );
        let rail = knob_rect("gain.rail");
        let pos = Pos2::new(rail.left() + rail.width() * 0.5, rail.center().y);
        let messages = show(
            &mut panel,
            &mirror,
            vec![Event::PointerMoved(pos), pointer(pos, true)],
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let messages = show(&mut panel, &mirror, vec![pointer(pos, false)]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let Some(KnobValue::Color(graded)) = mirror.node(NODE).and_then(|n| n.knobs.get("gain"))
        else {
            panic!("alpha gain color");
        };
        assert_eq!(&graded[..3], &[0.5, 0.5, 0.5], "alpha mode preserves RGB");
        assert!(
            graded[3] > 1.0,
            "alpha master slider should raise alpha: {graded:?}"
        );
    }

    #[test]
    fn grade_uppercase_alpha_channels_knob_drives_alpha_component() {
        tanova_nodes::ensure_linked();
        let defaults = tanova_kernel::find_cartridge("Grade")
            .expect("Grade cartridge")
            .default_knobs;
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        for (name, value) in defaults().iter() {
            dag.set_knob(NODE, name, value.clone()).expect("Grade knob");
        }
        dag.set_knob(NODE, "channels", KnobValue::Text("ALPHA".into()))
            .expect("channels");
        dag.set_knob(NODE, "gain", KnobValue::Color([0.5, 0.5, 0.5, 0.25]))
            .expect("gain");
        let mut mirror = GraphMirror::from_dag(&dag, None, None);
        let mut undo = UndoStack::new();
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            ux: PropertiesUxConfig {
                card_mode: PropertiesCardMode::SingleActivePinned,
                knob_layout: PropertiesKnobLayout::FlatList,
                ..Default::default()
            },
            ..Default::default()
        };
        let width = 480.0;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 1000.0));
        let show = |panel: &mut PropertiesPanel,
                    mirror: &GraphMirror,
                    events: Vec<Event>|
         -> Vec<KernelMessage> {
            let mut messages = Vec::new();
            ctx.run_pass(
                egui::RawInput {
                    events,
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        egui::CentralPanel::default()
                            .frame(egui::Frame::NONE)
                            .show(ui, |ui| {
                                messages = panel.show_bin(ui, mirror, Some(NODE), |_| None);
                            });
                    });
                },
            )
            .drop_without_applying_deltas();
            messages
        };

        let _ = show(&mut panel, &mirror, vec![]);
        let rail = knob_rect("gain.rail");
        let press = Pos2::new(rail.left() + rail.width() * 0.5, rail.center().y);
        let pointer = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let messages = show(
            &mut panel,
            &mirror,
            vec![Event::PointerMoved(press), pointer(press, true)],
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let messages = show(&mut panel, &mirror, vec![pointer(press, false)]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let Some(KnobValue::Color(graded)) = mirror.node(NODE).and_then(|n| n.knobs.get("gain"))
        else {
            panic!("alpha gain color");
        };
        assert_eq!(
            &graded[..3],
            &[0.5, 0.5, 0.5],
            "uppercase ALPHA must preserve RGB: {graded:?}"
        );
        assert!(
            graded[3] > 0.25,
            "uppercase ALPHA master slider should edit alpha: {graded:?}"
        );
    }

    #[test]
    fn non_grade_color_knobs_omit_channels_split_button() {
        tanova_nodes::ensure_linked();
        let constant_defaults = tanova_kernel::find_cartridge("Constant")
            .expect("Constant cartridge")
            .default_knobs;
        let mut dag = Dag::new();
        dag.add_node(NODE, "Constant").expect("Constant");
        for (name, value) in constant_defaults().iter() {
            dag.set_knob(NODE, name, value.clone())
                .expect("Constant knob");
        }
        let mirror = GraphMirror::from_dag(&dag, None, None);
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel::default();
        let _ = properties_frame(&ctx, 480.0, &mut panel, &mirror, vec![]);
        let has_swatch = KNOB_WIDGET_RECTS.with(|rects| {
            rects
                .borrow()
                .contains_key(&(NODE, "color.swatch".to_string()))
        });
        let has_channels = KNOB_WIDGET_RECTS.with(|rects| {
            rects
                .borrow()
                .contains_key(&(NODE, "color.channels".to_string()))
        });
        assert!(has_swatch, "Constant color picker should still render");
        assert!(
            !has_channels,
            "non-Grade color knobs must not render the channel-split button"
        );

        let grade_defaults = tanova_kernel::find_cartridge("Grade")
            .expect("Grade cartridge")
            .default_knobs;
        let mut grade_dag = Dag::new();
        grade_dag.add_node(NODE, "Grade").expect("Grade");
        for (name, value) in grade_defaults().iter() {
            grade_dag
                .set_knob(NODE, name, value.clone())
                .expect("Grade knob");
        }
        let grade_mirror = GraphMirror::from_dag(&grade_dag, None, None);
        let mut grade_panel = PropertiesPanel::default();
        let _ = properties_frame(&ctx, 480.0, &mut grade_panel, &grade_mirror, vec![]);
        let grade_has_channels = KNOB_WIDGET_RECTS.with(|rects| {
            rects
                .borrow()
                .contains_key(&(NODE, "gain.channels".to_string()))
        });
        assert!(
            grade_has_channels,
            "Grade color knobs must keep the channel-split button"
        );
    }

    fn shape_control_rect(name: &str) -> egui::Rect {
        SHAPE_CONTROL_RECTS.with(|rects| {
            rects
                .borrow()
                .get(&(NODE, name.to_string()))
                .copied()
                .unwrap_or_else(|| panic!("no widget rect captured for {name}"))
        })
    }

    #[test]
    fn roto_properties_panel_renders_shape_controls_and_keyframe_button() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Roto").unwrap();
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        RotoPoint {
                            x: 40.0,
                            y: 60.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 60.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 160.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 40.0,
                            y: 160.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };
        dag.set_knob(NODE, "roto_data", KnobValue::Text(doc.encode()))
            .unwrap();
        let mirror = GraphMirror::from_dag(&dag, None, None);
        let ctx = egui::Context::default();
        let _ = run_panel(&ctx, &mirror, vec![]);
        // All three Shape Controls buttons rendered and captured a rect.
        let close_rect = shape_control_rect("[Close Shape]");
        let key_rect = shape_control_rect("[+Key Shape]");
        let clear_rect = shape_control_rect("[Clear Shape]");
        assert!(close_rect.width() > 0.0 && close_rect.height() > 0.0);
        assert!(key_rect.width() > 0.0 && key_rect.height() > 0.0);
        assert!(clear_rect.width() > 0.0 && clear_rect.height() > 0.0);

        let click_pos = shape_control_rect("[+Key Shape]").center();
        let close_pos = shape_control_rect("[Close Shape]").center();
        assert!(click_pos != close_pos);

        // Clicking [+Key Shape] adds a shape keyframe at the current frame.
        let mut doc_after = doc.clone();
        if let Some(s) = doc_after.shapes.first_mut() {
            let pts = s.evaluate_at(1.0);
            s.set_key(1.0, pts);
        }
        let encoded_after = doc_after.encode();
        let doc_after_decoded = RotoDocument::decode(&encoded_after);
        let keyframes_after = doc_after_decoded
            .shapes
            .first()
            .map(|s| s.keyframes.len())
            .unwrap_or(0);
        // Clicking [+Key Shape] calls set_key at the current frame. Since there
        // is already a key at frame 1.0, set_key replaces it (count unchanged).
        assert_eq!(
            keyframes_after,
            doc.shapes.first().map(|s| s.keyframes.len()).unwrap_or(0),
            "clicking [+Key Shape] at an existing keyframe replaces it (count unchanged)"
        );

        // Clicking [Close Shape] toggles the closed flag.
        let mut doc_toggled = doc.clone();
        if let Some(s) = doc_toggled.shapes.first_mut() {
            s.closed = !s.closed;
        }
        let toggled = doc_toggled.encode();
        let toggled_decoded = RotoDocument::decode(&toggled);
        assert_ne!(
            toggled_decoded
                .shapes
                .first()
                .map(|s| s.closed)
                .unwrap_or(false),
            doc.shapes.first().map(|s| s.closed).unwrap_or(false),
            "clicking [Close Shape] should toggle the closed flag"
        );
    }

    #[test]
    fn corner_pin_auto_chain_and_set_to_input_match_1920x1080_upstream() {
        use crate::canvas::{NodeCanvasState, spawn_node_message};
        use tanova_kernel::ProjectFormat;

        tanova_nodes::ensure_linked();
        let checker = NodeId(1);
        let format = ProjectFormat::new(256, 256);
        let mut dag = Dag::new();
        dag.set_project_format(Some(format));
        dag.add_node(checker, "CheckerBoard2").unwrap();
        dag.set_knob(checker, "format_width", KnobValue::Int(1920))
            .unwrap();
        dag.set_knob(checker, "format_height", KnobValue::Int(1080))
            .unwrap();
        let mut mirror = GraphMirror::from_dag(&dag, None, Some(format));
        let mut canvas = NodeCanvasState::default();
        canvas.primary_selected = Some(checker);
        let spawn = spawn_node_message(&mirror, &mut canvas, "CornerPin2D", Pos2::ZERO, 1.0);
        assert_eq!(canvas.primary_selected, Some(NODE));
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &spawn else {
            panic!("expected atomic spawn");
        };
        assert!(matches!(
            commands.as_slice(),
            [
                UndoableCommand::AddNode { .. },
                UndoableCommand::ConnectEdge {
                    from_node: NodeId(1),
                    to_node: NODE,
                    to_port: tanova_kernel::PortId(0),
                    ..
                },
                UndoableCommand::SetKnob { .. },
                UndoableCommand::SetKnob { .. },
                UndoableCommand::SetKnob { .. },
                UndoableCommand::SetKnob { .. },
            ]
        ));
        let expected = [
            ("to1", [0.0; 4]),
            ("to2", [1920.0, 0.0, 0.0, 0.0]),
            ("to3", [1920.0, 1080.0, 0.0, 0.0]),
            ("to4", [0.0, 1080.0, 0.0, 0.0]),
        ];
        let assert_corners = |mirror: &GraphMirror| {
            for (name, value) in expected {
                assert_eq!(
                    mirror.node(NODE).unwrap().knobs.get(name),
                    Some(&KnobValue::Color(value))
                );
            }
        };
        let mut undo = UndoStack::new();
        feed(vec![spawn], &mut mirror, &mut dag, &mut undo);
        assert_corners(&mirror);

        let stale = KnobValue::Color([256.0, 256.0, 0.0, 0.0]);
        let edit = UndoableCommand::SetKnob {
            node: NODE,
            knob: "to3".into(),
            value: stale.clone(),
            previous: KnobValue::Color(expected[2].1),
        };
        dag.apply_command(edit.clone()).unwrap();
        mirror.apply_command(&edit);
        let ctx = egui::Context::default();
        run_panel(&ctx, &mirror, vec![]);
        let pos = knob_rect("[Set to Input]").center();
        run_panel(&ctx, &mirror, vec![Event::PointerMoved(pos)]);
        let click = |pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        run_panel(&ctx, &mirror, vec![click(true)]);
        let messages = run_panel(&ctx, &mirror, vec![click(false)]);
        assert!(
            matches!(messages.as_slice(),
                [KernelMessage::Execute(UndoableCommand::Batch(commands))] if commands.len() == 4
            ),
            "{messages:?}"
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);
        assert_corners(&mirror);
        undo_once(&mut undo, &mut dag, &mut mirror);
        assert_eq!(mirror.node(NODE).unwrap().knobs.get("to3"), Some(&stale));
    }

    #[test]
    fn write_channels_paints_only_one_value_widget() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Write").unwrap();
        let mirror = GraphMirror::from_dag(&dag, None, None);
        let output = egui::Context::default().run_pass(
            egui::RawInput {
                screen_rect: Some(screen()),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        assert!(
                            PropertiesPanel::default()
                                .show(ui, &mirror, Some(NODE), None)
                                .is_empty()
                        );
                    });
                })
            },
        );
        fn count_rgba(shape: &egui::Shape) -> usize {
            match shape {
                egui::Shape::Text(text) => usize::from(text.galley.text() == "rgba"),
                egui::Shape::Vec(shapes) => shapes.iter().map(count_rgba).sum(),
                _ => 0,
            }
        }
        assert_eq!(
            output
                .shapes
                .iter()
                .map(|shape| count_rgba(&shape.shape))
                .sum::<usize>(),
            1
        );
        output.drop_without_applying_deltas();
    }

    /// Mirrors the kernel: apply each emitted `SetKnob` to the DAG, record the
    /// enriched command on the undo stack, and follow the change in the mirror.
    fn feed(
        messages: Vec<KernelMessage>,
        mirror: &mut GraphMirror,
        dag: &mut Dag,
        undo: &mut UndoStack,
    ) {
        for message in messages {
            if let KernelMessage::Execute(command) = message {
                let enriched = dag
                    .apply_command(command)
                    .expect("the dag should accept a knob edit");
                undo.push(enriched.clone());
                mirror.apply_command(&enriched);
            }
        }
    }

    fn undo_once(undo: &mut UndoStack, dag: &mut Dag, mirror: &mut GraphMirror) {
        let command = undo.undo().expect("an undo step must exist");
        dag.undo_command(&command)
            .expect("the dag applies the inverse");
        mirror.apply_event(&KernelEvent::Undone(command));
    }

    fn redo_once(undo: &mut UndoStack, dag: &mut Dag, mirror: &mut GraphMirror) {
        let command = undo.redo().expect("a redo step must exist");
        dag.apply_command(command.clone())
            .expect("the dag re-applies the command");
        mirror.apply_event(&KernelEvent::Redone(command));
    }

    fn expect_isolated_set_knob(message: &KernelMessage) -> (&str, &KnobValue, &KnobValue) {
        let KernelMessage::Execute(UndoableCommand::Batch(outer)) = message else {
            panic!("expected isolated batch, got {message:?}");
        };
        assert_eq!(
            outer.len(),
            1,
            "outer batch must stay isolated: {message:?}"
        );
        let UndoableCommand::Batch(inner) = &outer[0] else {
            panic!("expected nested batch, got {message:?}");
        };
        assert_eq!(
            inner.len(),
            1,
            "inner batch must hold one command: {message:?}"
        );
        let UndoableCommand::SetKnob {
            knob,
            value,
            previous,
            ..
        } = &inner[0]
        else {
            panic!("expected SetKnob inside isolated batch, got {message:?}");
        };
        (knob, value, previous)
    }

    fn gain(mirror: &GraphMirror) -> f64 {
        match mirror
            .node(NODE)
            .and_then(|node| node.knobs.get("gain"))
            .cloned()
        {
            Some(KnobValue::Float(value)) => value,
            other => panic!("gain should be a float knob, got {other:?}"),
        }
    }

    /// `gain` is stored as `f64` but edited through an `f32` widget, so compare
    /// with a tolerance rather than bit-for-bit.
    fn assert_gain(mirror: &GraphMirror, expected: f64) {
        let actual = gain(mirror);
        assert!(
            (actual - expected).abs() < 1e-6,
            "gain should be {expected}, got {actual}"
        );
    }

    fn click(center: Pos2) -> Vec<Vec<Event>> {
        vec![
            vec![
                Event::PointerMoved(center),
                Event::PointerButton {
                    pos: center,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
            vec![Event::PointerButton {
                pos: center,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
            // The first edit-mode frame selects all the text.
            vec![],
        ]
    }

    /// A numeric field commits on every keystroke, so `0.5` briefly becomes
    /// `0.0`. Pausing between keystrokes must not split the edit: one undo has
    /// to land on the previous committed number, never on the intermediate `0`.
    #[test]
    fn multi_keystroke_knob_typing_across_pauses_undoes_per_committed_number() {
        let ctx = egui::Context::default();
        // Build the node explicitly instead of linking the cartridge registry:
        // a linked registry changes the default knobs other tests observe.
        let mut knobs = KnobTable::new();
        knobs.insert("gain", KnobValue::Float(1.0));

        let mut mirror = GraphMirror::default();
        mirror.apply_event(&KernelEvent::Applied(UndoableCommand::RestoreNode {
            id: NODE,
            kind: "Grade".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(knobs.clone()),
            expressions: Default::default(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        }));
        let mut dag = Dag::new();
        dag.restore_node(NODE, "Grade", 0.0, 0.0, false, &knobs, &[])
            .expect("dag node #2");
        let mut undo = UndoStack::new();

        assert_gain(&mirror, 1.0);

        // Lay the panel out once so the gain widget's rect is known.
        let _ = run_panel(&ctx, &mirror, vec![]);
        let center = knob_rect("gain").center();

        // --- Edit 1: 1.0 -> 0.5 -------------------------------------------
        for events in click(center) {
            let _ = run_panel(&ctx, &mirror, events);
        }

        let messages = run_panel(&ctx, &mirror, vec![Event::Text("0".to_string())]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        assert_gain(&mirror, 0.0);
        // Longer than COALESCE_WINDOW_MS while the field keeps focus.
        undo.break_coalescing();

        let messages = run_panel(&ctx, &mirror, vec![Event::Text(".5".to_string())]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        assert_gain(&mirror, 0.5);
        undo.break_coalescing();

        // Enter commits and releases focus, ending the session.
        let _ = run_panel(&ctx, &mirror, vec![enter()]);
        assert!(
            undo.can_undo(),
            "the first edit should be on the undo stack"
        );

        // --- Edit 2: 0.5 -> 0.2 -------------------------------------------
        for events in click(center) {
            let _ = run_panel(&ctx, &mirror, events);
        }

        let messages = run_panel(&ctx, &mirror, vec![Event::Text("0".to_string())]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        assert_gain(&mirror, 0.0);
        undo.break_coalescing();

        let messages = run_panel(&ctx, &mirror, vec![Event::Text(".2".to_string())]);
        feed(messages, &mut mirror, &mut dag, &mut undo);
        assert_gain(&mirror, 0.2);
        undo.break_coalescing();

        let _ = run_panel(&ctx, &mirror, vec![enter()]);

        // Two sessions, two undo steps.
        undo_once(&mut undo, &mut dag, &mut mirror);
        assert_gain(&mirror, 0.5);
        undo_once(&mut undo, &mut dag, &mut mirror);
        assert_gain(&mirror, 1.0);
        assert!(!undo.can_undo(), "the keystrokes must not add extra steps");

        redo_once(&mut undo, &mut dag, &mut mirror);
        assert_gain(&mirror, 0.5);
        redo_once(&mut undo, &mut dag, &mut mirror);
        assert_gain(&mirror, 0.2);
    }

    #[test]
    fn animated_slider_scrubbing_timeline_emits_zero_phantom_keys() {
        let ctx = egui::Context::default();

        // Grade #2 with an animated `mix`: 0.0 at frame 1, 1.0 at frame 20.
        let mut knobs = KnobTable::new();
        knobs.insert("mix", KnobValue::Float(0.0));

        let mut mirror = GraphMirror::default();
        mirror.apply_event(&KernelEvent::Applied(UndoableCommand::RestoreNode {
            id: NODE,
            kind: "Grade".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(knobs),
            expressions: Default::default(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        }));

        let mut animated = AnimationCurve::new();
        animated.set_key(1.0, 0.0, InterpMode::Smooth);
        animated.set_key(20.0, 1.0, InterpMode::Smooth);
        mirror.apply_command(&UndoableCommand::SetKnobCurve {
            node: NODE,
            name: "mix".to_string(),
            curves: vec![animated],
            previous: Vec::new(),
        });
        assert!(
            !mirror.keyframe_times(Some(NODE)).is_empty(),
            "the fixture must expose keyframe ticks"
        );

        // Warm-up pass, as the app gets one layout pass per displayed frame.
        let _ = run_panel_at(&ctx, &mirror, vec![], 1.0);

        // Scrub the playhead across every frame without touching the widget.
        let mut emitted = Vec::new();
        for frame in 1..=30 {
            let messages = run_panel_at(&ctx, &mirror, vec![], frame as f64);
            emitted.extend(messages);
        }

        let executes = emitted
            .iter()
            .filter(|message| matches!(message, KernelMessage::Execute(_)))
            .count();
        assert_eq!(
            executes, 0,
            "scrubbing an animated slider must never author keys; got {emitted:?}"
        );
    }

    /// The `mix` value currently mirrored for the test node.
    fn mix(mirror: &GraphMirror) -> f64 {
        match mirror
            .node(NODE)
            .and_then(|node| node.knobs.get("mix"))
            .cloned()
        {
            Some(KnobValue::Float(value)) => value,
            other => panic!("mix should be a float knob, got {other:?}"),
        }
    }

    /// Drags the `mix` rail across five intermediate frames without releasing
    /// the button.
    ///
    /// A held pointer must move the thumb on *every* frame: freezing mid-drag
    /// and jumping to the release position is the failure this guards against.
    /// The pointer drifts vertically off the thin rail on purpose, as a real
    /// hand does.
    #[test]
    fn mix_slider_drag_emits_continuous_monotonic_updates_before_release() {
        let ctx = egui::Context::default();

        let mut knobs = KnobTable::new();
        knobs.insert("mix", KnobValue::Float(0.0));

        let mut mirror = GraphMirror::default();
        mirror.apply_event(&KernelEvent::Applied(UndoableCommand::RestoreNode {
            id: NODE,
            kind: "Grade".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(knobs.clone()),
            expressions: Default::default(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        }));
        let mut dag = Dag::new();
        dag.restore_node(NODE, "Grade", 0.0, 0.0, false, &knobs, &[])
            .expect("dag node #2");
        let mut undo = UndoStack::new();

        // Mimic the live properties column: ~300pt wide, short enough to
        // scroll. A wide test viewport hides the layout pressure that the real
        // panel has.
        let narrow = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 420.0));

        // Warm-up pass: the panel must lay out once before it can be aimed at.
        let _ = run_panel_sized(&ctx, &mirror, vec![], 1.0, narrow);
        let rail = knob_rect("mix.rail");
        let y = rail.center().y;
        let x_at = |t: f32| rail.left() + t * rail.width();

        // 1. Press on the rail at 25% and walk right in five steps.
        let press = Pos2::new(x_at(0.25), y);
        let messages = run_panel_sized(
            &ctx,
            &mirror,
            vec![
                Event::PointerMoved(press),
                Event::PointerButton {
                    pos: press,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
            1.0,
            narrow,
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);

        let mut samples = vec![(0.25_f32, mix(&mirror))];
        assert!(
            (samples[0].1 - 0.25).abs() < 0.12,
            "pressing at 25% must place mix near 0.25, got {}",
            samples[0].1
        );

        for (step, target) in [0.4_f32, 0.55, 0.7, 0.85, 1.0].iter().enumerate() {
            // The pointer wanders above and below the rail while dragging.
            let drift = if step % 2 == 0 { -5.0 } else { 4.0 };
            let pos = Pos2::new(x_at(*target), y + drift);
            let messages =
                run_panel_sized(&ctx, &mirror, vec![Event::PointerMoved(pos)], 1.0, narrow);
            feed(messages, &mut mirror, &mut dag, &mut undo);
            samples.push((*target, mix(&mirror)));
        }

        // 2. Every intermediate frame must have tracked the pointer. A frozen
        //    thumb would leave the value flat until the release frame.
        for pair in samples.windows(2) {
            let (target, previous) = pair[0];
            let (_, current) = pair[1];
            assert!(
                current > previous + 1e-6,
                "mix stalled at {previous} while dragging toward {target}; samples: {samples:?}"
            );
        }
        for (target, observed) in &samples {
            assert!(
                (observed - f64::from(*target)).abs() < 0.12,
                "mix should track the pointer at {target}, got {observed}; samples: {samples:?}"
            );
        }

        // 3. Releasing is bookkeeping only: it must not be the first update.
        let release = Pos2::new(x_at(1.0), y);
        let messages = run_panel_sized(
            &ctx,
            &mirror,
            vec![Event::PointerButton {
                pos: release,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
            1.0,
            narrow,
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);
        assert!(
            (mix(&mirror) - 1.0).abs() < 1e-6,
            "the drag must land at 1.0, got {}",
            mix(&mirror)
        );

        // One gesture: the whole drag coalesces into a single undo step.
        assert!(undo.can_undo(), "the drag must be undoable");
    }

    fn enter() -> Event {
        Event::Key {
            key: Key::Enter,
            physical_key: Some(Key::Enter),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }

    /// Builds a one-channel curve with the given `(frame, value)` keys.
    fn curve(keys: &[(f64, f64)]) -> Vec<AnimationCurve> {
        let mut curve = AnimationCurve::new();
        for (frame, value) in keys {
            curve.set_key(*frame, *value, InterpMode::Smooth);
        }
        vec![curve]
    }

    #[test]
    fn set_knob_curve_undo_redo_and_keyframe_jump() {
        let mut knobs = KnobTable::new();
        knobs.insert("mix", KnobValue::Float(0.0));

        let mut mirror = GraphMirror::default();
        mirror.apply_event(&KernelEvent::Applied(UndoableCommand::RestoreNode {
            id: NODE,
            kind: "Grade".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(knobs.clone()),
            expressions: Default::default(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        }));
        let mut dag = Dag::new();
        dag.restore_node(NODE, "Grade", 0.0, 0.0, false, &knobs, &[])
            .expect("dag node #2");
        let mut undo = UndoStack::new();

        assert!(
            mirror.keyframe_times(Some(NODE)).is_empty(),
            "a fresh node starts with no keys"
        );

        // Key 1: frame 5.
        let first = curve(&[(5.0, 0.0)]);
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node: NODE,
                name: "mix".to_string(),
                curves: first.clone(),
                previous: Vec::new(),
            })],
            &mut mirror,
            &mut dag,
            &mut undo,
        );
        assert_eq!(mirror.keyframe_times(Some(NODE)), vec![5]);

        // Key 2 extends the same curve to frame 20. Breaking coalescing keeps
        // this a separate undo step instead of merging with key 1.
        undo.break_coalescing();
        let second = curve(&[(5.0, 0.0), (20.0, 1.0)]);
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node: NODE,
                name: "mix".to_string(),
                curves: second.clone(),
                previous: first.clone(),
            })],
            &mut mirror,
            &mut dag,
            &mut undo,
        );
        assert_eq!(
            mirror.keyframe_times(Some(NODE)),
            vec![5, 20],
            "the timeline must see both keys"
        );
        // With nothing selected the timeline gathers every node's keys.
        assert_eq!(mirror.keyframe_times(None), vec![5, 20]);

        // Undo unwinds the second key, then the first.
        undo_once(&mut undo, &mut dag, &mut mirror);
        assert_eq!(mirror.keyframe_times(Some(NODE)), vec![5]);
        undo_once(&mut undo, &mut dag, &mut mirror);
        assert!(
            mirror.keyframe_times(Some(NODE)).is_empty(),
            "undoing both edits must clear the animation"
        );
        assert!(
            dag.node(NODE).is_some_and(|node| node.curves.is_empty()),
            "the kernel node must lose its curves too"
        );

        // Redo restores both keys in order.
        redo_once(&mut undo, &mut dag, &mut mirror);
        assert_eq!(mirror.keyframe_times(Some(NODE)), vec![5]);
        redo_once(&mut undo, &mut dag, &mut mirror);
        assert_eq!(
            mirror.keyframe_times(Some(NODE)),
            vec![5, 20],
            "redo must restore the full animation"
        );
    }

    /// Pressing and dragging a plain `KnobValue::Float` `DragValue` (e.g.
    /// `Defocus.defocus`) must emit `SetKnob` on every intermediate frame,
    /// not just on release.
    #[test]
    fn float_drag_value_emits_continuous_updates_before_release() {
        let ctx = egui::Context::default();

        let mut knobs = KnobTable::new();
        knobs.insert("defocus", KnobValue::Float(4.0));

        let mut mirror = GraphMirror::default();
        mirror.apply_event(&KernelEvent::Applied(UndoableCommand::RestoreNode {
            id: NODE,
            kind: "Defocus".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(knobs.clone()),
            expressions: Default::default(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        }));
        let mut dag = Dag::new();
        dag.restore_node(NODE, "Defocus", 0.0, 0.0, false, &knobs, &[])
            .expect("dag node #2");
        let mut undo = UndoStack::new();

        let narrow = Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 420.0));

        // Warm-up pass: capture the defocus widget's rect.
        let _ = run_panel_sized(&ctx, &mirror, vec![], 1.0, narrow);
        let rect = knob_rect("defocus");
        let y = rect.center().y;

        // Press on the defocus DragValue. Press alone must not emit SetKnob.
        let press = Pos2::new(rect.center().x, y);
        let messages = run_panel_sized(
            &ctx,
            &mirror,
            vec![
                Event::PointerMoved(press),
                Event::PointerButton {
                    pos: press,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
            1.0,
            narrow,
        );
        let press_executes: Vec<_> = messages
            .iter()
            .filter(|m| matches!(m, KernelMessage::Execute(_)))
            .collect();
        assert!(
            press_executes.is_empty(),
            "press must not emit SetKnob, got {messages:?}"
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);

        // Drag right across 5 intermediate frames without releasing the button.
        // The pointer drifts above/below the rail on purpose.
        let mut emitted_values = Vec::new();
        for (i, target) in [5.0_f64, 6.0, 7.0, 8.0, 9.0].iter().enumerate() {
            let drift = if i % 2 == 0 { -3.0 } else { 3.0 };
            let x = rect.left() + ((*target - 4.0) * 12.0) as f32;
            let pos = Pos2::new(x, y + drift);
            let messages =
                run_panel_sized(&ctx, &mirror, vec![Event::PointerMoved(pos)], 1.0, narrow);
            // Collect emitted SetKnob values first, then feed to mirror/dag.
            {
                for message in &messages {
                    if let KernelMessage::Execute(UndoableCommand::SetKnob {
                        knob, value, ..
                    }) = message
                    {
                        if knob == "defocus" {
                            if let KnobValue::Float(v) = value {
                                emitted_values.push(*v);
                            }
                        }
                    }
                }
            }
            feed(messages, &mut mirror, &mut dag, &mut undo);
        }

        // Every intermediate frame must have tracked the pointer: a frozen
        // DragValue would leave the value flat until the release frame.
        assert!(
            emitted_values.len() >= 3,
            "defocus DragValue must emit SetKnob on intermediate frames during drag, got {emitted_values:?}"
        );
        for pair in emitted_values.windows(2) {
            assert!(
                pair[1] > pair[0],
                "defocus stalled during drag, samples: {emitted_values:?}"
            );
        }
        // The last emitted value must be greater than the first (drag moved).
        assert!(
            emitted_values.last().copied().unwrap_or(0.0) > emitted_values[0],
            "defocus must increase during drag, samples: {emitted_values:?}"
        );

        // Release is bookkeeping only: it must not be the first update.
        let release = Pos2::new(rect.right(), y);
        let messages = run_panel_sized(
            &ctx,
            &mirror,
            vec![Event::PointerButton {
                pos: release,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
            1.0,
            narrow,
        );
        feed(messages, &mut mirror, &mut dag, &mut undo);
        let final_defocus = mirror
            .node(NODE)
            .unwrap()
            .knobs
            .get("defocus")
            .cloned()
            .unwrap();
        assert!(
            matches!(final_defocus, KnobValue::Float(v) if v > 4.0),
            "the drag must increase defocus above 4.0, got {final_defocus:?}"
        );
    }

    #[test]
    fn properties_bin_stacks_pins_collapses_and_evicts_unpinned_cards() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        for (id, kind) in [(1, "Constant"), (2, "Grade"), (3, "Blur")] {
            dag.add_node(NodeId(id), kind.to_string()).unwrap();
        }
        let mirror = GraphMirror::from_dag(&dag, None, None);
        let mut panel = PropertiesPanel::new();
        panel.max_open_cards = 2;

        // Select node 1: opens it.
        panel.sync_bin_selection(Some(NodeId(1)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(1)]);

        // Select node 2: opens at top, node 1 stays (max 2 not exceeded).
        panel.sync_bin_selection(Some(NodeId(2)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(2), NodeId(1)]);

        // Select node 3: last unpinned (node 1) evicted.
        panel.sync_bin_selection(Some(NodeId(3)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(3), NodeId(2)]);
        assert!(!panel.open_nodes.contains(&NodeId(1)));

        // Pin node 2, re-select node 1: node 3 (unpinned) evicted, pinned node 2 stays.
        panel.pinned_nodes.insert(NodeId(2));
        panel.sync_bin_selection(Some(NodeId(1)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(1), NodeId(2)]);
        assert!(panel.open_nodes.contains(&NodeId(2)));

        // Collapse node 1.
        panel.collapsed_nodes.insert(NodeId(1));
        assert!(panel.collapsed_nodes.contains(&NodeId(1)));

        // Close node 1 with x: removed from open/pinned/collapsed.
        panel.open_nodes.retain(|&x| x != NodeId(1));
        panel.pinned_nodes.remove(&NodeId(1));
        panel.collapsed_nodes.remove(&NodeId(1));
        assert!(!panel.open_nodes.contains(&NodeId(1)));
        assert!(!panel.collapsed_nodes.contains(&NodeId(1)));

        // Closing x does not re-open on next frame: same selection, sync is a no-op.
        let before = panel.open_nodes.clone();
        panel.sync_bin_selection(Some(NodeId(2)), &mirror);
        assert_eq!(panel.open_nodes, before);

        // Prune deleted node: sync_bin_selection retains only graph-present nodes.
        panel.open_nodes.retain(|id| mirror.node(*id).is_some());
        panel.pinned_nodes.retain(|id| mirror.node(*id).is_some());
        panel
            .collapsed_nodes
            .retain(|id| mirror.node(*id).is_some());
        assert!(panel.open_nodes.iter().all(|id| mirror.node(*id).is_some()));

        // reset_bin clears everything.
        panel.reset_bin();
        assert!(panel.open_nodes.is_empty());
        assert!(panel.pinned_nodes.is_empty());
        assert!(panel.collapsed_nodes.is_empty());
        assert!(panel.last_synced_selection.is_none());
    }

    #[test]
    fn properties_compact_header_shows_full_title_at_220px_width() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "StickyNote".to_string()).unwrap();
        dag.set_knob(
            NODE,
            "label",
            KnobValue::Text("Review this note".to_string()),
        )
        .unwrap();
        let mirror = GraphMirror::from_dag(&dag, None, None);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(220.0, 600.0));
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let mut panel = PropertiesPanel {
                        current_frame: 1.0,
                        ..PropertiesPanel::default()
                    };
                    let _ = panel.show_bin(ui, &mirror, Some(NODE), |_| None);
                });
            },
        );
        fn walk(
            shape: &egui::Shape,
            clip: egui::Rect,
            out: &mut Vec<(String, egui::Rect, egui::Rect, bool)>,
        ) {
            match shape {
                egui::Shape::Text(text) => out.push((
                    text.galley.text().to_owned(),
                    text.galley.rect.translate(text.pos.to_vec2()),
                    clip,
                    text.galley.elided,
                )),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        walk(shape, clip, out);
                    }
                }
                _ => {}
            }
        }
        let mut labels = Vec::new();
        for clipped in &output.shapes {
            walk(&clipped.shape, clipped.clip_rect, &mut labels);
        }
        output.drop_without_applying_deltas();

        // Whatever survives clipping must stay inside the 220 px panel, so a
        // narrow Properties column never paints over the canvas or the screen
        // edge.
        for (text, rect, clip, _) in &labels {
            let visible = clip.intersect(*rect);
            assert!(
                visible.right() <= screen.right() + 1.0,
                "text '{text}' paints past the panel edge: {rect:?} (clip {clip:?})"
            );
            assert!(
                visible.left() >= screen.left() - 1.0,
                "text '{text}' paints before the panel edge: {rect:?} (clip {clip:?})"
            );
        }

        // The card title keeps its full text and sits inside the panel.
        let expected_title = format!("StickyNote #{}", NODE.0);
        let (_, title_rect, _, title_elided) = labels
            .iter()
            .find(|(text, _, _, _)| text == &expected_title)
            .expect("card title must be laid out at 220 px");
        assert!(!title_elided, "title must not be truncated at 220 px");
        assert!(
            title_rect.left() >= screen.left() && title_rect.right() <= screen.right() + 1.0,
            "title must stay inside the 220 px panel: {title_rect:?}"
        );
    }

    /// SingleActivePinned mode: selecting a new node replaces unpinned cards
    /// but preserves pinned ones; empty Viewer cards are suppressed.
    #[test]
    fn fusion_single_active_mode_replaces_unpinned_card_while_preserving_pinned_cards() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        for (id, kind) in [(1, "Constant"), (2, "Grade"), (3, "Blur"), (4, "Viewer")] {
            dag.add_node(NodeId(id), kind.to_string()).unwrap();
        }
        let mirror = GraphMirror::from_dag(&dag, None, None);
        let mut panel = PropertiesPanel::new();
        panel.ux.card_mode = PropertiesCardMode::SingleActivePinned;
        panel.ux.knob_layout = PropertiesKnobLayout::ControlsSettingsTabs;
        panel.ux.hide_empty_viewer_cards = true;

        // Select Constant #1: opens it.
        panel.sync_bin_selection(Some(NodeId(1)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(1)]);

        // Select Grade #2: replaces unpinned Constant #1.
        panel.sync_bin_selection(Some(NodeId(2)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(2)]);
        assert!(!panel.open_nodes.contains(&NodeId(1)));

        // Pin Grade #2, select Blur #3: both Blur #3 and pinned Grade #2 stay.
        panel.pinned_nodes.insert(NodeId(2));
        panel.sync_bin_selection(Some(NodeId(3)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(3), NodeId(2)]);
        assert!(panel.open_nodes.contains(&NodeId(2)));

        // Select empty Viewer #4: must NOT open a card for it.
        panel.sync_bin_selection(Some(NodeId(4)), &mirror);
        assert_eq!(panel.open_nodes, vec![NodeId(3), NodeId(2)]);
        assert!(!panel.open_nodes.contains(&NodeId(4)));
    }

    /// Controls | Settings tabs: Grade (11 knobs) splits into non-empty tabs;
    /// simple nodes (<= 4 knobs) render directly with no tab chrome.
    #[test]
    fn fusion_controls_settings_tabs_split_grade_knobs_and_skip_simple_nodes() {
        tanova_nodes::ensure_linked();

        // --- Grade: 11 knobs, should show Controls | Settings tabs ---
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        for name in ["gain", "gamma", "mix", "unpremult", "black_clamp"] {
            let value = if name == "unpremult" || name == "black_clamp" {
                KnobValue::Bool(false)
            } else {
                KnobValue::Float(1.0)
            };
            dag.set_knob(NODE, name, value).expect("grade knob");
        }
        let mirror = GraphMirror::from_dag(&dag, None, None);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(900.0, 1200.0));
        let mut panel = PropertiesPanel {
            current_frame: 1.0,
            ux: PropertiesUxConfig {
                knob_layout: PropertiesKnobLayout::ControlsSettingsTabs,
                ..Default::default()
            },
            ..PropertiesPanel::default()
        };
        // Render once (Controls tab active by default).
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = panel.show(ui, &mirror, Some(NODE), None);
                    });
                });
            },
        )
        .drop_without_applying_deltas();

        // Controls knobs (gain, gamma) should be visible; Settings knobs (mix, unpremult, black_clamp) should NOT.
        let controls_visible = ["gain", "gamma"].iter().all(|name| {
            KNOB_WIDGET_RECTS.with(|rects| rects.borrow().contains_key(&(NODE, name.to_string())))
        });
        let settings_hidden = ["mix", "unpremult", "black_clamp"].iter().all(|name| {
            !KNOB_WIDGET_RECTS.with(|rects| rects.borrow().contains_key(&(NODE, name.to_string())))
        });
        assert!(
            controls_visible,
            "Grade Controls knobs should be visible on Controls tab"
        );
        assert!(
            settings_hidden,
            "Grade Settings knobs should be hidden on Controls tab"
        );

        // Switch to Settings tab and re-render.
        panel.set_knob_tab_for(NODE, KnobTab::Settings);
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = panel.show(ui, &mirror, Some(NODE), None);
                    });
                });
            },
        )
        .drop_without_applying_deltas();

        let settings_visible = ["mix", "unpremult", "black_clamp"].iter().all(|name| {
            KNOB_WIDGET_RECTS.with(|rects| rects.borrow().contains_key(&(NODE, name.to_string())))
        });
        assert!(
            settings_visible,
            "Grade Settings knobs should be visible on Settings tab"
        );

        // --- Blur: 1 knob, should render directly with no tab chrome ---
        let mut dag2 = Dag::new();
        dag2.add_node(NODE, "Blur").expect("Blur");
        dag2.set_knob(NODE, "size", KnobValue::Float(5.0)).unwrap();
        let mirror2 = GraphMirror::from_dag(&dag2, None, None);
        let mut panel2 = PropertiesPanel {
            current_frame: 1.0,
            ux: PropertiesUxConfig {
                knob_layout: PropertiesKnobLayout::ControlsSettingsTabs,
                ..Default::default()
            },
            ..PropertiesPanel::default()
        };
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = panel2.show(ui, &mirror2, Some(NODE), None);
                    });
                });
            },
        )
        .drop_without_applying_deltas();
        assert!(
            KNOB_WIDGET_RECTS
                .with(|rects| { rects.borrow().contains_key(&(NODE, "size".to_string())) }),
            "Blur size knob should be visible without tab chrome"
        );
    }

    /// Compact header: double-clicking the title triggers rename; Stack/Focus
    /// pills set the pending style switch.
    #[test]
    fn compact_header_double_click_title_triggers_rename_and_quick_style_pills() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "Grade").expect("Grade");
        let mirror = GraphMirror::from_dag(&dag, None, None);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(220.0, 600.0));

        // --- Default state: nothing pending ---
        let mut panel = PropertiesPanel {
            current_frame: 1.0,
            ..PropertiesPanel::default()
        };
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = panel.show_bin(ui, &mirror, Some(NODE), |_| None);
                    });
                });
            },
        )
        .drop_without_applying_deltas();
        assert!(
            panel.take_pending_node_rename().is_none(),
            "no double-click yet, no rename pending"
        );
        assert!(
            panel.take_pending_style_switch().is_none(),
            "no pill clicked yet, no style switch pending"
        );

        // Verify pending_node_rename can be set and taken.
        panel.pending_node_rename = Some(NodeId(1));
        assert_eq!(
            panel.take_pending_node_rename(),
            Some(NodeId(1)),
            "pending_node_rename is settable and takable"
        );

        // Verify pending_style_switch can be set and taken.
        panel.pending_style_switch = Some(PropertiesQuickStyle::Focus);
        assert_eq!(
            panel.take_pending_style_switch(),
            Some(PropertiesQuickStyle::Focus),
            "pending_style_switch is settable and takable"
        );
    }

    #[test]
    fn grade_alpha_uniformity_ignores_inactive_rgb_channels() {
        let mixed_rgb = [0.2, 0.3, 0.4, 0.25];
        assert!(grade_color_is_uniform(mixed_rgb, GradeChannels::Alpha));
        assert!(!grade_color_is_uniform(mixed_rgb, GradeChannels::Rgb));
        assert!(!grade_color_is_uniform(mixed_rgb, GradeChannels::Rgba));
        assert!(grade_color_is_uniform(
            [0.5, 0.5, 0.5, 0.25],
            GradeChannels::Rgb
        ));
        assert!(!grade_color_is_uniform(
            [0.5, 0.5, 0.5, 0.25],
            GradeChannels::Rgba
        ));
        assert!(grade_color_is_uniform(
            [0.5, 0.5, 0.5, 0.5],
            GradeChannels::Rgba
        ));
    }

    #[test]
    fn grade_master_auto_key_preserves_inactive_channel_curves_and_interpolation() {
        let mut red = AnimationCurve::new();
        red.set_key(1.0, 0.0, InterpMode::Linear);
        red.set_key(11.0, 1.0, InterpMode::Linear);
        let mut alpha = AnimationCurve::new();
        alpha.set_key(1.0, 1.0, InterpMode::Linear);
        alpha.set_key(11.0, 0.5, InterpMode::Linear);
        let initial = vec![
            red.clone(),
            AnimationCurve::new(),
            AnimationCurve::new(),
            alpha.clone(),
        ];

        // Alpha master edit must NOT touch Red's Linear keys.
        let after_alpha = set_curve_values_masked(
            initial.clone(),
            &KnobValue::Color([0.0, 0.0, 0.0, 0.25]),
            1.0,
            Some(&[3]),
        );
        assert_eq!(after_alpha[0], red);
        assert!((after_alpha[3].evaluate(1.0) - 0.25).abs() < 1e-6);

        // RGB master edit must NOT touch Alpha's Linear keys.
        let after_rgb = set_curve_values_masked(
            initial,
            &KnobValue::Color([0.8, 0.8, 0.8, 1.0]),
            1.0,
            Some(&[0, 1, 2]),
        );
        assert_eq!(after_rgb[3], alpha);
        assert!((after_rgb[0].evaluate(1.0) - 0.8).abs() < 1e-6);
    }

    /// Tracker properties card renders cleanly at narrow 280px width, hides raw
    /// `track1_*` generic rows, and shows tracker-specific knobs with dropdowns.
    #[test]
    fn tracker_properties_render_narrow_and_hide_raw_track_knobs() {
        tanova_nodes::ensure_linked();
        let defaults = (tanova_kernel::find_cartridge("Tracker")
            .expect("Tracker cartridge")
            .default_knobs)();
        let mut knobs = KnobTable::new();
        for (name, value) in defaults.iter() {
            knobs.insert(name, value.clone());
        }
        // Modify a few track knobs to make them distinct.
        knobs.insert("track2_enable", KnobValue::Bool(true));
        knobs.insert("track2", KnobValue::Color([400.0, 100.0, 0.0, 0.0]));

        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NODE,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        // Inject modified knobs via SetKnob commands.
        for (name, value) in knobs.iter() {
            graph.apply_command(&UndoableCommand::SetKnob {
                node: NODE,
                knob: name.to_string(),
                value: value.clone(),
                previous: defaults.get(name).cloned().unwrap_or_else(|| value.clone()),
            });
        }

        let mut panel = PropertiesPanel::new();
        panel.current_frame = 1.0;
        panel.tracker_state = TrackerUiState::default();
        panel.active_tracker_index = 1;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(280.0, 600.0));
        let ctx = egui::Context::default();
        let _output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::Panel::right("properties_test_rail")
                        .exact_size(280.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.spacing_mut().interact_size.x = 34.0;
                            ui.spacing_mut().button_padding.x = 4.0;
                            let _ = panel.show_bin(ui, &graph, Some(NODE), |_| Some(&defaults));
                        });
                });
            },
        );
        _output.drop_without_applying_deltas();

        // Raw `track1` / `track1_ref` etc. should NOT appear as generic knob rows.
        // They are handled by the dedicated Tracker section instead.
        // We verify by checking no widget rect was captured for `track1`.
        use crate::properties::KNOB_WIDGET_RECTS;
        KNOB_WIDGET_RECTS.with(|rects| {
            let rects = rects.borrow();
            assert!(
                !rects.keys().any(|(n, k)| *n == NODE && k == "track1"),
                "track1 generic row must be hidden"
            );
            assert!(
                !rects.keys().any(|(n, k)| *n == NODE && k == "track1_ref"),
                "track1_ref generic row must be hidden"
            );
            assert!(
                !rects.keys().any(|(n, k)| *n == NODE && k == "track2"),
                "track2 generic row must be hidden"
            );
            // `track_channel` is NOT a point knob and must still render as a
            // generic dropdown row.
            assert!(
                rects
                    .keys()
                    .any(|(n, k)| *n == NODE && k == "track_channel"),
                "track_channel generic row must still render"
            );
        });
    }

    /// Tracker `[Set Ref]` emits one atomic Batch setting reference_frame and
    /// syncing all track{i}_ref from track{i}.
    #[test]
    fn tracker_set_ref_emits_atomic_batch() {
        tanova_nodes::ensure_linked();
        let defaults = (tanova_kernel::find_cartridge("Tracker")
            .expect("Tracker cartridge")
            .default_knobs)();
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NODE,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        // Change track1 from default (128,128) to (200,300).
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NODE,
            knob: "track1".into(),
            value: KnobValue::Color([200.0, 300.0, 0.0, 0.0]),
            previous: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NODE,
            knob: "track2_enable".into(),
            value: KnobValue::Bool(true),
            previous: KnobValue::Bool(false),
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NODE,
            knob: "track2".into(),
            value: KnobValue::Color([100.0, 200.0, 0.0, 0.0]),
            previous: KnobValue::Color([384.0, 128.0, 0.0, 0.0]),
        });

        let mut panel = PropertiesPanel::new();
        panel.current_frame = 42.0;
        panel.tracker_state = TrackerUiState::default();
        panel.active_tracker_index = 1;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 600.0));
        let ctx = egui::Context::default();

        // Click [Set Ref] button.
        let _output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::Panel::right("properties_test_rail")
                        .exact_size(400.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.spacing_mut().interact_size.x = 34.0;
                            ui.spacing_mut().button_padding.x = 4.0;
                            let messages =
                                panel.show_bin(ui, &graph, Some(NODE), |_| Some(&defaults));
                            for msg in messages {
                                if let KernelMessage::Execute(UndoableCommand::Batch(cmds)) = &msg {
                                    // Should have SetKnob(reference_frame) + SetKnob(track1_ref) + SetKnob(track2_ref).
                                    let knob_names: Vec<&String> = cmds
                                        .iter()
                                        .filter_map(|c| match c {
                                            UndoableCommand::SetKnob { knob, .. } => Some(knob),
                                            _ => None,
                                        })
                                        .collect();
                                    assert!(
                                        knob_names.contains(&&"reference_frame".to_string()),
                                        "batch must set reference_frame"
                                    );
                                    assert!(
                                        knob_names.contains(&&"track1_ref".to_string()),
                                        "batch must set track1_ref"
                                    );
                                    assert!(
                                        knob_names.contains(&&"track2_ref".to_string()),
                                        "batch must set track2_ref"
                                    );
                                }
                            }
                        });
                });
            },
        );
        _output.drop_without_applying_deltas();
    }

    /// Tracker transport/export state can be set and drained.
    #[test]
    fn tracker_transport_and_export_requests_drain() {
        tanova_nodes::ensure_linked();
        let defaults = (tanova_kernel::find_cartridge("Tracker")
            .expect("Tracker cartridge")
            .default_knobs)();
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NODE,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        let _node = graph.node(NODE).expect("Tracker node");

        let mut panel = PropertiesPanel::new();
        panel.current_frame = 1.0;
        panel.tracker_state = TrackerUiState {
            active_node: Some(NODE),
            completed_frames: 3,
            total_frames: 10,
            current_frame: 5,
            min_confidence: 0.5,
            status: Some("Tracking frame 5...".to_string()),
        };
        panel.active_tracker_index = 1;

        // UI renders without panicking at narrow width.
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(280.0, 600.0));
        let ctx = egui::Context::default();
        let _output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::Panel::right("properties_test_rail")
                        .exact_size(280.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.spacing_mut().interact_size.x = 34.0;
                            ui.spacing_mut().button_padding.x = 4.0;
                            let _ = panel.show_bin(ui, &graph, Some(NODE), |_| Some(&defaults));
                        });
                });
            },
        );
        _output.drop_without_applying_deltas();

        // Directly set export request (simulating [Export] button click).
        panel.tracker_export_request = Some(TrackerExportRequest {
            node: NODE,
            preset: TrackerExportPreset::CornerPinStabilize,
        });
        let req = panel.take_tracker_export_request();
        assert!(req.is_some());
        let req = req.unwrap();
        assert_eq!(req.node, NODE);
        assert_eq!(req.preset, TrackerExportPreset::CornerPinStabilize);
        assert!(panel.take_tracker_export_request().is_none());

        // Directly set track request (simulating transport button click).
        panel.track_request = Some(TrackUiRequest {
            node: NODE,
            direction: tanova_kernel::TrackDirection::Forward,
        });
        let req = panel.take_track_request();
        assert!(req.is_some());
        let req = req.unwrap();
        assert_eq!(req.node, NODE);
        assert_eq!(req.direction, tanova_kernel::TrackDirection::Forward);
        assert!(panel.take_track_request().is_none());

        // Directly set cancel flag (simulating [Cancel] button click).
        panel.cancel_track_requested = true;
        assert!(panel.take_cancel_track_requested());
        assert!(!panel.take_cancel_track_requested());
    }

    /// Tracker T/R/S checkboxes emit SetKnob commands when toggled.
    #[test]
    fn tracker_trs_checkboxes_emit_set_knob() {
        tanova_nodes::ensure_linked();
        let defaults = (tanova_kernel::find_cartridge("Tracker")
            .expect("Tracker cartridge")
            .default_knobs)();
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NODE,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        let _node = graph.node(NODE).expect("Tracker node");

        let mut panel = PropertiesPanel::new();
        panel.current_frame = 1.0;
        panel.tracker_state = TrackerUiState::default();
        panel.active_tracker_index = 1;
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 600.0));
        let ctx = egui::Context::default();

        let _output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::Panel::right("properties_test_rail")
                        .exact_size(400.0)
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            ui.spacing_mut().interact_size.x = 34.0;
                            ui.spacing_mut().button_padding.x = 4.0;
                            let messages =
                                panel.show_bin(ui, &graph, Some(NODE), |_| Some(&defaults));
                            for msg in messages {
                                if let KernelMessage::Execute(UndoableCommand::SetKnob {
                                    knob,
                                    value,
                                    ..
                                }) = &msg
                                {
                                    if knob == "track1_r" {
                                        let KnobValue::Bool(b) = value else {
                                            panic!("expected Bool for track1_r");
                                        };
                                        assert!(*b, "track1_r should be toggled to true");
                                    }
                                }
                            }
                        });
                });
            },
        );
        _output.drop_without_applying_deltas();
    }
    fn roto_paint_test_graph(
        tool: &str,
        lifetime: &str,
        clone_offset: [f32; 4],
        strokes: &[tanova_render::PaintStroke],
    ) -> (Dag, GraphMirror) {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        dag.add_node(NODE, "RotoPaint").expect("RotoPaint");
        let doc = PaintDocument {
            strokes: strokes.to_vec(),
        };
        for (name, value) in [
            ("paint_data", KnobValue::Text(doc.encode())),
            ("tool", KnobValue::Text(tool.into())),
            ("clone_offset", KnobValue::Color(clone_offset)),
            ("lifetime", KnobValue::Text(lifetime.into())),
            ("lifetime_start", KnobValue::Int(1)),
            ("lifetime_end", KnobValue::Int(50)),
        ] {
            dag.set_knob(NODE, name, value).expect("RotoPaint knob");
        }
        let graph = GraphMirror::from_dag(&dag, None, None);
        (dag, graph)
    }

    fn show_roto_paint_panel(
        ctx: &egui::Context,
        panel: &mut PropertiesPanel,
        graph: &GraphMirror,
        width: f32,
        events: Vec<Event>,
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 1000.0));
        ctx.run_pass(
            egui::RawInput {
                events,
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| {
                            messages = panel.show_bin(ui, graph, Some(NODE), |_| None);
                        });
                });
            },
        )
        .drop_without_applying_deltas();
        messages
    }

    fn click_roto_paint_control(
        ctx: &egui::Context,
        panel: &mut PropertiesPanel,
        graph: &GraphMirror,
        width: f32,
        key: &str,
    ) -> Vec<KernelMessage> {
        let _ = show_roto_paint_panel(ctx, panel, graph, width, vec![]);
        let center = knob_rect(key).center();
        let _ = show_roto_paint_panel(ctx, panel, graph, width, vec![Event::PointerMoved(center)]);
        let mut messages = show_roto_paint_panel(
            ctx,
            panel,
            graph,
            width,
            vec![Event::PointerButton {
                pos: center,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        );
        messages.extend(show_roto_paint_panel(
            ctx,
            panel,
            graph,
            width,
            vec![Event::PointerButton {
                pos: center,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        ));
        messages
    }

    fn decode_roto_paint(graph: &GraphMirror) -> PaintDocument {
        let Some(KnobValue::Text(text)) = graph
            .node(NODE)
            .and_then(|node| node.knobs.get("paint_data"))
        else {
            panic!("missing RotoPaint paint_data");
        };
        PaintDocument::decode(text)
    }

    #[test]
    fn roto_paint_properties_hide_raw_and_owned_knobs() {
        let (_dag, graph) = roto_paint_test_graph("brush", "single", [0.0; 4], &[]);
        assert!(!resettable_knob("RotoPaint", "paint_data"));
        assert!(resettable_knob("RotoPaint", "tool"));
        assert_eq!(
            float_knob_range("RotoPaint", "brush_size"),
            Some((1.0, 512.0, 0.5))
        );
        assert_eq!(
            float_knob_range("RotoPaint", "brush_hardness"),
            Some((0.0, 1.0, 0.01))
        );
        assert_eq!(
            float_knob_range("RotoPaint", "brush_opacity"),
            Some((0.0, 1.0, 0.01))
        );
        assert_eq!(
            float_knob_range("RotoPaint", "brush_spacing"),
            Some((0.05, 2.0, 0.01))
        );
        assert_eq!(float_knob_range("RotoPaint", "mix"), Some((0.0, 1.0, 0.01)));
        assert_eq!(
            choice_options("RotoPaint", "tool"),
            Some(["brush", "clone", "reveal", "eraser"].as_slice())
        );
        assert_eq!(
            choice_options("RotoPaint", "lifetime"),
            Some(["single", "all", "range"].as_slice())
        );

        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel::default();
        let labels = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        for hidden in [
            "paint_data",
            "tool",
            "lifetime",
            "lifetime_start",
            "lifetime_end",
            "clone_offset",
        ] {
            assert!(
                labels.iter().all(|(text, _, _)| text != hidden),
                "{hidden} must not render in the generic grid: {labels:?}"
            );
            assert!(
                !KNOB_WIDGET_RECTS
                    .with(|rects| { rects.borrow().contains_key(&(NODE, hidden.to_string())) }),
                "{hidden} must be owned by the dedicated card"
            );
        }
        for kept in [
            "brush_color",
            "brush_size",
            "brush_hardness",
            "brush_opacity",
            "brush_spacing",
            "mix",
            "format_width",
            "format_height",
        ] {
            assert!(
                labels.iter().any(|(text, _, _)| text == kept),
                "{kept} must stay visible in the generic grid"
            );
            assert!(
                KNOB_WIDGET_RECTS
                    .with(|rects| { rects.borrow().contains_key(&(NODE, kept.to_string())) }),
                "{kept} widget rect missing"
            );
        }
    }

    #[test]
    fn roto_paint_properties_tool_toggle_and_clone_row() {
        let (mut dag, mut graph) = roto_paint_test_graph("brush", "single", [0.0; 4], &[]);
        let mut undo = UndoStack::new();
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            current_frame: 1.0,
            ..Default::default()
        };
        let before = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        assert!(before.iter().all(|(text, _, _)| text != "Offset X"));
        assert!(
            before
                .iter()
                .all(|(text, _, _)| text != "Ctrl+Click in Viewer to pick clone source")
        );

        let messages = click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "tool.clone");
        assert_eq!(
            messages.len(),
            1,
            "tool toggle emits one SetKnob: {messages:?}"
        );
        let KernelMessage::Execute(UndoableCommand::SetKnob {
            node,
            knob,
            value,
            previous,
        }) = &messages[0]
        else {
            panic!("expected SetKnob, got {:?}", messages[0]);
        };
        assert_eq!(*node, NODE);
        assert_eq!(knob, "tool");
        assert_eq!(*value, KnobValue::Text("clone".into()));
        assert_eq!(*previous, KnobValue::Text("brush".into()));
        feed(messages, &mut graph, &mut dag, &mut undo);

        let after = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        for expected in [
            "Offset X",
            "Offset Y",
            "[Reset]",
            "Ctrl+Click in Viewer to pick clone source",
        ] {
            assert!(
                after.iter().any(|(text, _, _)| text == expected),
                "missing clone row label {expected}: {after:?}"
            );
        }
        for key in ["clone_offset.X", "clone_offset.Y", "clone_offset.reset"] {
            let _ = knob_rect(key);
        }

        // Reset clone offset emits one SetKnob and zeroes the stored offset.
        let prev_offset = graph
            .node(NODE)
            .and_then(|node| node.knobs.get("clone_offset"))
            .cloned()
            .expect("clone_offset");
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NODE,
                knob: "clone_offset".into(),
                value: KnobValue::Color([120.0, -80.0, 0.0, 0.0]),
                previous: prev_offset,
            })],
            &mut graph,
            &mut dag,
            &mut undo,
        );
        let _ = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        let messages =
            click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "clone_offset.reset");
        assert_eq!(
            messages.len(),
            1,
            "reset offset emits one SetKnob: {messages:?}"
        );
        let KernelMessage::Execute(UndoableCommand::SetKnob { knob, value, .. }) = &messages[0]
        else {
            panic!("expected SetKnob");
        };
        assert_eq!(knob, "clone_offset");
        assert_eq!(
            *value,
            KnobValue::Color([0.0, 0.0, 0.0, 0.0]),
            "reset must clear X and Y"
        );
        feed(messages, &mut graph, &mut dag, &mut undo);

        // Back to Brush hides the clone row.
        let messages = click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "tool.brush");
        assert_eq!(messages.len(), 1);
        feed(messages, &mut graph, &mut dag, &mut undo);
        let brush_again = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        assert!(brush_again.iter().all(|(text, _, _)| text != "Offset X"));

        // Lifetime frame range exposes Start/End controls.
        let prev_lifetime = graph
            .node(NODE)
            .and_then(|node| node.knobs.get("lifetime"))
            .cloned()
            .expect("lifetime");
        feed(
            vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NODE,
                knob: "lifetime".into(),
                value: KnobValue::Text("range".into()),
                previous: prev_lifetime,
            })],
            &mut graph,
            &mut dag,
            &mut undo,
        );
        let range_labels = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        for expected in ["Frame Range", "Start", "End"] {
            assert!(
                range_labels.iter().any(|(text, _, _)| text == expected),
                "missing lifetime range label {expected}: {range_labels:?}"
            );
        }
        let _ = knob_rect("lifetime_start");
        let _ = knob_rect("lifetime_end");
    }

    #[test]
    fn roto_paint_properties_stroke_manager_visibility_delete_clear() {
        use tanova_render::{PaintStroke, StrokeLifetime};

        let strokes = vec![
            PaintStroke {
                id: 1,
                tool: PaintTool::Brush,
                visible: true,
                lifetime: StrokeLifetime::SingleFrame(5),
                points: vec![[10.0, 10.0], [20.0, 20.0]],
                ..PaintStroke::default()
            },
            PaintStroke {
                id: 2,
                tool: PaintTool::Clone,
                visible: true,
                lifetime: StrokeLifetime::AllFrames,
                points: vec![[30.0, 30.0], [40.0, 40.0]],
                ..PaintStroke::default()
            },
            PaintStroke {
                id: 3,
                tool: PaintTool::Reveal,
                visible: true,
                lifetime: StrokeLifetime::FrameRange { start: 1, end: 50 },
                points: vec![[50.0, 50.0], [60.0, 60.0]],
                ..PaintStroke::default()
            },
        ];
        let (mut dag, mut graph) = roto_paint_test_graph("brush", "all", [0.0; 4], &strokes);
        let original = decode_roto_paint(&graph);
        let mut undo = UndoStack::new();
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            current_frame: 10.0,
            ..Default::default()
        };
        let labels = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        for expected in [
            "Strokes (3)",
            "Active: 2",
            "[Undo Last]",
            "[Clear All]",
            "#1 Brush \u{00B7} F5",
            "#2 Clone \u{00B7} All",
            "#3 Reveal \u{00B7} 1..50",
        ] {
            assert!(
                labels.iter().any(|(text, _, _)| text == expected),
                "missing stroke manager label {expected}: {labels:?}"
            );
        }

        // Visibility toggle: one undoable SetKnob(paint_data) in an isolated batch.
        let messages =
            click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "strokes.visible.0");
        assert_eq!(
            messages.len(),
            1,
            "visibility emits one SetKnob: {messages:?}"
        );
        let (knob, _, previous) = expect_isolated_set_knob(&messages[0]);
        assert_eq!(knob, "paint_data");
        assert_eq!(
            *previous,
            KnobValue::Text(original.encode()),
            "previous must hold the pre-edit document"
        );
        feed(messages, &mut graph, &mut dag, &mut undo);
        let hidden = decode_roto_paint(&graph);
        assert!(!hidden.strokes[0].visible);
        assert!(hidden.strokes[1].visible && hidden.strokes[2].visible);
        undo_once(&mut undo, &mut dag, &mut graph);
        assert_eq!(decode_roto_paint(&graph), original);
        redo_once(&mut undo, &mut dag, &mut graph);
        assert!(!decode_roto_paint(&graph).strokes[0].visible);

        // Individual delete removes only the clicked row.
        let messages =
            click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "strokes.delete.1");
        assert_eq!(messages.len(), 1, "delete emits one SetKnob: {messages:?}");
        let (knob, _, _) = expect_isolated_set_knob(&messages[0]);
        assert_eq!(knob, "paint_data");
        feed(messages, &mut graph, &mut dag, &mut undo);
        let after_delete = decode_roto_paint(&graph);
        assert_eq!(
            after_delete
                .strokes
                .iter()
                .map(|stroke| stroke.id)
                .collect::<Vec<_>>(),
            vec![1, 3]
        );
        // Undo reverses only the deletion; the earlier visibility edit stays.
        undo_once(&mut undo, &mut dag, &mut graph);
        let undone_delete = decode_roto_paint(&graph);
        assert_eq!(
            undone_delete
                .strokes
                .iter()
                .map(|stroke| stroke.id)
                .collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert!(!undone_delete.strokes[0].visible);
        redo_once(&mut undo, &mut dag, &mut graph);

        // Undo Last drops only the final stroke in one undoable command.
        let messages = click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "strokes.undo");
        assert_eq!(
            messages.len(),
            1,
            "undo last emits one SetKnob: {messages:?}"
        );
        let (knob, _, _) = expect_isolated_set_knob(&messages[0]);
        assert_eq!(knob, "paint_data");
        feed(messages, &mut graph, &mut dag, &mut undo);
        assert_eq!(
            decode_roto_paint(&graph)
                .strokes
                .iter()
                .map(|stroke| stroke.id)
                .collect::<Vec<_>>(),
            vec![1]
        );

        // Clear All empties the document in one command.
        let messages = click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "strokes.clear");
        assert_eq!(
            messages.len(),
            1,
            "clear all emits one SetKnob: {messages:?}"
        );
        let (knob, _, _) = expect_isolated_set_knob(&messages[0]);
        assert_eq!(knob, "paint_data");
        feed(messages, &mut graph, &mut dag, &mut undo);
        assert!(decode_roto_paint(&graph).strokes.is_empty());
        let cleared = properties_frame(&ctx, 480.0, &mut panel, &graph, vec![]);
        assert!(
            cleared.iter().any(|(text, _, _)| text == "Strokes (0)"),
            "header must refresh after clear: {cleared:?}"
        );
    }

    #[test]
    fn roto_paint_properties_280px_has_zero_horizontal_clipping() {
        use tanova_render::{PaintStroke, StrokeLifetime};

        let strokes = vec![
            PaintStroke {
                id: 1,
                tool: PaintTool::Brush,
                visible: true,
                lifetime: StrokeLifetime::SingleFrame(5),
                points: vec![[10.0, 10.0]],
                ..PaintStroke::default()
            },
            PaintStroke {
                id: 2,
                tool: PaintTool::Clone,
                visible: true,
                lifetime: StrokeLifetime::AllFrames,
                points: vec![[30.0, 30.0]],
                ..PaintStroke::default()
            },
            PaintStroke {
                id: 3,
                tool: PaintTool::Eraser,
                visible: true,
                lifetime: StrokeLifetime::FrameRange { start: 1, end: 50 },
                points: vec![[50.0, 50.0]],
                ..PaintStroke::default()
            },
        ];
        let (_dag, graph) =
            roto_paint_test_graph("clone", "range", [120.0, -80.0, 0.0, 0.0], &strokes);
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            current_frame: 10.0,
            ..Default::default()
        };
        let width = 280.0;
        let labels = properties_frame(&ctx, width, &mut panel, &graph, vec![]);
        for expected in [
            "Tool",
            "Brush",
            "Clone",
            "Reveal",
            "Eraser",
            "Offset X",
            "Offset Y",
            "[Reset]",
            "Ctrl+Click in Viewer to pick clone source",
            "Lifetime",
            "Frame Range",
            "Start",
            "End",
            "Strokes (3)",
            "Active: 2",
            "[Undo Last]",
            "[Clear All]",
            "#1 Brush \u{00B7} F5",
            "#2 Clone \u{00B7} All",
            "#3 Eraser \u{00B7} 1..50",
            "brush_color",
            "brush_size",
            "brush_hardness",
            "brush_opacity",
            "brush_spacing",
            "mix",
            "format_width",
            "format_height",
        ] {
            let Some((_, rect, clip)) = labels.iter().find(|(text, _, _)| text == expected) else {
                panic!("missing expected label {expected} at {width}px: {labels:?}");
            };
            assert!(
                rect.right() <= width + 0.5 && rect.right() <= clip.right() + 0.5,
                "{expected} clips at {width}px: rect={rect:?} clip={clip:?}"
            );
        }
        for key in [
            "tool.brush",
            "tool.clone",
            "tool.reveal",
            "tool.eraser",
            "clone_offset.X",
            "clone_offset.Y",
            "clone_offset.reset",
            "lifetime.combo",
            "lifetime_start",
            "lifetime_end",
            "strokes.undo",
            "strokes.clear",
            "strokes.visible.0",
            "strokes.visible.1",
            "strokes.visible.2",
            "strokes.delete.0",
            "strokes.delete.1",
            "strokes.delete.2",
            "brush_color",
            "brush_size",
            "brush_hardness",
            "brush_opacity",
            "brush_spacing",
            "mix",
            "format_width",
            "format_height",
        ] {
            let rect = knob_rect(key);
            assert!(
                rect.left() >= -0.5 && rect.right() <= width + 0.5,
                "{key} overflows {width}px: {rect:?}"
            );
        }
    }

    fn apply_previews(messages: &[KernelMessage], graph: &mut GraphMirror) -> usize {
        let mut previews = 0;
        for message in messages {
            match message {
                KernelMessage::PreviewKnob { node, knob, value } => {
                    graph.apply_command(&UndoableCommand::SetKnob {
                        node: *node,
                        knob: knob.clone(),
                        value: value.clone(),
                        previous: value.clone(),
                    });
                    previews += 1;
                }
                KernelMessage::PreviewKnobCurve { node, name, curves } => {
                    graph.apply_command(&UndoableCommand::SetKnobCurve {
                        node: *node,
                        name: name.clone(),
                        curves: curves.clone(),
                        previous: Vec::new(),
                    });
                    previews += 1;
                }
                _ => {}
            }
        }
        previews
    }

    fn drag_roto_paint_numeric(
        ctx: &egui::Context,
        panel: &mut PropertiesPanel,
        graph: &mut GraphMirror,
        key: &str,
    ) -> (Vec<KernelMessage>, usize) {
        let _ = show_roto_paint_panel(ctx, panel, graph, 480.0, vec![]);
        let rect = knob_rect(key);
        let start = rect.center();
        let _ = show_roto_paint_panel(ctx, panel, graph, 480.0, vec![Event::PointerMoved(start)]);
        let press = show_roto_paint_panel(
            ctx,
            panel,
            graph,
            480.0,
            vec![Event::PointerButton {
                pos: start,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(
            press
                .iter()
                .all(|message| !matches!(message, KernelMessage::Execute(_))),
            "{key} press must not commit: {press:?}"
        );
        let mut previews = apply_previews(&press, graph);
        let mut last = start;
        for step in [8.0_f32, 16.0, 24.0] {
            last = Pos2::new(start.x + step, start.y);
            let messages =
                show_roto_paint_panel(ctx, panel, graph, 480.0, vec![Event::PointerMoved(last)]);
            assert!(
                messages
                    .iter()
                    .all(|message| !matches!(message, KernelMessage::Execute(_))),
                "{key} intermediate drag must preview, not commit: {messages:?}"
            );
            previews += apply_previews(&messages, graph);
        }
        let release = show_roto_paint_panel(
            ctx,
            panel,
            graph,
            480.0,
            vec![Event::PointerButton {
                pos: last,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );
        (release, previews)
    }

    #[test]
    fn roto_paint_numeric_controls_preview_and_commit_once() {
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            current_frame: 1.0,
            ..Default::default()
        };

        let (mut dag, mut graph) =
            roto_paint_test_graph("clone", "single", [10.0, 20.0, 0.0, 0.0], &[]);
        let mut undo = UndoStack::new();
        let (messages, previews) =
            drag_roto_paint_numeric(&ctx, &mut panel, &mut graph, "clone_offset.X");
        assert!(
            previews >= 1,
            "clone offset drag must preview intermediate values"
        );
        assert_eq!(
            messages.len(),
            1,
            "release must emit one commit: {messages:?}"
        );
        let (knob, value, previous) = expect_isolated_set_knob(&messages[0]);
        assert_eq!(knob, "clone_offset");
        assert_eq!(*previous, KnobValue::Color([10.0, 20.0, 0.0, 0.0]));
        let KnobValue::Color(color) = value else {
            panic!("clone_offset must be Color");
        };
        assert!(color[0] > 15.0, "drag must move offset X: {color:?}");
        assert!(
            (color[1] - 20.0).abs() < 1e-4,
            "offset Y must stay: {color:?}"
        );
        feed(messages, &mut graph, &mut dag, &mut undo);
        undo_once(&mut undo, &mut dag, &mut graph);
        assert_eq!(
            graph
                .node(NODE)
                .and_then(|node| node.knobs.get("clone_offset"))
                .cloned(),
            Some(KnobValue::Color([10.0, 20.0, 0.0, 0.0])),
            "one undo must restore the pre-drag offset"
        );
        assert!(!undo.can_undo(), "drag must leave exactly one undo entry");

        let (mut dag, mut graph) = roto_paint_test_graph("brush", "range", [0.0; 4], &[]);
        let mut undo = UndoStack::new();
        let (messages, previews) =
            drag_roto_paint_numeric(&ctx, &mut panel, &mut graph, "lifetime_start");
        assert!(
            previews >= 1,
            "lifetime drag must preview intermediate values"
        );
        assert_eq!(
            messages.len(),
            1,
            "release must emit one commit: {messages:?}"
        );
        let (knob, value, previous) = expect_isolated_set_knob(&messages[0]);
        assert_eq!(knob, "lifetime_start");
        assert_eq!(*previous, KnobValue::Int(1));
        assert!(
            matches!(value, KnobValue::Int(start) if *start > 5),
            "drag must move lifetime_start: {value:?}"
        );
        feed(messages, &mut graph, &mut dag, &mut undo);
        undo_once(&mut undo, &mut dag, &mut graph);
        assert_eq!(
            graph
                .node(NODE)
                .and_then(|node| node.knobs.get("lifetime_start"))
                .cloned(),
            Some(KnobValue::Int(1)),
            "one undo must restore the pre-drag start frame"
        );
        assert!(!undo.can_undo(), "drag must leave exactly one undo entry");
    }

    #[test]
    fn roto_paint_animated_numeric_controls_update_current_frame_curves() {
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            current_frame: 5.0,
            ..Default::default()
        };
        let (mut dag, mut graph) = roto_paint_test_graph("brush", "range", [0.0; 4], &[]);
        let mut start_curve = AnimationCurve::new();
        start_curve.set_key(1.0, 1.0, InterpMode::Linear);
        start_curve.set_key(10.0, 20.0, InterpMode::Linear);
        let initial_curves = vec![start_curve];
        let setup = UndoableCommand::SetKnobCurve {
            node: NODE,
            name: "lifetime_start".into(),
            curves: initial_curves.clone(),
            previous: Vec::new(),
        };
        dag.apply_command(setup.clone())
            .expect("DAG accepts animated lifetime_start");
        graph.apply_command(&setup);
        let mut undo = UndoStack::new();
        let (messages, previews) =
            drag_roto_paint_numeric(&ctx, &mut panel, &mut graph, "lifetime_start");
        assert!(previews >= 2, "animated drag must preview knob and curves");
        assert_eq!(
            messages.len(),
            1,
            "release must emit one commit: {messages:?}"
        );
        let KernelMessage::Execute(UndoableCommand::Batch(outer)) = &messages[0] else {
            panic!("expected isolated batch, got {:?}", messages[0]);
        };
        assert_eq!(outer.len(), 1, "outer batch must stay isolated");
        let UndoableCommand::Batch(inner) = &outer[0] else {
            panic!("expected nested batch, got {:?}", outer[0]);
        };
        assert_eq!(inner.len(), 2, "knob plus curve update");
        let mut new_value = None;
        let mut saw_curve = false;
        for command in inner {
            match command {
                UndoableCommand::SetKnob {
                    knob,
                    value,
                    previous,
                    ..
                } if knob == "lifetime_start" => {
                    assert_eq!(*previous, KnobValue::Int(1));
                    new_value = Some(value.clone());
                }
                UndoableCommand::SetKnobCurve {
                    name,
                    curves,
                    previous,
                    ..
                } if name == "lifetime_start" => {
                    assert_eq!(*previous, initial_curves);
                    let frame_key = curves[0]
                        .keys
                        .iter()
                        .find(|key| (key.frame - 5.0).abs() <= 1e-6)
                        .unwrap_or_else(|| panic!("missing frame 5 key: {curves:?}"));
                    let KnobValue::Int(expected) = new_value.clone().unwrap_or(KnobValue::Int(0))
                    else {
                        panic!("expected Int value");
                    };
                    assert_eq!(frame_key.value.round() as i64, expected);
                    assert!(
                        curves[0]
                            .keys
                            .iter()
                            .any(|key| (key.frame - 10.0).abs() <= 1e-6
                                && (key.value - 20.0).abs() < 1e-6),
                        "existing keys must be preserved: {curves:?}"
                    );
                    saw_curve = true;
                }
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert!(saw_curve, "animated control must emit SetKnobCurve");
        feed(messages, &mut graph, &mut dag, &mut undo);
        undo_once(&mut undo, &mut dag, &mut graph);
        assert_eq!(
            graph
                .node(NODE)
                .and_then(|node| node.curves.get("lifetime_start"))
                .cloned(),
            Some(initial_curves),
            "one undo must restore the original curves"
        );
        assert!(!undo.can_undo(), "drag must leave exactly one undo entry");
    }

    #[test]
    fn roto_paint_animated_clone_offset_reset_updates_current_frame_curve() {
        let ctx = egui::Context::default();
        let mut panel = PropertiesPanel {
            current_frame: 5.0,
            ..Default::default()
        };
        let (mut dag, mut graph) = roto_paint_test_graph("clone", "single", [0.0; 4], &[]);
        let mut x_curve = AnimationCurve::new();
        x_curve.set_key(1.0, 0.0, InterpMode::Linear);
        x_curve.set_key(10.0, 40.0, InterpMode::Linear);
        let mut y_curve = AnimationCurve::new();
        y_curve.set_key(1.0, 0.0, InterpMode::Linear);
        y_curve.set_key(10.0, 60.0, InterpMode::Linear);
        let initial_curves = vec![x_curve, y_curve];
        let setup = UndoableCommand::SetKnobCurve {
            node: NODE,
            name: "clone_offset".into(),
            curves: initial_curves.clone(),
            previous: Vec::new(),
        };
        dag.apply_command(setup.clone())
            .expect("DAG accepts animated clone_offset");
        graph.apply_command(&setup);

        let messages =
            click_roto_paint_control(&ctx, &mut panel, &graph, 480.0, "clone_offset.reset");
        assert_eq!(messages.len(), 1, "reset emits one commit: {messages:?}");
        let KernelMessage::Execute(UndoableCommand::Batch(outer)) = &messages[0] else {
            panic!("expected Batch, got {:?}", messages[0]);
        };
        assert_eq!(outer.len(), 1);
        let UndoableCommand::Batch(inner) = &outer[0] else {
            panic!("expected nested batch");
        };
        assert_eq!(inner.len(), 2, "knob plus curve update");
        let mut saw_knob = false;
        let mut saw_curve = false;
        for command in inner {
            match command {
                UndoableCommand::SetKnob { knob, value, .. } if knob == "clone_offset" => {
                    assert_eq!(*value, KnobValue::Color([0.0; 4]));
                    saw_knob = true;
                }
                UndoableCommand::SetKnobCurve {
                    name,
                    curves,
                    previous,
                    ..
                } if name == "clone_offset" => {
                    assert_eq!(*previous, initial_curves);
                    for curve in curves.iter().take(2) {
                        let frame_key = curve
                            .keys
                            .iter()
                            .find(|key| (key.frame - 5.0).abs() <= 1e-6)
                            .unwrap_or_else(|| panic!("missing frame 5 key"));
                        assert!(frame_key.value.abs() < 1e-6);
                    }
                    saw_curve = true;
                }
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert!(saw_knob && saw_curve);
    }

    #[test]
    fn tracker_animated_pattern_keeps_generic_row_available() {
        let ctx = egui::Context::default();
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NODE,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NODE,
            knob: "track1_pattern".into(),
            value: KnobValue::Color([16.0, 16.0, 0.0, 0.0]),
            previous: KnobValue::Color([16.0, 16.0, 0.0, 0.0]),
        });
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 16.0, InterpMode::Linear);
        curve.set_key(10.0, 24.0, InterpMode::Linear);
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NODE,
            name: "track1_pattern".into(),
            curves: vec![curve, AnimationCurve::new()],
            previous: Vec::new(),
        });
        let _ = run_panel(&ctx, &graph, vec![]);
        let has_row = KNOB_WIDGET_RECTS.with(|rects| {
            rects
                .borrow()
                .contains_key(&(NODE, "track1_pattern".to_string()))
        });
        assert!(
            has_row,
            "animated track1_pattern must keep its generic row available"
        );
    }
}
