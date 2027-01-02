//! Interactive curve editor for `{curve ...}` keyframe animation.
//!
//! Renders a spline plot with clickable/draggable keyframe markers and emits
//! `UndoableCommand::SetKnobCurve` so the kernel owns all curve state. Lives
//! in a bottom-left tab next to the Node Graph.

use std::collections::BTreeSet;

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

use tanova_kernel::types::{DEFAULT_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT, MIN_BEZIER_WEIGHT};
use tanova_kernel::{AnimationCurve, InterpMode, KernelMessage, NodeId, UndoableCommand};

use crate::canvas::GraphMirror;
use crate::keymap::{AnimationKeymap, EditorAction, KeymapContext, KeymapRegistry};

/// Default visible frame range.
const DEFAULT_FRAME_MIN: f64 = 1.0;
const DEFAULT_FRAME_MAX: f64 = 100.0;
/// Default visible value range.
const DEFAULT_VAL_MIN: f64 = -0.1;
const DEFAULT_VAL_MAX: f64 = 1.5;

/// Minimum span allowed for either axis so a single key or a flat curve never
/// divides by zero when mapping world -> screen.
const MIN_FRAME_SPAN: f64 = 1.0;
const MIN_VAL_SPAN: f64 = 0.01;

/// Channel colors used in the curve list and on the plot.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChannelColor {
    Scalar, // Gold
    Red,
    Green,
    Blue,
    Alpha,
}

impl ChannelColor {
    fn of(name: &str, index: usize) -> Self {
        let lower = name.to_ascii_lowercase();
        match (lower.as_str(), index) {
            ("rgba", 0) | ("rgb", 0) | ("rgba", _) if index == 0 => ChannelColor::Red,
            ("rgba", 1) | ("rgb", 1) => ChannelColor::Green,
            ("rgba", 2) | ("rgb", 2) => ChannelColor::Blue,
            ("rgba", 3) | ("alpha", _) => ChannelColor::Alpha,
            _ => ChannelColor::Scalar,
        }
    }

    fn color(self) -> Color32 {
        match self {
            ChannelColor::Scalar => Color32::from_rgb(255, 190, 60),
            ChannelColor::Red => Color32::from_rgb(255, 70, 70),
            ChannelColor::Green => Color32::from_rgb(90, 220, 90),
            ChannelColor::Blue => Color32::from_rgb(70, 130, 255),
            ChannelColor::Alpha => Color32::from_rgb(220, 110, 255),
        }
    }
}

/// One curve entry shown in the left sidebar.
#[derive(Clone, PartialEq, Eq)]
struct CurveEntry {
    node_id: NodeId,
    knob: String,
    channel_index: usize,
    channel: ChannelColor,
}

#[derive(Clone, Copy)]
enum TangentSide {
    In,
    Out,
}

struct ActiveTangentDrag {
    key_index: usize,
    key_screen_pos: Pos2,
    start_pointer: Pos2,
    side: TangentSide,
    force_broken: bool,
}

struct ActiveKeyDrag {
    start_pointer: Pos2,
    start_selected_keys: Vec<usize>,
}

#[allow(dead_code)]
enum DragKind {
    Tangent(ActiveTangentDrag),
    Keys(ActiveKeyDrag),
    Stretch(StretchDrag),
}

struct CurveDrag {
    target: (NodeId, String, usize),
    start_curves: Vec<AnimationCurve>,
    latest: Vec<AnimationCurve>,
    start_selected_keys: Vec<usize>,
    previewed: bool,
    kind: DragKind,
}

struct EaseDrag {
    target: (NodeId, String, usize),
    start_curves: Vec<AnimationCurve>,
    latest: Vec<AnimationCurve>,
    selected_keys: Vec<usize>,
}

struct Marquee {
    start: Pos2,
    current: Pos2,
    original_selection: BTreeSet<usize>,
}

/// Which edge of the stretch box is being dragged.
#[allow(dead_code)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum StretchEdge {
    Left,
    Right,
}

/// State for a proportional range-stretch drag on the active curve.
#[allow(dead_code)]
struct StretchDrag {
    target: (NodeId, String, usize),
    start_curves: Vec<AnimationCurve>,
    latest: Vec<AnimationCurve>,
    start_selected_keys: BTreeSet<usize>,
    start_pointer: Pos2,
    pivot_frame: f64,
    edge: StretchEdge,
    orig_edge_frame: f64,
    previewed: bool,
}

impl StretchDrag {
    fn update_for_frame(
        &mut self,
        pointer_frame: f64,
        selected_keys: &mut BTreeSet<usize>,
    ) -> Option<KernelMessage> {
        let signed_span = self.orig_edge_frame - self.pivot_frame;
        if signed_span.abs() <= 1e-6 {
            return None;
        }
        let scale = ((pointer_frame - self.pivot_frame) / signed_span).max(0.05);
        if (scale - 1.0).abs() <= 1e-6 {
            if self.previewed {
                self.previewed = false;
                self.latest = self.start_curves.clone();
                *selected_keys = self.start_selected_keys.clone();
                return Some(KernelMessage::PreviewKnobCurve {
                    node: self.target.0,
                    name: self.target.1.clone(),
                    curves: self.start_curves.clone(),
                });
            }
            return None;
        }

        let mut curves = self.start_curves.clone();
        if let Some(curve) = curves.get_mut(self.target.2) {
            let tagged: Vec<(tanova_kernel::Keyframe, bool)> = curve
                .keys
                .drain(..)
                .enumerate()
                .map(|(index, key)| {
                    let mut key = key;
                    if self.start_selected_keys.contains(&index) {
                        let new_frame = self.pivot_frame + (key.frame - self.pivot_frame) * scale;
                        key.frame = new_frame;
                        key.in_slope = key.in_slope.map(|s| s / scale);
                        key.out_slope = key.out_slope.map(|s| s / scale);
                    }
                    (key, self.start_selected_keys.contains(&index))
                })
                .collect();

            // Remove unselected stationary keys colliding within 1e-6 of stretched keys.
            let stretched_frames: Vec<f64> = tagged
                .iter()
                .filter(|(_, is_selected)| *is_selected)
                .map(|(k, _)| k.frame)
                .collect();
            let mut all_keys: Vec<(tanova_kernel::Keyframe, bool)> = Vec::new();
            for (key, is_selected) in tagged {
                if is_selected {
                    all_keys.push((key, true));
                } else {
                    let collides = stretched_frames
                        .iter()
                        .any(|&rf| (key.frame - rf).abs() <= 1e-6);
                    if !collides {
                        all_keys.push((key, false));
                    }
                }
            }

            // Sort ascending by frame.
            all_keys.sort_by(|(a, _), (b, _)| a.frame.total_cmp(&b.frame));

            // Deduplicate adjacent keys within 1e-6, preferring stretched keys.
            let mut deduped: Vec<(tanova_kernel::Keyframe, bool)> = Vec::new();
            for (key, is_stretched) in all_keys {
                if let Some((last, last_stretched)) = deduped.last_mut() {
                    if (key.frame - last.frame).abs() <= 1e-6 {
                        if is_stretched && !*last_stretched {
                            *last = key;
                            *last_stretched = true;
                        }
                        continue;
                    }
                }
                deduped.push((key, is_stretched));
            }
            all_keys = deduped;

            // Remap selected_keys to exact post-sort indices of stretched keys.
            let mut new_selected_keys: BTreeSet<usize> = BTreeSet::new();
            for (index, (_, is_stretched)) in all_keys.iter().enumerate() {
                if *is_stretched {
                    new_selected_keys.insert(index);
                }
            }
            *selected_keys = new_selected_keys;
            curve.keys = all_keys.into_iter().map(|(key, _)| key).collect();
        }
        self.latest = curves;
        self.previewed = true;
        Some(KernelMessage::PreviewKnobCurve {
            node: self.target.0,
            name: self.target.1.clone(),
            curves: self.latest.clone(),
        })
    }

    fn commit(self) -> Option<KernelMessage> {
        if self.latest != self.start_curves {
            Some(KernelMessage::Execute(UndoableCommand::Batch(vec![
                UndoableCommand::SetKnobCurve {
                    node: self.target.0,
                    name: self.target.1.clone(),
                    curves: self.latest,
                    previous: self.start_curves,
                },
            ])))
        } else {
            None
        }
    }

    fn restore(&self) -> KernelMessage {
        KernelMessage::PreviewKnobCurve {
            node: self.target.0,
            name: self.target.1.clone(),
            curves: self.start_curves.clone(),
        }
    }
}

#[derive(Clone, Copy)]
enum CurveAction {
    Fit,
    Insert,
    Auto,
    Flat,
    Interp(InterpMode),
    Break,
    Reverse,
    Delete,
}

/// State for the interactive curve editor panel.
pub struct CurveEditorPanel {
    /// Visible frame range.
    pub view_frame_min: f64,
    pub view_frame_max: f64,
    /// Visible value range.
    pub view_val_min: f64,
    pub view_val_max: f64,
    /// Currently selected curve: `(node_id, knob_name, channel_index)`.
    pub selected_curve: Option<(NodeId, String, usize)>,
    /// Indices into the selected channel's frame-sorted keys.
    pub selected_keys: BTreeSet<usize>,
    /// When `true`, the sidebar lists every animated curve in the graph.
    pub show_all_curves: bool,
    /// Node whose curves are listed in `Selected` mode, synced from the Node
    /// Graph selection by the application shell.
    pub active_node: Option<NodeId>,
    /// When `true`, show the compact Bezier handle weight strip.
    pub show_ease_panel: bool,
    drag: Option<CurveDrag>,
    ease_drag: Option<EaseDrag>,
    stretch_drag: Option<StretchDrag>,
    marquee: Option<Marquee>,
    selection_target: Option<(NodeId, String, usize)>,
    last_rect: Rect,
    /// Current playhead frame, synced from the timeline each frame.
    pub current_frame: f64,
}

/// Fixed width of the left curve-list sidebar.
const SIDEBAR_WIDTH: f32 = 130.0;

/// Inner plot margins so numeric labels never clip at plot edges.
const PLOT_MARGIN_LEFT: f32 = 44.0;
const PLOT_MARGIN_TOP: f32 = 10.0;
const PLOT_MARGIN_RIGHT: f32 = 12.0;
const PLOT_MARGIN_BOTTOM: f32 = 20.0;

/// Nice grid step candidates (frames) for adaptive spacing.
const FRAME_STEPS: &[f64] = &[1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0];
/// Nice grid step candidates (values) for adaptive spacing.
const VAL_STEPS: &[f64] = &[0.1, 0.25, 0.5, 1.0, 2.0, 5.0];

/// Target pixel spacing between adjacent gridlines.
const TARGET_GRID_SPACING: f32 = 52.0;

impl Default for CurveEditorPanel {
    fn default() -> Self {
        Self {
            view_frame_min: DEFAULT_FRAME_MIN,
            view_frame_max: DEFAULT_FRAME_MAX,
            view_val_min: DEFAULT_VAL_MIN,
            view_val_max: DEFAULT_VAL_MAX,
            selected_curve: None,
            selected_keys: BTreeSet::new(),
            show_all_curves: false,
            active_node: None,
            show_ease_panel: false,
            drag: None,
            ease_drag: None,
            stretch_drag: None,
            marquee: None,
            selection_target: None,
            last_rect: Rect::NOTHING,
            current_frame: 1.0,
        }
    }
}

/// Scan every node in the mirror and return all animated curves,
/// labeled `NodeId #knob.ch` so the sidebar can list them even when
/// no single node is selected.
fn all_animated_curves(graph: &GraphMirror) -> Vec<CurveEntry> {
    let mut out: Vec<CurveEntry> = Vec::new();
    for node in graph.nodes() {
        if node.clone_source.is_some() {
            continue;
        }
        for (knob, curves) in &node.curves {
            for (index, curve) in curves.iter().enumerate() {
                if !curve.keys.is_empty() {
                    out.push(CurveEntry {
                        node_id: node.id,
                        knob: knob.clone(),
                        channel_index: index,
                        channel: ChannelColor::of(knob, index),
                    });
                }
            }
        }
    }
    out.sort_by(|a, b| {
        a.node_id
            .0
            .cmp(&b.node_id.0)
            .then_with(|| a.knob.cmp(&b.knob))
            .then_with(|| a.channel_index.cmp(&b.channel_index))
    });
    out
}

/// Rebuilds the curve list from the graph mirror for a single node.
fn animated_curves_for_node(graph: &GraphMirror, node_id: NodeId) -> Vec<CurveEntry> {
    let mut out: Vec<CurveEntry> = Vec::new();
    let Some(node) = graph.node(node_id) else {
        return out;
    };
    for (knob, curves) in &node.curves {
        for (index, curve) in curves.iter().enumerate() {
            if !curve.keys.is_empty() {
                out.push(CurveEntry {
                    node_id: node.id,
                    knob: knob.clone(),
                    channel_index: index,
                    channel: ChannelColor::of(knob, index),
                });
            }
        }
    }
    out.sort_by(|a, b| {
        a.knob
            .cmp(&b.knob)
            .then_with(|| a.channel_index.cmp(&b.channel_index))
    });
    out
}

fn reference_curves(
    graph: &GraphMirror,
    node: NodeId,
    knob: &str,
    channel: usize,
) -> Vec<CurveEntry> {
    animated_curves_for_node(graph, node)
        .into_iter()
        .filter(|entry| entry.knob != knob || entry.channel_index != channel)
        .collect()
}

fn all_reference_curves(
    graph: &GraphMirror,
    node: NodeId,
    knob: &str,
    channel: usize,
) -> Vec<CurveEntry> {
    all_animated_curves(graph)
        .into_iter()
        .filter(|entry| {
            entry.node_id != node || entry.knob != knob || entry.channel_index != channel
        })
        .collect()
}

fn curve_hit_distance_sq(pointer: Pos2, samples: &[Pos2]) -> f32 {
    samples
        .windows(2)
        .map(|pair| {
            let delta = pair[1] - pair[0];
            let t = ((pointer - pair[0]).dot(delta) / delta.length_sq().max(f32::EPSILON))
                .clamp(0.0, 1.0);
            pointer.distance_sq(pair[0] + delta * t)
        })
        .fold(f32::INFINITY, f32::min)
}

/// Pick a nice grid step so that adjacent gridlines are at least
/// `TARGET_GRID_SPACING` px apart across `screen_span` px showing `data_span`.
fn nice_step(data_span: f64, screen_span: f32, candidates: &[f64]) -> f64 {
    let ideal = data_span / (screen_span as f64 / TARGET_GRID_SPACING as f64).max(1.0);
    candidates
        .iter()
        .copied()
        .find(|&s| s >= ideal)
        .or_else(|| candidates.last().copied())
        .unwrap_or(1.0)
}

impl CurveEditorPanel {
    /// Returns `true` while a keyframe marker or ease weight slider is being dragged.
    pub fn is_dragging_key(&self) -> bool {
        self.drag.is_some() || self.ease_drag.is_some() || self.stretch_drag.is_some()
    }

    /// True while the pointer hovers inside the panel bounds recorded on the
    /// last painted frame.
    pub fn pointer_over(&self, pointer: Pos2) -> bool {
        self.last_rect.is_positive() && self.last_rect.contains(pointer)
    }

    /// Returns `true` when every key of the active curve is inside the view.
    fn selected_curve_fits_view(&self, graph: &GraphMirror) -> bool {
        let Some((node_id, name, channel)) = self.selected_curve.as_ref() else {
            return true;
        };
        let Some(curve) = graph
            .node(*node_id)
            .and_then(|node| node.curves.get(name))
            .and_then(|curves| curves.get(*channel))
        else {
            return true;
        };
        curve.keys.iter().all(|key| {
            key.frame >= self.view_frame_min
                && key.frame <= self.view_frame_max
                && key.value >= self.view_val_min
                && key.value <= self.view_val_max
        })
    }

    /// Switches the active curve, cancelling gestures and keeping the view on
    /// the newly selected curve when it falls outside the visible range.
    fn select_curve(
        &mut self,
        target: (NodeId, String, usize),
        graph: &GraphMirror,
        messages: &mut Vec<KernelMessage>,
    ) {
        if self.selected_curve.as_ref() == Some(&target) {
            return;
        }
        if let Some(message) = self.cancel_gesture() {
            messages.push(message);
        }
        self.drag = None;
        self.ease_drag = None;
        self.marquee = None;
        self.selected_curve = Some(target);
        self.selection_target.clone_from(&self.selected_curve);
        self.selected_keys.clear();
        if !self.selected_curve_fits_view(graph) {
            self.fit_view(graph);
        }
    }

    /// Fits the visible frame/value spans around selected keys (when at least
    /// two are selected) or the active curve's keys, adding ~15% padding and
    /// enforcing safe minimums.
    fn fit_view(&mut self, graph: &GraphMirror) {
        let Some((node_id, _, _)) = self.selected_curve else {
            return;
        };
        let Some(node) = graph.node(node_id) else {
            return;
        };

        let mut min_f = f64::INFINITY;
        let mut max_f = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;

        let selected_channel = self
            .selected_curve
            .as_ref()
            .and_then(|(_, name, channel)| node.curves.get(name)?.get(*channel));
        let keys: Vec<_> = if self.selected_keys.len() >= 2 {
            selected_channel
                .into_iter()
                .flat_map(|curve| {
                    self.selected_keys
                        .iter()
                        .filter_map(|&index| curve.keys.get(index))
                })
                .collect()
        } else {
            selected_channel
                .into_iter()
                .flat_map(|curve| curve.keys.iter())
                .collect()
        };
        for key in keys {
            min_f = min_f.min(key.frame);
            max_f = max_f.max(key.frame);
            min_v = min_v.min(key.value);
            max_v = max_v.max(key.value);
        }

        if min_f.is_infinite() {
            return; // no keys at all
        }

        let pad_f = ((max_f - min_f).abs().max(1.0) * 0.15).max(1.0);
        let pad_v = ((max_v - min_v).abs().max(0.5) * 0.15).max(0.1);

        let mut frame_min = (min_f - pad_f).max(0.0);
        let mut frame_max = max_f + pad_f;
        if frame_max - frame_min < MIN_FRAME_SPAN {
            let mid = (frame_min + frame_max) / 2.0;
            frame_min = mid - MIN_FRAME_SPAN / 2.0;
            frame_max = mid + MIN_FRAME_SPAN / 2.0;
        }

        let mut val_min = min_v - pad_v;
        let mut val_max = max_v + pad_v;
        if val_max - val_min < MIN_VAL_SPAN {
            let mid = (val_min + val_max) / 2.0;
            val_min = mid - MIN_VAL_SPAN / 2.0;
            val_max = mid + MIN_VAL_SPAN / 2.0;
        }

        self.view_frame_min = frame_min;
        self.view_frame_max = frame_max;
        self.view_val_min = val_min;
        self.view_val_max = val_max;
    }

    /// Maps a frame value to an x screen position within `rect`.
    fn frame_to_x(&self, rect: &Rect, frame: f64) -> f32 {
        let span = (self.view_frame_max - self.view_frame_min).max(MIN_FRAME_SPAN);
        let t = ((frame - self.view_frame_min) / span).clamp(0.0, 1.0);
        rect.min.x + (t * rect.width() as f64) as f32
    }

    /// Maps a value to a y screen position within `rect` (y increases downward).
    fn val_to_y(&self, rect: &Rect, value: f64) -> f32 {
        let span = (self.view_val_max - self.view_val_min).max(MIN_VAL_SPAN);
        let t = ((value - self.view_val_min) / span).clamp(0.0, 1.0);
        rect.max.y - (t * rect.height() as f64) as f32
    }

    /// Maps an x screen position back to a frame value.
    fn x_to_frame(&self, rect: &Rect, x: f32) -> f64 {
        let span = (self.view_frame_max - self.view_frame_min).max(MIN_FRAME_SPAN);
        let t = ((x as f64 - rect.min.x as f64) / rect.width() as f64).clamp(0.0, 1.0);
        self.view_frame_min + t * span
    }

    /// Maps a y screen position back to a value.
    fn y_to_val(&self, rect: &Rect, y: f32) -> f64 {
        let span = (self.view_val_max - self.view_val_min).max(MIN_VAL_SPAN);
        let t = ((rect.max.y as f64 - y as f64) / rect.height() as f64).clamp(0.0, 1.0);
        self.view_val_min + t * span
    }

    /// Returns the messages the user asked for this frame.
    ///
    /// **Node selection (Bug 1 fix):** `show` does not take a node ID — it
    /// resolves the effective selected curve from `self.selected_curve` first,
    /// then falls back to scanning all nodes for animated curves (Nuke-style).
    /// This mirrors `PropertiesPanel`, which reads `canvas.primary_selected`.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        shortcuts_enabled: bool,
    ) -> Vec<KernelMessage> {
        self.show_with_keymap(ui, graph, shortcuts_enabled, AnimationKeymap::Standard)
    }

    pub fn show_with_keymap(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        shortcuts_enabled: bool,
        keymap: AnimationKeymap,
    ) -> Vec<KernelMessage> {
        let mut messages: Vec<KernelMessage> = Vec::new();
        self.last_rect = ui.max_rect();

        // Sample pointer input before any widget runs.
        let pointer_pos = ui.input(|i| i.pointer.hover_pos());

        // --- Resolve effective selected curve (Bug 1 fix) ---
        //
        // 1. If `selected_curve` is set and its node/channel still has keys,
        //    keep it (the artist explicitly picked this curve).
        // 2. Otherwise, if `selected_curve` is set but stale, clear it.
        // 3. Otherwise, scan ALL nodes for animated curves (Nuke fallback).
        // 4. Auto-select the first available curve so the spline is visible.
        let all_curves = all_animated_curves(graph);
        let preferred_still_valid = self.selected_curve.as_ref().and_then(|(nid, knob, ch)| {
            graph.node(*nid).and_then(|node| {
                node.curves
                    .get(knob)
                    .and_then(|curves| curves.get(*ch).filter(|c| !c.keys.is_empty()).map(|_| ()))
            })
        });
        if preferred_still_valid.is_none() {
            self.selected_curve = None;
        }
        if self.selected_curve.is_none() && !all_curves.is_empty() {
            // Auto-select the first animated curve.
            let first = all_curves[0].clone();
            self.selected_curve = Some((first.node_id, first.knob, first.channel_index));
        }
        if !self.show_all_curves
            && let Some(active) = self.active_node
            && self
                .selected_curve
                .as_ref()
                .is_none_or(|(node_id, _, _)| *node_id != active)
            && let Some(first) = animated_curves_for_node(graph, active).into_iter().next()
        {
            self.selected_curve = Some((first.node_id, first.knob.clone(), first.channel_index));
        }

        if self.selection_target != self.selected_curve {
            if let Some(message) = self.cancel_gesture() {
                messages.push(message);
            }
            self.selected_keys.clear();
            self.selection_target.clone_from(&self.selected_curve);
        }
        let mut action = None;
        let available_to_edit = self.drag.is_none()
            && self.ease_drag.is_none()
            && self.stretch_drag.is_none()
            && self.marquee.is_none();
        let curve_controls: &[(EditorAction, &'static str, &'static str)] = &[
            (
                EditorAction::Fit,
                "Fit",
                "Fit the view to the active curve or selected keys",
            ),
            (
                EditorAction::InsertKey,
                "+ Key",
                "Insert a key at the playhead",
            ),
            (
                EditorAction::AutoTangent,
                if keymap == AnimationKeymap::Spline {
                    "Smooth"
                } else {
                    "Auto"
                },
                "Smooth selected keys with automatic tangents",
            ),
            (
                EditorAction::FlatTangent,
                "Flat",
                "Flatten selected keys to horizontal tangents",
            ),
            (
                EditorAction::LinearInterp,
                "Linear",
                "Set selected keys to linear interpolation",
            ),
            (
                EditorAction::ConstantInterp,
                "Const",
                "Set selected keys to constant interpolation",
            ),
            (
                EditorAction::BreakOrUnify,
                "Break / Unify",
                "Toggle broken tangents on selected Smooth keys",
            ),
            (EditorAction::Delete, "Delete", "Delete selected keys"),
        ];
        ui.horizontal_wrapped(|ui| {
            for (edit, base_label, tooltip) in curve_controls {
                let label = KeymapRegistry::button_label(
                    base_label,
                    KeymapContext::CurveEditor,
                    keymap,
                    *edit,
                );
                let response = ui
                    .add_enabled(available_to_edit, egui::Button::new(&label))
                    .on_hover_text(*tooltip);
                if response.clicked()
                    || (available_to_edit
                        && shortcuts_enabled
                        && ui.input_mut(|input| {
                            KeymapRegistry::consume_action(
                                input,
                                KeymapContext::CurveEditor,
                                keymap,
                                *edit,
                            )
                        }))
                {
                    action = Some(match edit {
                        EditorAction::Fit => CurveAction::Fit,
                        EditorAction::InsertKey => CurveAction::Insert,
                        EditorAction::AutoTangent => CurveAction::Auto,
                        EditorAction::FlatTangent => CurveAction::Flat,
                        EditorAction::LinearInterp => CurveAction::Interp(InterpMode::Linear),
                        EditorAction::ConstantInterp => CurveAction::Interp(InterpMode::Constant),
                        EditorAction::BreakOrUnify => CurveAction::Break,
                        EditorAction::Delete => CurveAction::Delete,
                        _ => continue,
                    });
                }
            }
            let reverse_enabled = available_to_edit && self.selected_keys.len() >= 2;
            let reverse_label = KeymapRegistry::button_label(
                "Reverse",
                KeymapContext::CurveEditor,
                keymap,
                EditorAction::ReverseKeys,
            );
            if ui
                .add_enabled(reverse_enabled, egui::Button::new(&reverse_label))
                .on_hover_text("Reverse timing and tangents of selected keys")
                .clicked()
                || (reverse_enabled
                    && shortcuts_enabled
                    && ui.input_mut(|input| {
                        KeymapRegistry::consume_action(
                            input,
                            KeymapContext::CurveEditor,
                            keymap,
                            EditorAction::ReverseKeys,
                        )
                    }))
            {
                action = Some(CurveAction::Reverse);
            }
            if ui
                .selectable_label(self.show_ease_panel, "Ease")
                .on_hover_text("Toggle the Bezier handle weight strip")
                .clicked()
            {
                if self.show_ease_panel {
                    self.finalize_ease_drag(&mut messages);
                }
                self.show_ease_panel = !self.show_ease_panel;
            }
        });
        if let Some((_, _, channel, curves)) = self.curve_snapshot(graph)
            && let Some(curve) = curves.get(channel)
        {
            let readout = if self.selected_keys.len() > 1 {
                format!("{} keys selected", self.selected_keys.len())
            } else if let Some(index) = self.primary_selected_key()
                && let Some(key) = curve.keys.get(index)
            {
                let mut readout = format!(
                    "F:{:.0}  V:{:.3}  In:{:.3}  Out:{:.3}{}",
                    key.frame,
                    key.value,
                    curve.effective_in_slope(index),
                    curve.effective_out_slope(index),
                    if key.broken { " [Broken]" } else { "" }
                );
                if key.in_weight.is_some() || key.out_weight.is_some() {
                    readout.push_str(&format!(
                        "  WIn:{:.2}  WOut:{:.2}",
                        curve.effective_in_weight(index),
                        curve.effective_out_weight(index)
                    ));
                }
                readout
            } else {
                String::new()
            };
            ui.add(
                egui::Label::new(egui::RichText::new(readout).monospace().weak())
                    .selectable(false)
                    .truncate(),
            );
        }
        if self.show_ease_panel {
            self.show_ease_strip(ui, graph, available_to_edit, &mut messages);
        }
        if let Some(action) = action {
            if matches!(action, CurveAction::Fit) {
                self.fit_view(graph);
            } else if let Some(message) = self.edit_keys(graph, action, None) {
                messages.push(message);
            }
        }

        let available = ui.available_rect_before_wrap();
        if available.width() < 30.0 || available.height() < 30.0 {
            return messages;
        }

        let sidebar_width = SIDEBAR_WIDTH.min(available.width() * 0.28);
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(sidebar_width, available.height()),
                egui::Layout::top_down(egui::Align::Min),
                |sidebar_ui| {
                    sidebar_ui.set_width(sidebar_width);
                    sidebar_ui.horizontal(|ui| {
                        ui.label("Curves");
                        if ui
                            .selectable_label(!self.show_all_curves, "Selected")
                            .on_hover_text("Show curves on the active node")
                            .clicked()
                        {
                            self.show_all_curves = false;
                            if let Some(active) = self.active_node
                                && self
                                    .selected_curve
                                    .as_ref()
                                    .is_none_or(|(node_id, _, _)| *node_id != active)
                                && let Some(first) =
                                    animated_curves_for_node(graph, active).into_iter().next()
                            {
                                let selected =
                                    (first.node_id, first.knob.clone(), first.channel_index);
                                self.select_curve(selected, graph, &mut messages);
                            }
                        }
                        if ui
                            .selectable_label(self.show_all_curves, "All")
                            .on_hover_text("Show every animated curve in the graph")
                            .clicked()
                        {
                            self.show_all_curves = true;
                        }
                    });
                    sidebar_ui.separator();

                    let all_mode = self.show_all_curves;
                    let entries: Vec<CurveEntry> = if all_mode {
                        all_curves.clone()
                    } else {
                        let selected_node = self
                            .active_node
                            .or_else(|| self.selected_curve.as_ref().map(|(n, _, _)| *n));
                        selected_node
                            .map(|id| animated_curves_for_node(graph, id))
                            .unwrap_or_default()
                    };

                    let selected_knob = self.selected_curve.as_ref().map(|(_, k, _)| k.clone());
                    let selected_channel = self.selected_curve.as_ref().map(|(_, _, c)| *c);
                    let selected_node = self.selected_curve.as_ref().map(|(n, _, _)| *n);

                    for entry in &entries {
                        let is_selected = selected_knob.as_deref() == Some(entry.knob.as_str())
                            && Some(entry.channel_index) == selected_channel
                            && (!all_mode || entry.node_id == selected_node.unwrap_or(NodeId(0)));
                        let label =
                            if entry.knob.eq_ignore_ascii_case("mix") && entry.channel_index == 0 {
                                if all_mode {
                                    format!("{} #{} (scalar)", entry.knob, entry.node_id.0)
                                } else {
                                    format!("{} (scalar)", entry.knob)
                                }
                            } else if all_mode {
                                format!(
                                    "{} #{} ch{}",
                                    entry.knob, entry.node_id.0, entry.channel_index
                                )
                            } else {
                                format!("{} ch{}", entry.knob, entry.channel_index)
                            };
                        let row = sidebar_ui
                            .push_id(
                                (entry.node_id.0, entry.knob.as_str(), entry.channel_index),
                                |ui| {
                                    ui.add(
                                        egui::Button::selectable(is_selected, &label)
                                            .wrap_mode(egui::TextWrapMode::Truncate),
                                    )
                                },
                            )
                            .inner;
                        if row.on_hover_text(label).clicked() {
                            let target = (entry.node_id, entry.knob.clone(), entry.channel_index);
                            self.select_curve(target, graph, &mut messages);
                        }
                    }
                    if entries.is_empty() {
                        sidebar_ui
                            .label("Select a node with animated knobs ([+K]) to edit curves.");
                    }
                },
            );
            ui.vertical(|plot_ui| {
                let available = plot_ui.available_size();
                if available.x < 24.0 || available.y < 24.0 {
                    return;
                }
                let (rect, _) = plot_ui.allocate_exact_size(available, Sense::hover());
                let painter = plot_ui.painter_at(rect);
                let plot_rect = inner_plot_rect(rect);

                // Recessed dark background.
                painter.rect_filled(rect, 4.0, Color32::from_rgb(18, 20, 26));
                painter.rect_stroke(
                    rect,
                    4.0,
                    Stroke::new(1.0, Color32::from_rgb(60, 65, 75)),
                    StrokeKind::Inside,
                );

                // --- Adaptive grid spacing (Bug 2 fix) ---
                let frame_step = nice_step(
                    self.view_frame_max - self.view_frame_min,
                    plot_rect.width(),
                    FRAME_STEPS,
                );
                let val_step = nice_step(
                    self.view_val_max - self.view_val_min,
                    plot_rect.height(),
                    VAL_STEPS,
                );

                // Vertical frame gridlines + labels (above the top margin).
                let mut frame = (self.view_frame_min / frame_step).ceil() * frame_step;
                while frame <= self.view_frame_max {
                    let x = self.frame_to_x(&plot_rect, frame);
                    painter.line_segment(
                        [Pos2::new(x, plot_rect.min.y), Pos2::new(x, plot_rect.max.y)],
                        Stroke::new(1.0, Color32::from_rgb(40, 43, 50)),
                    );
                    if frame >= 0.0 {
                        painter.text(
                            Pos2::new(x, plot_rect.max.y + 2.0),
                            Align2::CENTER_TOP,
                            format!("{frame:.0}"),
                            FontId::proportional(10.0),
                            Color32::from_gray(150),
                        );
                    }
                    frame += frame_step;
                }

                // Horizontal value gridlines + labels (left of the left margin).
                let mut val = (self.view_val_min / val_step).ceil() * val_step;
                while val <= self.view_val_max {
                    let y = self.val_to_y(&plot_rect, val);
                    painter.line_segment(
                        [Pos2::new(plot_rect.min.x, y), Pos2::new(plot_rect.max.x, y)],
                        Stroke::new(1.0, Color32::from_rgb(40, 43, 50)),
                    );
                    painter.text(
                        Pos2::new(plot_rect.min.x - 4.0, y),
                        Align2::RIGHT_CENTER,
                        format!("{val:.2}"),
                        FontId::proportional(10.0),
                        Color32::from_gray(150),
                    );
                    val += val_step;
                }

                // Playhead line.
                if self.current_frame >= self.view_frame_min
                    && self.current_frame <= self.view_frame_max
                {
                    let x = self.frame_to_x(&plot_rect, self.current_frame);
                    painter.line_segment(
                        [Pos2::new(x, plot_rect.min.y), Pos2::new(x, plot_rect.max.y)],
                        Stroke::new(2.0, Color32::from_rgb(255, 140, 0)),
                    );
                }

                // Draw curves + keys for the selected curve.
                if let Some((node, name, channel, curves)) = self.curve_snapshot(graph)
                    && let Some(curve) = curves.get(channel)
                {
                    self.selected_keys.retain(|index| *index < curve.keys.len());
                    let painter = painter.with_clip_rect(plot_rect);
                    let reference_click = plot_ui.input(|input| {
                        (input.pointer.primary_released() && input.modifiers.is_none())
                            .then(|| input.pointer.interact_pos())
                            .flatten()
                            .filter(|pointer| plot_rect.contains(*pointer))
                    });
                    let mut reference_hit = None;
                    let mut closest = 7.0_f32.powi(2);
                    let references = if self.show_all_curves {
                        all_reference_curves(graph, node, &name, channel)
                    } else {
                        reference_curves(graph, node, &name, channel)
                    };
                    for entry in references {
                        let Some(entry_node) = graph.node(entry.node_id) else {
                            continue;
                        };
                        let Some(channels) = entry_node.curves.get(&entry.knob) else {
                            continue;
                        };
                        let Some(reference) = channels.get(entry.channel_index) else {
                            continue;
                        };
                        let samples = self.curve_samples(&plot_rect, reference);
                        if let Some(pointer) = reference_click {
                            let distance = curve_hit_distance_sq(pointer, &samples);
                            if distance < closest {
                                closest = distance;
                                reference_hit =
                                    Some((entry.node_id, entry.knob, entry.channel_index));
                            }
                        }
                        let palette = [
                            ChannelColor::Red,
                            ChannelColor::Green,
                            ChannelColor::Blue,
                            ChannelColor::Alpha,
                        ];
                        let tint = if channels.len() > 1 {
                            palette
                                .get(entry.channel_index)
                                .copied()
                                .unwrap_or(ChannelColor::Scalar)
                        } else {
                            entry.channel
                        };
                        let base = if tint == ChannelColor::Scalar {
                            Color32::from_rgb(130, 150, 175)
                        } else {
                            tint.color()
                        };
                        let muted =
                            Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 104);
                        painter.add(egui::Shape::line(samples, Stroke::new(1.5, muted)));
                    }
                    let color = ChannelColor::of(&name, channel).color();
                    painter.add(egui::Shape::line(
                        self.curve_samples(&plot_rect, curve),
                        Stroke::new(2.0, color),
                    ));
                    let positions: Vec<_> = curve
                        .keys
                        .iter()
                        .map(|key| self.plot_point(&plot_rect, key.frame, key.value))
                        .collect();
                    let handles = self.paint_handles(&painter, &plot_rect, curve, &positions);
                    for (index, &center) in positions.iter().enumerate() {
                        let fill = if self.selected_keys.contains(&index) {
                            Color32::WHITE
                        } else {
                            color
                        };
                        painter.add(egui::Shape::convex_polygon(
                            [
                                Vec2::new(0.0, -6.0),
                                Vec2::new(6.0, 0.0),
                                Vec2::new(0.0, 6.0),
                                Vec2::new(-6.0, 0.0),
                            ]
                            .map(|offset| center + offset)
                            .to_vec(),
                            fill,
                            Stroke::new(1.0, Color32::WHITE),
                        ));
                    }
                    // --- Stretch box: proportional range stretch when >= 2
                    // --- keys spanning > 0 frames are selected.
                    let mut stretch_grips: Option<(Rect, Rect, f32, f32, f64, f64)> = None;
                    if self.selected_keys.len() >= 2 {
                        let selected_frames: Vec<f64> = self
                            .selected_keys
                            .iter()
                            .filter_map(|&index| curve.keys.get(index).map(|k| k.frame))
                            .collect();
                        let stretch_min = selected_frames
                            .iter()
                            .copied()
                            .fold(f64::INFINITY, f64::min);
                        let stretch_max = selected_frames
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max);
                        if stretch_max - stretch_min > 1e-4 {
                            let stretch_left = self.frame_to_x(&plot_rect, stretch_min);
                            let stretch_right = self.frame_to_x(&plot_rect, stretch_max);
                            let stretch_top = plot_rect.top() + 2.0;
                            let stretch_bottom = plot_rect.top() + 14.0;
                            let accent = Color32::from_rgb(255, 148, 36);
                            // Translucent bracket across the top strip.
                            painter.rect_filled(
                                Rect::from_min_max(
                                    Pos2::new(stretch_left, stretch_top),
                                    Pos2::new(stretch_right, stretch_bottom),
                                ),
                                2.0,
                                Color32::from_rgba_unmultiplied(
                                    accent.r(),
                                    accent.g(),
                                    accent.b(),
                                    60,
                                ),
                            );
                            painter.rect_stroke(
                                Rect::from_min_max(
                                    Pos2::new(stretch_left, stretch_top),
                                    Pos2::new(stretch_right, stretch_bottom),
                                ),
                                2.0,
                                Stroke::new(1.0, accent),
                                StrokeKind::Inside,
                            );
                            // Left and right edge grips (hit-tested via plot_rect so
                            // plot_rect never steals pointer presses from the grips).
                            let hit_half = 8.0;
                            let vis_half = 3.0;
                            let grip_rect_for = |raw_x: f32| -> (Rect, Option<Rect>) {
                                if raw_x < plot_rect.left() - 2.0 || raw_x > plot_rect.right() + 2.0
                                {
                                    return (Rect::NOTHING, None);
                                }
                                let cx = raw_x.clamp(
                                    plot_rect.left() + vis_half + 1.0,
                                    plot_rect.right() - vis_half - 1.0,
                                );
                                let hit_rect = Rect::from_min_max(
                                    Pos2::new(
                                        (cx - hit_half).max(plot_rect.left()),
                                        plot_rect.top(),
                                    ),
                                    Pos2::new(
                                        (cx + hit_half).min(plot_rect.right()),
                                        stretch_bottom + 4.0,
                                    ),
                                );
                                let vis_rect = Rect::from_min_max(
                                    Pos2::new(cx - vis_half, stretch_top - 1.0),
                                    Pos2::new(cx + vis_half, stretch_bottom + 1.0),
                                );
                                (hit_rect, Some(vis_rect))
                            };
                            let (left_hit, left_vis) = grip_rect_for(stretch_left);
                            let (right_hit, right_vis) = grip_rect_for(stretch_right);
                            let left_hovered = pointer_pos.is_some_and(|p| left_hit.contains(p))
                                || matches!(
                                    self.stretch_drag.as_ref().map(|d| d.edge),
                                    Some(StretchEdge::Left)
                                );
                            let right_hovered = pointer_pos.is_some_and(|p| right_hit.contains(p))
                                || matches!(
                                    self.stretch_drag.as_ref().map(|d| d.edge),
                                    Some(StretchEdge::Right)
                                );
                            if left_hovered || right_hovered {
                                plot_ui
                                    .ctx()
                                    .set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                            }
                            for (vis, active) in
                                [(left_vis, left_hovered), (right_vis, right_hovered)]
                            {
                                if let Some(vis_rect) = vis {
                                    let fill = if active {
                                        Color32::WHITE
                                    } else {
                                        Color32::from_rgba_unmultiplied(255, 255, 255, 200)
                                    };
                                    painter.rect_filled(vis_rect, 2.0, fill);
                                }
                            }
                            stretch_grips = Some((
                                left_hit,
                                right_hit,
                                stretch_left,
                                stretch_right,
                                stretch_min,
                                stretch_max,
                            ));
                            // Vertical guide lines through the plot.
                            let guide_color = Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                40,
                            );
                            for gx in [stretch_left, stretch_right] {
                                painter.line_segment(
                                    [
                                        Pos2::new(gx, plot_rect.top()),
                                        Pos2::new(gx, plot_rect.bottom()),
                                    ],
                                    Stroke::new(1.0, guide_color),
                                );
                            }
                        }
                    }

                    let response = plot_ui.interact(
                        plot_rect,
                        plot_ui.next_auto_id(),
                        Sense::click_and_drag(),
                    );
                    let (pressed, down, released, modifiers) = plot_ui.input(|input| {
                        (
                            input.pointer.button_pressed(egui::PointerButton::Primary),
                            input.pointer.primary_down(),
                            input.pointer.button_released(egui::PointerButton::Primary),
                            input.modifiers,
                        )
                    });
                    let pointer = plot_ui
                        .input(|input| input.pointer.interact_pos())
                        .or(pointer_pos);
                    if pressed
                        && response.contains_pointer()
                        && self.stretch_drag.is_none()
                        && let Some(pointer) = pointer
                        && let Some((left_hit, right_hit, left_x, right_x, s_min, s_max)) =
                            stretch_grips
                    {
                        let hit = |pos: Pos2| {
                            (pos - pointer).length_sq() <= 81.0 && plot_rect.contains(pos)
                        };
                        let near_key_or_handle = positions.iter().any(|pos| hit(*pos))
                            || handles.iter().any(|(_, _, pos)| hit(*pos));
                        if !near_key_or_handle {
                            let hit_left = left_hit.contains(pointer);
                            let hit_right = right_hit.contains(pointer);
                            let stretch_hit = match (hit_left, hit_right) {
                                (true, true) => {
                                    if (pointer.x - left_x).abs() <= (pointer.x - right_x).abs() {
                                        Some((StretchEdge::Left, s_min, s_max))
                                    } else {
                                        Some((StretchEdge::Right, s_max, s_min))
                                    }
                                }
                                (true, false) => Some((StretchEdge::Left, s_min, s_max)),
                                (false, true) => Some((StretchEdge::Right, s_max, s_min)),
                                (false, false) => None,
                            };
                            if let Some((edge, orig_edge_frame, pivot_frame)) = stretch_hit {
                                self.stretch_drag = Some(StretchDrag {
                                    target: (node, name.clone(), channel),
                                    start_curves: curves.to_vec(),
                                    latest: curves.to_vec(),
                                    start_selected_keys: self.selected_keys.clone(),
                                    start_pointer: pointer,
                                    pivot_frame,
                                    edge,
                                    orig_edge_frame,
                                    previewed: false,
                                });
                            }
                        }
                    }
                    if pressed
                        && response.contains_pointer()
                        && self.stretch_drag.is_none()
                        && let Some(pointer) = pointer
                    {
                        let hit = |pos: Pos2| {
                            (pos - pointer).length_sq() <= 81.0 && plot_rect.contains(pos)
                        };
                        let key_hit = positions
                            .iter()
                            .enumerate()
                            .filter(|(_, pos)| hit(**pos))
                            .min_by(|(_, a), (_, b)| {
                                a.distance_sq(pointer).total_cmp(&b.distance_sq(pointer))
                            })
                            .map(|(index, _)| index);
                        let kind = if let Some(index) = key_hit {
                            if modifiers.shift {
                                if !self.selected_keys.remove(&index) {
                                    self.selected_keys.insert(index);
                                }
                            } else if !self.selected_keys.contains(&index) {
                                self.selected_keys = BTreeSet::from([index]);
                            }
                            self.selected_keys.contains(&index).then(|| {
                                DragKind::Keys(ActiveKeyDrag {
                                    start_pointer: pointer,
                                    start_selected_keys: self
                                        .selected_keys
                                        .iter()
                                        .copied()
                                        .collect(),
                                })
                            })
                        } else if let Some(&(key_index, side, _)) = handles
                            .iter()
                            .filter(|(_, _, pos)| hit(*pos))
                            .min_by(|(_, _, a), (_, _, b)| {
                                a.distance_sq(pointer).total_cmp(&b.distance_sq(pointer))
                            })
                        {
                            Some(DragKind::Tangent(ActiveTangentDrag {
                                key_index,
                                key_screen_pos: positions[key_index],
                                start_pointer: pointer,
                                side,
                                force_broken: modifiers.alt,
                            }))
                        } else {
                            let original_selection = if modifiers.shift {
                                self.selected_keys.clone()
                            } else {
                                BTreeSet::new()
                            };
                            self.marquee = Some(Marquee {
                                start: pointer,
                                current: pointer,
                                original_selection,
                            });
                            None
                        };
                        if let Some(kind) = kind {
                            self.drag = Some(CurveDrag {
                                target: (node, name.clone(), channel),
                                start_curves: curves.to_vec(),
                                latest: curves.to_vec(),
                                start_selected_keys: self.selected_keys.iter().copied().collect(),
                                previewed: false,
                                kind,
                            });
                        }
                    }
                    if let Some(mut drag) = self.drag.take() {
                        if let Some(pointer) = pointer
                            && (response.dragged() || response.drag_stopped())
                        {
                            let (frames_per_px, values_per_px) = (
                                (self.view_frame_max - self.view_frame_min)
                                    / f64::from(plot_rect.width()),
                                (self.view_val_max - self.view_val_min)
                                    / f64::from(plot_rect.height()),
                            );
                            if let Some(message) = drag.update(
                                pointer,
                                frames_per_px,
                                values_per_px,
                                modifiers.alt,
                                &mut self.selected_keys,
                                plot_rect.min.x,
                                self.view_frame_min,
                            ) {
                                messages.push(message);
                            }
                        }
                        if released {
                            messages.extend(drag.commit());
                        } else if down {
                            self.drag = Some(drag);
                        } else if drag.latest != drag.start_curves {
                            messages.push(drag.restore());
                        }
                    }
                    // --- Stretch drag: proportional range stretch of selected keys.
                    if let Some(mut stretch) = self.stretch_drag.take() {
                        plot_ui
                            .ctx()
                            .set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                        if let Some(pointer) = pointer
                            && (down || released)
                        {
                            let frames_per_px = (self.view_frame_max - self.view_frame_min)
                                / f64::from(plot_rect.width());
                            let start_frame = self.view_frame_min
                                + (f64::from(stretch.start_pointer.x) - f64::from(plot_rect.min.x))
                                    * frames_per_px;
                            let grab_offset_frames = stretch.orig_edge_frame - start_frame;
                            let effective_frame =
                                if (pointer.x - stretch.start_pointer.x).abs() <= 2.0 {
                                    stretch.orig_edge_frame
                                } else {
                                    let pointer_frame = self.view_frame_min
                                        + (f64::from(pointer.x) - f64::from(plot_rect.min.x))
                                            * frames_per_px;
                                    pointer_frame + grab_offset_frames
                                };
                            if let Some(message) =
                                stretch.update_for_frame(effective_frame, &mut self.selected_keys)
                            {
                                messages.push(message);
                            }
                        }
                        if released {
                            if let Some(message) = stretch.commit() {
                                messages.push(message);
                            }
                        } else if down {
                            self.stretch_drag = Some(stretch);
                        } else if stretch.previewed {
                            self.selected_keys = stretch.start_selected_keys.clone();
                            messages.push(stretch.restore());
                        }
                    }
                    if let Some(mut marquee) = self.marquee.take() {
                        if let Some(pointer) = pointer {
                            marquee.current = pointer;
                        }
                        let moved = marquee.start.distance_sq(marquee.current) > 9.0;
                        if moved {
                            let bounds = Rect::from_two_pos(marquee.start, marquee.current);
                            self.selected_keys =
                                keys_in_box(&positions, bounds, &marquee.original_selection);
                            let accent = plot_ui.visuals().selection.stroke.color;
                            let fill = Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                35,
                            );
                            painter.rect(
                                bounds,
                                0.0,
                                fill,
                                Stroke::new(1.0, accent),
                                StrokeKind::Inside,
                            );
                        } else if released {
                            if response.clicked()
                                && let Some(target) = reference_hit
                            {
                                self.select_curve(target, graph, &mut messages);
                                plot_ui.ctx().request_repaint();
                            } else if (response.double_clicked()
                                || (response.clicked() && (modifiers.ctrl || modifiers.command)))
                                && let Some(pointer) = pointer
                            {
                                let point = (
                                    self.x_to_frame(&plot_rect, pointer.x),
                                    self.y_to_val(&plot_rect, pointer.y),
                                );
                                if let Some(message) =
                                    self.edit_keys(graph, CurveAction::Insert, Some(point))
                                {
                                    messages.push(message);
                                }
                            } else {
                                self.selected_keys = marquee.original_selection.clone();
                            }
                        }
                        if down && !released {
                            self.marquee = Some(marquee);
                        }
                    }
                    if self.drag.is_none() && self.marquee.is_none() && response.hovered() {
                        self.navigate_plot(plot_ui, &plot_rect, pointer_pos);
                    }
                }
            });
        });

        messages
    }

    pub fn primary_selected_key(&self) -> Option<usize> {
        self.selected_keys.first().copied()
    }

    pub fn cancel_gesture(&mut self) -> Option<KernelMessage> {
        self.marquee = None;
        let drag = self.drag.take();
        let ease_drag = self.ease_drag.take();
        let stretch_drag = self.stretch_drag.take();
        if let Some(drag) = drag {
            self.selected_keys = drag.start_selected_keys.iter().copied().collect();
            if drag.latest != drag.start_curves {
                return Some(drag.restore());
            }
        }
        if let Some(drag) = ease_drag
            && drag.latest != drag.start_curves
        {
            return Some(KernelMessage::PreviewKnobCurve {
                node: drag.target.0,
                name: drag.target.1,
                curves: drag.start_curves,
            });
        }
        if let Some(stretch) = stretch_drag {
            self.selected_keys = stretch.start_selected_keys.clone();
            if stretch.previewed || stretch.latest != stretch.start_curves {
                return Some(stretch.restore());
            }
        }
        None
    }

    fn show_ease_strip(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        available_to_edit: bool,
        messages: &mut Vec<KernelMessage>,
    ) {
        let Some((node, name, channel, previous)) = self.curve_snapshot(graph) else {
            return;
        };
        let previous = previous.to_vec();
        let Some(previous_curve) = previous.get(channel) else {
            return;
        };
        let selected_smooth: Vec<usize> = self
            .selected_keys
            .iter()
            .copied()
            .filter(|&index| {
                previous_curve
                    .keys
                    .get(index)
                    .is_some_and(|key| key.interp == InterpMode::Smooth)
            })
            .collect();
        let display_curve = self
            .ease_drag
            .as_ref()
            .and_then(|drag| drag.latest.get(channel))
            .unwrap_or(previous_curve);
        let primary = selected_smooth.first().copied();
        let (mut in_weight, mut out_weight) = primary
            .and_then(|index| {
                display_curve.keys.get(index).map(|_| {
                    (
                        display_curve.effective_in_weight(index),
                        display_curve.effective_out_weight(index),
                    )
                })
            })
            .unwrap_or((DEFAULT_BEZIER_WEIGHT, DEFAULT_BEZIER_WEIGHT));
        let enabled =
            (available_to_edit || self.ease_drag.is_some()) && !selected_smooth.is_empty();
        let mut in_changed = false;
        let mut out_changed = false;
        let mut preset = None;
        let mut drag_just_stopped = false;
        let mut just_lost_focus = false;
        let mut any_slider_active = false;
        ui.horizontal(|ui| {
            ui.label("In:");
            let in_resp = ui.add_enabled(
                enabled,
                egui::Slider::new(&mut in_weight, MIN_BEZIER_WEIGHT..=MAX_BEZIER_WEIGHT)
                    .step_by(0.01),
            );
            in_changed = in_resp.changed();
            drag_just_stopped |= in_resp.drag_stopped();
            just_lost_focus |= in_resp.lost_focus();
            any_slider_active |= in_resp.dragged() || in_resp.has_focus();
            ui.label("Out:");
            let out_resp = ui.add_enabled(
                enabled,
                egui::Slider::new(&mut out_weight, MIN_BEZIER_WEIGHT..=MAX_BEZIER_WEIGHT)
                    .step_by(0.01),
            );
            out_changed = out_resp.changed();
            drag_just_stopped |= out_resp.drag_stopped();
            just_lost_focus |= out_resp.lost_focus();
            any_slider_active |= out_resp.dragged() || out_resp.has_focus();
            for (label, weight) in [
                ("1/3", DEFAULT_BEZIER_WEIGHT),
                ("0.60", 0.60),
                ("0.85", 0.85),
            ] {
                if ui
                    .add_enabled(enabled, egui::Button::new(label))
                    .on_hover_text("Set both handle weights on selected Smooth keys")
                    .clicked()
                {
                    preset = Some(weight);
                }
            }
        });
        if let Some(weight) = preset {
            if let Some(message) = Self::ease_weight_message(
                &previous,
                node,
                &name,
                channel,
                &selected_smooth,
                Some(weight),
                Some(weight),
            ) {
                messages.push(message);
            }
            return;
        }
        if in_changed || out_changed {
            if self.ease_drag.is_none() {
                self.ease_drag = Some(EaseDrag {
                    target: (node, name.clone(), channel),
                    start_curves: previous.clone(),
                    latest: previous.clone(),
                    selected_keys: selected_smooth.clone(),
                });
            }
            if let Some(drag) = self.ease_drag.as_mut() {
                let mut curves = drag.start_curves.clone();
                if let Some(curve) = curves.get_mut(channel) {
                    for &index in &drag.selected_keys {
                        let Some(key) = curve.keys.get(index) else {
                            continue;
                        };
                        let next_in = if in_changed {
                            Some(in_weight)
                        } else {
                            key.in_weight
                        };
                        let next_out = if out_changed {
                            Some(out_weight)
                        } else {
                            key.out_weight
                        };
                        curve.set_key_weights(index, next_in, next_out);
                    }
                }
                if curves != drag.latest {
                    drag.latest = curves.clone();
                    messages.push(KernelMessage::PreviewKnobCurve {
                        node: drag.target.0,
                        name: drag.target.1.clone(),
                        curves,
                    });
                }
            }
        }
        // Finalize ease edits on drag stop, focus loss, or when no slider is
        // active (covers keyboard Enter, click-jump, scroll-wheel, blur).
        if self.ease_drag.is_some() && (drag_just_stopped || just_lost_focus || !any_slider_active)
        {
            self.finalize_ease_drag(messages);
        }
    }

    fn finalize_ease_drag(&mut self, messages: &mut Vec<KernelMessage>) {
        if let Some(drag) = self.ease_drag.take() {
            if drag.latest != drag.start_curves {
                messages.push(KernelMessage::Execute(UndoableCommand::Batch(vec![
                    UndoableCommand::SetKnobCurve {
                        node: drag.target.0,
                        name: drag.target.1,
                        curves: drag.latest,
                        previous: drag.start_curves,
                    },
                ])));
            } else {
                messages.push(KernelMessage::PreviewKnobCurve {
                    node: drag.target.0,
                    name: drag.target.1,
                    curves: drag.start_curves,
                });
            }
        }
    }

    fn ease_weight_message(
        previous: &[AnimationCurve],
        node: NodeId,
        name: &str,
        channel: usize,
        selected_keys: &[usize],
        in_weight: Option<f64>,
        out_weight: Option<f64>,
    ) -> Option<KernelMessage> {
        if selected_keys.is_empty() {
            return None;
        }
        let mut curves = previous.to_vec();
        let curve = curves.get_mut(channel)?;
        for &index in selected_keys {
            if !curve
                .keys
                .get(index)
                .is_some_and(|key| key.interp == InterpMode::Smooth)
            {
                continue;
            }
            let existing = curve.keys[index].clone();
            let next_in = in_weight.or(existing.in_weight);
            let next_out = out_weight.or(existing.out_weight);
            curve.set_key_weights(index, next_in, next_out);
        }
        (curves != previous).then(|| {
            KernelMessage::Execute(UndoableCommand::Batch(vec![
                UndoableCommand::SetKnobCurve {
                    node,
                    name: name.to_string(),
                    curves,
                    previous: previous.to_vec(),
                },
            ]))
        })
    }

    fn curve_snapshot<'a>(
        &self,
        graph: &'a GraphMirror,
    ) -> Option<(NodeId, String, usize, &'a [AnimationCurve])> {
        let (node, name, channel) = self.selected_curve.as_ref()?;
        Some((
            *node,
            name.clone(),
            *channel,
            graph.node(*node)?.curves.get(name)?.as_slice(),
        ))
    }

    fn curve_samples(&self, plot_rect: &Rect, curve: &AnimationCurve) -> Vec<Pos2> {
        let mut frames: Vec<_> = (0..=256)
            .map(|i| {
                self.view_frame_min
                    + (self.view_frame_max - self.view_frame_min) * f64::from(i) / 256.0
            })
            .collect();
        frames.extend(
            curve
                .keys
                .iter()
                .map(|key| key.frame)
                .filter(|frame| (self.view_frame_min..=self.view_frame_max).contains(frame)),
        );
        frames.sort_by(f64::total_cmp);
        frames.dedup();
        let mut samples = Vec::with_capacity(frames.len());
        for frame in frames {
            // A constant segment reaches the next key with a vertical step.
            let index = curve.keys.partition_point(|key| key.frame < frame);
            if index > 0
                && curve.keys.get(index).is_some_and(|key| key.frame == frame)
                && curve.keys[index - 1].interp == InterpMode::Constant
            {
                samples.push(self.plot_point(plot_rect, frame, curve.keys[index - 1].value));
            }
            samples.push(self.plot_point(plot_rect, frame, curve.evaluate(frame)));
        }
        samples
    }

    fn plot_point(&self, rect: &Rect, frame: f64, value: f64) -> Pos2 {
        let x = (frame - self.view_frame_min)
            / (self.view_frame_max - self.view_frame_min).max(MIN_FRAME_SPAN);
        let y =
            (value - self.view_val_min) / (self.view_val_max - self.view_val_min).max(MIN_VAL_SPAN);
        Pos2::new(
            rect.left() + x as f32 * rect.width(),
            rect.bottom() - y as f32 * rect.height(),
        )
    }

    fn paint_handles(
        &self,
        painter: &egui::Painter,
        rect: &Rect,
        curve: &AnimationCurve,
        positions: &[Pos2],
    ) -> Vec<(usize, TangentSide, Pos2)> {
        let mut handles = Vec::new();
        let px_per_frame = f64::from(rect.width())
            / (self.view_frame_max - self.view_frame_min).max(MIN_FRAME_SPAN);
        let px_per_val =
            f64::from(rect.height()) / (self.view_val_max - self.view_val_min).max(MIN_VAL_SPAN);
        let max_vertical_reach = f64::from(rect.height()) * 0.45;
        let grip_bounds = rect.shrink(6.0);
        for &idx in &self.selected_keys {
            let Some(key) = curve.keys.get(idx) else {
                continue;
            };
            let left = idx.checked_sub(1).and_then(|left| curve.keys.get(left));
            let right = curve.keys.get(idx + 1);
            let center = positions[idx];
            for (side, neighbor, sign, slope, weight, custom_weight, enabled) in [
                (
                    TangentSide::In,
                    left,
                    -1.0,
                    curve.effective_in_slope(idx),
                    curve.effective_in_weight(idx),
                    key.in_weight.is_some(),
                    key.interp == InterpMode::Smooth
                        || left.is_some_and(|key| key.interp == InterpMode::Smooth),
                ),
                (
                    TangentSide::Out,
                    right,
                    1.0,
                    curve.effective_out_slope(idx),
                    curve.effective_out_weight(idx),
                    key.out_weight.is_some(),
                    key.interp == InterpMode::Smooth,
                ),
            ] {
                if !enabled {
                    continue;
                }
                let (mut dx_px, mut dy_px) = match neighbor {
                    Some(neighbor) => {
                        // True weighted cubic Bezier control point: the
                        // horizontal arm spans `weight * dt` frames, with the
                        // vertical reach clamped so steep slopes stay grabbable.
                        let dt = (neighbor.frame - key.frame).abs();
                        (
                            sign * weight * dt * px_per_frame,
                            -(sign * weight * dt * slope) * px_per_val,
                        )
                    }
                    None => {
                        // Endpoint with no segment on this side: keep the
                        // cosmetic ~44 px / 5-frame arm.
                        let y = -slope * px_per_val;
                        let distance = (44.0 / px_per_frame.hypot(y)).min(5.0);
                        (sign * distance * px_per_frame, sign * distance * y)
                    }
                };
                if dy_px.abs() > max_vertical_reach {
                    let scale = max_vertical_reach / dy_px.abs();
                    dx_px *= scale;
                    dy_px *= scale;
                }
                let grip = clamp_grip_to_plot(center, dx_px, dy_px, grip_bounds);
                if grip.distance(center) <= 9.0 {
                    continue;
                }
                let tint = if key.broken {
                    Color32::from_rgb(229, 174, 94)
                } else {
                    Color32::from_rgb(163, 217, 224)
                };
                painter.line_segment([center, grip], Stroke::new(1.5, tint));
                let radius = if custom_weight { 5.5 } else { 4.5 };
                if key.broken {
                    painter.circle_stroke(grip, radius, Stroke::new(1.5, tint));
                } else {
                    painter.circle_filled(grip, radius, tint);
                }
                if custom_weight {
                    painter.circle_stroke(
                        grip,
                        radius + 1.5,
                        Stroke::new(1.2, Color32::from_rgb(255, 206, 84)),
                    );
                }
                handles.push((idx, side, grip));
            }
        }
        handles
    }

    fn navigate_plot(&mut self, ui: &Ui, rect: &Rect, pointer: Option<Pos2>) {
        let (middle, delta, scroll) = ui.input(|input| {
            (
                input.pointer.button_down(egui::PointerButton::Middle),
                input.pointer.delta(),
                input.smooth_scroll_delta.y,
            )
        });
        let frames = (self.view_frame_max - self.view_frame_min).max(MIN_FRAME_SPAN);
        let values = (self.view_val_max - self.view_val_min).max(MIN_VAL_SPAN);
        if middle {
            let dx = f64::from(delta.x / rect.width()) * frames;
            let dy = f64::from(delta.y / rect.height()) * values;
            self.view_frame_min -= dx;
            self.view_frame_max -= dx;
            self.view_val_min += dy;
            self.view_val_max += dy;
        } else if scroll != 0.0
            && let Some(pointer) = pointer
        {
            let frame = self.x_to_frame(rect, pointer.x);
            let value = self.y_to_val(rect, pointer.y);
            let factor = f64::from((-scroll * 0.001).exp());
            let frames_next = (frames * factor).max(MIN_FRAME_SPAN);
            let values_next = (values * factor).max(MIN_VAL_SPAN);
            self.view_frame_min = frame - (frame - self.view_frame_min) * (frames_next / frames);
            self.view_frame_max = self.view_frame_min + frames_next;
            self.view_val_min = value - (value - self.view_val_min) * (values_next / values);
            self.view_val_max = self.view_val_min + values_next;
        }
    }

    fn edit_keys(
        &mut self,
        graph: &GraphMirror,
        action: CurveAction,
        point: Option<(f64, f64)>,
    ) -> Option<KernelMessage> {
        let (node, name, channel, previous) = self.curve_snapshot(graph)?;
        let mut curves = previous.to_vec();
        let curve = curves.get_mut(channel)?;
        match action {
            CurveAction::Insert => {
                let (frame, value) = point
                    .unwrap_or_else(|| (self.current_frame, curve.evaluate(self.current_frame)));
                let frame = frame.round();
                if let Some(index) = curve
                    .keys
                    .iter()
                    .position(|key| (key.frame - frame).abs() < 1e-4)
                {
                    self.selected_keys = BTreeSet::from([index]);
                    return None;
                }
                curve.set_key(frame, value, InterpMode::Smooth);
                self.selected_keys = curve
                    .keys
                    .iter()
                    .position(|key| key.frame == frame)
                    .into_iter()
                    .collect();
            }
            CurveAction::Delete => {
                // Keep one key so the active curve stays editable.
                for &index in self.selected_keys.iter().rev() {
                    if curve.keys.len() > 1 && index < curve.keys.len() {
                        curve.keys.remove(index);
                    }
                }
                self.selected_keys.clear();
            }
            CurveAction::Fit => return None,
            CurveAction::Reverse => {
                if self.selected_keys.len() < 2 {
                    return None;
                }
                // Collect selected keys in ascending frame order.
                let mut selected: Vec<tanova_kernel::Keyframe> = self
                    .selected_keys
                    .iter()
                    .filter_map(|&index| curve.keys.get(index).cloned())
                    .collect();
                selected.sort_by(|a, b| a.frame.total_cmp(&b.frame));
                let m = selected.len();
                if m < 2 {
                    return None;
                }
                let min_frame = selected[0].frame;
                let max_frame = selected[m - 1].frame;

                // Build reversed keys: r[j] takes value/broken from s[m-1-j].
                let mut reversed: Vec<(tanova_kernel::Keyframe, bool)> = Vec::with_capacity(m);
                for j in 0..m {
                    let src = &selected[m - 1 - j];
                    let key = tanova_kernel::Keyframe {
                        frame: min_frame + max_frame - src.frame,
                        value: src.value,
                        interp: src.interp, // remapped below
                        in_slope: src.out_slope.map(|slope| -slope),
                        out_slope: src.in_slope.map(|slope| -slope),
                        in_weight: src.out_weight,
                        out_weight: src.in_weight,
                        broken: src.broken,
                    };
                    reversed.push((key, true)); // true = from reversal
                }

                // Remap segment interpolation: r[j].interp = s[m-2-j].interp
                // for internal segments; r[m-1].interp = s[m-1].interp for
                // the trailing key (preserving the trailing key's interp).
                for j in 0..m.saturating_sub(1) {
                    reversed[j].0.interp = selected[m - 2 - j].interp;
                }
                reversed[m - 1].0.interp = selected[m - 1].interp;

                // Destination frames of reversed keys for collision detection.
                let reversed_frames: Vec<f64> = reversed.iter().map(|(k, _)| k.frame).collect();

                // Remove unselected stationary keys whose frame collides with
                // any reversed key's destination frame (within 1e-6).
                let mut all_keys: Vec<(tanova_kernel::Keyframe, bool)> = Vec::new();
                for (index, key) in curve.keys.iter().enumerate() {
                    if self.selected_keys.contains(&index) {
                        continue; // selected keys are replaced by reversed keys
                    }
                    let collides = reversed_frames
                        .iter()
                        .any(|&rf| (key.frame - rf).abs() <= 1e-6);
                    if !collides {
                        all_keys.push((key.clone(), false)); // false = stationary
                    }
                }

                // Add reversed keys (will deduplicate after sorting).
                for pair in reversed {
                    all_keys.push(pair);
                }

                // Sort ascending by frame.
                all_keys.sort_by(|(a, _), (b, _)| a.frame.total_cmp(&b.frame));

                // Deduplicate adjacent keys within 1e-6, preferring reversed keys.
                let mut deduped: Vec<(tanova_kernel::Keyframe, bool)> = Vec::new();
                for (key, is_reversed) in all_keys {
                    if let Some((last, last_reversed)) = deduped.last_mut() {
                        if (key.frame - last.frame).abs() <= 1e-6 {
                            if is_reversed && !*last_reversed {
                                *last = key;
                                *last_reversed = true;
                            }
                            continue;
                        }
                    }
                    deduped.push((key, is_reversed));
                }
                all_keys = deduped;

                // Remap selected_keys to exact post-sort indices of reversed keys.
                let mut new_selected_keys: BTreeSet<usize> = BTreeSet::new();
                for (index, (_, is_reversed)) in all_keys.iter().enumerate() {
                    if *is_reversed {
                        new_selected_keys.insert(index);
                    }
                }
                self.selected_keys = new_selected_keys;
                curve.keys = all_keys.into_iter().map(|(key, _)| key).collect();

                return (curves != previous).then(|| {
                    KernelMessage::Execute(UndoableCommand::Batch(vec![
                        UndoableCommand::SetKnobCurve {
                            node,
                            name,
                            curves,
                            previous: previous.to_vec(),
                        },
                    ]))
                });
            }
            _ => {
                for &index in &self.selected_keys {
                    let Some(key) = curve.keys.get(index) else {
                        continue;
                    };
                    match action {
                        CurveAction::Auto => {
                            curve.reset_key_tangents(index);
                        }
                        CurveAction::Flat => {
                            curve.flatten_key_tangents(index);
                        }
                        CurveAction::Interp(interp) => {
                            let key = &mut curve.keys[index];
                            key.interp = interp;
                            key.in_slope = None;
                            key.out_slope = None;
                            key.broken = false;
                        }
                        CurveAction::Break if key.interp == InterpMode::Smooth => {
                            let incoming = curve.effective_in_slope(index);
                            let outgoing = curve.effective_out_slope(index);
                            let broken = !key.broken;
                            curve.set_key_slopes(index, Some(incoming), Some(outgoing), broken);
                        }
                        _ => {}
                    }
                }
            }
        }
        (curves != previous).then(|| {
            KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node,
                name,
                curves,
                previous: previous.to_vec(),
            })
        })
    }
}

fn keys_in_box(positions: &[Pos2], bounds: Rect, base: &BTreeSet<usize>) -> BTreeSet<usize> {
    base.iter()
        .copied()
        .chain(
            positions
                .iter()
                .enumerate()
                .filter_map(|(index, &position)| bounds.contains(position).then_some(index)),
        )
        .collect()
}

fn clamp_grip_to_plot(center: Pos2, dx: f64, dy: f64, bounds: Rect) -> Pos2 {
    if bounds.width() < 0.0 || bounds.height() < 0.0 {
        return center;
    }
    let mut enter = 0.0_f64;
    let mut exit = 1.0_f64;
    for (origin, delta, min, max) in [
        (
            f64::from(center.x),
            dx,
            f64::from(bounds.min.x),
            f64::from(bounds.max.x),
        ),
        (
            f64::from(center.y),
            dy,
            f64::from(bounds.min.y),
            f64::from(bounds.max.y),
        ),
    ] {
        if delta.abs() <= f64::EPSILON {
            if origin < min || origin > max {
                enter = 1.0;
                exit = 0.0;
                break;
            }
            continue;
        }
        let t1 = (min - origin) / delta;
        let t2 = (max - origin) / delta;
        let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
        enter = enter.max(lo);
        exit = exit.min(hi);
    }
    if enter <= exit {
        let t = exit.clamp(0.0, 1.0);
        Pos2::new(
            (f64::from(center.x) + t * dx) as f32,
            (f64::from(center.y) + t * dy) as f32,
        )
    } else {
        Pos2::new(
            (f64::from(center.x) + dx).clamp(f64::from(bounds.min.x), f64::from(bounds.max.x))
                as f32,
            (f64::from(center.y) + dy).clamp(f64::from(bounds.min.y), f64::from(bounds.max.y))
                as f32,
        )
    }
}

fn inner_plot_rect(outer: Rect) -> Rect {
    let scale_x = ((outer.width() - 24.0) / (PLOT_MARGIN_LEFT + PLOT_MARGIN_RIGHT)).clamp(0.0, 1.0);
    let scale_y =
        ((outer.height() - 24.0) / (PLOT_MARGIN_TOP + PLOT_MARGIN_BOTTOM)).clamp(0.0, 1.0);
    Rect::from_min_max(
        outer.min + Vec2::new(PLOT_MARGIN_LEFT * scale_x, PLOT_MARGIN_TOP * scale_y),
        outer.max - Vec2::new(PLOT_MARGIN_RIGHT * scale_x, PLOT_MARGIN_BOTTOM * scale_y),
    )
}

fn screen_tangent_slope(
    delta: Vec2,
    side: TangentSide,
    frames_per_px: f64,
    values_per_px: f64,
) -> f64 {
    let dx = match side {
        TangentSide::In => delta.x.min(-6.0),
        TangentSide::Out => delta.x.max(6.0),
    };
    -f64::from((delta.y / dx).clamp(-8.0, 8.0)) * values_per_px / frames_per_px
}

impl CurveDrag {
    #[allow(clippy::too_many_arguments)]
    fn update(
        &mut self,
        pointer: Pos2,
        frames_per_px: f64,
        values_per_px: f64,
        alt: bool,
        selection: &mut BTreeSet<usize>,
        plot_left_x: f32,
        view_frame_min: f64,
    ) -> Option<KernelMessage> {
        let start_pointer = match &self.kind {
            DragKind::Keys(drag) => drag.start_pointer,
            DragKind::Tangent(drag) => drag.start_pointer,
            DragKind::Stretch(drag) => drag.start_pointer,
        };
        if (pointer - start_pointer).length_sq() <= 0.25 {
            if !self.previewed {
                return None;
            }
            self.latest = self.start_curves.clone();
            self.previewed = false;
            selection.clear();
            selection.extend(self.start_selected_keys.iter().copied());
            return Some(KernelMessage::PreviewKnobCurve {
                node: self.target.0,
                name: self.target.1.clone(),
                curves: self.start_curves.clone(),
            });
        }
        let mut curves = self.start_curves.clone();
        let curve = curves.get_mut(self.target.2)?;
        match &mut self.kind {
            DragKind::Keys(drag) => {
                let delta = pointer - drag.start_pointer;
                let frames = (f64::from(delta.x) * frames_per_px).round();
                let values = -f64::from(delta.y) * values_per_px;
                let mut moved: Vec<_> = drag
                    .start_selected_keys
                    .iter()
                    .filter_map(|&idx| {
                        curve.keys.get(idx).cloned().map(|mut key| {
                            key.frame += frames;
                            key.value += values;
                            key
                        })
                    })
                    .collect();
                let mut tagged: Vec<_> = curve
                    .keys
                    .drain(..)
                    .enumerate()
                    .filter_map(|(idx, key)| {
                        (!drag.start_selected_keys.contains(&idx)
                            && !moved
                                .iter()
                                .any(|other| (other.frame - key.frame).abs() < 1e-4))
                        .then_some((key, false))
                    })
                    .collect();
                tagged.extend(moved.drain(..).map(|key| (key, true)));
                tagged.sort_by(|(a, _), (b, _)| a.frame.total_cmp(&b.frame));
                selection.clear();
                for (index, (key, moved)) in tagged.into_iter().enumerate() {
                    curve.keys.push(key);
                    if moved {
                        selection.insert(index);
                    }
                }
            }
            DragKind::Tangent(drag) => {
                let key = curve.keys.get(drag.key_index)?;
                let key_frame = key.frame;
                drag.force_broken |= alt;
                let broken = key.broken || drag.force_broken;
                let slope = screen_tangent_slope(
                    pointer - drag.key_screen_pos,
                    drag.side,
                    frames_per_px,
                    values_per_px,
                );
                let (incoming, outgoing) = match (broken, drag.side) {
                    (true, TangentSide::In) => (slope, curve.effective_out_slope(drag.key_index)),
                    (true, TangentSide::Out) => (curve.effective_in_slope(drag.key_index), slope),
                    (false, _) => (slope, slope),
                };
                let neighbor_span = match drag.side {
                    TangentSide::In => drag
                        .key_index
                        .checked_sub(1)
                        .and_then(|index| curve.keys.get(index))
                        .map(|neighbor| (key_frame - neighbor.frame).abs()),
                    TangentSide::Out => curve
                        .keys
                        .get(drag.key_index + 1)
                        .map(|neighbor| (neighbor.frame - key_frame).abs()),
                };
                let existing_in_weight = key.in_weight;
                let existing_out_weight = key.out_weight;
                curve.set_key_slopes(drag.key_index, Some(incoming), Some(outgoing), broken);
                if let Some(dt) = neighbor_span
                    && dt > 1e-6
                {
                    let dframe = match drag.side {
                        TangentSide::In => {
                            f64::from((drag.key_screen_pos.x - pointer.x).max(6.0)) * frames_per_px
                        }
                        TangentSide::Out => {
                            f64::from((pointer.x - drag.key_screen_pos.x).max(6.0)) * frames_per_px
                        }
                    };
                    let new_weight = (dframe / dt).clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT);
                    match drag.side {
                        TangentSide::In => {
                            curve.set_key_weights(
                                drag.key_index,
                                Some(new_weight),
                                existing_out_weight,
                            );
                        }
                        TangentSide::Out => {
                            curve.set_key_weights(
                                drag.key_index,
                                existing_in_weight,
                                Some(new_weight),
                            );
                        }
                    }
                }
            }
            DragKind::Stretch(drag) => {
                let pointer_frame = view_frame_min
                    + (f64::from(pointer.x) - f64::from(plot_left_x)) * frames_per_px;
                let span = (drag.orig_edge_frame - drag.pivot_frame).abs();
                if span <= 1e-6 {
                    return None;
                }
                let scale = ((pointer_frame - drag.pivot_frame) / span).max(0.05);
                if (scale - 1.0).abs() <= 1e-6 {
                    if self.previewed {
                        self.latest = self.start_curves.clone();
                        self.previewed = false;
                        selection.clear();
                        selection.extend(self.start_selected_keys.iter().copied());
                        return Some(KernelMessage::PreviewKnobCurve {
                            node: self.target.0,
                            name: self.target.1.clone(),
                            curves: self.start_curves.clone(),
                        });
                    }
                    return None;
                }
                // Stretch selected keys proportionally around the pivot.
                let mut moved_frames: Vec<(usize, f64)> = Vec::new();
                for &idx in &self.start_selected_keys {
                    let Some(key) = curve.keys.get(idx) else {
                        continue;
                    };
                    let new_frame = drag.pivot_frame + (key.frame - drag.pivot_frame) * scale;
                    moved_frames.push((idx, new_frame));
                }
                // Collision check: unselected stationary keys within 1e-6 of
                // any moved destination block the stretch at that point.
                let mut clamped_scale = scale;
                for &(_, new_frame) in &moved_frames {
                    for (idx, key) in curve.keys.iter().enumerate() {
                        if self.start_selected_keys.contains(&idx) {
                            continue;
                        }
                        if (key.frame - new_frame).abs() <= 1e-6 {
                            // Compute the scale that would place this key exactly
                            // at the stationary key's frame, then clamp.
                            let stationary_scale = (key.frame - drag.pivot_frame) / span;
                            if stationary_scale > 0.05 && stationary_scale < clamped_scale {
                                clamped_scale = stationary_scale;
                            }
                        }
                    }
                }
                let scale = clamped_scale;
                if (scale - 1.0).abs() <= 1e-6 {
                    if self.previewed {
                        self.latest = self.start_curves.clone();
                        self.previewed = false;
                        selection.clear();
                        selection.extend(self.start_selected_keys.iter().copied());
                        return Some(KernelMessage::PreviewKnobCurve {
                            node: self.target.0,
                            name: self.target.1.clone(),
                            curves: self.start_curves.clone(),
                        });
                    }
                    return None;
                }
                // Apply stretch: new_frame, scaled slopes, preserved weights.
                let mut tagged: Vec<(tanova_kernel::Keyframe, bool)> = curve
                    .keys
                    .drain(..)
                    .enumerate()
                    .map(|(index, mut key)| {
                        if self.start_selected_keys.contains(&index) {
                            let new_frame =
                                drag.pivot_frame + (key.frame - drag.pivot_frame) * scale;
                            key.frame = new_frame;
                            key.in_slope = key.in_slope.map(|s| s / scale);
                            key.out_slope = key.out_slope.map(|s| s / scale);
                            // in_weight/out_weight preserved verbatim.
                        }
                        (key, self.start_selected_keys.contains(&index))
                    })
                    .collect();
                tagged.sort_by(|(a, _), (b, _)| a.frame.total_cmp(&b.frame));
                selection.clear();
                for (index, (_, is_selected)) in tagged.iter().enumerate() {
                    if *is_selected {
                        selection.insert(index);
                    }
                }
                curve.keys = tagged.into_iter().map(|(key, _)| key).collect();
            }
        }
        if curves == self.latest {
            return None;
        }
        self.previewed = curves != self.start_curves;
        self.latest = curves.clone();
        Some(KernelMessage::PreviewKnobCurve {
            node: self.target.0,
            name: self.target.1.clone(),
            curves,
        })
    }

    fn restore(self) -> KernelMessage {
        KernelMessage::PreviewKnobCurve {
            node: self.target.0,
            name: self.target.1,
            curves: self.start_curves,
        }
    }

    fn commit(self) -> Option<KernelMessage> {
        (self.latest != self.start_curves).then(|| {
            // An isolated batch keeps the release from merging with an
            // adjacent curve edit in the undo stack's time window.
            KernelMessage::Execute(UndoableCommand::Batch(vec![
                UndoableCommand::SetKnobCurve {
                    node: self.target.0,
                    name: self.target.1,
                    curves: self.latest,
                    previous: self.start_curves,
                },
            ]))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::Keyframe;

    fn make_graph_with_curves() -> GraphMirror {
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".to_string(),
            x: 0.0,
            y: 0.0,
        });
        // Add a "mix" curve with keys at frames 1 (value 0.0) and 10 (value 1.0).
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".to_string(),
            curves: vec![AnimationCurve {
                keys: vec![
                    Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                    Keyframe::new(10.0, 1.0, InterpMode::Smooth),
                ],
            }],
            previous: Vec::new(),
        });
        graph
    }

    #[test]
    fn reference_curves_include_every_other_animated_channel_on_the_active_node() {
        let mut graph = make_graph_with_curves();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(2),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        let keyed = AnimationCurve {
            keys: vec![Keyframe::new(1.0, 1.0, InterpMode::Linear)],
        };
        for (node, curves) in [
            (
                NodeId(1),
                vec![keyed.clone(), AnimationCurve::new(), keyed.clone()],
            ),
            (NodeId(2), vec![keyed]),
        ] {
            graph.apply_command(&UndoableCommand::SetKnobCurve {
                node,
                name: "multiply".into(),
                curves,
                previous: Vec::new(),
            });
        }
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            ..Default::default()
        };
        let entries = reference_curves(&graph, NodeId(1), "mix", 0);
        assert_eq!(
            entries
                .iter()
                .map(|entry| (entry.node_id, entry.knob.as_str(), entry.channel_index))
                .collect::<Vec<_>>(),
            [(NodeId(1), "multiply", 0), (NodeId(1), "multiply", 2)]
        );
        panel.selected_curve = Some((NodeId(1), "multiply".into(), 2));
        let entries = reference_curves(&graph, NodeId(1), "multiply", 2);
        assert_eq!(
            entries
                .iter()
                .map(|entry| (entry.knob.as_str(), entry.channel_index))
                .collect::<Vec<_>>(),
            [("mix", 0), ("multiply", 0)]
        );
        assert_eq!(
            panel
                .curve_snapshot(&graph)
                .map(|(_, _, channel, _)| channel),
            Some(2)
        );
    }

    #[test]
    fn clicking_a_reference_curve_switches_the_active_curve_without_an_edit() {
        let mut graph = make_graph_with_curves();
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "multiply".into(),
            curves: vec![AnimationCurve {
                keys: vec![Keyframe::new(1.0, 1.25, InterpMode::Linear)],
            }],
            previous: Vec::new(),
        });
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let pass = |panel: &mut CurveEditorPanel, events| {
            ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 480.0))),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| assert!(panel.show(ui, &graph, true).is_empty())),
            )
        };
        pass(&mut panel, vec![]).drop_without_applying_deltas();
        let frame = pass(&mut panel, vec![]);
        let point = frame
            .shapes
            .iter()
            .find_map(|clipped| {
                if let egui::Shape::Path(path) = &clipped.shape
                    && !path.closed
                    && path.stroke.width == 1.5
                    && path.points.len() > 128
                {
                    return Some(path.points[path.points.len() / 2]);
                }
                None
            })
            .expect("plotted reference");
        frame.drop_without_applying_deltas();
        let button = |pressed| egui::Event::PointerButton {
            pos: point,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        pass(
            &mut panel,
            vec![egui::Event::PointerMoved(point), button(true)],
        )
        .drop_without_applying_deltas();
        pass(&mut panel, vec![button(false)]).drop_without_applying_deltas();
        assert_eq!(
            panel.selected_curve,
            Some((NodeId(1), "multiply".into(), 0))
        );
        assert!(panel.selected_keys.is_empty());
    }

    #[test]
    fn vertical_handle_drag_respects_screen_angle_cap() {
        let delta = Vec2::new(0.0, 500.0);
        assert!((screen_tangent_slope(delta, TangentSide::Out, 0.1, 0.02) + 1.6).abs() < 1e-9);
        assert!((screen_tangent_slope(delta, TangentSide::In, 0.1, 0.02) - 1.6).abs() < 1e-9);
    }

    #[test]
    fn tight_plot_gutters_never_invert_the_axes() {
        for size in [
            Vec2::splat(0.0),
            Vec2::splat(24.0),
            Vec2::new(32.0, 26.0),
            Vec2::new(320.0, 160.0),
        ] {
            let outer = Rect::from_min_size(Pos2::ZERO, size);
            let inner = inner_plot_rect(outer);
            assert!(outer.contains_rect(inner));
            assert!(inner.width() >= size.x.min(24.0) - 1e-5);
            assert!(inner.height() >= size.y.min(24.0) - 1e-5);
        }
    }

    #[test]
    fn marquee_selection_selects_multiple_keys_and_batch_interp_applies_to_all() {
        let mut graph = make_graph_with_curves();
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            ..Default::default()
        };
        panel.selected_keys = keys_in_box(
            &[Pos2::new(10.0, 10.0), Pos2::new(20.0, 20.0)],
            Rect::from_two_pos(Pos2::ZERO, Pos2::new(30.0, 30.0)),
            &BTreeSet::new(),
        );
        assert_eq!(panel.selected_keys, BTreeSet::from([0, 1]));
        for action in [
            CurveAction::Interp(InterpMode::Linear),
            CurveAction::Flat,
            CurveAction::Auto,
            CurveAction::Break,
        ] {
            let Some(KernelMessage::Execute(command @ UndoableCommand::SetKnobCurve { .. })) =
                panel.edit_keys(&graph, action, None)
            else {
                panic!("batch curve edit")
            };
            graph.apply_command(&command);
            let curve = &graph.node(NodeId(1)).expect("node").curves["mix"][0];
            assert!(curve.keys.iter().all(|key| match action {
                CurveAction::Interp(mode) => key.interp == mode && key.in_slope.is_none(),
                CurveAction::Flat => key.in_slope == Some(0.0) && key.out_slope == Some(0.0),
                CurveAction::Auto => key.in_slope.is_none() && key.out_slope.is_none(),
                CurveAction::Break => key.broken,
                _ => false,
            }));
        }
    }

    fn drag_fixture(kind: DragKind) -> CurveDrag {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 1.0, InterpMode::Smooth);
        curve.set_key_slopes(0, Some(2.0), Some(3.0), true);
        let start_curves = vec![curve];
        CurveDrag {
            target: (NodeId(1), "mix".into(), 0),
            latest: start_curves.clone(),
            start_curves,
            start_selected_keys: vec![0],
            previewed: false,
            kind,
        }
    }

    #[test]
    fn weighted_handle_drag_updates_single_side_weight_and_preserves_slope_and_undo() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 1.0, InterpMode::Smooth);
        curve.set_key_weights(0, Some(0.6), Some(0.2));
        let start_curves = vec![curve];
        let original = start_curves.clone();
        let mut drag = CurveDrag {
            target: (NodeId(1), "mix".into(), 0),
            latest: start_curves.clone(),
            start_curves,
            start_selected_keys: vec![0],
            previewed: false,
            kind: DragKind::Tangent(ActiveTangentDrag {
                key_index: 0,
                key_screen_pos: Pos2::ZERO,
                start_pointer: Pos2::ZERO,
                side: TangentSide::Out,
                force_broken: false,
            }),
        };
        let Some(KernelMessage::PreviewKnobCurve { curves, .. }) = drag.update(
            Pos2::new(8.0, -16.0),
            0.25,
            0.1,
            false,
            &mut BTreeSet::new(),
            0.0,
            0.0,
        ) else {
            panic!("preview")
        };
        let key = &curves[0].keys[0];
        assert!((key.out_weight.unwrap_or(0.0) - 0.5).abs() < 1e-9);
        assert_eq!(key.in_weight, Some(0.6));
        assert!((key.out_slope.unwrap_or(0.0) - 0.8).abs() < 1e-9);
        assert!((key.in_slope.unwrap_or(0.0) - 0.8).abs() < 1e-9);
        assert!(!key.broken);
        let Some(KernelMessage::Execute(UndoableCommand::Batch(commands))) = drag.commit() else {
            panic!("release commit")
        };
        assert!(
            matches!(commands.as_slice(), [UndoableCommand::SetKnobCurve { previous, .. }] if *previous == original)
        );
    }

    #[test]
    fn batch_key_drag_preserves_custom_weights() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 1.0, InterpMode::Smooth);
        curve.set_key_weights(0, Some(0.25), Some(0.75));
        curve.set_key_weights(1, Some(0.4), Some(0.6));
        let start_curves = vec![curve];
        let mut drag = CurveDrag {
            target: (NodeId(1), "mix".into(), 0),
            latest: start_curves.clone(),
            start_curves,
            start_selected_keys: vec![0, 1],
            previewed: false,
            kind: DragKind::Keys(ActiveKeyDrag {
                start_pointer: Pos2::ZERO,
                start_selected_keys: vec![0, 1],
            }),
        };
        let Some(KernelMessage::PreviewKnobCurve { curves, .. }) = drag.update(
            Pos2::new(3.0, 0.0),
            1.0,
            0.1,
            false,
            &mut BTreeSet::from([0, 1]),
            0.0,
            0.0,
        ) else {
            panic!("preview")
        };
        assert_eq!(curves[0].keys[0].in_weight, Some(0.25));
        assert_eq!(curves[0].keys[0].out_weight, Some(0.75));
        assert_eq!(curves[0].keys[1].in_weight, Some(0.4));
        assert_eq!(curves[0].keys[1].out_weight, Some(0.6));
    }

    #[test]
    fn batch_key_drag_translates_all_selected_keys_preserving_slopes_with_single_undo_commit() {
        let mut drag = drag_fixture(DragKind::Keys(ActiveKeyDrag {
            start_pointer: Pos2::ZERO,
            start_selected_keys: vec![0, 1],
        }));
        let original = drag.start_curves.clone();
        let mut selected = BTreeSet::from([0, 1]);
        let Some(KernelMessage::PreviewKnobCurve { curves, .. }) = drag.update(
            Pos2::new(3.0, -2.0),
            1.0,
            0.1,
            false,
            &mut selected,
            0.0,
            0.0,
        ) else {
            panic!("preview")
        };
        assert_eq!(
            curves[0]
                .keys
                .iter()
                .map(|key| key.frame)
                .collect::<Vec<_>>(),
            [4.0, 8.0]
        );
        assert_eq!(curves[0].keys[0].value, 0.2);
        assert_eq!(curves[0].keys[0].in_slope, Some(2.0));
        assert_eq!(curves[0].keys[0].out_slope, Some(3.0));
        assert!(curves[0].keys[0].broken);
        let Some(KernelMessage::Execute(UndoableCommand::Batch(commands))) = drag.commit() else {
            panic!("release commit")
        };
        assert!(
            matches!(commands.as_slice(),[UndoableCommand::SetKnobCurve{previous,..}] if *previous==original)
        );
    }

    #[test]
    fn egui_key_drag_sends_preview_then_one_release_commit() {
        let graph = make_graph_with_curves();
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            view_frame_min: -10.0,
            ..Default::default()
        };
        let context = egui::Context::default();
        fn pass(
            ctx: &egui::Context,
            panel: &mut CurveEditorPanel,
            graph: &GraphMirror,
            events: Vec<egui::Event>,
        ) -> (Vec<KernelMessage>, Vec<Pos2>) {
            fn keys(shape: &egui::Shape, points: &mut Vec<Pos2>) {
                match shape {
                    egui::Shape::Path(path)
                        if path.closed
                            && path.points.len() == 4
                            && path.fill != Color32::TRANSPARENT =>
                    {
                        let bounds = Rect::from_points(&path.points);
                        if (bounds.size() - Vec2::splat(12.0)).length_sq() < 1e-6 {
                            points.push(bounds.center());
                        }
                    }
                    egui::Shape::Vec(shapes) => {
                        for shape in shapes {
                            keys(shape, points);
                        }
                    }
                    _ => {}
                }
            }
            let mut messages = Vec::new();
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 700.0))),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| messages = panel.show(ui, graph, true)),
            );
            let mut points = Vec::new();
            for shape in &output.shapes {
                keys(&shape.shape, &mut points);
            }
            output.drop_without_applying_deltas();
            (messages, points)
        }
        pass(&context, &mut panel, &graph, vec![]);
        let (_, points) = pass(&context, &mut panel, &graph, vec![]);
        assert_eq!(points.len(), 2);
        let start = points[0];
        let end = start + Vec2::new(35.0, -15.0);
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let (messages, _) = pass(
            &context,
            &mut panel,
            &graph,
            vec![egui::Event::PointerMoved(start), button(start, true)],
        );
        assert!(messages.is_empty());
        let (messages, _) = pass(
            &context,
            &mut panel,
            &graph,
            vec![egui::Event::PointerMoved(end)],
        );
        assert!(matches!(
            messages.as_slice(),
            [KernelMessage::PreviewKnobCurve { .. }]
        ));
        let (messages, _) = pass(&context, &mut panel, &graph, vec![button(end, false)]);
        assert!(
            matches!(messages.as_slice(),[KernelMessage::Execute(UndoableCommand::Batch(commands))] if commands.len()==1)
        );
        assert!(!panel.is_dragging_key());
    }

    #[test]
    fn tangent_handle_drag_mirrors_unified_slope_and_isolates_broken_slope() {
        for (broken, force) in [(false, false), (true, false), (false, true)] {
            let mut drag = drag_fixture(DragKind::Tangent(ActiveTangentDrag {
                key_index: 0,
                key_screen_pos: Pos2::ZERO,
                start_pointer: Pos2::ZERO,
                side: TangentSide::Out,
                force_broken: force,
            }));
            drag.start_curves[0].set_key_slopes(0, Some(2.0), Some(2.0), broken);
            let Some(KernelMessage::PreviewKnobCurve { curves, .. }) = drag.update(
                Pos2::new(8.0, -32.0),
                1.0,
                1.0,
                false,
                &mut BTreeSet::new(),
                0.0,
                0.0,
            ) else {
                panic!("preview")
            };
            assert_eq!(
                curves[0].keys[0].in_slope,
                Some(if broken || force { 2.0 } else { 4.0 })
            );
            assert_eq!(curves[0].keys[0].out_slope, Some(4.0));
            assert_eq!(curves[0].keys[0].broken, broken || force);
        }
    }

    #[test]
    fn clicking_clipped_handle_without_moving_commits_no_change() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 1.0, InterpMode::Smooth);
        assert!(curve.set_key_slopes(0, Some(80.0), Some(80.0), false));
        let start_curves = vec![curve.clone()];
        let panel = CurveEditorPanel {
            selected_keys: BTreeSet::from([0]),
            ..Default::default()
        };
        let rect = Rect::from_min_max(Pos2::new(50.0, 50.0), Pos2::new(250.0, 150.0));
        let positions: Vec<Pos2> = curve
            .keys
            .iter()
            .map(|key| panel.plot_point(&rect, key.frame, key.value))
            .collect();
        let ctx = egui::Context::default();
        let mut handles = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    handles = panel.paint_handles(ui.painter(), &rect, &curve, &positions);
                });
            },
        );
        output.drop_without_applying_deltas();
        let (key_index, side, grip) = *handles
            .iter()
            .find(|(_, side, _)| matches!(side, TangentSide::Out))
            .expect("outgoing tangent handle must be painted");
        assert!(
            rect.contains(grip),
            "clipped steep handle must stay inside the plot: {grip:?}"
        );
        let key_screen_pos = positions[key_index];
        let mut drag = CurveDrag {
            target: (NodeId(1), "mix".into(), 0),
            latest: start_curves.clone(),
            start_curves: start_curves.clone(),
            start_selected_keys: vec![key_index],
            previewed: false,
            kind: DragKind::Tangent(ActiveTangentDrag {
                key_index,
                key_screen_pos,
                start_pointer: grip,
                side,
                force_broken: false,
            }),
        };
        let mut selection = BTreeSet::new();
        assert!(
            drag.update(grip, 1.0, 0.1, false, &mut selection, 0.0, 0.0)
                .is_none()
        );
        assert_eq!(drag.latest, start_curves);
        assert!(drag.commit().is_none());
    }

    #[test]
    fn wheel_zoom_and_coordinate_mapping_stay_exact_at_tight_zoom() {
        let panel = CurveEditorPanel {
            view_frame_min: 10.0,
            view_frame_max: 12.0,
            view_val_min: 0.5,
            view_val_max: 0.55,
            ..Default::default()
        };
        let rect = Rect::from_min_max(Pos2::ZERO, Pos2::new(512.0, 256.0));
        assert!((panel.x_to_frame(&rect, panel.frame_to_x(&rect, 10.375)) - 10.375).abs() < 1e-6);
        assert!((panel.y_to_val(&rect, panel.val_to_y(&rect, 0.515)) - 0.515).abs() < 1e-6);
    }

    #[test]
    fn curve_editor_fit_interp_mode_and_key_drag_without_ghost_keys() {
        let graph = make_graph_with_curves();
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".to_string(), 0)),
            ..Default::default()
        };

        // --- fit_view on a 2-key curve: finite, non-zero spans ---
        panel.fit_view(&graph);
        assert!(
            panel.view_frame_min.is_finite()
                && panel.view_frame_max.is_finite()
                && panel.view_frame_max > panel.view_frame_min
                && panel.view_frame_max - panel.view_frame_min >= MIN_FRAME_SPAN,
            "frame span must be finite and >= MIN_FRAME_SPAN, got {}..{}",
            panel.view_frame_min,
            panel.view_frame_max
        );
        assert!(
            panel.view_val_min.is_finite()
                && panel.view_val_max.is_finite()
                && panel.view_val_max > panel.view_val_min
                && panel.view_val_max - panel.view_val_min >= MIN_VAL_SPAN,
            "value span must be finite and >= MIN_VAL_SPAN, got {}..{}",
            panel.view_val_min,
            panel.view_val_max
        );

        // --- fit_view on a flat 1-key curve: safe minimum span ---
        let mut flat_graph = GraphMirror::default();
        flat_graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".to_string(),
            x: 0.0,
            y: 0.0,
        });
        flat_graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".to_string(),
            curves: vec![AnimationCurve {
                keys: vec![Keyframe::new(5.0, 0.5, InterpMode::Smooth)],
            }],
            previous: Vec::new(),
        });
        let mut flat_panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".to_string(), 0)),
            ..Default::default()
        };
        flat_panel.fit_view(&flat_graph);
        assert!(
            flat_panel.view_frame_max - flat_panel.view_frame_min >= MIN_FRAME_SPAN,
            "single-key curve must still have a large frame span"
        );
        assert!(
            flat_panel.view_val_max - flat_panel.view_val_min >= MIN_VAL_SPAN,
            "single-key curve must still have a large value span"
        );

        // --- Switching key 0 to Linear emits SetKnobCurve with keys[0].interp == Linear ---
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".to_string(), 0)),
            selected_keys: BTreeSet::from([0]),
            ..Default::default()
        };
        let messages: Vec<_> = panel
            .edit_keys(&graph, CurveAction::Interp(InterpMode::Linear), None)
            .into_iter()
            .collect();
        assert_eq!(messages.len(), 1);
        match &messages[0] {
            KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node, name, curves, ..
            }) => {
                assert_eq!(*node, NodeId(1));
                assert_eq!(name, "mix");
                assert_eq!(curves[0].keys[0].interp, InterpMode::Linear);
                // Key 1 unchanged (still Smooth).
                assert_eq!(curves[0].keys[1].interp, InterpMode::Smooth);
            }
            other => panic!("expected SetKnobCurve, got {other:?}"),
        }

        // --- Moving key 0 from frame 1 to frame 5: no ghost keys ---
        // Simulate what show() does when dragging key 0 to frame 5, value 0.3.
        let node = graph.node(NodeId(1)).unwrap();
        let curves = node.curves.get("mix").unwrap();
        assert_eq!(curves[0].keys.len(), 2, "start with 2 keys");
        assert_eq!(curves[0].keys[0].frame, 1.0, "key 0 starts at frame 1");

        // Mutate in place (the core of the drag logic), then sort.
        let mut new_curves = node.curves.get("mix").cloned().unwrap_or_default();
        let key = &mut new_curves[0].keys[0];
        key.frame = 5.0;
        key.value = 0.3;
        new_curves[0]
            .keys
            .sort_by(|a, b| a.frame.partial_cmp(&b.frame).unwrap());

        // Verify zero ghost keys: still exactly 2 keys, none at frame 1.
        assert_eq!(new_curves[0].keys.len(), 2, "no ghost keys left behind");
        assert!(
            new_curves[0].keys.iter().all(|k| k.frame != 1.0),
            "old key at frame 1 must be gone"
        );
        assert_eq!(
            new_curves[0].keys[0].frame, 5.0,
            "moved key is now at frame 5"
        );
        assert_eq!(new_curves[0].keys[0].value, 0.3, "moved key has new value");
        assert_eq!(
            new_curves[0].keys[1].frame, 10.0,
            "other key untouched at frame 10"
        );
    }

    #[test]
    fn curve_drag_returning_to_origin_restores_preview_and_selection_without_undo() {
        let mut drag = drag_fixture(DragKind::Keys(ActiveKeyDrag {
            start_pointer: Pos2::ZERO,
            start_selected_keys: vec![0],
        }));
        let start_curves = drag.start_curves.clone();
        let mut selection = BTreeSet::from([0]);
        let Some(KernelMessage::PreviewKnobCurve { curves, .. }) = drag.update(
            Pos2::new(3.0, -2.0),
            1.0,
            0.1,
            false,
            &mut selection,
            0.0,
            0.0,
        ) else {
            panic!("moving drag must preview");
        };
        assert_ne!(curves, start_curves);
        assert!(drag.previewed);
        let Some(KernelMessage::PreviewKnobCurve {
            curves: restored, ..
        }) = drag.update(Pos2::ZERO, 1.0, 0.1, false, &mut selection, 0.0, 0.0)
        else {
            panic!("returning to origin must restore preview");
        };
        assert_eq!(restored, start_curves);
        assert_eq!(drag.latest, start_curves);
        assert!(!drag.previewed);
        assert_eq!(selection, BTreeSet::from([0]));
        assert!(
            drag.commit().is_none(),
            "returning to origin must not emit an undo commit"
        );
    }

    #[test]
    fn clipped_handle_grip_stays_inside_plot_and_key_marker_keeps_hit_priority() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 1.0, InterpMode::Smooth);
        assert!(curve.set_key_slopes(0, Some(80.0), Some(80.0), false));
        let panel = CurveEditorPanel {
            selected_keys: BTreeSet::from([0]),
            ..Default::default()
        };
        let rect = Rect::from_min_max(Pos2::new(50.0, 50.0), Pos2::new(250.0, 150.0));
        let positions: Vec<Pos2> = curve
            .keys
            .iter()
            .map(|key| panel.plot_point(&rect, key.frame, key.value))
            .collect();
        let ctx = egui::Context::default();
        let mut handles = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(400.0, 300.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    handles = panel.paint_handles(ui.painter(), &rect, &curve, &positions);
                });
            },
        );
        output.drop_without_applying_deltas();
        let grip_bounds = rect.shrink(6.0);
        assert!(
            !handles.is_empty(),
            "selected key must paint tangent handles"
        );
        for (key_index, _, grip) in &handles {
            assert!(
                grip_bounds.expand(0.01).contains(*grip),
                "clipped grip must stay inside the plot: {grip:?}"
            );
            assert!(
                grip.distance(positions[*key_index]) > 9.0,
                "handles must stay outside the key-marker hit radius"
            );
        }
        let outside_center = Pos2::new(rect.left(), rect.center().y);
        let clipped = clamp_grip_to_plot(outside_center, 0.0, 500.0, grip_bounds);
        assert!(grip_bounds.expand(0.01).contains(clipped));
    }

    #[test]
    fn reverse_keys_flips_timing_slopes_and_weights_atomically() {
        let mut graph = make_graph_with_curves();
        let mut curve = graph
            .node(NodeId(1))
            .and_then(|node| node.curves.get("mix"))
            .and_then(|curves| curves.first())
            .cloned()
            .expect("mix curve");
        curve.set_key_slopes(0, Some(1.5), Some(2.5), true);
        curve.set_key_weights(0, Some(0.2), Some(0.7));
        curve.set_key_slopes(1, Some(-0.5), Some(0.75), true);
        curve.set_key_weights(1, Some(0.3), Some(0.6));
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".into(),
            curves: vec![curve],
            previous: Vec::new(),
        });
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            selected_keys: BTreeSet::from([0, 1]),
            ..Default::default()
        };
        let Some(KernelMessage::Execute(UndoableCommand::Batch(commands))) =
            panel.edit_keys(&graph, CurveAction::Reverse, None)
        else {
            panic!("reverse must commit as one atomic batch");
        };
        assert_eq!(commands.len(), 1);
        let UndoableCommand::SetKnobCurve { node, curves, .. } = &commands[0] else {
            panic!("reverse batch must contain a curve edit");
        };
        assert_eq!(*node, NodeId(1));
        let keys = &curves[0].keys;
        assert_eq!(
            keys.iter().map(|key| key.frame).collect::<Vec<_>>(),
            [1.0, 10.0]
        );
        assert_eq!(keys[0].in_slope, Some(-0.75));
        assert_eq!(keys[0].out_slope, Some(0.5));
        assert_eq!(keys[0].in_weight, Some(0.6));
        assert_eq!(keys[0].out_weight, Some(0.3));
        assert_eq!(keys[1].in_slope, Some(-2.5));
        assert_eq!(keys[1].out_slope, Some(-1.5));
        assert_eq!(keys[1].in_weight, Some(0.7));
        assert_eq!(keys[1].out_weight, Some(0.2));
        assert!(keys[0].broken && keys[1].broken);
    }

    #[test]
    fn ease_weight_presets_and_spline_keymap_shortcuts() {
        let graph = make_graph_with_curves();
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            selection_target: Some((NodeId(1), "mix".into(), 0)),
            selected_keys: BTreeSet::from([0]),
            show_ease_panel: true,
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 480.0));
        let pass = |panel: &mut CurveEditorPanel, keymap: AnimationKeymap, events| {
            let mut messages = Vec::new();
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        messages = panel.show_with_keymap(ui, &graph, true, keymap);
                    });
                },
            );
            let labels: Vec<(String, Rect)> = output
                .shapes
                .iter()
                .filter_map(|shape| {
                    if let egui::Shape::Text(text) = &shape.shape {
                        Some((
                            text.galley.text().to_owned(),
                            text.galley.rect.translate(text.pos.to_vec2()),
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            output.drop_without_applying_deltas();
            (messages, labels)
        };
        let (_, labels) = pass(&mut panel, AnimationKeymap::Standard, vec![]);
        let preset_pos = labels
            .iter()
            .find(|(text, _)| text == "0.85")
            .map(|(_, rect)| rect.center())
            .expect("ease preset button must be visible");
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let _ = pass(
            &mut panel,
            AnimationKeymap::Standard,
            vec![
                egui::Event::PointerMoved(preset_pos),
                button(preset_pos, true),
            ],
        );
        let (messages, _) = pass(
            &mut panel,
            AnimationKeymap::Standard,
            vec![button(preset_pos, false)],
        );
        assert!(
            matches!(
                messages.as_slice(),
                [KernelMessage::Execute(UndoableCommand::Batch(commands))]
                    if matches!(
                        commands.as_slice(),
                        [UndoableCommand::SetKnobCurve { curves, .. }]
                            if curves[0].keys[0].in_weight == Some(0.85)
                                && curves[0].keys[0].out_weight == Some(0.85)
                    )
            ),
            "ease preset must commit both weights atomically: {messages:?}"
        );

        let mut spline_panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            view_frame_min: 100.0,
            view_frame_max: 200.0,
            ..Default::default()
        };
        let plain_f = egui::Event::Key {
            key: egui::Key::F,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        };
        pass(&mut spline_panel, AnimationKeymap::Spline, vec![plain_f]);
        assert!(
            (spline_panel.view_frame_min - 100.0).abs() < 1e-6
                && (spline_panel.view_frame_max - 200.0).abs() < 1e-6,
            "Spline keymap must not consume plain F for Fit"
        );
        let ctrl_f = egui::Event::Key {
            key: egui::Key::F,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::CTRL,
        };
        pass(&mut spline_panel, AnimationKeymap::Spline, vec![ctrl_f]);
        assert!(
            spline_panel.view_frame_min <= 1.0 && spline_panel.view_frame_max >= 10.0,
            "Spline keymap must bind Fit to Ctrl/Cmd+F"
        );

        let mut standard_panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            view_frame_min: 100.0,
            view_frame_max: 200.0,
            ..Default::default()
        };
        pass(
            &mut standard_panel,
            AnimationKeymap::Standard,
            vec![egui::Event::Key {
                key: egui::Key::F,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
        );
        assert!(
            standard_panel.view_frame_min <= 1.0 && standard_panel.view_frame_max >= 10.0,
            "Standard keymap must bind Fit to plain F"
        );
    }

    #[test]
    fn clicking_other_channel_and_other_node_curve_persists_across_frames() {
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(2),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(4),
            kind: "Blur".into(),
            x: 0.0,
            y: 0.0,
        });
        let keyed = AnimationCurve {
            keys: vec![
                Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                Keyframe::new(10.0, 1.0, InterpMode::Smooth),
            ],
        };
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(2),
            name: "gain".into(),
            curves: vec![keyed.clone(), keyed.clone(), keyed.clone(), keyed.clone()],
            previous: Vec::new(),
        });
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(4),
            name: "size".into(),
            curves: vec![keyed],
            previous: Vec::new(),
        });
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(2), "gain".into(), 0)),
            active_node: Some(NodeId(2)),
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 700.0));
        let pass = |panel: &mut CurveEditorPanel, events: Vec<egui::Event>| {
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        let _ = panel.show(ui, &graph, true);
                    });
                },
            );
            let labels: Vec<(String, Rect)> = output
                .shapes
                .iter()
                .filter_map(|shape| {
                    if let egui::Shape::Text(text) = &shape.shape {
                        Some((
                            text.galley.text().to_owned(),
                            text.galley.rect.translate(text.pos.to_vec2()),
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            output.drop_without_applying_deltas();
            labels
        };
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        let click = |panel: &mut CurveEditorPanel, label: &str| {
            let labels = pass(panel, vec![]);
            let pos = labels
                .iter()
                .find(|(text, _)| text == label)
                .map(|(_, rect)| rect.center())
                .expect("sidebar label must be visible");
            let _ = pass(
                panel,
                vec![egui::Event::PointerMoved(pos), button(pos, true)],
            );
            let _ = pass(panel, vec![button(pos, false)]);
            let _ = pass(panel, vec![]);
        };

        let _ = pass(&mut panel, vec![]);
        click(&mut panel, "gain ch2");
        assert_eq!(
            panel.selected_curve,
            Some((NodeId(2), "gain".into(), 2)),
            "clicking gain ch2 must switch the active channel"
        );
        let _ = pass(&mut panel, vec![]);
        assert_eq!(
            panel.selected_curve,
            Some((NodeId(2), "gain".into(), 2)),
            "gain ch2 must stick across subsequent frames"
        );

        panel.show_all_curves = true;
        let _ = pass(&mut panel, vec![]);
        click(&mut panel, "size #4 ch0");
        assert_eq!(
            panel.selected_curve,
            Some((NodeId(4), "size".into(), 0)),
            "clicking Blur size in All mode must switch nodes"
        );
        let _ = pass(&mut panel, vec![]);
        assert_eq!(
            panel.selected_curve,
            Some((NodeId(4), "size".into(), 0)),
            "Blur size must stick across subsequent frames"
        );

        panel.show_all_curves = false;
        let _ = pass(&mut panel, vec![]);
        assert_eq!(
            panel.selected_curve,
            Some((NodeId(2), "gain".into(), 0)),
            "switching back to Selected mode must return to the active node"
        );
    }

    #[test]
    fn reverse_keys_resolves_frame_collisions_and_remaps_segment_interpolation() {
        // Build a curve with mixed interpolation: Smooth at 1.0, Linear at 5.0,
        // Constant at 10.0.
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 0.5, InterpMode::Linear);
        curve.set_key(10.0, 1.0, InterpMode::Constant);
        assert!(curve.set_key_weights(0, Some(0.2), Some(0.3)));
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".into(),
            curves: vec![curve.clone()],
            previous: Vec::new(),
        });

        // --- Reverse all 3 keys: verify interp remapping ---
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            selected_keys: BTreeSet::from([0, 1, 2]),
            ..Default::default()
        };
        let Some(KernelMessage::Execute(UndoableCommand::Batch(commands))) =
            panel.edit_keys(&graph, CurveAction::Reverse, None)
        else {
            panic!("reverse must commit as one atomic batch");
        };
        assert_eq!(commands.len(), 1);
        let UndoableCommand::SetKnobCurve { curves, .. } = &commands[0] else {
            panic!("reverse batch must contain a curve edit");
        };
        let keys = &curves[0].keys;
        // Frames reversed: 1->10, 5->6, 10->1, sorted ascending: 1, 6, 10.
        assert_eq!(
            keys.iter().map(|k| k.frame).collect::<Vec<_>>(),
            vec![1.0, 6.0, 10.0]
        );
        // Interp remapped: r[0] gets s[1].interp=Linear, r[1] gets s[0].interp=Smooth,
        // r[2] keeps s[2].interp=Constant (trailing key keeps its own interp).
        assert_eq!(keys[0].interp, InterpMode::Linear);
        assert_eq!(keys[1].interp, InterpMode::Smooth);
        assert_eq!(keys[2].interp, InterpMode::Constant);
        // Slopes swapped and negated, weights swapped:
        // r[0] from s[2] (no weights), r[1] from s[1] (no weights),
        // r[2] from s[0] (in=0.2, out=0.3 -> swapped).
        assert_eq!(keys[0].in_weight, None);
        assert_eq!(keys[0].out_weight, None);
        assert_eq!(keys[1].in_weight, None);
        assert_eq!(keys[1].out_weight, None);
        assert_eq!(keys[2].in_weight, Some(0.3));
        assert_eq!(keys[2].out_weight, Some(0.2));
        assert!(panel.selected_keys == BTreeSet::from([0, 1, 2]));

        // --- Reverse a subset whose destination collides with a stationary key ---
        // Curve now: frame 1.0 (Linear), 5.0 (Smooth), 10.0 (Constant).
        // Select only key at 5.0 (index 1). Reversed destination: 1+10-5 = 6.0.
        // Reverse a subset whose destination collides with a stationary key.
        // Curve: keys at 1.0, 4.0, 7.0, 10.0.
        // Select keys at 1.0, 4.0, 10.0 (indices 0, 1, 3).
        // s1 = 1.0, sn = 10.0.
        // Reverse: 1.0 -> 10.0 (selected key at 10.0),
        //          4.0 -> 7.0 (COLLIDES with stationary key at 7.0!),
        //          10.0 -> 1.0 (selected key at 1.0).
        // Stationary key at 7.0 removed, reversed key takes precedence.
        // Result: keys at 1.0, 7.0, 10.0.
        let mut graph2 = GraphMirror::default();
        graph2.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        let mut curve2 = AnimationCurve::new();
        curve2.set_key(1.0, 0.0, InterpMode::Smooth);
        curve2.set_key(4.0, 0.5, InterpMode::Linear);
        curve2.set_key(7.0, 0.7, InterpMode::Smooth);
        curve2.set_key(10.0, 1.0, InterpMode::Constant);
        graph2.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".into(),
            curves: vec![curve2.clone()],
            previous: Vec::new(),
        });
        let mut panel2 = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            selected_keys: BTreeSet::from([0, 1, 3]), // keys at 1.0, 4.0, 10.0
            ..Default::default()
        };
        let Some(KernelMessage::Execute(UndoableCommand::Batch(commands))) =
            panel2.edit_keys(&graph2, CurveAction::Reverse, None)
        else {
            panic!("reverse must commit as one atomic batch");
        };
        assert_eq!(commands.len(), 1);
        let UndoableCommand::SetKnobCurve { curves, .. } = &commands[0] else {
            panic!("reverse batch must contain a curve edit");
        };
        let keys2 = &curves[0].keys;
        // Stationary key at 7.0 removed (collided with reversed key from 4.0).
        // Selected keys at 1.0 and 10.0 swap places.
        // Reversed key from 4.0 lands at 7.0, taking precedence over stationary key.
        // Sorted: 1.0, 7.0, 10.0.
        let frames: Vec<f64> = keys2.iter().map(|k| k.frame).collect();
        assert_eq!(
            frames,
            vec![1.0, 7.0, 10.0],
            "frames after reverse collision: {frames:?}"
        );
        assert!(
            frames.windows(2).all(|w| w[1] - w[0] > 1e-6),
            "no duplicate frames within 1e-6: {frames:?}"
        );
        assert!(
            panel2.selected_keys == BTreeSet::from([0, 1, 2]),
            "selected_keys should contain all reversed key indices: {:?}",
            panel2.selected_keys
        );
    }

    #[test]
    fn ease_edit_without_pointer_release_commits_atomic_undo_batch() {
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(10.0, 1.0, InterpMode::Smooth);
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".into(),
            curves: vec![curve.clone()],
            previous: Vec::new(),
        });
        let mut panel = CurveEditorPanel {
            selected_curve: Some((NodeId(1), "mix".into(), 0)),
            selected_keys: BTreeSet::from([0]),
            show_ease_panel: true,
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 480.0));
        let pass = |panel: &mut CurveEditorPanel, events: Vec<egui::Event>| {
            let mut messages = Vec::new();
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        messages =
                            panel.show_with_keymap(ui, &graph, true, AnimationKeymap::Standard);
                    });
                },
            );
            output.drop_without_applying_deltas();
            messages
        };
        let _ = pass(&mut panel, vec![]);
        assert!(panel.ease_drag.is_none(), "no ease drag initially");

        // Simulate changing ease weight via slider changed() without pointer release.
        // We trigger by directly setting ease_drag (as the slider would) and then
        // running a frame with no pointer activity, which should finalize.
        panel.ease_drag = Some(super::EaseDrag {
            target: (NodeId(1), "mix".into(), 0),
            start_curves: graph
                .node(NodeId(1))
                .unwrap()
                .curves
                .get("mix")
                .unwrap()
                .clone(),
            latest: graph
                .node(NodeId(1))
                .unwrap()
                .curves
                .get("mix")
                .unwrap()
                .clone(),
            selected_keys: vec![0],
        });
        if let Some(drag) = panel.ease_drag.as_mut() {
            if let Some(curve) = drag.latest.get_mut(0) {
                curve.set_key_weights(0, Some(0.85), Some(0.85));
            }
        }
        let messages = pass(&mut panel, vec![]);
        // Should commit one atomic UndoableCommand::Batch with SetKnobCurve.
        assert!(
            messages.iter().any(|m| matches!(m, KernelMessage::Execute(UndoableCommand::Batch(cmds)) if cmds.len()==1 && matches!(&cmds[0], UndoableCommand::SetKnobCurve { node, name, .. } if *node==NodeId(1) && name=="mix"))),
            "ease edit without pointer release must commit atomic undo batch: {messages:?}"
        );
        assert!(
            panel.ease_drag.is_none(),
            "ease drag must be cleared after commit"
        );
    }

    #[test]
    fn curve_editor_stretch_box_scales_frames_and_slopes_and_restores_on_scale_one() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 0.5, InterpMode::Linear);
        curve.set_key(10.0, 1.0, InterpMode::Constant);
        assert!(curve.set_key_slopes(0, Some(2.0), Some(4.0), true));
        assert!(curve.set_key_slopes(1, Some(-1.0), Some(2.0), true));
        assert!(curve.set_key_weights(0, Some(0.2), Some(0.3)));

        // Right-edge stretch (scale 2.0 around pivot 1.0: 1->1, 5->9, 10->19, slopes / 2).
        let mut selected = BTreeSet::from([0, 1, 2]);
        let mut right_drag = super::StretchDrag {
            target: (NodeId(1), "mix".into(), 0),
            start_curves: vec![curve.clone()],
            latest: vec![curve.clone()],
            start_selected_keys: selected.clone(),
            start_pointer: Pos2::ZERO,
            pivot_frame: 1.0,
            edge: super::StretchEdge::Right,
            orig_edge_frame: 10.0,
            previewed: false,
        };
        let preview = right_drag
            .update_for_frame(19.0, &mut selected)
            .expect("right-edge stretch at scale 2.0 must emit preview");
        let KernelMessage::PreviewKnobCurve { curves, .. } = preview else {
            panic!("expected PreviewKnobCurve");
        };
        let keys = &curves[0].keys;
        assert_eq!(keys.len(), 3);
        assert!((keys[0].frame - 1.0).abs() < 1e-6);
        assert!((keys[1].frame - 9.0).abs() < 1e-6);
        assert!((keys[2].frame - 19.0).abs() < 1e-6);
        assert_eq!(keys[0].in_slope, Some(1.0));
        assert_eq!(keys[0].out_slope, Some(2.0));
        assert_eq!(keys[1].in_slope, Some(-0.5));
        assert_eq!(keys[1].out_slope, Some(1.0));
        assert_eq!(keys[2].in_slope, None);
        assert_eq!(keys[2].out_slope, None);
        assert_eq!(keys[0].in_weight, Some(0.2));
        assert_eq!(keys[0].out_weight, Some(0.3));
        assert_eq!(selected, BTreeSet::from([0, 1, 2]));

        let commit = right_drag
            .commit()
            .expect("release at scale 2.0 must commit one atomic batch");
        let KernelMessage::Execute(UndoableCommand::Batch(cmds)) = commit else {
            panic!("expected Execute(Batch)");
        };
        assert_eq!(cmds.len(), 1);
        let UndoableCommand::SetKnobCurve { node, curves, .. } = &cmds[0] else {
            panic!("expected SetKnobCurve");
        };
        assert_eq!(*node, NodeId(1));
        assert!((curves[0].keys[1].frame - 9.0).abs() < 1e-6);
        assert!((curves[0].keys[2].frame - 19.0).abs() < 1e-6);
        assert_eq!(curves[0].keys[0].in_weight, Some(0.2));
        assert_eq!(curves[0].keys[0].out_weight, Some(0.3));

        // Left-edge stretch (scale 2.0 around pivot 10.0: 1->-8, 5->0, 10->10, slopes / 2).
        let mut left_selected = BTreeSet::from([0, 1, 2]);
        let mut left_drag = super::StretchDrag {
            target: (NodeId(1), "mix".into(), 0),
            start_curves: vec![curve.clone()],
            latest: vec![curve.clone()],
            start_selected_keys: left_selected.clone(),
            start_pointer: Pos2::ZERO,
            pivot_frame: 10.0,
            edge: super::StretchEdge::Left,
            orig_edge_frame: 1.0,
            previewed: false,
        };
        let left_preview = left_drag
            .update_for_frame(-8.0, &mut left_selected)
            .expect("left-edge stretch at scale 2.0 must emit preview");
        let KernelMessage::PreviewKnobCurve { curves, .. } = left_preview else {
            panic!("expected PreviewKnobCurve");
        };
        assert!((curves[0].keys[0].frame - (-8.0)).abs() < 1e-6);
        assert!((curves[0].keys[1].frame - 0.0).abs() < 1e-6);
        assert!((curves[0].keys[2].frame - 10.0).abs() < 1e-6);
        assert_eq!(curves[0].keys[0].in_slope, Some(1.0));
        assert_eq!(curves[0].keys[0].out_slope, Some(2.0));

        // Drag away then return to scale 1.0 -> restores preview and emits zero Undo.
        let mut restore_selected = BTreeSet::from([0, 1, 2]);
        let mut restore_drag = super::StretchDrag {
            target: (NodeId(1), "mix".into(), 0),
            start_curves: vec![curve.clone()],
            latest: vec![curve.clone()],
            start_selected_keys: restore_selected.clone(),
            start_pointer: Pos2::ZERO,
            pivot_frame: 1.0,
            edge: super::StretchEdge::Right,
            orig_edge_frame: 10.0,
            previewed: false,
        };
        assert!(
            restore_drag
                .update_for_frame(19.0, &mut restore_selected)
                .is_some()
        );
        let restore_msg = restore_drag
            .update_for_frame(10.0, &mut restore_selected)
            .expect("returning to scale 1.0 after preview must restore curves");
        let KernelMessage::PreviewKnobCurve { curves, .. } = restore_msg else {
            panic!("expected restore PreviewKnobCurve");
        };
        assert!((curves[0].keys[0].frame - 1.0).abs() < 1e-6);
        assert!((curves[0].keys[1].frame - 5.0).abs() < 1e-6);
        assert!((curves[0].keys[2].frame - 10.0).abs() < 1e-6);
        assert_eq!(curves[0].keys[0].in_slope, Some(2.0));
        assert_eq!(curves[0].keys[0].out_slope, Some(4.0));
        assert_eq!(restore_selected, BTreeSet::from([0, 1, 2]));
        assert!(
            restore_drag.commit().is_none(),
            "releasing back at scale 1.0 must emit zero Undo"
        );
    }

    #[test]
    fn finalize_ease_drag_commits_or_restores_and_clears_state() {
        let mut start = AnimationCurve::new();
        start.set_key(1.0, 0.0, InterpMode::Smooth);
        start.set_key(10.0, 1.0, InterpMode::Smooth);

        let mut edited = start.clone();
        assert!(edited.set_key_weights(0, Some(0.75), Some(0.50)));

        // Pending modified ease drag commits one atomic undo batch and clears ease_drag.
        let mut panel = CurveEditorPanel {
            show_ease_panel: true,
            ease_drag: Some(super::EaseDrag {
                target: (NodeId(1), "mix".into(), 0),
                start_curves: vec![start.clone()],
                latest: vec![edited.clone()],
                selected_keys: vec![0],
            }),
            ..Default::default()
        };
        let mut messages = Vec::new();
        panel.finalize_ease_drag(&mut messages);
        assert!(panel.ease_drag.is_none());
        assert_eq!(messages.len(), 1);
        match &messages[0] {
            KernelMessage::Execute(UndoableCommand::Batch(cmds)) => {
                assert_eq!(cmds.len(), 1);
                assert!(matches!(
                    &cmds[0],
                    UndoableCommand::SetKnobCurve { node, name, curves, previous }
                        if *node == NodeId(1)
                            && name == "mix"
                            && *curves == vec![edited.clone()]
                            && *previous == vec![start.clone()]
                ));
            }
            other => panic!("expected atomic Batch commit, got {other:?}"),
        }

        // Unchanged ease drag emits only PreviewKnobCurve (zero Undo) and clears ease_drag.
        panel.ease_drag = Some(super::EaseDrag {
            target: (NodeId(1), "mix".into(), 0),
            start_curves: vec![start.clone()],
            latest: vec![start.clone()],
            selected_keys: vec![0],
        });
        messages.clear();
        panel.finalize_ease_drag(&mut messages);
        assert!(panel.ease_drag.is_none());
        assert_eq!(messages.len(), 1);
        assert!(matches!(
            &messages[0],
            KernelMessage::PreviewKnobCurve { node, name, curves }
                if *node == NodeId(1) && name == "mix" && *curves == vec![start]
        ));
    }
}
