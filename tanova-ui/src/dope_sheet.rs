//! Interactive Dope Sheet for numeric `[K]` knob curves and `Roto` shape keys.
//!
//! The panel never mutates application state directly. During a drag it emits
//! `PreviewKnobCurve` and `PreviewKnob` messages for live Viewer feedback, and
//! on release it commits one atomic `UndoableCommand::Batch` covering every
//! touched numeric knob and Roto document.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Ui, Vec2};

use tanova_kernel::{AnimationCurve, KernelMessage, Keyframe, KnobValue, NodeId, UndoableCommand};
use tanova_render::{RotoDocument, RotoShapeOp};

use crate::canvas::{GraphMirror, printable_node_label};

const DEFAULT_FRAME_MIN: f64 = 1.0;
const DEFAULT_FRAME_MAX: f64 = 100.0;
const MIN_FRAME_SPAN: f64 = 1.0;
const FRAME_KEY_SCALE: f64 = 1000.0;
const FRAME_KEY_MATCH_EPSILON: f64 = 1e-4;
const VISIBLE_FRAME_EPSILON: f64 = 1e-6;

const LIST_WIDTH: f32 = 170.0;
const RULER_HEIGHT: f32 = 24.0;
const SUMMARY_HEIGHT: f32 = 22.0;
const ROW_HEIGHT: f32 = 22.0;
const KEY_HIT_RADIUS: f32 = 8.5;
const RANGE_HANDLE_HIT: f32 = 7.0;
const UNSELECTED_DIAMOND_HALF: f32 = 4.5;
const SELECTED_DIAMOND_HALF: f32 = 6.0;
const SELECTED_HALO_HALF: f32 = 8.5;
const SELECTED_ACCENT_RGB: (u8, u8, u8) = (255, 148, 36);
const UNSELECTED_OUTLINE_RGB: (u8, u8, u8) = (12, 14, 18);

const FRAME_STEPS: &[f64] = &[1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0];
const TARGET_GRID_SPACING: f32 = 56.0;

/// Target of one track in the Dope Sheet.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum DopeTrackTarget {
    /// One channel of a numeric animated knob on a node.
    NumericCurve {
        node: NodeId,
        knob: String,
        channel: usize,
    },
    /// One animated Roto shape inside a Roto node's `roto_data` document.
    RotoShape { node: NodeId, shape_index: usize },
}

/// One visible track row in the Dope Sheet.
#[derive(Debug, Clone, PartialEq)]
pub struct DopeTrack {
    pub target: DopeTrackTarget,
    pub label: String,
    pub node_id: NodeId,
    pub is_roto: bool,
    pub frames: Vec<f64>,
}

/// Which nodes contribute tracks to the Dope Sheet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DopeFilterMode {
    /// Every animated numeric curve and animated Roto shape in the graph.
    #[default]
    AllAnimated,
    /// Only nodes in the canvas selection.
    SelectedOnly,
}

/// Stable identity of one keyframe diamond.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DopeKeyId {
    pub target: DopeTrackTarget,
    pub frame_key: i64,
}

#[derive(Clone)]
struct NumericDragSource {
    node: NodeId,
    knob: String,
    previous: Vec<AnimationCurve>,
    selected: BTreeMap<usize, BTreeSet<i64>>,
}

#[derive(Clone)]
struct RotoDragSource {
    node: NodeId,
    knob: String,
    previous: KnobValue,
    document: RotoDocument,
    selected: BTreeMap<usize, BTreeSet<i64>>,
}

#[derive(Clone, Default)]
struct DragSnapshot {
    numeric: Vec<NumericDragSource>,
    roto: Vec<RotoDragSource>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum DragTransform {
    Slide { delta: f64 },
    Scale { pivot: f64, scale: f64 },
}

impl DragTransform {
    fn apply_frame(self, frame: f64) -> f64 {
        match self {
            DragTransform::Slide { delta } => {
                if delta.abs() <= 1e-9 {
                    frame
                } else {
                    frame + delta
                }
            }
            DragTransform::Scale { pivot, scale } => {
                if (scale - 1.0).abs() <= 1e-9 {
                    frame
                } else {
                    pivot + (frame - pivot) * scale
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScaleEdge {
    Left,
    Right,
}

enum DragKind {
    Slide,
    Scale {
        edge: ScaleEdge,
        pivot: f64,
        orig_lo: f64,
        orig_hi: f64,
        grab_offset: f64,
    },
}

struct DopeDrag {
    kind: DragKind,
    start_pointer: Pos2,
    start_selected: BTreeSet<DopeKeyId>,
    snapshot: DragSnapshot,
    transform: DragTransform,
    previewed_numeric: BTreeSet<(NodeId, String)>,
    previewed_roto: BTreeSet<NodeId>,
}

struct Marquee {
    start: Pos2,
    current: Pos2,
    original_selection: BTreeSet<DopeKeyId>,
}

struct NumericUpdate {
    node: NodeId,
    knob: String,
    previous: Vec<AnimationCurve>,
    curves: Vec<AnimationCurve>,
}

struct RotoUpdate {
    node: NodeId,
    knob: String,
    previous: KnobValue,
    value: KnobValue,
}

#[derive(Default)]
struct DragOutcome {
    numeric: Vec<NumericUpdate>,
    roto: Vec<RotoUpdate>,
}

/// State for the interactive Dope Sheet panel.
pub struct DopeSheetPanel {
    /// Track filter mode.
    pub filter_mode: DopeFilterMode,
    /// Selected keyframe diamonds across visible tracks.
    pub selected_keys: BTreeSet<DopeKeyId>,
    /// Visible frame range start.
    pub frame_min: f64,
    /// Visible frame range end.
    pub frame_max: f64,
    track_scroll: f32,
    drag: Option<DopeDrag>,
    marquee: Option<Marquee>,
    panning: bool,
    ruler_dragging: bool,
    ruler_last_frame: Option<i64>,
}

impl Default for DopeSheetPanel {
    fn default() -> Self {
        Self {
            filter_mode: DopeFilterMode::AllAnimated,
            selected_keys: BTreeSet::new(),
            frame_min: DEFAULT_FRAME_MIN,
            frame_max: DEFAULT_FRAME_MAX,
            track_scroll: 0.0,
            drag: None,
            marquee: None,
            panning: false,
            ruler_dragging: false,
            ruler_last_frame: None,
        }
    }
}

fn channel_suffix(index: usize) -> String {
    match index {
        0 => "R".to_string(),
        1 => "G".to_string(),
        2 => "B".to_string(),
        3 => "A".to_string(),
        other => format!("ch{other}"),
    }
}

fn sort_frames(frames: &mut Vec<f64>) {
    frames.retain(|frame| frame.is_finite());
    frames.sort_by(f64::total_cmp);
    frames.dedup_by(|a, b| (*a - *b).abs() < FRAME_KEY_MATCH_EPSILON);
}

fn quantize_frame_key(frame: f64) -> i64 {
    (frame * FRAME_KEY_SCALE).round() as i64
}

fn frame_key_to_frame(frame_key: i64) -> f64 {
    frame_key as f64 / FRAME_KEY_SCALE
}

fn frame_matches_key(frame: f64, frame_key: i64) -> bool {
    frame.is_finite()
        && (quantize_frame_key(frame) == frame_key
            || (frame - frame_key_to_frame(frame_key)).abs() <= FRAME_KEY_MATCH_EPSILON)
}

fn frame_is_visible(frame: f64, frame_min: f64, frame_max: f64) -> bool {
    frame.is_finite()
        && frame >= frame_min - VISIBLE_FRAME_EPSILON
        && frame <= frame_max + VISIBLE_FRAME_EPSILON
}

fn frame_matches_selected(frame: f64, selected: &BTreeSet<i64>) -> bool {
    selected
        .iter()
        .any(|frame_key| frame_matches_key(frame, *frame_key))
}

fn format_frame_label(frame: f64) -> String {
    if (frame - frame.round()).abs() <= 1e-6 {
        format!("{:.0}", frame)
    } else {
        let text = format!("{:.3}", frame);
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Collects deterministic track rows from the graph mirror.
///
/// Rows are ordered by a reload-stable key instead of node ID, so saving and
/// reopening a `.tnv` file (which reassigns sequential IDs) keeps the same
/// vertical order. Channels keep `R -> G -> B -> A` order within a knob, and
/// Roto shapes keep `Shape 1 -> Shape 2 -> ...` order within a node.
pub fn collect_tracks(
    graph: &GraphMirror,
    selected_nodes: &HashSet<NodeId>,
    filter_mode: DopeFilterMode,
) -> Vec<DopeTrack> {
    let mut nodes: Vec<_> = graph.nodes().iter().collect();
    nodes.sort_by_key(|node| node.id.0);
    let effective_selected: HashSet<NodeId> = selected_nodes
        .iter()
        .map(|id| graph.resolve_clone_root(*id).unwrap_or(*id))
        .collect();
    type TrackSortKey = (String, String, bool, String, usize, u64);
    let mut keyed: Vec<(TrackSortKey, DopeTrack)> = Vec::new();
    for node in nodes {
        if filter_mode == DopeFilterMode::SelectedOnly && !effective_selected.contains(&node.id) {
            continue;
        }
        if node.clone_source.is_some() {
            continue;
        }
        let display_title = node.display_title();
        let title_sort = display_title.to_ascii_lowercase();
        let kind_sort = node.kind.to_ascii_lowercase();
        let title = printable_node_label(&display_title);
        for (knob, curves) in &node.curves {
            for (channel, curve) in curves.iter().enumerate() {
                if curve.keys.is_empty() {
                    continue;
                }
                let mut frames: Vec<f64> = curve.keys.iter().map(|key| key.frame).collect();
                sort_frames(&mut frames);
                if frames.is_empty() {
                    continue;
                }
                let label = if curves.len() > 1 {
                    format!("{title}.{knob}.{}", channel_suffix(channel))
                } else {
                    format!("{title}.{knob}")
                };
                let sort_key = (
                    title_sort.clone(),
                    kind_sort.clone(),
                    false,
                    knob.to_ascii_lowercase(),
                    channel,
                    node.id.0,
                );
                keyed.push((
                    sort_key,
                    DopeTrack {
                        target: DopeTrackTarget::NumericCurve {
                            node: node.id,
                            knob: knob.clone(),
                            channel,
                        },
                        label: printable_node_label(&label),
                        node_id: node.id,
                        is_roto: false,
                        frames,
                    },
                ));
            }
        }
        if node.kind == "Roto"
            && let Some(KnobValue::Text(text)) = node.knobs.get("roto_data")
        {
            let document = RotoDocument::decode(text);
            for (shape_index, shape) in document.shapes.iter().enumerate() {
                if !shape.animated || shape.keyframes.is_empty() {
                    continue;
                }
                let mut frames: Vec<f64> = shape.keyframes.iter().map(|key| key.frame).collect();
                sort_frames(&mut frames);
                if frames.is_empty() {
                    continue;
                }
                let op = match shape.op {
                    RotoShapeOp::Add => "Add",
                    RotoShapeOp::Subtract => "Hole",
                };
                let label = format!("{title} Shape {} [{op}]", shape_index + 1);
                let sort_key = (
                    title_sort.clone(),
                    kind_sort.clone(),
                    true,
                    String::new(),
                    shape_index,
                    node.id.0,
                );
                keyed.push((
                    sort_key,
                    DopeTrack {
                        target: DopeTrackTarget::RotoShape {
                            node: node.id,
                            shape_index,
                        },
                        label: printable_node_label(&label),
                        node_id: node.id,
                        is_roto: true,
                        frames,
                    },
                ));
            }
        }
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, track)| track).collect()
}

fn keys_at_frame(tracks: &[DopeTrack], frame_key: i64) -> Vec<DopeKeyId> {
    let mut ids = Vec::new();
    for track in tracks {
        let matched = track
            .frames
            .iter()
            .any(|frame| frame.is_finite() && quantize_frame_key(*frame) == frame_key);
        if matched {
            ids.push(DopeKeyId {
                target: track.target.clone(),
                frame_key,
            });
        }
    }
    ids
}

fn track_has_selected_keys(track: &DopeTrack, selected: &BTreeSet<DopeKeyId>) -> bool {
    track.frames.iter().any(|frame| {
        frame.is_finite()
            && selected.contains(&DopeKeyId {
                target: track.target.clone(),
                frame_key: quantize_frame_key(*frame),
            })
    })
}

fn track_row_at(tracks_rect: Rect, scroll: f32, y: f32, count: usize) -> Option<usize> {
    if y < tracks_rect.top() || y > tracks_rect.bottom() {
        return None;
    }
    (0..count).find(|&index| {
        let (top, bottom) = row_bounds(tracks_rect, scroll, index);
        y >= top && y < bottom
    })
}

fn summary_frames(tracks: &[DopeTrack]) -> Vec<(i64, f64)> {
    let mut map: BTreeMap<i64, f64> = BTreeMap::new();
    for track in tracks {
        for &frame in &track.frames {
            if !frame.is_finite() {
                continue;
            }
            let frame_key = quantize_frame_key(frame);
            map.entry(frame_key).or_insert(frame);
        }
    }
    map.into_iter().collect()
}

fn transform_channel(
    curve: &AnimationCurve,
    selected: &BTreeSet<i64>,
    transform: DragTransform,
) -> AnimationCurve {
    let mut moved: Vec<Keyframe> = Vec::new();
    let mut stationary: Vec<Keyframe> = Vec::new();
    for key in &curve.keys {
        if frame_matches_selected(key.frame, selected) {
            let mut moved_key = key.clone();
            moved_key.frame = transform.apply_frame(key.frame);
            if !moved
                .iter()
                .any(|other| (other.frame - moved_key.frame).abs() <= FRAME_KEY_MATCH_EPSILON)
            {
                moved.push(moved_key);
            }
        } else {
            stationary.push(key.clone());
        }
    }
    let mut keys: Vec<Keyframe> = stationary
        .into_iter()
        .filter(|key| {
            !moved
                .iter()
                .any(|moved_key| (moved_key.frame - key.frame).abs() <= FRAME_KEY_MATCH_EPSILON)
        })
        .collect();
    keys.extend(moved);
    keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
    AnimationCurve { keys }
}

fn evaluate_snapshot(snapshot: &DragSnapshot, transform: DragTransform) -> DragOutcome {
    let mut outcome = DragOutcome::default();
    for source in &snapshot.numeric {
        let mut curves = source.previous.clone();
        for (channel, selected) in &source.selected {
            if let Some(curve) = curves.get_mut(*channel) {
                *curve = transform_channel(curve, selected, transform);
            }
        }
        if curves != source.previous {
            outcome.numeric.push(NumericUpdate {
                node: source.node,
                knob: source.knob.clone(),
                previous: source.previous.clone(),
                curves,
            });
        }
    }
    for source in &snapshot.roto {
        let mut document = source.document.clone();
        let mut changed = false;
        for (shape_index, selected) in &source.selected {
            let Some(shape) = document.shapes.get_mut(*shape_index) else {
                continue;
            };
            let selected_frames: Vec<f64> = shape
                .keyframes
                .iter()
                .map(|key| key.frame)
                .filter(|frame| frame_matches_selected(*frame, selected))
                .collect();
            if selected_frames.is_empty() {
                continue;
            }
            let did_change = match transform {
                DragTransform::Slide { delta } => shape.move_keys_by_frame(&selected_frames, delta),
                DragTransform::Scale { pivot, scale } => {
                    shape.scale_keys_around(&selected_frames, pivot, scale)
                }
            };
            changed |= did_change;
        }
        if changed {
            let previous_text = match &source.previous {
                KnobValue::Text(text) => text.as_str(),
                _ => "",
            };
            let new_text = document.encode();
            if new_text != previous_text {
                outcome.roto.push(RotoUpdate {
                    node: source.node,
                    knob: source.knob.clone(),
                    previous: source.previous.clone(),
                    value: KnobValue::Text(new_text),
                });
            }
        }
    }
    outcome
}

fn preview_messages(outcome: &DragOutcome) -> Vec<KernelMessage> {
    let mut messages = Vec::new();
    for update in &outcome.numeric {
        messages.push(KernelMessage::PreviewKnobCurve {
            node: update.node,
            name: update.knob.clone(),
            curves: update.curves.clone(),
        });
    }
    for update in &outcome.roto {
        messages.push(KernelMessage::PreviewKnob {
            node: update.node,
            knob: update.knob.clone(),
            value: update.value.clone(),
        });
    }
    messages
}

fn commit_messages(outcome: &DragOutcome) -> Vec<KernelMessage> {
    let mut commands = Vec::new();
    for update in &outcome.numeric {
        commands.push(UndoableCommand::SetKnobCurve {
            node: update.node,
            name: update.knob.clone(),
            curves: update.curves.clone(),
            previous: update.previous.clone(),
        });
    }
    for update in &outcome.roto {
        commands.push(UndoableCommand::SetKnob {
            node: update.node,
            knob: update.knob.clone(),
            value: update.value.clone(),
            previous: update.previous.clone(),
        });
    }
    if commands.is_empty() {
        Vec::new()
    } else {
        vec![KernelMessage::Execute(UndoableCommand::Batch(commands))]
    }
}

fn restore_preview_messages(
    drag: &DopeDrag,
    numeric_targets: &BTreeSet<(NodeId, String)>,
    roto_targets: &BTreeSet<NodeId>,
) -> Vec<KernelMessage> {
    let mut messages = Vec::new();
    for target in numeric_targets {
        if let Some(source) = drag
            .snapshot
            .numeric
            .iter()
            .find(|source| source.node == target.0 && source.knob == target.1)
        {
            messages.push(KernelMessage::PreviewKnobCurve {
                node: source.node,
                name: source.knob.clone(),
                curves: source.previous.clone(),
            });
        }
    }
    for node in roto_targets {
        if let Some(source) = drag
            .snapshot
            .roto
            .iter()
            .find(|source| source.node == *node)
        {
            messages.push(KernelMessage::PreviewKnob {
                node: source.node,
                knob: source.knob.clone(),
                value: source.previous.clone(),
            });
        }
    }
    messages
}

fn changed_targets(outcome: &DragOutcome) -> (BTreeSet<(NodeId, String)>, BTreeSet<NodeId>) {
    let numeric = outcome
        .numeric
        .iter()
        .map(|update| (update.node, update.knob.clone()))
        .collect();
    let roto = outcome.roto.iter().map(|update| update.node).collect();
    (numeric, roto)
}

impl DopeSheetPanel {
    /// Returns `true` while a keyframe slide or range scale drag is active.
    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Cancels any active gesture and returns restore preview messages when a
    /// drag had already changed the live mirror.
    pub fn cancel_gesture(&mut self) -> Vec<KernelMessage> {
        self.marquee = None;
        self.panning = false;
        self.ruler_dragging = false;
        self.ruler_last_frame = None;
        let Some(drag) = self.drag.take() else {
            return Vec::new();
        };
        let messages =
            restore_preview_messages(&drag, &drag.previewed_numeric, &drag.previewed_roto);
        self.selected_keys = drag.start_selected;
        messages
    }

    /// Fits the visible frame range around all keys of `tracks`, falling back
    /// to the timeline range when no tracks are present.
    pub fn fit_view(&mut self, tracks: &[DopeTrack], timeline_start: i64, timeline_end: i64) {
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for track in tracks {
            for &frame in &track.frames {
                if frame.is_finite() {
                    min = min.min(frame);
                    max = max.max(frame);
                }
            }
        }
        if !min.is_finite() || !max.is_finite() {
            let lo = timeline_start.min(timeline_end) as f64;
            let hi = timeline_start.max(timeline_end) as f64;
            min = lo;
            max = hi;
        }
        let span = (max - min).abs().max(1.0);
        let pad = (span * 0.15).max(2.0);
        self.frame_min = min - pad;
        self.frame_max = max + pad;
        if self.frame_max - self.frame_min < MIN_FRAME_SPAN {
            let mid = (self.frame_min + self.frame_max) * 0.5;
            self.frame_min = mid - MIN_FRAME_SPAN * 0.5;
            self.frame_max = mid + MIN_FRAME_SPAN * 0.5;
        }
    }

    /// Slides every selected key by `delta_frames` relative to `graph` and
    /// returns the single atomic commit message.
    pub fn slide_selected_keys(
        &mut self,
        graph: &GraphMirror,
        delta_frames: f64,
    ) -> Vec<KernelMessage> {
        if !delta_frames.is_finite() || delta_frames.abs() < 1e-6 {
            return Vec::new();
        }
        let snapshot = self.build_snapshot(graph);
        if snapshot.numeric.is_empty() && snapshot.roto.is_empty() {
            return Vec::new();
        }
        let transform = DragTransform::Slide {
            delta: delta_frames.round(),
        };
        let outcome = evaluate_snapshot(&snapshot, transform);
        let start_selected = self.selected_keys.clone();
        self.selected_keys = start_selected
            .into_iter()
            .map(|mut key| {
                key.frame_key =
                    quantize_frame_key(transform.apply_frame(frame_key_to_frame(key.frame_key)));
                key
            })
            .collect();
        commit_messages(&outcome)
    }

    /// Deletes every selected key across numeric curves and Roto shapes in one
    /// atomic commit, keeping at least one key per curve or shape.
    pub fn delete_selected_keys(&mut self, graph: &GraphMirror) -> Vec<KernelMessage> {
        if self.selected_keys.is_empty() {
            return Vec::new();
        }
        let mut numeric_groups: BTreeMap<(NodeId, String), BTreeMap<usize, BTreeSet<i64>>> =
            BTreeMap::new();
        let mut roto_groups: BTreeMap<NodeId, BTreeMap<usize, BTreeSet<i64>>> = BTreeMap::new();
        for key_id in &self.selected_keys {
            match &key_id.target {
                DopeTrackTarget::NumericCurve {
                    node,
                    knob,
                    channel,
                } => {
                    numeric_groups
                        .entry((*node, knob.clone()))
                        .or_default()
                        .entry(*channel)
                        .or_default()
                        .insert(key_id.frame_key);
                }
                DopeTrackTarget::RotoShape { node, shape_index } => {
                    roto_groups
                        .entry(*node)
                        .or_default()
                        .entry(*shape_index)
                        .or_default()
                        .insert(key_id.frame_key);
                }
            }
        }
        let mut commands = Vec::new();
        for ((node, knob), channels) in numeric_groups {
            let Some(previous) = graph
                .node(node)
                .and_then(|candidate| candidate.curves.get(&knob))
                .cloned()
            else {
                continue;
            };
            let mut curves = previous.clone();
            for (channel, frames) in channels {
                let Some(curve) = curves.get_mut(channel) else {
                    continue;
                };
                let remaining: Vec<Keyframe> = curve
                    .keys
                    .iter()
                    .filter(|key| !frame_matches_selected(key.frame, &frames))
                    .cloned()
                    .collect();
                if remaining.is_empty() {
                    if curve.keys.len() > 1 {
                        curve.keys.truncate(1);
                    }
                } else {
                    curve.keys = remaining;
                }
            }
            if curves != previous {
                commands.push(UndoableCommand::SetKnobCurve {
                    node,
                    name: knob,
                    curves,
                    previous,
                });
            }
        }
        for (node, shapes) in roto_groups {
            let Some(previous) = graph
                .node(node)
                .and_then(|candidate| candidate.knobs.get("roto_data"))
                .cloned()
            else {
                continue;
            };
            let text = match &previous {
                KnobValue::Text(text) => text.clone(),
                _ => continue,
            };
            let mut document = RotoDocument::decode(&text);
            let mut changed = false;
            for (shape_index, frames) in shapes {
                let Some(shape) = document.shapes.get_mut(shape_index) else {
                    continue;
                };
                let selected_frames: Vec<f64> = shape
                    .keyframes
                    .iter()
                    .map(|key| key.frame)
                    .filter(|frame| frame_matches_selected(*frame, &frames))
                    .collect();
                if selected_frames.is_empty() {
                    continue;
                }
                changed |= shape.remove_keys_by_frame(&selected_frames);
            }
            if changed {
                let new_text = document.encode();
                if new_text != text {
                    commands.push(UndoableCommand::SetKnob {
                        node,
                        knob: "roto_data".to_string(),
                        value: KnobValue::Text(new_text),
                        previous,
                    });
                }
            }
        }
        self.selected_keys.clear();
        if commands.is_empty() {
            Vec::new()
        } else {
            vec![KernelMessage::Execute(UndoableCommand::Batch(commands))]
        }
    }

    fn build_snapshot(&self, graph: &GraphMirror) -> DragSnapshot {
        let mut numeric_groups: BTreeMap<(NodeId, String), BTreeMap<usize, BTreeSet<i64>>> =
            BTreeMap::new();
        let mut roto_groups: BTreeMap<NodeId, BTreeMap<usize, BTreeSet<i64>>> = BTreeMap::new();
        for key_id in &self.selected_keys {
            match &key_id.target {
                DopeTrackTarget::NumericCurve {
                    node,
                    knob,
                    channel,
                } => {
                    numeric_groups
                        .entry((*node, knob.clone()))
                        .or_default()
                        .entry(*channel)
                        .or_default()
                        .insert(key_id.frame_key);
                }
                DopeTrackTarget::RotoShape { node, shape_index } => {
                    roto_groups
                        .entry(*node)
                        .or_default()
                        .entry(*shape_index)
                        .or_default()
                        .insert(key_id.frame_key);
                }
            }
        }
        let mut numeric = Vec::new();
        for ((node, knob), selected) in numeric_groups {
            if let Some(curves) = graph
                .node(node)
                .and_then(|candidate| candidate.curves.get(&knob))
            {
                numeric.push(NumericDragSource {
                    node,
                    knob,
                    previous: curves.clone(),
                    selected,
                });
            }
        }
        let mut roto = Vec::new();
        for (node, selected) in roto_groups {
            let Some(previous) = graph
                .node(node)
                .and_then(|candidate| candidate.knobs.get("roto_data"))
                .cloned()
            else {
                continue;
            };
            let text = match &previous {
                KnobValue::Text(text) => text.clone(),
                _ => continue,
            };
            roto.push(RotoDragSource {
                node,
                knob: "roto_data".to_string(),
                previous,
                document: RotoDocument::decode(&text),
                selected,
            });
        }
        DragSnapshot { numeric, roto }
    }

    fn selected_frame_span(&self) -> Option<(f64, f64)> {
        if self.selected_keys.len() < 2 {
            return None;
        }
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for key in &self.selected_keys {
            let frame = frame_key_to_frame(key.frame_key);
            min = min.min(frame);
            max = max.max(frame);
        }
        if !min.is_finite() || !max.is_finite() || max - min <= 1e-6 {
            None
        } else {
            Some((min, max))
        }
    }

    fn start_slide_drag(&mut self, graph: &GraphMirror, start_pointer: Pos2) {
        if self.selected_keys.is_empty() {
            return;
        }
        let snapshot = self.build_snapshot(graph);
        if snapshot.numeric.is_empty() && snapshot.roto.is_empty() {
            return;
        }
        self.marquee = None;
        self.drag = Some(DopeDrag {
            kind: DragKind::Slide,
            start_pointer,
            start_selected: self.selected_keys.clone(),
            snapshot,
            transform: DragTransform::Slide { delta: 0.0 },
            previewed_numeric: BTreeSet::new(),
            previewed_roto: BTreeSet::new(),
        });
    }

    fn start_scale_drag(&mut self, graph: &GraphMirror, pointer_frame: f64, edge: ScaleEdge) {
        let Some((lo, hi)) = self.selected_frame_span() else {
            return;
        };
        if !pointer_frame.is_finite() {
            return;
        }
        let snapshot = self.build_snapshot(graph);
        if snapshot.numeric.is_empty() && snapshot.roto.is_empty() {
            return;
        }
        let (pivot, grab_offset) = match edge {
            ScaleEdge::Right => (lo, hi - pointer_frame),
            ScaleEdge::Left => (hi, lo - pointer_frame),
        };
        self.marquee = None;
        self.drag = Some(DopeDrag {
            kind: DragKind::Scale {
                edge,
                pivot,
                orig_lo: lo,
                orig_hi: hi,
                grab_offset,
            },
            start_pointer: Pos2::ZERO,
            start_selected: self.selected_keys.clone(),
            snapshot,
            transform: DragTransform::Scale { pivot, scale: 1.0 },
            previewed_numeric: BTreeSet::new(),
            previewed_roto: BTreeSet::new(),
        });
    }

    fn update_active_drag(
        &mut self,
        pointer: Pos2,
        frames_per_px: f64,
        pointer_frame: f64,
    ) -> Vec<KernelMessage> {
        let Some(drag) = self.drag.as_mut() else {
            return Vec::new();
        };
        let transform = match drag.kind {
            DragKind::Slide => {
                let delta = (f64::from(pointer.x - drag.start_pointer.x) * frames_per_px).round();
                DragTransform::Slide { delta }
            }
            DragKind::Scale {
                edge,
                pivot,
                orig_lo,
                orig_hi,
                grab_offset,
            } => {
                let new_edge = pointer_frame + grab_offset;
                let raw_scale = match edge {
                    ScaleEdge::Right => {
                        let span = orig_hi - pivot;
                        if span > 1e-6 {
                            (new_edge - pivot) / span
                        } else {
                            1.0
                        }
                    }
                    ScaleEdge::Left => {
                        let span = pivot - orig_lo;
                        if span > 1e-6 {
                            (pivot - new_edge) / span
                        } else {
                            1.0
                        }
                    }
                };
                let scale = if raw_scale.is_finite() {
                    raw_scale.max(0.05)
                } else {
                    1.0
                };
                DragTransform::Scale { pivot, scale }
            }
        };
        if transform == drag.transform {
            return Vec::new();
        }
        drag.transform = transform;
        let outcome = evaluate_snapshot(&drag.snapshot, transform);
        let (changed_numeric, changed_roto) = changed_targets(&outcome);
        let restored_numeric: BTreeSet<(NodeId, String)> = drag
            .previewed_numeric
            .difference(&changed_numeric)
            .cloned()
            .collect();
        let restored_roto: BTreeSet<NodeId> = drag
            .previewed_roto
            .difference(&changed_roto)
            .copied()
            .collect();
        let mut messages = restore_preview_messages(drag, &restored_numeric, &restored_roto);
        messages.extend(preview_messages(&outcome));
        drag.previewed_numeric = changed_numeric;
        drag.previewed_roto = changed_roto;
        let start_selected = drag.start_selected.clone();
        self.selected_keys = start_selected
            .into_iter()
            .map(|mut key| {
                key.frame_key =
                    quantize_frame_key(transform.apply_frame(frame_key_to_frame(key.frame_key)));
                key
            })
            .collect();
        messages
    }

    fn release_active_drag(&mut self) -> Vec<KernelMessage> {
        let Some(drag) = self.drag.take() else {
            return Vec::new();
        };
        let outcome = evaluate_snapshot(&drag.snapshot, drag.transform);
        let (changed_numeric, changed_roto) = changed_targets(&outcome);
        let restored_numeric: BTreeSet<(NodeId, String)> = drag
            .previewed_numeric
            .difference(&changed_numeric)
            .cloned()
            .collect();
        let restored_roto: BTreeSet<NodeId> = drag
            .previewed_roto
            .difference(&changed_roto)
            .copied()
            .collect();
        let mut messages = restore_preview_messages(&drag, &restored_numeric, &restored_roto);
        messages.extend(commit_messages(&outcome));
        messages
    }

    fn frame_to_x(&self, grid: Rect, frame: f64) -> f32 {
        let span = (self.frame_max - self.frame_min).max(MIN_FRAME_SPAN);
        let t = ((frame - self.frame_min) / span) as f32;
        grid.left() + t * grid.width()
    }

    fn x_to_frame(&self, grid: Rect, x: f32) -> f64 {
        let span = (self.frame_max - self.frame_min).max(MIN_FRAME_SPAN);
        let width = grid.width().max(1.0);
        let t = f64::from(((x - grid.left()) / width).clamp(0.0, 1.0));
        self.frame_min + t * span
    }

    fn telemetry_text(&self, tracks: &[DopeTrack]) -> String {
        if let Some(drag) = &self.drag {
            return match drag.transform {
                DragTransform::Slide { delta } => {
                    format!("Dragging: {:+}f", delta.round() as i64)
                }
                DragTransform::Scale { scale, .. } => format!("Scale: {:.2}x", scale),
            };
        }
        if self.selected_keys.is_empty() {
            if tracks.is_empty() {
                "No animated keys".to_string()
            } else {
                "No keys selected".to_string()
            }
        } else {
            let min = self
                .selected_keys
                .iter()
                .map(|key| key.frame_key)
                .min()
                .unwrap_or(0);
            let max = self
                .selected_keys
                .iter()
                .map(|key| key.frame_key)
                .max()
                .unwrap_or(0);
            format!(
                "{} keys selected (F:{}..{})",
                self.selected_keys.len(),
                format_frame_label(frame_key_to_frame(min)),
                format_frame_label(frame_key_to_frame(max))
            )
        }
    }
}

impl DopeSheetPanel {
    /// Draws the Dope Sheet and returns every kernel message requested this
    /// frame (ruler scrubbing, live drag previews, and atomic commits).
    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        selected_nodes: &HashSet<NodeId>,
        timeline_start: i64,
        timeline_end: i64,
        current_frame: f64,
        shortcuts_enabled: bool,
    ) -> Vec<KernelMessage> {
        let mut messages: Vec<KernelMessage> = Vec::new();
        if !self.frame_min.is_finite()
            || !self.frame_max.is_finite()
            || self.frame_max - self.frame_min < MIN_FRAME_SPAN
        {
            let lo = timeline_start.min(timeline_end) as f64;
            let hi = timeline_start.max(timeline_end) as f64;
            if hi > lo {
                self.frame_min = lo;
                self.frame_max = hi;
            } else {
                self.frame_min = DEFAULT_FRAME_MIN;
                self.frame_max = DEFAULT_FRAME_MAX;
            }
        }

        let mut tracks = collect_tracks(graph, selected_nodes, self.filter_mode);
        if self.drag.is_none() && self.marquee.is_none() {
            prune_selection(&mut self.selected_keys, &tracks);
        }

        let pointer_pos = ui.input(|input| input.pointer.hover_pos());
        let (pressed, down, released, modifiers) = ui.input(|input| {
            (
                input.pointer.button_pressed(egui::PointerButton::Primary),
                input.pointer.primary_down(),
                input.pointer.button_released(egui::PointerButton::Primary),
                input.modifiers,
            )
        });
        let (middle_down, pointer_delta, scroll_y) = ui.input(|input| {
            (
                input.pointer.button_down(egui::PointerButton::Middle),
                input.pointer.delta(),
                input.smooth_scroll_delta.y,
            )
        });

        let mut action_fit = false;
        let mut action_delete = false;
        let mut action_toggle_filter = false;
        let available_to_edit = self.drag.is_none() && self.marquee.is_none();
        let telemetry = self.telemetry_text(&tracks);
        ui.horizontal_wrapped(|ui| {
            if ui.button("Fit (F)").clicked()
                || (available_to_edit
                    && shortcuts_enabled
                    && ui.input_mut(|input| {
                        crate::canvas::consume_exact_key(input, egui::Modifiers::NONE, egui::Key::F)
                    }))
            {
                action_fit = true;
            }
            let filter_label = match self.filter_mode {
                DopeFilterMode::AllAnimated => "All",
                DopeFilterMode::SelectedOnly => "Selected",
            };
            if ui
                .button(filter_label)
                .on_hover_text("Toggle all animated tracks / selected nodes only")
                .clicked()
            {
                action_toggle_filter = true;
            }
            let delete_ready = available_to_edit && !self.selected_keys.is_empty();
            if ui
                .add_enabled(delete_ready, egui::Button::new("Delete"))
                .clicked()
                || (delete_ready
                    && shortcuts_enabled
                    && ui.input_mut(|input| {
                        crate::canvas::consume_exact_key(
                            input,
                            egui::Modifiers::NONE,
                            egui::Key::Delete,
                        ) || crate::canvas::consume_exact_key(
                            input,
                            egui::Modifiers::NONE,
                            egui::Key::Backspace,
                        )
                    }))
            {
                action_delete = true;
            }
            ui.add(
                egui::Label::new(egui::RichText::new(telemetry).monospace().weak())
                    .selectable(false)
                    .truncate(),
            );
        });
        if action_toggle_filter {
            self.filter_mode = match self.filter_mode {
                DopeFilterMode::AllAnimated => DopeFilterMode::SelectedOnly,
                DopeFilterMode::SelectedOnly => DopeFilterMode::AllAnimated,
            };
            tracks = collect_tracks(graph, selected_nodes, self.filter_mode);
            if self.drag.is_none() && self.marquee.is_none() {
                prune_selection(&mut self.selected_keys, &tracks);
            }
        }
        if action_fit {
            self.fit_view(&tracks, timeline_start, timeline_end);
        }
        if action_delete {
            messages.extend(self.delete_selected_keys(graph));
        }

        let available = ui.available_rect_before_wrap();
        if available.width() < 100.0 || available.height() < 80.0 {
            return messages;
        }
        let (outer, response) = ui.allocate_exact_size(available.size(), Sense::click_and_drag());
        let list_width = LIST_WIDTH.min((outer.width() * 0.45).max(0.0));
        let grid_left = outer.left() + list_width;
        let grid = Rect::from_min_max(Pos2::new(grid_left, outer.top()), outer.max);
        let list_rect = Rect::from_min_max(outer.min, Pos2::new(grid_left, outer.max.y));
        let ruler = Rect::from_min_max(grid.min, Pos2::new(grid.max.x, grid.min.y + RULER_HEIGHT));
        let summary = Rect::from_min_max(
            Pos2::new(grid.min.x, ruler.max.y),
            Pos2::new(grid.max.x, (ruler.max.y + SUMMARY_HEIGHT).min(grid.max.y)),
        );
        let tracks_rect = Rect::from_min_max(Pos2::new(grid.min.x, summary.max.y), grid.max);
        if tracks_rect.height() < 4.0 || grid.width() < 4.0 {
            return messages;
        }

        let total_tracks_height = tracks.len() as f32 * ROW_HEIGHT;
        let max_scroll = (total_tracks_height - tracks_rect.height()).max(0.0);
        self.track_scroll = self.track_scroll.clamp(0.0, max_scroll);

        if self.drag.is_none()
            && self.marquee.is_none()
            && !self.panning
            && !self.ruler_dragging
            && let Some(pointer) = pointer_pos
            && grid.contains(pointer)
        {
            let frames_per_px = (self.frame_max - self.frame_min).max(MIN_FRAME_SPAN)
                / f64::from(grid.width().max(1.0));
            if middle_down {
                let dx = -f64::from(pointer_delta.x) * frames_per_px;
                self.frame_min += dx;
                self.frame_max += dx;
            }
            if scroll_y != 0.0 {
                if modifiers.shift {
                    self.track_scroll = (self.track_scroll - scroll_y * 0.5).clamp(0.0, max_scroll);
                } else {
                    let anchor = self.x_to_frame(grid, pointer.x);
                    let span_now = (self.frame_max - self.frame_min).max(MIN_FRAME_SPAN);
                    let factor = f64::from((-scroll_y * 0.001).exp());
                    let span_next = (span_now * factor).max(MIN_FRAME_SPAN);
                    self.frame_min = anchor - (anchor - self.frame_min) * (span_next / span_now);
                    self.frame_max = self.frame_min + span_next;
                }
            }
        }
        let frames_per_px = (self.frame_max - self.frame_min).max(MIN_FRAME_SPAN)
            / f64::from(grid.width().max(1.0));

        let key_positions = track_key_positions(
            &tracks,
            tracks_rect,
            self.track_scroll,
            self.frame_min,
            self.frame_max,
            |frame| self.frame_to_x(grid, frame),
        );
        let summary_items = summary_frames(&tracks);
        let summary_positions: Vec<(i64, Pos2)> = summary_items
            .iter()
            .filter(|(_, frame)| frame_is_visible(*frame, self.frame_min, self.frame_max))
            .map(|&(frame_key, frame)| {
                let x = self.frame_to_x(grid, frame);
                (frame_key, Pos2::new(x, summary.center().y))
            })
            .filter(|(_, pos)| pos.x >= grid.left() && pos.x <= grid.right())
            .collect();
        let range_bounds = self.selected_frame_span();
        let hover_summary_diamond = pointer_pos.is_some_and(|hover| {
            summary.contains(hover)
                && summary_positions
                    .iter()
                    .any(|(_, pos)| (hover - *pos).length_sq() <= KEY_HIT_RADIUS * KEY_HIT_RADIUS)
        });
        let hover_track_diamond = pointer_pos.is_some_and(|hover| {
            tracks_rect.contains(hover)
                && key_positions
                    .iter()
                    .any(|(_, pos)| (hover - *pos).length_sq() <= KEY_HIT_RADIUS * KEY_HIT_RADIUS)
        });

        let pointer = ui.input(|input| input.pointer.interact_pos());
        let timeline_lo = timeline_start.min(timeline_end) as f64;
        let timeline_hi = timeline_start.max(timeline_end) as f64;

        if pressed
            && response.contains_pointer()
            && let Some(pointer) = pointer
        {
            let in_left_column =
                pointer.x >= outer.left() && pointer.x < grid_left && pointer.x >= list_rect.left();
            if in_left_column && pointer.y >= summary.top() && pointer.y <= summary.bottom() {
                let all_ids: Vec<DopeKeyId> =
                    tracks
                        .iter()
                        .flat_map(|track| {
                            track.frames.iter().filter(|frame| frame.is_finite()).map(
                                move |frame| DopeKeyId {
                                    target: track.target.clone(),
                                    frame_key: quantize_frame_key(*frame),
                                },
                            )
                        })
                        .collect();
                if modifiers.shift {
                    let all_selected = !all_ids.is_empty()
                        && all_ids.iter().all(|id| self.selected_keys.contains(id));
                    if all_selected {
                        for id in &all_ids {
                            self.selected_keys.remove(id);
                        }
                    } else {
                        for id in all_ids {
                            self.selected_keys.insert(id);
                        }
                    }
                } else {
                    self.selected_keys = all_ids.into_iter().collect();
                }
            } else if in_left_column
                && pointer.y >= tracks_rect.top()
                && pointer.y <= tracks_rect.bottom()
                && let Some(index) =
                    track_row_at(tracks_rect, self.track_scroll, pointer.y, tracks.len())
                && let Some(track) = tracks.get(index)
            {
                let track_ids: Vec<DopeKeyId> = track
                    .frames
                    .iter()
                    .filter(|frame| frame.is_finite())
                    .map(|frame| DopeKeyId {
                        target: track.target.clone(),
                        frame_key: quantize_frame_key(*frame),
                    })
                    .collect();
                if modifiers.shift {
                    let all_selected = !track_ids.is_empty()
                        && track_ids.iter().all(|id| self.selected_keys.contains(id));
                    if all_selected {
                        for id in &track_ids {
                            self.selected_keys.remove(id);
                        }
                    } else {
                        for id in track_ids {
                            self.selected_keys.insert(id);
                        }
                    }
                } else {
                    self.selected_keys = track_ids.into_iter().collect();
                }
            } else if ruler.contains(pointer) {
                self.ruler_dragging = true;
                self.ruler_last_frame = None;
            } else if grid.contains(pointer) && modifiers.alt {
                self.panning = true;
                self.marquee = None;
            } else if grid.contains(pointer) {
                let mut handled = false;
                if summary.contains(pointer) && !handled {
                    let hit = summary_positions
                        .iter()
                        .filter(|(_, pos)| {
                            pos.x >= grid.left()
                                && pos.x <= grid.right()
                                && (pointer - *pos).length_sq() <= KEY_HIT_RADIUS * KEY_HIT_RADIUS
                        })
                        .min_by(|(_, a), (_, b)| {
                            a.distance_sq(pointer).total_cmp(&b.distance_sq(pointer))
                        })
                        .map(|(frame_key, _)| *frame_key);
                    if let Some(frame_key) = hit {
                        let frame_ids = keys_at_frame(&tracks, frame_key);
                        if modifiers.shift {
                            let all_selected = !frame_ids.is_empty()
                                && frame_ids.iter().all(|id| self.selected_keys.contains(id));
                            if all_selected {
                                for id in &frame_ids {
                                    self.selected_keys.remove(id);
                                }
                            } else {
                                for id in frame_ids {
                                    self.selected_keys.insert(id);
                                }
                            }
                        } else if !frame_ids.iter().all(|id| self.selected_keys.contains(id)) {
                            self.selected_keys = frame_ids.into_iter().collect();
                        }
                        self.start_slide_drag(graph, pointer);
                        handled = true;
                    }
                }
                if summary.contains(pointer)
                    && !handled
                    && let Some((lo, hi)) = range_bounds
                {
                    let left_x = self.frame_to_x(grid, lo);
                    let right_x = self.frame_to_x(grid, hi);
                    let left_distance = (pointer.x - left_x).abs();
                    let right_distance = (pointer.x - right_x).abs();
                    if left_distance <= RANGE_HANDLE_HIT || right_distance <= RANGE_HANDLE_HIT {
                        let edge = if left_distance <= right_distance {
                            ScaleEdge::Left
                        } else {
                            ScaleEdge::Right
                        };
                        let pointer_frame = self.x_to_frame(grid, pointer.x);
                        self.start_scale_drag(graph, pointer_frame, edge);
                        handled = true;
                    }
                }
                if tracks_rect.contains(pointer) && !handled {
                    let hit = key_positions
                        .iter()
                        .filter(|(_, pos)| {
                            pos.x >= grid.left()
                                && pos.x <= grid.right()
                                && pos.y >= tracks_rect.top()
                                && pos.y <= tracks_rect.bottom()
                                && (pointer - *pos).length_sq() <= KEY_HIT_RADIUS * KEY_HIT_RADIUS
                        })
                        .min_by(|(_, a), (_, b)| {
                            a.distance_sq(pointer).total_cmp(&b.distance_sq(pointer))
                        })
                        .map(|(key_id, _)| key_id.clone());
                    if let Some(key_id) = hit {
                        if modifiers.shift {
                            if self.selected_keys.contains(&key_id) {
                                self.selected_keys.remove(&key_id);
                            } else {
                                self.selected_keys.insert(key_id.clone());
                            }
                        } else if !self.selected_keys.contains(&key_id) {
                            self.selected_keys = BTreeSet::from([key_id.clone()]);
                        }
                        if self.selected_keys.contains(&key_id) {
                            self.start_slide_drag(graph, pointer);
                        }
                        handled = true;
                    }
                }
                if !handled {
                    if summary.contains(pointer) {
                        if !modifiers.shift {
                            self.selected_keys.clear();
                        }
                    } else if tracks_rect.contains(pointer) {
                        let original_selection = if modifiers.shift {
                            self.selected_keys.clone()
                        } else {
                            BTreeSet::new()
                        };
                        if !modifiers.shift {
                            self.selected_keys.clear();
                        }
                        self.marquee = Some(Marquee {
                            start: pointer,
                            current: pointer,
                            original_selection,
                        });
                    }
                }
            }
        }

        if self.panning {
            if down && modifiers.alt && pointer.is_some() {
                let dx = -f64::from(pointer_delta.x) * frames_per_px;
                self.frame_min += dx;
                self.frame_max += dx;
            } else if released || !down || !modifiers.alt {
                self.panning = false;
            }
        }

        if self.ruler_dragging {
            if let Some(pointer) = pointer
                && (down || released)
            {
                let frame = self
                    .x_to_frame(grid, pointer.x)
                    .round()
                    .clamp(timeline_lo, timeline_hi);
                let frame_key = frame as i64;
                if self.ruler_last_frame != Some(frame_key) {
                    self.ruler_last_frame = Some(frame_key);
                    messages.push(KernelMessage::SetTime(frame));
                }
            }
            if released || !down {
                self.ruler_dragging = false;
                self.ruler_last_frame = None;
            }
        }

        if self.drag.is_some() {
            if let Some(pointer) = pointer {
                if down || released {
                    let pointer_frame = self.x_to_frame(grid, pointer.x);
                    if down && !released {
                        let previews =
                            self.update_active_drag(pointer, frames_per_px, pointer_frame);
                        messages.extend(previews);
                    } else {
                        messages.extend(self.update_active_drag(
                            pointer,
                            frames_per_px,
                            pointer_frame,
                        ));
                        messages.extend(self.release_active_drag());
                    }
                } else {
                    messages.extend(self.cancel_gesture());
                }
            } else if released || !down {
                messages.extend(self.cancel_gesture());
            }
        }

        if let Some(mut marquee) = self.marquee.take() {
            if let Some(pointer) = pointer {
                marquee.current = pointer;
            }
            let moved = marquee.start.distance_sq(marquee.current) > 9.0;
            if moved {
                let bounds = Rect::from_two_pos(marquee.start, marquee.current);
                let mut selected = marquee.original_selection.clone();
                for (key_id, pos) in &key_positions {
                    if bounds.contains(*pos) {
                        selected.insert(key_id.clone());
                    }
                }
                self.selected_keys = selected;
            }
            if down && !released {
                self.marquee = Some(marquee);
            }
        }

        let range_bounds = self.selected_frame_span();
        let painter = ui.painter_at(outer);
        painter.rect_filled(outer, 4.0, Color32::from_rgb(18, 20, 26));
        painter.rect_stroke(
            outer,
            4.0,
            Stroke::new(1.0, Color32::from_rgb(60, 65, 75)),
            StrokeKind::Inside,
        );
        let list_rect = Rect::from_min_max(outer.min, Pos2::new(grid_left, outer.max.y));
        painter.rect_filled(list_rect, 0.0, Color32::from_rgb(22, 24, 31));
        painter.line_segment(
            [
                Pos2::new(grid_left, outer.top()),
                Pos2::new(grid_left, outer.bottom()),
            ],
            Stroke::new(1.0, Color32::from_rgb(55, 60, 72)),
        );
        painter.rect_filled(ruler, 0.0, Color32::from_rgb(24, 27, 35));
        painter.rect_filled(summary, 0.0, Color32::from_rgb(28, 31, 40));

        let tracks_painter = painter.with_clip_rect(tracks_rect);
        for (index, track) in tracks.iter().enumerate() {
            let (top, bottom) = row_bounds(tracks_rect, self.track_scroll, index);
            if bottom < tracks_rect.top() - 1.0 || top > tracks_rect.bottom() + 1.0 {
                continue;
            }
            let clamped_top = top.max(tracks_rect.top());
            let clamped_bottom = bottom.min(tracks_rect.bottom());
            if index % 2 == 1 {
                tracks_painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(tracks_rect.left(), clamped_top),
                        Pos2::new(tracks_rect.right(), clamped_bottom),
                    ),
                    0.0,
                    Color32::from_rgb(21, 23, 30),
                );
            }
            if track_has_selected_keys(track, &self.selected_keys) {
                tracks_painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(tracks_rect.left(), clamped_top),
                        Pos2::new(tracks_rect.right(), clamped_bottom),
                    ),
                    0.0,
                    Color32::from_rgba_unmultiplied(
                        SELECTED_ACCENT_RGB.0,
                        SELECTED_ACCENT_RGB.1,
                        SELECTED_ACCENT_RGB.2,
                        26,
                    ),
                );
            }
            if clamped_bottom > tracks_rect.top() && clamped_bottom < tracks_rect.bottom() {
                tracks_painter.line_segment(
                    [
                        Pos2::new(tracks_rect.left(), clamped_bottom),
                        Pos2::new(tracks_rect.right(), clamped_bottom),
                    ],
                    Stroke::new(1.0, Color32::from_rgb(38, 41, 50)),
                );
            }
        }

        let grid_painter = painter.with_clip_rect(grid);
        let step = nice_step(self.frame_max - self.frame_min, grid.width(), FRAME_STEPS);
        let mut frame = (self.frame_min / step).ceil() * step;
        let ruler_painter = painter.with_clip_rect(ruler);
        while frame <= self.frame_max + 1e-6 {
            let x = self.frame_to_x(grid, frame);
            grid_painter.line_segment(
                [Pos2::new(x, summary.top()), Pos2::new(x, outer.bottom())],
                Stroke::new(1.0, Color32::from_rgb(38, 42, 52)),
            );
            ruler_painter.line_segment(
                [
                    Pos2::new(x, ruler.bottom() - 6.0),
                    Pos2::new(x, ruler.bottom()),
                ],
                Stroke::new(1.0, Color32::from_rgb(110, 120, 138)),
            );
            ruler_painter.text(
                Pos2::new(x + 3.0, ruler.top() + 3.0),
                Align2::LEFT_TOP,
                format!("{frame:.0}"),
                FontId::proportional(10.0),
                Color32::from_gray(155),
            );
            frame += step;
        }

        let list_painter = painter.with_clip_rect(list_rect);
        list_painter.text(
            Pos2::new(outer.left() + 8.0, ruler.center().y),
            Align2::LEFT_CENTER,
            "Frame",
            FontId::proportional(10.0),
            Color32::from_gray(130),
        );
        list_painter.text(
            Pos2::new(outer.left() + 8.0, summary.center().y),
            Align2::LEFT_CENTER,
            "All Keys",
            FontId::proportional(11.0),
            Color32::from_rgb(220, 226, 236),
        );
        let labels_rect = Rect::from_min_max(
            Pos2::new(outer.left(), tracks_rect.top()),
            Pos2::new(grid_left, outer.bottom()),
        );
        let labels_painter = painter.with_clip_rect(labels_rect);
        for (index, track) in tracks.iter().enumerate() {
            let (top, bottom) = row_bounds(tracks_rect, self.track_scroll, index);
            let center_y = (top + bottom) * 0.5;
            if center_y < tracks_rect.top() - ROW_HEIGHT
                || center_y > tracks_rect.bottom() + ROW_HEIGHT
            {
                continue;
            }
            let selected_row = track_has_selected_keys(track, &self.selected_keys);
            let color = match (track.is_roto, selected_row) {
                (true, true) => Color32::from_rgb(228, 218, 255),
                (true, false) => Color32::from_rgb(176, 152, 255),
                (false, true) => Color32::from_rgb(255, 236, 196),
                (false, false) => Color32::from_rgb(255, 190, 60),
            };
            labels_painter.text(
                Pos2::new(outer.left() + 8.0, center_y),
                Align2::LEFT_CENTER,
                truncate_ascii(&track.label, 26),
                FontId::proportional(11.0),
                color,
            );
        }

        if frame_is_visible(current_frame, self.frame_min, self.frame_max) {
            let x = self.frame_to_x(grid, current_frame);
            grid_painter.line_segment(
                [Pos2::new(x, ruler.top()), Pos2::new(x, outer.bottom())],
                Stroke::new(2.0, Color32::from_rgb(255, 140, 0)),
            );
        }

        let accent = Color32::from_rgb(90, 170, 255);
        if let Some((lo, hi)) = range_bounds {
            let left_x = self.frame_to_x(grid, lo);
            let right_x = self.frame_to_x(grid, hi);
            let fill_rect = Rect::from_min_max(
                Pos2::new(left_x, summary.top() + 2.0),
                Pos2::new(right_x, summary.bottom() - 2.0),
            );
            grid_painter.rect_filled(
                fill_rect,
                0.0,
                Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 55),
            );
            grid_painter.line_segment(
                [
                    Pos2::new(left_x, summary.top()),
                    Pos2::new(left_x, summary.bottom()),
                ],
                Stroke::new(2.0, accent),
            );
            grid_painter.line_segment(
                [
                    Pos2::new(right_x, summary.top()),
                    Pos2::new(right_x, summary.bottom()),
                ],
                Stroke::new(2.0, accent),
            );
            for x in [left_x, right_x] {
                let handle = Rect::from_center_size(
                    Pos2::new(x, summary.center().y),
                    Vec2::new(6.0, (summary.height() - 2.0).max(4.0)),
                );
                grid_painter.rect_filled(handle, 2.0, accent);
                grid_painter.rect_stroke(
                    handle,
                    2.0,
                    Stroke::new(1.0, Color32::WHITE),
                    StrokeKind::Inside,
                );
            }
            if let Some(hover) = pointer_pos
                && summary.contains(hover)
                && ((hover.x - left_x).abs() <= RANGE_HANDLE_HIT
                    || (hover.x - right_x).abs() <= RANGE_HANDLE_HIT)
            {
                ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
            }
        }

        for &(frame_key, pos) in &summary_positions {
            if pos.x < grid.left() || pos.x > grid.right() {
                continue;
            }
            let frame_ids = keys_at_frame(&tracks, frame_key);
            let selected_count = frame_ids
                .iter()
                .filter(|id| self.selected_keys.contains(*id))
                .count();
            if !frame_ids.is_empty() && selected_count == frame_ids.len() {
                paint_selected_diamond(&grid_painter, pos);
            } else if selected_count > 0 {
                paint_partial_diamond(&grid_painter, pos);
            } else {
                paint_unselected_diamond(&grid_painter, pos, false);
            }
        }

        for (index, track) in tracks.iter().enumerate() {
            let (top, bottom) = row_bounds(tracks_rect, self.track_scroll, index);
            if bottom < tracks_rect.top() - 1.0 || top > tracks_rect.bottom() + 1.0 {
                continue;
            }
            let center_y = (top + bottom) * 0.5;
            for &frame in &track.frames {
                if !frame_is_visible(frame, self.frame_min, self.frame_max) {
                    continue;
                }
                let x = self.frame_to_x(grid, frame);
                if x < tracks_rect.left() || x > tracks_rect.right() {
                    continue;
                }
                let key_id = DopeKeyId {
                    target: track.target.clone(),
                    frame_key: quantize_frame_key(frame),
                };
                let center = Pos2::new(x, center_y);
                if self.selected_keys.contains(&key_id) {
                    paint_selected_diamond(&tracks_painter, center);
                } else {
                    paint_unselected_diamond(&tracks_painter, center, track.is_roto);
                }
            }
        }

        if let Some(marquee) = &self.marquee {
            let bounds = Rect::from_two_pos(marquee.start, marquee.current);
            let selection = ui.visuals().selection.stroke.color;
            let fill =
                Color32::from_rgba_unmultiplied(selection.r(), selection.g(), selection.b(), 35);
            grid_painter.rect(
                bounds,
                0.0,
                fill,
                Stroke::new(1.0, selection),
                StrokeKind::Inside,
            );
        }

        if tracks.is_empty() {
            grid_painter.text(
                tracks_rect.center(),
                Align2::CENTER_CENTER,
                "No animated curves or Roto shapes.",
                FontId::proportional(12.0),
                Color32::from_gray(140),
            );
        }

        if response.contains_pointer() {
            if self.drag.is_some() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grabbing);
            } else if hover_summary_diamond || hover_track_diamond {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Grab);
            }
        }

        messages
    }
}

fn prune_selection(selected: &mut BTreeSet<DopeKeyId>, tracks: &[DopeTrack]) {
    selected.retain(|key| {
        tracks.iter().any(|track| {
            track.target == key.target
                && track
                    .frames
                    .iter()
                    .any(|frame| frame_matches_key(*frame, key.frame_key))
        })
    });
}

fn row_bounds(tracks_rect: Rect, scroll: f32, index: usize) -> (f32, f32) {
    let top = tracks_rect.top() + index as f32 * ROW_HEIGHT - scroll;
    (top, top + ROW_HEIGHT)
}

fn track_key_positions<F: Fn(f64) -> f32>(
    tracks: &[DopeTrack],
    tracks_rect: Rect,
    scroll: f32,
    frame_min: f64,
    frame_max: f64,
    frame_to_x: F,
) -> Vec<(DopeKeyId, Pos2)> {
    let mut positions = Vec::new();
    for (index, track) in tracks.iter().enumerate() {
        let (top, bottom) = row_bounds(tracks_rect, scroll, index);
        if bottom < tracks_rect.top() - 1.0 || top > tracks_rect.bottom() + 1.0 {
            continue;
        }
        let center_y = (top + bottom) * 0.5;
        if !(tracks_rect.top()..=tracks_rect.bottom()).contains(&center_y) {
            continue;
        }
        for frame in &track.frames {
            if !frame_is_visible(*frame, frame_min, frame_max) {
                continue;
            }
            let x = frame_to_x(*frame);
            if x < tracks_rect.left() || x > tracks_rect.right() {
                continue;
            }
            positions.push((
                DopeKeyId {
                    target: track.target.clone(),
                    frame_key: quantize_frame_key(*frame),
                },
                Pos2::new(x, center_y),
            ));
        }
    }
    positions
}

fn nice_step(span: f64, width: f32, steps: &[f64]) -> f64 {
    let width = f64::from(width.max(1.0));
    let span = if span.is_finite() && span > 0.0 {
        span
    } else {
        1.0
    };
    let max_ticks = (width / f64::from(TARGET_GRID_SPACING)).max(1.0);
    let raw = span / max_ticks;
    for step in steps {
        if *step >= raw {
            return *step;
        }
    }
    let mut step = match steps.last() {
        Some(last) => *last,
        None => 1.0,
    };
    while step < raw && step.is_finite() {
        step *= 2.0;
    }
    step
}

fn paint_diamond(painter: &egui::Painter, center: Pos2, half: f32, fill: Color32, stroke: Stroke) {
    let points = vec![
        Pos2::new(center.x, center.y - half),
        Pos2::new(center.x + half, center.y),
        Pos2::new(center.x, center.y + half),
        Pos2::new(center.x - half, center.y),
    ];
    painter.add(egui::Shape::convex_polygon(points, fill, stroke));
}

fn paint_unselected_diamond(painter: &egui::Painter, center: Pos2, is_roto: bool) {
    let fill = if is_roto {
        Color32::from_rgb(112, 98, 158)
    } else {
        Color32::from_rgb(154, 126, 74)
    };
    paint_diamond(
        painter,
        center,
        UNSELECTED_DIAMOND_HALF,
        fill,
        Stroke::new(
            1.0,
            Color32::from_rgb(
                UNSELECTED_OUTLINE_RGB.0,
                UNSELECTED_OUTLINE_RGB.1,
                UNSELECTED_OUTLINE_RGB.2,
            ),
        ),
    );
}

fn selected_accent_color() -> Color32 {
    Color32::from_rgb(
        SELECTED_ACCENT_RGB.0,
        SELECTED_ACCENT_RGB.1,
        SELECTED_ACCENT_RGB.2,
    )
}

fn paint_selected_diamond(painter: &egui::Painter, center: Pos2) {
    let accent = selected_accent_color();
    let halo = Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 70);
    paint_diamond(
        painter,
        center,
        SELECTED_HALO_HALF,
        halo,
        Stroke::new(0.0, Color32::TRANSPARENT),
    );
    paint_diamond(
        painter,
        center,
        SELECTED_DIAMOND_HALF,
        Color32::WHITE,
        Stroke::new(2.0, accent),
    );
}

fn paint_partial_diamond(painter: &egui::Painter, center: Pos2) {
    paint_diamond(
        painter,
        center,
        UNSELECTED_DIAMOND_HALF,
        Color32::from_rgb(154, 126, 74),
        Stroke::new(1.5, selected_accent_color()),
    );
}

fn truncate_ascii(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars || max_chars <= 3 {
        return text.to_string();
    }
    let keep = max_chars - 3;
    let mut out: String = text.chars().take(keep).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::{InterpMode, Keyframe};
    use tanova_render::{RotoKeyframe, RotoPoint, RotoShape};

    fn sample_points() -> Vec<RotoPoint> {
        vec![
            RotoPoint {
                x: 10.0,
                y: 10.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 90.0,
                y: 10.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 90.0,
                y: 90.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 10.0,
                y: 90.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
        ]
    }

    fn sample_graph() -> GraphMirror {
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".into(),
            curves: vec![AnimationCurve {
                keys: vec![
                    Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                    Keyframe::new(10.0, 1.0, InterpMode::Smooth),
                ],
            }],
            previous: Vec::new(),
        });
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(2),
            kind: "Roto".into(),
            x: 120.0,
            y: 0.0,
        });
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: RotoShapeOp::Add,
                closed: true,
                animated: true,
                keyframes: vec![
                    RotoKeyframe {
                        frame: 1.0,
                        points: sample_points(),
                    },
                    RotoKeyframe {
                        frame: 10.0,
                        points: sample_points(),
                    },
                ],
            }],
        };
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NodeId(2),
            knob: "roto_data".into(),
            value: KnobValue::Text(doc.encode()),
            previous: KnobValue::Text(String::new()),
        });
        graph
    }

    #[test]
    fn dope_sheet_collects_numeric_and_roto_shape_tracks_with_filter_modes() {
        let graph = sample_graph();
        let selected = HashSet::new();
        let tracks = collect_tracks(&graph, &selected, DopeFilterMode::AllAnimated);
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].label, "Grade.mix");
        assert_eq!(
            tracks[0].target,
            DopeTrackTarget::NumericCurve {
                node: NodeId(1),
                knob: "mix".into(),
                channel: 0,
            }
        );
        assert_eq!(tracks[0].frames, vec![1.0, 10.0]);
        assert_eq!(tracks[1].label, "Roto Shape 1 [Add]");
        assert_eq!(
            tracks[1].target,
            DopeTrackTarget::RotoShape {
                node: NodeId(2),
                shape_index: 0,
            }
        );
        assert_eq!(tracks[1].frames, vec![1.0, 10.0]);

        let only_roto = HashSet::from([NodeId(2)]);
        let filtered = collect_tracks(&graph, &only_roto, DopeFilterMode::SelectedOnly);
        assert_eq!(filtered.len(), 1);
        assert!(filtered[0].is_roto);
        let none_selected = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::SelectedOnly);
        assert!(none_selected.is_empty());
        assert_eq!(DopeFilterMode::default(), DopeFilterMode::AllAnimated);
    }

    #[test]
    fn dope_sheet_slide_and_scale_move_numeric_and_roto_keys_in_single_undo_batch() {
        let graph = sample_graph();
        let mut panel = DopeSheetPanel {
            selected_keys: BTreeSet::from([
                DopeKeyId {
                    target: DopeTrackTarget::NumericCurve {
                        node: NodeId(1),
                        knob: "mix".into(),
                        channel: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::RotoShape {
                        node: NodeId(2),
                        shape_index: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
            ]),
            ..Default::default()
        };
        let messages = panel.slide_selected_keys(&graph, 5.0);
        assert_eq!(messages.len(), 1);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &messages[0] else {
            panic!("expected one atomic batch for slide");
        };
        assert_eq!(commands.len(), 2);
        let mut saw_curve = false;
        let mut saw_roto = false;
        for command in commands {
            match command {
                UndoableCommand::SetKnobCurve { node, curves, .. } if *node == NodeId(1) => {
                    saw_curve = true;
                    let frames: Vec<f64> = curves[0].keys.iter().map(|key| key.frame).collect();
                    assert_eq!(frames, vec![1.0, 15.0]);
                }
                UndoableCommand::SetKnob { node, value, .. } if *node == NodeId(2) => {
                    saw_roto = true;
                    let KnobValue::Text(text) = value else {
                        panic!("roto value must be text");
                    };
                    let doc = RotoDocument::decode(text);
                    let frames: Vec<f64> = doc.shapes[0]
                        .keyframes
                        .iter()
                        .map(|key| key.frame)
                        .collect();
                    assert_eq!(frames, vec![1.0, 15.0]);
                }
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert!(saw_curve && saw_roto);
        assert!(
            panel
                .selected_keys
                .iter()
                .all(|key| key.frame_key == quantize_frame_key(15.0))
        );

        let mut scaled_panel = DopeSheetPanel {
            selected_keys: BTreeSet::from([
                DopeKeyId {
                    target: DopeTrackTarget::NumericCurve {
                        node: NodeId(1),
                        knob: "mix".into(),
                        channel: 0,
                    },
                    frame_key: quantize_frame_key(1.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::NumericCurve {
                        node: NodeId(1),
                        knob: "mix".into(),
                        channel: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::RotoShape {
                        node: NodeId(2),
                        shape_index: 0,
                    },
                    frame_key: quantize_frame_key(1.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::RotoShape {
                        node: NodeId(2),
                        shape_index: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
            ]),
            ..Default::default()
        };
        scaled_panel.start_scale_drag(&graph, 10.0, ScaleEdge::Right);
        let previews = scaled_panel.update_active_drag(Pos2::ZERO, 0.1, 20.0);
        assert!(
            previews
                .iter()
                .any(|message| matches!(message, KernelMessage::PreviewKnobCurve { .. }))
        );
        assert!(
            previews
                .iter()
                .any(|message| matches!(message, KernelMessage::PreviewKnob { .. }))
        );
        let commit = scaled_panel.release_active_drag();
        assert_eq!(commit.len(), 1);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &commit[0] else {
            panic!("expected one atomic batch for scale");
        };
        assert_eq!(commands.len(), 2);
        for command in commands {
            match command {
                UndoableCommand::SetKnobCurve { node, curves, .. } if *node == NodeId(1) => {
                    let frames: Vec<f64> = curves[0].keys.iter().map(|key| key.frame).collect();
                    assert_eq!(frames, vec![1.0, 20.0]);
                }
                UndoableCommand::SetKnob { node, value, .. } if *node == NodeId(2) => {
                    let KnobValue::Text(text) = value else {
                        panic!("roto value must be text");
                    };
                    let doc = RotoDocument::decode(text);
                    let frames: Vec<f64> = doc.shapes[0]
                        .keyframes
                        .iter()
                        .map(|key| key.frame)
                        .collect();
                    assert_eq!(frames, vec![1.0, 20.0]);
                }
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert!(!scaled_panel.is_dragging());
    }

    #[test]
    fn dope_sheet_delete_removes_selected_keys_without_destroying_roto_geometry() {
        let graph = sample_graph();
        let mut panel = DopeSheetPanel {
            selected_keys: BTreeSet::from([
                DopeKeyId {
                    target: DopeTrackTarget::NumericCurve {
                        node: NodeId(1),
                        knob: "mix".into(),
                        channel: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::RotoShape {
                        node: NodeId(2),
                        shape_index: 0,
                    },
                    frame_key: quantize_frame_key(1.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::RotoShape {
                        node: NodeId(2),
                        shape_index: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
            ]),
            ..Default::default()
        };
        let messages = panel.delete_selected_keys(&graph);
        assert_eq!(messages.len(), 1);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &messages[0] else {
            panic!("expected one atomic delete batch");
        };
        assert_eq!(commands.len(), 2);
        for command in commands {
            match command {
                UndoableCommand::SetKnobCurve { node, curves, .. } if *node == NodeId(1) => {
                    let frames: Vec<f64> = curves[0].keys.iter().map(|key| key.frame).collect();
                    assert_eq!(frames, vec![1.0]);
                }
                UndoableCommand::SetKnob { node, value, .. } if *node == NodeId(2) => {
                    let KnobValue::Text(text) = value else {
                        panic!("roto value must be text");
                    };
                    let doc = RotoDocument::decode(text);
                    assert_eq!(doc.shapes.len(), 1);
                    assert_eq!(doc.shapes[0].keyframes.len(), 1);
                    assert_eq!(doc.shapes[0].keyframes[0].frame, 1.0);
                    assert_eq!(doc.shapes[0].keyframes[0].points, sample_points());
                    assert!(!doc.shapes[0].animated);
                }
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert!(panel.selected_keys.is_empty());

        let mut partial_panel = DopeSheetPanel {
            selected_keys: BTreeSet::from([DopeKeyId {
                target: DopeTrackTarget::RotoShape {
                    node: NodeId(2),
                    shape_index: 0,
                },
                frame_key: quantize_frame_key(10.0),
            }]),
            ..Default::default()
        };
        let messages = partial_panel.delete_selected_keys(&graph);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &messages[0] else {
            panic!("expected one atomic delete batch");
        };
        assert_eq!(commands.len(), 1);
        let UndoableCommand::SetKnob { value, .. } = &commands[0] else {
            panic!("expected Roto update");
        };
        let KnobValue::Text(text) = value else {
            panic!("roto value must be text");
        };
        let doc = RotoDocument::decode(text);
        assert_eq!(doc.shapes[0].keyframes.len(), 1);
        assert_eq!(doc.shapes[0].keyframes[0].frame, 1.0);
        assert_eq!(doc.shapes[0].keyframes[0].points, sample_points());
        assert!(doc.shapes[0].animated);

        let mut min_panel = DopeSheetPanel {
            selected_keys: BTreeSet::from([
                DopeKeyId {
                    target: DopeTrackTarget::NumericCurve {
                        node: NodeId(1),
                        knob: "mix".into(),
                        channel: 0,
                    },
                    frame_key: quantize_frame_key(1.0),
                },
                DopeKeyId {
                    target: DopeTrackTarget::NumericCurve {
                        node: NodeId(1),
                        knob: "mix".into(),
                        channel: 0,
                    },
                    frame_key: quantize_frame_key(10.0),
                },
            ]),
            ..Default::default()
        };
        let messages = min_panel.delete_selected_keys(&graph);
        assert_eq!(messages.len(), 1);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &messages[0] else {
            panic!("expected one atomic delete batch");
        };
        assert!(matches!(
            commands.as_slice(),
            [UndoableCommand::SetKnobCurve { curves, .. }] if curves[0].keys.len() == 1
        ));
    }

    #[test]
    fn dope_sheet_dragging_summary_diamond_slides_all_keys_at_frame_in_single_undo() {
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "gain".into(),
            curves: vec![
                AnimationCurve {
                    keys: vec![
                        Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                        Keyframe::new(40.0, 0.5, InterpMode::Smooth),
                    ],
                },
                AnimationCurve {
                    keys: vec![
                        Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                        Keyframe::new(40.0, 0.25, InterpMode::Smooth),
                    ],
                },
            ],
            previous: Vec::new(),
        });
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(2),
            kind: "Roto".into(),
            x: 120.0,
            y: 0.0,
        });
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: RotoShapeOp::Add,
                closed: true,
                animated: true,
                keyframes: vec![
                    RotoKeyframe {
                        frame: 1.0,
                        points: sample_points(),
                    },
                    RotoKeyframe {
                        frame: 40.0,
                        points: sample_points(),
                    },
                ],
            }],
        };
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NodeId(2),
            knob: "roto_data".into(),
            value: KnobValue::Text(doc.encode()),
            previous: KnobValue::Text(String::new()),
        });

        let tracks = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        assert_eq!(tracks.len(), 3);
        assert_eq!(tracks[0].label, "Grade.gain.R");
        assert_eq!(tracks[1].label, "Grade.gain.G");
        assert_eq!(tracks[2].label, "Roto Shape 1 [Add]");
        assert!(tracks.iter().all(|track| track.frames == vec![1.0, 40.0]));

        let frame_ids = keys_at_frame(&tracks, quantize_frame_key(40.0));
        assert_eq!(frame_ids.len(), 3);
        let mut panel = DopeSheetPanel {
            selected_keys: frame_ids.into_iter().collect(),
            ..Default::default()
        };
        panel.start_slide_drag(&graph, Pos2::new(100.0, 20.0));
        assert!(panel.is_dragging());
        let previews = panel.update_active_drag(Pos2::new(115.0, 20.0), 1.0, 0.0);
        let mut saw_curve = false;
        let mut saw_roto = false;
        for message in previews {
            match message {
                KernelMessage::PreviewKnobCurve { curves, .. } => {
                    saw_curve = true;
                    assert_eq!(curves.len(), 2);
                    for curve in curves {
                        let frames: Vec<f64> = curve.keys.iter().map(|key| key.frame).collect();
                        assert_eq!(frames, vec![1.0, 55.0]);
                    }
                }
                KernelMessage::PreviewKnob { value, .. } => {
                    saw_roto = true;
                    let KnobValue::Text(text) = value else {
                        panic!("roto preview must be text");
                    };
                    let preview_doc = RotoDocument::decode(&text);
                    let frames: Vec<f64> = preview_doc.shapes[0]
                        .keyframes
                        .iter()
                        .map(|key| key.frame)
                        .collect();
                    assert_eq!(frames, vec![1.0, 55.0]);
                }
                other => panic!("unexpected preview message {other:?}"),
            }
        }
        assert!(saw_curve && saw_roto);

        let commits = panel.release_active_drag();
        assert_eq!(commits.len(), 1);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &commits[0] else {
            panic!("expected one atomic batch for summary drag");
        };
        assert_eq!(commands.len(), 2);
        let mut saw_commit_curve = false;
        let mut saw_commit_roto = false;
        for command in commands {
            match command {
                UndoableCommand::SetKnobCurve { node, curves, .. } if *node == NodeId(1) => {
                    saw_commit_curve = true;
                    assert_eq!(curves.len(), 2);
                    for curve in curves {
                        let frames: Vec<f64> = curve.keys.iter().map(|key| key.frame).collect();
                        assert_eq!(frames, vec![1.0, 55.0]);
                    }
                }
                UndoableCommand::SetKnob { node, value, .. } if *node == NodeId(2) => {
                    saw_commit_roto = true;
                    let KnobValue::Text(text) = value else {
                        panic!("roto commit must be text");
                    };
                    let committed = RotoDocument::decode(text);
                    let frames: Vec<f64> = committed.shapes[0]
                        .keyframes
                        .iter()
                        .map(|key| key.frame)
                        .collect();
                    assert_eq!(frames, vec![1.0, 55.0]);
                }
                other => panic!("unexpected commit command {other:?}"),
            }
        }
        assert!(saw_commit_curve && saw_commit_roto);
        assert!(
            panel
                .selected_keys
                .iter()
                .all(|key| key.frame_key == quantize_frame_key(55.0))
        );
        assert!(!panel.is_dragging());
    }

    #[test]
    fn dope_sheet_track_order_is_stable_when_node_ids_change_after_reload() {
        let build = |grade_id: u64, roto_id: u64| -> GraphMirror {
            let mut graph = GraphMirror::default();
            graph.apply_command(&UndoableCommand::AddNode {
                id: NodeId(grade_id),
                kind: "Grade".into(),
                x: 0.0,
                y: 0.0,
            });
            graph.apply_command(&UndoableCommand::SetKnobCurve {
                node: NodeId(grade_id),
                name: "gain".into(),
                curves: vec![
                    AnimationCurve {
                        keys: vec![
                            Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                            Keyframe::new(10.0, 1.0, InterpMode::Smooth),
                        ],
                    },
                    AnimationCurve {
                        keys: vec![
                            Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                            Keyframe::new(10.0, 1.0, InterpMode::Smooth),
                        ],
                    },
                ],
                previous: Vec::new(),
            });
            graph.apply_command(&UndoableCommand::AddNode {
                id: NodeId(roto_id),
                kind: "Roto".into(),
                x: 120.0,
                y: 0.0,
            });
            let doc = RotoDocument {
                shapes: vec![RotoShape {
                    op: RotoShapeOp::Add,
                    closed: true,
                    animated: true,
                    keyframes: vec![
                        RotoKeyframe {
                            frame: 1.0,
                            points: sample_points(),
                        },
                        RotoKeyframe {
                            frame: 10.0,
                            points: sample_points(),
                        },
                    ],
                }],
            };
            graph.apply_command(&UndoableCommand::SetKnob {
                node: NodeId(roto_id),
                knob: "roto_data".into(),
                value: KnobValue::Text(doc.encode()),
                previous: KnobValue::Text(String::new()),
            });
            graph
        };
        let before = build(2, 4);
        let after = build(3, 2);
        let before_tracks = collect_tracks(&before, &HashSet::new(), DopeFilterMode::AllAnimated);
        let after_tracks = collect_tracks(&after, &HashSet::new(), DopeFilterMode::AllAnimated);
        let before_labels: Vec<String> = before_tracks.iter().map(|t| t.label.clone()).collect();
        let after_labels: Vec<String> = after_tracks.iter().map(|t| t.label.clone()).collect();
        assert_eq!(before_labels, after_labels);
        assert_eq!(
            before_labels,
            vec!["Grade.gain.R", "Grade.gain.G", "Roto Shape 1 [Add]"]
        );
        assert_eq!(before_tracks[0].node_id, NodeId(2));
        assert_eq!(before_tracks[2].node_id, NodeId(4));
        assert_eq!(after_tracks[0].node_id, NodeId(3));
        assert_eq!(after_tracks[2].node_id, NodeId(2));
    }

    #[test]
    fn dope_sheet_deleting_one_of_two_roto_keys_keeps_remaining_key_visible_and_deleting_last_clears_animation()
     {
        let mut graph = sample_graph();
        let mut panel = DopeSheetPanel {
            selected_keys: BTreeSet::from([DopeKeyId {
                target: DopeTrackTarget::RotoShape {
                    node: NodeId(2),
                    shape_index: 0,
                },
                frame_key: quantize_frame_key(10.0),
            }]),
            ..Default::default()
        };
        let messages = panel.delete_selected_keys(&graph);
        assert_eq!(messages.len(), 1);
        let KernelMessage::Execute(command) = &messages[0] else {
            panic!("expected one atomic delete command");
        };
        graph.apply_command(command);
        let visible = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        let roto_track = visible.iter().find(|track| track.is_roto);
        let Some(roto_track) = roto_track else {
            panic!("remaining Roto key must stay visible");
        };
        assert_eq!(roto_track.frames, vec![1.0]);
        let Some(KnobValue::Text(text)) =
            graph.node(NodeId(2)).and_then(|n| n.knobs.get("roto_data"))
        else {
            panic!("roto data must remain text");
        };
        let doc = RotoDocument::decode(text);
        assert!(doc.shapes[0].animated);
        assert_eq!(doc.shapes[0].keyframes.len(), 1);
        assert_eq!(doc.shapes[0].keyframes[0].frame, 1.0);
        assert_eq!(doc.shapes[0].keyframes[0].points, sample_points());

        panel.selected_keys = BTreeSet::from([DopeKeyId {
            target: DopeTrackTarget::RotoShape {
                node: NodeId(2),
                shape_index: 0,
            },
            frame_key: quantize_frame_key(1.0),
        }]);
        let messages = panel.delete_selected_keys(&graph);
        assert_eq!(messages.len(), 1);
        let KernelMessage::Execute(command) = &messages[0] else {
            panic!("expected one atomic delete command");
        };
        graph.apply_command(command);
        let Some(KnobValue::Text(text)) =
            graph.node(NodeId(2)).and_then(|n| n.knobs.get("roto_data"))
        else {
            panic!("roto data must remain text");
        };
        let doc = RotoDocument::decode(text);
        assert!(!doc.shapes[0].animated);
        assert_eq!(doc.shapes[0].keyframes.len(), 1);
        assert_eq!(doc.shapes[0].keyframes[0].frame, 1.0);
        assert_eq!(doc.shapes[0].keyframes[0].points, sample_points());
        let after = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        assert!(after.iter().all(|track| !track.is_roto));
    }

    #[test]
    fn fit_view_handles_tracks_and_empty_fallback() {
        let graph = sample_graph();
        let tracks = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        let mut panel = DopeSheetPanel::default();
        panel.fit_view(&tracks, 1, 100);
        assert!(panel.frame_min < 1.0);
        assert!(panel.frame_max > 10.0);
        let mut empty = DopeSheetPanel::default();
        empty.fit_view(&[], 1, 100);
        assert!(empty.frame_min < 1.0);
        assert!(empty.frame_max > 100.0);
    }

    #[test]
    fn dope_sheet_skips_roto_clones_and_resolves_selected_clone_to_root() {
        let mut graph = sample_graph();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(3),
            kind: "Grade".into(),
            x: 20.0,
            y: 20.0,
        });
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(3),
            name: "mix".into(),
            curves: vec![AnimationCurve {
                keys: vec![
                    Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                    Keyframe::new(10.0, 1.0, InterpMode::Smooth),
                ],
            }],
            previous: Vec::new(),
        });
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(4),
            kind: "Roto".into(),
            x: 160.0,
            y: 20.0,
        });
        let clone_doc = RotoDocument {
            shapes: vec![RotoShape {
                op: RotoShapeOp::Add,
                closed: true,
                animated: true,
                keyframes: vec![
                    RotoKeyframe {
                        frame: 1.0,
                        points: sample_points(),
                    },
                    RotoKeyframe {
                        frame: 10.0,
                        points: sample_points(),
                    },
                ],
            }],
        };
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NodeId(4),
            knob: "roto_data".into(),
            value: KnobValue::Text(clone_doc.encode()),
            previous: KnobValue::Text(String::new()),
        });
        for (node, source) in [(NodeId(3), NodeId(1)), (NodeId(4), NodeId(2))] {
            graph.apply_command(&UndoableCommand::SetCloneSource {
                node,
                source: Some(source),
                previous: None,
            });
        }

        let all = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        assert_eq!(all.len(), 2, "linked clones must not duplicate tracks");
        assert!(all.iter().all(|track| track.node_id != NodeId(3)));
        assert!(all.iter().all(|track| track.node_id != NodeId(4)));

        let selected_clone_roto = collect_tracks(
            &graph,
            &HashSet::from([NodeId(4)]),
            DopeFilterMode::SelectedOnly,
        );
        assert_eq!(selected_clone_roto.len(), 1);
        assert_eq!(
            selected_clone_roto[0].target,
            DopeTrackTarget::RotoShape {
                node: NodeId(2),
                shape_index: 0,
            }
        );

        let selected_clone_numeric = collect_tracks(
            &graph,
            &HashSet::from([NodeId(3)]),
            DopeFilterMode::SelectedOnly,
        );
        assert_eq!(selected_clone_numeric.len(), 1);
        assert_eq!(
            selected_clone_numeric[0].target,
            DopeTrackTarget::NumericCurve {
                node: NodeId(1),
                knob: "mix".into(),
                channel: 0,
            }
        );
    }

    #[test]
    fn dope_sheet_drag_returning_to_origin_emits_restore_preview_and_no_undo() {
        let graph = sample_graph();
        let initial_selection = BTreeSet::from([
            DopeKeyId {
                target: DopeTrackTarget::NumericCurve {
                    node: NodeId(1),
                    knob: "mix".into(),
                    channel: 0,
                },
                frame_key: quantize_frame_key(10.0),
            },
            DopeKeyId {
                target: DopeTrackTarget::RotoShape {
                    node: NodeId(2),
                    shape_index: 0,
                },
                frame_key: quantize_frame_key(10.0),
            },
        ]);
        let mut panel = DopeSheetPanel {
            selected_keys: initial_selection.clone(),
            ..Default::default()
        };
        panel.start_slide_drag(&graph, Pos2::new(100.0, 20.0));
        let moved = panel.update_active_drag(Pos2::new(115.0, 20.0), 1.0, 0.0);
        assert_eq!(moved.len(), 2, "moving drag must preview both sources");
        let restored = panel.update_active_drag(Pos2::new(100.0, 20.0), 1.0, 0.0);
        assert_eq!(
            restored.len(),
            2,
            "returning to origin must restore both previewed sources"
        );
        let mut saw_curve_restore = false;
        let mut saw_roto_restore = false;
        for message in &restored {
            match message {
                KernelMessage::PreviewKnobCurve { curves, .. } => {
                    saw_curve_restore = true;
                    let frames: Vec<f64> = curves[0].keys.iter().map(|key| key.frame).collect();
                    assert_eq!(frames, vec![1.0, 10.0]);
                }
                KernelMessage::PreviewKnob { value, .. } => {
                    saw_roto_restore = true;
                    let KnobValue::Text(text) = value else {
                        panic!("roto restore preview must be text");
                    };
                    let doc = RotoDocument::decode(text);
                    let frames: Vec<f64> = doc.shapes[0]
                        .keyframes
                        .iter()
                        .map(|key| key.frame)
                        .collect();
                    assert_eq!(frames, vec![1.0, 10.0]);
                }
                other => panic!("unexpected restore message {other:?}"),
            }
        }
        assert!(saw_curve_restore && saw_roto_restore);
        let release = panel.release_active_drag();
        assert!(
            release
                .iter()
                .all(|message| !matches!(message, KernelMessage::Execute(_))),
            "return-to-origin release must not emit an undo command: {release:?}"
        );
        assert_eq!(panel.selected_keys, initial_selection);

        // A release with no net change after a preview must restore the live
        // mirror and still emit zero undo commands.
        panel.start_slide_drag(&graph, Pos2::new(100.0, 20.0));
        let moved = panel.update_active_drag(Pos2::new(111.0, 20.0), 1.0, 0.0);
        assert_eq!(moved.len(), 2);
        if let Some(drag) = panel.drag.as_mut() {
            drag.transform = DragTransform::Slide { delta: 0.0 };
        }
        let release = panel.release_active_drag();
        assert_eq!(release.len(), 2);
        assert!(
            release
                .iter()
                .all(|message| !matches!(message, KernelMessage::Execute(_))),
            "no-net-change release must not emit an undo command"
        );
    }

    #[test]
    fn dope_sheet_subframe_keys_keep_distinct_identities() {
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Grade".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "mix".into(),
            curves: vec![AnimationCurve {
                keys: vec![
                    Keyframe::new(1.25, 0.0, InterpMode::Smooth),
                    Keyframe::new(1.75, 1.0, InterpMode::Smooth),
                ],
            }],
            previous: Vec::new(),
        });
        let tracks = collect_tracks(&graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].frames, vec![1.25, 1.75]);

        let first_key = quantize_frame_key(1.25);
        let second_key = quantize_frame_key(1.75);
        assert_ne!(first_key, second_key);
        assert_eq!(keys_at_frame(&tracks, first_key).len(), 1);
        assert_eq!(keys_at_frame(&tracks, second_key).len(), 1);
        let summary = summary_frames(&tracks);
        assert_eq!(summary.len(), 2);
        assert!(
            summary
                .iter()
                .any(|(key, frame)| *key == first_key && *frame == 1.25)
        );
        assert!(
            summary
                .iter()
                .any(|(key, frame)| *key == second_key && *frame == 1.75)
        );

        let mut panel = DopeSheetPanel {
            selected_keys: keys_at_frame(&tracks, first_key).into_iter().collect(),
            ..Default::default()
        };
        let messages = panel.slide_selected_keys(&graph, 2.0);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &messages[0] else {
            panic!("expected one atomic slide batch");
        };
        let UndoableCommand::SetKnobCurve { curves, .. } = &commands[0] else {
            panic!("expected curve update");
        };
        let frames: Vec<f64> = curves[0].keys.iter().map(|key| key.frame).collect();
        assert_eq!(frames, vec![1.75, 3.25]);
        assert!(
            panel
                .selected_keys
                .iter()
                .all(|key| key.frame_key == quantize_frame_key(3.25))
        );

        let mut delete_panel = DopeSheetPanel {
            selected_keys: keys_at_frame(&tracks, first_key).into_iter().collect(),
            ..Default::default()
        };
        let messages = delete_panel.delete_selected_keys(&graph);
        let KernelMessage::Execute(UndoableCommand::Batch(commands)) = &messages[0] else {
            panic!("expected one atomic delete batch");
        };
        let UndoableCommand::SetKnobCurve { curves, .. } = &commands[0] else {
            panic!("expected curve update");
        };
        assert_eq!(curves[0].keys.len(), 1);
        assert!((curves[0].keys[0].frame - 1.75).abs() < 1e-4);
    }

    #[test]
    fn dope_sheet_off_range_keys_do_not_hijack_boundary_hits() {
        let panel = DopeSheetPanel {
            frame_min: 0.0,
            frame_max: 10.0,
            ..Default::default()
        };
        let grid = Rect::from_min_size(Pos2::new(100.0, 0.0), Vec2::new(100.0, 50.0));
        assert!((panel.frame_to_x(grid, 0.0) - 100.0).abs() < 1e-3);
        assert!((panel.frame_to_x(grid, 10.0) - 200.0).abs() < 1e-3);
        let before = panel.frame_to_x(grid, -5.0);
        let after = panel.frame_to_x(grid, 15.0);
        assert!(
            before < grid.left(),
            "off-range left key must not clamp onto grid"
        );
        assert!(
            after > grid.right(),
            "off-range right key must not clamp onto grid"
        );

        let track = DopeTrack {
            target: DopeTrackTarget::NumericCurve {
                node: NodeId(1),
                knob: "mix".into(),
                channel: 0,
            },
            label: "Grade.mix".into(),
            node_id: NodeId(1),
            is_roto: false,
            frames: vec![-5.0, 1.0, 5.0, 15.0],
        };
        let positions = track_key_positions(
            std::slice::from_ref(&track),
            grid,
            0.0,
            0.0,
            10.0,
            |frame| panel.frame_to_x(grid, frame),
        );
        assert_eq!(positions.len(), 2);
        assert!(positions.iter().all(|(id, pos)| pos.x >= grid.left()
            && pos.x <= grid.right()
            && id.frame_key != quantize_frame_key(-5.0)
            && id.frame_key != quantize_frame_key(15.0)));
        let summary: Vec<_> = summary_frames(std::slice::from_ref(&track))
            .into_iter()
            .filter(|(_, frame)| frame_is_visible(*frame, 0.0, 10.0))
            .filter_map(|(frame_key, frame)| {
                let pos = Pos2::new(panel.frame_to_x(grid, frame), 25.0);
                (pos.x >= grid.left() && pos.x <= grid.right()).then_some((frame_key, pos))
            })
            .collect();
        assert_eq!(summary.len(), 2);
        assert!(
            frame_is_visible(0.0, 0.0, 10.0)
                && frame_is_visible(10.0, 0.0, 10.0)
                && !frame_is_visible(-1.0, 0.0, 10.0)
                && !frame_is_visible(11.0, 0.0, 10.0)
        );
    }
}
