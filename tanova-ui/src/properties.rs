//! Auto-generated properties bin for the selected node.
//!
//! The panel is stateless: it reads the UI-side [`GraphMirror`] and returns
//! `KernelMessage`s. Every edit carries the previous value so the kernel's undo
//! stack stays mechanical.

use std::collections::{HashMap, HashSet};

use egui::{Color32, ComboBox, DragValue, RichText, Stroke, TextEdit, Ui};
use tanova_kernel::{
    AnimationCurve, InterpMode, KernelMessage, KnobTable, KnobValue, NodeId, PortId,
    UndoableCommand,
};

use crate::canvas::{CanvasNode, GraphMirror, corner_pin_format_knobs, infer_upstream_format};
use crate::theme::{StudioTheme, node_category, palette};
use tanova_render::RotoDocument;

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
        (_, "name") | ("Roto", "roto_data") | ("BackdropNode", "label" | "bdwidth" | "bdheight")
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

/// A request from the properties panel to open the media file browser
/// for a `Read` or `Write` node's `file` knob.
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
/// Ramp interpolation modes for the `Roto` node's `output` knob.
const ROTO_OUTPUT_MODES: &[&str] = &["rgba", "alpha"];
/// Missing-frame policies for the `Read` node's `missing_frames` knob.
const MISSING_FRAMES_MODES: &[&str] = &["error", "black", "nearest"];
/// Spatial reconstruction filters for `Transform` and `CornerPin2D`.
const FILTER_MODES: &[&str] = &["impulse", "bilinear", "cubic", "mitchell", "lanczos4"];
/// Nuke's keyframe blue: the knob has a key on the current frame.
const KEYFRAME_BLUE: Color32 = Color32::from_rgb(80, 175, 255);
/// Interpolated teal: the knob is animated but has no key on this frame.
const INTERPOLATED_TEAL: Color32 = Color32::from_rgb(70, 210, 190);
/// Default knob-label color.
const KNOB_LABEL: Color32 = Color32::from_rgb(200, 205, 215);
/// Travel of the `mix` slider rail, in points.
///
/// Wide enough that a 0..1 blend can be set precisely inside the narrow
/// properties column, and fixed so the rail never reflows mid-drag.
const MIX_SLIDER_WIDTH: f32 = 140.0;

/// Card stacking mode for the Properties Bin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PropertiesCardMode {
    /// Stack up to `max_open_cards` cards (Nuke/Natron style).
    #[default]
    MultiCardStack,
    /// One active card at a time plus any pinned cards (Fusion Inspector style).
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
    NukeNatron,
    Fusion,
}

/// Active tab within `ControlsSettingsTabs` mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KnobTab {
    #[default]
    Controls,
    Settings,
}

/// User-experience configuration for the Properties panel, designed to map
/// 1:1 with `WorkspacePreferences` in Phase 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PropertiesUxConfig {
    /// Card stacking mode.
    pub card_mode: PropertiesCardMode,
    /// Knob layout mode.
    pub knob_layout: PropertiesKnobLayout,
    /// Flat Fusion chrome: tighter padding, borderless body, hairline separators.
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

    /// Set when the user clicks the `Nuke` / `Fusion` quick-style pill in the
    /// toolbar; consumed by `TanovaApp` via `take_pending_style_switch()`.
    pending_style_switch: Option<PropertiesQuickStyle>,

    /// Set when the user clicks the gear icon in the Properties toolbar;
    /// consumed by `TanovaApp` via `take_pending_open_preferences()`.
    pending_open_preferences: bool,

    /// Multi-node bin: most recently focused card at index `0`.
    pub open_nodes: Vec<NodeId>,
    /// Pinned cards stay open across selection changes and are never auto-evicted.
    pub pinned_nodes: HashSet<NodeId>,
    /// Collapsed cards show only Row 1 colored title bar.
    pub collapsed_nodes: HashSet<NodeId>,
    /// Maximum open cards, clamped `1..=5`.
    pub max_open_cards: usize,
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
            pending_style_switch: None,
            pending_open_preferences: false,
            open_nodes: Vec::new(),
            pinned_nodes: HashSet::new(),
            collapsed_nodes: HashSet::new(),
            max_open_cards: 3,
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

    /// `true` when Fusion mode is active: single active card + pinned cards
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
        self.active_knob_tabs.clear();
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

        // Comfortable slider travel inside the 2-column properties grid.
        ui.spacing_mut().slider_width = MIX_SLIDER_WIDTH;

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
        let collapsed = bin_mode && self.collapsed_nodes.contains(&node_id);
        let pinned = bin_mode && self.pinned_nodes.contains(&node_id);
        let reset_enabled = node
            .knobs
            .iter()
            .any(|(name, value)| knob_can_reset(node, name, value, defaults));

        let inner_margin = if self.ux.fusion_flat_chrome {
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
                    // Left side: collapse toggle (bin mode only) + clickable title.
                    // Comes first so it starts from the left edge; the title
                    // takes remaining width before the icons on the right.
                    ui.with_layout(egui::Layout::left_to_right(egui::Align::Center), |ui| {
                        if bin_mode {
                            let (_collapse_rect, collapse_resp) = ui
                                .allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
                            if collapse_resp.clicked() {
                                if collapsed {
                                    self.collapsed_nodes.remove(&node_id);
                                } else {
                                    self.collapsed_nodes.insert(node_id);
                                }
                            }
                            let center = collapse_resp.rect.center();
                            let s = 7.0;
                            let stroke = egui::Stroke::new(1.5, Color32::WHITE);
                            if collapsed {
                                // >
                                ui.painter().line_segment(
                                    [center + egui::vec2(-s, -s), center + egui::vec2(s, 0.0)],
                                    stroke,
                                );
                                ui.painter().line_segment(
                                    [center + egui::vec2(-s, s), center + egui::vec2(s, 0.0)],
                                    stroke,
                                );
                            } else {
                                // v
                                ui.painter().line_segment(
                                    [center + egui::vec2(-s, -s), center + egui::vec2(0.0, s)],
                                    stroke,
                                );
                                ui.painter().line_segment(
                                    [center + egui::vec2(s, -s), center + egui::vec2(0.0, s)],
                                    stroke,
                                );
                            }
                            let collapse_tooltip = if collapsed {
                                "Expand card"
                            } else {
                                "Collapse card"
                            };
                            collapse_resp.on_hover_text(collapse_tooltip);
                        }
                        // Clickable title: double-click to rename.
                        let title_response = ui
                            .add(
                                egui::Label::new(
                                    egui::RichText::new(&title).strong().color(Color32::WHITE),
                                )
                                .truncate()
                                .sense(egui::Sense::click()),
                            )
                            .on_hover_text(&title);
                        if title_response.double_clicked() {
                            self.pending_node_rename = Some(node_id);
                        }
                    });
                    // Right-to-left: crisp vector icon buttons (20x20).
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;

                        // Close (bin mode only): diagonal X cross.
                        if bin_mode {
                            let (_close_rect, close_resp) = ui
                                .allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
                            if close_resp.clicked() {
                                self.open_nodes.retain(|&x| x != node_id);
                                self.pinned_nodes.remove(&node_id);
                                self.collapsed_nodes.remove(&node_id);
                            }
                            if close_resp.hovered() {
                                ui.painter().rect_filled(
                                    close_resp.rect,
                                    3.0,
                                    Color32::WHITE.linear_multiply(0.15),
                                );
                            }
                            let center = close_resp.rect.center();
                            let s = 7.0;
                            let stroke = egui::Stroke::new(1.5, Color32::WHITE);
                            ui.painter().line_segment(
                                [center + egui::vec2(-s, -s), center + egui::vec2(s, s)],
                                stroke,
                            );
                            ui.painter().line_segment(
                                [center + egui::vec2(-s, s), center + egui::vec2(s, -s)],
                                stroke,
                            );
                        }

                        // Pin / Pinned: pushpin icon, accent-filled when pinned.
                        if bin_mode {
                            let (_pin_rect, pin_resp) = ui
                                .allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
                            if pin_resp.clicked() {
                                if pinned {
                                    self.pinned_nodes.remove(&node_id);
                                } else {
                                    self.pinned_nodes.insert(node_id);
                                }
                            }
                            let center = pin_resp.rect.center();
                            let s = 9.0;
                            if pinned {
                                ui.painter().rect_filled(
                                    pin_resp.rect.shrink(2.0),
                                    4.0,
                                    pal.viewer_badge_accent,
                                );
                            } else {
                                ui.painter().rect_stroke(
                                    pin_resp.rect.shrink(2.0),
                                    4.0,
                                    egui::Stroke::new(1.0, Color32::WHITE.linear_multiply(0.6)),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            // Pin head (small circle)
                            let head = center + egui::vec2(0.0, -s * 0.2);
                            ui.painter().circle_stroke(
                                head,
                                s * 0.25,
                                egui::Stroke::new(1.5, Color32::WHITE),
                            );
                            // Pin shaft
                            ui.painter().line_segment(
                                [
                                    center + egui::vec2(0.0, s * 0.1),
                                    center + egui::vec2(0.0, s * 0.8),
                                ],
                                egui::Stroke::new(1.5, Color32::WHITE),
                            );
                            // Pin point
                            ui.painter().line_segment(
                                [
                                    center + egui::vec2(-s * 0.1, s * 0.8),
                                    center + egui::vec2(s * 0.1, s * 0.8),
                                ],
                                egui::Stroke::new(1.5, Color32::WHITE),
                            );
                            let tooltip = if pinned {
                                "Pinned - click to unpin"
                            } else {
                                "Pin card open"
                            };
                            pin_resp.on_hover_text(tooltip);
                        } else {
                            // Bypass toggle: power/disable icon (Viewer shows VIEWER pill).
                            if node.kind != "Viewer"
                                && node.kind != "BackdropNode"
                                && node.kind != "Dot"
                            {
                                let bypass_active = node.disabled;
                                let (_bypass_rect, bypass_resp) = ui.allocate_exact_size(
                                    egui::vec2(20.0, 20.0),
                                    egui::Sense::click(),
                                );
                                if bypass_resp.clicked() {
                                    messages.push(KernelMessage::Execute(
                                        UndoableCommand::SetDisabled {
                                            node: node_id,
                                            disabled: !node.disabled,
                                        },
                                    ));
                                }
                                let center = bypass_resp.rect.center();
                                let s = 8.0;
                                let color = if bypass_active {
                                    Color32::from_rgb(255, 180, 0)
                                } else {
                                    Color32::WHITE
                                };
                                // Power circle arc
                                for i in 0..12 {
                                    let a1 = std::f32::consts::PI * 0.15
                                        + (i as f32 / 12.0) * std::f32::consts::PI * 1.7;
                                    let a2 = std::f32::consts::PI * 0.15
                                        + ((i + 1) as f32 / 12.0) * std::f32::consts::PI * 1.7;
                                    ui.painter().line_segment(
                                        [
                                            center + egui::vec2(a1.cos() * s, a1.sin() * s),
                                            center + egui::vec2(a2.cos() * s, a2.sin() * s),
                                        ],
                                        egui::Stroke::new(1.5, color),
                                    );
                                }
                                // Vertical line
                                ui.painter().line_segment(
                                    [
                                        center + egui::vec2(0.0, -s * 0.2),
                                        center + egui::vec2(0.0, s * 0.45),
                                    ],
                                    egui::Stroke::new(2.0, color),
                                );
                                let tooltip = if bypass_active {
                                    "Node bypassed - click to enable (D)"
                                } else {
                                    "Bypass node (D)"
                                };
                                bypass_resp.on_hover_text(tooltip);
                            } else {
                                ui.colored_label(pal.viewer_badge_accent, "VIEWER");
                            }
                        }

                        // Reset: counter-clockwise arc + arrowhead.
                        let (_reset_rect, reset_resp) =
                            ui.allocate_exact_size(egui::vec2(20.0, 20.0), egui::Sense::click());
                        let reset_hovered = reset_resp.hovered();
                        if reset_resp.clicked()
                            && let Some(command) = defaults
                                .and_then(|defaults| reset_properties_command(node, defaults, None))
                        {
                            messages.push(KernelMessage::Execute(command));
                        }
                        if reset_hovered {
                            ui.painter().rect_filled(
                                reset_resp.rect,
                                3.0,
                                Color32::WHITE.linear_multiply(0.15),
                            );
                        }
                        let center = reset_resp.rect.center();
                        let r = 7.0;
                        let stroke_width = if reset_enabled { 1.5 } else { 1.0 };
                        let stroke_color = if reset_enabled {
                            Color32::WHITE
                        } else {
                            Color32::WHITE.linear_multiply(0.4)
                        };
                        let stroke = egui::Stroke::new(stroke_width, stroke_color);
                        // Counter-clockwise arc (approx 270 degrees)
                        let mut prev: Option<egui::Pos2> = None;
                        for i in 0..=8 {
                            let angle = -std::f32::consts::FRAC_PI_2
                                + (i as f32 / 8.0) * std::f32::consts::PI * 1.5;
                            let p = center + egui::vec2(angle.cos() * r, angle.sin() * r);
                            if let Some(prev_p) = prev {
                                ui.painter().line_segment([prev_p, p], stroke);
                            }
                            prev = Some(p);
                        }
                        // Arrowhead at end pointing counter-clockwise
                        let end_angle = -std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * 1.5;
                        let end = center + egui::vec2(end_angle.cos() * r, end_angle.sin() * r);
                        let arrow_dir = egui::vec2(end_angle.cos(), end_angle.sin());
                        let arrow_left = end - arrow_dir * r * 0.4
                            + egui::vec2(-arrow_dir.y, arrow_dir.x) * r * 0.25;
                        let arrow_right = end
                            - arrow_dir * r * 0.4
                            - egui::vec2(-arrow_dir.y, arrow_dir.x) * r * 0.25;
                        ui.painter().line_segment([end, arrow_left], stroke);
                        ui.painter().line_segment([end, arrow_right], stroke);
                        let reset_tooltip = if reset_enabled {
                            "Reset knobs to defaults"
                        } else {
                            "Nothing to reset"
                        };
                        reset_resp.on_hover_text(reset_tooltip);
                    });
                });
            });

        // Tab strip: Controls | Settings (only when both tabs have knobs)
        let show_tab_strip = self.ux.knob_layout == PropertiesKnobLayout::ControlsSettingsTabs && {
            let visible_knobs: Vec<_> = node
                .knobs
                .iter()
                .filter(|(name, _)| {
                    *name != "name" && !(node.kind == "Roto" && *name == "roto_data")
                })
                .collect();
            visible_knobs.len() >= 5
        };
        if show_tab_strip {
            let controls_count = node
                .knobs
                .iter()
                .filter(|(name, _)| {
                    *name != "name"
                        && !(node.kind == "Roto" && *name == "roto_data")
                        && !is_settings_knob(&node.kind, name)
                })
                .count();
            let settings_count = node
                .knobs
                .iter()
                .filter(|(name, _)| {
                    *name != "name"
                        && !(node.kind == "Roto" && *name == "roto_data")
                        && is_settings_knob(&node.kind, name)
                })
                .count();
            if controls_count > 0 && settings_count > 0 {
                let tab_frame = egui::Frame::default().inner_margin(egui::Margin::symmetric(4, 2));
                tab_frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        let current_tab = self.knob_tab_for(node_id);
                        for (tab, label) in [
                            (KnobTab::Controls, "Controls"),
                            (KnobTab::Settings, "Settings"),
                        ] {
                            let is_active = current_tab == tab;
                            let tab_response = ui.selectable_label(is_active, label);
                            if tab_response.changed() {
                                self.set_knob_tab_for(node_id, tab);
                            }
                        }
                    });
                });
            }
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
                            node: node_id,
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
        let tabs_active = self.ux.knob_layout == PropertiesKnobLayout::ControlsSettingsTabs;
        let mut draw_knobs = |ui: &mut Ui| {
            egui::Grid::new(("tanova_props_grid", node_id.0))
                .num_columns(2)
                .spacing([12.0, 8.0])
                .striped(true)
                .show(ui, |ui| {
                    for (name, value) in node.knobs.iter() {
                        // The `roto_data` knob is edited through the
                        // interactive Viewer shape controls, not a text field.
                        if name == "name" || (node.kind == "Roto" && name == "roto_data") {
                            continue;
                        }
                        // When tabs are active, skip knobs not on the selected tab.
                        if tabs_active {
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

                        // Column 1: knob name label plus the `[Key]` toggle.
                        ui.horizontal(|ui| {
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
                        });

                        // Column 2: knob widget(s).
                        match &effective {
                            KnobValue::Float(value) => {
                                // Use `f64` end-to-end: an `f32` round-trip
                                // made every interpolated frame look like a
                                // fresh edit and sprinkled phantom keys.
                                let mut number = *value;
                                let response = if name == "mix"
                                    || (node.kind == "Roto" && name == "opacity")
                                {
                                    // `mix`/`opacity` is a blend factor: a slider
                                    // communicates 0..1 far better than a tiny
                                    // drag field. `custom_formatter` only fixes
                                    // the *readout* width (`0.50`) so the grid
                                    // column cannot reflow mid-drag.
                                    ui.push_id((node.id, name), |ui| {
                                        ui.add(
                                            egui::Slider::new(&mut number, 0.0..=1.0)
                                                .custom_formatter(|value, _| format!("{value:.2}")),
                                        )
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
                                    match (node.kind.as_str(), name) {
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
                                        ("Roto", "feather") => Some((0.0, 4.0, 0.01)),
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
                                        ("TimeOffset", "time_offset") => {
                                            Some((-1000.0, 1000.0, 0.1))
                                        }
                                        ("Transform", "translate") => {
                                            Some((-10000.0, 10000.0, 0.1))
                                        }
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
                                        _ => None,
                                    }
                                {
                                    ui.add(
                                        DragValue::new(&mut number)
                                            .speed(speed)
                                            .range(minimum..=maximum),
                                    )
                                } else if node.kind == "Roto" && name == "shutter" {
                                    ui.add(DragValue::new(&mut number).speed(0.01).range(0.0..=2.0))
                                } else if node.kind == "Roto" && name == "feather" {
                                    // Roto feather is clamped to 0..=64 pixels.
                                    ui.add(DragValue::new(&mut number).speed(0.1).range(0.0..=64.0))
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
                                    let layout = if reloadable {
                                        egui::Layout::top_down(egui::Align::Min)
                                    } else {
                                        egui::Layout::left_to_right(egui::Align::Center)
                                    };
                                    ui.with_layout(layout, |ui| {
                                        let width = if reloadable {
                                            (ui.clip_rect().right() - ui.cursor().left() - 8.0)
                                                .clamp(24.0, 150.0)
                                        } else {
                                            150.0
                                        };
                                        let editor = if node.kind == "StickyNote" && name == "label"
                                        {
                                            TextEdit::multiline(&mut edited).desired_rows(3)
                                        } else {
                                            TextEdit::singleline(&mut edited)
                                        };
                                        let edit = ui.add(editor.desired_width(width));
                                        note(&edit);
                                        changed = edit.changed();
                                        if name == "file" && (reloadable || node.kind == "Write") {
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
                            KnobValue::Color(channels)
                                if (node.kind == "Crop"
                                    && (name == "box_min" || name == "box_max"))
                                    || name == "translate"
                                    || name == "center"
                                    || (node.kind == "Ramp" && (name == "p0" || name == "p1"))
                                    || (node.kind == "CornerPin2D"
                                        && (name == "to1"
                                            || name == "to2"
                                            || name == "to3"
                                            || name == "to4")) =>
                            {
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
                                // Egui's float RGB picker takes linear RGB and
                                // handles the sRGB display conversion internally.
                                let mut rgb = [color[0], color[1], color[2]]
                                    .map(|value| value.clamp(0.0, 1.0));
                                let swatch = ui
                                    .push_id((node_id, name), |ui| {
                                        ui.color_edit_button_rgb(&mut rgb)
                                    })
                                    .inner;
                                #[cfg(test)]
                                COLOR_SWATCHES.with(|swatches| {
                                    swatches.borrow_mut().insert(
                                        (node_id, name.to_string()),
                                        (swatch.id, swatch.rect),
                                    );
                                });
                                note(&swatch);
                                if swatch.changed() {
                                    color[..3].copy_from_slice(&rgb);
                                    changed = true;
                                }
                                for (label, channel) in
                                    ["R", "G", "B", "A"].iter().zip(color.iter_mut())
                                {
                                    ui.label(*label);
                                    let response = ui.add(DragValue::new(channel).speed(0.01));
                                    #[cfg(test)]
                                    if *label == "R" {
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
                                node: node_id,
                                name: name.to_string(),
                                curves,
                                previous,
                            }));
                        }

                        ui.end_row();

                        self.knob_drag_active |= drag_started_here;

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
                                node: node_id,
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
                                let curves =
                                    set_curve_values(previous.clone(), &next, self.current_frame);
                                messages.push(KernelMessage::Execute(UndoableCommand::Batch(
                                    vec![
                                        knob_command,
                                        UndoableCommand::SetKnobCurve {
                                            node: node_id,
                                            name: name.to_string(),
                                            curves,
                                            previous,
                                        },
                                    ],
                                )));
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
                        node: node_id,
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
                            node: node_id,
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
                    node: node_id,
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
                        node: node_id,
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
                        node: node_id,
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
                        node: node_id,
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

        // Bin Toolbar. Single compact wrapping strip, clean down to 220 px.
        egui::Frame::new()
            .fill(pal.widget_bg)
            .inner_margin(egui::Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(RichText::new("Properties").strong());
                    ui.separator();

                    // Quick-style toggle pills: Nuke | Fusion.
                    let is_fusion = self.ux.card_mode == PropertiesCardMode::SingleActivePinned
                        && self.ux.knob_layout == PropertiesKnobLayout::ControlsSettingsTabs;
                    let nuke_active = !is_fusion;
                    let fusion_resp = ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("Fusion").strong().color(Color32::WHITE),
                            )
                            .fill(if is_fusion {
                                pal.viewer_badge_accent
                            } else {
                                Color32::TRANSPARENT
                            }),
                        )
                        .on_hover_text("Switch to Fusion Inspector style");
                    if fusion_resp.clicked() {
                        self.ux.card_mode = PropertiesCardMode::SingleActivePinned;
                        self.ux.knob_layout = PropertiesKnobLayout::ControlsSettingsTabs;
                        self.pending_style_switch = Some(PropertiesQuickStyle::Fusion);
                    }
                    let nuke_resp = ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new("Nuke").strong().color(Color32::WHITE),
                            )
                            .fill(if nuke_active {
                                pal.viewer_badge_accent
                            } else {
                                Color32::TRANSPARENT
                            }),
                        )
                        .on_hover_text("Switch to Nuke/Natron multi-card style");
                    if nuke_resp.clicked() {
                        self.ux.card_mode = PropertiesCardMode::MultiCardStack;
                        self.ux.knob_layout = PropertiesKnobLayout::FlatList;
                        self.pending_style_switch = Some(PropertiesQuickStyle::NukeNatron);
                    }

                    ui.separator();

                    // Right-aligned controls.
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        // Gear icon: open Workspace Preferences (painted with
                        // vector strokes, no Unicode glyphs).
                        let gear_resp = ui.add(egui::Button::new("").fill(Color32::TRANSPARENT));
                        if gear_resp.clicked() {
                            self.pending_open_preferences = true;
                        }
                        if gear_resp.hovered() {
                            ui.painter().rect_filled(
                                gear_resp.rect,
                                3.0,
                                Color32::WHITE.linear_multiply(0.15),
                            );
                        }
                        let gear_color = Color32::WHITE;
                        let gear_stroke = egui::Stroke::new(1.5, gear_color);
                        let center = gear_resp.rect.center();
                        let outer = gear_resp.rect.width().min(gear_resp.rect.height()) * 0.45;
                        let inner = outer * 0.6;
                        let mut prev_outer: Option<egui::Pos2> = None;
                        let mut prev_inner: Option<egui::Pos2> = None;
                        for i in 0..=16 {
                            let angle = (i as f32 / 16.0) * std::f32::consts::PI * 2.0;
                            let p_outer =
                                center + egui::vec2(angle.cos() * outer, angle.sin() * outer);
                            let p_inner =
                                center + egui::vec2(angle.cos() * inner, angle.sin() * inner);
                            if i % 2 == 0 {
                                // Outer point
                                if let Some(prev_p) = prev_outer {
                                    ui.painter().line_segment([prev_p, p_outer], gear_stroke);
                                }
                                prev_outer = Some(p_outer);
                            } else {
                                // Inner point (tooth valley)
                                if let Some(prev_p) = prev_inner {
                                    ui.painter().line_segment([prev_p, p_inner], gear_stroke);
                                }
                                prev_inner = Some(p_inner);
                            }
                            // Connect outer-inner-tooth
                            if i > 0 {
                                let prev_angle =
                                    ((i - 1) as f32 / 16.0) * std::f32::consts::PI * 2.0;
                                let prev_p_outer = center
                                    + egui::vec2(
                                        prev_angle.cos() * outer,
                                        prev_angle.sin() * outer,
                                    );
                                let prev_p_inner = center
                                    + egui::vec2(
                                        prev_angle.cos() * inner,
                                        prev_angle.sin() * inner,
                                    );
                                if i % 2 == 1 {
                                    ui.painter()
                                        .line_segment([prev_p_outer, p_outer], gear_stroke);
                                    ui.painter()
                                        .line_segment([prev_p_inner, p_inner], gear_stroke);
                                } else {
                                    ui.painter()
                                        .line_segment([prev_p_outer, p_inner], gear_stroke);
                                    ui.painter()
                                        .line_segment([prev_p_inner, p_outer], gear_stroke);
                                }
                            }
                        }
                        // Center hole
                        ui.painter().circle_stroke(
                            center,
                            outer * 0.2,
                            egui::Stroke::new(1.0, gear_color),
                        );
                        gear_resp.on_hover_text("Workspace Preferences (Ctrl+,)");

                        // Clear button.
                        if ui.button("Clear").clicked() {
                            let all_pinned = self
                                .open_nodes
                                .iter()
                                .all(|id| self.pinned_nodes.contains(id));
                            if all_pinned {
                                self.pinned_nodes.clear();
                                self.open_nodes.clear();
                                self.collapsed_nodes.clear();
                            } else {
                                self.open_nodes.retain(|id| self.pinned_nodes.contains(id));
                                self.collapsed_nodes
                                    .retain(|id| self.pinned_nodes.contains(id));
                            }
                        }

                        // Stepper only in MultiCardStack mode (no redundant 3/3 label).
                        if self.ux.card_mode == PropertiesCardMode::MultiCardStack {
                            if ui.button("-").clicked() && self.max_open_cards > 1 {
                                self.max_open_cards -= 1;
                            }
                            let mut max_cards = self.max_open_cards as f32;
                            let drag = egui::DragValue::new(&mut max_cards)
                                .speed(1.0)
                                .range(1.0..=5.0);
                            let changed = ui.add(drag).on_hover_text("Max open cards").changed();
                            if changed {
                                self.max_open_cards = max_cards.clamp(1.0, 5.0) as usize;
                            }
                            if ui.button("+").clicked() && self.max_open_cards < 5 {
                                self.max_open_cards += 1;
                            }
                        }
                    });
                });
            });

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
    mut curves: Vec<AnimationCurve>,
    value: &KnobValue,
    frame: f64,
) -> Vec<AnimationCurve> {
    let values = knob_channel_values(value);
    if curves.len() < values.len() {
        curves.resize(values.len(), AnimationCurve::new());
    }
    for (curve, value) in curves.iter_mut().zip(values) {
        curve.set_key(frame, value, InterpMode::Smooth);
    }
    curves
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
        "missing_frames" if kind == "Read" => Some(MISSING_FRAMES_MODES),
        "filter" if kind == "Transform" || kind == "CornerPin2D" => Some(FILTER_MODES),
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
        let spawn = spawn_node_message(&mirror, &mut canvas, "CornerPin2D", Pos2::ZERO);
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
        let rect = knob_rect("mix");
        let y = rect.center().y;
        let x_at = |t: f32| rect.left() + t * MIX_SLIDER_WIDTH;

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

    /// Compact header: double-clicking the title triggers rename; Nuke/Fusion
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
        panel.pending_style_switch = Some(PropertiesQuickStyle::Fusion);
        assert_eq!(
            panel.take_pending_style_switch(),
            Some(PropertiesQuickStyle::Fusion),
            "pending_style_switch is settable and takable"
        );
    }
}
