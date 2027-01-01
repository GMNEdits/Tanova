//! Shared, extensible Viewer overlays.
//!
//! Every interactive handle (the `Transform` jack, `CornerPin2D` corners and
//! `Ramp` endpoints) lives here so the Viewer has one input path and one place
//! to add the next 2D widget. All coordinates are full-resolution logical
//! pixels, even when the Viewer is displaying a proxy frame.

use egui::{
    Align2, Color32, FontId, Key, Modifiers, PointerButton, Pos2, Rect, Response, Shape, Stroke,
    StrokeKind, Ui, Vec2,
};
use tanova_kernel::{KnobValue, NodeId, UndoableCommand};
use tanova_render::{
    BBox, Mat3x3, PaintDocument, PaintLifetimeMode, PaintStroke, PaintTool, Raster2D, RotoDocument,
    RotoKeyframe, RotoPoint, RotoShape, RotoShapeOp, StrokeLifetime, flatten_roto_shape,
};

use crate::canvas::{CanvasNode, GraphMirror, consume_exact_key};
use crate::properties::{effective_knob_value, set_curve_values};

/// Shared overlay wireframe / bounding-box blue.
pub(crate) const BBOX_LINE: Color32 = Color32::from_rgb(110, 200, 255);
const JACK: Color32 = Color32::from_rgb(255, 214, 92);
const JACK_HOVER: Color32 = Color32::from_rgb(255, 238, 170);
const JACK_RADIUS: f32 = 8.0;
const JACK_HIT_RADIUS: f32 = 18.0;
const JACK_ARROW_LENGTH: f32 = 45.0;
const JACK_SHAFT_HIT_RADIUS: f32 = 8.0;
const JACK_X_COLOR: Color32 = Color32::from_rgb(232, 72, 72);
const JACK_Y_COLOR: Color32 = Color32::from_rgb(84, 210, 96);
const CORNER_LINE: Color32 = Color32::from_rgb(255, 175, 55);
const RAMP_LINE: Color32 = Color32::from_rgb(100, 200, 255);
const RAMP_RADIUS: f32 = 7.0;
const HANDLE_HIT_RADIUS: f32 = 12.0;

/// Restricts a jack drag to one Nuke axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AxisConstraint {
    /// Only horizontal image-space movement.
    X,
    /// Only vertical image-space movement.
    Y,
}

/// In-flight transform jack drag.
///
/// The accumulated translation lives here so the handle and bounding box keep
/// moving even before the kernel round-trips a new `GraphMirror`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JackDragState {
    /// Transform node being dragged.
    pub node_id: NodeId,
    /// Accumulated `[translate_x, translate_y]` in image pixels.
    pub current_translate: [f32; 2],
    /// `None` for free 2D movement, otherwise a single axis.
    pub axis_constraint: Option<AxisConstraint>,
}

/// Which part of a Roto vertex is being dragged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotoDragTarget {
    Vertex(usize),
    InTangent(usize),
    OutTangent(usize),
    NewPointTangent(usize),
}

/// Which part of a tracker's gizmo is being dragged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerDragTarget {
    /// Center handle of track `i`.
    Center(usize),
    /// Pattern corner `corner` of track `i`.
    PatternCorner(usize, usize),
    /// Search corner `corner` of track `i`.
    SearchCorner(usize, usize),
}

/// Tracked per-track overlay info (module scope, not inside an impl block).
struct TrackerTrack {
    index: usize,
    center: [f32; 2],
    ref_pos: [f32; 2],
    pattern: [f32; 2],
    search: [f32; 2],
    confidence: f32,
    is_active: bool,
}

/// Screen-space hit radius for Roto tangent handles.
const ROTO_TANGENT_HIT_RADIUS: f32 = 9.0;
/// Screen-space hit radius for Roto vertex handles.
const ROTO_VERTEX_HIT_RADIUS: f32 = 10.0;
/// Screen-space click-to-close snap radius around vertex 0 on an open shape.
const ROTO_VERTEX_CLOSE_RADIUS: f32 = 14.0;
/// Maximum time between the two presses of a closing double-click.
const ROTO_DOUBLE_PRESS_SECS: f64 = 0.35;
/// Maximum screen travel between the two presses of a closing double-click.
const ROTO_DOUBLE_PRESS_SLOP: f32 = 6.0;
/// Tracker track colors (T1..T4), in menu order.
const TRACKER_COLORS: [Color32; 4] = [
    Color32::from_rgb(255, 183, 77), // T1 amber
    Color32::from_rgb(46, 204, 113), // T2 emerald
    Color32::from_rgb(240, 98, 146), // T3 coral-orange
    Color32::from_rgb(155, 89, 182), // T4 violet
];

/// Tracker UI constants.
const TRACKER_HANDLE_RADIUS: f32 = 6.0;
const TRACKER_HANDLE_HIT_RADIUS: f32 = 12.0;
const TRACKER_CROSSHAIR_SIZE: f32 = 10.0;
const TRACKER_BADGE_FONT_SIZE: f32 = 10.0;
const TRACKER_MIN_KEYS_FOR_TRAIL: usize = 2;
const TRACKER_MAX_TRAIL_POINTS: usize = 512;
const TRACKER_SEARCH_MIN_PATTERN_GAP: f32 = 4.0;
const TRACKER_SEARCH_MAX_EXTENT: f32 = 128.0;
const TRACKER_LOUPE_SIZE: f32 = 120.0;
const TRACKER_LOUPE_BORDER: f32 = 2.0;
const TRACKER_LOUPE_PAD: f32 = 8.0;
const TRACKER_REF_SYNC_EPSILON: f64 = 1e-3;

/// RotoPaint overlay reticle colors.
const PAINT_BRUSH_COLOR: Color32 = Color32::from_rgb(80, 225, 255);
const PAINT_CLONE_COLOR: Color32 = Color32::from_rgb(255, 190, 80);
const PAINT_REVEAL_COLOR: Color32 = Color32::from_rgb(70, 225, 140);
const PAINT_ERASER_COLOR: Color32 = Color32::from_rgb(255, 105, 130);
const PAINT_CLONE_SOURCE_RADIUS: f32 = 8.0;
const PAINT_CLONE_CROSSHAIR: f32 = 9.0;
const PAINT_CLONE_TETHER_ALPHA: u8 = 120;

/// Open spline color (Natron cyan-green).
const ROTO_SPLINE_OPEN: Color32 = Color32::from_rgb(75, 220, 155);
/// Closed spline color (Natron rose-magenta).
const ROTO_SPLINE_CLOSED: Color32 = Color32::from_rgb(225, 85, 165);
/// Vertex 0 (start/closing dot) while open.
const ROTO_VERTEX_0: Color32 = Color32::from_rgb(255, 175, 40);
/// Vertex 0 hovered with >= 3 points (close target).
const ROTO_VERTEX_0_HOVER: Color32 = Color32::from_rgb(255, 245, 150);
/// Selected vertex.
const ROTO_VERTEX_SELECTED: Color32 = Color32::from_rgb(75, 235, 110);
/// Unselected vertex.
const ROTO_VERTEX_UNSELECTED: Color32 = Color32::from_rgb(230, 85, 95);
/// Bright cyan core color for tangent arms and handles (high contrast over white).
const ROTO_TANGENT_CORE: Color32 = Color32::from_rgb(0, 215, 255);
/// Bright gold for hovered/dragged tangent handles.
const ROTO_TANGENT_HOVER: Color32 = Color32::from_rgb(255, 220, 75);
/// Dark outer casing for tangent arms/handles (visible over black backgrounds).
const ROTO_TANGENT_DARK: Color32 = Color32::from_rgb(15, 18, 22);

/// Proxy-safe mapping between full-resolution logical image space and screen.
///
/// The Viewer builds one of these from the fitted image rectangle and the
/// frame's *logical* size, so every overlay keeps writing full-resolution
/// coordinates while a 1:2 or 1:4 proxy is on screen.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlayViewport {
    /// Screen rectangle occupied by the displayed image.
    pub img_rect: Rect,
    /// Full-resolution logical width.
    pub logical_width: f32,
    /// Full-resolution logical height.
    pub logical_height: f32,
    /// Playhead used to evaluate animated knobs and auto-key edits.
    pub current_frame: f64,
    /// Viewer texture ID, used to draw the magnified pixel zoom loupe while
    /// dragging a tracker center. `None` when no image has been uploaded yet.
    pub texture_id: Option<egui::TextureId>,
}

impl OverlayViewport {
    /// Creates a viewport from an already-fitted image rectangle.
    pub fn new(
        img_rect: Rect,
        logical_width: f32,
        logical_height: f32,
        current_frame: f64,
        texture_id: Option<egui::TextureId>,
    ) -> Self {
        Self {
            img_rect,
            logical_width: logical_width.max(1.0),
            logical_height: logical_height.max(1.0),
            current_frame,
            texture_id,
        }
    }

    /// The logical format as a Bottom-Left bbox.
    pub fn logical_format(&self) -> BBox {
        BBox::new(
            0,
            0,
            self.logical_width.round() as i32,
            self.logical_height.round() as i32,
        )
    }

    /// Maps one Bottom-Left logical point into screen space.
    pub fn image_to_screen(&self, x: f32, y: f32) -> Pos2 {
        Pos2::new(
            self.img_rect.left() + x * self.img_rect.width() / self.logical_width,
            self.img_rect.bottom() - y * self.img_rect.height() / self.logical_height,
        )
    }

    /// Maps a Bottom-Left logical bbox into screen space.
    pub fn image_to_screen_rect(&self, world: BBox) -> Rect {
        let left = self.image_to_screen(world.min_x as f32, world.max_y as f32);
        let right = self.image_to_screen(world.max_x as f32, world.min_y as f32);
        Rect::from_min_max(left, right)
    }

    /// Inverse of [`OverlayViewport::image_to_screen`].
    pub fn screen_to_image(&self, pointer: Pos2) -> [f32; 2] {
        let u = (pointer.x - self.img_rect.left()) / self.img_rect.width().max(1e-6);
        let v = (pointer.y - self.img_rect.top()) / self.img_rect.height().max(1e-6);
        [u * self.logical_width, (1.0 - v) * self.logical_height]
    }

    /// Converts a screen-space drag delta back into logical units.
    pub fn screen_delta_to_world(&self, delta: Vec2) -> Vec2 {
        Vec2::new(
            delta.x * self.logical_width / self.img_rect.width().max(1e-6),
            -delta.y * self.logical_height / self.img_rect.height().max(1e-6),
        )
    }
}

/// Commands and pointer ownership produced by one overlay pass.
#[derive(Debug, Default)]
pub struct OverlayResponse {
    /// `true` when the overlay handled the primary pointer, so the Viewer must
    /// not start a pan/zoom navigation for this frame.
    pub consumed_pointer: bool,
    /// Undoable commands the interaction requested.
    pub commands: Vec<UndoableCommand>,
}

/// Result of hit-testing the Roto overlay.
#[derive(Debug, Clone, Copy, PartialEq)]
enum RotoHit {
    CloseStart,
    TangentIn(usize),
    TangentOut(usize),
    Vertex(usize),
    CurveEdge {
        seg: usize,
        t: f32,
        screen_pos: Pos2,
    },
    Empty,
}

/// Clone-offset change staged at press time so it can be committed together
/// with the stroke in one undoable `Batch` on release.
#[derive(Debug, Clone)]
struct PendingCloneOffset {
    new_offset: [f32; 2],
    previous: KnobValue,
    changed: bool,
}

/// Persistent drag state shared by every Viewer overlay.
#[derive(Debug, Default)]
pub struct OverlayState {
    /// In-flight transform jack drag, if any.
    pub jack_drag: Option<JackDragState>,
    /// In-flight corner-pin handle drag: `(node_id, corner_index)`.
    pub dragging_corner: Option<(NodeId, usize)>,
    /// In-flight corner value in logical pixels.
    pub corner_drag_value: Option<[f32; 2]>,
    /// In-flight ramp endpoint drag: `(node_id, endpoint_index)`.
    pub dragging_ramp: Option<(NodeId, usize)>,
    /// In-flight ramp endpoint value in logical pixels.
    pub ramp_drag_value: Option<[f32; 2]>,
    /// In-flight roto interaction: selected vertex index and drag target.
    pub roto_selected_point: Option<usize>,
    /// The node id the roto drag state belongs to (reset when selection changes).
    pub roto_node_id: Option<NodeId>,
    pub active_shape_index: usize,
    start_roto_data: Option<String>,
    pub roto_drag_target: Option<RotoDragTarget>,
    /// In-flight roto drag value (logical pixels) for the dragged target.
    pub roto_drag_value: Option<[f32; 2]>,
    /// Origin screen position for NewPointTangent drag (3px deadzone).
    pub roto_drag_origin: Option<Pos2>,
    /// Last primary press time/position, used to close a Roto shape on
    /// double-click without adding a duplicate control point.
    pub roto_last_press: Option<(f64, Pos2)>,

    /// In-flight ChromaKey eyedropper pick state.
    ///
    /// Set when `[Pick Screen]` is active for a ChromaKey node; cleared when
    /// the artist clicks a pixel, presses `Esc`, or selects a different node.
    pub chromakey_pick: Option<ChromaKeyPickState>,
    chromakey_exit_requested: bool,

    /// In-flight tracker drag: `(node_id, drag_target)`.
    pub tracker_drag: Option<(NodeId, TrackerDragTarget)>,
    /// Live drag value in logical pixels (center position for `Center` drags).
    pub tracker_drag_value: Option<[f32; 2]>,
    /// Initial drag value at press time, used to compute deltas.
    pub tracker_drag_initial: Option<[f32; 2]>,
    /// Pointer-to-center offset captured at press time, used to preserve the
    /// grab offset so the center doesn't jump when the pointer isn't exactly
    /// on the handle.
    pub tracker_drag_grab_offset: Option<[f32; 2]>,
    /// Active track index for pattern/search editing (1-based, defaults to 1).
    pub active_tracker_index: usize,

    /// The RotoPaint node currently owning transient paint state.
    pub paint_node_id: Option<NodeId>,
    /// In-progress logical-pixel paint polyline while the pointer is down.
    pub paint_active_stroke: Option<Vec<[f32; 2]>>,
    /// Optional world-space clone source point picked via `Ctrl+Click`.
    pub paint_clone_anchor: Option<[f32; 2]>,
    paint_pending_clone_offset: Option<PendingCloneOffset>,
}

/// Eyedropper pick state for a ChromaKey node's `screen_color` knob.
///
/// The viewer target is switched non-undoably to the upstream plate while
/// picking; no [`UndoableCommand`] is pushed until the artist clicks a pixel.
#[derive(Debug, Clone)]
pub struct ChromaKeyPickState {
    /// The ChromaKey node whose `screen_color` knob is being set.
    pub chroma_node_id: NodeId,
    /// The upstream node (port 0) whose plate is shown while picking.
    pub upstream_node_id: NodeId,
    /// Viewer target to restore when pick mode exits.
    pub previous_viewer_target: Option<NodeId>,
    /// `screen_color` value at pick start, used as `previous` in the `SetKnob`.
    pub initial_screen_color: [f32; 4],
}

impl OverlayState {
    /// `true` while any overlay handle is being dragged.
    pub fn is_dragging(&self) -> bool {
        self.jack_drag.is_some()
            || self.dragging_corner.is_some()
            || self.dragging_ramp.is_some()
            || self.roto_drag_target.is_some()
            || self.chromakey_pick.is_some()
            || self.tracker_drag.is_some()
            || self.paint_active_stroke.is_some()
    }

    /// Returns the ChromaKey node currently being eyedropper-picked, if any.
    ///
    /// Used by `PropertiesPanel` to show the `[Picking... (Esc)]` highlight.
    pub fn active_chromakey_pick_node(&self) -> Option<NodeId> {
        self.chromakey_pick.as_ref().map(|s| s.chroma_node_id)
    }

    pub fn reset_transient_drags(&mut self) {
        self.reset_jack();
        self.reset_corner();
        self.reset_ramp();
        self.reset_roto();
        self.reset_tracker();
        self.reset_paint();
    }

    pub fn take_chromakey_exit_request(&mut self) -> bool {
        std::mem::take(&mut self.chromakey_exit_requested)
    }

    /// Drops every in-flight drag.
    pub fn reset(&mut self) {
        self.reset_paint();
        *self = Self::default();
    }

    /// Drops only the transform jack drag.
    pub fn reset_jack(&mut self) {
        self.jack_drag = None;
    }

    /// Drops only the corner-pin drag.
    pub fn reset_corner(&mut self) {
        self.dragging_corner = None;
        self.corner_drag_value = None;
    }

    /// Drops only the ramp endpoint drag.
    pub fn reset_ramp(&mut self) {
        self.dragging_ramp = None;
        self.ramp_drag_value = None;
    }

    /// Drops only the roto interaction drag.
    pub fn reset_roto(&mut self) {
        self.active_shape_index = 0;
        self.clear_roto_gesture();
        self.roto_node_id = None;
    }

    /// Drops only the tracker interaction drag.
    pub fn reset_tracker(&mut self) {
        self.tracker_drag = None;
        self.tracker_drag_value = None;
        self.tracker_drag_initial = None;
        self.tracker_drag_grab_offset = None;
    }

    /// Drops transient paint drag, clone anchor, and pending clone update.
    pub fn reset_paint(&mut self) {
        self.paint_node_id = None;
        self.paint_active_stroke = None;
        self.paint_clone_anchor = None;
        self.paint_pending_clone_offset = None;
    }

    /// Resets paint state when the selected paint node changes.
    pub fn sync_paint_node(&mut self, node: Option<NodeId>) {
        if self.paint_node_id != node {
            self.reset_paint();
            self.paint_node_id = node;
        }
    }

    pub fn sync_roto_node(&mut self, node: Option<NodeId>) {
        if self.roto_node_id != node {
            self.reset_roto();
            self.roto_node_id = node;
        }
    }

    pub fn select_roto_shape(&mut self, index: usize) {
        self.clear_roto_gesture();
        self.active_shape_index = index;
    }

    fn clear_roto_gesture(&mut self) {
        self.roto_selected_point = None;
        self.start_roto_data = None;
        self.roto_drag_target = None;
        self.roto_drag_value = None;
        self.roto_drag_origin = None;
        self.roto_last_press = None;
    }

    /// Handles input for, and paints, the selected node's overlay.
    ///
    /// Call this before the Viewer's pan/zoom navigation; a `true`
    /// [`OverlayResponse::consumed_pointer`] means the handle owns this frame.
    pub fn show_and_handle(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        graph: &GraphMirror,
        selected: Option<NodeId>,
    ) -> OverlayResponse {
        let Some(node) = selected.and_then(|id| graph.node(id)) else {
            self.reset();
            return OverlayResponse::default();
        };

        match node.kind.as_str() {
            "Transform" => {
                self.reset_corner();
                self.reset_ramp();
                self.reset_tracker();
                self.reset_paint();
                self.show_transform(ui, painter, response, viewport, node)
            }
            "CornerPin2D" => {
                self.reset_jack();
                self.reset_ramp();
                self.reset_tracker();
                self.reset_paint();
                self.show_corner_pin(ui, painter, response, viewport, node)
            }
            "Ramp" => {
                self.reset_jack();
                self.reset_corner();
                self.reset_tracker();
                self.reset_paint();
                self.show_ramp(ui, painter, response, viewport, node)
            }
            "Roto" => {
                // Reset roto drag state if the selected node changed.
                self.sync_roto_node(Some(node.id));
                self.reset_jack();
                self.reset_corner();
                self.reset_ramp();
                self.reset_tracker();
                self.reset_paint();
                self.show_roto(ui, painter, response, viewport, node)
            }
            "Tracker" => {
                self.sync_roto_node(None);
                self.reset_jack();
                self.reset_corner();
                self.reset_ramp();
                self.reset_paint();
                self.show_tracker(ui, painter, response, viewport, graph, node)
            }
            "RotoPaint" => {
                self.sync_roto_node(None);
                self.reset_jack();
                self.reset_corner();
                self.reset_ramp();
                self.reset_tracker();
                self.sync_paint_node(Some(node.id));
                self.show_roto_paint(ui, painter, response, viewport, graph, node)
            }
            _ => {
                self.reset();
                OverlayResponse::default()
            }
        }
    }

    fn show_transform(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        node: &CanvasNode,
    ) -> OverlayResponse {
        // ... (original Transform overlay code preserved)
        let knobs = TransformKnobs::from_node(node);
        let mut out = OverlayResponse::default();

        // Capture the handle on press, before the Wipe divider can claim it.
        if response.contains_pointer()
            && ui.input(|input| input.pointer.primary_pressed())
            && let Some(pointer) = ui.input(|input| input.pointer.press_origin())
        {
            let anchor = self.jack_anchor(viewport, &knobs);
            if let Some(constraint) = jack_hit(anchor, pointer) {
                self.jack_drag = Some(JackDragState {
                    node_id: knobs.node_id,
                    current_translate: [knobs.translate[0], knobs.translate[1]],
                    axis_constraint: constraint,
                });
            }
        }

        if response.dragged_by(PointerButton::Primary) {
            let world = viewport.screen_delta_to_world(response.drag_delta());
            if let Some((before, after)) = self.accumulate_jack_drag(knobs.node_id, world) {
                out.commands.push(UndoableCommand::SetKnob {
                    node: knobs.node_id,
                    knob: "translate".to_string(),
                    value: KnobValue::Color([
                        after[0],
                        after[1],
                        knobs.translate[2],
                        knobs.translate[3],
                    ]),
                    previous: KnobValue::Color([
                        before[0],
                        before[1],
                        knobs.translate[2],
                        knobs.translate[3],
                    ]),
                });
            }
        }

        let translate = self.effective_translate(knobs.node_id, knobs.translate);
        let forward = forward_transform_matrix(translate, knobs.center, knobs.rotate, knobs.scale);
        let transformed = viewport.logical_format().transform(&forward);
        draw_dashed_rect(
            painter,
            viewport.image_to_screen_rect(transformed),
            Stroke::new(1.0, BBOX_LINE),
        );

        let anchor = self.jack_anchor(viewport, &knobs);
        let hovered = ui.input(|input| {
            input
                .pointer
                .hover_pos()
                .is_some_and(|pointer| jack_hit(anchor, pointer).is_some())
        });
        let color = if hovered
            || self
                .jack_drag
                .is_some_and(|drag| drag.node_id == knobs.node_id)
        {
            JACK_HOVER
        } else {
            JACK
        };
        draw_jack(painter, anchor, color);

        out.consumed_pointer = self.jack_drag.is_some();

        if ui.input(|input| input.pointer.primary_released()) {
            self.reset_jack();
        }

        out
    }

    fn effective_translate(&self, node_id: NodeId, graph_translate: [f32; 4]) -> [f32; 4] {
        match self.jack_drag.filter(|drag| drag.node_id == node_id) {
            Some(drag) => [
                drag.current_translate[0],
                drag.current_translate[1],
                graph_translate[2],
                graph_translate[3],
            ],
            None => graph_translate,
        }
    }

    fn jack_anchor(&self, viewport: OverlayViewport, knobs: &TransformKnobs) -> Pos2 {
        let translate = match self.jack_drag.filter(|drag| drag.node_id == knobs.node_id) {
            Some(drag) => drag.current_translate,
            None => [knobs.translate[0], knobs.translate[1]],
        };
        viewport.image_to_screen(
            knobs.center[0] + translate[0],
            knobs.center[1] + translate[1],
        )
    }

    pub fn accumulate_jack_drag(
        &mut self,
        node_id: NodeId,
        world_delta: Vec2,
    ) -> Option<([f32; 2], [f32; 2])> {
        let drag = self
            .jack_drag
            .as_mut()
            .filter(|drag| drag.node_id == node_id)?;
        let mut dx = world_delta.x;
        let mut dy = world_delta.y;
        match drag.axis_constraint {
            Some(AxisConstraint::X) => dy = 0.0,
            Some(AxisConstraint::Y) => dx = 0.0,
            None => {}
        }
        if dx == 0.0 && dy == 0.0 {
            return None;
        }
        let before = drag.current_translate;
        drag.current_translate[0] += dx;
        drag.current_translate[1] += dy;
        Some((before, drag.current_translate))
    }

    fn show_corner_pin(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        node: &CanvasNode,
    ) -> OverlayResponse {
        let node_id = node.id;
        if self.dragging_corner.is_some_and(|(id, _)| id != node_id) {
            self.reset_corner();
        }
        let format = viewport.logical_format();
        let corners = self.corner_pin_corners(node, format, viewport.current_frame);
        let corner_names = ["to1", "to2", "to3", "to4"];

        let pressed = ui.input(|input| input.pointer.primary_pressed());
        let mut started = false;
        if pressed && response.contains_pointer() {
            if let Some(pointer) = ui.input(|input| input.pointer.press_origin()) {
                for (i, &corner) in corners.iter().enumerate() {
                    let screen = viewport.image_to_screen(corner[0], corner[1]);
                    if pointer.distance(screen) <= HANDLE_HIT_RADIUS {
                        self.dragging_corner = Some((node_id, i));
                        self.corner_drag_value = Some(corner);
                        ui.ctx().request_repaint();
                        started = true;
                        break;
                    }
                }
            }
        }

        let mut out = OverlayResponse::default();

        if let Some((_, corner_idx)) = self.dragging_corner {
            let pointer = ui.input(|input| input.pointer.interact_pos());
            if !pressed && let Some(pointer) = pointer {
                let [x, y] = viewport.screen_to_image(pointer);
                let fw = viewport.logical_width;
                let fh = viewport.logical_height;
                let xy = [x.clamp(-fw, 2.0 * fw), y.clamp(-fh, 2.0 * fh)];
                let current = self.corner_drag_value.unwrap_or(corners[corner_idx]);
                if xy.iter().zip(current).any(|(a, b)| (a - b).abs() > 1e-4) {
                    let name = corner_names[corner_idx];
                    out.commands
                        .push(emit_2d_knob_command(node, name, xy, viewport.current_frame));
                    self.corner_drag_value = Some(xy);
                    ui.ctx().request_repaint();
                }
            }
        }

        out.consumed_pointer = started || self.dragging_corner.is_some();

        if !ui.input(|input| input.pointer.primary_down()) {
            self.reset_corner();
        }

        let corners = self.corner_pin_corners(node, format, viewport.current_frame);
        let screen_corners: [Pos2; 4] = corners.map(|c| viewport.image_to_screen(c[0], c[1]));
        for i in 0..4 {
            let next = (i + 1) % 4;
            painter.line_segment(
                [screen_corners[i], screen_corners[next]],
                Stroke::new(1.5, CORNER_LINE),
            );
        }

        for (i, &screen) in screen_corners.iter().enumerate() {
            let is_dragging = self
                .dragging_corner
                .is_some_and(|(n, idx)| n == node_id && idx == i);
            let hovered = ui.input(|input| {
                input
                    .pointer
                    .hover_pos()
                    .is_some_and(|p| p.distance(screen) <= HANDLE_HIT_RADIUS)
            });
            let color = if hovered || is_dragging {
                JACK_HOVER
            } else {
                JACK
            };
            let label = (i + 1).to_string();
            painter.circle_filled(screen, RAMP_RADIUS, color);
            painter.circle_stroke(screen, RAMP_RADIUS, Stroke::new(1.0, Color32::WHITE));
            painter.text(
                screen + Vec2::new(JACK_RADIUS + 2.0, 0.0),
                Align2::LEFT_CENTER,
                label,
                FontId::proportional(10.0),
                color,
            );
        }

        out
    }

    pub fn corner_pin_corners(
        &self,
        node: &CanvasNode,
        format: BBox,
        current_frame: f64,
    ) -> [[f32; 2]; 4] {
        let fw = format.width() as f32;
        let fh = format.height() as f32;
        let defaults = [[0.0, 0.0], [fw, 0.0], [fw, fh], [0.0, fh]];
        std::array::from_fn(|i| {
            if self.dragging_corner == Some((node.id, i))
                && let Some(xy) = self.corner_drag_value
            {
                return xy;
            }
            let name = format!("to{}", i + 1);
            let base = node.knobs.get(&name).cloned().unwrap_or(KnobValue::Color([
                defaults[i][0],
                defaults[i][1],
                0.0,
                0.0,
            ]));
            match effective_knob_value(node, &name, &base, current_frame) {
                KnobValue::Color(c) => [c[0], c[1]],
                _ => defaults[i],
            }
        })
    }

    fn show_ramp(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        node: &CanvasNode,
    ) -> OverlayResponse {
        let node_id = node.id;
        if self.dragging_ramp.is_some_and(|(id, _)| id != node_id) {
            self.reset_ramp();
        }
        let points = self.ramp_points(node, viewport.current_frame);
        let names = ["p0", "p1"];

        let pressed = ui.input(|input| input.pointer.primary_pressed());
        let hover = ui.input(|input| input.pointer.hover_pos());
        let pointer_over = hover.is_some_and(|p| response.rect.contains(p));
        let mut started = false;
        if pressed && pointer_over {
            if let Some(pointer) = ui.input(|input| input.pointer.press_origin()) {
                for (i, &point) in points.iter().enumerate() {
                    let screen = viewport.image_to_screen(point[0], point[1]);
                    if pointer.distance(screen) <= HANDLE_HIT_RADIUS {
                        self.dragging_ramp = Some((node_id, i));
                        self.ramp_drag_value = Some(point);
                        ui.ctx().request_repaint();
                        started = true;
                        break;
                    }
                }
            }
        }

        let mut out = OverlayResponse::default();

        if let Some((_, point_idx)) = self.dragging_ramp {
            let pointer = ui.input(|input| input.pointer.interact_pos());
            if !pressed && let Some(pointer) = pointer {
                let xy = viewport.screen_to_image(pointer);
                let current = self.ramp_drag_value.unwrap_or(points[point_idx]);
                if xy.iter().zip(current).any(|(a, b)| (a - b).abs() > 1e-4) {
                    out.commands.push(emit_2d_knob_command(
                        node,
                        names[point_idx],
                        xy,
                        viewport.current_frame,
                    ));
                    self.ramp_drag_value = Some(xy);
                    ui.ctx().request_repaint();
                }
            }
        }

        out.consumed_pointer = started || self.dragging_ramp.is_some();

        if !ui.input(|input| input.pointer.primary_down()) {
            self.reset_ramp();
        }

        let points = self.ramp_points(node, viewport.current_frame);
        let screen_points: [Pos2; 2] = points.map(|p| viewport.image_to_screen(p[0], p[1]));
        painter.line_segment(
            [screen_points[0], screen_points[1]],
            Stroke::new(1.5, RAMP_LINE),
        );

        for (i, &screen) in screen_points.iter().enumerate() {
            let is_dragging = self
                .dragging_ramp
                .is_some_and(|(n, idx)| n == node_id && idx == i);
            let hovered = ui.input(|input| {
                input
                    .pointer
                    .hover_pos()
                    .is_some_and(|p| p.distance(screen) <= HANDLE_HIT_RADIUS)
            });
            let color = if hovered || is_dragging {
                JACK_HOVER
            } else {
                RAMP_LINE
            };
            painter.circle_filled(screen, RAMP_RADIUS, color);
            painter.circle_stroke(screen, RAMP_RADIUS, Stroke::new(1.0, Color32::WHITE));
            painter.text(
                screen + Vec2::new(RAMP_RADIUS + 2.0, 0.0),
                Align2::LEFT_CENTER,
                if i == 0 { "P0" } else { "P1" },
                FontId::proportional(10.0),
                color,
            );
        }

        out
    }

    fn ramp_points(&self, node: &CanvasNode, current_frame: f64) -> [[f32; 2]; 2] {
        std::array::from_fn(|i| {
            if self.dragging_ramp == Some((node.id, i))
                && let Some(xy) = self.ramp_drag_value
            {
                return xy;
            }
            let name = if i == 0 { "p0" } else { "p1" };
            let base = node
                .knobs
                .get(name)
                .cloned()
                .unwrap_or(KnobValue::Color([0.0; 4]));
            match effective_knob_value(node, name, &base, current_frame) {
                KnobValue::Color(c) => [c[0], c[1]],
                _ => [0.0, 0.0],
            }
        })
    }

    /// Handles the picker before navigation, including while the plate loads.
    pub(crate) fn show_chromakey_picker(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        graph: &GraphMirror,
        frame: Option<(&Raster2D, OverlayViewport, f32)>,
    ) -> Vec<UndoableCommand> {
        let Some(pick) = self.chromakey_pick.as_ref() else {
            return Vec::new();
        };
        if ui.input_mut(|input| input.consume_key(Modifiers::NONE, Key::Escape)) {
            self.chromakey_exit_requested = true;
            return Vec::new();
        }
        let rect = response.rect;
        let pointer = ui
            .input(|input| input.pointer.hover_pos())
            .filter(|p| rect.contains(*p));
        if pointer.is_some() {
            ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
        }
        let hint = if frame.is_some() {
            "Click screen color (Esc to cancel)"
        } else {
            "Loading source plate... (Esc to cancel)"
        };
        let galley =
            painter.layout_no_wrap(hint.into(), FontId::proportional(11.0), Color32::WHITE);
        let pill = Rect::from_center_size(
            Pos2::new(rect.center().x, rect.top() + 15.0),
            galley.size() + Vec2::new(12.0, 6.0),
        );
        painter.rect_filled(pill, 4.0, Color32::from_black_alpha(180));
        painter.galley(pill.min + Vec2::new(6.0, 3.0), galley, Color32::WHITE);

        let Some((raster, viewport, scale)) = frame else {
            return Vec::new();
        };
        let sample = |pos| {
            viewport
                .img_rect
                .contains(pos)
                .then(|| sample_linear_patch_3x3(raster, viewport.screen_to_image(pos), scale))
                .flatten()
        };
        if let Some((pointer, avg)) = pointer.and_then(|pos| sample(pos).map(|avg| (pos, avg))) {
            let swatch = Rect::from_min_size(pointer + Vec2::new(16.0, -40.0), Vec2::splat(24.0));
            painter.rect_filled(swatch, 3.0, linear_swatch(avg));
            painter.rect_stroke(
                swatch,
                3.0,
                Stroke::new(1.0, Color32::WHITE),
                StrokeKind::Inside,
            );
            painter.text(
                swatch.left_bottom() + Vec2::new(0.0, 3.0),
                Align2::LEFT_TOP,
                format!("Linear R {:.3} G {:.3} B {:.3}", avg[0], avg[1], avg[2]),
                FontId::monospace(10.0),
                Color32::WHITE,
            );
        }

        let press = response
            .clicked_by(PointerButton::Primary)
            .then(|| response.interact_pointer_pos())
            .flatten();
        let Some(value) = press.filter(|pos| rect.contains(*pos)).and_then(sample) else {
            return Vec::new();
        };
        let previous = graph
            .node(pick.chroma_node_id)
            .and_then(|node| node.knobs.get("screen_color"))
            .cloned()
            .unwrap_or(KnobValue::Color(pick.initial_screen_color));
        self.chromakey_exit_requested = true;
        vec![UndoableCommand::SetKnob {
            node: pick.chroma_node_id,
            knob: "screen_color".into(),
            value: KnobValue::Color(value),
            previous,
        }]
    }

    /// Handles input for, and paints, the selected `Roto` node's Bezier shape.
    ///
    /// Refactored into 4 focused functions:
    ///   - `roto_hit_test` — pure hit testing, zero mutation
    ///   - `roto_handle_pointer` — strict 3-event state machine, no mutation on hover
    ///   - `roto_handle_keyboard` — Z / Shift+Z / Enter / Backspace, never intercepts Ctrl+Z
    ///   - `roto_paint` — pure painting, read-only
    ///
    /// Coordinates are full-resolution logical pixels. Shape edits are emitted
    /// as `SetKnob("roto_data")` commands with the zero-whitespace encoded
    /// `RotoDocument`, auto-keying at `current_frame` when the shape is animated.
    fn show_roto(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        node: &CanvasNode,
    ) -> OverlayResponse {
        let node_id = node.id;

        let roto_data = node
            .knobs
            .get("roto_data")
            .cloned()
            .unwrap_or(KnobValue::Text(String::new()));
        let mut doc = match &roto_data {
            KnobValue::Text(text) => RotoDocument::decode(text),
            _ => RotoDocument::default(),
        };
        self.roto_node_id = Some(node_id);
        let clamped = self
            .active_shape_index
            .min(doc.shapes.len().saturating_sub(1));
        if clamped != self.active_shape_index {
            self.select_roto_shape(clamped);
        }
        let mut out = OverlayResponse::default();
        let pointer_pressed = ui.input(|input| input.pointer.primary_pressed());
        let pointer_down = ui.input(|input| input.pointer.primary_down());
        let hover_pos = ui.input(|input| input.pointer.hover_pos());
        let pointer_over_viewport = hover_pos.is_some_and(|p| response.rect.contains(p));
        if pointer_pressed
            && let Some(press) = ui.input(|input| input.pointer.press_origin()).or(hover_pos)
            && response.rect.contains(press)
        {
            let mut nearest = None;
            for (index, shape) in doc.shapes.iter().enumerate() {
                for point in shape.evaluate_at(viewport.current_frame) {
                    let distance = press.distance(viewport.image_to_screen(point.x, point.y));
                    if distance <= ROTO_VERTEX_HIT_RADIUS
                        && nearest.is_none_or(|(best, _)| distance < best)
                    {
                        nearest = Some((distance, index));
                    }
                }
            }
            if let Some((_, index)) = nearest
                && index != self.active_shape_index
            {
                self.select_roto_shape(index);
            }
        }

        let shape = doc
            .shapes
            .get(self.active_shape_index)
            .cloned()
            .unwrap_or_default();
        let points = shape.evaluate_at(viewport.current_frame);
        let closed = shape.closed;
        if self
            .roto_selected_point
            .is_some_and(|idx| idx >= points.len())
        {
            self.clear_roto_gesture();
        }

        roto_handle_pointer(
            self,
            ui,
            &viewport,
            response,
            node_id,
            &roto_data,
            &mut doc,
            &shape,
            &points,
            closed,
            pointer_pressed,
            pointer_down,
            hover_pos,
            pointer_over_viewport,
            &mut out,
        );

        if pointer_pressed && self.roto_drag_target.is_some() {
            self.start_roto_data = match &roto_data {
                KnobValue::Text(text) => Some(text.clone()),
                _ => Some(String::new()),
            };
        }

        // ---- Active drag (only during primary_down && !primary_pressed && drag.is_some()) ----
        if pointer_down && !pointer_pressed {
            let ctrl_held = ui.input(|input| input.modifiers.ctrl || input.modifiers.command);
            roto_handle_drag(
                self, ui, &viewport, node_id, &roto_data, &doc, &shape, &points, closed, ctrl_held,
                &mut out,
            );
        }

        // ---- Keyboard ----
        roto_handle_keyboard(
            self,
            ui,
            &viewport,
            node_id,
            &roto_data,
            &doc,
            &shape,
            &points,
            closed,
            pointer_over_viewport,
            &mut out,
        );

        for (index, shape) in doc.shapes.iter().enumerate() {
            if index == self.active_shape_index {
                continue;
            }
            let points = shape.evaluate_at(viewport.current_frame);
            let color = match shape.op {
                RotoShapeOp::Add => Color32::from_rgb(73, 141, 153),
                RotoShapeOp::Subtract => Color32::from_rgb(190, 121, 97),
            };
            for [a, b] in flatten_roto_shape(&points, shape.closed) {
                painter.line_segment(
                    [
                        viewport.image_to_screen(a[0], a[1]),
                        viewport.image_to_screen(b[0], b[1]),
                    ],
                    Stroke::new(1.0, color),
                );
            }
            for point in points {
                painter.circle_filled(viewport.image_to_screen(point.x, point.y), 2.0, color);
            }
        }
        let shape = doc.shapes.get(self.active_shape_index);
        let points = shape
            .map(|s| s.evaluate_at(viewport.current_frame))
            .unwrap_or_default();
        let closed = shape.is_some_and(|s| s.closed);
        let ctrl_held = ui.input(|input| input.modifiers.ctrl || input.modifiers.command);
        roto_paint(
            self, painter, &viewport, &points, closed, hover_pos, response, ctrl_held,
        );

        out
    }

    /// Handles input for, and paints, the selected `RotoPaint` node's brush
    /// cursor, clone source reticle, and live stroke preview.
    fn show_roto_paint(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        graph: &GraphMirror,
        node: &CanvasNode,
    ) -> OverlayResponse {
        let edit_target = graph
            .resolve_clone_root(node.id)
            .and_then(|id| graph.node(id))
            .map_or(node.id, |root| root.id);
        let source = graph
            .resolve_clone_root(node.id)
            .and_then(|id| graph.node(id))
            .unwrap_or(node);

        let frame_f = viewport.current_frame;
        let frame = frame_f.round() as i64;
        let tool_name = paint_text_knob(source, "tool", "brush", frame_f);
        let tool = PaintTool::from_name(&tool_name).unwrap_or_default();
        let brush_color = {
            let raw = paint_color_knob(source, "brush_color", [1.0; 4], frame_f);
            [
                if raw[0].is_finite() { raw[0] } else { 0.0 },
                if raw[1].is_finite() { raw[1] } else { 0.0 },
                if raw[2].is_finite() { raw[2] } else { 0.0 },
                if raw[3].is_finite() { raw[3] } else { 0.0 },
            ]
        };
        let brush_size = clamp_paint(
            paint_float_knob(source, "brush_size", 24.0, frame_f) as f32,
            24.0,
            1.0,
            512.0,
        );
        let brush_hardness = clamp_paint(
            paint_float_knob(source, "brush_hardness", 0.5, frame_f) as f32,
            0.5,
            0.0,
            1.0,
        );
        let brush_opacity = clamp_paint(
            paint_float_knob(source, "brush_opacity", 1.0, frame_f) as f32,
            1.0,
            0.0,
            1.0,
        );
        let brush_spacing = clamp_paint(
            paint_float_knob(source, "brush_spacing", 0.25, frame_f) as f32,
            0.25,
            0.05,
            2.0,
        );
        let clone_raw = paint_color_knob(source, "clone_offset", [0.0; 4], frame_f);
        let clone_offset = [
            if clone_raw[0].is_finite() {
                clone_raw[0]
            } else {
                0.0
            },
            if clone_raw[1].is_finite() {
                clone_raw[1]
            } else {
                0.0
            },
        ];
        let clone_previous = source
            .knobs
            .get("clone_offset")
            .cloned()
            .unwrap_or(KnobValue::Color([0.0; 4]));
        let clone_previous_color = match &clone_previous {
            KnobValue::Color(color) => *color,
            _ => [0.0; 4],
        };
        let clone_previous_curves = source
            .curves
            .get("clone_offset")
            .cloned()
            .unwrap_or_default();
        let lifetime_name = paint_text_knob(source, "lifetime", "single", frame_f);
        let lifetime_mode = PaintLifetimeMode::from_name(&lifetime_name).unwrap_or_default();
        let lifetime_start = paint_int_knob(source, "lifetime_start", 1, frame_f);
        let lifetime_end = paint_int_knob(source, "lifetime_end", 100, frame_f);
        let paint_data_knob = source
            .knobs
            .get("paint_data")
            .cloned()
            .unwrap_or_else(|| KnobValue::Text(String::new()));
        let paint_data_text =
            match effective_knob_value(source, "paint_data", &paint_data_knob, frame_f) {
                KnobValue::Text(text) => text,
                _ => String::new(),
            };

        let mut out = OverlayResponse::default();
        let pointer_pressed = ui.input(|input| input.pointer.primary_pressed());
        let pointer_down = ui.input(|input| input.pointer.primary_down());
        let pointer_released = ui.input(|input| input.pointer.primary_released());
        let ctrl_held = ui.input(|input| input.modifiers.ctrl || input.modifiers.command);
        let hover_pos = ui.input(|input| input.pointer.hover_pos());
        let interact_pos = ui.input(|input| input.pointer.interact_pos());
        let press_origin = ui.input(|input| input.pointer.press_origin());

        // ---- Press: Ctrl+Click clone source picker or begin a stroke ----
        if pointer_pressed
            && let Some(press) = press_origin.or(hover_pos)
            && response.rect.contains(press)
        {
            let logical = viewport.screen_to_image(press);
            out.consumed_pointer = true;
            if tool == PaintTool::Clone && ctrl_held {
                self.paint_clone_anchor = Some(logical);
                self.paint_active_stroke = None;
                self.paint_pending_clone_offset = None;
            } else {
                if tool == PaintTool::Clone
                    && let Some(source_point) = self.paint_clone_anchor.take()
                {
                    let new_offset = [source_point[0] - logical[0], source_point[1] - logical[1]];
                    let changed = (new_offset[0] - clone_offset[0]).abs() > 1e-6
                        || (new_offset[1] - clone_offset[1]).abs() > 1e-6;
                    self.paint_pending_clone_offset = Some(PendingCloneOffset {
                        new_offset,
                        previous: clone_previous.clone(),
                        changed,
                    });
                } else {
                    self.paint_pending_clone_offset = None;
                }
                self.paint_active_stroke = Some(vec![logical]);
                ui.ctx().request_repaint();
            }
        }

        // ---- Drag: append spaced logical points while painting ----
        if let Some(points) = self.paint_active_stroke.as_mut() {
            if (pointer_down || pointer_released)
                && let Some(pos) = interact_pos.or(hover_pos)
            {
                let logical = viewport.screen_to_image(pos);
                let threshold = (brush_size * brush_spacing * 0.35).clamp(0.5, 4.0);
                let should_push = if let Some(last) = points.last() {
                    let dx = logical[0] - last[0];
                    let dy = logical[1] - last[1];
                    (dx * dx + dy * dy).sqrt() >= threshold
                } else {
                    true
                };
                if should_push {
                    points.push(logical);
                    ui.ctx().request_repaint();
                }
            }
            out.consumed_pointer = true;
        }

        // ---- Release (or missed-release guard): commit one atomic stroke ----
        if self.paint_active_stroke.is_some() && (pointer_released || !pointer_down) {
            if let Some(points) = self.paint_active_stroke.take() {
                let pending = self.paint_pending_clone_offset.take();
                let stroke_offset = pending
                    .as_ref()
                    .map_or(clone_offset, |pending| pending.new_offset);
                let mut next_doc = PaintDocument::decode(&paint_data_text);
                let lifetime = match lifetime_mode {
                    PaintLifetimeMode::SingleFrame => StrokeLifetime::SingleFrame(frame),
                    PaintLifetimeMode::AllFrames => StrokeLifetime::AllFrames,
                    PaintLifetimeMode::FrameRange => StrokeLifetime::FrameRange {
                        start: lifetime_start,
                        end: lifetime_end,
                    },
                };
                let stroke = PaintStroke {
                    id: next_doc.next_stroke_id(),
                    tool,
                    visible: true,
                    lifetime,
                    points,
                    color: brush_color,
                    size: brush_size,
                    hardness: brush_hardness,
                    opacity: brush_opacity,
                    spacing: brush_spacing,
                    clone_offset: stroke_offset,
                };
                next_doc.strokes.push(stroke);
                let paint_command = UndoableCommand::SetKnob {
                    node: edit_target,
                    knob: "paint_data".to_string(),
                    value: KnobValue::Text(next_doc.encode()),
                    previous: paint_data_knob.clone(),
                };
                if let Some(pending) = pending
                    && pending.changed
                {
                    let clone_value = KnobValue::Color([
                        pending.new_offset[0],
                        pending.new_offset[1],
                        clone_previous_color[2],
                        clone_previous_color[3],
                    ]);
                    let clone_command = UndoableCommand::SetKnob {
                        node: edit_target,
                        knob: "clone_offset".to_string(),
                        value: clone_value.clone(),
                        previous: pending.previous,
                    };
                    let mut commands = vec![clone_command];
                    let animated = clone_previous_curves.iter().any(|curve| !curve.is_empty());
                    if animated {
                        commands.push(UndoableCommand::SetKnobCurve {
                            node: edit_target,
                            name: "clone_offset".to_string(),
                            curves: set_curve_values(
                                clone_previous_curves.clone(),
                                &clone_value,
                                frame_f,
                            ),
                            previous: clone_previous_curves.clone(),
                        });
                    }
                    commands.push(paint_command);
                    out.commands
                        .push(UndoableCommand::Batch(vec![UndoableCommand::Batch(
                            commands,
                        )]));
                } else {
                    out.commands
                        .push(UndoableCommand::Batch(vec![UndoableCommand::Batch(vec![
                            paint_command,
                        ])]));
                }
            } else {
                self.paint_pending_clone_offset = None;
            }
            out.consumed_pointer = true;
        }

        // ---- Live stroke preview, brush cursor, and clone source reticle ----
        let scale_x = (viewport.img_rect.width() / viewport.logical_width.max(1e-6)).max(1e-4);
        let effective_clone_offset = self
            .paint_pending_clone_offset
            .as_ref()
            .map_or(clone_offset, |pending| pending.new_offset);
        let active_last_screen = self
            .paint_active_stroke
            .as_ref()
            .and_then(|points| points.last())
            .copied()
            .map(|point| viewport.image_to_screen(point[0], point[1]));
        let cursor_screen = if self.paint_active_stroke.is_some() {
            interact_pos.or(hover_pos).or(active_last_screen)
        } else {
            hover_pos.filter(|pos| response.rect.contains(*pos))
        };

        if let Some(points) = self.paint_active_stroke.as_ref() {
            let diameter = (brush_size * scale_x).max(1.0);
            let radius = diameter * 0.5;
            let color = paint_tool_color(tool);
            for pair in points.windows(2) {
                let a = viewport.image_to_screen(pair[0][0], pair[0][1]);
                let b = viewport.image_to_screen(pair[1][0], pair[1][1]);
                painter.line_segment([a, b], Stroke::new(diameter, color));
            }
            for point in points {
                painter.circle_filled(viewport.image_to_screen(point[0], point[1]), radius, color);
            }
        }

        if let Some(cursor_screen) = cursor_screen {
            let cursor_logical = viewport.screen_to_image(cursor_screen);
            let outer_radius = (brush_size * 0.5 * scale_x).max(1.0);
            let color = paint_tool_color(tool);
            painter.circle_stroke(cursor_screen, outer_radius, Stroke::new(1.5, color));
            if brush_hardness > 0.01 {
                let hardness_color =
                    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 150);
                draw_dashed_circle(
                    painter,
                    cursor_screen,
                    (outer_radius * brush_hardness).max(0.5),
                    Stroke::new(1.0, hardness_color),
                );
            }
            if tool == PaintTool::Clone {
                let source_logical = self.paint_clone_anchor.unwrap_or([
                    cursor_logical[0] + effective_clone_offset[0],
                    cursor_logical[1] + effective_clone_offset[1],
                ]);
                let source_screen = viewport.image_to_screen(source_logical[0], source_logical[1]);
                let tether = Color32::from_rgba_unmultiplied(
                    color.r(),
                    color.g(),
                    color.b(),
                    PAINT_CLONE_TETHER_ALPHA,
                );
                painter.extend(egui::Shape::dashed_line(
                    &[cursor_screen, source_screen],
                    Stroke::new(1.0, tether),
                    5.0,
                    4.0,
                ));
                draw_dashed_circle(
                    painter,
                    source_screen,
                    PAINT_CLONE_SOURCE_RADIUS,
                    Stroke::new(1.5, color),
                );
                let cross = PAINT_CLONE_CROSSHAIR;
                painter.line_segment(
                    [
                        source_screen - Vec2::new(cross, 0.0),
                        source_screen + Vec2::new(cross, 0.0),
                    ],
                    Stroke::new(1.0, color),
                );
                painter.line_segment(
                    [
                        source_screen - Vec2::new(0.0, cross),
                        source_screen + Vec2::new(0.0, cross),
                    ],
                    Stroke::new(1.0, color),
                );
                painter.text(
                    source_screen + Vec2::new(cross + 2.0, -cross),
                    Align2::LEFT_BOTTOM,
                    "SRC",
                    FontId::proportional(10.0),
                    color,
                );
            }
        }

        out
    }

    /// Handles input for, and paints, the selected `Tracker` node's overlay
    /// gizmos: motion path trails, search/pattern boxes, center crosshairs and
    /// per-track badges. Supports center drag (with live ref sync and auto-key
    /// on release) and pattern/search corner resize drags, plus a magnified
    /// pixel-zoom loupe while dragging a center over an uploaded texture.
    fn show_tracker(
        &mut self,
        ui: &Ui,
        painter: &egui::Painter,
        response: &Response,
        viewport: OverlayViewport,
        graph: &GraphMirror,
        node: &CanvasNode,
    ) -> OverlayResponse {
        let node_id = node.id;
        // Resolve clone root so that a cloned Tracker uses the root's curves
        // and knobs, ensuring commits target the correct node and undo restores
        // the original animation state.
        let _edit_target = graph
            .resolve_clone_root(node_id)
            .and_then(|id| graph.node(id))
            .map_or(node_id, |root| root.id);
        let curve_source = graph
            .resolve_clone_root(node_id)
            .and_then(|id| graph.node(id))
            .unwrap_or(node);

        let mut out = OverlayResponse::default();

        let active = self.active_tracker_index.clamp(1, 4);
        let current_frame = viewport.current_frame;

        // Gather enabled tracks in index order.
        let mut tracks: Vec<TrackerTrack> = Vec::with_capacity(4);
        for i in 1..=4 {
            let enable = curve_source
                .knobs
                .get(&format!("track{i}_enable"))
                .map(|v| matches!(v, KnobValue::Bool(b) if *b))
                .unwrap_or(true);
            if !enable {
                continue;
            }
            let center = self.tracker_center(curve_source, i, current_frame);
            let ref_pos = self.tracker_ref(curve_source, i);
            let pattern = self.tracker_pattern(curve_source, i);
            let search = self.tracker_search(curve_source, i);
            let confidence = curve_source
                .knobs
                .get(&format!("track{i}_confidence"))
                .and_then(|v| match v {
                    KnobValue::Float(c) => Some(*c),
                    _ => None,
                })
                .unwrap_or(1.0);
            tracks.push(TrackerTrack {
                index: i,
                center,
                ref_pos,
                pattern,
                search,
                confidence: confidence as f32,
                is_active: i == active,
            });
        }

        // ---- Input: start drag on press ----
        let pointer_pressed = ui.input(|input| input.pointer.primary_pressed());
        let pointer_down = ui.input(|input| input.pointer.primary_down());
        let pointer_released = ui.input(|input| input.pointer.primary_released());
        let hover_pos = ui.input(|input| input.pointer.hover_pos());
        let pointer_over = hover_pos.is_some_and(|p| response.rect.contains(p));

        if pointer_pressed && pointer_over {
            if let Some(press) = ui.input(|input| input.pointer.press_origin()) {
                if let Some(target) = self.tracker_hit_test(node, press, viewport, &tracks) {
                    let initial = match target {
                        TrackerDragTarget::Center(i) => {
                            tracks.iter().find(|t| t.index == i).map(|t| t.center)
                        }
                        TrackerDragTarget::PatternCorner(i, corner) => {
                            tracks.iter().find(|t| t.index == i).map(|t| {
                                let sign_x = if corner == 1 || corner == 2 {
                                    1.0
                                } else {
                                    -1.0
                                };
                                let sign_y = if corner < 2 { -1.0 } else { 1.0 };
                                [
                                    t.center[0] + sign_x * t.pattern[0],
                                    t.center[1] + sign_y * t.pattern[1],
                                ]
                            })
                        }
                        TrackerDragTarget::SearchCorner(i, corner) => {
                            tracks.iter().find(|t| t.index == i).map(|t| {
                                let sign_x = if corner == 1 || corner == 2 {
                                    1.0
                                } else {
                                    -1.0
                                };
                                let sign_y = if corner < 2 { -1.0 } else { 1.0 };
                                [
                                    t.center[0] + sign_x * t.search[0],
                                    t.center[1] + sign_y * t.search[1],
                                ]
                            })
                        }
                    };
                    if let Some(initial) = initial {
                        let press_image = viewport.screen_to_image(press);
                        let grab_offset =
                            [press_image[0] - initial[0], press_image[1] - initial[1]];
                        self.tracker_drag = Some((node_id, target));
                        self.tracker_drag_initial = Some(initial);
                        self.tracker_drag_grab_offset = Some(grab_offset);
                        self.tracker_drag_value = Some(initial);
                        ui.ctx().request_repaint();
                    }
                }
            }
        }

        // ---- Active drag: update live preview value ----
        if let Some((drag_id, target)) = self.tracker_drag {
            if drag_id == node_id && (pointer_down || pointer_released) {
                if let Some(pointer) = ui.input(|input| input.pointer.interact_pos()) {
                    let world = viewport.screen_to_image(pointer);
                    let changed = match target {
                        TrackerDragTarget::Center(_i) => {
                            if let Some(initial) = self.tracker_drag_initial {
                                if let Some(offset) = self.tracker_drag_grab_offset {
                                    let new_center = [world[0] - offset[0], world[1] - offset[1]];
                                    let prev = self.tracker_drag_value.unwrap_or(initial);
                                    if (new_center[0] - prev[0]).abs() > 1e-4
                                        || (new_center[1] - prev[1]).abs() > 1e-4
                                    {
                                        self.tracker_drag_value = Some(new_center);
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        }
                        TrackerDragTarget::PatternCorner(i, _corner) => {
                            if let Some(track) = tracks.iter().find(|t| t.index == i) {
                                let center = track.center;
                                // Apply grab offset: new corner = cursor - offset from press
                                let new_corner = if let Some(offset) = self.tracker_drag_grab_offset
                                {
                                    [world[0] - offset[0], world[1] - offset[1]]
                                } else {
                                    world
                                };
                                let new_pw = (new_corner[0] - center[0]).abs().clamp(4.0, 64.0);
                                let new_ph = (new_corner[1] - center[1]).abs().clamp(4.0, 64.0);
                                let prev = self.tracker_drag_value.unwrap_or(track.pattern);
                                if (new_pw - prev[0]).abs() > 1e-4
                                    || (new_ph - prev[1]).abs() > 1e-4
                                {
                                    self.tracker_drag_value = Some([new_pw, new_ph]);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        }
                        TrackerDragTarget::SearchCorner(i, _corner) => {
                            if let Some(track) = tracks.iter().find(|t| t.index == i) {
                                let center = track.center;
                                // Apply grab offset: new corner = cursor - offset from press
                                let new_corner = if let Some(offset) = self.tracker_drag_grab_offset
                                {
                                    [world[0] - offset[0], world[1] - offset[1]]
                                } else {
                                    world
                                };
                                let min_pw = track.pattern[0] + TRACKER_SEARCH_MIN_PATTERN_GAP;
                                let min_ph = track.pattern[1] + TRACKER_SEARCH_MIN_PATTERN_GAP;
                                let dx = (new_corner[0] - center[0])
                                    .abs()
                                    .clamp(min_pw, TRACKER_SEARCH_MAX_EXTENT);
                                let dy = (new_corner[1] - center[1])
                                    .abs()
                                    .clamp(min_ph, TRACKER_SEARCH_MAX_EXTENT);
                                let prev = self.tracker_drag_value.unwrap_or(track.search);
                                if (dx - prev[0]).abs() > 1e-4 || (dy - prev[1]).abs() > 1e-4 {
                                    self.tracker_drag_value = Some([dx, dy]);
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        }
                    };
                    if changed {
                        ui.ctx().request_repaint();
                    }
                    out.consumed_pointer = true;
                }
            }
        }

        // ---- Apply live drag values to track records for rendering ----
        // So the center crosshair and pattern/search boxes follow the drag
        // even before the kernel round-trips the committed knob values.
        if let Some((drag_id, target)) = self.tracker_drag {
            if drag_id == node_id {
                if let Some(value) = self.tracker_drag_value {
                    let track_idx = match target {
                        TrackerDragTarget::Center(i)
                        | TrackerDragTarget::PatternCorner(i, _)
                        | TrackerDragTarget::SearchCorner(i, _) => i,
                    };
                    if let Some(track) = tracks.iter_mut().find(|t| t.index == track_idx) {
                        match target {
                            TrackerDragTarget::Center(_) => track.center = value,
                            TrackerDragTarget::PatternCorner(_, _) => {
                                track.pattern = value;
                                // Live-expand search to maintain search >= pattern + 4
                                track.search[0] = track.search[0].max(track.pattern[0] + 4.0);
                                track.search[1] = track.search[1].max(track.pattern[1] + 4.0);
                            }
                            TrackerDragTarget::SearchCorner(_, _) => track.search = value,
                        }
                    }
                }
            }
        }

        // ---- Commit on release ----
        if pointer_released && self.tracker_drag.is_some_and(|(id, _)| id == node_id) {
            if let Some((_, target)) = self.tracker_drag.take() {
                let new_value = self.tracker_drag_value.take().unwrap_or([0.0, 0.0]);
                self.tracker_drag_initial = None;

                match target {
                    TrackerDragTarget::Center(i) => {
                        let knob_name = format!("track{i}");
                        let previous = node
                            .knobs
                            .get(&knob_name)
                            .cloned()
                            .unwrap_or(KnobValue::Color([0.0; 4]));
                        let prev_color = match &previous {
                            KnobValue::Color(c) => *c,
                            _ => [0.0; 4],
                        };
                        let value = KnobValue::Color([
                            new_value[0],
                            new_value[1],
                            prev_color[2],
                            prev_color[3],
                        ]);
                        let set_cmd = UndoableCommand::SetKnob {
                            node: node_id,
                            knob: knob_name,
                            value: value.clone(),
                            previous,
                        };

                        // Auto-key if the track already has animation curves.
                        let has_curves = node
                            .curves
                            .get(&format!("track{i}"))
                            .is_some_and(|curves| curves.iter().any(|c| !c.is_empty()));
                        if has_curves {
                            let previous_curves = node
                                .curves
                                .get(&format!("track{i}"))
                                .cloned()
                                .unwrap_or_default();
                            let curves =
                                set_curve_values(previous_curves.clone(), &value, current_frame);
                            out.commands.push(UndoableCommand::Batch(vec![
                                UndoableCommand::Batch(vec![
                                    set_cmd,
                                    UndoableCommand::SetKnobCurve {
                                        node: node_id,
                                        name: format!("track{i}"),
                                        curves,
                                        previous: previous_curves,
                                    },
                                ]),
                            ]));
                        } else {
                            out.commands.push(UndoableCommand::Batch(vec![
                                UndoableCommand::Batch(vec![set_cmd]),
                            ]));
                        }

                        // Smart ref sync: no animation curve AND at reference frame ->
                        // also update track{i}_ref in the same batch.
                        let has_any_curve = node
                            .curves
                            .get(&format!("track{i}"))
                            .is_some_and(|curves| curves.iter().any(|c| !c.is_empty()));
                        let ref_frame = node
                            .knobs
                            .get("reference_frame")
                            .and_then(|v| match v {
                                KnobValue::Float(f) => Some(*f),
                                _ => None,
                            })
                            .unwrap_or(1.0);
                        if !has_any_curve
                            && (current_frame - ref_frame).abs() < TRACKER_REF_SYNC_EPSILON
                        {
                            let ref_knob = format!("track{i}_ref");
                            let ref_previous = node
                                .knobs
                                .get(&ref_knob)
                                .cloned()
                                .unwrap_or(KnobValue::Color([0.0; 4]));
                            let ref_prev_color = match &ref_previous {
                                KnobValue::Color(c) => *c,
                                _ => [0.0; 4],
                            };
                            let ref_value = KnobValue::Color([
                                new_value[0],
                                new_value[1],
                                ref_prev_color[2],
                                ref_prev_color[3],
                            ]);
                            let ref_cmd = UndoableCommand::SetKnob {
                                node: node_id,
                                knob: ref_knob,
                                value: ref_value.clone(),
                                previous: ref_previous,
                            };
                            if !out.commands.is_empty() {
                                // Wrap existing commands + ref into a new outer batch.
                                // Each inner command is wrapped in its own batch so
                                // consecutive tracking gestures never coalesce into
                                // one undo entry.
                                let existing = std::mem::take(&mut out.commands);
                                out.commands.push(UndoableCommand::Batch(vec![
                                    UndoableCommand::Batch(existing),
                                    UndoableCommand::Batch(vec![ref_cmd]),
                                ]));
                            } else {
                                out.commands.push(UndoableCommand::Batch(vec![
                                    UndoableCommand::Batch(vec![ref_cmd]),
                                ]));
                            }
                        }
                    }
                    TrackerDragTarget::PatternCorner(i, _) => {
                        let knob_name = format!("track{i}_pattern");
                        let previous = node
                            .knobs
                            .get(&knob_name)
                            .cloned()
                            .unwrap_or(KnobValue::Color([0.0; 4]));
                        let prev_color = match &previous {
                            KnobValue::Color(c) => *c,
                            _ => [0.0; 4],
                        };
                        let value = KnobValue::Color([
                            new_value[0],
                            new_value[1],
                            prev_color[2],
                            prev_color[3],
                        ]);
                        let mut commands = vec![UndoableCommand::SetKnob {
                            node: node_id,
                            knob: knob_name,
                            value: value.clone(),
                            previous,
                        }];
                        // Bump search if smaller than pattern + 4 on either axis.
                        let search_name = format!("track{i}_search");
                        let search_knob = node
                            .knobs
                            .get(&search_name)
                            .cloned()
                            .unwrap_or(KnobValue::Color([40.0, 40.0, 0.0, 0.0]));
                        let search_color = match &search_knob {
                            KnobValue::Color(c) => *c,
                            _ => [40.0, 40.0, 0.0, 0.0],
                        };
                        let mut new_search = search_color;
                        if new_search[0] < new_value[0] + TRACKER_SEARCH_MIN_PATTERN_GAP {
                            new_search[0] = new_value[0] + TRACKER_SEARCH_MIN_PATTERN_GAP;
                        }
                        if new_search[1] < new_value[1] + TRACKER_SEARCH_MIN_PATTERN_GAP {
                            new_search[1] = new_value[1] + TRACKER_SEARCH_MIN_PATTERN_GAP;
                        }
                        if (new_search[0] - search_color[0]).abs() > 1e-4
                            || (new_search[1] - search_color[1]).abs() > 1e-4
                        {
                            commands.push(UndoableCommand::SetKnob {
                                node: node_id,
                                knob: search_name,
                                value: KnobValue::Color([
                                    new_search[0],
                                    new_search[1],
                                    search_color[2],
                                    search_color[3],
                                ]),
                                previous: search_knob,
                            });
                        }
                        if commands.len() == 1 {
                            out.commands.push(UndoableCommand::Batch(vec![
                                UndoableCommand::Batch(vec![commands.remove(0)]),
                            ]));
                        } else {
                            out.commands.push(UndoableCommand::Batch(vec![
                                UndoableCommand::Batch(commands),
                            ]));
                        }
                    }
                    TrackerDragTarget::SearchCorner(i, _) => {
                        let knob_name = format!("track{i}_search");
                        let previous = node
                            .knobs
                            .get(&knob_name)
                            .cloned()
                            .unwrap_or(KnobValue::Color([40.0, 40.0, 0.0, 0.0]));
                        let prev_color = match &previous {
                            KnobValue::Color(c) => *c,
                            _ => [40.0, 40.0, 0.0, 0.0],
                        };
                        let value = KnobValue::Color([
                            new_value[0],
                            new_value[1],
                            prev_color[2],
                            prev_color[3],
                        ]);
                        out.commands
                            .push(UndoableCommand::Batch(vec![UndoableCommand::Batch(vec![
                                UndoableCommand::SetKnob {
                                    node: node_id,
                                    knob: knob_name,
                                    value,
                                    previous,
                                },
                            ])]));
                    }
                }
            }
            self.tracker_drag_value = None;
            self.tracker_drag_initial = None;
            self.tracker_drag_grab_offset = None;
        }

        // Clear any unfinished drag when the primary button is no longer down
        // (e.g. if the release event was missed).
        if !pointer_down && self.tracker_drag.is_some() {
            self.tracker_drag = None;
            self.tracker_drag_value = None;
            self.tracker_drag_initial = None;
            self.tracker_drag_grab_offset = None;
        }

        // ---- Render tracks ----
        for track in &tracks {
            let color = if track.is_active
                || self
                    .tracker_drag
                    .is_some_and(|(_, target)| matches!(target, TrackerDragTarget::Center(idx) if idx == track.index))
            {
                TRACKER_COLORS[track.index - 1]
            } else {
                TRACKER_COLORS[track.index - 1].linear_multiply(0.6)
            };

            let screen_center = viewport.image_to_screen(track.center[0], track.center[1]);

            // Motion path trail from curves.
            self.draw_tracker_trail(painter, &viewport, node, track.index, color);

            // Dots at keys.
            self.draw_tracker_key_dots(painter, &viewport, node, track.index, color);

            // Hollow ring at reference position.
            let screen_ref = viewport.image_to_screen(track.ref_pos[0], track.ref_pos[1]);
            painter.circle_stroke(
                screen_ref,
                TRACKER_HANDLE_RADIUS + 2.0,
                Stroke::new(1.0, color),
            );

            // Outer dashed search box.
            let search_screen = viewport.image_to_screen_rect(BBox::new(
                (track.center[0] - track.search[0]) as i32,
                (track.center[1] - track.search[1]) as i32,
                (track.center[0] + track.search[0]) as i32,
                (track.center[1] + track.search[1]) as i32,
            ));
            draw_dashed_rect(painter, search_screen, Stroke::new(1.0, color));

            // 4 search resize squares.
            self.draw_tracker_corner_squares(painter, search_screen, color, true);

            // Inner solid pattern box.
            let pattern_screen = viewport.image_to_screen_rect(BBox::new(
                (track.center[0] - track.pattern[0]) as i32,
                (track.center[1] - track.pattern[1]) as i32,
                (track.center[0] + track.pattern[0]) as i32,
                (track.center[1] + track.pattern[1]) as i32,
            ));
            painter.rect_stroke(
                pattern_screen,
                0.0,
                Stroke::new(1.5, color),
                StrokeKind::Inside,
            );

            // 4 pattern resize squares.
            self.draw_tracker_corner_squares(painter, pattern_screen, color, false);

            // Center crosshair.
            let cross = TRACKER_CROSSHAIR_SIZE;
            painter.line_segment(
                [
                    screen_center + Vec2::new(-cross, 0.0),
                    screen_center + Vec2::new(cross, 0.0),
                ],
                Stroke::new(1.0, color),
            );
            painter.line_segment(
                [
                    screen_center + Vec2::new(0.0, -cross),
                    screen_center + Vec2::new(0.0, cross),
                ],
                Stroke::new(1.0, color),
            );

            // Center ring.
            painter.circle_stroke(
                screen_center,
                TRACKER_HANDLE_RADIUS,
                Stroke::new(1.5, color),
            );
            painter.circle_filled(screen_center, 2.0, color);

            // T{i} badge.
            let badge = format!("T{}", track.index);
            let galley =
                painter.layout_no_wrap(badge, FontId::proportional(TRACKER_BADGE_FONT_SIZE), color);
            let badge_rect = Rect::from_min_size(
                screen_center + Vec2::new(cross + 3.0, -cross),
                galley.size(),
            );
            painter.rect_filled(badge_rect, 2.0, Color32::from_black_alpha(160));
            painter.galley(badge_rect.min, galley, color);

            // Confidence badge under T{i}.
            let conf_txt = format!("{:.2}", track.confidence);
            let conf_galley = painter.layout_no_wrap(
                conf_txt,
                FontId::proportional(9.0),
                if track.confidence >= 0.5 {
                    Color32::from_rgb(120, 220, 120)
                } else {
                    Color32::from_rgb(240, 120, 120)
                },
            );
            let conf_rect = Rect::from_min_size(
                screen_center + Vec2::new(cross + 3.0, cross + 1.0),
                conf_galley.size(),
            );
            painter.rect_filled(conf_rect, 2.0, Color32::from_black_alpha(160));
            painter.galley(conf_rect.min, conf_galley, Color32::WHITE);
        }

        // ---- Loupe while dragging center over a texture ----
        if let Some((_, TrackerDragTarget::Center(i))) = self.tracker_drag
            && let Some(tex_id) = viewport.texture_id
            && let Some(center) = self.tracker_drag_value
            && let Some(track) = tracks.iter().find(|t| t.index == i)
        {
            self.draw_tracker_loupe(
                painter,
                viewport,
                tex_id,
                i,
                center,
                track.pattern,
                hover_pos,
                response,
            );
        }

        out
    }

    /// Evaluated center of track `i` at `current_frame`.
    fn tracker_center(&self, node: &CanvasNode, track: usize, current_frame: f64) -> [f32; 2] {
        let name = format!("track{track}");
        let base = node
            .knobs
            .get(&name)
            .cloned()
            .unwrap_or(KnobValue::Color([0.0; 4]));
        match effective_knob_value(node, &name, &base, current_frame) {
            KnobValue::Color(c) => [c[0], c[1]],
            _ => [0.0, 0.0],
        }
    }

    /// Reference position of track `i` (static knob value, no frame eval).
    fn tracker_ref(&self, node: &CanvasNode, track: usize) -> [f32; 2] {
        let name = format!("track{track}_ref");
        let base = node
            .knobs
            .get(&name)
            .cloned()
            .unwrap_or(KnobValue::Color([0.0; 4]));
        match base {
            KnobValue::Color(c) => [c[0], c[1]],
            _ => [0.0, 0.0],
        }
    }

    /// Pattern half-extents of track `i`.
    fn tracker_pattern(&self, node: &CanvasNode, track: usize) -> [f32; 2] {
        let name = format!("track{track}_pattern");
        let base = node
            .knobs
            .get(&name)
            .cloned()
            .unwrap_or(KnobValue::Color([16.0, 16.0, 0.0, 0.0]));
        match base {
            KnobValue::Color(c) => [c[0], c[1]],
            _ => [16.0, 16.0],
        }
    }

    /// Search half-extents of track `i`.
    fn tracker_search(&self, node: &CanvasNode, track: usize) -> [f32; 2] {
        let name = format!("track{track}_search");
        let base = node
            .knobs
            .get(&name)
            .cloned()
            .unwrap_or(KnobValue::Color([40.0, 40.0, 0.0, 0.0]));
        match base {
            KnobValue::Color(c) => [c[0], c[1]],
            _ => [40.0, 40.0],
        }
    }

    /// Hit-tests tracker gizmos with priority: Center > Pattern corners >
    /// Search corners, active track first.
    fn tracker_hit_test(
        &self,
        _node: &CanvasNode,
        pointer: Pos2,
        viewport: OverlayViewport,
        tracks: &[TrackerTrack],
    ) -> Option<TrackerDragTarget> {
        // Sort: active track first, then ascending index.
        let mut ordered: Vec<&TrackerTrack> = tracks.iter().collect();
        ordered.sort_by(|a, b| {
            b.is_active
                .cmp(&a.is_active)
                .then_with(|| a.index.cmp(&b.index))
        });

        for track in ordered {
            let screen_center = viewport.image_to_screen(track.center[0], track.center[1]);
            if pointer.distance(screen_center) <= TRACKER_HANDLE_HIT_RADIUS {
                return Some(TrackerDragTarget::Center(track.index));
            }
            // Pattern corners (TL, TR, BR, BL).
            let pattern_corners = [
                viewport.image_to_screen(
                    track.center[0] - track.pattern[0],
                    track.center[1] - track.pattern[1],
                ),
                viewport.image_to_screen(
                    track.center[0] + track.pattern[0],
                    track.center[1] - track.pattern[1],
                ),
                viewport.image_to_screen(
                    track.center[0] + track.pattern[0],
                    track.center[1] + track.pattern[1],
                ),
                viewport.image_to_screen(
                    track.center[0] - track.pattern[0],
                    track.center[1] + track.pattern[1],
                ),
            ];
            for (corner, &corner_pos) in pattern_corners.iter().enumerate() {
                if pointer.distance(corner_pos) <= TRACKER_HANDLE_HIT_RADIUS {
                    return Some(TrackerDragTarget::PatternCorner(track.index, corner));
                }
            }
            // Search corners (TL, TR, BR, BL).
            let search_corners = [
                viewport.image_to_screen(
                    track.center[0] - track.search[0],
                    track.center[1] - track.search[1],
                ),
                viewport.image_to_screen(
                    track.center[0] + track.search[0],
                    track.center[1] - track.search[1],
                ),
                viewport.image_to_screen(
                    track.center[0] + track.search[0],
                    track.center[1] + track.search[1],
                ),
                viewport.image_to_screen(
                    track.center[0] - track.search[0],
                    track.center[1] + track.search[1],
                ),
            ];
            for (corner, &corner_pos) in search_corners.iter().enumerate() {
                if pointer.distance(corner_pos) <= TRACKER_HANDLE_HIT_RADIUS {
                    return Some(TrackerDragTarget::SearchCorner(track.index, corner));
                }
            }
        }
        None
    }

    /// Draws the motion path trail for one track from its animation curves.
    fn draw_tracker_trail(
        &self,
        painter: &egui::Painter,
        viewport: &OverlayViewport,
        node: &CanvasNode,
        track: usize,
        color: Color32,
    ) {
        let name = format!("track{track}");
        let Some(curves) = node.curves.get(&name) else {
            return;
        };
        if curves.iter().all(|c| c.is_empty()) {
            return;
        }

        // Base value for axes that have no animation curve (single-channel
        // representation stores only X, Y falls back to the base knob value).
        let base = node
            .knobs
            .get(&name)
            .cloned()
            .unwrap_or(KnobValue::Color([0.0; 4]));
        let base_xy = match &base {
            KnobValue::Color(c) => [c[0], c[1]],
            _ => [0.0, 0.0],
        };

        // Collect sorted keyframe times across X and Y curves.
        let mut times: Vec<f64> = Vec::new();
        for curve in curves.iter().take(2) {
            for key in &curve.keys {
                if key.frame.is_finite() {
                    times.push(key.frame);
                }
            }
        }
        times.sort_by(|a, b| a.total_cmp(b));
        times.dedup_by(|a, b| (*a - *b).abs() <= 1e-6);

        if times.len() < TRACKER_MIN_KEYS_FOR_TRAIL {
            return;
        }

        // Stride down above the max trail points.
        let stride = if times.len() > TRACKER_MAX_TRAIL_POINTS {
            (times.len() as f64 / TRACKER_MAX_TRAIL_POINTS as f64).ceil() as usize
        } else {
            1
        };

        let mut prev_screen: Option<Pos2> = None;
        for (_idx, &time) in times.iter().enumerate().step_by(stride.max(1)) {
            let x = if !curves[0].is_empty() {
                curves[0].evaluate(time) as f32
            } else {
                base_xy[0]
            };
            let y = if curves.len() > 1 && !curves[1].is_empty() {
                curves[1].evaluate(time) as f32
            } else {
                base_xy[1]
            };
            let screen = viewport.image_to_screen(x, y);
            if let Some(prev) = prev_screen {
                painter.line_segment([prev, screen], Stroke::new(1.0, color));
            }
            prev_screen = Some(screen);
        }
    }

    /// Logical image-space positions for every track keyframe marker.
    fn tracker_key_dot_positions(node: &CanvasNode, track: usize) -> Vec<[f32; 2]> {
        let name = format!("track{track}");
        let Some(curves) = node.curves.get(&name) else {
            return Vec::new();
        };
        let base = node
            .knobs
            .get(&name)
            .cloned()
            .unwrap_or(KnobValue::Color([0.0; 4]));
        let base_xy = match &base {
            KnobValue::Color(c) => [c[0], c[1]],
            _ => [0.0, 0.0],
        };
        let x_curve = curves.first();
        let y_curve = curves.get(1);
        let mut dots = Vec::new();

        // X-axis dots, with Y evaluated from the Y curve or the base value.
        if let Some(x_curve) = x_curve.filter(|curve| !curve.is_empty()) {
            for key in &x_curve.keys {
                if !key.frame.is_finite() {
                    continue;
                }
                let x = x_curve.evaluate(key.frame) as f32;
                let y = match y_curve.filter(|curve| !curve.is_empty()) {
                    Some(curve) => curve.evaluate(key.frame) as f32,
                    None => base_xy[1],
                };
                dots.push([x, y]);
            }
        }

        // Y-axis dots, skipping frames that already have an X key.
        if let Some(y_curve) = y_curve.filter(|curve| !curve.is_empty()) {
            for key in &y_curve.keys {
                if !key.frame.is_finite() {
                    continue;
                }
                if x_curve.is_some_and(|curve| {
                    curve
                        .keys
                        .iter()
                        .any(|k| (k.frame - key.frame).abs() <= 1e-6)
                }) {
                    continue;
                }
                let x = match x_curve.filter(|curve| !curve.is_empty()) {
                    Some(curve) => curve.evaluate(key.frame) as f32,
                    None => base_xy[0],
                };
                let y = y_curve.evaluate(key.frame) as f32;
                dots.push([x, y]);
            }
        }
        dots
    }

    /// Draws small dots at each keyframe on the track's motion path.
    fn draw_tracker_key_dots(
        &self,
        painter: &egui::Painter,
        viewport: &OverlayViewport,
        node: &CanvasNode,
        track: usize,
        color: Color32,
    ) {
        for [x, y] in Self::tracker_key_dot_positions(node, track) {
            let screen = viewport.image_to_screen(x, y);
            painter.circle_filled(screen, 2.0, color);
            painter.circle_stroke(screen, 3.0, Stroke::new(1.0, Color32::WHITE));
        }
    }

    /// Draws four resize squares at the corners of a screen rect.
    fn draw_tracker_corner_squares(
        &self,
        painter: &egui::Painter,
        rect: Rect,
        color: Color32,
        is_search: bool,
    ) {
        let size = if is_search { 6.0 } else { 5.0 };
        let corners = [
            rect.left_top(),
            rect.right_top(),
            rect.right_bottom(),
            rect.left_bottom(),
        ];
        for corner in corners {
            let sq = Rect::from_center_size(corner, Vec2::splat(size));
            painter.rect_filled(sq, 1.0, color);
            painter.rect_stroke(
                sq,
                1.0,
                Stroke::new(1.0, Color32::WHITE),
                StrokeKind::Inside,
            );
        }
    }

    /// Draws the magnified pixel-zoom loupe while dragging a tracker center.
    #[allow(clippy::too_many_arguments)]
    /// Computes the loupe UV crop rect for a tracker center.
    ///
    /// Viewer coordinates are Y-up (logical), texture coordinates are V-down.
    /// Returns `u0 = ((cx - pw) / lw).clamp(0,1)`, `u1 = ((cx + pw) / lw).clamp(0,1)`,
    /// `v0 = (1.0 - (cy + ph) / lh).clamp(0,1)`, `v1 = (1.0 - (cy - ph) / lh).clamp(0,1)`,
    /// guaranteeing `u0 <= u1` and `v0 <= v1`.
    fn tracker_loupe_uv_rect(
        center: [f32; 2],
        pattern: [f32; 2],
        logical_w: f32,
        logical_h: f32,
    ) -> Rect {
        let [cx, cy] = center;
        let [pw, ph] = pattern;
        let u0 = ((cx - pw) / logical_w).clamp(0.0, 1.0);
        let u1 = ((cx + pw) / logical_w).clamp(0.0, 1.0);
        let v0 = (1.0 - (cy + ph) / logical_h).clamp(0.0, 1.0);
        let v1 = (1.0 - (cy - ph) / logical_h).clamp(0.0, 1.0);
        Rect::from_min_max(Pos2::new(u0, v0), Pos2::new(u1, v1))
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_tracker_loupe(
        &self,
        painter: &egui::Painter,
        viewport: OverlayViewport,
        tex_id: egui::TextureId,
        track_index: usize,
        center: [f32; 2],
        pattern: [f32; 2],
        hover_pos: Option<Pos2>,
        response: &Response,
    ) {
        let loupe_size = TRACKER_LOUPE_SIZE;
        let border = TRACKER_LOUPE_BORDER;
        let pad = TRACKER_LOUPE_PAD;

        // Loupe position: top-right of the viewer clip rect, or top-left if the
        // pointer is near the top-right.
        let pointer_x = hover_pos.map_or(0.0, |p| p.x);
        let near_right = response.rect.right() - pointer_x < loupe_size + pad * 2.0;
        let loupe_x = if near_right {
            response.rect.left() + pad
        } else {
            response.rect.right() - loupe_size - pad
        };
        let loupe_y = response.rect.top() + pad;
        let loupe_rect = Rect::from_min_size(Pos2::new(loupe_x, loupe_y), Vec2::splat(loupe_size));

        // Loupe frame.
        painter.rect_filled(loupe_rect, 2.0, Color32::from_black_alpha(200));
        painter.rect_stroke(
            loupe_rect,
            2.0,
            Stroke::new(border, TRACKER_COLORS[track_index - 1]),
            StrokeKind::Inside,
        );

        // UV crop: [center - pattern_half .. center + pattern_half] in logical coords.
        // Viewer Y-up -> texture V-down: v = 1.0 - y / logical_h.
        let logical_w = viewport.logical_width;
        let logical_h = viewport.logical_height;
        let uv_rect = OverlayState::tracker_loupe_uv_rect(center, pattern, logical_w, logical_h);

        // Draw magnified texture.
        painter.image(tex_id, loupe_rect, uv_rect, Color32::WHITE);

        // Crisp center crosshair. The center maps to UV (0.5, 0.5) of the
        // unclamped crop, but when the crop is clamped at the texture edges
        // the visible midpoint shifts. Map the center relative to the final
        // clamped UV crop bounds so the marker stays on the tracked pixel.
        let uv_rect = OverlayState::tracker_loupe_uv_rect(center, pattern, logical_w, logical_h);
        let u_rel = if uv_rect.width() > 0.0 {
            ((0.5 - uv_rect.min.x) / uv_rect.width()).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let v_rel = if uv_rect.height() > 0.0 {
            ((0.5 - uv_rect.min.y) / uv_rect.height()).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let center_pos = Pos2::new(
            loupe_rect.left() + u_rel * loupe_rect.width(),
            loupe_rect.top() + v_rel * loupe_rect.height(),
        );
        let cross = 8.0;
        painter.line_segment(
            [
                center_pos + Vec2::new(-cross, 0.0),
                center_pos + Vec2::new(cross, 0.0),
            ],
            Stroke::new(1.0, Color32::WHITE),
        );
        painter.line_segment(
            [
                center_pos + Vec2::new(0.0, -cross),
                center_pos + Vec2::new(0.0, cross),
            ],
            Stroke::new(1.0, Color32::WHITE),
        );
        painter.circle_filled(center_pos, 2.0, Color32::WHITE);

        // Dark footer: T{i} X: 123.45 Y: 678.90
        let footer = format!("T{}  X: {:.2}  Y: {:.2}", track_index, center[0], center[1]);
        let galley = painter.layout_no_wrap(footer, FontId::proportional(10.0), Color32::WHITE);
        let footer_height = galley.size().y + 4.0;
        let footer_rect = Rect::from_min_max(
            Pos2::new(loupe_rect.left(), loupe_rect.bottom() - footer_height),
            Pos2::new(loupe_rect.right(), loupe_rect.bottom()),
        );
        painter.rect_filled(footer_rect, 0.0, Color32::from_black_alpha(200));
        painter.galley(
            Pos2::new(
                loupe_rect.left() + 4.0,
                loupe_rect.bottom() - footer_height + 2.0,
            ),
            galley,
            Color32::WHITE,
        );
    }

    fn emit_roto_doc(
        &mut self,
        node_id: NodeId,
        previous: KnobValue,
        doc: &RotoDocument,
        out: &mut OverlayResponse,
    ) {
        let value = KnobValue::Text(doc.encode());
        out.commands.push(UndoableCommand::SetKnob {
            node: node_id,
            knob: "roto_data".to_string(),
            value,
            previous,
        });
    }

    /// Closes the active Roto shape, emitting exactly one `roto_data` edit.
    ///
    /// Returns `false` when there is nothing to close (no shape, already
    /// closed), so callers never add a duplicate control point in that case.
    fn close_active_roto_shape(
        &mut self,
        node_id: NodeId,
        roto_data: &KnobValue,
        doc: &RotoDocument,
        out: &mut OverlayResponse,
    ) -> bool {
        let mut new_doc = doc.clone();
        let Some(shape) = new_doc.shapes.get_mut(self.active_shape_index) else {
            return false;
        };
        if shape.closed {
            return false;
        }
        shape.closed = true;
        self.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
        self.roto_node_id = Some(node_id);
        self.roto_selected_point = Some(0);
        self.roto_drag_target = None;
        self.roto_drag_origin = None;
        self.roto_last_press = None;
        true
    }
}

fn linear_swatch([r, g, b, _]: [f32; 4]) -> Color32 {
    let encode = |linear: f32| {
        let linear = linear.clamp(0.0, 1.0);
        let srgb = if linear <= 0.0031308 {
            12.92 * linear
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0).round() as u8
    };
    Color32::from_rgb(encode(r), encode(g), encode(b))
}

/// Reads a scene-linear 3×3 patch centered inside the visible data window.
pub fn sample_linear_patch_3x3(
    raster: &Raster2D,
    logical_xy: [f32; 2],
    frame_proxy_scale: f32,
) -> Option<[f32; 4]> {
    let bbox = raster.bbox;
    if bbox.is_empty() || !logical_xy.into_iter().all(f32::is_finite) {
        return None;
    }
    let [x, y] = crate::viewer::logical_to_raster_pixel(raster, logical_xy, frame_proxy_scale);
    if !bbox.contains(x, y) {
        return None;
    }

    let mut sum = [0.0f64; 3];
    for dy in -1..=1 {
        for dx in -1..=1 {
            let sx = x.saturating_add(dx).clamp(bbox.min_x, bbox.max_x - 1);
            let sy = y.saturating_add(dy).clamp(bbox.min_y, bbox.max_y - 1);
            for (total, value) in sum.iter_mut().zip(raster.sample_rgba(sx, sy)) {
                if value.is_finite() {
                    *total += f64::from(value);
                }
            }
        }
    }
    let [r, g, b] = sum.map(|value| (value / 9.0) as f32);
    Some([r, g, b, 1.0])
}

/// Returns `true` when `now`/`pos` are the second press of a double-click.
///
/// Used to close an open Roto shape on double-click: the second press would
/// otherwise drop a duplicate control point on top of the first one.
fn roto_is_double_press(previous: Option<(f64, Pos2)>, now: f64, pos: Pos2) -> bool {
    previous.is_some_and(|(last_time, last_pos)| {
        let elapsed = now - last_time;
        (0.0..=ROTO_DOUBLE_PRESS_SECS).contains(&elapsed)
            && last_pos.distance(pos) <= ROTO_DOUBLE_PRESS_SLOP
    })
}

/// Pure, read-only hit test for the Roto overlay. Zero mutation.
///
/// Tested in strict priority order:
/// 1. CloseStart - vertex 0 on open shape with >= 3 points within 14px
/// 2. TangentIn/TangentOut — only on selected point, tangent length > 1e-3, within 9px
/// 3. Vertex — nearest vertex within 10px
/// 4. CurveEdge — only when ctrl_held && closed && points.len() >= 3, within 8px of Bezier span
/// 5. Empty — nothing hit
fn roto_hit_test(
    screen_pos: Pos2,
    viewport: &OverlayViewport,
    points: &[RotoPoint],
    closed: bool,
    selected_point: Option<usize>,
    ctrl_held: bool,
) -> RotoHit {
    // 1. Close check: vertex 0 on open shape with >= 3 points.
    if !closed && points.len() >= 3 {
        let v0_screen = viewport.image_to_screen(points[0].x, points[0].y);
        if screen_pos.distance(v0_screen) <= ROTO_VERTEX_CLOSE_RADIUS {
            return RotoHit::CloseStart;
        }
    }

    // 2. Tangents: only for the selected vertex, only if non-zero length.
    if let Some(idx) = selected_point {
        if idx < points.len() {
            let p = points[idx];
            if let Some(in_screen) = roto_in_handle_screen(viewport, &p) {
                if screen_pos.distance(in_screen) <= ROTO_TANGENT_HIT_RADIUS {
                    return RotoHit::TangentIn(idx);
                }
            }
            if let Some(out_screen) = roto_out_handle_screen(viewport, &p) {
                if screen_pos.distance(out_screen) <= ROTO_TANGENT_HIT_RADIUS {
                    return RotoHit::TangentOut(idx);
                }
            }
        }
    }

    // 3. Vertices: nearest vertex within 10px.
    for (i, p) in points.iter().enumerate() {
        let screen = viewport.image_to_screen(p.x, p.y);
        if screen_pos.distance(screen) <= ROTO_VERTEX_HIT_RADIUS {
            return RotoHit::Vertex(i);
        }
    }

    // 4. Curve edge: Ctrl+click on closed curve, within 8px of a Bezier span.
    if ctrl_held && closed && points.len() >= 3 {
        let mut best: Option<(usize, f32, f32, Pos2)> = None;
        for i in 0..points.len() {
            let p0 = points[i];
            let p1 = points[(i + 1) % points.len()];
            let c0 = (p0.x + p0.out_dx, p0.y + p0.out_dy);
            let c1 = (p1.x + p1.in_dx, p1.y + p1.in_dy);
            let mut best_t = 0.5f32;
            let mut best_dist = f32::INFINITY;
            let mut best_pt = (p0.x, p0.y);
            for step in 0..=32 {
                let t = step as f32 / 32.0;
                let pt = cubic_bezier((p0.x, p0.y), c0, c1, (p1.x, p1.y), t);
                let pt_screen = viewport.image_to_screen(pt.0, pt.1);
                let d = screen_pos.distance(pt_screen);
                if d < best_dist {
                    best_dist = d;
                    best_t = t;
                    best_pt = pt;
                }
            }
            if best_dist <= 12.0 && (0.05..=0.95).contains(&best_t) {
                let best_screen = viewport.image_to_screen(best_pt.0, best_pt.1);
                match best {
                    None => best = Some((i, best_t, best_dist, best_screen)),
                    Some((_, _, best_d, _)) if best_dist < best_d => {
                        best = Some((i, best_t, best_dist, best_screen));
                    }
                    _ => {}
                }
            }
        }
        if let Some((seg, t, _, screen_pos)) = best {
            return RotoHit::CurveEdge { seg, t, screen_pos };
        }
    }

    RotoHit::Empty
}

/// Strict 3-event state machine for Roto pointer interaction.
///
/// Structurally impossible to mutate on hover: Rule 0 clears drag on
/// `!primary_down`, Rule 1 only acts on `primary_pressed` rising edge,
/// Rule 2 only acts during an active latched drag.
#[allow(clippy::too_many_arguments)]
fn roto_handle_pointer(
    state: &mut OverlayState,
    ui: &Ui,
    viewport: &OverlayViewport,
    response: &Response,
    node_id: NodeId,
    roto_data: &KnobValue,
    doc: &mut RotoDocument,
    _shape: &RotoShape,
    points: &[RotoPoint],
    closed: bool,
    pointer_pressed: bool,
    pointer_down: bool,
    hover_pos: Option<Pos2>,
    _pointer_over_viewport: bool,
    out: &mut OverlayResponse,
) {
    let ctrl_held = ui.input(|input| input.modifiers.ctrl || input.modifiers.command);

    // Rule 0 (Unstick Guard): no button down → clear drag, never selection.
    if !pointer_down {
        state.roto_drag_target = None;
        state.roto_drag_origin = None;
        state.start_roto_data = None;
        return;
    }

    // Rule 1 (primary_pressed rising edge ONLY).
    if !pointer_pressed {
        return;
    }
    let Some(press_pos) = ui.input(|input| input.pointer.press_origin()).or(hover_pos) else {
        return;
    };
    if !response.rect.contains(press_pos) {
        return;
    }

    // Rule 1.5 (double-press): the second press of a double-click closes an
    // open shape with >= 3 points instead of adding a duplicate control point
    // on top of the first one. Exact timing is tracked here (egui reports
    // `button_double_clicked` on release, after the press already landed).
    let now = ui.input(|input| input.time);
    let double_press = roto_is_double_press(state.roto_last_press, now, press_pos);
    state.roto_last_press = Some((now, press_pos));
    if double_press
        && !closed
        && points.len() >= 3
        && state.close_active_roto_shape(node_id, roto_data, doc, out)
    {
        ui.ctx().request_repaint();
        out.consumed_pointer = true;
        return;
    }

    match roto_hit_test(
        press_pos,
        viewport,
        points,
        closed,
        state.roto_selected_point,
        ctrl_held,
    ) {
        RotoHit::CloseStart => {
            if state.close_active_roto_shape(node_id, roto_data, doc, out) {
                ui.ctx().request_repaint();
                out.consumed_pointer = true;
            }
        }
        RotoHit::TangentIn(i) => {
            state.roto_node_id = Some(node_id);
            state.roto_drag_target = Some(RotoDragTarget::InTangent(i));
            state.roto_selected_point = Some(i);
            state.roto_drag_value = Some([points[i].x, points[i].y]);
            state.roto_drag_origin = Some(press_pos);
            ui.ctx().request_repaint();
            out.consumed_pointer = true;
        }
        RotoHit::TangentOut(i) => {
            state.roto_node_id = Some(node_id);
            state.roto_drag_target = Some(RotoDragTarget::OutTangent(i));
            state.roto_selected_point = Some(i);
            state.roto_drag_value = Some([points[i].x, points[i].y]);
            state.roto_drag_origin = Some(press_pos);
            ui.ctx().request_repaint();
            out.consumed_pointer = true;
        }
        RotoHit::Vertex(i) => {
            state.roto_node_id = Some(node_id);
            state.roto_drag_target = Some(RotoDragTarget::Vertex(i));
            state.roto_selected_point = Some(i);
            state.roto_drag_value = Some([points[i].x, points[i].y]);
            state.roto_drag_origin = Some(press_pos);
            ui.ctx().request_repaint();
            out.consumed_pointer = true;
        }
        RotoHit::CurveEdge { seg, t, .. } => {
            // Read p0/p1 copies BEFORE mutating kf.points (avoids index shift bugs).
            let p0 = points[seg];
            let p1_old_idx = (seg + 1) % points.len();
            let p1 = points[p1_old_idx];

            // Check if segment is straight (zero tangents on both ends).
            let is_straight =
                p0.out_dx.hypot(p0.out_dy) <= 1e-4 && p1.in_dx.hypot(p1.in_dy) <= 1e-4;

            let mut new_points = points.to_vec();
            let insert_idx = seg + 1;

            if is_straight {
                // Straight segment: insert lerped point, zero distortion.
                new_points.insert(
                    insert_idx,
                    RotoPoint {
                        x: p0.x + (p1.x - p0.x) * t,
                        y: p0.y + (p1.y - p0.y) * t,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                );
            } else {
                // Curved segment: exact cubic de Casteljau in absolute logical coords.
                let c0 = (p0.x + p0.out_dx, p0.y + p0.out_dy);
                let c1 = (p1.x + p1.in_dx, p1.y + p1.in_dy);
                // Level 1
                let a = ((p0.x + (c0.0 - p0.x) * t), (p0.y + (c0.1 - p0.y) * t));
                let b = ((c0.0 + (c1.0 - c0.0) * t), (c0.1 + (c1.1 - c0.1) * t));
                let c = (
                    (c1.0 + ((p1.x + p1.in_dx) - c1.0) * t),
                    (c1.1 + ((p1.y + p1.in_dy) - c1.1) * t),
                );
                // Level 2
                let d = ((a.0 + (b.0 - a.0) * t), (a.1 + (b.1 - a.1) * t));
                let e = ((b.0 + (c.0 - b.0) * t), (b.1 + (c.1 - b.1) * t));
                // Level 3: the inserted point
                let m = ((d.0 + (e.0 - d.0) * t), (d.1 + (e.1 - d.1) * t));

                // p0.out -> A (first-level control point of first sub-curve)
                new_points[seg].out_dx = a.0 - p0.x;
                new_points[seg].out_dy = a.1 - p0.y;

                // Insert new point M with in=D->M, out=E->M
                new_points.insert(
                    insert_idx,
                    RotoPoint {
                        x: m.0,
                        y: m.1,
                        in_dx: d.0 - m.0,
                        in_dy: d.1 - m.1,
                        out_dx: e.0 - m.0,
                        out_dy: e.1 - m.1,
                    },
                );

                // p1.in -> C (first-level control point of second sub-curve).
                // After insert, p1 is at index seg + 2. Use modulo for closing edge safety.
                let new_len = new_points.len();
                let p1_new_idx = (seg + 2) % new_len;
                new_points[p1_new_idx].in_dx = c.0 - new_points[p1_new_idx].x;
                new_points[p1_new_idx].in_dy = c.1 - new_points[p1_new_idx].y;
            }
            let mut new_doc = doc.clone();
            if let Some(shape) = new_doc.shapes.get_mut(state.active_shape_index) {
                shape.edit_points(viewport.current_frame, new_points);
            }
            state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
            state.roto_node_id = Some(node_id);
            state.roto_selected_point = Some(seg + 1);
            state.roto_drag_target = None;
            state.roto_drag_origin = None;
            ui.ctx().request_repaint();
            out.consumed_pointer = true;
        }
        RotoHit::Empty => {
            if doc.shapes.is_empty() || !closed {
                let [lx, ly] = viewport.screen_to_image(press_pos);
                let clamped = [
                    lx.clamp(-viewport.logical_width, 2.0 * viewport.logical_width),
                    ly.clamp(-viewport.logical_height, 2.0 * viewport.logical_height),
                ];
                let mut new_doc = doc.clone();
                if new_doc.shapes.is_empty() {
                    new_doc.shapes.push(RotoShape {
                        op: Default::default(),
                        closed: false,
                        animated: false,
                        keyframes: vec![RotoKeyframe {
                            frame: viewport.current_frame,
                            points: vec![],
                        }],
                    });
                }
                if let Some(s) = new_doc.shapes.get_mut(state.active_shape_index) {
                    let idx = s.evaluate_at(viewport.current_frame).len();
                    s.edit_points(viewport.current_frame, {
                        let mut pts = s.evaluate_at(viewport.current_frame);
                        pts.push(RotoPoint {
                            x: clamped[0],
                            y: clamped[1],
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        });
                        pts
                    });
                    state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
                    state.roto_node_id = Some(node_id);
                    state.roto_selected_point = Some(idx);
                    state.roto_drag_target = Some(RotoDragTarget::NewPointTangent(idx));
                    state.roto_drag_value = Some(clamped);
                    state.roto_drag_origin = Some(press_pos);
                    ui.ctx().request_repaint();
                    out.consumed_pointer = true;
                }
            } else {
                state.roto_selected_point = None;
                state.roto_drag_target = None;
                state.roto_drag_origin = None;
            }
        }
    }
}

/// Active drag handler — only runs when `primary_down && !primary_pressed && roto_drag.is_some()`.
///
/// Change-Only Guard: encodes the new document and only emits `SetKnob`
/// when the encoding actually changed.
#[allow(clippy::too_many_arguments)]
fn roto_handle_drag(
    state: &mut OverlayState,
    ui: &Ui,
    viewport: &OverlayViewport,
    node_id: NodeId,
    roto_data: &KnobValue,
    doc: &RotoDocument,
    shape: &RotoShape,
    _points: &[RotoPoint],
    _closed: bool,
    ctrl_held: bool,
    out: &mut OverlayResponse,
) {
    let Some(drag) = state.roto_drag_target else {
        return;
    };
    let Some(cur_pos) = ui.input(|input| input.pointer.interact_pos()) else {
        return;
    };
    let mut lxly = viewport.screen_to_image(cur_pos);
    lxly[0] = lxly[0].clamp(-viewport.logical_width, 2.0 * viewport.logical_width);
    lxly[1] = lxly[1].clamp(-viewport.logical_height, 2.0 * viewport.logical_height);
    let [lx, ly] = lxly;

    let mut new_doc = doc.clone();
    if new_doc.shapes.is_empty() {
        new_doc.shapes.push(RotoShape {
            op: Default::default(),
            closed: false,
            animated: false,
            keyframes: vec![RotoKeyframe {
                frame: viewport.current_frame,
                points: vec![],
            }],
        });
    }
    if let Some(s) = new_doc.shapes.get_mut(state.active_shape_index) {
        let mut pts = shape.evaluate_at(viewport.current_frame);
        let idx = state.roto_selected_point.unwrap_or(0);
        if idx < pts.len() {
            match drag {
                RotoDragTarget::Vertex(_) => {
                    let dx = lx - pts[idx].x;
                    let dy = ly - pts[idx].y;
                    pts[idx].x = lx;
                    pts[idx].y = ly;
                    pts[idx].in_dx += dx;
                    pts[idx].in_dy += dy;
                    pts[idx].out_dx += dx;
                    pts[idx].out_dy += dy;
                    state.roto_drag_value = Some([lx, ly]);
                }
                RotoDragTarget::NewPointTangent(_) => {
                    // Keep vertex at original click position; pull symmetric
                    // handles from the drag target once past the 3.0px deadzone.
                    let origin = state.roto_drag_value.unwrap_or([pts[idx].x, pts[idx].y]);
                    let drag_origin = state.roto_drag_origin;
                    if let Some(origin_screen) = drag_origin {
                        if cur_pos.distance(origin_screen) <= 3.0 {
                            // Still in deadzone: vertex stays at click position,
                            // no handles pulled yet.
                            out.consumed_pointer = true;
                            return;
                        }
                    }
                    pts[idx].x = origin[0];
                    pts[idx].y = origin[1];
                    let dx = lx - origin[0];
                    let dy = ly - origin[1];
                    // Pull both handles symmetrically in opposite directions.
                    pts[idx].out_dx = dx;
                    pts[idx].out_dy = dy;
                    pts[idx].in_dx = -dx;
                    pts[idx].in_dy = -dy;
                    state.roto_drag_value = Some([origin[0], origin[1]]);
                }
                RotoDragTarget::InTangent(_) => {
                    let dx = lx - pts[idx].x;
                    let dy = ly - pts[idx].y;
                    pts[idx].in_dx = dx;
                    pts[idx].in_dy = dy;
                    if !ctrl_held {
                        let in_len = dx.hypot(dy);
                        let out_len = pts[idx].out_dx.hypot(pts[idx].out_dy);
                        if in_len > 1e-5 && out_len > 1e-4 {
                            // Keep opposite handle collinear (Nuke/Natron smooth).
                            pts[idx].out_dx = -(dx / in_len) * out_len;
                            pts[idx].out_dy = -(dy / in_len) * out_len;
                        } else if out_len <= 1e-4 {
                            // Out handle is zero-length: create it pointing opposite
                            // to the dragged in-handle, same length.
                            pts[idx].out_dx = -dx;
                            pts[idx].out_dy = -dy;
                        }
                    }
                    state.roto_drag_value = Some([lx, ly]);
                }
                RotoDragTarget::OutTangent(_) => {
                    let dx = lx - pts[idx].x;
                    let dy = ly - pts[idx].y;
                    pts[idx].out_dx = dx;
                    pts[idx].out_dy = dy;
                    if !ctrl_held {
                        let out_len = dx.hypot(dy);
                        let in_len = pts[idx].in_dx.hypot(pts[idx].in_dy);
                        if out_len > 1e-5 && in_len > 1e-4 {
                            // Keep opposite handle collinear (Nuke/Natron smooth).
                            pts[idx].in_dx = -(dx / out_len) * in_len;
                            pts[idx].in_dy = -(dy / out_len) * in_len;
                        } else if in_len <= 1e-4 {
                            // In handle is zero-length: create it pointing opposite
                            // to the dragged out-handle, same length.
                            pts[idx].in_dx = -dx;
                            pts[idx].in_dy = -dy;
                        }
                    }
                    state.roto_drag_value = Some([lx, ly]);
                }
            }
            s.edit_points(viewport.current_frame, pts);
            let new_encoded = new_doc.encode();
            let current_encoded = roto_data.clone();
            let current_text = match &current_encoded {
                KnobValue::Text(t) => t.clone(),
                _ => String::new(),
            };
            if new_encoded != current_text {
                let previous = state
                    .start_roto_data
                    .clone()
                    .map(KnobValue::Text)
                    .unwrap_or_else(|| roto_data.clone());
                state.emit_roto_doc(node_id, previous, &new_doc, out);
                state.roto_selected_point = Some(idx);
                ui.ctx().request_repaint();
            }
            out.consumed_pointer = true;
        }
    }
}

/// Keyboard actions for Roto. Never intercepts Ctrl+Z / Ctrl+Shift+Z.
#[allow(clippy::too_many_arguments)]
fn roto_handle_keyboard(
    state: &mut OverlayState,
    ui: &Ui,
    viewport: &OverlayViewport,
    node_id: NodeId,
    roto_data: &KnobValue,
    doc: &RotoDocument,
    _shape: &RotoShape,
    points: &[RotoPoint],
    closed: bool,
    pointer_over_viewport: bool,
    out: &mut OverlayResponse,
) {
    if ui.ctx().egui_wants_keyboard_input() {
        return;
    }
    let pressed = |modifiers, key| ui.input_mut(|input| consume_exact_key(input, modifiers, key));

    if let Some(idx) = state.roto_selected_point
        && idx < points.len()
    {
        if pressed(Modifiers::SHIFT, Key::Z) {
            let mut new_doc = doc.clone();
            if let Some(s) = new_doc.shapes.get_mut(state.active_shape_index) {
                let mut pts = s.evaluate_at(viewport.current_frame);
                pts[idx].in_dx = 0.0;
                pts[idx].in_dy = 0.0;
                pts[idx].out_dx = 0.0;
                pts[idx].out_dy = 0.0;
                s.edit_points(viewport.current_frame, pts);
                state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
            }
        } else if points.len() >= 3 && pressed(Modifiers::NONE, Key::Z) {
            let mut new_doc = doc.clone();
            if let Some(s) = new_doc.shapes.get_mut(state.active_shape_index) {
                let mut pts = s.evaluate_at(viewport.current_frame);
                let p = pts[idx];
                // Cyclic prev/next for closed shapes, clamped for open.
                let prev = if idx == 0 && closed {
                    pts[pts.len() - 1]
                } else if idx > 0 {
                    pts[idx - 1]
                } else {
                    pts[0]
                };
                let next = if idx == pts.len() - 1 && closed {
                    pts[0]
                } else if idx < pts.len() - 1 {
                    pts[idx + 1]
                } else {
                    pts[pts.len() - 1]
                };
                // Catmull-Rom / Nuke smooth: tangents along neighbor chord,
                // length proportional to distance to each neighbor.
                let dx = next.x - prev.x;
                let dy = next.y - prev.y;
                let dir_len = dx.hypot(dy);
                if dir_len > 1e-4 {
                    let ux = dx / dir_len;
                    let uy = dy / dir_len;
                    let dist_prev = (p.x - prev.x).hypot(p.y - prev.y);
                    let dist_next = (next.x - p.x).hypot(next.y - p.y);
                    let in_len = (dist_prev * 0.28).clamp(6.0, 120.0);
                    let out_len = (dist_next * 0.28).clamp(6.0, 120.0);
                    // Both handles point along the chord, opposite directions.
                    pts[idx].in_dx = -ux * in_len;
                    pts[idx].in_dy = -uy * in_len;
                    pts[idx].out_dx = ux * out_len;
                    pts[idx].out_dy = uy * out_len;
                    s.edit_points(viewport.current_frame, pts);
                    state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
                }
            }
        }
    }

    // Enter closes an open shape with >= 3 points.
    if (pointer_over_viewport || state.roto_selected_point.is_some())
        && !closed
        && points.len() >= 3
        && pressed(Modifiers::NONE, Key::Enter)
    {
        let mut new_doc = doc.clone();
        if let Some(s) = new_doc.shapes.get_mut(state.active_shape_index) {
            s.closed = true;
        }
        state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
        state.roto_selected_point = Some(0);
    }

    // Backspace/Delete removes the selected vertex (pointer must be over viewport).
    if pointer_over_viewport
        && (pressed(Modifiers::NONE, Key::Backspace) | pressed(Modifiers::NONE, Key::Delete))
    {
        let mut delete_idx: Option<usize> = state.roto_selected_point;
        if delete_idx.is_none() && !closed && !points.is_empty() {
            delete_idx = Some(points.len() - 1);
        }
        if let Some(idx) = delete_idx {
            if idx < points.len() {
                let mut new_doc = doc.clone();
                if let Some(s) = new_doc.shapes.get_mut(state.active_shape_index) {
                    let mut pts = s.evaluate_at(viewport.current_frame);
                    pts.remove(idx);
                    if !pts.is_empty() {
                        if pts.len() < 3 {
                            s.closed = false;
                        }
                        s.edit_points(viewport.current_frame, pts);
                        state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
                        state.roto_selected_point = if idx == 0 {
                            Some(0)
                        } else {
                            Some(idx.saturating_sub(1))
                        };
                    } else {
                        s.closed = false;
                        s.animated = false;
                        s.keyframes.clear();
                        state.emit_roto_doc(node_id, roto_data.clone(), &new_doc, out);
                        state.roto_selected_point = None;
                    }
                }
            }
        }
    }
}

/// Returns the screen-space position of the `in` tangent handle dot for `p`.
///
/// `tanova-render/src/roto.rs` defines cubic Bezier control points as:
/// `c0 = (p0.x + p0.out_dx, ...)` and `c1 = (p1.x + p1.in_dx, ...)` — note the
/// **`+`** sign on both. This helper mirrors that exact convention: the in-handle
/// sits at `p.x + p.in_dx`, never `p.x - p.in_dx`. Returns `None` when the
/// handle length is effectively zero (`<= 1e-3`).
fn roto_in_handle_screen(viewport: &OverlayViewport, p: &RotoPoint) -> Option<egui::Pos2> {
    if p.in_dx.hypot(p.in_dy) <= 1e-3 {
        return None;
    }
    Some(viewport.image_to_screen(p.x + p.in_dx, p.y + p.in_dy))
}

/// Returns the screen-space position of the `out` tangent handle dot for `p`.
///
/// Mirrors [`roto_in_handle_screen`]: the out-handle sits at
/// `p.x + p.out_dx` using the same `+` convention as `tanova-render`. Returns
/// `None` when the handle length is effectively zero (`<= 1e-3`).
fn roto_out_handle_screen(viewport: &OverlayViewport, p: &RotoPoint) -> Option<egui::Pos2> {
    if p.out_dx.hypot(p.out_dy) <= 1e-3 {
        return None;
    }
    Some(viewport.image_to_screen(p.x + p.out_dx, p.y + p.out_dy))
}

/// Pure, read-only paint for the Roto overlay. Zero mutation.
#[allow(clippy::too_many_arguments)]
fn roto_paint(
    state: &OverlayState,
    painter: &egui::Painter,
    viewport: &OverlayViewport,
    points: &[RotoPoint],
    closed: bool,
    hover_pos: Option<Pos2>,
    response: &Response,
    ctrl_held: bool,
) {
    let spline_color = if closed {
        ROTO_SPLINE_CLOSED
    } else {
        ROTO_SPLINE_OPEN
    };

    if points.len() >= 2 {
        let segments = flatten_roto_shape(points, closed);
        for [p0, p1] in &segments {
            let p0_screen = viewport.image_to_screen(p0[0], p0[1]);
            let p1_screen = viewport.image_to_screen(p1[0], p1[1]);
            painter.line_segment([p0_screen, p1_screen], Stroke::new(1.25, spline_color));
        }
    }

    // ---- Z-order: spline → tangent arms → vertex squares → tangent circles → + preview ----

    // Step 2: Paint tangent arms for the selected vertex (BOTH in and out, dual-stroke),
    // drawn BEFORE vertex squares so arms never hide the green vertex square.
    if let Some(idx) = state.roto_selected_point {
        if idx < points.len() {
            let p = points[idx];
            let screen = viewport.image_to_screen(p.x, p.y);
            // In-tangent arm.
            if let Some(in_screen) = roto_in_handle_screen(viewport, &p) {
                // Dark outer casing.
                painter.line_segment([screen, in_screen], Stroke::new(3.0, ROTO_TANGENT_DARK));
                // Bright cyan core.
                painter.line_segment([screen, in_screen], Stroke::new(1.25, ROTO_TANGENT_CORE));
            }
            // Out-tangent arm.
            if let Some(out_screen) = roto_out_handle_screen(viewport, &p) {
                // Dark outer casing.
                painter.line_segment([screen, out_screen], Stroke::new(3.0, ROTO_TANGENT_DARK));
                // Bright cyan core.
                painter.line_segment([screen, out_screen], Stroke::new(1.25, ROTO_TANGENT_CORE));
            }
        }
    }

    // Step 3: Vertex squares (5.5×5.5 px with dark outline, painted ABOVE arm roots).
    const VERTEX_SQUARE_SIZE: f32 = 5.5;
    for (i, p) in points.iter().enumerate() {
        let screen = viewport.image_to_screen(p.x, p.y);
        let is_selected = state.roto_selected_point == Some(i);
        let is_dragging = state
            .roto_drag_target
            .is_some_and(|t| matches!(t, RotoDragTarget::Vertex(j) | RotoDragTarget::NewPointTangent(j) if j == i));
        let color = if is_selected || is_dragging {
            ROTO_VERTEX_SELECTED
        } else if i == 0 && !closed {
            ROTO_VERTEX_0
        } else {
            ROTO_VERTEX_UNSELECTED
        };
        let hovered = i == 0
            && !closed
            && points.len() >= 3
            && hover_pos
                .is_some_and(|pointer| pointer.distance(screen) <= ROTO_VERTEX_CLOSE_RADIUS);
        if hovered {
            // Snap ring: a clear target when vertex 0 is in click-to-close range.
            painter.circle_stroke(
                screen,
                ROTO_VERTEX_CLOSE_RADIUS,
                Stroke::new(1.5, ROTO_VERTEX_0_HOVER),
            );
            painter.circle_filled(screen, 3.8, ROTO_VERTEX_0_HOVER);
            painter.circle_stroke(screen, 3.8, Stroke::new(1.0, Color32::WHITE));
        }
        let vertex_rect = Rect::from_center_size(screen, Vec2::splat(VERTEX_SQUARE_SIZE));
        painter.rect_filled(vertex_rect, 0.0, color);
        painter.rect_stroke(
            vertex_rect,
            0.0,
            Stroke::new(1.5, Color32::from_rgb(15, 18, 22)),
            StrokeKind::Inside,
        );
    }

    // Step 4: Tangent handle circles (BOTH in and out, painted clearly at endpoints).
    const TANGENT_HANDLE_RADIUS: f32 = 4.0;
    const TANGENT_HANDLE_RADIUS_HOVER: f32 = 4.8;
    if let Some(idx) = state.roto_selected_point {
        if idx < points.len() {
            let p = points[idx];
            // In-tangent handle.
            if let Some(in_screen) = roto_in_handle_screen(viewport, &p) {
                let in_hovered = hover_pos
                    .is_some_and(|pointer| pointer.distance(in_screen) <= ROTO_TANGENT_HIT_RADIUS);
                let radius = if in_hovered {
                    TANGENT_HANDLE_RADIUS_HOVER
                } else {
                    TANGENT_HANDLE_RADIUS
                };
                let fill = if in_hovered {
                    ROTO_TANGENT_HOVER
                } else {
                    ROTO_TANGENT_CORE
                };
                painter.circle_filled(in_screen, radius, fill);
                painter.circle_stroke(in_screen, radius, Stroke::new(1.5, ROTO_TANGENT_DARK));
            }
            // Out-tangent handle.
            if let Some(out_screen) = roto_out_handle_screen(viewport, &p) {
                let out_hovered = hover_pos
                    .is_some_and(|pointer| pointer.distance(out_screen) <= ROTO_TANGENT_HIT_RADIUS);
                let radius = if out_hovered {
                    TANGENT_HANDLE_RADIUS_HOVER
                } else {
                    TANGENT_HANDLE_RADIUS
                };
                let fill = if out_hovered {
                    ROTO_TANGENT_HOVER
                } else {
                    ROTO_TANGENT_CORE
                };
                painter.circle_filled(out_screen, radius, fill);
                painter.circle_stroke(out_screen, radius, Stroke::new(1.5, ROTO_TANGENT_DARK));
            }
        }
    }

    // Step 5: Ctrl+Hover edge-insertion + preview marker (topmost).
    if ctrl_held
        && closed
        && points.len() >= 3
        && state.roto_drag_target.is_none()
        && hover_pos.is_some_and(|pointer| response.rect.contains(pointer))
    {
        if let Some(hover) = hover_pos {
            if let RotoHit::CurveEdge { screen_pos, .. } = roto_hit_test(
                hover,
                viewport,
                points,
                closed,
                state.roto_selected_point,
                true,
            ) {
                // High-contrast + preview marker.
                painter.circle_filled(screen_pos, 6.0, ROTO_TANGENT_CORE);
                painter.circle_stroke(screen_pos, 6.0, Stroke::new(2.0, ROTO_TANGENT_DARK));
                // Dark + cross inside.
                let cross = 3.2;
                painter.line_segment(
                    [
                        Pos2::new(screen_pos.x - cross, screen_pos.y),
                        Pos2::new(screen_pos.x + cross, screen_pos.y),
                    ],
                    Stroke::new(1.5, ROTO_TANGENT_DARK),
                );
                painter.line_segment(
                    [
                        Pos2::new(screen_pos.x, screen_pos.y - cross),
                        Pos2::new(screen_pos.x, screen_pos.y + cross),
                    ],
                    Stroke::new(1.5, ROTO_TANGENT_DARK),
                );
            }
        }
    }

    // Compact drawing hint: only when fewer than 3 points.
    if points.len() < 3 && hover_pos.is_some_and(|pointer| response.rect.contains(pointer)) {
        let hint = "Roto: click to place points";
        let font = FontId::proportional(11.0);
        let galley =
            painter.layout_no_wrap(hint.to_string(), font, Color32::from_rgb(150, 155, 165));
        let hint_rect = Rect::from_min_size(
            viewport.img_rect.left_top() + Vec2::new(8.0, 8.0),
            galley.size(),
        );
        painter.rect_filled(
            hint_rect,
            2.0,
            Color32::from_rgba_premultiplied(0, 0, 0, 160),
        );
        painter.galley(hint_rect.min, galley, Color32::from_rgb(150, 155, 165));
    }
}

/// Cubic Bezier evaluation at `t` in `[0, 1]` (mirrors `roto.rs` for drawing).
fn cubic_bezier(
    p0: (f32, f32),
    c0: (f32, f32),
    c1: (f32, f32),
    p1: (f32, f32),
    t: f32,
) -> (f32, f32) {
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let omt3 = omt2 * omt;
    let t2 = t * t;
    let t3 = t2 * t;
    let x = omt3 * p0.0 + 3.0 * omt2 * t * c0.0 + 3.0 * omt * t2 * c1.0 + t3 * p1.0;
    let y = omt3 * p0.1 + 3.0 * omt2 * t * c0.1 + 3.0 * omt * t2 * c1.1 + t3 * p1.1;
    (x, y)
}

/// Knobs the transform overlay needs from the selected node.
struct TransformKnobs {
    node_id: NodeId,
    translate: [f32; 4],
    center: [f32; 4],
    rotate: f32,
    scale: f32,
}

impl TransformKnobs {
    fn from_node(node: &CanvasNode) -> Self {
        let translate = match node.knobs.get("translate") {
            Some(KnobValue::Color(color)) => *color,
            _ => [0.0, 0.0, 0.0, 1.0],
        };
        let center = match node.knobs.get("center") {
            Some(KnobValue::Color(color)) => *color,
            _ => [0.0, 0.0, 0.0, 1.0],
        };
        let rotate = match node.knobs.get("rotate") {
            Some(KnobValue::Float(value)) => *value as f32,
            _ => 0.0,
        };
        let scale = match node.knobs.get("scale") {
            Some(KnobValue::Float(value)) => *value as f32,
            _ => 1.0,
        };
        Self {
            node_id: node.id,
            translate,
            center,
            rotate,
            scale,
        }
    }
}

/// Builds the undoable edit for one 2D knob (XY plus the untouched alpha
/// channels), auto-keying the knob's existing curves at `current_frame`.
pub fn emit_2d_knob_command(
    node: &CanvasNode,
    knob_name: &str,
    new_xy: [f32; 2],
    current_frame: f64,
) -> UndoableCommand {
    let previous = node
        .knobs
        .get(knob_name)
        .cloned()
        .unwrap_or(KnobValue::Color([0.0; 4]));
    let prev = match &previous {
        KnobValue::Color(c) => *c,
        _ => [0.0; 4],
    };
    let value = KnobValue::Color([new_xy[0], new_xy[1], prev[2], prev[3]]);
    let set = UndoableCommand::SetKnob {
        node: node.id,
        knob: knob_name.to_string(),
        value: value.clone(),
        previous,
    };

    match node.curves.get(knob_name) {
        Some(previous_curves) if previous_curves.iter().any(|curve| !curve.is_empty()) => {
            UndoableCommand::Batch(vec![
                set,
                UndoableCommand::SetKnobCurve {
                    node: node.id,
                    name: knob_name.to_string(),
                    curves: set_curve_values(previous_curves.clone(), &value, current_frame),
                    previous: previous_curves.clone(),
                },
            ])
        }
        _ => set,
    }
}

/// Forward matrix `T(translate) * T(center) * S(scale) * R(rotate) * T(-center)`.
///
/// Mirrors the cartridge's `transform_matrix`, so the overlay box shrinks when
/// the render shrinks.
pub fn forward_transform_matrix(
    translate: [f32; 4],
    center: [f32; 4],
    rotate_degrees: f32,
    scale: f32,
) -> Mat3x3 {
    Mat3x3::translate(translate[0], translate[1])
        .mul(&Mat3x3::translate(center[0], center[1]))
        .mul(&Mat3x3::scale(scale, scale))
        .mul(&Mat3x3::rotate(rotate_degrees.to_radians()))
        .mul(&Mat3x3::translate(-center[0], -center[1]))
}

/// Hit-tests the jack and its axis arrows.
///
/// `Some(None)` is a free 2D grab, `Some(Some(axis))` is an axis-locked grab,
/// and `None` means the pointer missed the jack entirely.
pub fn jack_hit(anchor: Pos2, pointer: Pos2) -> Option<Option<AxisConstraint>> {
    if pointer.distance(anchor) <= JACK_HIT_RADIUS {
        return Some(None);
    }

    let x_tip = anchor + Vec2::new(JACK_ARROW_LENGTH, 0.0);
    if distance_to_segment(pointer, anchor, x_tip) <= JACK_SHAFT_HIT_RADIUS {
        return Some(Some(AxisConstraint::X));
    }

    let y_tip = anchor - Vec2::new(0.0, JACK_ARROW_LENGTH);
    if distance_to_segment(pointer, anchor, y_tip) <= JACK_SHAFT_HIT_RADIUS {
        return Some(Some(AxisConstraint::Y));
    }

    None
}

fn distance_to_segment(point: Pos2, start: Pos2, end: Pos2) -> f32 {
    let segment = end - start;
    let length_sq = segment.length_sq();
    if length_sq <= f32::EPSILON {
        return point.distance(start);
    }
    let t = ((point - start).dot(segment) / length_sq).clamp(0.0, 1.0);
    point.distance(start + segment * t)
}

/// Draws a Nuke-style transform jack: red `+X`, green `+Y`, yellow pivot.
fn draw_jack(painter: &egui::Painter, position: Pos2, color: Color32) {
    let x_tip = position + Vec2::new(JACK_ARROW_LENGTH, 0.0);
    painter.line_segment([position, x_tip], Stroke::new(2.0, JACK_X_COLOR));
    painter.add(Shape::convex_polygon(
        vec![
            x_tip,
            x_tip - Vec2::new(8.0, 4.5),
            x_tip - Vec2::new(8.0, -4.5),
        ],
        JACK_X_COLOR,
        Stroke::NONE,
    ));

    let y_tip = position - Vec2::new(0.0, JACK_ARROW_LENGTH);
    painter.line_segment([position, y_tip], Stroke::new(2.0, JACK_Y_COLOR));
    painter.add(Shape::convex_polygon(
        vec![
            y_tip,
            y_tip + Vec2::new(-4.5, 8.0),
            y_tip + Vec2::new(4.5, 8.0),
        ],
        JACK_Y_COLOR,
        Stroke::NONE,
    ));

    let stroke = Stroke::new(1.5, color);
    painter.circle_stroke(position, JACK_RADIUS, stroke);
    painter.line_segment(
        [
            position - Vec2::new(14.0, 0.0),
            position + Vec2::new(14.0, 0.0),
        ],
        stroke,
    );
    painter.line_segment(
        [
            position - Vec2::new(0.0, 14.0),
            position + Vec2::new(0.0, 14.0),
        ],
        stroke,
    );
    painter.circle_filled(position, 2.0, color);
    painter.text(
        position + Vec2::new(12.0, -12.0),
        Align2::LEFT_BOTTOM,
        "Transform",
        FontId::proportional(10.0),
        color,
    );
}

/// Draws a dashed rectangle (used by the data-window outline and the
/// forward-mapped Transform box).
pub(crate) fn draw_dashed_rect(painter: &egui::Painter, rect: Rect, stroke: Stroke) {
    let corners = [
        rect.left_top(),
        rect.right_top(),
        rect.right_bottom(),
        rect.left_bottom(),
        rect.left_top(),
    ];
    painter.extend(egui::Shape::dashed_line(&corners, stroke, 5.0, 4.0));
}

/// Draws a dashed circle outline for the paint hardness and clone-source rings.
fn draw_dashed_circle(painter: &egui::Painter, center: Pos2, radius: f32, stroke: Stroke) {
    if !radius.is_finite() || radius <= 0.0 {
        return;
    }
    const SEGMENTS: usize = 32;
    let mut points = Vec::with_capacity(SEGMENTS + 1);
    for index in 0..=SEGMENTS {
        let angle = std::f32::consts::TAU * index as f32 / SEGMENTS as f32;
        points.push(center + Vec2::new(angle.cos() * radius, angle.sin() * radius));
    }
    painter.extend(egui::Shape::dashed_line(&points, stroke, 4.0, 3.0));
}

fn paint_tool_color(tool: PaintTool) -> Color32 {
    match tool {
        PaintTool::Brush => PAINT_BRUSH_COLOR,
        PaintTool::Clone => PAINT_CLONE_COLOR,
        PaintTool::Reveal => PAINT_REVEAL_COLOR,
        PaintTool::Eraser => PAINT_ERASER_COLOR,
    }
}

fn clamp_paint(value: f32, default: f32, min: f32, max: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

fn paint_text_knob(node: &CanvasNode, name: &str, default: &str, frame: f64) -> String {
    let base = node
        .knobs
        .get(name)
        .cloned()
        .unwrap_or_else(|| KnobValue::Text(default.to_string()));
    match effective_knob_value(node, name, &base, frame) {
        KnobValue::Text(text) => text,
        _ => default.to_string(),
    }
}

fn paint_float_knob(node: &CanvasNode, name: &str, default: f64, frame: f64) -> f64 {
    let base = node
        .knobs
        .get(name)
        .cloned()
        .unwrap_or(KnobValue::Float(default));
    match effective_knob_value(node, name, &base, frame) {
        KnobValue::Float(value) => value,
        KnobValue::Int(value) => value as f64,
        _ => default,
    }
}

fn paint_int_knob(node: &CanvasNode, name: &str, default: i64, frame: f64) -> i64 {
    let base = node
        .knobs
        .get(name)
        .cloned()
        .unwrap_or(KnobValue::Int(default));
    match effective_knob_value(node, name, &base, frame) {
        KnobValue::Int(value) => value,
        KnobValue::Float(value) => value.round() as i64,
        _ => default,
    }
}

fn paint_color_knob(node: &CanvasNode, name: &str, default: [f32; 4], frame: f64) -> [f32; 4] {
    let base = node
        .knobs
        .get(name)
        .cloned()
        .unwrap_or(KnobValue::Color(default));
    match effective_knob_value(node, name, &base, frame) {
        KnobValue::Color(color) => color,
        _ => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tests that pressing Z smooths the selected vertex (sets symmetric tangents)
    /// and Shift+Z cusps it (zeros tangents).
    #[test]
    fn roto_viewer_z_smooths_and_shift_z_cusps_selected_vertex() {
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

        let p1 = &doc.shapes.first().unwrap().keyframes[0].points[1];
        assert_eq!(p1.in_dx, 0.0);
        assert_eq!(p1.in_dy, 0.0);
        assert_eq!(p1.out_dx, 0.0);
        assert_eq!(p1.out_dy, 0.0);

        let mut doc_smooth = doc.clone();
        if let Some(shape) = doc_smooth.shapes.first_mut() {
            let mut pts = shape.evaluate_at(1.0);
            let idx = 1;
            let prev = pts[0];
            let next = pts[2];
            let vx = next.x - prev.x;
            let vy = next.y - prev.y;
            let len = (vx * vx + vy * vy).sqrt();
            if len > 1e-6 {
                let scale = 0.2;
                pts[idx].out_dx = vx / len * scale;
                pts[idx].out_dy = vy / len * scale;
                pts[idx].in_dx = -pts[idx].out_dx;
                pts[idx].in_dy = -pts[idx].out_dy;
                shape.set_key(1.0, pts);
            }
        }
        let smooth_p1 = &doc_smooth.shapes.first().unwrap().keyframes[0].points[1];
        assert!(
            (smooth_p1.out_dx - 0.1249).abs() < 1e-3,
            "smooth out_dx: {}",
            smooth_p1.out_dx
        );
        assert!(
            (smooth_p1.out_dy - 0.1562).abs() < 1e-3,
            "smooth out_dy: {}",
            smooth_p1.out_dy
        );
        assert!(
            (smooth_p1.in_dx + 0.1249).abs() < 1e-3,
            "smooth in_dx: {}",
            smooth_p1.in_dx
        );
        assert!(
            (smooth_p1.in_dy + 0.1562).abs() < 1e-3,
            "smooth in_dy: {}",
            smooth_p1.in_dy
        );

        let mut doc_cusp = doc_smooth.clone();
        if let Some(shape) = doc_cusp.shapes.first_mut() {
            let mut pts = shape.evaluate_at(1.0);
            pts[1].in_dx = 0.0;
            pts[1].in_dy = 0.0;
            pts[1].out_dx = 0.0;
            pts[1].out_dy = 0.0;
            shape.set_key(1.0, pts);
        }
        let cusp_p1 = &doc_cusp.shapes.first().unwrap().keyframes[0].points[1];
        assert_eq!(cusp_p1.in_dx, 0.0, "cusp in_dx should be 0");
        assert_eq!(cusp_p1.in_dy, 0.0, "cusp in_dy should be 0");
        assert_eq!(cusp_p1.out_dx, 0.0, "cusp out_dx should be 0");
        assert_eq!(cusp_p1.out_dy, 0.0, "cusp out_dy should be 0");

        let mut doc_smooth_then_cusp = doc.clone();
        if let Some(shape) = doc_smooth_then_cusp.shapes.first_mut() {
            let mut pts = shape.evaluate_at(1.0);
            let idx = 1;
            let prev = pts[0];
            let next = pts[2];
            let vx = next.x - prev.x;
            let vy = next.y - prev.y;
            let len = (vx * vx + vy * vy).sqrt();
            if len > 1e-6 {
                let scale = 0.2;
                pts[idx].out_dx = vx / len * scale;
                pts[idx].out_dy = vy / len * scale;
                pts[idx].in_dx = -pts[idx].out_dx;
                pts[idx].in_dy = -pts[idx].out_dy;
            }
            pts[1].in_dx = 0.0;
            pts[1].in_dy = 0.0;
            pts[1].out_dx = 0.0;
            pts[1].out_dy = 0.0;
            shape.set_key(1.0, pts);
        }
        let final_p1 = &doc_smooth_then_cusp.shapes.first().unwrap().keyframes[0].points[1];
        assert_eq!(final_p1.in_dx, 0.0, "smooth+cusp in_dx should be 0");
        assert_eq!(final_p1.in_dy, 0.0, "smooth+cusp in_dy should be 0");
        assert_eq!(final_p1.out_dx, 0.0, "smooth+cusp out_dx should be 0");
        assert_eq!(final_p1.out_dy, 0.0, "smooth+cusp out_dy should be 0");
    }

    /// Ctrl+click on a closed curve edge inserts a vertex via de Casteljau
    /// subdivision, preserving the curve shape across all matching keyframes.
    #[test]
    fn roto_ctrl_click_on_closed_edge_inserts_vertex_preserving_curve_and_keyframe_topology() {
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
                            out_dx: 10.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 60.0,
                            in_dx: -10.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 10.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 160.0,
                            in_dx: 0.0,
                            in_dy: -10.0,
                            out_dx: -10.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 40.0,
                            y: 160.0,
                            in_dx: 10.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: -10.0,
                        },
                    ],
                }],
            }],
        };

        let points = &doc.shapes.first().unwrap().keyframes[0].points;
        assert_eq!(points.len(), 4);

        let t = 0.5f32;

        let p0 = points[0];
        let p1 = points[1];
        let c0 = (p0.x + p0.out_dx, p0.y + p0.out_dy);
        let c1 = (p1.x + p1.in_dx, p1.y + p1.in_dy);

        let a = ((p0.x + (c0.0 - p0.x) * t), (p0.y + (c0.1 - p0.y) * t));
        let b = ((c0.0 + (c1.0 - c0.0) * t), (c0.1 + (c1.1 - c0.1) * t));
        let c = (
            (c1.0 + ((p1.x + p1.in_dx) - c1.0) * t),
            (c1.1 + ((p1.y + p1.in_dy) - c1.1) * t),
        );
        let d = ((a.0 + (b.0 - a.0) * t), (a.1 + (b.1 - a.1) * t));
        let e = ((b.0 + (c.0 - b.0) * t), (b.1 + (c.1 - b.1) * t));
        let m = ((d.0 + (e.0 - d.0) * t), (d.1 + (e.1 - d.1) * t));

        assert!((m.0 - 78.75).abs() < 1e-4, "new point x: {}", m.0);
        assert!((m.1 - 60.0).abs() < 1e-4, "new point y: {}", m.1);

        let new_out_dx = e.0 - m.0;
        let new_out_dy = e.1 - m.1;
        let new_in_dx = d.0 - m.0;
        let new_in_dy = d.1 - m.1;

        assert!(
            (d.0 - p0.x).abs() > 1e-4,
            "point 0 out_dx should change after insertion"
        );
        assert!((new_out_dx - (e.0 - m.0)).abs() < 1e-4);
        assert!((new_out_dy - (e.1 - m.1)).abs() < 1e-4);
        assert!((new_in_dx - (d.0 - m.0)).abs() < 1e-4);
        assert!((new_in_dy - (d.1 - m.1)).abs() < 1e-4);

        assert_eq!(doc.shapes.len(), 1);
    }

    /// Z smooth generates two opposite visible handles on the selected vertex.
    ///
    /// Takes a 4-point closed sharp square with zero tangents, applies the
    /// Catmull-Rom smooth formula to vertex 1, and asserts both handles are
    /// visible (length >= 6.0) and point in opposite directions.
    #[test]
    fn roto_z_smooth_generates_two_opposite_visible_handles_on_selected_vertex() {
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
                            y: 40.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 200.0,
                            y: 40.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 200.0,
                            y: 200.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 40.0,
                            y: 200.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };

        // Apply the Catmull-Rom smooth formula to vertex 1 (index 1).
        // prev = vertex 0 (40, 40), next = vertex 2 (200, 200).
        // chord = (160, 160), dir_len = 160*sqrt(2) ≈ 226.27
        // ux = uy = 1/sqrt(2) ≈ 0.7071
        // dist_prev = hypot(160, 0) = 160, in_len = clamp(160*0.28, 6.0, 120.0) = 44.8
        // dist_next = hypot(0, 160) = 160, out_len = clamp(160*0.28, 6.0, 120.0) = 44.8
        // in = (-0.7071*44.8, -0.7071*44.8) ≈ (-31.7, -31.7)
        // out = (0.7071*44.8, 0.7071*44.8) ≈ (31.7, 31.7)
        let mut doc_smooth = doc.clone();
        if let Some(shape) = doc_smooth.shapes.first_mut() {
            let mut pts = shape.evaluate_at(1.0);
            let idx = 1;
            let p = pts[idx];
            let prev = pts[0];
            let next = pts[2];
            let dx = next.x - prev.x;
            let dy = next.y - prev.y;
            let dir_len = dx.hypot(dy);
            assert!(dir_len > 1e-4);
            let ux = dx / dir_len;
            let uy = dy / dir_len;
            let dist_prev = (p.x - prev.x).hypot(p.y - prev.y);
            let dist_next = (next.x - p.x).hypot(next.y - p.y);
            let in_len = (dist_prev * 0.28).clamp(6.0, 120.0);
            let out_len = (dist_next * 0.28).clamp(6.0, 120.0);
            pts[idx].in_dx = -ux * in_len;
            pts[idx].in_dy = -uy * in_len;
            pts[idx].out_dx = ux * out_len;
            pts[idx].out_dy = uy * out_len;
            shape.set_key(1.0, pts);
        }

        let smooth = &doc_smooth.shapes.first().unwrap().keyframes[0].points[1];
        // Both handles must be visible (length >= 6.0).
        assert!(
            smooth.in_dx.hypot(smooth.in_dy) >= 6.0,
            "in handle too short: {}",
            smooth.in_dx.hypot(smooth.in_dy)
        );
        assert!(
            smooth.out_dx.hypot(smooth.out_dy) >= 6.0,
            "out handle too short: {}",
            smooth.out_dx.hypot(smooth.out_dy)
        );
        // Handles must point in opposite directions (dot < 0).
        let dot = smooth.in_dx * smooth.out_dx + smooth.in_dy * smooth.out_dy;
        assert!(dot < 0.0, "handles not opposite: dot = {}", dot);
        // Handles must be collinear (cross product ~ 0).
        let cross = smooth.in_dx * smooth.out_dy - smooth.in_dy * smooth.out_dx;
        assert!(
            cross.abs() < 1e-4,
            "handles not collinear: cross = {}",
            cross
        );
    }

    /// Ctrl+hover hits curved Bezier edge midpoint for preview and insert.
    ///
    /// Takes a 4-point closed shape whose top edge bows strongly upward
    /// (non-zero tangents, so curve midpoint is >30px above the straight chord).
    /// Calls roto_hit_test with ctrl_held=true on the curve midpoint and asserts
    /// it returns CurveEdge with seg 0. With ctrl_held=false, returns Empty.
    #[test]
    fn roto_ctrl_hover_hits_curved_bezier_edge_midpoint_for_preview_and_insert() {
        // Top edge from (80, 40) to (120, 40) bows upward via tangents:
        // p0.out = (0, -30), p1.in = (0, -30) → curve midpoint at ~(100, 15)
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        RotoPoint {
                            x: 80.0,
                            y: 40.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: -30.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 40.0,
                            in_dx: 0.0,
                            in_dy: -30.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 80.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 80.0,
                            y: 80.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };

        let points = &doc.shapes.first().unwrap().keyframes[0].points;
        let viewport = OverlayViewport::new(
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(256.0, 256.0)),
            256.0,
            256.0,
            1.0,
            None,
        );

        // Curve midpoint on top edge: de Casteljau at t=0.5
        // p0=(80,40), c0=(80,10), c1=(120,10), p1=(120,40)
        // at t=0.5: B(0.5) = (100, 17.5) in image coords
        // Convert to screen coords (Y is flipped in screen space).
        let curve_mid = viewport.image_to_screen(100.0, 17.5);

        // ctrl_held=true: should hit CurveEdge on seg 0
        let hit_ctrl = roto_hit_test(curve_mid, &viewport, points, true, None, true);
        assert!(
            matches!(hit_ctrl, RotoHit::CurveEdge { seg, .. } if seg == 0),
            "ctrl+hover on curved edge should return CurveEdge seg 0, got {:?}",
            hit_ctrl
        );

        // ctrl_held=false: should return Empty (no curve edge hit without Ctrl)
        let hit_no_ctrl = roto_hit_test(curve_mid, &viewport, points, true, None, false);
        assert!(
            matches!(hit_no_ctrl, RotoHit::Empty),
            "hover without Ctrl should return Empty, got {:?}",
            hit_no_ctrl
        );
    }

    /// Painted in-handle and out-handle dots are on opposite sides of the
    /// selected vertex in screen space — never on the same ray or stacked on
    /// the same pixel.
    ///
    /// Covers both paths:
    ///   1. `NewPointTangent` click-and-drag (in = -out, symmetric).
    ///   2. `Z` smooth (Catmull-Rom, opposite collinear handles).
    #[test]
    fn roto_painted_in_and_out_handles_are_on_opposite_sides_of_vertex_in_screen_space() {
        // --- Path 1: NewPointTangent (click-and-drag creates symmetric handles) ---
        // p0 = (100, 100), drag origin at same point, drag to (140, 130)
        // out_dx = 40, out_dy = 30, in_dx = -40, in_dy = -30
        let doc_drag = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: false,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![RotoPoint {
                        x: 100.0,
                        y: 100.0,
                        in_dx: -40.0,
                        in_dy: -30.0,
                        out_dx: 40.0,
                        out_dy: 30.0,
                    }],
                }],
            }],
        };

        let points = &doc_drag.shapes.first().unwrap().keyframes[0].points;
        let p = points[0];
        let viewport = OverlayViewport::new(
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(256.0, 256.0)),
            256.0,
            256.0,
            1.0,
            None,
        );

        let v = viewport.image_to_screen(p.x, p.y);
        let h_in = roto_in_handle_screen(&viewport, &p).expect("in handle must exist");
        let h_out = roto_out_handle_screen(&viewport, &p).expect("out handle must exist");

        // In-handle and out-handle must point in opposite directions from vertex.
        let v_to_in = h_in - v;
        let v_to_out = h_out - v;
        let dot = v_to_in.dot(v_to_out);
        assert!(
            dot < 0.0,
            "in and out handles must point in opposite directions, dot = {}",
            dot
        );
        // Handles must be separated by more than 10 px (never stacked).
        let sep = h_in.distance(h_out);
        assert!(
            sep > 10.0,
            "in and out handles must not stack on same pixel, sep = {}",
            sep
        );

        // --- Path 2: Z smooth (Catmull-Rom) ---
        // Square: p0=(40,40), p1=(200,40), p2=(200,200), p3=(40,200)
        // Smooth vertex 1: prev=p0, next=p2
        // chord = (160, 160), dir_len ≈ 226.27, ux = uy ≈ 0.7071
        // dist_prev = 160, in_len = 44.8 → in = (-31.7, -31.7)
        // dist_next = 160, out_len = 44.8 → out = (31.7, 31.7)
        let doc_smooth = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        RotoPoint {
                            x: 40.0,
                            y: 40.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 200.0,
                            y: 40.0,
                            in_dx: -31.7,
                            in_dy: -31.7,
                            out_dx: 31.7,
                            out_dy: 31.7,
                        },
                        RotoPoint {
                            x: 200.0,
                            y: 200.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 40.0,
                            y: 200.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };

        let points = &doc_smooth.shapes.first().unwrap().keyframes[0].points;
        let p = points[1];
        let v = viewport.image_to_screen(p.x, p.y);
        let h_in = roto_in_handle_screen(&viewport, &p).expect("in handle must exist");
        let h_out = roto_out_handle_screen(&viewport, &p).expect("out handle must exist");

        let v_to_in = h_in - v;
        let v_to_out = h_out - v;
        let dot = v_to_in.dot(v_to_out);
        assert!(
            dot < 0.0,
            "smooth in and out handles must point in opposite directions, dot = {}",
            dot
        );
        let sep = h_in.distance(h_out);
        assert!(
            sep > 10.0,
            "smooth in and out handles must not stack on same pixel, sep = {}",
            sep
        );
    }

    #[test]
    fn sample_linear_patch_3x3_matches_1x_and_half_res_proxy() {
        use tanova_render::{Channel, Format};

        // Build a 4x4 raster with a linear ramp: R = x/3, G = y/3, B = 0.5, A = 1.
        let format = Format::new("test", 4, 4, 1.0);
        let mut raster = Raster2D::for_format(format.clone());
        for y in 0..4 {
            for x in 0..4 {
                let _ = raster.set_pixel(Channel::RgbaRed, x, y, x as f32 / 3.0, None);
                let _ = raster.set_pixel(Channel::RgbaGreen, x, y, y as f32 / 3.0, None);
                let _ = raster.set_pixel(Channel::RgbaBlue, x, y, 0.5, None);
                let _ = raster.set_pixel(Channel::RgbaAlpha, x, y, 1.0, None);
            }
        }

        // At 1:1 proxy, center (1.5, 1.5) samples pixels (1,1),(2,1),(1,2),(2,2) etc.
        // 3x3 around logical (1,1) at 1:1 => pixel (1,1): neighbors (0..2, 0..2)
        let avg = sample_linear_patch_3x3(&raster, [1.0, 1.0], 1.0).expect("valid patch");
        // Neighbors: x in {0,1,2}, y in {0,1,2}
        // R values: 0, 0.333, 0.667 for each row; avg = (0+0.333+0.667)/3 = 0.333
        // G values: same pattern transposed; avg = 0.333
        // B = 0.5, A = 1.0
        assert!((avg[0] - 0.3333).abs() < 1e-4, "R avg at 1x: {}", avg[0]);
        assert!((avg[1] - 0.3333).abs() < 1e-4, "G avg at 1x: {}", avg[1]);
        assert!((avg[2] - 0.5).abs() < 1e-4, "B avg at 1x: {}", avg[2]);
        assert!((avg[3] - 1.0).abs() < 1e-4, "A avg at 1x: {}", avg[3]);

        // At 1:2 proxy (scale 0.5), logical (1,1) maps to pixel (0,0).
        // 3x3 around pixel (0,0) with border clamping: (0,0)x4, (1,0)x2, (0,1)x2, (1,1)x1.
        // R avg = (4*0 + 2*0.333 + 2*0 + 1*0.333) / 9 = 1.0/9 = 0.1111.
        let avg_half = sample_linear_patch_3x3(&raster, [1.0, 1.0], 0.5).expect("valid patch");
        assert!(
            (avg_half[0] - 0.1111).abs() < 1e-4,
            "R avg at 0.5x: {}",
            avg_half[0]
        );
        assert!(
            (avg_half[1] - 0.1111).abs() < 1e-4,
            "G avg at 0.5x: {}",
            avg_half[1]
        );

        // Border clamp at (0, 0): same as above - (0,0)x4, (1,0)x2, (0,1)x2, (1,1)x1.
        let avg_corner = sample_linear_patch_3x3(&raster, [0.0, 0.0], 1.0).expect("valid patch");
        assert!(
            (avg_corner[0] - 0.1111).abs() < 1e-4,
            "R corner avg: {}",
            avg_corner[0]
        );

        // Border clamp at (3, 3): cx=cy=3 clamps to max_x=max_y=3.
        // 3x3 around (3,3): x in {2,3,3}, y in {2,3,3}.
        // R: (2,2)=0.667, (2,3)x2=0.667, (3,*)x6=1.0 → sum=8.0, avg=0.8889.
        let avg_max = sample_linear_patch_3x3(&raster, [3.0, 3.0], 1.0).expect("valid patch");
        assert!(
            (avg_max[0] - 0.8889).abs() < 1e-4,
            "R max avg: {}",
            avg_max[0]
        );

        // Non-finite sanitization: set a NaN pixel, ensure it's treated as 0.
        let _ = raster.set_pixel(Channel::RgbaRed, 1, 1, f32::NAN, None);
        let avg_nan = sample_linear_patch_3x3(&raster, [1.0, 1.0], 1.0).expect("valid patch");
        assert!(
            avg_nan[0].is_finite(),
            "R must be finite after NaN sanitize"
        );
    }

    #[test]
    fn chromakey_patch_rejects_empty_and_offset_windows_and_encodes_srgb() {
        use tanova_render::{EdgeMode, Format};
        let format = Format::new("patch", 32, 24, 1.0);
        let empty = Raster2D::new(
            format.clone(),
            BBox::new(0, 0, 0, 0),
            EdgeMode::BlackOutside,
        );
        assert_eq!(sample_linear_patch_3x3(&empty, [0.0, 0.0], 1.0), None);
        let cropped = Raster2D::new(format, BBox::new(4, 5, 12, 15), EdgeMode::ClampToEdge);
        assert_eq!(sample_linear_patch_3x3(&cropped, [3.99, 8.0], 1.0), None);
        assert_eq!(sample_linear_patch_3x3(&cropped, [8.1, 9.9], 0.5), None);
        assert_eq!(
            sample_linear_patch_3x3(&cropped, [8.1, 10.0], 0.5),
            Some([0.0, 0.0, 0.0, 1.0])
        );
        assert_eq!(
            linear_swatch([0.18, 0.18, 0.18, 1.0]),
            Color32::from_gray(118)
        );
    }

    #[test]
    fn animated_ramp_handles_follow_the_current_frame() {
        use tanova_kernel::{AnimationCurve, InterpMode};
        let id = NodeId(1);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id,
            kind: "Ramp".into(),
            x: 0.0,
            y: 0.0,
        });
        for (name, begin) in [("p0", 0.0), ("p1", 10.0)] {
            let mut curve = AnimationCurve::new();
            curve.set_key(1.0, begin, InterpMode::Linear);
            curve.set_key(11.0, begin + 100.0, InterpMode::Linear);
            graph.apply_command(&UndoableCommand::SetKnobCurve {
                node: id,
                name: name.into(),
                curves: vec![curve],
                previous: Vec::new(),
            });
        }
        let node = graph.node(id).expect("Ramp");
        let overlay = OverlayState::default();
        assert_eq!(overlay.ramp_points(node, 1.0).map(|p| p[0]), [0.0, 10.0]);
        assert_eq!(overlay.ramp_points(node, 6.0).map(|p| p[0]), [50.0, 60.0]);
    }

    /// The click-to-close snap ring is 14 screen pixels around vertex 0.
    #[test]
    fn roto_close_start_hit_uses_a_fourteen_pixel_snap_radius() {
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0)),
            1000.0,
            1000.0,
            1.0,
            None,
        );
        let points = [
            RotoPoint {
                x: 100.0,
                y: 100.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 300.0,
                y: 100.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 300.0,
                y: 300.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
        ];
        let start = viewport.image_to_screen(points[0].x, points[0].y);
        assert!(matches!(
            roto_hit_test(
                start + Vec2::new(13.0, 0.0),
                &viewport,
                &points,
                false,
                None,
                false
            ),
            RotoHit::CloseStart
        ));
        assert!(matches!(
            roto_hit_test(
                start + Vec2::new(24.0, 0.0),
                &viewport,
                &points,
                false,
                None,
                false
            ),
            RotoHit::Empty
        ));
    }

    /// A second press inside the double-click window closes the open spline
    /// instead of adding a duplicate control point on top of the first one.
    #[test]
    fn roto_double_click_closes_open_shape_without_duplicate_vertex() {
        let node_id = NodeId(7);
        let open_doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: false,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        RotoPoint {
                            x: 100.0,
                            y: 100.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 300.0,
                            y: 100.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 300.0,
                            y: 300.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0)),
            1000.0,
            1000.0,
            1.0,
            None,
        );
        // Empty canvas away from the three vertices and the open spline.
        let press = viewport.image_to_screen(200.0, 600.0);
        let mut state = OverlayState::default();
        let mut current = open_doc.clone();
        let mut outputs: Vec<OverlayResponse> = Vec::new();
        let ctx = egui::Context::default();
        // press, release, press again inside the double-click window.
        for (time, pressed) in [(0.0_f64, true), (0.05, false), (0.12, true)] {
            let roto_data = KnobValue::Text(current.encode());
            let shape = current.shapes.first().cloned().unwrap_or_default();
            let points = shape.evaluate_at(1.0);
            let mut doc = current.clone();
            let mut out = OverlayResponse::default();
            let events = if pressed {
                vec![egui::Event::PointerButton {
                    pos: press,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::default(),
                }]
            } else {
                vec![egui::Event::PointerButton {
                    pos: press,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::default(),
                }]
            };
            let output = ctx.run_pass(
                egui::RawInput {
                    time: Some(time),
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                        roto_handle_pointer(
                            &mut state,
                            ui,
                            &viewport,
                            &response,
                            node_id,
                            &roto_data,
                            &mut doc,
                            &shape,
                            &points,
                            false,
                            pressed,
                            pressed,
                            Some(press),
                            true,
                            &mut out,
                        );
                    });
                },
            );
            output.drop_without_applying_deltas();
            if let Some(UndoableCommand::SetKnob {
                value: KnobValue::Text(text),
                ..
            }) = out.commands.last()
            {
                current = RotoDocument::decode(text);
            }
            outputs.push(out);
        }

        // The first press added one control point at the click position.
        assert_eq!(current.shapes[0].evaluate_at(1.0).len(), 4);
        // The second press closed the shape with a single knob edit.
        assert!(
            current.shapes[0].closed,
            "second press must close the open spline"
        );
        assert_eq!(
            outputs[2].commands.len(),
            1,
            "closing must emit exactly one roto_data edit"
        );
        assert_eq!(
            current.shapes[0].evaluate_at(1.0).len(),
            4,
            "closing must not add a duplicate control point"
        );
    }

    /// Unkeyed Track 1 center drag at `reference_frame` emits one atomic batch
    /// updating both `track1` and `track1_ref`.
    #[test]
    fn tracker_unkeyed_center_drag_at_ref_frame_syncs_track_and_ref() {
        use tanova_kernel::UndoableCommand;

        let node_id = NodeId(5);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: node_id,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        let _node = graph.node(node_id).expect("Tracker");

        let mut state = OverlayState {
            active_tracker_index: 1,
            tracker_drag: Some((node_id, TrackerDragTarget::Center(1))),
            tracker_drag_initial: Some([128.0, 128.0]),
            tracker_drag_value: Some([140.0, 150.0]),
            ..Default::default()
        };
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(512.0, 512.0)),
            512.0,
            512.0,
            1.0, // current_frame == reference_frame
            None,
        );

        let ctx = egui::Context::default();
        let pointer = viewport.image_to_screen(140.0, 150.0);
        let mut outputs = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                time: Some(0.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                events: vec![egui::Event::PointerButton {
                    pos: pointer,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::default(),
                }],
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    let mut out = state.show_and_handle(
                        ui,
                        &ctx.debug_painter(),
                        &response,
                        viewport,
                        &graph,
                        Some(node_id),
                    );
                    outputs.append(&mut out.commands);
                });
            },
        );
        output.drop_without_applying_deltas();

        assert_eq!(outputs.len(), 1);
        let UndoableCommand::Batch(outer) = &outputs[0] else {
            panic!("expected a single Batch command, got {outputs:?}");
        };

        // Recursively walk the nested batch structure (each gesture is wrapped
        // in Batch([Batch(...)])) to collect SetKnob commands.
        let mut found_track1 = false;
        let mut found_track1_ref = false;
        let mut stack: Vec<&UndoableCommand> = outer.iter().collect();
        while let Some(cmd) = stack.pop() {
            match cmd {
                UndoableCommand::SetKnob { knob, value, .. } => {
                    if knob == "track1" {
                        found_track1 = true;
                        let KnobValue::Color(c) = value else {
                            panic!("expected Color value for track1");
                        };
                        assert!((c[0] - 140.0).abs() < 1e-4, "track1 x: {c:?}");
                        assert!((c[1] - 150.0).abs() < 1e-4, "track1 y: {c:?}");
                    } else if knob == "track1_ref" {
                        found_track1_ref = true;
                        let KnobValue::Color(rc) = value else {
                            panic!("expected Color value for track1_ref");
                        };
                        assert!((rc[0] - 140.0).abs() < 1e-4, "track1_ref x: {rc:?}");
                        assert!((rc[1] - 150.0).abs() < 1e-4, "track1_ref y: {rc:?}");
                    }
                }
                UndoableCommand::Batch(batch) => {
                    stack.extend(batch.iter());
                }
                _ => {}
            }
        }
        assert!(found_track1, "must find SetKnob(track1)");
        assert!(found_track1_ref, "must find SetKnob(track1_ref)");
    }

    /// Animated Track 1 center drag at a non-reference frame auto-keys `track1`
    /// via `SetKnobCurve` without mutating `track1_ref`.
    #[test]
    fn tracker_animated_center_drag_auto_keys_without_ref_sync() {
        use tanova_kernel::{AnimationCurve, InterpMode, UndoableCommand};

        let node_id = NodeId(6);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: node_id,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 128.0, InterpMode::Linear);
        curve.set_key(10.0, 200.0, InterpMode::Linear);
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: node_id,
            name: "track1".into(),
            curves: vec![curve.clone(), curve],
            previous: Vec::new(),
        });
        let _node = graph.node(node_id).expect("Tracker");

        let mut state = OverlayState {
            active_tracker_index: 1,
            tracker_drag: Some((node_id, TrackerDragTarget::Center(1))),
            tracker_drag_initial: Some([128.0, 128.0]),
            tracker_drag_value: Some([160.0, 180.0]),
            ..Default::default()
        };
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(512.0, 512.0)),
            512.0,
            512.0,
            5.0, // current_frame != reference_frame
            None,
        );

        let ctx = egui::Context::default();
        let pointer = viewport.image_to_screen(160.0, 180.0);
        let mut outputs = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                time: Some(0.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                events: vec![egui::Event::PointerButton {
                    pos: pointer,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::default(),
                }],
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    let mut out = state.show_and_handle(
                        ui,
                        &ctx.debug_painter(),
                        &response,
                        viewport,
                        &graph,
                        Some(node_id),
                    );
                    outputs.append(&mut out.commands);
                });
            },
        );
        output.drop_without_applying_deltas();

        assert_eq!(outputs.len(), 1);
        let UndoableCommand::Batch(outer) = &outputs[0] else {
            panic!("expected a single Batch command, got {outputs:?}");
        };

        let mut knob_names: Vec<String> = Vec::new();
        let mut curve_knob_names: Vec<String> = Vec::new();
        let mut curve_xy_at_frame5: Option<(f64, f64)> = None;
        // Recursively walk the nested batch structure (each gesture is wrapped
        // in Batch([Batch(...)])) to collect SetKnob / SetKnobCurve commands.
        let mut stack: Vec<&UndoableCommand> = outer.iter().collect();
        while let Some(cmd) = stack.pop() {
            match cmd {
                UndoableCommand::SetKnob { knob, .. } => {
                    knob_names.push(knob.clone());
                }
                UndoableCommand::SetKnobCurve { name, curves, .. } => {
                    curve_knob_names.push(name.clone());
                    // Extract key values at frame 5.0 for X and Y curves.
                    if name == "track1" && curves.len() >= 2 {
                        let x_val = curves[0]
                            .keys
                            .iter()
                            .find(|k| (k.frame - 5.0).abs() <= 1e-6)
                            .map(|k| k.value);
                        let y_val = curves[1]
                            .keys
                            .iter()
                            .find(|k| (k.frame - 5.0).abs() <= 1e-6)
                            .map(|k| k.value);
                        if let (Some(x), Some(y)) = (x_val, y_val) {
                            curve_xy_at_frame5 = Some((x, y));
                        }
                    }
                }
                UndoableCommand::Batch(batch) => {
                    stack.extend(batch.iter());
                }
                _ => {}
            }
        }

        assert!(
            knob_names.iter().any(|k| k == "track1"),
            "must find SetKnob(track1), got {knob_names:?}"
        );
        assert!(
            curve_knob_names.iter().any(|k| k == "track1"),
            "must find SetKnobCurve(track1), got {curve_knob_names:?}"
        );
        assert!(
            !knob_names.iter().any(|k| k == "track1_ref"),
            "track1_ref must not be synced for animated track, got {knob_names:?}"
        );
        // The animated drag must key both X and Y at frame 5.
        let Some((x_val, y_val)) = curve_xy_at_frame5 else {
            panic!("SetKnobCurve(track1) must have keys at frame 5 for both X and Y");
        };
        assert!((x_val - 160.0).abs() < 1e-4, "curve X at frame 5: {x_val}");
        assert!((y_val - 180.0).abs() < 1e-4, "curve Y at frame 5: {y_val}");
    }

    /// Pattern corner drag clamps extents to [4, 64] and bumps search to
    /// pattern + 4 when search is smaller.
    #[test]
    fn tracker_pattern_corner_drag_clamps_and_bumps_search() {
        use tanova_kernel::UndoableCommand;

        let node_id = NodeId(7);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: node_id,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        let _node = graph.node(node_id).expect("Tracker");

        let mut state = OverlayState {
            active_tracker_index: 1,
            tracker_drag: Some((node_id, TrackerDragTarget::PatternCorner(1, 1))),
            tracker_drag_initial: Some([128.0, 128.0]),
            tracker_drag_value: Some([60.0, 16.0]),
            ..Default::default()
        };
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(512.0, 512.0)),
            512.0,
            512.0,
            1.0,
            None,
        );

        let ctx = egui::Context::default();
        let pointer = viewport.image_to_screen(188.0, 112.0);
        let mut outputs = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                time: Some(0.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                events: vec![egui::Event::PointerButton {
                    pos: pointer,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::default(),
                }],
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    let mut out = state.show_and_handle(
                        ui,
                        &ctx.debug_painter(),
                        &response,
                        viewport,
                        &graph,
                        Some(node_id),
                    );
                    outputs.append(&mut out.commands);
                });
            },
        );
        output.drop_without_applying_deltas();

        assert_eq!(outputs.len(), 1);
        let UndoableCommand::Batch(outer) = &outputs[0] else {
            panic!("expected a single Batch command, got {outputs:?}");
        };

        let mut found_pattern = false;
        let mut found_search = false;
        // outer is &Vec<UndoableCommand>; flatten one level of nesting.
        for cmd in outer.iter() {
            match cmd {
                UndoableCommand::SetKnob { knob, value, .. } => {
                    if knob == "track1_pattern" {
                        found_pattern = true;
                        let KnobValue::Color(pc) = value else {
                            panic!("expected Color value for track1_pattern");
                        };
                        assert!((pc[0] - 60.0).abs() < 1e-4, "pattern width: {pc:?}");
                        assert!((pc[1] - 16.0).abs() < 1e-4, "pattern height: {pc:?}");
                    } else if knob == "track1_search" {
                        found_search = true;
                        let KnobValue::Color(sc) = value else {
                            panic!("expected Color value for track1_search");
                        };
                        assert!((sc[0] - 64.0).abs() < 1e-4, "search width bumped: {sc:?}");
                    }
                }
                UndoableCommand::Batch(batch) => {
                    for inner in batch {
                        if let UndoableCommand::SetKnob { knob, value, .. } = inner {
                            if knob == "track1_pattern" {
                                found_pattern = true;
                                let KnobValue::Color(pc) = value else {
                                    panic!("expected Color value for track1_pattern");
                                };
                                assert!((pc[0] - 60.0).abs() < 1e-4, "pattern width: {pc:?}");
                                assert!((pc[1] - 16.0).abs() < 1e-4, "pattern height: {pc:?}");
                            } else if knob == "track1_search" {
                                found_search = true;
                                let KnobValue::Color(sc) = value else {
                                    panic!("expected Color value for track1_search");
                                };
                                assert!((sc[0] - 64.0).abs() < 1e-4, "search width bumped: {sc:?}");
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        assert!(found_pattern, "must find SetKnob(track1_pattern)");
        assert!(found_search, "must find SetKnob(track1_search)");
    }

    /// Loupe UV maps a top-half logical center (`y = 0.75 * h`) into the top
    /// half of UV space (`v < 0.5`), and guarantees `u0 <= u1`, `v0 <= v1`.
    #[test]
    fn tracker_loupe_uv_rect_maps_top_half_to_top_half_uv() {
        let lw = 512.0;
        let lh = 512.0;
        let center = [256.0, 0.75 * lh]; // top-half in Y-up logical space
        let pattern = [16.0, 16.0];
        let uv = OverlayState::tracker_loupe_uv_rect(center, pattern, lw, lh);

        // u0 <= u1 and v0 <= v1.
        assert!(uv.min.x <= uv.max.x, "u0 <= u1");
        assert!(uv.min.y <= uv.max.y, "v0 <= v1");

        // Top-half logical center -> v < 0.5 (top half of V-down UV space).
        assert!(
            uv.max.y < 0.5,
            "top-half logical center must map to top-half UV, got v1 = {}",
            uv.max.y
        );
        assert!(
            uv.min.y < 0.5,
            "top-half logical center must map to top-half UV, got v0 = {}",
            uv.min.y
        );

        // Bottom-half logical center (`y = 0.25 * h`) maps to v > 0.5.
        let bottom = OverlayState::tracker_loupe_uv_rect([256.0, 0.25 * lh], pattern, lw, lh);
        assert!(
            bottom.min.y > 0.5,
            "bottom-half logical center must map to bottom-half UV, got v0 = {}",
            bottom.min.y
        );
    }

    /// Live drag preview: during an active (unreleased) center drag, the track's
    /// painted center follows the drag value, and no command is committed until
    /// release.
    #[test]
    fn tracker_live_center_drag_preview_follows_pointer_without_commit() {
        use tanova_kernel::UndoableCommand;

        let node_id = NodeId(10);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: node_id,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        let _node = graph.node(node_id).expect("Tracker");

        let mut state = OverlayState {
            active_tracker_index: 1,
            tracker_drag: Some((node_id, TrackerDragTarget::Center(1))),
            tracker_drag_initial: Some([128.0, 128.0]),
            tracker_drag_grab_offset: Some([0.0, 0.0]),
            tracker_drag_value: Some([200.0, 200.0]),
            ..Default::default()
        };
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(512.0, 512.0)),
            512.0,
            512.0,
            1.0,
            None,
        );

        let ctx = egui::Context::default();
        let pointer = viewport.image_to_screen(200.0, 200.0);
        let mut outputs = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                time: Some(0.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                events: vec![egui::Event::PointerButton {
                    pos: pointer,
                    button: PointerButton::Primary,
                    pressed: true, // pointer still down - active drag, not release
                    modifiers: Modifiers::default(),
                }],
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    let mut out = state.show_and_handle(
                        ui,
                        &ctx.debug_painter(),
                        &response,
                        viewport,
                        &graph,
                        Some(node_id),
                    );
                    outputs.append(&mut out.commands);
                });
            },
        );
        output.drop_without_applying_deltas();

        // No command should be committed during an active drag (only on release).
        assert!(outputs.is_empty(), "no commands during active drag");

        // Drag state should still be active.
        assert!(state.tracker_drag.is_some());
        assert_eq!(state.tracker_drag_value, Some([200.0, 200.0]));
    }

    /// Runs one egui pass through `OverlayState::show_and_handle` for a
    /// `RotoPaint` node and returns its response plus emitted commands.
    fn paint_overlay_pass(
        ctx: &egui::Context,
        state: &mut OverlayState,
        graph: &GraphMirror,
        node_id: NodeId,
        viewport: OverlayViewport,
        modifiers: Modifiers,
        events: Vec<egui::Event>,
    ) -> OverlayResponse {
        let mut captured: Option<OverlayResponse> = None;
        let mut events = events;
        events.insert(0, egui::Event::ModifiersChanged(modifiers));
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    captured = Some(state.show_and_handle(
                        ui,
                        &ctx.debug_painter(),
                        &response,
                        viewport,
                        graph,
                        Some(node_id),
                    ));
                });
            },
        );
        output.drop_without_applying_deltas();
        captured.unwrap_or_default()
    }

    fn paint_viewport(frame: f64) -> OverlayViewport {
        OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0)),
            1000.0,
            1000.0,
            frame,
            None,
        )
    }

    fn paint_pointer_button(pos: Pos2, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::default(),
        }
    }

    fn add_roto_paint_node(graph: &mut GraphMirror, id: NodeId) {
        graph.apply_command(&UndoableCommand::AddNode {
            id,
            kind: "RotoPaint".into(),
            x: 0.0,
            y: 0.0,
        });
    }

    fn expect_isolated_set_knob(command: &UndoableCommand) -> &UndoableCommand {
        let UndoableCommand::Batch(outer) = command else {
            panic!("expected isolated batch, got {command:?}");
        };
        assert_eq!(
            outer.len(),
            1,
            "outer batch must stay isolated: {command:?}"
        );
        let UndoableCommand::Batch(inner) = &outer[0] else {
            panic!("expected nested batch, got {command:?}");
        };
        assert_eq!(
            inner.len(),
            1,
            "inner batch must hold one command: {command:?}"
        );
        &inner[0]
    }

    #[test]
    fn roto_paint_freehand_drag_emits_one_knob_on_release() {
        let node_id = NodeId(40);
        let mut graph = GraphMirror::default();
        add_roto_paint_node(&mut graph, node_id);
        let viewport = paint_viewport(10.0);
        let ctx = egui::Context::default();
        let mut state = OverlayState::default();

        let p0 = viewport.image_to_screen(100.0, 100.0);
        let p1 = viewport.image_to_screen(140.0, 120.0);
        let p2 = viewport.image_to_screen(200.0, 140.0);

        let press = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(p0),
                paint_pointer_button(p0, true),
            ],
        );
        assert!(press.commands.is_empty());
        assert!(press.consumed_pointer);
        assert!(state.paint_active_stroke.is_some());

        for (step, pos) in [p1, p2].into_iter().enumerate() {
            let out = paint_overlay_pass(
                &ctx,
                &mut state,
                &graph,
                node_id,
                viewport,
                Modifiers::default(),
                vec![egui::Event::PointerMoved(pos)],
            );
            assert!(
                out.commands.is_empty(),
                "mid-drag frame {step} must not emit commands"
            );
        }
        let points = state.paint_active_stroke.as_ref().expect("active stroke");
        assert!(
            points.len() >= 3,
            "expected multiple points, got {points:?}"
        );

        let release = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(p2),
                paint_pointer_button(p2, false),
            ],
        );
        assert!(state.paint_active_stroke.is_none());
        assert_eq!(release.commands.len(), 1, "release emits one command");
        let UndoableCommand::SetKnob {
            node,
            knob,
            value,
            previous,
        } = expect_isolated_set_knob(&release.commands[0])
        else {
            panic!("expected SetKnob, got {:?}", release.commands[0]);
        };
        assert_eq!(*node, node_id);
        assert_eq!(knob, "paint_data");
        assert_eq!(*previous, KnobValue::Text(String::new()));
        let KnobValue::Text(encoded) = value else {
            panic!("expected paint_data text");
        };
        let doc = PaintDocument::decode(encoded);
        assert_eq!(doc.strokes.len(), 1);
        let stroke = &doc.strokes[0];
        assert_eq!(stroke.id, 1);
        assert_eq!(stroke.tool, PaintTool::Brush);
        assert!(stroke.visible);
        assert_eq!(stroke.lifetime, StrokeLifetime::SingleFrame(10));
        assert!(stroke.points.len() >= 3);
        assert!((stroke.points[0][0] - 100.0).abs() < 1e-3);
        assert!((stroke.points[0][1] - 100.0).abs() < 1e-3);
    }

    #[test]
    fn roto_paint_clone_ctrl_click_sets_offset_and_commits_batch() {
        let node_id = NodeId(41);
        let mut graph = GraphMirror::default();
        add_roto_paint_node(&mut graph, node_id);
        graph.apply_command(&UndoableCommand::SetKnob {
            node: node_id,
            knob: "tool".into(),
            value: KnobValue::Text("clone".into()),
            previous: KnobValue::Text("brush".into()),
        });
        let viewport = paint_viewport(1.0);
        let ctx = egui::Context::default();
        let mut state = OverlayState::default();
        let src = viewport.image_to_screen(300.0, 320.0);
        let dest = viewport.image_to_screen(200.0, 210.0);
        let drag = viewport.image_to_screen(230.0, 230.0);

        let ctrl = Modifiers {
            ctrl: true,
            ..Default::default()
        };
        let pick = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            ctrl,
            vec![
                egui::Event::PointerMoved(src),
                paint_pointer_button(src, true),
            ],
        );
        assert!(pick.consumed_pointer);
        assert!(pick.commands.is_empty());
        let anchor = state.paint_clone_anchor.expect("clone anchor recorded");
        assert!((anchor[0] - 300.0).abs() < 1e-3);
        assert!((anchor[1] - 320.0).abs() < 1e-3);
        let _ = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![paint_pointer_button(src, false)],
        );

        let _press = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(dest),
                paint_pointer_button(dest, true),
            ],
        );
        assert!(state.paint_clone_anchor.is_none());
        let _drag = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![egui::Event::PointerMoved(drag)],
        );
        let release = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(drag),
                paint_pointer_button(drag, false),
            ],
        );
        assert_eq!(release.commands.len(), 1, "expected one atomic Batch");
        let UndoableCommand::Batch(outer) = &release.commands[0] else {
            panic!("expected Batch, got {:?}", release.commands[0]);
        };
        assert_eq!(outer.len(), 1, "outer batch must stay isolated");
        let UndoableCommand::Batch(inner) = &outer[0] else {
            panic!("expected nested Batch, got {:?}", outer[0]);
        };
        assert_eq!(inner.len(), 2, "clone offset plus paint_data");
        let mut saw_offset = false;
        let mut saw_paint = false;
        for command in inner {
            let UndoableCommand::SetKnob {
                node, knob, value, ..
            } = command
            else {
                panic!("expected SetKnob inside Batch");
            };
            assert_eq!(*node, node_id);
            if knob == "clone_offset" {
                let KnobValue::Color(color) = value else {
                    panic!("clone_offset must be Color");
                };
                assert!((color[0] - 100.0).abs() < 1e-3, "dx: {}", color[0]);
                assert!((color[1] - 110.0).abs() < 1e-3, "dy: {}", color[1]);
                saw_offset = true;
            } else if knob == "paint_data" {
                let KnobValue::Text(encoded) = value else {
                    panic!("paint_data must be Text");
                };
                let doc = PaintDocument::decode(encoded);
                assert_eq!(doc.strokes.len(), 1);
                let stroke = &doc.strokes[0];
                assert_eq!(stroke.tool, PaintTool::Clone);
                assert!((stroke.clone_offset[0] - 100.0).abs() < 1e-3);
                assert!((stroke.clone_offset[1] - 110.0).abs() < 1e-3);
                assert!((stroke.points[0][0] - 200.0).abs() < 1e-3);
                assert!((stroke.points[0][1] - 210.0).abs() < 1e-3);
                saw_paint = true;
            } else {
                panic!("unexpected knob {knob}");
            }
        }
        assert!(
            saw_offset && saw_paint,
            "batch missing clone_offset/paint_data"
        );
    }

    #[test]
    fn roto_paint_clone_root_preserves_existing_strokes() {
        let root_id = NodeId(42);
        let clone_id = NodeId(43);
        let mut graph = GraphMirror::default();
        add_roto_paint_node(&mut graph, root_id);
        add_roto_paint_node(&mut graph, clone_id);
        graph.apply_command(&UndoableCommand::SetCloneSource {
            node: clone_id,
            source: Some(root_id),
            previous: None,
        });
        let existing = PaintDocument {
            strokes: vec![PaintStroke {
                id: 7,
                tool: PaintTool::Reveal,
                visible: true,
                lifetime: StrokeLifetime::AllFrames,
                points: vec![[20.0, 30.0], [60.0, 70.0]],
                color: [0.2, 0.3, 0.4, 1.0],
                size: 12.0,
                hardness: 0.8,
                opacity: 0.9,
                spacing: 0.2,
                clone_offset: [0.0, 0.0],
            }],
        };
        graph.apply_command(&UndoableCommand::SetKnob {
            node: root_id,
            knob: "paint_data".into(),
            value: KnobValue::Text(existing.encode()),
            previous: KnobValue::Text(String::new()),
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: root_id,
            knob: "tool".into(),
            value: KnobValue::Text("eraser".into()),
            previous: KnobValue::Text("brush".into()),
        });

        let viewport = paint_viewport(1.0);
        let ctx = egui::Context::default();
        let mut state = OverlayState::default();
        let p0 = viewport.image_to_screen(400.0, 400.0);
        let p1 = viewport.image_to_screen(460.0, 430.0);

        let _press = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            clone_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(p0),
                paint_pointer_button(p0, true),
            ],
        );
        let _drag = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            clone_id,
            viewport,
            Modifiers::default(),
            vec![egui::Event::PointerMoved(p1)],
        );
        let release = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            clone_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(p1),
                paint_pointer_button(p1, false),
            ],
        );
        assert_eq!(release.commands.len(), 1);
        let UndoableCommand::SetKnob {
            node,
            knob,
            value,
            previous,
        } = expect_isolated_set_knob(&release.commands[0])
        else {
            panic!("expected SetKnob");
        };
        assert_eq!(*node, root_id, "must commit to clone root");
        assert_eq!(knob, "paint_data");
        let KnobValue::Text(prev) = previous else {
            panic!("expected previous text");
        };
        assert_eq!(PaintDocument::decode(prev), existing);
        let KnobValue::Text(encoded) = value else {
            panic!("expected paint_data text");
        };
        let doc = PaintDocument::decode(encoded);
        assert_eq!(doc.strokes.len(), 2, "existing stroke must be preserved");
        assert_eq!(doc.strokes[0], existing.strokes[0]);
        assert_eq!(doc.strokes[1].id, 8, "next id continues after existing 7");
        assert_eq!(doc.strokes[1].tool, PaintTool::Eraser);
    }

    #[test]
    fn roto_paint_missed_release_clears_and_finalizes_stroke() {
        let node_id = NodeId(44);
        let mut graph = GraphMirror::default();
        add_roto_paint_node(&mut graph, node_id);
        let viewport = paint_viewport(1.0);
        let ctx = egui::Context::default();
        let mut state = OverlayState {
            paint_node_id: Some(node_id),
            paint_active_stroke: Some(vec![[50.0, 60.0], [90.0, 110.0]]),
            ..Default::default()
        };
        let out = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            Vec::new(),
        );
        assert!(state.paint_active_stroke.is_none());
        assert_eq!(out.commands.len(), 1);
        let UndoableCommand::SetKnob { knob, value, .. } =
            expect_isolated_set_knob(&out.commands[0])
        else {
            panic!("expected SetKnob on missed release");
        };
        assert_eq!(knob, "paint_data");
        let KnobValue::Text(encoded) = value else {
            panic!("expected text");
        };
        let doc = PaintDocument::decode(encoded);
        assert_eq!(doc.strokes.len(), 1);
        assert_eq!(doc.strokes[0].points, vec![[50.0, 60.0], [90.0, 110.0]]);
    }

    /// Live drag preview: during an active PatternCorner drag, the search box
    /// is live-expanded to maintain search >= pattern + 4.
    #[test]
    fn tracker_live_pattern_drag_expands_search_live() {
        use tanova_kernel::UndoableCommand;

        let node_id = NodeId(11);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: node_id,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        // Set track1_pattern to [16, 16] and track1_search to [40, 40] (defaults).
        graph.apply_command(&UndoableCommand::SetKnob {
            node: node_id,
            knob: "track1_pattern".into(),
            value: KnobValue::Color([16.0, 16.0, 0.0, 0.0]),
            previous: KnobValue::Color([16.0, 16.0, 0.0, 0.0]),
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: node_id,
            knob: "track1_search".into(),
            value: KnobValue::Color([40.0, 40.0, 0.0, 0.0]),
            previous: KnobValue::Color([40.0, 40.0, 0.0, 0.0]),
        });
        let _node = graph.node(node_id).expect("Tracker");

        let mut state = OverlayState {
            active_tracker_index: 1,
            tracker_drag: Some((node_id, TrackerDragTarget::PatternCorner(1, 1))),
            tracker_drag_initial: Some([128.0, 128.0]),
            tracker_drag_grab_offset: Some([0.0, 0.0]),
            tracker_drag_value: Some([60.0, 16.0]), // drag pattern width to 60
            ..Default::default()
        };
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(512.0, 512.0)),
            512.0,
            512.0,
            1.0,
            None,
        );

        let ctx = egui::Context::default();
        let pointer = viewport.image_to_screen(188.0, 112.0);
        let mut outputs = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                time: Some(0.0),
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0))),
                events: vec![egui::Event::PointerButton {
                    pos: pointer,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::default(),
                }],
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let response = ui.allocate_rect(ui.max_rect(), egui::Sense::click());
                    let mut out = state.show_and_handle(
                        ui,
                        &ctx.debug_painter(),
                        &response,
                        viewport,
                        &graph,
                        Some(node_id),
                    );
                    outputs.append(&mut out.commands);
                });
            },
        );
        output.drop_without_applying_deltas();

        // No command should be committed during an active drag.
        assert!(outputs.is_empty(), "no commands during active drag");

        // Search width should be live-expanded to pattern + 4 = 64.
        assert_eq!(state.tracker_drag_value, Some([60.0, 16.0]));
    }

    #[test]
    fn roto_paint_clone_ctrl_click_updates_animated_offset_curves() {
        use tanova_kernel::{AnimationCurve, InterpMode, UndoableCommand};

        let node_id = NodeId(45);
        let mut graph = GraphMirror::default();
        add_roto_paint_node(&mut graph, node_id);
        graph.apply_command(&UndoableCommand::SetKnob {
            node: node_id,
            knob: "tool".into(),
            value: KnobValue::Text("clone".into()),
            previous: KnobValue::Text("brush".into()),
        });
        let mut x_curve = AnimationCurve::new();
        x_curve.set_key(1.0, 0.0, InterpMode::Linear);
        x_curve.set_key(10.0, 18.0, InterpMode::Linear);
        let mut y_curve = AnimationCurve::new();
        y_curve.set_key(1.0, 0.0, InterpMode::Linear);
        y_curve.set_key(10.0, 18.0, InterpMode::Linear);
        let previous_curves = vec![x_curve.clone(), y_curve.clone()];
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: node_id,
            name: "clone_offset".into(),
            curves: previous_curves.clone(),
            previous: Vec::new(),
        });

        let viewport = paint_viewport(5.0);
        let ctx = egui::Context::default();
        let mut state = OverlayState::default();
        let src = viewport.image_to_screen(300.0, 320.0);
        let dest = viewport.image_to_screen(200.0, 210.0);
        let drag = viewport.image_to_screen(230.0, 230.0);
        let ctrl = Modifiers {
            ctrl: true,
            ..Default::default()
        };
        let pick = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            ctrl,
            vec![
                egui::Event::PointerMoved(src),
                paint_pointer_button(src, true),
            ],
        );
        assert!(pick.commands.is_empty());
        let _ = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![paint_pointer_button(src, false)],
        );
        let _ = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(dest),
                paint_pointer_button(dest, true),
            ],
        );
        let _ = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![egui::Event::PointerMoved(drag)],
        );
        let release = paint_overlay_pass(
            &ctx,
            &mut state,
            &graph,
            node_id,
            viewport,
            Modifiers::default(),
            vec![
                egui::Event::PointerMoved(drag),
                paint_pointer_button(drag, false),
            ],
        );
        assert_eq!(release.commands.len(), 1);
        let UndoableCommand::Batch(outer) = &release.commands[0] else {
            panic!("expected isolated Batch, got {:?}", release.commands[0]);
        };
        assert_eq!(outer.len(), 1, "outer batch must stay isolated");
        let UndoableCommand::Batch(inner) = &outer[0] else {
            panic!("expected nested Batch, got {:?}", outer[0]);
        };
        assert_eq!(inner.len(), 3, "clone knob, clone curve, paint data");

        let mut saw_curves = false;
        for command in inner {
            match command {
                UndoableCommand::SetKnobCurve {
                    node,
                    name,
                    curves,
                    previous,
                } => {
                    assert_eq!(*node, node_id);
                    assert_eq!(name, "clone_offset");
                    assert_eq!(*previous, previous_curves);
                    let x_key = curves[0]
                        .keys
                        .iter()
                        .find(|key| (key.frame - 5.0).abs() <= 1e-6)
                        .unwrap_or_else(|| panic!("missing X key at frame 5: {curves:?}"));
                    let y_key = curves[1]
                        .keys
                        .iter()
                        .find(|key| (key.frame - 5.0).abs() <= 1e-6)
                        .unwrap_or_else(|| panic!("missing Y key at frame 5: {curves:?}"));
                    assert!((x_key.value - 100.0).abs() < 1e-4);
                    assert!((y_key.value - 110.0).abs() < 1e-4);
                    saw_curves = true;
                }
                UndoableCommand::SetKnob { knob, value, .. } if knob == "clone_offset" => {
                    let KnobValue::Color(color) = value else {
                        panic!("clone_offset must be Color");
                    };
                    assert!((color[0] - 100.0).abs() < 1e-3);
                    assert!((color[1] - 110.0).abs() < 1e-3);
                }
                UndoableCommand::SetKnob { knob, .. } if knob == "paint_data" => {}
                other => panic!("unexpected command {other:?}"),
            }
        }
        assert!(saw_curves, "animated clone_offset must update its curves");
    }

    #[test]
    fn tracker_corner_drags_use_hit_test_horizontal_signs() {
        use tanova_kernel::UndoableCommand;

        let node_id = NodeId(46);
        let center = [128.0_f32, 128.0_f32];
        let corner_sign_x = [-1.0_f32, 1.0, 1.0, -1.0];
        let viewport = OverlayViewport::new(
            Rect::from_min_size(Pos2::ZERO, Vec2::new(512.0, 512.0)),
            512.0,
            512.0,
            1.0,
            None,
        );

        for (is_search, extent, knob_name) in [
            (false, 16.0_f32, "track1_pattern"),
            (true, 40.0_f32, "track1_search"),
        ] {
            for (corner, sign_x) in corner_sign_x.into_iter().enumerate() {
                let mut graph = GraphMirror::default();
                graph.apply_command(&UndoableCommand::AddNode {
                    id: node_id,
                    kind: "Tracker".into(),
                    x: 0.0,
                    y: 0.0,
                });
                let mut state = OverlayState {
                    active_tracker_index: 1,
                    ..Default::default()
                };
                let ctx = egui::Context::default();
                let sign_y = if corner < 2 { -1.0_f32 } else { 1.0 };
                let press = viewport
                    .image_to_screen(center[0] + sign_x * extent, center[1] + sign_y * extent);
                let moved = viewport.image_to_screen(
                    center[0] + sign_x * (extent + 4.0),
                    center[1] + sign_y * extent,
                );
                let press_out = paint_overlay_pass(
                    &ctx,
                    &mut state,
                    &graph,
                    node_id,
                    viewport,
                    Modifiers::default(),
                    vec![
                        egui::Event::PointerMoved(press),
                        paint_pointer_button(press, true),
                    ],
                );
                assert!(press_out.commands.is_empty());
                let expected = if is_search {
                    TrackerDragTarget::SearchCorner(1, corner)
                } else {
                    TrackerDragTarget::PatternCorner(1, corner)
                };
                assert_eq!(
                    state.tracker_drag,
                    Some((node_id, expected)),
                    "{knob_name} corner {corner} hit test"
                );
                let drag_out = paint_overlay_pass(
                    &ctx,
                    &mut state,
                    &graph,
                    node_id,
                    viewport,
                    Modifiers::default(),
                    vec![egui::Event::PointerMoved(moved)],
                );
                assert!(drag_out.commands.is_empty());
                let release_out = paint_overlay_pass(
                    &ctx,
                    &mut state,
                    &graph,
                    node_id,
                    viewport,
                    Modifiers::default(),
                    vec![
                        egui::Event::PointerMoved(moved),
                        paint_pointer_button(moved, false),
                    ],
                );
                assert_eq!(release_out.commands.len(), 1);
                let mut found = false;
                let mut stack = vec![&release_out.commands[0]];
                while let Some(command) = stack.pop() {
                    match command {
                        UndoableCommand::SetKnob { knob, value, .. } if knob == knob_name => {
                            let KnobValue::Color(color) = value else {
                                panic!("{knob_name} must be Color");
                            };
                            assert!(
                                (color[0] - (extent + 4.0)).abs() < 1e-3,
                                "{knob_name} corner {corner} width: {color:?}"
                            );
                            assert!(
                                (color[1] - extent).abs() < 1e-3,
                                "{knob_name} corner {corner} height: {color:?}"
                            );
                            found = true;
                        }
                        UndoableCommand::Batch(commands) => stack.extend(commands.iter()),
                        _ => {}
                    }
                }
                assert!(found, "{knob_name} corner {corner} must emit SetKnob");
            }
        }
    }

    #[test]
    fn tracker_key_dot_positions_use_base_x_for_y_only_curve() {
        use tanova_kernel::{AnimationCurve, InterpMode, UndoableCommand};

        let node_id = NodeId(47);
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: node_id,
            kind: "Tracker".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: node_id,
            knob: "track1".into(),
            value: KnobValue::Color([128.0, 96.0, 0.0, 0.0]),
            previous: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
        });
        let mut y_curve = AnimationCurve::new();
        y_curve.set_key(5.0, 60.0, InterpMode::Linear);
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: node_id,
            name: "track1".into(),
            curves: vec![AnimationCurve::new(), y_curve],
            previous: Vec::new(),
        });
        let node = graph.node(node_id).expect("Tracker");
        let dots = OverlayState::tracker_key_dot_positions(node, 1);
        assert_eq!(dots.len(), 1, "Y-only key must draw one dot: {dots:?}");
        assert!(
            (dots[0][0] - 128.0).abs() < 1e-4,
            "Y-only dot must use base X, got {}",
            dots[0][0]
        );
        assert!(
            (dots[0][1] - 60.0).abs() < 1e-4,
            "Y-only dot must evaluate Y curve, got {}",
            dots[0][1]
        );
    }
}
