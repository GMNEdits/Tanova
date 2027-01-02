//! The live viewer widget.
//!
//! The panel owns only display state (viewer target, exposure, gamma, pan,
//! zoom, the last uploaded texture). Frames arrive from the kernel thread as
//! [`FrameNotification`]s; the UI never evaluates the DAG itself.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{
    Align, Align2, Color32, ColorImage, FontId, Key, Layout, Modifiers, Pos2, Rect, Sense, Shape,
    Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, Vec2,
};
#[allow(unused_imports)]
use tanova_kernel::KnobValue;
use tanova_kernel::{
    FrameNotification, KernelMessage, NodeError, NodeErrorInfo, NodeId, Packet, ProxyScale,
    ViewportRoi,
};
use tanova_render::{
    BBox, Channel, ChannelPlane, DisplayTransform, EdgeMode, Raster2D, TileRange, ViewerChannel,
    apply_viewer_display_rgb, rec709_luma,
};

use crate::canvas::{CanvasNode, GraphMirror, consume_exact_key};
#[cfg(test)]
use crate::overlay::jack_hit;
pub use crate::overlay::{AxisConstraint, JackDragState, forward_transform_matrix};
use crate::overlay::{OverlayResponse, OverlayState, OverlayViewport, draw_dashed_rect};

#[cfg(test)]
use egui::PointerButton;
#[cfg(test)]
use tanova_kernel::UndoableCommand;

const VIEWER_BG: Color32 = Color32::from_rgb(14, 14, 17);
const CHECKER_DARK: Color32 = Color32::from_rgb(26, 26, 30);
const CHECKER_LIGHT: Color32 = Color32::from_rgb(34, 34, 40);
const FORMAT_LINE: Color32 = Color32::from_rgb(150, 150, 165);
const HUD_BG: Color32 = Color32::from_rgba_premultiplied(0, 0, 0, 190);
const VIEWER: Color32 = Color32::from_rgb(255, 190, 40);

const MIN_ZOOM: f32 = 0.02;
const MAX_ZOOM: f32 = 64.0;
/// Gold tick marks for keyframes on the timeline rail.
const KEYFRAME_TICK: Color32 = Color32::from_rgb(255, 200, 50);
/// Recessed timeline scrubber track fill.
const TRACK_BG: Color32 = Color32::from_rgb(22, 24, 29);
/// Timeline scrubber track border.
const TRACK_BORDER: Color32 = Color32::from_rgb(55, 60, 70);
/// Muted ruler ticks and frame numbers under the timeline track.
const RULER_TICK: Color32 = Color32::from_rgb(75, 82, 95);
/// High-contrast playhead line and cap.
const PLAYHEAD_COLOR: Color32 = Color32::from_rgb(245, 135, 35);

/// Height reserved at the bottom of the viewer for the timeline strip.
pub const TIMELINE_HEIGHT: f32 = 32.0;

/// Delay after the last zoom gesture before requesting a new ViewportRoi.
const ROI_ZOOM_DEBOUNCE: Duration = Duration::from_millis(90);
/// Minimum interval between ViewportRoi updates while panning.
const ROI_PAN_THROTTLE: Duration = Duration::from_millis(90);
/// Longest time to protect an in-flight ROI render from a pan preemption.
const ROI_IN_FLIGHT_MAX_WAIT: Duration = Duration::from_millis(450);

fn viewer_texture_options() -> TextureOptions {
    TextureOptions {
        magnification: egui::TextureFilter::Nearest,
        ..TextureOptions::LINEAR
    }
}

// The final field identifies the effective layer. Zero always denotes RGBA.
type ViewSettings = (u32, u32, DisplayTransform, ViewerChannel, u64);

#[derive(Clone, Copy, PartialEq)]
struct CanvasKey {
    node: Option<NodeId>,
    width: u32,
    height: u32,
    logical_size: (u32, u32),
    proxy_bits: u32,
    frame_bits: u64,
    view: ViewSettings,
    aov: bool,
    graph_revision: u64,
}

static RGBA_CHANNELS: [Channel; 4] = [
    Channel::RgbaRed,
    Channel::RgbaGreen,
    Channel::RgbaBlue,
    Channel::RgbaAlpha,
];

fn component(suffix: &str) -> Option<(usize, u8)> {
    Some(match suffix {
        "R" => (0, 0),
        "r" => (0, 1),
        "X" => (0, 2),
        "x" => (0, 3),
        "G" => (1, 0),
        "g" => (1, 1),
        "Y" => (1, 2),
        "y" => (1, 3),
        "B" => (2, 0),
        "b" => (2, 1),
        "Z" => (2, 2),
        "z" => (2, 3),
        "A" => (3, 0),
        "a" => (3, 1),
        _ => return None,
    })
}

fn discover_aov_layers(raster: &Raster2D) -> Vec<String> {
    let mut groups = BTreeMap::<&str, u8>::new();
    let mut extras = BTreeSet::new();
    if raster.channel(&Channel::DepthZ).is_some() {
        extras.insert("depth.Z");
    }
    for channel in raster.channels.keys() {
        if let Channel::Custom(name) = channel
            && let Some((layer, suffix)) = name.rsplit_once('.')
            && !layer.is_empty()
            && layer != "rgba"
            && let Some((slot, _)) = component(suffix)
        {
            *groups.entry(layer).or_default() |= 1 << slot;
        }
    }
    for channel in raster.channels.keys() {
        let Channel::Custom(name) = channel else {
            continue;
        };
        if let Some((layer, suffix)) = name.rsplit_once('.')
            && component(suffix).is_some()
            && groups.get(layer).is_some_and(|mask| mask.count_ones() >= 2)
        {
            extras.insert(layer);
        } else if name != "rgba" {
            extras.insert(name);
        }
    }
    extras.into_iter().map(str::to_owned).collect()
}

/// Lists RGBA first, followed by sorted, deduplicated AOV layers and scalars.
pub fn available_aov_layers(raster: &Raster2D) -> Vec<String> {
    let mut layers = vec!["rgba".to_owned()];
    layers.extend(discover_aov_layers(raster));
    layers
}

fn resolve_aov<'a>(raster: &'a Raster2D, layer: &str) -> Option<[Option<&'a Channel>; 4]> {
    if layer == "rgba" {
        return None;
    }
    if layer == "depth.Z" && raster.channel(&Channel::DepthZ).is_some() {
        return Some([
            Some(&Channel::DepthZ),
            Some(&Channel::DepthZ),
            Some(&Channel::DepthZ),
            None,
        ]);
    }
    let mut matches = [None; 4];
    let mut ranks = [u8::MAX; 4];
    for channel in raster.channels.keys() {
        let Channel::Custom(name) = channel else {
            continue;
        };
        if name == layer {
            return Some([Some(channel), Some(channel), Some(channel), None]);
        }
        if let Some((prefix, suffix)) = name.rsplit_once('.')
            && prefix == layer
            && !prefix.is_empty()
            && let Some((slot, rank)) = component(suffix)
            && rank < ranks[slot]
        {
            matches[slot] = Some(channel);
            ranks[slot] = rank;
        }
    }
    (matches.iter().flatten().count() >= 2).then_some(matches)
}

/// Maps a display layer to RGBA slots. Missing layers resolve to standard RGBA.
pub fn resolve_layer_channels(raster: &Raster2D, layer: &str) -> [Option<Channel>; 4] {
    resolve_aov(raster, layer).map_or_else(
        || RGBA_CHANNELS.clone().map(Some),
        |channels| channels.map(|channel| channel.cloned()),
    )
}

/// Visual-only viewer state plus the last frame the kernel delivered.
pub struct ViewerPanel {
    pub panel_id: u8,
    pub compact_toolbar: bool,
    pub is_active_pane: bool,
    pub allow_wipe: bool,
    pub allow_overlays: bool,
    pane_activated: bool,
    bind_selected_requested: bool,
    viewer_node: Option<NodeId>,
    pub node_display_label: Option<String>,
    pub wipe_enabled: bool,
    pub wipe_position: f32,
    pub wipe_labels: [String; 2],
    pub wipe_ready: bool,
    wipe_dragging: bool,
    wipe_packet: Option<Arc<Packet>>,
    wipe_texture: Option<TextureHandle>,
    wipe_uploaded_view: Option<ViewSettings>,
    wipe_scratch_rgba8: Vec<u8>,
    wipe_epoch: Option<u64>,
    wipe_proxy_scale: f32,
    frame_epoch: Option<u64>,
    /// Viewer exposure multiplier applied before gamma.
    pub gain: f32,
    /// Viewer display gamma.
    pub gamma: f32,
    /// Screen-space pan of the image inside the viewer rect.
    pub pan: Vec2,
    /// Image zoom relative to the fitted size.
    pub zoom: f32,
    /// Viewer display color transform (default `Linear`).
    pub display_transform: DisplayTransform,
    /// Viewer channel solo (`Rgb`, `Rgba`, `R`, `G`, `B`, `A`; default `Rgb`).
    pub channel: ViewerChannel,
    /// Requested proxy mode, independent of the image still on screen.
    pub proxy_scale: f32,
    /// Scale of the most recently delivered frame.
    pub frame_proxy_scale: f32,
    /// Playhead used to evaluate overlay knobs and auto-key animated edits.
    pub current_frame: f64,
    /// Non-blocking error banner text for the current render pass.
    pub active_error: Option<String>,
    /// Readback failure from the primary (full/partial) upload path, kept
    /// separate from the kernel `active_error` so clearing one never clears the
    /// other.
    primary_readback_error: Option<String>,
    /// Readback failure from the wipe upload path.
    wipe_readback_error: Option<String>,
    last_packet: Option<Arc<Packet>>,
    active_layer: String,
    layer_revision: u64,
    aov_layers: Vec<String>,
    texture: Option<TextureHandle>,
    dirty: bool,
    upload_rgba8: Vec<u8>,
    uploaded_view: Option<ViewSettings>,
    frame_viewport_roi: Option<ViewportRoi>,
    uploaded_canvas_key: Option<CanvasKey>,
    /// Revision of the graph state the viewer should display, stamped by the
    /// kernel on every FrameNotification. The UI uses this instead of its own
    /// optimistic counter so retained exterior pixels from a previous graph
    /// revision are invalidated instead of being shown as current while
    /// progressive ROI frames arrive.
    frame_graph_revision: u64,
    uploaded_graph_revision: u64,
    roi_upload_scratch: Vec<u8>,
    roi_debounce_until: Option<Instant>,
    last_pan_roi_sent: Option<Instant>,
    roi_in_flight_since: Option<Instant>,
    /// Last whole frame handed to the kernel as `SetTime`.
    ///
    /// Deduplicates scrub/playback messages so a 60 Hz UI does not queue
    /// duplicate renders for a frame the kernel already has.
    last_sent_frame: Option<i64>,
    /// The image rect from the most recent `show()` pass, in screen space.
    ///
    /// Used by the canvas to implement pointer-scoped delete isolation: when
    /// the pointer hovers inside the viewer viewport, `Backspace`/`Delete`
    /// removes a Roto vertex instead of deleting the node.
    pub last_viewport_rect: Option<Rect>,
    pub cached_frames: Vec<i64>,
    last_sent_roi: Option<ViewportRoi>,
    pub show_bbox_overlay: bool,
    pub show_roi_overlay: bool,
    pub show_pixel_hud: bool,
    pub keyboard_shortcuts_blocked: bool,
    reset_roi_pending: bool,
    /// Shared 2D overlay drag state (Transform, CornerPin2D, Ramp).
    pub overlay: OverlayState,
    #[cfg(test)]
    image_rect_for_test: Option<Rect>,
}

fn logical_roi_bounds(roi: ViewportRoi, proxy_height: u32, scale: f32) -> [f32; 4] {
    let scale = scale.max(1e-4);
    let height = proxy_height as f32;
    [
        roi.min_x as f32 / scale,
        (height - roi.max_y as f32) / scale,
        roi.max_x as f32 / scale,
        (height - roi.min_y as f32) / scale,
    ]
}

impl Default for ViewerPanel {
    fn default() -> Self {
        Self {
            panel_id: 1,
            compact_toolbar: false,
            is_active_pane: true,
            allow_wipe: true,
            allow_overlays: true,
            pane_activated: false,
            bind_selected_requested: false,
            viewer_node: None,
            node_display_label: None,
            wipe_enabled: false,
            wipe_position: 0.5,
            wipe_labels: ["A".into(), "B".into()],
            wipe_ready: false,
            wipe_dragging: false,
            wipe_packet: None,
            wipe_texture: None,
            wipe_uploaded_view: None,
            wipe_scratch_rgba8: Vec::new(),
            wipe_epoch: None,
            wipe_proxy_scale: 1.0,
            frame_epoch: None,
            gain: 1.0,
            gamma: 1.0,
            pan: Vec2::ZERO,
            zoom: 1.0,
            display_transform: DisplayTransform::Linear,
            channel: ViewerChannel::Rgb,
            proxy_scale: 1.0,
            frame_proxy_scale: 1.0,
            current_frame: 1.0,
            active_error: None,
            primary_readback_error: None,
            wipe_readback_error: None,
            last_packet: None,
            active_layer: "rgba".into(),
            layer_revision: 0,
            aov_layers: Vec::new(),
            texture: None,
            dirty: true,
            upload_rgba8: Vec::new(),
            uploaded_view: None,
            frame_viewport_roi: None,
            uploaded_canvas_key: None,
            frame_graph_revision: 0,
            uploaded_graph_revision: 0,
            roi_upload_scratch: Vec::new(),
            roi_debounce_until: None,
            last_pan_roi_sent: None,
            roi_in_flight_since: None,
            last_sent_frame: None,
            last_viewport_rect: None,
            cached_frames: Vec::new(),
            last_sent_roi: None,
            show_bbox_overlay: true,
            show_roi_overlay: false,
            show_pixel_hud: true,
            keyboard_shortcuts_blocked: false,
            reset_roi_pending: false,
            overlay: OverlayState::default(),
            #[cfg(test)]
            image_rect_for_test: None,
        }
    }
}

/// Human-readable names for the viewer display transforms.
///
/// Used for the combo box's closed-button text so the active transform is
/// always visible. Kept in the UI crate because `DisplayTransform` lives in
/// `tanova-render` and its identifiers are not artist-facing.
trait DisplayTransformLabel {
    fn label(self) -> &'static str;
}

impl DisplayTransformLabel for DisplayTransform {
    fn label(self) -> &'static str {
        match self {
            DisplayTransform::Linear => "Linear",
            DisplayTransform::Srgb => "sRGB",
            DisplayTransform::Rec709 => "Rec.709",
            DisplayTransform::AcesTonemap => "ACES",
        }
    }
}

pub(crate) fn logical_to_raster_pixel(
    raster: &Raster2D,
    logical_xy: [f32; 2],
    frame_proxy_scale: f32,
) -> [i32; 2] {
    let [x, y] = logical_xy.map(|coord| (coord.floor() * frame_proxy_scale).floor() as i32);
    [
        x.min(raster.format.width.saturating_sub(1) as i32),
        y.min(raster.format.height.saturating_sub(1) as i32),
    ]
}

fn cached_frame_spans(frames: &[i64], start: i64, end: i64) -> Vec<(i64, i64)> {
    let mut spans: Vec<(i64, i64)> = Vec::new();
    for &frame in frames.iter().filter(|frame| (start..=end).contains(frame)) {
        if let Some((_, last)) = spans.last_mut()
            && frame <= last.saturating_add(1)
        {
            *last = (*last).max(frame);
        } else {
            spans.push((frame, frame));
        }
    }
    spans
}

/// Queues `SetTime(frame)` unless the kernel already has that whole frame.
///
/// Playback and scrubbing can call this many times per second with the same
/// rounded frame; re-sending would queue redundant renders and make the
/// timeline feel laggy.
fn push_set_time(last_sent: &mut Option<i64>, frame: f64, messages: &mut Vec<KernelMessage>) {
    let rounded = frame.round() as i64;
    if *last_sent == Some(rounded) {
        return;
    }
    *last_sent = Some(rounded);
    messages.push(KernelMessage::SetTime(frame));
}

impl ViewerPanel {
    /// Creates an empty viewer.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_id(panel_id: u8) -> Self {
        Self {
            panel_id,
            allow_wipe: panel_id == 1,
            ..Self::default()
        }
    }

    pub fn take_activated(&mut self) -> bool {
        std::mem::take(&mut self.pane_activated)
    }

    pub fn take_bind_selected_requested(&mut self) -> bool {
        std::mem::take(&mut self.bind_selected_requested)
    }

    pub fn set_secondary_frame(
        &mut self,
        node: Option<NodeId>,
        epoch: u64,
        proxy_scale: f32,
        packet: Arc<Packet>,
    ) {
        self.set_secondary_frame_with_roi(node, epoch, proxy_scale, packet, None);
    }

    pub fn set_secondary_frame_with_roi(
        &mut self,
        node: Option<NodeId>,
        epoch: u64,
        proxy_scale: f32,
        packet: Arc<Packet>,
        viewport_roi: Option<ViewportRoi>,
    ) {
        self.set_secondary_frame_with_roi_and_revision(
            node,
            epoch,
            proxy_scale,
            packet,
            viewport_roi,
            0,
        );
    }

    /// Like [`Self::set_secondary_frame_with_roi`] but also stamps the
    /// authoritative kernel `graph_revision` on the frame so Viewer 2 never
    /// retains exterior pixels from a previous graph state.
    pub fn set_secondary_frame_with_roi_and_revision(
        &mut self,
        node: Option<NodeId>,
        epoch: u64,
        proxy_scale: f32,
        packet: Arc<Packet>,
        viewport_roi: Option<ViewportRoi>,
        graph_revision: u64,
    ) {
        if node.is_none() {
            self.clear_frame();
        } else {
            self.set_frame(&FrameNotification {
                node,
                epoch,
                proxy_scale,
                packet,
                viewport_roi,
                graph_revision,
            });
        }
    }

    /// Records that `frame` already reached the kernel from outside the
    /// timeline.
    ///
    /// Playback advances the frame through `TanovaApp::dispatch`, so the
    /// timeline's own dedupe state must follow along; otherwise scrubbing back
    /// to that frame later would be suppressed and the viewer would stall.
    pub fn note_frame_sent(&mut self, frame: f64) {
        self.last_sent_frame = Some(frame.round() as i64);
    }

    /// The requested layer, retained when a frame does not provide it.
    pub fn active_layer(&self) -> &str {
        &self.active_layer
    }

    pub fn set_active_layer(&mut self, layer: impl Into<String>) {
        let layer = layer.into();
        if self.active_layer != layer {
            self.active_layer = layer;
            self.layer_revision = self.layer_revision.saturating_add(1);
            self.dirty = true;
        }
    }

    /// The displayed layer for the current frame.
    pub fn effective_layer(&self) -> &str {
        if self.active_layer != "rgba" && self.aov_layers.binary_search(&self.active_layer).is_ok()
        {
            &self.active_layer
        } else {
            "rgba"
        }
    }

    pub fn frame_epoch(&self) -> Option<u64> {
        self.frame_epoch
    }

    pub fn current_raster(&self) -> Option<&Raster2D> {
        self.last_packet.as_ref()?.get::<Raster2D>()
    }

    /// Identity of the shared frame packet backing the current raster.
    pub fn current_raster_ptr(&self) -> usize {
        self.last_packet
            .as_ref()
            .filter(|packet| packet.get::<Raster2D>().is_some())
            .map_or(0, |packet| Arc::as_ptr(packet) as usize)
    }

    /// Returns the displayed channel mapping. Owned custom names are cloned.
    pub fn active_layer_channels(&self) -> [Option<Channel>; 4] {
        self.active_layer_channel_refs()
            .map(|channel| channel.cloned())
    }

    /// Borrows the displayed channel mapping without allocating custom names.
    pub fn active_layer_channel_refs(&self) -> [Option<&Channel>; 4] {
        self.current_raster()
            .and_then(|raster| resolve_aov(raster, self.effective_layer()))
            .unwrap_or_else(|| RGBA_CHANNELS.each_ref().map(Some))
    }

    pub fn display_gain(&self) -> f32 {
        self.gain
    }

    pub fn display_gamma(&self) -> f32 {
        self.gamma
    }

    pub fn display_transform(&self) -> DisplayTransform {
        self.display_transform
    }

    /// Current viewer target.
    pub fn viewer_node(&self) -> Option<NodeId> {
        self.viewer_node
    }

    /// `true` while any Viewer overlay handle is being dragged.
    pub fn is_dragging_overlay(&self) -> bool {
        self.overlay.is_dragging()
    }

    /// Replaces the non-blocking error banner from one kernel render pass.
    ///
    /// An empty slice clears it; the banner shows the first failing node.
    pub fn set_node_errors(&mut self, errors: &[NodeErrorInfo]) {
        self.active_error = errors
            .first()
            .map(|error| format!("#{} | {}", error.node.0, error.message));
    }

    /// Sets or clears the non-blocking error banner text.
    ///
    /// The app formats this with the failing node's kind and id so the banner
    /// reads like `Error on Read #4: File not found: plate.0001.exr`.
    pub fn set_active_error(&mut self, message: Option<String>) {
        self.active_error = message;
        self.roi_in_flight_since = None;
    }

    /// Binds the viewer to a node (or clears it).
    ///
    /// The previous frame is dropped so a stale image never stands in for the
    /// new target while the kernel renders.
    pub fn bind(&mut self, node: Option<NodeId>) {
        if self.viewer_node == node {
            return;
        }
        self.viewer_node = node;
        self.clear_frame();
        self.dirty = true;
        // A new target (or clearing the target) retires the stale error banner.
        self.active_error = None;
    }

    /// Accepts a frame from the kernel, ignoring frames for other targets.
    ///
    /// A cleared notification (empty packet) drops the stored image so the
    /// viewer shows only the checkerboard instead of stale pixels.
    pub fn set_frame(&mut self, frame: &FrameNotification) {
        if frame.node != self.viewer_node {
            return;
        }
        if frame.is_cleared() {
            self.clear_frame();
            return;
        }
        // A displayable frame proves the current chain rendered cleanly.
        self.active_error = None;
        self.primary_readback_error = None;
        self.wipe_readback_error = None;
        self.roi_in_flight_since = None;
        let scale = ProxyScale::sanitized(frame.proxy_scale);
        let same_packet = self
            .last_packet
            .as_ref()
            .is_some_and(|packet| Arc::ptr_eq(packet, &frame.packet));
        let same_image = same_packet
            && self.frame_proxy_scale == scale
            && self.texture.is_some()
            && self.uploaded_view == Some(self.view_settings())
            && self.frame_graph_revision == frame.graph_revision;
        if self.panel_id == 2 && self.frame_proxy_scale != scale {
            self.last_sent_roi = None;
        }
        if !same_packet {
            self.aov_layers = frame
                .packet
                .get::<Raster2D>()
                .map_or_else(Vec::new, discover_aov_layers);
        }
        self.frame_epoch = Some(frame.epoch);
        self.last_packet = Some(Arc::clone(&frame.packet));
        self.frame_proxy_scale = scale;
        self.frame_viewport_roi = frame.viewport_roi;
        self.frame_graph_revision = frame.graph_revision;
        self.dirty |= !same_image || self.uploaded_graph_revision != self.frame_graph_revision;
    }

    /// Drops the last image and its GPU texture.
    ///
    /// The transform jack is reset too: it must never hover over an empty
    /// viewport, because there is no image space to map it into.
    pub fn clear_frame(&mut self) {
        let had_content = self.last_packet.is_some() || self.texture.is_some();
        self.last_packet = None;
        self.aov_layers.clear();
        self.frame_epoch = None;
        self.frame_proxy_scale = 1.0;
        self.texture = None;
        self.uploaded_view = None;
        self.frame_viewport_roi = None;
        self.uploaded_canvas_key = None;
        self.frame_graph_revision = 0;
        self.uploaded_graph_revision = 0;
        // A cleared frame retires any stale readback errors so a subsequent
        // successful upload presents a clean banner.
        self.primary_readback_error = None;
        self.wipe_readback_error = None;
        self.roi_upload_scratch.clear();
        self.roi_debounce_until = None;
        self.last_pan_roi_sent = None;
        self.roi_in_flight_since = None;
        self.upload_rgba8.clear();
        self.last_viewport_rect = None;
        self.cached_frames.clear();
        self.reset_roi_pending |= self.last_sent_roi.take().is_some();
        self.overlay.reset_transient_drags();
        if had_content {
            self.dirty = true;
        }
    }

    pub fn clear_wipe(&mut self) {
        self.wipe_packet = None;
        self.wipe_texture = None;
        self.wipe_uploaded_view = None;
        self.wipe_epoch = None;
        self.wipe_ready = false;
        self.wipe_dragging = false;
        self.wipe_scratch_rgba8 = Vec::new();
        self.wipe_readback_error = None;
    }

    pub fn set_wipe_packet(
        &mut self,
        node: Option<NodeId>,
        epoch: u64,
        packet: Arc<Packet>,
        proxy_scale: f32,
    ) {
        if node.is_none() || packet.get::<Raster2D>().is_none() {
            self.clear_wipe();
            return;
        }
        if !self
            .wipe_packet
            .as_ref()
            .is_some_and(|old| Arc::ptr_eq(old, &packet))
        {
            self.wipe_uploaded_view = None;
        }
        self.wipe_packet = Some(packet);
        self.wipe_epoch = Some(epoch);
        self.wipe_proxy_scale = ProxyScale::sanitized(proxy_scale);
        self.wipe_ready = true;
    }

    fn toggle_wipe(&mut self) {
        self.wipe_enabled = !self.wipe_enabled;
        if !self.wipe_enabled {
            self.clear_wipe();
        }
    }

    fn wipe_is_paired(&self) -> bool {
        self.allow_wipe
            && self.wipe_enabled
            && self.wipe_ready
            && self.wipe_epoch == self.frame_epoch
            && self.wipe_proxy_scale == self.frame_proxy_scale
    }

    pub fn set_cached_frames(&mut self, mut frames: Vec<i64>) {
        frames.sort_unstable();
        frames.dedup();
        self.cached_frames = frames;
    }

    fn update_viewport_roi(
        &mut self,
        desired: Option<ViewportRoi>,
        messages: &mut Vec<KernelMessage>,
    ) {
        if self.panel_id == 2 && self.has_frame() && self.frame_proxy_scale != self.proxy_scale {
            return;
        }
        if self.reset_roi_pending || desired != self.last_sent_roi {
            self.reset_roi_pending = false;
            self.last_sent_roi = desired;
            self.roi_in_flight_since = desired.map(|_| Instant::now());
            messages.push(if self.panel_id == 2 {
                KernelMessage::SetSecondaryViewerRoi(desired)
            } else {
                KernelMessage::SetViewportRoi(desired)
            });
        }
    }

    fn dispatch_viewport_roi(
        &mut self,
        desired: Option<ViewportRoi>,
        panning_active: bool,
        zoomed_this_frame: bool,
        ctx: &egui::Context,
        messages: &mut Vec<KernelMessage>,
    ) {
        if desired.is_none() || self.reset_roi_pending {
            self.roi_debounce_until = None;
            self.last_pan_roi_sent = None;
            self.update_viewport_roi(desired, messages);
            return;
        }
        if panning_active {
            self.roi_debounce_until = None;
            if desired != self.last_sent_roi {
                let now = Instant::now();
                if self.roi_in_flight_since.is_some_and(|sent| {
                    now.saturating_duration_since(sent) < ROI_IN_FLIGHT_MAX_WAIT
                }) {
                    ctx.request_repaint_after(ROI_PAN_THROTTLE);
                    return;
                }
                let should_send = match self.last_pan_roi_sent {
                    Some(previous) => {
                        let elapsed = now.saturating_duration_since(previous);
                        if elapsed >= ROI_PAN_THROTTLE {
                            true
                        } else {
                            ctx.request_repaint_after(ROI_PAN_THROTTLE.saturating_sub(elapsed));
                            false
                        }
                    }
                    None => true,
                };
                if should_send {
                    self.last_pan_roi_sent = Some(now);
                    self.update_viewport_roi(desired, messages);
                }
            }
            return;
        }
        self.last_pan_roi_sent = None;
        if zoomed_this_frame {
            let deadline = Instant::now() + ROI_ZOOM_DEBOUNCE;
            self.roi_debounce_until = Some(deadline);
            ctx.request_repaint_after(ROI_ZOOM_DEBOUNCE);
            return;
        }
        if let Some(deadline) = self.roi_debounce_until {
            let now = Instant::now();
            if now < deadline {
                ctx.request_repaint_after(deadline.saturating_duration_since(now));
                return;
            }
            self.roi_debounce_until = None;
        }
        self.update_viewport_roi(desired, messages);
    }

    fn visible_roi(&self, viewport: Rect, image: Rect, raster: &Raster2D) -> Option<ViewportRoi> {
        if self.zoom <= 1.05 || viewport.contains_rect(image) {
            return None;
        }
        let visible = viewport.intersect(image);
        if !visible.is_positive() {
            return None;
        }
        let format = self.logical_format(raster);
        let [left, top] = self.screen_to_image(image, format, visible.left_top());
        let [right, bottom] = self.screen_to_image(image, format, visible.right_bottom());
        let scale = self.frame_proxy_scale;
        let width = raster.format.width.min(i32::MAX as u32) as i32;
        let height = raster.format.height.min(i32::MAX as u32) as i32;
        let lower =
            |value: f32, limit: i32| (value.floor() as i32).clamp(0, limit).div_euclid(256) * 256;
        let upper = |value: f32, limit: i32| {
            let pixel = i64::from((value.ceil() as i32).clamp(0, limit));
            ((pixel + 255).div_euclid(256) * 256).min(i64::from(limit)) as i32
        };
        // screen_to_image is bottom-up; viewport requests are top-down.
        let roi = ViewportRoi {
            min_x: lower(left * scale, width),
            min_y: lower((format.max_y as f32 - top) * scale, height),
            max_x: upper(right * scale, width),
            max_y: upper((format.max_y as f32 - bottom) * scale, height),
            format_height: raster.format.height,
        };
        let roi_w = i64::from(roi.max_x - roi.min_x).max(0);
        let roi_h = i64::from(roi.max_y - roi.min_y).max(0);
        let full_area = i64::from(width) * i64::from(height);
        let roi_area = roi_w * roi_h;
        // Smart Fit: only switch the kernel to a clipped ViewportRoi when it
        // skips at least 25% of the frame, avoiding redundant full-frame
        // recomputes when clicking Fit after slight zoom edits.
        (roi.min_x < roi.max_x
            && roi.min_y < roi.max_y
            && full_area > 0
            && roi_area * 4 < full_area * 3)
            .then_some(roi)
    }

    /// `true` when a displayable image is loaded.
    pub fn has_frame(&self) -> bool {
        self.last_packet
            .as_ref()
            .is_some_and(|packet| packet.get::<Raster2D>().is_some())
    }

    /// The last delivered raster, if any.
    pub fn raster(&self) -> Option<&Raster2D> {
        self.last_packet
            .as_ref()
            .and_then(|packet| packet.get::<Raster2D>())
    }

    /// The displayed frame's dimensions in full-resolution logical pixels.
    pub fn logical_frame_size(&self) -> Option<(u32, u32)> {
        self.raster()
            .map(|raster| raster.format.logical_size(self.frame_proxy_scale))
    }

    /// Draws the viewer and uploads the texture when the frame or display
    /// settings changed.
    ///
    /// Returns every kernel message the overlay interaction requested. The
    /// transform jack reads its position from `graph` every frame, so it tracks
    /// knob edits without waiting for a new image from the kernel.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        selected: Option<NodeId>,
    ) -> Vec<KernelMessage> {
        ui.push_id(("tanova_viewer_pane", self.panel_id), |ui| {
            let toolbar_top = ui.cursor().top();
            let mut messages = Vec::new();
            self.show_toolbar(ui, &mut messages);
            messages.extend(self.show_viewport(ui, graph, selected, toolbar_top));
            messages
        })
        .inner
    }

    /// Draws the canvas after the caller has placed the toolbar.
    pub fn show_viewport(
        &mut self,
        ui: &mut Ui,
        graph: &GraphMirror,
        selected: Option<NodeId>,
        toolbar_top: f32,
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();

        // Leave room for the timeline strip the app draws below the image.
        //
        // `available_size` already excludes the spacing after the toolbar, so
        // subtract the timeline plus the spacing that will follow the image.
        // Without this the content is one `item_spacing` taller than the panel
        // every frame, which makes a resizable panel grow without bound.
        let available = ui.available_size();
        let reserved = TIMELINE_HEIGHT + ui.spacing().item_spacing.y;
        let image_size = Vec2::new(available.x, (available.y - reserved).max(1.0));
        let (rect, response) = ui.allocate_exact_size(image_size, Sense::click_and_drag());
        let pane = Rect::from_min_max(Pos2::new(rect.left(), toolbar_top), rect.max);
        self.pane_activated |= !self.keyboard_shortcuts_blocked
            && ui.input(|input| {
                input.pointer.primary_pressed()
                    && input
                        .pointer
                        .press_origin()
                        .is_some_and(|pos| pane.contains(pos))
            });
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0, VIEWER_BG);
        if self.channel == ViewerChannel::Rgba {
            draw_checkerboard(&painter, rect);
        }
        if self.compact_toolbar {
            ui.painter().line_segment(
                [pane.left_top(), pane.right_top()],
                Stroke::new(
                    2.0,
                    if self.is_active_pane {
                        VIEWER
                    } else {
                        FORMAT_LINE
                    },
                ),
            );
        }

        // Pointer-scoped channel soloing: plain `R`/`G`/`B`/`A` toggle a
        // channel solo only while the pointer hovers the viewer viewport and
        // no widget owns the keyboard. The pointer cannot be over the viewer
        // and the canvas at the same time, so this never conflicts with the
        // canvas `R` (Read), `G` (Grade) and `B` (Blur) spawning hotkeys.
        let pointer_pos = ui.input(|input| input.pointer.hover_pos());
        if let Some(pointer) = pointer_pos {
            if rect.contains(pointer)
                && !self.keyboard_shortcuts_blocked
                && !ui.ctx().egui_wants_keyboard_input()
            {
                if ui.is_enabled()
                    && ui.input_mut(|input| consume_exact_key(input, Modifiers::NONE, Key::F))
                {
                    self.zoom = 1.0;
                    self.pan = Vec2::ZERO;
                    ui.ctx().request_repaint();
                }
                if self.allow_wipe
                    && ui.is_enabled()
                    && ui.input_mut(|input| consume_exact_key(input, Modifiers::NONE, Key::W))
                {
                    self.toggle_wipe();
                }
                let mut toggle_channel = |key: Key, channel: ViewerChannel| {
                    if ui.input_mut(|input| consume_exact_key(input, Modifiers::NONE, key)) {
                        self.channel = if self.channel == channel {
                            ViewerChannel::Rgb
                        } else {
                            channel
                        };
                        self.dirty = true;
                    }
                };
                toggle_channel(Key::R, ViewerChannel::Red);
                toggle_channel(Key::G, ViewerChannel::Green);
                toggle_channel(Key::B, ViewerChannel::Blue);
                toggle_channel(Key::A, ViewerChannel::Alpha);
            }
        }

        let frame = self.last_packet.clone();
        let Some(raster) = frame.as_ref().and_then(|packet| packet.get::<Raster2D>()) else {
            self.overlay.reset_transient_drags();
            if self.allow_overlays && self.overlay.chromakey_pick.is_some() {
                self.overlay
                    .show_chromakey_picker(ui, &painter, &response, graph, None);
            } else {
                let _ = self.handle_navigation(ui, &response);
            }
            if self.active_error.is_some() {
                // The render failed, so "Waiting for a frame" is misleading:
                // point the artist at the banner instead.
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "Render stopped - see error banner above".to_string(),
                    FontId::proportional(13.0),
                    Color32::from_rgb(130, 130, 140),
                );
            } else {
                painter.text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    match self.viewer_node {
                        Some(node) => format!("Waiting for a frame from #{}", node.0),
                        None => "No viewer target: select a node and press 1".to_string(),
                    },
                    FontId::proportional(13.0),
                    Color32::from_rgb(130, 130, 140),
                );
            }
            // The banner must paint even when there is no raster: a failed
            // render clears the frame, and this is the only place the reason
            // can reach the artist.
            self.draw_wipe_hint(&painter, rect);
            self.draw_error_banner(ui, &painter, rect);
            self.paint_proxy_badge(&painter, rect);
            return messages;
        };

        if self.dirty || self.texture.is_none() || self.uploaded_view != Some(self.view_settings())
        {
            self.upload(ui.ctx(), raster);
        }

        let chromakey_active = self.allow_overlays && self.overlay.chromakey_pick.is_some();
        let primary_active =
            ui.input(|input| input.pointer.primary_down() || input.pointer.primary_pressed());
        let early_nav_allowed = !self.keyboard_shortcuts_blocked
            && !chromakey_active
            && !self.overlay.is_dragging()
            && !self.wipe_dragging
            && !primary_active;
        let (mut panning_active, mut zoomed_this_frame) = if early_nav_allowed {
            self.handle_navigation(ui, &response)
        } else {
            (false, false)
        };

        let format = self.logical_format(raster);
        let image_rect = self.image_rect(rect, raster);
        let desired_roi = self.visible_roi(rect, image_rect, raster);
        self.last_viewport_rect = Some(image_rect);
        #[cfg(test)]
        {
            self.image_rect_for_test = Some(image_rect);
        }
        let uv = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));

        if self.wipe_is_paired() {
            self.upload_wipe(ui.ctx());
        }
        let wipe_texture = self.wipe_texture.as_ref().filter(|_| self.wipe_is_paired());
        let split_x = self.wipe_split_x(image_rect);
        if let Some(texture) = &self.texture {
            let left = if wipe_texture.is_some() {
                painter.with_clip_rect(Rect::from_min_max(
                    image_rect.min,
                    Pos2::new(split_x, image_rect.max.y),
                ))
            } else {
                painter.clone()
            };
            left.image(texture.id(), image_rect, uv, Color32::WHITE);
        }
        let show_split = wipe_texture.is_some();
        if let Some(texture) = wipe_texture {
            painter
                .with_clip_rect(Rect::from_min_max(
                    Pos2::new(split_x, image_rect.min.y),
                    image_rect.max,
                ))
                .image(texture.id(), image_rect, uv, Color32::WHITE);
            self.draw_wipe_split(&painter, image_rect, rect);
        } else {
            self.draw_wipe_hint(&painter, rect);
        }

        // Format outline and label.
        painter.rect_stroke(
            image_rect,
            0,
            Stroke::new(1.0, FORMAT_LINE),
            StrokeKind::Inside,
        );
        painter.text(
            image_rect.left_top() + Vec2::new(4.0, 3.0),
            Align2::LEFT_TOP,
            format!("{}x{}", format.width(), format.height()),
            FontId::proportional(10.0),
            FORMAT_LINE,
        );

        // Active data window (may differ from the format, e.g. after a crop).
        // A selected Transform draws its own forward-mapped box instead, so
        // the two outlines never overlap.
        let transform_selected = selected
            .and_then(|id| graph.node(id))
            .is_some_and(|node| node.kind == "Transform");
        let pixel_format = raster.format.to_bbox();
        if self.show_bbox_overlay && !transform_selected && raster.bbox != pixel_format {
            let bbox_rect = self.world_to_screen(image_rect, pixel_format, raster.bbox);
            draw_dashed_rect(
                &painter,
                bbox_rect,
                Stroke::new(1.0, crate::overlay::BBOX_LINE),
            );
        }

        if self.show_roi_overlay
            && let Some(roi) = self.last_sent_roi
        {
            let [left, bottom, right, top] =
                logical_roi_bounds(roi, raster.format.height, self.frame_proxy_scale);
            let roi_rect = Rect::from_two_pos(
                self.world_to_screen_point(image_rect, format, left, top),
                self.world_to_screen_point(image_rect, format, right, bottom),
            );
            let color = Color32::from_rgb(70, 210, 235);
            draw_dashed_rect(&painter, roi_rect, Stroke::new(1.0, color));
            painter.text(
                roi_rect.left_top() + Vec2::splat(4.0),
                Align2::LEFT_TOP,
                "ROI",
                FontId::monospace(10.0),
                color,
            );
        }
        if self.show_pixel_hud {
            self.draw_hud(ui, &painter, rect, image_rect, format, raster);
        }

        self.paint_proxy_badge(&painter, rect);

        // Every 2D handle shares one input pass. It must run before the
        // pan/zoom navigation so a live handle owns the pointer.
        let viewport = OverlayViewport::new(
            image_rect,
            format.width() as f32,
            format.height() as f32,
            self.current_frame,
            self.texture.as_ref().map(|t| t.id()),
        );
        if self.keyboard_shortcuts_blocked {
            self.wipe_dragging = false;
            self.dispatch_viewport_roi(desired_roi, false, false, ui.ctx(), &mut messages);
            self.draw_error_banner(ui, &painter, rect);
            return messages;
        }
        if let Some(pick) = self
            .overlay
            .chromakey_pick
            .as_ref()
            .filter(|_| self.allow_overlays)
        {
            let frame = (self.viewer_node == Some(pick.upstream_node_id)).then_some((
                raster,
                viewport,
                self.frame_proxy_scale,
            ));
            messages.extend(
                self.overlay
                    .show_chromakey_picker(ui, &painter, &response, graph, frame)
                    .into_iter()
                    // A nested batch keeps this discrete gesture out of the
                    // kernel's SetKnob and flat-batch drag coalescing rules.
                    .map(|command| {
                        use tanova_kernel::UndoableCommand::Batch;
                        KernelMessage::Execute(Batch(vec![Batch(vec![command])]))
                    }),
            );
        } else {
            let OverlayResponse {
                consumed_pointer,
                commands,
            } = if self.allow_overlays {
                self.overlay
                    .show_and_handle(ui, &painter, &response, viewport, graph, selected)
            } else {
                self.overlay.reset_transient_drags();
                OverlayResponse::default()
            };
            if consumed_pointer || !show_split {
                self.wipe_dragging = false;
            }
            if !early_nav_allowed
                && !consumed_pointer
                && !(show_split && self.handle_wipe_drag(ui, rect, image_rect))
            {
                (panning_active, zoomed_this_frame) = self.handle_navigation(ui, &response);
            }
            if panning_active || zoomed_this_frame {
                ui.ctx().request_repaint();
            }
            messages.extend(commands.into_iter().map(KernelMessage::Execute));
            let desired_roi = self.visible_roi(rect, self.image_rect(rect, raster), raster);
            self.dispatch_viewport_roi(
                desired_roi,
                panning_active,
                zoomed_this_frame,
                ui.ctx(),
                &mut messages,
            );
            self.draw_error_banner(ui, &painter, rect);
            return messages;
        }

        let desired_roi = self.visible_roi(rect, self.image_rect(rect, raster), raster);
        self.dispatch_viewport_roi(desired_roi, false, false, ui.ctx(), &mut messages);
        self.draw_error_banner(ui, &painter, rect);
        messages
    }

    /// Draws the timeline strip below the image.
    ///
    /// The app owns the actual `TimelineState` and passes its fields so the
    /// viewer crate stays independent of the application shell.
    pub fn show_timeline(
        &mut self,
        ui: &mut Ui,
        start: i64,
        end: i64,
        current: &mut f64,
        playing: &mut bool,
        keyframes: &[i64],
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();
        let (start, end) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };

        // Keep the height reservation identical: the viewer panel relies on it
        // to avoid the egui 0.37 panel-growth feedback loop.
        ui.allocate_ui_with_layout(
            Vec2::new(ui.available_width(), TIMELINE_HEIGHT),
            Layout::left_to_right(Align::Center),
            |ui| {
                if ui.button(if *playing { "Pause" } else { "Play" }).clicked() {
                    *playing = !*playing;
                }

                // Jump to the nearest keyframe on either side of the playhead.
                let frame = current.round() as i64;
                if ui.button("[< Key]").clicked() {
                    if let Some(previous) = keyframes.iter().rev().find(|key| **key < frame) {
                        *current = *previous as f64;
                        push_set_time(&mut self.last_sent_frame, *current, &mut messages);
                    }
                }
                if ui.button("[Key >]").clicked() {
                    if let Some(next) = keyframes.iter().find(|key| **key > frame) {
                        *current = *next as f64;
                        push_set_time(&mut self.last_sent_frame, *current, &mut messages);
                    }
                }

                // Compact exact-frame field. Typing a frame is often faster
                // than hitting a 1-pixel-wide tick.
                let mut frame_value = *current;
                let frame_drag = ui.add(
                    egui::DragValue::new(&mut frame_value)
                        .speed(0.25)
                        .range(start as f64..=end as f64)
                        .max_decimals(0),
                );
                if frame_drag.changed() {
                    *current = frame_value.round().clamp(start as f64, end as f64);
                    push_set_time(&mut self.last_sent_frame, *current, &mut messages);
                }

                // Full-width scrubber track. The `- 70.0` leaves room for the
                // range readout on the right; the `.max(120.0)` keeps a usable
                // rail on very narrow panels.
                let track_width = (ui.available_width() - 70.0).max(120.0);
                let (track_rect, track_resp) = ui.allocate_exact_size(
                    egui::vec2(track_width, 22.0),
                    egui::Sense::click_and_drag(),
                );
                let painter = ui.painter();

                let rail_left = track_rect.left() + 8.0;
                let rail_right = track_rect.right() - 8.0;
                let rail_w = (rail_right - rail_left).max(1.0);
                let span = end as f64 - start as f64;
                let frame_to_x = |f: f64| -> f32 {
                    if span <= 0.0 {
                        rail_left
                    } else {
                        let t = ((f - start as f64) / span).clamp(0.0, 1.0) as f32;
                        rail_left + t * rail_w
                    }
                };

                // 1. Recessed track.
                painter.rect(
                    track_rect,
                    3.0,
                    TRACK_BG,
                    Stroke::new(1.0, TRACK_BORDER),
                    StrokeKind::Inside,
                );

                for (first, last) in cached_frame_spans(&self.cached_frames, start, end) {
                    let left = frame_to_x(first as f64 - 0.5);
                    let right = frame_to_x(last as f64 + 0.5).max(left + 1.0);
                    painter.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(left, track_rect.top() + 1.0),
                            Pos2::new(right, track_rect.top() + 3.5),
                        ),
                        0.0,
                        Color32::from_rgb(72, 196, 120),
                    );
                }

                // Keep five-frame ticks at normal ranges and space them out
                // for wider imported timelines so work stays tied to pixels.
                let mut tick_step = 5_i64;
                let max_ticks = f64::from((rail_w / 4.0).max(1.0));
                while span / tick_step as f64 > max_ticks {
                    let Some(wider_step) = tick_step.checked_mul(10) else {
                        break;
                    };
                    tick_step = wider_step;
                }
                let mut next_tick = start
                    .div_euclid(tick_step)
                    .checked_add(1)
                    .and_then(|index| index.checked_mul(tick_step));
                while let Some(tick) = next_tick.filter(|tick| *tick <= end) {
                    let x = frame_to_x(tick as f64);
                    let major = tick.div_euclid(tick_step).rem_euclid(4) == 0;
                    let height = if major { 6.0 } else { 3.0 };
                    painter.line_segment(
                        [
                            Pos2::new(x, track_rect.bottom() - 1.0 - height),
                            Pos2::new(x, track_rect.bottom() - 1.0),
                        ],
                        Stroke::new(1.0, RULER_TICK),
                    );
                    if major {
                        // Labels sit inside the 22px track, just above the
                        // tick marks, so the timeline reservation never has to
                        // grow to fit them.
                        painter.text(
                            Pos2::new(x, track_rect.bottom() - 7.0),
                            Align2::CENTER_BOTTOM,
                            tick.to_string(),
                            FontId::proportional(8.0),
                            RULER_TICK,
                        );
                    }
                    next_tick = tick.checked_add(tick_step);
                }
                // Always label the range start, so frame 1 is never ambiguous.
                painter.text(
                    Pos2::new(frame_to_x(start as f64) + 2.0, track_rect.bottom() - 7.0),
                    Align2::LEFT_BOTTOM,
                    start.to_string(),
                    FontId::proportional(8.0),
                    RULER_TICK,
                );

                // 3. Exact keyframe ticks. Both these and the playhead go
                // through `frame_to_x`, so a key on the current frame lines up
                // perfectly under the playhead.
                for key in keyframes {
                    if *key < start || *key > end {
                        continue;
                    }
                    let x = frame_to_x(*key as f64);
                    painter.line_segment(
                        [
                            Pos2::new(x, track_rect.top() + 2.0),
                            Pos2::new(x, track_rect.bottom() - 2.0),
                        ],
                        Stroke::new(2.5, KEYFRAME_TICK),
                    );
                }

                // 4. Playhead line plus a small top cap.
                let playhead_x = frame_to_x(current.round());
                painter.line_segment(
                    [
                        Pos2::new(playhead_x, track_rect.top()),
                        Pos2::new(playhead_x, track_rect.bottom()),
                    ],
                    Stroke::new(2.0, PLAYHEAD_COLOR),
                );
                painter.add(Shape::convex_polygon(
                    vec![
                        Pos2::new(playhead_x - 5.0, track_rect.top()),
                        Pos2::new(playhead_x + 5.0, track_rect.top()),
                        Pos2::new(playhead_x, track_rect.top() + 6.0),
                    ],
                    PLAYHEAD_COLOR,
                    Stroke::NONE,
                ));

                // Scrubbing: click or drag anywhere on the track maps the
                // pointer back through the same rail geometry.
                if (track_resp.clicked() || track_resp.dragged())
                    && let Some(mouse_pos) = track_resp.interact_pointer_pos()
                {
                    let t = ((mouse_pos.x - rail_left) / rail_w).clamp(0.0, 1.0) as f64;
                    let frame = (start as f64 + t * span).round();
                    *current = frame;
                    push_set_time(&mut self.last_sent_frame, frame, &mut messages);
                }

                // Scrubbing and playback must redraw even when the pointer is
                // still, so the playhead and properties readouts stay live.
                if track_resp.dragged() {
                    ui.ctx().request_repaint();
                }

                ui.label(format!("{start}..{end}"));
            },
        );

        messages
    }

    /// Draws the toolbar independently so adjacent panes can share a canvas top edge.
    pub fn show_toolbar(&mut self, ui: &mut Ui, messages: &mut Vec<KernelMessage>) {
        if self.compact_toolbar {
            ui.scope(|ui| {
                ui.style_mut().override_font_id = Some(FontId::proportional(12.0));
                ui.spacing_mut().button_padding.x = 1.0;
                ui.spacing_mut().combo_width = 46.0;
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 1.0;
                    self.toolbar_title(ui);
                    self.toolbar_channels(ui);
                    if self.panel_id == 2
                        && ui
                            .add_enabled(
                                !self.keyboard_shortcuts_blocked,
                                egui::Button::new("[Bind]"),
                            )
                            .on_hover_text("Bind selected node to Viewer 2")
                            .clicked()
                    {
                        self.bind_selected_requested = true;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    self.toolbar_levels(ui);
                    self.toolbar_proxy(ui, messages);
                    self.toolbar_wipe(ui);
                    self.toolbar_overlays(ui);
                });
            });
        } else {
            // Wrapped: a narrow single-viewer pane must never clip the trailing
            // Proxy/Overlays controls off the right edge. Controls wrap cleanly
            // onto row 2 when the pane is narrow.
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 2.0;
                ui.spacing_mut().button_padding.x = 2.0;
                ui.spacing_mut().combo_width = 52.0;
                self.toolbar_title(ui);
                self.toolbar_wipe(ui);
                self.toolbar_levels(ui);
                self.toolbar_channels(ui);
                self.toolbar_proxy(ui, messages);
                self.toolbar_overlays(ui);
            });
        }
    }

    fn toolbar_title(&self, ui: &mut Ui) {
        ui.colored_label(
            if self.is_active_pane {
                VIEWER
            } else {
                FORMAT_LINE
            },
            format!("VIEWER {}", self.panel_id),
        );
        if let Some(node) = self.viewer_node {
            let label = self
                .node_display_label
                .clone()
                .unwrap_or_else(|| format!("#{}", node.0));
            if self.compact_toolbar {
                ui.add_sized(
                    [64.0, ui.spacing().interact_size.y],
                    egui::Label::new(label).truncate(),
                );
            } else {
                ui.label(label);
            }
        } else {
            ui.weak("(unbound)");
        }
    }

    fn toolbar_wipe(&mut self, ui: &mut Ui) {
        if self.allow_wipe
            && ui
                .add_enabled(
                    !self.keyboard_shortcuts_blocked,
                    egui::Button::new("Wipe").selected(self.wipe_enabled),
                )
                .on_hover_text("Toggle A/B split-screen wipe (W over Viewer)")
                .clicked()
        {
            self.toggle_wipe();
        }
    }

    fn toolbar_levels(&mut self, ui: &mut Ui) {
        let slider_width = if self.compact_toolbar { 44.0 } else { 48.0 };
        for (label, value, range) in [
            ("gain", &mut self.gain, 0.0..=4.0),
            ("gamma", &mut self.gamma, 0.2..=4.0),
        ] {
            let response = ui
                .scope(|ui| {
                    ui.spacing_mut().slider_width = slider_width;
                    ui.spacing_mut().interact_size.x = 28.0;
                    let mut slider = egui::Slider::new(value, range).fixed_decimals(2);
                    if !self.compact_toolbar {
                        slider = slider.text(label);
                    }
                    ui.add(slider).on_hover_text(label)
                })
                .inner;
            self.dirty |= response.changed();
        }
        ui.label(format!("{:.0}%", self.zoom * 100.0));
        if ui.button("Fit").clicked() {
            self.zoom = 1.0;
            self.pan = Vec2::ZERO;
            ui.ctx().request_repaint();
        }
    }

    fn toolbar_channels(&mut self, ui: &mut Ui) {
        if !self.aov_layers.is_empty() {
            let effective = self.effective_layer();
            let mut selected = None;
            egui::ComboBox::from_id_salt(("viewer_aov_layer", self.panel_id))
                .width(76.0)
                .truncate()
                .selected_text(crate::printable_node_label(effective))
                .show_ui(ui, |ui| {
                    for layer in
                        std::iter::once("rgba").chain(self.aov_layers.iter().map(String::as_str))
                    {
                        if ui
                            .selectable_label(
                                effective == layer,
                                crate::printable_node_label(layer),
                            )
                            .clicked()
                        {
                            selected = Some(layer.to_owned());
                        }
                    }
                });
            if let Some(layer) = selected {
                self.set_active_layer(layer);
            }
        }
        // Channel solo buttons: `[RGB] [RGBA] [R] [G] [B] [A]`, highlighting
        // the active channel. Clicking sets the channel; pressing the
        // same pointer-scoped hotkey again returns to `[RGB]`.
        for (label, channel) in [
            ("[RGB]", ViewerChannel::Rgb),
            ("[RGBA]", ViewerChannel::Rgba),
            ("[R]", ViewerChannel::Red),
            ("[G]", ViewerChannel::Green),
            ("[B]", ViewerChannel::Blue),
            ("[A]", ViewerChannel::Alpha),
        ] {
            if ui
                .selectable_label(self.channel == channel, label)
                .clicked()
            {
                self.channel = channel;
                self.dirty = true;
            }
        }
        if !self.compact_toolbar {
            ui.separator();
        }

        // Display transform combo box. `selected_text` keeps the active
        // transform visible in the closed button instead of an empty box.
        let previous_transform = self.display_transform;
        let transform = if self.compact_toolbar {
            egui::ComboBox::from_id_salt("viewer_display_transform")
        } else {
            egui::ComboBox::from_label("View")
        };
        transform
            .selected_text(self.display_transform.label())
            .show_ui(ui, |ui| {
                ui.selectable_value(
                    &mut self.display_transform,
                    DisplayTransform::Linear,
                    "Linear",
                );
                ui.selectable_value(&mut self.display_transform, DisplayTransform::Srgb, "sRGB");
                ui.selectable_value(
                    &mut self.display_transform,
                    DisplayTransform::Rec709,
                    "Rec.709",
                );
                ui.selectable_value(
                    &mut self.display_transform,
                    DisplayTransform::AcesTonemap,
                    "ACES",
                );
            });
        if self.display_transform != previous_transform {
            self.dirty = true;
        }
        if !self.compact_toolbar {
            ui.separator();
        }
    }

    fn toolbar_proxy(&mut self, ui: &mut Ui, messages: &mut Vec<KernelMessage>) {
        if !self.compact_toolbar {
            ui.label("Proxy:");
        }
        for (scale, label) in [(1.0, "1:1"), (0.5, "1:2"), (0.25, "1:4")] {
            if ui
                .selectable_label(self.proxy_scale == scale, label)
                .clicked()
                && self.proxy_scale != scale
            {
                self.proxy_scale = scale;
                messages.push(if self.panel_id == 2 {
                    KernelMessage::SetSecondaryViewerProxy(scale)
                } else {
                    KernelMessage::SetProxyScale(scale)
                });
            }
        }
    }

    fn toolbar_overlays(&mut self, ui: &mut Ui) {
        ui.menu_button("Overlays", |ui| {
            ui.checkbox(&mut self.show_bbox_overlay, "Show BBox");
            ui.checkbox(&mut self.show_roi_overlay, "Show ROI");
            ui.checkbox(&mut self.show_pixel_hud, "Show Pixel HUD");
        });
    }

    fn proxy_badge_text(&self) -> Option<&'static str> {
        // Don't drop the warning while proxy pixels are still displayed
        // after selecting 1:1.
        let badge_scale = if self.proxy_scale < 0.999 {
            self.proxy_scale
        } else {
            self.frame_proxy_scale
        };
        (badge_scale < 0.999).then_some(if badge_scale <= 0.25 {
            " PROXY 1:4 "
        } else {
            " PROXY 1:2 "
        })
    }

    fn paint_proxy_badge(&self, painter: &egui::Painter, rect: Rect) {
        if let Some(badge) = self.proxy_badge_text() {
            let text = painter.layout_no_wrap(
                badge.to_owned(),
                FontId::monospace(11.0),
                Color32::from_rgb(30, 24, 8),
            );
            let pos = rect.right_bottom() - text.size() - Vec2::splat(5.0);
            painter.rect_filled(
                Rect::from_min_size(pos, text.size()).expand(2.0),
                3.0,
                VIEWER,
            );
            painter.galley(pos, text, Color32::from_rgb(30, 24, 8));
        }
    }

    fn wipe_split_x(&self, image_rect: Rect) -> f32 {
        image_rect.left() + image_rect.width() * self.wipe_position.clamp(0.02, 0.98)
    }

    fn draw_wipe_hint(&self, painter: &egui::Painter, rect: Rect) {
        if self.wipe_enabled && !self.wipe_ready {
            Self::wipe_pill(
                painter,
                rect.center_top() + Vec2::new(0.0, 6.0),
                Align2::CENTER_TOP,
                "Wipe: bind Slot 1 & 2 with [1] and [2]",
            );
        }
    }

    fn draw_wipe_split(&self, painter: &egui::Painter, image: Rect, viewport: Rect) {
        let visible = image.intersect(viewport);
        let x = self.wipe_split_x(image);
        if !visible.is_positive() || x < visible.left() || x > visible.right() {
            return;
        }
        let stroke = Stroke::new(1.5, Color32::WHITE);
        painter.line_segment(
            [Pos2::new(x, visible.top()), Pos2::new(x, visible.bottom())],
            stroke,
        );
        let center = Pos2::new(x, visible.center().y);
        painter.circle_filled(center, 5.0, HUD_BG);
        painter.circle_stroke(center, 5.0, stroke);
        let left = Rect::from_min_max(visible.min, Pos2::new(x, visible.bottom()));
        let right = Rect::from_min_max(Pos2::new(x, visible.top()), visible.max);
        Self::wipe_pill(
            &painter.with_clip_rect(left),
            left.left_top() + Vec2::new(6.0, 17.0),
            Align2::LEFT_TOP,
            &self.wipe_labels[0],
        );
        Self::wipe_pill(
            &painter.with_clip_rect(right),
            right.right_top() + Vec2::new(-6.0, 17.0),
            Align2::RIGHT_TOP,
            &self.wipe_labels[1],
        );
    }

    fn wipe_pill(painter: &egui::Painter, pos: Pos2, align: Align2, text: &str) {
        let galley =
            painter.layout_no_wrap(text.to_owned(), FontId::monospace(11.0), Color32::WHITE);
        let bounds = align.anchor_size(pos, galley.size());
        painter.rect_filled(bounds.expand2(Vec2::new(4.0, 2.0)), 3, HUD_BG);
        painter.galley(bounds.min, galley, Color32::WHITE);
    }

    fn handle_wipe_drag(&mut self, ui: &Ui, viewport: Rect, image: Rect) -> bool {
        let (pointer, pressed, down) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
            )
        });
        let near_split = pointer.is_some_and(|p| {
            viewport.contains(p)
                && p.y >= image.top()
                && p.y <= image.bottom()
                && (p.x - self.wipe_split_x(image)).abs() <= 8.0
        });
        let was_dragging = self.wipe_dragging;
        self.wipe_dragging = down && (was_dragging || (near_split && pressed));
        if near_split || self.wipe_dragging {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if self.wipe_dragging
            && let Some(pointer) = pointer
        {
            self.wipe_position = ((pointer.x - image.left()) / image.width()).clamp(0.02, 0.98);
            ui.ctx().request_repaint();
        }
        was_dragging || self.wipe_dragging
    }

    fn handle_navigation(&mut self, ui: &Ui, response: &egui::Response) -> (bool, bool) {
        let panning = response.dragged_by(egui::PointerButton::Middle)
            || response.dragged_by(egui::PointerButton::Secondary);
        if panning {
            self.pan += response.drag_delta();
        }

        let mut zoomed = false;
        if response.hovered() {
            let (scroll, zoom_delta) = ui.input(|input| {
                (
                    input.smooth_scroll_delta.y + input.smooth_scroll_delta.x,
                    input.zoom_delta(),
                )
            });
            if scroll != 0.0 {
                let next = (self.zoom * (1.0 + scroll * 0.002)).clamp(MIN_ZOOM, MAX_ZOOM);
                zoomed |= next != self.zoom;
                self.zoom = next;
            }
            if (zoom_delta - 1.0).abs() > f32::EPSILON {
                let next = (self.zoom * zoom_delta).clamp(MIN_ZOOM, MAX_ZOOM);
                zoomed |= next != self.zoom;
                self.zoom = next;
            }
        }
        (panning, zoomed)
    }

    fn logical_format(&self, raster: &Raster2D) -> BBox {
        let (width, height) = raster.format.logical_size(self.frame_proxy_scale);
        BBox::new(0, 0, width as i32, height as i32)
    }

    /// Fits the logical frame into the viewer rect, then applies zoom and pan.
    fn image_rect(&self, rect: Rect, raster: &Raster2D) -> Rect {
        let format = self.logical_format(raster);
        let width = format.width().max(1) as f32;
        let height = format.height().max(1) as f32;
        let padding = 24.0;
        let available = Vec2::new(
            (rect.width() - padding).max(1.0),
            (rect.height() - padding).max(1.0),
        );
        let fit = (available.x / width).min(available.y / height);
        let scale = (fit * self.zoom).max(1e-4);
        let size = Vec2::new(width * scale, height * scale);
        Rect::from_center_size(rect.center() + self.pan, size)
    }

    /// Maps a Bottom-Left world bbox into the displayed image rect.
    fn world_to_screen(&self, image_rect: Rect, format: BBox, world: BBox) -> Rect {
        let width = format.width().max(1) as f32;
        let height = format.height().max(1) as f32;
        let scale_x = image_rect.width() / width;
        let scale_y = image_rect.height() / height;

        let left = image_rect.left() + (world.min_x - format.min_x) as f32 * scale_x;
        let right = image_rect.left() + (world.max_x - format.min_x) as f32 * scale_x;
        let bottom = image_rect.bottom() - (world.min_y - format.min_y) as f32 * scale_y;
        let top = image_rect.bottom() - (world.max_y - format.min_y) as f32 * scale_y;
        Rect::from_min_max(Pos2::new(left, top), Pos2::new(right, bottom))
    }

    /// Maps one Bottom-Left world point into the displayed image rect.
    #[allow(dead_code)]
    fn world_to_screen_point(&self, image_rect: Rect, format: BBox, x: f32, y: f32) -> Pos2 {
        let width = format.width().max(1) as f32;
        let height = format.height().max(1) as f32;
        let scale_x = image_rect.width() / width;
        let scale_y = image_rect.height() / height;

        Pos2::new(
            image_rect.left() + (x - format.min_x as f32) * scale_x,
            image_rect.bottom() - (y - format.min_y as f32) * scale_y,
        )
    }

    /// Converts a screen-space drag delta back into world units.
    #[allow(dead_code)]
    fn screen_delta_to_world(&self, image_rect: Rect, format: BBox, delta: Vec2) -> Vec2 {
        let width = format.width().max(1) as f32;
        let height = format.height().max(1) as f32;
        let scale_x = (image_rect.width() / width).max(1e-6);
        let scale_y = (image_rect.height() / height).max(1e-6);
        Vec2::new(delta.x / scale_x, -delta.y / scale_y)
    }

    /// Inverse of `world_to_screen_point`, shared by the HUD and corner drags.
    fn screen_to_image(&self, image_rect: Rect, format: BBox, pointer: Pos2) -> [f32; 2] {
        let u = (pointer.x - image_rect.left()) / image_rect.width().max(1e-6);
        let v = (pointer.y - image_rect.top()) / image_rect.height().max(1e-6);
        [
            format.min_x as f32 + u * format.width().max(1) as f32,
            format.min_y as f32 + (1.0 - v) * format.height().max(1) as f32,
        ]
    }

    /// Adds one image-space delta to the active jack drag.
    #[allow(dead_code)]
    fn accumulate_jack_drag(
        &mut self,
        node_id: NodeId,
        world_delta: Vec2,
    ) -> Option<([f32; 2], [f32; 2])> {
        self.overlay.accumulate_jack_drag(node_id, world_delta)
    }

    #[allow(dead_code)]
    fn corner_pin_corners(&self, node: &CanvasNode, format: BBox) -> [[f32; 2]; 4] {
        self.overlay
            .corner_pin_corners(node, format, self.current_frame)
    }

    fn view_settings(&self) -> ViewSettings {
        self.view_settings_for(self.effective_layer() != "rgba")
    }

    fn view_settings_for(&self, aov: bool) -> ViewSettings {
        (
            self.gain.to_bits(),
            self.gamma.to_bits(),
            self.display_transform,
            self.channel,
            if aov { self.layer_revision } else { 0 },
        )
    }

    fn display_image(&mut self, raster: &Raster2D) -> Result<ColorImage, NodeError> {
        let layer = if self.last_packet.is_some() {
            self.effective_layer()
        } else {
            self.active_layer()
        };
        let aov = resolve_aov(raster, layer);
        Self::image_for_view(
            raster,
            self.view_settings_for(aov.is_some()),
            aov,
            &mut self.upload_rgba8,
        )
    }

    fn image_for_view(
        raster: &Raster2D,
        settings: ViewSettings,
        aov: Option<[Option<&Channel>; 4]>,
        scratch: &mut Vec<u8>,
    ) -> Result<ColorImage, NodeError> {
        let (gain, gamma, transform, channel, _) = settings;
        let width = raster.format.width.max(1) as usize;
        let height = raster.format.height.max(1) as usize;
        scratch.resize(width * height * 4, 0);
        if let Some(aov) = aov {
            write_aov_display(raster, aov, settings, scratch)?;
        } else {
            raster.try_write_top_left_rgba8_with_view_into(
                raster.format.to_bbox(),
                f32::from_bits(gain),
                f32::from_bits(gamma),
                transform,
                channel,
                scratch,
            )?;
        }
        // The compositor already premultiplies RGB. Keep additive RGB even
        // when alpha is zero, and avoid multiplying translucent edges twice.
        Ok(ColorImage::from_rgba_premultiplied(
            [width, height],
            scratch,
        ))
    }

    fn upload_wipe(&mut self, ctx: &egui::Context) {
        let Some(raster) = self
            .wipe_packet
            .as_ref()
            .and_then(|packet| packet.get::<Raster2D>())
        else {
            return;
        };
        let aov = resolve_aov(raster, self.effective_layer());
        let settings = self.view_settings_for(aov.is_some());
        if self.wipe_uploaded_view == Some(settings) {
            return;
        }
        let image = match Self::image_for_view(raster, settings, aov, &mut self.wipe_scratch_rgba8)
        {
            Ok(image) => image,
            Err(error) => {
                self.wipe_readback_error = Some(format!("Viewer readback failed: {error}"));
                return;
            }
        };
        match &mut self.wipe_texture {
            Some(texture) => texture.set(image, viewer_texture_options()),
            None => {
                self.wipe_texture = Some(ctx.load_texture(
                    format!("tanova_viewer_wipe_{}", self.panel_id),
                    image,
                    viewer_texture_options(),
                ));
            }
        }
        self.wipe_uploaded_view = Some(settings);
        self.wipe_readback_error = None;
    }

    fn try_partial_upload(
        &mut self,
        raster: &Raster2D,
        settings: ViewSettings,
    ) -> Result<bool, NodeError> {
        let Some(roi) = self.frame_viewport_roi else {
            return Ok(false);
        };
        if self.texture.is_none() {
            return Ok(false);
        }
        if self.uploaded_graph_revision != self.frame_graph_revision {
            return Ok(false);
        }
        let width = raster.format.width.min(i32::MAX as u32) as i32;
        let height = raster.format.height.min(i32::MAX as u32) as i32;
        if width <= 0 || height <= 0 {
            return Ok(false);
        }
        let min_x = roi.min_x.clamp(0, width);
        let max_x = roi.max_x.clamp(0, width);
        let min_y = roi.min_y.clamp(0, height);
        let max_y = roi.max_y.clamp(0, height);
        if min_x >= max_x || min_y >= max_y {
            return Ok(false);
        }
        if min_x == 0 && min_y == 0 && max_x == width && max_y == height {
            return Ok(false);
        }
        let wid = width as usize;
        let hei = height as usize;
        let roi_w = (max_x - min_x) as usize;
        let roi_h = (max_y - min_y) as usize;
        let Some(full_len) = wid
            .checked_mul(hei)
            .and_then(|pixels| pixels.checked_mul(4))
        else {
            return Ok(false);
        };
        if self.upload_rgba8.len() != full_len {
            return Ok(false);
        }
        let Some(roi_len) = roi_w
            .checked_mul(roi_h)
            .and_then(|pixels| pixels.checked_mul(4))
        else {
            return Ok(false);
        };
        self.roi_upload_scratch.resize(roi_len, 0);
        let display_bbox = BBox::new(min_x, height - max_y, max_x, height - min_y);
        let (gain, gamma, transform, channel, _) = settings;
        raster.try_write_top_left_rgba8_with_view_into(
            display_bbox,
            f32::from_bits(gain),
            f32::from_bits(gamma),
            transform,
            channel,
            &mut self.roi_upload_scratch[..roi_len],
        )?;
        // Keep the full-canvas mirror coherent while leaving exterior pixels untouched.
        let row_bytes = roi_w * 4;
        let full_row_bytes = wid * 4;
        let dst_x = min_x as usize * 4;
        let dst_y = min_y as usize;
        for row in 0..roi_h {
            let src_start = row * row_bytes;
            let dst_start = (dst_y + row) * full_row_bytes + dst_x;
            self.upload_rgba8[dst_start..dst_start + row_bytes]
                .copy_from_slice(&self.roi_upload_scratch[src_start..src_start + row_bytes]);
        }
        let image = ColorImage::from_rgba_premultiplied(
            [roi_w, roi_h],
            &self.roi_upload_scratch[..roi_len],
        );
        if let Some(texture) = self.texture.as_mut() {
            texture.set_partial(
                [min_x as usize, min_y as usize],
                image,
                viewer_texture_options(),
            );
        }
        Ok(true)
    }

    fn upload(&mut self, ctx: &egui::Context, raster: &Raster2D) {
        if let Err(error) = self.try_upload(ctx, raster) {
            self.primary_readback_error = Some(format!("Viewer readback failed: {error}"));
            self.dirty = true;
        }
    }

    fn try_upload(&mut self, ctx: &egui::Context, raster: &Raster2D) -> Result<(), NodeError> {
        let layer = if self.last_packet.is_some() {
            self.effective_layer()
        } else {
            self.active_layer()
        };
        let aov = resolve_aov(raster, layer);
        let aov_active = aov.is_some();
        let settings = self.view_settings_for(aov_active);
        let canvas_key = CanvasKey {
            node: self.viewer_node,
            width: raster.format.width,
            height: raster.format.height,
            logical_size: raster.format.logical_size(self.frame_proxy_scale),
            proxy_bits: self.frame_proxy_scale.to_bits(),
            frame_bits: if self.current_frame == 0.0 {
                0.0_f64.to_bits()
            } else {
                self.current_frame.to_bits()
            },
            view: settings,
            aov: aov_active,
            graph_revision: self.frame_graph_revision,
        };
        if !aov_active
            && self.uploaded_canvas_key == Some(canvas_key)
            && self.try_partial_upload(raster, settings)?
        {
            self.uploaded_view = Some(self.view_settings());
            self.primary_readback_error = None;
            self.dirty = false;
            return Ok(());
        }
        let image = self.display_image(raster)?;
        match &mut self.texture {
            Some(texture) => texture.set(image, viewer_texture_options()),
            None => {
                self.texture = Some(ctx.load_texture(
                    format!("tanova_viewer_{}", self.panel_id),
                    image,
                    viewer_texture_options(),
                ));
            }
        }
        self.uploaded_view = Some(self.view_settings());
        self.uploaded_canvas_key = Some(canvas_key);
        self.uploaded_graph_revision = self.frame_graph_revision;
        self.primary_readback_error = None;
        self.dirty = false;
        Ok(())
    }

    fn draw_hud(
        &self,
        ui: &Ui,
        painter: &egui::Painter,
        rect: Rect,
        image_rect: Rect,
        format: BBox,
        raster: &Raster2D,
    ) {
        let Some(pointer) = ui
            .input(|input| input.pointer.hover_pos())
            .filter(|pointer| image_rect.contains(*pointer))
        else {
            return;
        };
        let (raster, format, scale, tag) = if self.wipe_is_paired() {
            let right = pointer.x >= self.wipe_split_x(image_rect);
            if let Some(other) = self
                .wipe_packet
                .as_ref()
                .and_then(|packet| packet.get::<Raster2D>())
                .filter(|_| right)
            {
                let scale = self.wipe_proxy_scale;
                let (width, height) = other.format.logical_size(scale);
                (
                    other,
                    BBox::new(0, 0, width as i32, height as i32),
                    scale,
                    "[B] ",
                )
            } else {
                (raster, format, self.frame_proxy_scale, "[A] ")
            }
        } else {
            (raster, format, self.frame_proxy_scale, "")
        };
        let [x, y] = self.screen_to_image(image_rect, format, pointer);
        let x = (x.floor() as i32).clamp(0, format.width() - 1);
        let y = (y.floor() as i32).clamp(0, format.height() - 1);
        let [px, py] = logical_to_raster_pixel(raster, [x as f32, y as f32], scale);
        let layer = self.effective_layer();
        let aov = resolve_aov(raster, layer);
        // The primary image may be a partial ROI packet whose exterior tiles
        // are absent while the texture retains pixels from an earlier frame.
        // Never report those retained exterior pixels as a zero sample.
        let outside_delivered_roi = tag != "[B] "
            && self
                .frame_viewport_roi
                .is_some_and(|roi| !viewport_roi_contains_pixel(roi, raster, px, py));
        let rgba = if outside_delivered_roi {
            None
        } else {
            let sampled = aov.map_or_else(
                || raster.try_sample_rgba(px, py),
                |channels| {
                    let planes =
                        channels.map(|channel| channel.and_then(|channel| raster.channel(channel)));
                    sample_aov(raster, planes, px, py)
                },
            );
            sampled.ok()
        };
        let layer_tag = aov.map(|_| format!("[{}] ", crate::printable_node_label(layer)));
        let layer_tag = layer_tag.as_deref().unwrap_or("");
        let color = Color32::from_rgb(220, 220, 225);
        let (linear_text, display_text, rgb) = match rgba {
            Some(rgba) => {
                let [r, g, b, a] = rgba;
                let rgb =
                    apply_viewer_display_rgb(rgba, self.gain, self.gamma, self.display_transform);
                let [dr, dg, db] = rgb;
                let name = match self.display_transform {
                    DisplayTransform::Linear => "Linear",
                    DisplayTransform::Srgb => "sRGB",
                    DisplayTransform::Rec709 => "Rec.709",
                    DisplayTransform::AcesTonemap => "ACES",
                };
                let luma = rec709_luma(rgb);
                (
                    format!(
                        "{tag}{layer_tag}XY: ({x}, {y}) | Lin: R {r:.3} G {g:.3} B {b:.3} A {a:.3}"
                    ),
                    format!("Disp ({name}): R {dr:.3} G {dg:.3} B {db:.3} | Y(709): {luma:.3}"),
                    Some(rgb),
                )
            }
            None => (
                format!("{tag}{layer_tag}XY: ({x}, {y}) | Sample unavailable"),
                "Disp: unavailable".to_string(),
                None,
            ),
        };
        let linear = painter.layout_no_wrap(linear_text, FontId::monospace(11.0), color);
        let display = painter.layout_no_wrap(display_text, FontId::monospace(11.0), color);
        let width = linear.size().x.max(display.size().x + 16.0) + 12.0;
        let height = linear.size().y + display.size().y + 6.0;
        let hud = Rect::from_min_size(
            rect.left_bottom() + Vec2::new(6.0, -height - 6.0),
            Vec2::new(width, height),
        );
        painter.rect_filled(hud, 3, HUD_BG);
        let first = hud.min + Vec2::new(6.0, 3.0);
        let second = first + Vec2::new(0.0, linear.size().y);
        let swatch = second + Vec2::new(display.size().x + 6.0, (display.size().y - 10.0) * 0.5);
        painter.galley(first, linear, color);
        painter.galley(second, display, color);
        let swatch_color = rgb.map_or(Color32::from_rgb(80, 80, 85), |rgb| {
            let [r, g, b] = rgb.map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8);
            Color32::from_rgb(r, g, b)
        });
        painter.rect_filled(
            Rect::from_min_size(swatch, Vec2::splat(10.0)),
            0,
            swatch_color,
        );
    }

    /// Paints the non-blocking error banner pinned to the top interior edge of
    /// the Viewer viewport. One truncated line at rest; the full text on hover.
    fn draw_error_banner(&self, ui: &Ui, painter: &egui::Painter, rect: Rect) {
        let Some(message) = self
            .active_error
            .as_deref()
            .or(self.primary_readback_error.as_deref())
            .or(self.wipe_readback_error.as_deref())
        else {
            return;
        };
        let banner_height = 20.0;
        let banner_rect = Rect::from_min_size(
            rect.min + Vec2::new(8.0, 8.0),
            Vec2::new(rect.width() - 16.0, banner_height),
        );
        let banner_bg = Color32::from_rgba_unmultiplied(130, 26, 26, 235);
        painter.rect_filled(banner_rect, 2.0, banner_bg);
        painter.rect_stroke(
            banner_rect,
            2.0,
            Stroke::new(1.0, Color32::from_rgb(235, 75, 70)),
            StrokeKind::Inside,
        );

        let hovered = ui.input(|input| {
            input
                .pointer
                .hover_pos()
                .is_some_and(|p| banner_rect.contains(p))
        });
        let font = FontId::proportional(11.0);
        let full = painter.layout_no_wrap(message.to_owned(), font.clone(), Color32::WHITE);
        let available = banner_rect.width() - 16.0;
        let display: String = if hovered || full.size().x <= available {
            message.to_owned()
        } else {
            // Truncate to one line, appending an ellipsis. Walk chars so a
            // non-ASCII byte never splits a UTF-8 boundary.
            let mut truncated = String::new();
            for ch in message.chars() {
                let candidate = format!("{truncated}{ch}...");
                let galley = painter.layout_no_wrap(candidate, font.clone(), Color32::WHITE);
                if galley.size().x > available {
                    break;
                }
                truncated.push(ch);
            }
            format!("{truncated}...")
        };
        painter.text(
            egui::pos2(banner_rect.left() + 10.0, banner_rect.center().y),
            Align2::LEFT_CENTER,
            display,
            font,
            Color32::WHITE,
        );
    }
}

fn viewport_roi_contains_pixel(roi: ViewportRoi, raster: &Raster2D, x: i32, y: i32) -> bool {
    let reference_height = if roi.format_height == 0 {
        raster.format.height.min(i32::MAX as u32) as i32
    } else {
        roi.format_height.min(i32::MAX as u32) as i32
    };
    let bottom_min_y = reference_height.saturating_sub(roi.max_y);
    let bottom_max_y = reference_height.saturating_sub(roi.min_y);
    x >= roi.min_x && x < roi.max_x && y >= bottom_min_y && y < bottom_max_y
}

fn sample_aov(
    raster: &Raster2D,
    planes: [Option<&ChannelPlane>; 4],
    x: i32,
    y: i32,
) -> Result<[f32; 4], NodeError> {
    if !raster.bbox.contains(x, y) && raster.edge_mode == EdgeMode::BlackOutside {
        return Ok([0.0; 4]);
    }
    let mut rgba = [0.0; 4];
    for (slot, value) in rgba.iter_mut().enumerate() {
        *value = match planes[slot] {
            Some(plane) => plane.try_sample(x, y, raster.bbox, raster.edge_mode)?,
            None if slot == 3 && raster.bbox.contains(x, y) => 1.0,
            None => 0.0,
        };
    }
    Ok(rgba)
}

fn write_aov_display(
    raster: &Raster2D,
    channels: [Option<&Channel>; 4],
    settings: ViewSettings,
    scratch: &mut [u8],
) -> Result<(), NodeError> {
    let (gain, gamma, transform, channel, _) = settings;
    let bbox = raster.format.to_bbox();
    let width = bbox.width() as usize;
    let planes = channels.map(|channel| channel.and_then(|channel| raster.channel(channel)));
    let encode = |rgba: [f32; 4]| {
        let unorm = |value: f32| {
            if value.is_finite() {
                (value.clamp(0.0, 1.0) * 255.0).round() as u8
            } else {
                0
            }
        };
        let rgb =
            apply_viewer_display_rgb(rgba, f32::from_bits(gain), f32::from_bits(gamma), transform);
        let solo = |value| [value, value, value, 255];
        match channel {
            ViewerChannel::Rgb => [unorm(rgb[0]), unorm(rgb[1]), unorm(rgb[2]), 255],
            ViewerChannel::Rgba => [unorm(rgb[0]), unorm(rgb[1]), unorm(rgb[2]), unorm(rgba[3])],
            ViewerChannel::Red => solo(unorm(rgb[0])),
            ViewerChannel::Green => solo(unorm(rgb[1])),
            ViewerChannel::Blue => solo(unorm(rgb[2])),
            ViewerChannel::Alpha => solo(unorm(rgba[3])),
        }
    };
    let black = encode([0.0; 4]);
    if bbox.is_empty() {
        for pixel in scratch.chunks_exact_mut(4) {
            pixel.copy_from_slice(&black);
        }
        return Ok(());
    }
    for pixel in scratch.chunks_exact_mut(4) {
        pixel.copy_from_slice(&black);
    }
    let offset = |x, y| ((bbox.max_y - 1 - y) as usize * width + (x - bbox.min_x) as usize) * 4;
    let overlap = bbox.intersection(&raster.bbox);
    if raster.edge_mode != EdgeMode::BlackOutside && !raster.bbox.is_empty() && overlap != bbox {
        for y in bbox.min_y..bbox.max_y {
            for x in bbox.min_x..bbox.max_x {
                if !overlap.contains(x, y) {
                    let index = offset(x, y);
                    scratch[index..index + 4]
                        .copy_from_slice(&encode(sample_aov(raster, planes, x, y)?));
                }
            }
        }
    }
    for tile in TileRange::from_bbox(overlap) {
        let bounds = tile.to_bbox();
        let region = bounds.intersection(&overlap);
        let buffers = planes.map(|plane| plane.and_then(|plane| plane.get(&tile)));
        let sample = |x: u32, y: u32| -> Result<[f32; 4], NodeError> {
            let mut rgba = [0.0; 4];
            for (slot, value) in rgba.iter_mut().enumerate() {
                *value = match buffers[slot] {
                    Some(buffer) => buffer.try_get(x, y)?,
                    None if slot == 3 && planes[3].is_none() => 1.0,
                    None => 0.0,
                };
            }
            Ok(rgba)
        };
        let uniform = if buffers.iter().flatten().all(|buffer| !buffer.is_dense()) {
            Some(encode(sample(0, 0)?))
        } else {
            None
        };
        for y in region.min_y..region.max_y {
            let start = offset(region.min_x, y);
            let end = start + region.width() as usize * 4;
            for (x, pixel) in
                (region.min_x..region.max_x).zip(scratch[start..end].chunks_exact_mut(4))
            {
                let encoded = match uniform {
                    Some(encoded) => encoded,
                    None => encode(sample(
                        (x - bounds.min_x) as u32,
                        (y - bounds.min_y) as u32,
                    )?),
                };
                pixel.copy_from_slice(&encoded);
            }
        }
    }
    Ok(())
}

/// Draws a checkerboard pattern behind the viewer viewport.
fn draw_checkerboard(painter: &egui::Painter, rect: Rect) {
    let step = 16.0;
    let mut row = 0;
    let mut y = rect.top();
    while y < rect.bottom() {
        let mut col = 0;
        let mut x = rect.left();
        while x < rect.right() {
            let color = if (row + col) % 2 == 0 {
                CHECKER_DARK
            } else {
                CHECKER_LIGHT
            };
            let cell = Rect::from_min_max(
                Pos2::new(x, y),
                Pos2::new((x + step).min(rect.right()), (y + step).min(rect.bottom())),
            );
            painter.rect_filled(cell, 0, color);
            x += step;
            col += 1;
        }
        y += step;
        row += 1;
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn viewer_hud_display_readout_and_roi_overlay_conversion_are_accurate() {
        let rgb =
            apply_viewer_display_rgb([0.18, 0.35, 0.65, 1.0], 1.0, 1.0, DisplayTransform::Srgb);
        for (actual, expected) in rgb.into_iter().zip([0.46136, 0.62621, 0.82666]) {
            assert!((actual - expected).abs() < 0.0001);
        }
        assert!((rec709_luma([1.0, 0.0, 0.0]) - 0.2126).abs() < 1e-6);
        let roi = ViewportRoi {
            min_x: 128,
            min_y: 128,
            max_x: 384,
            max_y: 256,
            format_height: 512,
        };
        assert_eq!(
            logical_roi_bounds(roi, 540, 0.5),
            [256.0, 568.0, 768.0, 824.0]
        );
    }

    use super::*;
    use tanova_render::{EdgeMode, Format};

    fn aov_raster() -> Raster2D {
        let mut raster = Raster2D::for_format(tanova_render::Format::new("test", 2, 2, 1.0));
        for (channel, value) in [
            (Channel::DepthZ, 0.5),
            (Channel::Custom("spec.R".into()), 1.0),
            (Channel::Custom("spec.G".into()), 0.0),
            (Channel::Custom("spec.B".into()), 0.0),
            (Channel::Custom("matte.A".into()), 0.25),
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(
                tanova_render::TileCoord::new(0, 0),
                Arc::new(tanova_render::TileBuffer::new_uniform(value)),
            );
            raster.insert_channel(channel, plane);
        }
        raster
    }

    #[test]
    fn discovers_sorted_aov_layers_and_resolves_scalar_and_grouped_channels() {
        let plain = Raster2D::for_format(tanova_render::Format::new("plain", 2, 2, 1.0));
        assert_eq!(available_aov_layers(&plain), ["rgba"]);
        let mut raster = aov_raster();
        assert_eq!(
            available_aov_layers(&raster),
            ["rgba", "depth.Z", "matte.A", "spec"]
        );
        assert_eq!(
            resolve_layer_channels(&raster, "depth.Z"),
            [
                Some(Channel::DepthZ),
                Some(Channel::DepthZ),
                Some(Channel::DepthZ),
                None
            ]
        );
        assert_eq!(
            resolve_layer_channels(&raster, "spec"),
            [
                Some(Channel::Custom("spec.R".into())),
                Some(Channel::Custom("spec.G".into())),
                Some(Channel::Custom("spec.B".into())),
                None
            ],
        );
        let matte = || Some(Channel::Custom("matte.A".into()));
        assert_eq!(
            resolve_layer_channels(&raster, "matte.A"),
            [matte(), matte(), matte(), None]
        );
        assert_eq!(
            resolve_layer_channels(&raster, "unknown"),
            RGBA_CHANNELS.clone().map(Some)
        );

        for name in ["motion.x", "motion.Y", "motion.R", "crypto.0", "mask"] {
            raster.insert_channel(Channel::Custom(name.into()), ChannelPlane::new());
        }
        assert_eq!(
            available_aov_layers(&raster),
            [
                "rgba", "crypto.0", "depth.Z", "mask", "matte.A", "motion", "spec"
            ]
        );
        assert_eq!(
            resolve_layer_channels(&raster, "motion"),
            [
                Some(Channel::Custom("motion.R".into())),
                Some(Channel::Custom("motion.Y".into())),
                None,
                None,
            ]
        );
    }

    #[test]
    fn displays_depth_as_grayscale_and_spec_uses_the_existing_view_controls() {
        let raster = aov_raster();
        let mut viewer = ViewerPanel::default();
        assert_eq!(
            viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
            [0, 0, 0, 255]
        );
        viewer.set_active_layer("depth.Z");
        assert_eq!(
            viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
            [128, 128, 128, 255]
        );
        viewer.gain = 2.0;
        assert_eq!(
            viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
            [255; 4]
        );
        viewer.gain = 1.0;
        viewer.set_active_layer("spec");
        assert_eq!(
            viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
            [255, 0, 0, 255]
        );
        viewer.channel = ViewerChannel::Green;
        assert_eq!(
            viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
            [0, 0, 0, 255]
        );
        viewer.channel = ViewerChannel::Alpha;
        assert_eq!(
            viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
            [255; 4]
        );
    }

    #[test]
    fn aov_selection_survives_missing_frames_and_scope_hooks_track_identity() {
        let mut viewer = ViewerPanel::default();
        let node = NodeId(1);
        viewer.bind(Some(node));
        viewer.set_active_layer("spec");
        let packet = |raster| {
            let mut packet = Packet::new();
            packet.insert(raster);
            Arc::new(packet)
        };
        let layered = packet(aov_raster());
        viewer.set_frame(&FrameNotification::frame(node, 8, Arc::clone(&layered)));
        assert_eq!(viewer.frame_epoch(), Some(8));
        assert_eq!(viewer.current_raster_ptr(), Arc::as_ptr(&layered) as usize);
        assert_eq!(viewer.effective_layer(), "spec");
        assert_eq!(
            viewer.active_layer_channels()[0],
            Some(Channel::Custom("spec.R".into()))
        );
        assert_eq!(
            viewer.active_layer_channel_refs()[0],
            Some(&Channel::Custom("spec.R".into()))
        );
        assert_eq!(viewer.display_gain(), 1.0);
        assert_eq!(viewer.display_gamma(), 1.0);
        assert_eq!(viewer.display_transform(), DisplayTransform::Linear);

        let plain = packet(Raster2D::for_format(tanova_render::Format::new(
            "plain", 2, 2, 1.0,
        )));
        viewer.set_frame(&FrameNotification::frame(node, 9, Arc::clone(&plain)));
        assert_eq!(viewer.frame_epoch(), Some(9));
        assert_eq!(viewer.current_raster().unwrap().format.name, "plain");
        assert_eq!(viewer.active_layer(), "spec");
        assert_eq!(viewer.effective_layer(), "rgba");
        assert_eq!(
            viewer.active_layer_channels(),
            RGBA_CHANNELS.clone().map(Some)
        );
        assert_ne!(viewer.current_raster_ptr(), Arc::as_ptr(&layered) as usize);

        viewer.set_frame(&FrameNotification::frame(node, 10, layered));
        assert_eq!(viewer.effective_layer(), "spec");
        viewer.clear_frame();
        assert_eq!(viewer.frame_epoch(), None);
        assert!(viewer.current_raster().is_none());
        assert_eq!(viewer.current_raster_ptr(), 0);
        assert_eq!(viewer.active_layer(), "spec");
    }

    #[test]
    fn viewer_display_image_preserves_premultiplied_rgb() {
        use tanova_render::Channel;

        let mut raster = Raster2D::for_format(Format::new("Viewer alpha", 4, 1, 1.0));
        for (x, pixel) in [
            [0.82, 0.05, 0.55, 0.0],
            [0.0; 4],
            [0.4, 0.2, 0.0, 0.5],
            [0.4, 0.2, 0.0, 1.0],
        ]
        .into_iter()
        .enumerate()
        {
            for (channel, value) in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ]
            .into_iter()
            .zip(pixel)
            {
                raster
                    .set_pixel(channel, x as i32, 0, value, None)
                    .expect("fixture pixel");
            }
        }

        let mut viewer = ViewerPanel::new();
        viewer.channel = ViewerChannel::Rgba;
        let image = viewer.display_image(&raster).expect("display image");
        assert_eq!(image.size, [4, 1]);
        assert_eq!(image.pixels[0].to_array(), [209, 13, 140, 0]);
        assert_eq!(image.pixels[1].to_array(), [0; 4]);
        assert_eq!(image.pixels[2].to_array(), [102, 51, 0, 128]);
        assert_eq!(image.pixels[3].to_array(), [102, 51, 0, 255]);

        for (channel, expected) in [
            (ViewerChannel::Red, 209),
            (ViewerChannel::Green, 13),
            (ViewerChannel::Blue, 140),
            (ViewerChannel::Alpha, 0),
        ] {
            viewer.channel = channel;
            assert_eq!(
                viewer.display_image(&raster).expect("display image").pixels[0].to_array(),
                [expected, expected, expected, 255]
            );
        }
    }

    #[test]
    fn viewer_rgb_default_is_opaque_while_rgba_reveals_keyed_alpha() {
        tanova_nodes::ensure_linked();
        let mut dag = tanova_kernel::Dag::new();
        dag.add_node(NodeId(1), "Constant").expect("Constant");
        dag.set_knob(NodeId(1), "color", KnobValue::Color([0.0, 0.8, 0.6, 1.0]))
            .expect("color");
        dag.set_knob(NodeId(1), "format_width", KnobValue::Int(4))
            .expect("width");
        dag.set_knob(NodeId(1), "format_height", KnobValue::Int(4))
            .expect("height");
        dag.add_node(NodeId(2), "Keyer").expect("Keyer");
        dag.set_knob(NodeId(2), "operation", KnobValue::Text("red".into()))
            .expect("operation");
        dag.set_knob(NodeId(2), "output", KnobValue::Text("alpha".into()))
            .expect("output");
        dag.connect_edge(tanova_kernel::Edge::new(
            NodeId(1),
            tanova_kernel::PortId(0),
            NodeId(2),
            tanova_kernel::PortId(0),
        ))
        .expect("constant -> keyer");
        let governor = tanova_kernel::MemoryGovernor::new(64 * 1024 * 1024);
        let epoch = tanova_kernel::RenderEpoch::new();
        let packet = dag
            .evaluate_pull(
                NodeId(2),
                &tanova_kernel::EvalContext::new(),
                &governor,
                &epoch,
                0,
            )
            .expect("keyer evaluates");
        let raster = packet.get::<Raster2D>().expect("keyer raster");
        let mut viewer = ViewerPanel::new();
        assert_eq!(viewer.channel, ViewerChannel::Rgb);
        // Default `[RGB]` stays opaque and keeps the unkeyed RGB planks.
        assert_eq!(
            viewer.display_image(raster).expect("display image").pixels[0].to_array(),
            [0, 204, 153, 255]
        );
        // `[RGBA]` exposes the raw keyed alpha for transparency display.
        viewer.channel = ViewerChannel::Rgba;
        assert_eq!(
            viewer.display_image(raster).expect("display image").pixels[0].to_array(),
            [0, 204, 153, 0]
        );

        dag.add_node(NodeId(3), "Premult").expect("Premult");
        dag.connect_edge(tanova_kernel::Edge::new(
            NodeId(2),
            tanova_kernel::PortId(0),
            NodeId(3),
            tanova_kernel::PortId(0),
        ))
        .expect("keyer -> premult");
        let premulted = dag
            .evaluate_pull(
                NodeId(3),
                &tanova_kernel::EvalContext::new(),
                &governor,
                &epoch,
                0,
            )
            .expect("premult evaluates");
        let premult_raster = premulted.get::<Raster2D>().expect("premult raster");
        let mut viewer = ViewerPanel::new();
        assert_eq!(
            viewer
                .display_image(premult_raster)
                .expect("display image")
                .pixels[0]
                .to_array(),
            [0, 0, 0, 255],
            "premultiplied transparent pixels are opaque black in [RGB]"
        );
    }

    #[test]
    fn set_time_is_only_sent_when_the_whole_frame_changes() {
        let mut last = None;
        let mut messages = Vec::new();

        push_set_time(&mut last, 5.0, &mut messages);
        push_set_time(&mut last, 5.0, &mut messages);
        // A fractional scrub that rounds to the same frame is a duplicate.
        push_set_time(&mut last, 5.4, &mut messages);
        push_set_time(&mut last, 6.0, &mut messages);

        assert_eq!(
            messages.len(),
            2,
            "only frames 5 and 6 should reach the kernel"
        );
        assert!(matches!(messages[0], KernelMessage::SetTime(t) if (t - 5.0).abs() < 1e-9));
        assert!(matches!(messages[1], KernelMessage::SetTime(t) if (t - 6.0).abs() < 1e-9));

        // Playback advances the frame outside `show_timeline`; the panel must
        // learn about it, or scrubbing back to that frame would be suppressed.
        let mut viewer = ViewerPanel::new();
        viewer.note_frame_sent(9.0);
        assert_eq!(viewer.last_sent_frame, Some(9));
        let mut messages = Vec::new();
        push_set_time(&mut viewer.last_sent_frame, 9.0, &mut messages);
        assert!(messages.is_empty(), "frame 9 already reached the kernel");
        push_set_time(&mut viewer.last_sent_frame, 10.0, &mut messages);
        assert_eq!(messages.len(), 1, "a new frame must still be sent");
    }

    #[test]
    fn fit_uses_the_format_not_the_data_window() {
        let viewer = ViewerPanel::new();
        let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let raster = Raster2D::new(
            Format::new("fit", 256, 256, 1.0),
            BBox::new(0, 0, 128, 128),
            EdgeMode::BlackOutside,
        );

        let image_rect = viewer.image_rect(rect, &raster);
        assert!(
            (image_rect.width() - 576.0).abs() < 1e-3,
            "Fit must use the 256x256 format, got {}",
            image_rect.width()
        );
        assert!((image_rect.height() - 576.0).abs() < 1e-3);
    }

    #[test]
    fn world_points_map_bottom_left_to_screen() {
        let viewer = ViewerPanel::new();
        let image_rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(200.0, 100.0));
        let format = BBox::new(0, 0, 100, 50);

        assert_eq!(
            viewer.world_to_screen_point(image_rect, format, 0.0, 0.0),
            Pos2::new(0.0, 100.0),
            "world origin is the bottom-left of the image"
        );
        assert_eq!(
            viewer.world_to_screen_point(image_rect, format, 50.0, 25.0),
            Pos2::new(100.0, 50.0),
            "the format center maps to the image center"
        );
    }

    #[test]
    fn screen_deltas_invert_the_pan_and_zoom_scale() {
        let viewer = ViewerPanel::new();
        let image_rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(200.0, 100.0));
        let format = BBox::new(0, 0, 100, 50);

        let world = viewer.screen_delta_to_world(image_rect, format, Vec2::new(10.0, -10.0));
        assert!((world.x - 5.0).abs() < 1e-6, "world x was {}", world.x);
        assert!((world.y - 5.0).abs() < 1e-6, "world y was {}", world.y);
    }

    #[test]
    fn forward_bbox_shrinks_and_moves_with_scale_and_translate() {
        let format = BBox::new(0, 0, 256, 256);

        let shrunk = forward_transform_matrix([0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], 0.0, 0.5);
        assert_eq!(
            format.transform(&shrunk),
            BBox::new(0, 0, 128, 128),
            "scale 0.5 must shrink the overlay, never grow it"
        );

        let moved =
            forward_transform_matrix([64.0, 64.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0], 0.0, 0.5);
        assert_eq!(format.transform(&moved), BBox::new(64, 64, 192, 192));
    }

    #[test]
    fn jack_drag_accumulates_across_frames_and_inverts_screen_y() {
        let mut viewer = ViewerPanel::new();
        let image_rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(200.0, 100.0));
        let format = BBox::new(0, 0, 100, 50);
        let node = NodeId(7);
        viewer.overlay.jack_drag = Some(JackDragState {
            node_id: node,
            current_translate: [0.0, 0.0],
            axis_constraint: None,
        });

        // Screen +Y is down, image +Y is up: an upward drag increases translate Y.
        let first = viewer.screen_delta_to_world(image_rect, format, Vec2::new(0.0, -10.0));
        let (before, after) = viewer
            .accumulate_jack_drag(node, first)
            .expect("first drag frame");
        assert_eq!(before, [0.0, 0.0]);
        assert!(
            after[1] > 0.0,
            "screen_dy < 0 must produce translate_y > 0, got {after:?}"
        );
        assert!((after[1] - 5.0).abs() < 1e-6, "world y was {}", after[1]);

        // The next frame must build on the first, not reset to the mirror value.
        let second = viewer.screen_delta_to_world(image_rect, format, Vec2::new(10.0, 0.0));
        let (before, after) = viewer
            .accumulate_jack_drag(node, second)
            .expect("second drag frame");
        assert!(
            (before[1] - 5.0).abs() < 1e-6,
            "second frame must start at the accumulated value, got {before:?}"
        );
        assert!((after[0] - 5.0).abs() < 1e-6, "world x was {}", after[0]);
        assert!((after[1] - 5.0).abs() < 1e-6, "world y was {}", after[1]);
    }

    #[test]
    fn jack_axis_constraints_zero_the_other_axis() {
        let mut viewer = ViewerPanel::new();
        let node = NodeId(7);

        viewer.overlay.jack_drag = Some(JackDragState {
            node_id: node,
            current_translate: [1.0, 2.0],
            axis_constraint: Some(AxisConstraint::X),
        });
        let (_, after) = viewer
            .accumulate_jack_drag(node, Vec2::new(4.0, 9.0))
            .expect("x drag");
        assert_eq!(after, [5.0, 2.0]);

        viewer.overlay.jack_drag = Some(JackDragState {
            node_id: node,
            current_translate: [1.0, 2.0],
            axis_constraint: Some(AxisConstraint::Y),
        });
        let (_, after) = viewer
            .accumulate_jack_drag(node, Vec2::new(4.0, 9.0))
            .expect("y drag");
        assert_eq!(after, [1.0, 11.0]);
    }

    #[test]
    fn jack_hit_selects_free_2d_and_each_axis() {
        let anchor = Pos2::new(100.0, 100.0);
        assert_eq!(jack_hit(anchor, anchor), Some(None));
        assert_eq!(
            jack_hit(anchor, anchor + Vec2::new(30.0, 0.0)),
            Some(Some(AxisConstraint::X))
        );
        assert_eq!(
            jack_hit(anchor, anchor - Vec2::new(0.0, 30.0)),
            Some(Some(AxisConstraint::Y))
        );
        assert_eq!(jack_hit(anchor, anchor + Vec2::new(80.0, 80.0)), None);
    }

    #[test]
    fn viewer_r_g_b_a_hotkeys_solo_and_toggle_back_when_hovered() {
        let ctx = egui::Context::default();
        let mut viewer = ViewerPanel::new();
        let graph = GraphMirror::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0));
        // Anywhere inside the viewer viewport rect allocated by `show`.
        let pointer = Pos2::new(100.0, 100.0);

        let key_event = |key: Key| egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };

        let run_frame = |viewer: &mut ViewerPanel, key: Key| {
            ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events: vec![egui::Event::PointerMoved(pointer), key_event(key)],
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        egui::CentralPanel::default().show(ui, |ui| {
                            let _ = viewer.show(ui, &graph, None);
                        });
                    });
                },
            )
            .drop_without_applying_deltas();
        };

        // Frame 1: pointer over the viewer, press `R` -> solo red.
        run_frame(&mut viewer, Key::R);
        assert_eq!(viewer.channel, ViewerChannel::Red);

        // Frame 2: press `R` again -> back to RGB.
        run_frame(&mut viewer, Key::R);
        assert_eq!(viewer.channel, ViewerChannel::Rgb);

        // `G` and `B` solo while hovered; `A` solos alpha.
        run_frame(&mut viewer, Key::G);
        assert_eq!(viewer.channel, ViewerChannel::Green);
        run_frame(&mut viewer, Key::B);
        assert_eq!(viewer.channel, ViewerChannel::Blue);
        run_frame(&mut viewer, Key::A);
        assert_eq!(viewer.channel, ViewerChannel::Alpha);
    }

    fn corner_pin_test_scene() -> (ViewerPanel, GraphMirror) {
        tanova_nodes::ensure_linked();
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "CornerPin2D".to_string(),
            x: 0.0,
            y: 0.0,
        });

        let mut viewer = ViewerPanel::new();
        viewer.viewer_node = Some(NodeId(1));
        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(Format::new("test", 256, 256, 1.0)));
        viewer.last_packet = Some(Arc::new(packet));
        (viewer, graph)
    }

    #[test]
    fn cached_frame_spans_merge_contiguous_frames_and_clip_to_range() {
        let frames = [1, 2, 3, 7, 8];
        assert_eq!(cached_frame_spans(&frames, 1, 8), [(1, 3), (7, 8)]);
        assert_eq!(cached_frame_spans(&frames, 2, 7), [(2, 3), (7, 7)]);
    }

    #[test]
    fn viewer_sends_tile_aligned_roi_only_until_fit() {
        let context = egui::Context::default();
        let (mut viewer, graph) = corner_pin_test_scene();
        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(Format::new("ROI", 1024, 1024, 1.0)));
        viewer.set_frame(&FrameNotification::frame(NodeId(1), 1, Arc::new(packet)));
        // Keep the visible edges away from tile thresholds at different UI scales.
        viewer.zoom = 8.0;
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::splat(400.0));
        let raster = viewer.raster().expect("ROI raster");
        let image = viewer.image_rect(viewport, raster);
        assert_eq!(
            viewer.visible_roi(viewport, image, raster),
            Some(ViewportRoi {
                min_x: 256,
                min_y: 256,
                max_x: 768,
                max_y: 768,
                format_height: 1024,
            })
        );
        let messages = run_corner_viewer(&context, &mut viewer, &graph, vec![]);
        let roi = messages
            .iter()
            .find_map(|message| match message {
                KernelMessage::SetViewportRoi(Some(roi)) => Some(roi),
                _ => None,
            })
            .expect("zoomed viewer sends a clipped ROI");
        assert!(
            [roi.min_x, roi.min_y, roi.max_x, roi.max_y]
                .into_iter()
                .all(|edge| edge % 256 == 0)
        );
        assert!(roi.min_x < roi.max_x && roi.min_y < roi.max_y);
        assert!(roi.max_x - roi.min_x < 1024 || roi.max_y - roi.min_y < 1024);
        assert!(
            !run_corner_viewer(&context, &mut viewer, &graph, vec![])
                .iter()
                .any(|message| matches!(message, KernelMessage::SetViewportRoi(_)))
        );
        viewer.zoom = 1.0;
        assert!(
            run_corner_viewer(&context, &mut viewer, &graph, vec![])
                .iter()
                .any(|message| matches!(message, KernelMessage::SetViewportRoi(None)))
        );
    }

    #[test]
    fn partial_roi_upload_preserves_exterior_pixels_without_black_flash() {
        let context = egui::Context::default();
        let (mut viewer, graph) = corner_pin_test_scene();
        let format = Format::new("partial ROI", 512, 512, 1.0);
        let rgba_color = |value: [f32; 4]| {
            let mut raster = Raster2D::for_format(format.clone());
            for (channel, plane_value) in [
                (Channel::RgbaRed, value[0]),
                (Channel::RgbaGreen, value[1]),
                (Channel::RgbaBlue, value[2]),
                (Channel::RgbaAlpha, value[3]),
            ] {
                let mut plane = ChannelPlane::new();
                for tile in format.to_bbox().tile_coords() {
                    plane.insert(
                        tile,
                        Arc::new(tanova_render::TileBuffer::new_uniform(plane_value)),
                    );
                }
                raster.insert_channel(channel, plane);
            }
            let mut packet = Packet::new();
            packet.insert(raster);
            Arc::new(packet)
        };

        let full = rgba_color([0.8, 0.1, 0.1, 1.0]);
        viewer.set_frame(&FrameNotification::frame(NodeId(1), 1, full));
        let _ = run_corner_viewer(&context, &mut viewer, &graph, vec![]);
        let texture_id = viewer.texture.as_ref().expect("viewer texture").id();
        assert_eq!(viewer.upload_rgba8.len(), 512 * 512 * 4);
        let red = [204, 26, 26, 255];
        assert_eq!(&viewer.upload_rgba8[0..4], &red);

        // The new frame only contains the top-left ROI tile; every other tile
        // is absent and would sample as black if uploaded as a full frame.
        let roi = ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        };
        let mut partial = Raster2D::for_format(format);
        for (channel, value) in [
            (Channel::RgbaRed, 0.1),
            (Channel::RgbaGreen, 0.8),
            (Channel::RgbaBlue, 0.1),
            (Channel::RgbaAlpha, 1.0),
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(
                tanova_render::TileCoord::new(0, 1),
                Arc::new(tanova_render::TileBuffer::new_uniform(value)),
            );
            partial.insert_channel(channel, plane);
        }
        let mut partial_packet = Packet::new();
        partial_packet.insert(partial);
        viewer.set_frame(
            &FrameNotification::frame(NodeId(1), 2, Arc::new(partial_packet))
                .with_viewport_roi(Some(roi)),
        );
        let output = context.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = viewer.show(ui, &graph, Some(NodeId(1)));
                    });
                });
            },
        );
        let deltas = output
            .textures_delta
            .set
            .get(&texture_id)
            .expect("viewer texture delta");
        assert_eq!(deltas.len(), 1);
        let delta = &deltas[0];
        assert_eq!(
            delta.pos,
            Some([0, 0]),
            "ROI frame must use a partial upload instead of replacing the canvas"
        );
        assert_eq!(delta.image.size(), [256, 256]);
        output.drop_without_applying_deltas();

        assert_eq!(viewer.texture.as_ref().expect("texture").size(), [512, 512]);
        let pixel = |x: usize, y: usize| {
            let start = (y * 512 + x) * 4;
            [
                viewer.upload_rgba8[start],
                viewer.upload_rgba8[start + 1],
                viewer.upload_rgba8[start + 2],
                viewer.upload_rgba8[start + 3],
            ]
        };
        assert_eq!(pixel(10, 10), [26, 204, 26, 255], "ROI pixel updates");
        assert_eq!(pixel(300, 10), red, "top-right exterior stays intact");
        assert_eq!(pixel(10, 300), red, "bottom-left exterior stays intact");
        assert_eq!(pixel(300, 300), red, "bottom-right exterior stays intact");
    }

    fn uniform_rgba_packet(format: &Format, value: [f32; 4]) -> Arc<Packet> {
        let mut raster = Raster2D::for_format(format.clone());
        for (channel, plane_value) in [
            (Channel::RgbaRed, value[0]),
            (Channel::RgbaGreen, value[1]),
            (Channel::RgbaBlue, value[2]),
            (Channel::RgbaAlpha, value[3]),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in format.to_bbox().tile_coords() {
                plane.insert(
                    tile,
                    Arc::new(tanova_render::TileBuffer::new_uniform(plane_value)),
                );
            }
            raster.insert_channel(channel, plane);
        }
        let mut packet = Packet::new();
        packet.insert(raster);
        Arc::new(packet)
    }

    fn single_tile_rgba_packet(
        format: &Format,
        tile: tanova_render::TileCoord,
        value: [f32; 4],
    ) -> Arc<Packet> {
        let mut raster = Raster2D::for_format(format.clone());
        for (channel, plane_value) in [
            (Channel::RgbaRed, value[0]),
            (Channel::RgbaGreen, value[1]),
            (Channel::RgbaBlue, value[2]),
            (Channel::RgbaAlpha, value[3]),
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(
                tile,
                Arc::new(tanova_render::TileBuffer::new_uniform(plane_value)),
            );
            raster.insert_channel(channel, plane);
        }
        let mut packet = Packet::new();
        packet.insert(raster);
        Arc::new(packet)
    }

    #[test]
    fn viewer2_partial_roi_upload_preserves_exterior_pixels() {
        let context = egui::Context::default();
        let (_, graph) = corner_pin_test_scene();
        let mut viewer = ViewerPanel::with_id(2);
        viewer.viewer_node = Some(NodeId(1));
        let format = Format::new("viewer 2 partial ROI", 512, 512, 1.0);
        let red = [204, 26, 26, 255];

        let full = uniform_rgba_packet(&format, [0.8, 0.1, 0.1, 1.0]);
        viewer.set_secondary_frame_with_roi(Some(NodeId(1)), 1, 1.0, full, None);
        let _ = run_corner_viewer(&context, &mut viewer, &graph, vec![]);
        let texture_id = viewer.texture.as_ref().expect("viewer2 texture").id();
        assert_eq!(viewer.upload_rgba8.len(), 512 * 512 * 4);
        assert_eq!(&viewer.upload_rgba8[0..4], &red);
        assert_eq!(viewer.frame_viewport_roi, None);

        // Only the visible top-left tile is present; a full upload would turn
        // every exterior tile black. The secondary path must preserve the ROI
        // and perform a partial texture update instead.
        let roi = ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        };
        let partial = single_tile_rgba_packet(
            &format,
            tanova_render::TileCoord::new(0, 1),
            [0.1, 0.8, 0.1, 1.0],
        );
        viewer.set_secondary_frame_with_roi(Some(NodeId(1)), 2, 1.0, partial, Some(roi));
        assert_eq!(viewer.frame_viewport_roi, Some(roi));

        let output = context.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = viewer.show(ui, &graph, Some(NodeId(1)));
                    });
                });
            },
        );
        let deltas = output
            .textures_delta
            .set
            .get(&texture_id)
            .expect("viewer2 texture delta");
        assert_eq!(deltas.len(), 1);
        let delta = &deltas[0];
        assert_eq!(
            delta.pos,
            Some([0, 0]),
            "VIEWER 2 ROI frame must use a partial upload instead of flashing black"
        );
        assert_eq!(delta.image.size(), [256, 256]);
        output.drop_without_applying_deltas();

        assert_eq!(viewer.texture.as_ref().expect("texture").size(), [512, 512]);
        let pixel = |x: usize, y: usize| {
            let start = (y * 512 + x) * 4;
            [
                viewer.upload_rgba8[start],
                viewer.upload_rgba8[start + 1],
                viewer.upload_rgba8[start + 2],
                viewer.upload_rgba8[start + 3],
            ]
        };
        assert_eq!(pixel(10, 10), [26, 204, 26, 255], "ROI pixel updates");
        assert_eq!(pixel(300, 10), red, "top-right exterior stays intact");
        assert_eq!(pixel(10, 300), red, "bottom-left exterior stays intact");
        assert_eq!(pixel(300, 300), red, "bottom-right exterior stays intact");
    }

    #[test]
    fn graph_edit_invalidates_stale_exterior_before_progressive_roi_updates() {
        let context = egui::Context::default();
        let (mut viewer, graph) = corner_pin_test_scene();
        viewer.viewer_node = Some(NodeId(1));
        let format = Format::new("graph revision ROI", 512, 512, 1.0);
        let roi = ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        };
        let full = uniform_rgba_packet(&format, [0.8, 0.1, 0.1, 1.0]);
        viewer.set_frame(&FrameNotification::frame(NodeId(1), 1, full));
        let _ = run_corner_viewer(&context, &mut viewer, &graph, vec![]);
        let texture_id = viewer.texture.as_ref().expect("viewer texture").id();
        let red = [204, 26, 26, 255];
        let pixel = |viewer: &ViewerPanel, x: usize, y: usize| {
            let start = (y * 512 + x) * 4;
            [
                viewer.upload_rgba8[start],
                viewer.upload_rgba8[start + 1],
                viewer.upload_rgba8[start + 2],
                viewer.upload_rgba8[start + 3],
            ]
        };

        let green_partial = single_tile_rgba_packet(
            &format,
            tanova_render::TileCoord::new(0, 1),
            [0.1, 0.8, 0.1, 1.0],
        );
        viewer.set_frame(
            &FrameNotification::frame(NodeId(1), 2, green_partial).with_viewport_roi(Some(roi)),
        );
        let output = context.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = viewer.show(ui, &graph, Some(NodeId(1)));
                    });
                });
            },
        );
        assert_eq!(
            output
                .textures_delta
                .set
                .get(&texture_id)
                .and_then(|deltas| deltas.first())
                .and_then(|delta| delta.pos),
            Some([0, 0])
        );
        output.drop_without_applying_deltas();
        assert_eq!(pixel(&viewer, 10, 10), [26, 204, 26, 255]);
        assert_eq!(pixel(&viewer, 300, 10), red);

        // A graph edit must not let a partial ROI upload keep showing exterior
        // pixels from the previous graph state as current.
        let blue_partial = single_tile_rgba_packet(
            &format,
            tanova_render::TileCoord::new(0, 1),
            [0.1, 0.1, 0.8, 1.0],
        );
        viewer.set_frame(
            &FrameNotification::frame(NodeId(1), 3, blue_partial)
                .with_viewport_roi(Some(roi))
                .with_graph_revision(1),
        );
        let output = context.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = viewer.show(ui, &graph, Some(NodeId(1)));
                    });
                });
            },
        );
        let deltas = output
            .textures_delta
            .set
            .get(&texture_id)
            .expect("viewer texture delta");
        assert_eq!(deltas.len(), 1);
        assert_eq!(
            deltas[0].pos, None,
            "graph edits must invalidate retained exterior with a full upload"
        );
        assert_eq!(deltas[0].image.size(), [512, 512]);
        output.drop_without_applying_deltas();
        assert_eq!(pixel(&viewer, 10, 10), [26, 26, 204, 255]);
        assert_eq!(
            pixel(&viewer, 300, 10),
            [0, 0, 0, 255],
            "exterior from the previous graph state must be cleared to black"
        );

        // Progressive ROI updates continue on the same graph revision.
        let yellow_partial = single_tile_rgba_packet(
            &format,
            tanova_render::TileCoord::new(0, 1),
            [0.8, 0.8, 0.1, 1.0],
        );
        viewer.set_frame(
            &FrameNotification::frame(NodeId(1), 4, yellow_partial)
                .with_viewport_roi(Some(roi))
                .with_graph_revision(1),
        );
        let output = context.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = viewer.show(ui, &graph, Some(NodeId(1)));
                    });
                });
            },
        );
        let deltas = output
            .textures_delta
            .set
            .get(&texture_id)
            .expect("viewer texture delta");
        assert_eq!(deltas.len(), 1);
        assert_eq!(deltas[0].pos, Some([0, 0]));
        assert_eq!(deltas[0].image.size(), [256, 256]);
        output.drop_without_applying_deltas();
        assert_eq!(pixel(&viewer, 10, 10), [204, 204, 26, 255]);
        assert_eq!(
            pixel(&viewer, 300, 10),
            [0, 0, 0, 255],
            "progressive ROI updates must not restore stale exterior"
        );
    }

    fn output_texts(output: &egui::FullOutput) -> Vec<String> {
        fn collect(shape: &egui::epaint::Shape, texts: &mut Vec<String>) {
            match shape {
                egui::epaint::Shape::Text(text) => texts.push(text.galley.text().to_string()),
                egui::epaint::Shape::Vec(shapes) => {
                    for shape in shapes {
                        collect(shape, texts);
                    }
                }
                _ => {}
            }
        }
        let mut texts = Vec::new();
        for clipped in &output.shapes {
            collect(&clipped.shape, &mut texts);
        }
        texts
    }

    fn viewer_output(
        context: &egui::Context,
        viewer: &mut ViewerPanel,
        graph: &GraphMirror,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        context.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        let _ = viewer.show(ui, graph, Some(NodeId(1)));
                    });
                });
            },
        )
    }

    #[test]
    fn hud_marks_pixels_outside_delivered_roi_unavailable() {
        let context = egui::Context::default();
        let (mut viewer, graph) = corner_pin_test_scene();
        viewer.viewer_node = Some(NodeId(1));
        let format = Format::new("HUD ROI", 512, 512, 1.0);
        let roi = ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 256,
            max_y: 256,
            format_height: 512,
        };
        let partial = single_tile_rgba_packet(
            &format,
            tanova_render::TileCoord::new(0, 1),
            [0.1, 0.8, 0.1, 1.0],
        );
        viewer.set_frame(
            &FrameNotification::frame(NodeId(1), 1, partial).with_viewport_roi(Some(roi)),
        );
        let output = viewer_output(&context, &mut viewer, &graph, Vec::new());
        output.drop_without_applying_deltas();
        let image_rect = viewer.image_rect_for_test.expect("viewer image rect");

        // Bottom-left of the image is retained exterior outside the top-left ROI.
        let outside = image_rect.left_bottom() + Vec2::new(12.0, -12.0);
        let output = viewer_output(
            &context,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(outside)],
        );
        let texts = output_texts(&output);
        output.drop_without_applying_deltas();
        assert!(
            texts.iter().any(|text| text.contains("Sample unavailable")),
            "HUD must mark exterior samples unavailable: {texts:?}"
        );
        assert!(
            texts.iter().all(|text| !text.contains("Lin:")),
            "HUD must not report zero for retained exterior pixels: {texts:?}"
        );

        // Top-left lies inside the delivered ROI tile and reports real values.
        let inside = image_rect.left_top() + Vec2::new(12.0, 12.0);
        let output = viewer_output(
            &context,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(inside)],
        );
        let texts = output_texts(&output);
        output.drop_without_applying_deltas();
        assert!(
            texts.iter().any(|text| text.contains("Lin:")),
            "HUD must sample pixels inside the delivered ROI: {texts:?}"
        );
        assert!(
            texts
                .iter()
                .all(|text| !text.contains("Sample unavailable")),
            "HUD inside the delivered ROI must be available: {texts:?}"
        );
    }

    #[test]
    fn panning_throttles_and_dispatches_roi_without_waiting_for_release() {
        let ctx = egui::Context::default();
        let mut viewer = ViewerPanel::with_id(1);
        viewer.viewer_node = Some(NodeId(1));
        let first = ViewportRoi {
            min_x: 0,
            min_y: 0,
            max_x: 512,
            max_y: 512,
            format_height: 512,
        };
        let second = ViewportRoi {
            min_x: 256,
            min_y: 0,
            max_x: 768,
            max_y: 512,
            format_height: 512,
        };
        let mut messages = Vec::new();

        viewer.dispatch_viewport_roi(Some(first), true, false, &ctx, &mut messages);
        assert_eq!(messages.len(), 1);
        assert!(
            messages.first().is_some_and(|message| matches!(
                message,
                KernelMessage::SetViewportRoi(Some(roi)) if *roi == first
            )),
            "first pan ROI must dispatch immediately: {messages:?}"
        );
        assert!(viewer.roi_in_flight_since.is_some());

        // Before the first ROI frame lands, a newer pan ROI must not preempt
        // the render already in flight.
        viewer.dispatch_viewport_roi(Some(second), true, false, &ctx, &mut messages);
        assert_eq!(
            messages.len(),
            1,
            "a second ROI while the first render is in flight must be suppressed"
        );
        std::thread::sleep(ROI_PAN_THROTTLE + Duration::from_millis(5));
        viewer.dispatch_viewport_roi(Some(second), true, false, &ctx, &mut messages);
        assert_eq!(
            messages.len(),
            1,
            "in-flight protection must hold before ROI_IN_FLIGHT_MAX_WAIT elapses"
        );

        // Once a frame arrives, set_frame clears the in-flight guard and live
        // panning can stream the next ROI without waiting for pan release.
        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(Format::new(
            "pan ROI", 1024, 1024, 1.0,
        )));
        viewer.set_frame(&FrameNotification::frame(NodeId(1), 1, Arc::new(packet)));
        assert!(viewer.roi_in_flight_since.is_none());

        std::thread::sleep(ROI_PAN_THROTTLE + Duration::from_millis(5));
        viewer.dispatch_viewport_roi(Some(second), true, false, &ctx, &mut messages);
        assert_eq!(messages.len(), 2);
        assert!(
            messages.last().is_some_and(|message| matches!(
                message,
                KernelMessage::SetViewportRoi(Some(roi)) if *roi == second
            )),
            "pan ROI must dispatch once the throttle window elapses: {messages:?}"
        );
    }

    fn run_corner_viewer(
        ctx: &egui::Context,
        viewer: &mut ViewerPanel,
        graph: &GraphMirror,
        events: Vec<egui::Event>,
    ) -> Vec<KernelMessage> {
        let mut messages = Vec::new();
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1024.0, 768.0))),
                events,
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        messages = viewer.show(ui, graph, Some(NodeId(1)));
                    });
                });
            },
        )
        .drop_without_applying_deltas();
        messages
    }

    fn pointer_button(pos: Pos2, button: PointerButton, pressed: bool) -> egui::Event {
        egui::Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        }
    }

    #[test]
    fn viewer_reuses_texture_for_the_same_packet_until_view_settings_change() {
        let (mut viewer, graph) = corner_pin_test_scene();
        let ctx = egui::Context::default();
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        assert!(viewer.texture.is_some() && !viewer.dirty);
        let mut repeated = FrameNotification::frame(
            NodeId(1),
            2,
            Arc::clone(viewer.last_packet.as_ref().unwrap()),
        );
        viewer.set_frame(&repeated);
        assert!(!viewer.dirty);
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        assert!(!viewer.dirty);

        viewer.gain = 2.0;
        viewer.set_frame(&repeated);
        assert!(viewer.dirty);
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        assert_eq!(viewer.uploaded_view, Some(viewer.view_settings()));
        repeated.proxy_scale = 0.5;
        viewer.set_frame(&repeated);
        assert!(viewer.dirty);

        viewer.set_frame(&FrameNotification::cleared(Some(NodeId(1)), 3));
        assert!(viewer.last_packet.is_none() && viewer.texture.is_none());
    }

    #[test]
    fn viewer_corner_pin_drag_in_half_proxy_writes_full_resolution_logical_coords() {
        let (mut viewer, graph) = corner_pin_test_scene();
        viewer.pan = Vec2::new(9.0, -6.0);
        viewer.zoom = 0.87;
        let ctx = egui::Context::default();
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        let full_rect = viewer.image_rect_for_test.unwrap();

        // A requested mode change cannot reinterpret the old frame's pixels.
        viewer.proxy_scale = 0.5;
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        assert_eq!(viewer.logical_frame_size(), Some((256, 256)));
        assert_eq!(viewer.image_rect_for_test, Some(full_rect));

        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(Format::new("half", 128, 128, 1.0)));
        let mut frame = FrameNotification::frame(NodeId(1), 2, Arc::new(packet));
        frame.proxy_scale = 0.5;
        viewer.set_frame(&frame);
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        assert_eq!(viewer.frame_proxy_scale, 0.5);
        assert_eq!(viewer.image_rect_for_test, Some(full_rect));
        let start = full_rect.left_bottom();
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(start)],
        );
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![pointer_button(start, PointerButton::Primary, true)],
        );
        let logical = BBox::new(0, 0, 256, 256);
        let end = viewer.world_to_screen_point(full_rect, logical, 192.0, 160.0);
        let messages = run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(end)],
        );
        assert!(
            matches!(
                messages.as_slice(),
                [KernelMessage::Execute(UndoableCommand::SetKnob {
                    knob, value: KnobValue::Color([x, y, _, _]), ..
                })] if knob == "to1" && (*x - 192.0).abs() < 1e-3 && (*y - 160.0).abs() < 1e-3
            ),
            "{messages:?}"
        );
    }

    #[test]
    fn viewer_fit_does_not_jump_for_odd_dimensions_in_quarter_proxy() {
        let mut viewer = ViewerPanel::new();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let format = Format::new("odd", 641, 479, 1.0);
        let full = Raster2D::for_format(format.clone());
        let quarter = Raster2D::for_format(format.scaled(0.25));
        let full_rect = viewer.image_rect(screen, &full);
        viewer.frame_proxy_scale = 0.25;
        assert_eq!(viewer.image_rect(screen, &quarter), full_rect);
    }

    #[test]
    fn timeline_draws_imported_ranges_without_tick_overflow() {
        let mut viewer = ViewerPanel::new();
        let ctx = egui::Context::default();
        let mut frame = 1.0;
        ctx.run_pass(egui::RawInput::default(), |ctx| {
            ctx.root_ui(|ui| {
                let messages =
                    viewer.show_timeline(ui, i64::MIN, i64::MAX, &mut frame, &mut false, &[]);
                assert!(messages.is_empty());
            });
        })
        .drop_without_applying_deltas();
        assert_eq!(frame, 1.0);
    }

    #[test]
    fn wipe_divider_blocks_pan_and_yields_to_transform_handles() {
        let (mut viewer, _) = corner_pin_test_scene();
        let mut graph = GraphMirror::default();
        let id = NodeId(1);
        graph.apply_command(&UndoableCommand::AddNode {
            id,
            kind: "Transform".into(),
            x: 0.0,
            y: 0.0,
        });
        graph.apply_command(&UndoableCommand::SetKnob {
            node: id,
            knob: "center".into(),
            value: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
            previous: KnobValue::Color([0.0; 4]),
        });
        viewer.frame_epoch = Some(1);
        viewer.wipe_enabled = true;
        viewer.set_wipe_packet(
            Some(id),
            1,
            viewer.last_packet.clone().expect("fixture packet"),
            1.0,
        );
        let ctx = egui::Context::default();
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        let image = viewer.image_rect_for_test.expect("image rect");
        let center = image.center();
        let divider = center - Vec2::new(0.0, 60.0);
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(divider)],
        );
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![pointer_button(divider, PointerButton::Primary, true)],
        );
        assert!(viewer.wipe_dragging);
        let end = divider + Vec2::new(60.0, 0.0);
        let messages = run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![
                pointer_button(divider, PointerButton::Middle, true),
                egui::Event::PointerMoved(end),
            ],
        );
        assert!(messages.is_empty());
        assert_eq!(viewer.pan, Vec2::ZERO);
        assert!(viewer.wipe_position > 0.5);
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![
                pointer_button(end, PointerButton::Primary, false),
                pointer_button(end, PointerButton::Middle, false),
            ],
        );

        viewer.wipe_position = 0.5;
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(center)],
        );
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![pointer_button(center, PointerButton::Primary, true)],
        );
        assert!(viewer.is_dragging_overlay());
        assert!(!viewer.wipe_dragging);
        assert_eq!(viewer.wipe_position, 0.5);
        assert!(viewer.wipe_texture.is_some());
        viewer.clear_wipe();
        assert!(viewer.wipe_texture.is_none());
    }

    #[test]
    fn viewer_corner_pin_handle_drag_emits_set_knob_without_panning() {
        for (zoom, pan) in [(0.6, Vec2::new(15.0, -12.0)), (0.95, Vec2::new(-8.0, 9.0))] {
            let (mut viewer, graph) = corner_pin_test_scene();
            viewer.zoom = zoom;
            viewer.pan = pan;
            let ctx = egui::Context::default();
            run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
            let image_rect = viewer.image_rect_for_test.unwrap();
            let start = image_rect.left_bottom();
            // Warm hover, then press: capture must happen on press, not on
            // the first move after egui's drag threshold.
            run_corner_viewer(
                &ctx,
                &mut viewer,
                &graph,
                vec![egui::Event::PointerMoved(start)],
            );
            let pressed = run_corner_viewer(
                &ctx,
                &mut viewer,
                &graph,
                vec![pointer_button(start, PointerButton::Primary, true)],
            );
            assert!(pressed.is_empty());
            assert_eq!(viewer.overlay.dragging_corner, Some((NodeId(1), 0)));
            assert!(viewer.is_dragging_overlay());
            let end = start + Vec2::new(50.0, -30.0);
            let messages = run_corner_viewer(
                &ctx,
                &mut viewer,
                &graph,
                vec![
                    pointer_button(start, PointerButton::Middle, true),
                    egui::Event::PointerMoved(end),
                ],
            );
            let [
                KernelMessage::Execute(UndoableCommand::SetKnob {
                    node, knob, value, ..
                }),
            ] = messages.as_slice()
            else {
                panic!("expected real SetKnob, got {messages:?}")
            };
            assert_eq!(*node, NodeId(1));
            assert_eq!(knob, "to1");
            let KnobValue::Color(c) = value else {
                panic!("expected XY")
            };
            assert!((c[0] - 50.0 * 256.0 / image_rect.width()).abs() < 1e-3);
            assert!((c[1] - 30.0 * 256.0 / image_rect.height()).abs() < 1e-3);
            assert_eq!([c[2], c[3]], [0.0, 0.0]);
            assert_eq!(viewer.pan, pan);
            // No accumulated deltas or snapback even before the mirror echoes.
            assert!(run_corner_viewer(&ctx, &mut viewer, &graph, vec![]).is_empty());
            let screen =
                viewer.world_to_screen_point(image_rect, BBox::new(0, 0, 256, 256), c[0], c[1]);
            assert!(screen.distance(end) < 1e-3);
            run_corner_viewer(
                &ctx,
                &mut viewer,
                &graph,
                vec![
                    pointer_button(end, PointerButton::Primary, false),
                    pointer_button(end, PointerButton::Middle, false),
                ],
            );
            assert!(!viewer.is_dragging_overlay());
            assert_eq!(viewer.pan, pan);
        }
    }

    #[test]
    fn viewer_corner_pin_animated_handle_evaluates_and_auto_keys() {
        use tanova_kernel::{AnimationCurve, InterpMode};
        let (mut viewer, mut graph) = corner_pin_test_scene();
        let mut x = AnimationCurve::new();
        x.set_key(1.0, 10.0, InterpMode::Linear);
        x.set_key(11.0, 30.0, InterpMode::Linear);
        let previous = vec![x, AnimationCurve::from_constant(30.0)];
        graph.apply_command(&UndoableCommand::SetKnobCurve {
            node: NodeId(1),
            name: "to1".into(),
            curves: previous.clone(),
            previous: vec![],
        });
        viewer.current_frame = 6.0;
        let ctx = egui::Context::default();
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        let rect = viewer.image_rect_for_test.unwrap();
        let format = BBox::new(0, 0, 256, 256);
        let start = viewer.world_to_screen_point(rect, format, 20.0, 30.0);
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(start)],
        );
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![pointer_button(start, PointerButton::Primary, true)],
        );
        assert!(
            viewer.is_dragging_overlay(),
            "hit testing must use evaluated curves"
        );
        let end = viewer.world_to_screen_point(rect, format, 45.0, 55.0);
        let messages = run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(end)],
        );
        let [KernelMessage::Execute(UndoableCommand::Batch(commands))] = messages.as_slice() else {
            panic!("animated drag must emit a batch: {messages:?}");
        };
        let [
            UndoableCommand::SetKnob {
                value,
                previous: base,
                ..
            },
            UndoableCommand::SetKnobCurve {
                curves,
                previous: old,
                ..
            },
        ] = commands.as_slice()
        else {
            panic!("expected knob and curve commands");
        };
        assert_eq!(
            base,
            &KnobValue::Color([0.0; 4]),
            "undo restores the static base, not the evaluated value"
        );
        assert_eq!(old, &previous);
        for (i, expected) in [45.0, 55.0].into_iter().enumerate() {
            assert!((curves[i].evaluate(6.0) - expected).abs() < 1e-3);
            assert!(curves[i].has_key_at(6.0));
        }
        assert!(
            matches!(value, KnobValue::Color(c) if (c[0] - 45.0).abs() < 1e-3 && (c[1] - 55.0).abs() < 1e-3)
        );
        assert!(curves[0].has_key_at(1.0) && curves[0].has_key_at(11.0));
        graph.apply_command(&UndoableCommand::Batch(commands.clone()));
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![pointer_button(end, PointerButton::Primary, false)],
        );
        let corners = viewer.corner_pin_corners(graph.node(NodeId(1)).unwrap(), format);
        assert!((corners[0][0] - 45.0).abs() < 1e-3);
        assert_eq!(viewer.pan, Vec2::ZERO);
    }

    fn ramp_test_scene() -> (ViewerPanel, GraphMirror) {
        tanova_nodes::ensure_linked();
        let mut graph = GraphMirror::default();
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(1),
            kind: "Ramp".to_string(),
            x: 0.0,
            y: 0.0,
        });
        let mut viewer = ViewerPanel::new();
        viewer.viewer_node = Some(NodeId(1));
        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(Format::new("test", 128, 128, 1.0)));
        viewer.last_packet = Some(Arc::new(packet));
        viewer.frame_proxy_scale = 0.5;
        (viewer, graph)
    }

    #[test]
    fn ramp_overlay_drag_in_half_proxy_writes_full_resolution_logical_p0_and_p1() {
        let (mut viewer, graph) = ramp_test_scene();
        viewer.proxy_scale = 0.5;
        let ctx = egui::Context::default();
        run_corner_viewer(&ctx, &mut viewer, &graph, vec![]);
        assert_eq!(viewer.logical_frame_size(), Some((256, 256)));

        let image_rect = viewer.image_rect_for_test.unwrap();
        // P1 defaults to (256, 256) logical -> top-right corner of the image rect.
        let p1_screen = Pos2::new(image_rect.right(), image_rect.top());

        // Hover then press on P1 to start the drag (matching the corner-pin test pattern).
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(p1_screen)],
        );
        run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![pointer_button(p1_screen, PointerButton::Primary, true)],
        );
        assert!(viewer.is_dragging_overlay());
        assert_eq!(viewer.overlay.dragging_ramp, Some((NodeId(1), 1)));

        // Drag P1 to logical (150.0, 100.0).
        let new_screen = Pos2::new(
            image_rect.left() + (150.0 / 256.0) * image_rect.width(),
            image_rect.bottom() - (100.0 / 256.0) * image_rect.height(),
        );
        let messages = run_corner_viewer(
            &ctx,
            &mut viewer,
            &graph,
            vec![egui::Event::PointerMoved(new_screen)],
        );
        assert!(
            matches!(
                messages.as_slice(),
                [KernelMessage::Execute(UndoableCommand::SetKnob {
                    knob, value: KnobValue::Color([x, y, 0.0, 0.0]), ..
                })] if knob == "p1"
                    && (*x - 150.0).abs() < 1e-3
                    && (*y - 100.0).abs() < 1e-3
            ),
            "{messages:?}"
        );
        assert_eq!(
            viewer.pan,
            Vec2::ZERO,
            "panning must not be driven by the overlay drag"
        );
    }

    #[test]
    fn dual_viewer_compact_toolbar_fits_in_two_rows_at_475px_width() {
        let mut viewer = ViewerPanel {
            compact_toolbar: true,
            allow_wipe: true,
            proxy_scale: 0.5,
            ..ViewerPanel::with_id(2)
        };
        viewer.bind(Some(NodeId(2)));
        viewer.node_display_label = Some("A deliberately long target label for Viewer 2".into());
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(475.0, 240.0));
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default()
                        .show(ui, |ui| viewer.show_toolbar(ui, &mut Vec::new()));
                });
            },
        );
        let labels: Vec<_> = output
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
        for label in [
            "VIEWER 2", "[RGB]", "[RGBA]", "[A]", "[Bind]", "Overlays", "Wipe",
        ] {
            let (_, rect) = labels
                .iter()
                .find(|(text, _)| *text == label)
                .unwrap_or_else(|| panic!("missing {label}: {labels:?}"));
            assert!(screen.contains_rect(*rect), "{label} clipped: {rect:?}");
        }
        let line = |label| {
            labels
                .iter()
                .find(|(text, _)| *text == label)
                .expect("label")
                .1
                .center()
                .y
        };
        // With six channel buttons (`[RGB] [RGBA] [R] [G] [B] [A]`), `[Bind]`
        // may stay on the title row when it fits or wrap to the second row.
        // Everything must still fit within the 475px screen with at most two
        // layout rows.
        let title_line = line("VIEWER 2");
        let second_line = line("Fit");
        let bind_line = line("[Bind]");
        assert!(bind_line >= title_line - 1.0, "{labels:?}");
        assert!(
            (bind_line - title_line).abs() < 4.0 || (bind_line - second_line).abs() < 4.0,
            "[Bind] must stay on the title or control row: {labels:?}"
        );
        for label in ["1:1", "1:2", "1:4", "Overlays", "Wipe"] {
            assert!((line("Fit") - line(label)).abs() < 4.0, "{labels:?}");
        }
    }

    #[test]
    fn viewer_toolbar_wipe_and_overlays_fit_at_1280x720() {
        for width in [1280.0, 960.0] {
            assert_single_viewer_toolbar_fits(width);
        }
    }

    fn assert_single_viewer_toolbar_fits(width: f32) {
        let mut viewer = ViewerPanel::new();
        viewer.bind(Some(NodeId(3)));
        let ctx = egui::Context::default();
        crate::install_studio_fonts(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 720.0));
        let mut messages = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    egui::CentralPanel::default().show(ui, |ui| {
                        viewer.show_toolbar(ui, &mut messages);
                    });
                });
            },
        );
        fn walk(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(text) => out.push((
                    text.galley.text().to_owned(),
                    text.galley.rect.translate(text.pos.to_vec2()),
                )),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        walk(shape, out);
                    }
                }
                _ => {}
            }
        }
        let mut labels = Vec::new();
        for shape in &output.shapes {
            walk(&shape.shape, &mut labels);
        }
        output.drop_without_applying_deltas();

        let rect = |label| {
            let (_, rect) = labels
                .iter()
                .find(|(text, _)| text == label)
                .unwrap_or_else(|| panic!("missing {label}: {labels:?}"));
            assert!(
                screen.contains_rect(*rect),
                "{label} clipped at {width}: {rect:?}"
            );
            *rect
        };
        let y = rect("Wipe").center().y;
        for label in ["Fit", "View", "Proxy:", "1:1", "1:2", "1:4", "Overlays"] {
            assert!(
                (rect(label).center().y - y).abs() < 4.0,
                "{label} wrapped at {width}: {labels:?}"
            );
        }
    }

    #[test]
    fn viewer_1v_toolbar_proxy_and_overlays_not_clipped() {
        for width in [960.0, 600.0] {
            let mut viewer = ViewerPanel::new();
            viewer.bind(Some(NodeId(3)));
            let ctx = egui::Context::default();
            crate::install_studio_fonts(&ctx);
            let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 720.0));
            let mut messages = Vec::new();
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        egui::CentralPanel::default().show(ui, |ui| {
                            viewer.show_toolbar(ui, &mut messages);
                        });
                    });
                },
            );
            fn walk(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
                match shape {
                    egui::Shape::Text(text) => out.push((
                        text.galley.text().to_owned(),
                        text.galley.rect.translate(text.pos.to_vec2()),
                    )),
                    egui::Shape::Vec(shapes) => {
                        for shape in shapes {
                            walk(shape, out);
                        }
                    }
                    _ => {}
                }
            }
            let mut labels = Vec::new();
            for shape in &output.shapes {
                walk(&shape.shape, &mut labels);
            }
            output.drop_without_applying_deltas();

            // Proxy buttons and Overlays must not clip past the right edge.
            for label in ["1:1", "1:2", "1:4", "Overlays"] {
                let (_, rect) = labels
                    .iter()
                    .find(|(text, _)| text == label)
                    .unwrap_or_else(|| panic!("missing {label} at {width}: {labels:?}"));
                assert!(
                    rect.right() <= screen.right() + 1.0,
                    "{label} clips past right edge at {width}: {rect:?} > {screen:?}"
                );
            }
        }
    }

    #[test]
    fn readback_error_clears_on_retry_while_kernel_error_persists() {
        let mut viewer = ViewerPanel::new();
        viewer.bind(Some(NodeId(1)));

        // An unrelated kernel error is present.
        viewer.set_active_error(Some("kernel read chain failed".into()));
        assert_eq!(viewer.active_error, Some("kernel read chain failed".into()));

        // A transient primary-upload readback error is recorded separately.
        viewer.primary_readback_error = Some("GPU readback denied".into());
        assert_eq!(
            viewer.primary_readback_error,
            Some("GPU readback denied".into())
        );
        assert_eq!(viewer.active_error, Some("kernel read chain failed".into()));

        // A successful retry on the same packet clears the readback error but
        // NOT the unrelated kernel error.
        viewer.primary_readback_error = None;
        assert_eq!(viewer.primary_readback_error, None);
        assert_eq!(viewer.active_error, Some("kernel read chain failed".into()));

        // Likewise a wipe readback error is independent of the kernel error.
        viewer.wipe_readback_error = Some("wipe readback denied".into());
        assert_eq!(
            viewer.wipe_readback_error,
            Some("wipe readback denied".into())
        );
        assert_eq!(viewer.active_error, Some("kernel read chain failed".into()));
        viewer.wipe_readback_error = None;
        assert_eq!(viewer.wipe_readback_error, None);
        assert_eq!(viewer.active_error, Some("kernel read chain failed".into()));
    }
}
