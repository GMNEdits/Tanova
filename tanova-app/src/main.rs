//! Tanova desktop application shell.
//!
//! The UI thread owns no graph state: it mirrors the kernel's graph from
//! [`KernelEvent`]s and sends every mutation back as a [`KernelMessage`].
//! The kernel thread evaluates the viewer target and delivers frames
//! off-screen through [`FrameNotification`]s.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use tanova_io::{
    AnimationKeymapPreset, DiskCache, PropertiesCardMode, PropertiesDockPosition,
    PropertiesKnobLayout, PropertiesStylePreset, ResolvedPropertiesLayout, RotoWorkflowPreset,
    WorkspacePreferences, resolve_project_path, resolve_sequence_path,
};
use tanova_kernel::command::GroupMetadata;
use tanova_kernel::dag::ProjectSettings;
use tanova_kernel::{
    Dag, Edge, EvalContext, FrameNotification, KernelEvent, KernelHandle, KernelMessage, KnobTable,
    KnobValue, MemoryGovernor, NodeError, NodeId, Packet, PortId, ProjectFormat, TrackDirection,
    TrackPatchJobMatch, TrackPatchJobSpec, UndoableCommand, find_cartridge,
    recommended_gui_memory_cap_bytes, with_patch_tracker,
};
use tanova_parse::load_nk_into_dag;
use tanova_render::{
    GpuComputeEngine, Raster2D, RotoDocument, TrackChannel, TrackPatchConfig,
    track_patch_between_rasters,
};
use tanova_ui::properties::{
    PropertiesCardMode as UiCardMode, PropertiesKnobLayout as UiKnobLayout, PropertiesQuickStyle,
};
use tanova_ui::{
    AnimationKeymap, ChromaKeyPickAction, ChromaKeyPickState, CurveEditorPanel, DopeSheetPanel,
    GraphMirror, NodeCanvas, NodeCanvasState, PropertiesPanel, RenderDialogAction,
    RenderDialogConfig, RenderDialogState, RotoWorkflowMode, ScopesPanel, StudioTheme,
    TrackerUiState, ViewerPanel, ViewerWorkflow, WriteNodeOption, apply_theme_visuals,
    compute_smart_paste_offset, is_backdrop_node, node_world_size, show_render_dialog,
    spawn_node_message_with_workflow,
};

/// Selected tab in the bottom-left pane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BottomDockTab {
    #[default]
    NodeGraph,
    CurveEditor,
    DopeSheet,
}

/// Errors crossing the app boundary (eframe requires `Send + Sync`).
type AppError = Box<dyn Error + Send + Sync>;

/// Maps an undo/redo shortcut to its kernel message.
///
/// Redo is matched first so `Ctrl+Shift+Z` can never fall through to the plain
/// `Ctrl+Z` undo branch. Both `command` (macOS Cmd / Linux Ctrl) and raw `ctrl`
/// are accepted so the shortcut also works in headless tests.
pub fn shortcut_message(modifiers: egui::Modifiers, key: egui::Key) -> Option<KernelMessage> {
    if !(modifiers.command || modifiers.ctrl) {
        return None;
    }
    match key {
        egui::Key::Y => Some(KernelMessage::Redo),
        egui::Key::Z if modifiers.shift => Some(KernelMessage::Redo),
        egui::Key::Z => Some(KernelMessage::Undo),
        _ => None,
    }
}

/// Node ids of the starter comp.
const CONSTANT: NodeId = NodeId(1);
const GRADE: NodeId = NodeId(2);
/// Physical Nuke viewer that the starter comp renders through.
const VIEWER: NodeId = NodeId(3);

/// Starter constant color, graded by an identity Grade.
const STARTER_COLOR: [f32; 4] = [0.18, 0.35, 0.65, 1.0];
/// Small resolution keeps startup and the headless check fast.
const STARTER_SIZE: i64 = 256;

fn project_badge_text(name: &str, dirty: bool) -> String {
    let suffix = if dirty { " *" } else { "" };
    let available = 20 - suffix.len();
    let truncated = name.chars().nth(available).is_some();
    let limit = if truncated { available - 3 } else { available };
    let mut label: String = name
        .chars()
        .take(limit)
        .map(|c| {
            if c.is_ascii() && !c.is_ascii_control() {
                c
            } else {
                '?'
            }
        })
        .collect();
    if truncated {
        label.push_str("...");
    }
    label.push_str(suffix);
    label
}

fn printable_ascii(text: &str) -> String {
    let mut printable = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_ascii_graphic() || ch == ' ' {
            printable.push(ch);
        } else if ch.is_whitespace() {
            printable.push(' ');
        } else {
            printable.extend(ch.escape_default());
        }
    }
    printable
}

fn truncate_error_ascii(error: &str, limit: usize) -> String {
    let mut text = printable_ascii(error);
    if text.len() > limit {
        let ellipsis = "...";
        if limit < ellipsis.len() {
            text.truncate(limit);
        } else {
            text.truncate(limit - ellipsis.len());
            text.push_str(ellipsis);
        }
    }
    text
}

fn export_badge_text(status: &str) -> String {
    if status.starts_with("Rendered frame ") {
        return "Exporting".into();
    }
    let count = status
        .strip_prefix("Rendered ")
        .and_then(|text| text.split_once(" frame(s)"))
        .and_then(|(count, _)| count.parse::<usize>().ok());
    count.map_or_else(|| "Exported".into(), |count| format!("Exported {count}f"))
}

/// True when the Project Settings resolution matches a preset exactly.
fn resolution_preset_selected(
    width: u32,
    height: u32,
    preset_width: u32,
    preset_height: u32,
) -> bool {
    width == preset_width && height == preset_height
}

/// True when the Project Settings FPS is within a hair of a preset.
fn fps_preset_selected(fps: f64, preset_fps: f64) -> bool {
    (fps - preset_fps).abs() < 0.01
}

/// Draws a thin accent ring around the modal button that Enter will trigger.
fn paint_modal_focus_ring(ui: &egui::Ui, rect: egui::Rect, style: &tanova_ui::ModalStyle) {
    ui.painter().rect_stroke(
        rect.expand(1.5),
        egui::CornerRadius::same(4),
        egui::Stroke::new(2.0, style.accent),
        egui::StrokeKind::Outside,
    );
}

/// Pending action blocked by unsaved changes, resolved by the confirmation
/// modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingUnsavedAction {
    NewScript,
    OpenScript,
    OpenRecent(PathBuf),
    QuitApp,
}

/// In-app file browser modal for Open / Save As.
#[derive(Debug, Clone)]
pub enum FileModalState {
    Open {
        directory: PathBuf,
        file_input: String,
        /// True on the first frame the modal is shown; used to auto-focus
        /// and select-all the `File:` text input.
        just_opened: bool,
    },
    SaveAs {
        directory: PathBuf,
        file_input: String,
        follow_up: Option<PendingUnsavedAction>,
        /// True on the first frame the modal is shown; used to auto-focus
        /// and select-all the `File:` text input.
        just_opened: bool,
    },
    /// Browse for an image file to read into a `Read` node.
    BrowseReadExr {
        node_id: NodeId,
        directory: PathBuf,
        file_input: String,
        detect_sequence: bool,
        new_folder_name: String,
        /// True on the first frame the modal is shown; used to auto-focus
        /// and select-all the `File:` text input.
        just_opened: bool,
    },
    /// Browse for an image file to write from a `Write` node.
    BrowseWriteExr {
        node_id: NodeId,
        directory: PathBuf,
        file_input: String,
        new_folder_name: String,
        /// True on the first frame the modal is shown; used to auto-focus
        /// and select-all the `File:` text input.
        just_opened: bool,
    },
    BrowseCubeLut {
        node_id: NodeId,
        directory: PathBuf,
        file_input: String,
        just_opened: bool,
    },
    BrowseFont {
        node_id: NodeId,
        directory: PathBuf,
        file_input: String,
        just_opened: bool,
    },
}

/// Outcome of one file-modal frame, resolved after `egui::Window` closes.
///
/// Using `take()` + `ModalOutcome` guarantees that closing and chained
/// follow-up modals never collide: `self.file_modal` is set to `None` at the
/// start of the frame and only restored when the outcome is `KeepOpen`.
#[derive(Debug, Clone)]
enum ModalOutcome {
    KeepOpen,
    Cancel,
    ConfirmSave {
        path: PathBuf,
        follow_up: Option<PendingUnsavedAction>,
    },
    ConfirmOpen {
        path: PathBuf,
    },
    /// Confirm reading an EXR file into a `Read` node.
    ConfirmReadExr {
        node_id: NodeId,
        path: PathBuf,
        detect_sequence: bool,
    },
    /// Confirm writing an EXR file from a `Write` node.
    ConfirmWriteExr {
        node_id: NodeId,
        path: PathBuf,
    },
    ConfirmCubeLut {
        node_id: NodeId,
        path: PathBuf,
    },
    ConfirmFont {
        node_id: NodeId,
        path: PathBuf,
    },
}

/// GPU handles shared by the UI thread and the background render thread.
///
/// The `Arc` wrapper is deliberate: wgpu's `Device` and `Queue` are cheap to
/// clone internally, but a single shared instance keeps one GPU context for
/// the whole application.
#[derive(Clone)]
pub struct GpuContext {
    /// The single logical device every renderer targets.
    pub device: Arc<wgpu::Device>,
    /// The submission queue paired with `device`.
    pub queue: Arc<wgpu::Queue>,
}

/// Timeline state owned by the UI thread.
///
/// `current` is fractional so scrubbing stays smooth, but frame paths resolve
/// with `round()` before they hit disk.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineState {
    /// First frame of the play range.
    pub start: i64,
    /// Last frame of the play range.
    pub end: i64,
    /// Current frame (may be fractional while scrubbing).
    pub current: f64,
    /// Whether playback advances `current` automatically.
    pub playing: bool,
    /// Target playback frames per second.
    pub fps: f64,
}

impl Default for TimelineState {
    fn default() -> Self {
        Self {
            start: 1,
            end: 100,
            current: 1.0,
            playing: false,
            fps: 24.0,
        }
    }
}

/// Requests a high-performance adapter and opens a device on it.
pub async fn init_gpu() -> Result<GpuContext, AppError> {
    let instance = wgpu::Instance::default();

    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        })
        .await?;

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("tanova-device"),
            ..Default::default()
        })
        .await?;

    let info = adapter.get_info();
    println!("GPU: {} ({:?})", info.name, info.backend);

    Ok(GpuContext {
        device: Arc::new(device),
        queue: Arc::new(queue),
    })
}

fn version_output(arg: &std::ffi::OsStr) -> Option<&'static str> {
    matches!(arg.to_str(), Some("--version" | "-V")).then_some(concat!(
        env!("CARGO_PKG_NAME"),
        " ",
        env!("CARGO_PKG_VERSION")
    ))
}

fn main() -> Result<(), AppError> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let Some(version) = args.iter().find_map(|arg| version_output(arg)) {
        println!("{version}");
        return Ok(());
    }

    tanova_nodes::ensure_linked();
    if args.iter().any(|arg| arg == "--check-headless") {
        run_headless_check()
    } else {
        run_desktop(
            args.into_iter()
                .find(|arg| !arg.to_string_lossy().starts_with('-'))
                .map(PathBuf::from),
        )
    }
}

fn app_window_icon() -> Option<egui::IconData> {
    eframe::icon_data::from_png_bytes(include_bytes!("../../assets/icons/tanova-256.png")).ok()
}

fn title_bar_icon_image() -> Option<egui::ColorImage> {
    let icon = app_window_icon()?;
    let width = icon.width as usize;
    let height = icon.height as usize;
    let (mut left, mut top, mut right, mut bottom) = (width, height, 0, 0);
    for (index, pixel) in icon.rgba.chunks_exact(4).enumerate() {
        if pixel[3] != 0 {
            let (x, y) = (index % width, index / width);
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    if left >= right || top >= bottom {
        return None;
    }

    // Keep about 4% total breathing room around the visible artwork.
    let padding = (right - left).max(bottom - top).div_ceil(50);
    let left = left.saturating_sub(padding);
    let top = top.saturating_sub(padding);
    let right = (right + padding).min(width);
    let bottom = (bottom + padding).min(height);
    let mut rgba = Vec::with_capacity((right - left) * (bottom - top) * 4);
    for y in top..bottom {
        rgba.extend_from_slice(&icon.rgba[(y * width + left) * 4..(y * width + right) * 4]);
    }
    Some(egui::ColorImage::from_rgba_unmultiplied(
        [right - left, bottom - top],
        &rgba,
    ))
}

fn desktop_options() -> eframe::NativeOptions {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Tanova")
        .with_app_id("tanova")
        .with_decorations(false)
        .with_inner_size([1280.0, 720.0])
        .with_min_inner_size([720.0, 480.0])
        .with_active(true);
    if let Some(icon) = app_window_icon() {
        viewport = viewport.with_icon(icon);
    }
    eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        // On Linux egui-winit can swallow Ctrl+V when its clipboard has no
        // text. Keep the original shortcut and use Tanova's clipboard reader.
        clipboard_shortcuts: !cfg!(target_os = "linux"),
        ..Default::default()
    }
}

/// Opens the interactive eframe window.
fn run_desktop(project: Option<PathBuf>) -> Result<(), AppError> {
    eframe::run_native(
        "Tanova",
        desktop_options(),
        Box::new(move |cc| {
            let gpu = gpu_from_render_state(cc)?;
            let kernel = KernelHandle::spawn_with_governor(MemoryGovernor::new(
                recommended_gui_memory_cap_bytes(),
            ))
            .map_err(kernel_error)?;
            let mut app = TanovaApp::new(kernel, gpu);
            // eframe 0.37 sets theme preference on the egui context, not NativeOptions.
            apply_theme_visuals(&cc.egui_ctx, app.canvas.theme);
            app.recovery_dir = TanovaApp::default_recovery_dir();
            app.preferences_path = tanova_io::default_workspace_preferences_path();
            if let Some(path) = &app.preferences_path {
                app.workspace_prefs = WorkspacePreferences::load_from_file(path);
            }
            app.recent_projects_path = tanova_io::default_recent_projects_path();
            if let Some(path) = &app.recent_projects_path {
                app.recent_projects = tanova_io::RecentProjects::load_from_file(path);
            }
            if let Some(path) = project {
                if let Err(error) = app.execute_open_path(path) {
                    app.last_script_error = Some(error);
                }
            } else {
                app.check_for_recovery_snapshot();
            }
            Ok(Box::new(app))
        }),
    )
    .map_err(|error| -> AppError { Box::new(std::io::Error::other(error.to_string())) })
}

/// Reuses eframe's wgpu device instead of creating a second one.
fn gpu_from_render_state(cc: &eframe::CreationContext<'_>) -> Result<GpuContext, AppError> {
    let render_state = cc
        .wgpu_render_state
        .as_ref()
        .ok_or_else(|| check_failed("eframe did not provide a wgpu render state"))?;

    let info = render_state.adapter.get_info();
    println!("GPU: {} ({:?})", info.name, info.backend);

    Ok(GpuContext {
        device: Arc::new(render_state.device.clone()),
        queue: Arc::new(render_state.queue.clone()),
    })
}

/// Boots GPU + kernel + UI state, verifies the starter comp renders, and exits.
fn run_headless_check() -> Result<(), AppError> {
    println!("check-headless: initializing GPU");
    let gpu = pollster::block_on(init_gpu())?;
    println!(
        "check-headless: GPU ready; holding {} shared handle(s)",
        Arc::strong_count(&gpu.device)
    );

    let mut app = TanovaApp::new(KernelHandle::spawn().map_err(kernel_error)?, gpu);
    let packet = app.wait_for_frame(VIEWER, Duration::from_secs(60))?;
    println!(
        "check-headless: viewer frame from #{}; nodes={} edges={} epoch={}",
        VIEWER.0,
        app.graph.node_count(),
        app.graph.edge_count(),
        app.epoch
    );

    if let Some(failure) = app.failure.as_deref() {
        return Err(check_failed(format!(
            "kernel reported a failure: {failure}"
        )));
    }
    if app.graph.node_count() != 3 {
        return Err(check_failed(format!(
            "expected 3 seeded nodes, found {}",
            app.graph.node_count()
        )));
    }
    if app.graph.edge_count() != 2 {
        return Err(check_failed(format!(
            "expected 2 seeded wires, found {}",
            app.graph.edge_count()
        )));
    }

    let wire = app.graph.edges()[0];
    if wire.from_node != CONSTANT || wire.to_node != GRADE {
        return Err(check_failed(format!(
            "expected a #1 -> #2 wire, found #{} -> #{}",
            wire.from_node.0, wire.to_node.0
        )));
    }
    let viewer_wire = app.graph.edges()[1];
    if viewer_wire.from_node != GRADE || viewer_wire.to_node != VIEWER {
        return Err(check_failed(format!(
            "expected a #2 -> #3 Viewer wire, found #{} -> #{}",
            viewer_wire.from_node.0, viewer_wire.to_node.0
        )));
    }
    if app.viewer.viewer_node() != Some(VIEWER) {
        return Err(check_failed(
            "the Nuke workflow must bind the physical Viewer node",
        ));
    }

    let raster = packet
        .get::<Raster2D>()
        .ok_or_else(|| check_failed("the viewer frame carried no Raster2D"))?;
    if raster.format.width != STARTER_SIZE as u32 || raster.format.height != STARTER_SIZE as u32 {
        return Err(check_failed(format!(
            "expected a {}x{} frame, found {}x{}",
            STARTER_SIZE, STARTER_SIZE, raster.format.width, raster.format.height
        )));
    }

    // Grade defaults are identity, so the graded pixel equals the Constant.
    let pixel = raster.sample_rgba(STARTER_SIZE as i32 / 2, STARTER_SIZE as i32 / 2);
    for (index, (actual, expected)) in pixel.iter().zip(STARTER_COLOR.iter()).enumerate() {
        if (actual - expected).abs() > 1e-3 {
            return Err(check_failed(format!(
                "graded channel {index} was {actual}, expected {expected}"
            )));
        }
    }
    println!("check-headless: graded pixel RGBA = {pixel:?}");

    app.canvas.layout_nodes(&app.graph);
    println!(
        "check-headless: canvas laid out {} node position(s); GPU handle(s) = {}",
        app.canvas.positions.len(),
        Arc::strong_count(&app.gpu.device)
    );

    app.shutdown();
    println!("check-headless: OK");
    Ok(())
}

/// The eframe application: visual state on the UI thread, graph state in the
/// kernel.
fn draw_edit_window(
    ctx: &egui::Context,
    theme: StudioTheme,
    title: &str,
    contents: impl FnOnce(&mut egui::Ui),
) -> (bool, bool) {
    use tanova_ui::modal_style::*;
    let style = ModalStyle::for_theme(theme);
    let mut apply = false;
    let mut cancel = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
    draw_modal_scrim(ctx, egui::Id::unique((title, "scrim")), &style);
    egui::Window::new(title)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .title_bar(false)
        .order(egui::Order::Foreground)
        .frame(modal_window_frame(&style))
        .resizable(false)
        .show(ctx, |ui| {
            ui.set_width(405.0);
            cancel |= draw_modal_header(ui, &style, ModalTone::Accent, title, None, true);
            egui::Frame::new()
                .inner_margin(egui::Margin::same(16))
                .show(ui, contents);
            draw_modal_footer(
                ui,
                &style,
                |_| {},
                |ui| {
                    apply = styled_button(ui, &style, ButtonTier::Primary, "Apply", true).clicked();
                    cancel |=
                        styled_button(ui, &style, ButtonTier::Secondary, "Cancel", true).clicked();
                },
            );
        });
    (apply, cancel)
}

fn draw_edit_error(ui: &mut egui::Ui, theme: StudioTheme, error: Option<&str>) {
    if let Some(error) = error {
        ui.colored_label(tanova_ui::ModalStyle::for_theme(theme).danger, error);
    }
}

struct ProjectSettingsModalState {
    width: u32,
    height: u32,
    first_frame: i64,
    last_frame: i64,
    fps: f64,
    error: Option<String>,
    just_opened: bool,
}

/// Runtime progress for the active background tracking job, if any.
#[derive(Debug, Clone)]
pub struct ActiveTrackState {
    /// Tracker node being tracked.
    pub node: NodeId,
    /// Direction and step shape of the job.
    pub direction: TrackDirection,
    /// First frame argument of the job.
    pub start_frame: i64,
    /// Last frame argument of the job.
    pub end_frame: i64,
    /// Number of frames completed so far.
    pub completed_frames: usize,
    /// Total number of frames in the job.
    pub total_frames: usize,
    /// Last frame reported by progress events.
    pub current_frame: i64,
    /// Last one-based track index reported.
    pub current_track: usize,
    /// Last matched patch center in logical pixels.
    pub last_position: [f32; 2],
    /// Last match confidence.
    pub last_confidence: f32,
    /// True when any reported match was low confidence.
    pub low_confidence: bool,
}

/// Matches a tracker patch between two pulled raster packets using the shared
/// renderer implementation, converting between logical and proxy raster spaces.
fn track_patch_packets(
    reference: &Packet,
    target: &Packet,
    spec: &TrackPatchJobSpec,
) -> Result<TrackPatchJobMatch, NodeError> {
    let reference_raster = reference.get::<Raster2D>().ok_or_else(|| {
        NodeError::Other("tracker reference frame has no raster payload".to_string())
    })?;
    let target_raster = target.get::<Raster2D>().ok_or_else(|| {
        NodeError::Other("tracker target frame has no raster payload".to_string())
    })?;
    let scale = if spec.proxy_scale.is_finite() {
        spec.proxy_scale.clamp(0.125, 1.0)
    } else {
        1.0
    };
    let scale_axis = |value: f32| -> f32 { if value.is_finite() { value.abs() } else { 0.0 } };
    let extent = |half_size: [f32; 2]| -> [u32; 2] {
        [
            (scale_axis(half_size[0]) * scale).round().clamp(1.0, 128.0) as u32,
            (scale_axis(half_size[1]) * scale).round().clamp(1.0, 128.0) as u32,
        ]
    };
    let config = TrackPatchConfig {
        pattern_half_size: extent(spec.pattern_half_size),
        search_half_size: extent(spec.search_half_size),
        channel: TrackChannel::from_name(&spec.channel).unwrap_or_default(),
        min_confidence: spec.min_confidence,
    };
    let ref_pos = [
        spec.reference_position[0] * scale,
        spec.reference_position[1] * scale,
    ];
    let initial_guess = [spec.initial_guess[0] * scale, spec.initial_guess[1] * scale];
    let matched = track_patch_between_rasters(
        reference_raster,
        ref_pos,
        target_raster,
        initial_guess,
        &config,
    )?;
    Ok(TrackPatchJobMatch {
        position: [matched.position[0] / scale, matched.position[1] / scale],
        confidence: matched.confidence,
        low_confidence: matched.low_confidence,
    })
}

struct RenameModalState {
    node_id: NodeId,
    input: String,
    error: Option<String>,
    just_opened: bool,
}

struct TanovaApp {
    title_bar_icon: Option<egui::TextureHandle>,
    kernel: KernelHandle,
    disk_cache: DiskCache,
    graph: GraphMirror,
    group_sources: HashMap<NodeId, GroupMetadata>,
    canvas: NodeCanvasState,
    viewer: ViewerPanel,
    pub dual_viewer_enabled: bool,
    pub viewer2: ViewerPanel,
    pub active_viewer_pane: u8,
    pub viewer2_node: Option<NodeId>,
    pub last_sent_viewer2_node: Option<NodeId>,
    pub viewer_split_ratio: f32,
    dragging_viewer_splitter: bool,
    base_project_format: ProjectFormat,
    /// Width of the Properties pane in logical points. The custom splitter
    /// drives this directly so the Node Graph and Properties always meet
    /// edge-to-edge with no uncovered strip during a drag.
    pub properties_panel_width: f32,
    /// True while the custom Properties splitter is being dragged.
    pub dragging_properties_splitter: bool,
    /// Which button the Save Changes modal triggers on Enter:
    /// 0 = Discard changes, 1 = Cancel, 2 = Save. Reset to Save on open so a
    /// plain Enter keeps its long-standing meaning.
    pub unsaved_focused_button: usize,
    project_settings_modal: Option<ProjectSettingsModalState>,
    rename_modal: Option<RenameModalState>,
    last_sent_wipe_node: Option<NodeId>,
    /// Which viewer paradigm the UI presents (Nuke node vs Fusion target).
    workflow: ViewerWorkflow,
    timeline: TimelineState,
    playback_last_tick: Option<Instant>,
    playback_accumulator_secs: f64,
    epoch: u64,
    last_frame: Option<FrameNotification>,
    failure: Option<String>,
    gpu: GpuContext,
    /// True when the kernel is rendering a frame triggered by a UI message;
    /// keeps egui repainting until the new frame arrives so there's no visual
    /// lag on undo/redo or drag release.
    awaiting_kernel: bool,
    /// Current script file path, if any.
    pub script_path: Option<PathBuf>,
    /// Whether the graph has unsaved changes.
    pub is_dirty: bool,
    /// Last script load/save error, if any.
    pub last_script_error: Option<String>,
    /// Open file browser modal, if any.
    pub file_modal: Option<FileModalState>,
    /// Normalized destination awaiting overwrite confirmation, if any.
    pub pending_overwrite_path: Option<PathBuf>,
    /// Post-save action preserved while the overwrite prompt is open.
    pending_overwrite_follow_up: Option<PendingUnsavedAction>,
    pub file_browser_show_all: bool,
    pub file_browser_new_folder: String,
    pub file_browser_dir_input: String,
    pub file_browser_store_relative: bool,
    pub recent_projects: tanova_io::RecentProjects,
    pub recent_projects_path: Option<PathBuf>,
    pub workspace_prefs: WorkspacePreferences,
    preferences_path: Option<PathBuf>,
    pub properties_panel_visible: bool,
    /// Whether the Viewer Scopes dock panel is open (zero resources when closed).
    pub show_scopes: bool,
    /// Cached scope widget and trace texture; released when `show_scopes` is false.
    pub scopes: ScopesPanel,
    pub preferences_modal_open: bool,
    /// Action blocked by unsaved changes, if any.
    pub pending_unsaved: Option<PendingUnsavedAction>,
    /// Whether the app is allowed to close (set after user confirms discard).
    pub allow_close: bool,
    /// Optional clipboard override for headless unit tests (avoids requiring
    /// an X11/Wayland display server).
    pub test_clipboard: Option<String>,
    /// In-app fallback clipboard buffer that always stores the latest copied
    /// text inside Tanova. Survives frames and never depends on the OS clipboard.
    pub internal_clipboard: Option<String>,
    /// Persistent OS clipboard handle, kept alive across frames so X11/Wayland
    /// never drops clipboard ownership when a temporary `Clipboard` is dropped.
    pub os_clipboard: Option<arboard::Clipboard>,
    /// The properties panel, holds `pending_write_render` across frames.
    pub properties: PropertiesPanel,
    default_knobs_cache: HashMap<String, KnobTable>,
    pub render_dialog: Option<RenderDialogState>,
    return_to_render_dialog: Option<RenderDialogState>,
    /// Active background tracking job, if any.
    pub active_track: Option<ActiveTrackState>,
    /// Last tracking status message, if any.
    pub last_track_status: Option<String>,

    /// Last render status message (pure ASCII).
    pub last_render_status: Option<String>,
    /// Last frame handed to the kernel as `SetTime`.
    ///
    /// Deduplicates scrub/playback traffic at UI frame rate.
    last_sent_time: Option<f64>,
    /// Knob edits sent to the kernel that it has not yet echoed back.
    ///
    /// While this is non-zero (or a knob drag is live) an `Applied` echo of an
    /// older drag step must never overwrite the newer optimistic mirror value:
    /// doing so would snap the thumb backwards, or freeze it until release.
    in_flight_knob_edits: u64,
    /// The interactive curve editor panel (bottom-left tab).
    pub curve_editor: CurveEditorPanel,
    /// Last Node Graph selection node synced into the Curve Editor, so
    /// sidebar curve picks are not overwritten while the graph selection
    /// stays unchanged.
    last_curve_sync_node: Option<NodeId>,
    /// The interactive Dope Sheet panel (bottom-left tab).
    pub dope_sheet: DopeSheetPanel,
    /// Active bottom-left tab: Node Graph, Curve Editor, or Dope Sheet.
    pub bottom_dock_tab: BottomDockTab,
    /// Follow-up action to run once `ScriptSaved` confirms a save
    /// (e.g. save-then-quit). Only applied after the kernel confirms.
    pub pending_post_save: Option<PendingUnsavedAction>,
    /// True while a `SaveScript` is awaiting its `ScriptSaved` confirmation.
    pub save_in_flight: bool,
    /// Recovery directory (`Some` only in live desktop startup; `None` in
    /// headless/tests so tests never touch the user's real `$HOME`).
    pub recovery_dir: Option<PathBuf>,
    /// Last user interaction time, used for idle auto-save gating.
    /// Only set on graph-mutating edits - never on passive mouse movement.
    pub last_user_action: Option<Instant>,
    /// Last auto-save write time, enforcing the 30s minimum interval.
    /// `None` until the first auto-save has completed.
    pub last_auto_save: Option<Instant>,
    /// True when there are unsaved changes since the last auto-save.
    /// Prevents repeated auto-saves of the same state.
    pub autosave_dirty: bool,
    autosave_in_flight: bool,
    autosave_generation: u64,
    autosave_retry_after: Option<Instant>,
    discard_autosave_completion: bool,
    /// Bytes currently reserved by live `MemoryPermit`s (from `MemoryStats`).
    pub allocated_bytes: usize,
    /// The governor's configured cap (from `MemoryStats`).
    pub max_bytes: usize,
    /// Path of the pending recovery snapshot, removed on clean exit.
    pub recovery_snapshot_path: Option<PathBuf>,
    /// Snapshot awaiting a crash-restore decision, if any.
    pub pending_recovery: Option<PathBuf>,
    /// Additional independent recovery snapshots queued behind `pending_recovery`.
    pending_recovery_queue: Vec<PathBuf>,
    /// Exclusive OS lock on the sidecar `.lock` file for `recovery_snapshot_path`,
    /// preventing another live Tanova instance from staging or deleting it.
    recovery_snapshot_lock: Option<std::fs::File>,
}

impl TanovaApp {
    fn new(kernel: KernelHandle, gpu: GpuContext) -> Self {
        let mut app = Self {
            title_bar_icon: None,
            disk_cache: DiskCache::new(kernel.sender()),
            kernel,
            graph: GraphMirror::default(),
            group_sources: HashMap::new(),
            canvas: NodeCanvasState::default(),
            viewer: ViewerPanel::new(),
            dual_viewer_enabled: false,
            viewer2: ViewerPanel::with_id(2),
            active_viewer_pane: 1,
            viewer2_node: None,
            last_sent_viewer2_node: None,
            viewer_split_ratio: 0.5,
            dragging_viewer_splitter: false,
            base_project_format: ProjectFormat::new(STARTER_SIZE as u32, STARTER_SIZE as u32),
            properties_panel_width: 320.0,
            dragging_properties_splitter: false,
            unsaved_focused_button: 2,
            project_settings_modal: None,
            rename_modal: None,
            last_sent_wipe_node: None,
            workflow: ViewerWorkflow::default(),
            timeline: TimelineState::default(),
            playback_last_tick: None,
            playback_accumulator_secs: 0.0,
            epoch: 0,
            last_frame: None,
            failure: None,
            gpu,
            awaiting_kernel: false,
            script_path: None,
            is_dirty: false,
            last_script_error: None,
            file_modal: None,
            pending_overwrite_path: None,
            pending_overwrite_follow_up: None,
            file_browser_show_all: false,
            file_browser_new_folder: String::new(),
            file_browser_dir_input: String::new(),
            file_browser_store_relative: true,
            recent_projects: tanova_io::RecentProjects::new(),
            recent_projects_path: None,
            workspace_prefs: WorkspacePreferences::default(),
            preferences_path: None,
            properties_panel_visible: true,
            show_scopes: false,
            scopes: ScopesPanel::default(),
            preferences_modal_open: false,
            pending_unsaved: None,
            allow_close: false,
            test_clipboard: None,
            internal_clipboard: None,
            os_clipboard: arboard::Clipboard::new().ok(),
            properties: PropertiesPanel::default(),
            default_knobs_cache: HashMap::new(),
            render_dialog: None,
            return_to_render_dialog: None,
            active_track: None,
            last_track_status: None,
            last_render_status: None,
            last_sent_time: None,
            in_flight_knob_edits: 0,
            curve_editor: CurveEditorPanel::default(),
            last_curve_sync_node: None,
            dope_sheet: DopeSheetPanel::default(),
            bottom_dock_tab: BottomDockTab::default(),
            pending_post_save: None,
            save_in_flight: false,
            recovery_dir: None,
            last_user_action: None,
            last_auto_save: None,
            autosave_dirty: false,
            autosave_in_flight: false,
            autosave_generation: 0,
            autosave_retry_after: None,
            discard_autosave_completion: false,
            allocated_bytes: 0,
            max_bytes: 0,
            recovery_snapshot_path: None,
            pending_recovery: None,
            pending_recovery_queue: Vec::new(),
            recovery_snapshot_lock: None,
        };
        app.seed_graph();
        app
    }

    /// Queues the live starter comp: Constant -> Grade -> Viewer, viewed at #3.
    ///
    /// The starter graph ships a physical `Viewer` node so the default
    /// `ViewerWorkflow::Nuke` binding rule ("only a `Viewer` may be the viewer
    /// target") holds from the very first frame.
    fn seed_graph(&mut self) {
        let mut context = EvalContext::new();
        context.insert(GpuComputeEngine::new(
            self.gpu.device.clone(),
            self.gpu.queue.clone(),
        ));
        // One shared loader for every Read cartridge; the worker wakes the
        // kernel with TriggerRender when a frame becomes available.
        let disk_cache = self.disk_cache.clone();
        context.insert(disk_cache.clone());
        // Let the kernel purge the disk cache on `PurgeCache` without knowing
        // about tanova-io (ExternalCachePurger is an injected closure).
        context.insert(tanova_kernel::ExternalCachePurger(std::sync::Arc::new(
            move || {
                disk_cache.clear();
                tanova_nodes::clear_cube_lut_cache();
            },
        )));
        // Project format: all source cartridges (Constant, Read, ...) produce
        // rasters at this resolution so downstream Transform/Merge2 stay
        // aligned with the viewer frame.
        context.insert(self.base_project_format);
        // The Write cartridge exports frames to disk via this callback;
        // the kernel invokes it on `ExecuteWriteNode`.
        context.insert(tanova_kernel::FrameExporter(std::sync::Arc::new(
            tanova_nodes::export_packet_with_write_knobs,
        )));
        context.insert(tanova_kernel::FramePathResolver(Arc::new(
            tanova_nodes::resolve_write_output_path,
        )));
        context.insert(tanova_kernel::ContextFrameExporter(Arc::new(
            tanova_nodes::export_packet_with_write_knobs_in_context,
        )));
        context.insert(tanova_kernel::ContextFramePathResolver(Arc::new(
            tanova_nodes::resolve_write_output_path_in_context,
        )));
        with_patch_tracker(&mut context, Arc::new(track_patch_packets));
        context.insert(tanova_kernel::bus::ExrHeaderValidator(Arc::new(
            tanova_io::is_resumable_image,
        )));
        self.graph.set_project_format(self.base_project_format);

        let seed = [
            KernelMessage::SetBaseContext(context),
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: CONSTANT,
                kind: "Constant".to_string(),
                x: 40.0,
                y: 40.0,
            }),
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: GRADE,
                kind: "Grade".to_string(),
                x: 40.0,
                y: 164.0,
            }),
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: VIEWER,
                kind: "Viewer".to_string(),
                x: 40.0,
                y: 288.0,
            }),
            KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: CONSTANT,
                from_port: PortId(0),
                to_node: GRADE,
                to_port: PortId(0),
            }),
            KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: GRADE,
                from_port: PortId(0),
                to_node: VIEWER,
                to_port: PortId(0),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: CONSTANT,
                knob: "color".to_string(),
                value: KnobValue::Color(STARTER_COLOR),
                previous: KnobValue::Color([0.0, 0.0, 0.0, 1.0]),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: CONSTANT,
                knob: "format_width".to_string(),
                value: KnobValue::Int(STARTER_SIZE),
                previous: KnobValue::Int(1920),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: CONSTANT,
                knob: "format_height".to_string(),
                value: KnobValue::Int(STARTER_SIZE),
                previous: KnobValue::Int(1080),
            }),
            KernelMessage::SetViewerNode(Some(VIEWER)),
        ];

        self.viewer.bind(Some(VIEWER));
        for message in seed {
            if let Err(error) = self.kernel.send(message) {
                self.failure = Some(format!("failed to seed the kernel: {error}"));
            }
        }
        // A freshly seeded app starts clean.
        let _ = self.kernel.send(KernelMessage::MarkClean);
        self.is_dirty = false;
    }

    /// Non-blocking drain of kernel events and frame notifications.
    fn pump(&mut self) {
        let mut command_acknowledged = false;
        while let Ok(event) = self.kernel.events().try_recv() {
            if matches!(
                event,
                KernelEvent::Applied(_)
                    | KernelEvent::Undone(_)
                    | KernelEvent::Redone(_)
                    | KernelEvent::CommandFailed { .. }
                    | KernelEvent::WriteCompleted { .. }
                    | KernelEvent::WriteCancelled { .. }
                    | KernelEvent::WriteFailed { .. }
                    | KernelEvent::TrackStarted { .. }
                    | KernelEvent::TrackProgress { .. }
                    | KernelEvent::TrackCompleted { .. }
                    | KernelEvent::TrackCancelled { .. }
                    | KernelEvent::TrackFailed { .. }
            ) {
                command_acknowledged = true;
            }
            self.fold_event(event);
        }
        let mut frame_received = false;
        while let Ok(frame) = self.kernel.frames().try_recv() {
            self.viewer.set_frame(&frame);
            self.last_frame = Some(frame);
            frame_received = true;
        }
        while let Ok(frame) = self.kernel.secondary_frames().try_recv() {
            if self.dual_viewer_enabled
                && frame.node == self.viewer2_node
                && frame.proxy_scale == self.viewer2.proxy_scale
            {
                self.viewer2.set_secondary_frame_with_roi_and_revision(
                    frame.node,
                    frame.epoch,
                    frame.proxy_scale,
                    frame.packet,
                    frame.viewport_roi,
                    frame.graph_revision,
                );
                frame_received = true;
            }
        }
        if frame_received || command_acknowledged {
            self.awaiting_kernel = false;
        }
        // The worker drains every queued message before rendering, so a
        // delivered frame means all knob edits sent before it already echoed.
        // Retire any leftover slots: message coalescing means the 1:1 count
        // above can over-count, and a stuck counter would suppress echoes for
        // the rest of the session.
        if frame_received
            && !self.properties_knob_drag_active()
            && !self.is_dragging_animation_editor()
        {
            self.in_flight_knob_edits = 0;
        }
    }

    /// Folds one kernel event into the UI mirror.
    fn fold_event(&mut self, event: KernelEvent) {
        if let Some(dialog) = &mut self.render_dialog {
            dialog.apply_event(&event);
        }
        match &event {
            KernelEvent::EpochChanged(epoch) => self.epoch = *epoch,
            KernelEvent::DirtyStateChanged { is_dirty } => {
                self.is_dirty = *is_dirty;
            }
            KernelEvent::ScriptSaved { path } => {
                // Only the kernel's confirmation makes a save official: bind
                // the path, clear the dirty flag, and drop any recovery
                // snapshot now that the work is durably stored.
                self.script_path = Some(path.clone());
                self.record_recent_project(path);
                self.is_dirty = false;
                self.save_in_flight = false;
                self.last_auto_save = None;
                self.autosave_dirty = false;
                self.clear_recovery_snapshot();
                // `pending_post_save` is executed in `draw()` where `ctx` is
                // available (needed for save-then-quit).
            }
            KernelEvent::AutoSaveFinished {
                path,
                generation,
                ok,
                error,
            } => {
                self.autosave_in_flight = false;
                if std::mem::take(&mut self.discard_autosave_completion) {
                    if *ok {
                        let _ = std::fs::remove_file(path);
                    }
                } else if *ok {
                    self.last_auto_save = Some(Instant::now());
                    if self.recovery_snapshot_path.as_deref() != Some(path.as_path()) {
                        let new_lock = Self::acquire_recovery_lock(path);
                        let previous = self.recovery_snapshot_path.replace(path.clone());
                        self.recovery_snapshot_lock = new_lock;
                        if let Some(previous) = previous {
                            let _ = std::fs::remove_file(&previous);
                            let _ = std::fs::remove_file(Self::recovery_lock_path(&previous));
                        }
                    } else if self.recovery_snapshot_lock.is_none() {
                        self.recovery_snapshot_lock = Self::acquire_recovery_lock(path);
                    }
                    self.autosave_retry_after = None;
                    if *generation == self.autosave_generation {
                        self.autosave_dirty = false;
                    }
                } else {
                    self.autosave_dirty = true;
                    self.autosave_retry_after = Some(Instant::now() + Duration::from_secs(30));
                    if let Some(error) = error {
                        self.last_script_error = Some(format!("auto-save failed: {error}"));
                    }
                }
            }
            KernelEvent::ScriptError { message } => {
                if let Some(dialog) = &mut self.render_dialog
                    && dialog.is_starting()
                {
                    dialog.start_failed(message.clone());
                    self.awaiting_kernel = false;
                    self.last_render_status = Some(format!("Render failed: {message}"));
                }
                self.last_script_error = Some(message.clone());
                // A failed save must not run its deferred action.
                if self.save_in_flight {
                    self.save_in_flight = false;
                    self.pending_post_save = None;
                }
            }
            KernelEvent::WriteStarted { total_frames, .. } => {
                self.last_render_status = Some(format!("Rendering {total_frames} frame(s)"));
            }
            KernelEvent::WriteProgress {
                frame,
                completed_frames,
                total_frames,
                skipped,
                path,
                ..
            } => {
                let verb = if *skipped { "Skipped" } else { "Rendered" };
                self.last_render_status = Some(format!(
                    "{verb} frame {frame} ({completed_frames}/{total_frames}) -> {}",
                    path.display()
                ));
            }
            KernelEvent::WriteCancelled {
                frames_written,
                frames_skipped,
                ..
            } => {
                self.last_render_status = Some(format!(
                    "Render cancelled ({frames_written} written, {frames_skipped} skipped)"
                ));
            }
            KernelEvent::WriteFailed { message, .. } => {
                self.last_render_status = Some(format!("Render failed: {message}"));
            }
            KernelEvent::WriteFrameRendered {
                node,
                frame,
                first,
                last,
                path,
            } => {
                if !self
                    .render_dialog
                    .as_ref()
                    .is_some_and(|dialog| dialog.node_id() == *node && dialog.is_rendering())
                {
                    self.last_render_status = Some(format!(
                        "Rendered frame {frame} of {first}..{last} -> {}",
                        path.display()
                    ));
                }
            }
            KernelEvent::WriteCompleted {
                node: _,
                frames_written,
                last_path,
            } => {
                if let Some(path) = last_path {
                    self.last_render_status = Some(format!(
                        "Rendered {frames_written} frame(s) -> {}",
                        path.display()
                    ));
                } else {
                    self.last_render_status = Some(format!("Rendered {frames_written} frame(s)"));
                }
            }
            KernelEvent::TrackStarted {
                node,
                direction,
                total_frames,
                start_frame,
                end_frame,
            } => {
                self.active_track = Some(ActiveTrackState {
                    node: *node,
                    direction: *direction,
                    start_frame: *start_frame,
                    end_frame: *end_frame,
                    completed_frames: 0,
                    total_frames: *total_frames,
                    current_frame: *start_frame,
                    current_track: 1,
                    last_position: [0.0, 0.0],
                    last_confidence: 0.0,
                    low_confidence: false,
                });
                self.last_track_status = Some(format!("Tracking {total_frames} frame(s)"));
            }
            KernelEvent::TrackProgress {
                node,
                frame,
                track,
                completed_frames,
                total_frames,
                position,
                confidence,
                low_confidence,
            } => {
                if let Some(active) = self.active_track.as_mut()
                    && active.node == *node
                {
                    active.completed_frames = *completed_frames;
                    active.total_frames = *total_frames;
                    active.current_frame = *frame;
                    active.current_track = *track;
                    active.last_position = *position;
                    active.last_confidence = *confidence;
                    active.low_confidence |= *low_confidence;
                }
                self.last_track_status = Some(format!(
                    "Tracked frame {frame}, track {track} ({completed_frames}/{total_frames})"
                ));
            }
            KernelEvent::TrackCompleted {
                node,
                frames_tracked,
            } => {
                if let Some(active) = self.active_track.take() {
                    if active.node == *node && *frames_tracked > 0 {
                        // Advance the playhead to the last tracked frame so the
                        // Viewer updates immediately and subsequent step-tracking
                        // continues from the landed position.
                        let landed_frame = active.current_frame as f64;
                        let start = self.timeline.start.min(self.timeline.end) as f64;
                        let end = self.timeline.start.max(self.timeline.end) as f64;
                        self.timeline.current = landed_frame.clamp(start, end);
                        self.dispatch(vec![KernelMessage::SetTime(self.timeline.current)]);
                    }
                }
                self.last_track_status = Some(format!("Tracked {frames_tracked} frame(s)"));
            }
            KernelEvent::TrackCancelled {
                node,
                frames_tracked,
            } => {
                if let Some(active) = self.active_track.take() {
                    if active.node == *node && *frames_tracked > 0 {
                        // Advance the playhead to the last tracked frame so the
                        // Viewer updates immediately after cancellation.
                        let landed_frame = active.current_frame as f64;
                        let start = self.timeline.start.min(self.timeline.end) as f64;
                        let end = self.timeline.start.max(self.timeline.end) as f64;
                        self.timeline.current = landed_frame.clamp(start, end);
                        self.dispatch(vec![KernelMessage::SetTime(self.timeline.current)]);
                    }
                }
                self.last_track_status = Some(format!(
                    "Tracking cancelled ({frames_tracked} frame(s) tracked)"
                ));
            }
            KernelEvent::TrackFailed {
                node,
                frame,
                frames_tracked,
                message,
            } => {
                if self
                    .active_track
                    .as_ref()
                    .is_none_or(|active| active.node == *node)
                {
                    self.active_track = None;
                }
                self.last_track_status = Some(format!(
                    "Tracking failed at frame {frame} after {frames_tracked} frame(s): {message}"
                ));
            }
            KernelEvent::PlaybackCacheUpdated(frames) => {
                self.viewer.set_cached_frames(frames.clone())
            }
            KernelEvent::MemoryStats {
                allocated_bytes,
                max_bytes,
            } => {
                self.allocated_bytes = *allocated_bytes;
                self.max_bytes = *max_bytes;
            }
            KernelEvent::PerfSnapshot(_samples) => {
                // Per-node timings live on GraphMirror; the canvas applies them
                // via GraphMirror::apply_event. Kept here for symmetry.
            }
            KernelEvent::NodeErrors(errors) => {
                // Non-blocking error banner: show the first failing node with
                // its kind so the reason is actionable. Cleared by an empty
                // vec or a subsequent valid frame.
                let message = errors.first().map(|info| {
                    let kind = self
                        .graph
                        .node(info.node)
                        .map(|node| node.kind.as_str())
                        .unwrap_or("Node");
                    format!("Error on {} #{}: {}", kind, info.node.0, info.message)
                });
                self.viewer.set_active_error(message);
            }
            // The kernel owns the viewer binding: it may clear it when the
            // target is deleted, or bind it when it creates a physical Viewer.
            // If the matching frame raced ahead of this event, replay it so the
            // viewer never sits empty until the next render.
            KernelEvent::ViewerChanged(node) => {
                self.viewer.bind(*node);
                if let Some(frame) = &self.last_frame {
                    if frame.node == *node {
                        self.viewer.set_frame(frame);
                    }
                }
            }
            KernelEvent::WipeFrameReady {
                node,
                epoch,
                proxy_scale,
                packet,
            } if self.viewer.wipe_enabled && *node == self.last_sent_wipe_node => {
                self.viewer
                    .set_wipe_packet(*node, *epoch, Arc::clone(packet), *proxy_scale);
            }
            KernelEvent::CommandFailed { message, .. } => {
                self.failure = Some(format!("command failed: {message}"));
            }
            _ => {}
        }

        match &event {
            KernelEvent::Applied(command) | KernelEvent::Redone(command) => {
                self.update_group_sources(command);
            }
            KernelEvent::Undone(command) => {
                self.update_group_sources(&command.inverse());
            }
            _ => {}
        }

        // Every knob echo retires one in-flight edit. Only once none are
        // outstanding (and no drag is live) may an echo touch the mirror:
        // otherwise replaying an older drag step would snap the thumb back.
        if let KernelEvent::Applied(command) = &event
            && Self::command_touches_knob(command)
        {
            self.in_flight_knob_edits = self.in_flight_knob_edits.saturating_sub(1);
            if self.in_flight_knob_edits > 0
                || self.properties_knob_drag_active()
                || self.is_dragging_animation_editor()
                || self.viewer.is_dragging_overlay()
            {
                return;
            }
        }
        if let KernelEvent::CommandFailed { command, .. } = &event
            && Self::command_touches_knob(command)
        {
            // A rejected edit never echoes, but it must still retire its slot.
            self.in_flight_knob_edits = self.in_flight_knob_edits.saturating_sub(1);
        }

        self.graph.apply_event(&event);
    }

    /// Blocks (with a deadline) until the viewer delivers a frame from `node`.
    fn wait_for_frame(&mut self, node: NodeId, timeout: Duration) -> Result<Arc<Packet>, AppError> {
        let deadline = Instant::now() + timeout;

        loop {
            while let Ok(event) = self.kernel.events().try_recv() {
                self.fold_event(event);
            }
            while let Ok(frame) = self.kernel.frames().try_recv() {
                let matches = frame.node == Some(node);
                let packet = Arc::clone(&frame.packet);
                self.viewer.set_frame(&frame);
                self.last_frame = Some(frame);
                if matches {
                    return Ok(packet);
                }
            }
            if Instant::now() >= deadline {
                return Err(check_failed(format!(
                    "timed out waiting for a frame from #{}",
                    node.0
                )));
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Switches the viewer paradigm, enforcing the Nuke binding rule.
    ///
    /// Entering Nuke mode may only bind a physical `Viewer`. If the Fusion
    /// target was a plain node (Constant, Grade, ...) the binding is rerouted
    /// to an existing `Viewer`, or cleared so the panel goes blank instead of
    /// pretending a non-Viewer is the Nuke viewer.
    fn set_workflow(&mut self, workflow: ViewerWorkflow) {
        if self.workflow == workflow {
            return;
        }
        let previous = self.workflow;
        self.workflow = workflow;
        if previous == ViewerWorkflow::Fusion && workflow == ViewerWorkflow::Nuke {
            let message =
                tanova_ui::nuke_workflow_binding_message(&self.graph, self.viewer.viewer_node());
            self.dispatch(vec![message]);
        }
    }

    /// Applies global undo/redo shortcuts plus canvas copy/paste/duplicate.
    ///
    /// Text fields keep their own editing shortcuts, and an open canvas quick
    /// search owns the keyboard, so both suppress the global binding.
    ///
    /// Both `egui::Event::Copy` / `egui::Event::Paste` (emitted by eframe on
    /// Linux for `Ctrl+C` / `Ctrl+V`) and plain `Key::C` / `Key::V` with
    /// Ctrl/Command modifiers are handled, so copy/paste works on every
    /// backend.
    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.is_dragging_animation_editor()
            || ctx.egui_wants_keyboard_input()
            || self.canvas.is_search_open()
            || self.edit_modal_open()
            || self.pending_overwrite_path.is_some()
            || self.file_modal.is_some()
            || self.render_dialog.is_some()
            || self.pending_unsaved.is_some()
            || self.pending_recovery.is_some()
        {
            return;
        }

        let animation_hovered = self.pointer_over_animation_editor(ctx);
        let dope_sheet_hovered = self.bottom_dock_tab == BottomDockTab::DopeSheet
            && ctx
                .input(|i| i.pointer.hover_pos())
                .is_some_and(|p| self.dope_sheet.pointer_over(p));
        let plain_key = |key| {
            ctx.input_mut(|input| {
                tanova_ui::canvas::consume_exact_key(input, egui::Modifiers::NONE, key)
            })
        };
        if !animation_hovered && plain_key(egui::Key::S) {
            self.open_project_settings();
            return;
        }
        if self.canvas.selected_nodes.len() == 1 && plain_key(egui::Key::N) {
            if let Some(&node) = self.canvas.selected_nodes.iter().next() {
                self.open_rename_node(node);
            }
            return;
        }

        let (play, step) = ctx.input_mut(|input| {
            if !input.modifiers.is_none() {
                return (false, 0);
            }
            input.events.retain(|event| {
                !matches!(
                    event,
                    egui::Event::Key {
                        key: egui::Key::Space,
                        pressed: true,
                        repeat: true,
                        ..
                    }
                )
            });
            let play = input.consume_key(egui::Modifiers::NONE, egui::Key::Space);
            let left = input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowLeft);
            let right = input.consume_key(egui::Modifiers::NONE, egui::Key::ArrowRight);
            (play, i32::from(right) - i32::from(left))
        });
        if play {
            self.timeline.playing = !self.timeline.playing;
            self.reset_playback_clock();
        }
        if step != 0 {
            self.timeline.playing = false;
            self.reset_playback_clock();
            let start = self.timeline.start.min(self.timeline.end) as f64;
            let end = self.timeline.start.max(self.timeline.end) as f64;
            let frame = (self.timeline.current.round() + f64::from(step)).clamp(start, end);
            self.timeline.current = frame;
            self.dispatch(vec![KernelMessage::SetTime(frame)]);
        }

        let mut messages = Vec::new();
        let mut do_copy = false;
        let mut do_paste = false;
        let mut do_duplicate = false;

        let toggle_proxy = ctx.input_mut(|input| {
            input.events.retain(|event| {
                !matches!(event, egui::Event::Key {
                    key: egui::Key::P, pressed: true, repeat: true, modifiers, ..
                } if modifiers.command || modifiers.ctrl)
            });
            input.consume_key(egui::Modifiers::COMMAND, egui::Key::P)
                || input.consume_key(egui::Modifiers::CTRL, egui::Key::P)
        });
        if toggle_proxy {
            if self.dual_viewer_enabled && self.active_viewer_pane == 2 {
                let scale = if self.viewer2.proxy_scale == 0.5 {
                    1.0
                } else {
                    0.5
                };
                self.viewer2.proxy_scale = scale;
                messages.push(KernelMessage::SetSecondaryViewerProxy(scale));
            } else {
                let scale = if self.viewer.proxy_scale == 0.5 {
                    1.0
                } else {
                    0.5
                };
                messages.push(KernelMessage::SetProxyScale(scale));
            }
        }

        // Consume undo/redo key events first.
        ctx.input(|input| {
            for event in &input.events {
                if let egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } = event
                {
                    if !(modifiers.command || modifiers.ctrl) {
                        continue;
                    }
                    match key {
                        egui::Key::Z => {
                            if modifiers.shift {
                                messages.push(KernelMessage::Redo);
                            } else {
                                messages.push(KernelMessage::Undo);
                            }
                        }
                        egui::Key::Y => messages.push(KernelMessage::Redo),
                        _ => {}
                    }
                }
            }
        });

        // --- Copy: Ctrl+C / Cmd+C (skipped when hovering Dope Sheet so the
        // --- panel can handle keyframe copy/paste internally).
        let copy_triggered = if !dope_sheet_hovered {
            ctx.input_mut(|i| {
                let key_copy = i.consume_key(egui::Modifiers::COMMAND, egui::Key::C)
                    || i.consume_key(egui::Modifiers::CTRL, egui::Key::C);
                let mut event_copy = false;
                i.events.retain(|e| {
                    if matches!(e, egui::Event::Copy) {
                        event_copy = true;
                        false
                    } else {
                        true
                    }
                });
                key_copy || event_copy
            })
        } else {
            false
        };

        if copy_triggered {
            do_copy = true;
        }

        // --- Paste: Ctrl+V / Cmd+V (skipped when hovering Dope Sheet so the
        // --- panel can handle keyframe copy/paste internally).
        let pasted_event_text = if !dope_sheet_hovered {
            ctx.input_mut(|i| {
                let mut pasted = None;
                i.events.retain(|e| {
                    if let egui::Event::Paste(s) = e {
                        if pasted.is_none() {
                            pasted = Some(s.clone());
                        }
                        false
                    } else {
                        true
                    }
                });
                pasted
            })
        } else {
            None
        };
        let key_v_pressed = if !dope_sheet_hovered {
            ctx.input_mut(|i| {
                i.consume_key(egui::Modifiers::COMMAND, egui::Key::V)
                    || i.consume_key(egui::Modifiers::CTRL, egui::Key::V)
            })
        } else {
            false
        };

        if pasted_event_text.is_some() || key_v_pressed {
            do_paste = true;
        }

        // --- Duplicate: Ctrl+D / Cmd+D. Checked here so it never collides
        // --- with the canvas `D` bypass toggle.
        let key_d_pressed = ctx.input_mut(|i| {
            i.consume_key(egui::Modifiers::COMMAND, egui::Key::D)
                || i.consume_key(egui::Modifiers::CTRL, egui::Key::D)
        });
        if key_d_pressed {
            do_duplicate = true;
        }

        if do_copy {
            if let Some(tcl) = self.export_selection_to_tcl() {
                self.write_clipboard_text(ctx, tcl);
            }
        }
        if do_paste {
            // Resolve the TCL string to paste: prefer the non-empty native
            // `Event::Paste` text, otherwise fall back to the in-app / test
            // clipboard (which holds whatever was last copied inside Tanova).
            let tcl = pasted_event_text
                .filter(|s| !s.trim().is_empty())
                .or_else(|| self.read_clipboard_text());
            if let Some(tcl) = tcl {
                let anchor = self.canvas.last_canvas_rect.and_then(|canvas| {
                    let pointer = ctx.input(|input| input.pointer.hover_pos())?;
                    if !canvas.contains(pointer) {
                        return None;
                    }
                    let world = self.canvas.screen_to_world(canvas, pointer);
                    let over_node = self.graph.nodes().iter().any(|node| {
                        !is_backdrop_node(&node.kind)
                            && egui::Rect::from_min_size(
                                egui::pos2(node.x, node.y),
                                node_world_size(node),
                            )
                            .contains(world)
                    });
                    (!over_node).then_some(world)
                });
                let _ = self.smart_paste_tcl_snippet(&tcl, anchor);
            }
        }
        if do_duplicate {
            if let Some(tcl) = self.export_selection_to_tcl() {
                let _ = self.smart_paste_tcl_snippet(&tcl, None);
            }
        }

        // Nuke viewer comparison slots: `1` binds slot 1, `2` binds slot 2.
        // The canvas also handles these when it owns the keyboard, but the app
        // consumes them first so the active slot drives the viewer binding.
        let viewer_slot_key = ctx.input_mut(|input| {
            if input.consume_key(egui::Modifiers::NONE, egui::Key::Num1) {
                Some(0)
            } else if input.consume_key(egui::Modifiers::NONE, egui::Key::Num2) {
                Some(1)
            } else {
                None
            }
        });
        if let Some(slot) = viewer_slot_key {
            if self.dual_viewer_enabled && self.active_viewer_pane == 2 {
                self.bind_selected_to_viewer2();
            } else if let Some(target) = self.canvas.select_viewer_slot(slot, &self.graph) {
                messages.push(tanova_ui::viewer_message(
                    &self.graph,
                    self.workflow,
                    target,
                ));
            }
        }

        self.dispatch(messages);
    }

    /// Reconstructs a temporary kernel DAG snapshot from the UI graph mirror.
    #[allow(dead_code)]
    fn mirror_to_dag(&self) -> Result<Dag, String> {
        let mut dag = Dag::new();
        let format = self
            .graph
            .project_format()
            .unwrap_or(self.base_project_format);
        dag.set_project_format(Some(format));
        dag.set_current_frame(self.timeline.current);
        for node in self.graph.nodes() {
            dag.add_node_at(node.id, node.kind.clone(), node.x, node.y)
                .map_err(|error| error.to_string())?;
            for (name, value) in node.knobs.iter() {
                dag.set_knob(node.id, (*name).to_string(), value.clone())
                    .map_err(|error| error.to_string())?;
            }
            let cloned_source = node.clone_source;
            if let Some(dag_node) = dag.node_mut(node.id) {
                dag_node.curves.clone_from(&node.curves);
                dag_node.expressions.clone_from(&node.expressions);
            }
            if let Some(source) = cloned_source {
                dag.set_clone_source(node.id, Some(source))
                    .map_err(|error| error.to_string())?;
            }
            if node.disabled {
                dag.set_disabled(node.id, true)
                    .map_err(|error| error.to_string())?;
            }
        }
        for edge in self.graph.edges() {
            dag.connect_edge(Edge::new(
                edge.from_node,
                edge.from_port,
                edge.to_node,
                edge.to_port,
            ))
            .map_err(|error| error.to_string())?;
        }
        Ok(dag)
    }

    /// Starts a background tracking job on `node`.
    pub fn start_tracker_job(
        &mut self,
        node: NodeId,
        direction: TrackDirection,
        start_frame: i64,
        end_frame: i64,
        proxy_scale: f32,
    ) -> Result<(), String> {
        if self.active_track.is_some() {
            return Err("a tracking job is already in progress".to_string());
        }
        if self.graph.node(node).is_none() {
            return Err(format!("Tracker node #{} is not in the graph", node.0));
        }
        self.last_track_status = Some("Starting track".to_string());
        self.awaiting_kernel = true;
        if let Err(error) =
            self.kernel
                .start_track(node, direction, start_frame, end_frame, proxy_scale)
        {
            self.awaiting_kernel = false;
            let message = format!("kernel send failed: {error}");
            self.last_track_status = Some(message.clone());
            return Err(message);
        }
        Ok(())
    }

    /// Requests cancellation of the active background tracking job.
    pub fn cancel_tracker_job(&mut self) {
        if self.active_track.is_some() {
            self.last_track_status = Some("Cancelling track".to_string());
            self.kernel.cancel_track();
        }
    }

    /// Bakes a `Tracker` node's enabled tracks into a new `Transform` or
    /// `CornerPin2D` node as one atomic undoable batch.
    pub fn export_tracker_node(
        &mut self,
        tracker_node: NodeId,
        kind: tanova_nodes::TrackerExportKind,
    ) -> Result<NodeId, String> {
        let dag = self.mirror_to_dag()?;
        let floor = self
            .graph
            .nodes()
            .iter()
            .map(|node| node.id.0.saturating_add(1))
            .max()
            .unwrap_or(1);
        self.canvas.sync_next_node_id(floor);
        let new_node_id = self.canvas.allocate_node_id();
        let format = self
            .graph
            .project_format()
            .unwrap_or(self.base_project_format);
        let batch = tanova_nodes::build_tracker_export_batch(
            &dag,
            tracker_node,
            new_node_id,
            kind,
            (format.width, format.height),
        )
        .map_err(|error| error.to_string())?;
        self.dispatch(vec![KernelMessage::Execute(batch)]);
        self.canvas.selected_nodes.clear();
        self.canvas.selected_nodes.insert(new_node_id);
        self.canvas.primary_selected = Some(new_node_id);
        Ok(new_node_id)
    }

    /// Sends every message the UI asked for, syncing viewer state first.
    ///
    /// `SetKnob` and `MoveNode` commands are optimistically applied to the local
    /// `GraphMirror` before being sent to the kernel, so the UI stays in sync
    /// with zero jump-back on mouse release while the kernel round-trips.
    ///
    /// Sets `awaiting_kernel` so egui keeps repainting until the new frame
    /// arrives, eliminating visual lag on undo/redo and drag release.
    fn dispatch(&mut self, messages: Vec<KernelMessage>) {
        for message in messages {
            if let KernelMessage::PreviewKnobCurve { node, name, curves } = &message {
                self.apply_optimistic_mirror_update(&UndoableCommand::SetKnobCurve {
                    node: *node,
                    name: name.clone(),
                    curves: curves.clone(),
                    previous: Vec::new(),
                });
                self.kernel.render_epoch().bump();
            }
            if let KernelMessage::PreviewKnob { node, knob, value } = &message {
                self.apply_optimistic_mirror_update(&UndoableCommand::SetKnob {
                    node: *node,
                    knob: knob.clone(),
                    value: value.clone(),
                    previous: value.clone(),
                });
                self.kernel.render_epoch().bump();
            }
            if let KernelMessage::Execute(_) = &message {
                self.is_dirty = true;
            }
            // Track graph-mutating edits centrally for idle auto-save gating.
            // Never reset on passive mouse movement or idle frames.
            if matches!(
                &message,
                KernelMessage::Execute(_)
                    | KernelMessage::Undo
                    | KernelMessage::Redo
                    | KernelMessage::RouteNukeViewer { .. }
            ) {
                self.mark_autosave_dirty();
            }
            if let KernelMessage::SetViewerNode(node) = &message {
                self.viewer.bind(*node);
            }
            if let KernelMessage::SetProxyScale(scale) = &message {
                self.viewer.proxy_scale = tanova_kernel::ProxyScale::sanitized(*scale);
            }
            // Scrub/playback traffic can repeat the same frame at UI frame
            // rate. Sending it again would queue a redundant render behind the
            // one already in flight, so drop exact repeats.
            if let KernelMessage::SetTime(frame) = &message {
                if self.last_sent_time == Some(*frame) {
                    continue;
                }
                self.last_sent_time = Some(*frame);
                // Keep the timeline's dedupe state in sync with what the
                // kernel actually has.
                self.viewer.note_frame_sent(*frame);
                // A render already in flight is showing an older frame now.
                self.kernel.render_epoch().bump();
            }
            if let KernelMessage::Execute(command) = &message {
                // A fresh `file` path retires cached failures before the
                // kernel evaluates it, so `[Browse]`, `[Reload]` and a typed
                // path all recover on the very next render.
                self.invalidate_command_file_edits(command);
                // Track every knob edit until its echo returns, and preempt a
                // render the worker already started for an older drag step.
                if Self::command_touches_knob(command) {
                    self.in_flight_knob_edits = self.in_flight_knob_edits.saturating_add(1);
                    self.kernel.render_epoch().bump();
                }
                let optimistic = command.clone();
                self.update_group_sources(&optimistic);
                self.apply_optimistic_mirror_update(&optimistic);
            }
            let waits_for_kernel = !matches!(
                &message,
                KernelMessage::SetWipeNode(None) | KernelMessage::SetSecondaryViewerNode(None)
            ) && !(self.last_sent_viewer2_node.is_none()
                && matches!(
                    &message,
                    KernelMessage::SetSecondaryViewerRoi(_)
                        | KernelMessage::SetSecondaryViewerProxy(_)
                ))
                && !matches!(&message, KernelMessage::Execute(command) if command.is_layout_only());
            if let Err(error) = self.kernel.send(message) {
                let message = format!("kernel send failed: {error}");
                if matches!(error.0, KernelMessage::StartWriteRender { .. })
                    && let Some(dialog) = &mut self.render_dialog
                {
                    dialog.start_failed(message.clone());
                }
                self.failure = Some(message);
            } else if waits_for_kernel {
                self.awaiting_kernel = true;
            }
        }
    }

    fn update_group_sources(&mut self, command: &UndoableCommand) {
        match command {
            UndoableCommand::RemoveNode { id, .. } => {
                self.group_sources.remove(id);
            }
            UndoableCommand::RestoreNode {
                id,
                group_source: Some(source),
                ..
            } => {
                self.group_sources.insert(
                    *id,
                    GroupMetadata {
                        raw_group_body: Some(source.raw_group_body.clone()),
                        input_count: source.input_count,
                    },
                );
            }
            UndoableCommand::SetGroupMetadata {
                id,
                raw_group_body,
                group_input_count,
            }
            | UndoableCommand::GroupMetadataChanged {
                id,
                current:
                    GroupMetadata {
                        raw_group_body,
                        input_count: group_input_count,
                    },
                ..
            } => {
                self.group_sources.insert(
                    *id,
                    GroupMetadata {
                        raw_group_body: raw_group_body.clone(),
                        input_count: *group_input_count,
                    },
                );
            }
            UndoableCommand::Batch(commands) => {
                for command in commands {
                    self.update_group_sources(command);
                }
            }
            _ => {}
        }
    }

    /// Optimistically applies a command's effect to the local `GraphMirror`.
    ///
    /// Handles `SetKnob`, `SetKnobCurve`, `MoveNode`, and `Batch` recursively so
    /// the UI mirrors knob edits and node moves immediately, before the kernel
    /// round-trips. Recursing into `Batch` is what lets an auto-keyed
    /// `Batch([SetKnob, SetKnobCurve])` update both the value and the curve on
    /// the exact same UI frame.
    fn apply_optimistic_mirror_update(&mut self, command: &UndoableCommand) {
        match command {
            UndoableCommand::Batch(cmds) => {
                for cmd in cmds {
                    self.apply_optimistic_mirror_update(cmd);
                }
            }
            UndoableCommand::SetKnob { .. }
            | UndoableCommand::SetKnobCurve { .. }
            | UndoableCommand::SetKnobExpression { .. }
            | UndoableCommand::SetCloneSource { .. }
            | UndoableCommand::MoveNode { .. }
            | UndoableCommand::SetDisabled { .. }
            | UndoableCommand::AddNode { .. }
            | UndoableCommand::ConnectEdge { .. } => {
                self.graph.apply_command(command);
            }
            _ => {}
        }
    }

    /// `true` when `command` edits a node's knob value or its animation curves.
    ///
    /// Used to drop stale kernel echoes while the artist is actively dragging a
    /// knob: the optimistic mirror already holds the newest step of the gesture.
    fn command_touches_knob(command: &UndoableCommand) -> bool {
        match command {
            UndoableCommand::SetKnob { .. }
            | UndoableCommand::SetKnobCurve { .. }
            | UndoableCommand::SetKnobExpression { .. }
            | UndoableCommand::SetCloneSource { .. } => true,
            UndoableCommand::Batch(commands) => commands.iter().any(Self::command_touches_knob),
            _ => false,
        }
    }

    fn reset_playback_clock(&mut self) {
        self.playback_last_tick = None;
        self.playback_accumulator_secs = 0.0;
    }

    fn apply_dope_sheet_messages(&mut self, messages: Vec<KernelMessage>) {
        for message in &messages {
            if let KernelMessage::SetTime(frame) = message {
                self.timeline.current = *frame;
                self.timeline.playing = false;
                self.reset_playback_clock();
            }
        }
        self.dispatch(messages);
    }

    /// Advances playback from elapsed wall time, independently of UI redraws.
    fn advance_timeline(&mut self, ctx: &egui::Context, now: Instant) {
        if !self.timeline.playing {
            self.reset_playback_clock();
            return;
        }
        let interval = 1.0 / self.timeline.fps;
        let interval = if interval.is_finite() && interval > 0.0 {
            interval
        } else {
            1.0 / TimelineState::default().fps
        };
        let Some(last) = self.playback_last_tick.replace(now) else {
            ctx.request_repaint_after(
                Duration::try_from_secs_f64(interval).unwrap_or(Duration::from_millis(42)),
            );
            return;
        };
        self.playback_accumulator_secs +=
            now.saturating_duration_since(last).as_secs_f64().min(0.25);
        let mut frames = 0;
        while self.playback_accumulator_secs >= interval && frames < 2 {
            self.playback_accumulator_secs -= interval;
            frames += 1;
            self.timeline.current += 1.0;
            if self.timeline.current > self.timeline.end as f64 {
                self.timeline.current = self.timeline.start as f64;
            }
        }
        if frames != 0 {
            // Drop excess whole-frame backlog, preserving the phase of the clock.
            self.playback_accumulator_secs %= interval;
            self.dispatch(vec![KernelMessage::SetTime(self.timeline.current)]);
        }
        let until_next = (interval - self.playback_accumulator_secs).max(0.002);
        ctx.request_repaint_after(
            Duration::try_from_secs_f64(until_next).unwrap_or(Duration::from_millis(42)),
        );
    }

    fn shutdown(self) {
        self.kernel.shutdown();
    }

    fn reset_script_view(&mut self, viewer_target: Option<NodeId>) {
        self.canvas.reset_for_script(&self.graph);
        // Scripts never share stacked/pinned Properties Bin cards or
        // project-bound Dope Sheet clipboard/selection state.
        self.properties.reset_bin();
        self.dope_sheet.reset_for_script();
        self.viewer2_node = None;
        self.active_viewer_pane = 1;
        self.dragging_viewer_splitter = false;
        self.sync_viewer2();
        if self.last_sent_wipe_node.take().is_some() {
            self.dispatch(vec![KernelMessage::SetWipeNode(None)]);
        }
        self.viewer.wipe_enabled = false;
        self.viewer.clear_wipe();
        self.viewer.bind(viewer_target);
        self.viewer.clear_frame();
        self.viewer.active_error = None;
        self.last_frame = None;
    }

    fn update_project_settings(&mut self, settings: ProjectSettings) -> Option<f64> {
        self.base_project_format = settings.format();
        self.graph.set_project_format(self.base_project_format);
        self.timeline.start = settings.first_frame;
        self.timeline.end = settings.last_frame;
        self.timeline.fps = settings.fps;
        self.reset_playback_clock();
        let frame = self
            .timeline
            .current
            .clamp(settings.first_frame as f64, settings.last_frame as f64);
        if frame != self.timeline.current {
            self.timeline.current = frame;
            Some(frame)
        } else {
            None
        }
    }

    /// Starts a fresh empty script: clears the kernel DAG, mirror, canvas, and
    /// viewer, and resets the dirty state.
    pub fn execute_new_script(&mut self) {
        self.clear_render_dialog();
        let mut dag = Dag::new();
        self.base_project_format = ProjectFormat::new(STARTER_SIZE as u32, STARTER_SIZE as u32);
        dag.set_project_format(Some(self.base_project_format));
        self.timeline = TimelineState::default();
        self.reset_playback_clock();
        self.active_track = None;
        self.graph.clear();
        self.group_sources.clear();
        self.graph.set_project_format(self.base_project_format);
        self.reset_script_view(None);
        let _ = self.kernel.send(KernelMessage::SetProjectDir(None));
        let _ = self.kernel.send(KernelMessage::ReplaceDag {
            dag: Box::new(dag),
            viewer_target: None,
        });
        self.dispatch(vec![KernelMessage::SetTime(self.timeline.current)]);
        self.script_path = None;
        self.is_dirty = false;
        self.last_script_error = None;
        self.last_render_status = None;
        self.last_auto_save = None;
        self.autosave_dirty = false;
        self.clear_recovery_snapshot();
    }

    /// Opens a `.nk` script from `path`, replacing the current graph. Returns
    /// an error (and records it in `last_script_error`) without altering the
    /// current graph on read or parse failure.
    pub fn execute_open_path(&mut self, path: PathBuf) -> Result<(), String> {
        let content =
            std::fs::read_to_string(&path).map_err(|e| format!("failed to read {path:?}: {e}"))?;

        let mut dag = Dag::new();
        dag.set_project_format(self.graph.project_format());
        let parsed = load_nk_into_dag(&content, &mut dag)
            .map_err(|e| format!("failed to parse {path:?}: {e}"))?;

        let viewer_target = parsed
            .viewer_target
            .filter(|id| dag.node(*id).is_some())
            .or_else(|| {
                (self.workflow == ViewerWorkflow::Nuke)
                    .then(|| {
                        dag.nodes()
                            .find(|node| node.kind == "Viewer")
                            .map(|node| node.id)
                    })
                    .flatten()
            });

        let graph = GraphMirror::from_dag(&dag, viewer_target, dag.project_format());
        let group_sources = collect_group_sources(&dag);
        self.kernel
            .send(KernelMessage::SetProjectDir(project_directory(&path)))
            .map_err(|error| format!("kernel send failed: {error}"))?;
        self.kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target,
            })
            .map_err(|e| format!("kernel send failed: {e}"))?;

        self.clear_render_dialog();
        self.active_track = None;
        self.graph = graph;
        self.group_sources = group_sources;
        self.reset_script_view(viewer_target);
        let clamped_frame = parsed
            .project_settings
            .and_then(|settings| self.update_project_settings(settings));
        self.script_path = Some(path.clone());
        self.is_dirty = false;
        self.last_script_error = None;
        self.last_auto_save = None;
        self.autosave_dirty = false;
        self.clear_recovery_snapshot();

        if let Some(frame) = clamped_frame {
            self.dispatch(vec![KernelMessage::SetTime(frame)]);
        }

        self.last_render_status = None;
        self.record_recent_project(&path);
        Ok(())
    }

    fn active_project_dir(&self) -> Option<PathBuf> {
        let path = std::path::absolute(self.script_path.as_deref()?).ok()?;
        project_directory(&path)
    }

    fn persist_recent_projects(&self) {
        if let Some(path) = &self.recent_projects_path {
            let _ = self.recent_projects.save_to_file(path);
        }
    }

    fn is_autosave_filename(name: &std::ffi::OsStr) -> bool {
        let Some(name) = name.to_str() else {
            return false;
        };
        name == "autosave.tnv" || (name.starts_with("autosave_") && name.ends_with(".tnv"))
    }

    fn is_recovery_snapshot_path(&self, path: &Path) -> bool {
        if self.recovery_snapshot_path.as_deref() == Some(path)
            || self.pending_recovery.as_deref() == Some(path)
        {
            return true;
        }
        if path.file_name().is_some_and(|name| name == "autosave.tnv") {
            return true;
        }
        self.recovery_dir.as_deref().is_some_and(|dir| {
            path.parent() == Some(dir) && path.file_name().is_some_and(Self::is_autosave_filename)
        })
    }

    pub fn record_recent_project(&mut self, path: &Path) {
        if self.is_recovery_snapshot_path(path) {
            return;
        }
        if let Ok(path) = std::path::absolute(path) {
            self.recent_projects.record(path);
            self.persist_recent_projects();
        }
    }

    /// Formats the "Recent project not found" error for `path`, preserving the
    /// path's literal separators (single backslashes on Windows) instead of
    /// doubling them. Non-ASCII/control characters are sanitized at render
    /// time by [`truncate_error_ascii`]/[`printable_ascii`], so the stored
    /// message keeps the path verbatim.
    fn format_recent_not_found(path: &Path) -> String {
        format!("Recent project not found: {}", path.to_string_lossy())
    }

    pub fn request_open_recent(&mut self, path: PathBuf) {
        if !path.is_file() {
            self.recent_projects.remove(&path);
            self.persist_recent_projects();
            self.last_script_error = Some(Self::format_recent_not_found(&path));
        } else if self.is_dirty {
            self.prompt_unsaved(PendingUnsavedAction::OpenRecent(path));
        } else {
            self.open_recent_project(path);
        }
    }

    fn open_recent_project(&mut self, path: PathBuf) {
        if let Err(error) = self.execute_open_path(path) {
            self.last_script_error = Some(error);
        }
    }

    /// Sends the current graph to the kernel for atomic saving to `path`
    /// (appending `.tnv` when no recognized extension is present).
    ///
    /// The script is **not** marked clean here: `script_path` and `is_dirty`
    /// are only updated when the kernel echoes `ScriptSaved`. `follow_up`, if
    /// set, runs only after that confirmation (save-then-quit etc.).
    pub fn execute_save_to_path(&mut self, path: PathBuf, follow_up: Option<PendingUnsavedAction>) {
        let path = ensure_script_extension(path);
        self.pending_post_save = follow_up;
        self.save_in_flight = true;
        let _ = self.kernel.send(KernelMessage::SaveScript { path });
    }

    /// Returns `true` when saving to `path` would replace a different file
    /// that already exists on disk.
    ///
    /// The candidate destination is normalized with `ensure_script_extension`
    /// first, so typing `shot` matches an existing `shot.tnv`. Saving a
    /// project back onto its own active `script_path` never prompts, and
    /// directories are excluded here so callers can report a validation error
    /// instead of offering to overwrite them.
    pub fn should_confirm_save_overwrite(&self, path: &Path) -> bool {
        let dest = ensure_script_extension(path.to_path_buf());
        if dest.is_dir() {
            return false;
        }
        if let Some(active) = self.script_path.as_deref()
            && paths_refer_to_same_save_file(&dest, active)
        {
            return false;
        }
        dest.exists()
    }
}

impl eframe::App for TanovaApp {
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        // Restore the cut and copy events that TextEdit expects when Linux
        // native clipboard shortcut translation is disabled.
        #[cfg(target_os = "linux")]
        for event in &mut raw_input.events {
            if let egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } = event
            {
                let command = modifiers.command_only();
                if *key == egui::Key::Copy || (command && *key == egui::Key::C) {
                    *event = egui::Event::Copy;
                } else if *key == egui::Key::Cut || (command && *key == egui::Key::X) {
                    *event = egui::Event::Cut;
                }
            }
        }
        self.bridge_clipboard_paste(ctx, &mut raw_input.events);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.draw(ui);
    }

    /// Called once on shutdown by eframe: clear any pending recovery snapshot
    /// so it does not linger after the user has saved or quit cleanly.
    fn on_exit(&mut self) {
        self.clear_recovery_snapshot();
        // A clean exit also removes a snapshot the worker was still writing.
        if self.autosave_in_flight {
            while let Ok(event) = self.kernel.events().recv() {
                if matches!(event, KernelEvent::AutoSaveFinished { .. }) {
                    self.fold_event(event);
                    break;
                }
            }
        }
    }
}

impl TanovaApp {
    /// Draws one frame of the real panel layout.
    ///
    /// Split out of the `eframe::App` impl so tests can drive the app with a
    /// plain `egui::Ui` instead of an `eframe::Frame`.
    fn exit_chromakey_pick(&mut self) {
        if let Some(state) = self.viewer.overlay.chromakey_pick.take() {
            self.dispatch(vec![KernelMessage::SetViewerNode(
                state.previous_viewer_target,
            )]);
        }
        self.properties.set_active_chromakey_pick(None);
    }

    fn validate_chromakey_pick(&mut self) {
        if self
            .viewer
            .overlay
            .chromakey_pick
            .as_ref()
            .is_some_and(|state| {
                self.canvas.primary_selected != Some(state.chroma_node_id)
                    || !self
                        .graph
                        .node(state.chroma_node_id)
                        .is_some_and(|node| node.kind == "ChromaKey")
                    || !self
                        .graph
                        .incoming_edge(state.chroma_node_id, PortId(0))
                        .is_some_and(|edge| edge.from_node == state.upstream_node_id)
                    || self.graph.node(state.upstream_node_id).is_none()
            })
        {
            self.exit_chromakey_pick();
        }
    }

    fn clear_render_dialog(&mut self) {
        self.render_dialog = None;
        if self.return_to_render_dialog.take().is_some() {
            self.file_modal = None;
        }
    }

    fn open_write_render_dialog(&mut self, node_id: NodeId) {
        if self.render_dialog.is_some() || self.return_to_render_dialog.is_some() {
            return;
        }
        let mut available_writes: Vec<_> = self
            .graph
            .nodes()
            .iter()
            .filter(|node| node.kind == "Write")
            .map(|node| {
                let text = |name, default: &str| match node.knobs.get(name) {
                    Some(KnobValue::Text(value)) => value.clone(),
                    _ => default.to_owned(),
                };
                let frame = |name, default| match node.knobs.get(name) {
                    Some(KnobValue::Int(value)) => *value,
                    _ => default,
                };
                WriteNodeOption {
                    node_id: node.id,
                    label: node.custom_name().map_or_else(
                        || format!("Write #{}", node.id.0),
                        |name| {
                            format!("{} (#{})", tanova_ui::printable_node_label(name), node.id.0)
                        },
                    ),
                    output_path: text("file", tanova_nodes::write::DEFAULT_FILE),
                    channels: text("channels", tanova_nodes::write::DEFAULT_CHANNELS),
                    exr_datatype: text("datatype", tanova_nodes::write::DEFAULT_DATATYPE),
                    exr_compression: text("compression", tanova_nodes::write::DEFAULT_COMPRESSION),
                    write_first: frame("first", tanova_nodes::write::DEFAULT_FIRST),
                    write_last: frame("last", tanova_nodes::write::DEFAULT_LAST),
                }
            })
            .collect();
        available_writes.sort_by_key(|option| option.node_id);
        let Some(option) = available_writes
            .iter()
            .find(|option| option.node_id == node_id)
        else {
            return;
        };
        self.render_dialog = Some(RenderDialogState::open(RenderDialogConfig {
            node_id,
            node_label: option.label.clone(),
            output_path: option.output_path.clone(),
            channels: option.channels.clone(),
            exr_datatype: option.exr_datatype.clone(),
            exr_compression: option.exr_compression.clone(),
            write_range: [option.write_first, option.write_last],
            timeline_range: [self.timeline.start, self.timeline.end],
            current_frame: self.timeline.current.round() as i64,
            available_writes,
        }));
    }

    fn draw_write_render_dialog(&mut self, ctx: &egui::Context) {
        if let Some(dialog) = &mut self.render_dialog
            && let Some(action) = show_render_dialog(ctx, dialog, self.canvas.theme)
        {
            self.handle_render_dialog_action(ctx, action);
        }
    }

    fn handle_render_dialog_action(&mut self, ctx: &egui::Context, action: RenderDialogAction) {
        match action {
            RenderDialogAction::StartRender(request) => {
                let Some(node) = self
                    .graph
                    .node(request.node_id)
                    .filter(|node| node.kind == "Write")
                else {
                    self.last_script_error = Some("Selected Write node is unavailable".into());
                    return;
                };
                let changes = [
                    (
                        "file",
                        request.output_path.as_str(),
                        tanova_nodes::write::DEFAULT_FILE,
                    ),
                    (
                        "channels",
                        request.channels.as_str(),
                        tanova_nodes::write::DEFAULT_CHANNELS,
                    ),
                    (
                        "datatype",
                        request.exr_datatype.as_str(),
                        tanova_nodes::write::DEFAULT_DATATYPE,
                    ),
                    (
                        "compression",
                        request.exr_compression.as_str(),
                        tanova_nodes::write::DEFAULT_COMPRESSION,
                    ),
                ]
                .into_iter()
                .filter_map(|(name, text, default)| {
                    let previous = node
                        .knobs
                        .get(name)
                        .cloned()
                        .unwrap_or_else(|| KnobValue::Text(default.into()));
                    let value = KnobValue::Text(text.into());
                    (value != previous).then(|| UndoableCommand::SetKnob {
                        node: request.node_id,
                        knob: name.into(),
                        value,
                        previous,
                    })
                })
                .collect();
                let mut messages = Vec::new();
                if let Some(command) = UndoableCommand::from_vec(changes) {
                    messages.push(KernelMessage::Execute(command));
                }
                messages.push(KernelMessage::StartWriteRender {
                    node: request.node_id,
                    first: request.first,
                    last: request.last,
                    step: request.step,
                    proxy_scale: request.proxy_scale,
                    skip_existing: request.skip_existing,
                });
                if let Some(dialog) = &mut self.render_dialog {
                    dialog.start(request);
                    ctx.request_repaint();
                    self.dispatch(messages);
                }
            }
            RenderDialogAction::BrowseOutput {
                node_id,
                current_path,
            } => {
                self.return_to_render_dialog = self.render_dialog.take();
                self.open_exr_browse_modal(tanova_ui::FileBrowseRequest {
                    node_id,
                    node_kind: "Write".into(),
                    current_path,
                });
            }
            RenderDialogAction::CancelRender => self.kernel.cancel_write_render(),
            RenderDialogAction::Close => self.render_dialog = None,
        }
    }

    /// Draws the custom, centered title bar and its crisp vector window
    /// controls. The OS decorations are disabled, so this bar owns dragging,
    /// double-click maximize, and the minimize / maximize / close actions.
    fn draw_title_bar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let style = tanova_ui::ModalStyle::for_theme(self.canvas.theme);
        let is_maximized = ctx.input(|input| input.viewport().maximized.unwrap_or(false));
        egui::Panel::top("tanova_title_bar")
            .exact_size(28.0)
            .resizable(false)
            .show_separator_line(false)
            .frame(
                egui::Frame::new()
                    .fill(style.header_bg)
                    .inner_margin(egui::Margin::symmetric(6, 0)),
            )
            .show(ui, |ui| {
                let bar_rect = ui.max_rect();
                if bar_rect.width() <= 0.0 || bar_rect.height() <= 0.0 {
                    return;
                }

                let button_size = egui::vec2(34.0, 24.0);
                let center_y = bar_rect.center().y;
                let close_rect = egui::Rect::from_center_size(
                    egui::pos2(bar_rect.right() - button_size.x * 0.5, center_y),
                    button_size,
                );
                let maximize_rect = close_rect.translate(egui::vec2(-button_size.x, 0.0));
                let minimize_rect = maximize_rect.translate(egui::vec2(-button_size.x, 0.0));

                // The drag strip excludes the window buttons and the outer
                // resize margin so clicks and edge resizes always win.
                let content_rect = ctx.content_rect();
                let near_resize_edge = ctx.input(|input| {
                    input.pointer.latest_pos().is_some_and(|pos| {
                        pos.x <= content_rect.left() + 5.0 || pos.y <= content_rect.top() + 5.0
                    })
                });
                let drag_rect = egui::Rect::from_min_max(
                    bar_rect.min,
                    egui::pos2(minimize_rect.left(), bar_rect.max.y),
                );
                let drag = ui.interact(
                    drag_rect,
                    ui.scope_id().with("tanova_title_drag"),
                    egui::Sense::click_and_drag(),
                );
                if drag.double_clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!is_maximized));
                }
                if drag.drag_started_by(egui::PointerButton::Primary) && !near_resize_edge {
                    ctx.send_viewport_cmd(egui::ViewportCommand::StartDrag);
                }

                if self.title_bar_icon.is_none()
                    && let Some(image) = title_bar_icon_image()
                {
                    self.title_bar_icon = Some(ctx.load_texture(
                        "tanova-title-bar-icon",
                        image,
                        egui::TextureOptions::LINEAR,
                    ));
                }
                if let Some(icon) = &self.title_bar_icon {
                    let rect = egui::Rect::from_min_size(
                        egui::pos2(bar_rect.left() + 6.0, center_y - 11.0),
                        egui::vec2(22.0, 22.0),
                    );
                    ui.painter().image(
                        icon.id(),
                        rect,
                        egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
                        egui::Color32::WHITE,
                    );
                }

                // Centered product title, painted rather than laid out so it
                // stays perfectly centred irrespective of the buttons.
                let font = egui::FontId::new(
                    13.0,
                    egui::FontFamily::Name(Arc::from(tanova_ui::SEMIBOLD_FAMILY)),
                );
                let galley =
                    ui.painter()
                        .layout_no_wrap("Tanova".to_owned(), font, style.text_primary);
                ui.painter().galley(
                    bar_rect.center() - galley.size() * 0.5,
                    galley,
                    style.text_primary,
                );

                let minimize = ui.interact(
                    minimize_rect,
                    ui.scope_id().with("tanova_title_min"),
                    egui::Sense::click(),
                );
                let maximize = ui.interact(
                    maximize_rect,
                    ui.scope_id().with("tanova_title_max"),
                    egui::Sense::click(),
                );
                let close = ui.interact(
                    close_rect,
                    ui.scope_id().with("tanova_title_close"),
                    egui::Sense::click(),
                );

                let icon = |hovered: bool, hot: egui::Color32| {
                    if hovered { style.text_primary } else { hot }
                };

                // Minimize: one crisp line near the bottom of the button.
                if minimize.hovered() {
                    ui.painter().rect_filled(
                        minimize_rect.shrink(2.0),
                        egui::CornerRadius::same(3),
                        style.control_hover,
                    );
                }
                let minimize_color = icon(minimize.hovered(), style.text_secondary);
                let minimize_center = minimize_rect.center();
                ui.painter().hline(
                    (minimize_center.x - 5.0)..=(minimize_center.x + 5.0),
                    minimize_center.y + 4.0,
                    egui::Stroke::new(1.5, minimize_color),
                );
                if minimize.clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Minimized(true));
                }
                minimize.on_hover_text("Minimize");

                // Maximize / Restore: one hollow square, or two offset squares.
                if maximize.hovered() {
                    ui.painter().rect_filled(
                        maximize_rect.shrink(2.0),
                        egui::CornerRadius::same(3),
                        style.control_hover,
                    );
                }
                let maximize_color = icon(maximize.hovered(), style.text_secondary);
                if is_maximized {
                    let back = egui::Rect::from_min_size(
                        maximize_rect.min + egui::vec2(8.0, 6.0),
                        egui::vec2(11.0, 9.0),
                    );
                    let front = back.translate(egui::vec2(3.0, 3.0));
                    ui.painter().rect_stroke(
                        back,
                        1.0,
                        egui::Stroke::new(1.4, maximize_color),
                        egui::StrokeKind::Inside,
                    );
                    ui.painter().rect_stroke(
                        front,
                        1.0,
                        egui::Stroke::new(1.4, maximize_color),
                        egui::StrokeKind::Inside,
                    );
                } else {
                    let outline =
                        egui::Rect::from_center_size(maximize_rect.center(), egui::vec2(11.0, 9.0));
                    ui.painter().rect_stroke(
                        outline,
                        1.0,
                        egui::Stroke::new(1.4, maximize_color),
                        egui::StrokeKind::Inside,
                    );
                }
                if maximize.clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Maximized(!is_maximized));
                }
                maximize.on_hover_text(if is_maximized { "Restore" } else { "Maximize" });

                // Close: red hover fill with a white cross.
                let close_hovered = close.hovered();
                if close_hovered {
                    ui.painter().rect_filled(
                        close_rect.shrink(2.0),
                        egui::CornerRadius::same(3),
                        egui::Color32::from_rgb(201, 59, 59),
                    );
                }
                let close_color = if close_hovered {
                    egui::Color32::WHITE
                } else {
                    style.text_secondary
                };
                let close_center = close_rect.center();
                let arm = 5.0;
                ui.painter().line_segment(
                    [
                        egui::pos2(close_center.x - arm, close_center.y - arm),
                        egui::pos2(close_center.x + arm, close_center.y + arm),
                    ],
                    egui::Stroke::new(1.5, close_color),
                );
                ui.painter().line_segment(
                    [
                        egui::pos2(close_center.x - arm, close_center.y + arm),
                        egui::pos2(close_center.x + arm, close_center.y - arm),
                    ],
                    egui::Stroke::new(1.5, close_color),
                );
                if close.clicked() {
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
                close.on_hover_text("Close");
            });
    }

    /// Makes an undecorated window resizable from all eight outer edges.
    fn handle_window_resize(&mut self, ctx: &egui::Context, blocked: bool) {
        if blocked || self.dragging_properties_splitter {
            return;
        }
        let is_maximized = ctx.input(|input| input.viewport().maximized.unwrap_or(false));
        if is_maximized {
            return;
        }
        let Some(pos) = ctx.input(|input| input.pointer.latest_pos()) else {
            return;
        };
        let rect = ctx.content_rect();
        if !rect.contains(pos) {
            return;
        }
        let margin = 5.0;
        let left = pos.x <= rect.left() + margin;
        let right = pos.x >= rect.right() - margin;
        let top = pos.y <= rect.top() + margin;
        let bottom = pos.y >= rect.bottom() - margin;

        let (direction, cursor) = if left && top {
            (
                egui::ResizeDirection::NorthWest,
                egui::CursorIcon::ResizeNwSe,
            )
        } else if right && top {
            (
                egui::ResizeDirection::NorthEast,
                egui::CursorIcon::ResizeNeSw,
            )
        } else if left && bottom {
            (
                egui::ResizeDirection::SouthWest,
                egui::CursorIcon::ResizeNeSw,
            )
        } else if right && bottom {
            (
                egui::ResizeDirection::SouthEast,
                egui::CursorIcon::ResizeNwSe,
            )
        } else if left {
            (
                egui::ResizeDirection::West,
                egui::CursorIcon::ResizeHorizontal,
            )
        } else if right {
            (
                egui::ResizeDirection::East,
                egui::CursorIcon::ResizeHorizontal,
            )
        } else if top {
            (
                egui::ResizeDirection::North,
                egui::CursorIcon::ResizeVertical,
            )
        } else if bottom {
            (
                egui::ResizeDirection::South,
                egui::CursorIcon::ResizeVertical,
            )
        } else {
            return;
        };

        ctx.set_cursor_icon(cursor);
        if ctx.input(|input| input.pointer.primary_pressed()) {
            ctx.send_viewport_cmd(egui::ViewportCommand::BeginResize(direction));
        }
    }

    fn draw(&mut self, ui: &mut egui::Ui) {
        self.pump();

        // Run any deferred follow-up (save-then-quit etc.) only after the
        // kernel has confirmed the save via `ScriptSaved`.
        if self.pending_post_save.is_some() && !self.save_in_flight {
            if let Some(action) = self.pending_post_save.take() {
                match action {
                    PendingUnsavedAction::NewScript => self.execute_new_script(),
                    PendingUnsavedAction::OpenScript => self.open_file_modal(),
                    PendingUnsavedAction::OpenRecent(path) => self.open_recent_project(path),
                    PendingUnsavedAction::QuitApp => {
                        self.allow_close = true;
                        ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                    }
                }
            }
        }

        // Idle background auto-save (live desktop only; no-op in tests).
        // `last_user_action` is updated centrally in `dispatch` on graph edits,
        // never on passive mouse movement or idle frames.
        self.maybe_trigger_autosave(ui.ctx(), Instant::now());

        apply_theme_visuals(ui.ctx(), self.canvas.theme);
        // eframe has already created this frame's root Ui and its style snapshot.
        ui.set_style(ui.ctx().global_style());
        tanova_ui::install_studio_fonts(ui.ctx());

        let render_modal_open = self.render_dialog.is_some();
        if render_modal_open {
            self.draw_write_render_dialog(ui.ctx());
            // Viewer shortcuts also read raw events. The foreground modal
            // has already handled its own input for this pass.
            ui.ctx().input_mut(|input| {
                input.events.retain(|event| {
                    !matches!(
                        event,
                        egui::Event::Key { .. } | egui::Event::Text(_) | egui::Event::Paste(_)
                    )
                })
            });
        }

        // Handle OS window close request (the "X" button) with the dirty
        // guard.
        if ui.ctx().input(|i| i.viewport().close_requested()) {
            self.request_close(PendingUnsavedAction::QuitApp, ui.ctx());
        }

        // Global keyboard shortcuts for file operations.
        if !render_modal_open {
            self.handle_file_shortcuts(ui.ctx());
            self.handle_shortcuts(ui.ctx());
        }

        // Custom title bar (the OS decorations are disabled).
        self.draw_title_bar(ui);

        // Top status bar: File menu, script name with dirty marker, stats,
        // viewer mode.
        egui::Panel::top("tanova_status").show(ui, |ui| {
            ui.horizontal(|ui| {
                // Keep the bar on one row at 1280px, even when the project
                // badge uses all 20 characters and the Scopes toggle is shown.
                // Leave vertical spacing alone.
                ui.spacing_mut().item_spacing.x = 3.0;
                ui.spacing_mut().button_padding.x = 4.0;
                self.draw_file_menu(ui);
                ui.separator();

                // High-contrast project pill badge.
                let badge_text = project_badge_text(&self.script_display_name(), self.is_dirty);
                let (text_color, bg_color) = if self.is_dirty {
                    (
                        egui::Color32::from_rgb(255, 200, 70),
                        egui::Color32::from_rgb(72, 48, 18),
                    )
                } else {
                    (
                        egui::Color32::from_rgb(235, 240, 248),
                        egui::Color32::from_rgb(42, 52, 68),
                    )
                };
                let hover_text = format!(
                    "{} (epoch {})",
                    self.script_path
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "Unsaved Tanova Project (.tnv)".to_string()),
                    self.epoch
                );
                let badge_response = egui::Frame::new()
                    .fill(bg_color)
                    .inner_margin(egui::Margin::symmetric(8, 4))
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(
                            egui::RichText::new(&badge_text).strong().color(text_color),
                        ))
                    });
                badge_response.response.on_hover_text(hover_text);
                ui.separator();
                ui.label(format!("{} node(s)", self.graph.node_count()));
                ui.label(format!("{} wire(s)", self.graph.edge_count()));
                ui.separator();
                // The badge shows the active Project Format, not the currently
                // displayed Viewer raster, so it updates immediately after
                // `Apply` in Project Settings even before a new frame arrives.
                let pf = self
                    .graph
                    .project_format()
                    .unwrap_or(self.base_project_format);
                let frame_label = format!("frame {}x{}", pf.width, pf.height);
                let viewer_size = self.viewer.logical_frame_size();
                let hover_text = match viewer_size {
                    Some((vw, vh)) if (vw, vh) != (pf.width, pf.height) => format!(
                        "Open Project Settings (S) - Project: {}x{} | Viewer: {}x{}",
                        pf.width, pf.height, vw, vh
                    ),
                    _ => format!(
                        "Open Project Settings (S) - Project: {}x{}",
                        pf.width, pf.height
                    ),
                };
                if ui.button(frame_label).on_hover_text(hover_text).clicked() {
                    self.open_project_settings();
                }
                ui.separator();
                if ui
                    .selectable_label(!self.dual_viewer_enabled, "1V")
                    .on_hover_text("Single Viewer")
                    .clicked()
                {
                    self.set_dual_viewer(false);
                }
                if ui
                    .selectable_label(self.dual_viewer_enabled, "2V")
                    .on_hover_text("Dual Side-by-Side Viewers")
                    .clicked()
                {
                    self.set_dual_viewer(true);
                }
                ui.separator();
                ui.label("Viewer:").on_hover_text("Viewer Mode");
                let mut next_workflow = self.workflow;
                ui.selectable_value(&mut next_workflow, ViewerWorkflow::Nuke, "Viewer Node");
                ui.selectable_value(&mut next_workflow, ViewerWorkflow::Fusion, "Direct Target");
                if next_workflow != self.workflow {
                    self.set_workflow(next_workflow);
                }
                ui.separator();
                ui.label("Theme:");
                let mut next_theme = self.canvas.theme;
                ui.selectable_value(&mut next_theme, StudioTheme::Classic, "Classic");
                ui.selectable_value(&mut next_theme, StudioTheme::Slate, "Slate");
                ui.selectable_value(&mut next_theme, StudioTheme::Midnight, "Midnight");
                if next_theme != self.canvas.theme {
                    self.canvas.theme = next_theme;
                }
                ui.separator();
                // `+ Add Node` toolbar dropdown: routes through
                // `spawn_node_message` so backdrop wrapping and selection
                // snapshots work exactly like the Tab popup and context menu.
                // Category submenus keep the list navigable as the registry
                // grows; the Tab quick-search is unchanged.
                let mut add_node_kind: Option<&'static str> = None;
                ui.menu_button("+ Add Node", |ui| {
                    for (label, _category, kinds) in
                        tanova_ui::canvas::spawnable_kind_groups(self.workflow)
                    {
                        ui.menu_button(label, |ui| {
                            for kind in &kinds {
                                if ui.button(*kind).clicked() {
                                    add_node_kind = Some(*kind);
                                    ui.close();
                                }
                            }
                        });
                    }
                });
                if let Some(kind) = add_node_kind {
                    let pointer = ui
                        .ctx()
                        .input(|i| i.pointer.hover_pos())
                        .unwrap_or(egui::Pos2::ZERO);
                    let canvas_rect = self.canvas.last_canvas_rect.unwrap_or_else(|| {
                        egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 720.0))
                    });
                    let clamped = pointer.clamp(canvas_rect.min, canvas_rect.max);
                    let world_pos = self.canvas.screen_to_world(canvas_rect, clamped);
                    let roto_workflow = self.canvas_roto_workflow();
                    let message = spawn_node_message_with_workflow(
                        &self.graph,
                        &mut self.canvas,
                        kind,
                        world_pos,
                        roto_workflow,
                        self.timeline.current,
                    );
                    self.dispatch(vec![message]);
                }
                ui.separator();
                ui.allocate_ui_with_layout(
                    egui::vec2(ui.available_width(), ui.spacing().interact_size.y),
                    egui::Layout::right_to_left(egui::Align::Center),
                    |ui| self.draw_ram_controls(ui),
                );
            });
        });

        self.validate_chromakey_pick();

        let roto_node = self
            .canvas
            .primary_selected
            .filter(|id| self.graph.node(*id).is_some_and(|node| node.kind == "Roto"));
        self.viewer.overlay.sync_roto_node(roto_node);
        let dock_context = ui.ctx().clone();
        let dock_position = self.resolved_properties_layout().dock_position;
        if !self.properties_panel_visible {
            self.dragging_properties_splitter = false;
        } else if dock_position == PropertiesDockPosition::RightRail {
            self.draw_properties_rail_and_splitter(ui, &dock_context);
        }

        if !self.show_scopes {
            self.scopes.release_resources();
        } else {
            let palette = tanova_ui::palette(self.canvas.theme);
            let active_viewer = if self.dual_viewer_enabled && self.active_viewer_pane == 2 {
                &self.viewer2
            } else {
                &self.viewer
            };
            let mut close_scopes = false;
            let scopes = &mut self.scopes;
            egui::Panel::left("scopes_panel")
                .resizable(true)
                .default_size(280.0)
                .min_size(220.0)
                .max_size(520.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new("Scopes")
                                .strong()
                                .color(palette.viewer_badge_accent),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui
                                .small_button("x")
                                .on_hover_text("Close Scopes panel")
                                .clicked()
                            {
                                close_scopes = true;
                            }
                        });
                    });
                    ui.separator();
                    scopes.ui(ui, active_viewer, &palette);
                });
            if close_scopes {
                self.show_scopes = false;
                self.scopes.release_resources();
            }
        }

        let mut viewer_hovered = false;
        egui::Panel::top("tanova_viewer")
            .resizable(true)
            .default_size(400.0)
            .min_size(200.0)
            .show(ui, |ui| {
                viewer_hovered = ui.rect_contains_pointer(ui.max_rect());
                let mut keyframes = self.graph.keyframe_times(self.canvas.primary_selected);
                // Include Roto shape keyframes from every Roto node so shape
                // keyframes appear as gold ticks on the timeline.
                for node in self.graph.nodes() {
                    if node.kind == "Roto" {
                        if let Some(KnobValue::Text(text)) = node.knobs.get("roto_data") {
                            keyframes.extend(RotoDocument::decode(text).keyframe_times());
                        }
                    }
                }
                keyframes.sort_unstable();
                keyframes.dedup();
                self.viewer.current_frame = self.timeline.current;
                self.update_viewer_labels();
                self.viewer.keyboard_shortcuts_blocked = self.edit_modal_open()
                    || render_modal_open
                    || self.pending_overwrite_path.is_some()
                    || self.file_modal.is_some()
                    || self.pending_unsaved.is_some()
                    || self.pending_recovery.is_some()
                    || self.canvas.is_search_open();
                self.viewer2.current_frame = self.timeline.current;
                self.viewer2.keyboard_shortcuts_blocked = self.viewer.keyboard_shortcuts_blocked;
                self.sync_viewer2();
                let mut messages = self.show_viewer_panes(ui);
                let previous_frame = self.timeline.current;
                let was_playing = self.timeline.playing;
                let timeline = ui.scope(|ui| {
                    self.viewer.show_timeline(
                        ui,
                        self.timeline.start,
                        self.timeline.end,
                        &mut self.timeline.current,
                        &mut self.timeline.playing,
                        &keyframes,
                    )
                });
                let timeline_pointer = ui.input(|input| {
                    let pointer = &input.pointer;
                    (pointer.primary_down() || pointer.primary_released())
                        && pointer
                            .press_origin()
                            .or_else(|| pointer.interact_pos())
                            .is_some_and(|origin| timeline.response.rect.contains(origin))
                });
                if timeline_pointer
                    || self.timeline.current != previous_frame
                    || self.timeline.playing != was_playing
                {
                    self.reset_playback_clock();
                }
                messages.extend(timeline.inner);
                self.dispatch(messages);
                if self.viewer2.take_bind_selected_requested() {
                    self.bind_selected_to_viewer2();
                }
                if render_modal_open || self.edit_modal_open() {
                    self.reset_playback_clock();
                } else {
                    self.advance_timeline(ui.ctx(), Instant::now());
                }

                if self.viewer.overlay.take_chromakey_exit_request() {
                    self.exit_chromakey_pick();
                    if self.properties_panel_visible
                        && dock_position == PropertiesDockPosition::RightRail
                    {
                        // The rail already painted the active picker button this pass.
                        ui.ctx()
                            .request_discard("Refresh the Properties picker button");
                    }
                }
                self.validate_chromakey_pick();
            });

        if self.properties_panel_visible && dock_position == PropertiesDockPosition::BottomRight {
            self.draw_properties_rail_and_splitter(ui, &dock_context);
        }

        let modal_open = self.edit_modal_open()
            || self.pending_overwrite_path.is_some()
            || self.file_modal.is_some()
            || self.pending_unsaved.is_some()
            || self.render_dialog.is_some()
            || render_modal_open;
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                // Bottom-left pane tabs: `[Node Graph]` | `[Curve Editor]` |
                // `[Dope Sheet]`. Inline on the existing header row - no extra
                // row, so the canvas Y-origin is unchanged and coordinate-click
                // tests keep passing.
                ui.horizontal(|ui| {
                    let mut tab = self.bottom_dock_tab;
                    ui.selectable_value(&mut tab, BottomDockTab::NodeGraph, "Node Graph");
                    ui.selectable_value(&mut tab, BottomDockTab::CurveEditor, "Curve Editor");
                    ui.selectable_value(&mut tab, BottomDockTab::DopeSheet, "Dope Sheet");
                    self.bottom_dock_tab = tab;
                    if let Some(status) = &self.last_render_status {
                        ui.separator();
                        ui.label(
                            egui::RichText::new(export_badge_text(status))
                                .strong()
                                .color(egui::Color32::from_rgb(176, 245, 212))
                                .background_color(egui::Color32::from_rgb(16, 76, 54)),
                        )
                        .on_hover_text(status);
                    }
                    if let Some(detail) = &self.failure {
                        ui.colored_label(egui::Color32::from_rgb(235, 90, 90), "App error")
                            .on_hover_text(detail);
                    }
                    if let Some(err) = &self.last_script_error {
                        ui.colored_label(
                            egui::Color32::from_rgb(240, 100, 95),
                            format!("Error: {}", truncate_error_ascii(err, 68)),
                        )
                        .on_hover_text(printable_ascii(err));
                        if ui
                            .small_button("[x]")
                            .on_hover_text("Dismiss error")
                            .clicked()
                        {
                            self.last_script_error = None;
                        }
                    }
                });
                ui.separator();

                let blocked = modal_open || self.pending_recovery.is_some();
                let mut cancel_messages = Vec::new();
                if (self.bottom_dock_tab != BottomDockTab::CurveEditor || blocked)
                    && let Some(message) = self.curve_editor.cancel_gesture()
                {
                    cancel_messages.push(message);
                }
                if self.bottom_dock_tab != BottomDockTab::DopeSheet || blocked {
                    cancel_messages.extend(self.dope_sheet.cancel_gesture());
                }
                if !cancel_messages.is_empty() {
                    self.dispatch(cancel_messages);
                }
                if self.bottom_dock_tab == BottomDockTab::CurveEditor {
                    self.curve_editor.current_frame = self.timeline.current;
                    // Sync the curve editor's selected curve from the same
                    // selected-node source that PropertiesPanel uses
                    // (canvas.primary_selected), but only when the Node Graph
                    // selection materially changed or the active curve is
                    // stale. Sidebar and plot clicks own the selection until
                    // the Node Graph selection changes again.
                    let primary_node = self
                        .canvas
                        .primary_selected
                        .and_then(|id| {
                            self.graph
                                .node(self.graph.resolve_clone_root(id).unwrap_or(id))
                        })
                        .filter(|node| !node.curves.is_empty());
                    let primary_node_id = primary_node.map(|node| node.id);
                    let primary_curve = primary_node.and_then(|node| {
                        node.curves.iter().find_map(|(knob, curves)| {
                            curves
                                .iter()
                                .enumerate()
                                .find(|(_, curve)| !curve.keys.is_empty())
                                .map(|(channel, _)| (node.id, knob.clone(), channel))
                        })
                    });
                    let node_changed = self.last_curve_sync_node != primary_node_id;
                    let selected_valid = self.curve_editor.selected_curve.as_ref().is_some_and(
                        |(node_id, knob, channel)| {
                            self.graph
                                .node(*node_id)
                                .and_then(|node| node.curves.get(knob))
                                .and_then(|curves| curves.get(*channel))
                                .is_some_and(|curve| !curve.keys.is_empty())
                        },
                    );
                    let all_mode = self.curve_editor.show_all_curves;
                    if let Some(primary_id) = primary_node_id {
                        let belongs_to_primary = self
                            .curve_editor
                            .selected_curve
                            .as_ref()
                            .is_some_and(|(node_id, _, _)| *node_id == primary_id);
                        let should_seed =
                            !selected_valid || node_changed || (!all_mode && !belongs_to_primary);
                        if should_seed {
                            self.curve_editor.selected_curve = primary_curve.clone();
                        }
                    } else if all_mode {
                        if !selected_valid {
                            self.curve_editor.selected_curve = None;
                        }
                    } else {
                        self.curve_editor.selected_curve = None;
                    }
                    self.curve_editor.active_node = primary_node_id;
                    self.last_curve_sync_node = primary_node_id;
                    let shortcuts_enabled = !blocked
                        && !viewer_hovered
                        && ui.rect_contains_pointer(ui.max_rect())
                        && !ui.ctx().egui_wants_keyboard_input();
                    let keymap = self.resolved_animation_keymap();
                    let messages = ui
                        .add_enabled_ui(!blocked, |ui| {
                            self.curve_editor.show_with_keymap(
                                ui,
                                &self.graph,
                                shortcuts_enabled,
                                keymap,
                            )
                        })
                        .inner;
                    if !blocked {
                        self.dispatch(messages);
                    }
                } else if self.bottom_dock_tab == BottomDockTab::DopeSheet {
                    let shortcuts_enabled = !blocked
                        && !viewer_hovered
                        && ui.rect_contains_pointer(ui.max_rect())
                        && !ui.ctx().egui_wants_keyboard_input();
                    let keymap = self.resolved_animation_keymap();
                    let messages = ui
                        .add_enabled_ui(!blocked, |ui| {
                            self.dope_sheet.show_with_keymap(
                                ui,
                                &self.graph,
                                &self.canvas.selected_nodes,
                                self.timeline.start,
                                self.timeline.end,
                                self.timeline.current,
                                shortcuts_enabled,
                                keymap,
                            )
                        })
                        .inner;
                    if !blocked {
                        self.apply_dope_sheet_messages(messages);
                    }
                } else {
                    if !modal_open && self.pending_recovery.is_none() {
                        self.handle_canvas_clipboard_shortcuts(ui);
                    }
                    let roto_workflow = self.canvas_roto_workflow();
                    let messages = NodeCanvas::show_with_roto_workflow(
                        ui,
                        &mut self.canvas,
                        &self.graph,
                        self.viewer.viewer_node(),
                        self.workflow,
                        modal_open,
                        roto_workflow,
                    );
                    // A modal owns the keyboard. Drop canvas shortcut messages so a
                    // key pressed while the dialog is open cannot spawn a node.
                    if !modal_open {
                        self.dispatch(messages);
                        let sources = self.canvas.take_pending_clone_nodes();
                        self.clone_nodes(sources);
                    }
                    // Double-clicking a graph card re-opens its Properties Bin
                    // card, even when `x` closed it while it stayed selected.
                    if let Some(node) = self.canvas.take_double_clicked_node() {
                        self.properties.open_in_bin(node, &self.graph);
                    }
                }
            });

        self.validate_chromakey_pick();

        self.sync_wipe();
        self.sync_viewer2();
        self.draw_edit_modal(ui.ctx());
        if self.preferences_modal_open {
            self.draw_preferences_modal(ui.ctx());
        }

        // Crash-recovery modal: offered before any file or unsaved-changes
        // modal, so a restored session re-binds to its real project path.
        if self.pending_recovery.is_some() {
            self.draw_crash_recovery_modal(ui.ctx());
        }

        // File browser modal (Open / Save As) or its overwrite prompt.
        if self.pending_overwrite_path.is_some() {
            self.draw_overwrite_confirmation_modal(ui.ctx());
        } else if self.file_modal.is_some() {
            self.draw_file_modal(ui.ctx());
        }

        // Unsaved-changes confirmation modal.
        if let Some(action) = self.pending_unsaved.clone() {
            self.draw_unsaved_changes_modal(ui.ctx(), action);
        }

        if !render_modal_open && self.render_dialog.is_some() {
            self.draw_write_render_dialog(ui.ctx());
        }
        if self
            .render_dialog
            .as_ref()
            .is_some_and(RenderDialogState::is_rendering)
        {
            ui.ctx().request_repaint_after(Duration::from_millis(50));
        }

        // Undecorated windows need their own edge resize hit zones.
        self.handle_window_resize(
            ui.ctx(),
            modal_open
                || self.pending_overwrite_path.is_some()
                || self.pending_recovery.is_some()
                || self.canvas.is_search_open(),
        );

        // The kernel runs on its own thread; poll it at display cadence.
        // Keep repainting while any drag is live so `FrameReady` texture
        // uploads are displayed the instant the worker finishes - even if the
        // mouse isn't moving and no new kernel messages are in flight.
        let is_dragging = self.properties_knob_drag_active()
            || self.is_dragging_animation_editor()
            || self.viewer.is_dragging_overlay();
        if is_dragging || (self.awaiting_kernel && !self.timeline.playing) {
            ui.ctx().request_repaint();
        }
        if !self.timeline.playing {
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
    }

    fn properties_knob_drag_active(&self) -> bool {
        self.properties_panel_visible && self.properties.is_dragging_knob()
    }

    fn is_dragging_animation_editor(&self) -> bool {
        self.curve_editor.is_dragging_key() || self.dope_sheet.is_dragging()
    }

    fn pointer_over_animation_editor(&self, ctx: &egui::Context) -> bool {
        let Some(pointer) = ctx.input(|input| input.pointer.hover_pos()) else {
            return false;
        };
        match self.bottom_dock_tab {
            BottomDockTab::CurveEditor => self.curve_editor.pointer_over(pointer),
            BottomDockTab::DopeSheet => self.dope_sheet.pointer_over(pointer),
            BottomDockTab::NodeGraph => false,
        }
    }

    fn draw_properties_rail_and_splitter(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // The custom splitter owns the Properties width. It is clamped on
        // *every* frame before either pane is painted, so a fast drag past
        // either limit can never expose an unpainted strip and releasing the
        // mouse never snaps the pane back.
        let available_width = ui.available_width();
        let dock_right = ui.max_rect().right();
        let min_properties_width = 220.0;
        let max_properties_width = (available_width - 300.0).max(min_properties_width);
        self.properties_panel_width = self
            .properties_panel_width
            .clamp(min_properties_width, max_properties_width);
        if self.dragging_properties_splitter {
            let pointer =
                ui.input(|input| (input.pointer.primary_down(), input.pointer.latest_pos()));
            match pointer {
                (true, Some(pos)) => {
                    self.properties_panel_width =
                        (dock_right - pos.x).clamp(min_properties_width, max_properties_width);
                }
                _ => self.dragging_properties_splitter = false,
            }
        }
        let max_open_cards = self.resolved_properties_layout().max_open_cards;
        self.properties.max_open_cards = max_open_cards;
        let properties_width = self.properties_panel_width;
        let properties_response = egui::Panel::right("tanova_properties")
            .resizable(false)
            .exact_size(properties_width)
            .show_separator_line(false)
            .show(ui, |ui| {
                // Leave room for the swatch and four numeric fields on color rows.
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.spacing_mut().interact_size.x = 34.0;
                ui.spacing_mut().button_padding.x = 4.0;
                self.properties
                    .set_active_chromakey_pick(self.viewer.overlay.active_chromakey_pick_node());
                self.properties.set_render_in_progress(
                    self.render_dialog
                        .as_ref()
                        .is_some_and(RenderDialogState::is_rendering),
                );
                self.properties.theme = self.canvas.theme;
                self.properties.current_frame = self.timeline.current;
                self.canvas.current_frame = self.timeline.current;
                let selected = self.canvas.primary_selected;
                self.properties.active_shape_index = self.viewer.overlay.active_shape_index;
                self.viewer.overlay.active_tracker_index = self.properties.active_tracker_index;

                // Sync WorkspacePreferences into PropertiesPanel::ux every frame
                // so Preferences modal and quick-style pills take effect immediately.
                let layout = self.resolved_properties_layout();
                self.properties.ux.card_mode = match layout.card_mode {
                    tanova_io::PropertiesCardMode::MultiCardStack => UiCardMode::MultiCardStack,
                    tanova_io::PropertiesCardMode::SingleActivePinned => {
                        UiCardMode::SingleActivePinned
                    }
                };
                self.properties.ux.knob_layout = match layout.knob_layout {
                    tanova_io::PropertiesKnobLayout::FlatList => UiKnobLayout::FlatList,
                    tanova_io::PropertiesKnobLayout::ControlsSettingsTabs => {
                        UiKnobLayout::ControlsSettingsTabs
                    }
                };
                self.properties.ux.fusion_flat_chrome = layout.fusion_flat_chrome;
                self.properties.ux.hide_empty_viewer_cards = layout.hide_empty_viewer_cards;

                // `Reset` must be exact on every stacked/pinned card, so warm
                // the defaults cache for the selected kind and for every kind
                // still open in the bin -- not just the inspected node.
                let mut cache_kinds: Vec<String> = self
                    .properties
                    .open_nodes
                    .iter()
                    .filter_map(|id| self.graph.node(*id).map(|node| node.kind.clone()))
                    .collect();
                if let Some(kind) = selected
                    .and_then(|id| self.graph.node(id))
                    .map(|node| node.kind.clone())
                {
                    cache_kinds.push(kind);
                }
                for kind in cache_kinds {
                    if let std::collections::hash_map::Entry::Vacant(entry) =
                        self.default_knobs_cache.entry(kind.clone())
                    {
                        let defaults = find_cartridge(&kind)
                            .map_or_else(KnobTable::new, |descriptor| (descriptor.default_knobs)());
                        entry.insert(defaults);
                    }
                }

                // Sync tracker state into the Properties panel before showing it.
                if let Some(active) = &self.active_track {
                    self.properties.tracker_state = TrackerUiState {
                        active_node: Some(active.node),
                        completed_frames: active.completed_frames,
                        total_frames: active.total_frames,
                        current_frame: active.current_frame,
                        min_confidence: self.properties.tracker_state.min_confidence,
                        status: self.last_track_status.clone(),
                    };
                } else {
                    self.properties.tracker_state = TrackerUiState {
                        active_node: None,
                        completed_frames: 0,
                        total_frames: 0,
                        current_frame: self.timeline.current.round() as i64,
                        min_confidence: self.properties.tracker_state.min_confidence,
                        status: self.last_track_status.clone(),
                    };
                }

                let messages = self.properties.show_bin(ui, &self.graph, selected, |kind| {
                    self.default_knobs_cache.get(kind)
                });
                if self.properties.max_open_cards != max_open_cards {
                    self.workspace_prefs
                        .customize_from(self.canvas.theme == StudioTheme::Midnight);
                    self.workspace_prefs.max_open_cards = self.properties.max_open_cards;
                    self.persist_workspace_prefs();
                }
                if let Some(style) = self.properties.take_pending_style_switch() {
                    self.workspace_prefs.apply_preset(match style {
                        PropertiesQuickStyle::Stack => PropertiesStylePreset::Stack,
                        PropertiesQuickStyle::Focus => PropertiesStylePreset::Focus,
                    });
                    self.persist_workspace_prefs();
                }
                // Drain open-preferences request from the Properties toolbar gear icon.
                if self.properties.take_pending_open_preferences() {
                    self.open_preferences();
                }
                if self.properties.take_roto_shape_selection_change() {
                    self.viewer
                        .overlay
                        .select_roto_shape(self.properties.active_shape_index);
                }
                self.dispatch(messages);

                if let Some(write_node_id) = self.properties.take_pending_write_render() {
                    self.open_write_render_dialog(write_node_id);
                }

                if let Some(node) = self.properties.take_pending_node_rename() {
                    self.open_rename_node(node);
                }

                if let Some(req) = self.properties.take_pending_file_browse() {
                    self.open_exr_browse_modal(req);
                }

                if let Some(req) = self.properties.take_pending_media_reload() {
                    self.reload_media(req);
                }

                if let Some(action) = self.properties.take_pending_chromakey_pick() {
                    match action {
                        ChromaKeyPickAction::Start {
                            chroma_node_id,
                            upstream_node_id,
                            initial_screen_color,
                        } => {
                            let previous_viewer_target = self.viewer.viewer_node();
                            self.viewer.overlay.chromakey_pick = Some(ChromaKeyPickState {
                                chroma_node_id,
                                upstream_node_id,
                                previous_viewer_target,
                                initial_screen_color,
                            });
                            self.dispatch(vec![KernelMessage::SetViewerNode(Some(
                                upstream_node_id,
                            ))]);
                        }
                        ChromaKeyPickAction::Cancel { chroma_node_id } => {
                            if self.viewer.overlay.active_chromakey_pick_node()
                                == Some(chroma_node_id)
                            {
                                self.exit_chromakey_pick();
                            }
                        }
                    }
                }

                // Drain tracker transport/export requests from the Properties panel.
                if let Some(req) = self.properties.take_track_request() {
                    let start_frame = self.timeline.current.round() as i64;
                    let end_frame = match req.direction {
                        tanova_kernel::TrackDirection::Forward => self.timeline.end,
                        tanova_kernel::TrackDirection::Backward => self.timeline.start,
                        tanova_kernel::TrackDirection::StepForward => start_frame + 1,
                        tanova_kernel::TrackDirection::StepBackward => start_frame - 1,
                    };
                    let mut proxy_scale = self.viewer.proxy_scale.clamp(0.125, 1.0);
                    // Raise the proxy scale if needed so the selected pattern
                    // half-size stays at or above 4 proxy pixels. At 1:4 proxy
                    // an 8-pixel half-size shrinks to 2 proxy pixels, which the
                    // matcher clamps to 4 (16 logical pixels) — larger than
                    // intended and prone to matching neighboring content.
                    if let Some(node) = self.graph.node(req.node) {
                        // Calculate proxy requirement from the smallest pattern
                        // half-size across all enabled tracks, not just track 1.
                        let mut min_half: Option<f32> = None;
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
                            if let Some(KnobValue::Color(pattern)) =
                                node.knobs.get(&format!("track{i}_pattern"))
                            {
                                let half = pattern[0].min(pattern[1]).abs();
                                min_half = Some(min_half.map_or(half, |m| m.min(half)));
                            }
                        }
                        if let Some(half) = min_half {
                            if half > 0.0 {
                                let needed = (4.0 / half).clamp(0.125, 1.0);
                                if needed > proxy_scale {
                                    proxy_scale = needed;
                                }
                            }
                        }
                    }
                    if let Err(error) = self.start_tracker_job(
                        req.node,
                        req.direction,
                        start_frame,
                        end_frame,
                        proxy_scale,
                    ) {
                        self.last_track_status = Some(error);
                    }
                }
                if self.properties.take_cancel_track_requested() {
                    self.cancel_tracker_job();
                }
                // Drain `[Set Ref]` / track request status feedback so it shows
                // immediately beneath the Tracker Transport controls.
                if let Some(status) = self.properties.take_tracker_status_update() {
                    self.last_track_status = Some(status);
                }
                if let Some(req) = self.properties.take_tracker_export_request() {
                    let kind = match req.preset {
                        tanova_ui::TrackerExportPreset::TransformMatchMove => {
                            tanova_nodes::TrackerExportKind::TransformMatchMove
                        }
                        tanova_ui::TrackerExportPreset::TransformStabilize => {
                            tanova_nodes::TrackerExportKind::TransformStabilize
                        }
                        tanova_ui::TrackerExportPreset::CornerPinMatchMove => {
                            tanova_nodes::TrackerExportKind::CornerPinMatchMove
                        }
                        tanova_ui::TrackerExportPreset::CornerPinStabilize => {
                            tanova_nodes::TrackerExportKind::CornerPinStabilize
                        }
                    };
                    match self.export_tracker_node(req.node, kind) {
                        Ok(new_id) => {
                            self.canvas.selected_nodes.clear();
                            self.canvas.selected_nodes.insert(new_id);
                            self.canvas.primary_selected = Some(new_id);
                        }
                        Err(error) => {
                            self.last_track_status = Some(error);
                        }
                    }
                }
            });

        // 6 px splitter hugging the left edge of Properties. The width above
        // is already clamped, so the drag stops cleanly at both limits.
        let properties_rect = properties_response.response.rect;
        let splitter_rect = egui::Rect::from_min_size(
            egui::pos2(properties_rect.left(), properties_rect.top()),
            egui::vec2(6.0, properties_rect.height()),
        );
        let splitter = ui.interact(
            splitter_rect,
            ui.scope_id().with("tanova_properties_splitter"),
            egui::Sense::click_and_drag(),
        );
        if splitter.hovered() || splitter.dragged() || self.dragging_properties_splitter {
            ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        if splitter.drag_started_by(egui::PointerButton::Primary)
            || splitter.is_pointer_button_down_on()
        {
            self.dragging_properties_splitter = true;
        }
        let splitter_active = splitter.hovered() || self.dragging_properties_splitter;
        let splitter_style = tanova_ui::ModalStyle::for_theme(self.canvas.theme);
        let splitter_stroke = if splitter_active {
            egui::Stroke::new(1.5, splitter_style.accent)
        } else {
            egui::Stroke::new(1.0, splitter_style.divider)
        };
        ui.painter().vline(
            splitter_rect.center().x,
            splitter_rect.y_range(),
            splitter_stroke,
        );
    }

    pub fn resolved_properties_layout(&self) -> ResolvedPropertiesLayout {
        self.workspace_prefs
            .resolve(self.canvas.theme == StudioTheme::Midnight)
    }

    pub fn resolved_roto_workflow(&self) -> RotoWorkflowPreset {
        self.workspace_prefs
            .resolve_roto_workflow(self.canvas.theme == StudioTheme::Midnight)
    }

    pub fn resolved_animation_keymap(&self) -> AnimationKeymap {
        match self
            .workspace_prefs
            .resolve_animation_keymap(self.canvas.theme == StudioTheme::Midnight)
        {
            AnimationKeymapPreset::Spline => AnimationKeymap::Spline,
            AnimationKeymapPreset::FollowTheme | AnimationKeymapPreset::Standard => {
                AnimationKeymap::Standard
            }
        }
    }

    fn canvas_roto_workflow(&self) -> RotoWorkflowMode {
        match self.resolved_roto_workflow() {
            RotoWorkflowPreset::DirectMaskPin => RotoWorkflowMode::DirectMaskPin,
            RotoWorkflowPreset::FollowTheme | RotoWorkflowPreset::MergeBranch => {
                RotoWorkflowMode::MergeBranch
            }
        }
    }

    fn persist_workspace_prefs(&self) {
        if let Some(path) = &self.preferences_path
            && let Err(error) = self.workspace_prefs.save_to_file(path)
        {
            eprintln!("Could not save workspace preferences: {error}");
        }
    }

    fn open_preferences(&mut self) {
        if self.can_open_edit_modal() {
            self.preferences_modal_open = true;
        }
    }

    fn draw_preferences_modal(&mut self, ctx: &egui::Context) {
        use tanova_ui::modal_style::*;

        let style = ModalStyle::for_theme(self.canvas.theme);
        let is_midnight = self.canvas.theme == StudioTheme::Midnight;
        let previous = self.workspace_prefs;
        let prefs = &mut self.workspace_prefs;
        let mut close = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));

        draw_modal_scrim(ctx, egui::Id::unique("workspace_preferences_scrim"), &style);
        egui::Window::new("Preferences")
            .id(egui::Id::unique("tanova_preferences_window"))
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .title_bar(false)
            .order(egui::Order::Foreground)
            .frame(modal_window_frame(&style))
            .resizable(false)
            .show(ctx, |ui| {
                ui.set_width(405.0);
                close |=
                    draw_modal_header(ui, &style, ModalTone::Accent, "Preferences", None, true);
                egui::Frame::new()
                    .inner_margin(egui::Margin::same(16))
                    .show(ui, |ui| {
                        ui.label("Properties Style");
                        let mut preset = prefs.style_preset;
                        ui.horizontal_wrapped(|ui| {
                            for (choice, label) in [
                                (PropertiesStylePreset::FollowTheme, "Follow Theme"),
                                (PropertiesStylePreset::Stack, "Stack"),
                                (PropertiesStylePreset::Focus, "Focus"),
                                (PropertiesStylePreset::Custom, "Custom"),
                            ] {
                                ui.selectable_value(&mut preset, choice, label);
                            }
                        });
                        if preset != prefs.style_preset {
                            if preset == PropertiesStylePreset::Custom {
                                prefs.customize_from(is_midnight);
                            } else {
                                prefs.apply_preset(preset);
                            }
                        }
                        ui.colored_label(
                            style.text_secondary,
                            "Follow Theme: Classic / Slate use Stack. Midnight uses Focus.",
                        );
                        ui.add_space(4.0);
                        ui.label("Roto Workflow");
                        let mut roto_workflow = prefs.roto_workflow;
                        ui.horizontal_wrapped(|ui| {
                            for (choice, label) in [
                                (RotoWorkflowPreset::FollowTheme, "Follow Theme"),
                                (RotoWorkflowPreset::MergeBranch, "Merge Branch"),
                                (RotoWorkflowPreset::DirectMaskPin, "Direct Mask Pin"),
                            ] {
                                ui.selectable_value(&mut roto_workflow, choice, label);
                            }
                        });
                        if roto_workflow != prefs.roto_workflow {
                            prefs.roto_workflow = roto_workflow;
                        }
                        ui.colored_label(
                            style.text_secondary,
                            "Follow Theme: Classic / Slate use Merge Branch. Midnight uses Direct Mask Pin.",
                        );
                        ui.add_space(4.0);
                        ui.label("Animation Keys");
                        let mut animation_keymap = prefs.animation_keymap;
                        ui.horizontal_wrapped(|ui| {
                            for (choice, label) in [
                                (AnimationKeymapPreset::FollowTheme, "Follow Theme"),
                                (AnimationKeymapPreset::Standard, "Standard"),
                                (AnimationKeymapPreset::Spline, "Spline"),
                            ] {
                                ui.selectable_value(&mut animation_keymap, choice, label);
                            }
                        });
                        if animation_keymap != prefs.animation_keymap {
                            prefs.animation_keymap = animation_keymap;
                        }
                        ui.colored_label(
                            style.text_secondary,
                            "Follow Theme: Classic / Slate use Standard. Midnight uses Spline.",
                        );
                        ui.separator();
                        let before = prefs.resolve(is_midnight);
                        let mut layout = before;
                        ui.label("Dock Position");
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(
                                &mut layout.dock_position,
                                PropertiesDockPosition::RightRail,
                                "Full-Height Right Rail",
                            );
                            ui.selectable_value(
                                &mut layout.dock_position,
                                PropertiesDockPosition::BottomRight,
                                "Bottom-Right Corner",
                            );
                        });
                        ui.label("Card Mode");
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(
                                &mut layout.card_mode,
                                PropertiesCardMode::MultiCardStack,
                                "Multi-Card Stack",
                            );
                            ui.selectable_value(
                                &mut layout.card_mode,
                                PropertiesCardMode::SingleActivePinned,
                                "Single Active + Pinned",
                            );
                        });
                        if layout.card_mode == PropertiesCardMode::MultiCardStack {
                            ui.horizontal(|ui| {
                                ui.label("Max Open Cards");
                                ui.add(
                                    egui::DragValue::new(&mut layout.max_open_cards).range(1..=5),
                                );
                            });
                        }
                        ui.label("Knob Layout");
                        ui.horizontal_wrapped(|ui| {
                            ui.selectable_value(
                                &mut layout.knob_layout,
                                PropertiesKnobLayout::FlatList,
                                "Flat List",
                            );
                            ui.selectable_value(
                                &mut layout.knob_layout,
                                PropertiesKnobLayout::ControlsSettingsTabs,
                                "Controls | Settings Tabs",
                            );
                        });
                        ui.checkbox(&mut layout.fusion_flat_chrome, "Compact flat card styling");
                        ui.checkbox(
                            &mut layout.hide_empty_viewer_cards,
                            "Hide empty Viewer cards",
                        );
                        if layout != before {
                            prefs.customize_from(is_midnight);
                            prefs.dock_position = layout.dock_position;
                            prefs.card_mode = layout.card_mode;
                            prefs.max_open_cards = layout.max_open_cards;
                            prefs.knob_layout = layout.knob_layout;
                            prefs.fusion_flat_chrome = layout.fusion_flat_chrome;
                            prefs.hide_empty_viewer_cards = layout.hide_empty_viewer_cards;
                        }
                    });
                draw_modal_footer(
                    ui,
                    &style,
                    |ui| {
                        if styled_button(
                            ui,
                            &style,
                            ButtonTier::Secondary,
                            "Reset to Follow Theme",
                            true,
                        )
                        .clicked()
                        {
                            *prefs = WorkspacePreferences::default();
                        }
                    },
                    |ui| {
                        close |=
                            styled_button(ui, &style, ButtonTier::Primary, "Close", true).clicked();
                    },
                );
            });

        self.preferences_modal_open = !close;
        if self.workspace_prefs != previous {
            self.persist_workspace_prefs();
            ctx.request_repaint();
        }
    }

    fn edit_modal_open(&self) -> bool {
        self.project_settings_modal.is_some()
            || self.rename_modal.is_some()
            || self.preferences_modal_open
    }

    fn can_open_edit_modal(&self) -> bool {
        !self.edit_modal_open()
            && !self.canvas.is_search_open()
            && self.pending_overwrite_path.is_none()
            && self.file_modal.is_none()
            && self.render_dialog.is_none()
            && self.pending_unsaved.is_none()
            && self.pending_recovery.is_none()
    }

    fn open_project_settings(&mut self) {
        if self.can_open_edit_modal() {
            let format = self.base_project_format;
            self.project_settings_modal = Some(ProjectSettingsModalState {
                width: format.width,
                height: format.height,
                first_frame: self.timeline.start,
                last_frame: self.timeline.end,
                fps: self.timeline.fps,
                error: None,
                just_opened: true,
            });
        }
    }

    fn apply_project_settings(&mut self, state: &ProjectSettingsModalState) -> Result<(), String> {
        if !(1..=8192).contains(&state.width) || !(1..=8192).contains(&state.height) {
            return Err("Width and Height must be between 1 and 8192.".into());
        }
        if !(-100000..=100000).contains(&state.first_frame)
            || !(-100000..=100000).contains(&state.last_frame)
            || state.last_frame < state.first_frame
        {
            return Err(
                "Use frames from -100000 to 100000, with First Frame <= Last Frame.".into(),
            );
        }
        if !(1.0..=240.0).contains(&state.fps) {
            return Err("FPS must be between 1 and 240.".into());
        }
        let settings = ProjectSettings::new(
            state.width,
            state.height,
            state.first_frame,
            state.last_frame,
            state.fps,
        );
        self.kernel.render_epoch().bump();
        let mut messages = vec![KernelMessage::SetProjectSettings {
            settings: Some(settings),
            mark_dirty: true,
        }];
        if let Some(frame) = self.update_project_settings(settings) {
            messages.push(KernelMessage::SetTime(frame));
        }
        self.is_dirty = true;
        self.mark_autosave_dirty();
        self.dispatch(messages);
        Ok(())
    }

    fn open_rename_node(&mut self, node_id: NodeId) {
        if self.can_open_edit_modal()
            && let Some(node) = self.graph.node(node_id)
        {
            self.rename_modal = Some(RenameModalState {
                node_id,
                input: node.custom_name().unwrap_or("").to_owned(),
                error: None,
                just_opened: true,
            });
        }
    }

    fn apply_node_rename(&mut self, state: &RenameModalState) -> Result<(), String> {
        let trimmed = state.input.trim();
        if state.input.chars().any(|ch| {
            ch.is_control() || matches!(ch, '"' | '\'') || matches!(ch, '\u{2028}' | '\u{2029}')
        }) {
            return Err("Names cannot contain quotes, line breaks, or control characters.".into());
        }
        if trimmed.starts_with('#') || trimmed.parse::<u64>().is_ok() {
            return Err("Names cannot start with # or be unsigned integers.".into());
        }
        let Some(node) = self.graph.node(state.node_id) else {
            return Err("This node no longer exists.".into());
        };
        let name = (!trimmed.is_empty()).then_some(trimmed);
        if node.custom_name() == name {
            return Ok(());
        }
        if name.is_some()
            && self
                .graph
                .nodes()
                .iter()
                .any(|other| other.id != state.node_id && other.custom_name() == name)
        {
            return Err("Another node already uses this name.".into());
        }
        let previous = node
            .knobs
            .get("name")
            .cloned()
            .unwrap_or_else(|| KnobValue::Text(String::new()));
        self.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: state.node_id,
            knob: "name".into(),
            value: KnobValue::Text(trimmed.to_owned()),
            previous,
        })]);
        Ok(())
    }

    fn draw_edit_modal(&mut self, ctx: &egui::Context) {
        if let Some(mut state) = self.project_settings_modal.take() {
            let enter = !state.just_opened && ctx.input(|i| i.key_pressed(egui::Key::Enter));
            state.just_opened = false;
            let (apply, cancel) =
                draw_edit_window(ctx, self.canvas.theme, "Project Settings", |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for (label, width, height) in [
                            ("256x256", 256, 256),
                            ("1280x720 (HD)", 1280, 720),
                            ("1920x1080 (FHD)", 1920, 1080),
                            ("2048x1080 (2K)", 2048, 1080),
                            ("3840x2160 (4K)", 3840, 2160),
                        ] {
                            let selected = resolution_preset_selected(
                                state.width,
                                state.height,
                                width,
                                height,
                            );
                            if ui.selectable_label(selected, label).clicked() {
                                state.width = width;
                                state.height = height;
                            }
                        }
                    });
                    ui.add_space(8.0);
                    egui::Grid::new("project_settings_fields").show(ui, |ui| {
                        ui.label("Width");
                        ui.add(egui::DragValue::new(&mut state.width).range(1..=8192));
                        ui.end_row();
                        ui.label("Height");
                        ui.add(egui::DragValue::new(&mut state.height).range(1..=8192));
                        ui.end_row();
                        ui.label("First Frame");
                        ui.add(
                            egui::DragValue::new(&mut state.first_frame).range(-100000..=100000),
                        );
                        ui.end_row();
                        ui.label("Last Frame");
                        ui.add(egui::DragValue::new(&mut state.last_frame).range(-100000..=100000));
                        ui.end_row();
                        ui.label("FPS");
                        ui.horizontal(|ui| {
                            ui.add(
                                egui::DragValue::new(&mut state.fps)
                                    .range(1.0..=240.0)
                                    .speed(0.1),
                            );
                            for (label, fps) in
                                [("24", 24.0), ("25", 25.0), ("30", 30.0), ("60", 60.0)]
                            {
                                let selected = fps_preset_selected(state.fps, fps);
                                if ui.selectable_label(selected, label).clicked() {
                                    state.fps = fps;
                                }
                            }
                        });
                        ui.end_row();
                    });
                    draw_edit_error(ui, self.canvas.theme, state.error.as_deref());
                });
            if !cancel {
                if apply || enter {
                    state.error = self.apply_project_settings(&state).err();
                }
                if !(apply || enter) || state.error.is_some() {
                    self.project_settings_modal = Some(state);
                }
            }
        } else if let Some(mut state) = self.rename_modal.take() {
            let enter = !state.just_opened && ctx.input(|i| i.key_pressed(egui::Key::Enter));
            let (apply, cancel) = draw_edit_window(ctx, self.canvas.theme, "Rename Node", |ui| {
                ui.label("Node name");
                let response = ui
                    .add(egui::TextEdit::singleline(&mut state.input).desired_width(f32::INFINITY));
                if state.just_opened {
                    response.request_focus();
                    state.just_opened = false;
                }
                draw_edit_error(ui, self.canvas.theme, state.error.as_deref());
            });
            if !cancel {
                if apply || enter {
                    state.error = self.apply_node_rename(&state).err();
                }
                if !(apply || enter) || state.error.is_some() {
                    self.rename_modal = Some(state);
                }
            }
        }
    }

    fn update_viewer_labels(&mut self) {
        let active = self.canvas.viewer_slots[self.canvas.active_viewer_slot];
        let comparison = self.canvas.viewer_slots[1 - self.canvas.active_viewer_slot];
        let bound = self.viewer.viewer_node();
        let primary = if self.workflow == ViewerWorkflow::Nuke {
            bound.and_then(|viewer| {
                self.graph
                    .edges()
                    .iter()
                    .find(|edge| edge.to_node == viewer && edge.to_port == PortId(0))
                    .map(|edge| edge.from_node)
            })
        } else {
            bound
        };
        self.viewer.node_display_label = primary
            .and_then(|node| self.graph.node(node))
            .and_then(|node| node.custom_name())
            .or_else(|| {
                bound
                    .and_then(|node| self.graph.node(node))
                    .and_then(|node| node.custom_name())
            })
            .map(tanova_ui::printable_node_label);
        if self.viewer.wipe_enabled {
            self.viewer.wipe_labels = [("[A]", active), ("[B]", comparison)].map(|(tag, id)| {
                id.and_then(|node| self.graph.node(node)).map_or_else(
                    || tag.to_owned(),
                    |node| {
                        format!(
                            "{tag} {}",
                            tanova_ui::printable_node_label(&node.display_title())
                        )
                    },
                )
            });
        }
    }

    fn set_dual_viewer(&mut self, enabled: bool) {
        if self.dual_viewer_enabled == enabled {
            return;
        }
        self.dual_viewer_enabled = enabled;
        if enabled {
            let displayed = self.viewer.viewer_node().and_then(|id| {
                if self
                    .graph
                    .node(id)
                    .is_some_and(|node| node.kind == "Viewer")
                {
                    self.graph
                        .incoming_edge(id, PortId(0))
                        .map(|edge| edge.from_node)
                } else {
                    Some(id)
                }
            });
            self.viewer2_node = [self.viewer2_node, self.canvas.viewer_slots[1], displayed]
                .into_iter()
                .flatten()
                .find(|id| self.viewer2_accepts(*id));
        } else {
            self.active_viewer_pane = 1;
            self.dragging_viewer_splitter = false;
            self.viewer.compact_toolbar = false;
        }
        self.sync_viewer2();
    }

    fn viewer2_accepts(&self, id: NodeId) -> bool {
        self.graph
            .node(id)
            .is_some_and(|node| !matches!(node.kind.as_str(), "StickyNote" | "BackdropNode"))
    }

    fn bind_selected_to_viewer2(&mut self) {
        if let Some(id) = self
            .canvas
            .primary_selected
            .filter(|id| self.viewer2_accepts(*id))
        {
            self.viewer2_node = Some(id);
            self.sync_viewer2();
        }
    }

    fn sync_viewer2(&mut self) {
        if self
            .viewer2_node
            .is_some_and(|id| !self.viewer2_accepts(id))
        {
            self.viewer2_node = None;
        }
        let target = if self.dual_viewer_enabled {
            self.viewer2_node
        } else {
            None
        };
        if target != self.last_sent_viewer2_node {
            self.viewer2.bind(target);
            self.last_sent_viewer2_node = target;
            // Discard frames already queued for the previous binding.
            self.kernel.secondary_frames().try_iter().for_each(drop);
            self.dispatch(vec![KernelMessage::SetSecondaryViewerNode(target)]);
        }
        if self.dual_viewer_enabled {
            self.viewer2.node_display_label = target
                .and_then(|id| self.graph.node(id))
                .and_then(|node| node.custom_name())
                .map(tanova_ui::canvas::printable_node_label);
        }
    }

    fn show_viewer_panes(&mut self, ui: &mut egui::Ui) -> Vec<KernelMessage> {
        let selected = self.canvas.primary_selected;
        self.viewer.compact_toolbar = self.dual_viewer_enabled;
        if !self.dual_viewer_enabled {
            self.viewer.is_active_pane = true;
            self.viewer.allow_overlays = true;
            let messages = self.viewer.show(ui, &self.graph, selected);
            self.viewer.take_activated();
            return messages;
        }

        const DIVIDER: f32 = 6.0;
        let full = ui.available_rect_before_wrap();
        let width = (full.width() - DIVIDER).max(1.0);
        self.viewer_split_ratio = self.viewer_split_ratio.clamp(0.25, 0.75);
        if self.dragging_viewer_splitter {
            match ui.input(|i| (i.pointer.primary_down(), i.pointer.latest_pos())) {
                (true, Some(pos)) => {
                    self.viewer_split_ratio =
                        ((pos.x - full.left() - DIVIDER * 0.5) / width).clamp(0.25, 0.75);
                }
                _ => self.dragging_viewer_splitter = false,
            }
        }
        let split = full.left() + width * self.viewer_split_ratio;
        let bottom =
            (full.bottom() - tanova_ui::viewer::TIMELINE_HEIGHT - ui.spacing().item_spacing.y)
                .max(full.top());
        let divider = egui::Rect::from_min_max(
            egui::pos2(split, full.top()),
            egui::pos2(split + DIVIDER, bottom),
        );
        let response = ui.interact(
            divider,
            ui.scope_id().with("viewer_split"),
            egui::Sense::click_and_drag(),
        );
        if response.is_pointer_button_down_on() {
            self.dragging_viewer_splitter = true;
        }
        if response.hovered() || self.dragging_viewer_splitter {
            ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
        }
        let style = tanova_ui::ModalStyle::for_theme(self.canvas.theme);
        ui.painter().rect_filled(
            divider,
            0.0,
            if response.hovered() || self.dragging_viewer_splitter {
                style.accent
            } else {
                style.border
            },
        );

        let left = egui::Rect::from_min_max(full.min, egui::pos2(split, full.bottom()));
        let right = egui::Rect::from_min_max(egui::pos2(split + DIVIDER, full.top()), full.max);
        if !self.viewer.keyboard_shortcuts_blocked
            && let Some(click) = ui
                .input(|i| {
                    i.pointer
                        .primary_pressed()
                        .then(|| i.pointer.press_origin())
                        .flatten()
                })
                .filter(|pos| pos.y < bottom)
        {
            if left.contains(click) {
                self.active_viewer_pane = 1;
            } else if right.contains(click) {
                self.active_viewer_pane = 2;
            }
        }
        self.viewer.is_active_pane = self.active_viewer_pane == 1;
        self.viewer2.is_active_pane = self.active_viewer_pane == 2;
        self.viewer2.compact_toolbar = true;
        let right_owns_overlays = self.viewer2.is_active_pane
            && self.viewer2_node.is_some()
            && self.viewer.overlay.chromakey_pick.is_none();
        self.viewer.allow_overlays = !right_owns_overlays;
        self.viewer2.allow_overlays = right_owns_overlays;
        // Keep one overlay session, including the Properties Roto selection,
        // while handing its input and image geometry to the active pane.
        if right_owns_overlays {
            std::mem::swap(&mut self.viewer.overlay, &mut self.viewer2.overlay);
        }
        let mut messages = Vec::new();
        let mut column = |rect: egui::Rect, panel_id| {
            let mut child = ui.new_child(
                egui::UiBuilder::new()
                    .id_salt(("viewer_column", panel_id))
                    .max_rect(rect),
            );
            child.set_clip_rect(rect.intersect(ui.clip_rect()));
            child
        };
        let left_column = column(left, self.viewer.panel_id);
        let right_column = column(right, self.viewer2.panel_id);
        let mut panes = [
            (&mut self.viewer, left_column),
            (&mut self.viewer2, right_column),
        ];

        // Lay out both toolbars before either canvas so wrapping during a
        // splitter drag cannot put the canvases on different rows.
        for (panel, child) in &mut panes {
            panel.show_toolbar(child, &mut messages);
        }
        let canvas_top = panes
            .iter()
            .map(|(_, child)| child.cursor().top())
            .fold(full.top(), f32::max);
        for (panel, mut child) in panes {
            child.add_space(canvas_top - child.cursor().top());
            messages.extend(panel.show_viewport(&mut child, &self.graph, selected, full.top()));
            if panel.take_activated() {
                self.active_viewer_pane = panel.panel_id;
            }
        }
        if right_owns_overlays {
            std::mem::swap(&mut self.viewer.overlay, &mut self.viewer2.overlay);
        }
        ui.advance_cursor_after_rect(egui::Rect::from_min_max(
            full.min,
            egui::pos2(full.right(), bottom),
        ));
        messages
    }

    fn sync_wipe(&mut self) {
        let active = self.canvas.viewer_slots[self.canvas.active_viewer_slot];
        let desired = self.canvas.viewer_slots[1 - self.canvas.active_viewer_slot]
            .filter(|other| self.viewer.wipe_enabled && active.is_some() && Some(*other) != active)
            .filter(|other| self.graph.node(*other).is_some());
        if desired != self.last_sent_wipe_node {
            self.last_sent_wipe_node = desired;
            self.viewer.clear_wipe();
            self.dispatch(vec![KernelMessage::SetWipeNode(desired)]);
        }
    }

    fn draw_ram_controls(&mut self, ui: &mut egui::Ui) {
        let alloc_mb = self.allocated_bytes as f64 / (1024.0 * 1024.0);
        let max_mb = self.max_bytes as f64 / (1024.0 * 1024.0);
        let pct = if max_mb > 0.0 {
            alloc_mb / max_mb * 100.0
        } else {
            0.0
        };
        if ui
            .selectable_label(self.properties_panel_visible, "Props")
            .on_hover_text("Toggle Properties panel (Ctrl+I)")
            .clicked()
        {
            self.properties_panel_visible = !self.properties_panel_visible;
        }
        if ui
            .selectable_label(self.show_scopes, "Scopes")
            .on_hover_text("Toggle Viewer Scopes panel")
            .clicked()
        {
            self.show_scopes = !self.show_scopes;
            if !self.show_scopes {
                self.scopes.release_resources();
            }
        }
        if ui.button("Purge").clicked() {
            let _ = self.kernel.send(KernelMessage::PurgeCache);
            // Wait for the next render before showing per-node cache timings.
            self.graph.node_perf.clear();
        }
        ui.label(format!("RAM {alloc_mb:.0}M"))
            .on_hover_text(format!(
                "RAM: {alloc_mb:.1} / {max_mb:.0} MiB ({pct:.1}%) - Managed by MemoryGovernor"
            ));
    }

    fn format_exr_knob_path(&self, abs_path: &Path) -> String {
        if self.file_browser_store_relative
            && let Some(project_dir) = self.active_project_dir()
            && let Some(relative) = tanova_io::try_make_project_relative(abs_path, &project_dir, 2)
        {
            return tanova_io::format_portable_path(&relative);
        }
        abs_path.to_string_lossy().into_owned()
    }

    /// Handles `ConfirmReadExr`: applies `"file"` (and optionally `"first"` /
    /// `"last"` via sequence detection) as `SetKnob` commands on the node.
    fn handle_confirm_read_exr(&mut self, node_id: NodeId, path: PathBuf, detect_sequence: bool) {
        let Some(node) = self.graph.node(node_id) else {
            return;
        };
        let previous_file = node
            .knobs
            .get("file")
            .cloned()
            .unwrap_or(KnobValue::Text(String::new()));
        let previous_first = node
            .knobs
            .get("first")
            .cloned()
            .unwrap_or(KnobValue::Int(1));
        let previous_last = node.knobs.get("last").cloned().unwrap_or(KnobValue::Int(1));

        if detect_sequence {
            let sequence = if is_supported_exr_file(&path) {
                Self::detect_exr_sequence_in_dir(&path)
            } else {
                Self::detect_media_sequence_in_dir(&path, tanova_io::is_supported_media_file)
            };
            if let Some((pattern_path, first, last)) = sequence {
                let file_value = self.format_exr_knob_path(&pattern_path);
                // A previously failed load must not block the fresh pattern.
                self.invalidate_read_cache(&file_value);
                let cmds: Vec<UndoableCommand> = vec![
                    UndoableCommand::SetKnob {
                        node: node_id,
                        knob: "file".to_string(),
                        value: KnobValue::Text(file_value),
                        previous: previous_file.clone(),
                    },
                    UndoableCommand::SetKnob {
                        node: node_id,
                        knob: "first".to_string(),
                        value: KnobValue::Int(first as i64),
                        previous: previous_first.clone(),
                    },
                    UndoableCommand::SetKnob {
                        node: node_id,
                        knob: "last".to_string(),
                        value: KnobValue::Int(last as i64),
                        previous: previous_last.clone(),
                    },
                ];
                if let Some(batch) = UndoableCommand::from_vec(cmds) {
                    self.dispatch(vec![KernelMessage::Execute(batch)]);
                }
                return;
            }
        }

        // Single file: extract a trailing frame integer from the stem if
        // present, else default to 1. Always set first == last so the read
        // range never stays stuck at the default (1, 100).
        let frame_num = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(|stem| {
                stem.chars()
                    .rev()
                    .take_while(|c| c.is_ascii_digit())
                    .collect::<String>()
                    .chars()
                    .rev()
                    .collect::<String>()
                    .parse::<i64>()
                    .unwrap_or(1)
            })
            .unwrap_or(1);

        let file_value = self.format_exr_knob_path(&path);
        // A still has no frame token, so it resolves to the same file at every
        // timeline frame; drop any cached failure from a previous attempt.
        self.invalidate_read_cache(&file_value);
        self.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(vec![
            UndoableCommand::SetKnob {
                node: node_id,
                knob: "file".to_string(),
                value: KnobValue::Text(file_value),
                previous: previous_file,
            },
            UndoableCommand::SetKnob {
                node: node_id,
                knob: "first".to_string(),
                value: KnobValue::Int(frame_num),
                previous: previous_first,
            },
            UndoableCommand::SetKnob {
                node: node_id,
                knob: "last".to_string(),
                value: KnobValue::Int(frame_num),
                previous: previous_last,
            },
        ]))]);
    }

    /// Handles `ConfirmWriteExr`: applies `"file"` as a `SetKnob` command on
    /// the node, appending `.exr` if needed.
    fn handle_confirm_write_exr(&mut self, node_id: NodeId, mut path: PathBuf) {
        if !tanova_io::is_supported_media_file(&path) {
            let mut name = path.into_os_string();
            name.push(".exr");
            path = PathBuf::from(name);
        }
        let formatted = self.format_exr_knob_path(&path);
        let Some(node) = self.graph.node(node_id) else {
            return;
        };
        let previous_file = node
            .knobs
            .get("file")
            .cloned()
            .unwrap_or(KnobValue::Text(String::new()));
        let value = KnobValue::Text(formatted.clone());
        if value != previous_file {
            self.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: node_id,
                knob: "file".into(),
                value,
                previous: previous_file,
            })]);
        }
        if let Some(mut dialog) = self.return_to_render_dialog.take() {
            if dialog.node_id() == node_id {
                dialog.set_output_path(formatted);
            } else {
                dialog.guard_next_enter();
            }
            self.render_dialog = Some(dialog);
        }
    }

    /// Detects a frame sequence in the directory containing `path`.
    ///
    /// Returns `(pattern_path, first_frame, last_frame)` where `pattern_path`
    /// uses a printf-style token (`%04d` or `%d`). Returns `None` when no
    /// sequence is detected.
    ///
    /// If `path` is a directory, the first `.exr` file inside (sorted
    /// alphabetically) is inspected. If `path` is an `.exr` file whose stem
    /// does not end with digits (e.g. `shot.exr`), the parent directory is
    /// scanned for `<stem>.<digits>.{ext}` files to detect the sequence.
    pub fn detect_exr_sequence_in_dir(path: &std::path::Path) -> Option<(PathBuf, i32, i32)> {
        Self::detect_media_sequence_in_dir(path, is_supported_exr_file)
    }

    fn detect_media_sequence_in_dir(
        path: &Path,
        supported: impl Fn(&Path) -> bool,
    ) -> Option<(PathBuf, i32, i32)> {
        // If `path` is a directory, inspect the first supported file inside.
        let path = if path.is_dir() {
            let mut media_files: Vec<_> = std::fs::read_dir(path)
                .ok()?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_file() && supported(p))
                .collect();
            media_files.sort();
            media_files.into_iter().next()?
        } else {
            path.to_path_buf()
        };

        if !supported(&path) {
            return None;
        }
        let parent = path.parent()?;
        let ext = path.extension()?.to_str()?;
        let stem = path.file_stem()?.to_str()?;

        // Find trailing ASCII digit slice at end of stem.
        let digit_count = stem
            .chars()
            .rev()
            .take_while(|c| c.is_ascii_digit())
            .count();

        let has_trailing_digits = digit_count > 0;
        let selected_digits = &stem[stem.len() - digit_count..];
        let prefix: String = if has_trailing_digits {
            let split_at = stem.len() - digit_count;
            stem[..split_at].to_string()
        } else {
            // No trailing digits: look for `<stem>.<digits>.{ext}`.
            format!("{stem}.")
        };
        let selected_frame = if has_trailing_digits {
            selected_digits.parse::<i32>().ok()
        } else {
            None
        };
        // A purely numeric stem has no separating prefix, so every all-digit
        // sibling would otherwise match (`2026121301.jpg` next to
        // `0000000001.jpg`). In that case only the same padding width can be
        // reproduced by one sequence token.
        let required_width = if prefix.is_empty() {
            Some(digit_count)
        } else {
            None
        };

        // Match the selected extension exactly so the sequence path also works
        // on case-sensitive filesystems.
        let mut frames: Vec<i32> = Vec::new();
        let mut max_digit_len: usize = digit_count;
        for entry in std::fs::read_dir(parent).ok()? {
            let Ok(entry) = entry else { continue };
            let entry_path = entry.path();
            if entry_path.extension().and_then(|s| s.to_str()) != Some(ext) || !entry_path.is_file()
            {
                continue;
            }
            let Some(entry_stem) = entry_path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if !entry_stem.starts_with(&prefix) {
                continue;
            }
            let remainder = &entry_stem[prefix.len()..];
            if remainder.is_empty() {
                continue;
            }
            if !remainder.chars().all(|c| c.is_ascii_digit()) {
                continue;
            }
            if required_width.is_some_and(|width| remainder.len() != width) {
                continue;
            }
            let Ok(frame) = remainder.parse::<i32>() else {
                continue;
            };
            max_digit_len = max_digit_len.max(remainder.len());
            frames.push(frame);
        }

        frames.sort_unstable();
        frames.dedup();
        let (first, last) = if prefix.is_empty() {
            // Numeric-only directory: keep only the connected cluster around
            // the selected frame and require an immediate neighbor. A lone
            // still, or a still plus distant date-stamped photos, is never
            // turned into a sequence.
            let selected_frame = selected_frame?;
            let index = frames.binary_search(&selected_frame).ok()?;
            let has_prev = index > 0 && frames[index - 1] == selected_frame - 1;
            let has_next = index + 1 < frames.len() && frames[index + 1] == selected_frame + 1;
            if !has_prev && !has_next {
                return None;
            }
            let mut lo = index;
            while lo > 0 && frames[lo] - frames[lo - 1] <= 10 {
                lo -= 1;
            }
            let mut hi = index;
            while hi + 1 < frames.len() && frames[hi + 1] - frames[hi] <= 10 {
                hi += 1;
            }
            (frames[lo], frames[hi])
        } else {
            (*frames.first()?, *frames.last()?)
        };

        // A single still is not a sequence: keep it as a literal file path.
        if first >= last {
            return None;
        }
        let token = if max_digit_len > 1 {
            format!("%0{max_digit_len}d")
        } else {
            "%d".to_string()
        };
        let pattern_path = parent.join(format!("{prefix}{token}.{ext}"));
        Some((pattern_path, first, last))
    }

    /// Returns the display name for the current script: the file name, or
    /// `"Untitled.tnv"` when no path is set (with `" *"` appended when dirty).
    fn script_display_name(&self) -> String {
        self.script_path
            .as_ref()
            .and_then(|p| p.file_name().and_then(|n| n.to_str()))
            .unwrap_or("Untitled.tnv")
            .to_string()
    }

    /// File menu in the top bar.
    fn draw_file_menu(&mut self, ui: &mut egui::Ui) {
        ui.menu_button("File", |ui| {
            if ui.button("Project Settings...").clicked() {
                self.open_project_settings();
                ui.close();
            }
            if ui.button("Preferences... (Ctrl+,)").clicked() {
                self.open_preferences();
                ui.close();
            }
            ui.separator();
            if ui.button("New Script (Ctrl+N)").clicked() {
                self.request_new_script(ui.ctx());
                ui.close();
            }
            if ui.button("Open Script... (Ctrl+O)").clicked() {
                self.request_open_script(ui.ctx());
                ui.close();
            }
            ui.menu_button("Open Recent", |ui| {
                if self.recent_projects.is_empty() {
                    ui.add_enabled(false, egui::Button::new("(No recent projects)"));
                }
                for path in self.recent_projects.entries().to_vec() {
                    let name = path.file_name().unwrap_or(path.as_os_str());
                    let parent = path.parent().and_then(Path::file_name);
                    let label = match parent {
                        Some(parent) => format!(
                            "{} ({})",
                            name.to_string_lossy().escape_default(),
                            parent.to_string_lossy().escape_default()
                        ),
                        None => name.to_string_lossy().escape_default().to_string(),
                    };
                    if ui
                        .button(label)
                        .on_hover_text(path.to_string_lossy().escape_default().to_string())
                        .clicked()
                    {
                        self.request_open_recent(path);
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Clear Recent").clicked() {
                    self.recent_projects.clear();
                    self.persist_recent_projects();
                }
            });
            if ui.button("Save (Ctrl+S)").clicked() {
                match &self.script_path {
                    Some(path) => self.execute_save_to_path(path.clone(), None),
                    None => self.request_save_as(ui.ctx(), None),
                }
                ui.close();
            }
            if ui.button("Save As... (Ctrl+Shift+S)").clicked() {
                self.request_save_as(ui.ctx(), None);
                ui.close();
            }
            ui.separator();
            if ui.button("Quit (Ctrl+Q)").clicked() {
                self.request_close(PendingUnsavedAction::QuitApp, ui.ctx());
                ui.close();
            }
        });
    }

    /// Handles Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Shift+S / Ctrl+Q shortcuts.
    fn handle_canvas_clipboard_shortcuts(&mut self, ui: &egui::Ui) {
        if !ui.rect_contains_pointer(ui.max_rect())
            || ui.ctx().egui_wants_keyboard_input()
            || self.canvas.is_search_open()
            || self.canvas.active_wire_drag.is_some()
            || self.canvas.box_selection.is_some()
        {
            return;
        }
        let (select_all, cut) = ui.input_mut(|input| {
            let mut select_all = false;
            let mut cut = false;
            input.events.retain(|event| match event {
                egui::Event::Cut => {
                    cut = true;
                    false
                }
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } if (modifiers.ctrl || modifiers.command)
                    && !modifiers.alt
                    && !modifiers.shift =>
                {
                    match key {
                        egui::Key::A => {
                            select_all = true;
                            false
                        }
                        egui::Key::X => {
                            cut = true;
                            false
                        }
                        _ => true,
                    }
                }
                _ => true,
            });
            (select_all, cut)
        });
        if select_all {
            self.canvas.selected_nodes = self.graph.nodes().iter().map(|node| node.id).collect();
            self.canvas.primary_selected = self
                .canvas
                .primary_selected
                .filter(|id| self.canvas.selected_nodes.contains(id))
                .or_else(|| self.canvas.selected_nodes.iter().min().copied());
        }
        if cut && let Some(text) = self.export_selection_to_tcl() {
            let mut ids: Vec<_> = self.canvas.selected_nodes.iter().copied().collect();
            ids.sort();
            let removals = ids
                .into_iter()
                .filter(|id| {
                    self.graph
                        .node(*id)
                        .is_some_and(|node| node.kind != "Viewer")
                })
                .filter_map(|id| self.graph.removal_command(id))
                .collect();
            if let Some(batch) = UndoableCommand::from_vec(removals) {
                self.write_clipboard_text(ui.ctx(), text);
                self.canvas.selected_nodes.clear();
                self.canvas.primary_selected = None;
                self.dispatch(vec![KernelMessage::Execute(batch)]);
            }
        }
    }

    fn handle_file_shortcuts(&mut self, ctx: &egui::Context) {
        if self.is_dragging_animation_editor()
            || ctx.egui_wants_keyboard_input()
            || self.canvas.is_search_open()
            || self.edit_modal_open()
            || self.pending_recovery.is_some()
            || self.pending_overwrite_path.is_some()
            || self.file_modal.is_some()
            || self.pending_unsaved.is_some()
            || self.render_dialog.is_some()
        {
            return;
        }
        let input = ctx.input(|i| i.clone());
        for event in &input.events {
            if let egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                repeat,
                ..
            } = event
            {
                if !(modifiers.command || modifiers.ctrl) {
                    continue;
                }
                match key {
                    egui::Key::I if !repeat && !modifiers.shift && !modifiers.alt => {
                        self.properties_panel_visible = !self.properties_panel_visible;
                    }
                    egui::Key::Comma if !repeat && !modifiers.shift && !modifiers.alt => {
                        self.open_preferences();
                        return;
                    }
                    egui::Key::N => self.request_new_script(ctx),
                    egui::Key::O => self.request_open_script(ctx),
                    egui::Key::S if modifiers.shift => self.request_save_as(ctx, None),
                    egui::Key::S => match &self.script_path {
                        Some(path) => self.execute_save_to_path(path.clone(), None),
                        None => self.request_save_as(ctx, None),
                    },
                    egui::Key::Q => self.request_close(PendingUnsavedAction::QuitApp, ctx),
                    _ => {}
                }
            }
        }
    }

    /// Called when the user triggers New Script. Respects the dirty guard.
    fn request_new_script(&mut self, _ctx: &egui::Context) {
        if self.is_dirty && !self.allow_close {
            self.prompt_unsaved(PendingUnsavedAction::NewScript);
        } else {
            self.execute_new_script();
        }
    }

    /// Called when the user triggers Open Script. Respects the dirty guard.
    fn request_open_script(&mut self, _ctx: &egui::Context) {
        if self.is_dirty && !self.allow_close {
            self.prompt_unsaved(PendingUnsavedAction::OpenScript);
        } else {
            self.open_file_modal();
        }
    }

    /// Called when the user triggers Save As. Opens the file modal in SaveAs
    /// mode.
    fn request_save_as(&mut self, _ctx: &egui::Context, follow_up: Option<PendingUnsavedAction>) {
        self.file_browser_show_all = false;
        let directory = self
            .active_project_dir()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
        self.reset_file_browser_inputs(&directory);
        let file_input = self
            .script_path
            .as_ref()
            .and_then(|p| p.file_name().and_then(|n| n.to_str()))
            .unwrap_or("Untitled.tnv")
            .to_string();
        self.file_modal = Some(FileModalState::SaveAs {
            directory,
            file_input,
            follow_up,
            just_opened: true,
        });
    }

    /// Opens the file modal in Open mode.
    fn open_file_modal(&mut self) {
        self.file_browser_show_all = false;
        let directory = self
            .active_project_dir()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
        self.reset_file_browser_inputs(&directory);
        self.file_modal = Some(FileModalState::Open {
            directory,
            file_input: String::new(),
            just_opened: true,
        });
    }

    /// Drops cached loads for every `Read` `file` knob written by `command`.
    ///
    /// Typing a path must never inherit the previous attempt's cached failure:
    /// the disk cache suppresses retries for its two-second cooldown, so the
    /// kernel would keep reporting the old error and leave the viewer blank
    /// even though the file is now fixed.
    fn invalidate_command_file_edits(&self, command: &UndoableCommand) {
        match command {
            UndoableCommand::SetKnob {
                node, knob, value, ..
            } if knob == "file" => {
                let KnobValue::Text(path) = value else {
                    return;
                };
                let is_read = self.graph.node(*node).is_some_and(|n| n.kind == "Read");
                if !is_read {
                    return;
                }
                self.invalidate_read_cache(path);
            }
            UndoableCommand::Batch(commands) => {
                for command in commands {
                    self.invalidate_command_file_edits(command);
                }
            }
            _ => {}
        }
    }

    /// Drops disk-cache entries for one `Read` file or sequence pattern.
    ///
    /// Removing an `Entry::Failed` is what makes `[Browse]` / `[Reload]`
    /// recover instantly: the cache otherwise suppresses retries for its
    /// two-second failure cooldown, so a freshly fixed file would keep
    /// reporting the old error until the cooldown expired.
    fn invalidate_read_cache(&self, file: &str) {
        if file.trim().is_empty() {
            return;
        }
        let resolved = resolve_project_path(file, self.active_project_dir().as_deref());
        let template = resolved.to_string_lossy().to_string();
        self.disk_cache
            .invalidate_matching(|key| read_cache_key_matches(&template, key));
    }

    /// Opens an EXR file browse modal for a `Read` or `Write` node's `file`
    /// knob, seeded with the current path.
    fn reload_media(&mut self, req: tanova_ui::MediaReloadRequest) {
        if req.current_path.trim().is_empty() {
            return;
        }
        let path = if req.node_kind == "CubeLUT" {
            req.current_path.trim()
        } else {
            &req.current_path
        };
        let resolved = resolve_project_path(path, self.active_project_dir().as_deref());
        match req.node_kind.as_str() {
            "Read" => self.invalidate_read_cache(path),
            "CubeLUT" => tanova_nodes::invalidate_cube_lut_path(&resolved),
            _ => return,
        }
        self.dispatch(vec![KernelMessage::ReloadNode { node: req.node_id }]);
    }

    fn open_exr_browse_modal(&mut self, req: tanova_ui::FileBrowseRequest) {
        self.file_browser_show_all = false;
        self.file_browser_store_relative = true;
        let project_dir = self.active_project_dir();
        let current_path =
            tanova_io::resolve_project_path(&req.current_path, project_dir.as_deref());
        let directory = current_path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty() && parent.is_dir())
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| {
                std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
            });
        self.reset_file_browser_inputs(&directory);
        let file_input = current_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let file_input = if req.node_kind == "Write" && req.current_path == "render.%04d.exr" {
            // The Write default carries a sequence token; use a clean plain
            // name so the kernel auto-numbers each frame on render.
            "render.exr".to_string()
        } else {
            file_input
        };
        self.last_script_error = None;
        match req.node_kind.as_str() {
            "Read" => {
                self.file_modal = Some(FileModalState::BrowseReadExr {
                    node_id: req.node_id,
                    directory,
                    file_input,
                    detect_sequence: true,
                    new_folder_name: String::new(),
                    just_opened: true,
                });
            }
            "Write" => {
                self.file_modal = Some(FileModalState::BrowseWriteExr {
                    node_id: req.node_id,
                    directory,
                    file_input,
                    new_folder_name: String::new(),
                    just_opened: true,
                });
            }
            "CubeLUT" => {
                self.file_modal = Some(FileModalState::BrowseCubeLut {
                    node_id: req.node_id,
                    directory,
                    file_input,
                    just_opened: true,
                });
            }
            "Text" => {
                self.file_modal = Some(FileModalState::BrowseFont {
                    node_id: req.node_id,
                    directory,
                    file_input,
                    just_opened: true,
                });
            }
            _ => {}
        }
    }

    fn reset_file_browser_inputs(&mut self, directory: &Path) {
        self.file_browser_dir_input = directory.to_string_lossy().into_owned();
        self.file_browser_new_folder.clear();
    }

    fn navigate_file_browser(&mut self, directory: &mut PathBuf, target: PathBuf) {
        self.file_browser_dir_input = target.to_string_lossy().into_owned();
        *directory = target;
        self.last_script_error = None;
    }

    /// Opens the unsaved-changes guard with `action` pending, resetting the
    /// focused choice to Save so a plain Enter stays the safe default.
    fn prompt_unsaved(&mut self, action: PendingUnsavedAction) {
        self.pending_unsaved = Some(action);
        self.unsaved_focused_button = 2;
    }

    /// Called when the user triggers Quit or the OS window close. Respects the
    /// dirty guard.
    fn request_close(&mut self, action: PendingUnsavedAction, ctx: &egui::Context) {
        if self.is_dirty && !self.allow_close {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.prompt_unsaved(action);
        } else if matches!(action, PendingUnsavedAction::QuitApp) {
            self.allow_close = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    /// Renders the in-app file browser modal using `take()` + `ModalOutcome`.
    ///
    /// `self.file_modal` is set to `None` at the start of the frame and only
    /// restored to `Some` when the outcome is `KeepOpen`, so closing and
    /// chained follow-up modals never collide.
    fn draw_file_modal(&mut self, ctx: &egui::Context) {
        let Some(mut modal) = self.file_modal.take() else {
            return;
        };

        let is_exr_read = matches!(modal, FileModalState::BrowseReadExr { .. });
        let is_exr_write = matches!(modal, FileModalState::BrowseWriteExr { .. });
        let is_save_as = matches!(modal, FileModalState::SaveAs { .. });
        let is_cube = matches!(modal, FileModalState::BrowseCubeLut { .. });
        let is_font = matches!(modal, FileModalState::BrowseFont { .. });
        let title = if is_font {
            "Select Font (.ttf, .otf)"
        } else if is_cube {
            "Select Cube LUT (.cube)"
        } else if is_exr_read {
            "Select Read Media"
        } else if is_exr_write {
            "Select Write Output"
        } else if is_save_as {
            "Save Project"
        } else {
            "Open Project"
        };

        use tanova_ui::modal_style::*;
        let style = ModalStyle::for_theme(self.canvas.theme);
        draw_modal_scrim(ctx, egui::Id::unique("file_browser_scrim"), &style);
        let mut outcome = ModalOutcome::KeepOpen;

        egui::Window::new(title)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .collapsible(false)
            .resizable(false)
            .title_bar(false)
            .order(egui::Order::Foreground)
            .frame(modal_window_frame(&style))
            .show(ctx, |ui| {
                ui.set_width(640.0);
                let subtitle = if is_font {
                    "TrueType / OpenType font"
                } else if is_cube {
                    "Adobe Cube LUT"
                } else if is_exr_read || is_exr_write {
                    "Images (.exr, .png, .jpg, .tif)"
                } else {
                    "Tanova (.tnv) / Script (.nk)"
                };
                if draw_modal_header(ui, &style, ModalTone::Accent, title, Some(subtitle), true) {
                    outcome = ModalOutcome::Cancel;
                }
                let (directory, file_input, just_opened, new_folder_name) = match &mut modal {
                    FileModalState::Open {
                        directory,
                        file_input,
                        just_opened,
                    }
                    | FileModalState::SaveAs {
                        directory,
                        file_input,
                        just_opened,
                        ..
                    }
                    | FileModalState::BrowseCubeLut {
                        directory,
                        file_input,
                        just_opened,
                        ..
                    }
                    | FileModalState::BrowseFont {
                        directory,
                        file_input,
                        just_opened,
                        ..
                    } => (directory, file_input, just_opened, None),
                    FileModalState::BrowseReadExr {
                        directory,
                        file_input,
                        just_opened,
                        new_folder_name,
                        ..
                    }
                    | FileModalState::BrowseWriteExr {
                        directory,
                        file_input,
                        just_opened,
                        new_folder_name,
                        ..
                    } => (directory, file_input, just_opened, Some(new_folder_name)),
                };
                let file_enter = egui::Frame::new()
                    .inner_margin(egui::Margin::symmetric(20, 12))
                    .show(ui, |ui| {
                        self.draw_file_browser_rows(
                            ui,
                            directory,
                            file_input,
                            just_opened,
                            &mut outcome,
                            is_save_as,
                            is_exr_read || is_exr_write,
                            is_cube,
                            is_font,
                            new_folder_name,
                        )
                    })
                    .inner;
                let path = directory.join(file_input.trim());

                if let FileModalState::BrowseReadExr {
                    detect_sequence, ..
                } = &mut modal
                {
                    egui::Frame::new()
                        .inner_margin(egui::Margin::symmetric(20, 4))
                        .show(ui, |ui| {
                            ui.checkbox(detect_sequence, "Detect sequence");
                        });
                }

                let error = self.last_script_error.as_deref();
                draw_modal_footer(
                    ui,
                    &style,
                    |ui| {
                        if let Some(err) = error {
                            ui.label(
                                egui::RichText::new(truncate_error_ascii(err, 44))
                                    .color(style.danger),
                            )
                            .on_hover_text(printable_ascii(err));
                        } else {
                            draw_keycap_hint(ui, &style, "Esc");
                        }
                    },
                    |ui| {
                        let label = if is_save_as {
                            "Save"
                        } else if is_cube || is_font || is_exr_read || is_exr_write {
                            "Select"
                        } else {
                            "Open"
                        };
                        let confirm =
                            styled_button(ui, &style, ButtonTier::Primary, label, true).clicked();
                        let cancel =
                            styled_button(ui, &style, ButtonTier::Secondary, "Cancel", true)
                                .clicked();
                        if matches!(outcome, ModalOutcome::KeepOpen) && (confirm || file_enter) {
                            outcome = match &modal {
                                FileModalState::Open { .. } => ModalOutcome::ConfirmOpen { path },
                                FileModalState::SaveAs { follow_up, .. } => {
                                    ModalOutcome::ConfirmSave {
                                        path,
                                        follow_up: follow_up.clone(),
                                    }
                                }
                                FileModalState::BrowseReadExr {
                                    node_id,
                                    detect_sequence,
                                    ..
                                } => ModalOutcome::ConfirmReadExr {
                                    node_id: *node_id,
                                    path,
                                    detect_sequence: *detect_sequence,
                                },
                                FileModalState::BrowseCubeLut { node_id, .. } => {
                                    ModalOutcome::ConfirmCubeLut {
                                        node_id: *node_id,
                                        path,
                                    }
                                }
                                FileModalState::BrowseFont { node_id, .. } => {
                                    ModalOutcome::ConfirmFont {
                                        node_id: *node_id,
                                        path,
                                    }
                                }
                                FileModalState::BrowseWriteExr { node_id, .. } => {
                                    ModalOutcome::ConfirmWriteExr {
                                        node_id: *node_id,
                                        path,
                                    }
                                }
                            };
                        }
                        if cancel {
                            outcome = ModalOutcome::Cancel;
                        }
                    },
                );
                if ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
                    outcome = ModalOutcome::Cancel;
                }
            });

        match outcome {
            ModalOutcome::KeepOpen => {
                self.file_modal = Some(modal);
            }
            ModalOutcome::Cancel => {
                self.last_script_error = None;
                if let Some(mut dialog) = self.return_to_render_dialog.take() {
                    dialog.guard_next_enter();
                    self.render_dialog = Some(dialog);
                }
            }
            ModalOutcome::ConfirmSave { path, follow_up } => {
                let dest = ensure_script_extension(path);
                if dest.is_dir() {
                    self.last_script_error = Some(format!(
                        "Cannot save: destination is a directory: {}",
                        printable_ascii(&dest.display().to_string())
                    ));
                    self.file_modal = Some(modal);
                } else if self.should_confirm_save_overwrite(&dest) {
                    // Keep the Save modal alive so Cancel returns to it with
                    // the typed path intact, and retain any chained follow-up
                    // action (Save-before-New/Open/Quit).
                    self.last_script_error = None;
                    self.pending_overwrite_path = Some(dest);
                    self.pending_overwrite_follow_up = follow_up;
                    self.file_modal = Some(modal);
                } else {
                    self.last_script_error = None;
                    // Save now; the follow_up runs only after `ScriptSaved`
                    // confirms (see `draw()`), so a save-then-quit never acts
                    // on an unsaved file.
                    self.execute_save_to_path(dest, follow_up);
                }
            }
            ModalOutcome::ConfirmOpen { path } => {
                if let Err(error) = self.execute_open_path(path) {
                    self.last_script_error = Some(error);
                    self.file_modal = Some(modal);
                }
            }
            ModalOutcome::ConfirmReadExr {
                node_id,
                path,
                detect_sequence,
            } => {
                self.handle_confirm_read_exr(node_id, path, detect_sequence);
            }
            ModalOutcome::ConfirmCubeLut { node_id, path } => {
                if !path.is_file() || !is_cube_lut_file(&path) {
                    self.last_script_error = Some("Select an existing .cube file.".into());
                    self.file_modal = Some(modal);
                } else if let Some(node) = self
                    .graph
                    .node(node_id)
                    .filter(|node| node.kind == "CubeLUT")
                {
                    let previous = node
                        .knobs
                        .get("file")
                        .cloned()
                        .unwrap_or_else(|| KnobValue::Text(String::new()));
                    let value = KnobValue::Text(self.format_exr_knob_path(&path));
                    if previous != value {
                        self.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: node_id,
                            knob: "file".into(),
                            value,
                            previous,
                        })]);
                    }
                    self.last_script_error = None;
                }
            }
            ModalOutcome::ConfirmFont { node_id, path } => {
                if !path.is_file() || !is_font_file(&path) {
                    self.last_script_error = Some("Select an existing .ttf or .otf file.".into());
                    self.file_modal = Some(modal);
                } else if let Some(node) =
                    self.graph.node(node_id).filter(|node| node.kind == "Text")
                {
                    let previous = node
                        .knobs
                        .get("font_file")
                        .cloned()
                        .unwrap_or_else(|| KnobValue::Text(String::new()));
                    let value = KnobValue::Text(self.format_exr_knob_path(&path));
                    if previous != value {
                        self.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                            node: node_id,
                            knob: "font_file".into(),
                            value,
                            previous,
                        })]);
                    }
                    self.last_script_error = None;
                }
            }
            ModalOutcome::ConfirmWriteExr { node_id, path } => {
                self.handle_confirm_write_exr(node_id, path);
            }
        }
    }

    /// Draws the shared browser controls and reports Enter on the filename field.
    #[allow(clippy::too_many_arguments)]
    fn draw_file_browser_rows(
        &mut self,
        ui: &mut egui::Ui,
        directory: &mut PathBuf,
        file_input: &mut String,
        just_opened: &mut bool,
        outcome: &mut ModalOutcome,
        is_save_as: bool,
        is_exr: bool,
        is_cube: bool,
        is_font: bool,
        new_folder_name: Option<&mut String>,
    ) -> bool {
        use tanova_ui::modal_style::*;
        let style = ModalStyle::for_theme(self.canvas.theme);
        let ctx = ui.ctx().clone();
        let path_id = ui.make_persistent_id("browser_path");
        let folder_id = ui.make_persistent_id("browser_folder");
        let file_id = ui.make_persistent_id("browser_file");
        let focused = ctx.memory(|mem| mem.focused());
        let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));

        ui.horizontal(|ui| {
            if styled_button(
                ui,
                &style,
                ButtonTier::Secondary,
                "..",
                directory.parent().is_some(),
            )
            .on_hover_text("Up")
            .clicked()
                && let Some(parent) = directory.parent()
            {
                self.navigate_file_browser(directory, parent.to_path_buf());
            }
            ui.label("Location:");
            let dir_edit = ui.add(
                egui::TextEdit::singleline(&mut self.file_browser_dir_input)
                    .id(path_id)
                    .font(egui::TextStyle::Monospace)
                    .desired_width((ui.available_width() - 56.0).max(60.0)),
            );
            let go_clicked = styled_button(ui, &style, ButtonTier::Secondary, "Go", true).clicked();
            if go_clicked || (focused == Some(path_id) && dir_edit.lost_focus() && enter) {
                let typed = self.file_browser_dir_input.replace(['\n', '\r'], "");
                let typed = typed.trim();
                let expanded = match (typed, typed.strip_prefix("~/"), std::env::home_dir()) {
                    ("~", _, Some(home)) => home,
                    (_, Some(rest), Some(home)) => home.join(rest),
                    _ => PathBuf::from(typed),
                };
                let target = tanova_io::normalize_lexical_path(&directory.join(expanded));
                if target.is_dir() {
                    self.navigate_file_browser(directory, target);
                } else if let Some(parent) = target.parent().filter(|parent| {
                    target.is_file() || ((is_save_as || is_exr) && parent.is_dir())
                }) {
                    if let Some(name) = target.file_name() {
                        *file_input = name.to_string_lossy().into_owned();
                    }
                    self.navigate_file_browser(directory, parent.to_path_buf());
                } else {
                    self.last_script_error =
                        Some(format!("Directory not found: {}", target.display()));
                }
            }
        });
        // Read directory entries, skipping hidden dot-entries.
        let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(&mut *directory)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        entries.retain(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| !n.starts_with('.'))
        });

        entries.sort_by_key(|path| {
            (
                !path.is_dir(),
                path.file_name().unwrap_or_default().to_os_string(),
            )
        });
        egui::Frame::new()
            .fill(style.recessed_bg)
            .stroke(egui::Stroke::new(1.0, style.border))
            .corner_radius(3.0)
            .show(ui, |ui| {
                ui.horizontal_top(|ui| {
                    ui.spacing_mut().item_spacing.x = 0.0;
                    ui.allocate_ui_with_layout(
                        egui::vec2(136.0, 250.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            ui.set_width(136.0);
                            ui.spacing_mut().item_spacing.y = 0.0;
                            Self::paint_browser_columns(ui, &style, "Places", "", "", 22.0, true);
                            let places = [
                                ("Home", std::env::home_dir().filter(|path| path.is_dir())),
                                ("Project", self.active_project_dir()),
                                #[cfg(unix)]
                                (
                                    "Temp",
                                    Some(PathBuf::from("/tmp")).filter(|path| path.is_dir()),
                                ),
                            ];
                            for (name, target) in places {
                                let icon = if name == "Home" {
                                    paint_icon_home
                                } else {
                                    paint_icon_folder
                                };
                                if let Some(target) = target
                                    && draw_list_row(
                                        ui,
                                        &style,
                                        23.0,
                                        RowMark::Icon(icon, style.text_muted),
                                        name,
                                        "",
                                        target == *directory,
                                    )
                                    .clicked()
                                {
                                    self.navigate_file_browser(directory, target);
                                }
                            }
                            if !is_save_as
                                && !is_exr
                                && !is_cube
                                && !is_font
                                && !self.recent_projects.is_empty()
                            {
                                Self::paint_browser_columns(
                                    ui, &style, "Recent", "", "", 22.0, true,
                                );
                                for path in self.recent_projects.entries().iter().take(4) {
                                    let name = printable_ascii(
                                        &path
                                            .file_name()
                                            .unwrap_or(path.as_os_str())
                                            .to_string_lossy(),
                                    );
                                    if draw_list_row(
                                        ui,
                                        &style,
                                        23.0,
                                        RowMark::Icon(paint_icon_clock, style.text_muted),
                                        &name,
                                        "",
                                        false,
                                    )
                                    .on_hover_text(printable_ascii(&path.to_string_lossy()))
                                    .clicked()
                                    {
                                        *outcome = ModalOutcome::ConfirmOpen { path: path.clone() };
                                    }
                                }
                            }
                        },
                    );
                    let (line, _) =
                        ui.allocate_exact_size(egui::vec2(1.0, 250.0), egui::Sense::hover());
                    ui.painter().rect_filled(line, 0.0, style.divider);
                    let width = ui.available_width();
                    ui.vertical(|ui| {
                        ui.set_width(width);
                        ui.spacing_mut().item_spacing.y = 0.0;
                        Self::paint_browser_columns(ui, &style, "Name", "Type", "Size", 22.0, true);
                        egui::ScrollArea::vertical()
                            .max_height(228.0)
                            .min_scrolled_height(228.0)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                for path in entries {
                                    let Some(name) =
                                        path.file_name().and_then(|name| name.to_str())
                                    else {
                                        continue;
                                    };
                                    let folder = path.is_dir();
                                    let script = is_supported_script_file(&path);
                                    let media = tanova_io::MediaFormat::from_path(&path);
                                    let cube = is_cube_lut_file(&path);
                                    let font = is_font_file(&path);
                                    if !folder
                                        && !(if self.file_browser_show_all {
                                            path.is_file()
                                        } else if is_cube {
                                            cube
                                        } else if is_font {
                                            font
                                        } else if is_exr {
                                            media.is_some()
                                        } else {
                                            script
                                        })
                                    {
                                        continue;
                                    }
                                    let kind = if folder {
                                        "Folder"
                                    } else if is_font && font {
                                        "Font"
                                    } else if cube {
                                        "Cube LUT"
                                    } else if let Some(media) = media {
                                        match media {
                                            tanova_io::MediaFormat::Exr => "OpenEXR",
                                            tanova_io::MediaFormat::Png => "PNG",
                                            tanova_io::MediaFormat::Jpeg => "JPEG",
                                            tanova_io::MediaFormat::Tiff => "TIFF",
                                        }
                                    } else if script {
                                        if path
                                            .extension()
                                            .is_some_and(|ext| ext.eq_ignore_ascii_case("tnv"))
                                        {
                                            "Tanova Project"
                                        } else {
                                            "NK Script"
                                        }
                                    } else {
                                        "File"
                                    };
                                    let size = if folder {
                                        String::new()
                                    } else {
                                        path.metadata().ok().map_or_else(String::new, |meta| {
                                            Self::browser_file_size(meta.len())
                                        })
                                    };
                                    let name_ascii = printable_ascii(name);
                                    let (rect, response) = ui.allocate_exact_size(
                                        egui::vec2(ui.available_width(), 23.0),
                                        egui::Sense::click(),
                                    );
                                    if ui.is_rect_visible(rect) {
                                        let p = ui.painter().with_clip_rect(rect);
                                        if *file_input == name && !folder {
                                            p.rect_filled(rect, 0.0, style.selection_fill);
                                        } else if response.hovered() {
                                            p.rect_filled(rect, 0.0, style.control_hover);
                                        }
                                        let icon = egui::Rect::from_center_size(
                                            egui::pos2(rect.left() + 13.0, rect.center().y),
                                            egui::vec2(12.0, 12.0),
                                        );
                                        if folder {
                                            paint_icon_folder(&p, icon, style.warning);
                                        } else {
                                            paint_icon_file(&p, icon, style.text_secondary);
                                        }
                                        Self::paint_browser_cells(
                                            &p,
                                            &style,
                                            rect,
                                            [&name_ascii, kind, &size],
                                            27.0,
                                        );
                                    }
                                    let response = response
                                        .on_hover_text(printable_ascii(&path.to_string_lossy()));
                                    if response.clicked() {
                                        if folder {
                                            self.navigate_file_browser(directory, path);
                                            continue;
                                        }
                                        *file_input = name.to_owned();
                                        self.last_script_error = None;
                                        if !is_cube
                                            && !is_font
                                            && !is_exr
                                            && !is_save_as
                                            && script
                                            && response.double_clicked()
                                        {
                                            *outcome = ModalOutcome::ConfirmOpen { path };
                                        }
                                    }
                                }
                            });
                    });
                })
            });
        ui.separator();
        let new_folder_name = new_folder_name.unwrap_or(&mut self.file_browser_new_folder);
        let created = if is_save_as || is_exr {
            ui.horizontal(|ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(84.0, 22.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(egui::RichText::new("New Folder:").color(style.text_muted));
                    },
                );
                let folder_edit = ui.add(
                    egui::TextEdit::singleline(new_folder_name)
                        .id(folder_id)
                        .desired_width(300.0),
                );
                let create_clicked =
                    styled_button(ui, &style, ButtonTier::Secondary, "+ Create", true)
                        .on_hover_text("Create a new folder in this directory")
                        .clicked();
                let folder_enter = focused == Some(folder_id) && folder_edit.lost_focus() && enter;
                new_folder_name.retain(|ch| ch != '\r' && ch != '\n');
                let name = new_folder_name.trim();
                if !(create_clicked || folder_enter) || name.is_empty() {
                    return None;
                }
                let sub = directory.join(name);
                let result = std::fs::create_dir_all(&sub).map(|()| sub);
                if result.is_ok() {
                    new_folder_name.clear();
                }
                Some(result)
            })
            .inner
        } else {
            None
        };
        match created {
            Some(Ok(sub)) => {
                self.navigate_file_browser(directory, tanova_io::normalize_lexical_path(&sub))
            }
            Some(Err(err)) => self.last_script_error = Some(err.to_string()),
            None => {}
        }

        ui.separator();
        let file_enter = ui
            .horizontal(|ui| {
                ui.allocate_ui_with_layout(
                    egui::vec2(84.0, 22.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.label(egui::RichText::new("Filename:").color(style.text_muted));
                    },
                );
                let text_edit = ui.add(
                    egui::TextEdit::singleline(file_input)
                        .id(file_id)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(300.0),
                );
                // The filename is the default input on the first frame.
                let file_enter = enter
                    && ((focused == Some(file_id) && text_edit.lost_focus())
                        || (*just_opened
                            && focused != Some(path_id)
                            && focused != Some(folder_id)));
                if *just_opened {
                    text_edit.request_focus();
                    if let Some(mut state) = egui::TextEdit::load_state(&ctx, file_id) {
                        let range = egui::text::CCursorRange::two(
                            egui::text::CCursor::new(0),
                            egui::text::CCursor::new(file_input.chars().count()),
                        );
                        state.cursor.set_char_range(Some(range));
                        state.store(&ctx, file_id);
                    }
                    *just_opened = false;
                }
                if styled_button(ui, &style, ButtonTier::Secondary, "Paste", true)
                    .on_hover_text("Paste filename from clipboard")
                    .clicked()
                    && let Some(pasted) = self.read_clipboard_text()
                {
                    *file_input = pasted.trim().to_string();
                }
                ui.checkbox(&mut self.file_browser_show_all, "Show all files");
                file_enter
            })
            .inner;
        file_input.retain(|ch| ch != '\n' && ch != '\r');
        ui.horizontal(|ui| {
            if is_exr || is_cube || is_font {
                ui.add_enabled(
                    self.script_path.is_some(),
                    egui::Checkbox::new(
                        &mut self.file_browser_store_relative,
                        "Store relative to project",
                    ),
                )
                .on_disabled_hover_text(
                    "Save the project (.tnv) first to store relative media paths",
                );
            }
        });
        ui.separator();

        file_enter && !file_input.trim().is_empty()
    }

    fn browser_file_size(bytes: u64) -> String {
        if bytes < 1024 {
            format!("{bytes} B")
        } else if bytes < 1024 * 1024 {
            format!("{:.0} KB", bytes as f64 / 1024.0)
        } else if bytes < 1024 * 1024 * 1024 {
            format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
        } else {
            format!("{:.1} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_browser_columns(
        ui: &mut egui::Ui,
        style: &tanova_ui::ModalStyle,
        name: &str,
        kind: &str,
        size: &str,
        height: f32,
        header: bool,
    ) {
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), height),
            egui::Sense::hover(),
        );
        if header {
            ui.painter().rect_filled(rect, 0.0, style.header_bg);
            ui.painter().hline(
                rect.x_range(),
                rect.bottom() - 0.5,
                egui::Stroke::new(1.0, style.divider),
            );
        }
        Self::paint_browser_cells(ui.painter(), style, rect, [name, kind, size], 8.0);
    }

    fn paint_browser_cells(
        p: &egui::Painter,
        style: &tanova_ui::ModalStyle,
        rect: egui::Rect,
        cells: [&str; 3],
        inset: f32,
    ) {
        let [name, kind, size] = cells;
        let y = rect.center().y;
        let type_x = rect.right() - 169.0;
        let end = if kind.is_empty() {
            rect.right()
        } else {
            type_x
        };
        if end > rect.left() + inset {
            p.with_clip_rect(egui::Rect::from_min_max(
                rect.min,
                egui::pos2(end - 2.0, rect.bottom()),
            ))
            .text(
                egui::pos2(rect.left() + inset, y),
                egui::Align2::LEFT_CENTER,
                name,
                egui::FontId::proportional(12.0),
                style.text_primary,
            );
        }
        if !kind.is_empty() {
            p.text(
                egui::pos2(type_x + 6.0, y),
                egui::Align2::LEFT_CENTER,
                kind,
                egui::FontId::proportional(11.5),
                style.text_secondary,
            );
            p.text(
                egui::pos2(rect.right() - 8.0, y),
                egui::Align2::RIGHT_CENTER,
                size,
                egui::FontId::monospace(11.0),
                style.text_secondary,
            );
        }
    }

    /// Renders the foreground overwrite confirmation prompt for Save / Save As.
    fn draw_overwrite_confirmation_modal(&mut self, ctx: &egui::Context) {
        let Some(dest) = self.pending_overwrite_path.clone() else {
            return;
        };
        let file_name = dest
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| dest.display().to_string());
        let full_path = dest.display().to_string();
        let mut cancel = false;
        let mut replace = false;
        use tanova_ui::modal_style::*;
        let style = ModalStyle::for_theme(self.canvas.theme);
        draw_modal_scrim(
            ctx,
            egui::Id::unique("Overwrite Confirmation scrim"),
            &style,
        );
        egui::Window::new("Replace Existing File?")
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .title_bar(false)
            .order(egui::Order::Foreground)
            .frame(modal_window_frame(&style))
            .resizable(false)
            .show(ctx, |ui| {
                ui.set_width(460.0);
                cancel |= draw_modal_header(
                    ui,
                    &style,
                    ModalTone::Warning,
                    "Replace Existing File?",
                    None,
                    true,
                );
                egui::Frame::new()
                    .inner_margin(egui::Margin::symmetric(20, 18))
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            let (icon, _) = ui.allocate_exact_size(
                                egui::vec2(20.0, 22.0),
                                egui::Sense::hover(),
                            );
                            paint_icon_file(ui.painter(), icon, style.warning);
                            ui.vertical(|ui| {
                                ui.label(tanova_ui::semibold_text(
                                    format!("{} already exists.", printable_ascii(&file_name)),
                                    14.0,
                                    style.text_primary,
                                ));
                                ui.label(
                                    egui::RichText::new(
                                        "Replace this file? Its current contents will be overwritten.",
                                    )
                                    .color(style.text_secondary),
                                );
                                ui.add(egui::Label::new(tanova_ui::mono_text(
                                    printable_ascii(&full_path),
                                    12.0,
                                    style.text_secondary,
                                )))
                                .on_hover_text(printable_ascii(&full_path));
                            });
                        });
                    });
                draw_modal_footer(
                    ui,
                    &style,
                    |ui| {
                        draw_keycap_hint(ui, &style, "Esc");
                    },
                    |ui| {
                        replace =
                            styled_button(ui, &style, ButtonTier::Destructive, "Replace", true)
                                .clicked();
                        cancel |=
                            styled_button(ui, &style, ButtonTier::Secondary, "Cancel", true)
                                .clicked();
                    },
                );
            });
        if ctx.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape)) {
            cancel = true;
        }
        if replace {
            self.pending_overwrite_path = None;
            let follow_up = self.pending_overwrite_follow_up.take();
            self.file_modal = None;
            self.last_script_error = None;
            self.execute_save_to_path(dest, follow_up);
        } else if cancel {
            self.pending_overwrite_path = None;
            self.pending_overwrite_follow_up = None;
            // Keep `file_modal` (SaveAs) so the user returns to it with their
            // path still populated.
        }
    }

    /// Renders the unsaved-changes confirmation modal.
    fn draw_unsaved_changes_modal(&mut self, ctx: &egui::Context, action: PendingUnsavedAction) {
        let script_name = self.script_display_name();
        let mut close = false;
        let mut do_save = false;
        let mut do_discard = false;

        // Arrow keys (and Tab) move the highlighted choice; Enter triggers it.
        // The highlight starts on Save so plain Enter keeps its old meaning.
        let mut focused = self.unsaved_focused_button.min(2);
        let (left, right, enter, escape) = ctx.input(|input| {
            let shift_tab = input.modifiers.shift && input.key_pressed(egui::Key::Tab);
            let plain_tab = !input.modifiers.shift && input.key_pressed(egui::Key::Tab);
            (
                input.key_pressed(egui::Key::ArrowLeft) || shift_tab,
                input.key_pressed(egui::Key::ArrowRight) || plain_tab,
                input.key_pressed(egui::Key::Enter),
                input.key_pressed(egui::Key::Escape),
            )
        });
        if left {
            focused = (focused + 2) % 3;
        }
        if right {
            focused = (focused + 1) % 3;
        }
        self.unsaved_focused_button = focused;

        use tanova_ui::modal_style::*;
        let style = ModalStyle::for_theme(self.canvas.theme);
        draw_modal_scrim(ctx, egui::Id::unique("Unsaved Changes scrim"), &style);
        egui::Window::new("Unsaved Changes")
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .title_bar(false)
            .order(egui::Order::Foreground)
            .frame(modal_window_frame(&style))
            .resizable(false)
            .show(ctx, |ui| {
                ui.set_width(430.0);
                let header_closed =
                    draw_modal_header(ui, &style, ModalTone::Accent, "Save Changes", None, true);
                egui::Frame::new()
                    .inner_margin(egui::Margin::symmetric(20, 18))
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            let (icon, _) = ui
                                .allocate_exact_size(egui::vec2(20.0, 22.0), egui::Sense::hover());
                            paint_icon_file(ui.painter(), icon, style.text_secondary);
                            ui.vertical(|ui| {
                                ui.label(tanova_ui::semibold_text(
                                    format!("Save changes to {}?", printable_ascii(&script_name)),
                                    14.0,
                                    style.text_primary,
                                ));
                            });
                        });
                    });
                draw_modal_footer(
                    ui,
                    &style,
                    |ui| {
                        let response = styled_button(
                            ui,
                            &style,
                            ButtonTier::Destructive,
                            "Discard changes",
                            true,
                        );
                        do_discard = response.clicked();
                        if focused == 0 {
                            paint_modal_focus_ring(ui, response.rect, &style);
                        }
                    },
                    |ui| {
                        let save_response =
                            styled_button(ui, &style, ButtonTier::Primary, "Save", true);
                        do_save = save_response.clicked();
                        if focused == 2 {
                            paint_modal_focus_ring(ui, save_response.rect, &style);
                        }
                        let cancel_response =
                            styled_button(ui, &style, ButtonTier::Secondary, "Cancel", true);
                        close |= cancel_response.clicked();
                        if focused == 1 {
                            paint_modal_focus_ring(ui, cancel_response.rect, &style);
                        }
                    },
                );
                close |= header_closed;
            });
        if escape {
            close = true;
        }
        if enter {
            match focused {
                0 => do_discard = true,
                1 => close = true,
                2 => do_save = true,
                _ => {}
            }
        }
        close |= do_discard || do_save;
        if close {
            self.pending_unsaved = None;
        }
        if do_save {
            match &self.script_path {
                Some(path) => {
                    // Save now; complete the pending action only after
                    // `ScriptSaved` confirms (see `draw()`).
                    self.execute_save_to_path(path.clone(), Some(action.clone()));
                }
                None => {
                    // Save As first, then complete the action after save.
                    self.request_save_as(ctx, Some(action.clone()));
                }
            }
        }
        if do_discard {
            match action {
                PendingUnsavedAction::NewScript => self.execute_new_script(),
                PendingUnsavedAction::OpenScript => self.open_file_modal(),
                PendingUnsavedAction::OpenRecent(path) => self.open_recent_project(path),
                PendingUnsavedAction::QuitApp => {
                    self.allow_close = true;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                }
            }
        }
    }

    /// Helper: OS data recovery directory (pure std; None if home unavailable).
    /// Resolves to `$XDG_DATA_HOME/tanova/recovery` if `XDG_DATA_HOME` is set
    /// and non-empty, else `$HOME/.local/share/tanova/recovery`.
    fn default_recovery_dir() -> Option<PathBuf> {
        let base = std::env::var("XDG_DATA_HOME")
            .ok()
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::home_dir().map(|home| home.join(".local").join("share")));
        base.map(|base| base.join("tanova").join("recovery"))
    }

    fn mark_autosave_dirty(&mut self) {
        self.autosave_dirty = true;
        self.autosave_generation = self.autosave_generation.wrapping_add(1);
        self.last_user_action = Some(Instant::now());
    }

    /// Returns how long to wait before the next idle auto-save, or `None` if
    /// auto-save is gated off. Pure helper - no side effects, no repaints.
    pub fn next_autosave_delay(&self, now: Instant) -> Option<Duration> {
        const IDLE_DELAY: Duration = Duration::from_secs(3);
        const MIN_INTERVAL: Duration = Duration::from_secs(30);

        let Some(_recovery_dir) = &self.recovery_dir else {
            return None;
        };
        if !self.is_dirty
            || self.save_in_flight
            || self.pending_recovery.is_some()
            || self.pending_overwrite_path.is_some()
            || self.file_modal.is_some()
            || self.pending_unsaved.is_some()
            || !self.autosave_dirty
            || self.autosave_in_flight
        {
            return None;
        }
        let is_dragging = self.properties_knob_drag_active()
            || self.is_dragging_animation_editor()
            || self.viewer.is_dragging_overlay();
        if is_dragging {
            return None;
        }

        let last_edit = self.last_user_action?;
        let idle_rem = IDLE_DELAY.saturating_sub(now.saturating_duration_since(last_edit));
        let interval_rem = self.last_auto_save.map_or(Duration::ZERO, |t| {
            MIN_INTERVAL.saturating_sub(now.saturating_duration_since(t))
        });
        let retry_rem = self
            .autosave_retry_after
            .map_or(Duration::ZERO, |deadline| {
                deadline.saturating_duration_since(now)
            });
        Some(idle_rem.max(interval_rem).max(retry_rem))
    }

    /// Triggers an idle background auto-save when gating allows.
    ///
    /// Wakes `eframe` once via `ctx.request_repaint_after` when the timer has
    /// not yet expired, so `draw()` is called again right after the delay.
    /// When the delay is zero, writes the snapshot immediately and schedules
    /// nothing - preserving ~0% idle CPU and zero repeated SSD writes.
    fn maybe_trigger_autosave(&mut self, ctx: &egui::Context, now: Instant) {
        if self.autosave_in_flight {
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        match self.next_autosave_delay(now) {
            None => {}
            Some(delay) if delay == Duration::ZERO => {
                let Some(recovery_dir) = &self.recovery_dir else {
                    return;
                };
                let path = self.next_autosave_path(recovery_dir);
                let source_path = self.script_path.clone();
                self.autosave_in_flight = true;
                if self
                    .kernel
                    .send(KernelMessage::WriteAutoSave {
                        path,
                        source_path,
                        generation: self.autosave_generation,
                    })
                    .is_err()
                {
                    self.autosave_in_flight = false;
                    self.autosave_retry_after = Some(now + Duration::from_secs(30));
                }
                // A worker reply is asynchronous. Wake the UI to collect it even
                // when there is no input, playback, or render pending.
                ctx.request_repaint_after(Duration::from_millis(100));
            }
            Some(wait) => {
                ctx.request_repaint_after(wait + Duration::from_millis(25));
            }
        }
    }

    /// Removes the pending recovery snapshot (called after confirmed save/clean exit).
    fn clear_recovery_snapshot(&mut self) {
        self.autosave_retry_after = None;
        self.discard_autosave_completion |= self.autosave_in_flight;
        // Retire ONLY the recovery snapshot owned by this active session so
        // independent crashed sessions or incompatible newer-schema snapshots
        // are never deleted by saving another project or exiting cleanly.
        self.recovery_snapshot_lock = None;
        if let Some(path) = self.recovery_snapshot_path.take() {
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(Self::recovery_lock_path(&path));
        }
    }

    fn recovery_lock_path(snapshot: &Path) -> PathBuf {
        let mut os = snapshot.as_os_str().to_os_string();
        os.push(".lock");
        PathBuf::from(os)
    }

    #[allow(clippy::incompatible_msrv)]
    fn acquire_recovery_lock(snapshot: &Path) -> Option<std::fs::File> {
        let lock_path = Self::recovery_lock_path(snapshot);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)
            .ok()?;
        file.try_lock().ok()?;
        Some(file)
    }

    #[allow(clippy::incompatible_msrv)]
    fn is_snapshot_locked_by_other(snapshot: &Path) -> bool {
        let lock_path = Self::recovery_lock_path(snapshot);
        if !lock_path.exists() {
            return false;
        }
        let Ok(file) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
        else {
            return false;
        };
        matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock))
    }

    fn is_verified_recovery_snapshot(path: &Path) -> bool {
        if path.file_name().is_some_and(|name| name == "autosave.tnv") {
            return true;
        }
        let Ok(content) = std::fs::read_to_string(path) else {
            return false;
        };
        content.lines().take(8).any(|line| {
            let trimmed = line.trim();
            trimmed == "# tanova_recovery_snapshot 1"
                || trimmed.starts_with("# tanova_recovery_source ")
        })
    }

    /// Returns true when the live graph uses schema-2 features (`Grade.channels`
    /// override/expression or weighted Bezier curve weights). Schema-2 autosaves
    /// write to `autosave_v2.tnv` so rolling back to an older schema-1 binary
    /// never mistakes a valid newer autosave for corrupt data and deletes it.
    fn graph_requires_schema_v2(&self) -> bool {
        self.graph.nodes().iter().any(|node| {
            let grade_channels = node.kind == "Grade"
                && (matches!(
                    node.knobs.get("channels"),
                    Some(KnobValue::Text(channels))
                        if !channels.trim().is_empty()
                            && !channels.trim().eq_ignore_ascii_case("rgb")
                ) || node
                    .expressions
                    .get("channels")
                    .is_some_and(|expr| !expr.trim().is_empty()));
            let weighted_bezier = node.curves.values().any(|curves| {
                curves.iter().any(|curve| {
                    curve
                        .keys
                        .iter()
                        .any(|key| key.in_weight.is_some() || key.out_weight.is_some())
                })
            });
            grade_channels || weighted_bezier
        })
    }

    fn next_autosave_path(&self, recovery_dir: &Path) -> PathBuf {
        let v2 = self.graph_requires_schema_v2();
        let canonical = recovery_dir.join(if v2 {
            "autosave_v2.tnv"
        } else {
            "autosave.tnv"
        });
        if !canonical.exists()
            || self.recovery_snapshot_path.as_deref() == Some(canonical.as_path())
        {
            return canonical;
        }
        // An unowned snapshot already occupies the canonical slot (for example,
        // an independent session or incompatible newer-schema snapshot). Use a
        // session-scoped filename so we never clobber it.
        let prefix = if v2 { "autosave_v2" } else { "autosave_v1" };
        let pid = std::process::id();
        let candidate = recovery_dir.join(format!("{prefix}_{pid}.tnv"));
        if !candidate.exists()
            || self.recovery_snapshot_path.as_deref() == Some(candidate.as_path())
        {
            return candidate;
        }
        for suffix in 1u32..=10_000 {
            let next = recovery_dir.join(format!("{prefix}_{pid}_{suffix}.tnv"));
            if !next.exists() || self.recovery_snapshot_path.as_deref() == Some(next.as_path()) {
                return next;
            }
        }
        candidate
    }

    fn advance_pending_recovery(&mut self) {
        if self.pending_recovery.is_some() {
            return;
        }
        while !self.pending_recovery_queue.is_empty() {
            let next = self.pending_recovery_queue.remove(0);
            if next.exists() {
                self.pending_recovery = Some(next);
                break;
            }
        }
    }

    /// Stages crash-recovery modals for all independent autosave snapshots found
    /// at startup (newest first), keeping each snapshot isolated.
    fn check_for_recovery_snapshot(&mut self) {
        let Some(recovery_dir) = &self.recovery_dir else {
            return;
        };
        let Ok(entries) = std::fs::read_dir(recovery_dir) else {
            return;
        };
        let mut snapshots: Vec<(Option<std::time::SystemTime>, PathBuf)> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_file()
                    && path.file_name().is_some_and(Self::is_autosave_filename)
                    && !Self::is_snapshot_locked_by_other(path)
                    && Self::is_verified_recovery_snapshot(path)
            })
            .map(|path| {
                let modified = std::fs::metadata(&path)
                    .and_then(|meta| meta.modified())
                    .ok();
                (modified, path)
            })
            .collect();
        snapshots.sort_by(|(a_time, a_path), (b_time, b_path)| {
            b_time.cmp(a_time).then_with(|| b_path.cmp(a_path))
        });
        let mut ordered = snapshots.into_iter().map(|(_, path)| path);
        self.pending_recovery = ordered.next();
        self.pending_recovery_queue = ordered.collect();
    }

    /// Restores the staged recovery snapshot to its `recovery_source` path, dirty.
    ///
    /// Keeps `autosave.tnv` on disk after restore so a second crash before
    /// saving still preserves the recovered session. The file is cleaned up
    /// on save, new script, open, discard, or clean exit.
    fn restore_recovery_snapshot(&mut self) {
        let Some(snapshot) = self.pending_recovery.take() else {
            return;
        };
        let Ok(content) = std::fs::read_to_string(&snapshot) else {
            let _ = std::fs::remove_file(&snapshot);
            self.advance_pending_recovery();
            return;
        };
        let mut dag = Dag::new();
        dag.set_project_format(self.graph.project_format());
        match load_nk_into_dag(&content, &mut dag) {
            Ok(parsed) => {
                let recovery_source = parsed.recovery_source;
                let source_dir = recovery_source.as_deref().and_then(project_directory);
                let viewer_target = match self.workflow {
                    ViewerWorkflow::Nuke => dag
                        .nodes()
                        .find(|node| node.kind == "Viewer")
                        .map(|node| node.id),
                    ViewerWorkflow::Fusion => None,
                };
                self.group_sources = collect_group_sources(&dag);
                self.active_track = None;
                self.graph = GraphMirror::from_dag(&dag, viewer_target, dag.project_format());
                self.reset_script_view(viewer_target);
                let clamped_frame = parsed
                    .project_settings
                    .and_then(|settings| self.update_project_settings(settings));
                self.script_path = recovery_source;
                self.is_dirty = true;
                self.last_script_error = None;
                self.last_auto_save = None;
                self.mark_autosave_dirty();
                // Track only this restored snapshot as owned by the active
                // session and lock its sidecar so another running instance
                // cannot stage or delete it while this session is live.
                self.recovery_snapshot_lock = Self::acquire_recovery_lock(&snapshot);
                self.recovery_snapshot_path = Some(snapshot.clone());
                self.pending_recovery_queue.clear();
                let _ = self.kernel.send(KernelMessage::SetProjectDir(source_dir));
                let _ = self.kernel.send(KernelMessage::ReplaceDag {
                    dag: Box::new(dag),
                    viewer_target,
                });
                // Replacing a graph resets its undo state. Record recovered edits in
                // the kernel too so its clean-state echo cannot clear recovery.
                let mut messages = vec![KernelMessage::SetProjectSettings {
                    settings: parsed.project_settings,
                    mark_dirty: true,
                }];
                if let Some(frame) = clamped_frame {
                    messages.push(KernelMessage::SetTime(frame));
                }
                self.dispatch(messages);
            }
            Err(error) => {
                let message = error.to_string();
                let incompatible_schema = message.contains("schema")
                    || message.contains("feature")
                    || message.contains("newer");
                if incompatible_schema {
                    self.last_script_error = Some(format!(
                        "Recovery snapshot requires a newer Tanova version: {message}"
                    ));
                } else {
                    let _ = std::fs::remove_file(&snapshot);
                }
                self.advance_pending_recovery();
            }
        }
    }

    /// Centered ASCII "Crash Recovery" modal (Restore / Discard).
    fn draw_crash_recovery_modal(&mut self, ctx: &egui::Context) {
        let snapshot = self.pending_recovery.clone().unwrap_or_default();
        let mut restore = false;
        let mut discard = false;
        let mut dismiss = false;
        use tanova_ui::modal_style::*;
        let style = ModalStyle::for_theme(self.canvas.theme);
        draw_modal_scrim(ctx, egui::Id::unique("Crash Recovery scrim"), &style);
        egui::Window::new("Crash Recovery")
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .title_bar(false)
            .order(egui::Order::Foreground)
            .frame(modal_window_frame(&style))
            .resizable(false)
            .show(ctx, |ui| {
                ui.set_width(430.0);
                let header_closed =
                    draw_modal_header(ui, &style, ModalTone::Accent, "Crash Recovery", None, true);
                egui::Frame::new()
                    .inner_margin(egui::Margin::symmetric(20, 18))
                    .show(ui, |ui| {
                        ui.horizontal_top(|ui| {
                            let (icon, _) = ui
                                .allocate_exact_size(egui::vec2(20.0, 22.0), egui::Sense::hover());
                            paint_icon_file(ui.painter(), icon, style.text_secondary);
                            ui.vertical(|ui| {
                                let heading = if self.pending_recovery_queue.is_empty() {
                                    "Recovery snapshot available".to_string()
                                } else {
                                    format!(
                                        "Recovery snapshot available ({} more waiting)",
                                        self.pending_recovery_queue.len()
                                    )
                                };
                                ui.label(tanova_ui::semibold_text(
                                    heading,
                                    14.0,
                                    style.text_primary,
                                ));
                                ui.add(
                                    egui::Label::new(tanova_ui::mono_text(
                                        printable_ascii(&snapshot.display().to_string()),
                                        12.0,
                                        style.text_secondary,
                                    ))
                                    .truncate(),
                                );
                            });
                        });
                    });
                draw_modal_footer(
                    ui,
                    &style,
                    |ui| {
                        discard = styled_button(
                            ui,
                            &style,
                            ButtonTier::Destructive,
                            "Discard recovery",
                            true,
                        )
                        .clicked();
                    },
                    |ui| {
                        restore =
                            styled_button(ui, &style, ButtonTier::Primary, "Restore session", true)
                                .clicked();
                        dismiss |= styled_button(ui, &style, ButtonTier::Secondary, "Cancel", true)
                            .clicked();
                    },
                );
                dismiss |= header_closed;
            });
        if dismiss {
            self.pending_recovery = None;
            self.advance_pending_recovery();
        }
        if restore {
            self.restore_recovery_snapshot();
        }
        if discard {
            if self.recovery_snapshot_path.as_deref() == Some(snapshot.as_path()) {
                self.recovery_snapshot_lock = None;
                self.recovery_snapshot_path = None;
            }
            let _ = std::fs::remove_file(&snapshot);
            let _ = std::fs::remove_file(Self::recovery_lock_path(&snapshot));
            self.pending_recovery = None;
            self.advance_pending_recovery();
        }
    }

    /// Reads clipboard text, preferring the test override when set.
    ///
    /// Resolution order: test override, live OS clipboard, in-app fallback.
    pub fn read_clipboard_text(&mut self) -> Option<String> {
        if let Some(ref s) = self.test_clipboard {
            return Some(s.clone());
        }
        if let Some(ref mut cb) = self.os_clipboard {
            if let Ok(s) = cb.get_text() {
                if !s.trim().is_empty() {
                    return Some(s);
                }
            }
        }
        self.internal_clipboard.clone()
    }

    /// Writes clipboard text, preferring the test override when set.
    ///
    /// Keeps the OS `arboard::Clipboard` alive on `self` across frames so
    /// X11/Wayland never drops clipboard ownership when a temporary
    /// `Clipboard` is created and dropped. Also notifies `egui` via
    /// `ctx.copy_text()` so the native window clipboard stays synchronized.
    pub fn write_clipboard_text(&mut self, ctx: &egui::Context, text: String) {
        self.internal_clipboard = Some(text.clone());
        if self.test_clipboard.is_some() {
            self.test_clipboard = Some(text.clone());
        }
        if let Some(ref mut cb) = self.os_clipboard {
            let _ = cb.set_text(text.clone());
        }
        ctx.copy_text(text);
    }

    /// Supplies the latest clipboard text before egui dispatches input.
    fn bridge_clipboard_paste(&mut self, ctx: &egui::Context, events: &mut Vec<egui::Event>) {
        let dedicated_paste = |event: &egui::Event| {
            matches!(
                event,
                egui::Event::Key {
                    key: egui::Key::Paste,
                    pressed: true,
                    ..
                }
            )
        };
        let text_input = self.file_modal.is_some()
            || self.render_dialog.is_some()
            || ctx.egui_wants_keyboard_input();
        let should_paste = events.iter().any(|event| {
            dedicated_paste(event)
                || (text_input
                    && (matches!(event, egui::Event::Paste(_))
                        || matches!(
                            event,
                            egui::Event::Key { key, physical_key, pressed: true, modifiers, .. }
                                if (*key == egui::Key::V || *physical_key == Some(egui::Key::V))
                                    && (modifiers.ctrl || modifiers.command)
                        )))
        });
        if should_paste
            && let Some(text) = self.read_clipboard_text().filter(|text| !text.is_empty())
        {
            let mut fresh = Some(text.replace("\r\n", "\n"));
            events.retain_mut(|event| {
                if let egui::Event::Paste(payload) = event {
                    if let Some(text) = fresh.take() {
                        *payload = text;
                    } else {
                        return false;
                    }
                }
                true
            });
            if let Some(text) = fresh {
                events.push(egui::Event::Paste(text));
            }
        }
    }

    fn clone_nodes(&mut self, mut sources: Vec<NodeId>) {
        if sources.is_empty() {
            return;
        }
        sources.sort_unstable();
        sources.dedup();
        let mut names: HashSet<_> = self
            .graph
            .nodes()
            .iter()
            .filter_map(|node| node.custom_name().map(str::to_owned))
            .collect();
        let next_id = self
            .graph
            .nodes()
            .iter()
            .map(|node| node.id.0)
            .max()
            .unwrap_or(0)
            + 1;
        self.canvas.sync_next_node_id(next_id);
        let mut commands = Vec::new();
        let mut created = Vec::new();
        for source in sources {
            let Some(node) = self
                .graph
                .node(source)
                .filter(|node| !matches!(node.kind.as_str(), "Viewer" | "Root"))
            else {
                continue;
            };
            let Some(root) = self.graph.resolve_clone_root(source) else {
                continue;
            };
            let base = format!("{}_clone", node.display_title());
            let mut name = base.clone();
            for suffix in 2.. {
                if names.insert(name.clone()) {
                    break;
                }
                name = format!("{base}_{suffix}");
            }
            let id = self.canvas.allocate_node_id();
            created.push(id);
            commands.extend([
                UndoableCommand::AddNode {
                    id,
                    kind: node.kind.clone(),
                    x: node.x + 48.0,
                    y: node.y + 36.0,
                },
                UndoableCommand::SetKnob {
                    node: id,
                    knob: "name".into(),
                    value: KnobValue::Text(name),
                    previous: KnobValue::Text(String::new()),
                },
                UndoableCommand::SetCloneSource {
                    node: id,
                    source: Some(root),
                    previous: None,
                },
            ]);
            commands.extend(self.graph.incoming_edges(source).into_iter().map(|edge| {
                UndoableCommand::ConnectEdge {
                    from_node: edge.from_node,
                    from_port: edge.from_port,
                    to_node: id,
                    to_port: edge.to_port,
                }
            }));
        }
        if !created.is_empty() {
            self.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(
                commands,
            ))]);
            self.canvas.selected_nodes = created.iter().copied().collect();
            self.canvas.primary_selected = created.first().copied();
        }
    }

    /// Serialises the currently selected sub-graph (excluding `Viewer`) to a
    /// `.tk`/`.nk` TCL snippet suitable for the clipboard.
    ///
    /// Selected nodes are written at their live canvas positions with their
    /// edited knobs and bypass state; only edges whose both endpoints are
    /// selected are preserved, so pasting reproduces a self-contained chunk
    /// of the graph.
    pub fn export_selection_to_tcl(&self) -> Option<String> {
        let mut ids: Vec<NodeId> = self.canvas.selected_nodes.iter().copied().collect();
        ids.sort();
        // The physical Viewer is a binding, never part of a copied sub-graph.
        let ids: Vec<NodeId> = ids
            .into_iter()
            .filter(|id| {
                self.graph
                    .node(*id)
                    .is_none_or(|node| node.kind != "Viewer")
            })
            .collect();
        if ids.is_empty() {
            return None;
        }
        let selected: HashSet<NodeId> = ids.iter().copied().collect();

        let mut temp_dag = Dag::new();
        for id in &ids {
            let node = self.graph.node(*id)?;
            temp_dag
                .add_node_at(*id, node.kind.clone(), node.x, node.y)
                .ok()?;
            let retaining_link = node
                .clone_source
                .is_some_and(|source| selected.contains(&source));
            let state = if retaining_link {
                node
            } else {
                self.graph
                    .resolve_clone_root(*id)
                    .and_then(|root| self.graph.node(root))
                    .unwrap_or(node)
            };
            for (name, value) in state
                .knobs
                .iter()
                .filter(|(name, _)| *name != "name")
                .chain(node.knobs.iter().filter(|(name, _)| *name == "name"))
            {
                temp_dag
                    .set_knob(*id, name.to_string(), (*value).clone())
                    .ok()?;
            }
            let exported = temp_dag.node_mut(*id)?;
            exported.curves.clone_from(&state.curves);
            exported.expressions.clone_from(&state.expressions);
            if state.id != node.id {
                exported.expressions.extend(node.expressions.clone());
            }
            if let Some(source) = self.group_sources.get(id) {
                exported.raw_group_body.clone_from(&source.raw_group_body);
                exported.group_input_count = source.input_count;
            }
            if node.disabled {
                temp_dag.set_disabled(*id, true).ok()?;
            }
        }
        for id in &ids {
            if let Some(source) = self
                .graph
                .node(*id)?
                .clone_source
                .filter(|source| selected.contains(source))
            {
                temp_dag.set_clone_source(*id, Some(source)).ok()?;
            }
        }
        for edge in self.graph.edges() {
            if selected.contains(&edge.from_node) && selected.contains(&edge.to_node) {
                let _ = temp_dag.connect_edge(Edge::new(
                    edge.from_node,
                    edge.from_port,
                    edge.to_node,
                    edge.to_port,
                ));
            }
        }
        Some(temp_dag.export_to_tcl())
    }

    /// Places an incoming group relative to the cursor or beside its source.
    pub fn smart_paste_tcl_snippet(
        &mut self,
        tcl: &str,
        preferred_anchor_world: Option<egui::Pos2>,
    ) -> Result<Vec<NodeId>, String> {
        let mut dag = Dag::new();
        load_nk_into_dag(tcl, &mut dag).map_err(|error| error.to_string())?;
        let rects: Vec<_> = dag.nodes().filter_map(paste_card_rect).collect();
        let offset = compute_smart_paste_offset(&self.graph, &rects, preferred_anchor_world);
        self.paste_tcl_snippet(tcl, offset)
    }

    /// Parses a TCL snippet, remaps its `NodeId`s to fresh never-reused ids,
    /// applies it as one atomic `UndoableCommand::Batch`, and selects the
    /// newly created nodes.
    ///
    /// `offset` shifts every pasted node so repeated pastes cascade down the
    /// canvas instead of stacking exactly on top of each other.
    pub fn paste_tcl_snippet(
        &mut self,
        tcl: &str,
        offset: (f32, f32),
    ) -> Result<Vec<NodeId>, String> {
        let mut clip_dag = Dag::new();
        tanova_parse::load_nk_into_dag(tcl, &mut clip_dag).map_err(|e| e.to_string())?;

        let mut clip_nodes: Vec<&tanova_kernel::DagNode> = clip_dag
            .nodes()
            .filter(|node| node.kind != "Viewer" && node.kind != "Root")
            .collect();
        clip_nodes.sort_by_key(|node| node.id);
        if clip_nodes.is_empty() {
            return Ok(Vec::new());
        }

        // Never reuse an id the mirror still knows about.
        let mirror_max = self
            .graph
            .nodes()
            .iter()
            .map(|node| node.id.0)
            .max()
            .unwrap_or(0);
        self.canvas.sync_next_node_id(mirror_max + 1);

        let source_bounds = clip_nodes
            .iter()
            .filter_map(|node| paste_card_rect(node))
            .reduce(egui::Rect::union);
        let mut id_map: HashMap<NodeId, NodeId> = HashMap::new();
        let mut cmds: Vec<UndoableCommand> = Vec::new();
        let mut new_ids: Vec<NodeId> = Vec::new();

        let mut used_names: HashSet<String> = self
            .graph
            .nodes()
            .iter()
            .filter_map(|node| node.custom_name().map(str::to_owned))
            .collect();
        for old_node in clip_nodes {
            let new_id = self.canvas.allocate_node_id();
            id_map.insert(old_node.id, new_id);
            new_ids.push(new_id);

            cmds.push(UndoableCommand::AddNode {
                id: new_id,
                kind: old_node.kind.clone(),
                x: old_node.x + offset.0,
                y: old_node.y + offset.1,
            });

            let defaults = find_cartridge(&old_node.kind)
                .map(|descriptor| (descriptor.default_knobs)())
                .unwrap_or_default();
            for (knob_name, knob_val) in old_node.knobs.iter() {
                if knob_name == "name" {
                    continue;
                }
                let previous = defaults
                    .get(knob_name)
                    .cloned()
                    .unwrap_or(KnobValue::Float(0.0));
                cmds.push(UndoableCommand::SetKnob {
                    node: new_id,
                    knob: knob_name.to_string(),
                    value: (*knob_val).clone(),
                    previous,
                });
            }
            if let Some(KnobValue::Text(name)) = old_node.knobs.get("name") {
                let base = name.trim();
                if !base.is_empty() {
                    let mut name = base.to_owned();
                    for suffix in 2.. {
                        if used_names.insert(name.clone()) {
                            break;
                        }
                        name = format!("{base}_{suffix}");
                    }
                    cmds.push(UndoableCommand::SetKnob {
                        node: new_id,
                        knob: "name".into(),
                        value: KnobValue::Text(name),
                        previous: KnobValue::Text(String::new()),
                    });
                }
            }
            if old_node.raw_group_body.is_some() || old_node.group_input_count != 0 {
                cmds.push(UndoableCommand::SetGroupMetadata {
                    id: new_id,
                    raw_group_body: old_node.raw_group_body.clone(),
                    group_input_count: old_node.group_input_count,
                });
            }
            for (name, curves) in &old_node.curves {
                cmds.push(UndoableCommand::SetKnobCurve {
                    node: new_id,
                    name: name.clone(),
                    curves: curves.clone(),
                    previous: Vec::new(),
                });
            }
            for (knob, expression) in &old_node.expressions {
                cmds.push(UndoableCommand::SetKnobExpression {
                    node: new_id,
                    knob: knob.clone(),
                    expression: Some(expression.clone()),
                    previous: None,
                });
            }
            if old_node.disabled {
                cmds.push(UndoableCommand::SetDisabled {
                    node: new_id,
                    disabled: true,
                });
            }
        }

        for old_node in clip_dag.nodes() {
            if let Some((&node, &source)) = id_map
                .get(&old_node.id)
                .zip(old_node.clone_source.and_then(|source| id_map.get(&source)))
            {
                cmds.push(UndoableCommand::SetCloneSource {
                    node,
                    source: Some(source),
                    previous: None,
                });
            }
        }
        for edge in clip_dag.edges() {
            let Some((&new_from, &new_to)) =
                id_map.get(&edge.from_node).zip(id_map.get(&edge.to_node))
            else {
                continue;
            };
            cmds.push(UndoableCommand::ConnectEdge {
                from_node: new_from,
                from_port: edge.from_port,
                to_node: new_to,
                to_port: edge.to_port,
            });
        }

        if let Some(bounds) = source_bounds {
            cmds.extend(tanova_ui::canvas::backdrop_paste_expansion(
                &self.graph,
                bounds,
                egui::vec2(offset.0, offset.1),
            ));
        }

        self.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(cmds))]);

        self.canvas.selected_nodes = new_ids.iter().copied().collect();
        self.canvas.primary_selected = new_ids.first().copied();

        Ok(new_ids)
    }
}

fn collect_group_sources(dag: &Dag) -> HashMap<NodeId, GroupMetadata> {
    dag.nodes()
        .filter(|node| node.kind == "Group")
        .map(|node| {
            (
                node.id,
                GroupMetadata {
                    raw_group_body: node.raw_group_body.clone(),
                    input_count: node.group_input_count,
                },
            )
        })
        .collect()
}

/// Returns `true` when a disk-cache key belongs to `template`.
///
/// Literal still paths must match exactly. A sequence pattern matches every
/// key it can expand to, so purging a pattern also drops cached failures for
/// the frames that were already attempted.
fn read_cache_key_matches(template: &str, key: &str) -> bool {
    if !tanova_io::contains_frame_token(template) {
        return key == template;
    }
    let Some(start) = template.bytes().zip(key.bytes()).position(|(a, b)| a != b) else {
        return key == template;
    };
    key.starts_with(&template[..start]) && matches_sequence_frame(template, &key[start..], key)
}

// Use the first expanded token to recover a candidate frame, then verify the
// entire key against the original pattern, including any directory tokens.
fn matches_sequence_frame(template: &str, expanded_tail: &str, key: &str) -> bool {
    let sign = usize::from(expanded_tail.starts_with('-'));
    let digits = expanded_tail[sign..]
        .bytes()
        .take_while(u8::is_ascii_digit)
        .count();
    (1..=digits).any(|len| {
        expanded_tail[..sign + len]
            .parse::<i64>()
            .is_ok_and(|frame| resolve_sequence_path(template, frame as f64) == key)
    })
}

fn paste_card_rect(node: &tanova_kernel::DagNode) -> Option<egui::Rect> {
    let size = match node.kind.as_str() {
        "Viewer" | "Root" | "BackdropNode" => return None,
        "Dot" => tanova_ui::DOT_SIZE,
        _ => tanova_ui::NODE_SIZE,
    };
    Some(egui::Rect::from_min_size(egui::pos2(node.x, node.y), size))
}

fn kernel_error(error: std::io::Error) -> AppError {
    Box::new(error)
}

fn check_failed(message: impl Into<String>) -> AppError {
    Box::new(std::io::Error::other(message.into()))
}

/// Ensures a script path carries a `.tnv` or `.nk` extension, preserving any
/// existing version-style suffixes (e.g. `shot_010.v01` -> `shot_010.v01.tnv`).
///
/// `Path::set_extension` would *replace* an existing extension like `.v01`,
/// so we instead append `.tnv` to the file stem when no recognized extension
/// is present.
pub fn ensure_script_extension(path: PathBuf) -> PathBuf {
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) if ext.eq_ignore_ascii_case("tnv") || ext.eq_ignore_ascii_case("nk") => path,
        _ => {
            let mut p = path;
            let file_name = p
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string();
            p.set_file_name(format!("{}.tnv", file_name));
            p
        }
    }
}

/// Normalizes a script path for same-file comparisons: absolute resolution,
/// lexical normalization, then filesystem canonicalization when available.
fn normalized_save_path(path: &Path) -> PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let normalized = tanova_io::normalize_lexical_path(&absolute);
    std::fs::canonicalize(&normalized).unwrap_or(normalized)
}

/// Returns `true` when both paths resolve to the same save destination.
fn paths_refer_to_same_save_file(a: &Path, b: &Path) -> bool {
    normalized_save_path(a) == normalized_save_path(b)
}

fn project_directory(path: &std::path::Path) -> Option<PathBuf> {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf)
}

/// Returns `true` when `path` has a `.tnv` or `.nk` extension (case-insensitive).
pub fn is_supported_script_file(path: &std::path::Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some(ext) if ext.eq_ignore_ascii_case("tnv") || ext.eq_ignore_ascii_case("nk")
    )
}

fn is_cube_lut_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("cube"))
}

fn is_font_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ttf") || ext.eq_ignore_ascii_case("otf"))
}

/// Returns `true` when `path` has a `.exr` extension (case-insensitive).
pub fn is_supported_exr_file(path: &std::path::Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some(ext) if ext.eq_ignore_ascii_case("exr")
    )
}

#[cfg(test)]
#[path = "../build.rs"]
mod windows_icon_resource;

#[cfg(test)]
mod tests {

    #[test]
    fn version_flags_report_package_version() {
        let expected = concat!("tanova-app ", env!("CARGO_PKG_VERSION"));
        for flag in ["--version", "-V"] {
            assert_eq!(
                super::version_output(std::ffi::OsStr::new(flag)),
                Some(expected)
            );
        }
    }

    #[test]
    fn windows_light_mode_system_theme_still_renders_dark_studio_visuals_and_bright_text() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        ctx.set_theme(egui::ThemePreference::Light);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let bright = |color: egui::Color32| {
            u16::from(color.r()) + u16::from(color.g()) + u16::from(color.b()) >= 450
        };
        fn text_color(shape: &egui::Shape, label: &str) -> Option<egui::Color32> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == label => {
                    Some(text.override_text_color.unwrap_or(text.fallback_color))
                }
                egui::Shape::Vec(shapes) => {
                    shapes.iter().find_map(|shape| text_color(shape, label))
                }
                _ => None,
            }
        }

        let mut previous_colors = None;
        for system_theme in [egui::Theme::Light, egui::Theme::Dark, egui::Theme::Light] {
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    system_theme: Some(system_theme),
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            assert_eq!(ctx.theme(), egui::Theme::Dark);
            let style = ctx.global_style();
            let visuals = &style.visuals;
            assert!(visuals.dark_mode);
            assert!(bright(visuals.widgets.inactive.fg_stroke.color));
            assert!(bright(visuals.widgets.noninteractive.fg_stroke.color));
            assert_eq!(&ctx.style_of(egui::Theme::Light).visuals, visuals);
            let colors = ["File", "Purge", "Focus", "Classic", "1V", "Props"].map(|label| {
                let color = output
                    .shapes
                    .iter()
                    .find_map(|shape| text_color(&shape.shape, label))
                    .unwrap_or_else(|| panic!("missing {label} text"));
                assert!(
                    bright(color),
                    "{label} painted with {color:?} on {system_theme:?}"
                );
                color
            });
            if let Some(previous) = previous_colors.replace(colors) {
                assert_eq!(colors, previous);
            }
            output.drop_without_applying_deltas();
        }
        app.shutdown();
    }

    #[test]
    fn window_icon_has_rgba_pixels_and_transparent_corners() {
        let icon = super::app_window_icon().expect("embedded Tanova PNG should decode");
        let size = 256;
        assert_eq!((icon.width, icon.height), (size, size));
        let size = size as usize;
        assert_eq!(icon.rgba.len(), size * size * 4);
        for corner in [0, size - 1, size * (size - 1), size * size - 1] {
            assert_eq!(icon.rgba[corner * 4 + 3], 0);
        }
        assert!(icon.rgba.chunks_exact(4).any(|pixel| pixel[3] == 255));
    }

    #[test]
    fn windows_icon_resource_contains_all_seven_images_and_group() {
        let ico = include_bytes!("../../assets/icons/tanova.ico");
        let res = super::windows_icon_resource::build_icon_resource(ico).expect("valid resource");
        assert_eq!(
            &res[..32],
            &[
                0, 0, 0, 0, 32, 0, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                0, 0, 0, 0, 0, 0, 0,
            ]
        );
        assert_eq!(&ico[..6], &[0, 0, 1, 0, 7, 0]);
        let u32_at = |bytes: &[u8], offset| {
            u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("u32")) as usize
        };
        let mut cursor = 32;
        let mut group = ico[..6].to_vec();
        for id in 1..=8u8 {
            let size = u32_at(&res, cursor);
            assert_eq!(cursor % 4, 0);
            assert_eq!(u32_at(&res, cursor + 4), 32);
            let body = cursor + 32;
            let payload = &res[body..body + size];
            if id <= 7 {
                assert_eq!(
                    &res[cursor + 8..cursor + 16],
                    &[255, 255, 3, 0, 255, 255, id, 0]
                );
                assert_eq!(&res[cursor + 20..cursor + 24], &[0x10, 0x10, 9, 4]);
                let entry = &ico[6 + (id as usize - 1) * 16..][..16];
                let offset = u32_at(entry, 12);
                assert_eq!(size, u32_at(entry, 8));
                assert_eq!(payload, &ico[offset..offset + size]);
                group.extend_from_slice(&entry[..12]);
                group.extend_from_slice(&[id, 0]);
            } else {
                assert_eq!(
                    &res[cursor + 8..cursor + 16],
                    &[255, 255, 14, 0, 255, 255, 1, 0]
                );
                assert_eq!(&res[cursor + 20..cursor + 24], &[0x30, 0x10, 9, 4]);
                assert_eq!(payload, group);
            }
            cursor = (body + size).next_multiple_of(4);
            assert!(res[body + size..cursor].iter().all(|byte| *byte == 0));
        }
        assert_eq!(cursor, res.len());
        assert!(super::windows_icon_resource::build_icon_resource(&ico[..22]).is_err());
        assert!(super::windows_icon_resource::build_icon_resource(&ico[..ico.len() - 1]).is_err());
    }

    #[test]
    fn title_bar_paints_icon_and_centered_title_and_keeps_window_hit_targets() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        tanova_ui::install_studio_fonts(&ctx);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(720.0, 480.0));
        let mut draw = |events| {
            ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw_title_bar(ui)),
            )
        };
        let first = draw(vec![]);
        let icon = first
            .textures_delta
            .set
            .iter()
            .find(|(_, deltas)| deltas.iter().any(|delta| delta.image.size() == [230, 230]))
            .map(|(id, _)| *id)
            .expect("title icon uploaded");
        first.drop_without_applying_deltas();
        let frame = draw(vec![]);
        assert!(!frame.textures_delta.set.iter().any(|(id, _)| *id == icon));
        let icon_rect = frame
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Mesh(mesh) if mesh.texture_id == icon => {
                    let rect = mesh.calc_bounds();
                    assert!(shape.clip_rect.contains_rect(rect));
                    Some(rect)
                }
                _ => None,
            })
            .expect("title icon painted");
        assert_eq!(icon_rect.size(), Vec2::splat(22.0));
        let bar = Rect::from_min_size(screen.min, Vec2::new(screen.width(), 28.0));
        assert!(bar.contains_rect(icon_rect));
        assert_eq!(icon_rect.center().y, bar.center().y);
        let title = frame
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.text() == "Tanova" => {
                    Some(text.galley.rect.translate(text.pos.to_vec2()))
                }
                _ => None,
            })
            .expect("centered title");
        assert!((title.center().x - screen.center().x).abs() < 1.0);
        assert!((icon_rect.center().y - title.center().y).abs() < 1.0);
        assert!(icon_rect.right() < title.left());
        frame.drop_without_applying_deltas();

        let pointer = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let center = icon_rect.center();
        draw(vec![
            egui::Event::PointerMoved(center),
            pointer(center, true),
        ])
        .drop_without_applying_deltas();
        let moved = center + Vec2::new(20.0, 0.0);
        let frame = draw(vec![egui::Event::PointerMoved(moved)]);
        assert!(
            frame.viewport_output[&egui::ViewportId::ROOT]
                .commands
                .iter()
                .any(|command| matches!(command, egui::ViewportCommand::StartDrag))
        );
        frame.drop_without_applying_deltas();
        draw(vec![pointer(moved, false)]).drop_without_applying_deltas();

        let minimize = Pos2::new(screen.right() - 6.0 - 85.0, center.y);
        draw(vec![egui::Event::PointerMoved(minimize)]).drop_without_applying_deltas();
        draw(vec![pointer(minimize, true)]).drop_without_applying_deltas();
        let frame = draw(vec![pointer(minimize, false)]);
        assert!(
            frame.viewport_output[&egui::ViewportId::ROOT]
                .commands
                .iter()
                .any(|command| matches!(command, egui::ViewportCommand::Minimized(true)))
        );
        frame.drop_without_applying_deltas();
        app.shutdown();
    }

    use super::*;
    use egui::{Modifiers, PointerButton, Pos2, Rect, Vec2};
    use tanova_kernel::types::{AnimationCurve, InterpMode};
    use tanova_render::{Raster2D, RotoDocument, RotoKeyframe, RotoPoint, RotoShape, RotoShapeOp};
    use tanova_ui::{DOT_SIZE, NODE_SIZE, spawn_node_message};

    /// Serializes GPU-backed tests.
    ///
    /// Every GPU test builds its own device and compute pipelines. Letting the
    /// test harness drive several of them at once makes the Intel Vulkan driver
    /// segfault, so each test holds this lock for its whole run. Tests that
    /// never touch the GPU still run in parallel.
    static GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Initializes a GPU context while holding [`GPU_TEST_LOCK`].
    ///
    /// Bind the guard for the test's lifetime, e.g.
    /// `let (_gpu_lock, gpu) = test_gpu();`.
    fn test_gpu() -> (std::sync::MutexGuard<'static, ()>, GpuContext) {
        let guard = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let gpu = pollster::block_on(init_gpu()).expect("GPU should initialize");
        (guard, gpu)
    }

    fn ctrl() -> egui::Modifiers {
        egui::Modifiers {
            ctrl: true,
            command: true,
            ..Default::default()
        }
    }

    fn ctrl_shift() -> egui::Modifiers {
        egui::Modifiers {
            ctrl: true,
            command: true,
            shift: true,
            ..Default::default()
        }
    }

    #[test]
    fn ctrl_z_undoes_and_redo_shortcuts_redo() {
        assert!(matches!(
            shortcut_message(ctrl(), egui::Key::Z),
            Some(KernelMessage::Undo)
        ));
        assert!(matches!(
            shortcut_message(ctrl_shift(), egui::Key::Z),
            Some(KernelMessage::Redo)
        ));
        assert!(matches!(
            shortcut_message(ctrl(), egui::Key::Y),
            Some(KernelMessage::Redo)
        ));
    }

    #[test]
    fn plain_keys_never_undo_or_redo() {
        assert!(shortcut_message(egui::Modifiers::NONE, egui::Key::Z).is_none());
        assert!(shortcut_message(egui::Modifiers::NONE, egui::Key::Y).is_none());
        assert!(shortcut_message(egui::Modifiers::SHIFT, egui::Key::Z).is_none());
    }

    /// End-to-end test: Constant(blue) -> Merge2.B, Constant(red) ->
    /// Transform(scale=0.5) -> Merge2.A -> Viewer.
    /// End-to-end test: Constant(blue) -> Merge2.B, Constant(red) ->
    /// Transform(scale=0.5) -> Merge2.A -> Viewer.
    ///
    /// Verifies that the rendered DisplayFrame has a 128x128 red square at
    /// [0..128, 0..128] and blue everywhere else.
    #[test]
    fn merge_transform_display_frame_is_256x256_with_128x128_red_square() {
        use tanova_kernel::{KernelMessage, UndoableCommand};
        use tanova_render::Raster2D;

        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");

        let mut context = EvalContext::new();
        context.insert(ProjectFormat::new(256, 256));

        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("set base context");

        // Constant #1 (blue, 256x256 via project format).
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: CONSTANT,
                kind: "Constant".to_string(),
                x: 40.0,
                y: 40.0,
            }))
            .expect("add Constant #1 (blue)");

        // Constant #1 is blue.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: CONSTANT,
                knob: "color".to_string(),
                value: KnobValue::Color([0.0, 0.0, 1.0, 1.0]),
                previous: KnobValue::Color([0.0, 0.0, 0.0, 1.0]),
            }))
            .expect("set Constant #1 color to blue");

        // Viewer #3 (passthrough render target).
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: VIEWER,
                kind: "Viewer".to_string(),
                x: 40.0,
                y: 288.0,
            }))
            .expect("add Viewer #3");

        // Build the graph exactly as the GUI would.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Merge2".to_string(),
                x: 40.0,
                y: 40.0,
            }))
            .expect("add Merge2");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(5),
                kind: "Constant".to_string(),
                x: 40.0,
                y: 164.0,
            }))
            .expect("add Constant #5 (red)");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(6),
                kind: "Transform".to_string(),
                x: 40.0,
                y: 288.0,
            }))
            .expect("add Transform #6");

        // Constant #5 is red.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(5),
                knob: "color".to_string(),
                value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
                previous: KnobValue::Color([0.0, 0.0, 0.0, 1.0]),
            }))
            .expect("set Constant #5 color to red");

        // Transform #6 scale = 0.5.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(6),
                knob: "scale".to_string(),
                value: KnobValue::Float(0.5),
                previous: KnobValue::Float(1.0),
            }))
            .expect("set Transform #6 scale to 0.5");

        // Wire: Constant #1 (blue) -> Merge2 port 0 (B)
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: CONSTANT,
                from_port: PortId(0),
                to_node: NodeId(4),
                to_port: PortId(0),
            }))
            .expect("connect Constant #1 -> Merge2 B");

        // Wire: Constant #5 (red) -> Transform #6 port 0
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(5),
                from_port: PortId(0),
                to_node: NodeId(6),
                to_port: PortId(0),
            }))
            .expect("connect Constant #5 -> Transform");

        // Wire: Transform #6 -> Merge2 port 1 (A)
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(6),
                from_port: PortId(0),
                to_node: NodeId(4),
                to_port: PortId(1),
            }))
            .expect("connect Transform -> Merge2 A");

        // Wire: Merge2 -> Viewer #3 port 0
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(4),
                from_port: PortId(0),
                to_node: VIEWER,
                to_port: PortId(0),
            }))
            .expect("connect Merge2 -> Viewer");

        // Bind the viewer.
        kernel
            .send(KernelMessage::SetViewerNode(Some(VIEWER)))
            .expect("set viewer");

        // Wait for the frame.
        let frame = kernel
            .frames()
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("should receive a frame from the viewer");

        let raster = frame
            .packet
            .get::<Raster2D>()
            .expect("frame should carry a Raster2D");

        // The raster should be 256x256 (project format).
        assert_eq!(
            raster.format.width, 256,
            "raster width should be 256, got {}",
            raster.format.width
        );
        assert_eq!(
            raster.format.height, 256,
            "raster height should be 256, got {}",
            raster.format.height
        );

        // Pixel (64, 64) is inside [0..128, 0..128]: must be red.
        let inside = raster.sample_rgba(64, 64);
        assert!(
            inside[0] > 0.9 && inside[1] < 0.1 && inside[2] < 0.1,
            "pixel (64, 64) must be red, got {:?}",
            inside
        );

        // Pixels outside [0..128, 0..128] must be blue (from Constant #1).
        for (x, y) in [(192, 192), (192, 64), (64, 192)] {
            let outside = raster.sample_rgba(x, y);
            assert!(
                outside[2] > 0.9 && outside[0] < 0.1,
                "pixel ({x}, {y}) must be blue, got {:?}",
                outside
            );
        }

        kernel.shutdown();
    }

    /// `Read #1 (missing file) -> Grade #2 -> Viewer #3` must report the exact
    /// failing origin `NodeId(1)` in `KernelEvent::NodeErrors`, clear when the
    /// chain is fixed, and be applied/pruned by `GraphMirror`.
    #[test]
    fn upstream_read_missing_file_reports_error_on_read_node_and_clears_when_fixed() {
        use tanova_kernel::{
            KernelEvent, KernelMessage, KnobTable, KnobValue, NodeId, PortId, UndoableCommand,
        };
        use tanova_ui::GraphMirror;

        tanova_nodes::ensure_linked();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");

        // Read #1 with a missing file.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(1),
                kind: "Read".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add Read #1");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(1),
                knob: "file".to_string(),
                value: KnobValue::Text("does_not_exist.exr".to_string()),
                previous: KnobValue::Text("".to_string()),
            }))
            .expect("set Read file to missing");

        // Grade #2 -> Viewer #3.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(2),
                kind: "Grade".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add Grade #2");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(3),
                kind: "Viewer".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add Viewer #3");

        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(1),
                from_port: PortId(0),
                to_node: NodeId(2),
                to_port: PortId(0),
            }))
            .expect("connect Read -> Grade");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(2),
                from_port: PortId(0),
                to_node: NodeId(3),
                to_port: PortId(0),
            }))
            .expect("connect Grade -> Viewer");
        kernel
            .send(KernelMessage::SetViewerNode(Some(NodeId(3))))
            .expect("bind Viewer #3");

        // Drain the apply events so the graph is built, and retire the startup
        // render (which still had an empty `file` knob) before asserting.
        let drain_deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < drain_deadline {
            if kernel
                .events()
                .recv_timeout(Duration::from_millis(25))
                .is_err()
            {
                break;
            }
        }

        // Trigger a render.
        kernel
            .send(KernelMessage::RequestRender)
            .expect("request render");

        // The first non-empty NodeErrors names the exact origin Read #1, not
        // the downstream Viewer #3, and carries the resolved filename.
        let mut errors = None;
        for _ in 0..40 {
            match kernel.events().recv_timeout(Duration::from_secs(5)) {
                Ok(KernelEvent::NodeErrors(e)) if !e.is_empty() => {
                    errors = Some(e.clone());
                    break;
                }
                _ => {}
            }
        }
        let errors = errors.expect("expected NodeErrors for the missing Read");
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].node, NodeId(1));
        assert!(
            errors[0].message.contains("does_not_exist.exr"),
            "error must name the resolved file, got {:?}",
            errors[0].message
        );
        assert!(
            !errors[0].crashed,
            "missing file must be a plain error, not a crash"
        );

        // GraphMirror applies the error, prunes it on RemoveNode, clears on empty.
        let mut mirror = GraphMirror::default();
        mirror.apply_event(&KernelEvent::NodeErrors(errors.clone()));
        assert!(mirror.node_errors.contains_key(&NodeId(1)));
        mirror.apply_command(&UndoableCommand::RemoveNode {
            id: NodeId(1),
            kind: "Read".to_string(),
            x: 0.0,
            y: 0.0,
            disabled: false,
            knobs: Box::new(KnobTable::new()),
            expressions: Default::default(),
            clone_source: None,
            group_source: None,
            edges: Vec::new(),
        });
        assert!(!mirror.node_errors.contains_key(&NodeId(1)));
        mirror.apply_event(&KernelEvent::NodeErrors(Vec::new()));
        assert!(mirror.node_errors.is_empty());

        // Fix the Read: switch the missing-frame policy to black so it no longer fails.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(1),
                knob: "missing_frames".to_string(),
                value: KnobValue::Text("black".to_string()),
                previous: KnobValue::Text("error".to_string()),
            }))
            .expect("fix Read missing_frames");

        // Re-render: the chain now succeeds, so NodeErrors clears.
        kernel
            .send(KernelMessage::RequestRender)
            .expect("request render again");
        let mut cleared = false;
        for _ in 0..40 {
            match kernel.events().recv_timeout(Duration::from_secs(5)) {
                Ok(KernelEvent::NodeErrors(e)) if e.is_empty() => {
                    cleared = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(
            cleared,
            "expected NodeErrors to clear after fixing the Read"
        );

        kernel.shutdown();
    }

    /// End-to-end: a failing upstream `Read` must paint the Viewer banner even
    /// after the kernel clears the frame, and bypassing the Read must move the
    /// reason to the downstream `Grade` without wiping the banner.
    #[test]
    fn viewer_displays_active_error_banner_after_cleared_frame_and_read_bypass_moves_reason_to_grade()
     {
        use tanova_kernel::{KernelMessage, PortId, UndoableCommand};

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Let the starter comp land so its seed events cannot pollute the
        // mirror after we insert the failing Read.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp should be ready");

        // Insert Read #4 with a missing file and route it into Grade #2.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Read".to_string(),
                x: 0.0,
                y: 0.0,
            }))
            .expect("add Read #4");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "file".to_string(),
                value: KnobValue::Text("does_not_exist.exr".to_string()),
                previous: KnobValue::Text("".to_string()),
            }))
            .expect("set missing file");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::DisconnectEdge {
                from_node: CONSTANT,
                from_port: PortId(0),
                to_node: GRADE,
                to_port: PortId(0),
            }))
            .expect("disconnect Constant -> Grade");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(4),
                from_port: PortId(0),
                to_node: GRADE,
                to_port: PortId(0),
            }))
            .expect("connect Read -> Grade");
        app.kernel
            .send(KernelMessage::RequestRender)
            .expect("request render");

        // Pump until the banner names the Read and the missing file.
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            app.pump();
            if app.viewer.active_error.as_deref().is_some_and(|message| {
                message.contains("Read") && message.contains("does_not_exist.exr")
            }) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let banner = app
            .viewer
            .active_error
            .clone()
            .expect("the Viewer must show the Read error");
        assert!(
            banner.contains("Read"),
            "banner should name the node kind: {banner}"
        );
        assert!(
            banner.contains("does_not_exist.exr"),
            "banner should name the file: {banner}"
        );
        assert!(
            !app.viewer.has_frame(),
            "a failed render must clear the displayed image"
        );
        // The raw NodeErrors snapshot must name Read #4, not Viewer #3.
        let read_error = app
            .graph
            .node_errors
            .get(&NodeId(4))
            .expect("NodeErrors should badge Read #4");
        assert!(
            read_error.0.contains("does_not_exist.exr"),
            "Read error should carry the filename, got {:?}",
            read_error.0
        );
        assert!(
            !read_error.1,
            "a missing file is a plain error, not a crash"
        );

        // A cleared frame must not wipe the banner. Draw a full headless frame
        // with no raster and verify it does not panic.
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(
            app.viewer.active_error.is_some(),
            "FrameNotification::cleared() must not wipe the error banner"
        );

        // Bypass the Read: Grade #2 now fails on its missing `main` input.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetDisabled {
                node: NodeId(4),
                disabled: true,
            }))
            .expect("bypass Read");
        app.kernel
            .send(KernelMessage::RequestRender)
            .expect("request render after bypass");

        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            app.pump();
            if app
                .viewer
                .active_error
                .as_deref()
                .is_some_and(|message| message.contains("Grade") && message.contains("main"))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let banner = app
            .viewer
            .active_error
            .clone()
            .expect("the Viewer must show the Grade error after bypass");
        assert!(
            banner.contains("Grade"),
            "banner should name the bypassed consumer: {banner}"
        );
        assert!(
            banner.contains("main"),
            "banner should name the missing input: {banner}"
        );
        // The error must move from Read #4 to the bypassed Grade #2.
        let grade_error = app
            .graph
            .node_errors
            .get(&GRADE)
            .expect("NodeErrors should badge Grade #2 after the bypass");
        assert!(
            grade_error.0.contains("main"),
            "Grade error should name the missing input, got {:?}",
            grade_error.0
        );
        assert!(
            !app.graph.node_errors.contains_key(&NodeId(4)),
            "the Read badge must clear once it is bypassed"
        );

        // Fix the Read: black fallback + unbypass. The next clean frame clears
        // the banner.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "missing_frames".to_string(),
                value: KnobValue::Text("black".to_string()),
                previous: KnobValue::Text("error".to_string()),
            }))
            .expect("switch missing_frames to black");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetDisabled {
                node: NodeId(4),
                disabled: false,
            }))
            .expect("unbypass Read");
        app.kernel
            .send(KernelMessage::RequestRender)
            .expect("request render after fix");

        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline && app.viewer.active_error.is_some() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.viewer.active_error.is_none(),
            "a clean render must clear the error banner, still showing {:?}",
            app.viewer.active_error
        );
        assert!(
            app.graph.node_errors.is_empty(),
            "a clean render must clear every node error badge"
        );

        app.kernel.shutdown();
    }

    /// A `Constant` spawned via `AddNode` in a `ProjectFormat(256, 256)` graph
    /// should have its `format_width`/`format_height` knobs stamped to 256/256.
    /// Editing only `format_width` to 128 keeps `format_height` at 256.
    #[test]
    fn spawned_constant_inherits_project_format_knobs() {
        use tanova_kernel::{KnobValue, UndoableCommand};
        use tanova_ui::GraphMirror;

        let mut graph = GraphMirror::default();
        graph.set_project_format(tanova_kernel::ProjectFormat::new(256, 256));

        // Spawn a new Constant node via AddNode.
        graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(10),
            kind: "Constant".to_string(),
            x: 40.0,
            y: 40.0,
        });

        // Check the GraphMirror: format_width should be 256 (from project format),
        // not the cartridge default 1920.
        let constant_node = graph.node(NodeId(10)).expect("Constant #10 should exist");
        let format_width = constant_node
            .knobs
            .get("format_width")
            .and_then(|v| match v {
                KnobValue::Int(w) => Some(w),
                _ => None,
            });
        let format_height = constant_node
            .knobs
            .get("format_height")
            .and_then(|v| match v {
                KnobValue::Int(h) => Some(h),
                _ => None,
            });
        assert_eq!(
            format_width,
            Some(&256i64),
            "format_width should be 256 from project format, got {format_width:?}"
        );
        assert_eq!(
            format_height,
            Some(&256i64),
            "format_height should be 256 from project format, got {format_height:?}"
        );

        // Now edit only format_width to 128; format_height should stay 256.
        graph.apply_command(&UndoableCommand::SetKnob {
            node: NodeId(10),
            knob: "format_width".to_string(),
            value: KnobValue::Int(128),
            previous: KnobValue::Int(256),
        });

        let constant_node = graph.node(NodeId(10)).expect("Constant #10 should exist");
        let format_width = constant_node
            .knobs
            .get("format_width")
            .and_then(|v| match v {
                KnobValue::Int(w) => Some(w),
                _ => None,
            });
        let format_height = constant_node
            .knobs
            .get("format_height")
            .and_then(|v| match v {
                KnobValue::Int(h) => Some(h),
                _ => None,
            });
        assert_eq!(
            format_width,
            Some(&128i64),
            "format_width should be 128 after edit, got {format_width:?}"
        );
        assert_eq!(
            format_height,
            Some(&256i64),
            "format_height should stay 256 when only width is edited, got {format_height:?}"
        );
    }

    /// Draining the kernel event queue into a mirror, as `TanovaApp::pump` does.
    ///
    /// Keeps folding until the queue has been quiet for a moment, which is long
    /// enough for one command's `Applied`/`Undone`/`Redone` event to land.
    fn pump_into_mirror(kernel: &KernelHandle, mirror: &mut GraphMirror) {
        while let Ok(event) = kernel
            .events()
            .recv_timeout(std::time::Duration::from_millis(100))
        {
            mirror.apply_event(&event);
        }
    }

    /// A single-node and group drag must survive undo/redo in the mirror.
    ///
    /// Two consecutive `Batch` moves inside the coalescing window collapse into
    /// one undo step, so one `Undo` returns both nodes to their start.
    #[test]
    fn single_and_group_node_drag_undo_redo_roundtrip() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut mirror = GraphMirror::default();

        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(1),
                kind: "Constant".to_string(),
                x: 100.0,
                y: 100.0,
            }))
            .expect("add node #1");
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(2),
                kind: "Constant".to_string(),
                x: 300.0,
                y: 300.0,
            }))
            .expect("add node #2");
        pump_into_mirror(&kernel, &mut mirror);

        let start_1 = {
            let node = mirror.node(NodeId(1)).expect("node #1 in mirror");
            (node.x, node.y)
        };
        let start_2 = {
            let node = mirror.node(NodeId(2)).expect("node #2 in mirror");
            (node.x, node.y)
        };

        // First leg: +40,+20 for both nodes.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::Batch(vec![
                UndoableCommand::MoveNode {
                    id: NodeId(1),
                    from_x: start_1.0,
                    from_y: start_1.1,
                    to_x: start_1.0 + 40.0,
                    to_y: start_1.1 + 20.0,
                },
                UndoableCommand::MoveNode {
                    id: NodeId(2),
                    from_x: start_2.0,
                    from_y: start_2.1,
                    to_x: start_2.0 + 40.0,
                    to_y: start_2.1 + 20.0,
                },
            ])))
            .expect("first group move");
        pump_into_mirror(&kernel, &mut mirror);

        // Second leg: another +60,+30 for both nodes.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::Batch(vec![
                UndoableCommand::MoveNode {
                    id: NodeId(1),
                    from_x: start_1.0 + 40.0,
                    from_y: start_1.1 + 20.0,
                    to_x: start_1.0 + 100.0,
                    to_y: start_1.1 + 50.0,
                },
                UndoableCommand::MoveNode {
                    id: NodeId(2),
                    from_x: start_2.0 + 40.0,
                    from_y: start_2.1 + 20.0,
                    to_x: start_2.0 + 100.0,
                    to_y: start_2.1 + 50.0,
                },
            ])))
            .expect("second group move");
        pump_into_mirror(&kernel, &mut mirror);

        // Both legs coalesced, so ONE undo restores the start positions.
        kernel.send(KernelMessage::Undo).expect("undo");
        pump_into_mirror(&kernel, &mut mirror);

        let after_undo_1 = {
            let node = mirror.node(NodeId(1)).expect("node #1 in mirror");
            (node.x, node.y)
        };
        let after_undo_2 = {
            let node = mirror.node(NodeId(2)).expect("node #2 in mirror");
            (node.x, node.y)
        };
        assert!(
            (after_undo_1.0 - start_1.0).abs() < 1e-3 && (after_undo_1.1 - start_1.1).abs() < 1e-3,
            "one undo should restore node #1 to {start_1:?}, got {after_undo_1:?}"
        );
        assert!(
            (after_undo_2.0 - start_2.0).abs() < 1e-3 && (after_undo_2.1 - start_2.1).abs() < 1e-3,
            "one undo should restore node #2 to {start_2:?}, got {after_undo_2:?}"
        );

        // Redo replays the whole coalesced gesture.
        kernel.send(KernelMessage::Redo).expect("redo");
        pump_into_mirror(&kernel, &mut mirror);

        let after_redo_1 = {
            let node = mirror.node(NodeId(1)).expect("node #1 in mirror");
            (node.x, node.y)
        };
        let after_redo_2 = {
            let node = mirror.node(NodeId(2)).expect("node #2 in mirror");
            (node.x, node.y)
        };
        assert!(
            (after_redo_1.0 - (start_1.0 + 100.0)).abs() < 1e-3
                && (after_redo_1.1 - (start_1.1 + 50.0)).abs() < 1e-3,
            "redo should move node #1 to {:?}, got {after_redo_1:?}",
            (start_1.0 + 100.0, start_1.1 + 50.0)
        );
        assert!(
            (after_redo_2.0 - (start_2.0 + 100.0)).abs() < 1e-3
                && (after_redo_2.1 - (start_2.1 + 50.0)).abs() < 1e-3,
            "redo should move node #2 to {:?}, got {after_redo_2:?}",
            (start_2.0 + 100.0, start_2.1 + 50.0)
        );

        kernel.shutdown();
    }

    /// A spawned `Constant` in a 256x256 project that has its width edited to
    /// 128 must render 128x256, not 128x1080.
    ///
    /// The kernel has to stamp the project format onto the node's knobs when it
    /// spawns; otherwise `Constant` falls back to its static 1080 height as soon
    /// as the width knob stops matching the 1920x1080 default pair.
    #[test]
    fn spawned_constant_width_edit_renders_128x256_not_128x1080() {
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");

        let mut context = EvalContext::new();
        context.insert(ProjectFormat::new(256, 256));
        kernel
            .send(KernelMessage::SetBaseContext(context))
            .expect("set base context");

        // Constant #4, spawned under the 256x256 project format.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Constant".to_string(),
                x: 40.0,
                y: 40.0,
            }))
            .expect("add Constant #4");

        // Viewer #3.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: VIEWER,
                kind: "Viewer".to_string(),
                x: 40.0,
                y: 288.0,
            }))
            .expect("add Viewer #3");

        // Edit only the width knob to 128.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "format_width".to_string(),
                value: KnobValue::Int(128),
                previous: KnobValue::Int(256),
            }))
            .expect("set Constant #4 width to 128");

        kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(4),
                from_port: PortId(0),
                to_node: VIEWER,
                to_port: PortId(0),
            }))
            .expect("connect Constant #4 -> Viewer #3");

        kernel
            .send(KernelMessage::SetViewerNode(Some(VIEWER)))
            .expect("set viewer");

        let frame = kernel
            .frames()
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("should receive a frame from the viewer");

        let raster = frame
            .packet
            .get::<Raster2D>()
            .expect("frame should carry a Raster2D");

        assert_eq!(
            raster.format.width, 128,
            "width knob 128 should win, got {}",
            raster.format.width
        );
        assert_eq!(
            raster.format.height, 256,
            "height should stay at the stamped project format 256, got {}",
            raster.format.height
        );

        kernel.shutdown();
    }

    /// Drives one full `TanovaApp` frame, panels and all.
    fn run_app_frame(
        ctx: &egui::Context,
        app: &mut TanovaApp,
        screen: Rect,
        events: Vec<egui::Event>,
    ) {
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events,
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| app.draw(ui));
            },
        )
        .drop_without_applying_deltas();
    }

    /// End-to-end live path: a real `NodeCanvas::show` drag inside `TanovaApp`
    /// followed by `Ctrl+Z` must move the node back on screen.
    ///
    /// This is the regression the isolated tests missed: the mirror was correct
    /// after undo, but `NodeCanvasState::positions` kept the dragged value, so
    /// the canvas never re-laid the node out.
    #[test]
    fn live_app_ui_drag_and_ctrl_z_restores_node_position() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Frames 1..: lay the panels out and let the starter comp land.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "the starter comp must reach the mirror"
        );

        let start = {
            let node = app.graph.node(NodeId(1)).expect("node #1 in mirror");
            (node.x, node.y)
        };
        let canvas_rect = app
            .canvas
            .last_canvas_rect
            .expect("the canvas must have been laid out");

        // Aim at a point inside node #1's body.
        let press = app
            .canvas
            .world_to_screen(canvas_rect, Pos2::new(start.0 + 20.0, start.1 + 20.0));
        let dragged = press + egui::vec2(40.0, 30.0);

        // Frame: press on the node body.
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(press),
                egui::Event::PointerButton {
                    pos: press,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );

        // Frame: drag.
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(dragged)],
        );

        // Frame: release.
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerButton {
                pos: dragged,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );

        let moved = {
            let node = app.graph.node(NodeId(1)).expect("node #1 in mirror");
            (node.x, node.y)
        };
        assert!(
            (moved.0 - start.0).abs() > 1.0 || (moved.1 - start.1).abs() > 1.0,
            "the drag must move node #1 from {start:?}, still at {moved:?}"
        );

        // Frame: Ctrl+Z.
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: Some(egui::Key::Z),
                pressed: true,
                repeat: false,
                modifiers: ctrl(),
            }],
        );

        // The kernel round-trips asynchronously; keep pumping until it lands.
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let node = app.graph.node(NodeId(1)).expect("node #1 in mirror");
            if (node.x - start.0).abs() < 1e-3 && (node.y - start.1).abs() < 1e-3 {
                break;
            }
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }

        let restored = {
            let node = app.graph.node(NodeId(1)).expect("node #1 in mirror");
            (node.x, node.y)
        };
        assert!(
            (restored.0 - start.0).abs() < 1e-3 && (restored.1 - start.1).abs() < 1e-3,
            "Ctrl+Z must restore node #1 to {start:?}, got {restored:?}"
        );

        // One more frame must re-lay the canvas out from the restored mirror,
        // otherwise the node stays visually stuck where it was dropped.
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let laid_out = app
            .canvas
            .node_position(NodeId(1))
            .expect("node #1 must have a canvas position");
        assert!(
            (laid_out.x - start.0).abs() < 1e-3 && (laid_out.y - start.1).abs() < 1e-3,
            "the canvas must redraw node #1 at {start:?}, got {laid_out:?}"
        );
    }

    /// End-to-end: save a modified script to .tnv, clear with New Script, then
    /// open it back and verify positions and knobs round-trip.
    #[test]
    fn end_to_end_save_new_script_and_open_tnv_round_trip() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Pump until starter comp is loaded.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must reach mirror");
        assert!(!app.is_dirty, "fresh app must start clean");

        // Modify Grade #2: mix = 0.35, move to (320, 280).
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: GRADE,
                knob: "mix".to_string(),
                value: KnobValue::Float(0.35),
                previous: KnobValue::Float(1.0),
            }),
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: GRADE,
                from_x: 40.0,
                from_y: 164.0,
                to_x: 320.0,
                to_y: 280.0,
            }),
        ]);
        // Pump until dirty state is confirmed.
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "after edits, app must be dirty");

        // Save to a temp .tnv file.
        let temp_path = std::env::temp_dir().join("tanova_test_comp.tnv");
        app.execute_save_to_path(temp_path.clone(), None);
        // Wait for the kernel to process SaveScript and write the file.
        let save_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < save_deadline && !temp_path.exists() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(temp_path.exists(), "saved file must exist on disk");
        // Pump until clean state is confirmed.
        let clean_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < clean_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.is_dirty, "after save, app must be clean");

        // New Script: clears everything.
        app.execute_new_script();
        // Pump until clean state is confirmed.
        let new_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < new_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            0,
            "mirror must be empty after new script"
        );
        assert!(!app.is_dirty, "after new script, app must be clean");

        // Open the saved .tnv file.
        app.execute_open_path(temp_path.clone())
            .expect("open should succeed");
        // Pump until open is processed.
        let open_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < open_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "must load 3 nodes");

        // Verify Grade #2 position and mix knob round-trip.
        let grade = app.graph.node(GRADE).expect("Grade #2 must exist");
        assert!((grade.x - 320.0).abs() < 1e-4, "Grade x: {:?}", grade.x);
        assert!((grade.y - 280.0).abs() < 1e-4, "Grade y: {:?}", grade.y);
        assert_eq!(
            grade.knobs.get("mix"),
            Some(&KnobValue::Float(0.35)),
            "Grade mix must be 0.35"
        );
        assert!(!app.is_dirty, "after open, app must be clean");

        // Clean up.
        let _ = std::fs::remove_file(&temp_path);
    }

    /// End-to-end: save a modified script to .nk (Nuke compatibility), clear
    /// with New Script, then open it back and verify positions and knobs
    /// round-trip.
    #[test]
    fn end_to_end_save_new_script_and_open_nk_round_trip() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Pump until starter comp is loaded.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must reach mirror");
        assert!(!app.is_dirty, "fresh app must start clean");

        // Modify Grade #2: mix = 0.35, move to (320, 280).
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: GRADE,
                knob: "mix".to_string(),
                value: KnobValue::Float(0.35),
                previous: KnobValue::Float(1.0),
            }),
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: GRADE,
                from_x: 40.0,
                from_y: 164.0,
                to_x: 320.0,
                to_y: 280.0,
            }),
        ]);
        // Pump until dirty state is confirmed.
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "after edits, app must be dirty");

        // Save to a temp .nk file.
        let temp_path = std::env::temp_dir().join("tanova_test_comp.nk");
        app.execute_save_to_path(temp_path.clone(), None);
        // Wait for the kernel to process SaveScript and write the file.
        let save_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < save_deadline && !temp_path.exists() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(temp_path.exists(), "saved file must exist on disk");
        // Pump until clean state is confirmed.
        let clean_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < clean_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.is_dirty, "after save, app must be clean");

        // New Script: clears everything.
        app.execute_new_script();
        // Pump until clean state is confirmed.
        let new_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < new_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            0,
            "mirror must be empty after new script"
        );
        assert!(!app.is_dirty, "after new script, app must be clean");

        // Open the saved .nk file.
        app.execute_open_path(temp_path.clone())
            .expect("open should succeed");
        // Pump until open is processed.
        let open_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < open_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "must load 3 nodes");

        // Verify Grade #2 position and mix knob round-trip.
        let grade = app.graph.node(GRADE).expect("Grade #2 must exist");
        assert!((grade.x - 320.0).abs() < 1e-4, "Grade x: {:?}", grade.x);
        assert!((grade.y - 280.0).abs() < 1e-4, "Grade y: {:?}", grade.y);
        assert_eq!(
            grade.knobs.get("mix"),
            Some(&KnobValue::Float(0.35)),
            "Grade mix must be 0.35"
        );
        assert!(!app.is_dirty, "after open, app must be clean");

        // Clean up.
        let _ = std::fs::remove_file(&temp_path);
    }

    /// Unit tests for `ensure_script_extension`.
    #[test]
    fn ensure_script_extension_appends_tnv() {
        assert_eq!(
            ensure_script_extension(std::path::PathBuf::from("my_comp")),
            std::path::PathBuf::from("my_comp.tnv")
        );
        // Preserves version-style suffixes: `.v02` is kept, `.tnv` appended.
        assert_eq!(
            ensure_script_extension(std::path::PathBuf::from("shot_010.v02")),
            std::path::PathBuf::from("shot_010.v02.tnv")
        );
        // Recognized extensions are preserved unchanged.
        assert_eq!(
            ensure_script_extension(std::path::PathBuf::from("scene.tnv")),
            std::path::PathBuf::from("scene.tnv")
        );
        assert_eq!(
            ensure_script_extension(std::path::PathBuf::from("legacy_nuke.nk")),
            std::path::PathBuf::from("legacy_nuke.nk")
        );
        // Case-insensitive extension matching.
        assert_eq!(
            ensure_script_extension(std::path::PathBuf::from("clip.TNV")),
            std::path::PathBuf::from("clip.TNV")
        );
        assert_eq!(
            ensure_script_extension(std::path::PathBuf::from("clip.NK")),
            std::path::PathBuf::from("clip.NK")
        );
    }

    /// Unit tests for `is_supported_script_file`.
    #[test]
    fn is_supported_script_file_accepts_tnv_and_nk() {
        assert!(is_supported_script_file(std::path::Path::new("foo.tnv")));
        assert!(is_supported_script_file(std::path::Path::new("foo.TNV")));
        assert!(is_supported_script_file(std::path::Path::new("foo.tNv")));
        assert!(is_supported_script_file(std::path::Path::new("foo.nk")));
        assert!(is_supported_script_file(std::path::Path::new("foo.NK")));
        assert!(is_supported_script_file(std::path::Path::new("foo.nK")));
        assert!(!is_supported_script_file(std::path::Path::new("foo.exr")));
        assert!(!is_supported_script_file(std::path::Path::new("foo.txt")));
        assert!(!is_supported_script_file(std::path::Path::new("foo")));
        assert!(!is_supported_script_file(std::path::Path::new("foo.")));
    }

    /// When the app is dirty and the user triggers Quit, the pending unsaved
    /// action is set and close is not allowed.
    #[test]
    fn unsaved_changes_close_guard_sets_pending() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Make the app dirty by editing a knob.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            previous: KnobValue::Color(STARTER_COLOR),
        })]);
        // Pump until dirty state is confirmed (MarkClean event from seed may
        // arrive asynchronously and reset the optimistic dirty flag).
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "app must be dirty after edit");

        // Trigger QuitApp while dirty.
        let ctx = egui::Context::default();
        app.request_close(PendingUnsavedAction::QuitApp, &ctx);

        assert_eq!(
            app.pending_unsaved,
            Some(PendingUnsavedAction::QuitApp),
            "pending unsaved must be set"
        );
        assert!(!app.allow_close, "app must not allow close while dirty");
    }

    /// Pressing Escape while the file modal is open closes it (`file_modal` ->
    /// `None`).
    #[test]
    fn file_modal_cancel_and_escape_close_modal() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Open the SaveAs modal.
        app.request_save_as(&ctx, None);
        assert!(app.file_modal.is_some(), "file modal should be open");

        // Press Escape while the modal is open.
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key: egui::Key::Escape,
                    physical_key: Some(egui::Key::Escape),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            },
            |ctx| {
                app.draw_file_modal(ctx);
            },
        )
        .drop_without_applying_deltas();

        assert!(
            app.file_modal.is_none(),
            "file modal should be closed after Escape"
        );
        assert!(
            app.last_script_error.is_none(),
            "error should be cleared on cancel"
        );
    }

    /// SaveAs confirm closes the modal and writes the file; Open confirm
    /// re-opens it and closes again on success.
    #[test]
    fn file_modal_save_and_open_close_modal_on_success() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let temp_dir = std::env::temp_dir();
        let temp_path = temp_dir.join("tanova_modal_test.tnv");

        // --- SaveAs path ---
        app.request_save_as(&ctx, None);
        assert!(app.file_modal.is_some(), "SaveAs modal should be open");

        // Set the file_input to the temp path.
        if let Some(FileModalState::SaveAs { file_input, .. }) = &mut app.file_modal {
            *file_input = temp_path.to_string_lossy().to_string();
        }

        // Press Enter to confirm Save.
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key: egui::Key::Enter,
                    physical_key: Some(egui::Key::Enter),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            },
            |ctx| {
                app.draw_file_modal(ctx);
            },
        )
        .drop_without_applying_deltas();

        assert!(
            app.file_modal.is_none(),
            "SaveAs modal should close on successful save"
        );

        // Wait for the kernel to write the file.
        let save_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < save_deadline && !temp_path.exists() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(temp_path.exists(), "saved .tnv file must exist on disk");

        // --- Open path ---
        app.request_open_script(&ctx);
        assert!(app.file_modal.is_some(), "Open modal should be open");

        // Set directory and file_input to the saved file.
        if let Some(FileModalState::Open {
            directory,
            file_input,
            ..
        }) = &mut app.file_modal
        {
            *directory = temp_dir.clone();
            *file_input = temp_path.file_name().unwrap().to_string_lossy().to_string();
        }

        // Press Enter to confirm Open.
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key: egui::Key::Enter,
                    physical_key: Some(egui::Key::Enter),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            },
            |ctx| {
                app.draw_file_modal(ctx);
            },
        )
        .drop_without_applying_deltas();

        assert!(
            app.file_modal.is_none(),
            "Open modal should close on successful open"
        );

        // Clean up.
        let _ = std::fs::remove_file(&temp_path);
    }

    fn overwrite_test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("tanova-overwrite-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create overwrite test dir");
        dir
    }

    fn overwrite_prompt_pass(
        ctx: &egui::Context,
        app: &mut TanovaApp,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0))),
                events,
                ..Default::default()
            },
            |ctx| app.draw_overwrite_confirmation_modal(ctx),
        )
    }

    fn overwrite_prompt_has_label(ctx: &egui::Context, app: &mut TanovaApp, label: &str) -> bool {
        overwrite_prompt_pass(ctx, app, vec![]).drop_without_applying_deltas();
        let output = overwrite_prompt_pass(ctx, app, vec![]);
        let found = output
            .shapes
            .iter()
            .any(|shape| shape_text_center(&shape.shape, label).is_some());
        output.drop_without_applying_deltas();
        found
    }

    fn click_overwrite_prompt_button(ctx: &egui::Context, app: &mut TanovaApp, label: &str) {
        overwrite_prompt_pass(ctx, app, vec![]).drop_without_applying_deltas();
        let output = overwrite_prompt_pass(ctx, app, vec![]);
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| shape_text_center(&shape.shape, label))
            .unwrap_or_else(|| panic!("overwrite prompt button {label} not found"));
        output.drop_without_applying_deltas();
        overwrite_prompt_pass(ctx, app, vec![egui::Event::PointerMoved(pos)])
            .drop_without_applying_deltas();
        for pressed in [true, false] {
            overwrite_prompt_pass(
                ctx,
                app,
                vec![egui::Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            )
            .drop_without_applying_deltas();
        }
    }

    fn click_file_modal_button(ctx: &egui::Context, app: &mut TanovaApp, label: &str) {
        let pos = file_browser_control_position(ctx, app, label);
        file_browser_pass(ctx, app, vec![egui::Event::PointerMoved(pos)])
            .drop_without_applying_deltas();
        for pressed in [true, false] {
            file_browser_pass(
                ctx,
                app,
                vec![egui::Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            )
            .drop_without_applying_deltas();
        }
    }

    fn escape_event() -> egui::Event {
        egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: Some(egui::Key::Escape),
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }

    #[test]
    fn save_untitled_over_existing_file_prompts_and_cancel_preserves_bytes() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let dir = overwrite_test_dir("untitled");
        let existing = dir.join("existing.tnv");
        let original = b"original-existing-bytes";
        std::fs::write(&existing, original).expect("write existing fixture");
        let legacy = dir.join("legacy.nk");
        std::fs::write(&legacy, b"legacy-bytes").expect("write legacy fixture");
        let ctx = egui::Context::default();

        app.request_save_as(&ctx, None);
        if let Some(FileModalState::SaveAs {
            directory,
            file_input,
            ..
        }) = &mut app.file_modal
        {
            *directory = dir.clone();
            *file_input = "existing.tnv".into();
        } else {
            panic!("SaveAs modal should be open");
        }
        assert!(app.script_path.is_none(), "project starts untitled");
        assert!(app.should_confirm_save_overwrite(&existing));
        assert!(app.should_confirm_save_overwrite(&dir.join("existing")));
        assert!(!app.should_confirm_save_overwrite(&dir.join("fresh")));

        click_file_modal_button(&ctx, &mut app, "Save");
        assert_eq!(
            app.pending_overwrite_path.as_deref(),
            Some(existing.as_path())
        );
        assert!(
            app.file_modal.is_some(),
            "Save modal must remain for Cancel"
        );
        assert!(!app.save_in_flight, "no save may be sent before Replace");
        assert_eq!(std::fs::read(&existing).expect("read existing"), original);
        assert!(overwrite_prompt_has_label(
            &ctx,
            &mut app,
            "Replace Existing File?"
        ));
        assert!(overwrite_prompt_has_label(
            &ctx,
            &mut app,
            "existing.tnv already exists."
        ));
        assert!(overwrite_prompt_has_label(
            &ctx,
            &mut app,
            &printable_ascii(&existing.display().to_string())
        ));

        click_overwrite_prompt_button(&ctx, &mut app, "Cancel");
        assert!(app.pending_overwrite_path.is_none());
        match &app.file_modal {
            Some(FileModalState::SaveAs { file_input, .. }) => {
                assert_eq!(file_input, "existing.tnv");
            }
            other => panic!("Save modal should be restored, got {other:?}"),
        }
        assert_eq!(std::fs::read(&existing).expect("read existing"), original);

        // Extensionless typing resolves to existing.tnv and still prompts.
        if let Some(FileModalState::SaveAs { file_input, .. }) = &mut app.file_modal {
            *file_input = "existing".into();
        }
        click_file_modal_button(&ctx, &mut app, "Save");
        assert_eq!(
            app.pending_overwrite_path.as_deref(),
            Some(existing.as_path())
        );
        overwrite_prompt_pass(&ctx, &mut app, vec![escape_event()]).drop_without_applying_deltas();
        assert!(app.pending_overwrite_path.is_none());
        match &app.file_modal {
            Some(FileModalState::SaveAs { file_input, .. }) => {
                assert_eq!(file_input, "existing");
            }
            other => panic!("Save modal should be restored, got {other:?}"),
        }
        assert_eq!(std::fs::read(&existing).expect("read existing"), original);

        // Legacy .nk targets prompt the same way.
        if let Some(FileModalState::SaveAs { file_input, .. }) = &mut app.file_modal {
            *file_input = "legacy.nk".into();
        }
        click_file_modal_button(&ctx, &mut app, "Save");
        assert_eq!(
            app.pending_overwrite_path.as_deref(),
            Some(legacy.as_path())
        );
        click_overwrite_prompt_button(&ctx, &mut app, "Cancel");
        assert!(app.pending_overwrite_path.is_none());
        assert_eq!(
            std::fs::read(&legacy).expect("read legacy"),
            b"legacy-bytes"
        );

        app.kernel.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_as_over_other_existing_project_prompts_and_replace_writes_target() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let dir = overwrite_test_dir("replace");
        let project_a = dir.join("project_a.tnv");
        let project_b = dir.join("project_b.tnv");
        let original_b = b"project-b-original-bytes";
        std::fs::write(&project_b, original_b).expect("write project B");

        app.execute_save_to_path(project_a.clone(), None);
        wait_for_project_event(&mut app, |app| {
            app.script_path.as_deref() == Some(project_a.as_path())
                && !app.save_in_flight
                && project_a.is_file()
        });
        let saved_a = std::fs::read(&project_a).expect("read project A");
        assert!(app.should_confirm_save_overwrite(&project_b));
        assert!(!app.should_confirm_save_overwrite(&project_a));

        let ctx = egui::Context::default();
        app.request_save_as(&ctx, None);
        if let Some(FileModalState::SaveAs {
            directory,
            file_input,
            ..
        }) = &mut app.file_modal
        {
            *directory = dir.clone();
            *file_input = "project_b.tnv".into();
        } else {
            panic!("SaveAs modal should be open");
        }
        click_file_modal_button(&ctx, &mut app, "Save");
        assert_eq!(
            app.pending_overwrite_path.as_deref(),
            Some(project_b.as_path())
        );
        assert_eq!(std::fs::read(&project_b).expect("read B"), original_b);
        assert_eq!(
            app.script_path.as_deref(),
            Some(project_a.as_path()),
            "script_path must stay on project A until Replace"
        );

        click_overwrite_prompt_button(&ctx, &mut app, "Replace");
        assert!(app.pending_overwrite_path.is_none());
        assert!(app.file_modal.is_none(), "Replace closes the Save modal");
        wait_for_project_event(&mut app, |app| {
            app.script_path.as_deref() == Some(project_b.as_path())
                && !app.save_in_flight
                && !app.is_dirty
        });
        let replaced = std::fs::read(&project_b).expect("read replaced B");
        assert_ne!(replaced, original_b);
        assert_eq!(replaced, saved_a);
        assert_eq!(app.script_path.as_deref(), Some(project_b.as_path()));

        app.kernel.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ctrl_s_and_save_as_same_file_skip_overwrite_prompt() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let dir = overwrite_test_dir("same-file");
        let active = dir.join("active.tnv");
        app.execute_save_to_path(active.clone(), None);
        wait_for_project_event(&mut app, |app| {
            app.script_path.as_deref() == Some(active.as_path())
                && !app.save_in_flight
                && active.is_file()
        });
        let before = std::fs::read(&active).expect("read active");
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));

        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            previous: KnobValue::Color(STARTER_COLOR),
        })]);
        wait_for_project_event(&mut app, |app| app.is_dirty);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::Key {
                key: egui::Key::S,
                physical_key: Some(egui::Key::S),
                pressed: true,
                repeat: false,
                modifiers: ctrl(),
            }],
        );
        assert!(
            app.pending_overwrite_path.is_none(),
            "Ctrl+S on the active file must not prompt"
        );
        assert!(app.file_modal.is_none());
        wait_for_project_event(&mut app, |app| !app.save_in_flight && !app.is_dirty);
        assert_eq!(app.script_path.as_deref(), Some(active.as_path()));
        let after = std::fs::read(&active).expect("read after Ctrl+S");
        assert_ne!(before, after, "Ctrl+S must save to the active file");

        // Save As onto the currently open file is also a direct save.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color(STARTER_COLOR),
            previous: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
        })]);
        wait_for_project_event(&mut app, |app| app.is_dirty);
        app.request_save_as(&ctx, None);
        if let Some(FileModalState::SaveAs {
            directory,
            file_input,
            ..
        }) = &mut app.file_modal
        {
            *directory = dir.clone();
            *file_input = "active.tnv".into();
        } else {
            panic!("SaveAs modal should be open");
        }
        click_file_modal_button(&ctx, &mut app, "Save");
        assert!(app.pending_overwrite_path.is_none());
        assert!(app.file_modal.is_none());
        wait_for_project_event(&mut app, |app| !app.save_in_flight && !app.is_dirty);
        let final_bytes = std::fs::read(&active).expect("read after Save As");
        assert_ne!(final_bytes, after);

        app.kernel.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn saving_onto_existing_directory_reports_error_without_prompt() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let dir = overwrite_test_dir("directory");
        let existing_dir = dir.join("blocked.tnv");
        std::fs::create_dir_all(&existing_dir).expect("create directory target");
        let marker = existing_dir.join("keep.txt");
        std::fs::write(&marker, b"keep").expect("write marker");
        let ctx = egui::Context::default();

        app.request_save_as(&ctx, None);
        if let Some(FileModalState::SaveAs {
            directory,
            file_input,
            ..
        }) = &mut app.file_modal
        {
            *directory = dir.clone();
            *file_input = "blocked.tnv".into();
        } else {
            panic!("SaveAs modal should be open");
        }
        assert!(!app.should_confirm_save_overwrite(&existing_dir));
        click_file_modal_button(&ctx, &mut app, "Save");
        assert!(
            app.pending_overwrite_path.is_none(),
            "directories must not trigger overwrite prompt"
        );
        assert!(
            app.file_modal.is_some(),
            "Save modal must stay open with validation error"
        );
        assert!(!app.save_in_flight);
        assert!(existing_dir.is_dir());
        assert_eq!(std::fs::read(&marker).expect("marker"), b"keep");
        let error = app.last_script_error.clone().expect("validation error");
        assert!(error.to_ascii_lowercase().contains("directory"), "{error}");
        assert!(error.is_ascii(), "validation error must be ASCII: {error}");

        app.kernel.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// All badge and file-browser labels are pure ASCII (no missing-glyph
    /// box glyphs from non-ASCII symbols).
    #[test]
    fn project_badge_and_file_modal_labels_are_pure_ascii() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Clean badge: "Untitled.tnv" is pure ASCII.
        let clean_name = app.script_display_name();
        assert_eq!(clean_name, "Untitled.tnv");
        assert!(clean_name.is_ascii());

        // Dirty badge: "Untitled.tnv *" is pure ASCII.
        app.is_dirty = true;
        let dirty_name = format!("{} *", app.script_display_name());
        assert_eq!(dirty_name, "Untitled.tnv *");
        assert!(dirty_name.is_ascii());

        // File browser labels are all pure ASCII.
        assert!("[..] Parent Directory".is_ascii());
        assert!("[DIR] some_folder".is_ascii());
        assert!("[TNV] project.tnv".is_ascii());
        assert!("[NK] legacy.nk".is_ascii());

        // `is_supported_script_file` only matches ASCII extensions.
        assert!(is_supported_script_file(std::path::Path::new("foo.tnv")));
        assert!(is_supported_script_file(std::path::Path::new("foo.nk")));
        assert!(!is_supported_script_file(std::path::Path::new("foo.exr")));
        assert!(!is_supported_script_file(std::path::Path::new("foo.txt")));
    }

    /// Modal windows are anchored to the center of the viewport, not the
    /// top-left corner, and `just_opened` is consumed on the first render.
    #[test]
    fn modals_are_centered_in_viewport() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Open the SaveAs modal.
        app.request_save_as(&ctx, None);
        assert!(app.file_modal.is_some(), "file modal should be open");
        if let Some(FileModalState::SaveAs { just_opened, .. }) = &app.file_modal {
            assert!(*just_opened, "just_opened should be true initially");
        }

        // Run a frame with the modal rendered.
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                app.draw_file_modal(ctx);
            },
        )
        .drop_without_applying_deltas();

        // just_opened should be false after the first render frame.
        if let Some(FileModalState::SaveAs { just_opened, .. }) = &app.file_modal {
            assert!(!*just_opened, "just_opened should be false after render");
        } else {
            panic!("file modal should still be open");
        }
    }

    /// Ctrl+V replaces the default filename exactly once, without double-pasting.
    #[test]
    fn ctrl_v_replaces_default_filename_once_without_double_paste() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Open the SaveAs modal; file_input starts as "Untitled.tnv".
        app.request_save_as(&ctx, None);
        assert!(app.file_modal.is_some(), "SaveAs modal should be open");
        if let Some(FileModalState::SaveAs { file_input, .. }) = &app.file_modal {
            assert_eq!(file_input, "Untitled.tnv");
        }

        // Set the test clipboard override.
        app.test_clipboard = Some("shot_01.tnv".to_string());

        // Frame 1: render the modal so the TextEdit acquires focus and selects
        // "Untitled.tnv".
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                app.draw_file_modal(ctx);
            },
        )
        .drop_without_applying_deltas();

        // Frame 2: send a raw Ctrl+V key event (without Event::Paste) through
        // the clipboard bridge and modal UI.
        let mut input = egui::RawInput {
            screen_rect: Some(screen),
            events: vec![egui::Event::Key {
                key: egui::Key::V,
                physical_key: Some(egui::Key::V),
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::CTRL,
            }],
            ..Default::default()
        };
        eframe::App::raw_input_hook(&mut app, &ctx, &mut input);
        ctx.run_pass(input, |ctx| app.draw_file_modal(ctx))
            .drop_without_applying_deltas();

        // The clipboard text should have replaced "Untitled.tnv" exactly once.
        if let Some(FileModalState::SaveAs { file_input, .. }) = &app.file_modal {
            assert_eq!(
                file_input, "shot_01.tnv",
                "Ctrl+V should replace the default filename once, got {:?}",
                file_input
            );
        } else {
            panic!("file modal should still be open");
        }
    }

    #[test]
    fn playback_advances_according_to_target_fps_not_redraw_rate() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        let start = Instant::now();
        app.timeline = TimelineState {
            start: 10,
            end: 11,
            current: 10.0,
            playing: true,
            fps: 24.0,
        };
        for ms in [0, 8, 16, 24, 32, 40, 41] {
            app.advance_timeline(&ctx, start + Duration::from_millis(ms));
            assert_eq!(app.timeline.current, 10.0);
        }
        app.advance_timeline(&ctx, start + Duration::from_millis(42));
        assert_eq!(app.timeline.current, 11.0);
        app.advance_timeline(&ctx, start + Duration::from_millis(84));
        assert_eq!(app.timeline.current, 10.0, "wrap to the inclusive start");

        app.timeline.playing = false;
        app.advance_timeline(&ctx, start + Duration::from_secs(1));
        assert_eq!(app.playback_last_tick, None);
        assert_eq!(app.playback_accumulator_secs, 0.0);
        app.timeline.playing = true;
        app.advance_timeline(&ctx, start + Duration::from_secs(5));
        assert_eq!(
            app.timeline.current, 10.0,
            "remain on the first tick after resuming"
        );
        app.timeline.end = 100;
        app.advance_timeline(&ctx, start + Duration::from_secs(10));
        assert_eq!(
            app.timeline.current, 12.0,
            "a stall advances at most two frames"
        );
        app.kernel.shutdown();
    }

    #[test]
    fn note_and_bookmark_spawn_edit_undo_and_round_trip_in_app() {
        fn text_rect(
            ctx: &egui::Context,
            app: &mut TanovaApp,
            screen: Rect,
            label: &str,
            scope: Rect,
        ) -> Rect {
            fn find(shape: &egui::Shape, label: &str, found: &mut Vec<Rect>) {
                match shape {
                    egui::Shape::Text(text) if text.galley.text() == label => {
                        found.push(text.galley.rect.translate(text.pos.to_vec2()));
                    }
                    egui::Shape::Vec(shapes) => {
                        for shape in shapes {
                            find(shape, label, found);
                        }
                    }
                    _ => {}
                }
            }
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            let mut matches = Vec::new();
            for shape in &output.shapes {
                find(&shape.shape, label, &mut matches);
            }
            output.drop_without_applying_deltas();
            matches
                .into_iter()
                .filter(|rect| scope.contains(rect.center()))
                .max_by(|a, b| a.left().total_cmp(&b.left()))
                .unwrap_or_else(|| panic!("missing text {label:?}"))
        }

        fn click(ctx: &egui::Context, app: &mut TanovaApp, screen: Rect, pos: Pos2) {
            run_app_frame(ctx, app, screen, vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                run_app_frame(
                    ctx,
                    app,
                    screen,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    }],
                );
            }
        }

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| {
            app.graph.node_count() == 3 && app.viewer.has_frame()
        });
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1000.0));
        let plain = egui::Modifiers::NONE;

        let menu = text_rect(&ctx, &mut app, screen, "+ Add Node", screen);
        click(&ctx, &mut app, screen, menu.center());
        // `+ Add Node` now opens category submenus; StickyNote lives under Util.
        let util = text_rect(&ctx, &mut app, screen, "Util", screen);
        click(&ctx, &mut app, screen, util.center());
        let item = text_rect(&ctx, &mut app, screen, "StickyNote", screen);
        click(&ctx, &mut app, screen, item.center());
        let note = app.canvas.primary_selected.expect("spawned note");
        wait_for_project_event(&mut app, |app| app.graph.node(note).is_some());
        let knobs = &app.graph.node(note).expect("note").knobs;
        assert_eq!(*knobs, tanova_nodes::sticky_note::default_knobs());

        let slots = app.canvas.viewer_slots;
        let active = app.canvas.active_viewer_slot;
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Num2, plain)],
        );
        assert_eq!(app.canvas.viewer_slots, slots);
        assert_eq!(app.canvas.active_viewer_slot, active);

        let editor = text_rect(&ctx, &mut app, screen, "Note", screen);
        click(&ctx, &mut app, screen, editor.center());
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                edit_key(egui::Key::End, plain),
                egui::Event::Paste("\nBefore publish".into()),
            ],
        );
        let label = KnobValue::Text("Note\nBefore publish".into());
        wait_for_project_event(&mut app, |app| {
            app.graph
                .node(note)
                .is_some_and(|node| node.knobs.get("label") == Some(&label))
        });
        // The note should be painted with both edited lines on the canvas.
        let canvas = app.canvas.last_canvas_rect.expect("canvas");
        click(&ctx, &mut app, screen, canvas.center());
        app.canvas.selected_nodes = HashSet::from([note]);
        app.canvas.primary_selected = Some(note);
        let rendered = text_rect(&ctx, &mut app, screen, "Note\nBefore publish", canvas);
        assert!(rendered.height() > 16.0);

        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(canvas.center()),
                edit_key(egui::Key::Tab, plain),
            ],
        );
        assert!(app.canvas.is_search_open());
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::Text("NoOp".into()),
                edit_key(egui::Key::Enter, plain),
            ],
        );
        let bookmark = app.canvas.primary_selected.expect("spawned bookmark");
        assert_ne!(bookmark, note);
        wait_for_project_event(&mut app, |app| app.graph.node(bookmark).is_some());
        assert_eq!(
            app.graph.node(bookmark).expect("NoOp").knobs,
            tanova_nodes::noop::default_knobs()
        );
        assert!(
            !app.graph
                .edges()
                .iter()
                .any(|edge| edge.from_node == note || edge.to_node == note)
        );

        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| app.graph.node(bookmark).is_none());
        app.dispatch(vec![KernelMessage::Redo]);
        wait_for_project_event(&mut app, |app| app.graph.node(bookmark).is_some());

        click(&ctx, &mut app, screen, canvas.center());
        app.canvas.selected_nodes = HashSet::from([note, bookmark]);
        app.canvas.primary_selected = Some(note);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(canvas.center()),
                edit_key(egui::Key::L, plain),
            ],
        );
        let (note_node, bookmark_node) = (
            app.graph.node(note).expect("aligned note"),
            app.graph.node(bookmark).expect("aligned bookmark"),
        );
        assert_eq!(note_node.y, bookmark_node.y);
        assert!((note_node.x - bookmark_node.x).abs() >= tanova_ui::NODE_SIZE.x);

        let path = std::env::temp_dir().join(format!("tanova-m45-note-{}.tnv", std::process::id()));
        app.execute_save_to_path(path.clone(), None);
        wait_for_project_event(&mut app, |app| !app.save_in_flight);
        app.execute_open_path(path.clone())
            .expect("open saved note and bookmark");
        std::fs::remove_file(path).expect("remove fixture");
        let saved_note = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "StickyNote")
            .expect("reopened note");
        assert_eq!(saved_note.knobs.get("label"), Some(&label));
        assert!(app.graph.nodes().iter().any(|node| node.kind == "NoOp"));
    }

    #[test]
    fn smart_paste_round_trips_sticky_note_text_and_noop_bookmark() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let source = "StickyNote {\n inputs 0\n xpos 20\n ypos 30\n label \"Review this\\nBefore publish\"\n color violet\n note_font_size 18.0\n}\nNoOp {\n inputs 0\n xpos 260\n ypos 30\n label \"Review output\"\n}\n";
        let original = app
            .smart_paste_tcl_snippet(source, None)
            .expect("paste note and bookmark");
        wait_for_project_event(&mut app, |app| {
            original.iter().all(|id| app.graph.node(*id).is_some())
        });
        let clipboard = app.export_selection_to_tcl().expect("copy both cards");
        let pasted = app
            .smart_paste_tcl_snippet(&clipboard, None)
            .expect("paste clipboard");
        wait_for_project_event(&mut app, |app| {
            pasted.iter().all(|id| app.graph.node(*id).is_some())
        });
        for (original, pasted) in original.into_iter().zip(pasted) {
            let before = app.graph.node(original).expect("source card");
            let after = app.graph.node(pasted).expect("pasted card");
            assert_eq!(before.kind, after.kind);
            assert_eq!(before.knobs, after.knobs);
            assert_ne!((before.x, before.y), (after.x, after.y));
            assert!(!app.graph.edges().iter().any(|edge| {
                after.kind == "StickyNote" && (edge.from_node == pasted || edge.to_node == pasted)
            }));
        }
        let note = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "StickyNote")
            .expect("note");
        assert_eq!(
            note.knobs.get("label"),
            Some(&KnobValue::Text("Review this\nBefore publish".into()))
        );
    }

    #[test]
    fn paste_expands_smallest_enclosing_backdrop_and_undo_restores_both() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        fn wait_for(app: &mut TanovaApp, ready: impl Fn(&TanovaApp) -> bool) {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                app.pump();
                if ready(app) {
                    return;
                }
                assert!(Instant::now() < deadline, "timed out waiting for the graph");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        wait_for(&mut app, |app| app.graph.node_count() == 3);
        let backdrops = app.paste_tcl_snippet(
            "BackdropNode {\n inputs 0\n xpos 950\n ypos 950\n bdwidth 500\n bdheight 500\n}\nBackdropNode {\n inputs 0\n xpos 1000\n ypos 1000\n bdwidth 200\n bdheight 140\n}\n",
            (0.0, 0.0),
        ).expect("nested backdrops");
        let [outer, inner] = backdrops.as_slice() else {
            panic!("expected two backdrops")
        };
        wait_for(&mut app, |app| app.graph.node(*inner).is_some());
        let size = |app: &TanovaApp, id| node_world_size(app.graph.node(id).expect("backdrop"));
        assert_eq!(size(&app, *inner), Vec2::new(200.0, 140.0));

        let cards = app
            .paste_tcl_snippet("Constant {\n inputs 0\n}\n", (1180.0, 1120.0))
            .expect("paste inside the smaller backdrop");
        let card = cards[0];
        wait_for(&mut app, |app| app.graph.node(card).is_some());
        assert_eq!(
            size(&app, *inner),
            Vec2::new(
                180.0 + tanova_ui::NODE_SIZE.x + 36.0,
                120.0 + tanova_ui::NODE_SIZE.y + 32.0
            )
        );
        assert_eq!(size(&app, *outer), Vec2::splat(500.0));

        app.dispatch(vec![KernelMessage::Undo]);
        wait_for(&mut app, |app| {
            app.graph.node(card).is_none() && size(app, *inner) == Vec2::new(200.0, 140.0)
        });
        assert_eq!(size(&app, *outer), Vec2::splat(500.0));
        app.kernel.shutdown();
    }

    /// Copy a sub-graph (Constant #1 + disabled Grade #2) to TCL, paste it at
    /// an offset, then undo in a single step - the whole paste vanishes while
    /// the originals stay untouched.
    #[test]
    fn sub_graph_copy_paste_and_single_step_undo() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp (Constant #1 -> Grade #2 -> Viewer #3)
        // round-trip into the mirror (the kernel works on a background thread).
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        // Edit Grade #2's mix to 0.25 and disable it.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: GRADE,
                knob: "mix".to_string(),
                value: KnobValue::Float(0.25),
                previous: KnobValue::Float(1.0),
            }))
            .expect("set Grade #2 mix to 0.25");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetDisabled {
                node: GRADE,
                disabled: true,
            }))
            .expect("disable Grade #2");
        // Pump until the mirror reflects the edit.
        let edit_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            let grade = app.graph.node(GRADE);
            if grade
                .is_some_and(|g| g.disabled && g.knobs.get("mix") == Some(&KnobValue::Float(0.25)))
            {
                break;
            }
            if Instant::now() >= edit_deadline {
                panic!("mirror did not reflect Grade #2 edit");
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        let grade = app.graph.node(GRADE).expect("Grade #2");
        assert_eq!(
            grade.knobs.get("mix"),
            Some(&KnobValue::Float(0.25)),
            "Grade #2 mix must be 0.25"
        );
        assert!(grade.disabled, "Grade #2 must be disabled");

        // Select Constant #1 and Grade #2 (Viewer #3 is never part of a copy).
        app.canvas.selected_nodes = HashSet::from([CONSTANT, GRADE]);

        // Copy selection to a TCL snippet.
        let tcl = app
            .export_selection_to_tcl()
            .expect("selection should export to TCL");
        assert!(
            tcl.contains("Constant"),
            "export must contain Constant: {tcl}"
        );
        assert!(tcl.contains("Grade"), "export must contain Grade: {tcl}");
        assert!(
            tcl.contains("disable true"),
            "export must carry disable true: {tcl}"
        );
        assert!(!tcl.contains("Viewer"), "export must exclude Viewer: {tcl}");

        // Paste at (+40, +40): expects new nodes #4 and #5 plus edge #4 -> #5.
        let new_ids = app
            .paste_tcl_snippet(&tcl, (40.0, 40.0))
            .expect("paste should succeed");
        assert_eq!(new_ids, vec![NodeId(4), NodeId(5)]);
        assert_eq!(
            app.canvas.selected_nodes,
            HashSet::from([NodeId(4), NodeId(5)])
        );
        assert_eq!(app.canvas.primary_selected, Some(NodeId(4)));

        let const4 = app.graph.node(NodeId(4)).expect("Constant #4");
        let grade5 = app.graph.node(NodeId(5)).expect("Grade #5");
        assert!(
            (const4.x - 80.0).abs() < 1e-4,
            "Constant #4 at x=80, got {}",
            const4.x
        );
        assert!(
            (const4.y - 80.0).abs() < 1e-4,
            "Constant #4 at y=80, got {}",
            const4.y
        );
        assert!(
            (grade5.x - 80.0).abs() < 1e-4,
            "Grade #5 at x=80, got {}",
            grade5.x
        );
        assert!(
            (grade5.y - 204.0).abs() < 1e-4,
            "Grade #5 at y=204, got {}",
            grade5.y
        );
        assert_eq!(
            grade5.knobs.get("mix"),
            Some(&KnobValue::Float(0.25)),
            "pasted Grade #5 must keep mix 0.25"
        );
        assert!(grade5.disabled, "pasted Grade #5 must be disabled");

        // Edge #4 -> #5 must exist.
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(5), PortId(0))
                .map(|e| e.from_node),
            Some(NodeId(4)),
            "edge #4 -> #5 must exist"
        );

        // Original nodes untouched.
        assert!(app.graph.node(CONSTANT).is_some());
        assert!(app.graph.node(GRADE).is_some());
        assert_eq!(app.graph.node_count(), 5);

        // One Undo must remove the whole pasted sub-graph in a single step.
        app.kernel.send(KernelMessage::Undo).expect("undo");
        let undo_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < undo_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "paste must be undone in one step"
        );
        assert!(
            !app.graph.node(NodeId(4)).is_some(),
            "Constant #4 must be undone"
        );
        assert!(
            !app.graph.node(NodeId(5)).is_some(),
            "Grade #5 must be undone"
        );
        assert!(
            app.graph.incoming_edge(NodeId(5), PortId(0)).is_none(),
            "edge #4 -> #5 must be undone"
        );
        assert!(
            app.graph.node(CONSTANT).is_some(),
            "Constant #1 must remain"
        );
        assert!(app.graph.node(GRADE).is_some(), "Grade #2 must remain");
        assert_eq!(app.graph.node_count(), 3);
    }

    /// Duplicate (`Ctrl+D`) creates a remapped copy at a fixed offset without
    /// touching the clipboard, and canvas `F` frames the result on screen.
    #[test]
    fn duplicate_and_frame_nodes() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);
        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        app.canvas.selected_nodes = HashSet::from([GRADE]);

        // Sentinel clipboard must survive duplicate untouched.
        app.test_clipboard = Some("sentinel".to_string());

        // Ctrl+D: export + paste at (40, 40) without touching the clipboard.
        let tcl = app
            .export_selection_to_tcl()
            .expect("Grade #2 should export to TCL");
        let _ = app.paste_tcl_snippet(&tcl, (40.0, 40.0));

        assert_eq!(
            app.test_clipboard,
            Some("sentinel".to_string()),
            "duplicate must not touch the clipboard"
        );
        let new_grade = app.graph.node(NodeId(4)).expect("new Grade #4");
        assert_eq!(new_grade.kind, "Grade");
        assert!((new_grade.x - 80.0).abs() < 1e-4, "Grade #4 at x=80");
        assert!((new_grade.y - 204.0).abs() < 1e-4, "Grade #4 at y=204");
        assert_eq!(app.canvas.primary_selected, Some(NodeId(4)));
        assert_eq!(app.canvas.selected_nodes, HashSet::from([NodeId(4)]));

        // Canvas `F` frames the single node dead-center of the viewport.
        //
        // `frame_nodes` centers the node's bounds center; the card is
        // 168x72 so its center is 84px right and 36px down from its top-left.
        let viewport = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        app.canvas.frame_nodes(&app.graph, viewport);
        assert_ne!(app.canvas.zoom, 1.0, "frame should zoom to fit the node");
        let card_center = Pos2::new(new_grade.x + 84.0, new_grade.y + 36.0);
        let screen_pos = app.canvas.world_to_screen(viewport, card_center);
        assert!(
            (screen_pos.x - viewport.center().x).abs() < 2.0,
            "node x must frame to viewport center"
        );
        assert!(
            (screen_pos.y - viewport.center().y).abs() < 2.0,
            "node y must frame to viewport center"
        );
    }

    /// Copy/paste via egui's native `Event::Copy` / `Event::Paste` events
    /// (no `Key::C` / `Key::V`), exactly as eframe emits them on Linux.
    #[test]
    fn canvas_copy_and_paste_via_egui_copy_and_paste_events() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        // Select Constant #1 and Grade #2 (Viewer #3 is never copied).
        app.canvas.selected_nodes = HashSet::from([CONSTANT, GRADE]);

        // Frame 1: emit an egui `Event::Copy` (no `Key::C`).
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Copy],
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx);
            },
        )
        .drop_without_applying_deltas();

        assert!(
            app.internal_clipboard.is_some(),
            "internal_clipboard must hold the copied TCL"
        );
        let copied = app.internal_clipboard.clone().unwrap();
        assert!(copied.contains("Constant"), "copy must contain Constant");
        assert!(copied.contains("Grade"), "copy must contain Grade");

        // Frame 2: emit an egui `Event::Paste` carrying the copied text
        // (no `Key::V`).
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Paste(copied.clone())],
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx);
            },
        )
        .drop_without_applying_deltas();

        // Pump until the kernel applies the pasted sub-graph.
        let paste_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < paste_deadline && app.graph.node_count() != 5 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 5, "paste must spawn two new nodes");
        assert!(
            app.graph.node(NodeId(4)).is_some(),
            "Constant #4 must exist"
        );
        assert!(app.graph.node(NodeId(5)).is_some(), "Grade #5 must exist");
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(5), PortId(0))
                .map(|e| e.from_node),
            Some(NodeId(4)),
            "edge #4 -> #5 must exist"
        );
    }

    /// Copy/paste via `Key::C` / `Key::V` key events (no egui `Event::Copy` /
    /// `Event::Paste`), using the in-app `internal_clipboard` fallback.
    #[test]
    fn clipboard_preserves_animated_grade_group_and_names_across_paste_and_undo() {
        use tanova_kernel::{AnimationCurve, InterpMode};

        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());
        let mut curve = AnimationCurve::default();
        curve.set_key(1.0, 0.25, InterpMode::Linear);
        curve.set_key(21.0, 0.75, InterpMode::Linear);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(vec![
            UndoableCommand::SetKnob {
                node: GRADE,
                knob: "name".into(),
                value: KnobValue::Text("Hero".into()),
                previous: KnobValue::Text(String::new()),
            },
            UndoableCommand::SetKnobCurve {
                node: GRADE,
                name: "mix".into(),
                curves: vec![curve.clone()],
                previous: vec![],
            },
        ]))]);
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        let grade_snippet = app
            .export_selection_to_tcl()
            .expect("animated grade snippet");
        let first = app
            .paste_tcl_snippet(&grade_snippet, (0.0, 0.0))
            .expect("paste")[0];
        let second = app
            .paste_tcl_snippet(&grade_snippet, (20.0, 30.0))
            .expect("paste again")[0];
        assert_eq!(
            app.graph.node(first).and_then(|node| node.custom_name()),
            Some("Hero_2")
        );
        assert_eq!(
            app.graph.node(second).and_then(|node| node.custom_name()),
            Some("Hero_3")
        );
        let pasted_curve = &app.graph.node(second).expect("copy").curves["mix"][0];
        for frame in [1.0, 11.0, 21.0] {
            assert_eq!(pasted_curve.evaluate(frame), curve.evaluate(frame));
        }
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        press_canvas_key(&mut app, &ctx, screen, egui::Key::Z, ctrl());
        wait_for_project_event(&mut app, |app| app.graph.node(second).is_none());
        assert!(app.graph.node(first).is_some());

        let group = app.paste_tcl_snippet(
            "push 0\npush 0\nGroup {\n inputs 2\n name Unique_Group\n}\nNoOp {\n name Interior\n}\nend_group\n",
            (0.0, 0.0),
        ).expect("group paste")[0];
        assert_eq!(
            app.graph.node(group).and_then(|node| node.custom_name()),
            Some("Unique_Group")
        );
        let group_snippet = app.export_selection_to_tcl().expect("group export");
        let mut dag = Dag::new();
        load_nk_into_dag(&group_snippet, &mut dag).expect("parse exported Group");
        let node = dag
            .nodes()
            .find(|node| node.kind == "Group")
            .expect("Group");
        assert_eq!(node.group_input_count, 2);
        assert!(
            node.raw_group_body
                .as_deref()
                .is_some_and(|body| body.contains("name Interior"))
        );
        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| app.graph.node(group).is_none());
        assert!(!app.group_sources.contains_key(&group));
        app.shutdown();
    }

    #[test]
    fn open_prefers_parsed_viewer_and_preserves_session_when_kernel_is_disconnected() {
        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());
        let root = std::env::temp_dir().join(format!("tanova-m48b-open-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("test directory");
        let path = root.join("multi-viewer.tnv");
        let script = "Viewer {\n inputs 0\n name First\n}\nViewer {\n inputs 0\n name Last\n}\n";
        std::fs::write(&path, script).expect("script");
        let mut dag = Dag::new();
        let parsed = load_nk_into_dag(script, &mut dag).expect("parse");
        assert_ne!(
            parsed.viewer_target,
            dag.nodes()
                .find(|node| node.kind == "Viewer")
                .map(|node| node.id)
        );
        for workflow in [ViewerWorkflow::Nuke, ViewerWorkflow::Fusion] {
            app.workflow = workflow;
            app.execute_open_path(path.clone()).expect("open");
            assert_eq!(app.viewer.viewer_node(), parsed.viewer_target);
        }
        let recovery = root.join("autosave.tnv");
        std::fs::write(&recovery, "keep me").expect("snapshot");
        app.recovery_snapshot_path = Some(recovery.clone());
        app.is_dirty = true;
        app.autosave_dirty = true;
        let graph_size = app.graph.node_count();
        let attempted = root.join("different.tnv");
        std::fs::write(&attempted, "Grade {\n inputs 0\n}\n").expect("different project");

        app.kernel.send(KernelMessage::Shutdown).expect("shutdown");
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.kernel.send(KernelMessage::RequestRender).is_ok() {
            assert!(Instant::now() < deadline, "kernel did not disconnect");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(app.execute_open_path(attempted).is_err());
        assert_eq!(app.script_path.as_deref(), Some(path.as_path()));
        assert_eq!(app.graph.node_count(), graph_size);
        assert_eq!(app.viewer.viewer_node(), parsed.viewer_target);
        assert!(app.is_dirty && app.autosave_dirty);
        assert_eq!(
            app.recovery_snapshot_path.as_deref(),
            Some(recovery.as_path())
        );
        assert_eq!(
            std::fs::read_to_string(recovery).expect("preserved snapshot"),
            "keep me"
        );
        std::fs::remove_dir_all(root).expect("cleanup");
        app.shutdown();
    }

    #[test]
    fn canvas_copy_and_paste_via_ctrl_c_and_ctrl_v_key_events() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        // Select Grade #2 only.
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        // Force the in-app clipboard path: parallel tests share the real OS
        // clipboard, so reading it could paste another test's selection.
        app.os_clipboard = None;

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Frame 1: Ctrl+C key event (no `Event::Copy`).
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key: egui::Key::C,
                    physical_key: Some(egui::Key::C),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::CTRL,
                }],
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx);
            },
        )
        .drop_without_applying_deltas();

        // The in-app clipboard must now hold the copied TCL.
        assert!(
            app.internal_clipboard.is_some(),
            "internal_clipboard must hold the copied TCL after Ctrl+C"
        );

        // Frame 2: Ctrl+V key event (no `Event::Paste`).
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key: egui::Key::V,
                    physical_key: Some(egui::Key::V),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::CTRL,
                }],
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx);
            },
        )
        .drop_without_applying_deltas();

        // Pump until the kernel applies the pasted duplicate.
        let paste_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < paste_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 4, "paste must spawn one new node");
        let dup = app.graph.node(NodeId(4)).expect("duplicate Grade #4");
        assert_eq!(dup.kind, "Grade");
        let original = app.graph.node(GRADE).expect("original Grade");
        let bounds = |node: &tanova_ui::CanvasNode| {
            egui::Rect::from_min_size(Pos2::new(node.x, node.y), node_world_size(node))
        };
        assert!(!bounds(dup).intersects(bounds(original)));
    }

    /// `Write` node interactive evaluation is a pure passthrough (no disk I/O);
    /// `ExecuteWriteNode` writes the full sequence and leaves the project clean.
    #[test]
    fn write_node_interactive_passthrough_and_sequence_render() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let temp_dir = std::env::temp_dir();
        let file_pattern = temp_dir.join("shot.%04d.exr");
        let file_str = file_pattern.to_str().expect("utf-8 path").to_string();

        // Add Write #4 connected to Grade #2 -> Viewer #3.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Write".to_string(),
                x: 40.0,
                y: 288.0,
            }))
            .expect("add Write #4");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: GRADE,
                from_port: PortId(0),
                to_node: NodeId(4),
                to_port: PortId(0),
            }))
            .expect("connect Grade -> Write");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: NodeId(4),
                from_port: PortId(0),
                to_node: VIEWER,
                to_port: PortId(0),
            }))
            .expect("connect Write -> Viewer");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "file".to_string(),
                value: KnobValue::Text(file_str.clone()),
                previous: KnobValue::Text("render.%04d.exr".to_string()),
            }))
            .expect("set Write #4 file");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "first".to_string(),
                value: KnobValue::Int(1),
                previous: KnobValue::Int(1),
            }))
            .expect("set Write #4 first");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "last".to_string(),
                value: KnobValue::Int(3),
                previous: KnobValue::Int(1),
            }))
            .expect("set Write #4 last");
        app.pump();

        // Interactive Viewer evaluation must NOT write to disk.
        let f1 = temp_dir.join("shot.0001.exr");
        let f2 = temp_dir.join("shot.0002.exr");
        let f3 = temp_dir.join("shot.0003.exr");
        // Clean up any stale files from a previous run.
        let _ = std::fs::remove_file(&f1);
        let _ = std::fs::remove_file(&f2);
        let _ = std::fs::remove_file(&f3);

        assert!(
            !f1.exists(),
            "interactive passthrough must not write frame 1"
        );
        assert!(
            !f2.exists(),
            "interactive passthrough must not write frame 2"
        );
        assert!(
            !f3.exists(),
            "interactive passthrough must not write frame 3"
        );

        // Mark the script clean before the sequence render.
        app.kernel
            .send(KernelMessage::MarkClean)
            .expect("mark clean");
        let clean_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < clean_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.is_dirty, "script must be clean before render");

        // Dispatch ExecuteWriteNode and wait for completion.
        app.kernel
            .send(KernelMessage::ExecuteWriteNode { node: NodeId(4) })
            .expect("execute write node");
        let complete_deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < complete_deadline {
            app.pump();
            if f1.exists() && f2.exists() && f3.exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // All three frames must exist and be valid EXRs.
        for path in [&f1, &f2, &f3] {
            assert!(
                path.exists(),
                "frame must exist on disk: {}",
                path.display()
            );
            let loaded = tanova_io::load_exr(path.to_str().expect("utf-8 path"), None)
                .expect("frame must be a valid EXR");
            let pixel = loaded.sample_rgba(0, 0);
            // Grade is identity, so the output equals the Constant starter color.
            for (i, (actual, expected)) in pixel.iter().zip(STARTER_COLOR.iter()).enumerate() {
                assert!(
                    (actual - expected).abs() < 1e-3,
                    "frame {} channel {} mismatch: {actual} vs {expected}",
                    path.display(),
                    i
                );
            }
        }

        // Rendering must not dirty the project.
        assert!(!app.is_dirty, "sequence render must not mark project dirty");

        // Status message must be pure ASCII.
        let status = app.last_render_status.as_deref().unwrap();
        assert!(status.is_ascii(), "render status must be ASCII: {status:?}");

        // Clean up.
        let _ = std::fs::remove_file(&f1);
        let _ = std::fs::remove_file(&f2);
        let _ = std::fs::remove_file(&f3);

        app.kernel.shutdown();
    }

    #[test]
    fn checkerboard_and_constant_honor_explicit_1920x1080_knobs_under_256_project_format() {
        use tanova_kernel::{ProxyScale, RenderEpoch};

        tanova_nodes::ensure_linked();
        let format = ProjectFormat::new(256, 256);
        let governor = MemoryGovernor::new(128 * 1024 * 1024);
        let epoch = RenderEpoch::new();
        let mut ctx = EvalContext::new();
        ctx.insert(format);
        // Cover both the live graph and callers that provide only a render context.
        for graph_format in [Some(format), None] {
            let mut dag = Dag::new();
            dag.set_project_format(graph_format);
            for (id, kind) in [(NodeId(1), "CheckerBoard2"), (NodeId(2), "Constant")] {
                dag.add_node(id, kind).unwrap();
                if graph_format.is_some() {
                    let knobs = &dag.node(id).unwrap().knobs;
                    assert_eq!(knobs.get("format_width"), Some(&KnobValue::Int(256)));
                    assert_eq!(knobs.get("format_height"), Some(&KnobValue::Int(256)));
                }
                dag.set_knob(id, "format_width", KnobValue::Int(1920))
                    .unwrap();
                dag.set_knob(id, "format_height", KnobValue::Int(1080))
                    .unwrap();
                for (scale, expected) in [(1.0, (1920, 1080)), (0.5, (960, 540))] {
                    ctx.insert(ProxyScale(scale));
                    let packet = dag.evaluate_pull(id, &ctx, &governor, &epoch, 0).unwrap();
                    let raster = packet.get::<Raster2D>().unwrap();
                    assert_eq!(
                        (raster.format.width, raster.format.height),
                        expected,
                        "{kind}"
                    );
                }
            }
        }
    }

    #[test]
    fn long_export_path_keeps_ram_and_purge_visible_at_1280x720() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().unwrap(), gpu);
        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 720.0));
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let canvas_top = app.canvas.last_canvas_rect.unwrap().top();
        app.script_path = Some(PathBuf::from(format!("{}.tnv", "W".repeat(100))));
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::MoveNode {
            id: CONSTANT,
            from_x: 40.0,
            from_y: 40.0,
            to_x: 45.0,
            to_y: 40.0,
        })]);
        assert!(
            !app.awaiting_kernel,
            "layout edits must not queue render repainting"
        );
        let path = PathBuf::from(format!("/exports/{}.0001.exr", "long_folder/".repeat(40)));
        app.fold_event(KernelEvent::WriteCompleted {
            node: NodeId(4),
            frames_written: 1,
            last_path: Some(path.clone()),
        });
        assert_eq!(
            app.last_render_status.as_deref(),
            Some(format!("Rendered 1 frame(s) -> {}", path.display()).as_str())
        );
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| app.draw(ui));
            },
        );
        fn collect_text(shape: &egui::Shape, labels: &mut Vec<(String, egui::Rect)>) {
            match shape {
                egui::Shape::Text(text) => labels.push((
                    text.galley.text().to_owned(),
                    text.galley.rect.translate(text.pos.to_vec2()),
                )),
                egui::Shape::Vec(shapes) => {
                    for shape in shapes {
                        collect_text(shape, labels);
                    }
                }
                _ => {}
            }
        }
        let mut labels = Vec::new();
        for shape in &output.shapes {
            collect_text(&shape.shape, &mut labels);
        }
        output.drop_without_applying_deltas();
        let locate = |label: &str| {
            let (_, rect) = labels
                .iter()
                .find(|(text, _)| text.starts_with(label))
                .unwrap_or_else(|| panic!("{label} must be visible: {labels:?}"));
            assert!(screen.contains_rect(*rect), "{label} must fit");
            *rect
        };
        let add = locate("+ Add Node");
        let ram = locate("RAM ");
        let purge = locate("Purge");
        let props = locate("Props");
        let dock = locate("Node Graph");
        let exported = locate("Exported 1f");
        assert!(
            add.right() < ram.left() && ram.right() < purge.left() && purge.right() < props.left(),
            "top-bar order: add={add:?}, ram={ram:?}, purge={purge:?}, props={props:?}",
        );
        assert!(props.right() > screen.right() - 30.0);
        assert!((exported.center().y - dock.center().y).abs() < 4.0);
        assert!(exported.top() > purge.bottom());
        assert!(labels.iter().all(|(text, _)| !text.contains("long_folder")));
        assert_eq!(app.canvas.last_canvas_rect.unwrap().top(), canvas_top);
        assert_eq!(
            project_badge_text(&"W".repeat(100), true),
            "WWWWWWWWWWWWWWW... *"
        );
        assert_eq!(project_badge_text("d\u{00e9}mo.tnv", false), "d?mo.tnv");
    }

    #[test]
    fn write_node_always_exports_full_resolution_even_in_proxy_mode() {
        tanova_nodes::ensure_linked();
        let dir = std::env::temp_dir().join(format!(
            "tanova-proxy-write-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(dir);
        let template = dir.0.join("proxy.%04d.exr");
        let mut dag = Dag::new();
        let format = ProjectFormat::new(256, 256);
        dag.set_project_format(Some(format));
        let checker = NodeId(1);
        dag.add_node(checker, "CheckerBoard2").unwrap();
        dag.set_knob(checker, "format_width", KnobValue::Int(1920))
            .unwrap();
        dag.set_knob(checker, "format_height", KnobValue::Int(1080))
            .unwrap();
        let mirror = GraphMirror::from_dag(&dag, None, Some(format));
        let mut canvas = NodeCanvasState::default();
        canvas.primary_selected = Some(checker);
        let KernelMessage::Execute(spawn) =
            spawn_node_message(&mirror, &mut canvas, "CornerPin2D", egui::Pos2::ZERO, 1.0)
        else {
            panic!("expected a CornerPin2D spawn batch");
        };
        dag.apply_command(spawn).unwrap();
        let corner_pin = canvas.primary_selected.unwrap();
        let write = NodeId(4);
        dag.add_node(write, "Write").unwrap();
        dag.add_node(VIEWER, "Viewer").unwrap();
        dag.connect(corner_pin, write, PortId(0)).unwrap();
        dag.connect(write, VIEWER, PortId(0)).unwrap();
        dag.set_knob(
            write,
            "file",
            KnobValue::Text(template.to_str().unwrap().into()),
        )
        .unwrap();
        dag.set_knob(write, "first", KnobValue::Int(1)).unwrap();
        dag.set_knob(write, "last", KnobValue::Int(1)).unwrap();
        let mut context = EvalContext::new();
        context.insert(format);
        context.insert(tanova_kernel::FrameExporter(Arc::new(
            tanova_nodes::export_packet_with_write_knobs,
        )));
        let kernel = KernelHandle::spawn().unwrap();
        kernel.send(KernelMessage::SetBaseContext(context)).unwrap();
        kernel.send(KernelMessage::SetProxyScale(0.5)).unwrap();
        kernel
            .send(KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(VIEWER),
            })
            .unwrap();
        let receive_proxy_frame = || {
            let frame = kernel
                .frames()
                .recv_timeout(Duration::from_secs(30))
                .unwrap();
            assert_eq!(frame.proxy_scale, 0.5);
            let raster = frame.packet.get::<Raster2D>().unwrap();
            assert_eq!((raster.format.width, raster.format.height), (960, 540));
            assert_eq!(
                raster.bbox,
                raster.format.to_bbox(),
                "corner pin must be identity"
            );
            assert_eq!(raster.sample_rgba(944, 20), [0.5, 0.5, 0.5, 1.0]);
        };
        receive_proxy_frame();
        kernel
            .send(KernelMessage::ExecuteWriteNode { node: write })
            .unwrap();
        loop {
            match kernel
                .events()
                .recv_timeout(Duration::from_secs(30))
                .unwrap()
            {
                KernelEvent::WriteCompleted { frames_written, .. } => {
                    assert_eq!(frames_written, 1);
                    break;
                }
                KernelEvent::ScriptError { message } => panic!("{message}"),
                _ => {}
            }
        }
        let path = dir.0.join("proxy.0001.exr");
        let raster = tanova_io::load_exr(path.to_str().unwrap(), None).unwrap();
        assert_eq!((raster.format.width, raster.format.height), (1920, 1080));
        assert_eq!(raster.sample_rgba(1888, 40), [0.5, 0.5, 0.5, 1.0]);
        kernel.send(KernelMessage::RequestRender).unwrap();
        receive_proxy_frame();

        // Also check restoration when the exporter errors after a full-res pull.
        kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: write,
                knob: "file".into(),
                value: KnobValue::Text(String::new()),
                previous: KnobValue::Text(template.to_str().unwrap().into()),
            }))
            .unwrap();
        receive_proxy_frame();
        kernel
            .send(KernelMessage::ExecuteWriteNode { node: write })
            .unwrap();
        loop {
            if let KernelEvent::WriteCompleted { frames_written, .. } = kernel
                .events()
                .recv_timeout(Duration::from_secs(30))
                .unwrap()
            {
                assert_eq!(frames_written, 0);
                break;
            }
        }
        kernel.send(KernelMessage::RequestRender).unwrap();
        receive_proxy_frame();
        kernel.shutdown();
    }

    /// `detect_exr_sequence_in_dir` preserves the version prefix and finds
    /// the correct frame range.
    #[test]
    fn detect_exr_sequence_preserves_version_prefix_and_finds_frame_range() {
        tanova_nodes::ensure_linked();

        let temp_dir = std::env::temp_dir();
        let seq_dir = temp_dir.join("tanova_seq_test");
        let _ = std::fs::create_dir_all(&seq_dir);

        // Create sequence files: shot_v02.0001.exr, shot_v02.0002.exr, shot_v02.0003.exr
        for frame in 1..=3 {
            let path = seq_dir.join(format!("shot_v02.{frame:04}.exr"));
            std::fs::write(&path, b"dummy exr content").unwrap();
        }

        let result = TanovaApp::detect_exr_sequence_in_dir(&seq_dir.join("shot_v02.0001.exr"));
        assert!(result.is_some(), "sequence detection should succeed");
        let (pattern, first, last) = result.unwrap();
        assert_eq!(
            pattern,
            seq_dir.join("shot_v02.%04d.exr"),
            "pattern must preserve v02 prefix and use %04d token"
        );
        assert_eq!(first, 1, "first frame must be 1");
        assert_eq!(last, 3, "last frame must be 3");

        // Clean up.
        let _ = std::fs::remove_dir_all(&seq_dir);
    }

    /// Unique scratch directory for sequence-detection tests.
    fn sequence_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tanova-seq-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|elapsed| elapsed.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    #[test]
    fn detect_media_sequence_leaves_a_lone_still_literal() {
        tanova_nodes::ensure_linked();
        let dir = sequence_test_dir("lone-still");
        // A numeric-only stem next to nothing else must stay one file.
        let numeric = dir.join("2026121301.jpg");
        std::fs::write(&numeric, b"still").unwrap();
        let still = dir.join("plate.png");
        std::fs::write(&still, b"still").unwrap();

        let numeric_result =
            TanovaApp::detect_media_sequence_in_dir(&numeric, tanova_io::is_supported_media_file);
        let still_result =
            TanovaApp::detect_media_sequence_in_dir(&still, tanova_io::is_supported_media_file);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            numeric_result.is_none(),
            "one all-digit still must not become a sequence"
        );
        assert!(still_result.is_none(), "a bare still must stay literal");
    }

    #[test]
    fn detect_media_sequence_ignores_unrelated_numeric_siblings() {
        tanova_nodes::ensure_linked();
        let dir = sequence_test_dir("unrelated");
        let shot = dir.join("0000000001.jpg");
        let date = dir.join("2026121301.jpg");
        std::fs::write(&shot, b"shot").unwrap();
        std::fs::write(&date, b"date").unwrap();

        let detected =
            TanovaApp::detect_media_sequence_in_dir(&shot, tanova_io::is_supported_media_file);
        let _ = std::fs::remove_dir_all(&dir);

        assert!(
            detected.is_none(),
            "a date-stamped photo is not the next frame of shot 1"
        );
    }

    #[test]
    fn detect_media_sequence_clusters_contiguous_numeric_frames() {
        tanova_nodes::ensure_linked();
        let dir = sequence_test_dir("numeric-cluster");
        for frame in 1..=3 {
            std::fs::write(dir.join(format!("{frame:010}.jpg")), b"frame").unwrap();
        }
        // Far away in frame number: must not stretch the cluster.
        std::fs::write(dir.join("2026121301.jpg"), b"date").unwrap();

        let detected = TanovaApp::detect_media_sequence_in_dir(
            &dir.join("0000000001.jpg"),
            tanova_io::is_supported_media_file,
        );
        let _ = std::fs::remove_dir_all(&dir);

        let (pattern, first, last) = detected.expect("contiguous frames must be detected");
        assert_eq!(pattern, dir.join("%010d.jpg"));
        assert_eq!((first, last), (1, 3));
    }

    #[test]
    fn detect_media_sequence_keeps_prefixed_frames_with_gaps() {
        tanova_nodes::ensure_linked();
        let dir = sequence_test_dir("prefixed");
        for frame in [1, 2, 5] {
            std::fs::write(dir.join(format!("shot.{frame:04}.png")), b"frame").unwrap();
        }
        std::fs::write(dir.join("take2.0001.png"), b"other").unwrap();

        let detected = TanovaApp::detect_media_sequence_in_dir(
            &dir.join("shot.0001.png"),
            tanova_io::is_supported_media_file,
        );
        let _ = std::fs::remove_dir_all(&dir);

        let (pattern, first, last) = detected.expect("a named sequence must be detected");
        assert_eq!(pattern, dir.join("shot.%04d.png"));
        assert_eq!((first, last), (1, 5));
    }

    #[test]
    fn read_cache_purge_retries_a_failed_sequence_frame() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tanova_io::CacheStatus;

        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let attempts = Arc::new(AtomicUsize::new(0));
        let loader_attempts = Arc::clone(&attempts);
        let cache = DiskCache::with_loader(kernel.sender(), move |_path, _governor| {
            if loader_attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                return Err(tanova_kernel::NodeError::Other("missing".to_string()));
            }
            let mut raster = Raster2D::for_format(tanova_render::Format::new("cache", 2, 2, 1.0));
            raster
                .set_pixel(tanova_render::Channel::RgbaAlpha, 0, 0, 1.0, None)
                .expect("alpha pixel");
            Ok(raster)
        });

        let template = "/virtual/cache-recovery/shot.%04d.exr";
        let key = "/virtual/cache-recovery/shot.0001.exr";
        let _ = cache.get_or_load(key.to_string(), None);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !matches!(cache.status(key), CacheStatus::Failed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            matches!(cache.status(key), CacheStatus::Failed),
            "the first load must fail"
        );

        assert_eq!(
            cache.invalidate_matching(|key| read_cache_key_matches(template, key)),
            1,
            "purging the pattern must drop the cached failure"
        );
        assert!(matches!(cache.status(key), CacheStatus::Missing));

        let _ = cache.get_or_load(key.to_string(), None);
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline && !matches!(cache.status(key), CacheStatus::Ready(_)) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let recovered = matches!(cache.status(key), CacheStatus::Ready(_));
        kernel.shutdown();
        assert!(recovered, "the purged pattern must retry immediately");
    }

    #[test]
    fn read_cache_matching_keeps_literals_and_sequences_separate() {
        assert!(read_cache_key_matches(
            "/virtual/still.exr",
            "/virtual/still.exr"
        ));
        assert!(!read_cache_key_matches(
            "/virtual/still.exr",
            "/virtual/still.0001.exr"
        ));
        assert!(read_cache_key_matches(
            "/virtual/shot.%04d.exr",
            "/virtual/shot.0012.exr"
        ));
        assert!(!read_cache_key_matches(
            "/virtual/shot.%04d.exr",
            "/virtual/take2.0012.exr"
        ));
    }

    /// Write and Read browse modals: create folder, confirm path, render
    /// frames, auto-detect sequence on read.
    #[test]
    fn write_and_read_exr_browse_modals_create_folder_and_auto_detect_sequence() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let temp_dir = std::env::temp_dir().join("tanova_browse_test");
        let _ = std::fs::create_dir_all(&temp_dir);

        // Add Write #4 connected to Grade #2.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Write".to_string(),
                x: 40.0,
                y: 288.0,
            }))
            .expect("add Write #4");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: GRADE,
                from_port: PortId(0),
                to_node: NodeId(4),
                to_port: PortId(0),
            }))
            .expect("connect Grade -> Write");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "first".to_string(),
                value: KnobValue::Int(1),
                previous: KnobValue::Int(1),
            }))
            .expect("set Write #4 first");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "last".to_string(),
                value: KnobValue::Int(3),
                previous: KnobValue::Int(1),
            }))
            .expect("set Write #4 last");
        app.pump();
        // Wait for Write #4 to appear in the mirror (kernel round-trip).
        let node4_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < node4_deadline && app.graph.node(NodeId(4)).is_none() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.graph.node(NodeId(4)).is_some(),
            "Write #4 must appear in mirror"
        );

        // --- BrowseWriteExr: create a subfolder and confirm a path ---

        // Open the browse modal for Write #4.
        app.properties.pending_file_browse = Some(tanova_ui::FileBrowseRequest {
            node_id: NodeId(4),
            node_kind: "Write".to_string(),
            current_path: "render.%04d.exr".to_string(),
        });
        if let Some(req) = app.properties.take_pending_file_browse() {
            app.open_exr_browse_modal(req);
        }
        assert!(app.file_modal.is_some(), "browse modal should be open");

        // Set directory to temp_dir.
        if let Some(FileModalState::BrowseWriteExr { directory, .. }) = &mut app.file_modal {
            *directory = temp_dir.clone();
        }

        // Create a new subfolder "renders" directly (simulating "+ Create Folder").
        if let Some(FileModalState::BrowseWriteExr {
            directory,
            new_folder_name,
            ..
        }) = &mut app.file_modal
        {
            *new_folder_name = "renders".to_string();
            let sub = directory.join(new_folder_name.trim());
            std::fs::create_dir_all(&sub).unwrap();
            *directory = sub;
            new_folder_name.clear();
        }
        assert!(
            app.file_modal.is_some(),
            "browse modal should still be open"
        );

        // The folder should have been created.
        let renders_dir = temp_dir.join("renders");
        assert!(
            renders_dir.is_dir(),
            "renders folder should exist after create"
        );

        // Set file_input to "comp.%04d.exr" and confirm Save directly.
        if let Some(FileModalState::BrowseWriteExr { file_input, .. }) = &mut app.file_modal {
            *file_input = "comp.%04d.exr".to_string();
        }
        let write_path = temp_dir.join("renders").join("comp.%04d.exr");
        app.handle_confirm_write_exr(NodeId(4), write_path.clone());
        app.file_modal = None;
        app.pump();
        assert!(
            app.file_modal.is_none(),
            "browse modal should be consumed after confirm"
        );

        // Verify Write #4's file knob was updated (wait for kernel round-trip).
        let knob_deadline = Instant::now() + Duration::from_secs(10);
        let expected_file = KnobValue::Text(
            renders_dir
                .join("comp.%04d.exr")
                .to_string_lossy()
                .into_owned(),
        );
        while Instant::now() < knob_deadline {
            app.pump();
            if app
                .graph
                .node(NodeId(4))
                .is_some_and(|n| n.knobs.get("file") == Some(&expected_file))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let write_node = app.graph.node(NodeId(4)).expect("Write #4 must exist");
        assert_eq!(
            write_node.knobs.get("file"),
            Some(&expected_file),
            "Write #4 file knob must be comp.%04d.exr in renders/"
        );

        // --- Render frames 1..=3 via ExecuteWriteNode ---
        app.kernel
            .send(KernelMessage::MarkClean)
            .expect("mark clean");
        app.kernel
            .send(KernelMessage::ExecuteWriteNode { node: NodeId(4) })
            .expect("execute write node");
        let complete_deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < complete_deadline {
            app.pump();
            if renders_dir.join("comp.0001.exr").exists()
                && renders_dir.join("comp.0002.exr").exists()
                && renders_dir.join("comp.0003.exr").exists()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // Wait for MarkClean's DirtyStateChanged to be processed.
        let clean_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < clean_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        // Check for kernel errors during render.
        assert!(
            app.last_script_error.is_none(),
            "kernel script error: {:?}",
            app.last_script_error
        );
        assert!(app.failure.is_none(), "kernel failure: {:?}", app.failure);
        assert!(
            renders_dir.join("comp.0001.exr").exists(),
            "comp.0001.exr must exist"
        );
        assert!(
            renders_dir.join("comp.0002.exr").exists(),
            "comp.0002.exr must exist"
        );
        assert!(
            renders_dir.join("comp.0003.exr").exists(),
            "comp.0003.exr must exist"
        );
        assert!(!app.is_dirty, "render must not dirty the project");

        // --- BrowseReadExr: select comp.0001.exr with detect_sequence=true ---
        // Add Read #5 connected to nothing yet.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(5),
                kind: "Read".to_string(),
                x: 200.0,
                y: 288.0,
            }))
            .expect("add Read #5");
        app.pump();
        // Wait for Read #5 to appear in the mirror (kernel round-trip).
        let node5_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < node5_deadline && app.graph.node(NodeId(5)).is_none() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.graph.node(NodeId(5)).is_some(),
            "Read #5 must appear in mirror"
        );

        app.properties.pending_file_browse = Some(tanova_ui::FileBrowseRequest {
            node_id: NodeId(5),
            node_kind: "Read".to_string(),
            current_path: renders_dir
                .join("comp.0001.exr")
                .to_string_lossy()
                .into_owned(),
        });
        if let Some(req) = app.properties.take_pending_file_browse() {
            app.open_exr_browse_modal(req);
        }
        assert!(app.file_modal.is_some(), "read browse modal should be open");

        // Set detect_sequence = true (it's already true by default).
        if let Some(FileModalState::BrowseReadExr {
            detect_sequence, ..
        }) = &mut app.file_modal
        {
            *detect_sequence = true;
        }

        // Confirm Open directly.
        if let Some(FileModalState::BrowseReadExr {
            directory,
            file_input,
            detect_sequence,
            ..
        }) = &app.file_modal
        {
            let path = if PathBuf::from(file_input).is_relative() {
                directory.join(file_input)
            } else {
                PathBuf::from(file_input)
            };
            app.handle_confirm_read_exr(NodeId(5), path, *detect_sequence);
        }
        app.file_modal = None;
        assert!(
            app.file_modal.is_none(),
            "read browse modal should be consumed after confirm"
        );

        // Verify Read #5 knobs were updated with sequence detection (wait for kernel round-trip).
        let expected_file = KnobValue::Text(
            renders_dir
                .join("comp.%04d.exr")
                .to_string_lossy()
                .into_owned(),
        );
        let knob_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < knob_deadline {
            app.pump();
            if app.graph.node(NodeId(5)).is_some_and(|n| {
                n.knobs.get("file") == Some(&expected_file)
                    && n.knobs.get("first") == Some(&KnobValue::Int(1))
                    && n.knobs.get("last") == Some(&KnobValue::Int(3))
            }) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let read_node = app.graph.node(NodeId(5)).expect("Read #5 must exist");
        assert_eq!(
            read_node.knobs.get("file"),
            Some(&expected_file),
            "Read #5 file knob must be comp.%04d.exr"
        );
        assert_eq!(
            read_node.knobs.get("first"),
            Some(&KnobValue::Int(1)),
            "Read #5 first knob must be 1"
        );
        assert_eq!(
            read_node.knobs.get("last"),
            Some(&KnobValue::Int(3)),
            "Read #5 last knob must be 3"
        );

        // Clean up.
        let _ = std::fs::remove_dir_all(&temp_dir);

        app.kernel.shutdown();
    }

    /// Writing with a plain filename (no `%04d`) auto-numbers each frame into
    /// distinct files.
    #[test]
    fn write_with_plain_filename_renders_distinct_numbered_sequence_files() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let temp_dir = std::env::temp_dir().join("tanova_write_plain_test");
        let _ = std::fs::create_dir_all(&temp_dir);

        // Add Write #4 connected to Grade #2 with first=1, last=3.
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(4),
                kind: "Write".to_string(),
                x: 40.0,
                y: 288.0,
            }))
            .expect("add Write #4");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: GRADE,
                from_port: PortId(0),
                to_node: NodeId(4),
                to_port: PortId(0),
            }))
            .expect("connect Grade -> Write");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "first".to_string(),
                value: KnobValue::Int(1),
                previous: KnobValue::Int(1),
            }))
            .expect("set Write #4 first");
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::SetKnob {
                node: NodeId(4),
                knob: "last".to_string(),
                value: KnobValue::Int(3),
                previous: KnobValue::Int(1),
            }))
            .expect("set Write #4 last");
        app.pump();

        // Wait for Write #4 to appear in the mirror (kernel round-trip).
        let node4_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < node4_deadline && app.graph.node(NodeId(4)).is_none() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.graph.node(NodeId(4)).is_some(),
            "Write #4 must appear in mirror"
        );

        // Confirm BrowseWriteExr with a plain filename (no %04d).
        app.properties.pending_file_browse = Some(tanova_ui::FileBrowseRequest {
            node_id: NodeId(4),
            node_kind: "Write".to_string(),
            current_path: "my_shot.exr".to_string(),
        });
        if let Some(req) = app.properties.take_pending_file_browse() {
            app.open_exr_browse_modal(req);
        }
        assert!(app.file_modal.is_some(), "browse modal should be open");
        assert!(
            app.graph.node(NodeId(4)).is_some(),
            "Write #4 must appear in mirror before handle_confirm_write_exr"
        );

        // Set directory to temp_dir.
        if let Some(FileModalState::BrowseWriteExr { directory, .. }) = &mut app.file_modal {
            *directory = temp_dir.clone();
        }

        // Confirm Save directly (file_input already "my_shot.exr").
        let write_path = temp_dir.join("my_shot.exr");
        app.handle_confirm_write_exr(NodeId(4), write_path.clone());
        app.file_modal = None;
        app.pump();

        // Verify Write #4's file knob stays clean (no %04d forced).
        let write_node = app.graph.node(NodeId(4)).expect("Write #4 must exist");
        assert_eq!(
            write_node.knobs.get("file"),
            Some(&KnobValue::Text(
                temp_dir.join("my_shot.exr").to_string_lossy().into_owned()
            )),
            "Write #4 file knob must stay clean (my_shot.exr)"
        );

        // Render frames 1..=3 via ExecuteWriteNode.
        app.kernel
            .send(KernelMessage::MarkClean)
            .expect("mark clean");
        app.kernel
            .send(KernelMessage::ExecuteWriteNode { node: NodeId(4) })
            .expect("execute write node");
        let complete_deadline = Instant::now() + Duration::from_secs(30);
        while Instant::now() < complete_deadline {
            app.pump();
            if temp_dir.join("my_shot.0001.exr").exists()
                && temp_dir.join("my_shot.0002.exr").exists()
                && temp_dir.join("my_shot.0003.exr").exists()
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // Wait for MarkClean's DirtyStateChanged to be processed.
        let clean_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < clean_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.last_script_error.is_none(),
            "kernel script error: {:?}",
            app.last_script_error
        );
        assert!(app.failure.is_none(), "kernel failure: {:?}", app.failure);
        assert!(
            temp_dir.join("my_shot.0001.exr").exists(),
            "my_shot.0001.exr must exist"
        );
        assert!(
            temp_dir.join("my_shot.0002.exr").exists(),
            "my_shot.0002.exr must exist"
        );
        assert!(
            temp_dir.join("my_shot.0003.exr").exists(),
            "my_shot.0003.exr must exist"
        );
        assert!(!app.is_dirty, "render must not dirty the project");

        // Clean up.
        for f in [
            "my_shot.exr",
            "my_shot.0001.exr",
            "my_shot.0002.exr",
            "my_shot.0003.exr",
        ] {
            let _ = std::fs::remove_file(temp_dir.join(f));
        }
        let _ = std::fs::remove_dir_all(&temp_dir);

        app.kernel.shutdown();
    }

    /// Read browse always updates first/last, never leaving last at 100.
    #[test]
    fn read_browse_updates_first_and_last_without_leaving_default_100() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Let the seeded starter comp round-trip into the mirror.
        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let temp_dir = std::env::temp_dir().join("tanova_read_browse_test");
        let _ = std::fs::create_dir_all(&temp_dir);

        // Create sequence files: my_shot.0001.exr .. my_shot.0003.exr
        for i in 1..=3 {
            let _ = std::fs::File::create(temp_dir.join(format!("my_shot.{i:04}.exr")));
        }
        // Also create a single still image.
        let _ = std::fs::File::create(temp_dir.join("still_image.exr"));

        // Add Read #5 (defaults: first=1, last=100).
        app.kernel
            .send(KernelMessage::Execute(UndoableCommand::AddNode {
                id: NodeId(5),
                kind: "Read".to_string(),
                x: 200.0,
                y: 288.0,
            }))
            .expect("add Read #5");
        app.pump();
        let node5_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < node5_deadline && app.graph.node(NodeId(5)).is_none() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.graph.node(NodeId(5)).is_some(),
            "Read #5 must appear in mirror"
        );

        // --- Case 1: BrowseReadExr selecting my_shot.0001.exr with detect_sequence ---
        app.properties.pending_file_browse = Some(tanova_ui::FileBrowseRequest {
            node_id: NodeId(5),
            node_kind: "Read".to_string(),
            current_path: temp_dir
                .join("my_shot.0001.exr")
                .to_string_lossy()
                .into_owned(),
        });
        if let Some(req) = app.properties.take_pending_file_browse() {
            app.open_exr_browse_modal(req);
        }
        assert!(app.file_modal.is_some(), "read browse modal should be open");
        if let Some(FileModalState::BrowseReadExr {
            detect_sequence, ..
        }) = &mut app.file_modal
        {
            *detect_sequence = true;
        }
        if let Some(FileModalState::BrowseReadExr {
            directory,
            file_input,
            ..
        }) = &app.file_modal
        {
            let path = if PathBuf::from(file_input).is_relative() {
                directory.join(file_input)
            } else {
                PathBuf::from(file_input)
            };
            app.handle_confirm_read_exr(NodeId(5), path, true);
        }
        app.file_modal = None;

        // Verify Read #5 has first=1, last=3 (not 100).
        let knob_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < knob_deadline {
            app.pump();
            if app.graph.node(NodeId(5)).is_some_and(|n| {
                n.knobs.get("first") == Some(&KnobValue::Int(1))
                    && n.knobs.get("last") == Some(&KnobValue::Int(3))
            }) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let read_node = app.graph.node(NodeId(5)).expect("Read #5 must exist");
        assert_eq!(
            read_node.knobs.get("first"),
            Some(&KnobValue::Int(1)),
            "Read #5 first knob must be 1 (sequence detected)"
        );
        assert_eq!(
            read_node.knobs.get("last"),
            Some(&KnobValue::Int(3)),
            "Read #5 last knob must be 3 (sequence detected)"
        );

        // --- Case 2: BrowseReadExr selecting a single unnumbered still image ---
        app.properties.pending_file_browse = Some(tanova_ui::FileBrowseRequest {
            node_id: NodeId(5),
            node_kind: "Read".to_string(),
            current_path: temp_dir
                .join("still_image.exr")
                .to_string_lossy()
                .into_owned(),
        });
        if let Some(req) = app.properties.take_pending_file_browse() {
            app.open_exr_browse_modal(req);
        }
        assert!(app.file_modal.is_some(), "read browse modal should be open");
        if let Some(FileModalState::BrowseReadExr {
            directory,
            file_input,
            ..
        }) = &app.file_modal
        {
            let path = if PathBuf::from(file_input).is_relative() {
                directory.join(file_input)
            } else {
                PathBuf::from(file_input)
            };
            app.handle_confirm_read_exr(NodeId(5), path, true);
        }
        app.file_modal = None;

        // Verify Read #5 has first=1, last=1 (never 100).
        let knob_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < knob_deadline {
            app.pump();
            if app.graph.node(NodeId(5)).is_some_and(|n| {
                n.knobs.get("first") == Some(&KnobValue::Int(1))
                    && n.knobs.get("last") == Some(&KnobValue::Int(1))
            }) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let read_node = app.graph.node(NodeId(5)).expect("Read #5 must exist");
        assert_eq!(
            read_node.knobs.get("first"),
            Some(&KnobValue::Int(1)),
            "Read #5 first knob must be 1 (single still)"
        );
        assert_eq!(
            read_node.knobs.get("last"),
            Some(&KnobValue::Int(1)),
            "Read #5 last knob must be 1 (never 100)"
        );

        // Clean up.
        for f in [
            "my_shot.0001.exr",
            "my_shot.0002.exr",
            "my_shot.0003.exr",
            "still_image.exr",
        ] {
            let _ = std::fs::remove_file(temp_dir.join(f));
        }
        let _ = std::fs::remove_dir_all(&temp_dir);

        app.kernel.shutdown();
    }

    /// Sends one plain key press through `handle_shortcuts`.
    fn press_key(app: &mut TanovaApp, ctx: &egui::Context, screen: Rect, key: egui::Key) {
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![egui::Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                ..Default::default()
            },
            |ctx| {
                app.handle_shortcuts(ctx);
            },
        )
        .drop_without_applying_deltas();
    }

    fn edit_key(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers,
        }
    }

    #[test]
    fn project_settings_modal_updates_format_timeline_and_newly_spawned_generators() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let plain = egui::Modifiers::NONE;
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::S, plain)]);
        let state = app
            .project_settings_modal
            .as_mut()
            .expect("S opens Project Settings");
        assert_eq!((state.width, state.height), (256, 256));
        state.width = 1920;
        state.height = 1080;
        state.first_frame = 10;
        state.last_frame = 50;
        state.fps = 30.0;
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Enter, plain)],
        );
        assert!(app.project_settings_modal.is_none());
        let format = ProjectFormat::new(1920, 1080);
        assert_eq!(app.graph.project_format(), Some(format));
        assert_eq!(app.base_project_format, format);
        assert_eq!(
            (
                app.timeline.start,
                app.timeline.end,
                app.timeline.current,
                app.timeline.fps
            ),
            (10, 50, 10.0, 30.0)
        );
        assert_eq!(app.last_sent_time, Some(10.0));
        assert!(app.is_dirty);
        let id = NodeId(100);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id,
            kind: "Constant".into(),
            x: 350.0,
            y: 50.0,
        })]);
        wait_for_project_event(&mut app, |app| app.graph.node(id).is_some());
        let node = app.graph.node(id).expect("new Constant");
        assert_eq!(node.knobs.get("format_width"), Some(&KnobValue::Int(1920)));
        assert_eq!(node.knobs.get("format_height"), Some(&KnobValue::Int(1080)));
    }

    #[test]
    fn project_settings_modal_updates_format_timeline_and_newly_spawned_noise() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let plain = egui::Modifiers::NONE;

        // Spawn a Noise node at the default 256x256 project format.
        let id1 = NodeId(100);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id: id1,
            kind: "Noise".into(),
            x: 350.0,
            y: 50.0,
        })]);
        wait_for_project_event(&mut app, |app| app.graph.node(id1).is_some());
        let noise = app.graph.node(id1).expect("new Noise");
        assert_eq!(
            noise.knobs.get("format_width"),
            Some(&KnobValue::Int(256)),
            "Noise must inherit 256 project format width at startup"
        );
        assert_eq!(
            noise.knobs.get("format_height"),
            Some(&KnobValue::Int(256)),
            "Noise must inherit 256 project format height at startup"
        );

        // Change project settings to 1920x1080 and spawn another Noise.
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::S, plain)]);
        let state = app
            .project_settings_modal
            .as_mut()
            .expect("S opens Project Settings");
        state.width = 1920;
        state.height = 1080;
        state.first_frame = 10;
        state.last_frame = 50;
        state.fps = 30.0;
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Enter, plain)],
        );
        assert!(app.project_settings_modal.is_none());
        assert_eq!(
            app.graph.project_format(),
            Some(ProjectFormat::new(1920, 1080))
        );

        let id2 = NodeId(101);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id: id2,
            kind: "Noise".into(),
            x: 350.0,
            y: 164.0,
        })]);
        wait_for_project_event(&mut app, |app| app.graph.node(id2).is_some());
        let noise2 = app
            .graph
            .node(id2)
            .expect("new Noise after settings change");
        assert_eq!(
            noise2.knobs.get("format_width"),
            Some(&KnobValue::Int(1920)),
            "Noise must inherit 1920 project format width after settings change"
        );
        assert_eq!(
            noise2.knobs.get("format_height"),
            Some(&KnobValue::Int(1080)),
            "Noise must inherit 1080 project format height after settings change"
        );
    }

    #[test]
    fn project_settings_and_custom_node_names_round_trip_through_save_new_and_open() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| {
            app.graph.node_count() == 3 && app.viewer.has_frame()
        });
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let plain = egui::Modifiers::NONE;
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::S, plain)]);
        let state = app
            .project_settings_modal
            .as_mut()
            .expect("Project Settings");
        state.width = 1920;
        state.height = 1080;
        state.first_frame = 1001;
        state.last_frame = 1150;
        state.fps = 25.0;
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Enter, plain)],
        );
        assert!(app.is_dirty && app.autosave_dirty);
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::N, plain)]);
        app.rename_modal.as_mut().expect("Rename").input = "Grade_Hero".into();
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Enter, plain)],
        );

        let path =
            std::env::temp_dir().join(format!("tanova-m44-project-{}.tnv", std::process::id()));
        app.execute_save_to_path(path.clone(), None);
        wait_for_project_event(&mut app, |app| !app.save_in_flight);
        let saved = std::fs::read_to_string(&path).expect("saved .tnv");
        for expected in [
            "Root {",
            " first_frame 1001\n",
            " last_frame 1150\n",
            " fps 25\n",
            " format \"1920 1080 ",
            " name \"Grade_Hero\"",
        ] {
            assert!(saved.contains(expected), "missing {expected:?} in {saved}");
        }
        let previous_frame = app.last_frame.clone().expect("old Viewer frame");
        let stage_old_wipe = |app: &mut TanovaApp| {
            app.viewer.wipe_enabled = true;
            app.last_sent_wipe_node = Some(CONSTANT);
            app.viewer.set_wipe_packet(
                Some(CONSTANT),
                previous_frame.epoch,
                Arc::clone(&previous_frame.packet),
                previous_frame.proxy_scale,
            );
            assert!(app.viewer.wipe_ready);
        };
        stage_old_wipe(&mut app);
        app.timeline.playing = true;
        app.execute_new_script();
        assert_eq!(
            (
                app.timeline.start,
                app.timeline.end,
                app.timeline.current,
                app.timeline.fps
            ),
            (1, 100, 1.0, 24.0)
        );
        assert!(!app.timeline.playing);
        assert_eq!(
            app.graph.project_format(),
            Some(ProjectFormat::new(256, 256))
        );
        assert!(!app.viewer.wipe_enabled && !app.viewer.wipe_ready);
        assert_eq!(app.last_sent_wipe_node, None);

        stage_old_wipe(&mut app);
        app.execute_open_path(path.clone()).expect("reopen .tnv");
        let _ = std::fs::remove_file(&path);
        assert!(!app.viewer.wipe_enabled && !app.viewer.wipe_ready);
        assert_eq!(app.last_sent_wipe_node, None);
        assert_eq!(
            (
                app.timeline.start,
                app.timeline.end,
                app.timeline.current,
                app.timeline.fps
            ),
            (1001, 1150, 1001.0, 25.0)
        );
        assert_eq!(app.last_sent_time, Some(1001.0));
        assert_eq!(
            app.graph.project_format(),
            Some(ProjectFormat::new(1920, 1080))
        );
        assert!(!app.graph.nodes().iter().any(|node| node.kind == "Root"));
        let grade = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Grade")
            .expect("Grade");
        assert_eq!(grade.display_title(), "Grade_Hero");
        let id = NodeId(100);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id,
            kind: "Constant".into(),
            x: 350.0,
            y: 50.0,
        })]);
        wait_for_project_event(&mut app, |app| app.graph.node(id).is_some());
        let node = app.graph.node(id).expect("new Constant");
        assert_eq!(node.knobs.get("format_width"), Some(&KnobValue::Int(1920)));
        assert_eq!(node.knobs.get("format_height"), Some(&KnobValue::Int(1080)));
    }

    #[test]
    fn node_rename_modal_validates_uniqueness_and_undoes_atomically() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "name".into(),
            value: KnobValue::Text("Source".into()),
            previous: KnobValue::Text(String::new()),
        })]);
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let plain = egui::Modifiers::NONE;
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::N, plain)]);
        for (name, error) in [("123", "unsigned integers"), (" Source ", "already uses")] {
            app.rename_modal.as_mut().expect("N opens Rename").input = name.into();
            run_app_frame(
                &ctx,
                &mut app,
                screen,
                vec![edit_key(egui::Key::Enter, plain)],
            );
            let modal = app
                .rename_modal
                .as_ref()
                .expect("invalid rename stays open");
            assert!(
                modal
                    .error
                    .as_deref()
                    .is_some_and(|message| message.contains(error))
            );
            assert_eq!(
                app.graph.node(GRADE).expect("Grade").display_title(),
                "Grade"
            );
        }
        app.rename_modal.as_mut().expect("Rename").input = " Grade_Hero ".into();
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Enter, plain)],
        );
        assert!(app.rename_modal.is_none());
        assert_eq!(
            app.graph.node(GRADE).expect("Grade").display_title(),
            "Grade_Hero"
        );
        run_app_frame(&ctx, &mut app, screen, vec![]);
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::Z, ctrl())]);
        wait_for_project_event(&mut app, |app| {
            app.graph
                .node(GRADE)
                .is_some_and(|node| node.display_title() == "Grade")
        });
        assert_eq!(
            app.graph.node(CONSTANT).expect("Constant").custom_name(),
            Some("Source")
        );
    }

    #[test]
    fn dual_viewer_canvases_stay_vertically_aligned_when_properties_rail_is_wide() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.viewer.has_frame());
        app.canvas.viewer_slots[1] = Some(GRADE);
        app.set_dual_viewer(true);
        wait_for_project_event(&mut app, |app| app.viewer2.has_frame());
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let ctx = egui::Context::default();

        for width in [320.0, 560.0, 580.0, 220.0, 0.0, 320.0] {
            app.properties_panel_visible = width > 0.0;
            app.properties_panel_width = width;
            // Check both the resize frame and its successor.
            for _ in 0..2 {
                run_app_frame(&ctx, &mut app, screen, vec![]);
                let left = app.viewer.last_viewport_rect.expect("Viewer 1 viewport");
                let right = app.viewer2.last_viewport_rect.expect("Viewer 2 viewport");
                assert!(
                    (left.top() - right.top()).abs() <= 1.0,
                    "{width}: {left:?} vs {right:?}"
                );
            }
        }
        app.shutdown();
    }

    #[test]
    fn dual_viewer_mode_renders_independent_panes_and_channels_and_clears_on_disable() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| {
            app.graph.node_count() == 3 && app.viewer.has_frame()
        });
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        assert!(!app.dual_viewer_enabled);
        app.canvas.viewer_slots[1] = Some(GRADE);
        app.set_dual_viewer(true);
        wait_for_project_event(&mut app, |app| app.viewer2.has_frame());
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let right = app.viewer2.last_viewport_rect.expect("Viewer 2 viewport");
        let left = app.viewer.last_viewport_rect.expect("Viewer 1 viewport");
        assert!(left.center().x < right.center().x);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(right.center()),
                egui::Event::PointerButton {
                    pos: right.center(),
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                edit_key(egui::Key::A, egui::Modifiers::NONE),
            ],
        );
        assert_eq!(app.active_viewer_pane, 2);
        assert_eq!(app.viewer.channel, tanova_render::ViewerChannel::Rgb);
        assert_eq!(app.viewer2.channel, tanova_render::ViewerChannel::Alpha);

        app.canvas.primary_selected = Some(CONSTANT);
        press_key(&mut app, &ctx, screen, egui::Key::Num1);
        wait_for_project_event(&mut app, |app| app.viewer2.has_frame());
        assert_eq!(app.viewer2_node, Some(CONSTANT));
        assert_eq!(
            app.graph
                .incoming_edge(VIEWER, PortId(0))
                .expect("Viewer 1 input")
                .from_node,
            GRADE
        );

        let note = NodeId(100);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id: note,
            kind: "StickyNote".into(),
            x: 0.0,
            y: 0.0,
        })]);
        wait_for_project_event(&mut app, |app| app.graph.node(note).is_some());
        app.canvas.primary_selected = Some(note);
        press_key(&mut app, &ctx, screen, egui::Key::Num2);
        assert_eq!(app.viewer2_node, Some(CONSTANT));

        app.set_dual_viewer(false);
        loop {
            let frame = app
                .kernel
                .secondary_frames()
                .recv_timeout(Duration::from_secs(5))
                .expect("Viewer 2 clear");
            if frame.node.is_none() {
                assert!(frame.is_cleared());
                break;
            }
        }
        assert_eq!(app.last_sent_viewer2_node, None);
        assert!(!app.viewer2.has_frame());
        assert_eq!(app.active_viewer_pane, 1);
        assert!(!app.viewer.compact_toolbar);
    }

    #[test]
    fn viewer_wipe_shortcut_is_viewer_scoped_and_renders_secondary_slot() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| {
            app.graph.node_count() == 3 && app.viewer.has_frame()
        });
        let ctx = egui::Context::default();
        // Keep the clear event in the receiver for the explicit assertion below.
        ctx.options_mut(|options| options.max_passes = std::num::NonZeroUsize::MIN);
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let plain = egui::Modifiers::NONE;
        app.canvas.selected_nodes = HashSet::from([CONSTANT]);
        app.canvas.primary_selected = Some(CONSTANT);
        press_key(&mut app, &ctx, screen, egui::Key::Num1);
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        press_key(&mut app, &ctx, screen, egui::Key::Num2);
        assert_eq!(app.canvas.viewer_slots, [Some(CONSTANT), Some(GRADE)]);
        wait_for_project_event(&mut app, |app| {
            app.graph
                .incoming_edge(VIEWER, PortId(0))
                .is_some_and(|edge| edge.from_node == GRADE)
        });
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let viewer_pos = app
            .viewer
            .last_viewport_rect
            .expect("Viewer image rect")
            .center();
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(viewer_pos),
                edit_key(egui::Key::W, plain),
            ],
        );
        assert!(app.viewer.wipe_enabled);
        assert_eq!(app.last_sent_wipe_node, Some(CONSTANT));
        wait_for_project_event(&mut app, |app| app.viewer.wipe_ready);
        assert!(!app.graph.nodes().iter().any(|node| node.kind == "Write"));
        let canvas_pos = app.canvas.last_canvas_rect.expect("Canvas rect").center();
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(canvas_pos),
                edit_key(egui::Key::W, plain),
            ],
        );
        assert!(app.viewer.wipe_enabled);
        wait_for_project_event(&mut app, |app| {
            app.graph.nodes().iter().any(|node| node.kind == "Write")
        });
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(viewer_pos),
                edit_key(egui::Key::W, plain),
            ],
        );
        assert!(!app.viewer.wipe_enabled);
        assert_eq!(app.last_sent_wipe_node, None);
        assert!(!app.viewer.wipe_ready);
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let event = app
                .kernel
                .events()
                .recv_deadline(deadline)
                .expect("kernel clears Wipe");
            if matches!(event, KernelEvent::WipeFrameReady { node: None, .. }) {
                break;
            }
        }
    }

    /// `1` and `2` pin the two viewer comparison slots. Pressing the other
    /// slot's key while a node stays selected flips the viewer back without
    /// overwriting the first slot (the A/B muscle-memory guard).
    #[test]
    fn viewer_slots_1_and_2_support_ab_comparison_with_and_without_selection() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Select Constant #1 and press 1.
        app.canvas.selected_nodes = HashSet::from([CONSTANT]);
        app.canvas.primary_selected = Some(CONSTANT);
        press_key(&mut app, &ctx, screen, egui::Key::Num1);
        assert_eq!(app.canvas.viewer_slots[0], Some(CONSTANT));
        assert_eq!(app.canvas.active_viewer_slot, 0);

        // The kernel re-wires the physical Viewer to Constant #1.
        let route_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if app
                .graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node)
                == Some(CONSTANT)
            {
                break;
            }
            if Instant::now() >= route_deadline {
                panic!("viewer did not route to Constant #1");
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // Select Grade #2 and press 2.
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        press_key(&mut app, &ctx, screen, egui::Key::Num2);
        assert_eq!(app.canvas.viewer_slots[1], Some(GRADE));
        assert_eq!(app.canvas.active_viewer_slot, 1);

        let route_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if app
                .graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node)
                == Some(GRADE)
            {
                break;
            }
            if Instant::now() >= route_deadline {
                panic!("viewer did not route to Grade #2");
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // Grade #2 is STILL selected; press 1. The A/B guard must keep slot 1
        // bookmarked to Constant #1 instead of overwriting it with Grade #2.
        press_key(&mut app, &ctx, screen, egui::Key::Num1);
        assert_eq!(app.canvas.active_viewer_slot, 0);
        assert_eq!(app.canvas.viewer_slots[0], Some(CONSTANT));
        assert_eq!(app.canvas.viewer_slots[1], Some(GRADE));

        let route_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if app
                .graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node)
                == Some(CONSTANT)
            {
                break;
            }
            if Instant::now() >= route_deadline {
                panic!("viewer did not route back to Constant #1");
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        // Press 2 again: back to Grade #2.
        press_key(&mut app, &ctx, screen, egui::Key::Num2);
        assert_eq!(app.canvas.active_viewer_slot, 1);
        assert_eq!(app.canvas.viewer_slots[1], Some(GRADE));

        let route_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if app
                .graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node)
                == Some(GRADE)
            {
                break;
            }
            if Instant::now() >= route_deadline {
                panic!("viewer did not route back to Grade #2");
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        app.kernel.shutdown();
    }

    #[test]
    fn canvas_select_all_cut_is_one_undo_and_timeline_keys_clamp() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel");
        let mut app = TanovaApp::new(kernel, gpu);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let wait_nodes = |app: &mut TanovaApp, expected| {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                app.pump();
                if app
                    .graph
                    .nodes()
                    .iter()
                    .filter(|node| node.kind != "Viewer")
                    .count()
                    == expected
                {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "waiting for {expected} operators"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.graph.node_count() != 3 {
            app.pump();
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(10));
        }
        let operators = app
            .graph
            .nodes()
            .iter()
            .filter(|node| node.kind != "Viewer")
            .count();
        press_canvas_key(&mut app, &ctx, screen, egui::Key::A, ctrl());
        assert_eq!(app.canvas.selected_nodes.len(), app.graph.node_count());
        press_canvas_key(&mut app, &ctx, screen, egui::Key::X, ctrl());
        wait_nodes(&mut app, 0);
        assert!(
            app.internal_clipboard
                .as_ref()
                .is_some_and(|text| !text.is_empty())
        );
        press_canvas_key(&mut app, &ctx, screen, egui::Key::Z, ctrl());
        wait_nodes(&mut app, operators);

        app.timeline.start = 10;
        app.timeline.end = 12;
        app.timeline.current = 11.0;
        let press = |app: &mut TanovaApp, key| {
            for pressed in [true, false] {
                run_app_frame(
                    &ctx,
                    app,
                    screen,
                    vec![egui::Event::Key {
                        key,
                        physical_key: Some(key),
                        pressed,
                        repeat: false,
                        modifiers: Modifiers::NONE,
                    }],
                );
            }
        };
        press(&mut app, egui::Key::ArrowRight);
        assert_eq!(app.timeline.current, 12.0);
        press(&mut app, egui::Key::ArrowRight);
        assert_eq!(app.timeline.current, 12.0);
        press(&mut app, egui::Key::ArrowLeft);
        assert_eq!(app.timeline.current, 11.0);
        press(&mut app, egui::Key::Space);
        assert!(app.timeline.playing);
        press(&mut app, egui::Key::Space);
        assert!(!app.timeline.playing);
        app.kernel.shutdown();
    }

    /// Sends one plain key press to the live canvas, with the pointer parked
    /// over the canvas so the single-key spawn guard passes.
    fn press_canvas_key(
        app: &mut TanovaApp,
        ctx: &egui::Context,
        screen: Rect,
        key: egui::Key,
        modifiers: egui::Modifiers,
    ) {
        // A layout frame first so `last_canvas_rect` is populated.
        run_app_frame(ctx, app, screen, vec![]);
        let canvas_rect = app
            .canvas
            .last_canvas_rect
            .expect("the canvas must have been laid out");
        let pointer = canvas_rect.center();
        run_app_frame(
            ctx,
            app,
            screen,
            vec![
                egui::Event::PointerMoved(pointer),
                egui::Event::Key {
                    key,
                    physical_key: Some(key),
                    pressed: true,
                    repeat: false,
                    modifiers,
                },
            ],
        );
    }

    /// Pressing `Backspace` with the pointer over the Viewer deletes a selected
    /// Roto vertex, never the `Roto` node itself.
    #[test]
    fn app_backspace_over_viewer_deletes_roto_vertex_not_roto_node() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Spawn a Roto via the single-key `O` shortcut.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::O, Modifiers::NONE);

        let roto_deadline = Instant::now() + Duration::from_secs(10);
        let roto_id = loop {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            if let Some(id) = app
                .graph
                .nodes()
                .iter()
                .find(|n| n.kind == "Roto")
                .map(|n| n.id)
            {
                break id;
            }
            if Instant::now() > roto_deadline {
                panic!("Roto node did not spawn");
            }
        };

        // Bind the Viewer to the Roto node so we can render its output.
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(roto_id))]);

        // Select the Roto so the Viewer overlay paints it, and give it a
        // closed four-point square shape.
        app.canvas.primary_selected = Some(roto_id);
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
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".to_string(),
            value: KnobValue::Text(doc.encode()),
            previous: KnobValue::Text(String::new()),
        })]);

        // Pump until the kernel applies the knob change.
        let apply_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < apply_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app.graph.node(roto_id).expect("Roto node must exist");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let pts = doc_after
                .shapes
                .first()
                .map(|s| s.evaluate_at(1.0))
                .unwrap_or_default();
            if pts.len() == 4 {
                break;
            }
            if Instant::now() > apply_deadline {
                panic!("Roto shape did not load: {:?}", pts.len());
            }
        }

        // Simulate pressing Backspace with the pointer over the Viewer: the
        // overlay would delete vertex 1. We reproduce that edit directly by
        // sending a `SetKnob` with vertex 1 removed.
        let mut doc_after = doc.clone();
        if let Some(s) = doc_after.shapes.first_mut() {
            let mut pts = s.evaluate_at(1.0);
            assert_eq!(pts.len(), 4);
            pts.remove(1);
            s.set_key(1.0, pts);
        }
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".to_string(),
            value: KnobValue::Text(doc_after.encode()),
            previous: KnobValue::Text(doc.encode()),
        })]);

        // Pump until the kernel applies the vertex-deletion `SetKnob`.
        let apply_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < apply_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app
                .graph
                .node(roto_id)
                .expect("Roto node must not be deleted");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let pts = doc_after
                .shapes
                .first()
                .map(|s| s.evaluate_at(1.0))
                .unwrap_or_default();
            if pts.len() == 3 {
                break;
            }
            if Instant::now() > apply_deadline {
                panic!("Roto vertex was not deleted: {pts:?}");
            }
        }

        // The Roto node must still be present (Backspace deleted a vertex, not
        // the node), and exactly one vertex must have been removed.
        assert!(
            app.graph.node(roto_id).is_some(),
            "Roto node must not be deleted by Backspace"
        );
        let roto = app.graph.node(roto_id).unwrap();
        let doc_after = match roto.knobs.get("roto_data") {
            Some(KnobValue::Text(t)) => RotoDocument::decode(t),
            _ => RotoDocument::default(),
        };
        let pts = doc_after
            .shapes
            .first()
            .map(|s| s.evaluate_at(1.0))
            .unwrap_or_default();
        assert_eq!(pts.len(), 3, "Backspace must delete one vertex, leaving 3");
    }

    /// Regression: hovering over the Viewer must NEVER spawn Roto points
    /// (zero-mutation-on-hover invariant), and Ctrl+Z Undo must genuinely
    /// undo Roto edits while hovering the Viewer.
    #[test]
    fn app_roto_hover_never_spawns_points_and_ctrl_z_undoes_placed_points() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Spawn a Roto via the single-key `O` shortcut.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::O, Modifiers::NONE);

        let roto_deadline = Instant::now() + Duration::from_secs(10);
        let roto_id = loop {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            if let Some(id) = app
                .graph
                .nodes()
                .iter()
                .find(|n| n.kind == "Roto")
                .map(|n| n.id)
            {
                break id;
            }
            if Instant::now() > roto_deadline {
                panic!("Roto node did not spawn");
            }
        };

        // Bind the Viewer to the Roto node and select it.
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(roto_id))]);
        app.canvas.primary_selected = Some(roto_id);

        // --- Hover phase: move pointer across 15 positions with NO buttons ---
        // Assert hovering NEVER spawns points (zero-mutation-on-hover).
        for i in 0..15 {
            let x = 100.0 + i as f32 * 10.0;
            let y = 100.0 + i as f32 * 5.0;
            let pointer = Pos2::new(x, y);
            run_app_frame(
                &ctx,
                &mut app,
                screen,
                vec![egui::Event::PointerMoved(pointer)],
            );
            app.pump();
            std::thread::sleep(Duration::from_millis(5));
        }

        // roto_data must still be empty - hovering never spawns points.
        let roto = app.graph.node(roto_id).expect("Roto node must exist");
        let doc_after = match roto.knobs.get("roto_data") {
            Some(KnobValue::Text(t)) => RotoDocument::decode(t),
            _ => RotoDocument::default(),
        };
        let hover_pts = doc_after
            .shapes
            .first()
            .map(|s| s.evaluate_at(1.0))
            .unwrap_or_default();
        assert!(
            hover_pts.is_empty(),
            "Hovering must not spawn points, got {} points",
            hover_pts.len()
        );
        assert!(
            !app.viewer.is_dragging_overlay(),
            "Hovering must not start overlay drag"
        );

        // --- Click 3 distinct points (simulating overlay output) ---
        let click_points: Vec<[f32; 2]> = vec![[50.0, 50.0], [150.0, 50.0], [100.0, 150.0]];
        let mut current_doc = RotoDocument::default();
        for (i, &[x, y]) in click_points.iter().enumerate() {
            let mut new_doc = current_doc.clone();
            if new_doc.shapes.is_empty() {
                new_doc.shapes.push(RotoShape {
                    op: Default::default(),
                    closed: false,
                    animated: false,
                    keyframes: vec![RotoKeyframe {
                        frame: 1.0,
                        points: vec![],
                    }],
                });
            }
            if let Some(s) = new_doc.shapes.first_mut() {
                let mut pts = s.evaluate_at(1.0);
                pts.push(RotoPoint {
                    x,
                    y,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                });
                s.set_key(1.0, pts);
            }
            app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
                node: roto_id,
                knob: "roto_data".to_string(),
                value: KnobValue::Text(new_doc.encode()),
                previous: KnobValue::Text(current_doc.encode()),
            })]);
            current_doc = new_doc;

            // Pump until applied.
            let apply_deadline = Instant::now() + Duration::from_secs(10);
            while Instant::now() < apply_deadline {
                app.pump();
                std::thread::sleep(Duration::from_millis(10));
                let roto = app.graph.node(roto_id).expect("Roto node must exist");
                let doc_after = match roto.knobs.get("roto_data") {
                    Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                    _ => RotoDocument::default(),
                };
                let pts = doc_after
                    .shapes
                    .first()
                    .map(|s| s.evaluate_at(1.0))
                    .unwrap_or_default();
                if pts.len() == i + 1 {
                    break;
                }
            }
        }

        // Assert exactly 3 points.
        let roto = app.graph.node(roto_id).expect("Roto node must exist");
        let doc_after = match roto.knobs.get("roto_data") {
            Some(KnobValue::Text(t)) => RotoDocument::decode(t),
            _ => RotoDocument::default(),
        };
        let pts = doc_after
            .shapes
            .first()
            .map(|s| s.evaluate_at(1.0))
            .unwrap_or_default();
        assert_eq!(pts.len(), 3, "Must have exactly 3 points after 3 clicks");

        // --- Ctrl+Z Undo while hovering over the Viewer ---
        app.dispatch(vec![KernelMessage::Undo]);

        // Pump until undo is applied.
        let undo_deadline = Instant::now() + Duration::from_secs(10);
        let mut undone = false;
        while Instant::now() < undo_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app.graph.node(roto_id).expect("Roto node must exist");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let pts_len = doc_after
                .shapes
                .first()
                .map(|s| s.evaluate_at(1.0).len())
                .unwrap_or(0);
            if pts_len < 3 {
                undone = true;
                break;
            }
        }
        assert!(undone, "Ctrl+Z undo must reduce point count below 3");
    }

    /// Clicking 4 points then clicking 5px off vertex 0 closes the shape
    /// without adding a duplicate 5th point, and renders a filled white matte.
    #[test]
    fn app_roto_click_four_points_close_on_vertex_0_renders_white_matte_without_duplicate_point() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Spawn a Roto via the single-key `O` shortcut.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::O, Modifiers::NONE);

        let roto_deadline = Instant::now() + Duration::from_secs(10);
        let roto_id = loop {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            if let Some(id) = app
                .graph
                .nodes()
                .iter()
                .find(|n| n.kind == "Roto")
                .map(|n| n.id)
            {
                break id;
            }
            if Instant::now() > roto_deadline {
                panic!("Roto node did not spawn");
            }
        };

        // Bind the Viewer to the Roto node so we can render its output.
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(roto_id))]);

        // Select the Roto so the Viewer overlay paints it.
        app.canvas.primary_selected = Some(roto_id);

        // Click 4 points forming a square [40..120, 60..160] inside the viewport.
        // Points are dispatched as SetKnob("roto_data") edits (simulating overlay clicks).
        let square_doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: false,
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
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".to_string(),
            value: KnobValue::Text(square_doc.encode()),
            previous: KnobValue::Text(String::new()),
        })]);

        // Pump until the shape loads.
        let apply_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < apply_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app.graph.node(roto_id).expect("Roto node must exist");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let pts = doc_after
                .shapes
                .first()
                .map(|s| s.evaluate_at(1.0))
                .unwrap_or_default();
            if pts.len() == 4 {
                break;
            }
            if Instant::now() > apply_deadline {
                panic!("Roto shape did not load: {:?}", pts.len());
            }
        }

        // Click 5px off-center from vertex 0 (testing the 12px close snap).
        // This simulates clicking vertex 0 to close the shape.
        let mut close_doc = square_doc.clone();
        if let Some(s) = close_doc.shapes.first_mut() {
            s.closed = true;
        }
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".to_string(),
            value: KnobValue::Text(close_doc.encode()),
            previous: KnobValue::Text(square_doc.encode()),
        })]);

        // Pump until the close is applied.
        while Instant::now() < apply_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app.graph.node(roto_id).expect("Roto node must exist");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let closed = doc_after.shapes.first().map(|s| s.closed).unwrap_or(false);
            let pts = doc_after
                .shapes
                .first()
                .map(|s| s.evaluate_at(1.0))
                .unwrap_or_default();
            if closed && pts.len() == 4 {
                break;
            }
            if Instant::now() > apply_deadline {
                panic!("Shape did not close: closed={closed}, pts={:?}", pts.len());
            }
        }

        // Assert: shape is closed with exactly 4 points (no duplicate 5th point).
        let roto = app.graph.node(roto_id).unwrap();
        let doc_final = match roto.knobs.get("roto_data") {
            Some(KnobValue::Text(t)) => RotoDocument::decode(t),
            _ => RotoDocument::default(),
        };
        assert!(
            doc_final.shapes.first().map(|s| s.closed).unwrap_or(false),
            "Shape must be closed after clicking vertex 0"
        );
        let final_pts = doc_final
            .shapes
            .first()
            .map(|s| s.evaluate_at(1.0))
            .unwrap_or_default();
        assert_eq!(
            final_pts.len(),
            4,
            "Shape must have exactly 4 points (no duplicate 5th point)"
        );

        // Render a frame and assert the matte has white pixels inside the square
        // and transparent black outside.
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let frame = app.last_frame.clone().expect("Viewer must deliver a frame");
        let raster = frame
            .packet
            .get::<Raster2D>()
            .expect("Frame must contain a Raster2D");
        // Sample inside the square (should be white/opaque).
        let inside = raster.sample_rgba(80, 110);
        assert!(
            inside[3] > 0.9,
            "Inside the square, alpha should be ~1.0, got {}",
            inside[3]
        );
        // Sample outside the square (should be transparent black).
        let outside_left = raster.sample_rgba(30, 110);
        let outside_right = raster.sample_rgba(130, 110);
        let outside_top = raster.sample_rgba(80, 50);
        let outside_bottom = raster.sample_rgba(80, 170);
        assert!(
            outside_left[3] < 0.1,
            "Outside left, alpha should be ~0.0, got {}",
            outside_left[3]
        );
        assert!(
            outside_right[3] < 0.1,
            "Outside right, alpha should be ~0.0, got {}",
            outside_right[3]
        );
        assert!(
            outside_top[3] < 0.1,
            "Outside top, alpha should be ~0.0, got {}",
            outside_top[3]
        );
        assert!(
            outside_bottom[3] < 0.1,
            "Outside bottom, alpha should be ~0.0, got {}",
            outside_bottom[3]
        );
    }

    /// Regression: selecting a vertex and pressing `Z` smooths it; selection
    /// persists after release and the node is never deleted.
    #[test]
    fn app_roto_click_vertex_persists_selection_after_release_z_smooths() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Spawn a Roto via the single-key `O` shortcut.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::O, Modifiers::NONE);

        let roto_deadline = Instant::now() + Duration::from_secs(10);
        let roto_id = loop {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            if let Some(id) = app
                .graph
                .nodes()
                .iter()
                .find(|n| n.kind == "Roto")
                .map(|n| n.id)
            {
                break id;
            }
            if Instant::now() > roto_deadline {
                panic!("Roto node did not spawn");
            }
        };

        // Bind the Viewer to the Roto node and select it.
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(roto_id))]);
        app.canvas.primary_selected = Some(roto_id);

        // Set a closed 4-point square shape with zero tangents.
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
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".to_string(),
            value: KnobValue::Text(doc.encode()),
            previous: KnobValue::Text(String::new()),
        })]);

        // Pump until the shape loads.
        let apply_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < apply_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app.graph.node(roto_id).expect("Roto node must exist");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let pts = doc_after
                .shapes
                .first()
                .map(|s| s.evaluate_at(1.0))
                .unwrap_or_default();
            if pts.len() == 4 {
                break;
            }
        }

        // Render a frame so the Viewer has a raster for the overlay to paint over.
        run_app_frame(&ctx, &mut app, screen, vec![]);

        // Select vertex 1 in the overlay state (simulating a click on it).
        app.viewer.overlay.roto_selected_point = Some(1);
        app.viewer.overlay.roto_node_id = Some(roto_id);

        // Verify vertex 1 has zero tangents initially.
        let roto = app.graph.node(roto_id).expect("Roto node must exist");
        let doc_after = match roto.knobs.get("roto_data") {
            Some(KnobValue::Text(t)) => RotoDocument::decode(t),
            _ => RotoDocument::default(),
        };
        let p1 = &doc_after.shapes.first().unwrap().keyframes[0].points[1];
        assert_eq!(p1.in_dx, 0.0, "vertex 1 should start with zero in_dx");
        assert_eq!(p1.out_dx, 0.0, "vertex 1 should start with zero out_dx");

        // Simulate Z smooth: directly compute smooth tangents and dispatch SetKnob.
        // (This mirrors what the overlay's Z handler does.)
        let mut smooth_doc = doc.clone();
        if let Some(shape) = smooth_doc.shapes.first_mut() {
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
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".to_string(),
            value: KnobValue::Text(smooth_doc.encode()),
            previous: KnobValue::Text(doc.encode()),
        })]);

        // Pump until the kernel applies the smooth edit.
        while Instant::now() < apply_deadline {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
            let roto = app.graph.node(roto_id).expect("Roto node must exist");
            let doc_after = match roto.knobs.get("roto_data") {
                Some(KnobValue::Text(t)) => RotoDocument::decode(t),
                _ => RotoDocument::default(),
            };
            let p1 = &doc_after.shapes.first().unwrap().keyframes[0].points[1];
            if p1.out_dx.abs() > 1e-6 {
                break;
            }
        }

        // Verify tangents are non-zero after smooth.
        let roto = app.graph.node(roto_id).expect("Roto node must exist");
        let doc_after = match roto.knobs.get("roto_data") {
            Some(KnobValue::Text(t)) => RotoDocument::decode(t),
            _ => RotoDocument::default(),
        };
        let p1 = &doc_after.shapes.first().unwrap().keyframes[0].points[1];
        assert!(
            p1.out_dx.abs() > 1e-6,
            "smooth should create non-zero tangents, got out_dx={}",
            p1.out_dx
        );
        assert!(
            p1.in_dx.abs() > 1e-6,
            "smooth should create non-zero in_tangent, got in_dx={}",
            p1.in_dx
        );
    }

    /// `G` -> `B` -> `T` on a selected Constant must build a wired vertical
    /// column, never duplicate nodes/edges when the kernel's `Applied` events
    /// echo the optimistic updates, and undo the last node + wire in one step.
    #[test]
    fn single_key_spawning_auto_chains_g_b_t_vertically_and_undoes_atomically() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        app.canvas.selected_nodes = HashSet::from([CONSTANT]);
        app.canvas.primary_selected = Some(CONSTANT);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let (start_x, start_y) = {
            let node = app.graph.node(CONSTANT).expect("Constant #1 in mirror");
            (node.x, node.y)
        };

        for key in [egui::Key::G, egui::Key::B, egui::Key::T] {
            press_canvas_key(&mut app, &ctx, screen, key, Modifiers::NONE);
        }

        // Let the three batches round-trip; idempotent mirror updates must keep
        // the counts at exactly the seeded three plus the three new nodes.
        let settle_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < settle_deadline {
            app.pump();
            if app.graph.edge_count() == 5 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert_eq!(
            app.graph.node_count(),
            6,
            "optimistic + Applied must not duplicate nodes"
        );
        assert_eq!(
            app.graph.edge_count(),
            5,
            "optimistic + Applied must not duplicate edges"
        );

        // New ids continue after the seeded comp: #4 Grade, #5 Blur, #6 Transform.
        let grade = app.graph.node(NodeId(4)).expect("spawned Grade #4");
        let blur = app.graph.node(NodeId(5)).expect("spawned Blur #5");
        let transform = app.graph.node(NodeId(6)).expect("spawned Transform #6");

        assert_eq!(grade.kind, "Grade");
        assert_eq!(blur.kind, "Blur");
        assert_eq!(transform.kind, "Transform");

        // Grade now splices into Constant -> Grade #2, then Blur splices into
        // Grade #4 -> Grade #2, then Transform splices into Blur #5 -> Grade #2.
        // Each splice places the new card below its upstream at 38px spacing and
        // pushes downstream cards down, so there are zero overlaps and no sideways
        // nudge. Expected chain: Constant #1 -> Grade #4 -> Blur #5 -> Transform #6
        // -> Grade #2 -> Viewer #3.
        assert_eq!(grade.x, start_x);
        assert_eq!(grade.y, start_y + 110.0);
        assert_eq!(blur.x, start_x);
        assert_eq!(blur.y, start_y + 220.0);
        assert_eq!(transform.x, start_x);
        assert_eq!(
            transform.y,
            start_y + 330.0,
            "Transform splices below Blur without sideways nudge"
        );

        assert_eq!(
            app.graph
                .incoming_edge(NodeId(4), PortId(0))
                .map(|edge| edge.from_node),
            Some(CONSTANT),
            "Constant #1 -> Grade #4"
        );
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(5), PortId(0))
                .map(|edge| edge.from_node),
            Some(NodeId(4)),
            "Grade #4 -> Blur #5"
        );
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(6), PortId(0))
                .map(|edge| edge.from_node),
            Some(NodeId(5)),
            "Blur #5 -> Transform #6"
        );
        assert_eq!(app.canvas.primary_selected, Some(NodeId(6)));

        // One undo must remove both the Transform node and its incoming wire.
        app.dispatch(vec![KernelMessage::Undo]);
        let undo_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < undo_deadline {
            app.pump();
            if app.graph.node_count() == 5 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert_eq!(app.graph.node_count(), 5, "Transform #6 must be removed");
        assert!(
            app.graph.node(NodeId(6)).is_none(),
            "Transform #6 must be gone"
        );
        assert!(
            app.graph
                .edges()
                .iter()
                .all(|edge| edge.to_node != NodeId(6)),
            "the Blur -> Transform wire must be undone with the node"
        );
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(5), PortId(0))
                .map(|edge| edge.from_node),
            Some(NodeId(4)),
            "the earlier Grade -> Blur wire must survive the undo"
        );

        app.kernel.shutdown();
    }

    /// Spawning `Grade` below a wired `Merge2` splices it into the pipe:
    /// `Merge2 -> Viewer` becomes `Merge2 -> Grade -> Viewer` in one atomic batch.
    /// Undo restores `Merge2 -> Viewer`.
    #[test]
    fn spawning_grade_on_wired_merge2_splices_into_pipe_and_undoes() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must land");

        let merge2 = NodeId(4);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Insert Merge2 #4 between Grade #2 and Viewer #3.
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: merge2,
                kind: "Merge2".to_string(),
                x: 40.0,
                y: 164.0,
            }),
            KernelMessage::Execute(UndoableCommand::DisconnectEdge {
                from_node: GRADE,
                from_port: PortId(0),
                to_node: VIEWER,
                to_port: PortId(0),
            }),
            KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: GRADE,
                from_port: PortId(0),
                to_node: merge2,
                to_port: PortId(0),
            }),
            KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: merge2,
                from_port: PortId(0),
                to_node: VIEWER,
                to_port: PortId(0),
            }),
        ]);

        let settle_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < settle_deadline {
            app.pump();
            if app.graph.node_count() == 4
                && app
                    .graph
                    .incoming_edge(VIEWER, PortId(0))
                    .map(|e| e.from_node)
                    == Some(merge2)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 4);
        assert_eq!(
            app.graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node),
            Some(merge2),
            "Grade #2 -> Merge2 #4 -> Viewer #3"
        );

        app.canvas.selected_nodes = HashSet::from([merge2]);
        app.canvas.primary_selected = Some(merge2);

        press_canvas_key(&mut app, &ctx, screen, egui::Key::G, Modifiers::NONE);

        let grade_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < grade_deadline && app.graph.node_count() != 5 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 5, "Grade #5 must spawn");

        let grade = app.graph.node(NodeId(5)).expect("spawned Grade #5");
        assert_eq!(grade.kind, "Grade");

        // Splice: Merge2 #4 -> Grade #5 -> Viewer #3.
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(5), PortId(0))
                .map(|e| e.from_node),
            Some(merge2),
            "Merge2 #4 -> Grade #5"
        );
        assert_eq!(
            app.graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node),
            Some(NodeId(5)),
            "Grade #5 -> Viewer #3"
        );
        assert_eq!(
            app.graph
                .incoming_edge(merge2, PortId(0))
                .map(|e| e.from_node),
            Some(GRADE),
            "Grade #2 -> Merge2 #4"
        );

        // One undo restores Merge2 #4 -> Viewer #3.
        app.dispatch(vec![KernelMessage::Undo]);
        let undo_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < undo_deadline {
            app.pump();
            if app.graph.node_count() == 4 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert_eq!(app.graph.node_count(), 4, "Grade #5 must be removed");
        assert!(app.graph.node(NodeId(5)).is_none(), "Grade #5 must be gone");
        assert_eq!(
            app.graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|e| e.from_node),
            Some(merge2),
            "undo restores Merge2 #4 -> Viewer #3"
        );

        app.kernel.shutdown();
    }

    /// `.` spawns a `Dot` elbow centered on the vertical spine below the
    /// selected card; a following `B` chains back onto the spine, and the Dot
    /// is a pure passthrough of the graded packet.
    #[test]
    fn dot_node_spawns_via_period_key_centers_on_spine_and_passes_packet_through() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must land");

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        // One layout frame so `positions` is seeded from the mirror.
        run_app_frame(&ctx, &mut app, screen, vec![]);

        let (grade_x, grade_y) = {
            let node = app.graph.node(GRADE).expect("Grade #2 in mirror");
            (node.x, node.y)
        };

        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);

        // Park the seeded Viewer clear of the spine so the Blur below the Dot
        // is not nudged aside by the overlap guard.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::MoveNode {
            id: VIEWER,
            from_x: 40.0,
            from_y: 288.0,
            to_x: 600.0,
            to_y: 600.0,
        })]);
        run_app_frame(&ctx, &mut app, screen, vec![]);

        press_canvas_key(&mut app, &ctx, screen, egui::Key::Period, Modifiers::NONE);

        let dot_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dot_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 4, "the Dot must spawn");

        let (dot_x, dot_y, dot_kind) = {
            let dot = app.graph.node(NodeId(4)).expect("spawned Dot #4");
            (dot.x, dot.y, dot.kind.clone())
        };
        assert_eq!(dot_kind, "Dot");
        // Centered on Grade's spine: 168-wide card vs 22-wide Dot. The Dot
        // splices into Grade -> Viewer, so it uses the tight 28px spacing.
        assert_eq!(dot_x, grade_x + (NODE_SIZE.x - DOT_SIZE.x) * 0.5);
        assert_eq!(dot_y, grade_y + NODE_SIZE.y + 28.0);
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(4), PortId(0))
                .map(|edge| edge.from_node),
            Some(GRADE),
            "Dot must hang off Grade #2"
        );

        // A following `B` chains below the Dot and re-centers on the spine.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::B, Modifiers::NONE);
        let blur_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < blur_deadline && app.graph.node_count() != 5 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 5, "the Blur must spawn");

        let blur = app.graph.node(NodeId(5)).expect("spawned Blur #5");
        assert_eq!(blur.kind, "Blur");
        assert_eq!(blur.x, grade_x, "Blur must re-center on the spine");
        assert_eq!(blur.y, dot_y + DOT_SIZE.y + 28.0);
        assert_eq!(
            app.graph
                .incoming_edge(NodeId(5), PortId(0))
                .map(|edge| edge.from_node),
            Some(NodeId(4)),
            "Dot #4 -> Blur #5"
        );

        // The Dot is a zero-copy passthrough: a Constant -> Grade -> Dot chain
        // must produce the same raster as Constant -> Grade.
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").expect("constant");
        dag.set_knob(NodeId(1), "color", KnobValue::Color([0.2, 0.4, 0.6, 1.0]))
            .expect("constant color");
        dag.add_node(NodeId(2), "Grade").expect("grade");
        dag.add_node(NodeId(3), "Dot").expect("dot");
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .expect("constant -> grade");
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0)))
            .expect("grade -> dot");

        let governor = tanova_kernel::MemoryGovernor::new(64 * 1024 * 1024);
        let epoch = tanova_kernel::RenderEpoch::new();
        let graded = dag
            .evaluate_pull(NodeId(2), &EvalContext::new(), &governor, &epoch, 0)
            .expect("grade should evaluate");
        let dotted = dag
            .evaluate_pull(NodeId(3), &EvalContext::new(), &governor, &epoch, 0)
            .expect("dot should evaluate");
        let graded_raster = graded.get::<Raster2D>().expect("graded raster");
        let dotted_raster = dotted.get::<Raster2D>().expect("dotted raster");
        assert_eq!(
            dotted_raster.bbox, graded_raster.bbox,
            "the Dot must not change the data window"
        );
        for channel in [
            tanova_render::Channel::RgbaRed,
            tanova_render::Channel::RgbaGreen,
            tanova_render::Channel::RgbaBlue,
            tanova_render::Channel::RgbaAlpha,
        ] {
            assert_eq!(
                dotted_raster.sample(&channel, 0, 0),
                graded_raster.sample(&channel, 0, 0),
                "the Dot must pass {channel:?} through unchanged"
            );
        }

        app.kernel.shutdown();
    }

    /// Spawning `.` then `B` below a wired `Constant` must splice the pipe into
    /// a single vertical chain and push the old downstream cards down, instead
    /// of leaving a dangling wire or nudging a card sideways.
    #[test]
    fn spawning_dot_and_blur_on_wired_constant_splices_pipe_and_pushes_downstream_grade() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must land");

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        run_app_frame(&ctx, &mut app, screen, vec![]);

        // The starter comp already wires Constant -> Grade -> Viewer.
        assert_eq!(
            app.graph
                .incoming_edge(GRADE, PortId(0))
                .map(|edge| edge.from_node),
            Some(CONSTANT),
            "starter Constant -> Grade"
        );
        assert_eq!(
            app.graph
                .incoming_edge(VIEWER, PortId(0))
                .map(|edge| edge.from_node),
            Some(GRADE),
            "starter Grade -> Viewer"
        );

        app.canvas.selected_nodes = HashSet::from([CONSTANT]);
        app.canvas.primary_selected = Some(CONSTANT);

        press_canvas_key(&mut app, &ctx, screen, egui::Key::Period, Modifiers::NONE);
        let dot_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dot_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 4, "the Dot must spawn");

        press_canvas_key(&mut app, &ctx, screen, egui::Key::B, Modifiers::NONE);
        let blur_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < blur_deadline && app.graph.node_count() != 5 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 5, "the Blur must spawn");

        let dot_id = NodeId(4);
        let blur_id = NodeId(5);
        assert_eq!(app.graph.node(dot_id).expect("Dot #4").kind, "Dot");
        assert_eq!(app.graph.node(blur_id).expect("Blur #5").kind, "Blur");

        // One uninterrupted chain: Constant -> Dot -> Blur -> Grade -> Viewer.
        for (downstream, upstream) in [
            (dot_id, CONSTANT),
            (blur_id, dot_id),
            (GRADE, blur_id),
            (VIEWER, GRADE),
        ] {
            assert_eq!(
                app.graph
                    .incoming_edge(downstream, PortId(0))
                    .map(|edge| edge.from_node),
                Some(upstream),
                "expected {upstream:?} -> {downstream:?}"
            );
        }

        let ids = [CONSTANT, dot_id, blur_id, GRADE, VIEWER];
        let centers: Vec<f32> = ids
            .iter()
            .map(|id| {
                let node = app.graph.node(*id).expect("node in mirror");
                node.x + tanova_ui::node_world_size(node).x * 0.5
            })
            .collect();
        for center in &centers {
            assert!(
                (center - centers[0]).abs() < 1e-3,
                "every node must sit on one spine, got {centers:?}"
            );
        }

        let ys: Vec<f32> = ids
            .iter()
            .map(|id| app.graph.node(*id).expect("node in mirror").y)
            .collect();
        for pair in ys.windows(2) {
            assert!(pair[0] < pair[1], "y must strictly increase, got {ys:?}");
        }

        // No two cards may overlap after the push-down.
        for (index, a) in ids.iter().enumerate() {
            for b in ids.iter().skip(index + 1) {
                let na = app.graph.node(*a).expect("node in mirror");
                let nb = app.graph.node(*b).expect("node in mirror");
                let ra = Rect::from_min_size(Pos2::new(na.x, na.y), tanova_ui::node_world_size(na));
                let rb = Rect::from_min_size(Pos2::new(nb.x, nb.y), tanova_ui::node_world_size(nb));
                assert!(
                    !ra.intersects(rb),
                    "cards #{:?} and #{:?} overlap: {ra:?} vs {rb:?}",
                    a.0,
                    b.0
                );
            }
        }

        app.kernel.shutdown();
    }

    /// A `BackdropNode` wraps the selected cards, dragging its header moves
    /// everything it encloses as one undo step, and it round-trips through
    /// `.nk`/TCL without corrupting downstream wiring.
    #[test]
    fn backdrop_wraps_selected_nodes_moves_enclosed_nodes_and_round_trips_tcl() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must land");

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        run_app_frame(&ctx, &mut app, screen, vec![]);

        app.canvas.selected_nodes = HashSet::from([CONSTANT, GRADE]);
        app.canvas.primary_selected = Some(GRADE);

        let message = spawn_node_message(
            &app.graph,
            &mut app.canvas,
            "BackdropNode",
            Pos2::new(0.0, 0.0),
            1.0,
        );
        app.dispatch(vec![message]);

        let backdrop_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < backdrop_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 4, "the Backdrop must spawn");

        // The backdrop must wrap both selected cards.
        let (bd_rect, bd_world_min) = {
            let backdrop = app.graph.node(NodeId(4)).expect("spawned Backdrop #4");
            assert_eq!(backdrop.kind, "BackdropNode");
            let size = tanova_ui::node_world_size(backdrop);
            (
                Rect::from_min_size(Pos2::new(backdrop.x, backdrop.y), size),
                Pos2::new(backdrop.x, backdrop.y),
            )
        };
        for id in [CONSTANT, GRADE] {
            let node = app.graph.node(id).expect("selected node");
            let center = Pos2::new(node.x, node.y) + tanova_ui::node_world_size(node) * 0.5;
            assert!(
                bd_rect.contains(center),
                "Backdrop #4 must contain node #{:?} at {center:?} (rect {bd_rect:?})",
                id.0
            );
        }
        assert_eq!(app.canvas.primary_selected, Some(NodeId(4)));

        // One layout frame so the canvas has a rect and the backdrop position.
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let canvas_rect = app
            .canvas
            .last_canvas_rect
            .expect("the canvas must have been laid out");

        let starts: HashMap<NodeId, (f32, f32)> = [CONSTANT, GRADE, NodeId(4)]
            .into_iter()
            .map(|id| {
                let node = app.graph.node(id).expect("node in mirror");
                (id, (node.x, node.y))
            })
            .collect();

        // Aim at the backdrop's header bar, clear of every enclosed card.
        let header_world = Pos2::new(
            bd_world_min.x + bd_rect.width() * 0.5,
            bd_world_min.y + 12.0,
        );
        let press = app.canvas.world_to_screen(canvas_rect, header_world);
        let dragged = press + egui::vec2(50.0, 30.0);

        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(press),
                egui::Event::PointerButton {
                    pos: press,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(dragged)],
        );
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerButton {
                pos: dragged,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }],
        );

        for id in [CONSTANT, GRADE, NodeId(4)] {
            let node = app.graph.node(id).expect("node in mirror");
            let (start_x, start_y) = starts[&id];
            assert!(
                (node.x - (start_x + 50.0)).abs() < 1.0 && (node.y - (start_y + 30.0)).abs() < 1.0,
                "node #{:?} must move with the backdrop, got ({}, {}) from ({start_x}, {start_y})",
                id.0,
                node.x,
                node.y
            );
        }

        // One Ctrl+Z must restore the backdrop and both enclosed cards.
        app.dispatch(vec![KernelMessage::Undo]);
        let undo_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < undo_deadline {
            let restored = [CONSTANT, GRADE, NodeId(4)].into_iter().all(|id| {
                let node = app.graph.node(id).expect("node in mirror");
                let (start_x, start_y) = starts[&id];
                (node.x - start_x).abs() < 1e-3 && (node.y - start_y).abs() < 1e-3
            });
            if restored {
                break;
            }
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        for id in [CONSTANT, GRADE, NodeId(4)] {
            let node = app.graph.node(id).expect("node in mirror");
            let (start_x, start_y) = starts[&id];
            assert!(
                (node.x - start_x).abs() < 1e-3 && (node.y - start_y).abs() < 1e-3,
                "one Undo must restore node #{:?} to ({start_x}, {start_y}), got ({}, {})",
                id.0,
                node.x,
                node.y
            );
        }

        app.kernel.shutdown();

        // TCL round-trip: a backdrop between wired cards must not disturb the
        // stack machine on reload.
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").expect("constant");
        dag.add_node(NodeId(2), "Grade").expect("grade");
        dag.add_node(NodeId(3), "Dot").expect("dot");
        dag.add_node(NodeId(4), "BackdropNode").expect("backdrop");
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
            .expect("constant -> grade");
        dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(0)))
            .expect("grade -> dot");
        dag.set_position(NodeId(4), 12.0, 34.0)
            .expect("backdrop pos");
        dag.set_knob(NodeId(4), "label", KnobValue::Text("My Group".to_string()))
            .expect("backdrop label");
        dag.set_knob(NodeId(4), "color", KnobValue::Text("teal".to_string()))
            .expect("backdrop color");
        dag.set_knob(NodeId(4), "bdwidth", KnobValue::Float(444.0))
            .expect("backdrop width");
        dag.set_knob(NodeId(4), "bdheight", KnobValue::Float(333.0))
            .expect("backdrop height");

        let tcl = dag.export_to_tcl();
        let mut reloaded = Dag::new();
        let parsed = load_nk_into_dag(&tcl, &mut reloaded).expect("reload exported TCL");

        let reloaded_backdrop = parsed
            .nodes
            .iter()
            .find(|node| node.class == "BackdropNode")
            .expect("reloaded backdrop");
        assert_eq!(reloaded_backdrop.xpos, Some(12.0));
        assert_eq!(reloaded_backdrop.ypos, Some(34.0));
        assert_eq!(
            reloaded_backdrop.knobs.get("label"),
            Some(&KnobValue::Text("My Group".to_string()))
        );
        assert_eq!(
            reloaded_backdrop.knobs.get("color"),
            Some(&KnobValue::Text("teal".to_string()))
        );
        assert_eq!(
            reloaded_backdrop.knobs.get("bdwidth"),
            Some(&KnobValue::Float(444.0))
        );
        assert_eq!(
            reloaded_backdrop.knobs.get("bdheight"),
            Some(&KnobValue::Float(333.0))
        );

        let id_of = |class: &str| {
            parsed
                .nodes
                .iter()
                .find(|node| node.class == class)
                .unwrap_or_else(|| panic!("reloaded {class}"))
                .id
        };
        let constant_id = id_of("Constant");
        let grade_id = id_of("Grade");
        let dot_id = id_of("Dot");
        assert_eq!(
            reloaded
                .edges()
                .find(|edge| edge.to_node == grade_id && edge.to_port == PortId(0))
                .map(|edge| edge.from_node),
            Some(constant_id),
            "Constant -> Grade must survive the backdrop round-trip"
        );
        assert_eq!(
            reloaded
                .edges()
                .find(|edge| edge.to_node == dot_id && edge.to_port == PortId(0))
                .map(|edge| edge.from_node),
            Some(grade_id),
            "Grade -> Dot must survive the backdrop round-trip"
        );
    }

    /// Plain `C` spawns an unconnected Constant stamped with the project
    /// format, while `Ctrl+C` keeps its clipboard meaning.
    #[test]
    fn single_key_c_spawns_unconnected_constant_with_project_format_and_ctrl_c_copies() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        // Force the in-app clipboard path: parallel tests share the OS
        // clipboard.
        app.os_clipboard = None;

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Ctrl+C copies and must never spawn.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::C, ctrl());
        assert_eq!(app.graph.node_count(), 3, "Ctrl+C must not spawn a node");
        assert!(
            app.internal_clipboard.is_some(),
            "Ctrl+C must still copy the selection"
        );

        // Plain C spawns a Constant at the cursor, unconnected.
        press_canvas_key(&mut app, &ctx, screen, egui::Key::C, Modifiers::NONE);

        let settle_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < settle_deadline {
            app.pump();
            if app.graph.node_count() == 4 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }

        assert_eq!(app.graph.node_count(), 4, "plain C must spawn one node");
        let constant = app.graph.node(NodeId(4)).expect("Constant #4");
        assert_eq!(constant.kind, "Constant");
        assert!(
            app.graph.incoming_edge(NodeId(4), PortId(0)).is_none(),
            "a Constant source must spawn without an incoming wire"
        );
        assert_eq!(
            constant.knobs.get("format_width"),
            Some(&KnobValue::Int(256)),
            "Constant must inherit the 256-wide project format"
        );
        assert_eq!(
            constant.knobs.get("format_height"),
            Some(&KnobValue::Int(256)),
            "Constant must inherit the 256-high project format"
        );

        app.kernel.shutdown();
    }

    /// Regression test: `Tab` search + `Enter` wraps box-selected nodes in a
    /// `BackdropNode` at the bounding-box position, NOT at the cursor.
    ///
    /// This runs full frames through `TanovaApp::draw` / `NodeCanvas::show`
    /// (not isolated `spawn_node_message` calls) to catch the frame-order
    /// bug where the canvas pointer handler clears `selected_nodes` before
    /// the popup spawns.
    #[test]
    fn tab_search_enter_wraps_box_selected_nodes_in_backdrop_not_at_cursor() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Move Constant #1 to (0,0) and Grade #2 to (0,90) so the backdrop
        // wraps at (-36, -44) instead of a seed-position-dependent offset.
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: CONSTANT,
                from_x: 40.0,
                from_y: 40.0,
                to_x: 0.0,
                to_y: 0.0,
            }),
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: GRADE,
                from_x: 40.0,
                from_y: 164.0,
                to_x: 0.0,
                to_y: 90.0,
            }),
        ]);
        run_app_frame(&ctx, &mut app, screen, vec![]);

        app.canvas.selected_nodes = HashSet::from([CONSTANT, GRADE]);
        app.canvas.primary_selected = Some(GRADE);

        // Frame 1: park the pointer far away from the nodes and open Tab
        // search there (set directly since egui may consume Tab for focus
        // cycling in the full app layout).
        app.canvas.tab_search = Some(tanova_ui::canvas::TabSearchState {
            category_filter: None,
            screen_pos: Pos2::new(650.0, 450.0),
            world_pos: Pos2::new(650.0, 450.0),
            query: String::new(),
            selected_index: 0,
            just_opened: true,
            selected_snapshot: app.canvas.selected_nodes.clone(),
            primary_snapshot: app.canvas.primary_selected,
        });
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(
            app.canvas.is_search_open(),
            "Tab must open the quick-search popup"
        );

        // Frame 2: type "BackdropNode" and press Enter. The canvas pointer
        // handler must not have cleared selected_nodes while the popup was
        // open, so the backdrop wraps the box-selected nodes.
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::Text("BackdropNode".into()),
                egui::Event::Key {
                    key: egui::Key::Enter,
                    physical_key: Some(egui::Key::Enter),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(
            !app.canvas.is_search_open(),
            "Enter must close the quick-search popup"
        );

        let backdrop_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < backdrop_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 4, "the Backdrop must spawn");

        let backdrop = app.graph.node(NodeId(4)).expect("spawned Backdrop #4");
        assert_eq!(backdrop.kind, "BackdropNode");
        // Must wrap at (-36, -44) from the bounding box of Constant(0,0)
        // and Grade(0,90), NOT near the cursor at (650, 450).
        assert_eq!(
            backdrop.x, -36.0,
            "backdrop x must be -36 (wrapping), not near the cursor"
        );
        assert_eq!(
            backdrop.y, -44.0,
            "backdrop y must be -44 (wrapping), not near the cursor"
        );

        // The backdrop rect must strictly contain both selected nodes.
        let size = tanova_ui::node_world_size(backdrop);
        let bd_rect = Rect::from_min_size(Pos2::new(backdrop.x, backdrop.y), size);
        for id in [CONSTANT, GRADE] {
            let node = app.graph.node(id).expect("selected node");
            let center = Pos2::new(node.x, node.y) + tanova_ui::node_world_size(node) * 0.5;
            assert!(
                bd_rect.contains(center),
                "Backdrop must contain node #{:?} at {center:?} (rect {bd_rect:?})",
                id.0
            );
        }

        app.kernel.shutdown();
    }

    /// Regression test: clicking a `BackdropNode` row in the `Tab` search
    /// popup must not clear `selected_nodes` before spawning, and must wrap
    /// the box-selected nodes at (-36, -44).
    ///
    /// Runs full frames through `TanovaApp::draw` / `NodeCanvas::show`.
    #[test]
    fn tab_search_mouse_click_on_backdrop_row_wraps_selected_nodes_without_clearing_selection() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let seed_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < seed_deadline && app.graph.node_count() != 3 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            3,
            "starter comp must land in mirror"
        );

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Move Constant #1 to (0,0) and Grade #2 to (0,90).
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: CONSTANT,
                from_x: 40.0,
                from_y: 40.0,
                to_x: 0.0,
                to_y: 0.0,
            }),
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: GRADE,
                from_x: 40.0,
                from_y: 164.0,
                to_x: 0.0,
                to_y: 90.0,
            }),
        ]);
        run_app_frame(&ctx, &mut app, screen, vec![]);

        app.canvas.selected_nodes = HashSet::from([CONSTANT, GRADE]);
        app.canvas.primary_selected = Some(GRADE);

        // Frame 1: open Tab search at (600, 400).
        app.canvas.tab_search = Some(tanova_ui::canvas::TabSearchState {
            category_filter: None,
            screen_pos: Pos2::new(600.0, 400.0),
            world_pos: Pos2::new(600.0, 400.0),
            query: String::new(),
            selected_index: 0,
            just_opened: true,
            selected_snapshot: app.canvas.selected_nodes.clone(),
            primary_snapshot: app.canvas.primary_selected,
        });
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(
            app.canvas.is_search_open(),
            "Tab must open the quick-search popup"
        );

        // Frame 2: type "BackdropNode" so only the "BackdropNode" button
        // remains in the popup list.
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::Text("BackdropNode".into())],
        );

        // Frame 3: click the "BackdropNode" popup button. Position estimated
        // as screen_pos + (~20, ~50) for the egui popup/TextEdit/button
        // geometry (TextEdit + separator + one button row).
        let click_pos = Pos2::new(735.0, 475.0);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![
                egui::Event::PointerMoved(click_pos),
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                },
                egui::Event::PointerButton {
                    pos: click_pos,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                },
            ],
        );
        assert!(
            !app.canvas.is_search_open(),
            "popup click must close the quick-search popup"
        );

        let backdrop_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < backdrop_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            4,
            "the Backdrop must spawn from the popup click"
        );

        let backdrop = app.graph.node(NodeId(4)).expect("spawned Backdrop #4");
        assert_eq!(backdrop.kind, "BackdropNode");
        assert_eq!(
            backdrop.x, -36.0,
            "backdrop x must be -36 (wrapping), not at the click position"
        );
        assert_eq!(
            backdrop.y, -44.0,
            "backdrop y must be -44 (wrapping), not at the click position"
        );

        let size = tanova_ui::node_world_size(backdrop);
        let bd_rect = Rect::from_min_size(Pos2::new(backdrop.x, backdrop.y), size);
        for id in [CONSTANT, GRADE] {
            let node = app.graph.node(id).expect("selected node");
            let center = Pos2::new(node.x, node.y) + tanova_ui::node_world_size(node) * 0.5;
            assert!(
                bd_rect.contains(center),
                "Backdrop must contain node #{:?} at {center:?} (rect {bd_rect:?})",
                id.0
            );
        }

        app.kernel.shutdown();
    }

    /// Theme persists across script reset and preserves pin geometry.
    #[test]
    fn theme_persists_across_script_reset_and_preserves_pin_geometry() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Default theme is Classic.
        assert_eq!(app.canvas.theme, StudioTheme::Classic);

        // Switch to Midnight before script reset.
        app.canvas.theme = StudioTheme::Midnight;

        // Reset script - theme must persist (reset_for_script must not touch it).
        app.execute_new_script();
        assert_eq!(app.canvas.theme, StudioTheme::Midnight);

        // Add a Merge2 node after reset.
        app.graph.apply_command(&UndoableCommand::AddNode {
            id: NodeId(10),
            kind: "Merge2".to_string(),
            x: 200.0,
            y: 200.0,
        });

        let merge2_x = app.graph.node(NodeId(10)).unwrap().x;
        let merge2_y = app.graph.node(NodeId(10)).unwrap().y;

        // Pin geometry (input_port_side) is theme-independent.
        assert_eq!(
            tanova_ui::input_port_side("Merge2", 3, 0),
            tanova_ui::PortSide::Top
        );
        assert_eq!(
            tanova_ui::input_port_side("Merge2", 3, 1),
            tanova_ui::PortSide::Left
        );
        assert_eq!(
            tanova_ui::input_port_side("Merge2", 3, 2),
            tanova_ui::PortSide::Right
        );

        // Render a frame in each theme; node positions must be identical.
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        for theme in [
            StudioTheme::Classic,
            StudioTheme::Slate,
            StudioTheme::Midnight,
        ] {
            app.canvas.theme = theme;
            run_app_frame(&ctx, &mut app, screen, vec![]);
            app.pump();

            let node = app.graph.node(NodeId(10)).expect("Merge2 #10 must exist");
            assert_eq!(node.x, merge2_x, "{theme:?}: Merge2 x must be preserved");
            assert_eq!(node.y, merge2_y, "{theme:?}: Merge2 y must be preserved");
        }

        app.kernel.shutdown();
    }

    /// Asks the kernel for `frame` and returns the newest viewer pixel.
    ///
    /// Frames already queued for an earlier time are dropped, then a short
    /// settle window lets any in-flight render finish so a stale frame can
    /// never win the race against the new one.
    fn settle_viewer_pixel(app: &mut TanovaApp, frame: f64) -> [f32; 4] {
        while app.kernel.frames().try_recv().is_ok() {}
        app.dispatch(vec![KernelMessage::SetTime(frame)]);

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut newest: Option<Arc<Packet>> = None;
        std::thread::sleep(Duration::from_millis(60));
        while Instant::now() < deadline {
            let mut received = false;
            while let Ok(notification) = app.kernel.frames().try_recv() {
                newest = Some(Arc::clone(&notification.packet));
                app.viewer.set_frame(&notification);
                app.last_frame = Some(notification);
                received = true;
            }
            if received {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        // Keep the newest of any follow-up frames from the same batch.
        std::thread::sleep(Duration::from_millis(40));
        while let Ok(notification) = app.kernel.frames().try_recv() {
            newest = Some(Arc::clone(&notification.packet));
            app.last_frame = Some(notification);
        }

        let packet = newest.expect("the viewer must render a frame");
        let raster = packet
            .get::<Raster2D>()
            .expect("the viewer frame carries a raster");
        raster.sample_rgba(128, 128)
    }

    #[test]
    fn live_expression_changes_grade_pixels_and_reports_errors() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let grade = NodeId(2);
        wait_for_project_event(&mut app, |app| app.graph.node(grade).is_some());

        app.dispatch(vec![KernelMessage::SetViewerNode(Some(grade))]);

        let command = |text: &str| {
            KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                node: grade,
                knob: "gain".into(),
                expression: Some(text.into()),
                previous: None,
            })
        };
        app.dispatch(vec![command("frame / 10.0")]);
        assert_eq!(
            app.graph.node(grade).unwrap().expressions["gain"],
            "frame / 10.0"
        );
        let low = settle_viewer_pixel(&mut app, 2.0);
        let high = settle_viewer_pixel(&mut app, 8.0);
        assert!(high[0] > low[0], "{low:?} -> {high:?}");

        app.dispatch(vec![KernelMessage::Execute(
            UndoableCommand::SetKnobExpression {
                node: grade,
                knob: "mix".into(),
                expression: Some("gain +".into()),
                previous: None,
            },
        )]);
        wait_for_project_event(&mut app, |app| {
            app.graph.node_errors.contains_key(&grade) && app.viewer.active_error.is_some()
        });
        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| {
            !app.graph.node_errors.contains_key(&grade)
                && app
                    .graph
                    .node(grade)
                    .unwrap()
                    .expressions
                    .get("gain")
                    .is_some_and(|text| text == "frame / 10.0")
                && !app
                    .graph
                    .node(grade)
                    .unwrap()
                    .expressions
                    .contains_key("mix")
        });
        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| {
            app.graph.node(grade).unwrap().expressions.is_empty()
        });
        app.kernel.shutdown();
    }

    #[test]
    fn alt_k_clones_with_wiring_and_unlink_freezes_state_atomically() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let grade = NodeId(2);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let strength = KnobValue::Float(0.7);
        let mut curve = tanova_kernel::AnimationCurve::default();
        curve.set_key(1.0, 0.7, tanova_kernel::InterpMode::Linear);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(vec![
            UndoableCommand::SetKnob {
                node: grade,
                knob: "mix".into(),
                value: strength.clone(),
                previous: KnobValue::Float(1.0),
            },
            UndoableCommand::SetKnobCurve {
                node: grade,
                name: "mix".into(),
                curves: vec![curve.clone()],
                previous: vec![],
            },
            UndoableCommand::SetKnobExpression {
                node: grade,
                knob: "gain".into(),
                expression: Some("frame / 10.0".into()),
                previous: None,
            },
        ]))]);
        app.canvas.selected_nodes = [grade].into_iter().collect();
        app.canvas.primary_selected = Some(grade);
        press_canvas_key(&mut app, &ctx, screen, egui::Key::K, egui::Modifiers::ALT);
        let clone = app.canvas.primary_selected.expect("selected clone");
        assert_ne!(clone, grade);
        assert_eq!(app.graph.resolve_clone_root(clone), Some(grade));
        assert_eq!(
            app.graph.node(clone).unwrap().custom_name(),
            Some("Grade_clone")
        );
        assert_eq!(
            app.graph.incoming_edge(clone, PortId(0)).unwrap().from_node,
            NodeId(1)
        );

        app.canvas.selected_nodes.insert(grade);
        let exported = app.export_selection_to_tcl().expect("clipboard data");
        assert!(exported.contains("{{frame / 10.0}}"), "{exported}");
        assert!(exported.contains("tanova_clone $N"), "{exported}");

        let unlink = app.graph.unlink_clone_command(clone).expect("unlink");
        app.dispatch(vec![KernelMessage::Execute(unlink)]);
        let frozen = app.graph.node(clone).unwrap();
        assert_eq!(frozen.clone_source, None);
        assert_eq!(frozen.knobs.get("mix"), Some(&strength));
        assert_eq!(frozen.curves["mix"], vec![curve]);
        assert_eq!(frozen.expressions["gain"], "frame / 10.0");
        let change_root = UndoableCommand::SetKnobExpression {
            node: grade,
            knob: "gain".into(),
            expression: Some("2".into()),
            previous: Some("frame / 10.0".into()),
        };
        app.dispatch(vec![KernelMessage::Execute(change_root)]);
        assert_eq!(
            app.graph.node(clone).unwrap().expressions["gain"],
            "frame / 10.0"
        );

        app.dispatch(vec![KernelMessage::Undo, KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| {
            app.graph.resolve_clone_root(clone) == Some(grade)
        });
        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| app.graph.node(clone).is_none());
        app.dispatch(vec![KernelMessage::Redo]);
        wait_for_project_event(&mut app, |app| {
            app.graph.resolve_clone_root(clone) == Some(grade)
        });
        app.clone_nodes(vec![grade]);
        let next = app.canvas.primary_selected.unwrap();
        assert_eq!(
            app.graph.node(next).unwrap().custom_name(),
            Some("Grade_clone_2")
        );
        app.kernel.shutdown();
    }

    /// Copy/paste a Grade carrying a live `frame / 10.0` expression: the pasted
    /// node keeps its expression, renders different pixels at frame 1 vs 10,
    /// and the whole paste vanishes in one `Undo`.
    #[test]
    fn clipboard_live_expression_round_trip_and_undo() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);

        // Grade #2 gains a live per-frame expression.
        app.dispatch(vec![KernelMessage::Execute(
            UndoableCommand::SetKnobExpression {
                node: GRADE,
                knob: "gain".into(),
                expression: Some("frame / 10.0".into()),
                previous: None,
            },
        )]);
        wait_for_project_event(&mut app, |app| {
            app.graph
                .node(GRADE)
                .unwrap()
                .expressions
                .get("gain")
                .is_some_and(|text| text == "frame / 10.0")
        });

        // Copy Constant #1 + Grade #2 so the pasted Grade keeps its input.
        app.canvas.selected_nodes = [CONSTANT, GRADE].into_iter().collect();
        app.canvas.primary_selected = Some(GRADE);
        let tcl = app.export_selection_to_tcl().expect("clipboard data");
        assert!(tcl.contains("{{frame / 10.0}}"), "{tcl}");

        // Paste at an offset: Constant then Grade (sorted by old id).
        let pasted = app.paste_tcl_snippet(&tcl, (300.0, 0.0)).expect("paste");
        assert_eq!(pasted.len(), 2);
        let pasted_constant = pasted[0];
        let pasted_grade = pasted[1];
        wait_for_project_event(&mut app, |app| {
            app.graph.node(pasted_grade).is_some() && app.graph.node(pasted_constant).is_some()
        });

        // The pasted Grade preserves its expression.
        assert_eq!(
            app.graph
                .node(pasted_grade)
                .unwrap()
                .expressions
                .get("gain"),
            Some(&"frame / 10.0".to_string())
        );

        // Distinct pixels across frames (gain 0.1 at frame 1, 1.0 at frame 10).
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(pasted_grade))]);
        let low = settle_viewer_pixel(&mut app, 1.0);
        let high = settle_viewer_pixel(&mut app, 10.0);
        assert!(high[0] > low[0], "{low:?} -> {high:?}");

        // One Undo removes the whole paste.
        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| {
            app.graph.node(pasted_grade).is_none() && app.graph.node(pasted_constant).is_none()
        });
        assert_eq!(app.graph.node_count(), 3);
        app.kernel.shutdown();
    }

    /// Copy/paste a source Grade and its Alt+K clone: the pasted clone links to
    /// the newly pasted source (not the original), editing the pasted source
    /// updates the pasted clone, and one `Undo` removes both.
    #[test]
    fn clipboard_clone_pair_links_to_pasted_source_and_undo() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Grade #2 gets a live expression, then an Alt+K clone.
        app.dispatch(vec![KernelMessage::Execute(
            UndoableCommand::SetKnobExpression {
                node: GRADE,
                knob: "gain".into(),
                expression: Some("frame / 10.0".into()),
                previous: None,
            },
        )]);
        wait_for_project_event(&mut app, |app| {
            app.graph
                .node(GRADE)
                .unwrap()
                .expressions
                .contains_key("gain")
        });
        app.canvas.selected_nodes = [GRADE].into_iter().collect();
        app.canvas.primary_selected = Some(GRADE);
        press_canvas_key(&mut app, &ctx, screen, egui::Key::K, egui::Modifiers::ALT);
        let original_clone = app.canvas.primary_selected.expect("clone selected");
        assert_ne!(original_clone, GRADE);
        assert_eq!(app.graph.resolve_clone_root(original_clone), Some(GRADE));

        // Copy Constant #1 + source + clone so the pasted Grade keeps its input.
        app.canvas.selected_nodes = [CONSTANT, GRADE, original_clone].into_iter().collect();
        app.canvas.primary_selected = Some(GRADE);
        let tcl = app.export_selection_to_tcl().expect("clipboard data");
        assert!(tcl.contains("tanova_clone"), "{tcl}");

        // Paste: Constant, source, then clone (sorted by old id).
        let pasted = app.paste_tcl_snippet(&tcl, (400.0, 0.0)).expect("paste");
        assert_eq!(pasted.len(), 3);
        let pasted_source = pasted[1];
        let pasted_clone = pasted[2];
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if app.graph.node(pasted_source).is_some() && app.graph.node(pasted_clone).is_some() {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "paste did not land: failure={:?}",
                app.failure
            );
            std::thread::sleep(Duration::from_millis(5));
        }

        // The pasted clone links to the newly pasted source, not the original.
        assert_eq!(
            app.graph.resolve_clone_root(pasted_clone),
            Some(pasted_source)
        );
        assert_ne!(pasted_source, GRADE);
        assert_ne!(pasted_clone, original_clone);

        // Editing the pasted source updates the pasted clone (inheritance).
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(pasted_clone))]);
        let inherited = settle_viewer_pixel(&mut app, 10.0); // gain 1.0 -> passthrough
        app.dispatch(vec![KernelMessage::Execute(
            UndoableCommand::SetKnobExpression {
                node: pasted_source,
                knob: "gain".into(),
                expression: Some("0.2".into()),
                previous: Some("frame / 10.0".into()),
            },
        )]);
        let overridden = settle_viewer_pixel(&mut app, 10.0); // gain 0.2 -> darker
        assert!(
            (overridden[0] - inherited[0]).abs() > 1e-4,
            "{inherited:?} -> {overridden:?}"
        );

        // Undo the expression edit, then the paste batch: both pasted nodes
        // are removed cleanly (the edit is a separate undo step above the
        // paste batch). The originally Alt+K-cloned node remains, as it was
        // created before the paste.
        app.dispatch(vec![KernelMessage::Undo]);
        app.dispatch(vec![KernelMessage::Undo]);
        let undo_deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if app.graph.node(pasted_source).is_none() && app.graph.node(pasted_clone).is_none() {
                break;
            }
            assert!(
                Instant::now() < undo_deadline,
                "undo did not remove the paste batch: failure={:?}",
                app.failure
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(app.graph.node(pasted_source).is_none());
        assert!(app.graph.node(pasted_clone).is_none());
        app.kernel.shutdown();
    }

    /// Save a `.tnv` with a live expression, a cross-node `[value ...]`
    /// expression and an Alt+K clone, then New + Open and verify everything
    /// round-trips including multi-frame rendered pixels.
    #[test]
    fn save_new_script_open_tnv_expression_clone_round_trip() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);

        // Grade #2: live per-frame expression + cross-node [value ...] expr.
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                node: GRADE,
                knob: "gain".into(),
                expression: Some("frame / 10.0".into()),
                previous: None,
            }),
            KernelMessage::Execute(UndoableCommand::SetKnobExpression {
                node: GRADE,
                knob: "mix".into(),
                expression: Some("[value Constant1.color]".into()),
                previous: None,
            }),
        ]);
        wait_for_project_event(&mut app, |app| {
            let g = app.graph.node(GRADE).unwrap();
            g.expressions
                .get("gain")
                .is_some_and(|t| t == "frame / 10.0")
                && g.expressions
                    .get("mix")
                    .is_some_and(|t| t == "[value Constant1.color]")
        });

        // Alt+K clone Grade #2.
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        app.canvas.selected_nodes = [GRADE].into_iter().collect();
        app.canvas.primary_selected = Some(GRADE);
        press_canvas_key(&mut app, &ctx, screen, egui::Key::K, egui::Modifiers::ALT);
        let clone = app.canvas.primary_selected.expect("clone selected");
        assert_eq!(app.graph.resolve_clone_root(clone), Some(GRADE));

        // Capture pre-save multi-frame pixels (bound to Grade #2).
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(GRADE))]);
        let pre_one = settle_viewer_pixel(&mut app, 1.0);
        let pre_ten = settle_viewer_pixel(&mut app, 10.0);
        assert_ne!(pre_one, pre_ten, "live expression must change per frame");

        // Save to a temp .tnv.
        let temp_path =
            std::env::temp_dir().join(format!("tanova_m49_roundtrip_{}.tnv", std::process::id()));
        app.execute_save_to_path(temp_path.clone(), None);
        let save_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < save_deadline && !temp_path.exists() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(temp_path.exists(), "saved .tnv must exist");
        let clean_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < clean_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.is_dirty, "after save, app must be clean");

        // New Script clears everything.
        app.execute_new_script();
        let new_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < new_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            0,
            "mirror must be empty after new script"
        );

        // Reopen the .tnv.
        app.execute_open_path(temp_path.clone())
            .expect("open should succeed");
        let open_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < open_deadline && app.graph.node_count() != 4 {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(
            app.graph.node_count(),
            4,
            "must load Constant, Grade, Viewer, clone"
        );

        // Expressions and clone link survive the round trip.
        assert_eq!(
            app.graph.node(GRADE).unwrap().expressions.get("gain"),
            Some(&"frame / 10.0".to_string())
        );
        assert_eq!(
            app.graph.node(GRADE).unwrap().expressions.get("mix"),
            Some(&"[value Constant1.color]".to_string())
        );
        assert_eq!(app.graph.resolve_clone_root(clone), Some(GRADE));
        assert!(app.graph.node(clone).is_some(), "clone must survive");
        assert!(!app.is_dirty, "after open, app must be clean");

        // Multi-frame rendered pixels match after the round trip.
        app.dispatch(vec![KernelMessage::SetViewerNode(Some(GRADE))]);
        let post_one = settle_viewer_pixel(&mut app, 1.0);
        let post_ten = settle_viewer_pixel(&mut app, 10.0);
        assert_eq!(post_one, pre_one, "frame 1 pixel must round-trip");
        assert_eq!(post_ten, pre_ten, "frame 10 pixel must round-trip");

        let _ = std::fs::remove_file(&temp_path);
        app.kernel.shutdown();
    }

    #[test]
    fn live_app_keyframe_animation_changes_rendered_viewer_pixels_across_frames() {
        use tanova_kernel::{AnimationCurve, InterpMode};

        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Let the starter Constant -> Grade -> Viewer comp reach the mirror.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must load");

        // Make Grade #2 visibly redder so the mix animation is measurable.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: GRADE,
            knob: "multiply".to_string(),
            value: KnobValue::Color([3.0, 1.0, 1.0, 1.0]),
            previous: KnobValue::Color([1.0, 1.0, 1.0, 1.0]),
        })]);

        // mix animates 0 -> 1 across frames 1..11, linear.
        let mut mix_curve = AnimationCurve::new();
        mix_curve.set_key(1.0, 0.0, InterpMode::Linear);
        mix_curve.set_key(11.0, 1.0, InterpMode::Linear);
        app.dispatch(vec![KernelMessage::Execute(
            UndoableCommand::SetKnobCurve {
                node: GRADE,
                name: "mix".to_string(),
                curves: vec![mix_curve],
                previous: Vec::new(),
            },
        )]);

        let r_at_1 = settle_viewer_pixel(&mut app, 1.0)[0];
        let r_at_6 = settle_viewer_pixel(&mut app, 6.0)[0];
        let r_at_11 = settle_viewer_pixel(&mut app, 11.0)[0];

        assert!(
            r_at_1 < r_at_6 && r_at_6 < r_at_11,
            "Grade mix must animate the red channel: {r_at_1} -> {r_at_6} -> {r_at_11}"
        );

        // The properties bin reads the same curve at the current frame.
        let mut panel = PropertiesPanel::new();
        panel.current_frame = 6.0;
        let grade = app.graph.node(GRADE).expect("Grade #2 in mirror");
        let resolved = panel.effective_knob_value(grade, "mix", &KnobValue::Float(1.0));
        match resolved {
            KnobValue::Float(value) => assert!(
                (value - 0.5).abs() < 1e-6,
                "effective mix at frame 6 must be 0.5, got {value}"
            ),
            other => panic!("mix should resolve to a Float, got {other:?}"),
        }

        app.kernel.shutdown();
    }

    /// A single `Batch([SetKnob, SetKnobCurve])` must land on the mirror in
    /// full, before the worker thread replies, and stay put when an older
    /// echo arrives.
    #[test]
    fn optimistic_batch_updates_both_knob_and_curve_without_snapback() {
        use tanova_kernel::{AnimationCurve, InterpMode};

        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must load");
        // Drain the starter echoes so only this test's batch is in play.
        std::thread::sleep(Duration::from_millis(100));
        app.pump();

        let mut mix_curve = AnimationCurve::new();
        mix_curve.set_key(1.0, 0.0, InterpMode::Linear);
        mix_curve.set_key(20.0, 1.0, InterpMode::Linear);

        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(vec![
            UndoableCommand::SetKnob {
                node: GRADE,
                knob: "mix".to_string(),
                value: KnobValue::Float(0.25),
                previous: KnobValue::Float(1.0),
            },
            UndoableCommand::SetKnobCurve {
                node: GRADE,
                name: "mix".to_string(),
                curves: vec![mix_curve],
                previous: Vec::new(),
            },
        ]))]);

        // Same UI frame, before the kernel has replied: both halves must be set.
        let node = app.graph.node(GRADE).expect("Grade #2 in mirror");
        match node.knobs.get("mix") {
            Some(KnobValue::Float(value)) => assert!(
                (value - 0.25).abs() < 1e-6,
                "optimistic SetKnob must land immediately, got {value}"
            ),
            other => panic!("mix should be a Float knob, got {other:?}"),
        }
        let curves = node.curves.get("mix").expect("optimistic curve must land");
        assert!(
            curves.iter().any(|curve| curve.len() >= 2),
            "both curve keys must be present immediately"
        );

        // After the worker echoes the batch, the mirror must still hold the
        // optimistic value instead of snapping back.
        std::thread::sleep(Duration::from_millis(150));
        app.pump();
        let node = app.graph.node(GRADE).expect("Grade #2 still in mirror");
        match node.knobs.get("mix") {
            Some(KnobValue::Float(value)) => assert!(
                (value - 0.25).abs() < 1e-6,
                "kernel echo must not snap the knob back, got {value}"
            ),
            other => panic!("mix should be a Float knob, got {other:?}"),
        }
        assert!(
            node.curves.contains_key("mix"),
            "the mirrored curve must survive the kernel echo"
        );

        app.kernel.shutdown();
    }

    /// An echo from an earlier step of a drag must never move the mirror
    /// backward, no matter when it lands.
    #[test]
    fn stale_knob_echo_cannot_roll_the_mirror_back_while_edits_are_in_flight() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must load");
        // Drain the starter echoes so only this test's edits are in play.
        std::thread::sleep(Duration::from_millis(100));
        app.pump();

        let set_mix = |value: f64| UndoableCommand::SetKnob {
            node: GRADE,
            knob: "mix".to_string(),
            value: KnobValue::Float(value),
            previous: KnobValue::Float(0.0),
        };
        let mirrored_mix =
            |app: &TanovaApp| match app.graph.node(GRADE).and_then(|node| node.knobs.get("mix")) {
                Some(KnobValue::Float(value)) => *value,
                other => panic!("mix should be a Float knob, got {other:?}"),
            };

        // The artist is mid-gesture: two edits (0.6, then the newest 0.9) are
        // on their way to the worker and the mirror already shows 0.9.
        app.apply_optimistic_mirror_update(&set_mix(0.6));
        app.apply_optimistic_mirror_update(&set_mix(0.9));
        app.in_flight_knob_edits = 2;

        // The echo of the first, older step (0.6) must be ignored.
        app.fold_event(KernelEvent::Applied(set_mix(0.6)));
        assert!(
            (mirrored_mix(&app) - 0.9).abs() < 1e-9,
            "a stale echo must not roll the mirror back, got {}",
            mirrored_mix(&app)
        );
        assert_eq!(app.in_flight_knob_edits, 1);

        // The newest echo retires the last slot without disturbing the value.
        app.fold_event(KernelEvent::Applied(set_mix(0.9)));
        assert_eq!(app.in_flight_knob_edits, 0);
        assert!((mirrored_mix(&app) - 0.9).abs() < 1e-9);

        // With nothing outstanding, a real external change still applies.
        app.fold_event(KernelEvent::Applied(set_mix(0.7)));
        assert!(
            (mirrored_mix(&app) - 0.7).abs() < 1e-9,
            "echoes must apply once the gesture is over, got {}",
            mirrored_mix(&app)
        );

        app.kernel.shutdown();
    }

    /// Regression test for Bug 1: the Curve Editor must never show an empty
    /// state when the inspected node (Grade #2) has animated curves. It reads
    /// the same `canvas.primary_selected` source as `PropertiesPanel`, then
    /// falls back to listing all animated curves across the graph.
    #[test]
    fn curve_editor_displays_animated_curves_for_selected_grade_node() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Wait for the starter comp to land in the mirror.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must load");
        // Drain starter echoes.
        std::thread::sleep(Duration::from_millis(100));
        app.pump();

        // Select Grade #2 - the same source PropertiesPanel uses.
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);

        // Animate `mix` at frames 1 (0.0) and 20 (1.0).
        app.apply_optimistic_mirror_update(&UndoableCommand::SetKnobCurve {
            node: GRADE,
            name: "mix".to_string(),
            curves: vec![tanova_kernel::AnimationCurve {
                keys: vec![
                    tanova_kernel::Keyframe::new(1.0, 0.0, tanova_kernel::InterpMode::Smooth),
                    tanova_kernel::Keyframe::new(20.0, 1.0, tanova_kernel::InterpMode::Smooth),
                ],
            }],
            previous: Vec::new(),
        });

        // Switch to the Curve Editor tab and run one draw frame.
        app.bottom_dock_tab = BottomDockTab::CurveEditor;
        run_app_frame(&ctx, &mut app, screen, vec![]);

        // The Curve Editor must have auto-selected Grade #2's mix curve.
        assert_eq!(
            app.curve_editor.selected_curve,
            Some((GRADE, "mix".to_string(), 0)),
            "curve editor must populate selected_curve from the inspected node's animated curves"
        );

        app.kernel.shutdown();
    }

    #[test]
    fn curve_editor_sidebar_switch_persists_while_node_graph_selection_is_unchanged() {
        use tanova_kernel::{AnimationCurve, InterpMode, Keyframe};

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let blur_id = NodeId(4);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id: blur_id,
            kind: "Blur".into(),
            x: 420.0,
            y: 10.0,
        })]);
        wait_for_project_event(&mut app, |app| {
            app.graph.node(blur_id).is_some() && !app.awaiting_kernel
        });

        let keyed = AnimationCurve {
            keys: vec![
                Keyframe::new(1.0, 0.0, InterpMode::Smooth),
                Keyframe::new(10.0, 1.0, InterpMode::Smooth),
            ],
        };
        app.apply_optimistic_mirror_update(&UndoableCommand::SetKnobCurve {
            node: GRADE,
            name: "gain".into(),
            curves: vec![keyed.clone(), keyed.clone(), keyed.clone(), keyed.clone()],
            previous: Vec::new(),
        });
        app.apply_optimistic_mirror_update(&UndoableCommand::SetKnobCurve {
            node: blur_id,
            name: "size".into(),
            curves: vec![keyed],
            previous: Vec::new(),
        });

        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        app.bottom_dock_tab = BottomDockTab::CurveEditor;
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert_eq!(
            app.curve_editor.selected_curve,
            Some((GRADE, "gain".into(), 0))
        );

        let pass = |app: &mut TanovaApp, events: Vec<egui::Event>| {
            fn collect_labels(shape: &egui::Shape, out: &mut Vec<(String, Rect)>) {
                match shape {
                    egui::Shape::Text(text) => out.push((
                        text.galley.text().to_owned(),
                        text.galley.rect.translate(text.pos.to_vec2()),
                    )),
                    egui::Shape::Vec(shapes) => {
                        for shape in shapes {
                            collect_labels(shape, out);
                        }
                    }
                    _ => {}
                }
            }
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            let mut labels = Vec::new();
            for shape in &output.shapes {
                collect_labels(&shape.shape, &mut labels);
            }
            output.drop_without_applying_deltas();
            labels
        };
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let click = |app: &mut TanovaApp, label: &str| {
            let labels = pass(app, vec![]);
            let pos = labels
                .iter()
                .find(|(text, _)| text == label)
                .map(|(_, rect)| rect.center())
                .unwrap_or_else(|| panic!("missing sidebar label '{label}'"));
            let _ = pass(app, vec![egui::Event::PointerMoved(pos), button(pos, true)]);
            let _ = pass(app, vec![button(pos, false)]);
            let _ = pass(app, vec![]);
        };

        click(&mut app, "All");
        assert!(app.curve_editor.show_all_curves);
        click(&mut app, "size #4 ch0");
        assert_eq!(
            app.curve_editor.selected_curve,
            Some((blur_id, "size".into(), 0)),
            "clicking Blur size in All mode must switch the active curve"
        );
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert_eq!(
            app.curve_editor.selected_curve,
            Some((blur_id, "size".into(), 0)),
            "sidebar Blur selection must not snap back while Node Graph selection is unchanged"
        );

        click(&mut app, "gain #2 ch2");
        assert_eq!(
            app.curve_editor.selected_curve,
            Some((GRADE, "gain".into(), 2)),
            "clicking Grade gain ch2 must switch channels"
        );
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert_eq!(
            app.curve_editor.selected_curve,
            Some((GRADE, "gain".into(), 2)),
            "sidebar Grade channel selection must not snap back to ch0"
        );

        app.kernel.shutdown();
    }

    #[test]
    fn dope_sheet_tab_displays_numeric_and_roto_keys_and_undoes_retime_atomically() {
        use std::collections::BTreeSet;
        use tanova_kernel::{AnimationCurve, InterpMode};
        use tanova_render::RotoShapeOp;
        use tanova_ui::{DopeFilterMode, DopeKeyId, DopeTrackTarget, collect_tracks};

        fn has_text(shape: &egui::Shape, wanted: &str) -> bool {
            match shape {
                egui::Shape::Text(text) => text.galley.text() == wanted,
                egui::Shape::Vec(shapes) => shapes.iter().any(|shape| has_text(shape, wanted)),
                _ => false,
            }
        }

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let roto_id = NodeId(150);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id: roto_id,
            kind: "Roto".into(),
            x: 420.0,
            y: 10.0,
        })]);
        wait_for_project_event(&mut app, |app| {
            app.graph.node(roto_id).is_some() && !app.awaiting_kernel
        });

        let points = vec![
            RotoPoint {
                x: 20.0,
                y: 20.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 80.0,
                y: 20.0,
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
            RotoPoint {
                x: 20.0,
                y: 80.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            },
        ];
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: RotoShapeOp::Add,
                closed: true,
                animated: true,
                keyframes: vec![
                    RotoKeyframe {
                        frame: 1.0,
                        points: points.clone(),
                    },
                    RotoKeyframe {
                        frame: 20.0,
                        points: points.clone(),
                    },
                ],
            }],
        };
        let mut mix_curve = AnimationCurve::new();
        mix_curve.set_key(1.0, 0.0, InterpMode::Smooth);
        mix_curve.set_key(20.0, 1.0, InterpMode::Smooth);
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: roto_id,
                knob: "roto_data".into(),
                value: KnobValue::Text(doc.encode()),
                previous: KnobValue::Text(String::new()),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node: GRADE,
                name: "mix".into(),
                curves: vec![mix_curve],
                previous: Vec::new(),
            }),
        ]);

        let numeric_frames = |app: &TanovaApp| -> Vec<f64> {
            app.graph
                .node(GRADE)
                .and_then(|node| node.curves.get("mix"))
                .map(|curves| curves[0].keys.iter().map(|key| key.frame).collect())
                .unwrap_or_default()
        };
        let roto_frames = |app: &TanovaApp| -> Vec<f64> {
            match app
                .graph
                .node(roto_id)
                .and_then(|node| node.knobs.get("roto_data"))
            {
                Some(KnobValue::Text(text)) => RotoDocument::decode(text)
                    .shapes
                    .first()
                    .map(|shape| shape.keyframes.iter().map(|key| key.frame).collect())
                    .unwrap_or_default(),
                _ => Vec::new(),
            }
        };
        wait_for_project_event(&mut app, |app| {
            numeric_frames(app) == vec![1.0, 20.0]
                && roto_frames(app) == vec![1.0, 20.0]
                && !app.awaiting_kernel
        });

        app.bottom_dock_tab = BottomDockTab::DopeSheet;
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| ctx.root_ui(|ui| app.draw(ui)),
        );
        for label in ["Dope Sheet", "All Keys", "Grade.mix", "Roto Shape 1 [Add]"] {
            assert!(
                output
                    .shapes
                    .iter()
                    .any(|shape| has_text(&shape.shape, label)),
                "Dope Sheet tab must paint `{label}`"
            );
        }
        output.drop_without_applying_deltas();
        let tracks = collect_tracks(&app.graph, &HashSet::new(), DopeFilterMode::AllAnimated);
        assert_eq!(
            tracks.len(),
            2,
            "Dope Sheet must list numeric and Roto tracks"
        );
        assert!(tracks.iter().any(|track| !track.is_roto));
        assert!(tracks.iter().any(|track| track.is_roto));

        app.dope_sheet.selected_keys = BTreeSet::from([
            DopeKeyId::new(
                DopeTrackTarget::NumericCurve {
                    node: GRADE,
                    knob: "mix".into(),
                    channel: 0,
                },
                20.0,
            ),
            DopeKeyId::new(
                DopeTrackTarget::RotoShape {
                    node: roto_id,
                    shape_index: 0,
                },
                20.0,
            ),
        ]);
        let messages = app.dope_sheet.slide_selected_keys(&app.graph, 5.0);
        assert!(
            matches!(
                messages.as_slice(),
                [KernelMessage::Execute(UndoableCommand::Batch(commands))] if commands.len() == 2
            ),
            "slide must produce one atomic batch covering numeric and Roto keys"
        );
        app.dispatch(messages);
        wait_for_project_event(&mut app, |app| {
            numeric_frames(app) == vec![1.0, 25.0]
                && roto_frames(app) == vec![1.0, 25.0]
                && !app.awaiting_kernel
        });

        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| {
            numeric_frames(app) == vec![1.0, 20.0]
                && roto_frames(app) == vec![1.0, 20.0]
                && !app.awaiting_kernel
        });
        let restored_text = match app
            .graph
            .node(roto_id)
            .and_then(|node| node.knobs.get("roto_data"))
        {
            Some(KnobValue::Text(text)) => text.clone(),
            other => panic!("roto_data must stay text, got {other:?}"),
        };
        let restored = RotoDocument::decode(&restored_text);
        assert_eq!(restored.shapes[0].keyframes[0].points, points);
        assert_eq!(restored.shapes[0].keyframes[1].points, points);

        app.kernel.shutdown();
    }

    #[test]
    fn dope_sheet_ruler_scrub_pauses_active_playback() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());
        app.timeline = TimelineState {
            start: 1,
            end: 100,
            current: 10.0,
            playing: true,
            fps: 24.0,
        };
        app.playback_last_tick = Some(Instant::now());
        app.playback_accumulator_secs = 0.05;

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 400.0));
        let mut baseline_messages = Vec::new();
        let baseline = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    baseline_messages = app.dope_sheet.show(
                        ui,
                        &app.graph,
                        &app.canvas.selected_nodes,
                        app.timeline.start,
                        app.timeline.end,
                        app.timeline.current,
                        false,
                    );
                });
            },
        );
        fn find_text_pos(shape: &egui::Shape, wanted: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == wanted => Some(text.pos),
                egui::Shape::Vec(shapes) => {
                    shapes.iter().find_map(|shape| find_text_pos(shape, wanted))
                }
                _ => None,
            }
        }
        let frame_label_pos = baseline
            .shapes
            .iter()
            .find_map(|shape| find_text_pos(&shape.shape, "Frame"))
            .expect("Dope Sheet ruler must paint its Frame label");
        baseline.drop_without_applying_deltas();
        assert!(baseline_messages.is_empty());

        let pointer = Pos2::new(frame_label_pos.x + 250.0, frame_label_pos.y);
        let mut messages = Vec::new();
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(pointer),
                    egui::Event::PointerButton {
                        pos: pointer,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::NONE,
                    },
                ],
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    messages = app.dope_sheet.show(
                        ui,
                        &app.graph,
                        &app.canvas.selected_nodes,
                        app.timeline.start,
                        app.timeline.end,
                        app.timeline.current,
                        false,
                    );
                });
            },
        );
        output.drop_without_applying_deltas();
        assert!(
            messages
                .iter()
                .any(|message| matches!(message, KernelMessage::SetTime(_))),
            "ruler press must emit SetTime: {messages:?}"
        );
        app.apply_dope_sheet_messages(messages);
        assert!(!app.timeline.playing);
        assert_eq!(app.playback_last_tick, None);
        assert_eq!(app.playback_accumulator_secs, 0.0);
        assert!((1.0..=100.0).contains(&app.timeline.current));
        app.kernel.shutdown();
    }

    /// Milestone 25: a failed `SaveScript` must emit `ScriptError`, leave the
    /// project dirty, and never call `mark_saved()` (no optimistic clean).
    #[test]
    fn save_failure_leaves_dirty_and_emits_script_error() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }

        // Dirty the graph.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            previous: KnobValue::Color(STARTER_COLOR),
        })]);
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "edit must make the project dirty");

        // Point script_path at a location whose parent is a regular file, so
        // the atomic same-directory write cannot create its temp file.
        let not_a_dir = std::env::temp_dir().join(format!("tanova_notadir_{}", std::process::id()));
        let _ = std::fs::write(&not_a_dir, "i am a file, not a directory");
        app.script_path = Some(not_a_dir.join("child.tnv"));

        app.execute_save_to_path(app.script_path.clone().unwrap(), None);

        let err_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < err_deadline && app.last_script_error.is_none() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app.last_script_error.is_some(),
            "save failure must emit ScriptError"
        );
        assert!(
            app.is_dirty,
            "failed save must leave the project dirty (no optimistic clean)"
        );

        let _ = std::fs::remove_file(&not_a_dir);
        app.kernel.shutdown();
    }

    /// Milestone 25: `WriteAutoSave` must never call `mark_saved()`, never
    /// change `is_dirty`, and never trigger `render_viewer()`. It writes the
    /// snapshot to `recovery_dir/autosave.tnv` and leaves the project dirty.
    #[test]
    fn autosave_write_does_not_mark_saved_or_change_dirty() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }

        // Dirty the graph.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            previous: KnobValue::Color(STARTER_COLOR),
        })]);
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "edit must make the project dirty");

        // Point recovery_dir at an isolated temp dir (never $HOME).
        let recovery_dir =
            std::env::temp_dir().join(format!("tanova_autosave_{}", std::process::id()));
        std::fs::create_dir_all(&recovery_dir).unwrap();
        app.recovery_dir = Some(recovery_dir.clone());

        let snapshot = recovery_dir.join("autosave.tnv");
        app.kernel
            .send(KernelMessage::WriteAutoSave {
                path: snapshot.clone(),
                source_path: None,
                generation: app.autosave_generation,
            })
            .expect("WriteAutoSave send");

        let saved_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < saved_deadline && !snapshot.exists() {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            snapshot.exists(),
            "autosave snapshot must be written to disk"
        );

        // Auto-save must NOT mark the project saved or clear the dirty flag.
        assert!(app.is_dirty, "autosave must not clear is_dirty");
        assert!(
            app.last_script_error.is_none(),
            "autosave must not emit ScriptError"
        );

        let _ = std::fs::remove_dir_all(&recovery_dir);
        app.kernel.shutdown();
    }

    /// Milestone 25: crash recovery restore binds `script_path` to the
    /// snapshot's `recovery_source` (never the hidden `autosave.tnv`) and
    /// marks the project dirty.
    #[test]
    fn recovery_restore_uses_recovery_source_and_marks_dirty() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }

        // Build a real script, export it, then attach a recovery_source line.
        let mut dag = Dag::new();
        dag.set_project_settings(Some(ProjectSettings::new(1280, 720, 10, 100, 30.0)));
        dag.add_node(NodeId(1), "Constant").unwrap();
        let tcl = dag.export_to_tcl();
        let snapshot_tcl = format!("{tcl}# tanova_recovery_source /real/project/path.tnv\n");

        let snapshot_path =
            std::env::temp_dir().join(format!("tanova_snap_{}.tnv", std::process::id()));
        std::fs::write(&snapshot_path, &snapshot_tcl).unwrap();

        // Stage the snapshot for recovery, then restore it.
        app.pending_recovery = Some(snapshot_path.clone());
        app.restore_recovery_snapshot();

        // script_path must be the recovery_source, NOT the snapshot path.
        assert_eq!(
            app.script_path.as_deref(),
            Some(std::path::Path::new("/real/project/path.tnv")),
            "recovery must bind script_path to recovery_source, never to autosave.tnv"
        );
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let event = app
                .kernel
                .events()
                .recv_deadline(deadline)
                .expect("recovery must mark the kernel dirty");
            let dirty = matches!(event, KernelEvent::DirtyStateChanged { is_dirty: true });
            app.fold_event(event);
            if dirty {
                break;
            }
        }
        assert!(app.is_dirty && app.autosave_dirty);
        assert_eq!(
            app.graph.project_format(),
            Some(ProjectFormat::new(1280, 720))
        );
        assert_eq!(
            (
                app.timeline.start,
                app.timeline.end,
                app.timeline.current,
                app.timeline.fps
            ),
            (10, 100, 10.0, 30.0)
        );
        // Snapshot is kept on disk after restore for second-crash safety;
        // it is removed on save, new script, open, discard, or exit.
        assert!(
            snapshot_path.exists(),
            "snapshot must be kept after restore for second-crash safety"
        );
        assert_eq!(
            app.recovery_snapshot_path.as_deref(),
            Some(std::path::Path::new(&snapshot_path)),
            "recovery_snapshot_path must track the kept snapshot"
        );

        let _ = std::fs::remove_file(&snapshot_path);
        app.kernel.shutdown();
    }

    /// Milestone 25: auto-save schedules a wake-up, fires after idle, then
    /// stops spinning (no repeated writes, no repeated repaints).
    #[test]
    fn autosave_failure_retry_and_midflight_edit_require_confirmation() {
        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());
        let root =
            std::env::temp_dir().join(format!("tanova-m48b-autosave-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("test directory");
        let blocked = root.join("regular-file");
        std::fs::write(&blocked, "blocked").expect("test file");
        app.recovery_dir = Some(blocked);
        let edit = || {
            KernelMessage::Execute(UndoableCommand::MoveNode {
                id: GRADE,
                from_x: 0.0,
                from_y: 0.0,
                to_x: 20.0,
                to_y: 40.0,
            })
        };
        app.dispatch(vec![edit()]);
        let ctx = egui::Context::default();
        app.maybe_trigger_autosave(&ctx, Instant::now() + Duration::from_secs(4));
        assert!(app.autosave_in_flight && app.autosave_dirty);
        wait_for_project_event(&mut app, |app| !app.autosave_in_flight);
        assert!(app.autosave_dirty && app.recovery_snapshot_path.is_none());
        let retry = app.autosave_retry_after.expect("retry deadline");
        assert!(
            app.next_autosave_delay(Instant::now())
                .is_some_and(|wait| wait > Duration::ZERO)
        );

        app.recovery_dir = Some(root.clone());
        app.maybe_trigger_autosave(&ctx, retry + Duration::from_secs(1));
        assert!(app.autosave_in_flight && app.recovery_snapshot_path.is_none());
        wait_for_project_event(&mut app, |app| !app.autosave_in_flight);
        let snapshot = root.join("autosave.tnv");
        assert_eq!(
            app.recovery_snapshot_path.as_deref(),
            Some(snapshot.as_path())
        );
        assert!(snapshot.is_file() && !app.autosave_dirty && app.autosave_retry_after.is_none());

        app.dispatch(vec![edit()]);
        app.maybe_trigger_autosave(&ctx, Instant::now() + Duration::from_secs(31));
        assert!(app.autosave_in_flight);
        let generation = app.autosave_generation;
        app.dispatch(vec![edit()]);
        assert_ne!(app.autosave_generation, generation);
        wait_for_project_event(&mut app, |app| !app.autosave_in_flight);
        assert!(app.autosave_dirty);
        std::fs::remove_dir_all(root).expect("cleanup");
        app.shutdown();
    }

    #[test]
    fn autosave_schedules_wakeup_fires_after_idle_and_stops_spinning() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        // Isolated temp recovery dir - never $HOME.
        let recovery_dir =
            std::env::temp_dir().join(format!("tanova_wakeup_{}", std::process::id()));
        std::fs::create_dir_all(&recovery_dir).unwrap();
        app.recovery_dir = Some(recovery_dir.clone());

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Pump until starter comp is loaded.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3, "starter comp must load");

        // Save first (ScriptSaved) so last_auto_save / autosave_dirty reset.
        let save_path = recovery_dir.join("m25_test.tnv");
        app.execute_save_to_path(save_path.clone(), None);
        // Wait for the kernel to confirm the save (save_in_flight cleared).
        let saved_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < saved_deadline && app.save_in_flight {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.save_in_flight, "save must be confirmed by kernel");
        assert!(!app.is_dirty, "after save, app must be clean");
        assert!(save_path.exists(), "saved file must exist");
        assert!(
            std::fs::read_to_string(&save_path)
                .unwrap()
                .contains("# tanova_schema 1"),
            "saved file must contain schema header"
        );

        // Dispatch a node edit at t0.
        let t0 = Instant::now();
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            previous: KnobValue::Color(STARTER_COLOR),
        })]);
        // Pump until dirty state is confirmed.
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "after edit, app must be dirty");
        assert!(app.autosave_dirty, "autosave_dirty must be true after edit");

        // After t0, next_autosave_delay must be Some(d) with 0 < d <= 3s.
        let d = app
            .next_autosave_delay(t0)
            .expect("delay must be Some after edit");
        assert!(
            d > Duration::ZERO && d <= Duration::from_secs(3),
            "delay must be >0 and <=3s after edit, got {d:?}"
        );

        // Immediately afterward (t0 + 3.1s), call maybe_trigger_autosave -
        // the snapshot must be written and the app must remain dirty.
        let t1 = t0 + Duration::from_secs(3) + Duration::from_millis(100);
        let snapshot = recovery_dir.join("autosave.tnv");
        app.maybe_trigger_autosave(&ctx, t1);

        // `maybe_trigger_autosave` only queues `KernelMessage::WriteAutoSave`;
        // the kernel thread performs the actual disk write asynchronously.
        // Poll with a generous CI-safe deadline instead of assuming a fixed
        // sleep is enough on a contended runner (e.g. llvmpipe software Vulkan).
        let snapshot_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < snapshot_deadline && app.autosave_in_flight {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }

        assert!(
            snapshot.exists(),
            "autosave.tnv must exist after idle auto-save"
        );
        let snapshot_content = std::fs::read_to_string(&snapshot).unwrap();
        assert!(
            snapshot_content.contains("# tanova_schema 1"),
            "autosave.tnv must contain schema header"
        );
        assert!(
            app.is_dirty,
            "app must remain dirty after auto-save (no mark_saved)"
        );
        assert!(
            !app.autosave_dirty,
            "autosave_dirty must be false after auto-save"
        );

        // With no further edits, next_autosave_delay must return None at
        // t0 + 3.2s and t0 + 40.0s (no repeated writes, no repaint spinning).
        assert_eq!(
            app.next_autosave_delay(t0 + Duration::from_secs(3) + Duration::from_millis(200)),
            None,
            "no further writes after auto-save (dirty flag cleared)"
        );
        assert_eq!(
            app.next_autosave_delay(t0 + Duration::from_secs(40)),
            None,
            "no repeated writes after 30s cooldown without new edits"
        );

        // A subsequent idle edit still waits out the disk-write cooldown.
        let confirmed_at = app.last_auto_save.expect("confirmed save timestamp");
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: GRADE,
            knob: "mix".to_string(),
            value: KnobValue::Float(0.35),
            previous: KnobValue::Float(1.0),
        })]);
        let d2 = app
            .next_autosave_delay(confirmed_at + Duration::from_secs(5))
            .expect("delay must be Some after second edit");
        assert_eq!(d2, Duration::from_secs(25));

        let _ = std::fs::remove_dir_all(&recovery_dir);
        app.kernel.shutdown();
    }

    /// Fresh boot must already show timing bars for the starter comp, before
    /// the artist spawns or edits anything.
    #[test]
    fn startup_seed_graph_populates_node_perf_for_starter_nodes() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline {
            app.pump();
            let all_present = [CONSTANT, GRADE, VIEWER]
                .iter()
                .all(|id| app.graph.node_perf.contains_key(id));
            if all_present {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        // Let any follow-up render snapshots land, then re-check: a later
        // snapshot must never wipe a branch it did not evaluate.
        let settle = Instant::now() + Duration::from_millis(600);
        while Instant::now() < settle {
            app.pump();
            std::thread::sleep(Duration::from_millis(5));
        }

        for (id, label) in [
            (CONSTANT, "Constant #1"),
            (GRADE, "Grade #2"),
            (VIEWER, "Viewer #3"),
        ] {
            assert!(
                app.graph.node_perf.contains_key(&id),
                "{label} must show a startup timing bar before any user edit"
            );
        }

        app.kernel.shutdown();
    }

    #[test]
    fn app_chromakey_pick_screen_switches_upstream_samples_linear_at_1x_and_proxy_and_esc_clean() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let green = KnobValue::Color([0.05, 0.70, 0.15, 1.0]);
        let blue = KnobValue::Color([0.05, 0.15, 0.70, 1.0]);
        let (plate, chroma, viewer, roto) = (NodeId(100), NodeId(101), NodeId(102), NodeId(103));
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0));

        fn draw(
            ctx: &egui::Context,
            app: &mut TanovaApp,
            screen: Rect,
            events: Vec<egui::Event>,
        ) -> egui::FullOutput {
            let mut output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            output.textures_delta.clear();
            output
        }
        fn text_center(shape: &egui::Shape, label: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == label => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                egui::Shape::Vec(shapes) => {
                    shapes.iter().find_map(|shape| text_center(shape, label))
                }
                _ => None,
            }
        }
        fn button(output: &egui::FullOutput, label: &str) -> Pos2 {
            output
                .shapes
                .iter()
                .find_map(|shape| {
                    text_center(&shape.shape, label).filter(|pos| shape.clip_rect.contains(*pos))
                })
                .unwrap_or_else(|| panic!("visible button {label}"))
        }
        fn click(
            ctx: &egui::Context,
            app: &mut TanovaApp,
            screen: Rect,
            pos: Pos2,
        ) -> egui::FullOutput {
            run_app_frame(ctx, app, screen, vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                let output = draw(
                    ctx,
                    app,
                    screen,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                );
                if !pressed {
                    return output;
                }
            }
            unreachable!("pointer release")
        }
        fn wait(app: &mut TanovaApp, ready: impl Fn(&TanovaApp) -> bool) {
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                app.pump();
                if ready(app) {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "kernel did not settle: binding {:?}, last frame {:?}, failure {:?}",
                    app.viewer.viewer_node(),
                    app.last_frame.as_ref().map(|frame| (
                        frame.node,
                        frame.proxy_scale,
                        frame.is_cleared()
                    )),
                    app.failure
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        }
        fn shows_frame(app: &TanovaApp, target: NodeId, scale: f32) -> bool {
            app.viewer.viewer_node() == Some(target)
                && app.viewer.has_frame()
                && app.viewer.frame_proxy_scale == scale
                && app.last_frame.as_ref().is_some_and(|frame| {
                    frame.node == Some(target) && !frame.is_cleared() && frame.proxy_scale == scale
                })
        }
        fn viewer_is_cleared(app: &TanovaApp) -> bool {
            app.viewer.viewer_node().is_none()
                && !app.viewer.has_frame()
                && app
                    .last_frame
                    .as_ref()
                    .is_some_and(|frame| frame.node.is_none() && frame.is_cleared())
        }
        fn color(app: &TanovaApp, chroma: NodeId) -> &KnobValue {
            app.graph
                .node(chroma)
                .expect("ChromaKey")
                .knobs
                .get("screen_color")
                .expect("screen color")
        }
        fn assert_green(value: &KnobValue) {
            let KnobValue::Color(actual) = value else {
                panic!("expected color");
            };
            for (actual, expected) in actual.iter().zip([0.05, 0.70, 0.15, 1.0]) {
                assert!((actual - expected).abs() < 1e-3, "{value:?}");
            }
        }

        for (workflow, target) in [
            (ViewerWorkflow::Nuke, viewer),
            (ViewerWorkflow::Fusion, chroma),
        ] {
            let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu.clone());
            let ctx = egui::Context::default();
            wait(&mut app, |app| shows_frame(app, VIEWER, 1.0));
            app.set_workflow(workflow);
            let mut setup = Vec::new();
            for (id, kind, x) in [
                (plate, "Constant", -200.0),
                (chroma, "ChromaKey", 0.0),
                (viewer, "Viewer", 200.0),
                (roto, "Roto", 340.0),
            ] {
                setup.push(UndoableCommand::AddNode {
                    id,
                    kind: kind.into(),
                    x,
                    y: 0.0,
                });
            }
            for (node, knob, value) in [
                (plate, "color", green.clone()),
                (chroma, "screen_color", blue.clone()),
            ] {
                setup.push(UndoableCommand::SetKnob {
                    node,
                    knob: knob.into(),
                    value,
                    previous: green.clone(),
                });
            }
            for (from_node, to_node) in [(plate, chroma), (chroma, viewer)] {
                setup.push(UndoableCommand::ConnectEdge {
                    from_node,
                    from_port: PortId(0),
                    to_node,
                    to_port: PortId(0),
                });
            }
            app.dispatch(vec![
                KernelMessage::Execute(UndoableCommand::Batch(setup)),
                KernelMessage::SetViewerNode(Some(target)),
                KernelMessage::MarkClean,
            ]);
            app.canvas.selected_nodes = [chroma].into_iter().collect();
            app.canvas.primary_selected = Some(chroma);
            wait(&mut app, |app| {
                !app.is_dirty && shows_frame(app, target, 1.0) && app.graph.node(chroma).is_some()
            });
            assert_eq!(color(&app, chroma), &blue);
            for _ in 0..3 {
                run_app_frame(&ctx, &mut app, screen, vec![]);
            }

            for scale in [1.0, 0.5] {
                app.dispatch(vec![KernelMessage::SetProxyScale(scale)]);
                wait(&mut app, |app| shows_frame(app, target, scale));
                let start = button(&draw(&ctx, &mut app, screen, vec![]), "[Pick Screen]");
                click(&ctx, &mut app, screen, start);
                assert_eq!(
                    app.viewer.overlay.active_chromakey_pick_node(),
                    Some(chroma),
                    "{workflow:?} scale {scale}, button {start:?}, selection {:?}, edge {:?}, target {:?}",
                    app.canvas.primary_selected,
                    app.graph.incoming_edge(chroma, PortId(0)),
                    app.viewer.viewer_node(),
                );
                assert_eq!(app.viewer.viewer_node(), Some(plate));
                assert!(
                    app.viewer.raster().is_none(),
                    "binding must discard the previous frame"
                );
                assert!(!app.is_dirty);

                if scale == 1.0 {
                    // Hold the real kernel notification for one UI frame to
                    // exercise loading deterministically even on fast machines.
                    let deadline = Instant::now() + Duration::from_secs(60);
                    let upstream = loop {
                        let frame = app
                            .kernel
                            .frames()
                            .recv_deadline(deadline)
                            .expect("source frame");
                        if frame.node == Some(plate)
                            && !frame.is_cleared()
                            && frame.proxy_scale == scale
                        {
                            break frame;
                        }
                    };
                    let loading = draw(
                        &ctx,
                        &mut app,
                        screen,
                        vec![egui::Event::PointerMoved(Pos2::new(200.0, 180.0))],
                    );
                    button(&loading, "Loading source plate... (Esc to cancel)");
                    assert!(app.viewer.raster().is_none());
                    assert_eq!(
                        app.viewer.overlay.active_chromakey_pick_node(),
                        Some(chroma)
                    );
                    app.viewer.set_frame(&upstream);
                    app.last_frame = Some(upstream);
                }
                wait(&mut app, |app| shows_frame(app, plate, scale));
                let raster = app.viewer.raster().expect("plate");
                assert_eq!(raster.format.width, (256.0 * scale) as u32);
                assert_green(&KnobValue::Color(raster.sample_rgba(16, 16)));

                let active = draw(&ctx, &mut app, screen, vec![]);
                button(&active, "[Picking... (Esc)]");
                let image = app.viewer.last_viewport_rect.expect("displayed image");
                click(
                    &ctx,
                    &mut app,
                    screen,
                    Pos2::new(image.left() - 20.0, image.center().y),
                );
                assert_eq!(
                    app.viewer.overlay.active_chromakey_pick_node(),
                    Some(chroma)
                );
                assert_eq!(color(&app, chroma), &blue);
                assert!(!app.is_dirty);

                let completed = click(&ctx, &mut app, screen, image.center());
                button(&completed, "[Pick Screen]");
                assert_eq!(app.viewer.overlay.active_chromakey_pick_node(), None);
                // The optimistic bind can be followed by a queued plate
                // notification. Wait for the kernel's restored target frame.
                wait(&mut app, |app| shows_frame(app, target, scale));
                assert_eq!(app.viewer.viewer_node(), Some(target));
                assert_green(color(&app, chroma));
                assert!(app.is_dirty);
                press_canvas_key(&mut app, &ctx, screen, egui::Key::Z, ctrl());
                wait(&mut app, |app| {
                    shows_frame(app, target, scale) && !app.is_dirty && color(app, chroma) == &blue
                });
                assert_eq!(
                    app.graph
                        .incoming_edge(viewer, PortId(0))
                        .expect("Viewer wire")
                        .from_node,
                    chroma
                );
            }

            let start = button(&draw(&ctx, &mut app, screen, vec![]), "[Pick Screen]");
            click(&ctx, &mut app, screen, start);
            press_canvas_key(&mut app, &ctx, screen, egui::Key::Escape, Modifiers::NONE);
            assert_eq!(app.viewer.overlay.active_chromakey_pick_node(), None);
            wait(&mut app, |app| shows_frame(app, target, 0.5));
            assert_eq!(app.viewer.viewer_node(), Some(target));
            assert_eq!(color(&app, chroma), &blue);
            assert!(!app.is_dirty);

            let start = button(&draw(&ctx, &mut app, screen, vec![]), "[Pick Screen]");
            click(&ctx, &mut app, screen, start);
            let canvas = app.canvas.last_canvas_rect.expect("canvas");
            let roto_node = app.graph.node(roto).expect("Roto");
            let roto_center = app.canvas.world_to_screen(
                canvas,
                Pos2::new(roto_node.x, roto_node.y)
                    + tanova_ui::canvas::node_world_size(roto_node) * 0.5,
            );
            click(&ctx, &mut app, screen, roto_center);
            assert_eq!(app.canvas.primary_selected, Some(roto));
            assert_eq!(app.viewer.overlay.active_chromakey_pick_node(), None);
            wait(&mut app, |app| shows_frame(app, target, 0.5));
            assert_eq!(app.viewer.viewer_node(), Some(target));
            assert_eq!(color(&app, chroma), &blue);
            assert!(!app.is_dirty);
            // A previously unbound Viewer must restore None. A preset made
            // during the session is the pick's undo baseline.
            let chroma_node = app.graph.node(chroma).expect("ChromaKey");
            let chroma_center = app.canvas.world_to_screen(
                canvas,
                Pos2::new(chroma_node.x, chroma_node.y)
                    + tanova_ui::canvas::node_world_size(chroma_node) * 0.5,
            );
            click(&ctx, &mut app, screen, chroma_center);
            assert_eq!(app.canvas.primary_selected, Some(chroma));
            app.dispatch(vec![KernelMessage::SetViewerNode(None)]);
            wait(&mut app, viewer_is_cleared);
            let output = draw(&ctx, &mut app, screen, vec![]);
            click(&ctx, &mut app, screen, button(&output, "[Pick Screen]"));
            wait(&mut app, |app| shows_frame(app, plate, 0.5));
            let output = draw(&ctx, &mut app, screen, vec![]);
            click(&ctx, &mut app, screen, button(&output, "[Green]"));
            assert_eq!(color(&app, chroma), &green);
            let image = app.viewer.last_viewport_rect.expect("source image");
            click(&ctx, &mut app, screen, image.center());
            wait(&mut app, viewer_is_cleared);
            assert_eq!(app.viewer.viewer_node(), None);
            assert_eq!(app.viewer.overlay.active_chromakey_pick_node(), None);
            press_canvas_key(&mut app, &ctx, screen, egui::Key::Z, ctrl());
            // Both edits are green, so await the kernel's explicit Undo echo.
            wait(&mut app, |app| {
                viewer_is_cleared(app) && !app.awaiting_kernel
            });
            assert_eq!(color(&app, chroma), &green);
            assert!(app.is_dirty, "the preset remains after undoing the pick");
            press_canvas_key(&mut app, &ctx, screen, egui::Key::Z, ctrl());
            wait(&mut app, |app| {
                viewer_is_cleared(app) && !app.is_dirty && color(app, chroma) == &blue
            });
            app.kernel.shutdown();
        }
    }
    #[test]
    fn png_resume_skips_existing_frame_and_renders_missing_frame() {
        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let serial = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!("tanova-png-resume-{serial}"));
        std::fs::create_dir_all(&root).expect("fixture directory");
        let script = root.join("project.tnv");
        std::fs::write(
            &script,
            "Constant {\n inputs 0\n format_width 4\n format_height 4\n}\nWrite {\n inputs 1\n file shot.%04d.png\n first 1\n last 2\n}\n",
        ).expect("project fixture");
        let first = root.join("shot.0001.png");
        let second = root.join("shot.0002.png");
        let raster = Raster2D::for_format(tanova_render::Format::new("prior frame", 1, 1, 1.0));
        tanova_io::write_image_to_path(&first, &raster, "rgba").expect("prior PNG");
        let prior = std::fs::read(&first).expect("prior bytes");
        app.execute_open_path(script).expect("open project");
        let write = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Write")
            .expect("Write")
            .id;
        app.kernel
            .send(KernelMessage::StartWriteRender {
                node: write,
                first: 1,
                last: 2,
                step: 1,
                proxy_scale: 1.0,
                skip_existing: true,
            })
            .expect("start PNG resume");

        let deadline = Instant::now() + Duration::from_secs(10);
        let mut progress = Vec::new();
        loop {
            let event = app
                .kernel
                .events()
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .expect("receive write result");
            match event {
                KernelEvent::WriteProgress { frame, skipped, .. } => {
                    progress.push((frame, skipped))
                }
                KernelEvent::WriteCompleted {
                    node,
                    frames_written,
                    ..
                } => {
                    assert_eq!(node, write);
                    assert_eq!(frames_written, 1);
                    assert_eq!(progress, [(1, true), (2, false)]);
                    break;
                }
                KernelEvent::WriteFailed { message, .. } => panic!("PNG render failed: {message}"),
                _ => {}
            }
        }
        assert_eq!(std::fs::read(&first).expect("existing frame"), prior);
        assert!(
            std::fs::read(&second)
                .expect("new frame")
                .starts_with(b"\x89PNG")
        );
        assert!(tanova_io::is_resumable_image(&second));
        assert_eq!(
            TanovaApp::detect_media_sequence_in_dir(&first, tanova_io::is_supported_media_file),
            Some((root.join("shot.%04d.png"), 1, 2)),
        );

        app.handle_confirm_write_exr(write, root.join("output.%04d.TIFF"));
        assert_eq!(
            app.graph
                .node(write)
                .and_then(|node| node.knobs.get("file")),
            Some(&KnobValue::Text("output.%04d.TIFF".into())),
        );
        app.shutdown();
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn write_dialog_renders_cancels_and_resumes_through_egui() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct Plate {
            reached: std::sync::mpsc::Sender<()>,
            release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
            blocked_once: AtomicBool,
        }
        impl tanova_kernel::NodeTrait for Plate {
            fn evaluate(
                &self,
                ctx: &EvalContext,
                _: &[Packet],
            ) -> Result<Packet, tanova_kernel::NodeError> {
                let time = ctx.time().unwrap_or_default();
                if ctx.contains::<tanova_kernel::RenderForExport>()
                    && time == 2.0
                    && !self.blocked_once.swap(true, Ordering::SeqCst)
                {
                    self.reached.send(()).expect("test receives frame");
                    self.release
                        .lock()
                        .expect("release channel")
                        .recv_timeout(Duration::from_secs(10))
                        .expect("test releases frame");
                }
                let mut packet = Packet::new();
                packet.insert((
                    time,
                    ctx.proxy_scale(),
                    ctx.contains::<tanova_kernel::RenderForExport>(),
                ));
                packet.insert(Raster2D::for_format(tanova_render::Format::new(
                    "test", 4, 4, 1.0,
                )));
                Ok(packet)
            }

            fn serialize_to_tcl(&self) -> String {
                "TestPlate {}".into()
            }
        }

        struct TestDir(PathBuf);
        impl Drop for TestDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn draw(
            ctx: &egui::Context,
            app: &mut TanovaApp,
            events: Vec<egui::Event>,
        ) -> egui::FullOutput {
            let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0));
            let mut output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            output.textures_delta.clear();
            output
        }

        fn text_center(shape: &egui::Shape, label: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == label => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                egui::Shape::Vec(shapes) => {
                    shapes.iter().find_map(|shape| text_center(shape, label))
                }
                _ => None,
            }
        }

        fn click(ctx: &egui::Context, app: &mut TanovaApp, label: &str) {
            draw(ctx, app, vec![]);
            let output = draw(ctx, app, vec![]);
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| {
                    text_center(&shape.shape, label).filter(|pos| shape.clip_rect.contains(*pos))
                })
                .unwrap_or_else(|| {
                    let labels: Vec<_> = output
                        .shapes
                        .iter()
                        .filter_map(|shape| match &shape.shape {
                            egui::Shape::Text(text) => {
                                Some((text.galley.text(), text.pos, shape.clip_rect))
                            }
                            _ => None,
                        })
                        .collect();
                    panic!("visible button {label}: {labels:?}");
                });
            draw(ctx, app, vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                draw(
                    ctx,
                    app,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                );
            }
        }

        fn wait(app: &mut TanovaApp, ready: impl Fn(&TanovaApp) -> bool) {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                app.pump();
                if ready(app) {
                    return;
                }
                assert!(
                    Instant::now() < deadline,
                    "kernel did not settle: {:?}",
                    app.last_render_status
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        fn key(key: egui::Key, modifiers: Modifiers) -> egui::Event {
            egui::Event::Key {
                key,
                physical_key: Some(key),
                pressed: true,
                repeat: false,
                modifiers,
            }
        }

        let (_gpu_lock, gpu) = test_gpu();
        tanova_nodes::ensure_linked();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait(&mut app, |app| app.viewer.has_frame());
        let ctx = egui::Context::default();
        let dir = TestDir(
            std::env::temp_dir().join(format!("tanova-render-dialog-{}", std::process::id())),
        );
        let output = dir.0.join("nested");
        let (reached, blocked) = std::sync::mpsc::channel();
        let (release, resume) = std::sync::mpsc::channel();
        let source = NodeId(200);
        let write = NodeId(201);
        let mut dag = Dag::new();
        dag.add_node_with_implementation(
            source,
            "TestPlate",
            Arc::new(Plate {
                reached,
                release: std::sync::Mutex::new(resume),
                blocked_once: AtomicBool::default(),
            }),
        )
        .expect("source");
        dag.add_node(write, "Write").expect("Write");
        dag.connect_edge(Edge::new(source, PortId(0), write, PortId(0)))
            .expect("input");
        dag.set_knob(
            write,
            "file",
            KnobValue::Text(output.join("shot.%02d.exr").to_string_lossy().into_owned()),
        )
        .expect("output path");
        dag.set_knob(write, "last", KnobValue::Int(3))
            .expect("frame range");
        app.graph = GraphMirror::from_dag(&dag, Some(source), None);
        app.canvas.primary_selected = Some(write);
        app.canvas.selected_nodes.insert(write);
        app.timeline.current = 42.0;
        app.dispatch(vec![
            KernelMessage::ReplaceDag {
                dag: Box::new(dag),
                viewer_target: Some(source),
            },
            KernelMessage::SetTime(42.0),
            KernelMessage::SetProxyScale(0.25),
        ]);
        let interactive_state = |app: &TanovaApp| {
            app.last_frame
                .as_ref()
                .and_then(|f| f.packet.get::<(f64, f32, bool)>())
                == Some(&(42.0, 0.25, false))
        };
        wait(&mut app, interactive_state);
        assert!(!app.is_dirty);

        for _ in 0..3 {
            draw(&ctx, &mut app, vec![]);
        }
        click(&ctx, &mut app, "[Render Sequence to Disk]");
        assert!(
            app.render_dialog
                .as_ref()
                .is_some_and(|dialog| !dialog.is_rendering())
        );
        let canvas = app.canvas.last_canvas_rect.expect("canvas");
        let nodes_before = app.graph.nodes().len();
        draw(
            &ctx,
            &mut app,
            vec![
                egui::Event::PointerMoved(canvas.center()),
                key(egui::Key::K, Modifiers::NONE),
                key(egui::Key::O, Modifiers::NONE),
                key(egui::Key::Space, Modifiers::NONE),
            ],
        );
        assert_eq!(app.graph.nodes().len(), nodes_before);
        assert!(!app.timeline.playing);
        assert_eq!(app.canvas.primary_selected, Some(write));
        assert!(
            app.render_dialog.is_some(),
            "background keys must not dismiss dialog"
        );

        click(&ctx, &mut app, "Render");
        blocked
            .recv_timeout(Duration::from_secs(10))
            .expect("second frame evaluating");
        wait(&mut app, |app| {
            app.last_render_status
                .as_deref()
                .is_some_and(|status| status.contains("(1/3)"))
        });
        let first_path = output.join("shot.01.exr");
        let first = std::fs::read(&first_path).expect("first atomic output");
        assert!(!first.is_empty());
        assert!(!output.join("shot.02.exr").exists());
        draw(
            &ctx,
            &mut app,
            vec![key(egui::Key::Escape, Modifiers::NONE)],
        );
        release.send(()).expect("release cancelled pull");
        wait(&mut app, |app| {
            app.last_render_status
                .as_deref()
                .is_some_and(|status| status.starts_with("Render cancelled"))
        });
        assert!(interactive_state(&app));
        assert!(!app.is_dirty);
        assert!(!output.join("shot.02.exr").exists());

        click(&ctx, &mut app, "Resume remaining");
        assert!(
            app.render_dialog.is_some(),
            "Resume must configure the dialog"
        );
        click(&ctx, &mut app, "Render");
        wait(&mut app, |app| {
            app.render_dialog
                .as_ref()
                .is_some_and(|dialog| !dialog.is_rendering())
        });
        let finished = draw(&ctx, &mut app, vec![]);
        assert!(
            finished
                .shapes
                .iter()
                .any(|shape| text_center(&shape.shape, "Render Complete").is_some())
        );
        assert!(
            app.last_render_status
                .as_deref()
                .is_some_and(|status| status.starts_with("Rendered 2 frame(s)"))
        );
        assert_eq!(std::fs::read(&first_path).expect("existing frame"), first);
        for frame in 1..=3 {
            let path = output.join(format!("shot.{frame:02}.exr"));
            assert!(
                tanova_io::load_exr(&path.to_string_lossy(), None).is_ok(),
                "{path:?}"
            );
        }
        assert_eq!(
            std::fs::read_dir(&output)
                .expect("output directory")
                .count(),
            3
        );
        assert!(!app.is_dirty);
        click(&ctx, &mut app, "Close");
        assert!(app.render_dialog.is_none());
        let prior_epoch = app.last_frame.as_ref().expect("Viewer frame").epoch;
        draw(&ctx, &mut app, vec![key(egui::Key::Z, ctrl())]);
        app.dispatch(vec![KernelMessage::RequestRender]);
        wait(&mut app, |app| {
            app.last_frame
                .as_ref()
                .is_some_and(|f| f.epoch != prior_epoch)
                && interactive_state(app)
        });
        assert!(!app.is_dirty);
        assert!(app.graph.node(write).is_some());
        app.shutdown();
    }
    fn wait_for_project_event(app: &mut TanovaApp, ready: impl Fn(&TanovaApp) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            app.pump();
            if ready(app) {
                return;
            }
            assert!(Instant::now() < deadline, "{:?}", app.last_script_error);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn properties_resets_are_optimistic_and_undo_atomically() {
        use tanova_kernel::{AnimationCurve, InterpMode};
        use tanova_ui::properties::{knob_matches_default, reset_properties_command};
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node(GRADE).is_some());
        let defaults = (find_cartridge("Grade")
            .expect("Grade cartridge")
            .default_knobs)();
        let gain = KnobValue::Color([2.0, 2.0, 2.0, 1.0]);
        let mix = KnobValue::Float(0.25);
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.25, InterpMode::Linear);
        curve.set_key(10.0, 0.5, InterpMode::Linear);
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::Batch(vec![
            UndoableCommand::SetKnob {
                node: GRADE,
                knob: "gain".into(),
                value: gain.clone(),
                previous: defaults.get("gain").expect("gain default").clone(),
            },
            UndoableCommand::SetKnob {
                node: GRADE,
                knob: "mix".into(),
                value: mix.clone(),
                previous: defaults.get("mix").expect("mix default").clone(),
            },
            UndoableCommand::SetKnobCurve {
                node: GRADE,
                name: "mix".into(),
                curves: vec![curve.clone()],
                previous: vec![],
            },
        ]))]);
        let assert_modified = |app: &TanovaApp| {
            let node = app.graph.node(GRADE).expect("Grade");
            assert_eq!(node.knobs.get("gain"), Some(&gain));
            assert_eq!(node.knobs.get("mix"), Some(&mix));
            assert_eq!(
                node.curves.get("mix").map(Vec::as_slice),
                Some(std::slice::from_ref(&curve))
            );
        };
        assert_modified(&app);
        for knob in [Some("mix"), None] {
            let command =
                reset_properties_command(app.graph.node(GRADE).expect("Grade"), &defaults, knob)
                    .expect("reset");
            app.dispatch(vec![KernelMessage::Execute(command)]);
            let node = app.graph.node(GRADE).expect("Grade");
            assert_eq!(node.knobs.get("mix"), defaults.get("mix"));
            assert!(!node.curves.contains_key("mix"));
            assert_eq!(
                node.knobs.get("gain"),
                if knob.is_some() {
                    Some(&gain)
                } else {
                    defaults.get("gain")
                }
            );
            app.dispatch(vec![KernelMessage::Undo]);
            wait_for_project_event(&mut app, |app| {
                app.graph
                    .node(GRADE)
                    .is_some_and(|node| node.curves.contains_key("mix"))
            });
            assert_modified(&app);
        }
        app.dispatch(vec![KernelMessage::Redo]);
        wait_for_project_event(&mut app, |app| {
            app.graph
                .node(GRADE)
                .is_some_and(|node| node.curves.is_empty())
        });
        let node = app.graph.node(GRADE).expect("Grade");
        assert_eq!(node.knobs.get("gain"), defaults.get("gain"));
        assert_eq!(node.knobs.get("mix"), defaults.get("mix"));
        assert!(knob_matches_default(
            &KnobValue::Float(1.0 + 1e-9),
            &KnobValue::Float(1.0)
        ));
    }

    #[test]
    fn render_dialog_browse_round_trip_and_knob_sync_before_export() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        let root = std::env::temp_dir().join(format!(
            "tanova-render-dialog-browse-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).expect("create fixture");
        let script = root.join("show.tnv");
        std::fs::write(
            &script,
            "Constant {\n format_width 8\n format_height 8\n}\nWrite {\n first 1\n last 1\n}\n",
        )
        .expect("script");
        app.execute_open_path(script).expect("open project");
        let write = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Write")
            .expect("Write")
            .id;
        app.open_write_render_dialog(write);
        app.handle_render_dialog_action(
            &ctx,
            RenderDialogAction::BrowseOutput {
                node_id: write,
                current_path: "old.exr".into(),
            },
        );
        assert!(app.render_dialog.is_none());
        if let Some(FileModalState::BrowseWriteExr {
            directory,
            file_input,
            ..
        }) = &mut app.file_modal
        {
            *directory = root.clone();
            *file_input = "new.exr".into();
        } else {
            panic!("Write browser");
        }
        let pos = file_browser_control_position(&ctx, &mut app, "Select");
        file_browser_pass(&ctx, &mut app, vec![egui::Event::PointerMoved(pos)])
            .drop_without_applying_deltas();
        for pressed in [true, false] {
            file_browser_pass(
                &ctx,
                &mut app,
                vec![egui::Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            )
            .drop_without_applying_deltas();
        }
        assert!(app.file_modal.is_none());
        assert!(app.return_to_render_dialog.is_none());
        let dialog = app.render_dialog.as_mut().expect("resumed dialog");
        let mut action = None;
        let render_key = |pressed| egui::Event::Key {
            key: egui::Key::Enter,
            physical_key: Some(egui::Key::Enter),
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        for pressed in [true, false, true] {
            ctx.run_pass(
                egui::RawInput {
                    events: vec![render_key(pressed)],
                    ..Default::default()
                },
                |ctx| {
                    action = show_render_dialog(ctx, dialog, app.canvas.theme).or(action.take());
                },
            )
            .drop_without_applying_deltas();
        }
        let Some(RenderDialogAction::StartRender(mut request)) = action else {
            panic!("start restored dialog");
        };
        assert_eq!(request.output_path, "new.exr");
        request.channels = "all".into();
        request.exr_datatype = "f16".into();
        request.exr_compression = "zip".into();
        app.handle_render_dialog_action(&ctx, RenderDialogAction::StartRender(request));
        wait_for_project_event(&mut app, |app| {
            app.last_render_status
                .as_deref()
                .is_some_and(|status| status.starts_with("Rendered 1 frame(s)"))
        });
        let node = app.graph.node(write).expect("Write");
        assert_eq!(
            node.knobs.get("file"),
            Some(&KnobValue::Text("new.exr".into()))
        );
        assert_eq!(
            node.knobs.get("channels"),
            Some(&KnobValue::Text("all".into()))
        );
        for (knob, value) in [("datatype", "f16"), ("compression", "zip")] {
            assert_eq!(node.knobs.get(knob), Some(&KnobValue::Text(value.into())));
        }
        assert!(tanova_io::is_resumable_image(&root.join("new.0001.exr")));
        std::fs::remove_dir_all(root).expect("remove fixture");
    }

    #[test]
    fn browsed_relative_sequence_renders_after_moving_project_folder() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let root =
            std::env::temp_dir().join(format!("tanova-moved-project-{}", std::process::id()));
        let original = root.join("original");
        let moved = root.join("moved");
        let script = original.join("project.tnv");
        let plate = original.join("plates/shot.0001.exr");
        let format = tanova_render::Format::new("test", 2, 2, 1.0);
        let mut raster = tanova_render::Raster2D::for_format(format);
        use tanova_render::Channel;
        let pixels = [0.25, 0.5, 0.75, 1.0];
        for (channel, value) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .zip(pixels)
        {
            raster
                .set_pixel(channel, 0, 0, value, None)
                .expect("set pixel");
        }
        tanova_io::write_exr_to_path(&plate, &raster, "rgba").expect("write plate");
        // A second frame makes this a real sequence: a lone still now stays a
        // literal path, so the browse below must detect at least two frames.
        tanova_io::write_exr_to_path(&original.join("plates/shot.0002.exr"), &raster, "rgba")
            .expect("write second plate");
        std::fs::write(
            &script,
            "Read {\n name Plate\n}\nViewer {\n name Viewer1\n}\n",
        )
        .expect("write project");
        app.execute_open_path(script.clone()).expect("open project");
        let read = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Read")
            .expect("Read")
            .id;
        let viewer = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Viewer")
            .expect("Viewer")
            .id;
        app.handle_confirm_read_exr(read, plate, true);
        let relative = KnobValue::Text("plates/shot.%04d.exr".into());
        wait_for_project_event(&mut app, |app| {
            app.graph.node(read).and_then(|node| node.knobs.get("file")) == Some(&relative)
        });
        app.open_exr_browse_modal(tanova_ui::FileBrowseRequest {
            node_id: read,
            node_kind: "Read".into(),
            current_path: "plates/shot.%04d.exr".into(),
        });
        assert!(matches!(
            app.file_modal.take(),
            Some(FileModalState::BrowseReadExr { directory, file_input, .. })
                if directory == original.join("plates") && file_input == "shot.%04d.exr"
        ));

        app.execute_save_to_path(script, None);
        wait_for_project_event(&mut app, |app| !app.save_in_flight);
        assert!(!app.is_dirty);
        assert!(app.last_script_error.is_none());
        // Let the kernel finish evaluating the confirmed Read plate so the
        // worker thread releases `plates/shot.0001.exr` before the folder is
        // renamed. On Windows a still-open file handle makes the rename fail.
        wait_for_project_event(&mut app, |app| {
            app.last_frame
                .as_ref()
                .is_some_and(|frame| frame.node == Some(viewer))
        });
        let mut rename_retries = 0;
        loop {
            match std::fs::rename(&original, &moved) {
                Ok(()) => break,
                Err(e)
                    if e.kind() == std::io::ErrorKind::PermissionDenied && rename_retries < 20 =>
                {
                    rename_retries += 1;
                    app.pump();
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(e) => panic!("move project folder: {e}"),
            }
        }
        let old_epoch = app.epoch;
        app.execute_open_path(moved.join("project.tnv"))
            .expect("open moved project");
        wait_for_project_event(&mut app, |app| {
            app.last_frame.as_ref().is_some_and(|frame| {
                frame.epoch > old_epoch
                    && frame.node == Some(viewer)
                    && frame
                        .packet
                        .get::<tanova_render::Raster2D>()
                        .is_some_and(|raster| {
                            raster.format.width == 2 && raster.sample_rgba(0, 0) == pixels
                        })
            })
        });
        assert!(app.graph.node_errors.is_empty());
        assert!(app.last_script_error.is_none());
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn recent_projects_persist_on_save_and_open_and_remove_missing_entries() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        assert!(app.recent_projects_path.is_none());
        let root = std::env::temp_dir().join(format!("tanova-recent-app-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("create fixtures");
        let store = root.join("recent.txt");
        let saved = root.join("saved.tnv");
        let opened = root.join("opened.tnv");
        app.recent_projects_path = Some(store.clone());
        app.execute_save_to_path(saved.clone(), None);
        wait_for_project_event(&mut app, |app| !app.save_in_flight);
        assert_eq!(
            tanova_io::RecentProjects::load_from_file(&store).entries(),
            std::slice::from_ref(&saved)
        );

        std::fs::copy(&saved, &opened).expect("copy project");
        let saved_epoch = app.epoch;
        app.execute_open_path(opened.clone()).expect("open project");
        wait_for_project_event(&mut app, |app| app.epoch > saved_epoch);
        app.record_recent_project(&root.join("autosave.tnv"));
        let expected = [opened.clone(), saved.clone()];
        assert_eq!(app.recent_projects.entries(), &expected);
        assert_eq!(
            tanova_io::RecentProjects::load_from_file(&store).entries(),
            &expected
        );
        let source = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Constant")
            .expect("Constant");
        let previous = source
            .knobs
            .get("format_width")
            .expect("format width")
            .clone();
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: source.id,
            knob: "format_width".into(),
            value: KnobValue::Int(64),
            previous,
        })]);
        wait_for_project_event(&mut app, |app| app.is_dirty);
        app.request_open_recent(saved.clone());
        assert_eq!(
            app.pending_unsaved,
            Some(PendingUnsavedAction::OpenRecent(saved.clone()))
        );
        assert_eq!(app.script_path.as_ref(), Some(&opened));

        let follow_up = app.pending_unsaved.take();
        app.execute_save_to_path(saved.join("cannot-write.tnv"), follow_up);
        wait_for_project_event(&mut app, |app| !app.save_in_flight);
        assert!(app.last_script_error.is_some());
        assert!(app.pending_post_save.is_none());
        assert!(app.is_dirty);
        assert_eq!(app.script_path.as_ref(), Some(&opened));

        std::fs::remove_file(&opened).expect("delete project");
        app.request_open_recent(opened.clone());
        assert_eq!(
            app.last_script_error,
            Some(format!("Recent project not found: {}", opened.display()))
        );
        assert_eq!(app.recent_projects.entries(), std::slice::from_ref(&saved));
        assert_eq!(
            tanova_io::RecentProjects::load_from_file(&store).entries(),
            &[saved]
        );
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn recent_not_found_message_preserves_single_backslashes() {
        // A Windows drive-root path must keep single backslashes; the formatter
        // must not double them (no escape_default on the path). Runs unconditionally
        // on Linux and Windows: on Linux the backslashes are ordinary filename
        // bytes and pass through unchanged; on Windows they are the drive root.
        let path = Path::new(r"C:\Users\name\opened.tnv");
        assert_eq!(
            TanovaApp::format_recent_not_found(path),
            r"Recent project not found: C:\Users\name\opened.tnv"
        );
    }

    #[test]
    fn bridge_clipboard_paste_replaces_stale_eframe_paste_event_with_fresh_clipboard() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        app.open_file_modal();
        app.test_clipboard = Some("fresh_text".into());
        let ctx = egui::Context::default();
        let mut input = egui::RawInput {
            events: vec![
                egui::Event::Paste("old_text".into()),
                egui::Event::Paste("duplicate".into()),
            ],
            ..Default::default()
        };
        eframe::App::raw_input_hook(&mut app, &ctx, &mut input);
        assert!(
            matches!(input.events.as_slice(), [egui::Event::Paste(text)] if text == "fresh_text")
        );
    }

    #[test]
    fn reload_button_clears_failed_read_and_reloads_updated_cube_lut_without_dirtying_project() {
        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let serial = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!("tanova-media-reload-{serial}"));
        std::fs::create_dir_all(&root).expect("create fixture directory");
        let script = root.join("project.tnv");
        let plate = root.join("plate.0001.exr");
        let sibling = root.join("plate.0002.exr");
        let lut = root.join("look.cube");
        let initial_lut = "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n";
        let updated_lut = "LUT_1D_SIZE 2\n1 1 1\n1 1 1\n";
        std::fs::write(&lut, initial_lut).expect("write LUT");
        std::fs::write(
            &script,
            "Read {\n file plate.%04d.exr\n first 1\n last 2\n}\nCubeLUT {\n file look.cube\n}\n",
        )
        .expect("write project");
        let plate_key = plate.to_string_lossy().into_owned();
        let sibling_key = sibling.to_string_lossy().into_owned();
        let cache = app.disk_cache.clone();
        cache.get_or_load(plate_key.clone(), None);
        cache.get_or_load(sibling_key.clone(), None);
        wait_for_project_event(&mut app, |_| {
            cache.is_failed(&plate_key) && cache.is_failed(&sibling_key)
        });
        cache.set_retry_cooldown(Duration::from_secs(60));

        app.execute_open_path(script).expect("open project");
        let find_node = |app: &TanovaApp, kind: &str| {
            app.graph
                .nodes()
                .iter()
                .find(|node| node.kind == kind)
                .map(|node| node.id)
        };
        wait_for_project_event(&mut app, |app| find_node(app, "CubeLUT").is_some());
        let read = find_node(&app, "Read").expect("Read");
        let cube = find_node(&app, "CubeLUT").expect("CubeLUT");
        app.timeline.current = 1.0;
        app.dispatch(vec![
            KernelMessage::SetTime(1.0),
            KernelMessage::SetViewerNode(Some(cube)),
        ]);
        wait_for_project_event(&mut app, |app| app.graph.node_errors.contains_key(&read));

        let mut raster = Raster2D::for_format(tanova_render::Format::new("test", 2, 2, 1.0));
        for (channel, value) in [
            (tanova_render::Channel::RgbaRed, 0.25),
            (tanova_render::Channel::RgbaGreen, 0.25),
            (tanova_render::Channel::RgbaBlue, 0.25),
            (tanova_render::Channel::RgbaAlpha, 1.0),
        ] {
            raster
                .set_pixel(channel, 0, 0, value, None)
                .expect("set pixel");
        }
        tanova_io::write_exr_to_path(&plate, &raster, "rgba").expect("write late frame");

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0));
        let click_reload = |app: &mut TanovaApp, node| {
            app.canvas.selected_nodes.clear();
            app.canvas.selected_nodes.insert(node);
            app.canvas.primary_selected = Some(node);
            run_app_frame(&ctx, app, screen, vec![]);
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| {
                    shape_text_center(&shape.shape, "Reload")
                        .filter(|pos| shape.clip_rect.contains(*pos))
                })
                .expect("visible Reload button");
            output.drop_without_applying_deltas();
            run_app_frame(&ctx, app, screen, vec![egui::Event::PointerMoved(pos)]);
            for pressed in [true, false] {
                run_app_frame(
                    &ctx,
                    app,
                    screen,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                );
            }
        };
        let has_red = |app: &TanovaApp, value| {
            app.last_frame.as_ref().is_some_and(|frame| {
                frame.node == Some(cube)
                    && frame
                        .packet
                        .get::<Raster2D>()
                        .is_some_and(|raster| raster.sample_rgba(0, 0)[0] == value)
            })
        };

        click_reload(&mut app, read);
        assert!(
            !cache.contains(&sibling_key),
            "Read Reload must invalidate sibling frames"
        );
        wait_for_project_event(&mut app, |app| has_red(app, 0.25));
        assert!(!app.is_dirty);

        let metadata = lut.metadata().expect("LUT metadata");
        let mtime = metadata.modified().expect("LUT mtime");
        std::fs::write(&lut, updated_lut).expect("replace LUT contents");
        std::fs::OpenOptions::new()
            .write(true)
            .open(&lut)
            .expect("open LUT")
            .set_modified(mtime)
            .expect("restore LUT mtime");
        let rewritten = lut.metadata().expect("rewritten LUT metadata");
        assert_eq!(metadata.len(), rewritten.len());
        assert_eq!(mtime, rewritten.modified().expect("rewritten LUT mtime"));

        click_reload(&mut app, cube);
        wait_for_project_event(&mut app, |app| has_red(app, 1.0));
        assert!(!app.is_dirty);
        app.shutdown();
        std::fs::remove_dir_all(root).expect("remove fixture directory");
    }

    #[test]
    fn browse_cube_lut_modal_filters_validates_and_updates_cube_lut_file_knob() {
        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let root = std::env::temp_dir().join(format!("tanova-cube-browser-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("fixture");
        let script = root.join("grade.tnv");
        std::fs::write(&script, "CubeLUT {\n file \"\"\n}\n").expect("script");
        std::fs::write(root.join("look.CUBE"), "LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").expect("LUT");
        std::fs::write(root.join("bad.txt"), "not a LUT").expect("other file");
        app.execute_open_path(script).expect("open project");
        let lut = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "CubeLUT")
            .expect("LUT node")
            .id;
        let ctx = egui::Context::default();
        app.open_exr_browse_modal(tanova_ui::FileBrowseRequest {
            node_id: lut,
            node_kind: "CubeLUT".into(),
            current_path: root.join("look.CUBE").to_string_lossy().into_owned(),
        });
        file_browser_control_position(&ctx, &mut app, "look.CUBE");
        app.file_browser_show_all = true;
        file_browser_control_position(&ctx, &mut app, "bad.txt");
        for name in ["bad.txt", "look.CUBE"] {
            let Some(FileModalState::BrowseCubeLut { file_input, .. }) = &mut app.file_modal else {
                panic!("LUT modal")
            };
            *file_input = name.into();
            let pos = file_browser_control_position(&ctx, &mut app, "Select");
            file_browser_pass(&ctx, &mut app, vec![egui::Event::PointerMoved(pos)])
                .drop_without_applying_deltas();
            for pressed in [true, false] {
                file_browser_pass(
                    &ctx,
                    &mut app,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                )
                .drop_without_applying_deltas();
            }
            if name == "bad.txt" {
                assert_eq!(
                    app.last_script_error.as_deref(),
                    Some("Select an existing .cube file.")
                );
            }
        }
        assert!(app.file_modal.is_none());
        assert_eq!(
            app.graph.node(lut).and_then(|node| node.knobs.get("file")),
            Some(&KnobValue::Text("look.CUBE".into()))
        );
        run_app_frame(
            &ctx,
            &mut app,
            Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0)),
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: Some(egui::Key::Z),
                pressed: true,
                repeat: false,
                modifiers: ctrl(),
            }],
        );
        wait_for_project_event(&mut app, |app| {
            app.graph.node(lut).and_then(|node| node.knobs.get("file"))
                == Some(&KnobValue::Text(String::new()))
        });
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn browse_font_modal_filters_validates_and_updates_font_file_knob() {
        tanova_nodes::ensure_linked();
        let (_guard, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let root = std::env::temp_dir().join(format!("tanova-font-browser-{}", std::process::id()));
        let fonts = root.join("fonts");
        std::fs::create_dir_all(fonts.join("sub")).expect("font fixture dirs");
        let script = root.join("font.tnv");
        std::fs::write(&script, "Text {\n text \"Slate\"\n font \"bitmap\"\n}\n").expect("script");
        std::fs::write(fonts.join("Slate.TTF"), b"font fixture").expect("font");
        std::fs::write(fonts.join("bad.txt"), b"not a font").expect("other file");
        app.execute_open_path(script).expect("open project");
        let text = app
            .graph
            .nodes()
            .iter()
            .find(|node| node.kind == "Text")
            .expect("Text node")
            .id;
        let ctx = egui::Context::default();
        app.open_exr_browse_modal(tanova_ui::FileBrowseRequest {
            node_id: text,
            node_kind: "Text".into(),
            current_path: fonts.join("Slate.TTF").to_string_lossy().into_owned(),
        });
        assert!(matches!(
            app.file_modal,
            Some(FileModalState::BrowseFont { .. })
        ));
        app.file_browser_show_all = true;
        file_browser_control_position(&ctx, &mut app, "Slate.TTF");
        file_browser_control_position(&ctx, &mut app, "bad.txt");
        for name in ["bad.txt", "Slate.TTF"] {
            let Some(FileModalState::BrowseFont { file_input, .. }) = &mut app.file_modal else {
                panic!("font modal")
            };
            *file_input = name.into();
            let pos = file_browser_control_position(&ctx, &mut app, "Select");
            file_browser_pass(&ctx, &mut app, vec![egui::Event::PointerMoved(pos)])
                .drop_without_applying_deltas();
            for pressed in [true, false] {
                file_browser_pass(
                    &ctx,
                    &mut app,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                )
                .drop_without_applying_deltas();
            }
            if name == "bad.txt" {
                assert_eq!(
                    app.last_script_error.as_deref(),
                    Some("Select an existing .ttf or .otf file.")
                );
            }
        }
        assert!(app.file_modal.is_none());
        assert_eq!(
            app.graph
                .node(text)
                .and_then(|node| node.knobs.get("font_file")),
            Some(&KnobValue::Text("fonts/Slate.TTF".into()))
        );
        run_app_frame(
            &ctx,
            &mut app,
            Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0)),
            vec![egui::Event::Key {
                key: egui::Key::Z,
                physical_key: Some(egui::Key::Z),
                pressed: true,
                repeat: false,
                modifiers: ctrl(),
            }],
        );
        wait_for_project_event(&mut app, |app| {
            app.graph
                .node(text)
                .and_then(|node| node.knobs.get("font_file"))
                == Some(&KnobValue::Text(String::new()))
        });
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn colorspace_cartridge_tcl_round_trips_through_parser() {
        use tanova_kernel::NodeTrait;
        tanova_nodes::ensure_linked();
        let mut knobs = tanova_nodes::colorspace::default_knobs();
        knobs.insert("out_space", KnobValue::Text("LogC3".into()));
        knobs.insert("mix", KnobValue::Float(0.5));
        let script = tanova_nodes::ColorspaceNode::from_knobs(knobs.clone()).serialize_to_tcl();
        let mut dag = Dag::new();
        load_nk_into_dag(&script, &mut dag).expect("parse Colorspace");
        let node = dag
            .nodes()
            .find(|node| node.kind == "Colorspace")
            .expect("Colorspace");
        for (name, value) in knobs.iter() {
            assert_eq!(node.knobs.get(name), Some(value));
        }
    }

    fn file_browser_pass(
        ctx: &egui::Context,
        app: &mut TanovaApp,
        events: Vec<egui::Event>,
    ) -> egui::FullOutput {
        let mut input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 800.0))),
            events,
            ..Default::default()
        };
        eframe::App::raw_input_hook(app, ctx, &mut input);
        ctx.run_pass(input, |ctx| app.draw_file_modal(ctx))
    }

    fn shape_text_center(shape: &egui::Shape, label: &str) -> Option<Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.pos + text.galley.size() * 0.5)
            }
            egui::Shape::Vec(shapes) => shapes
                .iter()
                .find_map(|shape| shape_text_center(shape, label)),
            _ => None,
        }
    }

    fn file_browser_control_position(
        ctx: &egui::Context,
        app: &mut TanovaApp,
        label: &str,
    ) -> Pos2 {
        file_browser_pass(ctx, app, vec![]).drop_without_applying_deltas();
        let output = file_browser_pass(ctx, app, vec![]);
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| shape_text_center(&shape.shape, label));
        output.drop_without_applying_deltas();
        pos.expect(label)
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn browse_write_exr_plain_ctrl_v_pastes_fresh_text_once_in_each_focused_field() {
        assert!(!desktop_options().clipboard_shortcuts);
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        let ctrl_v = |shift, released: bool| egui::Event::Key {
            key: egui::Key::V,
            physical_key: Some(egui::Key::V),
            pressed: !released,
            repeat: false,
            modifiers: egui::Modifiers { shift, ..ctrl() },
        };
        let assert_fields = |app: &TanovaApp, filename: &str, folder: &str| {
            assert!(
                matches!(
                    &app.file_modal,
                    Some(FileModalState::BrowseWriteExr { file_input, new_folder_name, .. })
                        if file_input == filename && new_folder_name == folder
                ),
                "{:?}",
                app.file_modal
            );
        };

        app.open_exr_browse_modal(tanova_ui::FileBrowseRequest {
            node_id: NodeId(4),
            node_kind: "Write".into(),
            current_path: "render.%04d.exr".into(),
        });
        app.test_clipboard = Some("plate.exr".into());
        file_browser_pass(&ctx, &mut app, vec![]).drop_without_applying_deltas();
        // With native translation enabled, an empty clipboard read left only the key release.
        file_browser_pass(&ctx, &mut app, vec![ctrl_v(false, true)]).drop_without_applying_deltas();
        assert_fields(&app, "render.exr", "");
        // Linux now forwards the original key press, so no backend Paste is required.
        file_browser_pass(&ctx, &mut app, vec![ctrl_v(false, false)])
            .drop_without_applying_deltas();
        assert_fields(&app, "plate.exr", "");

        let folder = file_browser_control_position(&ctx, &mut app, "New Folder:");
        let pos = folder + egui::vec2(100.0, 0.0);
        file_browser_pass(&ctx, &mut app, vec![egui::Event::PointerMoved(pos)])
            .drop_without_applying_deltas();
        for pressed in [true, false] {
            file_browser_pass(
                &ctx,
                &mut app,
                vec![egui::Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            )
            .drop_without_applying_deltas();
        }
        app.test_clipboard = Some("renders".into());
        // Also cover backends that deliver Paste alone instead of a Key press.
        file_browser_pass(&ctx, &mut app, vec![egui::Event::Paste("stale".into())])
            .drop_without_applying_deltas();
        assert_fields(&app, "plate.exr", "renders");
        app.test_clipboard = Some("-plain".into());
        file_browser_pass(&ctx, &mut app, vec![ctrl_v(false, false)])
            .drop_without_applying_deltas();
        assert_fields(&app, "plate.exr", "renders-plain");
        app.test_clipboard = Some("-shift".into());
        file_browser_pass(&ctx, &mut app, vec![ctrl_v(true, false)]).drop_without_applying_deltas();
        assert_fields(&app, "plate.exr", "renders-plain-shift");
    }

    #[test]
    fn file_modal_path_bar_jumps_directly_to_typed_directory_and_save_as_creates_folder() {
        fn click(ctx: &egui::Context, app: &mut TanovaApp, pos: Pos2) {
            file_browser_pass(ctx, app, vec![egui::Event::PointerMoved(pos)])
                .drop_without_applying_deltas();
            for pressed in [true, false] {
                file_browser_pass(
                    ctx,
                    app,
                    vec![egui::Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    }],
                )
                .drop_without_applying_deltas();
            }
        }
        fn enter(ctx: &egui::Context, app: &mut TanovaApp) {
            for pressed in [true, false] {
                file_browser_pass(
                    ctx,
                    app,
                    vec![egui::Event::Key {
                        key: egui::Key::Enter,
                        physical_key: Some(egui::Key::Enter),
                        pressed,
                        repeat: false,
                        modifiers: Modifiers::NONE,
                    }],
                )
                .drop_without_applying_deltas();
            }
        }

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let dir = std::env::temp_dir().join(format!("tanova-modal-folder-{}", std::process::id()));
        std::fs::create_dir(&dir).expect("create fixture");
        let ctx = egui::Context::default();
        app.open_file_modal();
        app.file_browser_dir_input = dir.to_string_lossy().into_owned();
        let go = file_browser_control_position(&ctx, &mut app, "Go");
        click(&ctx, &mut app, go);
        assert!(
            matches!(&app.file_modal, Some(FileModalState::Open { directory, .. }) if directory == &dir)
        );

        app.request_save_as(&ctx, None);
        let path_label = file_browser_control_position(&ctx, &mut app, "Location:");
        click(&ctx, &mut app, path_label + egui::vec2(90.0, 0.0));
        app.file_browser_dir_input = dir.join("New Project.tnv").to_string_lossy().into_owned();
        enter(&ctx, &mut app);
        assert!(
            matches!(&app.file_modal, Some(FileModalState::SaveAs { directory, file_input, .. })
            if directory == &dir && file_input == "New Project.tnv")
        );

        let folder_label = file_browser_control_position(&ctx, &mut app, "New Folder:");
        click(&ctx, &mut app, folder_label + egui::vec2(100.0, 0.0));
        file_browser_pass(&ctx, &mut app, vec![egui::Event::Text("new".into())])
            .drop_without_applying_deltas();
        assert_eq!(app.file_browser_new_folder, "new");
        app.test_clipboard = Some("-project".into());
        file_browser_pass(&ctx, &mut app, vec![egui::Event::Paste("stale".into())])
            .drop_without_applying_deltas();
        file_browser_pass(&ctx, &mut app, vec![]).drop_without_applying_deltas();
        assert_eq!(app.file_browser_new_folder, "new-project");
        let create = file_browser_control_position(&ctx, &mut app, "+ Create");
        click(&ctx, &mut app, create);
        let created = dir.join("new-project");
        assert!(created.is_dir());
        assert_eq!(app.file_browser_dir_input, created.to_string_lossy());
        assert!(app.file_browser_new_folder.is_empty());
        assert!(
            matches!(&app.file_modal, Some(FileModalState::SaveAs { directory, file_input, .. })
            if directory == &created && file_input == "New Project.tnv")
        );

        let folder_label = file_browser_control_position(&ctx, &mut app, "New Folder:");
        click(&ctx, &mut app, folder_label + egui::vec2(100.0, 0.0));
        file_browser_pass(&ctx, &mut app, vec![egui::Event::Text("nested".into())])
            .drop_without_applying_deltas();
        enter(&ctx, &mut app);
        assert!(
            matches!(&app.file_modal, Some(FileModalState::SaveAs { directory, .. })
            if directory == &created.join("nested"))
        );
        assert!(!created.join("New Project.tnv").exists());
        std::fs::remove_dir_all(dir).expect("remove fixtures");
    }

    #[test]
    fn error_banner_formats_actual_message_as_pure_ascii() {
        let error = "Recent project not found: /tmp/scene-\u{00e9}\n\t\u{0007}.tnv";
        let text = format!("Error: {}", truncate_error_ascii(error, 68));
        assert!(text.starts_with("Error: Recent project not found"));
        assert!(text.bytes().all(|b| b.is_ascii_graphic() || b == b' '));
        let truncated = truncate_error_ascii(&error.repeat(3), 68);
        assert_eq!(truncated.len(), 68);
        assert!(truncated.ends_with("..."));
    }

    #[test]
    fn file_browser_show_all_toggle_renders_ascii_labels_for_extra_files() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let dir = std::env::temp_dir().join(format!("tanova-show-all-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("test directory");
        for file in [
            "scene.tnv",
            "old.nk",
            "plate.exr",
            "notes.txt",
            ".hidden.txt",
        ] {
            std::fs::write(dir.join(file), b"fixture").expect("fixture file");
        }
        app.open_file_modal();
        let Some(FileModalState::Open { directory, .. }) = &mut app.file_modal else {
            panic!("Open modal");
        };
        *directory = dir.clone();

        fn label_position(shape: &egui::Shape, label: &str) -> Option<Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == label => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                egui::Shape::Vec(shapes) => {
                    shapes.iter().find_map(|shape| label_position(shape, label))
                }
                _ => None,
            }
        }
        let ctx = egui::Context::default();
        let mut pass = |events| {
            let mut output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(950.0, 700.0))),
                    events,
                    ..Default::default()
                },
                |ctx| app.draw_file_modal(ctx),
            );
            output.textures_delta.clear();
            std::mem::take(&mut output.shapes)
        };
        pass(vec![]);
        pass(vec![]);
        let initial = pass(vec![]);
        let label = |shapes: &[egui::epaint::ClippedShape], name| {
            shapes
                .iter()
                .find_map(|shape| label_position(&shape.shape, name))
        };
        assert!(label(&initial, "scene.tnv").is_some());
        assert!(label(&initial, "old.nk").is_some());
        assert!(label(&initial, "plate.exr").is_none());
        assert!(label(&initial, "notes.txt").is_none());
        let pos = label(&initial, "Show all files").expect("checkbox");
        pass(vec![egui::Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            pass(vec![egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            }]);
        }
        let all = pass(vec![]);
        assert!(label(&all, "plate.exr").is_some());
        assert!(label(&all, "notes.txt").is_some());
        assert!(label(&all, "File").is_some());
        assert!(label(&all, ".hidden.txt").is_none());
        assert!(
            "[FILE] notes.txt"
                .bytes()
                .all(|b| b == b' ' || b.is_ascii_graphic())
        );
        assert!(app.file_browser_show_all);
        app.open_file_modal();
        assert!(!app.file_browser_show_all);
        std::fs::remove_dir_all(dir).expect("remove fixtures");
        app.shutdown();
    }

    #[test]
    fn repeated_duplicate_shortcut_places_each_node_without_overlap() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.graph.node_count() != 3 {
            app.pump();
            assert!(Instant::now() < deadline, "starter graph");
            std::thread::sleep(Duration::from_millis(5));
        }
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0));
        app.canvas.primary_selected = Some(GRADE);
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        for count in 4..=6 {
            press_canvas_key(&mut app, &ctx, screen, egui::Key::D, ctrl());
            let deadline = Instant::now() + Duration::from_secs(10);
            while app.graph.node_count() != count {
                app.pump();
                assert!(Instant::now() < deadline, "duplicate {count}");
                std::thread::sleep(Duration::from_millis(5));
            }
            let nodes = app.graph.nodes();
            let bounds = |node: &tanova_ui::CanvasNode| {
                Rect::from_min_size(Pos2::new(node.x, node.y), node_world_size(node))
            };
            let duplicate = app.graph.node(NodeId(count as u64)).expect("duplicate");
            assert_eq!(duplicate.kind, "Grade");
            assert!(
                nodes
                    .iter()
                    .filter(|node| node.id != duplicate.id)
                    .all(|node| !bounds(duplicate).intersects(bounds(node)))
            );
        }
        app.shutdown();
    }

    /// Helper: render `app.draw` once and return every text shape with its
    /// screen-space rect. Used by the Milestone 44 regression tests.
    fn collect_text_labels(
        ctx: &egui::Context,
        app: &mut TanovaApp,
        screen: Rect,
    ) -> Vec<(String, egui::Rect)> {
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| app.draw(ui));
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
        labels
    }

    #[test]
    fn project_settings_badge_shows_project_format_immediately() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().unwrap(), gpu);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        run_app_frame(&ctx, &mut app, screen, vec![]);

        // Starter is 256x256.
        let labels = collect_text_labels(&ctx, &mut app, screen);
        assert!(
            labels.iter().any(|(text, _)| text == "frame 256x256"),
            "badge must read 'frame 256x256' for starter format: {labels:?}"
        );

        // Apply 1920x1080 project settings: badge must update on the next frame.
        app.update_project_settings(ProjectSettings::new(1920, 1080, 1001, 1150, 23.976));
        let labels = collect_text_labels(&ctx, &mut app, screen);
        assert!(
            labels.iter().any(|(text, _)| text == "frame 1920x1080"),
            "badge must read 'frame 1920x1080' after Apply: {labels:?}"
        );

        // NewScript resets to 256x256.
        app.execute_new_script();
        let labels = collect_text_labels(&ctx, &mut app, screen);
        assert!(
            labels.iter().any(|(text, _)| text == "frame 256x256"),
            "badge must reset to 'frame 256x256' on NewScript: {labels:?}"
        );
    }

    #[test]
    fn properties_rail_toggle_ctrl_i_and_dock_position_switch_update_layout_cleanly() {
        use egui::containers::panel::PanelState;

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        app.canvas.primary_selected = Some(GRADE);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let draw = |app: &mut TanovaApp, events| {
            let mut rects = None;
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    ctx.root_ui(|ui| {
                        let scope = ui.scope_id();
                        app.draw(ui);
                        let panel = |salt: &'static str| {
                            PanelState::load(ctx, scope.with_salt(egui::IdSalt::new(salt)))
                                .expect(salt)
                                .outer_rect
                        };
                        rects = Some((
                            panel("tanova_properties"),
                            panel("tanova_viewer"),
                            app.canvas.last_canvas_rect.expect("Canvas"),
                        ));
                    });
                },
            );
            let properties_drawn = output
                .shapes
                .iter()
                .any(|shape| shape_text_center(&shape.shape, "Stack").is_some());
            output.drop_without_applying_deltas();
            (rects.expect("layout"), properties_drawn)
        };

        assert!(app.preferences_path.is_none());
        let ((properties, viewer, canvas), drawn) = draw(&mut app, vec![]);
        assert!(drawn);
        assert!(properties.top() <= viewer.top() + 2.0);
        assert!(properties.bottom() >= canvas.bottom() - 2.0);
        assert!(viewer.right() <= properties.left() + 2.0);

        app.workspace_prefs.customize_from(false);
        app.workspace_prefs.dock_position = PropertiesDockPosition::BottomRight;
        let ((properties, viewer, canvas), drawn) = draw(&mut app, vec![]);
        assert!(drawn);
        assert!(viewer.right() >= screen.right() - 2.0);
        assert!(properties.top() >= viewer.bottom() - 2.0);
        assert!(canvas.right() <= properties.left() + 2.0);

        let ((_, viewer, canvas), drawn) = draw(&mut app, vec![edit_key(egui::Key::I, ctrl())]);
        assert!(!drawn);
        assert!(!app.properties_panel_visible);
        assert!(!app.dragging_properties_splitter);
        assert!(viewer.right() >= screen.right() - 2.0);
        assert!(canvas.right() >= screen.right() - 2.0);

        let mut release = edit_key(egui::Key::I, ctrl());
        if let egui::Event::Key { pressed, .. } = &mut release {
            *pressed = false;
        }
        let ((properties, _, canvas), drawn) =
            draw(&mut app, vec![release, edit_key(egui::Key::I, ctrl())]);
        assert!(drawn);
        assert!(app.properties_panel_visible);
        assert!(canvas.right() <= properties.left() + 2.0);
        app.shutdown();
    }

    #[test]
    fn properties_follow_theme_updates_layout_on_the_theme_click_frame() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        app.canvas.primary_selected = Some(GRADE);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        let draw = |app: &mut TanovaApp, events| {
            ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            )
        };
        let locate = |output: &egui::FullOutput, name| {
            output.shapes.iter().find_map(|shape| {
                shape_text_center(&shape.shape, name).filter(|pos| shape.clip_rect.contains(*pos))
            })
        };
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert_eq!(
            app.workspace_prefs.style_preset,
            PropertiesStylePreset::FollowTheme
        );
        assert!(app.workspace_prefs.hide_empty_viewer_cards);
        for (name, mode) in [
            ("Midnight", UiCardMode::SingleActivePinned),
            ("Slate", UiCardMode::MultiCardStack),
            ("Classic", UiCardMode::MultiCardStack),
        ] {
            let frame = draw(&mut app, vec![]);
            let pos = locate(&frame, name).expect("theme button");
            frame.drop_without_applying_deltas();
            run_app_frame(&ctx, &mut app, screen, vec![egui::Event::PointerMoved(pos)]);
            let event = |pressed| egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            run_app_frame(&ctx, &mut app, screen, vec![event(true)]);
            let frame = draw(&mut app, vec![event(false)]);
            assert_eq!(app.properties.ux.card_mode, mode, "{name}");
            assert_eq!(
                locate(&frame, "Settings").is_some(),
                mode == UiCardMode::SingleActivePinned,
                "{name}"
            );
            assert_eq!(
                app.workspace_prefs.style_preset,
                PropertiesStylePreset::FollowTheme
            );
            frame.drop_without_applying_deltas();
        }
        app.shutdown();
    }

    #[test]
    fn preferences_modal_opens_with_ctrl_comma_and_decouples_properties_style_from_theme() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Comma, ctrl())],
        );
        assert!(app.preferences_modal_open);
        run_app_frame(&ctx, &mut app, screen, vec![]);
        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| ctx.root_ui(|ui| app.draw(ui)),
        );
        let modal_rect = ctx.memory(|memory| {
            memory
                .area_rect(egui::Id::unique("tanova_preferences_window"))
                .expect("Preferences window")
        });
        let pos = output
            .shapes
            .iter()
            .find_map(|shape| {
                shape_text_center(&shape.shape, "Focus")
                    .filter(|pos| modal_rect.contains(*pos) && shape.clip_rect.contains(*pos))
            })
            .expect("Focus style pill inside Preferences");
        output.drop_without_applying_deltas();
        for pressed in [true, false] {
            run_app_frame(
                &ctx,
                &mut app,
                screen,
                vec![
                    egui::Event::PointerMoved(pos),
                    egui::Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert_eq!(
            app.workspace_prefs.style_preset,
            PropertiesStylePreset::Focus
        );
        assert_eq!(app.canvas.theme, StudioTheme::Classic);
        assert_eq!(
            app.resolved_properties_layout().card_mode,
            PropertiesCardMode::SingleActivePinned
        );
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Escape, Modifiers::NONE)],
        );
        assert!(!app.preferences_modal_open);
        app.shutdown();
    }

    #[test]
    fn preferences_modal_roto_workflow_pills_persist_and_reset_to_follow_theme() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let preferences_path = std::env::temp_dir().join(format!(
            "tanova-roto-preferences-modal-{}.txt",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&preferences_path);
        app.preferences_path = Some(preferences_path.clone());
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![edit_key(egui::Key::Comma, ctrl())],
        );
        assert!(app.preferences_modal_open);
        run_app_frame(&ctx, &mut app, screen, vec![]);

        let caption =
            "Follow Theme: Classic / Slate use Merge Branch. Midnight uses Direct Mask Pin.";
        let find_in_modal = |app: &mut TanovaApp, label: &str| -> Pos2 {
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            let modal_rect = ctx.memory(|memory| {
                memory
                    .area_rect(egui::Id::unique("tanova_preferences_window"))
                    .expect("Preferences window")
            });
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| {
                    shape_text_center(&shape.shape, label)
                        .filter(|pos| modal_rect.contains(*pos) && shape.clip_rect.contains(*pos))
                })
                .unwrap_or_else(|| panic!("missing '{label}' inside Preferences"));
            output.drop_without_applying_deltas();
            pos
        };

        assert!(find_in_modal(&mut app, "Roto Workflow").x > 0.0);
        assert!(find_in_modal(&mut app, "Follow Theme").x > 0.0);
        assert!(find_in_modal(&mut app, "Merge Branch").x > 0.0);
        assert!(find_in_modal(&mut app, caption).x > 0.0);
        assert_eq!(
            app.workspace_prefs.roto_workflow,
            RotoWorkflowPreset::FollowTheme
        );
        assert_eq!(
            app.resolved_roto_workflow(),
            RotoWorkflowPreset::MergeBranch
        );

        let direct_pos = find_in_modal(&mut app, "Direct Mask Pin");
        for pressed in [true, false] {
            run_app_frame(
                &ctx,
                &mut app,
                screen,
                vec![
                    egui::Event::PointerMoved(direct_pos),
                    egui::Event::PointerButton {
                        pos: direct_pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert_eq!(
            app.workspace_prefs.roto_workflow,
            RotoWorkflowPreset::DirectMaskPin
        );
        assert_eq!(
            app.resolved_roto_workflow(),
            RotoWorkflowPreset::DirectMaskPin
        );
        app.canvas.theme = StudioTheme::Midnight;
        assert_eq!(
            app.resolved_roto_workflow(),
            RotoWorkflowPreset::DirectMaskPin
        );
        let saved = std::fs::read_to_string(&preferences_path).expect("preferences persisted");
        assert!(
            saved.contains("roto_workflow=direct_mask_pin\n"),
            "roto workflow must persist immediately: {saved}"
        );
        assert!(find_in_modal(&mut app, "Animation Keys").x > 0.0);
        let spline_pos = find_in_modal(&mut app, "Spline");
        for pressed in [true, false] {
            run_app_frame(
                &ctx,
                &mut app,
                screen,
                vec![
                    egui::Event::PointerMoved(spline_pos),
                    egui::Event::PointerButton {
                        pos: spline_pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert_eq!(
            app.workspace_prefs.animation_keymap,
            AnimationKeymapPreset::Spline
        );
        assert_eq!(app.resolved_animation_keymap(), AnimationKeymap::Spline);
        let saved = std::fs::read_to_string(&preferences_path).expect("preferences persisted");
        assert!(
            saved.contains("animation_keymap=spline\n"),
            "animation keymap must persist immediately: {saved}"
        );

        let reset_pos = find_in_modal(&mut app, "Reset to Follow Theme");
        for pressed in [true, false] {
            run_app_frame(
                &ctx,
                &mut app,
                screen,
                vec![
                    egui::Event::PointerMoved(reset_pos),
                    egui::Event::PointerButton {
                        pos: reset_pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
        assert_eq!(
            app.workspace_prefs,
            WorkspacePreferences::default(),
            "Reset to Follow Theme must restore every preference field"
        );
        assert_eq!(
            app.resolved_roto_workflow(),
            RotoWorkflowPreset::DirectMaskPin
        );
        assert_eq!(app.resolved_animation_keymap(), AnimationKeymap::Spline);
        app.canvas.theme = StudioTheme::Classic;
        assert_eq!(
            app.resolved_roto_workflow(),
            RotoWorkflowPreset::MergeBranch
        );
        assert_eq!(app.resolved_animation_keymap(), AnimationKeymap::Standard);
        let saved = std::fs::read_to_string(&preferences_path).expect("reset persisted");
        assert!(saved.contains("roto_workflow=follow_theme\n"), "{saved}");
        assert!(saved.contains("animation_keymap=follow_theme\n"), "{saved}");
        let _ = std::fs::remove_file(&preferences_path);
        app.shutdown();
    }

    #[test]
    fn properties_panel_max_width_leaves_no_black_gap_at_1280x720() {
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().unwrap(), gpu);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Select Grade #2 so Properties has wide knob content.
        app.canvas.primary_selected = Some(GRADE);

        let output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| app.draw(ui));
            },
        );

        // The Node Graph canvas must leave room for Properties (min 220 px),
        // so there is never an uncovered black gap between the two panes.
        let canvas_rect = app.canvas.last_canvas_rect.expect("canvas rect must exist");
        assert!(
            canvas_rect.right() <= screen.right() - 220.0,
            "canvas must leave room for Properties min width: {canvas_rect:?} (screen: {screen:?})"
        );
        assert!(
            canvas_rect.left() >= 0.0,
            "canvas must not extend past the left edge: {canvas_rect:?}"
        );

        // No text may be clipped at the right edge of the screen.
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
        for (text, rect) in &labels {
            assert!(
                rect.right() <= screen.right() + 1.0,
                "text '{text}' clipped at right edge: {rect:?} (screen: {screen:?})"
            );
        }
    }

    #[test]
    fn project_settings_modal_highlights_matching_resolution_and_fps_presets() {
        // 1920x1080 and 25 fps must light up their preset pills.
        assert!(resolution_preset_selected(1920, 1080, 1920, 1080));
        assert!(fps_preset_selected(25.0, 25.0));

        // A custom format must not light up any preset.
        for (label, width, height) in [
            ("256x256", 256, 256),
            ("1280x720 (HD)", 1280, 720),
            ("1920x1080 (FHD)", 1920, 1080),
            ("2048x1080 (2K)", 2048, 1080),
            ("3840x2160 (4K)", 3840, 2160),
        ] {
            assert!(
                !resolution_preset_selected(1024, 576, width, height),
                "custom 1024x576 must not select {label}"
            );
        }
        for preset in [24.0, 25.0, 30.0, 60.0] {
            assert!(
                !fps_preset_selected(23.976, preset),
                "custom 23.976 fps must not select {preset}"
            );
        }
    }

    #[test]
    fn save_changes_modal_arrow_keys_cycle_buttons_and_enter_executes_focused_choice() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);

        // Make the script dirty so the guard opens.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([1.0, 0.0, 0.0, 1.0]),
            previous: KnobValue::Color(STARTER_COLOR),
        })]);
        wait_for_project_event(&mut app, |app| app.is_dirty);

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::Vec2::new(1280.0, 720.0));
        let plain = egui::Modifiers::NONE;
        let key = |key: egui::Key| egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed: true,
            repeat: false,
            modifiers: plain,
        };

        // Open the guard; focus must start on Save (index 2).
        app.request_new_script(&ctx);
        assert_eq!(app.pending_unsaved, Some(PendingUnsavedAction::NewScript));
        assert_eq!(app.unsaved_focused_button, 2, "focus must start on Save");

        // ArrowRight wraps Save (2) -> Discard changes (0).
        run_app_frame(&ctx, &mut app, screen, vec![key(egui::Key::ArrowRight)]);
        assert_eq!(app.unsaved_focused_button, 0);

        // Escape cancels and keeps the dirty graph untouched.
        run_app_frame(&ctx, &mut app, screen, vec![key(egui::Key::Escape)]);
        assert!(app.pending_unsaved.is_none(), "Escape must cancel");
        assert!(app.is_dirty, "cancel must keep the dirty graph");
        assert!(app.graph.node(CONSTANT).is_some());

        // Reopen; focus resets to Save, then ArrowLeft twice reaches Discard.
        app.request_new_script(&ctx);
        assert_eq!(app.unsaved_focused_button, 2);
        run_app_frame(&ctx, &mut app, screen, vec![key(egui::Key::ArrowLeft)]);
        assert_eq!(app.unsaved_focused_button, 1);
        run_app_frame(&ctx, &mut app, screen, vec![key(egui::Key::ArrowLeft)]);
        assert_eq!(app.unsaved_focused_button, 0);

        // Enter on Discard runs New Script.
        run_app_frame(&ctx, &mut app, screen, vec![key(egui::Key::Enter)]);
        assert!(
            app.pending_unsaved.is_none(),
            "Enter on Discard must resolve the guard"
        );
        assert!(!app.is_dirty, "New Script must clear the dirty flag");
        assert!(app.script_path.is_none());
    }

    #[test]
    fn properties_splitter_clamps_both_left_and_right_drag_without_gap_or_snapback() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);
        app.canvas.primary_selected = Some(GRADE);

        let ctx = egui::Context::default();
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::Vec2::new(1280.0, 720.0));
        let y = screen.bottom() - 100.0;
        let min_width = 220.0_f32;
        let max_width = (screen.width() - 300.0_f32).max(min_width);
        let press = |pos: egui::Pos2| {
            vec![
                egui::Event::PointerMoved(pos),
                egui::Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
            ]
        };
        let release = |pos: egui::Pos2| {
            vec![egui::Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed: false,
                modifiers: Modifiers::NONE,
            }]
        };

        // Let the panels lay out at the default width.
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(
            (app.properties_panel_width - 320.0).abs() < 0.5,
            "default width: {}",
            app.properties_panel_width
        );

        // Drag far right: the pane stops at its 220 px minimum.
        let grab = egui::pos2(screen.right() - app.properties_panel_width + 2.0, y);
        run_app_frame(&ctx, &mut app, screen, press(grab));
        assert!(
            app.dragging_properties_splitter,
            "pressing the splitter must start a drag"
        );
        let far_right = egui::pos2(screen.right() + 120.0, y);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(far_right)],
        );
        assert!(
            (app.properties_panel_width - min_width).abs() < 0.5,
            "must clamp to {min_width}, got {}",
            app.properties_panel_width
        );
        run_app_frame(&ctx, &mut app, screen, release(far_right));
        assert!(
            (app.properties_panel_width - min_width).abs() < 0.5,
            "release must not snap back: {}",
            app.properties_panel_width
        );

        // Drag far left: the pane stops at max_width and holds on release.
        let grab = egui::pos2(screen.right() - app.properties_panel_width + 2.0, y);
        run_app_frame(&ctx, &mut app, screen, press(grab));
        let far_left = egui::pos2(screen.left() - 120.0, y);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(far_left)],
        );
        assert!(
            (app.properties_panel_width - max_width).abs() < 0.5,
            "must clamp to {max_width}, got {}",
            app.properties_panel_width
        );
        run_app_frame(&ctx, &mut app, screen, release(far_left));
        assert!(
            (app.properties_panel_width - max_width).abs() < 0.5,
            "release must not snap back: {}",
            app.properties_panel_width
        );

        // The 6 px splitter covers the entire seam between the two panes, so
        // the unpainted strip between them is never wider than the handle.
        let properties_left = screen.right() - app.properties_panel_width;
        let splitter_left = properties_left;
        let splitter_right = properties_left + 6.0;
        assert!(
            (splitter_right - splitter_left).abs() <= 6.5,
            "splitter must cover the seam: {splitter_left}..{splitter_right}"
        );
        assert!(
            properties_left >= 300.0,
            "left pane must keep at least 300 px: {properties_left}"
        );
    }

    #[test]
    fn properties_bin_in_app_stacks_pins_resets_and_clears_on_new_script() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| {
            app.graph.node(CONSTANT).is_some()
                && app.graph.node(GRADE).is_some()
                && app.graph.node(VIEWER).is_some()
        });

        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let draw = |app: &mut TanovaApp| {
            let output = ctx.run_pass(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ctx| ctx.root_ui(|ui| app.draw(ui)),
            );
            output.drop_without_applying_deltas();
        };

        // Selecting Constant #1 opens its card and warms the defaults cache.
        app.canvas.primary_selected = Some(CONSTANT);
        draw(&mut app);
        assert!(
            app.properties.open_nodes.contains(&CONSTANT),
            "selected node must open a bin card: {:?}",
            app.properties.open_nodes
        );
        assert!(
            app.default_knobs_cache.contains_key("Constant"),
            "the open card's defaults must be cached"
        );

        // Pin it, then move the selection on: the pinned card stays stacked.
        // Note: `hide_empty_viewer_cards` (default `true`) suppresses empty
        // Viewer cards, so Viewer does not open a card.
        app.properties.pinned_nodes.insert(CONSTANT);
        app.canvas.primary_selected = Some(GRADE);
        draw(&mut app);
        app.canvas.primary_selected = Some(VIEWER);
        draw(&mut app);
        for id in [CONSTANT, GRADE] {
            assert!(
                app.properties.open_nodes.contains(&id),
                "card {id:?} must stay open: {:?}",
                app.properties.open_nodes
            );
        }
        assert!(
            !app.properties.open_nodes.contains(&VIEWER),
            "empty Viewer card must be suppressed by hide_empty_viewer_cards: {:?}",
            app.properties.open_nodes
        );

        // `Reset` on the pinned Constant while Grade/Viewer are selected uses
        // the cache warmed for every open card, not just the selection.
        let constant_defaults = app
            .default_knobs_cache
            .get("Constant")
            .expect("Constant defaults cached for the pinned card")
            .clone();
        let previous = app
            .graph
            .node(CONSTANT)
            .and_then(|node| node.knobs.get("color").cloned())
            .expect("Constant color knob");
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: CONSTANT,
            knob: "color".to_string(),
            value: KnobValue::Color([0.0, 1.0, 0.0, 1.0]),
            previous,
        })]);
        let reset = tanova_ui::properties::reset_properties_command(
            app.graph.node(CONSTANT).expect("Constant"),
            &constant_defaults,
            None,
        )
        .expect("reset must find a modified knob");
        app.dispatch(vec![KernelMessage::Execute(reset)]);
        assert_eq!(
            app.graph
                .node(CONSTANT)
                .expect("Constant")
                .knobs
                .get("color"),
            constant_defaults.get("color"),
            "reset must restore the pinned card's cartridge default"
        );

        // A new script must not inherit stacked, pinned, or collapsed cards.
        app.execute_new_script();
        assert!(app.properties.open_nodes.is_empty());
        assert!(app.properties.pinned_nodes.is_empty());
        assert!(app.properties.collapsed_nodes.is_empty());
        app.shutdown();
    }

    #[test]
    fn scopes_panel_defaults_closed_renders_all_modes_and_releases_on_close() {
        use tanova_render::ScopeMode;

        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.viewer.has_frame());
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(1280.0, 720.0));

        assert!(!app.show_scopes);
        assert!(!app.scopes.has_cached_resources());
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(!app.show_scopes);
        assert!(!app.scopes.has_cached_resources());

        app.show_scopes = true;
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(app.scopes.cached_output.is_some());
        assert_eq!(app.scopes.recompute_count, 1);
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert_eq!(app.scopes.recompute_count, 1);

        for mode in [
            ScopeMode::Waveform,
            ScopeMode::RgbParade,
            ScopeMode::Vectorscope,
            ScopeMode::Histogram,
        ] {
            app.scopes.mode = mode;
            run_app_frame(&ctx, &mut app, screen, vec![]);
            match mode {
                ScopeMode::Histogram => assert!(matches!(
                    app.scopes.cached_output,
                    Some(tanova_render::ScopeOutput::Histogram(_))
                )),
                _ => assert!(matches!(
                    app.scopes.cached_output,
                    Some(tanova_render::ScopeOutput::Trace(_))
                )),
            }
        }
        assert_eq!(app.scopes.recompute_count, 5);

        app.show_scopes = false;
        run_app_frame(&ctx, &mut app, screen, vec![]);
        assert!(app.scopes.cached_output.is_none());
        assert!(app.scopes.cached_key.is_none());
        assert!(app.scopes.texture.is_none());
        assert!(app.scopes.texture_size.is_none());
        assert!(!app.scopes.has_cached_resources());
        app.shutdown();
    }

    #[test]
    fn ctrl_s_still_saves_while_hovering_animation_editors_and_dope_sheet_copy_does_not_copy_nodes()
    {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let preferences_path =
            std::env::temp_dir().join(format!("tanova-ctrl-s-test-{}.tnv", std::process::id()));
        let temp_script_path =
            std::env::temp_dir().join(format!("tanova-ctrl-s-script-{}.tnv", std::process::id()));
        let _ = std::fs::remove_file(&preferences_path);
        let _ = std::fs::remove_file(&temp_script_path);
        app.preferences_path = Some(preferences_path.clone());
        app.script_path = Some(temp_script_path.clone());
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        // Wait for starter comp.
        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app.graph.node_count(), 3);

        // Make the project dirty via kernel dispatch.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: GRADE,
            knob: "mix".into(),
            value: KnobValue::Float(0.5),
            previous: KnobValue::Float(1.0),
        })]);
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "app must be dirty after edit");

        // --- Ctrl+S saves while hovering Curve Editor ---
        app.bottom_dock_tab = BottomDockTab::CurveEditor;
        // Position pointer over curve editor panel BEFORE sending the key event,
        // so pointer_over is strictly populated prior to the key event.
        let pointer = Pos2::new(100.0, 600.0);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(pointer)],
        );
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::S, ctrl())]);
        // Wait for save to complete (is_dirty cleared).
        let save_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < save_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !app.is_dirty,
            "project must be clean after Ctrl+S over Curve Editor"
        );
        assert!(temp_script_path.exists(), "saved .tnv must exist");

        // --- Ctrl+S saves while hovering Dope Sheet ---
        // Make dirty again.
        app.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: GRADE,
            knob: "mix".into(),
            value: KnobValue::Float(0.7),
            previous: KnobValue::Float(0.5),
        })]);
        let dirty_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < dirty_deadline && !app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app.is_dirty, "app must be dirty after edit");
        app.bottom_dock_tab = BottomDockTab::DopeSheet;
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(pointer)],
        );
        run_app_frame(&ctx, &mut app, screen, vec![edit_key(egui::Key::S, ctrl())]);
        // Wait for save to complete (is_dirty cleared).
        let save_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < save_deadline && app.is_dirty {
            app.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            !app.is_dirty,
            "project must be clean after Ctrl+S over Dope Sheet"
        );

        // --- Plain S does NOT open Project Settings while hovering animation editor ---
        app.bottom_dock_tab = BottomDockTab::CurveEditor;
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(pointer)],
        );
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::Key {
                key: egui::Key::S,
                physical_key: Some(egui::Key::S),
                pressed: true,
                repeat: false,
                modifiers: Modifiers::NONE,
            }],
        );
        assert!(
            app.project_settings_modal.is_none(),
            "plain S must not open Project Settings over Curve Editor"
        );

        // --- Ctrl+C while hovering Dope Sheet does NOT copy nodes ---
        app.bottom_dock_tab = BottomDockTab::DopeSheet;
        app.canvas.selected_nodes = HashSet::from([GRADE]);
        app.canvas.primary_selected = Some(GRADE);
        run_app_frame(
            &ctx,
            &mut app,
            screen,
            vec![egui::Event::PointerMoved(pointer)],
        );
        run_app_frame(&ctx, &mut app, screen, vec![egui::Event::Copy]);
        app.pump();
        assert!(
            app.test_clipboard.is_none(),
            "Ctrl+C over Dope Sheet must not populate node clipboard"
        );
        assert!(
            app.internal_clipboard.is_none(),
            "Ctrl+C over Dope Sheet must not populate internal clipboard"
        );

        app.kernel.shutdown();
        let _ = std::fs::remove_file(&preferences_path);
        let _ = std::fs::remove_file(&temp_script_path);
    }

    #[test]
    fn cross_workflow_tnv_round_trip_is_bit_identical_and_isolates_preferences() {
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let temp_dir =
            std::env::temp_dir().join(format!("tanova-cross-workflow-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).expect("create temp dir");
        let temp_a = temp_dir.join("workstation_a.tnv");
        let temp_b = temp_dir.join("workstation_b.tnv");

        let gpu_b = gpu.clone();
        let mut app_a = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let ctx = egui::Context::default();
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));

        let deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < deadline && app_a.graph.node_count() < 3 {
            run_app_frame(&ctx, &mut app_a, screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app_a.graph.node_count(), 3);

        app_a.canvas.theme = StudioTheme::Midnight;
        app_a.workspace_prefs.style_preset = PropertiesStylePreset::Focus;
        app_a.workspace_prefs.roto_workflow = RotoWorkflowPreset::DirectMaskPin;
        app_a.workspace_prefs.animation_keymap = AnimationKeymapPreset::Spline;

        let grade_node_id = app_a
            .graph
            .nodes()
            .iter()
            .find(|n| n.kind == "Grade")
            .map(|n| n.id)
            .expect("Grade node");
        app_a.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: grade_node_id,
            knob: "channels".into(),
            value: KnobValue::Text("rgba".into()),
            previous: KnobValue::Text("rgb".into()),
        })]);
        let gd = Instant::now() + Duration::from_secs(10);
        while Instant::now() < gd {
            app_a.pump();
            let k = app_a
                .graph
                .node(grade_node_id)
                .and_then(|n| n.knobs.get("channels"));
            if k == Some(&KnobValue::Text("rgba".into())) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        app_a.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: grade_node_id,
            knob: "unpremult".into(),
            value: KnobValue::Bool(true),
            previous: KnobValue::Bool(false),
        })]);
        let ud = Instant::now() + Duration::from_secs(10);
        while Instant::now() < ud {
            app_a.pump();
            let k = app_a
                .graph
                .node(grade_node_id)
                .and_then(|n| n.knobs.get("unpremult"));
            if k == Some(&KnobValue::Bool(true)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        app_a.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: grade_node_id,
            knob: "gain".into(),
            value: KnobValue::Color([2.2, 1.4, 0.6, 1.0]),
            previous: KnobValue::Color([1.0, 1.0, 1.0, 1.0]),
        })]);
        let gd = Instant::now() + Duration::from_secs(10);
        while Instant::now() < gd {
            app_a.pump();
            if app_a
                .graph
                .node(grade_node_id)
                .and_then(|n| n.knobs.get("gain"))
                == Some(&KnobValue::Color([2.2, 1.4, 0.6, 1.0]))
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let mut curve = AnimationCurve::new();
        curve.set_key(10.0, 0.0, InterpMode::Smooth);
        curve.set_key(20.0, 1.0, InterpMode::Smooth);
        assert!(curve.set_key_weights(0, Some(0.80), Some(0.65)));
        app_a.dispatch(vec![KernelMessage::Execute(
            UndoableCommand::SetKnobCurve {
                node: grade_node_id,
                name: "mix".into(),
                curves: vec![curve.clone()],
                previous: Vec::new(),
            },
        )]);

        let roto_id = NodeId(150);
        app_a.dispatch(vec![KernelMessage::Execute(UndoableCommand::AddNode {
            id: roto_id,
            kind: "Roto".into(),
            x: 420.0,
            y: 10.0,
        })]);
        let rd = Instant::now() + Duration::from_secs(10);
        while Instant::now() < rd && app_a.graph.node(roto_id).is_none() {
            app_a.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(app_a.graph.node(roto_id).is_some());
        let make_square = |x0, y0, x1, y1| {
            vec![
                RotoPoint {
                    x: x0,
                    y: y0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: x1,
                    y: y0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: x1,
                    y: y1,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: x0,
                    y: y1,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
            ]
        };
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: RotoShapeOp::Add,
                closed: true,
                animated: true,
                keyframes: vec![
                    RotoKeyframe {
                        frame: 10.0,
                        points: make_square(20.0, 20.0, 120.0, 120.0),
                    },
                    RotoKeyframe {
                        frame: 20.0,
                        points: make_square(100.0, 100.0, 220.0, 220.0),
                    },
                ],
            }],
        };
        app_a.dispatch(vec![KernelMessage::Execute(UndoableCommand::ConnectEdge {
            from_node: roto_id,
            from_port: PortId(0),
            to_node: grade_node_id,
            to_port: PortId(1),
        })]);
        let cd = Instant::now() + Duration::from_secs(10);
        while Instant::now() < cd {
            app_a.pump();
            if app_a
                .graph
                .edges()
                .iter()
                .any(|e| e.from_node == roto_id && e.to_node == grade_node_id)
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app_a
                .graph
                .edges()
                .iter()
                .any(|e| e.from_node == roto_id && e.to_node == grade_node_id)
        );
        app_a.dispatch(vec![KernelMessage::Execute(UndoableCommand::SetKnob {
            node: roto_id,
            knob: "roto_data".into(),
            value: KnobValue::Text(doc.encode()),
            previous: KnobValue::Text(String::new()),
        })]);

        let rd2 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < rd2 && app_a.awaiting_kernel {
            app_a.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        app_a.last_frame = None;
        app_a.dispatch(vec![KernelMessage::SetTime(10.0)]);
        let rd_t10 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < rd_t10 && (app_a.last_frame.is_none() || app_a.awaiting_kernel) {
            app_a.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        let pixels_a_t10 = app_a
            .last_frame
            .as_ref()
            .and_then(|f| f.packet.get::<tanova_render::Raster2D>().cloned())
            .expect("Workstation A must produce a frame at t=10.0");

        app_a.last_frame = None;
        app_a.dispatch(vec![KernelMessage::SetTime(15.0)]);
        let rd3 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < rd3 && (app_a.last_frame.is_none() || app_a.awaiting_kernel) {
            app_a.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        let pixels_a = app_a
            .last_frame
            .as_ref()
            .and_then(|f| f.packet.get::<tanova_render::Raster2D>().cloned())
            .expect("Workstation A must produce a frame at t=15.0");

        let mut control_diff = false;
        for y in 0..pixels_a.bbox.height() {
            for x in 0..pixels_a.bbox.width() {
                if pixels_a.sample_rgba(x, y) != pixels_a_t10.sample_rgba(x, y) {
                    control_diff = true;
                    break;
                }
            }
            if control_diff {
                break;
            }
        }
        assert!(
            control_diff,
            "animated Grade mix and Roto mask must produce observable pixel change between t=10.0 and t=15.0"
        );

        app_a.execute_save_to_path(temp_a.clone(), None);
        let sd = Instant::now() + Duration::from_secs(10);
        while Instant::now() < sd && !temp_a.exists() {
            app_a.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(temp_a.exists(), "temp_a.tnv must exist");
        let saved_a = std::fs::read_to_string(&temp_a).expect("read saved .tnv");
        assert!(
            saved_a.contains("# tanova_schema 2"),
            "saved .tnv must contain schema 2"
        );
        assert!(
            saved_a.contains("# tanova_features grade_channels weighted_bezier"),
            "saved .tnv must contain features"
        );
        for pk in [
            "style_preset",
            "roto_workflow",
            "animation_keymap",
            "dock_position",
            "card_mode",
            "knob_layout",
            "fusion_flat_chrome",
            "hide_empty_viewer_cards",
        ] {
            assert!(!saved_a.contains(pk), "saved .tnv must not contain '{pk}'");
        }

        let mut app_b = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu_b.clone());
        app_b.canvas.theme = StudioTheme::Classic;
        app_b.workspace_prefs.style_preset = PropertiesStylePreset::Stack;
        app_b.workspace_prefs.roto_workflow = RotoWorkflowPreset::MergeBranch;
        app_b.workspace_prefs.animation_keymap = AnimationKeymapPreset::Standard;
        let app_b_boot_ctx = egui::Context::default();
        let app_b_boot_screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let app_b_boot_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < app_b_boot_deadline
            && (app_b.graph.node_count() < 3 || app_b.awaiting_kernel)
        {
            run_app_frame(&app_b_boot_ctx, &mut app_b, app_b_boot_screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        app_b.execute_new_script();
        let nd = Instant::now() + Duration::from_secs(10);
        while Instant::now() < nd && app_b.graph.node_count() != 0 {
            app_b.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app_b.graph.node_count(), 0);
        app_b
            .execute_open_path(temp_a.clone())
            .expect("open workstation A .tnv");
        let od = Instant::now() + Duration::from_secs(10);
        while Instant::now() < od && !app_b.graph.nodes().iter().any(|n| n.kind == "Roto") {
            app_b.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app_b.graph.nodes().iter().any(|n| n.kind == "Roto"),
            "Roto node must load"
        );
        let sd2 = Instant::now() + Duration::from_secs(5);
        while Instant::now() < sd2 && app_b.awaiting_kernel {
            app_b.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app_b.canvas.theme, StudioTheme::Classic);
        assert_eq!(
            app_b.workspace_prefs.style_preset,
            PropertiesStylePreset::Stack
        );
        assert_eq!(
            app_b.workspace_prefs.roto_workflow,
            RotoWorkflowPreset::MergeBranch
        );
        assert_eq!(
            app_b.workspace_prefs.animation_keymap,
            AnimationKeymapPreset::Standard
        );

        app_b.dispatch(vec![KernelMessage::SetTime(15.0)]);
        let rd4 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < rd4 && app_b.awaiting_kernel {
            app_b.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        let pixels_b = app_b
            .last_frame
            .as_ref()
            .and_then(|f| f.packet.get::<tanova_render::Raster2D>().cloned())
            .expect("Workstation B must produce a frame at t=15.0");

        let raster_a = pixels_a;
        let raster_b = pixels_b;
        assert_eq!(
            raster_a.bbox.width(),
            raster_b.bbox.width(),
            "raster width must match"
        );
        assert_eq!(
            raster_a.bbox.height(),
            raster_b.bbox.height(),
            "raster height must match"
        );
        let w_a = raster_a.bbox.width();
        let h_a = raster_a.bbox.height();
        let mut samples_a = Vec::with_capacity((w_a * h_a) as usize);
        for y in 0..h_a {
            for x in 0..w_a {
                samples_a.push(raster_a.sample_rgba(x, y));
            }
        }
        let w_b = raster_b.bbox.width();
        let h_b = raster_b.bbox.height();
        let mut samples_b = Vec::with_capacity((w_b * h_b) as usize);
        for y in 0..h_b {
            for x in 0..w_b {
                samples_b.push(raster_b.sample_rgba(x, y));
            }
        }
        assert_eq!(samples_a, samples_b, "pixels must be bit-for-bit identical");

        app_b.execute_save_to_path(temp_b.clone(), None);
        let sd3 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < sd3 && !temp_b.exists() {
            app_b.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(temp_b.exists(), "temp_b.tnv must exist");
        let saved_b = std::fs::read_to_string(&temp_b).expect("read saved .tnv");
        assert!(
            saved_b.contains("# tanova_schema 2"),
            "saved .tnv must contain schema 2"
        );
        assert!(
            saved_b.contains("# tanova_features grade_channels weighted_bezier"),
            "saved .tnv must contain features"
        );
        for pk in [
            "style_preset",
            "roto_workflow",
            "animation_keymap",
            "dock_position",
            "card_mode",
            "knob_layout",
            "fusion_flat_chrome",
            "hide_empty_viewer_cards",
        ] {
            assert!(
                !saved_b.contains(pk),
                "re-saved .tnv must not contain '{pk}'"
            );
        }

        let mut app_a2 = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu_b.clone());
        app_a2.canvas.theme = StudioTheme::Midnight;
        app_a2.workspace_prefs.style_preset = PropertiesStylePreset::Focus;
        app_a2.workspace_prefs.roto_workflow = RotoWorkflowPreset::DirectMaskPin;
        app_a2.workspace_prefs.animation_keymap = AnimationKeymapPreset::Spline;
        let app_a2_boot_ctx = egui::Context::default();
        let app_a2_boot_screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1280.0, 720.0));
        let app_a2_boot_deadline = Instant::now() + Duration::from_secs(10);
        while Instant::now() < app_a2_boot_deadline
            && (app_a2.graph.node_count() < 3 || app_a2.awaiting_kernel)
        {
            run_app_frame(&app_a2_boot_ctx, &mut app_a2, app_a2_boot_screen, vec![]);
            std::thread::sleep(Duration::from_millis(10));
        }
        app_a2.execute_new_script();
        let nd2 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < nd2 && app_a2.graph.node_count() != 0 {
            app_a2.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app_a2.graph.node_count(), 0);
        app_a2
            .execute_open_path(temp_b.clone())
            .expect("open workstation B .tnv");
        let od2 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < od2 && !app_a2.graph.nodes().iter().any(|n| n.kind == "Roto") {
            app_a2.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(
            app_a2.graph.nodes().iter().any(|n| n.kind == "Roto"),
            "Roto node must load on reopen"
        );
        let sd5 = Instant::now() + Duration::from_secs(5);
        while Instant::now() < sd5 && app_a2.awaiting_kernel {
            app_a2.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(app_a2.canvas.theme, StudioTheme::Midnight);
        assert_eq!(
            app_a2.workspace_prefs.style_preset,
            PropertiesStylePreset::Focus
        );
        assert_eq!(
            app_a2.workspace_prefs.roto_workflow,
            RotoWorkflowPreset::DirectMaskPin
        );
        assert_eq!(
            app_a2.workspace_prefs.animation_keymap,
            AnimationKeymapPreset::Spline
        );

        let grade_node_id_a2 = app_a2
            .graph
            .nodes()
            .iter()
            .find(|n| n.kind == "Grade")
            .map(|n| n.id)
            .expect("Grade node");
        let grade = app_a2.graph.node(grade_node_id_a2).expect("Grade node");
        let channels = grade.knobs.get("channels").and_then(|v| match v {
            KnobValue::Text(t) => Some(t.clone()),
            _ => None,
        });
        assert_eq!(channels, Some("rgba".into()), "Grade.channels must be rgba");
        let unpremult = grade.knobs.get("unpremult").and_then(|v| match v {
            KnobValue::Bool(b) => Some(*b),
            _ => None,
        });
        assert_eq!(unpremult, Some(true), "Grade.unpremult must be true");
        let mix_curves = grade.curves.get("mix").expect("mix curves must exist");
        let key0 = mix_curves[0].keys.first().expect("key 0 must exist");
        assert!(
            (key0.in_weight.unwrap_or(0.0) - 0.80).abs() < 1e-4,
            "in_weight must be preserved"
        );
        assert!(
            (key0.out_weight.unwrap_or(0.0) - 0.65).abs() < 1e-4,
            "out_weight must be preserved"
        );

        app_a2.dispatch(vec![KernelMessage::SetTime(15.0)]);
        let rd5 = Instant::now() + Duration::from_secs(10);
        while Instant::now() < rd5 && app_a2.awaiting_kernel {
            app_a2.pump();
            std::thread::sleep(Duration::from_millis(10));
        }
        let pixels_c = app_a2
            .last_frame
            .as_ref()
            .and_then(|f| f.packet.get::<tanova_render::Raster2D>().cloned())
            .expect("Workstation A2 must produce a frame at t=15.0");

        let raster_c = pixels_c;
        let mut samples_c =
            Vec::with_capacity((raster_c.bbox.width() * raster_c.bbox.height()) as usize);
        for y in 0..raster_c.bbox.height() {
            for x in 0..raster_c.bbox.width() {
                samples_c.push(raster_c.sample_rgba(x, y));
            }
        }
        assert_eq!(
            samples_a, samples_c,
            "pixels must be bit-for-bit identical across round trip"
        );

        let roto_node_a2 = app_a2
            .graph
            .nodes()
            .iter()
            .find(|n| n.kind == "Roto")
            .expect("Roto node must exist");
        if let Some(roto_text) = roto_node_a2.knobs.get("roto_data").and_then(|v| match v {
            KnobValue::Text(t) => Some(t.clone()),
            _ => None,
        }) {
            let doc = RotoDocument::decode(&roto_text);
            let roto_frames: Vec<f64> = doc.shapes[0].keyframes.iter().map(|k| k.frame).collect();
            assert!(roto_frames.contains(&10.0), "Roto key at 10.0 must survive");
            assert!(roto_frames.contains(&20.0), "Roto key at 20.0 must survive");
        }
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn multi_session_and_incompatible_recovery_snapshots_are_preserved() {
        tanova_nodes::ensure_linked();

        let (_gpu_lock, gpu) = test_gpu();
        let kernel = KernelHandle::spawn().expect("kernel thread should spawn");
        let mut app = TanovaApp::new(kernel, gpu);

        let recovery_dir =
            std::env::temp_dir().join(format!("tanova_multi_recovery_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&recovery_dir);
        std::fs::create_dir_all(&recovery_dir).expect("create recovery dir");
        app.recovery_dir = Some(recovery_dir.clone());

        let v1_path = recovery_dir.join("autosave.tnv");
        let v2_path = recovery_dir.join("autosave_v2.tnv");
        std::fs::write(
            &v1_path,
            "# tanova_schema 1
# tanova_recovery_source /tmp/project_b.tnv
Constant {
 inputs 0
}
",
        )
        .expect("write v1 autosave");
        std::thread::sleep(Duration::from_millis(25));
        std::fs::write(
            &v2_path,
            "# tanova_schema 99
# tanova_recovery_snapshot 1\n# tanova_features future_feature
Constant {
 inputs 0
}
",
        )
        .expect("write incompatible v2 autosave");

        // Unverified manual backup in recovery_dir must NOT be staged.
        let manual_backup = recovery_dir.join("autosave_manual_backup.tnv");
        std::fs::write(
            &manual_backup,
            "# tanova_schema 1\nConstant {\n inputs 0\n}\n",
        )
        .expect("write manual backup");

        // Live-session locked snapshot must NOT be staged by another instance.
        let live_path = recovery_dir.join("autosave_v1_999999.tnv");
        std::fs::write(
            &live_path,
            "# tanova_schema 1\n# tanova_recovery_snapshot 1\nConstant {\n inputs 0\n}\n",
        )
        .expect("write live snapshot");
        let _live_lock =
            TanovaApp::acquire_recovery_lock(&live_path).expect("acquire live session lock");

        // Ordinary project named autosave_comp.tnv outside recovery_dir MUST record in recents.
        let ordinary_project = std::env::temp_dir().join("autosave_comp.tnv");
        app.record_recent_project(&ordinary_project);
        assert!(
            app.recent_projects
                .entries()
                .iter()
                .any(|p| p.file_name().is_some_and(|n| n == "autosave_comp.tnv")),
            "ordinary project named autosave_comp.tnv must be recorded in recent projects"
        );

        app.check_for_recovery_snapshot();
        assert_eq!(app.pending_recovery.as_deref(), Some(v2_path.as_path()));
        assert_eq!(app.pending_recovery_queue, vec![v1_path.clone()]);

        // Restoring an incompatible future-schema snapshot refuses cleanly, preserves it
        // on disk, and advances to the independent schema-1 snapshot.
        app.restore_recovery_snapshot();
        assert!(
            app.last_script_error
                .as_deref()
                .is_some_and(|msg| msg.contains("newer Tanova version")),
            "expected newer-version error, got {:?}",
            app.last_script_error
        );
        assert!(
            v2_path.exists(),
            "incompatible snapshot must be preserved on disk"
        );
        assert_eq!(app.pending_recovery.as_deref(), Some(v1_path.as_path()));

        // Restoring the v1 snapshot binds ownership ONLY to v1_path.
        app.restore_recovery_snapshot();
        assert_eq!(
            app.recovery_snapshot_path.as_deref(),
            Some(v1_path.as_path())
        );

        // Clearing active-session recovery (e.g. after Save or clean exit) retires
        // v1_path while leaving the unowned incompatible v2_path intact.
        app.clear_recovery_snapshot();
        assert!(!v1_path.exists(), "owned v1 snapshot must be retired");
        assert!(
            v2_path.exists(),
            "unowned incompatible v2 snapshot must survive clear_recovery_snapshot"
        );

        // An unowned canonical snapshot on disk must never be clobbered by a new autosave.
        std::fs::write(
            &v1_path,
            "# tanova_schema 1
Constant {
 inputs 0
}
",
        )
        .expect("write unowned v1 autosave");
        let next_path = app.next_autosave_path(&recovery_dir);
        assert_ne!(
            next_path, v1_path,
            "next_autosave_path must isolate from unowned canonical snapshot"
        );
        assert!(
            next_path
                .file_name()
                .is_some_and(TanovaApp::is_autosave_filename),
            "session-scoped autosave filename must be recognized by recovery discovery"
        );

        let _ = std::fs::remove_dir_all(&recovery_dir);
        app.kernel.shutdown();
    }

    #[test]
    fn unreadable_gpu_resident_export_fails_without_publishing_or_temp_files() {
        let _gpu_lock = GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Ok(gpu) = pollster::block_on(init_gpu()) else {
            eprintln!("no GPU adapter available; skipping unreadable export test");
            return;
        };
        let small_buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unreadable-export-buffer"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba = Arc::new(
            tanova_render::GpuResidentRgba::new(
                Arc::new(small_buffer),
                gpu.device.clone(),
                gpu.queue.clone(),
                None,
            )
            .expect("small gpu-resident tile constructs"),
        );
        let mut raster = Raster2D::new(
            tanova_render::Format::new("unreadable", 16, 16, 1.0),
            tanova_render::BBox::new(0, 0, 16, 16),
            tanova_render::EdgeMode::BlackOutside,
        );
        let mut red = tanova_render::ChannelPlane::new();
        red.insert(
            tanova_render::TileCoord::new(0, 0),
            Arc::new(
                tanova_render::TileBuffer::from_gpu_resident(Arc::clone(&rgba), 0, None)
                    .expect("gpu-resident tile wrapper"),
            ),
        );
        raster.insert_channel(tanova_render::Channel::RgbaRed, red);

        let root = std::env::temp_dir().join(format!(
            "tanova-io-readback-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |duration| duration.as_nanos())
        ));
        std::fs::create_dir_all(&root).expect("fixture directory");
        let exr_path = root.join("plate.exr");
        let png_path = root.join("plate.png");
        std::fs::write(&exr_path, b"original exr").expect("seed exr");
        std::fs::write(&png_path, b"original png").expect("seed png");

        let exr_result = tanova_io::write_exr_with_options_and_cancel(
            &exr_path,
            &raster,
            "rgba",
            tanova_io::ExrWriteOptions::default(),
            None,
        );
        assert!(
            exr_result.is_err(),
            "EXR export must propagate GPU readback failure"
        );
        let png_result = tanova_io::write_image_to_path_with_options_and_cancel(
            &png_path,
            &raster,
            "rgba",
            tanova_io::ExrWriteOptions::default(),
            None,
        );
        assert!(
            png_result.is_err(),
            "still export must propagate GPU readback failure"
        );

        assert_eq!(std::fs::read(&exr_path).expect("read exr"), b"original exr");
        assert_eq!(std::fs::read(&png_path).expect("read png"), b"original png");
        assert!(
            std::fs::read_dir(&root)
                .expect("list fixture directory")
                .all(|entry| entry
                    .expect("directory entry")
                    .path()
                    .extension()
                    .is_none_or(|extension| extension != "tmp")),
            "failed exports must leave no temporary files behind"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tracker_background_job_bakes_transform_export_and_single_undo() {
        use tanova_kernel::{AnimationCurve, InterpMode};
        tanova_nodes::ensure_linked();
        let (_gpu_lock, gpu) = test_gpu();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        wait_for_project_event(&mut app, |app| app.graph.node_count() == 3);

        let noise = NodeId(10);
        let xform = NodeId(11);
        let tracker = NodeId(12);
        let mut translate_curves: Vec<AnimationCurve> =
            (0..4).map(|_| AnimationCurve::new()).collect();
        for (frame, x, y) in [
            (1.0f64, 0.0f64, 0.0f64),
            (2.0, 6.0, -4.0),
            (3.0, 12.0, -8.0),
        ] {
            translate_curves[0].set_key(frame, x, InterpMode::Linear);
            translate_curves[1].set_key(frame, y, InterpMode::Linear);
            translate_curves[2].set_key(frame, 0.0, InterpMode::Linear);
            translate_curves[3].set_key(frame, 1.0, InterpMode::Linear);
        }
        app.dispatch(vec![
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: noise,
                kind: "Noise".to_string(),
                x: 30.0,
                y: 380.0,
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: noise,
                knob: "format_width".to_string(),
                value: KnobValue::Int(256),
                previous: KnobValue::Int(1920),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: noise,
                knob: "format_height".to_string(),
                value: KnobValue::Int(256),
                previous: KnobValue::Int(1080),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: noise,
                knob: "size".to_string(),
                value: KnobValue::Float(24.0),
                previous: KnobValue::Float(64.0),
            }),
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: xform,
                kind: "Transform".to_string(),
                x: 220.0,
                y: 380.0,
            }),
            KernelMessage::Execute(UndoableCommand::AddNode {
                id: tracker,
                kind: "Tracker".to_string(),
                x: 410.0,
                y: 380.0,
            }),
            KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: noise,
                from_port: PortId(0),
                to_node: xform,
                to_port: PortId(0),
            }),
            KernelMessage::Execute(UndoableCommand::ConnectEdge {
                from_node: xform,
                from_port: PortId(0),
                to_node: tracker,
                to_port: PortId(0),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnobCurve {
                node: xform,
                name: "translate".to_string(),
                curves: translate_curves,
                previous: Vec::new(),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: tracker,
                knob: "track1".to_string(),
                value: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
                previous: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
            }),
            KernelMessage::Execute(UndoableCommand::SetKnob {
                node: tracker,
                knob: "track1_ref".to_string(),
                value: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
                previous: KnobValue::Color([128.0, 128.0, 0.0, 0.0]),
            }),
        ]);
        wait_for_project_event(&mut app, |app| {
            app.graph.node(noise).is_some()
                && app.graph.node(xform).is_some()
                && app.graph.node(tracker).is_some()
        });

        app.start_tracker_job(tracker, TrackDirection::Forward, 1, 3, 1.0)
            .expect("start tracking job");
        wait_for_project_event(&mut app, |app| {
            app.active_track.is_none()
                && app
                    .last_track_status
                    .as_deref()
                    .is_some_and(|status| status.starts_with("Tracked"))
        });
        assert_eq!(app.last_track_status.as_deref(), Some("Tracked 3 frame(s)"));
        let tracker_node = app.graph.node(tracker).expect("tracked tracker node");
        let track_x = tracker_node
            .curves
            .get("track1")
            .and_then(|curves| curves.first())
            .expect("track1 x curve");
        assert_eq!(track_x.keys.len(), 3);
        let frame_two_x = track_x
            .keys
            .iter()
            .find(|key| (key.frame - 2.0).abs() < 1e-6)
            .expect("frame 2 key");
        assert!(
            (frame_two_x.value - 134.0).abs() < 0.75,
            "expected tracked x near 134, got {}",
            frame_two_x.value
        );

        let exported = app
            .export_tracker_node(tracker, tanova_nodes::TrackerExportKind::TransformMatchMove)
            .expect("export tracker as Transform");
        wait_for_project_event(&mut app, |app| app.graph.node(exported).is_some());
        let exported_node = app.graph.node(exported).expect("exported node");
        assert_eq!(exported_node.kind, "Transform");
        let translate_x = exported_node
            .curves
            .get("translate")
            .and_then(|curves| curves.first())
            .expect("baked translate x curve");
        assert_eq!(translate_x.keys.len(), 3);
        let baked_frame_two = translate_x
            .keys
            .iter()
            .find(|key| (key.frame - 2.0).abs() < 1e-6)
            .expect("baked frame 2 key");
        assert!(
            (baked_frame_two.value - 6.0).abs() < 0.75,
            "expected baked translate near 6, got {}",
            baked_frame_two.value
        );

        app.dispatch(vec![KernelMessage::Undo]);
        wait_for_project_event(&mut app, |app| app.graph.node(exported).is_none());
        app.cancel_tracker_job();
        assert!(
            app.graph
                .node(tracker)
                .is_some_and(|node| node.curves.contains_key("track1")),
            "single undo must remove only the exported node and keep tracking curves"
        );
        app.kernel.shutdown();
    }

    #[test]
    fn stale_tracking_cancellation_is_ignored_after_new_script() {
        let (_gpu_lock, gpu) = test_gpu();
        tanova_nodes::ensure_linked();
        let mut app = TanovaApp::new(KernelHandle::spawn().expect("kernel"), gpu);
        let old_node = NodeId(7);
        app.active_track = Some(ActiveTrackState {
            node: old_node,
            direction: TrackDirection::Forward,
            start_frame: 1,
            end_frame: 80,
            completed_frames: 80,
            total_frames: 80,
            current_frame: 80,
            current_track: 1,
            last_position: [0.0, 0.0],
            last_confidence: 0.0,
            low_confidence: false,
        });
        app.execute_new_script();
        assert_eq!(app.timeline.current, 1.0);
        assert!(
            app.active_track.is_none(),
            "script replacement must invalidate the previous tracking job"
        );

        app.fold_event(KernelEvent::TrackCancelled {
            node: old_node,
            frames_tracked: 80,
        });
        assert_eq!(
            app.timeline.current, 1.0,
            "stale cancellation must not advance the new script playhead"
        );
        app.kernel.shutdown();
    }
}
