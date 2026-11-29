//! Controls and progress for an interruptible Write sequence.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Color32, ComboBox, DragValue, Key, Modifiers, Ui};
use tanova_kernel::{KernelEvent, NodeId};

use crate::theme::{StudioTheme, palette};

/// Snapshot of the Write node and timeline when Properties opens the dialog.
pub struct RenderDialogConfig {
    pub node_id: NodeId,
    pub node_label: String,
    pub output_path: String,
    pub channels: String,
    pub write_range: [i64; 2],
    pub timeline_range: [i64; 2],
    pub current_frame: i64,
}

/// User-selected settings for one sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderRequest {
    pub node_id: NodeId,
    pub first: i64,
    pub last: i64,
    pub step: i64,
    pub proxy_scale: f32,
    pub skip_existing: bool,
}

impl RenderRequest {
    pub fn planned_frame_count(&self) -> usize {
        let span = i128::from(self.last.max(self.first)) - i128::from(self.first);
        usize::try_from(span / i128::from(self.step.max(1)) + 1).unwrap_or(usize::MAX)
    }
}

#[derive(Debug, PartialEq)]
pub enum RenderDialogAction {
    StartRender(RenderRequest),
    CancelRender,
    Close,
}

enum Finish {
    Completed,
    Cancelled,
    Failed(String),
}

enum Phase {
    Configure,
    Rendering { accepted: bool, cancelling: bool },
    Finished(Finish),
}

struct Progress {
    started: Instant,
    elapsed: Option<Duration>,
    frame: Option<i64>,
    total: usize,
    completed: usize,
    written: usize,
    skipped: usize,
    last_path: Option<PathBuf>,
    total_render_ms: f64,
    ema_ms: Option<f64>,
}

impl Progress {
    fn new(total: usize) -> Self {
        Self {
            started: Instant::now(),
            elapsed: None,
            frame: None,
            total,
            completed: 0,
            written: 0,
            skipped: 0,
            last_path: None,
            total_render_ms: 0.0,
            ema_ms: None,
        }
    }

    fn record(&mut self, frame: i64, completed: usize, skipped: bool, path: PathBuf, ms: f64) {
        self.frame = Some(frame);
        self.completed = completed;
        self.last_path = Some(path);
        if skipped {
            self.skipped += 1;
        } else {
            self.written += 1;
            self.total_render_ms += ms;
            self.ema_ms = Some(self.ema_ms.map_or(ms, |mean| mean + 0.25 * (ms - mean)));
        }
    }

    fn elapsed(&self) -> Duration {
        self.elapsed.unwrap_or_else(|| self.started.elapsed())
    }

    fn eta_seconds(&self) -> Option<f64> {
        self.ema_ms
            .map(|ms| ms * self.total.saturating_sub(self.completed) as f64 / 1000.0)
    }
}

pub struct RenderDialogState {
    config: RenderDialogConfig,
    request: RenderRequest,
    phase: Phase,
    just_opened: bool,
    progress: Progress,
}

impl RenderDialogState {
    pub fn open(config: RenderDialogConfig) -> Self {
        let [first, last] = config.write_range;
        let request = RenderRequest {
            node_id: config.node_id,
            first,
            last,
            step: 1,
            proxy_scale: 1.0,
            skip_existing: false,
        };
        Self {
            config,
            request,
            phase: Phase::Configure,
            just_opened: true,
            progress: Progress::new(0),
        }
    }

    pub fn node_id(&self) -> NodeId {
        self.config.node_id
    }

    pub fn is_rendering(&self) -> bool {
        matches!(self.phase, Phase::Rendering { .. })
    }

    pub fn is_starting(&self) -> bool {
        matches!(
            self.phase,
            Phase::Rendering {
                accepted: false,
                ..
            }
        )
    }

    pub fn start(&mut self, request: RenderRequest) {
        self.progress = Progress::new(request.planned_frame_count());
        self.progress.frame = Some(request.first);
        self.request = request;
        self.phase = Phase::Rendering {
            accepted: false,
            cancelling: false,
        };
    }

    pub fn start_failed(&mut self, message: String) {
        if self.is_starting() {
            self.finish(Finish::Failed(message));
        }
    }

    fn finish(&mut self, result: Finish) {
        self.progress.elapsed = Some(self.progress.started.elapsed());
        self.phase = Phase::Finished(result);
    }

    /// Consumes progress and terminal events belonging to this dialog's Write.
    pub fn apply_event(&mut self, event: &KernelEvent) {
        if !self.is_rendering() {
            return;
        }
        let target = self.node_id();
        match event {
            KernelEvent::WriteStarted {
                node, total_frames, ..
            } if *node == target => {
                if let Phase::Rendering { accepted, .. } = &mut self.phase {
                    *accepted = true;
                }
                self.progress.total = *total_frames;
            }
            KernelEvent::WriteProgress {
                node,
                frame,
                completed_frames,
                total_frames,
                skipped,
                path,
                frame_ms,
            } if *node == target => {
                self.progress.total = *total_frames;
                self.progress
                    .record(*frame, *completed_frames, *skipped, path.clone(), *frame_ms);
            }
            KernelEvent::WriteCompleted {
                node,
                frames_written,
                last_path,
            } if *node == target => {
                self.progress.written = *frames_written;
                if let Some(path) = last_path {
                    self.progress.last_path = Some(path.clone());
                }
                self.finish(Finish::Completed);
            }
            KernelEvent::WriteCancelled {
                node,
                frames_written,
                frames_skipped,
                last_path,
            } if *node == target => {
                self.progress.written = *frames_written;
                self.progress.skipped = *frames_skipped;
                if let Some(path) = last_path {
                    self.progress.last_path = Some(path.clone());
                }
                self.finish(Finish::Cancelled);
            }
            KernelEvent::WriteFailed {
                node,
                frames_written,
                frames_skipped,
                message,
                ..
            } if *node == target => {
                self.progress.written = *frames_written;
                self.progress.skipped = *frames_skipped;
                self.finish(Finish::Failed(message.clone()));
            }
            _ => {}
        }
    }
}

fn duration_label(seconds: u64) -> String {
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

fn key_pressed(ctx: &egui::Context, key: Key) -> bool {
    ctx.input(|input| input.events.iter().any(|event| {
        matches!(event, egui::Event::Key { key: pressed, pressed: true, repeat: false, modifiers, .. }
            if *pressed == key && *modifiers == Modifiers::NONE)
    }))
}

/// Draws the modal and returns at most one action.
pub fn show_render_dialog(
    ctx: &egui::Context,
    state: &mut RenderDialogState,
    theme: StudioTheme,
) -> Option<RenderDialogAction> {
    let enter = key_pressed(ctx, Key::Enter);
    let escape = key_pressed(ctx, Key::Escape) && !egui::Popup::is_any_open(ctx);
    let just_opened = std::mem::take(&mut state.just_opened);
    let pal = palette(theme);
    egui::Modal::new(egui::Id::unique("tanova_write_render"))
        .frame(
            egui::Frame::new()
                .stroke(egui::Stroke::new(1.0, pal.card_border))
                .corner_radius(pal.card_corner_radius)
                .fill(pal.panel_bg)
                .inner_margin(16),
        )
        .show(ctx, |ui| {
            ui.set_width(440.0_f32.min((ctx.content_rect().width() - 48.0).max(180.0)));
            ui.heading(format!(
                "Render Write Sequence — {}",
                state.config.node_label
            ));
            ui.separator();
            match &mut state.phase {
                Phase::Configure => configure(
                    ui,
                    &state.config,
                    &mut state.request,
                    enter && !just_opened,
                    escape,
                ),
                Phase::Rendering { cancelling, .. } => {
                    rendering(ui, &state.progress, cancelling, escape)
                }
                Phase::Finished(result) => {
                    let (label, color) = match result {
                        Finish::Completed => ("Completed", Color32::from_rgb(105, 207, 128)),
                        Finish::Cancelled => ("Cancelled", Color32::from_rgb(238, 182, 77)),
                        Finish::Failed(_) => ("Failed", Color32::from_rgb(242, 112, 111)),
                    };
                    ui.colored_label(color, label);
                    if let Finish::Failed(message) = result {
                        ui.label(message.as_str());
                    }
                    let progress = &state.progress;
                    ui.label(format!(
                        "Written {} | Skipped {} | Elapsed {}",
                        progress.written,
                        progress.skipped,
                        duration_label(progress.elapsed().as_secs())
                    ));
                    if let Some(path) = &progress.last_path {
                        ui.label(path.display().to_string());
                    }
                    let mut close = false;
                    let mut resume = false;
                    ui.horizontal(|ui| {
                        close = ui.button("[Close]").clicked();
                        if !matches!(result, Finish::Completed) {
                            resume = ui.button("[Resume Remaining]").clicked();
                        }
                    });
                    if resume {
                        state.request.skip_existing = true;
                        state.phase = Phase::Configure;
                        state.just_opened = true;
                        None
                    } else if close || escape || enter {
                        Some(RenderDialogAction::Close)
                    } else {
                        None
                    }
                }
            }
        })
        .inner
}

fn configure(
    ui: &mut Ui,
    config: &RenderDialogConfig,
    request: &mut RenderRequest,
    enter: bool,
    escape: bool,
) -> Option<RenderDialogAction> {
    let has_path = !config.output_path.trim().is_empty();
    if has_path {
        ui.label(&config.output_path);
    } else {
        ui.colored_label(
            Color32::from_rgb(242, 112, 111),
            "Set an output path on the Write node.",
        );
    }
    ui.label(format!("Channels {}", config.channels));
    ui.horizontal(|ui| {
        for (label, [first, last]) in [
            ("[Write Range]", config.write_range),
            ("[Timeline]", config.timeline_range),
            ("[Current]", [config.current_frame; 2]),
        ] {
            if ui.button(label).clicked() {
                request.first = first;
                request.last = last;
            }
        }
    });
    ui.horizontal(|ui| {
        ui.label("First");
        ui.add(DragValue::new(&mut request.first));
        ui.label("Last");
        ui.add(DragValue::new(&mut request.last));
        ui.label("Step");
        ui.add(DragValue::new(&mut request.step).range(1..=i64::MAX));
    });
    let proxies = [
        (1.0, "Full (1:1)"),
        (0.5, "Proxy (1:2)"),
        (0.25, "Proxy (1:4)"),
    ];
    let current = proxies
        .iter()
        .find(|(scale, _)| *scale == request.proxy_scale)
        .map_or("Full (1:1)", |(_, label)| *label);
    ComboBox::from_id_salt("write_proxy")
        .selected_text(current)
        .show_ui(ui, |ui| {
            for (scale, label) in proxies {
                ui.selectable_value(&mut request.proxy_scale, scale, label);
            }
        });
    ui.checkbox(&mut request.skip_existing, "Skip existing frames (Resume)");
    ui.label(format!(
        "{} planned frame(s)",
        request.planned_frame_count()
    ));
    ui.separator();
    let mut action = None;
    ui.horizontal(|ui| {
        if ui.button("[Cancel]").clicked() || escape {
            action = Some(RenderDialogAction::Close);
        } else if ui
            .add_enabled(has_path, egui::Button::new("[Render]"))
            .clicked()
            || (has_path && enter)
        {
            let mut request = request.clone();
            request.last = request.last.max(request.first);
            request.step = request.step.max(1);
            action = Some(RenderDialogAction::StartRender(request));
        }
    });
    action
}

fn rendering(
    ui: &mut Ui,
    progress: &Progress,
    cancelling: &mut bool,
    escape: bool,
) -> Option<RenderDialogAction> {
    let ratio = progress.completed as f64 / progress.total.max(1) as f64;
    ui.add(egui::ProgressBar::new(ratio as f32).show_percentage());
    let frame = progress
        .frame
        .map_or_else(|| "Preparing".into(), |frame| format!("Frame {frame}"));
    ui.label(format!(
        "{frame} | {}/{} (written: {}, skipped: {})",
        progress.completed, progress.total, progress.written, progress.skipped
    ));
    let average = if progress.written == 0 {
        "—".into()
    } else {
        format!("{:.1}", progress.total_render_ms / progress.written as f64)
    };
    let eta = progress.eta_seconds().map_or_else(
        || "—".into(),
        |seconds| duration_label(seconds.ceil() as u64),
    );
    ui.label(format!(
        "Elapsed {} | Avg {average} ms/frame | ETA {eta}",
        duration_label(progress.elapsed().as_secs())
    ));
    if let Some(path) = &progress.last_path {
        ui.label(path.display().to_string());
    }
    let label = if *cancelling {
        "[Cancelling...]"
    } else {
        "[Cancel Render]"
    };
    if ui
        .add_enabled(!*cancelling, egui::Button::new(label))
        .clicked()
        || (escape && !*cancelling)
    {
        *cancelling = true;
        Some(RenderDialogAction::CancelRender)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(path: &str) -> RenderDialogState {
        RenderDialogState::open(RenderDialogConfig {
            node_id: NodeId(3),
            node_label: "Write #3".into(),
            output_path: path.into(),
            channels: "rgba".into(),
            write_range: [3, 9],
            timeline_range: [1, 12],
            current_frame: 7,
        })
    }

    fn pass(
        ctx: &egui::Context,
        state: &mut RenderDialogState,
        events: Vec<egui::Event>,
    ) -> (Option<RenderDialogAction>, Vec<egui::epaint::ClippedShape>) {
        let mut action = None;
        let mut output = ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(900.0, 600.0),
                )),
                events,
                ..Default::default()
            },
            |ctx| action = show_render_dialog(ctx, state, StudioTheme::default()),
        );
        output.textures_delta.clear();
        (action, std::mem::take(&mut output.shapes))
    }

    fn key(key: Key, pressed: bool) -> egui::Event {
        egui::Event::Key {
            key,
            physical_key: Some(key),
            pressed,
            repeat: false,
            modifiers: Modifiers::NONE,
        }
    }

    fn find_label(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.pos + text.galley.size() / 2.0)
            }
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| find_label(shape, label)),
            _ => None,
        }
    }

    fn click(ctx: &egui::Context, state: &mut RenderDialogState, label: &str) {
        pass(ctx, state, vec![]);
        let (_, shapes) = pass(ctx, state, vec![]);
        let pos = shapes
            .iter()
            .find_map(|shape| find_label(&shape.shape, label))
            .expect("visible button");
        pass(ctx, state, vec![egui::Event::PointerMoved(pos)]);
        for pressed in [true, false] {
            pass(
                ctx,
                state,
                vec![egui::Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                }],
            );
        }
    }

    #[test]
    fn frame_count_and_eta_exclude_skipped_frame_timings() {
        let mut state = open("test.%04d.exr");
        state.request.step = 2;
        assert_eq!(state.request.planned_frame_count(), 4);
        state.request.last = 2;
        assert_eq!(state.request.planned_frame_count(), 1);
        assert_eq!(duration_label(0), "00:00");
        assert_eq!(duration_label(3659), "60:59");

        let mut progress = Progress::new(10);
        assert_eq!(progress.eta_seconds(), None);
        progress.record(1, 1, true, "one.exr".into(), 0.0);
        assert_eq!(progress.eta_seconds(), None);
        progress.record(2, 2, false, "two.exr".into(), 1000.0);
        assert_eq!(progress.eta_seconds(), Some(8.0));
        progress.record(3, 3, true, "three.exr".into(), 0.0);
        progress.record(4, 4, false, "four.exr".into(), 3000.0);
        assert_eq!(progress.ema_ms, Some(1500.0));
        assert_eq!(progress.eta_seconds(), Some(9.0));
        assert_eq!(progress.total_render_ms / progress.written as f64, 2000.0);
    }

    #[test]
    fn dialog_presets_enter_guard_escape_and_resume_use_egui_input() {
        let ctx = egui::Context::default();
        let mut state = open("test.%04d.exr");
        assert_eq!(pass(&ctx, &mut state, vec![key(Key::Enter, true)]).0, None);
        pass(&ctx, &mut state, vec![key(Key::Enter, false)]);
        click(&ctx, &mut state, "[Timeline]");
        assert_eq!([state.request.first, state.request.last], [1, 12]);
        click(&ctx, &mut state, "[Current]");
        assert_eq!([state.request.first, state.request.last], [7, 7]);
        click(&ctx, &mut state, "[Write Range]");
        assert_eq!([state.request.first, state.request.last], [3, 9]);

        let Some(RenderDialogAction::StartRender(request)) =
            pass(&ctx, &mut state, vec![key(Key::Enter, true)]).0
        else {
            panic!("Enter must start rendering");
        };
        assert_eq!(request.proxy_scale, 1.0);
        state.start(request);
        assert_eq!(
            pass(&ctx, &mut state, vec![key(Key::Escape, true)]).0,
            Some(RenderDialogAction::CancelRender),
        );
        pass(&ctx, &mut state, vec![key(Key::Escape, false)]);
        assert_eq!(pass(&ctx, &mut state, vec![key(Key::Escape, true)]).0, None);
        pass(&ctx, &mut state, vec![key(Key::Escape, false)]);
        state.apply_event(&KernelEvent::WriteCancelled {
            node: NodeId(3),
            frames_written: 1,
            frames_skipped: 0,
            last_path: None,
        });
        click(&ctx, &mut state, "[Resume Remaining]");
        assert!(matches!(state.phase, Phase::Configure));
        assert!(state.request.skip_existing);

        let mut empty = open("  ");
        pass(&ctx, &mut empty, vec![key(Key::Enter, false)]);
        assert_eq!(pass(&ctx, &mut empty, vec![key(Key::Enter, true)]).0, None);
    }
}
