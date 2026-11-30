//! Controls and progress for an interruptible Write sequence.
//!
//! Restrained pro-tool aesthetic: achromatic two-column configure form,
//! 4 px thin progress bar, telemetry strips, and borderless ghost buttons.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use egui::{Align, DragValue, Key, Layout, Modifiers, RichText, Ui, vec2};
use tanova_kernel::{KernelEvent, NodeId};

use crate::fonts::mono_text;
use crate::modal_style::{
    ButtonTier, ModalStyle, ModalTone, draw_keycap_hint, draw_modal_footer, draw_modal_header,
    draw_modal_scrim, draw_thin_progress_bar, modal_window_frame, paint_icon_folder, styled_button,
};
use crate::theme::StudioTheme;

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

const RANGE_PRESETS: [&str; 3] = ["Write", "Timeline", "Current"];
const SCALE_PRESETS: [&str; 3] = ["Full (1:1)", "Proxy (1:2)", "Proxy (1:4)"];

fn range_preset_index(request: &RenderRequest, config: &RenderDialogConfig) -> usize {
    if request.first == config.write_range[0] && request.last == config.write_range[1] {
        0
    } else if request.first == config.timeline_range[0] && request.last == config.timeline_range[1]
    {
        1
    } else if request.first == config.current_frame && request.last == config.current_frame {
        2
    } else {
        0
    }
}

fn apply_range_preset(index: usize, request: &mut RenderRequest, config: &RenderDialogConfig) {
    match index {
        0 => {
            request.first = config.write_range[0];
            request.last = config.write_range[1];
        }
        1 => {
            request.first = config.timeline_range[0];
            request.last = config.timeline_range[1];
        }
        _ => {
            request.first = config.current_frame;
            request.last = config.current_frame;
        }
    }
}

fn scale_preset_index(scale: f32) -> usize {
    if (scale - 1.0).abs() < f32::EPSILON {
        0
    } else if (scale - 0.5).abs() < f32::EPSILON {
        1
    } else {
        2
    }
}

fn scale_value(index: usize) -> f32 {
    match index {
        0 => 1.0,
        1 => 0.5,
        _ => 0.25,
    }
}

fn scale_label(scale: f32) -> &'static str {
    if (scale - 1.0).abs() < f32::EPSILON {
        "Full 1:1"
    } else if (scale - 0.5).abs() < f32::EPSILON {
        "Half 1:2"
    } else {
        "Quarter 1:4"
    }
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
    let style = ModalStyle::for_theme(theme);
    draw_modal_scrim(ctx, egui::Id::unique("tanova_write_render_scrim"), &style);

    let response = egui::Window::new("tanova_write_render")
        .title_bar(false)
        .resizable(false)
        .collapsible(false)
        .movable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .order(egui::Order::Foreground)
        .frame(modal_window_frame(&style))
        .show(ctx, |ui| {
            let (title, width) = match &state.phase {
                Phase::Finished(Finish::Cancelled) => ("Render Cancelled", 450.0),
                Phase::Finished(Finish::Completed) => ("Render Complete", 450.0),
                Phase::Finished(Finish::Failed(_)) => ("Render Failed", 450.0),
                _ => ("Render Sequence", 480.0),
            };
            ui.set_width(width);
            let close_enabled = !state.is_rendering();
            let header_close =
                draw_modal_header(ui, &style, ModalTone::Accent, title, None, close_enabled);
            let mut action = if header_close && close_enabled {
                Some(RenderDialogAction::Close)
            } else {
                None
            };
            if action.is_none() {
                action = match &mut state.phase {
                    Phase::Configure => configure(
                        ui,
                        &state.config,
                        &mut state.request,
                        enter && !just_opened,
                        escape,
                        &style,
                    ),
                    Phase::Rendering { cancelling, .. } => {
                        rendering(ui, &state.progress, cancelling, escape, &style)
                    }
                    Phase::Finished(result) => {
                        render_body(ui, |ui| {
                            let progress = &state.progress;
                            last_file(ui, &style, progress.last_path.as_deref());
                            if let Finish::Failed(message) = result {
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(message.escape_default().to_string())
                                        .size(11.0)
                                        .color(style.danger),
                                );
                            }
                            ui.add_space(6.0);
                            ui.label(mono_text(
                                format!(
                                    "{} written,  {} skipped,  {} elapsed.",
                                    progress.written,
                                    progress.skipped,
                                    duration_label(progress.elapsed().as_secs())
                                ),
                                11.0,
                                style.text_secondary,
                            ));
                        });
                        let mut close = false;
                        let mut resume = false;
                        let can_resume = !matches!(result, Finish::Completed);
                        draw_modal_footer(
                            ui,
                            &style,
                            |_| {},
                            |ui| {
                                if can_resume {
                                    resume = styled_button(
                                        ui,
                                        &style,
                                        ButtonTier::Primary,
                                        "Resume remaining",
                                        true,
                                    )
                                    .clicked();
                                }
                                close =
                                    styled_button(ui, &style, ButtonTier::Secondary, "Close", true)
                                        .clicked();
                            },
                        );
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
                };
            }
            action
        });

    response.and_then(|response| response.inner).flatten()
}

fn render_body(ui: &mut Ui, content: impl FnOnce(&mut Ui)) {
    egui::Frame::new()
        .inner_margin(egui::Margin::symmetric(20, 16))
        .show(ui, content);
}

fn form_label(ui: &mut Ui, style: &ModalStyle, label: &str) {
    ui.allocate_ui_with_layout(
        vec2(82.0, 22.0),
        Layout::right_to_left(Align::Center),
        |ui| {
            ui.label(RichText::new(label).size(12.5).color(style.text_muted));
        },
    );
}

fn readout(ui: &mut Ui, style: &ModalStyle, text: &str, path: bool, chevron: bool) {
    let text = text.escape_default().to_string();
    egui::Frame::new()
        .fill(style.recessed_bg)
        .corner_radius(3.0)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if path || chevron {
                    let (rect, _) = ui.allocate_exact_size(vec2(14.0, 14.0), egui::Sense::hover());
                    if path {
                        paint_icon_folder(ui.painter(), rect, style.text_muted);
                    } else {
                        let c = rect.center();
                        ui.painter().add(egui::Shape::line(
                            vec![
                                c + vec2(-3.0, -1.0),
                                c + vec2(0.0, 2.0),
                                c + vec2(3.0, -1.0),
                            ],
                            egui::Stroke::new(1.0, style.text_muted),
                        ));
                    }
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    let label = if path {
                        mono_text(&text, 12.0, style.text_primary)
                    } else {
                        RichText::new(&text).size(12.5).color(style.text_primary)
                    };
                    ui.add(egui::Label::new(label).truncate())
                        .on_hover_text(&text);
                });
            });
        });
}

fn last_file(ui: &mut Ui, style: &ModalStyle, path: Option<&std::path::Path>) {
    ui.horizontal(|ui| {
        form_label(ui, style, "Last file:");
        readout(
            ui,
            style,
            &path.map_or_else(|| "--".into(), |p| p.to_string_lossy()),
            true,
            false,
        );
    });
}

fn configure(
    ui: &mut Ui,
    config: &RenderDialogConfig,
    request: &mut RenderRequest,
    enter: bool,
    escape: bool,
    style: &ModalStyle,
) -> Option<RenderDialogAction> {
    let has_path = !config.output_path.trim().is_empty();

    render_body(ui, |ui| {
        for (label, value, path, chevron) in [
            ("Node:", config.node_label.as_str(), false, true),
            ("Output:", config.output_path.as_str(), true, false),
            ("Channels:", config.channels.as_str(), false, false),
        ] {
            ui.horizontal(|ui| {
                form_label(ui, style, label);
                if path && !has_path {
                    ui.label(
                        RichText::new("Set an output path on the Write node.").color(style.danger),
                    );
                } else {
                    readout(ui, style, value, path, chevron);
                }
            });
        }
    });
    let (line, _) = ui.allocate_exact_size(vec2(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().rect_filled(line, 0.0, style.divider);
    render_body(ui, |ui| {
        ui.horizontal(|ui| {
            form_label(ui, style, "Range:");
            let mut selected = range_preset_index(request, config);
            let previous = selected;
            egui::ComboBox::from_id_salt("render_range")
                .width(112.0)
                .show_index(ui, &mut selected, RANGE_PRESETS.len(), |i| RANGE_PRESETS[i]);
            if selected != previous {
                apply_range_preset(selected, request, config);
            }
        });
        ui.add_space(10.0);

        // Frames row: First / Last / Step with muted sub-labels.
        ui.horizontal(|ui| {
            form_label(ui, style, "First:");
            ui.style_mut().override_font_id = Some(egui::FontId::monospace(12.0));
            ui.add(DragValue::new(&mut request.first));
            ui.add_space(6.0);
            ui.label(RichText::new("Last:").size(11.0).color(style.text_muted));
            ui.add(DragValue::new(&mut request.last));
            ui.add_space(6.0);
            ui.label(RichText::new("Step:").size(11.0).color(style.text_muted));
            ui.add(DragValue::new(&mut request.step).range(1..=i64::MAX));
        });
        ui.add_space(10.0);

        // Scale segmented control + resume checkbox.
        ui.horizontal(|ui| {
            form_label(ui, style, "Scale:");
            let mut selected = scale_preset_index(request.proxy_scale);
            egui::ComboBox::from_id_salt("render_scale")
                .width(112.0)
                .show_index(ui, &mut selected, SCALE_PRESETS.len(), |i| SCALE_PRESETS[i]);
            request.proxy_scale = scale_value(selected);
            ui.checkbox(&mut request.skip_existing, "Skip existing frames");
        });
        ui.add_space(6.0);

        // Quiet summary line.
        ui.label(mono_text(
            format!(
                "{} {} ({}..{}, step {})  |  {}",
                request.planned_frame_count(),
                if request.planned_frame_count() == 1 {
                    "frame"
                } else {
                    "frames"
                },
                request.first,
                request.last,
                request.step,
                scale_label(request.proxy_scale)
            ),
            11.0,
            style.text_muted,
        ));
    });

    let mut action = None;
    let mut render = false;
    let mut cancel = false;
    draw_modal_footer(
        ui,
        style,
        |ui| draw_keycap_hint(ui, style, "Esc"),
        |ui| {
            render = styled_button(ui, style, ButtonTier::Primary, "Render", has_path).clicked();
            cancel = styled_button(ui, style, ButtonTier::Secondary, "Cancel", true).clicked();
        },
    );
    if (render || enter) && has_path {
        let mut request = request.clone();
        request.last = request.last.max(request.first);
        request.step = request.step.max(1);
        action = Some(RenderDialogAction::StartRender(request));
    } else if cancel || escape {
        action = Some(RenderDialogAction::Close);
    }
    action
}

fn rendering(
    ui: &mut Ui,
    progress: &Progress,
    cancelling: &mut bool,
    escape: bool,
    style: &ModalStyle,
) -> Option<RenderDialogAction> {
    let total = progress.total.max(1);
    let completed = progress.completed.min(total);
    let fraction = completed as f32 / total as f32;
    let percent = (fraction * 100.0).round() as i32;
    let frame = progress
        .frame
        .map_or_else(|| "Preparing".into(), |frame| format!("Frame {frame}"));

    render_body(ui, |ui| {
        // Headline: frame counter + percentage.
        ui.horizontal(|ui| {
            ui.label(crate::fonts::semibold_text(
                format!("{frame}  |  {completed}/{total}"),
                13.5,
                style.text_primary,
            ));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(mono_text(format!("{percent}%"), 13.5, style.text_primary));
            });
        });
        ui.add_space(10.0);

        // Thin 4 px progress bar.
        draw_thin_progress_bar(ui, style, fraction, style.accent);
        ui.add_space(10.0);

        // Telemetry strip.
        let eta = progress.eta_seconds().map_or_else(
            || "--".to_string(),
            |seconds| duration_label(seconds.ceil() as u64),
        );
        ui.label(mono_text(
            format!(
                "{} written  |  {} skipped  |  {} elapsed  |  ETA {}",
                progress.written,
                progress.skipped,
                duration_label(progress.elapsed().as_secs()),
                eta
            ),
            11.0,
            style.text_secondary,
        ));
        ui.add_space(6.0);
        last_file(ui, style, progress.last_path.as_deref());
    });

    let mut action = None;
    let label = if *cancelling {
        "Cancelling..."
    } else {
        "Cancel Render"
    };
    draw_modal_footer(
        ui,
        style,
        |ui| draw_keycap_hint(ui, style, "Esc"),
        |ui| {
            if styled_button(ui, style, ButtonTier::Destructive, label, !*cancelling).clicked()
                || (escape && !*cancelling)
            {
                *cancelling = true;
                action = Some(RenderDialogAction::CancelRender);
            }
        },
    );
    action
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
        click(&ctx, &mut state, "Write");
        click(&ctx, &mut state, "Timeline");
        assert_eq!([state.request.first, state.request.last], [1, 12]);
        click(&ctx, &mut state, "Timeline");
        click(&ctx, &mut state, "Current");
        assert_eq!([state.request.first, state.request.last], [7, 7]);
        click(&ctx, &mut state, "Current");
        click(&ctx, &mut state, "Write");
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
        click(&ctx, &mut state, "Resume remaining");
        assert!(matches!(state.phase, Phase::Configure));
        assert!(state.request.skip_existing);

        let mut empty = open("  ");
        pass(&ctx, &mut empty, vec![key(Key::Enter, false)]);
        assert_eq!(pass(&ctx, &mut empty, vec![key(Key::Enter, true)]).0, None);
    }
}
