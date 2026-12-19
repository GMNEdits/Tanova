//! Zero-idle-cost Viewer Scopes dock panel.
//!
//! Rendering is driven by `egui::Painter` plus at most one cached trace
//! texture. Scope analysis runs only when the viewer frame, active AOV layer,
//! or scope settings change; idle repaints touch no CPU analysis and upload no
//! texture data. Closing the panel releases all cached output and GPU texture
//! memory immediately.

use egui::{
    Align2, Color32, ColorImage, FontId, Painter, Rect, Sense, Shape, Stroke, StrokeKind,
    TextureHandle, TextureOptions, Ui, pos2, vec2,
};
use tanova_render::DisplayTransform;
use tanova_render::scopes::{
    HistogramData, ScopeMode, ScopeOutput, ScopeSettings, ScopeTransfer, TraceImage,
    compute_scope_for_channels, vectorscope_targets,
};

use crate::canvas::printable_node_label;
use crate::theme::ThemePalette;
use crate::viewer::ViewerPanel;

/// Cache identity: `(frame_epoch, raster_ptr, effective_layer, settings_key)`.
pub type ScopeCacheKey = (
    Option<u64>,
    usize,
    String,
    (ScopeMode, u32, u32, ScopeTransfer, u32),
);

const SCOPE_BG: Color32 = Color32::from_rgb(12, 14, 18);
const SCOPE_DISK: Color32 = Color32::from_rgb(9, 11, 15);
const SCOPE_BORDER: Color32 = Color32::from_rgb(58, 64, 74);
const SCOPE_GRID: Color32 = Color32::from_rgba_premultiplied(140, 152, 170, 48);
const SCOPE_GRID_STRONG: Color32 = Color32::from_rgba_premultiplied(155, 168, 186, 78);
const SCOPE_MUTED: Color32 = Color32::from_rgb(142, 150, 163);
const SCOPE_TEXT: Color32 = Color32::from_rgb(206, 212, 222);
const SCOPE_WARN: Color32 = Color32::from_rgb(246, 174, 62);
const HIST_RED: Color32 = Color32::from_rgba_premultiplied(104, 32, 32, 112);
const HIST_GREEN: Color32 = Color32::from_rgba_premultiplied(29, 86, 38, 102);
const HIST_BLUE: Color32 = Color32::from_rgba_premultiplied(35, 60, 116, 116);
const HIST_LUMA: Color32 = Color32::from_rgb(246, 248, 252);
const TARGET_RED: Color32 = Color32::from_rgb(255, 104, 104);
const TARGET_YELLOW: Color32 = Color32::from_rgb(244, 220, 96);
const TARGET_GREEN: Color32 = Color32::from_rgb(102, 232, 128);
const TARGET_CYAN: Color32 = Color32::from_rgb(92, 220, 232);
const TARGET_BLUE: Color32 = Color32::from_rgb(112, 156, 255);
const TARGET_MAGENTA: Color32 = Color32::from_rgb(236, 124, 236);

/// Geometry of the vectorscope trace in pixels per unit of chroma.
pub const VECTORSCOPE_PIXELS_PER_UNIT: f32 = 220.16;
/// Center of the 256x256 vectorscope trace in trace pixel coordinates.
pub const VECTORSCOPE_CENTER_PX: f32 = 127.5;
/// Vectorscope trace edge length in pixels.
pub const VECTORSCOPE_TRACE_SIZE: f32 = 256.0;

/// Viewer Scopes dock panel with cached analysis and a single trace texture.
pub struct ScopesPanel {
    /// Active scope rendering mode.
    pub mode: ScopeMode,
    /// Mirror the Viewer display LUT, gain, and gamma instead of manual ones.
    pub match_viewer_lut: bool,
    /// Manual display transfer used when `match_viewer_lut` is false.
    pub manual_transfer: ScopeTransfer,
    /// Trace brightness multiplier for Waveform, RGB Parade, and Vectorscope.
    pub trace_gain: f32,
    /// Log scaling toggle for the Histogram plot.
    pub log_histogram: bool,
    /// Last computed cache key.
    pub cached_key: Option<ScopeCacheKey>,
    /// Last computed scope output.
    pub cached_output: Option<ScopeOutput>,
    /// Single reusable trace texture.
    pub texture: Option<TextureHandle>,
    /// Dimensions currently backed by `texture`.
    pub texture_size: Option<[usize; 2]>,
    /// Number of cache misses that ran the scope engine.
    pub recompute_count: u64,
}

impl Default for ScopesPanel {
    fn default() -> Self {
        Self {
            mode: ScopeMode::Histogram,
            match_viewer_lut: true,
            manual_transfer: ScopeTransfer::Srgb,
            trace_gain: 1.0,
            log_histogram: false,
            cached_key: None,
            cached_output: None,
            texture: None,
            texture_size: None,
            recompute_count: 0,
        }
    }
}

impl ScopesPanel {
    /// Creates a closed-panel-ready scope widget with zero cached resources.
    pub fn new() -> Self {
        Self::default()
    }

    /// Immediately drops cached scope output and GPU texture memory.
    pub fn release_resources(&mut self) {
        self.cached_key = None;
        self.cached_output = None;
        self.texture = None;
        self.texture_size = None;
    }

    /// True when any cached output or GPU texture is retained.
    pub fn has_cached_resources(&self) -> bool {
        self.cached_key.is_some()
            || self.cached_output.is_some()
            || self.texture.is_some()
            || self.texture_size.is_some()
    }

    fn effective_settings(&self, viewer: &ViewerPanel) -> ScopeSettings {
        let (gain, gamma, transfer) = if self.match_viewer_lut {
            (
                viewer.display_gain(),
                viewer.display_gamma(),
                scope_transfer_for(viewer.display_transform()),
            )
        } else {
            (1.0, 1.0, self.manual_transfer)
        };
        ScopeSettings {
            mode: self.mode,
            gain,
            gamma,
            transfer,
            trace_gain: self.trace_gain,
        }
    }

    fn cache_matches(
        &self,
        epoch: Option<u64>,
        raster_ptr: usize,
        layer: &str,
        settings_key: (ScopeMode, u32, u32, ScopeTransfer, u32),
    ) -> bool {
        self.cached_key.as_ref().is_some_and(|key| {
            key.0 == epoch && key.1 == raster_ptr && key.2 == layer && key.3 == settings_key
        })
    }

    /// Refreshes the cached scope only when the viewer or settings changed.
    ///
    /// Returns `true` when a raster is available. On a cache hit this does
    /// nothing: no analysis, no allocation, and no GPU texture upload.
    pub fn sync_from_viewer(&mut self, ctx: &egui::Context, viewer: &ViewerPanel) -> bool {
        if viewer.current_raster().is_none() {
            self.release_resources();
            return false;
        }
        let settings = self.effective_settings(viewer);
        let settings_key = settings.cache_key();
        let epoch = viewer.frame_epoch();
        let raster_ptr = viewer.current_raster_ptr();
        let layer = viewer.effective_layer();
        if self.cache_matches(epoch, raster_ptr, layer, settings_key) {
            return true;
        }

        let output = {
            let Some(raster) = viewer.current_raster() else {
                self.release_resources();
                return false;
            };
            let channels = viewer.active_layer_channel_refs();
            compute_scope_for_channels(raster, [channels[0], channels[1], channels[2]], settings)
        };

        if let ScopeOutput::Trace(image) = &output {
            let size = [image.width, image.height];
            let color_image = ColorImage::from_rgba_unmultiplied(size, &image.rgba);
            if self.texture_size == Some(size)
                && let Some(texture) = self.texture.as_mut()
            {
                texture.set(color_image, TextureOptions::LINEAR);
            } else {
                let texture_name = format!("tanova_scopes_trace_{}x{}", image.width, image.height);
                self.texture =
                    Some(ctx.load_texture(texture_name, color_image, TextureOptions::LINEAR));
            }
            self.texture_size = Some(size);
        } else {
            self.texture = None;
            self.texture_size = None;
        }

        self.cached_key = Some((epoch, raster_ptr, layer.to_owned(), settings_key));
        self.cached_output = Some(output);
        self.recompute_count = self.recompute_count.saturating_add(1);
        true
    }

    /// Draws the full Scope panel: header controls, plot canvas, and footer.
    pub fn ui(&mut self, ui: &mut Ui, viewer: &ViewerPanel, palette: &ThemePalette) {
        self.draw_controls(ui);

        let available = ui.available_size();
        let footer_height = 22.0;
        let canvas_width = available.x.max(96.0);
        let canvas_height = (available.y - footer_height).max(96.0);
        let (canvas_rect, _) =
            ui.allocate_exact_size(vec2(canvas_width, canvas_height), Sense::hover());
        let plot_rect = plot_rect_for_mode(self.mode, canvas_rect);
        let painter = ui.painter_at(canvas_rect);
        painter.rect_filled(plot_rect, 0.0, SCOPE_BG);
        painter.rect_stroke(
            plot_rect,
            0.0,
            Stroke::new(1.0, palette.widget_bg),
            StrokeKind::Inside,
        );

        if viewer.current_raster().is_none() {
            self.release_resources();
            painter.text(
                plot_rect.center(),
                Align2::CENTER_CENTER,
                "No frame loaded",
                FontId::proportional(12.0),
                SCOPE_MUTED,
            );
            return;
        }

        let ctx = ui.ctx().clone();
        self.sync_from_viewer(&ctx, viewer);
        self.paint_plot(&painter, plot_rect);
        self.paint_footer(ui, viewer, palette);
    }

    fn draw_controls(&mut self, ui: &mut Ui) {
        let mut mode = self.mode;
        let mut match_viewer_lut = self.match_viewer_lut;
        let mut manual_transfer = self.manual_transfer;
        let mut trace_gain = self.trace_gain;
        let mut log_histogram = self.log_histogram;

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
            ui.spacing_mut().button_padding = vec2(4.0, 2.0);
            for (candidate, label) in [
                (ScopeMode::Histogram, "Hist"),
                (ScopeMode::Waveform, "Wave"),
                (ScopeMode::RgbParade, "Parade"),
                (ScopeMode::Vectorscope, "Vector"),
            ] {
                if ui.selectable_label(mode == candidate, label).clicked() {
                    mode = candidate;
                }
            }
        });

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 3.0);
            ui.spacing_mut().button_padding = vec2(4.0, 2.0);
            ui.checkbox(&mut match_viewer_lut, "View LUT");
            if !match_viewer_lut {
                egui::ComboBox::from_id_salt("scopes_manual_transfer")
                    .width(64.0)
                    .selected_text(transfer_label(manual_transfer))
                    .show_ui(ui, |ui| {
                        for transfer in [
                            ScopeTransfer::Linear,
                            ScopeTransfer::Srgb,
                            ScopeTransfer::Rec709,
                        ] {
                            ui.selectable_value(
                                &mut manual_transfer,
                                transfer,
                                transfer_label(transfer),
                            );
                        }
                    });
            }
            if mode == ScopeMode::Histogram {
                ui.checkbox(&mut log_histogram, "Log");
            } else {
                ui.spacing_mut().slider_width = 58.0;
                ui.add(
                    egui::Slider::new(&mut trace_gain, 0.25..=4.0)
                        .text("Gain")
                        .fixed_decimals(2),
                )
                .on_hover_text("Trace brightness gain");
            }
        });

        self.mode = mode;
        self.match_viewer_lut = match_viewer_lut;
        self.manual_transfer = manual_transfer;
        self.trace_gain = trace_gain;
        self.log_histogram = log_histogram;
    }

    fn paint_plot(&self, painter: &Painter, rect: Rect) {
        match (self.mode, self.cached_output.as_ref()) {
            (ScopeMode::Histogram, Some(ScopeOutput::Histogram(data))) => {
                paint_histogram(painter, rect, data, self.log_histogram);
            }
            (ScopeMode::Waveform, Some(ScopeOutput::Trace(image))) => {
                paint_waveform(painter, rect, image, self.texture.as_ref());
            }
            (ScopeMode::RgbParade, Some(ScopeOutput::Trace(image))) => {
                paint_parade(painter, rect, image, self.texture.as_ref());
            }
            (ScopeMode::Vectorscope, Some(ScopeOutput::Trace(image))) => {
                paint_vectorscope(painter, rect, image, self.texture.as_ref());
            }
            _ => {}
        }
    }

    fn paint_footer(&self, ui: &mut Ui, viewer: &ViewerPanel, palette: &ThemePalette) {
        let (low, high, mean) = match self.cached_output.as_ref() {
            Some(ScopeOutput::Histogram(data)) => (
                data.clipped_low_pct,
                data.clipped_high_pct,
                Some(data.mean_luma),
            ),
            Some(ScopeOutput::Trace(image)) => {
                (image.clipped_low_pct, image.clipped_high_pct, None)
            }
            None => (0.0, 0.0, None),
        };
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(8.0, 2.0);
            let low_color = if low > 0.0 { SCOPE_WARN } else { SCOPE_MUTED };
            let high_color = if high > 0.0 { SCOPE_WARN } else { SCOPE_MUTED };
            ui.label(
                egui::RichText::new(format!("Clip <0: {low:.1}%"))
                    .size(10.0)
                    .color(low_color),
            );
            ui.label(
                egui::RichText::new(format!("Clip >1: {high:.1}%"))
                    .size(10.0)
                    .color(high_color),
            );
            if let Some(mean) = mean {
                ui.label(
                    egui::RichText::new(format!("Mean Y: {mean:.2}"))
                        .size(10.0)
                        .color(SCOPE_TEXT),
                );
            }
            let layer = viewer.effective_layer();
            if layer != "rgba" {
                ui.label(
                    egui::RichText::new(format!("Layer: {}", printable_node_label(layer)))
                        .size(10.0)
                        .strong()
                        .color(palette.viewer_badge_accent),
                );
            }
        });
    }
}

fn scope_transfer_for(transform: DisplayTransform) -> ScopeTransfer {
    match transform {
        DisplayTransform::Linear => ScopeTransfer::Linear,
        DisplayTransform::Srgb | DisplayTransform::AcesTonemap => ScopeTransfer::Srgb,
        DisplayTransform::Rec709 => ScopeTransfer::Rec709,
    }
}

fn transfer_label(transfer: ScopeTransfer) -> &'static str {
    match transfer {
        ScopeTransfer::Linear => "Linear",
        ScopeTransfer::Srgb => "sRGB",
        ScopeTransfer::Rec709 => "Rec.709",
    }
}

fn level_y(rect: Rect, fraction: f32) -> f32 {
    rect.bottom() - rect.height() * fraction.clamp(0.0, 1.0)
}

fn paint_histogram(painter: &Painter, rect: Rect, data: &HistogramData, log_scale: bool) {
    let content = rect.shrink2(vec2(8.0, 10.0));
    if !content.is_positive() {
        return;
    }
    for step in 0..=4 {
        let fraction = step as f32 / 4.0;
        let y = level_y(content, fraction);
        painter.line_segment(
            [pos2(content.left(), y), pos2(content.right(), y)],
            Stroke::new(1.0, SCOPE_GRID),
        );
        let x = content.left() + content.width() * fraction;
        painter.line_segment(
            [pos2(x, content.top()), pos2(x, content.bottom())],
            Stroke::new(1.0, SCOPE_GRID),
        );
    }

    let max_rgb = data.max_rgb.max(1);
    let max_luma = data.max_luma.max(1);
    let baseline = content.bottom();
    let bin_width = content.width() / 256.0;

    for (bins, color) in [
        (&data.r, HIST_RED),
        (&data.g, HIST_GREEN),
        (&data.b, HIST_BLUE),
    ] {
        for (index, &count) in bins.iter().enumerate() {
            let height = scaled_histogram_height(count, max_rgb, log_scale);
            if height <= 0.0 {
                continue;
            }
            let x0 = content.left() + index as f32 * bin_width;
            let x1 = (x0 + bin_width.max(1.0)).min(content.right());
            let y = baseline - content.height() * height;
            painter.rect_filled(
                Rect::from_min_max(pos2(x0, y), pos2(x1, baseline)),
                0.0,
                color,
            );
        }
    }

    let mut luma_points = Vec::with_capacity(256);
    for (index, &count) in data.luma.iter().enumerate() {
        let height = scaled_histogram_height(count, max_luma, log_scale);
        let x = content.left() + (index as f32 + 0.5) * bin_width;
        let y = baseline - content.height() * height;
        luma_points.push(pos2(x, y));
    }
    if luma_points.len() >= 2 {
        painter.add(Shape::line(luma_points, Stroke::new(1.5, HIST_LUMA)));
    }
}

fn scaled_histogram_height(value: u32, max: u32, log_scale: bool) -> f32 {
    if value == 0 || max == 0 {
        return 0.0;
    }
    let value = value as f32;
    let max = max as f32;
    let scaled = if log_scale {
        (1.0 + value).ln() / (1.0 + max).ln()
    } else {
        value / max
    };
    if scaled.is_finite() {
        scaled.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Returns a centered rect with the requested aspect ratio inside `area`.
fn centered_aspect_rect(area: Rect, aspect: f32) -> Rect {
    if !area.is_positive() || !aspect.is_finite() || aspect <= 0.0 {
        return area;
    }
    let area_aspect = area.width() / area.height().max(1.0);
    let size = if area_aspect > aspect {
        vec2(area.height() * aspect, area.height())
    } else {
        vec2(area.width(), area.width() / aspect)
    };
    Rect::from_center_size(area.center(), size)
}

/// Gives Waveform and RGB Parade a balanced, centered card that fills the
/// available height up to a comfortable `1:1` aspect instead of leaving a
/// tall strip of empty plot background.
fn plot_rect_for_mode(mode: ScopeMode, canvas: Rect) -> Rect {
    match mode {
        ScopeMode::Waveform | ScopeMode::RgbParade => {
            let canvas_aspect = canvas.width() / canvas.height().max(1.0);
            let aspect = canvas_aspect.clamp(1.0, 2.0);
            let padded = if canvas.width() > 8.0 && canvas.height() > 8.0 {
                canvas.shrink(2.0)
            } else {
                canvas
            };
            centered_aspect_rect(padded, aspect)
        }
        _ => canvas,
    }
}

fn fit_trace_rect(rect: Rect, native_aspect: f32) -> Rect {
    let area = Rect::from_min_max(
        pos2(rect.left() + 28.0, rect.top() + 6.0),
        pos2(rect.right() - 6.0, rect.bottom() - 6.0),
    );
    if !area.is_positive() || !native_aspect.is_finite() || native_aspect <= 0.0 {
        return rect;
    }
    let area_aspect = area.width() / area.height().max(1.0);
    let display_aspect = area_aspect.clamp(1.0, native_aspect.max(1.0));
    centered_aspect_rect(area, display_aspect)
}

fn paint_ire_graticule(painter: &Painter, trace_rect: Rect) {
    for (label, fraction) in [
        ("100%", 1.0_f32),
        ("75%", 0.75),
        ("50%", 0.5),
        ("25%", 0.25),
        ("0%", 0.0),
    ] {
        let y = level_y(trace_rect, fraction);
        let stroke = if fraction == 0.5 {
            SCOPE_GRID_STRONG
        } else {
            SCOPE_GRID
        };
        painter.line_segment(
            [pos2(trace_rect.left(), y), pos2(trace_rect.right(), y)],
            Stroke::new(1.0, stroke),
        );
        painter.text(
            pos2(trace_rect.left() - 4.0, y),
            Align2::RIGHT_CENTER,
            label,
            FontId::proportional(8.5),
            SCOPE_MUTED,
        );
    }
}

fn paint_trace_texture(painter: &Painter, trace_rect: Rect, texture: Option<&TextureHandle>) {
    if let Some(texture) = texture {
        painter.image(
            texture.id(),
            trace_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
}

fn paint_waveform(
    painter: &Painter,
    rect: Rect,
    image: &TraceImage,
    texture: Option<&TextureHandle>,
) {
    if image.width == 0 || image.height == 0 {
        return;
    }
    let aspect = image.width as f32 / image.height as f32;
    let trace_rect = fit_trace_rect(rect, aspect);
    paint_trace_texture(painter, trace_rect, texture);
    paint_ire_graticule(painter, trace_rect);
    painter.rect_stroke(
        trace_rect,
        0.0,
        Stroke::new(1.0, SCOPE_BORDER),
        StrokeKind::Inside,
    );
}

fn paint_parade(
    painter: &Painter,
    rect: Rect,
    image: &TraceImage,
    texture: Option<&TextureHandle>,
) {
    if image.width == 0 || image.height == 0 {
        return;
    }
    let aspect = image.width as f32 / image.height as f32;
    let trace_rect = fit_trace_rect(rect, aspect);
    paint_trace_texture(painter, trace_rect, texture);
    paint_ire_graticule(painter, trace_rect);

    for fraction in [85.5_f32 / 258.0, 172.5_f32 / 258.0] {
        let x = trace_rect.left() + trace_rect.width() * fraction;
        painter.line_segment(
            [pos2(x, trace_rect.top()), pos2(x, trace_rect.bottom())],
            Stroke::new(1.0, SCOPE_GRID_STRONG),
        );
    }

    for (zone_start, zone_end, label, color) in [
        (0.0_f32, 84.0_f32, "R", TARGET_RED),
        (87.0_f32, 171.0_f32, "G", TARGET_GREEN),
        (174.0_f32, 258.0_f32, "B", TARGET_BLUE),
    ] {
        let x0 = trace_rect.left() + trace_rect.width() * (zone_start / 258.0);
        let x1 = trace_rect.left() + trace_rect.width() * (zone_end / 258.0);
        let zone_rect = Rect::from_min_max(
            pos2(x0 + 1.0, trace_rect.top() + 1.0),
            pos2(x1 - 1.0, trace_rect.bottom() - 1.0),
        );
        let corner = zone_rect.left_top() + vec2(3.0, 2.0);
        painter.text(
            corner,
            Align2::LEFT_TOP,
            label,
            FontId::proportional(10.0),
            color,
        );
    }
    painter.rect_stroke(
        trace_rect,
        0.0,
        Stroke::new(1.0, SCOPE_BORDER),
        StrokeKind::Inside,
    );
}

fn paint_vectorscope(
    painter: &Painter,
    rect: Rect,
    image: &TraceImage,
    texture: Option<&TextureHandle>,
) {
    if image.width == 0 || image.height == 0 {
        return;
    }
    let side = rect.width().min(rect.height());
    if side <= 2.0 {
        return;
    }
    let square = Rect::from_center_size(rect.center(), vec2(side, side));
    let center = square.center();
    let disk_radius = side * 0.5;

    painter.circle_filled(center, disk_radius, SCOPE_DISK);
    painter.circle_stroke(center, disk_radius, Stroke::new(1.0, SCOPE_BORDER));

    painter.line_segment(
        [
            pos2(square.left(), center.y),
            pos2(square.right(), center.y),
        ],
        Stroke::new(1.0, SCOPE_GRID),
    );
    painter.line_segment(
        [
            pos2(center.x, square.top()),
            pos2(center.x, square.bottom()),
        ],
        Stroke::new(1.0, SCOPE_GRID),
    );

    let saturation_100 = side * 0.5 * 0.86;
    let saturation_75 = saturation_100 * 0.75;
    painter.circle_stroke(center, saturation_100, Stroke::new(1.0, SCOPE_GRID_STRONG));
    painter.circle_stroke(center, saturation_75, Stroke::new(1.0, SCOPE_GRID));

    paint_trace_texture(painter, square, texture);

    for (name, (cb, cr)) in vectorscope_targets() {
        let u = (VECTORSCOPE_CENTER_PX + cb * VECTORSCOPE_PIXELS_PER_UNIT) / VECTORSCOPE_TRACE_SIZE;
        let v = (VECTORSCOPE_CENTER_PX - cr * VECTORSCOPE_PIXELS_PER_UNIT) / VECTORSCOPE_TRACE_SIZE;
        let pos = pos2(
            square.left() + u * square.width(),
            square.top() + v * square.height(),
        );
        let color = target_color(name);
        let box_rect = Rect::from_center_size(pos, vec2(13.0, 13.0));
        painter.rect_filled(
            box_rect,
            2.0,
            Color32::from_rgba_unmultiplied(8, 10, 14, 218),
        );
        painter.rect_stroke(box_rect, 2.0, Stroke::new(1.0, color), StrokeKind::Inside);
        painter.text(
            pos,
            Align2::CENTER_CENTER,
            name,
            FontId::monospace(8.5),
            color,
        );
    }
}

fn target_color(name: &str) -> Color32 {
    match name {
        "R" => TARGET_RED,
        "Y" => TARGET_YELLOW,
        "G" => TARGET_GREEN,
        "C" => TARGET_CYAN,
        "B" => TARGET_BLUE,
        "M" => TARGET_MAGENTA,
        _ => SCOPE_TEXT,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use egui::{Pos2, Vec2};
    use tanova_kernel::{FrameNotification, NodeId, Packet};
    use tanova_render::{Channel, ChannelPlane, EdgeMode, Format, Raster2D, TileBuffer};

    use super::*;
    use crate::theme::{StudioTheme, palette};

    fn fixture_raster(with_depth: bool) -> Raster2D {
        let format = Format::new("scope_test", 8, 8, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        for (channel, value) in [
            (Channel::RgbaRed, 0.75),
            (Channel::RgbaGreen, 0.25),
            (Channel::RgbaBlue, 0.125),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            raster.insert_channel(channel, plane);
        }
        if with_depth {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.5)));
            }
            raster.insert_channel(Channel::DepthZ, plane);
        }
        raster
    }

    fn fixture_viewer(epoch: u64, with_depth: bool) -> ViewerPanel {
        let node = NodeId(1);
        let mut viewer = ViewerPanel::new();
        viewer.bind(Some(node));
        let mut packet = Packet::new();
        packet.insert(fixture_raster(with_depth));
        viewer.set_frame(&FrameNotification::frame(node, epoch, Arc::new(packet)));
        viewer
    }

    fn render_panel(ctx: &egui::Context, panel: &mut ScopesPanel, viewer: &ViewerPanel) {
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(320.0, 520.0));
        ctx.run_pass(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                ctx.root_ui(|ui| {
                    let palette = palette(StudioTheme::Classic);
                    panel.ui(ui, viewer, &palette);
                });
            },
        )
        .drop_without_applying_deltas();
    }

    #[test]
    fn cache_hits_skip_recomputation_on_idle_repaints() {
        let ctx = egui::Context::default();
        let viewer = fixture_viewer(1, false);
        let mut panel = ScopesPanel::default();
        assert!(!panel.has_cached_resources());
        render_panel(&ctx, &mut panel, &viewer);
        render_panel(&ctx, &mut panel, &viewer);
        render_panel(&ctx, &mut panel, &viewer);
        assert_eq!(panel.recompute_count, 1);
        assert!(matches!(
            panel.cached_output,
            Some(ScopeOutput::Histogram(_))
        ));
        assert!(panel.cached_key.is_some());
    }

    #[test]
    fn cache_invalidates_on_mode_epoch_or_layer_change() {
        let ctx = egui::Context::default();
        let viewer = fixture_viewer(1, true);
        let mut panel = ScopesPanel::default();
        render_panel(&ctx, &mut panel, &viewer);
        assert_eq!(panel.recompute_count, 1);

        for (index, mode) in [
            ScopeMode::Waveform,
            ScopeMode::RgbParade,
            ScopeMode::Vectorscope,
        ]
        .into_iter()
        .enumerate()
        {
            panel.mode = mode;
            render_panel(&ctx, &mut panel, &viewer);
            assert_eq!(panel.recompute_count, 2 + index as u64);
            assert!(panel.texture.is_some());
            assert!(matches!(panel.cached_output, Some(ScopeOutput::Trace(_))));
            let cached_texture = panel.texture.clone();
            render_panel(&ctx, &mut panel, &viewer);
            assert_eq!(panel.recompute_count, 2 + index as u64);
            assert_eq!(
                panel.texture.as_ref().map(|t| t.id()),
                cached_texture.map(|t| t.id())
            );
        }

        panel.mode = ScopeMode::Histogram;
        render_panel(&ctx, &mut panel, &viewer);
        assert_eq!(panel.recompute_count, 5);
        assert!(panel.texture.is_none());

        let newer_epoch = fixture_viewer(2, true);
        render_panel(&ctx, &mut panel, &newer_epoch);
        assert_eq!(panel.recompute_count, 6);

        let mut layered = fixture_viewer(2, true);
        layered.set_active_layer("depth.Z");
        render_panel(&ctx, &mut panel, &layered);
        assert_eq!(panel.recompute_count, 7);
    }

    #[test]
    fn release_resources_drops_cached_output_and_texture() {
        let ctx = egui::Context::default();
        let viewer = fixture_viewer(3, false);
        let mut panel = ScopesPanel {
            mode: ScopeMode::Waveform,
            ..ScopesPanel::default()
        };
        render_panel(&ctx, &mut panel, &viewer);
        assert!(panel.cached_key.is_some());
        assert!(panel.cached_output.is_some());
        assert!(panel.texture.is_some());
        assert!(panel.texture_size.is_some());

        panel.release_resources();
        assert!(panel.cached_key.is_none());
        assert!(panel.cached_output.is_none());
        assert!(panel.texture.is_none());
        assert!(panel.texture_size.is_none());
        assert!(!panel.has_cached_resources());
    }

    #[test]
    fn vectorscope_target_projection_stays_inside_unit_square() {
        for (name, (cb, cr)) in vectorscope_targets() {
            let u =
                (VECTORSCOPE_CENTER_PX + cb * VECTORSCOPE_PIXELS_PER_UNIT) / VECTORSCOPE_TRACE_SIZE;
            let v =
                (VECTORSCOPE_CENTER_PX - cr * VECTORSCOPE_PIXELS_PER_UNIT) / VECTORSCOPE_TRACE_SIZE;
            assert!(u > 0.0 && u < 1.0, "{name} u={u}");
            assert!(v > 0.0 && v < 1.0, "{name} v={v}");
        }
    }
}
