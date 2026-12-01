//! Shared studio modal design system.
//!
//! Restrained, achromatic pro-tool chrome for every Tanova modal: a
//! calibrated neutral luminance ladder, whisper-quiet light edges, IBM Plex
//! typography, and borderless ghost controls. Accent color is reserved for
//! the viewer and for semantic status, so the interface never tints the
//! image being graded.

use std::sync::Arc;

use egui::{Color32, CornerRadius, Frame, Margin, Response, Stroke, StrokeKind, Ui};

use crate::fonts::{SEMIBOLD_FAMILY, semibold_text};
use crate::theme::{StudioTheme, palette};

/// Semantic accent for a modal status indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModalTone {
    Accent,
    Warning,
    Danger,
    Success,
}

/// Visual weight of a modal action button.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonTier {
    Primary,
    Secondary,
    Destructive,
}

/// Palette and geometry shared by every studio modal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModalStyle {
    pub corner_radius: u8,
    pub header_bg: Color32,
    pub selection_fill: Color32,
    pub surface_bg: Color32,
    pub recessed_bg: Color32,
    pub control_bg: Color32,
    pub control_hover: Color32,
    pub border: Color32,
    pub top_highlight: Color32,
    pub divider: Color32,
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,
    pub accent: Color32,
    pub warning: Color32,
    pub danger: Color32,
    pub success: Color32,
    pub primary_btn_fill: Color32,
    pub primary_btn_hover: Color32,
    pub primary_btn_fg: Color32,
    pub scrim_color: Color32,
}

impl ModalStyle {
    /// Builds the calibrated modal palette for one studio theme.
    pub fn for_theme(theme: StudioTheme) -> Self {
        let pal = palette(theme);
        let accent = pal.selected_rim;
        Self {
            corner_radius: pal.card_corner_radius,
            surface_bg: pal.panel_bg,
            header_bg: pal.canvas_bg.lerp_to_gamma(pal.widget_bg, 0.35),
            recessed_bg: pal.panel_bg.lerp_to_gamma(pal.card_shadow, 0.25),
            control_bg: pal.card_body_bg.lerp_to_gamma(pal.widget_bg, 0.25),
            control_hover: pal.widget_bg,
            selection_fill: Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 52),
            border: pal.card_border,
            top_highlight: Color32::from_white_alpha(30),
            divider: pal.grid_line,
            text_primary: Color32::from_rgb(238, 238, 240),
            text_secondary: Color32::from_rgb(164, 166, 172),
            text_muted: Color32::from_rgb(115, 118, 126),
            accent: pal.selected_rim,
            warning: Color32::from_rgb(228, 168, 62),
            danger: Color32::from_rgb(224, 92, 88),
            success: Color32::from_rgb(82, 196, 128),
            primary_btn_fill: pal.card_body_bg.lerp_to_gamma(pal.widget_bg, 0.25),
            primary_btn_hover: pal.widget_bg.lerp_to_gamma(accent, 0.12),
            primary_btn_fg: Color32::from_rgb(238, 238, 240),
            scrim_color: Color32::from_black_alpha(155),
        }
    }

    /// Resolves the color for a semantic tone.
    pub fn tone_color(&self, tone: ModalTone) -> Color32 {
        match tone {
            ModalTone::Accent => self.accent,
            ModalTone::Warning => self.warning,
            ModalTone::Danger => self.danger,
            ModalTone::Success => self.success,
        }
    }
}

/// Paints a full-viewport translucent backdrop that swallows pointer input.
///
/// The scrim lives on the `Middle` layer, above the `Background` panels but
/// below the `Foreground` modal window, so the window and its popups stay
/// interactive even if the scrim is clicked and raised to the top of its layer.
pub fn draw_modal_scrim(ctx: &egui::Context, id: egui::Id, style: &ModalStyle) {
    let rect = ctx.content_rect();
    egui::Area::new(id)
        .order(egui::Order::Middle)
        .fixed_pos(rect.min)
        .interactable(true)
        .show(ctx, |ui| {
            ui.set_min_size(rect.size());
            let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
            // Keep the interaction registered so clicks cannot fall through.
            let _ = response.hovered();
            ui.painter().rect_filled(rect, 0.0, style.scrim_color);
        });
}

/// Rounded modal shell frame with a hairline edge and deep soft shadow.
pub fn modal_window_frame(style: &ModalStyle) -> Frame {
    Frame::new()
        .fill(style.surface_bg)
        .stroke(Stroke::new(1.0, style.border))
        .corner_radius(CornerRadius::same(style.corner_radius))
        .inner_margin(Margin::ZERO)
        .shadow(egui::epaint::Shadow {
            offset: [0, 14],
            blur: 32,
            spread: 0,
            color: Color32::from_black_alpha(165),
        })
}

/// Draws the full-width header and reports a click on its close affordance.
pub fn draw_modal_header(
    ui: &mut Ui,
    style: &ModalStyle,
    _tone: ModalTone,
    title: &str,
    subtitle: Option<&str>,
    close_enabled: bool,
) -> bool {
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 32.0), egui::Sense::hover());
    let radius = f32::from(style.corner_radius);
    let painter = ui.painter();
    painter.rect_filled(
        rect,
        CornerRadius {
            nw: style.corner_radius,
            ne: style.corner_radius,
            sw: 0,
            se: 0,
        },
        style.header_bg,
    );
    painter.rect_stroke(
        egui::Rect::from_center_size(
            egui::pos2(rect.left() + 15.0, rect.center().y),
            egui::vec2(10.0, 10.0),
        ),
        2.0,
        Stroke::new(1.0, style.text_secondary),
        StrokeKind::Inside,
    );
    painter.hline(
        rect.left() + radius..=rect.right() - radius,
        rect.top() + 0.5,
        Stroke::new(1.0, style.top_highlight),
    );
    painter.hline(
        rect.x_range(),
        rect.bottom() - 0.5,
        Stroke::new(1.0, style.divider),
    );
    let close = egui::Rect::from_center_size(
        egui::pos2(rect.right() - 16.0, rect.center().y),
        egui::vec2(24.0, 24.0),
    );
    let response = close_enabled.then(|| {
        ui.interact(
            close,
            ui.make_persistent_id("modal_close"),
            egui::Sense::click(),
        )
    });
    let mut labels = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(egui::Rect::from_min_max(
                rect.min + egui::vec2(30.0, 0.0),
                egui::pos2(close.left() - 8.0, rect.bottom()),
            ))
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
    );
    labels.set_clip_rect(ui.clip_rect().intersect(labels.max_rect()));
    labels.spacing_mut().item_spacing.x = 10.0;
    labels.add(egui::Label::new(semibold_text(title, 13.5, style.text_primary)).truncate());
    if let Some(subtitle) = subtitle {
        labels.add(
            egui::Label::new(
                egui::RichText::new(subtitle)
                    .size(12.0)
                    .color(style.text_muted),
            )
            .truncate(),
        );
    }
    if let Some(response) = response {
        if response.hovered() {
            ui.painter().rect_filled(close, 4.0, style.control_hover);
        }
        let c = close.center();
        for dx in [-3.0, 3.0] {
            ui.painter().line_segment(
                [c + egui::vec2(dx, -3.0), c + egui::vec2(-dx, 3.0)],
                Stroke::new(1.0, style.text_secondary),
            );
        }
        response.clicked()
    } else {
        false
    }
}

/// Draws an edge-to-edge divider and an inset, two-sided action row.
/// The right closure lays out its actions from right to left.
pub fn draw_modal_footer(
    ui: &mut Ui,
    style: &ModalStyle,
    left: impl FnOnce(&mut Ui),
    right: impl FnOnce(&mut Ui),
) {
    let (line, _) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 1.0), egui::Sense::hover());
    ui.painter().rect_filled(line, 0.0, style.divider);
    Frame::new()
        .inner_margin(Margin {
            left: 20,
            right: 20,
            top: 12,
            bottom: 14,
        })
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                left(ui);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right);
            });
        });
}

/// Leading mark for a painted list row.
pub enum RowMark<'a> {
    None,
    Dot(Color32),
    Node(&'a str, Color32),
    Icon(fn(&egui::Painter, egui::Rect, Color32), Color32),
    Tag(&'a str, Color32),
}

/// Draws a single full-width, clipped list row.
pub fn draw_list_row(
    ui: &mut Ui,
    style: &ModalStyle,
    height: f32,
    mark: RowMark<'_>,
    label: &str,
    metadata: &str,
    selected: bool,
) -> Response {
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), height),
        egui::Sense::click(),
    );
    if !ui.is_rect_visible(rect) {
        return response;
    }
    let painter = ui.painter().with_clip_rect(rect);
    if selected || response.hovered() {
        painter.rect_filled(
            rect,
            4.0,
            if selected {
                if matches!(mark, RowMark::None) {
                    style.control_hover
                } else {
                    style.selection_fill
                }
            } else {
                Color32::from_white_alpha(10)
            },
        );
    }
    let y = rect.center().y;
    let x = match mark {
        RowMark::None => 10.0,
        RowMark::Dot(color) => {
            painter.circle_filled(egui::pos2(rect.left() + 12.0, y), 3.0, color);
            26.0
        }
        RowMark::Icon(icon, color) => {
            icon(
                &painter,
                egui::Rect::from_center_size(
                    egui::pos2(rect.left() + 15.0, y),
                    egui::vec2(12.0, 12.0),
                ),
                color,
            );
            30.0
        }
        RowMark::Node(kind, color) => {
            paint_icon_node_glyph(
                &painter,
                egui::Rect::from_center_size(
                    egui::pos2(rect.left() + 15.0, y),
                    egui::vec2(12.0, 12.0),
                ),
                kind,
                color,
            );
            30.0
        }
        RowMark::Tag(tag, color) => {
            if selected {
                painter.rect_filled(
                    egui::Rect::from_min_size(
                        rect.min + egui::vec2(0.0, 4.0),
                        egui::vec2(2.0, height - 8.0),
                    ),
                    1.0,
                    style.accent,
                );
            }
            painter.text(
                egui::pos2(rect.left() + 10.0, y),
                egui::Align2::LEFT_CENTER,
                tag,
                egui::FontId::monospace(10.5),
                color,
            );
            56.0
        }
    };
    let right = rect.right() - 10.0;
    let meta = painter.layout_no_wrap(
        metadata.to_owned(),
        egui::FontId::proportional(10.5),
        style.text_muted,
    );
    let label_right = right - meta.size().x - if metadata.is_empty() { 0.0 } else { 8.0 };
    if label_right > rect.left() + x {
        painter
            .with_clip_rect(egui::Rect::from_min_max(
                rect.min,
                egui::pos2(label_right, rect.bottom()),
            ))
            .text(
                egui::pos2(rect.left() + x, y),
                egui::Align2::LEFT_CENTER,
                label,
                egui::FontId::proportional(12.5),
                style.text_primary,
            );
    }
    if !metadata.is_empty() {
        painter.galley(
            egui::pos2(right - meta.size().x, y - meta.size().y * 0.5),
            meta,
            style.text_muted,
        );
    }
    response
}

/// Paints a counter-clockwise reset arrow without a font glyph.
pub fn paint_icon_reset(painter: &egui::Painter, rect: egui::Rect, color: Color32) {
    let center = rect.center();
    let radius = rect.width().min(rect.height()) * 0.38;
    let point = |angle: f32| center + egui::vec2(angle.cos(), angle.sin()) * radius;
    let start = -2.6;
    let end = 2.55;
    let stroke = Stroke::new(1.0, color);
    let arc = (0..=12)
        .map(|step| point(start + (end - start) * step as f32 / 12.0))
        .collect();
    painter.add(egui::Shape::line(arc, stroke));
    let tip = point(start);
    painter.line_segment([tip, tip + egui::vec2(0.0, -3.0)], stroke);
    painter.line_segment([tip, tip + egui::vec2(3.0, 0.0)], stroke);
}

pub fn paint_icon_folder(p: &egui::Painter, r: egui::Rect, color: Color32) {
    let stroke = Stroke::new(1.0, color);
    let c = r.center();
    p.add(egui::Shape::closed_line(
        vec![
            egui::pos2(r.left(), r.bottom() - 1.0),
            egui::pos2(r.left(), r.top() + 2.0),
            egui::pos2(c.x - 1.0, r.top() + 2.0),
            egui::pos2(c.x + 1.0, r.top() + 4.0),
            egui::pos2(r.right(), r.top() + 4.0),
            egui::pos2(r.right(), r.bottom() - 1.0),
        ],
        stroke,
    ));
}

pub fn paint_icon_file(p: &egui::Painter, r: egui::Rect, color: Color32) {
    let stroke = Stroke::new(1.0, color);
    let r = r.shrink2(egui::vec2(2.0, 0.0));
    let fold = egui::pos2(r.right() - 3.0, r.top() + 3.0);
    p.add(egui::Shape::closed_line(
        vec![
            r.left_top(),
            egui::pos2(fold.x, r.top()),
            egui::pos2(r.right(), fold.y),
            r.right_bottom(),
            r.left_bottom(),
        ],
        stroke,
    ));
    p.add(egui::Shape::line(
        vec![
            egui::pos2(fold.x, r.top()),
            fold,
            egui::pos2(r.right(), fold.y),
        ],
        stroke,
    ));
}

pub fn paint_icon_home(p: &egui::Painter, r: egui::Rect, color: Color32) {
    p.add(egui::Shape::closed_line(
        vec![
            r.left_bottom(),
            egui::pos2(r.left(), r.center().y),
            r.center_top(),
            egui::pos2(r.right(), r.center().y),
            r.right_bottom(),
        ],
        Stroke::new(1.0, color),
    ));
}
pub fn paint_icon_clock(p: &egui::Painter, r: egui::Rect, color: Color32) {
    let c = r.center();
    let stroke = Stroke::new(1.0, color);
    p.circle_stroke(c, r.width() * 0.45, stroke);
    p.add(egui::Shape::line(
        vec![c - egui::vec2(0.0, 3.0), c, c + egui::vec2(2.0, 1.0)],
        stroke,
    ));
}
pub fn paint_icon_search(p: &egui::Painter, r: egui::Rect, color: Color32) {
    let c = r.center() - egui::vec2(1.0, 1.0);
    let stroke = Stroke::new(1.0, color);
    p.circle_stroke(c, r.width() * 0.3, stroke);
    p.line_segment([c + egui::vec2(2.5, 2.5), r.right_bottom()], stroke);
}
pub fn paint_icon_node_glyph(p: &egui::Painter, r: egui::Rect, kind: &str, color: Color32) {
    let stroke = Stroke::new(1.0, color);
    match kind {
        "Read" | "Write" => paint_icon_file(p, r, color),
        "Dot" => {
            p.circle_stroke(r.center(), 2.5, stroke);
        }
        "BackdropNode" => {
            p.rect_stroke(r, 1.0, stroke, StrokeKind::Inside);
        }
        _ => {
            p.rect_stroke(r.shrink(1.5), 2.0, stroke, StrokeKind::Inside);
            p.line_segment(
                [r.center_top(), r.center_top() + egui::vec2(0.0, 2.0)],
                stroke,
            );
            p.line_segment(
                [r.center_bottom(), r.center_bottom() - egui::vec2(0.0, 2.0)],
                stroke,
            );
        }
    }
}

/// One action button with the visual weight of its [`ButtonTier`].
pub fn styled_button(
    ui: &mut Ui,
    style: &ModalStyle,
    tier: ButtonTier,
    label: &str,
    enabled: bool,
) -> Response {
    struct Look {
        fill: Color32,
        hover_fill: Color32,
        text: Color32,
        hover_text: Color32,
        border: Color32,
        hover_border: Color32,
        h_padding: f32,
        semibold: bool,
    }

    let neutral = Color32::from_white_alpha(36);
    let (hover_fill, border, hover_border) = match tier {
        ButtonTier::Primary => (style.primary_btn_hover, style.accent, style.accent),
        ButtonTier::Secondary => (style.control_hover, neutral, neutral),
        ButtonTier::Destructive => (Color32::from_rgb(64, 32, 34), neutral, style.danger),
    };
    let look = Look {
        fill: style.control_bg,
        hover_fill,
        text: style.text_primary,
        hover_text: style.text_primary,
        border,
        hover_border,
        h_padding: if tier == ButtonTier::Primary {
            16.0
        } else {
            12.0
        },
        semibold: tier == ButtonTier::Primary,
    };

    let font = if look.semibold {
        egui::FontId::new(12.5, egui::FontFamily::Name(Arc::from(SEMIBOLD_FAMILY)))
    } else {
        egui::FontId::proportional(12.0)
    };
    let measured = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), look.text);
    let size = egui::vec2(measured.size().x + look.h_padding * 2.0, 26.0);
    let sense = if enabled {
        egui::Sense::click()
    } else {
        egui::Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(size, sense);
    let hovered = enabled && response.hovered();

    let fill = if !enabled {
        Color32::TRANSPARENT
    } else if hovered {
        look.hover_fill
    } else {
        look.fill
    };
    let border = if !enabled {
        Color32::TRANSPARENT
    } else if hovered {
        look.hover_border
    } else {
        look.border
    };
    let text_color = if !enabled {
        style.text_muted
    } else if hovered {
        look.hover_text
    } else {
        look.text
    };
    ui.painter().rect(
        rect,
        CornerRadius::same(3),
        fill,
        Stroke::new(
            if tier == ButtonTier::Primary {
                1.5
            } else {
                1.0
            },
            border,
        ),
        StrokeKind::Inside,
    );
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), font, text_color);
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, text_color);
    response
}

/// Unified segmented control. Returns `Some(new_index)` when a new option is clicked.
pub fn draw_segmented_control(
    ui: &mut Ui,
    style: &ModalStyle,
    id_salt: &str,
    options: &[&str],
    selected: usize,
) -> Option<usize> {
    let mut new_selection = None;
    Frame::new()
        .fill(style.recessed_bg)
        .corner_radius(CornerRadius::same(style.corner_radius))
        .inner_margin(Margin::same(2))
        .show(ui, |ui| {
            ui.push_id(id_salt, |ui| {
                ui.horizontal(|ui| {
                    for (idx, option) in options.iter().enumerate() {
                        let font = egui::FontId::proportional(11.5);
                        let measured = ui.painter().layout_no_wrap(
                            (*option).to_string(),
                            font.clone(),
                            style.text_secondary,
                        );
                        let size = egui::vec2(measured.size().x + 20.0, 24.0);
                        let (rect, response) = ui.allocate_exact_size(size, egui::Sense::click());
                        let active = idx == selected;
                        let hovered = response.hovered();
                        if active {
                            ui.painter().rect_filled(
                                rect,
                                CornerRadius::same(style.corner_radius.saturating_sub(1).max(2)),
                                style.control_hover,
                            );
                        } else if hovered {
                            ui.painter().rect_filled(
                                rect,
                                CornerRadius::same(style.corner_radius.saturating_sub(1).max(2)),
                                style.control_bg,
                            );
                        }
                        let color = if active || hovered {
                            style.text_primary
                        } else {
                            style.text_secondary
                        };
                        let galley =
                            ui.painter()
                                .layout_no_wrap((*option).to_string(), font, color);
                        ui.painter()
                            .galley(rect.center() - galley.size() * 0.5, galley, color);
                        if response.clicked() && !active {
                            new_selection = Some(idx);
                        }
                    }
                });
            });
        });
    new_selection
}

/// Thin 4 px progress track with a rounded fill.
pub fn draw_thin_progress_bar(ui: &mut Ui, style: &ModalStyle, fraction: f32, fill_color: Color32) {
    let width = ui.available_width().max(1.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(width, 4.0), egui::Sense::hover());
    let radius = CornerRadius::same(2);
    ui.painter().rect_filled(rect, radius, style.recessed_bg);
    let fraction = fraction.clamp(0.0, 1.0);
    if fraction > 0.0 {
        let fill =
            egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * fraction, rect.height()));
        ui.painter().rect_filled(fill, radius, fill_color);
    }
}

/// Tiny monospace keycap hint, e.g. `Esc` or `Enter`.
pub fn draw_keycap_hint(ui: &mut Ui, style: &ModalStyle, key: &str) {
    let galley = ui.painter().layout_no_wrap(
        key.to_string(),
        egui::FontId::monospace(10.5),
        style.text_muted,
    );
    let size = galley.size() + egui::vec2(10.0, 4.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter().rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, Color32::from_white_alpha(18)),
        StrokeKind::Inside,
    );
    ui.painter().galley(
        rect.center() - galley.size() * 0.5,
        galley,
        style.text_muted,
    );
}

/// Compact muted monospace tag pill, ready for the Pass 2 file browser.
pub fn draw_tag_pill(ui: &mut Ui, label: &str, bg: Color32, fg: Color32) {
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_string(), egui::FontId::monospace(10.5), fg);
    let size = galley.size() + egui::vec2(10.0, 4.0);
    let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
    ui.painter().rect_filled(rect, CornerRadius::same(3), bg);
    ui.painter()
        .galley(rect.center() - galley.size() * 0.5, galley, fg);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn luminance(color: Color32) -> f32 {
        0.299 * f32::from(color.r()) + 0.587 * f32::from(color.g()) + 0.114 * f32::from(color.b())
    }

    #[test]
    fn modal_style_themes_are_distinct_and_primary_cta_is_high_contrast() {
        let classic = ModalStyle::for_theme(StudioTheme::Classic);
        let slate = ModalStyle::for_theme(StudioTheme::Slate);
        let midnight = ModalStyle::for_theme(StudioTheme::Midnight);

        assert_ne!(classic.surface_bg, slate.surface_bg);
        assert_ne!(slate.surface_bg, midnight.surface_bg);
        assert_ne!(classic.surface_bg, midnight.surface_bg);

        for style in [classic, slate, midnight] {
            let contrast =
                (luminance(style.primary_btn_fill) - luminance(style.primary_btn_fg)).abs();
            assert!(
                contrast > 150.0,
                "primary CTA text must stay high contrast, got {contrast}"
            );
        }
    }

    #[test]
    fn modal_tone_colors_are_distinct() {
        for theme in [
            StudioTheme::Classic,
            StudioTheme::Slate,
            StudioTheme::Midnight,
        ] {
            let style = ModalStyle::for_theme(theme);
            let accent = style.tone_color(ModalTone::Accent);
            let warning = style.tone_color(ModalTone::Warning);
            let danger = style.tone_color(ModalTone::Danger);
            let success = style.tone_color(ModalTone::Success);

            assert_ne!(accent, warning, "{theme:?}: accent vs warning");
            assert_ne!(accent, danger, "{theme:?}: accent vs danger");
            assert_ne!(accent, success, "{theme:?}: accent vs success");
            assert_ne!(warning, danger, "{theme:?}: warning vs danger");
            assert_ne!(warning, success, "{theme:?}: warning vs success");
            assert_ne!(danger, success, "{theme:?}: danger vs success");
        }
    }

    #[test]
    fn neutral_surfaces_stay_achromatic_and_ordered() {
        for theme in [
            StudioTheme::Classic,
            StudioTheme::Slate,
            StudioTheme::Midnight,
        ] {
            let style = ModalStyle::for_theme(theme);
            let pal = palette(theme);
            assert_eq!(style.surface_bg, pal.panel_bg);
            assert_eq!(style.accent, pal.selected_rim);
            assert_eq!(style.selection_fill.a(), 52);
            assert!(
                luminance(style.control_hover) > luminance(style.control_bg),
                "{theme:?}: hover controls must lift above resting controls"
            );
        }
    }
}
