//! Stateless Tanova UI layer.
//!
//! Widgets never mutate application state directly; they emit
//! `UndoableCommand`s for the kernel message bus. The node graph is drawn on
//! a custom `egui::Painter` with top-to-bottom B-pipe topology.

pub mod canvas;
pub mod curve_editor;
pub mod dope_sheet;
pub mod fonts;
pub mod keymap;
pub mod modal_style;
pub mod overlay;
pub mod properties;
pub mod render_dialog;
pub mod scope;
pub mod theme;
pub mod viewer;
pub mod workflow;

pub use canvas::{
    CanvasEdge, CanvasNode, DOT_SIZE, GraphMirror, NODE_SIZE, NodeCanvas, NodeCanvasState,
    PortSide, RotoWorkflowMode, WireDrag, compute_smart_paste_offset, input_port_side,
    is_backdrop_node, is_dot_node, mask_port_for_kind, node_world_size, nuke_key_to_node_kind,
    nuke_workflow_binding_message, printable_node_label, spawn_node_message,
    spawn_node_message_with_workflow, viewer_message,
};
pub use curve_editor::CurveEditorPanel;
pub use dope_sheet::{
    DopeFilterMode, DopeKeyId, DopeSheetPanel, DopeTrack, DopeTrackTarget, collect_tracks,
};
pub use fonts::{
    SEMIBOLD_FAMILY, install_studio_fonts, mono_text, semibold_text, studio_font_definitions,
};
pub use keymap::{AnimationKeymap, EditorAction, KeyBinding, KeymapContext, KeymapRegistry};
pub use modal_style::{
    ButtonTier, ModalStyle, ModalTone, RowMark, draw_keycap_hint, draw_list_row, draw_modal_footer,
    draw_modal_header, draw_modal_scrim, draw_segmented_control, draw_tag_pill,
    draw_thin_progress_bar, modal_window_frame, paint_icon_clock, paint_icon_file,
    paint_icon_folder, paint_icon_home, paint_icon_node_glyph, paint_icon_search, styled_button,
};
pub use overlay::ChromaKeyPickState;
pub use properties::{
    ChromaKeyPickAction, FileBrowseRequest, MediaReloadRequest, PropertiesPanel, TrackUiRequest,
    TrackerExportPreset, TrackerExportRequest, TrackerUiState,
};
pub use render_dialog::{
    RenderDialogAction, RenderDialogConfig, RenderDialogState, RenderRangePreset, RenderRequest,
    WriteNodeOption, show_render_dialog,
};
pub use scope::ScopesPanel;
pub use theme::{
    NodeCategory, StudioTheme, ThemePalette, apply_theme_visuals, backdrop_tint_color,
    node_category, palette,
};
pub use viewer::ViewerPanel;
pub use workflow::ViewerWorkflow;
