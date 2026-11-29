//! Stateless Tanova UI layer.
//!
//! Widgets never mutate application state directly; they emit
//! `UndoableCommand`s for the kernel message bus. The node graph is drawn on
//! a custom `egui::Painter` with top-to-bottom B-pipe topology.

pub mod canvas;
pub mod curve_editor;
pub mod overlay;
pub mod properties;
pub mod render_dialog;
pub mod theme;
pub mod viewer;
pub mod workflow;

pub use canvas::{
    CanvasEdge, CanvasNode, DOT_SIZE, GraphMirror, NODE_SIZE, NodeCanvas, NodeCanvasState,
    PortSide, WireDrag, compute_smart_paste_offset, input_port_side, is_backdrop_node, is_dot_node,
    node_world_size, nuke_key_to_node_kind, nuke_workflow_binding_message, spawn_node_message,
    viewer_message,
};
pub use curve_editor::CurveEditorPanel;
pub use overlay::ChromaKeyPickState;
pub use properties::{ChromaKeyPickAction, FileBrowseRequest, PropertiesPanel};
pub use render_dialog::{
    RenderDialogAction, RenderDialogConfig, RenderDialogState, RenderRequest, show_render_dialog,
};
pub use theme::{
    NodeCategory, StudioTheme, ThemePalette, apply_theme_visuals, backdrop_tint_color,
    node_category, palette,
};
pub use viewer::ViewerPanel;
pub use workflow::ViewerWorkflow;
