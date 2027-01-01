//! Tanova node cartridges.
//!
//! Each node lives in exactly one file (e.g. `src/blur.rs`) and registers
//! itself with the kernel's global registry via `inventory`.

pub mod backdrop;
pub mod blur;
pub mod checkerboard;
pub mod chroma_key;
pub mod clamp;
pub mod color_correct;
pub mod colorspace;
pub mod constant;
pub mod copy;
pub mod corner_pin;
pub mod crop;
pub mod cube_lut;
pub use cube_lut::{clear_cube_lut_cache, invalidate_cube_lut_path};
pub mod defocus;
pub mod dot;
pub mod dummy;
pub mod edge_blur;
pub mod erode;
pub mod frame_hold;
pub mod glow;
pub mod grade;
pub mod grain;
pub mod hue_shift;
pub mod invert;
pub mod keyer;
pub mod merge;
pub mod mirror;
pub mod noise;
pub mod noop;
pub mod premult;
pub mod ramp;
pub mod read;
pub mod reformat;
pub mod roto;
pub mod roto_paint;
pub mod saturation;
pub mod shuffle;
pub mod st_map;
pub mod sticky_note;
pub mod switch;
pub mod text;
pub mod time_offset;
pub mod tracker;
pub mod transform;
pub mod unpremult;
pub mod util;
pub mod viewer;
pub mod write;

pub use backdrop::BackdropNode;
pub use blur::BlurNode;
pub use checkerboard::CheckerBoardNode;
pub use chroma_key::ChromaKeyNode;
pub use clamp::ClampNode;
pub use color_correct::ColorCorrectNode;
pub use constant::{ConstantNode, DEFAULT_COLOR};
pub use copy::CopyNode;
pub use corner_pin::CornerPinNode;
pub use crop::CropNode;
pub use defocus::DefocusNode;
pub use dot::DotNode;
pub use dummy::{DEFAULT_MESSAGE, DummyNode, DummyPayload};
pub use edge_blur::EdgeBlurNode;
pub use erode::ErodeNode;
pub use frame_hold::FrameHoldNode;
pub use glow::GlowNode;
pub use grade::{GradeNode, grade_op};
pub use grain::GrainNode;
pub use hue_shift::HueShiftNode;
pub use invert::InvertNode;
pub use keyer::KeyerNode;
pub use merge::Merge2Node;
pub use mirror::MirrorNode;
pub use noise::NoiseNode;
pub use noop::NoOpNode;
pub use premult::PremultNode;
pub use ramp::RampNode;
pub use read::ReadNode;
pub use reformat::ReformatNode;
pub use roto::RotoNode;
pub use roto_paint::RotoPaintNode;
pub use saturation::SaturationNode;
pub use shuffle::ShuffleNode;
pub use st_map::STMapNode;
pub use sticky_note::StickyNoteNode;
pub use switch::SwitchNode;
pub use text::TextNode;
pub use time_offset::TimeOffsetNode;
pub use tracker::{TrackerExportKind, TrackerNode, build_tracker_export_batch};
pub use transform::TransformNode;
pub use unpremult::UnpremultNode;
pub use viewer::ViewerNode;
pub use write::{
    WriteNode, default_knobs as write_default_knobs, export_packet_with_write_knobs,
    export_packet_with_write_knobs_in_context, resolve_write_output_path,
    resolve_write_output_path_in_context,
};

/// Forces this crate, and therefore its `inventory` constructors, to be linked.
///
/// Binaries and integration tests call this before using the registry so the
/// linker cannot dead-strip the cartridge submissions.
pub fn ensure_linked() {}

pub use colorspace::ColorspaceNode;
pub use cube_lut::CubeLutNode;
