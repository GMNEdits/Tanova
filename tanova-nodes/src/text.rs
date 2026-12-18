//! Text slate and burn-in generator.
//!
//! Renders multi-line text using an embedded zero-dependency 5x7 bitmap font,
//! with optional backing box, drop shadow, and masked composite over an input
//! plate. Supports standalone generation at project format and inline mode
//! inheriting the input plate's format, bbox, and edge mode. All non-RGBA
//! AOV planes (DepthZ, Custom) are preserved by `Arc` clone in inline mode.

use std::sync::Arc;

use crate::constant::{DEFAULT_HEIGHT, DEFAULT_WIDTH};
use crate::util::{
    bool_knob, color_knob, float_knob, format_color, format_float, int_knob, raster_input,
    raster_packet, text_knob,
};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
    ProjectFormat,
};
use tanova_render::ops::{is_rgba_channel, mask_value};
use tanova_render::{
    Channel, ChannelPlane, EdgeMode, Format, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer,
    world_to_tile,
};

/// Default text content.
const DEFAULT_TEXT: &str = "Tanova";
/// Default font size in pixels (cap-height at proxy_scale = 1.0).
const DEFAULT_SIZE: f32 = 24.0;
/// Default text color: opaque white.
const DEFAULT_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Default output mode.
const DEFAULT_OUTPUT: &str = "rgba";

/// 5x7 bitmap font for printable ASCII (0x20..=0x7E).
///
/// Each glyph is `[u8; 7]`, one byte per row from top (row 0) to bottom
/// (row 6). Bit 0 (0x01) is the leftmost column; bit 4 (0x10) is the
/// rightmost column. Glyph index = byte_value - 0x20.
const FONT: [FontGlyph; 95] = [
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x20 space
    FontGlyph([0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04]), // 0x21 !
    FontGlyph([0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x22 "
    FontGlyph([0x0A, 0x0A, 0x0E, 0x0A, 0x0E, 0x0A, 0x0A]), // 0x23 #
    FontGlyph([0x04, 0x0A, 0x0E, 0x0A, 0x0A, 0x0E, 0x04]), // 0x24 $
    FontGlyph([0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]), // 0x25 %
    FontGlyph([0x0E, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x0E]), // 0x26 &
    FontGlyph([0x04, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x27 '
    FontGlyph([0x04, 0x0A, 0x10, 0x10, 0x10, 0x0A, 0x04]), // 0x28 (
    FontGlyph([0x04, 0x0A, 0x01, 0x01, 0x01, 0x0A, 0x04]), // 0x29 )
    FontGlyph([0x04, 0x0A, 0x11, 0x04, 0x11, 0x0A, 0x04]), // 0x2A *
    FontGlyph([0x00, 0x04, 0x04, 0x0E, 0x04, 0x04, 0x00]), // 0x2B +
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08]), // 0x2C ,
    FontGlyph([0x00, 0x00, 0x00, 0x0E, 0x00, 0x00, 0x00]), // 0x2D -
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00]), // 0x2E .
    FontGlyph([0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01]), // 0x2F /
    FontGlyph([0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x30 0
    FontGlyph([0x04, 0x06, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x31 1
    FontGlyph([0x0E, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x0E]), // 0x32 2
    FontGlyph([0x0E, 0x10, 0x10, 0x06, 0x10, 0x10, 0x0E]), // 0x33 3
    FontGlyph([0x11, 0x11, 0x11, 0x0E, 0x10, 0x10, 0x10]), // 0x34 4
    FontGlyph([0x0E, 0x01, 0x01, 0x0E, 0x10, 0x10, 0x0E]), // 0x35 5
    FontGlyph([0x0E, 0x01, 0x01, 0x0E, 0x11, 0x11, 0x0E]), // 0x36 6
    FontGlyph([0x0E, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04]), // 0x37 7
    FontGlyph([0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]), // 0x38 8
    FontGlyph([0x0E, 0x11, 0x11, 0x0E, 0x10, 0x10, 0x0E]), // 0x39 9
    FontGlyph([0x00, 0x04, 0x00, 0x04, 0x04, 0x00, 0x00]), // 0x3A :
    FontGlyph([0x00, 0x04, 0x00, 0x04, 0x04, 0x04, 0x02]), // 0x3B ;
    FontGlyph([0x00, 0x08, 0x04, 0x02, 0x04, 0x08, 0x00]), // 0x3C <
    FontGlyph([0x00, 0x00, 0x0E, 0x00, 0x0E, 0x00, 0x00]), // 0x3D =
    FontGlyph([0x00, 0x02, 0x04, 0x08, 0x04, 0x02, 0x00]), // 0x3E >
    FontGlyph([0x0E, 0x10, 0x10, 0x04, 0x02, 0x00, 0x02]), // 0x3F ?
    FontGlyph([0x0E, 0x11, 0x15, 0x15, 0x11, 0x11, 0x0E]), // 0x40 @
    FontGlyph([0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x11]), // 0x41 A
    FontGlyph([0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]), // 0x42 B
    FontGlyph([0x0E, 0x10, 0x10, 0x10, 0x10, 0x10, 0x0E]), // 0x43 C
    FontGlyph([0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E]), // 0x44 D
    FontGlyph([0x1E, 0x10, 0x10, 0x0E, 0x10, 0x10, 0x1E]), // 0x45 E
    FontGlyph([0x1E, 0x10, 0x10, 0x0E, 0x10, 0x10, 0x10]), // 0x46 F
    FontGlyph([0x0E, 0x10, 0x13, 0x15, 0x11, 0x11, 0x0E]), // 0x47 G
    FontGlyph([0x11, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x11]), // 0x48 H
    FontGlyph([0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x49 I
    FontGlyph([0x1E, 0x10, 0x10, 0x10, 0x10, 0x11, 0x0E]), // 0x4A J
    FontGlyph([0x11, 0x12, 0x14, 0x0C, 0x14, 0x12, 0x11]), // 0x4B K
    FontGlyph([0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1E]), // 0x4C L
    FontGlyph([0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]), // 0x4D M
    FontGlyph([0x11, 0x13, 0x15, 0x19, 0x11, 0x11, 0x11]), // 0x4E N
    FontGlyph([0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x4F O
    FontGlyph([0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]), // 0x50 P
    FontGlyph([0x0E, 0x11, 0x11, 0x15, 0x09, 0x11, 0x0E]), // 0x51 Q
    FontGlyph([0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]), // 0x52 R
    FontGlyph([0x0E, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x0E]), // 0x53 S
    FontGlyph([0x1E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]), // 0x54 T
    FontGlyph([0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x55 U
    FontGlyph([0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]), // 0x56 V
    FontGlyph([0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11]), // 0x57 W
    FontGlyph([0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]), // 0x58 X
    FontGlyph([0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]), // 0x59 Y
    FontGlyph([0x1E, 0x10, 0x08, 0x04, 0x02, 0x01, 0x1E]), // 0x5A Z
    FontGlyph([0x0E, 0x10, 0x10, 0x10, 0x10, 0x10, 0x0E]), // 0x5B [
    FontGlyph([0x01, 0x02, 0x04, 0x08, 0x10, 0x00, 0x00]), // 0x5C backslash
    FontGlyph([0x0E, 0x01, 0x01, 0x01, 0x01, 0x01, 0x0E]), // 0x5D ]
    FontGlyph([0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00]), // 0x5E ^
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1E]), // 0x5F _
    FontGlyph([0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x60 backtick
    FontGlyph([0x00, 0x0E, 0x11, 0x0E, 0x10, 0x10, 0x0E]), // 0x61 a
    FontGlyph([0x10, 0x1E, 0x11, 0x1E, 0x11, 0x11, 0x1E]), // 0x62 b
    FontGlyph([0x00, 0x0E, 0x10, 0x10, 0x10, 0x10, 0x0E]), // 0x63 c
    FontGlyph([0x01, 0x0E, 0x11, 0x0E, 0x11, 0x11, 0x0E]), // 0x64 d
    FontGlyph([0x00, 0x0E, 0x11, 0x0E, 0x11, 0x11, 0x0E]), // 0x65 e
    FontGlyph([0x04, 0x0A, 0x11, 0x0E, 0x10, 0x10, 0x10]), // 0x66 f
    FontGlyph([0x00, 0x0E, 0x11, 0x0E, 0x11, 0x11, 0x0E]), // 0x67 g
    FontGlyph([0x10, 0x1E, 0x11, 0x1E, 0x11, 0x11, 0x11]), // 0x68 h
    FontGlyph([0x04, 0x00, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x69 i
    FontGlyph([0x01, 0x00, 0x01, 0x01, 0x01, 0x11, 0x0E]), // 0x6A j
    FontGlyph([0x10, 0x12, 0x14, 0x0C, 0x14, 0x12, 0x11]), // 0x6B k
    FontGlyph([0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x6C l
    FontGlyph([0x00, 0x1E, 0x15, 0x15, 0x11, 0x11, 0x11]), // 0x6D m
    FontGlyph([0x00, 0x1E, 0x11, 0x1E, 0x11, 0x11, 0x11]), // 0x6E n
    FontGlyph([0x00, 0x0E, 0x11, 0x0E, 0x11, 0x11, 0x0E]), // 0x6F o
    FontGlyph([0x00, 0x0E, 0x11, 0x0E, 0x10, 0x10, 0x10]), // 0x70 p
    FontGlyph([0x00, 0x0E, 0x11, 0x0E, 0x01, 0x01, 0x01]), // 0x71 q
    FontGlyph([0x00, 0x1E, 0x10, 0x10, 0x00, 0x00, 0x00]), // 0x72 r
    FontGlyph([0x00, 0x0E, 0x01, 0x0E, 0x10, 0x10, 0x0E]), // 0x73 s
    FontGlyph([0x10, 0x1E, 0x10, 0x10, 0x00, 0x10, 0x0E]), // 0x74 t
    FontGlyph([0x00, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x75 u
    FontGlyph([0x00, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]), // 0x76 v
    FontGlyph([0x00, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11]), // 0x77 w
    FontGlyph([0x00, 0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11]), // 0x78 x
    FontGlyph([0x00, 0x11, 0x11, 0x0E, 0x10, 0x10, 0x0E]), // 0x79 y
    FontGlyph([0x00, 0x1E, 0x10, 0x08, 0x04, 0x02, 0x1E]), // 0x7A z
    FontGlyph([0x04, 0x0A, 0x10, 0x04, 0x01, 0x0A, 0x04]), // 0x7B {
    FontGlyph([0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]), // 0x7C |
    FontGlyph([0x04, 0x0A, 0x01, 0x04, 0x10, 0x0A, 0x04]), // 0x7D }
    FontGlyph([0x00, 0x00, 0x0A, 0x15, 0x11, 0x00, 0x00]), // 0x7E ~
];

/// One 5x7 glyph: 7 rows, 5 bits per row (LSB = leftmost column).
#[derive(Clone, Copy)]
struct FontGlyph([u8; 7]);

impl FontGlyph {
    /// Returns `true` when the glyph cell at `(col, row)` is inked.
    fn inked(&self, col: usize, row: usize) -> bool {
        (self.0[row] >> col) & 1 == 1
    }
}

/// Normalizes a raw text string for rendering:
/// - `'\n'` starts a new line
/// - `'\t'` expands to 4 spaces
/// - Other control chars (< 0x20) become spaces
/// - Non-ASCII (> 0x7E) becomes '?'
fn normalize_text(raw: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut current: String = String::new();
    for ch in raw.chars() {
        match ch {
            '\n' => {
                lines.push(std::mem::take(&mut current));
            }
            '\t' => {
                current.push_str("    ");
            }
            c if (c as u32) < 0x20 => {
                current.push(' ');
            }
            c if (c as u32) > 0x7E => {
                current.push('?');
            }
            c => {
                current.push(c);
            }
        }
    }
    lines.push(current);
    lines
}

/// Precomputed layout for one line of text.
struct LineLayout {
    chars: Vec<u8>, // normalized byte values (0..=94, 95 = space)
    start_x: f32,   // x of first character cell (world space)
    width: f32,     // total line width (world space)
}

/// Precomputed layout for the entire text block.
struct TextLayout {
    lines: Vec<LineLayout>,
    block_width: f32,  // widest line
    block_height: f32, // total block height
    origin_x: f32,     // bottom-left x of block (world space)
    origin_y: f32,     // bottom-left y of block (world space)
}

/// Precomputed render parameters for one evaluation.
struct TextOp {
    text: Vec<String>,
    /// normalized lines
    size: f32,
    /// effective pixel size (scaled by proxy)
    color: [f32; 4],
    /// text color (RGBA)
    box_enabled: bool,
    box_color: [f32; 4],
    /// backing box color (RGBA)
    box_padding: f32,
    /// padding around text block (world space)
    shadow: bool,
    /// drop shadow enabled
    shadow_dx: f32,
    /// shadow x offset (world space)
    shadow_dy: f32,
    /// shadow y offset (world space)
    pos_x: f32,
    /// normalized x position (-2..=3)
    pos_y: f32,
    /// normalized y position (-2..=3)
    anchor: Anchor,
    /// text block anchor
    align: Align,
    /// horizontal line alignment
    opacity: f32, // overall opacity (0..=1)
    line_spacing: f32,       // line height multiplier
    letter_spacing: f32,     // inter-glyph gap multiplier
    output_mode: OutputMode, // rgba / rgb / alpha
    width: i64,              // format width
    height: i64,             // format height
    mix: f32,                // mix with plate (0..=1)
    invert_mask: bool,       // invert mask when connected
    layout: TextLayout,      // precomputed layout
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Anchor {
    BottomLeft,
    BottomCenter,
    BottomRight,
    Center,
    TopLeft,
    TopCenter,
    TopRight,
}

impl Anchor {
    fn from_text(value: &str) -> Self {
        match value {
            "bottom_center" => Anchor::BottomCenter,
            "bottom_right" => Anchor::BottomRight,
            "center" => Anchor::Center,
            "top_left" => Anchor::TopLeft,
            "top_center" => Anchor::TopCenter,
            "top_right" => Anchor::TopRight,
            _ => Anchor::BottomLeft,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Align {
    Left,
    Center,
    Right,
}

impl Align {
    fn from_text(value: &str) -> Self {
        match value {
            "center" => Align::Center,
            "right" => Align::Right,
            _ => Align::Left,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputMode {
    Rgba,
    Rgb,
    Alpha,
}

impl OutputMode {
    fn from_text(value: &str) -> Self {
        match value {
            "rgb" => OutputMode::Rgb,
            "alpha" => OutputMode::Alpha,
            _ => OutputMode::Rgba,
        }
    }
}

/// Default knob values for a fresh [`TextNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(16);
    knobs.insert("text", KnobValue::Text(DEFAULT_TEXT.into()));
    knobs.insert("size", KnobValue::Float(f64::from(DEFAULT_SIZE)));
    knobs.insert("color", KnobValue::Color(DEFAULT_COLOR));
    knobs.insert("box_enabled", KnobValue::Bool(false));
    knobs.insert("box_color", KnobValue::Color([0.0, 0.0, 0.0, 0.65]));
    knobs.insert("box_padding", KnobValue::Float(8.0));
    knobs.insert("shadow", KnobValue::Bool(true));
    knobs.insert("pos_x", KnobValue::Float(0.05));
    knobs.insert("pos_y", KnobValue::Float(0.05));
    knobs.insert("anchor", KnobValue::Text("bottom_left".into()));
    knobs.insert("align", KnobValue::Text("left".into()));
    knobs.insert("opacity", KnobValue::Float(1.0));
    knobs.insert("line_spacing", KnobValue::Float(1.3));
    knobs.insert("letter_spacing", KnobValue::Float(1.0));
    knobs.insert("output", KnobValue::Text(DEFAULT_OUTPUT.into()));
    knobs.insert("format_width", KnobValue::Int(DEFAULT_WIDTH));
    knobs.insert("format_height", KnobValue::Int(DEFAULT_HEIGHT));
    knobs.insert("invert_mask", KnobValue::Bool(false));
    knobs.insert("mix", KnobValue::Float(1.0));
    knobs
}

/// Deterministic text slate / burn-in cartridge.
#[derive(Debug, Clone)]
pub struct TextNode {
    knobs: KnobTable,
}

impl Default for TextNode {
    fn default() -> Self {
        Self::from_knobs(default_knobs())
    }
}

impl TextNode {
    /// Creates a node with default knobs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a node over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    /// Borrows the node's knobs.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}

impl TextOp {
    fn from_knobs(knobs: &KnobTable, project_format: Option<ProjectFormat>) -> Self {
        let text_raw = text_knob(knobs, "text", DEFAULT_TEXT);
        let text = normalize_text(&text_raw);
        let size = float_knob(knobs, "size", DEFAULT_SIZE).clamp(4.0, 512.0);
        let color = color_knob(knobs, "color", DEFAULT_COLOR);
        let box_enabled = bool_knob(knobs, "box_enabled", false);
        let box_color = color_knob(knobs, "box_color", [0.0, 0.0, 0.0, 0.65]);
        let box_padding = float_knob(knobs, "box_padding", 8.0).clamp(0.0, 256.0);
        let shadow = bool_knob(knobs, "shadow", true);
        let pos_x = float_knob(knobs, "pos_x", 0.05).clamp(-2.0, 3.0);
        let pos_y = float_knob(knobs, "pos_y", 0.05).clamp(-2.0, 3.0);
        let anchor = Anchor::from_text(&text_knob(knobs, "anchor", "bottom_left"));
        let align = Align::from_text(&text_knob(knobs, "align", "left"));
        let opacity = float_knob(knobs, "opacity", 1.0).clamp(0.0, 1.0);
        let line_spacing = float_knob(knobs, "line_spacing", 1.3).clamp(0.8, 4.0);
        let letter_spacing = float_knob(knobs, "letter_spacing", 1.0).clamp(0.0, 6.0);
        let output_mode = OutputMode::from_text(&text_knob(knobs, "output", DEFAULT_OUTPUT));
        let width = int_knob(knobs, "format_width", DEFAULT_WIDTH);
        let height = int_knob(knobs, "format_height", DEFAULT_HEIGHT);
        let invert_mask = bool_knob(knobs, "invert_mask", false);
        let mix = float_knob(knobs, "mix", 1.0).clamp(0.0, 1.0);

        // Resolve effective dimensions: standalone callers may use the project
        // format as a fallback for cartridge defaults.
        let (eff_width, eff_height) = if (width, height) == (DEFAULT_WIDTH, DEFAULT_HEIGHT) {
            project_format.map_or((width, height), |format| {
                (format.width as i64, format.height as i64)
            })
        } else {
            (width.clamp(1, 8192), height.clamp(1, 8192))
        };

        let cell_w = size * (5.0 + letter_spacing);
        let cell_h = size * line_spacing;

        // Compute per-line layouts.
        let mut lines: Vec<LineLayout> = Vec::with_capacity(text.len());
        let mut block_width = 0.0f32;
        for line_text in &text {
            let bytes: Vec<u8> = line_text
                .bytes()
                .map(|b| {
                    if (0x20..=0x7E).contains(&b) {
                        b - 0x20
                    } else {
                        95 // space glyph index
                    }
                })
                .collect();
            let line_width = bytes.len() as f32 * cell_w;
            block_width = block_width.max(line_width);
            lines.push(LineLayout {
                chars: bytes,
                start_x: 0.0, // filled in after alignment pass
                width: line_width,
            });
        }
        let block_height = text.len() as f32 * cell_h;

        // Compute block origin from anchor and position.
        let fw = eff_width as f32;
        let fh = eff_height as f32;
        let pos_world_x = pos_x * fw;
        let pos_world_y = pos_y * fh;
        let (origin_x, origin_y) = match anchor {
            Anchor::BottomLeft => (pos_world_x, pos_world_y),
            Anchor::BottomCenter => (pos_world_x - block_width * 0.5, pos_world_y),
            Anchor::BottomRight => (pos_world_x - block_width, pos_world_y),
            Anchor::Center => (
                pos_world_x - block_width * 0.5,
                pos_world_y - block_height * 0.5,
            ),
            Anchor::TopLeft => (pos_world_x, pos_world_y - block_height),
            Anchor::TopCenter => (pos_world_x - block_width * 0.5, pos_world_y - block_height),
            Anchor::TopRight => (pos_world_x - block_width, pos_world_y - block_height),
        };

        // Compute per-line start x and top y based on alignment.
        for line in &mut lines {
            let start_x = match align {
                Align::Left => origin_x,
                Align::Center => origin_x + (block_width - line.width) * 0.5,
                Align::Right => origin_x + block_width - line.width,
            };
            line.start_x = start_x;
        }

        let layout = TextLayout {
            lines,
            block_width,
            block_height,
            origin_x,
            origin_y,
        };

        Self {
            text,
            size,
            color,
            box_enabled,
            box_color,
            box_padding,
            shadow,
            shadow_dx: (1.0f32.max(size * 0.06)),
            shadow_dy: -(1.0f32.max(size * 0.06)),
            pos_x,
            pos_y,
            anchor,
            align,
            opacity,
            line_spacing,
            letter_spacing,
            output_mode,
            width: eff_width,
            height: eff_height,
            mix,
            invert_mask,
            layout,
        }
    }

    /// Returns `true` when there is nothing visible to render.
    fn is_empty(&self) -> bool {
        self.opacity <= 0.0 || self.text.is_empty() || self.size <= 0.0
    }

    /// Returns the tight world-space dirty bounds covering all text, optional
    /// box padding, and shadow offset.
    fn dirty_bounds(&self) -> tanova_render::BBox {
        if self.is_empty() {
            return tanova_render::BBox::default();
        }
        let pad = if self.box_enabled {
            self.box_padding
        } else {
            0.0
        };
        let min_x = self.layout.origin_x - pad;
        let min_y = self.layout.origin_y - pad;
        let max_x = self.layout.origin_x + self.layout.block_width + pad;
        let max_y = self.layout.origin_y + self.layout.block_height + pad;
        // Expand for shadow offset.
        let shadow_min_x = self.shadow_dx.min(0.0);
        let shadow_max_x = self.shadow_dx.max(0.0);
        let shadow_min_y = self.shadow_dy.min(0.0);
        let shadow_max_y = self.shadow_dy.max(0.0);
        tanova_render::BBox::new(
            (min_x + shadow_min_x).floor() as i32,
            (min_y + shadow_min_y).floor() as i32,
            (max_x + shadow_max_x).ceil() as i32,
            (max_y + shadow_max_y).ceil() as i32,
        )
    }

    /// Recomputes the block origin and per-line start positions from the
    /// actual output dimensions. Required for inline mode where the output
    /// dimensions come from the input plate, not the format knobs.
    fn set_origin(&mut self, output_width: u32, output_height: u32) {
        let fw = output_width as f32;
        let fh = output_height as f32;
        let pos_world_x = self.pos_x * fw;
        let pos_world_y = self.pos_y * fh;
        let (origin_x, origin_y) = match self.anchor {
            Anchor::BottomLeft => (pos_world_x, pos_world_y),
            Anchor::BottomCenter => (pos_world_x - self.layout.block_width * 0.5, pos_world_y),
            Anchor::BottomRight => (pos_world_x - self.layout.block_width, pos_world_y),
            Anchor::Center => (
                pos_world_x - self.layout.block_width * 0.5,
                pos_world_y - self.layout.block_height * 0.5,
            ),
            Anchor::TopLeft => (pos_world_x, pos_world_y - self.layout.block_height),
            Anchor::TopCenter => (
                pos_world_x - self.layout.block_width * 0.5,
                pos_world_y - self.layout.block_height,
            ),
            Anchor::TopRight => (
                pos_world_x - self.layout.block_width,
                pos_world_y - self.layout.block_height,
            ),
        };
        self.layout.origin_x = origin_x;
        self.layout.origin_y = origin_y;
        for line in &mut self.layout.lines {
            let start_x = match self.align {
                Align::Left => origin_x,
                Align::Center => origin_x + (self.layout.block_width - line.width) * 0.5,
                Align::Right => origin_x + self.layout.block_width - line.width,
            };
            line.start_x = start_x;
        }
    }

    /// Samples text coverage (0.0..=1.0) at a world-space pixel.
    fn text_coverage(&self, wx: f32, wy: f32) -> f32 {
        let cell_w = self.size * (5.0 + self.letter_spacing);
        let cell_h = self.size * self.line_spacing;
        for (line_idx, line) in self.layout.lines.iter().enumerate() {
            let line_top_y =
                self.layout.origin_y + self.layout.block_height - line_idx as f32 * cell_h;
            let rel_y = line_top_y - wy;
            if rel_y < 0.0 || rel_y >= cell_h {
                continue;
            }
            let rel_x = wx - line.start_x;
            if rel_x < 0.0 || rel_x >= line.width {
                continue;
            }
            let cell_x = (rel_x / cell_w).floor() as usize;
            if cell_x >= line.chars.len() {
                continue;
            }
            let glyph_rel_x = rel_x - cell_x as f32 * cell_w;
            if glyph_rel_x >= 5.0 * self.size {
                continue; // in the inter-glyph gap
            }
            let glyph_rel_y = rel_y;
            let glyph_col = (glyph_rel_x / self.size).floor() as usize;
            let glyph_row = (glyph_rel_y / self.size).floor() as usize;
            if glyph_col < 5 && glyph_row < 7 {
                let glyph = FONT[line.chars[cell_x] as usize];
                if glyph.inked(glyph_col, glyph_row) {
                    return 1.0;
                }
            }
        }
        0.0
    }

    /// Samples box coverage (0.0 or 1.0) at a world-space pixel.
    fn box_coverage(&self, wx: f32, wy: f32) -> f32 {
        if !self.box_enabled {
            return 0.0;
        }
        let pad = self.box_padding;
        let min_x = self.layout.origin_x - pad;
        let min_y = self.layout.origin_y - pad;
        let max_x = self.layout.origin_x + self.layout.block_width + pad;
        let max_y = self.layout.origin_y + self.layout.block_height + pad;
        if wx >= min_x && wx < max_x && wy >= min_y && wy < max_y {
            1.0
        } else {
            0.0
        }
    }

    /// Samples shadow coverage (0.0 or 1.0) at a world-space pixel.
    fn shadow_coverage(&self, wx: f32, wy: f32) -> f32 {
        if !self.shadow {
            return 0.0;
        }
        // Shadow is drawn at the offset position: sample the text shape at
        // (wx - shadow_dx, wy - shadow_dy).
        self.text_coverage(wx - self.shadow_dx, wy - self.shadow_dy)
    }

    /// Composites `fg` (premultiplied) over `bg` (premultiplied).
    fn over(fg: [f32; 4], bg: [f32; 4]) -> [f32; 4] {
        let inv_fg_a = 1.0 - fg[3];
        [
            fg[0] + bg[0] * inv_fg_a,
            fg[1] + bg[1] * inv_fg_a,
            fg[2] + bg[2] * inv_fg_a,
            fg[3] + bg[3] * inv_fg_a,
        ]
    }

    /// Computes the final output color at a world-space pixel, given the
    /// input plate color and mask coverage.
    fn pixel(&self, plate_rgba: [f32; 4], mask_cov: f32, wx: f32, wy: f32) -> [f32; 4] {
        let effective_mix = (self.mix * mask_cov * self.opacity).clamp(0.0, 1.0);
        if effective_mix <= 0.0 {
            return plate_rgba;
        }

        let text_cov = self.text_coverage(wx, wy);
        let shadow_cov = self.shadow_coverage(wx, wy);
        let box_cov = self.box_coverage(wx, wy);

        // Composite layers: plate -> box -> shadow -> text.
        let mut out = plate_rgba;

        // Box layer.
        if box_cov > 0.0 {
            let fg = [
                self.box_color[0] * self.box_color[3] * box_cov * effective_mix,
                self.box_color[1] * self.box_color[3] * box_cov * effective_mix,
                self.box_color[2] * self.box_color[3] * box_cov * effective_mix,
                self.box_color[3] * box_cov * effective_mix,
            ];
            out = Self::over(fg, out);
        }

        // Shadow layer.
        if shadow_cov > 0.0 {
            let shadow_color = [0.0, 0.0, 0.0, 0.5];
            let fg = [
                shadow_color[0] * shadow_color[3] * shadow_cov * effective_mix,
                shadow_color[1] * shadow_color[3] * shadow_cov * effective_mix,
                shadow_color[2] * shadow_color[3] * shadow_cov * effective_mix,
                shadow_color[3] * shadow_cov * effective_mix,
            ];
            out = Self::over(fg, out);
        }

        // Text glyph layer.
        if text_cov > 0.0 {
            let fg = [
                self.color[0] * self.color[3] * text_cov * effective_mix,
                self.color[1] * self.color[3] * text_cov * effective_mix,
                self.color[2] * self.color[3] * text_cov * effective_mix,
                self.color[3] * text_cov * effective_mix,
            ];
            out = Self::over(fg, out);
        }

        match self.output_mode {
            OutputMode::Rgba => out,
            OutputMode::Rgb => [out[0], out[1], out[2], plate_rgba[3]],
            OutputMode::Alpha => {
                let text_alpha = (text_cov.max(shadow_cov).max(box_cov)) * effective_mix;
                [out[0], out[1], out[2], text_alpha]
            }
        }
    }

    /// Mask coverage with optional inversion guard.
    fn mask_coverage(&self, raw: f32, has_mask: bool) -> f32 {
        let coverage = if raw.is_finite() {
            raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if self.invert_mask && has_mask {
            1.0 - coverage
        } else {
            coverage
        }
    }
}

impl NodeTrait for TextNode {
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let mut op = TextOp::from_knobs(ctx.knobs().unwrap_or(&self.knobs), ctx.project_format());
        let scale = ctx.proxy_scale();

        // Early-out: nothing visible.
        if op.is_empty() {
            if raster_input(inputs, 0).is_some() {
                return Ok(inputs[0].clone());
            }
            return Ok(raster_packet(Raster2D::for_format(
                Format::new("Text", 0, 0, 1.0).scaled(scale),
            )));
        }

        let governor = ctx.governor();
        let mask = raster_input(inputs, 1);
        let has_mask = mask.is_some();

        // Inline mode: inherit format, bbox, and edge mode from input plate.
        if let Some(input) = raster_input(inputs, 0) {
            let output_bbox = input.bbox;
            let edge_mode = input.edge_mode;
            op.set_origin(output_bbox.width() as u32, output_bbox.height() as u32);
            let mut output = Raster2D::new(input.format.clone(), output_bbox, edge_mode);

            // Preserve all non-RGBA AOV planes by Arc clone.
            for (channel, plane) in &input.channels {
                if !is_rgba_channel(channel) {
                    output.insert_channel(channel.clone(), plane.clone());
                }
            }

            // Dirty bounds intersected with output bbox.
            let dirty = op.dirty_bounds();

            for tile in output_bbox.tile_coords() {
                let tile_bbox = tile.to_bbox();

                // Check if this tile intersects the dirty region.
                let tile_in_dirty = if dirty.is_empty() {
                    true
                } else {
                    dirty.min_x < tile_bbox.max_x
                        && dirty.max_x > tile_bbox.min_x
                        && dirty.min_y < tile_bbox.max_y
                        && dirty.max_y > tile_bbox.min_y
                };

                if !tile_in_dirty {
                    // Reuse input tile via Arc clone (zero allocation).
                    {
                        if let Some(buf) =
                            input.channel(&Channel::RgbaRed).and_then(|p| p.get(&tile))
                        {
                            output.insert_channel(Channel::RgbaRed, ChannelPlane::new());
                            let plane = output.channel_mut(&Channel::RgbaRed).ok_or_else(|| {
                                NodeError::ExecutionFailed("channel missing".to_string())
                            })?;
                            plane.insert(tile, Arc::clone(buf));
                        }
                    }
                    {
                        if let Some(buf) = input
                            .channel(&Channel::RgbaGreen)
                            .and_then(|p| p.get(&tile))
                        {
                            output.insert_channel(Channel::RgbaGreen, ChannelPlane::new());
                            let plane =
                                output.channel_mut(&Channel::RgbaGreen).ok_or_else(|| {
                                    NodeError::ExecutionFailed("channel missing".to_string())
                                })?;
                            plane.insert(tile, Arc::clone(buf));
                        }
                    }
                    {
                        if let Some(buf) =
                            input.channel(&Channel::RgbaBlue).and_then(|p| p.get(&tile))
                        {
                            output.insert_channel(Channel::RgbaBlue, ChannelPlane::new());
                            let plane =
                                output.channel_mut(&Channel::RgbaBlue).ok_or_else(|| {
                                    NodeError::ExecutionFailed("channel missing".to_string())
                                })?;
                            plane.insert(tile, Arc::clone(buf));
                        }
                    }
                    {
                        if let Some(buf) = input
                            .channel(&Channel::RgbaAlpha)
                            .and_then(|p| p.get(&tile))
                        {
                            output.insert_channel(Channel::RgbaAlpha, ChannelPlane::new());
                            let plane =
                                output.channel_mut(&Channel::RgbaAlpha).ok_or_else(|| {
                                    NodeError::ExecutionFailed("channel missing".to_string())
                                })?;
                            plane.insert(tile, Arc::clone(buf));
                        }
                    }
                    continue;
                }

                // Per-tile channel plane references for direct reads (no
                // per-pixel HashMap lookups).
                let input_red = input
                    .channel(&Channel::RgbaRed)
                    .and_then(|p| p.get(&tile))
                    .map(Arc::as_ref);
                let input_green = input
                    .channel(&Channel::RgbaGreen)
                    .and_then(|p| p.get(&tile))
                    .map(Arc::as_ref);
                let input_blue = input
                    .channel(&Channel::RgbaBlue)
                    .and_then(|p| p.get(&tile))
                    .map(Arc::as_ref);
                let input_alpha = input
                    .channel(&Channel::RgbaAlpha)
                    .and_then(|p| p.get(&tile))
                    .map(Arc::as_ref);
                let input_has_alpha = input.channels.contains_key(&Channel::RgbaAlpha);

                let mask_plane = mask
                    .and_then(|m| {
                        m.channel(&Channel::RgbaAlpha)
                            .or_else(|| m.channel(&Channel::RgbaRed))
                    })
                    .and_then(|p| p.get(&tile))
                    .map(Arc::as_ref);
                let mask_bbox = mask.map(|m| m.bbox).unwrap_or_default();
                let mask_edge = mask.map(|m| m.edge_mode).unwrap_or(EdgeMode::BlackOutside);

                let lx_offset = tile_bbox.min_x as u32;
                let ly_offset = tile_bbox.min_y as u32;

                let read_input = |wx: i32, wy: i32| -> [f32; 4] {
                    let lx = wx.wrapping_sub(lx_offset as i32) as u32;
                    let ly = wy.wrapping_sub(ly_offset as i32) as u32;
                    let r = input_red.map_or(0.0, |b| b.get(lx, ly));
                    let g = input_green.map_or(0.0, |b| b.get(lx, ly));
                    let b = input_blue.map_or(0.0, |b| b.get(lx, ly));
                    let a = if input_has_alpha {
                        input_alpha.map_or(0.0, |b| b.get(lx, ly))
                    } else if tile_bbox.contains(wx, wy) {
                        1.0
                    } else {
                        0.0
                    };
                    [r, g, b, a]
                };

                let read_mask = |wx: i32, wy: i32| -> f32 {
                    let Some(buffer) = mask_plane else {
                        return 1.0;
                    };
                    let Some((rx, ry)) = mask_edge.resolve_coord(wx, wy, mask_bbox) else {
                        return 0.0;
                    };
                    let (tc, lx, ly) = world_to_tile(rx, ry);
                    if tc != tile {
                        return mask_value(mask, wx, wy);
                    }
                    buffer.get(lx, ly)
                };

                let tile_min_x = tile_bbox.min_x;
                let tile_min_y = tile_bbox.min_y;
                let mut red = Vec::with_capacity(TILE_PIXELS);
                let mut green = Vec::with_capacity(TILE_PIXELS);
                let mut blue = Vec::with_capacity(TILE_PIXELS);
                let mut alpha = Vec::with_capacity(TILE_PIXELS);

                for y in 0..i64::from(TILE_SIZE) {
                    let wy = tile_min_y + y as i32;
                    for x in 0..i64::from(TILE_SIZE) {
                        let wx = tile_min_x + x as i32;
                        let plate_rgba = read_input(wx, wy);
                        let mask_cov = op.mask_coverage(read_mask(wx, wy), has_mask);
                        let out = op.pixel(plate_rgba, mask_cov, wx as f32, wy as f32);
                        red.push(out[0]);
                        green.push(out[1]);
                        blue.push(out[2]);
                        alpha.push(out[3]);
                    }
                }

                let make_buf = |values: Vec<f32>| -> Result<Arc<TileBuffer>, NodeError> {
                    if let Some(first) = values.first().copied()
                        && values.iter().all(|v| v.to_bits() == first.to_bits())
                    {
                        Ok(Arc::new(TileBuffer::new_uniform(first)))
                    } else {
                        TileBuffer::from_vec(values, governor).map(Arc::new)
                    }
                };

                output.insert_channel(Channel::RgbaRed, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaRed)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, make_buf(red)?);
                output.insert_channel(Channel::RgbaGreen, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaGreen)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, make_buf(green)?);
                output.insert_channel(Channel::RgbaBlue, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaBlue)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, make_buf(blue)?);
                output.insert_channel(Channel::RgbaAlpha, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaAlpha)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, make_buf(alpha)?);
            }

            return Ok(crate::util::raster_packet(output));
        }

        // Standalone mode: generate text at format dimensions.
        let (width, height) = if ctx.knobs().is_none()
            && (op.width, op.height) == (DEFAULT_WIDTH, DEFAULT_HEIGHT)
            && let Some(format) = ctx.project_format()
        {
            (format.width, format.height)
        } else {
            (
                op.width.clamp(1, 8192) as u32,
                op.height.clamp(1, 8192) as u32,
            )
        };
        let format = Format::new("Text", width, height, 1.0).scaled(scale);
        let mut output = Raster2D::for_format(format);

        op.set_origin(width, height);
        let dirty = op.dirty_bounds();

        for tile in output.bbox.tile_coords() {
            let tile_bbox = tile.to_bbox();
            let tile_in_dirty = if dirty.is_empty() {
                true
            } else {
                dirty.min_x < tile_bbox.max_x
                    && dirty.max_x > tile_bbox.min_x
                    && dirty.min_y < tile_bbox.max_y
                    && dirty.max_y > tile_bbox.min_y
            };

            if !tile_in_dirty {
                output.insert_channel(Channel::RgbaRed, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaRed)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                output.insert_channel(Channel::RgbaGreen, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaGreen)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                output.insert_channel(Channel::RgbaBlue, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaBlue)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                output.insert_channel(Channel::RgbaAlpha, ChannelPlane::new());
                let plane = output
                    .channel_mut(&Channel::RgbaAlpha)
                    .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                continue;
            }

            let tile_min_x = tile_bbox.min_x;
            let tile_min_y = tile_bbox.min_y;

            let mut red = Vec::with_capacity(TILE_PIXELS);
            let mut green = Vec::with_capacity(TILE_PIXELS);
            let mut blue = Vec::with_capacity(TILE_PIXELS);
            let mut alpha = Vec::with_capacity(TILE_PIXELS);

            for y in 0..i64::from(TILE_SIZE) {
                let wy = tile_min_y + y as i32;
                for x in 0..i64::from(TILE_SIZE) {
                    let wx = tile_min_x + x as i32;
                    // Standalone: plate is transparent black.
                    let plate_rgba = [0.0, 0.0, 0.0, 0.0];
                    let mask_cov = 1.0;
                    let out = op.pixel(plate_rgba, mask_cov, wx as f32, wy as f32);
                    red.push(out[0]);
                    green.push(out[1]);
                    blue.push(out[2]);
                    alpha.push(out[3]);
                }
            }

            let make_buf = |values: Vec<f32>| -> Result<Arc<TileBuffer>, NodeError> {
                if let Some(first) = values.first().copied()
                    && values.iter().all(|v| v.to_bits() == first.to_bits())
                {
                    Ok(Arc::new(TileBuffer::new_uniform(first)))
                } else {
                    TileBuffer::from_vec(values, governor).map(Arc::new)
                }
            };

            output.insert_channel(Channel::RgbaRed, ChannelPlane::new());
            let plane = output
                .channel_mut(&Channel::RgbaRed)
                .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
            plane.insert(tile, make_buf(red)?);
            output.insert_channel(Channel::RgbaGreen, ChannelPlane::new());
            let plane = output
                .channel_mut(&Channel::RgbaGreen)
                .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
            plane.insert(tile, make_buf(green)?);
            output.insert_channel(Channel::RgbaBlue, ChannelPlane::new());
            let plane = output
                .channel_mut(&Channel::RgbaBlue)
                .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
            plane.insert(tile, make_buf(blue)?);
            output.insert_channel(Channel::RgbaAlpha, ChannelPlane::new());
            let plane = output
                .channel_mut(&Channel::RgbaAlpha)
                .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))?;
            plane.insert(tile, make_buf(alpha)?);
        }

        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = TextOp::from_knobs(&self.knobs, None);
        let text_escaped = op
            .text
            .iter()
            .map(|line| {
                let mut out = String::new();
                for ch in line.chars() {
                    match ch {
                        '\n' => out.push_str("\\n"),
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        c if c.is_control() => out.push('?'),
                        c => out.push(c),
                    }
                }
                out
            })
            .collect::<Vec<_>>()
            .join("\\n");
        format!(
            "Text {{\n inputs 0\n text \"{}\"\n size {}\n color {{{}}}\n box_enabled {}\n box_color {{{}}}\n box_padding {}\n shadow {}\n pos_x {}\n pos_y {}\n anchor {}\n align {}\n opacity {}\n line_spacing {}\n letter_spacing {}\n output {}\n format_width {}\n format_height {}\n invert_mask {}\n mix {}\n}}",
            text_escaped,
            format_float(op.size),
            format_color(op.color),
            op.box_enabled,
            format_color(op.box_color),
            format_float(op.box_padding),
            op.shadow,
            format_float(op.pos_x),
            format_float(op.pos_y),
            match op.anchor {
                Anchor::BottomLeft => "bottom_left",
                Anchor::BottomCenter => "bottom_center",
                Anchor::BottomRight => "bottom_right",
                Anchor::Center => "center",
                Anchor::TopLeft => "top_left",
                Anchor::TopCenter => "top_center",
                Anchor::TopRight => "top_right",
            },
            match op.align {
                Align::Left => "left",
                Align::Center => "center",
                Align::Right => "right",
            },
            format_float(op.opacity),
            format_float(op.line_spacing),
            format_float(op.letter_spacing),
            match op.output_mode {
                OutputMode::Rgba => "rgba",
                OutputMode::Rgb => "rgb",
                OutputMode::Alpha => "alpha",
            },
            op.width,
            op.height,
            op.invert_mask,
            op.mix,
        )
    }
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Text", default_knobs, factory: || Arc::new(TextNode::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tanova_kernel::ProjectFormat;
    use tanova_render::TileCoord;

    fn packet(raster: Raster2D) -> Packet {
        let mut packet = Packet::new();
        packet.insert(raster);
        packet
    }

    fn uniform_raster(bbox: tanova_render::BBox, color: [f32; 4]) -> Raster2D {
        let mut raster =
            Raster2D::new(Format::new("test", 256, 256, 1.0), bbox, Default::default());
        for (channel, value) in [
            (Channel::RgbaRed, color[0]),
            (Channel::RgbaGreen, color[1]),
            (Channel::RgbaBlue, color[2]),
            (Channel::RgbaAlpha, color[3]),
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            raster.insert_channel(channel, plane);
        }
        raster
    }

    #[test]
    fn every_printable_ascii_has_ink_and_space_has_none() {
        for byte in 0x21u8..=0x7E {
            let glyph = FONT[(byte - 0x20) as usize];
            let mut any_ink = false;
            for row in 0..7 {
                for col in 0..5 {
                    if glyph.inked(col, row) {
                        any_ink = true;
                    }
                }
            }
            assert!(
                any_ink,
                "printable ASCII 0x{:02X} must have nonzero ink",
                byte
            );
        }
        let space = FONT[(0x20 - 0x20) as usize];
        for row in 0..7 {
            for col in 0..5 {
                assert!(!space.inked(col, row), "space must have zero ink");
            }
        }
    }

    #[test]
    fn text_renders_upright() {
        // 'T' (0x54): top row 0x1E = .#### (4 pixels wide), bottom rows 0x04 = ..#.. (1 pixel)
        let t = FONT[(0x54 - 0x20) as usize];
        let top_count = (0..5).filter(|col| t.inked(*col, 0)).count();
        let bottom_count = (0..5).filter(|col| t.inked(*col, 6)).count();
        assert!(
            top_count > bottom_count,
            "'T' top row must be wider than bottom row"
        );
    }

    #[test]
    fn standalone_emits_visible_pixels_inside_bounds() {
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("A".into()));
        knobs.insert("size", KnobValue::Float(10.0));
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(64, 64));
        let output = TextNode::from_knobs(knobs).evaluate(&ctx, &[]).unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // 'A' at default anchor bottom_left, pos (0.05, 0.05) of 64x64 = (3.2, 3.2)
        // Should have some non-zero pixels.
        let mut found_ink = false;
        for y in 0..64 {
            for x in 0..64 {
                if raster.sample_rgba(x, y)[3] > 0.0 {
                    found_ink = true;
                }
            }
        }
        assert!(
            found_ink,
            "standalone text must produce visible alpha pixels"
        );
    }

    #[test]
    fn standalone_distant_tiles_are_uniform_zero() {
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("X".into()));
        knobs.insert("size", KnobValue::Float(8.0));
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(256, 256));
        let output = TextNode::from_knobs(knobs).evaluate(&ctx, &[]).unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // Far corner should be uniform zero.
        assert_eq!(raster.sample_rgba(250, 250), [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn inline_composites_over_constant_plate() {
        let plate = uniform_raster(tanova_render::BBox::new(0, 0, 64, 64), [0.2, 0.3, 0.4, 1.0]);
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("T".into()));
        knobs.insert("size", KnobValue::Float(10.0));
        knobs.insert("color", KnobValue::Color([1.0, 1.0, 1.0, 1.0]));
        let ctx = EvalContext::new();
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // Text area should be brighter than plate.
        // 'T' at pos (0.05, 0.05) of 64x64 = (3.2, 3.2), top bar spans
        // x≈13..33, y≈3..13. Pixel (25, 10) is inside the top bar.
        let text_pixel = raster.sample_rgba(25, 10);
        let plate_pixel = [0.2, 0.3, 0.4, 1.0];
        assert!(
            text_pixel[0] > plate_pixel[0],
            "text composite should brighten the plate"
        );
    }

    #[test]
    fn mix_zero_is_zero_copy_passthrough() {
        let plate = uniform_raster(tanova_render::BBox::new(0, 0, 64, 64), [0.5, 0.5, 0.5, 1.0]);
        let mut knobs = default_knobs();
        knobs.insert("mix", KnobValue::Float(0.0));
        let ctx = EvalContext::new();
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        assert_eq!(raster.sample_rgba(10, 10), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn output_alpha_writes_coverage_into_alpha() {
        let plate = uniform_raster(tanova_render::BBox::new(0, 0, 64, 64), [0.2, 0.3, 0.4, 1.0]);
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("A".into()));
        knobs.insert("size", KnobValue::Float(10.0));
        knobs.insert("output", KnobValue::Text("alpha".into()));
        let ctx = EvalContext::new();
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // Alpha should have coverage somewhere.
        let mut found_alpha = false;
        for y in 0..64 {
            for x in 0..64 {
                if raster.sample_rgba(x, y)[3] > 0.0 {
                    found_alpha = true;
                }
            }
        }
        assert!(found_alpha, "output=alpha should write coverage into alpha");
    }

    #[test]
    fn extreme_hdr_remains_finite() {
        let plate = uniform_raster(
            tanova_render::BBox::new(0, 0, 64, 64),
            [10.0, 10.0, 10.0, 1.0],
        );
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("HDR".into()));
        knobs.insert("size", KnobValue::Float(10.0));
        let ctx = EvalContext::new();
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        for y in 0..64 {
            for x in 0..64 {
                let rgba = raster.sample_rgba(x, y);
                for v in rgba {
                    assert!(v.is_finite(), "HDR plate must remain finite at ({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn invert_mask_guard_when_unmasked() {
        // With no mask connected, invert_mask should not affect output.
        let plate = uniform_raster(tanova_render::BBox::new(0, 0, 64, 64), [0.5, 0.5, 0.5, 1.0]);
        let mut knobs_on = default_knobs();
        knobs_on.insert("text", KnobValue::Text("X".into()));
        knobs_on.insert("invert_mask", KnobValue::Bool(true));
        let mut knobs_off = default_knobs();
        knobs_off.insert("text", KnobValue::Text("X".into()));
        knobs_off.insert("invert_mask", KnobValue::Bool(false));
        let ctx = EvalContext::new();
        let out_on = TextNode::from_knobs(knobs_on)
            .evaluate(&ctx, &[packet(plate.clone())])
            .unwrap();
        let out_off = TextNode::from_knobs(knobs_off)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster_on = out_on.get::<Raster2D>().unwrap();
        let raster_off = out_off.get::<Raster2D>().unwrap();
        for y in 0..64 {
            for x in 0..64 {
                assert_eq!(
                    raster_on.sample_rgba(x, y),
                    raster_off.sample_rgba(x, y),
                    "invert_mask with no mask must be a no-op"
                );
            }
        }
    }

    #[test]
    fn serialize_to_tcl_emits_clean_syntax() {
        let node = TextNode::new();
        let tcl = node.serialize_to_tcl();
        assert!(tcl.starts_with("Text {"));
        assert!(tcl.contains("text \"Tanova\""));
        assert!(tcl.contains("size 24.0"));
        assert!(tcl.contains("format_width 1920"));
        assert!(tcl.contains("format_height 1080"));
    }

    #[test]
    fn multiline_text_supports_backslash_n() {
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("line1\nline2".into()));
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(128, 128));
        let output = TextNode::from_knobs(knobs).evaluate(&ctx, &[]).unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // Should have ink at both line positions (line2 at bottom, line1 at top).
        // With pos (0.05, 0.05) of 128x128 = (6.4, 6.4), line2 ("line2") is at
        // y≈6..37 and line1 ("line1") is at y≈37..68. The 'l' glyph ink is at
        // x≈54..78 (column 2 of the first character cell).
        let lower = raster.sample_rgba(56, 20)[3] > 0.0; // line2 area
        let upper = raster.sample_rgba(56, 50)[3] > 0.0; // line1 area
        assert!(
            lower && upper,
            "multiline text should produce ink at both line positions"
        );
    }

    #[test]
    fn preserves_non_rgba_aov_planes_inline() {
        let mut plate = Raster2D::new(
            Format::new("test", 64, 64, 1.0),
            tanova_render::BBox::new(0, 0, 64, 64),
            EdgeMode::BlackOutside,
        );
        // Add a DepthZ plane.
        let mut depth_plane = ChannelPlane::new();
        let tile = TileCoord::new(0, 0);
        depth_plane.insert(tile, Arc::new(TileBuffer::new_uniform(7.0)));
        plate.insert_channel(Channel::DepthZ, depth_plane);

        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("Z".into()));
        let ctx = EvalContext::new();
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        assert!(
            raster.channel(&Channel::DepthZ).is_some(),
            "DepthZ AOV plane must be preserved in inline mode"
        );
    }
}
