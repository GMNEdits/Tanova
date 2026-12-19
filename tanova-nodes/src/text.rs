//! Text slate and burn-in generator.
//!
//! Renders multi-line text using smooth TrueType/OpenType vector fonts with a
//! bounded parsed-font cache, or the embedded 5x7 bitmap font for deterministic
//! pixel output and minimal-system fallback. Supports optional backing box,
//! drop shadow, and masked composite over an input plate. Standalone generation
//! uses the project format while inline mode inherits the input plate's format,
//! bbox, and edge mode. All non-RGBA AOV planes (DepthZ, Custom) are preserved
//! by `Arc` clone in inline mode.

use std::collections::{HashMap, VecDeque, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

use ab_glyph::{Font, FontVec, GlyphId, PxScale, ScaleFont};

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
/// Default font preset.
const DEFAULT_FONT: &str = "sans";
/// Default font size in pixels (cap-height at proxy_scale = 1.0).
const DEFAULT_SIZE: f32 = 24.0;
/// Default text color: opaque white.
const DEFAULT_COLOR: [f32; 4] = [1.0, 1.0, 1.0, 1.0];
/// Default output mode.
const DEFAULT_OUTPUT: &str = "rgba";
/// Maximum number of parsed fonts kept in memory.
const FONT_CACHE_CAPACITY: usize = 16;

type FontKey = (PathBuf, u64, u64);
type FontCache = VecDeque<(FontKey, Arc<FontVec>)>;
type FontPresetCache = HashMap<&'static str, Option<PathBuf>>;

static FONT_CACHE: OnceLock<Mutex<FontCache>> = OnceLock::new();
static FONT_PRESET_CACHE: OnceLock<Mutex<FontPresetCache>> = OnceLock::new();

const SANS_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
];

const SERIF_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/noto/NotoSerif-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/System/Library/Fonts/Times.ttc",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "C:\\Windows\\Fonts\\times.ttf",
    "C:\\Windows\\Fonts\\georgia.ttf",
];

const MONO_FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansMono-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
    "/usr/share/fonts/truetype/hack/Hack-Regular.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Courier.ttc",
    "C:\\Windows\\Fonts\\consola.ttf",
    "C:\\Windows\\Fonts\\cour.ttf",
];

fn normalize_font_preset(name: &str) -> &'static str {
    let trimmed = name.trim();
    if trimmed.eq_ignore_ascii_case("serif") {
        "serif"
    } else if trimmed.eq_ignore_ascii_case("mono") {
        "mono"
    } else if trimmed.eq_ignore_ascii_case("bitmap") {
        "bitmap"
    } else {
        "sans"
    }
}

fn preset_font_candidates(preset: &str) -> &'static [&'static str] {
    match preset {
        "serif" => SERIF_FONT_CANDIDATES,
        "mono" => MONO_FONT_CANDIDATES,
        _ => SANS_FONT_CANDIDATES,
    }
}

fn resolve_preset_font(preset: &str) -> Option<PathBuf> {
    let preset = normalize_font_preset(preset);
    if preset == "bitmap" {
        return None;
    }
    let cache = FONT_PRESET_CACHE.get_or_init(Mutex::default);
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(cached) = cache.get(preset) {
        return cached.clone();
    }
    let found = preset_font_candidates(preset)
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file());
    cache.insert(preset, found.clone());
    found
}

fn font_mtime_nanos(metadata: &std::fs::Metadata) -> u64 {
    metadata.modified().ok().map_or(0, |time| {
        let duration = match time.duration_since(UNIX_EPOCH) {
            Ok(duration) => duration,
            Err(error) => error.duration(),
        };
        duration
            .as_secs()
            .saturating_mul(1_000_000_000)
            .saturating_add(u64::from(duration.subsec_nanos()))
    })
}

fn load_font_cached(path: &Path) -> Result<Arc<FontVec>, String> {
    let metadata = path.metadata().map_err(|err| {
        format!(
            "cannot read font file {}: {err}",
            printable_ascii_path(path)
        )
    })?;
    if !metadata.is_file() {
        return Err(format!(
            "font path is not a file: {}",
            printable_ascii_path(path)
        ));
    }
    let key = (
        path.to_path_buf(),
        metadata.len(),
        font_mtime_nanos(&metadata),
    );
    let cache = FONT_CACHE.get_or_init(Mutex::default);
    {
        let mut cache = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(index) = cache.iter().position(|(existing, _)| *existing == key)
            && let Some(entry) = cache.remove(index)
        {
            let font = Arc::clone(&entry.1);
            cache.push_back(entry);
            return Ok(font);
        }
    }
    let data = std::fs::read(path).map_err(|err| {
        format!(
            "cannot read font file {}: {err}",
            printable_ascii_path(path)
        )
    })?;
    let font = FontVec::try_from_vec(data).map_err(|err| {
        format!(
            "not a valid TrueType/OpenType font file {}: {err}",
            printable_ascii_path(path)
        )
    })?;
    let font = Arc::new(font);
    let mut cache = cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.retain(|(existing, _)| existing.0 != key.0);
    while cache.len() >= FONT_CACHE_CAPACITY {
        cache.pop_front();
    }
    cache.push_back((key, Arc::clone(&font)));
    Ok(font)
}

fn printable_ascii_path(path: &Path) -> String {
    path.to_string_lossy()
        .chars()
        .map(|ch| {
            if ch.is_ascii() && !ch.is_control() {
                ch
            } else {
                '?'
            }
        })
        .collect()
}

fn resolved_font_path(knobs: &KnobTable, project_dir: Option<&Path>) -> Option<PathBuf> {
    let raw_file = text_knob(knobs, "font_file", "");
    let file = raw_file.trim();
    if !file.is_empty() {
        return Some(tanova_io::resolve_project_path(file, project_dir));
    }
    let preset = normalize_font_preset(&text_knob(knobs, "font", DEFAULT_FONT));
    if preset == "bitmap" {
        return None;
    }
    resolve_preset_font(preset)
}

/// 5x7 bitmap font for printable ASCII (0x20..=0x7E).
///
/// Each glyph is `[u8; 7]`, one byte per row from top (row 0) to bottom
/// (row 6). Bit 4 (0x10) is the leftmost column; bit 0 (0x01) is the
/// rightmost column. Glyph index = byte_value - 0x20.
const FONT: [FontGlyph; 95] = [
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x20 space
    FontGlyph([0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04]), // 0x21 !
    FontGlyph([0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x22 "
    FontGlyph([0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A]), // 0x23 #
    FontGlyph([0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04]), // 0x24 $
    FontGlyph([0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03]), // 0x25 %
    FontGlyph([0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D]), // 0x26 &
    FontGlyph([0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00]), // 0x27 '
    FontGlyph([0x04, 0x08, 0x08, 0x08, 0x08, 0x08, 0x04]), // 0x28 (
    FontGlyph([0x04, 0x02, 0x02, 0x02, 0x02, 0x02, 0x04]), // 0x29 )
    FontGlyph([0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00]), // 0x2A *
    FontGlyph([0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00]), // 0x2B +
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08]), // 0x2C ,
    FontGlyph([0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]), // 0x2D -
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04]), // 0x2E .
    FontGlyph([0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10]), // 0x2F /
    FontGlyph([0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x30 0
    FontGlyph([0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x31 1
    FontGlyph([0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F]), // 0x32 2
    FontGlyph([0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E]), // 0x33 3
    FontGlyph([0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]), // 0x34 4
    FontGlyph([0x1F, 0x10, 0x10, 0x1E, 0x01, 0x11, 0x0E]), // 0x35 5
    FontGlyph([0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E]), // 0x36 6
    FontGlyph([0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]), // 0x37 7
    FontGlyph([0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]), // 0x38 8
    FontGlyph([0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C]), // 0x39 9
    FontGlyph([0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00]), // 0x3A :
    FontGlyph([0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08]), // 0x3B ;
    FontGlyph([0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02]), // 0x3C <
    FontGlyph([0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00]), // 0x3D =
    FontGlyph([0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08]), // 0x3E >
    FontGlyph([0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04]), // 0x3F ?
    FontGlyph([0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E]), // 0x40 @
    FontGlyph([0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]), // 0x41 A
    FontGlyph([0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]), // 0x42 B
    FontGlyph([0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E]), // 0x43 C
    FontGlyph([0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E]), // 0x44 D
    FontGlyph([0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F]), // 0x45 E
    FontGlyph([0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10]), // 0x46 F
    FontGlyph([0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E]), // 0x47 G
    FontGlyph([0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]), // 0x48 H
    FontGlyph([0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x49 I
    FontGlyph([0x07, 0x01, 0x01, 0x01, 0x01, 0x11, 0x0E]), // 0x4A J
    FontGlyph([0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11]), // 0x4B K
    FontGlyph([0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F]), // 0x4C L
    FontGlyph([0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]), // 0x4D M
    FontGlyph([0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11]), // 0x4E N
    FontGlyph([0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x4F O
    FontGlyph([0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]), // 0x50 P
    FontGlyph([0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D]), // 0x51 Q
    FontGlyph([0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]), // 0x52 R
    FontGlyph([0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E]), // 0x53 S
    FontGlyph([0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]), // 0x54 T
    FontGlyph([0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]), // 0x55 U
    FontGlyph([0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]), // 0x56 V
    FontGlyph([0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11]), // 0x57 W
    FontGlyph([0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]), // 0x58 X
    FontGlyph([0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]), // 0x59 Y
    FontGlyph([0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F]), // 0x5A Z
    FontGlyph([0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E]), // 0x5B [
    FontGlyph([0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01]), // 0x5C backslash
    FontGlyph([0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E]), // 0x5D ]
    FontGlyph([0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00]), // 0x5E ^
    FontGlyph([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F]), // 0x5F _
    FontGlyph([0x08, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00]), // 0x60 backtick
    FontGlyph([0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F]), // 0x61 a
    FontGlyph([0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E]), // 0x62 b
    FontGlyph([0x00, 0x00, 0x0E, 0x11, 0x10, 0x11, 0x0E]), // 0x63 c
    FontGlyph([0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F]), // 0x64 d
    FontGlyph([0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E]), // 0x65 e
    FontGlyph([0x06, 0x08, 0x08, 0x1C, 0x08, 0x08, 0x08]), // 0x66 f
    FontGlyph([0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E]), // 0x67 g
    FontGlyph([0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11]), // 0x68 h
    FontGlyph([0x04, 0x00, 0x04, 0x04, 0x04, 0x04, 0x04]), // 0x69 i
    FontGlyph([0x02, 0x00, 0x02, 0x02, 0x02, 0x12, 0x0C]), // 0x6A j
    FontGlyph([0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12]), // 0x6B k
    FontGlyph([0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]), // 0x6C l
    FontGlyph([0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11]), // 0x6D m
    FontGlyph([0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11]), // 0x6E n
    FontGlyph([0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E]), // 0x6F o
    FontGlyph([0x00, 0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10]), // 0x70 p
    FontGlyph([0x00, 0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01]), // 0x71 q
    FontGlyph([0x00, 0x00, 0x16, 0x18, 0x10, 0x10, 0x10]), // 0x72 r
    FontGlyph([0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E]), // 0x73 s
    FontGlyph([0x08, 0x08, 0x1C, 0x08, 0x08, 0x08, 0x06]), // 0x74 t
    FontGlyph([0x00, 0x00, 0x11, 0x11, 0x11, 0x11, 0x0F]), // 0x75 u
    FontGlyph([0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04]), // 0x76 v
    FontGlyph([0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x15]), // 0x77 w
    FontGlyph([0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11]), // 0x78 x
    FontGlyph([0x00, 0x00, 0x11, 0x11, 0x11, 0x0F, 0x01]), // 0x79 y
    FontGlyph([0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F]), // 0x7A z
    FontGlyph([0x03, 0x04, 0x04, 0x08, 0x04, 0x04, 0x03]), // 0x7B {
    FontGlyph([0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]), // 0x7C |
    FontGlyph([0x18, 0x04, 0x04, 0x02, 0x04, 0x04, 0x18]), // 0x7D }
    FontGlyph([0x00, 0x00, 0x08, 0x15, 0x02, 0x00, 0x00]), // 0x7E ~
];

/// One 5x7 glyph: 7 rows, 5 bits per row (MSB = leftmost column).
#[derive(Clone, Copy)]
struct FontGlyph([u8; 7]);

impl FontGlyph {
    /// Returns `true` when the glyph cell at `(col, row)` is inked.
    ///
    /// `col = 0` is the leftmost column and `col = 4` is the rightmost.
    fn inked(&self, col: usize, row: usize) -> bool {
        (self.0[row] >> (4 - col)) & 1 == 1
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
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\\' if chars.peek() == Some(&'n') => {
                chars.next();
                lines.push(std::mem::take(&mut current));
            }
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
    start_x: f64,   // x of first character cell (world space)
    width: f64,     // total line width (world space)
}

/// Precomputed layout for the entire text block.
struct TextLayout {
    lines: Vec<LineLayout>,
    block_width: f64,  // widest line
    block_height: f64, // total block height
    origin_x: f64,     // bottom-left x of block (world space)
    origin_y: f64,     // bottom-left y of block (world space)
    cell: f64,         // effective_size / 7.0
    line_step: f64,    // effective_size * line_spacing
}

/// One rasterized vector glyph outline, cached for this evaluation only.
struct RasterGlyph {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    width: usize,
    height: usize,
    coverage: Vec<u8>,
}

/// One placed glyph in world space, referencing the per-evaluation raster.
struct VectorGlyph {
    raster: usize,
    left_x: f64,
    top_y: f64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

/// Per-evaluation vector glyphs and their tight world-space bounds.
struct VectorLayout {
    glyphs: Vec<VectorGlyph>,
    rasters: Vec<RasterGlyph>,
}

impl VectorLayout {
    fn sample_index(&self, index: usize, px: f64, py: f64) -> u8 {
        let Some(glyph) = self.glyphs.get(index) else {
            return 0;
        };
        if px < glyph.min_x || px >= glyph.max_x || py < glyph.min_y || py >= glyph.max_y {
            return 0;
        }
        let Some(raster) = self.rasters.get(glyph.raster) else {
            return 0;
        };
        let col = (px - glyph.left_x).floor();
        let row = (glyph.top_y - py).floor();
        if !(col >= 0.0 && row >= 0.0) {
            return 0;
        }
        let col = col as usize;
        let row = row as usize;
        if col >= raster.width || row >= raster.height {
            return 0;
        }
        raster.coverage[row * raster.width + col]
    }

    fn sample_all(&self, px: f64, py: f64) -> f32 {
        let mut coverage = 0u8;
        for index in 0..self.glyphs.len() {
            coverage = coverage.max(self.sample_index(index, px, py));
        }
        f32::from(coverage) / 255.0
    }

    fn sample_active(&self, px: f64, py: f64, active: &[usize]) -> f32 {
        let mut coverage = 0u8;
        for &index in active {
            coverage = coverage.max(self.sample_index(index, px, py));
        }
        f32::from(coverage) / 255.0
    }

    fn glyphs_for_tile(
        &self,
        tile: tanova_render::BBox,
        shadow: bool,
        shadow_dx: f64,
        shadow_dy: f64,
    ) -> Vec<usize> {
        let tile_min_x = f64::from(tile.min_x);
        let tile_min_y = f64::from(tile.min_y);
        let tile_max_x = f64::from(tile.max_x);
        let tile_max_y = f64::from(tile.max_y);
        let intersects = |min_x: f64, min_y: f64, max_x: f64, max_y: f64| {
            max_x > tile_min_x && min_x < tile_max_x && max_y > tile_min_y && min_y < tile_max_y
        };
        self.glyphs
            .iter()
            .enumerate()
            .filter_map(|(index, glyph)| {
                let direct = intersects(glyph.min_x, glyph.min_y, glyph.max_x, glyph.max_y);
                let shifted = shadow
                    && intersects(
                        glyph.min_x + shadow_dx,
                        glyph.min_y + shadow_dy,
                        glyph.max_x + shadow_dx,
                        glyph.max_y + shadow_dy,
                    );
                (direct || shifted).then_some(index)
            })
            .collect()
    }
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
    line_spacing: f32,                 // line height multiplier
    letter_spacing: f32,               // inter-glyph gap multiplier
    output_mode: OutputMode,           // rgba / rgb / alpha
    width: i64,                        // format width
    height: i64,                       // format height
    mix: f32,                          // mix with plate (0..=1)
    invert_mask: bool,                 // invert mask when connected
    font: String,                      // font preset name
    font_file: String,                 // optional explicit font path
    vector_font: Option<Arc<FontVec>>, // resolved vector font for this eval
    vector: Option<VectorLayout>,      // vector glyph layout for this eval
    layout: TextLayout,                // precomputed layout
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
    let mut knobs = KnobTable::with_capacity(21);
    knobs.insert("text", KnobValue::Text(DEFAULT_TEXT.into()));
    knobs.insert("font", KnobValue::Text(DEFAULT_FONT.into()));
    knobs.insert("font_file", KnobValue::Text(String::new()));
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
    fn from_knobs(knobs: &KnobTable, project_format: Option<ProjectFormat>, scale: f32) -> Self {
        let scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let text_raw = text_knob(knobs, "text", DEFAULT_TEXT);
        let text = normalize_text(&text_raw);
        let font = text_knob(knobs, "font", DEFAULT_FONT);
        let font_file = text_knob(knobs, "font_file", "");
        let size = float_knob(knobs, "size", DEFAULT_SIZE).clamp(4.0, 512.0) * scale;
        let color = color_knob(knobs, "color", DEFAULT_COLOR);
        let box_enabled = bool_knob(knobs, "box_enabled", false);
        let box_color = color_knob(knobs, "box_color", [0.0, 0.0, 0.0, 0.65]);
        let box_padding = float_knob(knobs, "box_padding", 8.0).clamp(0.0, 256.0) * scale;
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

        let effective_size = f64::from(size);
        let cell = effective_size / 7.0;
        let advance = (5.0 + f64::from(letter_spacing)) * cell;
        let line_step = effective_size * f64::from(line_spacing);

        // Compute per-line layouts.
        let mut lines: Vec<LineLayout> = Vec::with_capacity(text.len());
        let mut block_width = 0.0f64;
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
            let line_width = if bytes.is_empty() {
                0.0
            } else {
                (bytes.len() - 1) as f64 * advance + 5.0 * cell
            };
            block_width = block_width.max(line_width);
            lines.push(LineLayout {
                chars: bytes,
                start_x: 0.0, // filled in after alignment pass
                width: line_width,
            });
        }
        let block_height = effective_size + text.len().saturating_sub(1) as f64 * line_step;

        // Compute block origin from anchor and position.
        let fw = eff_width as f64;
        let fh = eff_height as f64;
        let pos_world_x = f64::from(pos_x) * fw;
        let pos_world_y = f64::from(pos_y) * fh;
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

        // Compute per-line start x based on alignment.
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
            cell,
            line_step,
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
            font,
            font_file,
            vector_font: None,
            vector: None,
            layout,
        }
    }

    /// Resolves the selected preset or explicit font path before evaluation.
    ///
    /// Presets fall back silently to the built-in bitmap path when no matching
    /// system font exists. Explicit `font_file` paths report `InvalidKnob`.
    fn resolve_vector_font(&mut self, project_dir: Option<&Path>) -> Result<(), NodeError> {
        let raw_file = self.font_file.trim();
        if !raw_file.is_empty() {
            let path = tanova_io::resolve_project_path(raw_file, project_dir);
            let font = load_font_cached(&path).map_err(|reason| NodeError::InvalidKnob {
                knob: "font_file".to_string(),
                reason,
            })?;
            self.vector_font = Some(font);
            return Ok(());
        }
        let preset = normalize_font_preset(&self.font);
        if preset == "bitmap" {
            return Ok(());
        }
        if let Some(path) = resolve_preset_font(preset)
            && let Ok(font) = load_font_cached(&path)
        {
            self.vector_font = Some(font);
        }
        Ok(())
    }

    /// Builds the vector layout and per-evaluation glyph coverage bitmaps.
    fn build_vector_layout(&mut self, output_width: u32, output_height: u32) {
        let Some(font) = self.vector_font.clone() else {
            return;
        };
        let scale = PxScale::from(self.size);
        let scaled = font.as_scaled(scale);
        let effective_size = f64::from(self.size);
        let line_step = effective_size * f64::from(self.line_spacing);
        let tracking = (f64::from(self.letter_spacing) - 1.0) * effective_size * 0.12;

        let mut raw_lines: Vec<(Vec<(GlyphId, f64)>, f64)> = Vec::with_capacity(self.text.len());
        let mut block_width = 0.0f64;
        for line_text in &self.text {
            let chars: Vec<char> = line_text.chars().collect();
            let mut glyphs = Vec::with_capacity(chars.len());
            let mut pen = 0.0f64;
            let mut prev_id: Option<GlyphId> = None;
            for (index, ch) in chars.iter().enumerate() {
                let id = scaled.glyph_id(*ch);
                if index > 0
                    && let Some(prev) = prev_id
                {
                    pen += f64::from(scaled.kern(prev, id));
                }
                glyphs.push((id, pen));
                if index + 1 < chars.len() {
                    let advance = f64::from(scaled.h_advance(id));
                    let step = (advance + tracking)
                        .max(advance * 0.5)
                        .max(effective_size * 0.05);
                    pen += step;
                } else {
                    pen += f64::from(scaled.h_advance(id));
                }
                prev_id = Some(id);
            }
            let line_width = if chars.is_empty() { 0.0 } else { pen };
            block_width = block_width.max(line_width);
            raw_lines.push((glyphs, line_width));
        }
        let block_height = effective_size + self.text.len().saturating_sub(1) as f64 * line_step;
        let fw = f64::from(output_width);
        let fh = f64::from(output_height);
        let pos_world_x = f64::from(self.pos_x) * fw;
        let pos_world_y = f64::from(self.pos_y) * fh;
        let (origin_x, origin_y) = match self.anchor {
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

        let mut rasters: Vec<RasterGlyph> = Vec::new();
        let mut glyph_cache: HashMap<GlyphId, Option<usize>> = HashMap::new();
        let mut world_glyphs: Vec<VectorGlyph> = Vec::new();
        let ascent = f64::from(scaled.ascent());
        for (line_index, (line_glyphs, line_width)) in raw_lines.iter().enumerate() {
            let start_x = match self.align {
                Align::Left => origin_x,
                Align::Center => origin_x + (block_width - line_width) * 0.5,
                Align::Right => origin_x + block_width - line_width,
            };
            let line_top_y = origin_y + block_height - line_index as f64 * line_step;
            let baseline_y = line_top_y - ascent;
            for &(id, pen_x) in line_glyphs {
                let raster_index = if let Some(cached) = glyph_cache.get(&id) {
                    *cached
                } else {
                    let index = rasterize_glyph(&font, scale, id, &mut rasters);
                    glyph_cache.insert(id, index);
                    index
                };
                let Some(raster_index) = raster_index else {
                    continue;
                };
                let Some(raster) = rasters.get(raster_index) else {
                    continue;
                };
                let world_x = start_x + pen_x;
                let left_x = world_x + raster.min_x;
                let right_x = world_x + raster.max_x;
                let top_y = baseline_y - raster.min_y;
                let bottom_y = baseline_y - raster.max_y;
                world_glyphs.push(VectorGlyph {
                    raster: raster_index,
                    left_x,
                    top_y,
                    min_x: left_x,
                    min_y: bottom_y,
                    max_x: right_x,
                    max_y: top_y,
                });
            }
        }

        self.layout.block_width = block_width;
        self.layout.block_height = block_height;
        self.layout.origin_x = origin_x;
        self.layout.origin_y = origin_y;
        self.layout.line_step = line_step;
        self.vector = Some(VectorLayout {
            glyphs: world_glyphs,
            rasters,
        });
    }

    /// Returns `true` when there is nothing visible to render.
    fn is_empty(&self) -> bool {
        let has_text = self.text.iter().any(|line| !line.is_empty());
        (!has_text && !self.box_enabled)
            || self.opacity <= 0.0
            || self.mix <= 0.0
            || self.size <= 0.0
    }

    /// Continuous world-space bounds `(min_x, min_y, max_x, max_y)` of the
    /// text block.
    fn block_bounds(&self) -> (f64, f64, f64, f64) {
        let layout = &self.layout;
        (
            layout.origin_x,
            layout.origin_y,
            layout.origin_x + layout.block_width,
            layout.origin_y + layout.block_height,
        )
    }

    /// Continuous world-space bounds `(min_x, min_y, max_x, max_y)` of the
    /// backing box, expanded by the scaled padding on all sides.
    fn box_bounds(&self) -> (f64, f64, f64, f64) {
        let pad = f64::from(self.box_padding);
        let (min_x, min_y, max_x, max_y) = self.block_bounds();
        (min_x - pad, min_y - pad, max_x + pad, max_y + pad)
    }

    /// Returns the tight world-space dirty bounds covering all text, optional
    /// box padding, and shadow offset.
    fn dirty_bounds(&self) -> tanova_render::BBox {
        if self.is_empty() {
            return tanova_render::BBox::default();
        }
        let has_text = self.text.iter().any(|line| !line.is_empty());
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        if has_text {
            let dx = f64::from(self.shadow_dx);
            let dy = f64::from(self.shadow_dy);
            if let Some(vector) = &self.vector {
                for glyph in &vector.glyphs {
                    min_x = min_x.min(glyph.min_x);
                    min_y = min_y.min(glyph.min_y);
                    max_x = max_x.max(glyph.max_x);
                    max_y = max_y.max(glyph.max_y);
                    if self.shadow {
                        min_x = min_x.min(glyph.min_x + dx);
                        min_y = min_y.min(glyph.min_y + dy);
                        max_x = max_x.max(glyph.max_x + dx);
                        max_y = max_y.max(glyph.max_y + dy);
                    }
                }
                if vector.glyphs.is_empty() {
                    let (x0, y0, x1, y1) = self.block_bounds();
                    min_x = min_x.min(x0);
                    min_y = min_y.min(y0);
                    max_x = max_x.max(x1);
                    max_y = max_y.max(y1);
                }
            } else {
                let (x0, y0, x1, y1) = self.block_bounds();
                min_x = min_x.min(x0);
                min_y = min_y.min(y0);
                max_x = max_x.max(x1);
                max_y = max_y.max(y1);
                if self.shadow {
                    min_x = min_x.min(x0 + dx);
                    min_y = min_y.min(y0 + dy);
                    max_x = max_x.max(x1 + dx);
                    max_y = max_y.max(y1 + dy);
                }
            }
        }
        if self.box_enabled {
            let (x0, y0, x1, y1) = self.box_bounds();
            min_x = min_x.min(x0);
            min_y = min_y.min(y0);
            max_x = max_x.max(x1);
            max_y = max_y.max(y1);
        }
        if !min_x.is_finite() {
            return tanova_render::BBox::default();
        }
        tanova_render::BBox::new(
            min_x.floor() as i32,
            min_y.floor() as i32,
            max_x.ceil() as i32,
            max_y.ceil() as i32,
        )
    }

    /// Recomputes the block origin and per-line start positions from the
    /// actual output dimensions. Required for inline mode where the output
    /// dimensions come from the input plate, not the format knobs.
    fn set_origin(&mut self, output_width: u32, output_height: u32) {
        let fw = f64::from(output_width);
        let fh = f64::from(output_height);
        let pos_world_x = f64::from(self.pos_x) * fw;
        let pos_world_y = f64::from(self.pos_y) * fh;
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

    /// Samples text coverage (0.0..=1.0) at a world-space sample point.
    fn text_coverage_at(&self, px: f64, py: f64, active: Option<&[usize]>) -> f32 {
        if let Some(vector) = &self.vector {
            return match active {
                Some(indices) => vector.sample_active(px, py, indices),
                None => vector.sample_all(px, py),
            };
        }
        let layout = &self.layout;
        let cell = layout.cell;
        let glyph_width = 5.0 * cell;
        let glyph_height = 7.0 * cell;
        let advance = (5.0 + f64::from(self.letter_spacing)) * cell;
        for (line_idx, line) in layout.lines.iter().enumerate() {
            let line_top_y =
                layout.origin_y + layout.block_height - line_idx as f64 * layout.line_step;
            let rel_y = line_top_y - py;
            if rel_y < 0.0 || rel_y >= glyph_height {
                continue;
            }
            let rel_x = px - line.start_x;
            if rel_x < 0.0 || rel_x >= line.width {
                continue;
            }
            let cell_x = (rel_x / advance).floor() as usize;
            if cell_x >= line.chars.len() {
                continue;
            }
            let glyph_rel_x = rel_x - cell_x as f64 * advance;
            if glyph_rel_x >= glyph_width {
                continue; // in the inter-glyph gap
            }
            let glyph_col = (glyph_rel_x / cell).floor() as usize;
            let glyph_row = (rel_y / cell).floor() as usize;
            if glyph_col < 5 && glyph_row < 7 {
                let glyph = FONT[line.chars[cell_x] as usize];
                if glyph.inked(glyph_col, glyph_row) {
                    return 1.0;
                }
            }
        }
        0.0
    }

    /// Samples box coverage (0.0 or 1.0) at a world-space sample point.
    fn box_coverage_at(&self, px: f64, py: f64) -> f32 {
        if !self.box_enabled {
            return 0.0;
        }
        let (min_x, min_y, max_x, max_y) = self.box_bounds();
        if px >= min_x && px < max_x && py >= min_y && py < max_y {
            1.0
        } else {
            0.0
        }
    }

    /// Samples shadow coverage at a world-space sample point.
    fn shadow_coverage_at(&self, px: f64, py: f64, active: Option<&[usize]>) -> f32 {
        if !self.shadow {
            return 0.0;
        }
        // Shadow is drawn at the offset position: sample the text shape at
        // (px - shadow_dx, py - shadow_dy).
        self.text_coverage_at(
            px - f64::from(self.shadow_dx),
            py - f64::from(self.shadow_dy),
            active,
        )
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
    fn pixel(
        &self,
        plate_rgba: [f32; 4],
        mask_cov: f32,
        wx: f32,
        wy: f32,
        active_vector: Option<&[usize]>,
    ) -> [f32; 4] {
        let effective_mix = (self.mix * mask_cov * self.opacity).clamp(0.0, 1.0);
        if effective_mix <= 0.0 {
            return plate_rgba;
        }

        let px = f64::from(wx) + 0.5;
        let py = f64::from(wy) + 0.5;
        let text_cov = self.text_coverage_at(px, py, active_vector);
        let shadow_cov = self.shadow_coverage_at(px, py, active_vector);
        let box_cov = self.box_coverage_at(px, py);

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

fn rasterize_glyph(
    font: &FontVec,
    scale: PxScale,
    id: GlyphId,
    rasters: &mut Vec<RasterGlyph>,
) -> Option<usize> {
    let outlined = font.outline_glyph(id.with_scale(scale))?;
    let bounds = outlined.px_bounds();
    let width = bounds.width();
    let height = bounds.height();
    if width <= 0.0 || height <= 0.0 {
        return None;
    }
    let width = width as usize;
    let height = height as usize;
    let len = width.checked_mul(height)?;
    let mut coverage = vec![0u8; len];
    outlined.draw(|x, y, value| {
        let xi = x as usize;
        let yi = y as usize;
        if xi < width && yi < height {
            coverage[yi * width + xi] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    });
    rasters.push(RasterGlyph {
        min_x: f64::from(bounds.min.x),
        max_x: f64::from(bounds.max.x),
        min_y: f64::from(bounds.min.y),
        max_y: f64::from(bounds.max.y),
        width,
        height,
        coverage,
    });
    Some(rasters.len() - 1)
}

impl NodeTrait for TextNode {
    fn cache_salt(&self, knobs: &KnobTable, project_dir: Option<&Path>) -> u64 {
        let Some(metadata) =
            resolved_font_path(knobs, project_dir).and_then(|path| path.metadata().ok())
        else {
            return 0;
        };
        let mut hash = DefaultHasher::new();
        (metadata.len(), font_mtime_nanos(&metadata)).hash(&mut hash);
        hash.finish().max(1)
    }

    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        let scale = ctx.proxy_scale();
        let mut op = TextOp::from_knobs(
            ctx.knobs().unwrap_or(&self.knobs),
            ctx.project_format(),
            scale,
        );
        op.resolve_vector_font(ctx.project_dir())?;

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
            let output_width = output_bbox.width() as u32;
            let output_height = output_bbox.height() as u32;
            if op.vector_font.is_some() {
                op.build_vector_layout(output_width, output_height);
            } else {
                op.set_origin(output_width, output_height);
            }
            let mut output = Raster2D::new(input.format.clone(), output_bbox, edge_mode);

            // Preserve all non-RGBA AOV planes by Arc clone.
            for (channel, plane) in &input.channels {
                if !is_rgba_channel(channel) {
                    output.insert_channel(channel.clone(), plane.clone());
                }
            }

            let dirty = op.dirty_bounds();
            let mask_bbox = mask.map(|m| m.bbox).unwrap_or_default();
            let mask_edge = mask.map(|m| m.edge_mode).unwrap_or(EdgeMode::BlackOutside);
            let input_has_alpha = input.channels.contains_key(&Channel::RgbaAlpha);

            for tile in output_bbox.tile_coords() {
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
                    // Reuse input tiles via Arc clone (zero allocation).
                    for channel in [
                        Channel::RgbaRed,
                        Channel::RgbaGreen,
                        Channel::RgbaBlue,
                        Channel::RgbaAlpha,
                    ] {
                        if let Some(buf) = input.channel(&channel).and_then(|p| p.get(&tile)) {
                            ensure_channel_plane(&mut output, channel)?
                                .insert(tile, Arc::clone(buf));
                        }
                    }
                    continue;
                }

                let active_vector = op.vector.as_ref().map(|vector| {
                    vector.glyphs_for_tile(
                        tile_bbox,
                        op.shadow,
                        f64::from(op.shadow_dx),
                        f64::from(op.shadow_dy),
                    )
                });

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

                let mask_plane = mask
                    .and_then(|m| {
                        m.channel(&Channel::RgbaAlpha)
                            .or_else(|| m.channel(&Channel::RgbaRed))
                    })
                    .and_then(|p| p.get(&tile))
                    .map(Arc::as_ref);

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
                        let out = op.pixel(
                            plate_rgba,
                            mask_cov,
                            wx as f32,
                            wy as f32,
                            active_vector.as_deref(),
                        );
                        red.push(out[0]);
                        green.push(out[1]);
                        blue.push(out[2]);
                        alpha.push(out[3]);
                    }
                }

                for (channel, values) in [
                    (Channel::RgbaRed, red),
                    (Channel::RgbaGreen, green),
                    (Channel::RgbaBlue, blue),
                    (Channel::RgbaAlpha, alpha),
                ] {
                    let buffer = make_tile_buffer(values, governor)?;
                    ensure_channel_plane(&mut output, channel)?.insert(tile, buffer);
                }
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
        let mut output = Raster2D::for_format(format.clone());

        if op.vector_font.is_some() {
            op.build_vector_layout(format.width, format.height);
        } else {
            op.set_origin(format.width, format.height);
        }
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
                for channel in [
                    Channel::RgbaRed,
                    Channel::RgbaGreen,
                    Channel::RgbaBlue,
                    Channel::RgbaAlpha,
                ] {
                    ensure_channel_plane(&mut output, channel)?
                        .insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
                }
                continue;
            }

            let active_vector = op.vector.as_ref().map(|vector| {
                vector.glyphs_for_tile(
                    tile_bbox,
                    op.shadow,
                    f64::from(op.shadow_dx),
                    f64::from(op.shadow_dy),
                )
            });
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
                    let out = op.pixel(
                        [0.0, 0.0, 0.0, 0.0],
                        1.0,
                        wx as f32,
                        wy as f32,
                        active_vector.as_deref(),
                    );
                    red.push(out[0]);
                    green.push(out[1]);
                    blue.push(out[2]);
                    alpha.push(out[3]);
                }
            }

            for (channel, values) in [
                (Channel::RgbaRed, red),
                (Channel::RgbaGreen, green),
                (Channel::RgbaBlue, blue),
                (Channel::RgbaAlpha, alpha),
            ] {
                let buffer = make_tile_buffer(values, governor)?;
                ensure_channel_plane(&mut output, channel)?.insert(tile, buffer);
            }
        }

        Ok(crate::util::raster_packet(output))
    }

    fn serialize_to_tcl(&self) -> String {
        let op = TextOp::from_knobs(&self.knobs, None, 1.0);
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
        let font_escaped = crate::colorspace::escape_path(&op.font);
        let font_lines = if op.font_file.is_empty() {
            format!("\n font \"{font_escaped}\"")
        } else {
            format!(
                "\n font \"{font_escaped}\"\n font_file \"{}\"",
                crate::colorspace::escape_path(&op.font_file)
            )
        };
        format!(
            "Text {{\n inputs 0\n text \"{}\"{}\n size {}\n color {{{}}}\n box_enabled {}\n box_color {{{}}}\n box_padding {}\n shadow {}\n pos_x {}\n pos_y {}\n anchor {}\n align {}\n opacity {}\n line_spacing {}\n letter_spacing {}\n output {}\n format_width {}\n format_height {}\n invert_mask {}\n mix {}\n}}",
            text_escaped,
            font_lines,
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

fn ensure_channel_plane(
    raster: &mut Raster2D,
    channel: Channel,
) -> Result<&mut ChannelPlane, NodeError> {
    if !raster.channels.contains_key(&channel) {
        raster.insert_channel(channel.clone(), ChannelPlane::new());
    }
    raster
        .channel_mut(&channel)
        .ok_or_else(|| NodeError::ExecutionFailed("channel missing".to_string()))
}

fn make_tile_buffer(
    values: Vec<f32>,
    governor: Option<&tanova_kernel::MemoryGovernor>,
) -> Result<Arc<TileBuffer>, NodeError> {
    if let Some(first) = values.first().copied()
        && values.iter().all(|v| v.to_bits() == first.to_bits())
    {
        Ok(Arc::new(TileBuffer::new_uniform(first)))
    } else {
        TileBuffer::from_vec(values, governor).map(Arc::new)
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

    fn render_text(knobs: &KnobTable, width: u32, height: u32) -> Raster2D {
        let mut knobs = knobs.clone();
        knobs.insert("format_width", KnobValue::Int(i64::from(width)));
        knobs.insert("format_height", KnobValue::Int(i64::from(height)));
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(width, height));
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[])
            .expect("text render");
        output
            .get::<Raster2D>()
            .cloned()
            .expect("text raster output")
    }

    /// Returns `(count, min_x, min_y, max_x, max_y)` over pixels with alpha
    /// above `threshold`, with inclusive bounds.
    fn scan_alpha(raster: &Raster2D, threshold: f32) -> Option<(usize, i32, i32, i32, i32)> {
        let mut result: Option<(usize, i32, i32, i32, i32)> = None;
        for y in raster.bbox.min_y..raster.bbox.max_y {
            for x in raster.bbox.min_x..raster.bbox.max_x {
                if raster.sample_rgba(x, y)[3] > threshold {
                    result = Some(match result {
                        None => (1, x, y, x, y),
                        Some((count, min_x, min_y, max_x, max_y)) => (
                            count + 1,
                            min_x.min(x),
                            min_y.min(y),
                            max_x.max(x),
                            max_y.max(y),
                        ),
                    });
                }
            }
        }
        result
    }

    /// Returns `(count, min_x, min_y, max_x, max_y)` over pixels with alpha
    /// greater than 0.5, with inclusive bounds.
    fn scan_ink(raster: &Raster2D) -> Option<(usize, i32, i32, i32, i32)> {
        scan_alpha(raster, 0.5)
    }

    fn glyph_cell_inked(
        raster: &Raster2D,
        op: &TextOp,
        char_index: usize,
        col: usize,
        row: usize,
    ) -> bool {
        let cell = op.layout.cell;
        let line = &op.layout.lines[0];
        let advance = (5.0 + f64::from(op.letter_spacing)) * cell;
        let center_x = line.start_x + char_index as f64 * advance + (col as f64 + 0.5) * cell;
        let line_top_y = op.layout.origin_y + op.layout.block_height;
        let center_y = line_top_y - (row as f64 + 0.5) * cell;
        let wx = center_x.floor() as i32;
        let wy = center_y.floor() as i32;
        raster.sample_rgba(wx, wy)[3] > 0.5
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
        knobs.insert("font", KnobValue::Text("bitmap".into()));
        knobs.insert("size", KnobValue::Float(10.0));
        knobs.insert("color", KnobValue::Color([1.0, 1.0, 1.0, 1.0]));
        let ctx = EvalContext::new();
        let output = TextNode::from_knobs(knobs)
            .evaluate(&ctx, &[packet(plate)])
            .unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // Text area should be brighter than plate.
        // 'T' at pos (0.05, 0.05) of 64x64 = (3.2, 3.2). At size 10 each
        // cell is 10/7 px; the top bar spans x~3.2..10.3, y~11.8..13.2,
        // so pixel (6, 12) is inside the top bar.
        let text_pixel = raster.sample_rgba(6, 12);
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
        assert!(tcl.contains("font \"sans\""));
        assert!(!tcl.contains("font_file"));
        assert!(tcl.contains("size 24.0"));
        assert!(tcl.contains("format_width 1920"));
        assert!(tcl.contains("format_height 1080"));

        let mut knobs = default_knobs();
        knobs.insert("font", KnobValue::Text("serif".into()));
        knobs.insert(
            "font_file",
            KnobValue::Text("fonts/slate\\serif.otf".into()),
        );
        let tcl = TextNode::from_knobs(knobs).serialize_to_tcl();
        assert!(tcl.contains("font \"serif\""));
        assert!(tcl.contains("font_file \"fonts/slate\\\\serif.otf\""));
    }

    #[test]
    fn relative_font_file_resolves_and_cache_salt_tracks_size() {
        let Some(system_font) = resolve_preset_font("sans").or_else(|| resolve_preset_font("mono"))
        else {
            return;
        };
        let Ok(bytes) = std::fs::read(&system_font) else {
            return;
        };
        let root = std::env::temp_dir().join(format!(
            "tanova-font-relative-{}-{}",
            std::process::id(),
            font_mtime_nanos(&std::fs::metadata(&system_font).expect("system font metadata"))
        ));
        let fonts = root.join("fonts");
        std::fs::create_dir_all(&fonts).expect("font fixture directory");
        let font_path = fonts.join("slate.ttf");
        std::fs::write(&font_path, &bytes).expect("font fixture");
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("F".into()));
        knobs.insert("font", KnobValue::Text("bitmap".into()));
        knobs.insert("font_file", KnobValue::Text("fonts/slate.ttf".into()));
        knobs.insert("size", KnobValue::Float(48.0));
        knobs.insert("shadow", KnobValue::Bool(false));
        knobs.insert("box_enabled", KnobValue::Bool(false));
        knobs.insert("format_width", KnobValue::Int(128));
        knobs.insert("format_height", KnobValue::Int(128));
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(128, 128));
        ctx.insert(tanova_kernel::ProjectDir(root.clone()));
        let node = TextNode::from_knobs(knobs.clone());
        let output = node.evaluate(&ctx, &[]).expect("relative font render");
        let raster = output.get::<Raster2D>().expect("raster");
        assert!(
            has_intermediate_alpha(raster),
            "relative font_file must render anti-aliased vector text"
        );
        let salt_before = node.cache_salt(&knobs, Some(&root));
        assert_ne!(salt_before, 0, "existing font must contribute a cache salt");
        std::fs::write(&font_path, [&bytes[..], &[0u8][..]].concat())
            .expect("modify font fixture size");
        let salt_after = node.cache_salt(&knobs, Some(&root));
        assert_ne!(
            salt_before, salt_after,
            "font file size change must change cache_salt"
        );
        std::fs::remove_dir_all(&root).expect("font fixture cleanup");
    }

    #[test]
    fn multiline_text_supports_backslash_n() {
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("line1\nline2".into()));
        knobs.insert("font", KnobValue::Text("bitmap".into()));
        let mut ctx = EvalContext::new();
        ctx.insert(ProjectFormat::new(128, 128));
        let output = TextNode::from_knobs(knobs).evaluate(&ctx, &[]).unwrap();
        let raster = output.get::<Raster2D>().unwrap();
        // Should have ink at both line positions (line2 at bottom, line1 at top).
        // With pos (0.05, 0.05) of 128x128 = (6.4, 6.4) and size 24,
        // line2 occupies y~6.4..30.4 and line1 occupies y~37.6..61.6.
        // The first 'l' glyph's column 2 has ink on every glyph row at x~15.
        let lower = raster.sample_rgba(15, 15)[3] > 0.0; // line2 area
        let upper = raster.sample_rgba(15, 45)[3] > 0.0; // line1 area
        assert!(
            lower && upper,
            "multiline text should produce ink at both line positions"
        );
    }

    #[test]
    fn glyph_orientation_unmirrored_and_upright() {
        let make_knobs = |text: &str| {
            let mut knobs = default_knobs();
            knobs.insert("text", KnobValue::Text(text.into()));
            knobs.insert("font", KnobValue::Text("bitmap".into()));
            knobs.insert("size", KnobValue::Float(28.0));
            knobs.insert("shadow", KnobValue::Bool(false));
            knobs.insert("box_enabled", KnobValue::Bool(false));
            knobs
        };

        // 'F': stem on the left, top bar at the top.
        let f_knobs = make_knobs("F");
        let f_raster = render_text(&f_knobs, 256, 256);
        let (_, min_x, min_y, max_x, max_y) = scan_ink(&f_raster).expect("'F' must produce ink");
        let height = max_y - min_y + 1;
        let mid_y = (min_y + max_y) / 2;
        let top_band = max_y - height / 4;

        let mut left_ys = Vec::new();
        let mut right_ys = Vec::new();
        for y in min_y..=max_y {
            if f_raster.sample_rgba(min_x, y)[3] > 0.5 {
                left_ys.push(y);
            }
            if f_raster.sample_rgba(max_x, y)[3] > 0.5 {
                right_ys.push(y);
            }
        }
        assert!(
            left_ys.iter().any(|&y| y >= top_band),
            "'F' left stem must reach the top band"
        );
        assert!(
            left_ys.iter().any(|&y| y <= min_y + height / 4),
            "'F' left stem must reach the bottom band"
        );
        assert!(
            left_ys
                .iter()
                .any(|&y| y > mid_y - height / 4 && y < mid_y + height / 4),
            "'F' left stem must cross the middle band"
        );
        assert!(
            !right_ys.is_empty(),
            "'F' top bar must reach the rightmost column"
        );
        assert!(
            right_ys.iter().all(|&y| y >= top_band),
            "'F' rightmost inked column must have ink only in the top band"
        );
        assert!(
            right_ys.iter().all(|&y| y > mid_y),
            "'F' rightmost inked column must have zero ink in the bottom half"
        );

        let top_row_width = (min_x..=max_x)
            .filter(|&x| f_raster.sample_rgba(x, max_y)[3] > 0.5)
            .count();
        let bottom_row_width = (min_x..=max_x)
            .filter(|&x| f_raster.sample_rgba(x, min_y)[3] > 0.5)
            .count();
        assert!(
            top_row_width > bottom_row_width,
            "'F' top bar must be wider than its bottom row"
        );

        // '2': upper descending stroke is on the right, bottom bar full width.
        let two_knobs = make_knobs("2");
        let two_op = TextOp::from_knobs(&two_knobs, Some(ProjectFormat::new(256, 256)), 1.0);
        let two_raster = render_text(&two_knobs, 256, 256);
        assert!(
            glyph_cell_inked(&two_raster, &two_op, 0, 4, 2),
            "'2' must descend on the right in the upper half"
        );
        assert!(
            !glyph_cell_inked(&two_raster, &two_op, 0, 0, 2),
            "'2' must not have a mirrored left stroke in the upper half"
        );
        let two_top_width = (0..5)
            .filter(|&col| glyph_cell_inked(&two_raster, &two_op, 0, col, 0))
            .count();
        let two_bottom_width = (0..5)
            .filter(|&col| glyph_cell_inked(&two_raster, &two_op, 0, col, 6))
            .count();
        assert!(
            two_bottom_width > two_top_width,
            "'2' must be upright with a wider bottom bar"
        );

        // '6': upper-left entry stroke and a closed lower loop.
        let six_knobs = make_knobs("6");
        let six_op = TextOp::from_knobs(&six_knobs, Some(ProjectFormat::new(256, 256)), 1.0);
        let six_raster = render_text(&six_knobs, 256, 256);
        assert!(
            glyph_cell_inked(&six_raster, &six_op, 0, 0, 2),
            "'6' must enter from the upper left"
        );
        assert!(
            !glyph_cell_inked(&six_raster, &six_op, 0, 4, 2),
            "'6' must not have a mirrored upper-right stroke"
        );
        let mut six_upper_left = 0usize;
        let mut six_upper_right = 0usize;
        for row in 1..=2 {
            for col in 0..=1 {
                if glyph_cell_inked(&six_raster, &six_op, 0, col, row) {
                    six_upper_left += 1;
                }
            }
            for col in 3..=4 {
                if glyph_cell_inked(&six_raster, &six_op, 0, col, row) {
                    six_upper_right += 1;
                }
            }
        }
        assert!(
            six_upper_left > six_upper_right,
            "'6' upper stem must lean left"
        );
        assert!(
            glyph_cell_inked(&six_raster, &six_op, 0, 0, 4)
                && glyph_cell_inked(&six_raster, &six_op, 0, 4, 4),
            "'6' lower loop must have both left and right sides"
        );
        let six_top_width = (0..5)
            .filter(|&col| glyph_cell_inked(&six_raster, &six_op, 0, col, 0))
            .count();
        let six_bottom_width = (0..5)
            .filter(|&col| glyph_cell_inked(&six_raster, &six_op, 0, col, 6))
            .count();
        assert!(
            six_bottom_width > six_top_width,
            "'6' must be upright with a wider bottom loop"
        );
    }

    #[test]
    fn tanova_size_24_fits_256x256_and_single_line_ignores_line_spacing() {
        let render_spacing = |line_spacing: f64| {
            let mut knobs = default_knobs();
            knobs.insert("text", KnobValue::Text("Tanova".into()));
            knobs.insert("font", KnobValue::Text("bitmap".into()));
            knobs.insert("size", KnobValue::Float(24.0));
            knobs.insert("shadow", KnobValue::Bool(false));
            knobs.insert("box_enabled", KnobValue::Bool(false));
            knobs.insert("line_spacing", KnobValue::Float(line_spacing));
            render_text(&knobs, 256, 256)
        };

        let tight = render_spacing(1.3);
        let (tight_count, min_x, min_y, max_x, max_y) =
            scan_ink(&tight).expect("Tanova must produce ink");
        let width = max_x - min_x + 1;
        let height = max_y - min_y + 1;
        assert!(
            (95..=145).contains(&width),
            "Tanova at size 24 must be roughly 120 px wide, got {width} px"
        );
        assert!(
            (20..=28).contains(&height),
            "Tanova at size 24 must be roughly 24 px tall, got {height} px"
        );

        let loose = render_spacing(4.0);
        let (loose_count, loose_min_x, loose_min_y, loose_max_x, loose_max_y) =
            scan_ink(&loose).expect("Tanova must produce ink at line_spacing 4.0");
        assert_eq!(
            height,
            loose_max_y - loose_min_y + 1,
            "single-line inked height must be identical at line_spacing 1.3 and 4.0"
        );
        assert_eq!(
            tight_count, loose_count,
            "single-line inked pixel count must be identical at line_spacing 1.3 and 4.0"
        );
        assert_eq!(
            (min_x, min_y, max_x, max_y),
            (loose_min_x, loose_min_y, loose_max_x, loose_max_y),
            "single-line inked bounds must not depend on line_spacing"
        );
    }

    #[test]
    fn multiline_and_frame_slate_fit_without_clipping() {
        let mut knobs = default_knobs();
        knobs.insert("text", KnobValue::Text("Frame 26\nShot 01".into()));
        knobs.insert("font", KnobValue::Text("bitmap".into()));
        knobs.insert("size", KnobValue::Float(20.0));
        knobs.insert("box_enabled", KnobValue::Bool(true));
        knobs.insert("shadow", KnobValue::Bool(true));
        knobs.insert("line_spacing", KnobValue::Float(1.3));
        let mut op = TextOp::from_knobs(&knobs, Some(ProjectFormat::new(256, 256)), 1.0);
        op.set_origin(256, 256);
        let raster = render_text(&knobs, 256, 256);

        let size = 20.0f64;
        let cell = size / 7.0;
        let line_step = size * 1.3;
        let block_height = size + line_step;
        let origin_x = 0.05 * 256.0;
        let origin_y = 0.05 * 256.0;
        let pad = op.box_padding as f64;
        let expected_block_width = (7.0 * 6.0 + 5.0) * cell;
        let expected_box = (
            origin_x - pad,
            origin_y - pad,
            origin_x + expected_block_width + pad,
            origin_y + block_height + pad,
        );
        let actual_box = op.box_bounds();
        assert!((actual_box.0 - expected_box.0).abs() < 1e-4);
        assert!((actual_box.1 - expected_box.1).abs() < 1e-4);
        assert!((actual_box.2 - expected_box.2).abs() < 1e-4);
        assert!((actual_box.3 - expected_box.3).abs() < 1e-4);
        assert!(
            actual_box.0 >= 0.0
                && actual_box.1 >= 0.0
                && actual_box.2 <= 256.0
                && actual_box.3 <= 256.0,
            "box {actual_box:?} must fit inside the 256x256 frame"
        );

        let mut text_pixels = Vec::new();
        for y in raster.bbox.min_y..raster.bbox.max_y {
            for x in raster.bbox.min_x..raster.bbox.max_x {
                let rgba = raster.sample_rgba(x, y);
                if rgba[0] > 0.5 && rgba[1] > 0.5 && rgba[2] > 0.5 {
                    text_pixels.push((f64::from(x) + 0.5, f64::from(y) + 0.5));
                }
            }
        }
        assert!(!text_pixels.is_empty(), "slate text must render ink");

        for &(px, py) in &text_pixels {
            assert!(
                px >= expected_box.0 && px < expected_box.2,
                "text pixel x={px} must stay inside the box"
            );
            assert!(
                py >= expected_box.1 && py < expected_box.3,
                "text pixel y={py} must stay inside the box"
            );
            let in_line = (0..2).any(|line_idx| {
                let line_top_y = origin_y + block_height - line_idx as f64 * line_step;
                py <= line_top_y && py >= line_top_y - size
            });
            assert!(
                in_line,
                "text pixel y={py} must lie inside one of the two line rows"
            );
            let min_block_x = origin_x;
            let max_block_x = origin_x + expected_block_width;
            assert!(
                px >= min_block_x && px < max_block_x,
                "text pixel x={px} must stay inside the text block"
            );
        }

        for line_idx in 0..2 {
            let line_top_y = origin_y + block_height - line_idx as f64 * line_step;
            for row in 0..7 {
                let row_top = line_top_y - row as f64 * cell;
                let row_bottom = row_top - cell;
                let has_ink = text_pixels
                    .iter()
                    .any(|&(_, py)| py <= row_top && py > row_bottom);
                assert!(
                    has_ink,
                    "line {line_idx} glyph row {row} must render without clipping"
                );
            }
        }

        let dirty = op.dirty_bounds();
        let shadow_dx = 1.0f64.max(size * 0.06);
        let shadow_dy = -shadow_dx;
        assert!(
            dirty.min_x <= expected_box.0.floor() as i32
                && dirty.min_y <= expected_box.1.floor() as i32
                && dirty.max_x >= expected_box.2.ceil() as i32
                && dirty.max_y >= expected_box.3.ceil() as i32,
            "dirty bounds must cover the full box"
        );
        assert!(
            dirty.max_x >= (origin_x + expected_block_width + shadow_dx).ceil() as i32
                && dirty.min_y <= (origin_y + shadow_dy).floor() as i32,
            "dirty bounds must cover the shadow-shifted text"
        );
    }

    fn has_intermediate_alpha(raster: &Raster2D) -> bool {
        for y in raster.bbox.min_y..raster.bbox.max_y {
            for x in raster.bbox.min_x..raster.bbox.max_x {
                let alpha = raster.sample_rgba(x, y)[3];
                if alpha > 0.002 && alpha < 0.998 {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn vector_font_is_smooth_upright_proportional_and_distinct_from_bitmap() {
        let (preset, path) = if let Some(path) = resolve_preset_font("sans") {
            ("sans", path)
        } else if let Some(path) = resolve_preset_font("mono") {
            ("mono", path)
        } else {
            return;
        };
        if load_font_cached(&path).is_err() {
            return;
        }

        let make_knobs = |size: f32, font: &str| {
            let mut knobs = default_knobs();
            knobs.insert("text", KnobValue::Text("F".into()));
            knobs.insert("font", KnobValue::Text(font.into()));
            knobs.insert("size", KnobValue::Float(f64::from(size)));
            knobs.insert("shadow", KnobValue::Bool(false));
            knobs.insert("box_enabled", KnobValue::Bool(false));
            knobs
        };

        let size_64 = make_knobs(64.0, preset);
        let raster_64 = render_text(&size_64, 256, 256);
        let (_, min_x, min_y, max_x, max_y) =
            scan_ink(&raster_64).expect("vector 'F' must produce ink");
        assert!(
            has_intermediate_alpha(&raster_64),
            "vector glyph must render smooth anti-aliased edge coverage"
        );

        let height = max_y - min_y + 1;
        let mid_y = (min_y + max_y) / 2;
        let top_band = max_y - height / 4;
        let mut left_ys = Vec::new();
        let mut right_ys = Vec::new();
        for y in min_y..=max_y {
            if raster_64.sample_rgba(min_x, y)[3] > 0.5 {
                left_ys.push(y);
            }
            if raster_64.sample_rgba(max_x, y)[3] > 0.5 {
                right_ys.push(y);
            }
        }
        assert!(
            left_ys.iter().any(|&y| y >= top_band)
                && left_ys
                    .iter()
                    .any(|&y| y > mid_y - height / 4 && y < mid_y + height / 4)
                && left_ys.iter().any(|&y| y <= min_y + height / 4),
            "vector 'F' left stem must span top, middle, and bottom"
        );
        assert!(
            !right_ys.is_empty(),
            "vector 'F' top bar must reach the right edge"
        );
        assert!(
            right_ys.iter().all(|&y| y >= top_band) && right_ys.iter().all(|&y| y > mid_y),
            "vector 'F' rightmost inked column must be in the top half"
        );
        let top_band_width = (top_band..=max_y)
            .map(|y| {
                (min_x..=max_x)
                    .filter(|&x| raster_64.sample_rgba(x, y)[3] > 0.5)
                    .count()
            })
            .max()
            .unwrap_or(0);
        let bottom_row_width = (min_x..=max_x)
            .filter(|&x| raster_64.sample_rgba(x, min_y)[3] > 0.5)
            .count();
        assert!(
            top_band_width > bottom_row_width + height as usize / 4,
            "vector 'F' top bar must be much wider than its bottom stem"
        );

        let raster_32 = render_text(&make_knobs(32.0, preset), 256, 256);
        let (_, min_x_32, min_y_32, max_x_32, max_y_32) =
            scan_ink(&raster_32).expect("vector 'F' at 32 px must produce ink");
        let width_64 = max_x - min_x + 1;
        let width_32 = max_x_32 - min_x_32 + 1;
        let height_32 = max_y_32 - min_y_32 + 1;
        let width_ratio = width_64 as f32 / width_32 as f32;
        let height_ratio = height as f32 / height_32 as f32;
        assert!(
            (1.6..=2.4).contains(&width_ratio) && (1.6..=2.4).contains(&height_ratio),
            "vector glyph must scale with size: width ratio {width_ratio}, height ratio {height_ratio}"
        );

        let raster_bitmap = render_text(&make_knobs(64.0, "bitmap"), 256, 256);
        let mut differs = false;
        for y in 0..256 {
            for x in 0..256 {
                let vector = raster_64.sample_rgba(x, y);
                let bitmap = raster_bitmap.sample_rgba(x, y);
                if vector
                    .iter()
                    .zip(bitmap.iter())
                    .any(|(a, b)| (a - b).abs() > 0.02)
                {
                    differs = true;
                    break;
                }
            }
            if differs {
                break;
            }
        }
        assert!(
            differs,
            "vector 'F' output must be distinct from the 5x7 bitmap glyph"
        );

        let mut explicit_knobs = make_knobs(64.0, "bitmap");
        explicit_knobs.insert(
            "font_file",
            KnobValue::Text(path.to_string_lossy().into_owned()),
        );
        let raster_explicit = render_text(&explicit_knobs, 256, 256);
        let mut explicit_differs_from_bitmap = false;
        for y in 0..256 {
            for x in 0..256 {
                if raster_explicit.sample_rgba(x, y) != raster_bitmap.sample_rgba(x, y) {
                    explicit_differs_from_bitmap = true;
                    break;
                }
            }
            if explicit_differs_from_bitmap {
                break;
            }
        }
        assert!(
            explicit_differs_from_bitmap,
            "explicit font_file must override the bitmap preset"
        );
    }

    #[test]
    fn invalid_font_file_is_invalid_knob_and_unknown_preset_falls_back() {
        let mut missing = default_knobs();
        missing.insert("text", KnobValue::Text("Font".into()));
        missing.insert(
            "font_file",
            KnobValue::Text("/definitely/missing/tanova-font-file.ttf".into()),
        );
        let ctx = EvalContext::new();
        match TextNode::from_knobs(missing).evaluate(&ctx, &[]) {
            Err(NodeError::InvalidKnob { knob, .. }) => assert_eq!(knob, "font_file"),
            other => panic!("missing font_file must be InvalidKnob, got {other:?}"),
        }

        let root = std::env::temp_dir().join(format!("tanova-font-bad-{}", std::process::id()));
        std::fs::create_dir_all(&root).expect("font fixture directory");
        let bad_path = root.join("broken.ttf");
        std::fs::write(&bad_path, b"this is not a font").expect("bad font fixture");
        let mut broken = default_knobs();
        broken.insert("text", KnobValue::Text("Font".into()));
        broken.insert(
            "font_file",
            KnobValue::Text(bad_path.to_string_lossy().into_owned()),
        );
        match TextNode::from_knobs(broken).evaluate(&ctx, &[]) {
            Err(NodeError::InvalidKnob { knob, .. }) => assert_eq!(knob, "font_file"),
            other => panic!("invalid font_file must be InvalidKnob, got {other:?}"),
        }
        std::fs::remove_dir_all(root).expect("font fixture cleanup");

        let mut unknown = default_knobs();
        unknown.insert("text", KnobValue::Text("Font".into()));
        unknown.insert("font", KnobValue::Text("not-a-real-preset".into()));
        unknown.insert("size", KnobValue::Float(32.0));
        unknown.insert("shadow", KnobValue::Bool(false));
        unknown.insert("box_enabled", KnobValue::Bool(false));
        let raster = render_text(&unknown, 256, 256);
        assert!(
            scan_ink(&raster).is_some(),
            "unknown preset must fall back cleanly and still render text"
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
