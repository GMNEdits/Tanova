//! RotoPaint data model, deterministic TCL-safe codec, and tile-aware brush
//! rasterizer (Milestone 58.1).
//!
//! Paint strokes are authored in logical pixels (Bottom-Left, +Y up) and
//! rasterized in premultiplied linear RGBA. Only tiles touched by active
//! strokes are allocated or rewritten; untouched upstream RGBA tiles keep
//! their `Arc<TileBuffer>` handles and non-RGBA AOV planes clone zero-copy.

use std::collections::HashMap;
use std::sync::Arc;

use tanova_kernel::{MemoryGovernor, MemoryPermit, NodeError};

use crate::coords::{BBox, TILE_PIXELS, TILE_SIZE, TileCoord, world_to_tile};
use crate::tile::{Channel, ChannelPlane, Raster2D, TILE_BYTES, TileBuffer};

/// Maximum number of dabs emitted for one stroke.
const MAX_DABS_PER_STROKE: usize = 20_000;

/// Paint stroke tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaintTool {
    /// Premultiplied source-over brush dab.
    #[default]
    Brush,
    /// Clone pixels from another location on the working canvas.
    Clone,
    /// Reveal pixels from `reveal_source` or the original background.
    Reveal,
    /// Erase toward transparent.
    Eraser,
}

impl PaintTool {
    /// Every paint tool in stable menu order.
    pub const ALL: [PaintTool; 4] = [
        PaintTool::Brush,
        PaintTool::Clone,
        PaintTool::Reveal,
        PaintTool::Eraser,
    ];

    /// Stable lowercase name used by knobs and the codec.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Brush => "brush",
            Self::Clone => "clone",
            Self::Reveal => "reveal",
            Self::Eraser => "eraser",
        }
    }

    /// Parses a tool name, returning `None` for unknown names.
    pub fn from_name(name: &str) -> Option<Self> {
        let lowered = name.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|tool| tool.as_str() == lowered)
    }
}

/// Paint lifetime authoring mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaintLifetimeMode {
    /// Stroke exists on a single frame.
    #[default]
    SingleFrame,
    /// Stroke exists on every frame.
    AllFrames,
    /// Stroke exists inside an inclusive frame range.
    FrameRange,
}

impl PaintLifetimeMode {
    /// Every lifetime mode in stable menu order.
    pub const ALL: [PaintLifetimeMode; 3] = [
        PaintLifetimeMode::SingleFrame,
        PaintLifetimeMode::AllFrames,
        PaintLifetimeMode::FrameRange,
    ];

    /// Stable lowercase name used by knobs and the codec.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SingleFrame => "single",
            Self::AllFrames => "all",
            Self::FrameRange => "range",
        }
    }

    /// Parses a lifetime mode name, returning `None` for unknown names.
    pub fn from_name(name: &str) -> Option<Self> {
        let lowered = name.trim().to_ascii_lowercase();
        Self::ALL.into_iter().find(|mode| mode.as_str() == lowered)
    }
}

/// Frame range on which a stroke is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrokeLifetime {
    /// Active only on the given frame.
    SingleFrame(i64),
    /// Active on every frame.
    AllFrames,
    /// Active on the inclusive range `start..=end`.
    FrameRange {
        /// First active frame.
        start: i64,
        /// Last active frame.
        end: i64,
    },
}

impl Default for StrokeLifetime {
    fn default() -> Self {
        Self::SingleFrame(1)
    }
}

impl StrokeLifetime {
    /// Returns `true` when the stroke is active on `frame`.
    ///
    /// Reversed ranges are normalized so `start` and `end` may be given in
    /// either order.
    pub fn is_active_at(self, frame: i64) -> bool {
        match self {
            Self::SingleFrame(active) => active == frame,
            Self::AllFrames => true,
            Self::FrameRange { start, end } => {
                let low = start.min(end);
                let high = start.max(end);
                frame >= low && frame <= high
            }
        }
    }
}

/// One paint stroke in logical pixel coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct PaintStroke {
    /// Stable stroke identifier.
    pub id: u64,
    /// Tool used to rasterize the stroke.
    pub tool: PaintTool,
    /// Visibility toggle; hidden strokes are skipped by rasterization.
    pub visible: bool,
    /// Frame lifetime of the stroke.
    pub lifetime: StrokeLifetime,
    /// Polyline control points in logical pixels.
    pub points: Vec<[f32; 2]>,
    /// Linear RGBA brush color (straight, un-premultiplied).
    pub color: [f32; 4],
    /// Brush diameter in logical pixels (clamped to `1.0..=512.0`).
    pub size: f32,
    /// Radial hardness (`0.0..=1.0`).
    pub hardness: f32,
    /// Stroke opacity (`0.0..=1.0`).
    pub opacity: f32,
    /// Dab spacing as a fraction of brush diameter (`0.05..=2.0`).
    pub spacing: f32,
    /// Clone source offset in logical pixels (`source = dest + offset`).
    pub clone_offset: [f32; 2],
}

impl Default for PaintStroke {
    fn default() -> Self {
        Self {
            id: 0,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::SingleFrame(1),
            points: Vec::new(),
            color: [1.0, 1.0, 1.0, 1.0],
            size: 24.0,
            hardness: 0.5,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        }
    }
}

/// A document of paint strokes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PaintDocument {
    /// Ordered strokes in paint order (later strokes composite on top).
    pub strokes: Vec<PaintStroke>,
}

impl PaintDocument {
    /// Returns a fresh stroke identifier greater than every existing stroke id.
    pub fn next_stroke_id(&self) -> u64 {
        self.strokes
            .iter()
            .map(|stroke| stroke.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
    }

    /// Iterates visible, non-empty strokes active on `frame`.
    pub fn active_strokes_at(&self, frame: i64) -> impl Iterator<Item = &PaintStroke> {
        self.strokes.iter().filter(move |stroke| {
            stroke.visible && !stroke.points.is_empty() && stroke.lifetime.is_active_at(frame)
        })
    }

    /// Returns `true` when an active visible clone stroke exists on `frame`.
    pub fn has_active_clone_at(&self, frame: i64) -> bool {
        self.active_strokes_at(frame)
            .any(|stroke| stroke.tool == PaintTool::Clone)
    }

    /// Encodes the document to a deterministic pure-ASCII string with zero
    /// whitespace, braces, quotes, or newlines so it is safe inside TCL knob
    /// text and `.nk`/`.tnv` files.
    ///
    /// Empty documents encode as `""`. Non-empty documents use:
    /// `p1|<stroke>;<stroke>...` where each stroke is
    /// `id:tool:visible:lifetime:r,g,b,a:size:hardness:opacity:spacing:ox,oy:points`
    /// and points are `x,y/x,y/...`.
    pub fn encode(&self) -> String {
        if self.strokes.is_empty() {
            return String::new();
        }
        let mut out = String::from("p1|");
        for (index, stroke) in self.strokes.iter().enumerate() {
            if index > 0 {
                out.push(';');
            }
            out.push_str(&stroke.id.to_string());
            out.push(':');
            out.push_str(tool_code(stroke.tool));
            out.push(':');
            out.push(if stroke.visible { '1' } else { '0' });
            out.push(':');
            out.push_str(&encode_lifetime(stroke.lifetime));
            out.push(':');
            push_color(&mut out, stroke.color);
            out.push(':');
            out.push_str(&format_float(stroke.size));
            out.push(':');
            out.push_str(&format_float(stroke.hardness));
            out.push(':');
            out.push_str(&format_float(stroke.opacity));
            out.push(':');
            out.push_str(&format_float(stroke.spacing));
            out.push(':');
            push_point(&mut out, stroke.clone_offset);
            out.push(':');
            for (pi, point) in stroke.points.iter().enumerate() {
                if pi > 0 {
                    out.push('/');
                }
                push_point(&mut out, *point);
            }
        }
        out
    }

    /// Decodes a document from [`Self::encode`].
    ///
    /// Empty, unrecognized, or malformed segments are skipped safely without
    /// panicking, and non-finite values are sanitized.
    pub fn decode(input: &str) -> Self {
        let trimmed = input.trim();
        let Some(body) = trimmed.strip_prefix("p1|") else {
            return Self::default();
        };
        let mut strokes = Vec::new();
        for stroke_part in body.split(';') {
            if stroke_part.is_empty() {
                continue;
            }
            let fields: Vec<&str> = stroke_part.split(':').collect();
            if fields.len() != 11 {
                continue;
            }
            let Ok(id) = fields[0].parse::<u64>() else {
                continue;
            };
            let Some(tool) = decode_tool(fields[1]) else {
                continue;
            };
            let visible = match fields[2] {
                "0" => false,
                "1" | "true" => true,
                _ => continue,
            };
            let Some(lifetime) = decode_lifetime(fields[3]) else {
                continue;
            };
            let Some(color) = parse_color(fields[4]) else {
                continue;
            };
            let size = parse_clamped(fields[5], 24.0, 1.0, 512.0);
            let hardness = parse_clamped(fields[6], 0.5, 0.0, 1.0);
            let opacity = parse_clamped(fields[7], 1.0, 0.0, 1.0);
            let spacing = parse_clamped(fields[8], 0.25, 0.05, 2.0);
            let clone_offset = parse_point(fields[9]).unwrap_or([0.0, 0.0]);
            let mut points = Vec::new();
            if !fields[10].is_empty() {
                for point_part in fields[10].split('/') {
                    if let Some(point) = parse_point(point_part) {
                        points.push(point);
                    }
                }
            }
            strokes.push(PaintStroke {
                id,
                tool,
                visible,
                lifetime,
                points,
                color,
                size,
                hardness,
                opacity,
                spacing,
                clone_offset,
            });
        }
        Self { strokes }
    }
}

fn tool_code(tool: PaintTool) -> &'static str {
    match tool {
        PaintTool::Brush => "b",
        PaintTool::Clone => "c",
        PaintTool::Reveal => "r",
        PaintTool::Eraser => "e",
    }
}

fn decode_tool(code: &str) -> Option<PaintTool> {
    match code {
        "b" => Some(PaintTool::Brush),
        "c" => Some(PaintTool::Clone),
        "r" => Some(PaintTool::Reveal),
        "e" => Some(PaintTool::Eraser),
        _ => None,
    }
}

fn encode_lifetime(lifetime: StrokeLifetime) -> String {
    match lifetime {
        StrokeLifetime::SingleFrame(frame) => format!("s{frame}"),
        StrokeLifetime::AllFrames => "a".to_string(),
        StrokeLifetime::FrameRange { start, end } => format!("r{start},{end}"),
    }
}

fn decode_lifetime(input: &str) -> Option<StrokeLifetime> {
    if input == "a" {
        return Some(StrokeLifetime::AllFrames);
    }
    if let Some(rest) = input.strip_prefix('s') {
        return rest.parse::<i64>().ok().map(StrokeLifetime::SingleFrame);
    }
    if let Some(rest) = input.strip_prefix('r') {
        let (start, end) = rest.split_once(',')?;
        return Some(StrokeLifetime::FrameRange {
            start: start.parse::<i64>().ok()?,
            end: end.parse::<i64>().ok()?,
        });
    }
    None
}

fn format_float(value: f32) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "0".to_string()
    }
}

fn push_point(out: &mut String, point: [f32; 2]) {
    out.push_str(&format_float(point[0]));
    out.push(',');
    out.push_str(&format_float(point[1]));
}

fn push_color(out: &mut String, color: [f32; 4]) {
    for (index, channel) in color.into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&format_float(channel));
    }
}

fn parse_finite(input: &str) -> Option<f32> {
    let value = input.parse::<f32>().ok()?;
    value.is_finite().then_some(value)
}

fn parse_clamped(input: &str, default: f32, min: f32, max: f32) -> f32 {
    match parse_finite(input) {
        Some(value) => value.clamp(min, max),
        None => default,
    }
}

fn parse_color(input: &str) -> Option<[f32; 4]> {
    let parts: Vec<&str> = input.split(',').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut color = [0.0f32; 4];
    for (slot, part) in color.iter_mut().zip(parts) {
        *slot = parse_finite(part).unwrap_or(0.0);
    }
    Some(color)
}

fn parse_point(input: &str) -> Option<[f32; 2]> {
    let (x, y) = input.split_once(',')?;
    Some([parse_finite(x)?, parse_finite(y)?])
}

struct StrokeMask {
    values: Vec<f32>,
    _permit: Option<MemoryPermit>,
}

fn reserve_governor(
    governor: Option<&MemoryGovernor>,
    bytes: usize,
) -> Result<Option<MemoryPermit>, NodeError> {
    match governor {
        Some(governor) => Ok(Some(governor.request_permit(bytes)?)),
        None => Ok(None),
    }
}

struct WorkingTile {
    channels: [Vec<f32>; 4],
    _permit: Option<MemoryPermit>,
}

fn read_working_pixel(
    working: &HashMap<TileCoord, WorkingTile>,
    base: &Raster2D,
    x: i32,
    y: i32,
) -> Result<[f32; 4], NodeError> {
    let (tile, lx, ly) = world_to_tile(x, y);
    if let Some(working_tile) = working.get(&tile) {
        let index = ly as usize * TILE_SIZE as usize + lx as usize;
        return Ok([
            working_tile.channels[0][index],
            working_tile.channels[1][index],
            working_tile.channels[2][index],
            working_tile.channels[3][index],
        ]);
    }
    base.try_sample_rgba(x, y)
}

fn try_sample_rgba_bilinear(
    working: &HashMap<TileCoord, WorkingTile>,
    base: &Raster2D,
    x: f32,
    y: f32,
) -> Result<[f32; 4], NodeError> {
    if !x.is_finite() || !y.is_finite() {
        return Ok([0.0; 4]);
    }
    let x0f = x.floor();
    let y0f = y.floor();
    if !x0f.is_finite() || !y0f.is_finite() {
        return Ok([0.0; 4]);
    }
    let fx = x - x0f;
    let fy = y - y0f;
    let limit = 1_000_000_000.0f32;
    let x0 = x0f.clamp(-limit, limit) as i32;
    let y0 = y0f.clamp(-limit, limit) as i32;
    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    let c00 = read_working_pixel(working, base, x0, y0)?;
    let c10 = read_working_pixel(working, base, x1, y0)?;
    let c01 = read_working_pixel(working, base, x0, y1)?;
    let c11 = read_working_pixel(working, base, x1, y1)?;
    let mut out = [0.0f32; 4];
    for channel in 0..4 {
        let top = c00[channel] * (1.0 - fx) + c10[channel] * fx;
        let bottom = c01[channel] * (1.0 - fx) + c11[channel] * fx;
        out[channel] = top * (1.0 - fy) + bottom * fy;
    }
    Ok(out)
}

fn sanitize_float(value: f32, default: f32) -> f32 {
    if value.is_finite() { value } else { default }
}

fn floor_i32(value: f32) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    value.floor().clamp(-1_000_000_000.0, 1_000_000_000.0) as i32
}

fn ceil_i32(value: f32) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    value.ceil().clamp(-1_000_000_000.0, 1_000_000_000.0) as i32
}

fn push_dabs(points: &[[f32; 2]], spacing: f32, dabs: &mut Vec<[f32; 2]>) {
    let Some(&first) = points.first() else {
        return;
    };
    dabs.push(first);
    if points.len() < 2 {
        return;
    }
    let mut carry = 0.0f32;
    'segments: for segment in points.windows(2) {
        let start = segment[0];
        let end = segment[1];
        let dx = end[0] - start[0];
        let dy = end[1] - start[1];
        let length = (dx * dx + dy * dy).sqrt();
        if !length.is_finite() || length <= 1e-6 {
            continue;
        }
        let dir = [dx / length, dy / length];
        let mut next_distance = spacing - carry;
        while next_distance <= length {
            if dabs.len() >= MAX_DABS_PER_STROKE {
                break 'segments;
            }
            let distance = next_distance.clamp(0.0, length);
            dabs.push([start[0] + dir[0] * distance, start[1] + dir[1] * distance]);
            next_distance += spacing;
        }
        carry = (length - (next_distance - spacing)).max(0.0);
    }
}

fn stamp_dab(
    masks: &mut HashMap<TileCoord, StrokeMask>,
    cx: f32,
    cy: f32,
    radius: f32,
    inner: f32,
    clip: BBox,
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    if !radius.is_finite() || radius <= 0.0 {
        return Ok(());
    }
    let radius_sq = radius * radius;
    let inner_sq = inner * inner;
    let dab_bbox = BBox::new(
        floor_i32(cx - radius),
        floor_i32(cy - radius),
        ceil_i32(cx + radius).saturating_add(1),
        ceil_i32(cy + radius).saturating_add(1),
    )
    .intersection(&clip);
    if dab_bbox.is_empty() {
        return Ok(());
    }
    let side = TILE_SIZE as usize;
    for tile in dab_bbox.tile_coords() {
        let tile_bounds = tile.to_bbox();
        let region = dab_bbox.intersection(&tile_bounds);
        if region.is_empty() {
            continue;
        }
        let mask = match masks.entry(tile) {
            std::collections::hash_map::Entry::Occupied(entry) => &mut entry.into_mut().values,
            std::collections::hash_map::Entry::Vacant(entry) => {
                let permit = reserve_governor(governor, TILE_BYTES)?;
                &mut entry
                    .insert(StrokeMask {
                        values: vec![0.0f32; TILE_PIXELS],
                        _permit: permit,
                    })
                    .values
            }
        };
        for wy in region.min_y..region.max_y {
            let dy = wy as f32 - cy;
            let row = (wy - tile_bounds.min_y) as usize * side;
            for wx in region.min_x..region.max_x {
                let dx = wx as f32 - cx;
                let d2 = dx * dx + dy * dy;
                if d2 >= radius_sq {
                    continue;
                }
                let weight = if d2 <= inner_sq {
                    1.0
                } else {
                    let distance = d2.sqrt();
                    let t = ((radius - distance) / (radius - inner).max(1e-6)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };
                if weight <= 0.0 {
                    continue;
                }
                let lx = (wx - tile_bounds.min_x) as usize;
                let index = row + lx;
                if let Some(slot) = mask.get_mut(index)
                    && weight > *slot
                {
                    *slot = weight;
                }
            }
        }
    }
    Ok(())
}

/// Rasterizes `doc` at `frame` over `base` and returns the painted raster.
///
/// `proxy_scale` is clamped to `0.0625..=1.0`. Points, clone offsets, and
/// brush diameter (minimum 1.0 pixel) scale by the proxy factor. `mix` blends
/// the painted result with the untouched base. `reveal_source` is used by
/// Reveal strokes and falls back to `base` when `None`.
pub fn rasterize_paint_document(
    base: &Raster2D,
    reveal_source: Option<&Raster2D>,
    doc: &PaintDocument,
    frame: i64,
    proxy_scale: f32,
    mix: f32,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    let mix = if mix.is_nan() || mix.is_sign_negative() {
        0.0
    } else if mix.is_finite() {
        mix.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if mix <= 0.0 {
        return Ok(base.clone());
    }
    let active: Vec<&PaintStroke> = doc.active_strokes_at(frame).collect();
    if active.is_empty() {
        return Ok(base.clone());
    }
    let proxy = if proxy_scale.is_finite() {
        proxy_scale.clamp(0.0625, 1.0)
    } else {
        1.0
    };
    if base.bbox.is_empty() {
        return Ok(base.clone());
    }

    let mut working: HashMap<TileCoord, WorkingTile> = HashMap::new();
    for stroke in active {
        let opacity = sanitize_float(stroke.opacity, 1.0).clamp(0.0, 1.0);
        if opacity <= 0.0 {
            continue;
        }
        let color = stroke.color.map(|value| sanitize_float(value, 0.0));
        let clone_offset = [
            sanitize_float(stroke.clone_offset[0], 0.0) * proxy,
            sanitize_float(stroke.clone_offset[1], 0.0) * proxy,
        ];
        if !clone_offset[0].is_finite() || !clone_offset[1].is_finite() {
            continue;
        }
        let size = sanitize_float(stroke.size, 24.0).clamp(1.0, 512.0);
        let diameter = (size * proxy).max(1.0);
        let radius = diameter * 0.5;
        let hardness = sanitize_float(stroke.hardness, 0.5).clamp(0.0, 1.0);
        let inner = radius * hardness;
        let spacing = sanitize_float(stroke.spacing, 0.25).clamp(0.05, 2.0);
        let spacing_distance = (diameter * spacing).max(0.5);

        let mut points: Vec<[f32; 2]> = Vec::with_capacity(stroke.points.len());
        for point in &stroke.points {
            if !point[0].is_finite() || !point[1].is_finite() {
                continue;
            }
            let scaled = [point[0] * proxy, point[1] * proxy];
            if scaled[0].is_finite() && scaled[1].is_finite() {
                points.push(scaled);
            }
        }
        if points.is_empty() {
            continue;
        }

        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for point in &points {
            min_x = min_x.min(point[0]);
            min_y = min_y.min(point[1]);
            max_x = max_x.max(point[0]);
            max_y = max_y.max(point[1]);
        }
        let stroke_bounds = BBox::new(
            floor_i32(min_x - radius),
            floor_i32(min_y - radius),
            ceil_i32(max_x + radius).saturating_add(1),
            ceil_i32(max_y + radius).saturating_add(1),
        )
        .intersection(&base.bbox);
        if stroke_bounds.is_empty() {
            continue;
        }

        let mut dabs = Vec::new();
        push_dabs(&points, spacing_distance, &mut dabs);
        if dabs.is_empty() {
            continue;
        }

        let mut masks: HashMap<TileCoord, StrokeMask> = HashMap::new();
        for [cx, cy] in dabs {
            stamp_dab(&mut masks, cx, cy, radius, inner, stroke_bounds, governor)?;
        }
        if masks.is_empty() {
            continue;
        }

        let mut updates: HashMap<TileCoord, WorkingTile> = HashMap::new();
        let side = TILE_SIZE as usize;
        for (&tile, mask) in &masks {
            if !mask.values.iter().any(|weight| *weight > 0.0) {
                continue;
            }
            let tile_bounds = tile.to_bbox();
            let pre_tile = working.get(&tile);
            let working_permit = reserve_governor(governor, 4 * TILE_BYTES)?;
            let mut out_channels: [Vec<f32>; 4] =
                std::array::from_fn(|_| vec![0.0f32; TILE_PIXELS]);
            for ly in 0..TILE_SIZE {
                let wy = tile_bounds.min_y.saturating_add(ly as i32);
                for lx in 0..TILE_SIZE {
                    let wx = tile_bounds.min_x.saturating_add(lx as i32);
                    let index = ly as usize * side + lx as usize;
                    let dst = match pre_tile {
                        Some(pre) => [
                            pre.channels[0][index],
                            pre.channels[1][index],
                            pre.channels[2][index],
                            pre.channels[3][index],
                        ],
                        None => base.try_sample_rgba(wx, wy)?,
                    };
                    let mask_value = mask.values.get(index).copied().unwrap_or(0.0);
                    let weight = (mask_value * opacity).clamp(0.0, 1.0);
                    let out = if weight <= 0.0 {
                        dst
                    } else {
                        match stroke.tool {
                            PaintTool::Brush => {
                                let src_alpha = weight * color[3].clamp(0.0, 1.0);
                                let keep = 1.0 - src_alpha;
                                [
                                    color[0] * src_alpha + dst[0] * keep,
                                    color[1] * src_alpha + dst[1] * keep,
                                    color[2] * src_alpha + dst[2] * keep,
                                    src_alpha + dst[3] * keep,
                                ]
                            }
                            PaintTool::Clone => {
                                let sample = try_sample_rgba_bilinear(
                                    &working,
                                    base,
                                    wx as f32 + clone_offset[0],
                                    wy as f32 + clone_offset[1],
                                )?;
                                let keep = 1.0 - weight;
                                [
                                    dst[0] * keep + sample[0] * weight,
                                    dst[1] * keep + sample[1] * weight,
                                    dst[2] * keep + sample[2] * weight,
                                    dst[3] * keep + sample[3] * weight,
                                ]
                            }
                            PaintTool::Reveal => {
                                let source = reveal_source.unwrap_or(base);
                                let sample = source.try_sample_rgba(wx, wy)?;
                                let keep = 1.0 - weight;
                                [
                                    dst[0] * keep + sample[0] * weight,
                                    dst[1] * keep + sample[1] * weight,
                                    dst[2] * keep + sample[2] * weight,
                                    dst[3] * keep + sample[3] * weight,
                                ]
                            }
                            PaintTool::Eraser => {
                                let keep = 1.0 - weight;
                                [dst[0] * keep, dst[1] * keep, dst[2] * keep, dst[3] * keep]
                            }
                        }
                    };
                    for channel in 0..4 {
                        out_channels[channel][index] = out[channel];
                    }
                }
            }
            updates.insert(
                tile,
                WorkingTile {
                    channels: out_channels,
                    _permit: working_permit,
                },
            );
        }
        for (tile, update) in updates {
            working.insert(tile, update);
        }
    }

    if working.is_empty() {
        return Ok(base.clone());
    }

    let mut output = base.clone();
    if base.channel(&Channel::RgbaAlpha).is_none() {
        let mut alpha = ChannelPlane::new();
        for tile in base.bbox.tile_coords() {
            if !working.contains_key(&tile) {
                alpha.insert(tile, Arc::new(TileBuffer::new_uniform(1.0)));
            }
        }
        output.insert_channel(Channel::RgbaAlpha, alpha);
    }

    let rgba_channels = [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ];
    let side = TILE_SIZE as usize;
    for (tile, working_tile) in working {
        let WorkingTile {
            mut channels,
            _permit: working_permit,
        } = working_tile;
        let tile_bounds = tile.to_bbox();
        for ly in 0..TILE_SIZE {
            let wy = tile_bounds.min_y.saturating_add(ly as i32);
            for lx in 0..TILE_SIZE {
                let wx = tile_bounds.min_x.saturating_add(lx as i32);
                let index = ly as usize * side + lx as usize;
                let mut pixel = [
                    channels[0][index],
                    channels[1][index],
                    channels[2][index],
                    channels[3][index],
                ];
                if mix < 1.0 {
                    let original = base.try_sample_rgba(wx, wy)?;
                    let mix_f64 = f64::from(mix);
                    for channel in 0..4 {
                        let blended = f64::from(original[channel])
                            + (f64::from(pixel[channel]) - f64::from(original[channel])) * mix_f64;
                        pixel[channel] =
                            blended.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
                    }
                }
                for channel in 0..4 {
                    channels[channel][index] = pixel[channel];
                }
            }
        }
        drop(working_permit);
        for (channel, data) in rgba_channels.iter().cloned().zip(channels) {
            let buffer = TileBuffer::from_vec_or_uniform(data, governor)?;
            output
                .channels
                .entry(channel)
                .or_default()
                .insert(tile, Arc::new(buffer));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::Format;
    use crate::tile::GpuResidentRgba;

    fn base_raster(width: u32, height: u32, rgba: [f32; 4]) -> Raster2D {
        let format = Format::new("paint-base", width, height, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, Default::default());
        for (channel, value) in [
            (Channel::RgbaRed, rgba[0]),
            (Channel::RgbaGreen, rgba[1]),
            (Channel::RgbaBlue, rgba[2]),
            (Channel::RgbaAlpha, rgba[3]),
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
    fn codec_round_trips_all_tools_lifetimes_and_fields_and_is_tcl_safe() {
        let doc = PaintDocument {
            strokes: vec![
                PaintStroke {
                    id: 7,
                    tool: PaintTool::Brush,
                    visible: true,
                    lifetime: StrokeLifetime::SingleFrame(5),
                    points: vec![[1.5, 2.25], [3.0, 4.75]],
                    color: [0.1, 0.2, 0.3, 0.4],
                    size: 33.5,
                    hardness: 0.75,
                    opacity: 0.6,
                    spacing: 0.125,
                    clone_offset: [0.0, 0.0],
                },
                PaintStroke {
                    id: 8,
                    tool: PaintTool::Clone,
                    visible: false,
                    lifetime: StrokeLifetime::AllFrames,
                    points: vec![[10.0, 20.0]],
                    color: [0.0; 4],
                    size: 1.0,
                    hardness: 0.0,
                    opacity: 1.0,
                    spacing: 2.0,
                    clone_offset: [-5.5, 7.25],
                },
                PaintStroke {
                    id: 9,
                    tool: PaintTool::Reveal,
                    visible: true,
                    lifetime: StrokeLifetime::FrameRange { start: 12, end: 3 },
                    points: vec![[-2.0, 8.0], [9.0, -1.0]],
                    color: [1.0, 1.0, 1.0, 1.0],
                    size: 512.0,
                    hardness: 1.0,
                    opacity: 0.5,
                    spacing: 0.5,
                    clone_offset: [0.0, 0.0],
                },
                PaintStroke {
                    id: 10,
                    tool: PaintTool::Eraser,
                    visible: true,
                    lifetime: StrokeLifetime::SingleFrame(-4),
                    points: Vec::new(),
                    color: [0.0, 0.0, 0.0, 0.0],
                    size: 24.0,
                    hardness: 0.5,
                    opacity: 1.0,
                    spacing: 0.25,
                    clone_offset: [0.0, 0.0],
                },
            ],
        };
        let encoded = doc.encode();
        assert!(!encoded.contains(char::is_whitespace));
        for forbidden in ['{', '}', '"', '\n'] {
            assert!(!encoded.contains(forbidden));
        }
        let decoded = PaintDocument::decode(&encoded);
        assert_eq!(decoded, doc);
        assert_eq!(decoded.encode(), encoded);

        assert_eq!(PaintDocument::decode(""), PaintDocument::default());
        assert_eq!(PaintDocument::decode("garbage"), PaintDocument::default());
        assert_eq!(PaintDocument::default().encode(), "");
        assert_eq!(
            PaintDocument::decode("p1|bad;1:b:1:s5:1,1,1,1:24:0.5:1:0.25:0,0:1,1"),
            PaintDocument {
                strokes: vec![PaintStroke {
                    id: 1,
                    tool: PaintTool::Brush,
                    visible: true,
                    lifetime: StrokeLifetime::SingleFrame(5),
                    points: vec![[1.0, 1.0]],
                    color: [1.0; 4],
                    size: 24.0,
                    hardness: 0.5,
                    opacity: 1.0,
                    spacing: 0.25,
                    clone_offset: [0.0, 0.0],
                }],
            }
        );
    }

    #[test]
    fn codec_sanitizes_non_finite_values() {
        let stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::SingleFrame(1),
            points: vec![[f32::NAN, 2.0], [3.0, f32::INFINITY]],
            color: [f32::NAN, f32::INFINITY, 0.5, f32::NEG_INFINITY],
            size: f32::NAN,
            hardness: f32::INFINITY,
            opacity: f32::NAN,
            spacing: f32::NEG_INFINITY,
            clone_offset: [f32::NAN, f32::INFINITY],
        };
        let doc = PaintDocument {
            strokes: vec![stroke],
        };
        let encoded = doc.encode();
        assert!(!encoded.contains(char::is_whitespace));
        let decoded = PaintDocument::decode(&encoded);
        assert_eq!(decoded.strokes.len(), 1);
        let decoded_stroke = &decoded.strokes[0];
        assert_eq!(decoded_stroke.points, vec![[0.0, 2.0], [3.0, 0.0]]);
        assert_eq!(decoded_stroke.color, [0.0, 0.0, 0.5, 0.0]);
        assert_eq!(decoded_stroke.size, 1.0);
        assert_eq!(decoded_stroke.hardness, 0.0);
        assert_eq!(decoded_stroke.opacity, 0.0);
        assert_eq!(decoded_stroke.spacing, 0.05);
        assert_eq!(decoded_stroke.clone_offset, [0.0, 0.0]);
        let malformed = PaintDocument::decode(
            "p1|1:b:1:s1:NaN,inf,0.5,-inf:NaN:inf:nan:-inf:nan,inf:1,2/3,bad/4,5",
        );
        assert_eq!(malformed.strokes.len(), 1);
        assert_eq!(malformed.strokes[0].points, vec![[1.0, 2.0], [4.0, 5.0]]);
        assert_eq!(malformed.strokes[0].size, 24.0);
    }

    #[test]
    fn tool_and_lifetime_names_and_next_id_and_active_filters() {
        assert_eq!(PaintTool::default(), PaintTool::Brush);
        for tool in PaintTool::ALL {
            assert_eq!(PaintTool::from_name(tool.as_str()), Some(tool));
        }
        assert_eq!(PaintTool::from_name("unknown"), None);
        assert_eq!(PaintLifetimeMode::default(), PaintLifetimeMode::SingleFrame);
        for mode in PaintLifetimeMode::ALL {
            assert_eq!(PaintLifetimeMode::from_name(mode.as_str()), Some(mode));
        }
        assert_eq!(PaintLifetimeMode::from_name("unknown"), None);

        assert!(StrokeLifetime::SingleFrame(5).is_active_at(5));
        assert!(!StrokeLifetime::SingleFrame(5).is_active_at(4));
        assert!(StrokeLifetime::AllFrames.is_active_at(-100));
        assert!(StrokeLifetime::FrameRange { start: 7, end: 3 }.is_active_at(3));
        assert!(StrokeLifetime::FrameRange { start: 7, end: 3 }.is_active_at(5));
        assert!(StrokeLifetime::FrameRange { start: 7, end: 3 }.is_active_at(7));
        assert!(!StrokeLifetime::FrameRange { start: 7, end: 3 }.is_active_at(2));
        assert!(!StrokeLifetime::FrameRange { start: 7, end: 3 }.is_active_at(8));

        let doc = PaintDocument {
            strokes: vec![
                PaintStroke {
                    id: 3,
                    lifetime: StrokeLifetime::SingleFrame(5),
                    points: vec![[1.0, 1.0]],
                    ..PaintStroke::default()
                },
                PaintStroke {
                    id: 9,
                    visible: false,
                    lifetime: StrokeLifetime::AllFrames,
                    points: vec![[1.0, 1.0]],
                    ..PaintStroke::default()
                },
                PaintStroke {
                    id: 2,
                    lifetime: StrokeLifetime::AllFrames,
                    points: Vec::new(),
                    ..PaintStroke::default()
                },
                PaintStroke {
                    id: 5,
                    tool: PaintTool::Clone,
                    lifetime: StrokeLifetime::SingleFrame(5),
                    points: vec![[1.0, 1.0]],
                    ..PaintStroke::default()
                },
            ],
        };
        assert_eq!(doc.next_stroke_id(), 10);
        let active: Vec<u64> = doc.active_strokes_at(5).map(|stroke| stroke.id).collect();
        assert_eq!(active, vec![3, 5]);
        assert!(doc.has_active_clone_at(5));
        assert!(!doc.has_active_clone_at(4));
    }

    #[test]
    fn brush_core_falloff_and_uniform_overlap_keep_tiles_untouched() {
        let base = base_raster(512, 256, [0.0, 0.0, 0.0, 0.0]);
        let mut stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[64.0, 64.0]],
            color: [1.0, 0.5, 0.25, 1.0],
            size: 16.0,
            hardness: 0.5,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
            visible: true,
        };
        let doc = PaintDocument {
            strokes: vec![stroke.clone()],
        };
        let out =
            rasterize_paint_document(&base, None, &doc, 1, 1.0, 1.0, None).expect("brush raster");
        assert_eq!(out.sample_rgba(64, 64), [1.0, 0.5, 0.25, 1.0]);
        let core = out.sample_rgba(68, 64);
        assert_eq!(core, [1.0, 0.5, 0.25, 1.0]);
        let edge = out.sample_rgba(70, 64);
        assert!(edge[0] > 0.0 && edge[0] < 1.0, "outside core: {edge:?}");
        let outside = out.sample_rgba(80, 64);
        assert_eq!(outside, [0.0; 4]);

        let tile0 = TileCoord::new(0, 0);
        let tile1 = TileCoord::new(1, 0);
        let base_red = base
            .channel(&Channel::RgbaRed)
            .and_then(|plane| plane.get(&tile1))
            .expect("base tile1");
        let out_red = out
            .channel(&Channel::RgbaRed)
            .and_then(|plane| plane.get(&tile1))
            .expect("out tile1");
        assert!(
            Arc::ptr_eq(base_red, out_red),
            "untouched tile must be shared"
        );
        assert_eq!(
            base.channel(&Channel::RgbaRed)
                .and_then(|plane| plane.get(&tile1))
                .expect("base tile")
                .dense_bytes(),
            out.channel(&Channel::RgbaRed)
                .and_then(|plane| plane.get(&tile1))
                .expect("out tile")
                .dense_bytes()
        );
        let depth = Arc::new(TileBuffer::new_uniform(42.0));
        let mut with_depth = base.clone();
        let mut depth_plane = ChannelPlane::new();
        depth_plane.insert(tile0, Arc::clone(&depth));
        with_depth.insert_channel(Channel::DepthZ, depth_plane);
        let out_depth = rasterize_paint_document(&with_depth, None, &doc, 1, 1.0, 1.0, None)
            .expect("brush with depth");
        assert!(Arc::ptr_eq(
            &depth,
            out_depth
                .channel(&Channel::DepthZ)
                .and_then(|plane| plane.get(&tile0))
                .expect("depth tile")
        ));

        stroke.points = vec![[16.0, 100.0], [160.0, 100.0]];
        stroke.size = 8.0;
        stroke.hardness = 1.0;
        stroke.opacity = 0.5;
        stroke.spacing = 0.25;
        let line_doc = PaintDocument {
            strokes: vec![stroke],
        };
        let line = rasterize_paint_document(&base, None, &line_doc, 1, 1.0, 1.0, None)
            .expect("line raster");
        for x in 20..=156 {
            let pixel = line.sample_rgba(x, 100);
            assert!(
                (pixel[0] - 0.5).abs() < 1e-5,
                "overlap must not darken at x={x}: {pixel:?}"
            );
        }
    }

    #[test]
    fn clone_copies_feature_with_fractional_offset_and_never_self_smears() {
        let mut base = base_raster(64, 64, [0.0, 0.0, 0.0, 1.0]);
        for (channel, value) in [
            (Channel::RgbaRed, 1.0),
            (Channel::RgbaGreen, 0.25),
            (Channel::RgbaBlue, 0.5),
            (Channel::RgbaAlpha, 1.0),
        ] {
            base.set_pixel(channel, 10, 10, value, None)
                .expect("feature pixel");
        }
        let stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Clone,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[30.0, 30.0]],
            color: [0.0; 4],
            size: 6.0,
            hardness: 1.0,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [-20.0, -20.0],
        };
        let doc = PaintDocument {
            strokes: vec![stroke.clone()],
        };
        let out =
            rasterize_paint_document(&base, None, &doc, 1, 1.0, 1.0, None).expect("clone raster");
        assert_eq!(out.sample_rgba(30, 30), [1.0, 0.25, 0.5, 1.0]);
        assert_eq!(out.sample_rgba(10, 10), [1.0, 0.25, 0.5, 1.0]);

        let mut fractional = base.clone();
        fractional
            .set_pixel(Channel::RgbaRed, 10, 10, 0.0, None)
            .expect("dark pixel");
        fractional
            .set_pixel(Channel::RgbaGreen, 10, 10, 0.0, None)
            .expect("dark pixel");
        fractional
            .set_pixel(Channel::RgbaBlue, 10, 10, 0.0, None)
            .expect("dark pixel");
        fractional
            .set_pixel(Channel::RgbaRed, 11, 10, 1.0, None)
            .expect("bright pixel");
        fractional
            .set_pixel(Channel::RgbaAlpha, 11, 10, 1.0, None)
            .expect("bright alpha");
        let mut frac_stroke = stroke.clone();
        frac_stroke.points = vec![[31.0, 30.0]];
        frac_stroke.clone_offset = [-20.5, -20.0];
        let frac_doc = PaintDocument {
            strokes: vec![frac_stroke],
        };
        let frac_out = rasterize_paint_document(&fractional, None, &frac_doc, 1, 1.0, 1.0, None)
            .expect("fractional clone");
        let frac = frac_out.sample_rgba(31, 30);
        assert!(frac[0] > 0.3 && frac[0] < 0.7, "fractional blend: {frac:?}");

        let mut smear_stroke = stroke.clone();
        smear_stroke.points = vec![[20.0, 40.0], [30.0, 40.0]];
        smear_stroke.size = 4.0;
        smear_stroke.clone_offset = [-2.0, 0.0];
        let mut smear_base = base_raster(64, 64, [0.0, 0.0, 0.0, 1.0]);
        smear_base
            .set_pixel(Channel::RgbaRed, 20, 40, 1.0, None)
            .expect("smear base");
        let smear_doc = PaintDocument {
            strokes: vec![smear_stroke],
        };
        let smear = rasterize_paint_document(&smear_base, None, &smear_doc, 1, 1.0, 1.0, None)
            .expect("smear raster");
        assert!((smear.sample_rgba(22, 40)[0] - 1.0).abs() < 1e-5);
        assert!(
            smear.sample_rgba(24, 40)[0].abs() < 1e-5,
            "clone must not self-smear from pixels painted earlier in the same stroke"
        );
    }

    #[test]
    fn reveal_uses_bg2_or_restores_original_bg() {
        let base = base_raster(64, 64, [0.2, 0.1, 0.05, 1.0]);
        let reveal = base_raster(64, 64, [0.0, 0.8, 0.4, 1.0]);
        let brush = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[20.0, 20.0]],
            color: [0.0, 0.0, 1.0, 1.0],
            size: 20.0,
            hardness: 1.0,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let reveal_stroke = PaintStroke {
            id: 2,
            tool: PaintTool::Reveal,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[32.0, 32.0]],
            color: [1.0; 4],
            size: 10.0,
            hardness: 1.0,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let doc = PaintDocument {
            strokes: vec![brush.clone(), reveal_stroke.clone()],
        };
        let with_bg2 = rasterize_paint_document(&base, Some(&reveal), &doc, 1, 1.0, 1.0, None)
            .expect("reveal bg2");
        assert_eq!(with_bg2.sample_rgba(32, 32), [0.0, 0.8, 0.4, 1.0]);
        assert_eq!(with_bg2.sample_rgba(20, 20), [0.0, 0.0, 1.0, 1.0]);

        let mut overlap_reveal = reveal_stroke;
        overlap_reveal.points = vec![[20.0, 20.0]];
        let overlap_doc = PaintDocument {
            strokes: vec![brush, overlap_reveal],
        };
        let without_bg2 = rasterize_paint_document(&base, None, &overlap_doc, 1, 1.0, 1.0, None)
            .expect("reveal original");
        assert_eq!(without_bg2.sample_rgba(20, 20), [0.2, 0.1, 0.05, 1.0]);
    }

    #[test]
    fn eraser_attenuates_to_transparent() {
        let base = base_raster(64, 64, [0.8, 0.4, 0.2, 1.0]);
        let stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Eraser,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[32.0, 32.0]],
            color: [0.0; 4],
            size: 8.0,
            hardness: 1.0,
            opacity: 0.5,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let doc = PaintDocument {
            strokes: vec![stroke],
        };
        let out =
            rasterize_paint_document(&base, None, &doc, 1, 1.0, 1.0, None).expect("eraser raster");
        let center = out.sample_rgba(32, 32);
        for (actual, expected) in center.iter().zip([0.4, 0.2, 0.1, 0.5]) {
            assert!((actual - expected).abs() < 1e-5, "{center:?}");
        }
        let mut full = doc.clone();
        full.strokes[0].opacity = 1.0;
        let erased =
            rasterize_paint_document(&base, None, &full, 1, 1.0, 1.0, None).expect("full erase");
        assert_eq!(erased.sample_rgba(32, 32), [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn lifetimes_gate_frames_and_inactive_frames_are_zero_copy() {
        let base = base_raster(64, 64, [0.3, 0.3, 0.3, 1.0]);
        let single = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::SingleFrame(5),
            points: vec![[32.0, 32.0]],
            color: [1.0, 0.0, 0.0, 1.0],
            size: 4.0,
            hardness: 1.0,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let single_doc = PaintDocument {
            strokes: vec![single.clone()],
        };
        for frame in [4, 6] {
            let out = rasterize_paint_document(&base, None, &single_doc, frame, 1.0, 1.0, None)
                .expect("inactive frame");
            assert_eq!(out.sample_rgba(32, 32), [0.3, 0.3, 0.3, 1.0]);
            assert!(Arc::ptr_eq(
                base.channel(&Channel::RgbaRed)
                    .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
                    .expect("base red"),
                out.channel(&Channel::RgbaRed)
                    .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
                    .expect("out red")
            ));
        }
        let active = rasterize_paint_document(&base, None, &single_doc, 5, 1.0, 1.0, None)
            .expect("active frame");
        assert_eq!(active.sample_rgba(32, 32), [1.0, 0.0, 0.0, 1.0]);

        let mut range = single.clone();
        range.lifetime = StrokeLifetime::FrameRange { start: 3, end: 7 };
        let range_doc = PaintDocument {
            strokes: vec![range],
        };
        for frame in [3, 5, 7] {
            let out = rasterize_paint_document(&base, None, &range_doc, frame, 1.0, 1.0, None)
                .expect("range active");
            assert_eq!(out.sample_rgba(32, 32), [1.0, 0.0, 0.0, 1.0]);
        }
        for frame in [2, 8] {
            let out = rasterize_paint_document(&base, None, &range_doc, frame, 1.0, 1.0, None)
                .expect("range inactive");
            assert_eq!(out.sample_rgba(32, 32), [0.3, 0.3, 0.3, 1.0]);
        }

        let mut all = single;
        all.lifetime = StrokeLifetime::AllFrames;
        let all_doc = PaintDocument { strokes: vec![all] };
        let all_out = rasterize_paint_document(&base, None, &all_doc, -50, 1.0, 1.0, None)
            .expect("all frames");
        assert_eq!(all_out.sample_rgba(32, 32), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn proxy_half_scale_preserves_logical_shape_and_mix_blends_base() {
        let full_base = base_raster(32, 32, [0.0, 0.0, 0.0, 0.0]);
        let half_base = base_raster(16, 16, [0.0, 0.0, 0.0, 0.0]);
        let stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[8.0, 8.0], [24.0, 8.0]],
            color: [0.25, 0.5, 1.0, 1.0],
            size: 8.0,
            hardness: 0.5,
            opacity: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let doc = PaintDocument {
            strokes: vec![stroke],
        };
        let full = rasterize_paint_document(&full_base, None, &doc, 1, 1.0, 1.0, None)
            .expect("full proxy");
        let half = rasterize_paint_document(&half_base, None, &doc, 1, 0.5, 1.0, None)
            .expect("half proxy");
        assert_eq!(full.sample_rgba(16, 8), [0.25, 0.5, 1.0, 1.0]);
        assert_eq!(half.sample_rgba(8, 4), [0.25, 0.5, 1.0, 1.0]);
        assert_eq!(full.sample_rgba(0, 0), [0.0; 4]);
        assert_eq!(half.sample_rgba(0, 0), [0.0; 4]);

        let opaque_base = base_raster(16, 16, [0.4, 0.4, 0.4, 1.0]);
        let mixed = rasterize_paint_document(&opaque_base, None, &doc, 1, 0.5, 0.5, None)
            .expect("mix blend");
        let center = mixed.sample_rgba(4, 4);
        for (actual, expected) in center.iter().zip([
            0.4 + (0.25 - 0.4) * 0.5,
            0.4 + (0.5 - 0.4) * 0.5,
            0.4 + (1.0 - 0.4) * 0.5,
            1.0,
        ]) {
            assert!((actual - expected).abs() < 1e-5, "{center:?}");
        }
    }

    #[test]
    fn unreadable_gpu_resident_tile_propagates_error() {
        let Some(engine) =
            crate::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping unreadable paint tile test");
            return;
        };
        let device = engine.device_arc();
        let queue = engine.queue_arc();
        let small_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unreadable-paint-buffer"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba = Arc::new(
            GpuResidentRgba::new(Arc::new(small_buffer), device, queue, None)
                .expect("small gpu-resident tile constructs"),
        );
        let mut base = base_raster(64, 64, [0.0, 0.0, 0.0, 0.0]);
        let mut red = ChannelPlane::new();
        red.insert(
            TileCoord::new(0, 0),
            Arc::new(
                TileBuffer::from_gpu_resident(rgba, 0, None).expect("gpu-resident paint tile"),
            ),
        );
        base.insert_channel(Channel::RgbaRed, red);
        let stroke = PaintStroke {
            id: 1,
            points: vec![[16.0, 16.0]],
            lifetime: StrokeLifetime::AllFrames,
            ..PaintStroke::default()
        };
        let doc = PaintDocument {
            strokes: vec![stroke],
        };
        let result = rasterize_paint_document(&base, None, &doc, 1, 1.0, 1.0, None);
        assert!(result.is_err(), "unreadable tile must propagate Err");
    }

    #[test]
    fn final_mix_blend_is_overflow_safe_for_opposite_sign_extremes() {
        // base = f32::MAX red, brush = -f32::MAX red, mix = 0.5.
        // f32 subtraction would overflow to -inf; f64 blend must stay finite.
        let base = base_raster(1, 1, [f32::MAX, 0.0, 0.0, 1.0]);
        let stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[0.0, 0.0]],
            color: [-f32::MAX, 0.0, 0.0, 1.0],
            opacity: 1.0,
            size: 16.0,
            hardness: 1.0,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let doc = PaintDocument {
            strokes: vec![stroke],
        };
        let result =
            rasterize_paint_document(&base, None, &doc, 1, 1.0, 0.5, None).expect("must succeed");
        let red = result
            .try_sample(&Channel::RgbaRed, 0, 0)
            .expect("sample red");
        assert!(red.is_finite(), "mix result must be finite, got {}", red);
        assert!(
            (red - 0.0).abs() < 1e-3,
            "mix of f32::MAX and -f32::MAX at 0.5 must be ~0, got {}",
            red
        );
    }

    #[test]
    fn rasterize_paint_document_reserves_governor_permits_for_stroke_buffers() {
        let base = base_raster(1024, 1024, [0.0, 0.0, 0.0, 0.0]);
        let stroke = PaintStroke {
            id: 1,
            tool: PaintTool::Brush,
            visible: true,
            lifetime: StrokeLifetime::AllFrames,
            points: vec![[256.0, 256.0]],
            color: [1.0, 1.0, 1.0, 1.0],
            opacity: 1.0,
            size: 512.0,
            hardness: 0.5,
            spacing: 0.25,
            clone_offset: [0.0, 0.0],
        };
        let doc = PaintDocument {
            strokes: vec![stroke],
        };
        // A 512px dab crosses four 256px mask tiles; two permits overflow the
        // hard cap before the mask Vecs are allocated.
        let governor = MemoryGovernor::new(2 * TILE_BYTES);
        let result = rasterize_paint_document(&base, None, &doc, 1, 1.0, 1.0, Some(&governor));
        assert!(
            matches!(result, Err(NodeError::MemoryExceeded { .. })),
            "oversized stroke must fail with MemoryExceeded: {result:?}"
        );
        assert_eq!(
            governor.allocated_bytes(),
            0,
            "all paint reservations must be released on failure"
        );
    }
}
