//! Pure CPU scope analysis for Viewer overlays.
//!
//! The engine computes one requested scope mode from a [`Raster2D`] using a
//! stride-capped tile traversal. Channel tiles are resolved once per tile and
//! dense pixels are read directly from tile slices, with an O(1) uniform-tile
//! fast path for Histogram and Vectorscope and an O(columns) path for Waveform
//! and RGB Parade.

use crate::coords::{TILE_SIZE, TileRange};
use crate::tile::{Channel, ChannelPlane, Raster2D, TileBuffer};

/// Maximum number of strided samples used by one scope evaluation.
const MAX_SAMPLED_PIXELS: usize = 262_144;

/// Histogram bin count.
const HISTOGRAM_BINS: usize = 256;

/// Luma waveform trace dimensions.
const WAVEFORM_WIDTH: usize = 256;
const WAVEFORM_HEIGHT: usize = 128;

/// RGB parade trace dimensions: three 84-pixel zones with 3-pixel separators.
const PARADE_WIDTH: usize = 258;
const PARADE_HEIGHT: usize = 128;
const PARADE_ZONE_WIDTH: usize = 84;
const PARADE_ZONE_STRIDE: usize = 87;

/// Vectorscope trace dimensions.
const VECTORSCOPE_WIDTH: usize = 256;
const VECTORSCOPE_HEIGHT: usize = 256;
const VECTORSCOPE_CENTER: f32 = 127.5;
/// Maps normalized chroma so `|Cb|, |Cr| = 0.5` sits at `0.86` half-width.
const VECTORSCOPE_UNIT_SCALE: f32 = 0.86 * 256.0;
/// Inclusive bounds of the neutral center cluster excluded from vectorscope
/// density normalization so a large black or gray plateau cannot crush the
/// chromatic clusters.
const VECTORSCOPE_CENTER_EXCLUDE_MIN: usize = 126;
const VECTORSCOPE_CENTER_EXCLUDE_MAX: usize = 129;
/// Bright reference luma used to reconstruct a luminous hue from chroma.
const VECTORSCOPE_HUE_LUMA: f32 = 0.75;

const TILE_STRIDE: usize = TILE_SIZE as usize;

/// Active scope rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopeMode {
    /// 256-bin R/G/B/luma histogram.
    Histogram,
    /// 256x128 luma waveform.
    Waveform,
    /// 258x128 RGB parade with per-channel zones.
    RgbParade,
    /// 256x256 chroma vectorscope.
    Vectorscope,
}

/// Transfer function applied before scope measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScopeTransfer {
    /// Pass linear values through.
    Linear,
    /// IEC 61966-2-1 sRGB opto-electronic transfer function.
    Srgb,
    /// ITU-R BT.709 opto-electronic transfer function.
    Rec709,
}

/// Settings controlling one scope evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScopeSettings {
    /// Scope to compute.
    pub mode: ScopeMode,
    /// Exposure multiplier applied before gamma and transfer.
    pub gain: f32,
    /// Viewer-style gamma (`value.powf(1.0 / gamma)` for positive values).
    pub gamma: f32,
    /// Display transfer function.
    pub transfer: ScopeTransfer,
    /// Trace brightness multiplier, clamped to `0.25..=4.0` when drawing.
    pub trace_gain: f32,
}

impl Default for ScopeSettings {
    fn default() -> Self {
        Self {
            mode: ScopeMode::Histogram,
            gain: 1.0,
            gamma: 1.0,
            transfer: ScopeTransfer::Srgb,
            trace_gain: 1.0,
        }
    }
}

impl ScopeSettings {
    /// Deterministic cache key using exact float bit patterns.
    pub fn cache_key(&self) -> (ScopeMode, u32, u32, ScopeTransfer, u32) {
        (
            self.mode,
            self.gain.to_bits(),
            self.gamma.to_bits(),
            self.transfer,
            self.trace_gain.to_bits(),
        )
    }
}

/// Compact 256-bin histogram result.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramData {
    /// Red channel bins.
    pub r: [u32; 256],
    /// Green channel bins.
    pub g: [u32; 256],
    /// Blue channel bins.
    pub b: [u32; 256],
    /// Rec.709 luma bins.
    pub luma: [u32; 256],
    /// Highest count across the R/G/B bins.
    pub max_rgb: u32,
    /// Highest count in the luma bins.
    pub max_luma: u32,
    /// Number of strided samples measured.
    pub sample_count: u64,
    /// Percentage of samples with any raw RGB below `0.0`.
    pub clipped_low_pct: f32,
    /// Percentage of samples with any raw RGB above `1.0`.
    pub clipped_high_pct: f32,
    /// Mean transformed Rec.709 luma.
    pub mean_luma: f32,
}

impl Default for HistogramData {
    fn default() -> Self {
        Self {
            r: [0; HISTOGRAM_BINS],
            g: [0; HISTOGRAM_BINS],
            b: [0; HISTOGRAM_BINS],
            luma: [0; HISTOGRAM_BINS],
            max_rgb: 0,
            max_luma: 0,
            sample_count: 0,
            clipped_low_pct: 0.0,
            clipped_high_pct: 0.0,
            mean_luma: 0.0,
        }
    }
}

/// Pre-blended RGBA8 trace image ready for a single texture upload.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceImage {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Top-to-bottom RGBA8 bytes, length `width * height * 4`.
    pub rgba: Vec<u8>,
    /// Number of strided samples measured.
    pub sample_count: u64,
    /// Percentage of samples with any raw RGB below `0.0`.
    pub clipped_low_pct: f32,
    /// Percentage of samples with any raw RGB above `1.0`.
    pub clipped_high_pct: f32,
}

/// Result of one scope computation.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum ScopeOutput {
    /// Histogram bins.
    Histogram(HistogramData),
    /// Trace image for Waveform, RGB Parade, or Vectorscope.
    Trace(TraceImage),
}

/// Applies gain, safe gamma, and a display transfer function to one value.
///
/// Non-finite inputs are treated as `0.0`. Negative values take the linear
/// segment of the sRGB and Rec.709 curves so HDR super-blacks stay finite.
pub fn apply_scope_transfer(value: f32, gain: f32, gamma: f32, transfer: ScopeTransfer) -> f32 {
    let mut value = finite_or_zero(value);
    let gain = finite_or_zero(gain);
    let gamma = finite_or_zero(gamma);
    value *= gain;
    if !value.is_finite() {
        return 0.0;
    }
    if gamma > 1.0e-6 && gamma != 1.0 && value > 0.0 {
        value = value.powf(1.0 / gamma);
        if !value.is_finite() {
            return 0.0;
        }
    }
    let result = match transfer {
        ScopeTransfer::Linear => value,
        ScopeTransfer::Srgb => srgb_oetf(value),
        ScopeTransfer::Rec709 => rec709_oetf(value),
    };
    if result.is_finite() { result } else { 0.0 }
}

fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

fn srgb_oetf(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn rec709_oetf(value: f32) -> f32 {
    if value < 0.018 {
        4.5 * value
    } else {
        1.099 * value.powf(0.45) - 0.099
    }
}

/// Computes Rec.709 luma from separate RGB components.
pub fn rec709_luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// Computes Rec.709 chroma `(Cb, Cr)` from RGB.
pub fn rec709_cb_cr(r: f32, g: f32, b: f32) -> (f32, f32) {
    let y = rec709_luma(r, g, b);
    ((b - y) / 1.8556, (r - y) / 1.5748)
}

/// Returns the six primary and secondary vectorscope target positions.
pub fn vectorscope_targets() -> [(&'static str, (f32, f32)); 6] {
    [
        ("R", rec709_cb_cr(1.0, 0.0, 0.0)),
        ("Y", rec709_cb_cr(1.0, 1.0, 0.0)),
        ("G", rec709_cb_cr(0.0, 1.0, 0.0)),
        ("C", rec709_cb_cr(0.0, 1.0, 1.0)),
        ("B", rec709_cb_cr(0.0, 0.0, 1.0)),
        ("M", rec709_cb_cr(1.0, 0.0, 1.0)),
    ]
}

/// Computes the requested scope for the standard RGB planes.
pub fn compute_scope(raster: &Raster2D, settings: ScopeSettings) -> ScopeOutput {
    let red = Channel::RgbaRed;
    let green = Channel::RgbaGreen;
    let blue = Channel::RgbaBlue;
    compute_scope_for_channels(raster, [Some(&red), Some(&green), Some(&blue)], settings)
}

/// Computes a scope from three optional channel planes.
///
/// Missing channels or planes sample as `0.0`. Passing the same plane three
/// times is valid and treats a scalar layer such as `DepthZ` as gray.
pub fn compute_scope_for_channels(
    raster: &Raster2D,
    channels: [Option<&Channel>; 3],
    settings: ScopeSettings,
) -> ScopeOutput {
    let width = raster.bbox.width() as usize;
    let height = raster.bbox.height() as usize;
    if width == 0 || height == 0 {
        return empty_output(settings.mode);
    }
    match settings.mode {
        ScopeMode::Histogram => {
            let mut collector = HistogramCollector::new(settings);
            let stats = traverse_scope(raster, channels, &mut collector);
            ScopeOutput::Histogram(collector.finish(stats))
        }
        ScopeMode::Waveform => {
            let mut collector = WaveformCollector::new(settings, width);
            let stats = traverse_scope(raster, channels, &mut collector);
            ScopeOutput::Trace(collector.finish(stats))
        }
        ScopeMode::RgbParade => {
            let mut collector = RgbParadeCollector::new(settings, width);
            let stats = traverse_scope(raster, channels, &mut collector);
            ScopeOutput::Trace(collector.finish(stats))
        }
        ScopeMode::Vectorscope => {
            let mut collector = VectorscopeCollector::new(settings);
            let stats = traverse_scope(raster, channels, &mut collector);
            ScopeOutput::Trace(collector.finish(stats))
        }
    }
}

fn empty_output(mode: ScopeMode) -> ScopeOutput {
    match mode {
        ScopeMode::Histogram => ScopeOutput::Histogram(HistogramData::default()),
        ScopeMode::Waveform => ScopeOutput::Trace(blank_trace(WAVEFORM_WIDTH, WAVEFORM_HEIGHT)),
        ScopeMode::RgbParade => ScopeOutput::Trace(blank_trace(PARADE_WIDTH, PARADE_HEIGHT)),
        ScopeMode::Vectorscope => {
            ScopeOutput::Trace(blank_trace(VECTORSCOPE_WIDTH, VECTORSCOPE_HEIGHT))
        }
    }
}

fn blank_trace(width: usize, height: usize) -> TraceImage {
    TraceImage {
        width,
        height,
        rgba: vec![0; width * height * 4],
        sample_count: 0,
        clipped_low_pct: 0.0,
        clipped_high_pct: 0.0,
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SampleStats {
    sample_count: u64,
    low_count: u64,
    high_count: u64,
}

impl SampleStats {
    fn record_sample(&mut self, r: f32, g: f32, b: f32) {
        self.sample_count = self.sample_count.saturating_add(1);
        self.record_clipping(1, r, g, b);
    }

    fn record_uniform(&mut self, count: u64, r: f32, g: f32, b: f32) {
        self.sample_count = self.sample_count.saturating_add(count);
        self.record_clipping(count, r, g, b);
    }

    fn record_clipping(&mut self, count: u64, r: f32, g: f32, b: f32) {
        if r < 0.0 || g < 0.0 || b < 0.0 {
            self.low_count = self.low_count.saturating_add(count);
        }
        if r > 1.0 || g > 1.0 || b > 1.0 {
            self.high_count = self.high_count.saturating_add(count);
        }
    }

    fn clipped_low_pct(&self) -> f32 {
        clipped_pct(self.low_count, self.sample_count)
    }

    fn clipped_high_pct(&self) -> f32 {
        clipped_pct(self.high_count, self.sample_count)
    }
}

fn clipped_pct(count: u64, total: u64) -> f32 {
    if total == 0 {
        return 0.0;
    }
    ((count as f64 / total as f64) * 100.0).clamp(0.0, 100.0) as f32
}

#[derive(Clone, Copy)]
struct UniformTile {
    first_x_rel: usize,
    x_count: usize,
    stride: usize,
    y_count: usize,
    r: f32,
    g: f32,
    b: f32,
}

trait ScopeCollector {
    fn add_sample(&mut self, x_rel: usize, r: f32, g: f32, b: f32);
    fn add_uniform_tile(&mut self, tile: UniformTile);
}

#[derive(Clone, Copy)]
enum TileSource<'a> {
    Uniform(f32),
    Dense(&'a [f32]),
}

fn tile_constant(buffer: Option<&TileBuffer>) -> Option<f32> {
    match buffer {
        None => Some(0.0),
        Some(buffer) => buffer.is_uniform(),
    }
}

fn tile_source(buffer: Option<&TileBuffer>) -> TileSource<'_> {
    match buffer {
        Some(buffer) => match buffer.as_dense_slice() {
            Some(slice) => TileSource::Dense(slice),
            None => TileSource::Uniform(buffer.get(0, 0)),
        },
        None => TileSource::Uniform(0.0),
    }
}

fn source_at(source: TileSource<'_>, index: usize) -> f32 {
    match source {
        TileSource::Uniform(value) => value,
        TileSource::Dense(slice) => match slice.get(index) {
            Some(value) => *value,
            None => 0.0,
        },
    }
}

fn choose_stride(width: usize, height: usize) -> usize {
    if width == 0 || height == 0 {
        return 1;
    }
    let area = width.saturating_mul(height);
    if area <= MAX_SAMPLED_PIXELS {
        return 1;
    }
    let ratio = area as f64 / MAX_SAMPLED_PIXELS as f64;
    let mut stride = (ratio.sqrt().ceil() as usize).max(2);
    while stride > 1
        && (width / (stride - 1)).saturating_mul(height / (stride - 1)) <= MAX_SAMPLED_PIXELS
    {
        stride -= 1;
    }
    while (width / stride).saturating_mul(height / stride) > MAX_SAMPLED_PIXELS {
        stride += 1;
    }
    stride
}

fn ceil_div_i64(numerator: i64, denominator: i64) -> i64 {
    let quotient = numerator.div_euclid(denominator);
    let remainder = numerator.rem_euclid(denominator);
    if remainder == 0 {
        quotient
    } else {
        quotient + 1
    }
}

fn axis_range(
    origin: i32,
    tile_start: i32,
    tile_end: i32,
    stride: usize,
    sample_count: usize,
) -> (usize, usize) {
    let stride_i64 = stride as i64;
    let count_i64 = sample_count as i64;
    let start = ceil_div_i64(i64::from(tile_start) - i64::from(origin), stride_i64)
        .clamp(0, count_i64) as usize;
    let end = ceil_div_i64(i64::from(tile_end) - i64::from(origin), stride_i64).clamp(0, count_i64)
        as usize;
    if end <= start { (0, 0) } else { (start, end) }
}

fn traverse_scope<C: ScopeCollector>(
    raster: &Raster2D,
    channels: [Option<&Channel>; 3],
    collector: &mut C,
) -> SampleStats {
    let bbox = raster.bbox;
    let width = bbox.width() as usize;
    let height = bbox.height() as usize;
    let mut stats = SampleStats::default();
    if width == 0 || height == 0 {
        return stats;
    }
    let stride = choose_stride(width, height);
    let sampled_w = width / stride;
    let sampled_h = height / stride;
    if sampled_w == 0 || sampled_h == 0 {
        return stats;
    }
    let planes: [Option<&ChannelPlane>; 3] =
        channels.map(|channel| channel.and_then(|name| raster.channel(name)));

    for tile in TileRange::from_bbox(bbox) {
        let tile_bbox = tile.to_bbox();
        let (ix_start, ix_end) = axis_range(
            bbox.min_x,
            tile_bbox.min_x,
            tile_bbox.max_x,
            stride,
            sampled_w,
        );
        let (iy_start, iy_end) = axis_range(
            bbox.min_y,
            tile_bbox.min_y,
            tile_bbox.max_y,
            stride,
            sampled_h,
        );
        if ix_start >= ix_end || iy_start >= iy_end {
            continue;
        }
        let r_buffer = planes[0].and_then(|plane| plane.get(&tile)).map(|b| &**b);
        let g_buffer = planes[1].and_then(|plane| plane.get(&tile)).map(|b| &**b);
        let b_buffer = planes[2].and_then(|plane| plane.get(&tile)).map(|b| &**b);
        let x_count = ix_end - ix_start;
        let y_count = iy_end - iy_start;
        let first_x_rel = ix_start.saturating_mul(stride);
        let first_x_world = i64::from(bbox.min_x) + (ix_start as i64).saturating_mul(stride as i64);
        let first_y_world = i64::from(bbox.min_y) + (iy_start as i64).saturating_mul(stride as i64);
        let lx0 = (first_x_world - i64::from(tile_bbox.min_x)) as usize;
        let ly0 = (first_y_world - i64::from(tile_bbox.min_y)) as usize;

        if let (Some(r), Some(g), Some(b)) = (
            tile_constant(r_buffer),
            tile_constant(g_buffer),
            tile_constant(b_buffer),
        ) {
            let count = x_count.saturating_mul(y_count);
            stats.record_uniform(count as u64, r, g, b);
            collector.add_uniform_tile(UniformTile {
                first_x_rel,
                x_count,
                stride,
                y_count,
                r,
                g,
                b,
            });
            continue;
        }

        let r_source = tile_source(r_buffer);
        let g_source = tile_source(g_buffer);
        let b_source = tile_source(b_buffer);
        let mut ly = ly0;
        for _ in 0..y_count {
            let row_base = ly * TILE_STRIDE;
            let mut lx = lx0;
            let mut x_rel = first_x_rel;
            for _ in 0..x_count {
                let index = row_base + lx;
                let r = source_at(r_source, index);
                let g = source_at(g_source, index);
                let b = source_at(b_source, index);
                stats.record_sample(r, g, b);
                collector.add_sample(x_rel, r, g, b);
                lx += stride;
                x_rel += stride;
            }
            ly += stride;
        }
    }
    stats
}

fn transformed_rgb(r: f32, g: f32, b: f32, settings: ScopeSettings) -> [f32; 3] {
    [
        apply_scope_transfer(r, settings.gain, settings.gamma, settings.transfer).clamp(0.0, 1.0),
        apply_scope_transfer(g, settings.gain, settings.gamma, settings.transfer).clamp(0.0, 1.0),
        apply_scope_transfer(b, settings.gain, settings.gamma, settings.transfer).clamp(0.0, 1.0),
    ]
}

fn histogram_bin(value: f32) -> usize {
    let clamped = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    ((clamped * 255.0).round() as usize).min(HISTOGRAM_BINS - 1)
}

struct HistogramCollector {
    data: HistogramData,
    luma_sum: f64,
    settings: ScopeSettings,
}

impl HistogramCollector {
    fn new(settings: ScopeSettings) -> Self {
        Self {
            data: HistogramData::default(),
            luma_sum: 0.0,
            settings,
        }
    }

    fn accumulate(&mut self, r: f32, g: f32, b: f32, count: u32) {
        let rgb = transformed_rgb(r, g, b, self.settings);
        let luma = rec709_luma(rgb[0], rgb[1], rgb[2]).clamp(0.0, 1.0);
        let red_bin = histogram_bin(rgb[0]);
        let green_bin = histogram_bin(rgb[1]);
        let blue_bin = histogram_bin(rgb[2]);
        let luma_bin = histogram_bin(luma);
        self.data.r[red_bin] = self.data.r[red_bin].saturating_add(count);
        self.data.g[green_bin] = self.data.g[green_bin].saturating_add(count);
        self.data.b[blue_bin] = self.data.b[blue_bin].saturating_add(count);
        self.data.luma[luma_bin] = self.data.luma[luma_bin].saturating_add(count);
        self.luma_sum += f64::from(luma) * f64::from(count);
    }

    fn finish(mut self, stats: SampleStats) -> HistogramData {
        self.data.sample_count = stats.sample_count;
        self.data.clipped_low_pct = stats.clipped_low_pct();
        self.data.clipped_high_pct = stats.clipped_high_pct();
        self.data.mean_luma = if stats.sample_count > 0 {
            (self.luma_sum / stats.sample_count as f64) as f32
        } else {
            0.0
        };
        self.data.max_rgb = self
            .data
            .r
            .iter()
            .chain(self.data.g.iter())
            .chain(self.data.b.iter())
            .fold(0, |max, &value| max.max(value));
        self.data.max_luma = self.data.luma.iter().fold(0, |max, &value| max.max(value));
        self.data
    }
}

impl ScopeCollector for HistogramCollector {
    fn add_sample(&mut self, _x_rel: usize, r: f32, g: f32, b: f32) {
        self.accumulate(r, g, b, 1);
    }

    fn add_uniform_tile(&mut self, tile: UniformTile) {
        let count = tile
            .x_count
            .saturating_mul(tile.y_count)
            .min(u32::MAX as usize) as u32;
        self.accumulate(tile.r, tile.g, tile.b, count);
    }
}

fn level_row(level: f32) -> usize {
    let clamped = if level.is_finite() {
        level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let position = (1.0 - clamped) * (WAVEFORM_HEIGHT - 1) as f32;
    (position.round() as isize).clamp(0, (WAVEFORM_HEIGHT - 1) as isize) as usize
}

fn waveform_column(x_rel: usize, image_width: usize) -> usize {
    let width = image_width.max(1) as u64;
    let column = (x_rel as u64 * WAVEFORM_WIDTH as u64) / width;
    (column as usize).min(WAVEFORM_WIDTH - 1)
}

fn parade_x(x_rel: usize, image_width: usize, zone: usize) -> usize {
    let width = image_width.max(1) as u64;
    let local = ((x_rel as u64 * PARADE_ZONE_WIDTH as u64) / width)
        .min((PARADE_ZONE_WIDTH - 1) as u64) as usize;
    zone * PARADE_ZONE_STRIDE + local
}

struct WaveformCollector {
    density: Vec<u32>,
    settings: ScopeSettings,
    image_width: usize,
}

impl WaveformCollector {
    fn new(settings: ScopeSettings, image_width: usize) -> Self {
        Self {
            density: vec![0; WAVEFORM_WIDTH * WAVEFORM_HEIGHT],
            settings,
            image_width,
        }
    }

    fn add_intensity_sample(&mut self, x_rel: usize, luma: f32) {
        let row = level_row(luma);
        let column = waveform_column(x_rel, self.image_width);
        let index = row * WAVEFORM_WIDTH + column;
        self.density[index] = self.density[index].saturating_add(1);
    }

    fn finish(self, stats: SampleStats) -> TraceImage {
        trace_from_density(
            self.density,
            WAVEFORM_WIDTH,
            WAVEFORM_HEIGHT,
            self.settings.trace_gain,
            stats,
            |_x, _y, level| phosphor_color(level),
        )
    }
}

impl ScopeCollector for WaveformCollector {
    fn add_sample(&mut self, x_rel: usize, r: f32, g: f32, b: f32) {
        let rgb = transformed_rgb(r, g, b, self.settings);
        let luma = rec709_luma(rgb[0], rgb[1], rgb[2]).clamp(0.0, 1.0);
        self.add_intensity_sample(x_rel, luma);
    }

    fn add_uniform_tile(&mut self, tile: UniformTile) {
        let rgb = transformed_rgb(tile.r, tile.g, tile.b, self.settings);
        let luma = rec709_luma(rgb[0], rgb[1], rgb[2]).clamp(0.0, 1.0);
        let row = level_row(luma);
        let row_count = tile.y_count.min(u32::MAX as usize) as u32;
        for offset in 0..tile.x_count {
            let x_rel = tile.first_x_rel + offset * tile.stride;
            let column = waveform_column(x_rel, self.image_width);
            let index = row * WAVEFORM_WIDTH + column;
            self.density[index] = self.density[index].saturating_add(row_count);
        }
    }
}

struct RgbParadeCollector {
    density: Vec<u32>,
    settings: ScopeSettings,
    image_width: usize,
}

impl RgbParadeCollector {
    fn new(settings: ScopeSettings, image_width: usize) -> Self {
        Self {
            density: vec![0; PARADE_WIDTH * PARADE_HEIGHT],
            settings,
            image_width,
        }
    }

    fn finish(self, stats: SampleStats) -> TraceImage {
        trace_from_density(
            self.density,
            PARADE_WIDTH,
            PARADE_HEIGHT,
            self.settings.trace_gain,
            stats,
            |x, _y, level| match parade_zone(x) {
                Some(zone) => channel_phosphor_color(zone, level),
                None => [0, 0, 0],
            },
        )
    }
}

impl ScopeCollector for RgbParadeCollector {
    fn add_sample(&mut self, x_rel: usize, r: f32, g: f32, b: f32) {
        let rgb = transformed_rgb(r, g, b, self.settings);
        for (zone, value) in rgb.into_iter().enumerate() {
            if value <= 0.0 {
                continue;
            }
            let row = level_row(value);
            let column = parade_x(x_rel, self.image_width, zone);
            let index = row * PARADE_WIDTH + column;
            self.density[index] = self.density[index].saturating_add(1);
        }
    }

    fn add_uniform_tile(&mut self, tile: UniformTile) {
        let rgb = transformed_rgb(tile.r, tile.g, tile.b, self.settings);
        let row_count = tile.y_count.min(u32::MAX as usize) as u32;
        for (zone, value) in rgb.into_iter().enumerate() {
            if value <= 0.0 {
                continue;
            }
            let row = level_row(value);
            for offset in 0..tile.x_count {
                let x_rel = tile.first_x_rel + offset * tile.stride;
                let column = parade_x(x_rel, self.image_width, zone);
                let index = row * PARADE_WIDTH + column;
                self.density[index] = self.density[index].saturating_add(row_count);
            }
        }
    }
}

fn parade_zone(x: usize) -> Option<usize> {
    if x < PARADE_ZONE_WIDTH {
        Some(0)
    } else if (PARADE_ZONE_STRIDE..PARADE_ZONE_STRIDE + PARADE_ZONE_WIDTH).contains(&x) {
        Some(1)
    } else if (PARADE_ZONE_STRIDE * 2..PARADE_ZONE_STRIDE * 2 + PARADE_ZONE_WIDTH).contains(&x) {
        Some(2)
    } else {
        None
    }
}

fn vectorscope_pixel(cb: f32, cr: f32) -> usize {
    if cb.abs() < 1.0e-4 && cr.abs() < 1.0e-4 {
        return (VECTORSCOPE_HEIGHT / 2) * VECTORSCOPE_WIDTH + VECTORSCOPE_WIDTH / 2;
    }
    let x_value = VECTORSCOPE_CENTER + cb * VECTORSCOPE_UNIT_SCALE;
    let y_value = VECTORSCOPE_CENTER - cr * VECTORSCOPE_UNIT_SCALE;
    let x = if x_value.is_finite() {
        x_value.round().clamp(0.0, (VECTORSCOPE_WIDTH - 1) as f32) as usize
    } else {
        VECTORSCOPE_WIDTH / 2
    };
    let y = if y_value.is_finite() {
        y_value.round().clamp(0.0, (VECTORSCOPE_HEIGHT - 1) as f32) as usize
    } else {
        VECTORSCOPE_HEIGHT / 2
    };
    y * VECTORSCOPE_WIDTH + x
}

struct VectorscopeCollector {
    density: Vec<u32>,
    settings: ScopeSettings,
}

impl VectorscopeCollector {
    fn new(settings: ScopeSettings) -> Self {
        Self {
            density: vec![0; VECTORSCOPE_WIDTH * VECTORSCOPE_HEIGHT],
            settings,
        }
    }

    fn finish(self, stats: SampleStats) -> TraceImage {
        vectorscope_trace_from_density(self.density, self.settings.trace_gain, stats)
    }
}

impl ScopeCollector for VectorscopeCollector {
    fn add_sample(&mut self, _x_rel: usize, r: f32, g: f32, b: f32) {
        let rgb = transformed_rgb(r, g, b, self.settings);
        let (cb, cr) = rec709_cb_cr(rgb[0], rgb[1], rgb[2]);
        let index = vectorscope_pixel(cb, cr);
        self.density[index] = self.density[index].saturating_add(1);
    }

    fn add_uniform_tile(&mut self, tile: UniformTile) {
        let rgb = transformed_rgb(tile.r, tile.g, tile.b, self.settings);
        let (cb, cr) = rec709_cb_cr(rgb[0], rgb[1], rgb[2]);
        let index = vectorscope_pixel(cb, cr);
        let count = tile
            .x_count
            .saturating_mul(tile.y_count)
            .min(u32::MAX as usize) as u32;
        self.density[index] = self.density[index].saturating_add(count);
    }
}

fn trace_from_density<F>(
    density: Vec<u32>,
    width: usize,
    height: usize,
    trace_gain: f32,
    stats: SampleStats,
    color_at: F,
) -> TraceImage
where
    F: Fn(usize, usize, f32) -> [u8; 3],
{
    let max_count = density.iter().fold(0, |max, &count| max.max(count));
    let mut rgba = vec![0u8; width * height * 4];
    for (index, count) in density.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let level = trace_intensity(count, max_count, trace_gain);
        if level <= 0.0 {
            continue;
        }
        let x = index % width;
        let y = index / width;
        let color = color_at(x, y, level);
        let offset = index * 4;
        rgba[offset] = color[0];
        rgba[offset + 1] = color[1];
        rgba[offset + 2] = color[2];
        rgba[offset + 3] = level_to_u8(level);
    }
    TraceImage {
        width,
        height,
        rgba,
        sample_count: stats.sample_count,
        clipped_low_pct: stats.clipped_low_pct(),
        clipped_high_pct: stats.clipped_high_pct(),
    }
}

fn trace_intensity(count: u32, max_count: u32, trace_gain: f32) -> f32 {
    if count == 0 || max_count == 0 {
        return 0.0;
    }
    let normalized = (1.0 + count as f32).ln() / (1.0 + max_count as f32).ln();
    let gain = if trace_gain.is_finite() {
        trace_gain.clamp(0.25, 4.0)
    } else {
        1.0
    };
    (normalized.clamp(0.0, 1.0).sqrt() * gain).clamp(0.0, 1.0)
}

fn level_to_u8(level: f32) -> u8 {
    let value = if level.is_finite() {
        level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

fn mix_color(low: [f32; 3], high: [f32; 3], level: f32) -> [u8; 3] {
    let amount = if level.is_finite() {
        level.clamp(0.0, 1.0)
    } else {
        0.0
    };
    [
        (low[0] + (high[0] - low[0]) * amount)
            .round()
            .clamp(0.0, 255.0) as u8,
        (low[1] + (high[1] - low[1]) * amount)
            .round()
            .clamp(0.0, 255.0) as u8,
        (low[2] + (high[2] - low[2]) * amount)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

fn phosphor_color(level: f32) -> [u8; 3] {
    mix_color([36.0, 214.0, 150.0], [214.0, 255.0, 242.0], level)
}

fn channel_phosphor_color(zone: usize, level: f32) -> [u8; 3] {
    match zone {
        0 => mix_color([220.0, 56.0, 56.0], [255.0, 214.0, 198.0], level),
        1 => mix_color([46.0, 210.0, 86.0], [202.0, 255.0, 208.0], level),
        _ => mix_color([52.0, 126.0, 255.0], [202.0, 226.0, 255.0], level),
    }
}

fn vectorscope_center_bin(x: usize, y: usize) -> bool {
    (VECTORSCOPE_CENTER_EXCLUDE_MIN..=VECTORSCOPE_CENTER_EXCLUDE_MAX).contains(&x)
        && (VECTORSCOPE_CENTER_EXCLUDE_MIN..=VECTORSCOPE_CENTER_EXCLUDE_MAX).contains(&y)
}

fn vectorscope_reference_max(density: &[u32], max_count: u32) -> u32 {
    let mut reference = 0u32;
    for y in 0..VECTORSCOPE_HEIGHT {
        for x in 0..VECTORSCOPE_WIDTH {
            if vectorscope_center_bin(x, y) {
                continue;
            }
            let count = density[y * VECTORSCOPE_WIDTH + x];
            reference = reference.max(count);
        }
    }
    if reference == 0 { max_count } else { reference }
}

fn vectorscope_trace_from_density(
    density: Vec<u32>,
    trace_gain: f32,
    stats: SampleStats,
) -> TraceImage {
    let max_count = density.iter().copied().max().unwrap_or(0);
    let reference = vectorscope_reference_max(&density, max_count);
    let gain = if trace_gain.is_finite() {
        trace_gain.clamp(0.25, 4.0)
    } else {
        1.0
    };
    let mut rgba = vec![0u8; VECTORSCOPE_WIDTH * VECTORSCOPE_HEIGHT * 4];
    for (index, count) in density.into_iter().enumerate() {
        if count == 0 {
            continue;
        }
        let density_level = if reference > 0 {
            ((1.0 + count as f32).ln() / (1.0 + reference as f32).ln()).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let intensity = (density_level.powf(0.65) * gain).clamp(0.18, 1.0);
        let x = index % VECTORSCOPE_WIDTH;
        let y = index / VECTORSCOPE_WIDTH;
        let color = vectorscope_luminous_color(x, y, intensity);
        let offset = index * 4;
        rgba[offset] = (color[0] * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba[offset + 1] = (color[1] * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba[offset + 2] = (color[2] * 255.0).round().clamp(0.0, 255.0) as u8;
        rgba[offset + 3] = (intensity * 255.0).round().clamp(48.0, 255.0) as u8;
    }
    TraceImage {
        width: VECTORSCOPE_WIDTH,
        height: VECTORSCOPE_HEIGHT,
        rgba,
        sample_count: stats.sample_count,
        clipped_low_pct: stats.clipped_low_pct(),
        clipped_high_pct: stats.clipped_high_pct(),
    }
}

fn vectorscope_luminous_color(x: usize, y: usize, intensity: f32) -> [f32; 3] {
    let cb = (x as f32 - VECTORSCOPE_CENTER) / VECTORSCOPE_UNIT_SCALE;
    let cr = (VECTORSCOPE_CENTER - y as f32) / VECTORSCOPE_UNIT_SCALE;
    let r = VECTORSCOPE_HUE_LUMA + 1.5748 * cr;
    let g = VECTORSCOPE_HUE_LUMA - 0.187_324 * cb - 0.468_124 * cr;
    let b = VECTORSCOPE_HUE_LUMA + 1.8556 * cb;
    let peak = r.max(g).max(b).max(0.0);
    let intensity = intensity.clamp(0.0, 1.0);
    let target = 0.75 + 0.25 * intensity;
    let scale = if peak > 1.0e-4 { target / peak } else { 0.0 };
    let hue = [
        (r * scale).clamp(0.0, 1.0),
        (g * scale).clamp(0.0, 1.0),
        (b * scale).clamp(0.0, 1.0),
    ];
    let white_mix = (intensity.powf(1.5) * 0.3).clamp(0.0, 0.3);
    [
        hue[0] + (1.0 - hue[0]) * white_mix,
        hue[1] + (1.0 - hue[1]) * white_mix,
        hue[2] + (1.0 - hue[2]) * white_mix,
    ]
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::coords::{BBox, EdgeMode, Format, TILE_PIXELS, TILE_SIZE, TileCoord};

    fn uniform_raster(width: u32, height: u32, color: [f32; 3]) -> Raster2D {
        let format = Format::new("ScopeTest", width, height, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        let channels = [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue];
        for (channel, value) in channels.into_iter().zip(color) {
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
            }
            raster.insert_channel(channel, plane);
        }
        raster
    }

    fn dense_uniform_raster(width: u32, height: u32, color: [f32; 3]) -> Raster2D {
        let format = Format::new("ScopeDense", width, height, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        let channels = [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue];
        for (channel, value) in channels.into_iter().zip(color) {
            let data = vec![value; TILE_PIXELS];
            let buffer = Arc::new(TileBuffer::from_vec(data, None).expect("dense tile"));
            let mut plane = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                plane.insert(tile, Arc::clone(&buffer));
            }
            raster.insert_channel(channel, plane);
        }
        raster
    }

    fn histogram(output: ScopeOutput) -> HistogramData {
        match output {
            ScopeOutput::Histogram(data) => data,
            ScopeOutput::Trace(_) => panic!("expected histogram output"),
        }
    }

    fn trace(output: ScopeOutput) -> TraceImage {
        match output {
            ScopeOutput::Trace(trace) => trace,
            ScopeOutput::Histogram(_) => panic!("expected trace output"),
        }
    }

    fn linear_mode(mode: ScopeMode) -> ScopeSettings {
        ScopeSettings {
            mode,
            transfer: ScopeTransfer::Linear,
            ..ScopeSettings::default()
        }
    }

    fn pixel_alpha(trace: &TraceImage, x: usize, y: usize) -> u8 {
        trace.rgba[(y * trace.width + x) * 4 + 3]
    }

    fn lit_rows(trace: &TraceImage) -> Vec<usize> {
        let mut rows = Vec::new();
        for y in 0..trace.height {
            if (0..trace.width).any(|x| pixel_alpha(trace, x, y) > 0) {
                rows.push(y);
            }
        }
        rows
    }

    fn zone_lit(trace: &TraceImage, start: usize, end: usize) -> bool {
        (0..trace.height).any(|y| (start..end).any(|x| pixel_alpha(trace, x, y) > 0))
    }

    fn lit_vector_pixels(trace: &TraceImage) -> Vec<(usize, usize, u8)> {
        let mut pixels = Vec::new();
        for y in 0..trace.height {
            for x in 0..trace.width {
                let alpha = pixel_alpha(trace, x, y);
                if alpha > 0 {
                    pixels.push((x, y, alpha));
                }
            }
        }
        pixels
    }

    #[test]
    fn settings_default_and_cache_key_are_deterministic() {
        let settings = ScopeSettings::default();
        assert_eq!(settings.mode, ScopeMode::Histogram);
        assert_eq!(settings.gain, 1.0);
        assert_eq!(settings.gamma, 1.0);
        assert_eq!(settings.transfer, ScopeTransfer::Srgb);
        assert_eq!(settings.trace_gain, 1.0);
        assert_eq!(
            settings.cache_key(),
            (
                ScopeMode::Histogram,
                1.0_f32.to_bits(),
                1.0_f32.to_bits(),
                ScopeTransfer::Srgb,
                1.0_f32.to_bits()
            )
        );
        let changed = ScopeSettings {
            gain: 1.25,
            ..settings
        };
        assert_ne!(settings.cache_key(), changed.cache_key());
    }

    #[test]
    fn transfer_helpers_are_finite_safe_and_match_broadcast_math() {
        assert_eq!(
            apply_scope_transfer(f32::NAN, 1.0, 1.0, ScopeTransfer::Linear),
            0.0
        );
        assert_eq!(
            apply_scope_transfer(f32::INFINITY, 1.0, 1.0, ScopeTransfer::Srgb),
            0.0
        );
        assert_eq!(
            apply_scope_transfer(f32::NEG_INFINITY, 1.0, 1.0, ScopeTransfer::Rec709),
            0.0
        );
        assert!(apply_scope_transfer(-0.5, 1.0, 1.0, ScopeTransfer::Srgb).is_finite());
        assert!(apply_scope_transfer(3.5, 1.0, 1.0, ScopeTransfer::Rec709).is_finite());
        let linear = apply_scope_transfer(0.5, 1.0, 1.0, ScopeTransfer::Linear);
        let srgb = apply_scope_transfer(0.5, 1.0, 1.0, ScopeTransfer::Srgb);
        assert!((linear - 0.5).abs() < 1.0e-6);
        assert!((srgb - 0.735_356_9).abs() < 1.0e-4);
        assert!((rec709_luma(1.0, 0.0, 0.0) - 0.2126).abs() < 1.0e-6);
        let (cb, cr) = rec709_cb_cr(0.5, 0.5, 0.5);
        assert!(cb.abs() < 1.0e-6);
        assert!(cr.abs() < 1.0e-6);
        let targets = vectorscope_targets();
        let names: Vec<&str> = targets.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["R", "Y", "G", "C", "B", "M"]);
        assert_eq!(targets[0].1, rec709_cb_cr(1.0, 0.0, 0.0));
    }

    #[test]
    fn histogram_places_primaries_and_gray_in_exact_bins() {
        let count = 64_u32 * 64;
        let red = histogram(compute_scope(
            &uniform_raster(64, 64, [1.0, 0.0, 0.0]),
            ScopeSettings::default(),
        ));
        assert_eq!(red.sample_count, u64::from(count));
        assert_eq!(red.r[255], count);
        assert_eq!(red.g[0], count);
        assert_eq!(red.b[0], count);
        assert_eq!(red.luma[54], count);
        assert_eq!(red.max_rgb, count);
        assert_eq!(red.max_luma, count);
        assert_eq!(red.clipped_low_pct, 0.0);
        assert_eq!(red.clipped_high_pct, 0.0);
        assert!((red.mean_luma - 0.2126).abs() < 1.0e-4);

        let green = histogram(compute_scope(
            &uniform_raster(64, 64, [0.0, 1.0, 0.0]),
            ScopeSettings::default(),
        ));
        assert_eq!(green.r[0], count);
        assert_eq!(green.g[255], count);
        assert_eq!(green.b[0], count);
        assert_eq!(green.luma[182], count);

        let blue = histogram(compute_scope(
            &uniform_raster(64, 64, [0.0, 0.0, 1.0]),
            ScopeSettings::default(),
        ));
        assert_eq!(blue.r[0], count);
        assert_eq!(blue.g[0], count);
        assert_eq!(blue.b[255], count);
        assert_eq!(blue.luma[18], count);

        let gray_linear = histogram(compute_scope(
            &uniform_raster(64, 64, [0.5, 0.5, 0.5]),
            linear_mode(ScopeMode::Histogram),
        ));
        assert_eq!(gray_linear.sample_count, u64::from(count));
        assert_eq!(gray_linear.r[128], count);
        assert_eq!(gray_linear.g[128], count);
        assert_eq!(gray_linear.b[128], count);
        assert_eq!(gray_linear.luma[128], count);
        assert_eq!(gray_linear.clipped_low_pct, 0.0);
        assert_eq!(gray_linear.clipped_high_pct, 0.0);
        assert!((gray_linear.mean_luma - 0.5).abs() < 1.0e-4);

        let gray_srgb = histogram(compute_scope(
            &uniform_raster(64, 64, [0.5, 0.5, 0.5]),
            ScopeSettings::default(),
        ));
        assert_eq!(gray_srgb.r[188], count);
        assert_eq!(gray_srgb.luma[188], count);
    }

    #[test]
    fn waveform_mid_gray_lands_at_linear_and_srgb_levels() {
        let raster = uniform_raster(64, 64, [0.5, 0.5, 0.5]);
        let linear = trace(compute_scope(&raster, linear_mode(ScopeMode::Waveform)));
        assert_eq!(linear.width, 256);
        assert_eq!(linear.height, 128);
        assert_eq!(linear.rgba.len(), 256 * 128 * 4);
        let linear_rows = lit_rows(&linear);
        assert_eq!(linear_rows, vec![64]);
        assert_eq!(linear.sample_count, 64 * 64);

        let srgb = trace(compute_scope(
            &raster,
            ScopeSettings {
                mode: ScopeMode::Waveform,
                ..ScopeSettings::default()
            },
        ));
        let srgb_rows = lit_rows(&srgb);
        assert_eq!(srgb_rows, vec![34]);
        let from_bottom: f32 = 127.0 - 34.0;
        assert!((from_bottom / 127.0 - 0.732).abs() < 0.02);
    }

    #[test]
    fn rgb_parade_isolates_red_green_and_blue_zones() {
        let red = trace(compute_scope(
            &uniform_raster(64, 64, [1.0, 0.0, 0.0]),
            ScopeSettings {
                mode: ScopeMode::RgbParade,
                ..ScopeSettings::default()
            },
        ));
        assert_eq!(red.width, 258);
        assert_eq!(red.height, 128);
        assert!(zone_lit(&red, 0, 84));
        assert!(!zone_lit(&red, 84, 87));
        assert!(!zone_lit(&red, 87, 171));
        assert!(!zone_lit(&red, 171, 174));
        assert!(!zone_lit(&red, 174, 258));

        let green = trace(compute_scope(
            &uniform_raster(64, 64, [0.0, 1.0, 0.0]),
            ScopeSettings {
                mode: ScopeMode::RgbParade,
                ..ScopeSettings::default()
            },
        ));
        assert!(!zone_lit(&green, 0, 84));
        assert!(zone_lit(&green, 87, 171));
        assert!(!zone_lit(&green, 174, 258));

        let blue = trace(compute_scope(
            &uniform_raster(64, 64, [0.0, 0.0, 1.0]),
            ScopeSettings {
                mode: ScopeMode::RgbParade,
                ..ScopeSettings::default()
            },
        ));
        assert!(!zone_lit(&blue, 0, 84));
        assert!(!zone_lit(&blue, 87, 171));
        assert!(zone_lit(&blue, 174, 258));
    }

    #[test]
    fn vectorscope_red_target_and_gray_center_match_targets() {
        let targets = vectorscope_targets();
        let (_, (cb, cr)) = targets
            .iter()
            .copied()
            .find(|(name, _)| *name == "R")
            .expect("R target");
        let expected_x = (VECTORSCOPE_CENTER + cb * VECTORSCOPE_UNIT_SCALE)
            .round()
            .clamp(0.0, 255.0) as usize;
        let expected_y = (VECTORSCOPE_CENTER - cr * VECTORSCOPE_UNIT_SCALE)
            .round()
            .clamp(0.0, 255.0) as usize;

        let red = trace(compute_scope(
            &uniform_raster(64, 64, [1.0, 0.0, 0.0]),
            ScopeSettings {
                mode: ScopeMode::Vectorscope,
                ..ScopeSettings::default()
            },
        ));
        assert_eq!(red.width, 256);
        assert_eq!(red.height, 256);
        let red_pixels = lit_vector_pixels(&red);
        assert_eq!(red_pixels.len(), 1);
        assert_eq!((red_pixels[0].0, red_pixels[0].1), (expected_x, expected_y));

        let gray = trace(compute_scope(
            &uniform_raster(64, 64, [0.5, 0.5, 0.5]),
            ScopeSettings {
                mode: ScopeMode::Vectorscope,
                ..ScopeSettings::default()
            },
        ));
        let gray_pixels = lit_vector_pixels(&gray);
        assert_eq!(gray_pixels.len(), 1);
        assert_eq!((gray_pixels[0].0, gray_pixels[0].1), (128, 128));
    }

    #[test]
    fn vectorscope_night_scene_chromatic_clusters_stay_bright() {
        let width = 64usize;
        let height = 64usize;
        let total = width * height;
        let black_count = total * 85 / 100;
        let orange_count = (total - black_count) / 2;

        let mut r_data = vec![0.0_f32; TILE_PIXELS];
        let mut g_data = vec![0.0_f32; TILE_PIXELS];
        let mut b_data = vec![0.0_f32; TILE_PIXELS];
        for y in 0..height {
            for x in 0..width {
                let pixel = y * width + x;
                let (r, g, b) = if pixel < black_count {
                    (0.0, 0.0, 0.0)
                } else if pixel < black_count + orange_count {
                    (0.9, 0.3, 0.02)
                } else {
                    (0.05, 0.2, 0.85)
                };
                let index = y * TILE_SIZE as usize + x;
                r_data[index] = r;
                g_data[index] = g;
                b_data[index] = b;
            }
        }

        let format = Format::new("ScopeNight", width as u32, height as u32, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        for (channel, data) in [
            (Channel::RgbaRed, r_data),
            (Channel::RgbaGreen, g_data),
            (Channel::RgbaBlue, b_data),
        ] {
            let buffer = Arc::new(TileBuffer::from_vec(data, None).expect("night scene tile"));
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), buffer);
            raster.insert_channel(channel, plane);
        }

        let image = trace(compute_scope(
            &raster,
            ScopeSettings {
                mode: ScopeMode::Vectorscope,
                trace_gain: 1.0,
                ..ScopeSettings::default()
            },
        ));
        let mut chromatic_bins = 0;
        for y in 0..image.height {
            for x in 0..image.width {
                if vectorscope_center_bin(x, y) {
                    continue;
                }
                let offset = (y * image.width + x) * 4;
                let alpha = image.rgba[offset + 3];
                if alpha == 0 {
                    continue;
                }
                let peak = image.rgba[offset]
                    .max(image.rgba[offset + 1])
                    .max(image.rgba[offset + 2]);
                assert!(
                    peak >= 140,
                    "chromatic bin ({x}, {y}) is too dark: peak={peak}, alpha={alpha}"
                );
                assert!(
                    alpha >= 80,
                    "chromatic bin ({x}, {y}) is too transparent: alpha={alpha}"
                );
                chromatic_bins += 1;
            }
        }
        assert!(
            chromatic_bins >= 2,
            "expected orange and blue clusters, found {chromatic_bins}"
        );
    }

    #[test]
    fn hdr_and_nan_samples_keep_finite_stats_and_clipping_pcts() {
        let format = Format::new("ScopeHdr", 4, 1, 1.0);
        let bbox = BBox::new(0, 0, 4, 1);
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        let tile = TileCoord::new(0, 0);

        let mut red_data = vec![0.0_f32; TILE_PIXELS];
        red_data[0] = -0.5;
        red_data[1] = 3.5;
        red_data[2] = f32::NAN;
        red_data[3] = 0.5;
        let red_buffer = Arc::new(TileBuffer::from_vec(red_data, None).expect("dense red tile"));
        let mut red_plane = ChannelPlane::new();
        red_plane.insert(tile, red_buffer);
        raster.insert_channel(Channel::RgbaRed, red_plane);

        for channel in [Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.5)));
            raster.insert_channel(channel, plane);
        }

        let data = histogram(compute_scope(&raster, linear_mode(ScopeMode::Histogram)));
        assert_eq!(data.sample_count, 4);
        assert!((data.clipped_low_pct - 25.0).abs() < 1.0e-5);
        assert!((data.clipped_high_pct - 25.0).abs() < 1.0e-5);
        assert!(data.mean_luma.is_finite());
        assert_eq!(data.r.iter().copied().sum::<u32>(), 4);
        assert_eq!(data.g.iter().copied().sum::<u32>(), 4);
        assert_eq!(data.b.iter().copied().sum::<u32>(), 4);
        assert_eq!(data.luma.iter().copied().sum::<u32>(), 4);

        let wave = trace(compute_scope(&raster, linear_mode(ScopeMode::Waveform)));
        assert_eq!(wave.sample_count, 4);
        assert!((wave.clipped_low_pct - 25.0).abs() < 1.0e-5);
        assert!((wave.clipped_high_pct - 25.0).abs() < 1.0e-5);
    }

    #[test]
    fn waveform_horizontal_ramp_rises_monotonically() {
        let format = Format::new("ScopeRamp", 256, 1, 1.0);
        let bbox = Format::new("ScopeRamp", 256, 1, 1.0).to_bbox();
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        let mut data = vec![0.0_f32; TILE_PIXELS];
        for (x, value) in data.iter_mut().enumerate().take(256) {
            *value = x as f32 / 255.0;
        }
        let buffer = Arc::new(TileBuffer::from_vec(data, None).expect("ramp tile"));
        for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            plane.insert(TileCoord::new(0, 0), Arc::clone(&buffer));
            raster.insert_channel(channel, plane);
        }

        let wave = trace(compute_scope(&raster, linear_mode(ScopeMode::Waveform)));
        let mut rows = Vec::new();
        for x in 0..256 {
            let row = (0..128).find(|&y| pixel_alpha(&wave, x, y) > 0);
            rows.push(row.expect("ramp column should contain a trace"));
        }
        assert!(rows[0] >= 120);
        assert!(rows[255] <= 5);
        for pair in rows.windows(2) {
            assert!(
                pair[1] <= pair[0],
                "waveform must rise monotonically from bottom-left to top-right"
            );
        }
        assert!(rows[255] < rows[0]);
    }

    #[test]
    fn uniform_tile_fast_path_matches_dense_sampling_at_stride_cap() {
        let uniform = uniform_raster(2048, 2048, [0.4, 0.6, 0.2]);
        let dense = dense_uniform_raster(2048, 2048, [0.4, 0.6, 0.2]);
        let settings = linear_mode(ScopeMode::Histogram);
        let fast = histogram(compute_scope(&uniform, settings));
        let reference = histogram(compute_scope(&dense, settings));
        assert_eq!(fast.sample_count, 262_144);
        assert_eq!(reference.sample_count, fast.sample_count);
        assert_eq!(fast.r, reference.r);
        assert_eq!(fast.g, reference.g);
        assert_eq!(fast.b, reference.b);
        assert_eq!(fast.luma, reference.luma);
        assert_eq!(fast.max_rgb, reference.max_rgb);
        assert_eq!(fast.max_luma, reference.max_luma);
        assert_eq!(fast.clipped_low_pct, reference.clipped_low_pct);
        assert_eq!(fast.clipped_high_pct, reference.clipped_high_pct);
        assert!((fast.mean_luma - reference.mean_luma).abs() < 1.0e-4);
        assert!(fast.max_rgb > 0);

        let wave_settings = linear_mode(ScopeMode::Waveform);
        let fast_wave = trace(compute_scope(&uniform, wave_settings));
        let reference_wave = trace(compute_scope(&dense, wave_settings));
        assert_eq!(fast_wave.rgba, reference_wave.rgba);
        assert_eq!(fast_wave.sample_count, reference_wave.sample_count);
    }

    #[test]
    fn scalar_depth_channel_feeds_all_three_scope_inputs() {
        let format = Format::new("ScopeDepth", 64, 64, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        let mut plane = ChannelPlane::new();
        for tile in bbox.tile_coords() {
            plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.5)));
        }
        raster.insert_channel(Channel::DepthZ, plane);
        let depth = Channel::DepthZ;
        let data = histogram(compute_scope_for_channels(
            &raster,
            [Some(&depth), Some(&depth), Some(&depth)],
            linear_mode(ScopeMode::Histogram),
        ));
        assert_eq!(data.sample_count, 64 * 64);
        assert_eq!(data.r[128], 64 * 64);
        assert_eq!(data.g[128], 64 * 64);
        assert_eq!(data.b[128], 64 * 64);
        assert_eq!(data.luma[128], 64 * 64);
        assert_eq!(data.clipped_low_pct, 0.0);
        assert_eq!(data.clipped_high_pct, 0.0);
    }

    #[test]
    fn empty_bbox_returns_zeroed_outputs() {
        let format = Format::new("ScopeEmpty", 0, 0, 1.0);
        let raster = Raster2D::new(format, BBox::new(0, 0, 0, 0), EdgeMode::BlackOutside);
        for mode in [
            ScopeMode::Histogram,
            ScopeMode::Waveform,
            ScopeMode::RgbParade,
            ScopeMode::Vectorscope,
        ] {
            let output = compute_scope(
                &raster,
                ScopeSettings {
                    mode,
                    ..ScopeSettings::default()
                },
            );
            match output {
                ScopeOutput::Histogram(data) => {
                    assert_eq!(data.sample_count, 0);
                    assert_eq!(data.max_rgb, 0);
                    assert_eq!(data.max_luma, 0);
                }
                ScopeOutput::Trace(image) => {
                    assert_eq!(image.sample_count, 0);
                    assert!(image.rgba.iter().all(|&byte| byte == 0));
                    assert_eq!(image.rgba.len(), image.width * image.height * 4);
                }
            }
        }
    }
}
