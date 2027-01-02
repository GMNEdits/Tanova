//! Pure-Rust ZNCC 2D patch tracker and motion solvers.
//!
//! The tracker compares a bilinearly sampled reference template against a
//! target plate using zero-mean normalized cross correlation (ZNCC). Search
//! runs on a full-resolution scalar field with `f64` integral images for O(1)
//! patch mean/variance queries, or on a two-level box-downsampled pyramid when
//! the search aperture is large. Subpixel positions come from a 2D parabolic
//! fit around the winning integer correlation peak.

use tanova_kernel::NodeError;

use crate::{Mat3x3, Raster2D};

/// Scalar channel extracted from RGBA samples for patch matching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackChannel {
    /// Rec.709 luminance (`0.2126 R + 0.7152 G + 0.0722 B`).
    #[default]
    Luminance,
    /// Red channel.
    Red,
    /// Green channel.
    Green,
    /// Blue channel.
    Blue,
}

impl TrackChannel {
    /// Every channel, in menu order.
    pub const ALL: [Self; 4] = [Self::Luminance, Self::Red, Self::Green, Self::Blue];

    /// Canonical knob name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Luminance => "luminance",
            Self::Red => "red",
            Self::Green => "green",
            Self::Blue => "blue",
        }
    }

    /// Parses a `track_channel` knob value.
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|channel| normalized == channel.as_str())
    }
}

/// Transform produced by the `Tracker` node from solved track positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackerTransformMode {
    /// Forward the input raster untouched.
    #[default]
    None,
    /// Apply the inverse tracking motion to stabilize.
    Stabilize,
    /// Apply the tracked motion to follow the plate.
    MatchMove,
    /// Four-point projective corner match.
    CornerPinMatch,
    /// Four-point projective corner stabilization.
    CornerPinStabilize,
}

impl TrackerTransformMode {
    /// Every mode, in menu order.
    pub const ALL: [Self; 5] = [
        Self::None,
        Self::Stabilize,
        Self::MatchMove,
        Self::CornerPinMatch,
        Self::CornerPinStabilize,
    ];

    /// Canonical knob name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Stabilize => "stabilize",
            Self::MatchMove => "match_move",
            Self::CornerPinMatch => "corner_pin_match",
            Self::CornerPinStabilize => "corner_pin_stabilize",
        }
    }

    /// Parses a `transform` knob value.
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|mode| normalized == mode.as_str())
    }
}

/// When the tracker recomputes a reference pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackPatternMode {
    /// Track against the locked reference frame pattern.
    #[default]
    Keyframe,
    /// Update the reference pattern every frame.
    EveryFrame,
}

impl TrackPatternMode {
    /// Every mode, in menu order.
    pub const ALL: [Self; 2] = [Self::Keyframe, Self::EveryFrame];

    /// Canonical knob name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Keyframe => "keyframe",
            Self::EveryFrame => "every_frame",
        }
    }

    /// Parses a `pattern_mode` knob value.
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase();
        Self::ALL
            .into_iter()
            .find(|mode| normalized == mode.as_str())
    }
}

/// Patch, search aperture, channel, and confidence settings for one track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackPatchConfig {
    /// Pattern half extents in pixels.
    pub pattern_half_size: [u32; 2],
    /// Search half extents in pixels beyond the pattern.
    pub search_half_size: [u32; 2],
    /// Scalar channel used for matching.
    pub channel: TrackChannel,
    /// Minimum ZNCC confidence before a match is flagged low-confidence.
    pub min_confidence: f32,
}

impl Default for TrackPatchConfig {
    fn default() -> Self {
        Self {
            pattern_half_size: [16, 16],
            search_half_size: [40, 40],
            channel: TrackChannel::Luminance,
            min_confidence: 0.5,
        }
    }
}

impl TrackPatchConfig {
    /// Returns a copy with pattern and search extents and confidence clamped
    /// to the engine's safe ranges.
    pub fn clamped(self) -> Self {
        let mut clamped = self;
        for axis in 0..2 {
            let pattern = clamped.pattern_half_size[axis].clamp(4, 64);
            clamped.pattern_half_size[axis] = pattern;
            clamped.search_half_size[axis] = clamped.search_half_size[axis].clamp(pattern + 4, 128);
        }
        clamped.min_confidence = if clamped.min_confidence.is_finite() {
            clamped.min_confidence.clamp(0.0, 1.0)
        } else {
            0.5
        };
        clamped
    }
}

/// Result of matching one patch between two rasters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackMatchResult {
    /// Matched patch center in target raster coordinates.
    pub position: [f32; 2],
    /// ZNCC confidence clamped to `0.0..=1.0`.
    pub confidence: f32,
    /// `true` when the match is flat/ambiguous or below `min_confidence`.
    pub low_confidence: bool,
}

/// One reference/current point pair plus the transform components it
/// contributes to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackPointSample {
    /// Patch position in the reference frame.
    pub reference: [f32; 2],
    /// Matched patch position in the current frame.
    pub current: [f32; 2],
    /// Include this point in the translation solve.
    pub use_translate: bool,
    /// Include this point in the rotation solve.
    pub use_rotate: bool,
    /// Include this point in the scale solve.
    pub use_scale: bool,
}

/// Similarity motion parameters solved from tracked points.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackerSimilarityParams {
    /// Centroid translation from reference to current coordinates.
    pub translate: [f32; 2],
    /// Counter-clockwise rotation in degrees.
    pub rotate_deg: f32,
    /// Uniform scale factor.
    pub scale: f32,
    /// Reference pivot point.
    pub center: [f32; 2],
}

/// One scalar image plane sampled from a raster over a finite world grid.
struct ScalarField {
    origin_x: i32,
    origin_y: i32,
    width: usize,
    height: usize,
    data: Vec<f64>,
}

impl ScalarField {
    fn contains_patch(&self, left: i32, bottom: i32, width: usize, height: usize) -> bool {
        left >= 0
            && bottom >= 0
            && (left as usize).saturating_add(width) <= self.width
            && (bottom as usize).saturating_add(height) <= self.height
    }
}

/// Two-dimensional prefix sums of a scalar value and its square, centered on
/// the finite field mean so high pedestal values do not lose variance precision.
struct PrefixSums {
    width: usize,
    height: usize,
    mean: f64,
    sum: Vec<f64>,
    sum_sq: Vec<f64>,
}

impl PrefixSums {
    fn build(data: &[f64], width: usize, height: usize) -> Self {
        let mut total = 0.0f64;
        let mut finite_count = 0usize;
        for &raw in data {
            if raw.is_finite() {
                total += raw;
                finite_count += 1;
            }
        }
        let mean = if finite_count > 0 {
            let candidate = total / finite_count as f64;
            if candidate.is_finite() {
                candidate
            } else {
                0.0
            }
        } else {
            0.0
        };
        let stride = width + 1;
        let mut sum = vec![0.0; stride * (height + 1)];
        let mut sum_sq = vec![0.0; stride * (height + 1)];
        for y in 0..height {
            let mut row_sum = 0.0;
            let mut row_sum_sq = 0.0;
            for x in 0..width {
                let raw = data.get(y * width + x).copied().unwrap_or(0.0);
                let value = if raw.is_finite() { raw - mean } else { 0.0 };
                row_sum += value;
                row_sum_sq += value * value;
                let target = (y + 1) * stride + (x + 1);
                sum[target] = sum[y * stride + (x + 1)] + row_sum;
                sum_sq[target] = sum_sq[y * stride + (x + 1)] + row_sum_sq;
            }
        }
        Self {
            width,
            height,
            mean,
            sum,
            sum_sq,
        }
    }

    fn rect(&self, x: usize, y: usize, width: usize, height: usize) -> (f64, f64) {
        let stride = self.width + 1;
        let x1 = x + width;
        let y1 = y + height;
        if x1 > self.width || y1 > self.height {
            return (0.0, 0.0);
        }
        let sum =
            self.sum[y1 * stride + x1] - self.sum[y * stride + x1] - self.sum[y1 * stride + x]
                + self.sum[y * stride + x];
        let sum_sq = self.sum_sq[y1 * stride + x1]
            - self.sum_sq[y * stride + x1]
            - self.sum_sq[y1 * stride + x]
            + self.sum_sq[y * stride + x];
        (sum, sum_sq)
    }
}

/// Centered template values and their L2 norm.
struct Template {
    width: usize,
    height: usize,
    centered: Vec<f64>,
    norm: f64,
}

fn build_template(values: Vec<f64>, width: usize, height: usize) -> Option<Template> {
    let count = values.len();
    if count == 0 || count != width.saturating_mul(height) {
        return None;
    }
    let count_f = count as f64;
    let mean = values.iter().copied().sum::<f64>() / count_f;
    let centered: Vec<f64> = values.iter().map(|value| value - mean).collect();
    let sum_sq = centered.iter().map(|value| value * value).sum::<f64>();
    let variance = sum_sq / count_f;
    if !sum_sq.is_finite() || variance <= 1e-8 {
        return None;
    }
    let norm = sum_sq.sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return None;
    }
    Some(Template {
        width,
        height,
        centered,
        norm,
    })
}

fn rgba_scalar(rgba: [f32; 4], channel: TrackChannel) -> f64 {
    let value = match channel {
        TrackChannel::Luminance => {
            0.2126 * f64::from(rgba[0]) + 0.7152 * f64::from(rgba[1]) + 0.0722 * f64::from(rgba[2])
        }
        TrackChannel::Red => f64::from(rgba[0]),
        TrackChannel::Green => f64::from(rgba[1]),
        TrackChannel::Blue => f64::from(rgba[2]),
    };
    if value.is_finite() { value } else { 0.0 }
}

fn rounded_i32(value: f64) -> i32 {
    let rounded = value.round();
    if !rounded.is_finite() {
        return 0;
    }
    rounded.clamp(-1_000_000_000.0, 1_000_000_000.0) as i32
}

fn sample_scalar_bilinear(
    raster: &Raster2D,
    channel: TrackChannel,
    x: f64,
    y: f64,
) -> Result<f64, NodeError> {
    if !x.is_finite() || !y.is_finite() {
        return Ok(0.0);
    }
    let x0_f = x.floor();
    let y0_f = y.floor();
    if !x0_f.is_finite() || !y0_f.is_finite() {
        return Ok(0.0);
    }
    let fx = x - x0_f;
    let fy = y - y0_f;
    let x0 = x0_f.clamp(i32::MIN as f64 + 2.0, i32::MAX as f64 - 2.0) as i32;
    let y0 = y0_f.clamp(i32::MIN as f64 + 2.0, i32::MAX as f64 - 2.0) as i32;
    let x1 = x0.saturating_add(1);
    let y1 = y0.saturating_add(1);
    let top_left = rgba_scalar(raster.try_sample_rgba(x0, y0)?, channel);
    let top_right = rgba_scalar(raster.try_sample_rgba(x1, y0)?, channel);
    let bottom_left = rgba_scalar(raster.try_sample_rgba(x0, y1)?, channel);
    let bottom_right = rgba_scalar(raster.try_sample_rgba(x1, y1)?, channel);
    let top = top_left + (top_right - top_left) * fx;
    let bottom = bottom_left + (bottom_right - bottom_left) * fx;
    Ok(top + (bottom - top) * fy)
}

fn sample_scalar_field(
    raster: &Raster2D,
    channel: TrackChannel,
    origin_x: i32,
    origin_y: i32,
    width: usize,
    height: usize,
) -> Result<ScalarField, NodeError> {
    let total = width.saturating_mul(height);
    let mut data = Vec::with_capacity(total);
    for y in 0..height {
        let world_y = origin_y.saturating_add(y as i32);
        for x in 0..width {
            let world_x = origin_x.saturating_add(x as i32);
            let rgba = raster.try_sample_rgba(world_x, world_y)?;
            data.push(rgba_scalar(rgba, channel));
        }
    }
    Ok(ScalarField {
        origin_x,
        origin_y,
        width,
        height,
        data,
    })
}

fn score_patch(
    template: &Template,
    prefix: &PrefixSums,
    field: &ScalarField,
    left: i32,
    bottom: i32,
) -> f64 {
    if !field.contains_patch(left, bottom, template.width, template.height) {
        return f64::NEG_INFINITY;
    }
    let left = left as usize;
    let bottom = bottom as usize;
    let (sum, sum_sq) = prefix.rect(left, bottom, template.width, template.height);
    let count = (template.width * template.height) as f64;
    let variance_sum = sum_sq - sum * sum / count;
    if !variance_sum.is_finite() || variance_sum <= 1e-12 {
        return 0.0;
    }
    let mut dot = 0.0;
    for row in 0..template.height {
        let field_row = (bottom + row) * field.width + left;
        let template_row = row * template.width;
        for column in 0..template.width {
            dot += template.centered[template_row + column]
                * (field.data[field_row + column] - prefix.mean);
        }
    }
    let denominator = template.norm * variance_sum.sqrt();
    if !denominator.is_finite() || denominator <= 1e-12 {
        return 0.0;
    }
    let score = dot / denominator;
    if score.is_finite() {
        score.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Tracks one reference patch in a target raster using ZNCC.
///
/// `ref_pos` is the patch center in `reference`; `initial_guess` is the
/// predicted patch center in `target`. Returns the matched center in target
/// coordinates, the ZNCC confidence, and whether the match was flat or below
/// `config.min_confidence`.
pub fn track_patch_between_rasters(
    reference: &Raster2D,
    ref_pos: [f32; 2],
    target: &Raster2D,
    initial_guess: [f32; 2],
    config: &TrackPatchConfig,
) -> Result<TrackMatchResult, NodeError> {
    for (knob, position) in [("ref_pos", ref_pos), ("initial_guess", initial_guess)] {
        if !position[0].is_finite() || !position[1].is_finite() {
            return Err(NodeError::InvalidKnob {
                knob: knob.to_string(),
                reason: "coordinates must be finite".to_string(),
            });
        }
    }
    let config = config.clamped();
    let channel = config.channel;
    let pattern_x = config.pattern_half_size[0] as i32;
    let pattern_y = config.pattern_half_size[1] as i32;
    let search_x = config.search_half_size[0] as i32;
    let search_y = config.search_half_size[1] as i32;
    let pattern_width = (pattern_x * 2 + 1) as usize;
    let pattern_height = (pattern_y * 2 + 1) as usize;

    // Build the bilinearly sampled reference template.
    let mut template_values = Vec::with_capacity(pattern_width * pattern_height);
    for dy in -pattern_y..=pattern_y {
        for dx in -pattern_x..=pattern_x {
            let sample = sample_scalar_bilinear(
                reference,
                channel,
                f64::from(ref_pos[0]) + f64::from(dx),
                f64::from(ref_pos[1]) + f64::from(dy),
            )?;
            template_values.push(sample);
        }
    }
    let Some(template) = build_template(template_values, pattern_width, pattern_height) else {
        return Ok(TrackMatchResult {
            position: initial_guess,
            confidence: 0.0,
            low_confidence: true,
        });
    };

    let range_x = search_x + pattern_x + 1;
    let range_y = search_y + pattern_y + 1;
    let base_x = rounded_i32(f64::from(initial_guess[0]));
    let base_y = rounded_i32(f64::from(initial_guess[1]));
    // Extra margin leaves room for coarse refinement and parabolic neighbors.
    let margin_x = range_x + pattern_x + 8;
    let margin_y = range_y + pattern_y + 8;
    let field_width = (margin_x * 2 + 1) as usize;
    let field_height = (margin_y * 2 + 1) as usize;
    let origin_x = base_x.saturating_sub(margin_x);
    let origin_y = base_y.saturating_sub(margin_y);
    let field = sample_scalar_field(
        target,
        channel,
        origin_x,
        origin_y,
        field_width,
        field_height,
    )?;
    let prefix = PrefixSums::build(&field.data, field_width, field_height);

    let score_full_at = |center_x: i32, center_y: i32| -> f64 {
        let left = (center_x - pattern_x) - field.origin_x;
        let bottom = (center_y - pattern_y) - field.origin_y;
        score_patch(&template, &prefix, &field, left, bottom)
    };

    let mut best_cx = base_x;
    let mut best_cy = base_y;
    let mut best_score = f64::NEG_INFINITY;

    let use_pyramid = config.search_half_size[0] >= 16 || config.search_half_size[1] >= 16;
    if use_pyramid {
        let coarse_range_x = range_x / 2;
        let coarse_range_y = range_y / 2;
        let coarse_pattern_x = (pattern_x / 2).max(2);
        let coarse_pattern_y = (pattern_y / 2).max(2);
        let coarse_template_width = (coarse_pattern_x * 2 + 1) as usize;
        let coarse_template_height = (coarse_pattern_y * 2 + 1) as usize;
        let coarse_margin_x = coarse_range_x + coarse_pattern_x + 2;
        let coarse_margin_y = coarse_range_y + coarse_pattern_y + 2;
        let coarse_width = (coarse_margin_x * 2 + 1) as usize;
        let coarse_height = (coarse_margin_y * 2 + 1) as usize;

        // 2x box downsample of the full-resolution target field.
        let mut coarse_data = Vec::with_capacity(coarse_width * coarse_height);
        for gy in -coarse_margin_y..=coarse_margin_y {
            for gx in -coarse_margin_x..=coarse_margin_x {
                let full_x = gx * 2 + margin_x;
                let full_y = gy * 2 + margin_y;
                let mut sum = 0.0;
                for (sx, sy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let ix = full_x + sx;
                    let iy = full_y + sy;
                    if ix >= 0
                        && iy >= 0
                        && (ix as usize) < field_width
                        && (iy as usize) < field_height
                    {
                        sum += field.data[iy as usize * field_width + ix as usize];
                    }
                }
                coarse_data.push(sum * 0.25);
            }
        }
        let coarse_field = ScalarField {
            origin_x: -coarse_margin_x,
            origin_y: -coarse_margin_y,
            width: coarse_width,
            height: coarse_height,
            data: coarse_data,
        };
        let coarse_prefix = PrefixSums::build(&coarse_field.data, coarse_width, coarse_height);

        // 2x box-downsampled reference template.
        let mut coarse_template_values =
            Vec::with_capacity(coarse_template_width * coarse_template_height);
        for cdy in -coarse_pattern_y..=coarse_pattern_y {
            for cdx in -coarse_pattern_x..=coarse_pattern_x {
                let base_sample_x = f64::from(ref_pos[0]) + f64::from(cdx * 2);
                let base_sample_y = f64::from(ref_pos[1]) + f64::from(cdy * 2);
                let mut sum = 0.0;
                for (sx, sy) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                    sum += sample_scalar_bilinear(
                        reference,
                        channel,
                        base_sample_x + sx,
                        base_sample_y + sy,
                    )?;
                }
                coarse_template_values.push(sum * 0.25);
            }
        }

        if let Some(coarse_template) = build_template(
            coarse_template_values,
            coarse_template_width,
            coarse_template_height,
        ) {
            let mut peaks: Vec<(f64, i32, i32)> = Vec::new();
            for gy in -coarse_range_y..=coarse_range_y {
                for gx in -coarse_range_x..=coarse_range_x {
                    let half_w = (coarse_template_width / 2) as i32;
                    let half_h = (coarse_template_height / 2) as i32;
                    let left = (gx - half_w) - coarse_field.origin_x;
                    let bottom = (gy - half_h) - coarse_field.origin_y;
                    let score = score_patch(
                        &coarse_template,
                        &coarse_prefix,
                        &coarse_field,
                        left,
                        bottom,
                    );
                    peaks.push((score, gx, gy));
                }
            }
            peaks.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut selected: Vec<(i32, i32)> = Vec::new();
            for &(_, gx, gy) in &peaks {
                let distinct = selected.iter().all(|&(px, py)| {
                    let dx = i64::from(gx) - i64::from(px);
                    let dy = i64::from(gy) - i64::from(py);
                    dx * dx + dy * dy >= 4
                });
                if distinct {
                    selected.push((gx, gy));
                    if selected.len() == 3 {
                        break;
                    }
                }
            }
            for (gx, gy) in selected {
                let coarse_center_x = base_x.saturating_add(gx * 2);
                let coarse_center_y = base_y.saturating_add(gy * 2);
                for dy in -4..=4 {
                    for dx in -4..=4 {
                        let cx = coarse_center_x.saturating_add(dx);
                        let cy = coarse_center_y.saturating_add(dy);
                        let score = score_full_at(cx, cy);
                        if score > best_score {
                            best_score = score;
                            best_cx = cx;
                            best_cy = cy;
                        }
                    }
                }
            }
        }
    }

    if best_score == f64::NEG_INFINITY {
        for dy in -range_y..=range_y {
            let cy = base_y.saturating_add(dy);
            for dx in -range_x..=range_x {
                let cx = base_x.saturating_add(dx);
                let score = score_full_at(cx, cy);
                if score > best_score {
                    best_score = score;
                    best_cx = cx;
                    best_cy = cy;
                }
            }
        }
    }

    if !best_score.is_finite() {
        return Ok(TrackMatchResult {
            position: initial_guess,
            confidence: 0.0,
            low_confidence: true,
        });
    }

    let left_score = score_full_at(best_cx - 1, best_cy);
    let right_score = score_full_at(best_cx + 1, best_cy);
    let bottom_score = score_full_at(best_cx, best_cy - 1);
    let top_score = score_full_at(best_cx, best_cy + 1);

    let denom_x = left_score - 2.0 * best_score + right_score;
    let sub_x = if denom_x.is_finite() && denom_x < -1e-9 {
        ((left_score - right_score) / (2.0 * denom_x)).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let denom_y = bottom_score - 2.0 * best_score + top_score;
    let sub_y = if denom_y.is_finite() && denom_y < -1e-9 {
        ((bottom_score - top_score) / (2.0 * denom_y)).clamp(-0.5, 0.5)
    } else {
        0.0
    };

    let confidence = if best_score.is_finite() {
        best_score.clamp(0.0, 1.0) as f32
    } else {
        0.0
    };
    let low_confidence = !confidence.is_finite() || confidence < config.min_confidence;
    let x = f64::from(best_cx) + sub_x;
    let y = f64::from(best_cy) + sub_y;
    if !x.is_finite() || !y.is_finite() {
        return Ok(TrackMatchResult {
            position: initial_guess,
            confidence: 0.0,
            low_confidence: true,
        });
    }
    Ok(TrackMatchResult {
        position: [x as f32, y as f32],
        confidence,
        low_confidence,
    })
}

fn finite_sample(point: &TrackPointSample) -> bool {
    point.reference.iter().all(|value| value.is_finite())
        && point.current.iter().all(|value| value.is_finite())
        && (point.use_translate || point.use_rotate || point.use_scale)
}

/// Solves a 2D similarity (translation, rotation, uniform scale) from tracked
/// reference/current point pairs using centered Procrustes math in `f64`.
///
/// Component flags on each point choose which motion terms it contributes to.
/// Returns `None` when no finite enabled points are supplied.
pub fn solve_tracker_similarity(points: &[TrackPointSample]) -> Option<TrackerSimilarityParams> {
    let valid: Vec<&TrackPointSample> =
        points.iter().filter(|point| finite_sample(point)).collect();
    if valid.is_empty() {
        return None;
    }
    let t_pts: Vec<&TrackPointSample> = valid
        .iter()
        .copied()
        .filter(|point| point.use_translate)
        .collect();
    let r_pts: Vec<&TrackPointSample> = valid
        .iter()
        .copied()
        .filter(|point| point.use_rotate)
        .collect();
    let s_pts: Vec<&TrackPointSample> = valid
        .iter()
        .copied()
        .filter(|point| point.use_scale)
        .collect();
    let rs_pts: Vec<&TrackPointSample> = valid
        .iter()
        .copied()
        .filter(|point| point.use_rotate || point.use_scale)
        .collect();

    let centroid = |subset: &[&TrackPointSample]| -> Option<([f64; 2], [f64; 2])> {
        if subset.is_empty() {
            return None;
        }
        let count = subset.len() as f64;
        let mut ref_mean = [0.0f64; 2];
        let mut cur_mean = [0.0f64; 2];
        for point in subset {
            ref_mean[0] += f64::from(point.reference[0]);
            ref_mean[1] += f64::from(point.reference[1]);
            cur_mean[0] += f64::from(point.current[0]);
            cur_mean[1] += f64::from(point.current[1]);
        }
        ref_mean[0] /= count;
        ref_mean[1] /= count;
        cur_mean[0] /= count;
        cur_mean[1] /= count;
        Some((ref_mean, cur_mean))
    };

    let t_means = centroid(&t_pts);
    let rs_means = centroid(&rs_pts);
    let overall_means = centroid(&valid);

    let translate = if let Some((ref_mean, cur_mean)) = t_means {
        [cur_mean[0] - ref_mean[0], cur_mean[1] - ref_mean[1]]
    } else {
        [0.0, 0.0]
    };

    let sum_centered =
        |subset: &[&TrackPointSample], means: ([f64; 2], [f64; 2])| -> (f64, f64, f64) {
            let (ref_mean, cur_mean) = means;
            let mut sum_ref_sq = 0.0f64;
            let mut real = 0.0f64;
            let mut imag = 0.0f64;
            for point in subset {
                let rx = f64::from(point.reference[0]) - ref_mean[0];
                let ry = f64::from(point.reference[1]) - ref_mean[1];
                let cx = f64::from(point.current[0]) - cur_mean[0];
                let cy = f64::from(point.current[1]) - cur_mean[1];
                sum_ref_sq += rx * rx + ry * ry;
                real += cx * rx + cy * ry;
                imag += cy * rx - cx * ry;
            }
            (sum_ref_sq, real, imag)
        };

    let any_rotate = !r_pts.is_empty();
    let any_scale = !s_pts.is_empty();
    let sets_differ = rs_pts
        .iter()
        .any(|point| point.use_rotate != point.use_scale);

    let mut rotation = 0.0f64;
    let mut scale = 1.0f64;
    if let Some(default_rs_means) = rs_means {
        if sets_differ && any_rotate && any_scale && r_pts.len() >= 2 && s_pts.len() >= 2 {
            if let Some(r_means) = centroid(&r_pts) {
                let (sum_ref_sq, real, imag) = sum_centered(&r_pts, r_means);
                if sum_ref_sq > 1e-12 {
                    let candidate = imag.atan2(real);
                    if candidate.is_finite() {
                        rotation = candidate;
                    }
                }
            }
            if let Some(s_means) = centroid(&s_pts) {
                let (sum_ref_sq, real, imag) = sum_centered(&s_pts, s_means);
                if sum_ref_sq > 1e-12 {
                    let sin = rotation.sin();
                    let cos = rotation.cos();
                    let aligned_real = real * cos + imag * sin;
                    let candidate = aligned_real / sum_ref_sq;
                    if candidate.is_finite() {
                        scale = candidate.clamp(0.01, 100.0);
                    }
                }
            }
        } else {
            let (sum_ref_sq, real, imag) = sum_centered(&rs_pts, default_rs_means);
            if sum_ref_sq > 1e-12 {
                if any_rotate && any_scale {
                    let magnitude = real.hypot(imag);
                    let candidate = magnitude / sum_ref_sq;
                    if candidate.is_finite() {
                        scale = candidate.clamp(0.01, 100.0);
                        let angle = imag.atan2(real);
                        if angle.is_finite() {
                            rotation = angle;
                        }
                    }
                } else if any_scale {
                    let candidate = real / sum_ref_sq;
                    if candidate.is_finite() {
                        scale = candidate.clamp(0.01, 100.0);
                    }
                } else if any_rotate {
                    let angle = imag.atan2(real);
                    if angle.is_finite() {
                        rotation = angle;
                    }
                }
            }
        }
    }
    if !rotation.is_finite() {
        rotation = 0.0;
    }
    if !scale.is_finite() {
        scale = 1.0;
    }
    scale = scale.clamp(0.01, 100.0);

    let center = if let Some((ref_mean, _)) = t_means {
        ref_mean
    } else if let Some((ref_mean, _)) = rs_means {
        ref_mean
    } else if let Some((ref_mean, _)) = overall_means {
        ref_mean
    } else {
        [0.0, 0.0]
    };

    Some(TrackerSimilarityParams {
        translate: [translate[0] as f32, translate[1] as f32],
        rotate_deg: rotation.to_degrees() as f32,
        scale: scale as f32,
        center: [center[0] as f32, center[1] as f32],
    })
}

fn similarity_matrix(params: &TrackerSimilarityParams) -> Mat3x3 {
    let center = params.center;
    let translation_x = center[0] + params.translate[0];
    let translation_y = center[1] + params.translate[1];
    Mat3x3::translate(translation_x, translation_y)
        .mul(&Mat3x3::rotate(params.rotate_deg.to_radians()))
        .mul(&Mat3x3::scale(params.scale, params.scale))
        .mul(&Mat3x3::translate(-center[0], -center[1]))
}

fn finite_quad_points(points: &[TrackPointSample]) -> Vec<TrackPointSample> {
    points
        .iter()
        .copied()
        .filter(|point| {
            point.reference.iter().all(|value| value.is_finite())
                && point.current.iter().all(|value| value.is_finite())
        })
        .collect()
}

/// Solves the transform matrix for a [`TrackerTransformMode`].
///
/// Match-move modes map reference coordinates to current coordinates;
/// stabilize modes apply the projective inverse. Corner-pin modes use the
/// first four valid track points when non-degenerate and fall back to the
/// similarity solver otherwise.
pub fn solve_tracker_matrix(
    points: &[TrackPointSample],
    mode: TrackerTransformMode,
) -> Option<Mat3x3> {
    if mode == TrackerTransformMode::None {
        return Some(Mat3x3::identity());
    }
    match mode {
        TrackerTransformMode::None => Some(Mat3x3::identity()),
        TrackerTransformMode::MatchMove => {
            let params = solve_tracker_similarity(points)?;
            Some(similarity_matrix(&params))
        }
        TrackerTransformMode::Stabilize => {
            let params = solve_tracker_similarity(points)?;
            similarity_matrix(&params).inverse_projective()
        }
        TrackerTransformMode::CornerPinMatch | TrackerTransformMode::CornerPinStabilize => {
            let quad_points = finite_quad_points(points);
            let forward_homography = if quad_points.len() >= 4 {
                let ref_quad = [
                    quad_points[0].reference,
                    quad_points[1].reference,
                    quad_points[2].reference,
                    quad_points[3].reference,
                ];
                let cur_quad = [
                    quad_points[0].current,
                    quad_points[1].current,
                    quad_points[2].current,
                    quad_points[3].current,
                ];
                if mode == TrackerTransformMode::CornerPinMatch {
                    Mat3x3::from_quad_to_quad(ref_quad, cur_quad)
                } else {
                    Mat3x3::from_quad_to_quad(cur_quad, ref_quad)
                }
            } else {
                None
            };
            if let Some(matrix) = forward_homography {
                return Some(matrix);
            }
            // Fallback to similarity for fewer than four points or a singular
            // / collinear quad.
            let params = solve_tracker_similarity(&quad_points)?;
            let matrix = similarity_matrix(&params);
            if mode == TrackerTransformMode::CornerPinStabilize {
                matrix.inverse_projective()
            } else {
                Some(matrix)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::{
        BBox, Channel, ChannelPlane, EdgeMode, Format, GpuResidentRgba, TILE_PIXELS, TILE_SIZE,
        TileBuffer, TileCoord, shared_test_engine,
    };

    fn pattern_value(x: f64, y: f64) -> f64 {
        let a = (x * 0.19 + y * 0.07).sin() * (y * 0.15 - x * 0.04).cos();
        let b = (x * 0.06 - y * 0.11 + 0.7).sin() * (x * 0.08 + y * 0.05 + 1.3).cos();
        let c = (-((x - 140.0).powi(2) + (y - 120.0).powi(2)) / 900.0).exp();
        0.5 + 0.22 * a + 0.20 * b + 0.25 * c
    }

    fn patterned_raster(
        name: &str,
        width: u32,
        height: u32,
        shift_x: f64,
        shift_y: f64,
        gain: f64,
        offset: f64,
    ) -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new(name, width, height, 1.0),
            BBox::new(0, 0, width as i32, height as i32),
            EdgeMode::BlackOutside,
        );
        let tile_side = TILE_SIZE as usize;
        let mut tiles: Vec<Vec<f32>> = Vec::new();
        let tiles_x = width.div_ceil(TILE_SIZE) as usize;
        let tiles_y = height.div_ceil(TILE_SIZE) as usize;
        for _ in 0..tiles_x.saturating_mul(tiles_y) {
            tiles.push(vec![0.0; TILE_PIXELS]);
        }
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                let tx = (x as u32 / TILE_SIZE) as usize;
                let ty = (y as u32 / TILE_SIZE) as usize;
                let lx = (x as u32 % TILE_SIZE) as usize;
                let ly = (y as u32 % TILE_SIZE) as usize;
                let value = pattern_value(f64::from(x) - shift_x, f64::from(y) - shift_y);
                let value = (gain * value + offset) as f32;
                tiles[ty * tiles_x + tx][ly * tile_side + lx] = value;
            }
        }
        for (index, data) in tiles.into_iter().enumerate() {
            let tx = (index % tiles_x) as i32;
            let ty = (index / tiles_x) as i32;
            let coord = TileCoord::new(tx, ty);
            let buffer =
                Arc::new(TileBuffer::from_vec(data, None).expect("pattern tile within budget"));
            for channel in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ] {
                let mut plane = ChannelPlane::new();
                plane.insert(coord, Arc::clone(&buffer));
                raster.insert_channel(channel, plane);
            }
        }
        raster
    }

    fn flat_raster(width: u32, height: u32, value: f32) -> Raster2D {
        let mut raster = Raster2D::new(
            Format::new("flat", width, height, 1.0),
            BBox::new(0, 0, width as i32, height as i32),
            EdgeMode::BlackOutside,
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            plane.insert(
                TileCoord::new(0, 0),
                Arc::new(TileBuffer::new_uniform(value)),
            );
            raster.insert_channel(channel, plane);
        }
        raster
    }

    #[test]
    fn tracker_enums_round_trip_canonical_names() {
        for channel in TrackChannel::ALL {
            assert_eq!(TrackChannel::from_name(channel.as_str()), Some(channel));
        }
        for mode in TrackerTransformMode::ALL {
            assert_eq!(TrackerTransformMode::from_name(mode.as_str()), Some(mode));
        }
        for mode in TrackPatternMode::ALL {
            assert_eq!(TrackPatternMode::from_name(mode.as_str()), Some(mode));
        }
        assert_eq!(TrackChannel::default(), TrackChannel::Luminance);
        assert_eq!(TrackerTransformMode::default(), TrackerTransformMode::None);
        assert_eq!(TrackPatternMode::default(), TrackPatternMode::Keyframe);
    }

    #[test]
    fn track_patch_matches_integer_translation() {
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let target = patterned_raster("target", 256, 256, 11.0, -7.0, 1.0, 0.0);
        let result = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &target,
            [128.0, 128.0],
            &TrackPatchConfig::default(),
        )
        .expect("integer translation track");
        assert!((result.position[0] - 139.0).abs() < 0.08, "{result:?}");
        assert!((result.position[1] - 121.0).abs() < 0.08, "{result:?}");
        assert!(result.confidence > 0.95, "{result:?}");
        assert!(!result.low_confidence, "{result:?}");
    }

    #[test]
    fn track_patch_recovers_fractional_translation_with_subpixel_precision() {
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let target = patterned_raster("target", 256, 256, 6.35, -4.70, 1.0, 0.0);
        let result = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &target,
            [128.0, 128.0],
            &TrackPatchConfig::default(),
        )
        .expect("fractional translation track");
        let expected = [128.0 + 6.35, 128.0 - 4.70];
        assert!(
            (result.position[0] - expected[0]).abs() < 0.12,
            "x error too large: {result:?}"
        );
        assert!(
            (result.position[1] - expected[1]).abs() < 0.12,
            "y error too large: {result:?}"
        );
        assert!(result.confidence > 0.95, "{result:?}");
        assert!(!result.low_confidence, "{result:?}");
    }

    #[test]
    fn track_patch_is_invariant_to_gain_and_offset() {
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let target = patterned_raster("target", 256, 256, 6.35, -4.70, 1.5, 0.1);
        let result = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &target,
            [128.0, 128.0],
            &TrackPatchConfig::default(),
        )
        .expect("gain-invariant track");
        let expected = [128.0 + 6.35, 128.0 - 4.70];
        assert!(
            (result.position[0] - expected[0]).abs() < 0.15,
            "x error too large: {result:?}"
        );
        assert!(
            (result.position[1] - expected[1]).abs() < 0.15,
            "y error too large: {result:?}"
        );
        assert!(result.confidence > 0.95, "{result:?}");
        assert!(!result.low_confidence, "{result:?}");
    }

    #[test]
    fn track_patch_pyramid_handles_large_offset() {
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let target = patterned_raster("target", 256, 256, 28.4, -22.6, 1.0, 0.0);
        let config = TrackPatchConfig {
            search_half_size: [40, 40],
            ..Default::default()
        };
        let result = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &target,
            [128.0, 128.0],
            &config,
        )
        .expect("pyramid track");
        let expected = [128.0 + 28.4, 128.0 - 22.6];
        assert!(
            (result.position[0] - expected[0]).abs() < 0.18,
            "x error too large: {result:?}"
        );
        assert!(
            (result.position[1] - expected[1]).abs() < 0.18,
            "y error too large: {result:?}"
        );
        assert!(result.confidence > 0.9, "{result:?}");
    }

    #[test]
    fn flat_template_returns_low_confidence_at_initial_guess() {
        let reference = flat_raster(64, 64, 0.4);
        let target = patterned_raster("target", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let initial = [33.5, 29.25];
        let result = track_patch_between_rasters(
            &reference,
            [32.0, 32.0],
            &target,
            initial,
            &TrackPatchConfig::default(),
        )
        .expect("flat template still returns a result");
        assert_eq!(result.position, initial);
        assert_eq!(result.confidence, 0.0);
        assert!(result.low_confidence);
        assert!(result.position.iter().all(|value| value.is_finite()));

        let flat_target = flat_raster(256, 256, 0.2);
        let textured = patterned_raster("textured", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let result = track_patch_between_rasters(
            &textured,
            [128.0, 128.0],
            &flat_target,
            [128.0, 128.0],
            &TrackPatchConfig::default(),
        )
        .expect("flat target still returns a result");
        assert_eq!(result.confidence, 0.0);
        assert!(result.low_confidence);
        assert!(result.position.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn track_patch_propagates_unreadable_gpu_resident_errors() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping unreadable tracker tile test");
            return;
        };
        let device = engine.device_arc();
        let queue = engine.queue_arc();
        let small_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unreadable-tracker-buffer"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba = Arc::new(
            GpuResidentRgba::new(Arc::new(small_buffer), device, queue, None)
                .expect("small gpu-resident tile constructs"),
        );
        let mut target = Raster2D::new(
            Format::new("unreadable-tracker", 64, 64, 1.0),
            BBox::new(0, 0, 64, 64),
            EdgeMode::BlackOutside,
        );
        let mut red = ChannelPlane::new();
        red.insert(
            TileCoord::new(0, 0),
            Arc::new(
                TileBuffer::from_gpu_resident(Arc::clone(&rgba), 0, None)
                    .expect("gpu-resident tracker tile"),
            ),
        );
        target.insert_channel(Channel::RgbaRed, red);
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0, 1.0, 0.0);
        let result = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &target,
            [32.0, 32.0],
            &TrackPatchConfig::default(),
        );
        assert!(
            result.is_err(),
            "tracking must propagate unreadable GPU-resident tile errors"
        );
    }

    #[test]
    fn similarity_solves_single_point_translation() {
        let points = [TrackPointSample {
            reference: [10.0, 20.0],
            current: [17.5, 14.0],
            use_translate: true,
            use_rotate: false,
            use_scale: false,
        }];
        let params = solve_tracker_similarity(&points).expect("translation params");
        assert!((params.translate[0] - 7.5).abs() < 1e-4, "{params:?}");
        assert!((params.translate[1] + 6.0).abs() < 1e-4, "{params:?}");
        assert!((params.rotate_deg - 0.0).abs() < 1e-4, "{params:?}");
        assert!((params.scale - 1.0).abs() < 1e-4, "{params:?}");
        assert!((params.center[0] - 10.0).abs() < 1e-4, "{params:?}");
        assert!((params.center[1] - 20.0).abs() < 1e-4, "{params:?}");

        let matrix = solve_tracker_matrix(&points, TrackerTransformMode::MatchMove)
            .expect("match move matrix");
        let (x, y) = matrix.transform_point(10.0, 20.0);
        assert!((x - 17.5).abs() < 1e-4 && (y - 14.0).abs() < 1e-4);
        let inverse = solve_tracker_matrix(&points, TrackerTransformMode::Stabilize)
            .expect("stabilize matrix");
        let (x, y) = inverse.transform_point(17.5, 14.0);
        assert!((x - 10.0).abs() < 1e-4 && (y - 20.0).abs() < 1e-4);
    }

    #[test]
    fn similarity_solves_two_point_rotation_and_scale() {
        let center = [80.0f64, 60.0f64];
        let angle = 15.0f64.to_radians();
        let scale = 1.25f64;
        let translation = [3.0f64, -2.0f64];
        let map = |point: [f64; 2]| -> [f32; 2] {
            let dx = point[0] - center[0];
            let dy = point[1] - center[1];
            let rx = (dx * angle.cos() - dy * angle.sin()) * scale + center[0] + translation[0];
            let ry = (dx * angle.sin() + dy * angle.cos()) * scale + center[1] + translation[1];
            [rx as f32, ry as f32]
        };
        let reference = [[40.0f64, 50.0f64], [120.0f64, 70.0f64]];
        let points = [
            TrackPointSample {
                reference: [reference[0][0] as f32, reference[0][1] as f32],
                current: map(reference[0]),
                use_translate: true,
                use_rotate: true,
                use_scale: true,
            },
            TrackPointSample {
                reference: [reference[1][0] as f32, reference[1][1] as f32],
                current: map(reference[1]),
                use_translate: true,
                use_rotate: true,
                use_scale: true,
            },
        ];
        let params = solve_tracker_similarity(&points).expect("similarity params");
        assert!((params.rotate_deg - 15.0).abs() < 1e-3, "{params:?}");
        assert!((params.scale - 1.25).abs() < 1e-4, "{params:?}");
        let matrix = solve_tracker_matrix(&points, TrackerTransformMode::MatchMove)
            .expect("match move matrix");
        for point in &points {
            let (x, y) = matrix.transform_point(point.reference[0], point.reference[1]);
            assert!(
                (x - point.current[0]).abs() < 1e-3,
                "{x} vs {:?}",
                point.current
            );
            assert!(
                (y - point.current[1]).abs() < 1e-3,
                "{y} vs {:?}",
                point.current
            );
        }
    }

    #[test]
    fn corner_pin_match_and_stabilize_round_trip_identity() {
        let refs = [[20.0, 20.0], [100.0, 25.0], [96.0, 98.0], [15.0, 90.0]];
        let curs = [[28.0, 18.0], [112.0, 30.0], [102.0, 112.0], [12.0, 88.0]];
        let points: Vec<TrackPointSample> = refs
            .iter()
            .zip(curs.iter())
            .map(|(&reference, &current)| TrackPointSample {
                reference,
                current,
                use_translate: true,
                use_rotate: true,
                use_scale: true,
            })
            .collect();
        let match_matrix = solve_tracker_matrix(&points, TrackerTransformMode::CornerPinMatch)
            .expect("corner pin match matrix");
        let stabilize_matrix =
            solve_tracker_matrix(&points, TrackerTransformMode::CornerPinStabilize)
                .expect("corner pin stabilize matrix");
        for (reference, current) in refs.iter().zip(curs.iter()) {
            let moved = match_matrix
                .project_point(reference[0], reference[1])
                .expect("mapped reference corner");
            assert!(
                (moved[0] - current[0]).abs() < 1e-3,
                "{moved:?} vs {current:?}"
            );
            assert!(
                (moved[1] - current[1]).abs() < 1e-3,
                "{moved:?} vs {current:?}"
            );
            let restored = match_matrix
                .project_point(reference[0], reference[1])
                .and_then(|point| stabilize_matrix.project_point(point[0], point[1]))
                .expect("round-trip corner");
            assert!(
                (restored[0] - reference[0]).abs() < 1e-3
                    && (restored[1] - reference[1]).abs() < 1e-3,
                "{restored:?} vs {reference:?}"
            );
        }
        let composite = stabilize_matrix.mul(&match_matrix);
        for reference in refs {
            let point = composite
                .project_point(reference[0], reference[1])
                .expect("identity composite");
            assert!(
                (point[0] - reference[0]).abs() < 1e-3 && (point[1] - reference[1]).abs() < 1e-3,
                "{point:?} vs {reference:?}"
            );
        }
    }

    #[test]
    fn corner_pin_collinear_points_fall_back_to_similarity() {
        let refs = [[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]];
        let curs = [[5.0, 2.0], [16.0, 2.0], [27.0, 2.0], [38.0, 2.0]];
        let points: Vec<TrackPointSample> = refs
            .iter()
            .zip(curs.iter())
            .map(|(&reference, &current)| TrackPointSample {
                reference,
                current,
                use_translate: true,
                use_rotate: true,
                use_scale: true,
            })
            .collect();
        let matrix = solve_tracker_matrix(&points, TrackerTransformMode::CornerPinMatch)
            .expect("collinear corners should fall back to similarity");
        for (reference, current) in refs.iter().zip(curs.iter()) {
            let (x, y) = matrix.transform_point(reference[0], reference[1]);
            assert!((x - current[0]).abs() < 1e-3, "{x} vs {current:?}");
            assert!((y - current[1]).abs() < 1e-3, "{y} vs {current:?}");
        }
    }
    #[test]
    fn track_patch_rejects_non_finite_coordinates() {
        let reference = flat_raster(64, 64, 0.4);
        let target = flat_raster(64, 64, 0.4);
        let config = TrackPatchConfig::default();
        let cases = [
            ([f32::NAN, 32.0], [32.0, 32.0], "ref_pos"),
            ([32.0, f32::INFINITY], [32.0, 32.0], "ref_pos"),
            ([32.0, 32.0], [f32::NEG_INFINITY, 32.0], "initial_guess"),
            ([32.0, 32.0], [32.0, f32::NAN], "initial_guess"),
        ];
        for (ref_pos, initial_guess, expected_knob) in cases {
            let error =
                track_patch_between_rasters(&reference, ref_pos, &target, initial_guess, &config)
                    .expect_err("non-finite coordinates must be rejected");
            match error {
                NodeError::InvalidKnob { knob, .. } => assert_eq!(knob, expected_knob),
                other => panic!("expected InvalidKnob, got {other:?}"),
            }
        }
    }

    #[test]
    fn track_patch_handles_large_pedestal_with_subpixel_precision() {
        let reference = patterned_raster("reference", 256, 256, 0.0, 0.0, 1.0, 10000.0);
        let target = patterned_raster("target", 256, 256, 6.35, -4.70, 1.0, 10000.0);
        let result = track_patch_between_rasters(
            &reference,
            [128.0, 128.0],
            &target,
            [128.0, 128.0],
            &TrackPatchConfig::default(),
        )
        .expect("pedestal track");
        let expected = [128.0 + 6.35, 128.0 - 4.70];
        assert!(
            (result.position[0] - expected[0]).abs() < 0.12,
            "x error too large: {result:?}"
        );
        assert!(
            (result.position[1] - expected[1]).abs() < 0.12,
            "y error too large: {result:?}"
        );
        assert!(result.confidence > 0.95, "{result:?}");
        assert!(!result.low_confidence, "{result:?}");
    }

    #[test]
    fn similarity_solves_mixed_translation_and_rotation_scale_flags() {
        let t_ref = [[10.0f64, 10.0], [30.0, 20.0]];
        let t_cur = [[17.0f64, 6.0], [37.0, 16.0]];
        let center = [200.0f64, 150.0];
        let angle = 20.0f64.to_radians();
        let scale = 1.2f64;
        let rs_ref = [[180.0f64, 140.0], [220.0, 150.0], [200.0, 170.0]];
        let map = |point: [f64; 2]| -> [f32; 2] {
            let dx = point[0] - center[0];
            let dy = point[1] - center[1];
            let rx = (dx * angle.cos() - dy * angle.sin()) * scale + center[0];
            let ry = (dx * angle.sin() + dy * angle.cos()) * scale + center[1];
            [rx as f32, ry as f32]
        };
        let mut points = Vec::new();
        for index in 0..t_ref.len() {
            points.push(TrackPointSample {
                reference: [t_ref[index][0] as f32, t_ref[index][1] as f32],
                current: [t_cur[index][0] as f32, t_cur[index][1] as f32],
                use_translate: true,
                use_rotate: false,
                use_scale: false,
            });
        }
        for point in rs_ref {
            points.push(TrackPointSample {
                reference: [point[0] as f32, point[1] as f32],
                current: map(point),
                use_translate: false,
                use_rotate: true,
                use_scale: true,
            });
        }
        let params = solve_tracker_similarity(&points).expect("mixed similarity params");
        assert!((params.translate[0] - 7.0).abs() < 1e-3, "{params:?}");
        assert!((params.translate[1] + 4.0).abs() < 1e-3, "{params:?}");
        assert!((params.rotate_deg - 20.0).abs() < 1e-3, "{params:?}");
        assert!((params.scale - 1.2).abs() < 1e-4, "{params:?}");
        assert!((params.center[0] - 20.0).abs() < 1e-3, "{params:?}");
        assert!((params.center[1] - 15.0).abs() < 1e-3, "{params:?}");
    }
}
