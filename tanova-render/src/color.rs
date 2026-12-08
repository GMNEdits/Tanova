//! Pure-Rust color-space transforms and Adobe `.cube` LUT support.
//!
//! [`ColorSpace`] converts between the working Linear sRGB / Rec.709 space and
//! the display or camera encodings Tanova ships with. [`CubeLut`] parses Adobe
//! Cube 1.0 1D and 3D LUT files and interpolates them without any external
//! dependency.
//!
//! Both raster helpers mirror `grade_raster`: non-RGBA AOV planes survive by
//! `Arc` clone, constant tiles collapse with zero governor permits, and the
//! optional mask blends the transformed pixel back over the source.

use std::path::Path;
use std::sync::Arc;

use tanova_kernel::{MemoryGovernor, NodeError};

use crate::coords::{TILE_PIXELS, TILE_SIZE, TileCoord};
use crate::ops::{is_rgba_channel, mask_value, rgba_at, uniform_mask_value, uniform_rgba};
use crate::pool::{parallel_map_ordered, worker_thread_count};
use crate::tile::{Channel, ChannelPlane, Raster2D, TileBuffer};

/// Working color-space encodings understood by the pure-Rust pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ColorSpace {
    /// Linear sRGB / Rec.709 (the pipeline working space).
    #[default]
    Linear,
    /// IEC 61966-2-1 sRGB.
    Srgb,
    /// ITU-R BT.709.
    Rec709,
    /// Kodak Cineon log.
    Cineon,
    /// ARRI ALEXA LogC3 (EI 800).
    LogC3,
    /// ACEScg (AP1 primaries, D60 white).
    AcesCg,
}

impl ColorSpace {
    /// Every supported color space in menu order.
    pub const ALL: &[ColorSpace] = &[
        Self::Linear,
        Self::Srgb,
        Self::Rec709,
        Self::Cineon,
        Self::LogC3,
        Self::AcesCg,
    ];

    /// Canonical display name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Srgb => "sRGB",
            Self::Rec709 => "Rec.709",
            Self::Cineon => "Cineon",
            Self::LogC3 => "LogC3",
            Self::AcesCg => "ACEScg",
        }
    }

    /// Parses a canonical name or a common alias, case-insensitively.
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(Self::Linear),
            "srgb" => Some(Self::Srgb),
            "rec709" | "rec.709" | "rec_709" => Some(Self::Rec709),
            "cineon" => Some(Self::Cineon),
            "logc" | "logc3" | "arri_logc3" => Some(Self::LogC3),
            "acescg" | "aces_cg" => Some(Self::AcesCg),
            _ => None,
        }
    }

    /// Converts `rgb` from `self` into the Linear working space.
    pub fn to_linear(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Linear => rgb,
            Self::Srgb => rgb.map(srgb_to_linear),
            Self::Rec709 => rgb.map(rec709_to_linear),
            Self::Cineon => rgb.map(cineon_to_linear),
            Self::LogC3 => rgb.map(logc3_to_linear),
            Self::AcesCg => mat3_mul(&ACESCG_TO_LINEAR_SRGB, rgb),
        }
    }

    /// Converts `rgb` from the Linear working space into `self`.
    pub fn from_linear(self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Self::Linear => rgb,
            Self::Srgb => rgb.map(srgb_from_linear),
            Self::Rec709 => rgb.map(rec709_from_linear),
            Self::Cineon => rgb.map(cineon_from_linear),
            Self::LogC3 => rgb.map(logc3_from_linear),
            Self::AcesCg => mat3_mul(&LINEAR_SRGB_TO_ACESCG, rgb),
        }
    }

    /// Converts `rgb` between two color spaces.
    pub fn convert_rgb(rgb: [f32; 3], from: ColorSpace, to: ColorSpace) -> [f32; 3] {
        if from == to {
            return rgb;
        }
        to.from_linear(from.to_linear(rgb))
    }
}

/// AP1 D60 ACEScg to Linear sRGB / Rec.709 D65, Bradford-adapted.
const ACESCG_TO_LINEAR_SRGB: [[f32; 3]; 3] = [
    [1.705051, -0.6217921, -0.0832588],
    [-0.1302564, 1.1408046, -0.0105483],
    [-0.0240033, -0.128969, 1.1529723],
];

/// Exact analytical inverse of [`ACESCG_TO_LINEAR_SRGB`].
const LINEAR_SRGB_TO_ACESCG: [[f32; 3]; 3] = [
    [0.6130974, 0.3395231, 0.0473795],
    [0.0701937, 0.9163539, 0.0134524],
    [0.0206156, 0.1095698, 0.8698146],
];

/// Kodak Cineon black offset for 95/685 code values and a 0.6 density range.
const CINEON_BLACK_OFFSET: f32 = 0.010_797_752;

/// ARRI ALEXA LogC3 EI 800 constants.
const LOGC3_CUT: f32 = 0.010_591;
const LOGC3_A: f32 = 5.555_556;
const LOGC3_B: f32 = 0.052_272;
const LOGC3_C: f32 = 0.247_19;
const LOGC3_D: f32 = 0.385_537;
const LOGC3_E: f32 = 5.367_655;
const LOGC3_F: f32 = 0.092_809;

/// IEC 61966-2-1 sRGB OETF (sign-preserving, so negatives stay finite).
fn srgb_from_linear(value: f32) -> f32 {
    let sign = value.signum();
    let magnitude = value.abs();
    if magnitude <= 0.003_130_8 {
        sign * (12.92 * magnitude)
    } else {
        sign * (1.055 * magnitude.powf(1.0 / 2.4) - 0.055)
    }
}

/// IEC 61966-2-1 sRGB EOTF (sign-preserving).
fn srgb_to_linear(value: f32) -> f32 {
    let sign = value.signum();
    let magnitude = value.abs();
    if magnitude <= 0.040_45 {
        sign * (magnitude / 12.92)
    } else {
        sign * ((magnitude + 0.055) / 1.055).powf(2.4)
    }
}

/// ITU-R BT.709 OETF (sign-preserving).
fn rec709_from_linear(value: f32) -> f32 {
    let sign = value.signum();
    let magnitude = value.abs();
    if magnitude < 0.018 {
        sign * (4.5 * magnitude)
    } else {
        sign * (1.099 * magnitude.powf(0.45) - 0.099)
    }
}

/// ITU-R BT.709 EOTF (sign-preserving).
fn rec709_to_linear(value: f32) -> f32 {
    let sign = value.signum();
    let magnitude = value.abs();
    if magnitude < 0.081 {
        sign * (magnitude / 4.5)
    } else {
        sign * ((magnitude + 0.099) / 1.099).powf(1.0 / 0.45)
    }
}

/// Kodak Cineon log encoding.
fn cineon_from_linear(value: f32) -> f32 {
    let lifted = (value * (1.0 - CINEON_BLACK_OFFSET) + CINEON_BLACK_OFFSET).max(1e-7);
    (685.0 + 300.0 * lifted.log10()) / 1023.0
}

/// Kodak Cineon log decoding.
fn cineon_to_linear(value: f32) -> f32 {
    let decoded = 10.0_f32.powf((value * 1023.0 - 685.0) / 300.0);
    (decoded - CINEON_BLACK_OFFSET) / (1.0 - CINEON_BLACK_OFFSET)
}

/// ARRI ALEXA LogC3 encoding.
fn logc3_from_linear(value: f32) -> f32 {
    if value > LOGC3_CUT {
        LOGC3_C * (LOGC3_A * value + LOGC3_B).log10() + LOGC3_D
    } else {
        LOGC3_E * value + LOGC3_F
    }
}

/// ARRI ALEXA LogC3 decoding.
fn logc3_to_linear(value: f32) -> f32 {
    if value > LOGC3_E * LOGC3_CUT + LOGC3_F {
        (10.0_f32.powf((value - LOGC3_D) / LOGC3_C) - LOGC3_B) / LOGC3_A
    } else {
        (value - LOGC3_F) / LOGC3_E
    }
}

/// Applies a 3x3 matrix to an RGB triplet.
fn mat3_mul(matrix: &[[f32; 3]; 3], rgb: [f32; 3]) -> [f32; 3] {
    [
        matrix[0][0] * rgb[0] + matrix[0][1] * rgb[1] + matrix[0][2] * rgb[2],
        matrix[1][0] * rgb[0] + matrix[1][1] * rgb[1] + matrix[1][2] * rgb[2],
        matrix[2][0] * rgb[0] + matrix[2][1] * rgb[1] + matrix[2][2] * rgb[2],
    ]
}

/// Parsed table of an Adobe Cube LUT.
#[derive(Debug, Clone, PartialEq)]
pub enum CubeLutKind {
    /// A 1D LUT with `size` entries, interpolated per channel.
    Lut1D {
        /// Number of table entries.
        size: usize,
        /// `size` RGB entries in file order.
        table: Vec<[f32; 3]>,
    },
    /// A 3D LUT with `size` points per axis, red varying fastest.
    Lut3D {
        /// Number of points per axis.
        size: usize,
        /// `size * size * size` RGB entries in Adobe red-fastest order.
        table: Vec<[f32; 3]>,
    },
}

/// An Adobe Cube 1.0 1D or 3D LUT.
#[derive(Debug, Clone, PartialEq)]
pub struct CubeLut {
    /// Optional `TITLE` header.
    pub title: Option<String>,
    /// Lowest input value per channel.
    pub domain_min: [f32; 3],
    /// Highest input value per channel.
    pub domain_max: [f32; 3],
    /// Parsed table.
    pub kind: CubeLutKind,
}

/// Interpolation within a 3D Cube lattice cell. Both modes use linear 1D sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LutInterpolation {
    Trilinear,
    Tetrahedral,
}

impl CubeLut {
    /// Parses Adobe Cube 1.0 text.
    ///
    /// Comments (`#`), blank lines, CRLF/LF, and a leading UTF-8 BOM are
    /// ignored. Sizes, domains, and table lengths are validated before the LUT
    /// is returned.
    pub fn parse(text: &str) -> Result<Self, String> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut title = None;
        let mut domain_min = [0.0_f32; 3];
        let mut domain_max = [1.0_f32; 3];
        let mut size_1d = None;
        let mut size_3d = None;
        let mut table = Vec::new();

        for (index, raw_line) in text.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }

            let keyword = line
                .split_whitespace()
                .next()
                .unwrap_or_default()
                .to_ascii_uppercase();
            let rest = line[keyword.len()..].trim();

            match keyword.as_str() {
                "TITLE" => {
                    let title_text = rest
                        .strip_prefix('"')
                        .and_then(|text| text.strip_suffix('"'))
                        .unwrap_or(rest);
                    title = Some(title_text.to_string());
                }
                "DOMAIN_MIN" => domain_min = parse_triplet(rest, index)?,
                "DOMAIN_MAX" => domain_max = parse_triplet(rest, index)?,
                "LUT_1D_SIZE" => size_1d = Some(parse_size(rest, 2, 65_536, index)?),
                "LUT_3D_SIZE" => size_3d = Some(parse_size(rest, 2, 256, index)?),
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    let (low, high) = parse_input_range(rest, index)?;
                    domain_min = [low; 3];
                    domain_max = [high; 3];
                }
                _ => {
                    let first = keyword.chars().next().unwrap_or(' ');
                    if first.is_ascii_alphabetic() || first == '_' {
                        return Err(format!("line {}: unknown keyword `{keyword}`", index + 1));
                    }
                    table.push(parse_triplet(line, index)?);
                }
            }
        }

        for (channel, (min, max)) in domain_min.iter().zip(domain_max.iter()).enumerate() {
            if *max <= *min {
                return Err(format!("domain max must exceed min on channel {channel}"));
            }
        }

        let kind = match (size_1d, size_3d) {
            (Some(_), Some(_)) => {
                return Err("cannot specify both LUT_1D_SIZE and LUT_3D_SIZE".to_string());
            }
            (None, None) => {
                return Err("missing LUT_1D_SIZE or LUT_3D_SIZE".to_string());
            }
            (Some(size), None) => {
                if table.len() != size {
                    return Err(format!(
                        "1D LUT has {} entries, expected {size}",
                        table.len()
                    ));
                }
                CubeLutKind::Lut1D { size, table }
            }
            (None, Some(size)) => {
                let expected = size
                    .checked_mul(size)
                    .and_then(|value| value.checked_mul(size))
                    .ok_or_else(|| "3D LUT size overflow".to_string())?;
                if table.len() != expected {
                    return Err(format!(
                        "3D LUT has {} entries, expected {expected}",
                        table.len()
                    ));
                }
                CubeLutKind::Lut3D { size, table }
            }
        };

        Ok(Self {
            title,
            domain_min,
            domain_max,
            kind,
        })
    }

    /// Reads and parses an Adobe Cube 1.0 file.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
        Self::parse(&text)
    }

    /// Evaluates the LUT at one RGB input.
    pub fn evaluate(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.evaluate_with(rgb, LutInterpolation::Trilinear)
    }

    pub fn evaluate_tetrahedral(&self, rgb: [f32; 3]) -> [f32; 3] {
        self.evaluate_with(rgb, LutInterpolation::Tetrahedral)
    }

    pub fn evaluate_with(&self, rgb: [f32; 3], mode: LutInterpolation) -> [f32; 3] {
        let mut normalized = [0.0_f32; 3];
        for (channel, value) in rgb.iter().enumerate() {
            let span = self.domain_max[channel] - self.domain_min[channel];
            let scaled = if span.abs() <= f32::EPSILON {
                0.0
            } else {
                (value - self.domain_min[channel]) / span
            };
            normalized[channel] = if scaled.is_finite() {
                scaled.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }

        match &self.kind {
            CubeLutKind::Lut1D { size, table } => {
                let mut out = [0.0_f32; 3];
                for (channel, value) in out.iter_mut().enumerate() {
                    *value = eval_1d(table, *size, channel, normalized[channel]);
                }
                out
            }
            CubeLutKind::Lut3D { size, table } => eval_3d(table, *size, normalized, mode),
        }
    }
}

fn parse_number(token: &str, index: usize) -> Result<f32, String> {
    let value: f32 = token
        .parse()
        .map_err(|_| format!("line {}: expected a number, got `{token}`", index + 1))?;
    if !value.is_finite() {
        return Err(format!("line {}: non-finite value `{token}`", index + 1));
    }
    Ok(value)
}

fn parse_triplet(text: &str, index: usize) -> Result<[f32; 3], String> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() != 3 {
        return Err(format!(
            "line {}: expected 3 numbers, got {}",
            index + 1,
            tokens.len()
        ));
    }
    Ok([
        parse_number(tokens[0], index)?,
        parse_number(tokens[1], index)?,
        parse_number(tokens[2], index)?,
    ])
}

fn parse_size(text: &str, min: usize, max: usize, index: usize) -> Result<usize, String> {
    let token = text
        .split_whitespace()
        .next()
        .ok_or_else(|| format!("line {}: missing size", index + 1))?;
    let size: usize = token
        .parse()
        .map_err(|_| format!("line {}: invalid size `{token}`", index + 1))?;
    if !(min..=max).contains(&size) {
        return Err(format!(
            "line {}: size {size} outside {min}..={max}",
            index + 1
        ));
    }
    Ok(size)
}

fn parse_input_range(text: &str, index: usize) -> Result<(f32, f32), String> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.len() != 2 {
        return Err(format!(
            "line {}: expected 2 range values, got {}",
            index + 1,
            tokens.len()
        ));
    }
    let low = parse_number(tokens[0], index)?;
    let high = parse_number(tokens[1], index)?;
    if high <= low {
        return Err(format!(
            "line {}: input range max must exceed min",
            index + 1
        ));
    }
    Ok((low, high))
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn eval_1d(table: &[[f32; 3]], size: usize, channel: usize, u: f32) -> f32 {
    let last = table.len().saturating_sub(1);
    if last == 0 {
        return table.first().map_or(0.0, |entry| entry[channel]);
    }
    let position = u * size.saturating_sub(1) as f32;
    let lower = (position.floor() as usize).min(last);
    let upper = (lower + 1).min(last);
    let fraction = position - lower as f32;
    lerp(table[lower][channel], table[upper][channel], fraction)
}

fn eval_3d(table: &[[f32; 3]], size: usize, u: [f32; 3], mode: LutInterpolation) -> [f32; 3] {
    let Some(expected) = size
        .checked_mul(size)
        .and_then(|value| value.checked_mul(size))
    else {
        return [0.0; 3];
    };
    if size < 2 || table.len() < expected {
        return [0.0; 3];
    }

    let max = (size - 1) as f32;
    let position = [u[0] * max, u[1] * max, u[2] * max];
    let mut lower = [0_usize; 3];
    let mut upper = [0_usize; 3];
    let mut fraction = [0.0_f32; 3];
    for axis in 0..3 {
        lower[axis] = (position[axis].floor() as usize).min(size - 1);
        upper[axis] = (lower[axis] + 1).min(size - 1);
        fraction[axis] = position[axis] - lower[axis] as f32;
    }

    // Adobe Cube 1.0 order: red varies fastest, then green, then blue.
    let index = |r: usize, g: usize, b: usize| r + g * size + b * size * size;
    let sample =
        |r: usize, g: usize, b: usize| table.get(index(r, g, b)).copied().unwrap_or([0.0_f32; 3]);

    if mode == LutInterpolation::Tetrahedral {
        // Descending fractions select one of the six simplices along 000 -> 111.
        let mut axes = [0, 1, 2];
        axes.sort_unstable_by(|&a, &b| fraction[b].total_cmp(&fraction[a]));
        let [high, mid, low] = axes.map(|axis| f64::from(fraction[axis]));
        let [mut first, mut second] = [lower; 2];
        first[axes[0]] = upper[axes[0]];
        second[axes[0]] = upper[axes[0]];
        second[axes[1]] = upper[axes[1]];
        let vertices = [lower, first, second, upper].map(|[r, g, b]| sample(r, g, b));
        let weights = [1.0 - high, high - mid, mid - low, low];
        return std::array::from_fn(|channel| {
            vertices
                .iter()
                .zip(weights)
                .map(|(vertex, weight)| f64::from(vertex[channel]) * weight)
                .sum::<f64>() as f32
        });
    }

    let [r0, r1] = [lower[0], upper[0]];
    let [g0, g1] = [lower[1], upper[1]];
    let [b0, b1] = [lower[2], upper[2]];
    let [fr, fg, fb] = fraction;

    let mut out = [0.0_f32; 3];
    for (channel, value) in out.iter_mut().enumerate() {
        let c000 = sample(r0, g0, b0)[channel];
        let c100 = sample(r1, g0, b0)[channel];
        let c010 = sample(r0, g1, b0)[channel];
        let c110 = sample(r1, g1, b0)[channel];
        let c001 = sample(r0, g0, b1)[channel];
        let c101 = sample(r1, g0, b1)[channel];
        let c011 = sample(r0, g1, b1)[channel];
        let c111 = sample(r1, g1, b1)[channel];

        let c00 = lerp(c000, c100, fr);
        let c10 = lerp(c010, c110, fr);
        let c01 = lerp(c001, c101, fr);
        let c11 = lerp(c011, c111, fr);
        let c0 = lerp(c00, c10, fg);
        let c1 = lerp(c01, c11, fg);
        *value = lerp(c0, c1, fb);
    }
    out
}

/// Applies a color-space conversion across every RGBA tile of `input`.
///
/// Non-RGBA AOV planes pass through by `Arc` clone. `mix` and the optional
/// mask blend the converted pixel back over the source.
pub fn colorspace_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    from: ColorSpace,
    to: ColorSpace,
    mix: f32,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    if mix <= 0.0 || from == to {
        return Ok(input.clone());
    }
    transform_raster(input, mask, mix, governor, |rgb| {
        ColorSpace::convert_rgb(rgb, from, to)
    })
}

/// Applies an Adobe Cube LUT across every RGBA tile of `input`.
///
/// Non-RGBA AOV planes pass through by `Arc` clone. `mix` and the optional
/// mask blend the mapped pixel back over the source.
pub fn cube_lut_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    lut: &CubeLut,
    mix: f32,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    cube_lut_raster_with_interp(input, mask, lut, mix, governor, LutInterpolation::Trilinear)
}

pub fn cube_lut_raster_with_interp(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    lut: &CubeLut,
    mix: f32,
    governor: Option<&MemoryGovernor>,
    mode: LutInterpolation,
) -> Result<Raster2D, NodeError> {
    if mix <= 0.0 {
        return Ok(input.clone());
    }
    transform_raster(input, mask, mix, governor, |rgb| {
        lut.evaluate_with(rgb, mode)
    })
}

fn transform_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    mix: f32,
    governor: Option<&MemoryGovernor>,
    transform: impl Fn([f32; 3]) -> [f32; 3] + Sync,
) -> Result<Raster2D, NodeError> {
    let mix = if mix.is_nan() {
        0.0
    } else {
        mix.clamp(0.0, 1.0)
    };
    if mix <= 0.0 {
        return Ok(input.clone());
    }

    // Build the output frame without cloning RGBA planes only to drop them
    // again. Non-RGBA AOVs still pass through by `Arc` clone, so untouched
    // channels stay shared and zero-copy.
    let mut output = Raster2D::new(input.format.clone(), input.bbox, input.edge_mode);
    for (channel, plane) in &input.channels {
        if !is_rgba_channel(channel) {
            output.insert_channel(channel.clone(), plane.clone());
        }
    }

    let mut red = ChannelPlane::new();
    let mut green = ChannelPlane::new();
    let mut blue = ChannelPlane::new();
    let mut alpha = ChannelPlane::new();

    let tiles: Vec<TileCoord> = input.bbox.tile_coords();
    let use_parallel = tiles.len() >= 2 && worker_thread_count() > 1;

    enum TileResult {
        Uniform([f32; 4]),
        Dense(Vec<f32>),
    }

    let compute_tile = |tile: TileCoord| -> Result<(TileCoord, TileResult), NodeError> {
        let region = tile.to_bbox().intersection(&input.bbox);
        if let Some((rgba, mask_value)) =
            uniform_rgba(input, tile, region).zip(uniform_mask_value(mask, tile, region))
        {
            let blend = mix * mask_value;
            let converted = transform([rgba[0], rgba[1], rgba[2]]);
            return Ok((
                tile,
                TileResult::Uniform([
                    lerp(rgba[0], converted[0], blend),
                    lerp(rgba[1], converted[1], blend),
                    lerp(rgba[2], converted[2], blend),
                    rgba[3],
                ]),
            ));
        }

        let stride = TILE_SIZE as usize;
        let (origin_x, origin_y) = tile.origin_world();
        let mut pixels = vec![0.0_f32; TILE_PIXELS * 4];
        for row in 0..stride {
            let y = origin_y + row as i32;
            for col in 0..stride {
                let x = origin_x + col as i32;
                let Some((resolved_x, resolved_y)) =
                    input.edge_mode.resolve_coord(x, y, input.bbox)
                else {
                    continue;
                };
                let rgba = rgba_at(input, resolved_x, resolved_y);
                let blend = mix * mask_value(mask, x, y);
                let converted = transform([rgba[0], rgba[1], rgba[2]]);
                let base = (row * stride + col) * 4;
                pixels[base] = lerp(rgba[0], converted[0], blend);
                pixels[base + 1] = lerp(rgba[1], converted[1], blend);
                pixels[base + 2] = lerp(rgba[2], converted[2], blend);
                pixels[base + 3] = rgba[3];
            }
        }
        Ok((tile, TileResult::Dense(pixels)))
    };

    let tile_results: Result<Vec<(TileCoord, TileResult)>, NodeError> = if use_parallel {
        parallel_map_ordered(&tiles, |tile| compute_tile(*tile))
    } else {
        let mut results = Vec::with_capacity(tiles.len());
        for tile in tiles {
            results.push(compute_tile(tile)?);
        }
        Ok(results)
    };
    let tile_results = tile_results?;

    for (tile, result) in tile_results {
        match result {
            TileResult::Uniform(pixel) => {
                insert_uniform(&mut red, tile, pixel[0]);
                insert_uniform(&mut green, tile, pixel[1]);
                insert_uniform(&mut blue, tile, pixel[2]);
                insert_uniform(&mut alpha, tile, pixel[3]);
            }
            TileResult::Dense(pixels) => {
                insert_dense(
                    [&mut red, &mut green, &mut blue, &mut alpha],
                    tile,
                    &pixels,
                    governor,
                )?;
            }
        }
    }

    output.insert_channel(Channel::RgbaRed, red);
    output.insert_channel(Channel::RgbaGreen, green);
    output.insert_channel(Channel::RgbaBlue, blue);
    output.insert_channel(Channel::RgbaAlpha, alpha);
    Ok(output)
}

fn insert_uniform(plane: &mut ChannelPlane, tile: TileCoord, value: f32) {
    plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
}

fn insert_dense(
    planes: [&mut ChannelPlane; 4],
    tile: TileCoord,
    interleaved: &[f32],
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    for (channel, plane) in planes.into_iter().enumerate() {
        let values: Vec<f32> = interleaved
            .iter()
            .skip(channel)
            .step_by(4)
            .copied()
            .collect();
        plane.insert(
            tile,
            Arc::new(TileBuffer::from_vec_or_uniform(values, governor)?),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Format;
    use crate::coords::{BBox, EdgeMode};

    fn dense_rgba(width: u32, height: u32, pixel: impl Fn(i32, i32) -> [f32; 4]) -> Raster2D {
        let bbox = BBox::new(0, 0, width as i32, height as i32);
        let mut raster = Raster2D::new(
            Format::new("test", width, height, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
        for y in 0..height as i32 {
            for x in 0..width as i32 {
                let rgba = pixel(x, y);
                for (channel, value) in [
                    (Channel::RgbaRed, rgba[0]),
                    (Channel::RgbaGreen, rgba[1]),
                    (Channel::RgbaBlue, rgba[2]),
                    (Channel::RgbaAlpha, rgba[3]),
                ] {
                    raster.set_pixel(channel, x, y, value, None).unwrap();
                }
            }
        }
        raster
    }

    fn uniform_rgba_raster(width: u32, height: u32, rgba: [f32; 4]) -> Raster2D {
        let bbox = BBox::new(0, 0, width as i32, height as i32);
        let mut raster = Raster2D::new(
            Format::new("uniform", width, height, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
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
    fn all_colorspaces_round_trip_invertibly_and_preserve_neutral_gray() {
        let samples = [0.001_f32, 0.05, 0.18, 1.0, 4.0];
        for &space in ColorSpace::ALL {
            for &value in &samples {
                let linear = space.to_linear(space.from_linear([value; 3]));
                for (channel, actual) in linear.iter().enumerate() {
                    assert!(
                        (actual - value).abs() < 1e-4,
                        "{space:?} sample {value} channel {channel}: got {actual}"
                    );
                }
            }

            let encoded = space.from_linear([-0.5, -0.25, -0.1]);
            assert!(
                encoded.iter().all(|value| value.is_finite()),
                "{space:?} produced a non-finite value for negative input: {encoded:?}"
            );
            let decoded = space.to_linear(encoded);
            assert!(
                decoded.iter().all(|value| value.is_finite()),
                "{space:?} produced a non-finite value on decode: {decoded:?}"
            );
        }

        for (row_index, row) in ACESCG_TO_LINEAR_SRGB.iter().enumerate() {
            for column in 0..3 {
                let mut product = 0.0_f32;
                for (forward, inverse_row) in row.iter().zip(LINEAR_SRGB_TO_ACESCG.iter()) {
                    product += forward * inverse_row[column];
                }
                let expected = if row_index == column { 1.0 } else { 0.0 };
                assert!(
                    (product - expected).abs() < 1e-5,
                    "matrix product is not identity at [{row_index}][{column}]: {product}"
                );
            }
        }

        let neutral = ColorSpace::AcesCg.to_linear(ColorSpace::AcesCg.from_linear([0.18; 3]));
        for channel in neutral {
            assert!(
                (channel - 0.18).abs() < 1e-4,
                "neutral gray drifted to {channel}"
            );
        }
    }

    #[test]
    fn cube_lut_1d_parses_domain_and_interpolates_accurately() {
        let text = "\u{feff}TITLE \"Test 1D\"\r\n\
                    # a comment\r\n\
                    DOMAIN_MIN 0 0 0\r\n\
                    DOMAIN_MAX 2 2 2\r\n\
                    LUT_1D_SIZE 3\r\n\
                    0 0 0\r\n\
                    0.5 0.25 0.125\r\n\
                    1 1 1\r\n";
        let lut = CubeLut::parse(text).expect("valid 1D cube LUT");

        assert_eq!(lut.title.as_deref(), Some("Test 1D"));
        assert_eq!(lut.domain_min, [0.0, 0.0, 0.0]);
        assert_eq!(lut.domain_max, [2.0, 2.0, 2.0]);
        assert!(matches!(lut.kind, CubeLutKind::Lut1D { size: 3, .. }));

        assert_close(lut.evaluate([1.0, 1.0, 1.0]), [0.5, 0.25, 0.125]);
        assert_close(lut.evaluate([0.5, 0.5, 0.5]), [0.25, 0.125, 0.0625]);
        assert_close(lut.evaluate([2.0, 2.0, 2.0]), [1.0, 1.0, 1.0]);
        assert_close(lut.evaluate([-1.0, -1.0, -1.0]), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn cube_lut_3d_uses_red_fastest_adobe_order_and_trilinear_interpolation() {
        let text = "\
            LUT_3D_SIZE 2\n\
            0 0 0\n\
            1 0 0\n\
            0 1 0\n\
            1 1 0\n\
            0 0 1\n\
            1 0 1\n\
            0 1 1\n\
            1 1 1\n";
        let lut = CubeLut::parse(text).expect("valid 3D cube LUT");

        assert_close(lut.evaluate([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0]);
        assert_close(lut.evaluate([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0]);
        assert_close(lut.evaluate([0.0, 0.0, 1.0]), [0.0, 0.0, 1.0]);
        assert_close(lut.evaluate([0.5, 0.25, 0.75]), [0.5, 0.25, 0.75]);
    }

    #[test]
    fn cube_lut_rejects_malformed_sizes_domains_and_truncated_tables() {
        let invalid = [
            "LUT_1D_SIZE 2\nLUT_3D_SIZE 2\n0 0 0\n1 1 1\n",
            "0 0 0\n1 1 1\n",
            "LUT_1D_SIZE 1\n0 0 0\n",
            "LUT_3D_SIZE 257\n",
            "LUT_1D_SIZE 2\nDOMAIN_MIN 1 0 0\nDOMAIN_MAX 1 1 1\n0 0 0\n1 1 1\n",
            "LUT_1D_SIZE 3\n0 0 0\n1 1 1\n",
            "LUT_1D_SIZE 2\n0 0\n1 1 1\n",
            "LUT_1D_SIZE 2\n1e999 0 0\n1 1 1\n",
            "LUT_1D_SIZE 2\nBOGUS 1 2 3\n0 0 0\n1 1 1\n",
        ];
        for text in invalid {
            assert!(
                CubeLut::parse(text).is_err(),
                "malformed LUT should be rejected:\n{text}"
            );
        }
    }

    #[test]
    fn colorspace_and_cube_lut_rasters_preserve_alpha_respect_mix_and_mask_and_keep_uniform_tiles_zero_cost()
     {
        let mut input = dense_rgba(4, 4, |_, _| [0.25, 0.5, 0.75, 0.4]);
        let mut depth = ChannelPlane::new();
        for tile in input.bbox.tile_coords() {
            depth.insert(tile, Arc::new(TileBuffer::new_uniform(9.0)));
        }
        input.insert_channel(Channel::DepthZ, depth);

        let expected = ColorSpace::Srgb.from_linear([0.25, 0.5, 0.75]);
        let converted = colorspace_raster(
            &input,
            None,
            ColorSpace::Linear,
            ColorSpace::Srgb,
            1.0,
            None,
        )
        .expect("colorspace raster");
        for y in 0..4 {
            for x in 0..4 {
                assert!((converted.sample(&Channel::RgbaRed, x, y) - expected[0]).abs() < 1e-6);
                assert!((converted.sample(&Channel::RgbaGreen, x, y) - expected[1]).abs() < 1e-6);
                assert!((converted.sample(&Channel::RgbaBlue, x, y) - expected[2]).abs() < 1e-6);
                assert!((converted.sample(&Channel::RgbaAlpha, x, y) - 0.4).abs() < 1e-6);
                assert!((converted.sample(&Channel::DepthZ, x, y) - 9.0).abs() < 1e-6);
            }
        }

        let mask = dense_rgba(
            4,
            4,
            |x, y| {
                if x == 0 && y == 0 { [0.0; 4] } else { [1.0; 4] }
            },
        );
        let masked = colorspace_raster(
            &input,
            Some(&mask),
            ColorSpace::Linear,
            ColorSpace::Srgb,
            1.0,
            None,
        )
        .expect("masked colorspace raster");
        assert!((masked.sample(&Channel::RgbaRed, 0, 0) - 0.25).abs() < 1e-6);
        assert!((masked.sample(&Channel::RgbaRed, 1, 1) - expected[0]).abs() < 1e-6);

        let half_mix = colorspace_raster(
            &input,
            None,
            ColorSpace::Linear,
            ColorSpace::Srgb,
            0.5,
            None,
        )
        .expect("half-mix colorspace raster");
        let half = 0.25 + (expected[0] - 0.25) * 0.5;
        assert!((half_mix.sample(&Channel::RgbaRed, 2, 2) - half).abs() < 1e-6);

        let unchanged = colorspace_raster(
            &input,
            None,
            ColorSpace::Linear,
            ColorSpace::Srgb,
            0.0,
            None,
        )
        .expect("zero-mix colorspace raster");
        assert!((unchanged.sample(&Channel::RgbaRed, 0, 0) - 0.25).abs() < 1e-6);

        let uniform = uniform_rgba_raster(8, 8, [0.5, 0.5, 0.5, 1.0]);
        let governor = MemoryGovernor::new(0);
        let converted = colorspace_raster(
            &uniform,
            None,
            ColorSpace::Linear,
            ColorSpace::Srgb,
            1.0,
            Some(&governor),
        )
        .expect("uniform colorspace raster");
        assert_eq!(governor.allocated_bytes(), 0);
        for tile in converted.bbox.tile_coords() {
            for channel in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ] {
                let buffer = converted
                    .channel(&channel)
                    .expect("converted channel")
                    .get(&tile)
                    .expect("converted tile");
                assert!(
                    buffer.is_uniform().is_some(),
                    "{channel:?} tile {tile:?} was not collapsed"
                );
            }
        }

        let lut = CubeLut::parse("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").expect("identity LUT");
        let governor = MemoryGovernor::new(0);
        let mapped =
            cube_lut_raster(&uniform, None, &lut, 1.0, Some(&governor)).expect("cube LUT raster");
        assert_eq!(governor.allocated_bytes(), 0);
        for tile in mapped.bbox.tile_coords() {
            let buffer = mapped
                .channel(&Channel::RgbaRed)
                .expect("mapped red")
                .get(&tile)
                .expect("mapped tile");
            assert!(buffer.is_uniform().is_some());
        }
    }

    #[test]
    fn tetrahedral_matches_affine_lut_in_all_six_simplices() {
        let lut = CubeLut::parse("LUT_3D_SIZE 2\n0 0 0\n0.5 0.25 0\n0 0.5 0\n0.5 0.75 0\n0.25 0 1\n0.75 0.25 1\n0.25 0.5 1\n0.75 0.75 1").expect("affine LUT");
        for input in [
            [0.8, 0.5, 0.2],
            [0.8, 0.2, 0.5],
            [0.5, 0.2, 0.8],
            [0.5, 0.8, 0.2],
            [0.2, 0.8, 0.5],
            [0.2, 0.5, 0.8],
            [-2.5, 25.0, 0.3],
            [f32::NAN, f32::INFINITY, 0.2],
        ] {
            for (tetra, tri) in lut
                .evaluate_tetrahedral(input)
                .into_iter()
                .zip(lut.evaluate(input))
            {
                assert!((tetra - tri).abs() < 1e-6, "{input:?}: {tetra} vs {tri}");
            }
        }
    }

    #[test]
    fn tetrahedral_preserves_nonlinear_minimum_channel_ramp() {
        // The lattice samples min(r,g,b). Its exact piecewise-linear form
        // follows the tetrahedra, including the neutral 000 -> 111 diagonal.
        let lut =
            CubeLut::parse("LUT_3D_SIZE 2\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n0 0 0\n1 1 1")
                .expect("nonlinear LUT");
        for n in 1..16 {
            let t = n as f32 / 16.0;
            for input in [[t; 3], [t, 0.75, 0.5]] {
                let expected = input[0].min(input[1]).min(input[2]);
                assert_close(lut.evaluate_tetrahedral(input), [expected; 3]);
                assert!(lut.evaluate(input)[0] < expected);
            }
        }
    }

    fn assert_close(actual: [f32; 3], expected: [f32; 3]) {
        for (channel, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-6,
                "channel {channel}: got {actual}, expected {expected}"
            );
        }
    }
}
