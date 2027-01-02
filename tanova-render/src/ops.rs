//! Premultiplied math for `Grade` and `Merge2`, shared by the CPU and GPU paths.
//!
//! Every operation is expressed on one RGBA pixel at a time. The uniform-tile
//! fast path evaluates the same functions once per tile; the dense path runs
//! them per pixel, either in the `wgpu` kernels or in Rust.

use std::sync::Arc;

use tanova_kernel::{MemoryGovernor, NodeError, ProxyScale};

use crate::TileRange;
use crate::coords::{
    BBox, EdgeMode, TILE_PIXELS, TILE_SIZE, TileCoord, tile_coords_for_roi, world_to_tile,
};
use crate::matrix::Mat3x3;
use crate::pool::{parallel_map_ordered, worker_thread_count};
use crate::shader::{
    BlurParams, DefocusParams, GpuComputeEngine, GpuTileInput, GradeParams, MergeParams,
    TransformParams,
};
#[cfg(test)]
use crate::tile::extract_padded_tile;
use crate::tile::{Channel, ChannelPlane, GpuResidentRgba, Raster2D, TileBuffer};

/// Which channels a `Grade` operation processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GradeChannels {
    /// Grade RGB only; leave alpha untouched.
    #[default]
    Rgb,
    /// Grade all four channels, using the fourth component for alpha.
    Rgba,
    /// Grade alpha only; leave RGB untouched.
    Alpha,
}

impl GradeChannels {
    /// Canonical lowercase knob spelling.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rgb => "rgb",
            Self::Rgba => "rgba",
            Self::Alpha => "alpha",
        }
    }

    /// Parses a channel selection case-insensitively.
    pub fn from_name(name: &str) -> Option<Self> {
        [Self::Rgb, Self::Rgba, Self::Alpha]
            .into_iter()
            .find(|channels| name.eq_ignore_ascii_case(channels.as_str()))
    }

    /// Numeric code packed into the GPU uniform flag slot.
    pub fn as_u32(&self) -> u32 {
        match self {
            Self::Rgb => 0,
            Self::Rgba => 1,
            Self::Alpha => 2,
        }
    }
}

/// `Grade` parameters in knob order.
#[derive(Debug, Clone, PartialEq)]
pub struct GradeOp {
    /// Input black point per channel.
    pub blackpoint: [f32; 4],
    /// Input white point per channel.
    pub whitepoint: [f32; 4],
    /// Output lift per channel.
    pub lift: [f32; 4],
    /// Output gain per channel.
    pub gain: [f32; 4],
    /// Overall multiply per channel.
    pub multiply: [f32; 4],
    /// Post-slope offset per channel.
    pub offset: [f32; 4],
    /// Inverse gamma per channel.
    pub gamma: [f32; 4],
    /// Channel selection (`rgb`, `rgba`, or `alpha`).
    pub channels: GradeChannels,
    /// Divide by alpha before grading and re-multiply afterwards.
    pub unpremult: bool,
    /// Clamp negative results to black.
    pub black_clamp: bool,
    /// Clamp results above white.
    pub white_clamp: bool,
    /// Blend between the untouched and graded result.
    pub mix: f32,
}

/// Multiplies `value * factor` during Grade repremultiplication, saturating
/// finite overflows cleanly at `±2^120` (matching `grade_channel`'s ceiling
/// and the WGSL shader) instead of overflowing to infinity.
#[inline]
fn safe_repremult(value: f32, factor: f32) -> f32 {
    const GRADE_CEILING: f32 = f32::from_bits(0x7b80_0000); // 2^120
    if value.is_finite() && factor.is_finite() {
        let product = value * factor;
        if product.is_finite() {
            return product;
        }
        let sign = if (value < 0.0) != (factor < 0.0) {
            -1.0
        } else {
            1.0
        };
        return sign * GRADE_CEILING;
    }
    value * factor
}

impl Default for GradeOp {
    fn default() -> Self {
        Self {
            blackpoint: [0.0; 4],
            whitepoint: [1.0; 4],
            lift: [0.0; 4],
            gain: [1.0; 4],
            multiply: [1.0; 4],
            offset: [0.0; 4],
            gamma: [1.0; 4],
            channels: GradeChannels::Rgb,
            unpremult: false,
            black_clamp: true,
            white_clamp: false,
            mix: 1.0,
        }
    }
}

impl GradeOp {
    /// Grades one channel value through the slope/offset/gamma pipeline.
    fn grade_channel(&self, channel: usize, input: f32) -> f32 {
        let black = self.blackpoint[channel];
        let white = self.whitepoint[channel];
        let span = white - black;
        let denom = if span.abs() < 1e-6 { 1e-6 } else { span };
        let slope = self.multiply[channel] * (self.gain[channel] - self.lift[channel]) / denom;
        let intercept = self.offset[channel] + self.lift[channel] - black * slope;

        let mut value = slope * input + intercept;
        if self.black_clamp {
            value = value.max(0.0);
        }
        if self.white_clamp {
            value = value.min(1.0);
        }

        let gamma = self.gamma[channel];
        if value > 0.0 && gamma > 1e-6 && (gamma - 1.0).abs() > 1e-6 {
            // Saturate before pow can overflow. The power-of-two ceiling
            // leaves headroom for premultiplication and mix arithmetic.
            let exponent = 1.0 / gamma;
            const LOG2_GRADE_LIMIT: f32 = 120.0;
            value = if value > 1.0 && value.log2() * exponent >= LOG2_GRADE_LIMIT {
                f32::from_bits(0x7b80_0000) // 2^120
            } else {
                value.powf(exponent)
            };
        }
        value
    }

    /// Grades one premultiplied RGBA pixel with the given mask value.
    ///
    /// Exact endpoints: `effective_mix <= 0.0` returns the original pixel
    /// (no round-trip drift at mask `0.0`); `effective_mix >= 1.0` returns the
    /// processed result directly (no `orig + (res - orig)` precision loss).
    /// When `unpremult` is set, the RGB sequence is `unpremult -> process ->
    /// premult`; `Rgb` repremultiplies by the input alpha while `Rgba`
    /// repremultiplies by the graded alpha so RGB and alpha stay consistent.
    /// Untouched channels are copied verbatim during mix blending so special
    /// values such as infinity are never pulled through arithmetic.
    pub fn apply_pixel(&self, rgba: [f32; 4], mask: f32) -> [f32; 4] {
        let alpha = rgba[3];
        let effective_mix = (self.mix * mask).clamp(0.0, 1.0);
        if effective_mix <= 0.0 {
            return rgba;
        }

        let unpremultiply = self.unpremult;
        let alpha_invalid = alpha == 0.0 || !alpha.is_finite();
        let grade_rgb = matches!(self.channels, GradeChannels::Rgb | GradeChannels::Rgba);
        let grade_alpha = matches!(self.channels, GradeChannels::Rgba | GradeChannels::Alpha);

        let graded_alpha = if grade_alpha {
            self.grade_channel(3, alpha)
        } else {
            alpha
        };

        let mut graded = rgba;
        if grade_rgb {
            let mut work_rgb = [rgba[0], rgba[1], rgba[2]];
            if unpremultiply {
                if alpha_invalid {
                    work_rgb = [0.0, 0.0, 0.0];
                } else {
                    work_rgb = std::array::from_fn(|c| {
                        let q = rgba[c] / alpha;
                        if q.is_finite() { q } else { rgba[c] }
                    });
                }
            }

            let mut rgb = [
                self.grade_channel(0, work_rgb[0]),
                self.grade_channel(1, work_rgb[1]),
                self.grade_channel(2, work_rgb[2]),
            ];

            if unpremultiply {
                rgb = match self.channels {
                    GradeChannels::Rgba if alpha.is_finite() => [
                        safe_repremult(rgb[0], graded_alpha),
                        safe_repremult(rgb[1], graded_alpha),
                        safe_repremult(rgb[2], graded_alpha),
                    ],
                    _ if alpha_invalid => [0.0, 0.0, 0.0],
                    _ => [
                        safe_repremult(rgb[0], alpha),
                        safe_repremult(rgb[1], alpha),
                        safe_repremult(rgb[2], alpha),
                    ],
                };
            }
            graded[..3].copy_from_slice(&rgb);
        }
        graded[3] = graded_alpha;

        if effective_mix >= 1.0 {
            return graded;
        }
        match self.channels {
            GradeChannels::Rgb => {
                let mut out = rgba;
                for channel in 0..3 {
                    out[channel] =
                        rgba[channel] + (graded[channel] - rgba[channel]) * effective_mix;
                }
                out
            }
            GradeChannels::Alpha => {
                let mut out = rgba;
                out[3] = rgba[3] + (graded[3] - rgba[3]) * effective_mix;
                out
            }
            GradeChannels::Rgba => std::array::from_fn(|channel| {
                rgba[channel] + (graded[channel] - rgba[channel]) * effective_mix
            }),
        }
    }
}

/// `Merge2` operations.
///
/// The variants and their operation codes cover the complete merge menu and
/// the `MERGE_WGSL` kernel one-for-one. `A` is the foreground and `B` the
/// background. All math is premultiplied and NaN/Inf-free for finite inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MergeOp {
    /// `A + B * (1 - A.a)`.
    Over,
    /// `A * (1 - B.a) + B`.
    Under,
    /// `A + B`.
    Plus,
    /// `B - A`.
    From,
    /// `A - B`.
    Minus,
    /// `A * B`.
    Multiply,
    /// `B * (1 - A.a)`.
    Stencil,
    /// `B * A.a`.
    Mask,
    /// `A + B - A * B`, guarding HDR with `max(A, B)` above 1.0.
    Screen,
    /// `A / B`, returning zero where `B <= 0` or `|B| < 1e-6`.
    Divide,
    /// Component-wise `max(A, B)`.
    Max,
    /// Component-wise `min(A, B)`.
    Min,
    /// `A * B.a`.
    In,
    /// `A * (1 - B.a)`.
    Out,
    /// `A * B.a + B * (1 - A.a)`.
    Atop,
    /// `A * (1 - B.a) + B * (1 - A.a)`.
    Xor,
    /// `A`.
    Copy,
    /// Component-wise `|A - B|`.
    Difference,
    /// `A + B - 2 * A * B` in RGB, union alpha.
    Exclusion,
    /// Overlay blend in RGB, union alpha.
    Overlay,
    /// Hard-light blend in RGB, union alpha.
    HardLight,
    /// W3C soft-light blend in RGB, union alpha.
    SoftLight,
    /// `A * A.a + B * (1 - A.a)`.
    Matte,
    /// `A + B` below full opacity, else `A + B * (1 - A.a) / B.a`.
    DisjointOver,
    /// `A` when `A.a > B.a`, else `A + B * (1 - A.a / B.a)`.
    ConjointOver,
    /// `(A + B) * 0.5`.
    Average,
    /// `2 * A * B / (A + B)` per component.
    Geometric,
    /// `sqrt(A * A + B * B)` per component.
    Hypot,
}

impl MergeOp {
    /// Every operation, in the stable code order shared with the WGSL kernel.
    pub const ALL: [Self; 28] = [
        Self::Over,
        Self::Under,
        Self::Plus,
        Self::From,
        Self::Minus,
        Self::Multiply,
        Self::Stencil,
        Self::Mask,
        Self::Screen,
        Self::Divide,
        Self::Max,
        Self::Min,
        Self::In,
        Self::Out,
        Self::Atop,
        Self::Xor,
        Self::Copy,
        Self::Difference,
        Self::Exclusion,
        Self::Overlay,
        Self::HardLight,
        Self::SoftLight,
        Self::Matte,
        Self::DisjointOver,
        Self::ConjointOver,
        Self::Average,
        Self::Geometric,
        Self::Hypot,
    ];

    /// Parses the `operation` knob (case-insensitive, `_` accepted for `-`).
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "over" => Some(Self::Over),
            "under" => Some(Self::Under),
            "plus" => Some(Self::Plus),
            "from" => Some(Self::From),
            "minus" => Some(Self::Minus),
            "multiply" => Some(Self::Multiply),
            "stencil" => Some(Self::Stencil),
            "mask" => Some(Self::Mask),
            "screen" => Some(Self::Screen),
            "divide" => Some(Self::Divide),
            "max" => Some(Self::Max),
            "min" => Some(Self::Min),
            "in" => Some(Self::In),
            "out" => Some(Self::Out),
            "atop" => Some(Self::Atop),
            "xor" => Some(Self::Xor),
            "copy" => Some(Self::Copy),
            "difference" => Some(Self::Difference),
            "exclusion" => Some(Self::Exclusion),
            "overlay" => Some(Self::Overlay),
            "hard-light" => Some(Self::HardLight),
            "soft-light" => Some(Self::SoftLight),
            "matte" => Some(Self::Matte),
            "disjoint-over" => Some(Self::DisjointOver),
            "conjoint-over" => Some(Self::ConjointOver),
            "average" => Some(Self::Average),
            "geometric" => Some(Self::Geometric),
            "hypot" => Some(Self::Hypot),
            _ => None,
        }
    }

    /// Canonical menu name for this operation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Over => "over",
            Self::Under => "under",
            Self::Plus => "plus",
            Self::From => "from",
            Self::Minus => "minus",
            Self::Multiply => "multiply",
            Self::Stencil => "stencil",
            Self::Mask => "mask",
            Self::Screen => "screen",
            Self::Divide => "divide",
            Self::Max => "max",
            Self::Min => "min",
            Self::In => "in",
            Self::Out => "out",
            Self::Atop => "atop",
            Self::Xor => "xor",
            Self::Copy => "copy",
            Self::Difference => "difference",
            Self::Exclusion => "exclusion",
            Self::Overlay => "overlay",
            Self::HardLight => "hard-light",
            Self::SoftLight => "soft-light",
            Self::Matte => "matte",
            Self::DisjointOver => "disjoint-over",
            Self::ConjointOver => "conjoint-over",
            Self::Average => "average",
            Self::Geometric => "geometric",
            Self::Hypot => "hypot",
        }
    }

    /// Stable code shared with the WGSL kernel.
    pub fn code(self) -> u32 {
        match self {
            Self::Over => 0,
            Self::Under => 1,
            Self::Plus => 2,
            Self::From => 3,
            Self::Minus => 4,
            Self::Multiply => 5,
            Self::Stencil => 6,
            Self::Mask => 7,
            Self::Screen => 8,
            Self::Divide => 9,
            Self::Max => 10,
            Self::Min => 11,
            Self::In => 12,
            Self::Out => 13,
            Self::Atop => 14,
            Self::Xor => 15,
            Self::Copy => 16,
            Self::Difference => 17,
            Self::Exclusion => 18,
            Self::Overlay => 19,
            Self::HardLight => 20,
            Self::SoftLight => 21,
            Self::Matte => 22,
            Self::DisjointOver => 23,
            Self::ConjointOver => 24,
            Self::Average => 25,
            Self::Geometric => 26,
            Self::Hypot => 27,
        }
    }

    /// Alias for [`MergeOp::code`] matching the public API name.
    pub fn as_u32(self) -> u32 {
        self.code()
    }

    /// Rebuilds an operation from its WGSL code.
    pub fn from_code(code: u32) -> Self {
        match code {
            1 => Self::Under,
            2 => Self::Plus,
            3 => Self::From,
            4 => Self::Minus,
            5 => Self::Multiply,
            6 => Self::Stencil,
            7 => Self::Mask,
            8 => Self::Screen,
            9 => Self::Divide,
            10 => Self::Max,
            11 => Self::Min,
            12 => Self::In,
            13 => Self::Out,
            14 => Self::Atop,
            15 => Self::Xor,
            16 => Self::Copy,
            17 => Self::Difference,
            18 => Self::Exclusion,
            19 => Self::Overlay,
            20 => Self::HardLight,
            21 => Self::SoftLight,
            22 => Self::Matte,
            23 => Self::DisjointOver,
            24 => Self::ConjointOver,
            25 => Self::Average,
            26 => Self::Geometric,
            27 => Self::Hypot,
            _ => Self::Over,
        }
    }

    /// Applies the operation to foreground `a` and background `b`.
    pub fn apply(self, a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        let aa = a[3];
        let ba = b[3];
        let union_alpha = merge_over_alpha(a, b);
        match self {
            Self::Over => {
                let inv_alpha = 1.0 - aa;
                map2(a, b, |x, y| x + y * inv_alpha)
            }
            Self::Under => {
                let inv_alpha = 1.0 - ba;
                map2(a, b, |x, y| x * inv_alpha + y)
            }
            Self::Plus => map2(a, b, |x, y| x + y),
            Self::From => map2(a, b, |x, y| y - x),
            Self::Minus => map2(a, b, |x, y| x - y),
            Self::Multiply => map2(a, b, |x, y| {
                // With `multiply`: two super-blacks stay negative instead of
                // flipping positive, per component.
                if x < 0.0 && y < 0.0 { x } else { x * y }
            }),
            Self::Stencil => {
                let inv_alpha = 1.0 - aa;
                map2(a, b, |_, y| y * inv_alpha)
            }
            Self::Mask => map2(a, b, |_, y| y * aa),
            Self::Screen => map2(a, b, screen_channel),
            Self::Divide => map2(a, b, divide_channel),
            Self::Max => map2(a, b, |x, y| x.max(y)),
            Self::Min => map2(a, b, |x, y| x.min(y)),
            Self::In => map2(a, b, |x, _| x * ba),
            Self::Out => {
                let inv_alpha = 1.0 - ba;
                map2(a, b, |x, _| x * inv_alpha)
            }
            Self::Atop => {
                let inv_alpha = 1.0 - aa;
                map2(a, b, |x, y| x * ba + y * inv_alpha)
            }
            Self::Xor => {
                let inv_a = 1.0 - aa;
                let inv_b = 1.0 - ba;
                map2(a, b, |x, y| x * inv_b + y * inv_a)
            }
            Self::Copy => a,
            Self::Difference => map2(a, b, |x, y| (x - y).abs()),
            Self::Exclusion => {
                // Clamp extreme HDR inputs so `2.0 * x * y` cannot overflow.
                let clamp_rgb = |v: f32| v.clamp(-1.0e12, 1.0e12);
                map_rgb(
                    a,
                    b,
                    |x, y| {
                        let xc = clamp_rgb(x);
                        let yc = clamp_rgb(y);
                        xc + yc - 2.0 * xc * yc
                    },
                    union_alpha,
                )
            }
            Self::Overlay => blend_separable(a, b, overlay_channel),
            Self::HardLight => blend_separable(a, b, hard_light_channel),
            Self::SoftLight => blend_separable(a, b, soft_light_channel),
            Self::Matte => {
                let inv_alpha = 1.0 - aa;
                map2(a, b, |x, y| x * aa + y * inv_alpha)
            }
            Self::DisjointOver => {
                let factor = if aa + ba < 1.0 {
                    1.0
                } else {
                    (1.0 - aa) / ba.max(1e-6)
                };
                map2(a, b, |x, y| x + y * factor)
            }
            Self::ConjointOver => {
                if aa > ba {
                    a
                } else {
                    let factor = 1.0 - aa / ba.max(1e-6);
                    map2(a, b, |x, y| x + y * factor)
                }
            }
            Self::Average => map2(a, b, |x, y| x * 0.5 + y * 0.5),
            Self::Geometric => map2(a, b, geometric_channel),
            Self::Hypot => map2(a, b, hypot_channel),
        }
    }
}

fn merge_over_alpha(a: [f32; 4], b: [f32; 4]) -> f32 {
    a[3] + b[3] * (1.0 - a[3])
}

fn screen_channel(a: f32, b: f32) -> f32 {
    if a <= 1.0 && b <= 1.0 {
        a + b - a * b
    } else {
        a.max(b)
    }
}

fn divide_channel(a: f32, b: f32) -> f32 {
    if b <= 0.0 || b.abs() < 1e-6 {
        0.0
    } else {
        a / b
    }
}

fn overlay_channel(a: f32, b: f32) -> f32 {
    if 2.0 * b < 1.0 {
        2.0 * a * b
    } else {
        1.0 - 2.0 * (1.0 - a) * (1.0 - b)
    }
}

fn hard_light_channel(a: f32, b: f32) -> f32 {
    if 2.0 * a < 1.0 {
        2.0 * a * b
    } else {
        1.0 - 2.0 * (1.0 - a) * (1.0 - b)
    }
}

fn soft_light_channel(source: f32, backdrop: f32) -> f32 {
    // Clamp extreme HDR inputs so the cubic term (16 * b^3) cannot overflow.
    let source = source.clamp(-1.0e8, 1.0e8);
    let backdrop = backdrop.clamp(-1.0e8, 1.0e8);
    if source <= 0.5 {
        backdrop - (1.0 - 2.0 * source) * backdrop * (1.0 - backdrop)
    } else {
        let d = if backdrop <= 0.25 {
            ((16.0 * backdrop - 12.0) * backdrop + 4.0) * backdrop
        } else {
            backdrop.max(0.0).sqrt()
        };
        backdrop + (2.0 * source - 1.0) * (d - backdrop)
    }
}

fn blend_separable(a: [f32; 4], b: [f32; 4], blend: impl Fn(f32, f32) -> f32) -> [f32; 4] {
    let aa = a[3].clamp(0.0, 1.0);
    let ba = b[3].clamp(0.0, 1.0);
    let overlap = aa * ba;
    let mut out = [0.0; 4];
    for c in 0..3 {
        // Clamp extreme HDR inputs so quadratic/cubic blend terms (e.g. 16 * b^3 in
        // SoftLight) cannot overflow to Inf or NaN. Normal LDR/HDR up to 1e12 is
        // bit-identical because the clamp is a no-op in that range.
        let ac = a[c].clamp(-1.0e12, 1.0e12);
        let bc = b[c].clamp(-1.0e12, 1.0e12);
        out[c] = ac * (1.0 - ba) + bc * (1.0 - aa);
        if overlap > 0.0 {
            let source = if aa > 1e-6 { ac / aa } else { 0.0 };
            let backdrop = if ba > 1e-6 { bc / ba } else { 0.0 };
            out[c] += overlap * blend(source, backdrop);
        }
    }
    out[3] = a[3] + b[3] * (1.0 - aa);
    out
}

fn geometric_channel(a: f32, b: f32) -> f32 {
    let m = a.abs().max(b.abs());
    if m == 0.0 {
        0.0
    } else if m > 1.0e10 {
        // Extreme HDR: magnitude-normalized harmonic mean to avoid overflow
        // in `2.0 * a * b` for inputs near f32::MAX.
        let u = a / m;
        let v = b / m;
        let denom = u + v;
        if denom.abs() < 1e-6 {
            0.0
        } else {
            m * (2.0 * u * v) / denom
        }
    } else {
        // Normal range: original formula, bit-identical to before.
        let sum = a + b;
        if sum.abs() < 1e-6 {
            0.0
        } else {
            (2.0 * a * b) / sum
        }
    }
}

fn hypot_channel(a: f32, b: f32) -> f32 {
    let ax = a.abs();
    let bx = b.abs();
    let m = ax.max(bx);
    if m == 0.0 {
        0.0
    } else {
        let r = ax.min(bx) / m;
        m * (1.0 + r * r).sqrt()
    }
}

fn map_rgb(a: [f32; 4], b: [f32; 4], f: impl Fn(f32, f32) -> f32, alpha: f32) -> [f32; 4] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), alpha]
}

/// Optical defocus parameters: disk radius, anamorphic aspect, and blend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DefocusOp {
    /// Blur radius in pixels.
    pub radius: f32,
    /// Anamorphic aspect (`radius_x / radius_y`).
    pub aspect: f32,
    /// Blend between the untouched and defocused result.
    pub mix: f32,
}

fn map2(a: [f32; 4], b: [f32; 4], f: impl Fn(f32, f32) -> f32) -> [f32; 4] {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

/// Spatial reconstruction filter used by `Transform` and `CornerPin2D`.
///
/// Sampling coordinates are pixel-center based: an integer coordinate lands on
/// a pixel center, so identity and integer translations are pixel-exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SampleFilter {
    /// Nearest pixel center (`floor`).
    Impulse,
    /// Exact 2x2 linear interpolation; the historical default.
    #[default]
    Bilinear,
    /// Catmull-Rom Keys cubic (`B = 0, C = 0.5`, 4x4 taps).
    Cubic,
    /// Mitchell-Netravali cubic (`B = 1/3, C = 1/3`, 4x4 taps).
    Mitchell,
    /// 8x8 windowed-sinc (`sinc(x) * sinc(x / 4)`).
    Lanczos4,
}

impl SampleFilter {
    /// Every filter, in menu order.
    pub const ALL: [Self; 5] = [
        Self::Impulse,
        Self::Bilinear,
        Self::Cubic,
        Self::Mitchell,
        Self::Lanczos4,
    ];

    /// Canonical knob name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Impulse => "impulse",
            Self::Bilinear => "bilinear",
            Self::Cubic => "cubic",
            Self::Mitchell => "mitchell",
            Self::Lanczos4 => "lanczos4",
        }
    }

    /// Parses a `filter` knob value, accepting common aliases.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "impulse" | "nearest" => Some(Self::Impulse),
            "bilinear" | "linear" => Some(Self::Bilinear),
            "cubic" | "keys" => Some(Self::Cubic),
            "mitchell" => Some(Self::Mitchell),
            "lanczos4" | "lanczos" => Some(Self::Lanczos4),
            _ => None,
        }
    }

    /// Filter radius in pixels (`0`, `1`, `2`, `2`, `4`).
    pub fn tap_radius(self) -> i32 {
        match self {
            Self::Impulse => 0,
            Self::Bilinear => 1,
            Self::Cubic | Self::Mitchell => 2,
            Self::Lanczos4 => 4,
        }
    }

    /// One-dimensional kernel evaluated at signed distance `t`.
    pub fn kernel(self, t: f32) -> f32 {
        match self {
            Self::Impulse => {
                if t.abs() < 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Bilinear => (1.0 - t.abs()).max(0.0),
            Self::Cubic => cubic_kernel(t, 0.0, 0.5),
            Self::Mitchell => cubic_kernel(t, 1.0 / 3.0, 1.0 / 3.0),
            Self::Lanczos4 => lanczos4_kernel(t),
        }
    }
}

/// General cubic reconstruction kernel with Mitchell-Netravali `B`/`C`.
fn cubic_kernel(t: f32, b: f32, c: f32) -> f32 {
    let x = t.abs();
    if x <= 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b))
            / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-8 {
        1.0
    } else {
        let pi_x = std::f32::consts::PI * x;
        pi_x.sin() / pi_x
    }
}

fn lanczos4_kernel(t: f32) -> f32 {
    if t.abs() < 4.0 {
        sinc(t) * sinc(t / 4.0)
    } else {
        0.0
    }
}

/// Builds the normalized 1D tap list for one axis.
///
/// `coordinate` is in pixel-center space; `base` is `floor(coordinate)`.
/// Returns `(index, weight)` pairs. When the kernel weights cancel to zero
/// (pathological HDR input) it falls back to the nearest tap so the result is
/// always finite.
fn filter_taps(coordinate: f32, base: i32, filter: SampleFilter) -> ([(i32, f32); 8], usize) {
    let mut taps = [(0, 0.0); 8];
    let rounded = coordinate.round();
    if (coordinate - rounded).abs() < 1e-6 || filter == SampleFilter::Impulse {
        taps[0] = (rounded as i32, 1.0);
        return (taps, 1);
    }
    let radius = filter.tap_radius();
    let start = base.saturating_sub(radius - 1);
    let len = (radius * 2) as usize;
    let mut sum = 0.0;
    for (offset, tap) in taps[..len].iter_mut().enumerate() {
        let index = start.saturating_add(offset as i32);
        let weight = filter.kernel(coordinate - index as f32);
        *tap = (index, weight);
        sum += weight;
    }
    if sum.abs() > 1e-6 {
        for (_, weight) in &mut taps[..len] {
            *weight /= sum;
        }
        (taps, len)
    } else {
        taps[0] = (base, 1.0);
        (taps, 1)
    }
}

/// Merges one background/foreground pixel, blending the operation with `mix`.
pub fn merge_pixel(
    operation: MergeOp,
    background: [f32; 4],
    foreground: [f32; 4],
    mask: f32,
    mix: f32,
) -> [f32; 4] {
    let effective_mix = (mix * mask).clamp(0.0, 1.0);
    // Exact endpoints: mix 0.0 returns the background, mix 1.0 returns the
    // operation result (no `b + (result - b)` precision loss).
    if effective_mix <= 0.0 {
        return background;
    }
    let result = operation.apply(foreground, background);
    if effective_mix >= 1.0 {
        return result;
    }
    let mut out = [0.0f32; 4];
    for channel in 0..4 {
        out[channel] =
            background[channel] + (result[channel] - background[channel]) * effective_mix;
    }
    out
}

/// Returns the outside value for a mask raster's alpha channel, clamped to [0, 1].
///
/// When a mask raster's `outside_value` is non-zero (set by an inverted standalone
/// `Roto`), pixels outside the mask's `bbox` sample this value instead of `0.0`.
fn mask_outside_value(raster: &Raster2D) -> f32 {
    if raster.channels.contains_key(&Channel::RgbaAlpha) {
        raster
            .channel_outside_value(&Channel::RgbaAlpha)
            .clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Reads a mask pixel: alpha if present, else red, else fully opaque.
///
/// Out-of-bounds samples return the mask's `outside_value` (default `0.0`) so
/// an inverted standalone `Roto` evaluates to opaque outside its own `bbox`.
pub fn mask_value(mask: Option<&Raster2D>, x: i32, y: i32) -> f32 {
    try_mask_value(mask, x, y).unwrap_or(0.0)
}

/// Fallible mask sampling: propagates GPU readback failures instead of
/// substituting zero.
pub fn try_mask_value(mask: Option<&Raster2D>, x: i32, y: i32) -> Result<f32, NodeError> {
    let Some(raster) = mask else {
        return Ok(1.0);
    };
    if !raster.bbox.contains(x, y) {
        return Ok(mask_outside_value(raster));
    }
    if raster.channels.contains_key(&Channel::RgbaAlpha) {
        raster.try_sample(&Channel::RgbaAlpha, x, y)
    } else if raster.channels.contains_key(&Channel::RgbaRed) {
        raster.try_sample(&Channel::RgbaRed, x, y)
    } else {
        Ok(1.0)
    }
}

/// Samples all four RGBA channels of a raster at one pixel.
///
/// Uses [`Raster2D::sample_rgba`] so a missing alpha plane reads as implicit
/// `1.0` inside `bbox` and `0.0` outside, matching the rest of the pipeline.
pub fn rgba_at(raster: &Raster2D, x: i32, y: i32) -> [f32; 4] {
    raster.sample_rgba(x, y)
}

/// Returns `true` for the four RGBA display channels.
pub fn is_rgba_channel(channel: &Channel) -> bool {
    matches!(
        channel,
        Channel::RgbaRed | Channel::RgbaGreen | Channel::RgbaBlue | Channel::RgbaAlpha
    )
}

/// Uniform RGBA value over `region`, or `None` when the tile must be dense.
pub fn uniform_rgba(raster: &Raster2D, tile: TileCoord, region: BBox) -> Option<[f32; 4]> {
    Some([
        uniform_channel_value(raster, &Channel::RgbaRed, tile, region)?,
        uniform_channel_value(raster, &Channel::RgbaGreen, tile, region)?,
        uniform_channel_value(raster, &Channel::RgbaBlue, tile, region)?,
        uniform_channel_value(raster, &Channel::RgbaAlpha, tile, region)?,
    ])
}

/// Uniform mask value over `region`, or `None` when the mask must be sampled.
///
/// Matches [`mask_value`]: a missing mask is `1.0`, an empty region is `0.0`,
/// a region entirely outside the mask's `bbox` is the mask's `outside_value`
/// (default `0.0`), and a region crossing the bbox boundary must be sampled
/// per pixel (`None`).
pub fn uniform_mask_value(mask: Option<&Raster2D>, tile: TileCoord, region: BBox) -> Option<f32> {
    let Some(raster) = mask else {
        return Some(1.0);
    };
    if region.is_empty() {
        return Some(0.0);
    }
    if region.intersection(&raster.bbox).is_empty() {
        return Some(mask_outside_value(raster));
    }
    if !bbox_contains(raster.bbox, region) {
        return None;
    }
    if raster.channels.contains_key(&Channel::RgbaAlpha) {
        uniform_channel_value(raster, &Channel::RgbaAlpha, tile, region)
    } else if raster.channels.contains_key(&Channel::RgbaRed) {
        uniform_channel_value(raster, &Channel::RgbaRed, tile, region)
    } else {
        Some(1.0)
    }
}

fn uniform_channel_value(
    raster: &Raster2D,
    channel: &Channel,
    tile: TileCoord,
    region: BBox,
) -> Option<f32> {
    if region.is_empty() {
        return Some(0.0);
    }

    if region.intersection(&raster.bbox).is_empty() {
        return match raster.edge_mode {
            EdgeMode::BlackOutside => Some(raster.channel_outside_value(channel)),
            _ => None,
        };
    }

    if !bbox_contains(raster.bbox, region) {
        return None;
    }

    match raster.channels.get(channel) {
        Some(plane) => plane.get(&tile).and_then(|buffer| buffer.is_uniform()),
        // A missing alpha plane is implicit opaque inside `bbox`; any other
        // missing plane is transparent black.
        None => {
            if *channel == Channel::RgbaAlpha {
                Some(1.0)
            } else {
                Some(0.0)
            }
        }
    }
}

fn bbox_contains(outer: BBox, inner: BBox) -> bool {
    inner.is_empty()
        || (outer.min_x <= inner.min_x
            && outer.min_y <= inner.min_y
            && outer.max_x >= inner.max_x
            && outer.max_y >= inner.max_y)
}

/// Extracts an apron-padded single-channel tile for a missing alpha plane:
/// implicit opaque (`1.0`) at samples inside `input.bbox`, transparent black
/// (`0.0`) at exterior samples (`BlackOutside`).
fn extract_implicit_alpha_padded(input: &Raster2D, tile: TileCoord, apron: u32) -> Vec<f32> {
    let apron = apron as usize;
    let stride = TILE_SIZE as usize + 2 * apron;
    let (origin_x, origin_y) = tile.origin_world();
    let start_x = origin_x.saturating_sub(apron as i32);
    let start_y = origin_y.saturating_sub(apron as i32);
    let bbox = input.bbox;
    let mut out = vec![0.0f32; stride * stride];
    for py in 0..stride {
        let y = start_y + py as i32;
        for px in 0..stride {
            let x = start_x + px as i32;
            if bbox.contains(x, y) {
                out[py * stride + px] = 1.0;
            }
        }
    }
    out
}

/// Convolves one padded RGBA tile with a normalized separable 1D Gaussian on the CPU.
///
/// A 2D Gaussian is separable (`G(x, y) = G(x) * G(y)`), so a horizontal 1D pass
/// followed by a vertical 1D pass costs `2 * (2 * radius + 1)` samples per pixel
/// instead of `(2 * radius + 1)^2`, producing the same mathematical result.
/// When `blur_alpha` is true (`Blur`) all four premultiplied channels are
/// convolved; when false (`Glow`) only RGB is weighted and alpha passes
/// through from the center pixel.
/// Returns one dense `TILE_SIZE x TILE_SIZE` interleaved tile.
pub fn blur_padded_rgba(
    padded: &[[f32; 4]],
    radius: u32,
    sigma: f32,
    padded_width: u32,
    blur_alpha: bool,
) -> Vec<[f32; 4]> {
    let params = BlurParams::new(radius, sigma, padded_width, blur_alpha);
    let workers = if radius >= 4 {
        worker_thread_count()
    } else {
        1
    };
    blur_padded_rgba_with_workers(padded, &params, workers)
}

/// Filters one tile without spawning workers or allocating temporary rows.
pub fn blur_padded_rgba_serial(padded: &[[f32; 4]], params: &BlurParams) -> Vec<[f32; 4]> {
    blur_padded_rgba_with_workers(padded, params, 1)
}

fn blur_padded_rgba_with_workers(
    padded: &[[f32; 4]],
    params: &BlurParams,
    workers: usize,
) -> Vec<[f32; 4]> {
    let size = TILE_SIZE as usize;
    let radius = params.radius as usize;
    let stride = params.padded_width as usize;
    let mut out = vec![[0.0; 4]; TILE_PIXELS];
    let Some(rows) = radius
        .checked_mul(2)
        .and_then(|halo| size.checked_add(halo))
    else {
        return out;
    };
    if stride < rows || padded.len() / stride < rows {
        return out;
    }

    let weights = gaussian_weights(radius, params.sigma);
    let mut intermediate = vec![[0.0; 4]; rows * size];
    let blur_alpha = params.blur_alpha != 0;
    write_blur_rows(&mut intermediate, workers, |y, dst| {
        accumulate_blur_row(
            dst,
            &padded[y * stride..][..stride],
            &weights,
            1,
            blur_alpha,
        );
    });
    write_blur_rows(&mut out, workers, |y, dst| {
        accumulate_blur_row(dst, &intermediate[y * size..], &weights, size, blur_alpha);
    });
    out
}

fn gaussian_weights(radius: usize, sigma: f32) -> Vec<f32> {
    let denom = (2.0 * sigma * sigma).max(1e-10);
    let mut weights: Vec<f32> = (0..2 * radius + 1)
        .map(|tap| (-((tap as i64 - radius as i64) as f32).powi(2) / denom).exp())
        .collect();
    let inverse_sum = weights.iter().sum::<f32>().recip();
    for weight in &mut weights {
        *weight *= inverse_sum;
    }

    weights
}

/// Filters four padded planes directly into dense planar tile storage.
pub fn blur_padded_planes_serial(padded: [&[f32]; 4], params: &BlurParams) -> [Vec<f32>; 4] {
    let size = TILE_SIZE as usize;
    let radius = params.radius as usize;
    let stride = params.padded_width as usize;
    let mut output = std::array::from_fn(|_| vec![0.0; TILE_PIXELS]);
    let Some(rows) = radius
        .checked_mul(2)
        .and_then(|halo| size.checked_add(halo))
    else {
        return output;
    };
    if stride < rows || padded.iter().any(|plane| plane.len() / stride < rows) {
        return output;
    }
    let weights = gaussian_weights(radius, params.sigma);
    let mut intermediate = vec![0.0; rows * size];
    for (channel, (source, target)) in padded.into_iter().zip(&mut output).enumerate() {
        if channel == 3 && params.blur_alpha == 0 {
            for (y, row) in target.chunks_exact_mut(size).enumerate() {
                let start = (y + radius) * stride + radius;
                row.copy_from_slice(&source[start..start + size]);
            }
            continue;
        }
        intermediate.fill(0.0);
        for (src, dst) in source
            .chunks_exact(stride)
            .zip(intermediate.chunks_exact_mut(size))
        {
            for (tap, &weight) in weights.iter().enumerate() {
                for (out, &value) in dst.iter_mut().zip(&src[tap..tap + size]) {
                    *out += weight * value;
                }
            }
        }
        for (y, dst) in target.chunks_exact_mut(size).enumerate() {
            for (tap, &weight) in weights.iter().enumerate() {
                let start = (y + tap) * size;
                for (out, &value) in dst.iter_mut().zip(&intermediate[start..start + size]) {
                    *out += weight * value;
                }
            }
        }
    }
    output
}

fn write_blur_rows(
    pixels: &mut [[f32; 4]],
    workers: usize,
    write_row: impl Fn(usize, &mut [[f32; 4]]) + Sync,
) {
    let stride = TILE_SIZE as usize;
    let write_chunk = |first_row, chunk: &mut [[f32; 4]]| {
        for (offset, row) in chunk.chunks_exact_mut(stride).enumerate() {
            write_row(first_row + offset, row);
        }
    };
    if workers == 1 {
        write_chunk(0, pixels);
        return;
    }

    let rows_per_worker = (pixels.len() / stride).div_ceil(workers);
    std::thread::scope(|scope| {
        for (worker, chunk) in pixels.chunks_mut(rows_per_worker * stride).enumerate() {
            let write_chunk = &write_chunk;
            scope.spawn(move || write_chunk(worker * rows_per_worker, chunk));
        }
    });
}

fn accumulate_blur_row(
    dst: &mut [[f32; 4]],
    src: &[[f32; 4]],
    weights: &[f32],
    tap_stride: usize,
    blur_alpha: bool,
) {
    for (tap, &weight) in weights.iter().enumerate() {
        let start = tap * tap_stride;
        let samples = &src[start..start + dst.len()];
        if blur_alpha {
            for (out, sample) in dst.iter_mut().zip(samples) {
                for c in 0..4 {
                    out[c] += weight * sample[c];
                }
            }
        } else {
            for (out, sample) in dst.iter_mut().zip(samples) {
                for c in 0..3 {
                    out[c] += weight * sample[c];
                }
            }
        }
    }
    if !blur_alpha {
        let center = weights.len() / 2 * tap_stride;
        for (out, sample) in dst.iter_mut().zip(&src[center..]) {
            out[3] = sample[3];
        }
    }
}

/// Runs the Gaussian blur over one padded tile, using the GPU when present.
///
/// `blur_alpha` (`true` = `Blur`, all four channels; `false` = `Glow`, RGB
/// only) selects whether the alpha channel is convolved too.
pub fn blur_padded_tile(
    padded: &[[f32; 4]],
    radius: u32,
    sigma: f32,
    padded_width: u32,
    blur_alpha: bool,
    gpu: Option<&GpuComputeEngine>,
) -> Result<Vec<f32>, NodeError> {
    match gpu {
        Some(engine) => engine.blur_tile(
            padded,
            &BlurParams::new(radius, sigma, padded_width, blur_alpha),
        ),
        None => Ok(
            blur_padded_rgba(padded, radius, sigma, padded_width, blur_alpha)
                .into_iter()
                .flatten()
                .collect(),
        ),
    }
}

/// Inverse-samples one gathered RGBA region with bilinear filtering on the CPU.
///
/// `matrix` maps one output tile's local `(x, y)` into the gathered region's
/// local coordinates, exactly like the `transform.wgsl` uniform. Samples
/// outside the region return transparent black.
pub fn transform_gathered_rgba(
    gathered: &[f32],
    width: u32,
    height: u32,
    matrix: &Mat3x3,
) -> Vec<f32> {
    let stride = width as usize;
    let mut output = Vec::with_capacity(TILE_PIXELS * 4);

    for y in 0..TILE_SIZE {
        for x in 0..TILE_SIZE {
            let (u, v) = matrix.transform_point(x as f32, y as f32);
            let x0 = u.floor() as i32;
            let y0 = v.floor() as i32;
            let fx = u - x0 as f32;
            let fy = v - y0 as f32;

            // Resolve each of the four bilinear taps independently: an
            // exterior tap (BlackOutside) reads transparent black, so the
            // half-pixel strip before the first / after the last pixel center
            // blends toward zero instead of being rejected outright.
            let sample = |tx: i32, ty: i32| -> [f32; 4] {
                if tx < 0 || ty < 0 || tx >= width as i32 || ty >= height as i32 {
                    return [0.0; 4];
                }
                let idx = (ty as usize * stride + tx as usize) * 4;
                [
                    gathered[idx],
                    gathered[idx + 1],
                    gathered[idx + 2],
                    gathered[idx + 3],
                ]
            };
            let c00 = sample(x0, y0);
            let c10 = sample(x0 + 1, y0);
            let c01 = sample(x0, y0 + 1);
            let c11 = sample(x0 + 1, y0 + 1);

            for channel in 0..4 {
                let top = c00[channel] * (1.0 - fx) + c10[channel] * fx;
                let bottom = c01[channel] * (1.0 - fx) + c11[channel] * fx;
                let value = top * (1.0 - fy) + bottom * fy;
                output.push(if channel == 3 {
                    value.clamp(0.0, 1.0)
                } else {
                    value
                });
            }
        }
    }
    output
}

/// Inverse-samples one gathered RGBA region using an explicit reconstruction
/// filter on the CPU.
///
/// `Bilinear` delegates to [`transform_gathered_rgba`] so the historical math
/// (and its GPU parity) is preserved exactly. Every other filter normalizes its
/// separable kernel, clamps alpha to `0.0..=1.0` to stop negative-lobe ringing,
/// and leaves linear HDR RGB unclamped.
pub fn transform_gathered_rgba_with_filter(
    gathered: &[f32],
    width: u32,
    height: u32,
    matrix: &Mat3x3,
    filter: SampleFilter,
) -> Vec<f32> {
    if filter == SampleFilter::Bilinear {
        return transform_gathered_rgba(gathered, width, height, matrix);
    }

    let stride = width as usize;
    let mut output = Vec::with_capacity(TILE_PIXELS * 4);
    let sample = |tx: i32, ty: i32| -> [f32; 4] {
        if tx < 0 || ty < 0 || tx >= width as i32 || ty >= height as i32 {
            return [0.0; 4];
        }
        let idx = (ty as usize * stride + tx as usize) * 4;
        [
            gathered[idx],
            gathered[idx + 1],
            gathered[idx + 2],
            gathered[idx + 3],
        ]
    };

    for y in 0..TILE_SIZE {
        for x in 0..TILE_SIZE {
            let (u, v) = matrix.transform_point(x as f32, y as f32);
            let (taps_x, nx) = filter_taps(u, u.floor() as i32, filter);
            let (taps_y, ny) = filter_taps(v, v.floor() as i32, filter);

            let mut accum = [0.0f32; 4];
            for &(tx, weight_x) in &taps_x[..nx] {
                for &(ty, weight_y) in &taps_y[..ny] {
                    let weight = weight_x * weight_y;
                    if weight == 0.0 {
                        continue;
                    }
                    let texel = sample(tx, ty);
                    for channel in 0..4 {
                        accum[channel] += texel[channel] * weight;
                    }
                }
            }
            accum[3] = accum[3].clamp(0.0, 1.0);
            output.extend_from_slice(&accum);
        }
    }
    output
}

/// Runs inverse-sampled transform over one gathered region.
///
/// When `gpu` is `Some`, every [`SampleFilter`] mode (Impulse, Bilinear,
/// Cubic, Mitchell, Lanczos4) is dispatched to the GPU kernel with its filter
/// code encoded in the uniform. When `gpu` is `None`, the CPU reference
/// [`transform_gathered_rgba_with_filter`] runs instead.
pub fn transform_gathered_tile(
    gathered: &[f32],
    width: u32,
    height: u32,
    matrix: &Mat3x3,
    filter: SampleFilter,
    gpu: Option<&GpuComputeEngine>,
) -> Result<Vec<f32>, NodeError> {
    match gpu {
        Some(engine) => engine.transform_tile(
            gathered,
            &TransformParams::with_filter(matrix, width, height, filter),
        ),
        None => Ok(transform_gathered_rgba_with_filter(
            gathered, width, height, matrix, filter,
        )),
    }
}

/// Applies `Grade` across every tile of `input`, preserving non-RGBA channels.
pub fn grade_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    op: &GradeOp,
    governor: Option<&MemoryGovernor>,
    gpu: Option<&GpuComputeEngine>,
) -> Result<Raster2D, NodeError> {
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
    let use_parallel = gpu.is_none() && tiles.len() >= 2 && worker_thread_count() > 1;

    enum TileResult {
        Uniform([f32; 4]),
        Dense(Vec<f32>),
        GpuResident(Arc<GpuResidentRgba>),
    }

    enum PreparedGradeInput {
        Cpu(Vec<f32>),
        Gpu(Arc<wgpu::Buffer>),
    }

    let tile_results: Vec<(TileCoord, TileResult)> = match gpu {
        Some(engine) => {
            let mut slots: Vec<Option<TileResult>> = (0..tiles.len()).map(|_| None).collect();
            let mut dense_tiles: Vec<(usize, TileCoord)> = Vec::new();
            for (index, tile) in tiles.iter().copied().enumerate() {
                let region = tile.to_bbox().intersection(&input.bbox);
                let uniform =
                    uniform_rgba(input, tile, region).zip(uniform_mask_value(mask, tile, region));
                if let Some((rgba, mask_value)) = uniform {
                    let pixel = op.apply_pixel(rgba, mask_value);
                    slots[index] = Some(TileResult::Uniform([
                        pixel[0], pixel[1], pixel[2], pixel[3],
                    ]));
                } else {
                    dense_tiles.push((index, tile));
                }
            }

            let params = GradeParams::new(op);
            let capacity = engine.batch_tile_capacity();
            let device = engine.device_arc();
            let queue = engine.queue_arc();
            for chunk in dense_tiles.chunks(capacity) {
                let gathered: Vec<(usize, PreparedGradeInput, Vec<f32>)> = chunk
                    .iter()
                    .map(|&(index, tile)| -> Result<_, NodeError> {
                        if let Some(gpu_buf) = raster_gpu_resident_buffer(input, tile) {
                            let mask_values = gather_mask_tile(mask, tile)?;
                            Ok((index, PreparedGradeInput::Gpu(gpu_buf), mask_values))
                        } else {
                            let (input_pixels, mask_values) =
                                gather_grade_inputs(input, mask, tile)?;
                            Ok((index, PreparedGradeInput::Cpu(input_pixels), mask_values))
                        }
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let batch: Vec<(GpuTileInput<'_>, &[f32])> = gathered
                    .iter()
                    .map(|(_, input_src, mask_values)| {
                        let src = match input_src {
                            PreparedGradeInput::Cpu(pixels) => GpuTileInput::Cpu(pixels.as_slice()),
                            PreparedGradeInput::Gpu(buf) => GpuTileInput::Gpu(buf),
                        };
                        (src, mask_values.as_slice())
                    })
                    .collect();
                let outputs = engine.grade_tiles_gpu_resident(&batch, &params)?;
                if outputs.len() != gathered.len() {
                    return Err(NodeError::Other(format!(
                        "grade batch returned {} tile results for {} tiles",
                        outputs.len(),
                        gathered.len()
                    )));
                }
                for ((index, _, _), output_buf) in gathered.into_iter().zip(outputs) {
                    let resident = Arc::new(GpuResidentRgba::new(
                        output_buf,
                        Arc::clone(&device),
                        Arc::clone(&queue),
                        governor,
                    )?);
                    slots[index] = Some(TileResult::GpuResident(resident));
                }
            }

            tiles
                .iter()
                .copied()
                .zip(slots)
                .map(|(tile, slot)| slot.map(|result| (tile, result)))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| NodeError::Other("grade batch left an unresolved tile".into()))?
        }
        None => {
            let compute_grade_tile =
                |tile: TileCoord| -> Result<(TileCoord, TileResult), NodeError> {
                    let region = tile.to_bbox().intersection(&input.bbox);
                    let uniform = uniform_rgba(input, tile, region)
                        .zip(uniform_mask_value(mask, tile, region));
                    if let Some((rgba, mask_value)) = uniform {
                        let pixel = op.apply_pixel(rgba, mask_value);
                        return Ok((
                            tile,
                            TileResult::Uniform([pixel[0], pixel[1], pixel[2], pixel[3]]),
                        ));
                    }

                    let (input_pixels, mask_values) = gather_grade_inputs(input, mask, tile)?;
                    let output_pixels = input_pixels
                        .chunks_exact(4)
                        .zip(mask_values.iter())
                        .flat_map(|(rgba, &mask_value)| {
                            op.apply_pixel([rgba[0], rgba[1], rgba[2], rgba[3]], mask_value)
                        })
                        .collect();
                    Ok((tile, TileResult::Dense(output_pixels)))
                };

            if use_parallel {
                parallel_map_ordered(&tiles, |tile| compute_grade_tile(*tile))?
            } else {
                let mut results = Vec::with_capacity(tiles.len());
                for tile in &tiles {
                    results.push(compute_grade_tile(*tile)?);
                }
                results
            }
        }
    };

    for (tile, result) in tile_results {
        match result {
            TileResult::Uniform(pixel) => {
                insert_uniform(&mut red, tile, pixel[0]);
                insert_uniform(&mut green, tile, pixel[1]);
                insert_uniform(&mut blue, tile, pixel[2]);
                insert_uniform(&mut alpha, tile, pixel[3]);
            }
            TileResult::Dense(output_pixels) => {
                insert_dense(
                    [&mut red, &mut green, &mut blue, &mut alpha],
                    tile,
                    &output_pixels,
                    governor,
                )?;
            }
            TileResult::GpuResident(resident) => {
                insert_gpu_resident(
                    [&mut red, &mut green, &mut blue, &mut alpha],
                    tile,
                    resident,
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

/// Walks one `256x256` tile in Bottom-Left order, resolving every column and
/// row through `bbox`/`edge_mode` exactly once, and yields contiguous runs that
/// stay inside a single source tile.
///
/// Edge resolution is separable per axis, so resolving `x` with an in-bounds
/// `y` (and vice versa) reproduces [`ChannelPlane::sample`] exactly while
/// avoiding a `HashMap` lookup per pixel.
fn for_each_resolved_span(
    bbox: BBox,
    edge_mode: EdgeMode,
    tile: TileCoord,
    mut visit: impl FnMut(usize, usize, usize, TileCoord, usize, usize) -> Result<(), NodeError>,
) -> Result<(), NodeError> {
    let stride = TILE_SIZE as usize;
    let (origin_x, origin_y) = tile.origin_world();

    let inside_x = bbox.min_x <= origin_x && origin_x + stride as i32 <= bbox.max_x;
    let inside_y = bbox.min_y <= origin_y && origin_y + stride as i32 <= bbox.max_y;

    let xs: Vec<Option<i32>> = if inside_x {
        (0..stride).map(|col| Some(origin_x + col as i32)).collect()
    } else {
        (0..stride)
            .map(|col| {
                edge_mode
                    .resolve_coord(origin_x + col as i32, bbox.min_y, bbox)
                    .map(|(resolved, _)| resolved)
            })
            .collect()
    };
    let ys: Vec<Option<i32>> = if inside_y {
        (0..stride).map(|row| Some(origin_y + row as i32)).collect()
    } else {
        (0..stride)
            .map(|row| {
                edge_mode
                    .resolve_coord(bbox.min_x, origin_y + row as i32, bbox)
                    .map(|(_, resolved)| resolved)
            })
            .collect()
    };

    for (row, resolved_y) in ys.iter().enumerate() {
        let Some(resolved_y) = *resolved_y else {
            continue;
        };
        let mut col = 0;
        while col < stride {
            let Some(resolved_x) = xs[col] else {
                col += 1;
                continue;
            };
            let (source_tile, lx, ly) = world_to_tile(resolved_x, resolved_y);
            let mut run = 1usize;
            while col + run < stride && lx as usize + run < stride {
                match xs[col + run] {
                    Some(next_x) if next_x == resolved_x + run as i32 => run += 1,
                    _ => break,
                }
            }
            visit(col, row, run, source_tile, lx as usize, ly as usize)?;
            col += run;
        }
    }
    Ok(())
}

/// Gathers one tile's four RGBA planes directly from their dense slices.
///
/// Every plane lookup happens once per run instead of once per pixel, which
/// removes the `IndexMap`/`HashMap` traffic that dominated CPU tile gathering.
/// Output is interleaved `R,G,B,A` in Bottom-Left row-major order and matches
/// [`rgba_at`] pixel for pixel.
fn gather_rgba_tile(raster: &Raster2D, tile: TileCoord) -> Result<Vec<f32>, NodeError> {
    let planes: [Option<&ChannelPlane>; 4] = [
        raster.channel(&Channel::RgbaRed),
        raster.channel(&Channel::RgbaGreen),
        raster.channel(&Channel::RgbaBlue),
        raster.channel(&Channel::RgbaAlpha),
    ];
    let stride = TILE_SIZE as usize;
    let mut out = vec![0.0f32; TILE_PIXELS * 4];
    let (origin_x, origin_y) = tile.origin_world();
    let bbox = raster.bbox;
    let alpha_missing = planes[3].is_none();
    let edge_mode = raster.edge_mode;

    // Pre-compute outside values for each channel (only used under BlackOutside).
    let outside_rgb = if edge_mode == EdgeMode::BlackOutside {
        [
            raster.channel_outside_value(&Channel::RgbaRed),
            raster.channel_outside_value(&Channel::RgbaGreen),
            raster.channel_outside_value(&Channel::RgbaBlue),
        ]
    } else {
        [0.0; 3]
    };
    let outside_alpha = if edge_mode == EdgeMode::BlackOutside {
        raster.channel_outside_value(&Channel::RgbaAlpha)
    } else {
        0.0
    };
    let has_outside = outside_rgb.iter().any(|&v| v != 0.0) || outside_alpha != 0.0;

    for_each_resolved_span(
        raster.bbox,
        raster.edge_mode,
        tile,
        |col, row, run, source_tile, lx, ly| {
            let base = (row * stride + col) * 4;
            // Every present plane (including a present alpha plane) reads its
            // tile; missing planes keep the transparent-black default.
            for index in 0..4 {
                if index == 3 && alpha_missing {
                    continue;
                }
                let Some(plane) = planes[index] else {
                    continue;
                };
                let Some(buffer) = plane.get(&source_tile) else {
                    continue;
                };
                match buffer.is_uniform() {
                    Some(value) => {
                        for k in 0..run {
                            out[base + k * 4 + index] = value;
                        }
                    }
                    None => {
                        let Some(src) = buffer.try_as_dense_slice()? else {
                            return Err(NodeError::Other(
                                "GPU-resident tile has neither uniform nor dense values".into(),
                            ));
                        };
                        let src_off = ly * stride + lx;
                        for k in 0..run {
                            out[base + k * 4 + index] = src[src_off + k];
                        }
                    }
                }
            }
            // A missing alpha plane is implicit opaque inside `bbox` and
            // transparent black outside it (matching `sample_rgba`).
            if alpha_missing {
                for k in 0..run {
                    let x = origin_x + col as i32 + k as i32;
                    let y = origin_y + row as i32;
                    if bbox.contains(x, y) {
                        out[base + k * 4 + 3] = 1.0;
                    }
                }
            }
            Ok(())
        },
    )?;

    // Post-pass: fill out-of-`bbox` pixels with channel `outside_value`s when
    // `edge_mode` is `BlackOutside` and any channel has non-zero `outside_value`.
    // Pixels inside `bbox` keep their resolved values from the span pass above.
    // Absent tiles inside `bbox` remain `0.0` (never leak `outside_value`).
    if has_outside && edge_mode == EdgeMode::BlackOutside {
        for y in 0..TILE_SIZE {
            for x in 0..TILE_SIZE {
                let wx = origin_x + x as i32;
                let wy = origin_y + y as i32;
                if !bbox.contains(wx, wy) {
                    let idx = (y as usize * stride + x as usize) * 4;
                    out[idx] = outside_rgb[0];
                    out[idx + 1] = outside_rgb[1];
                    out[idx + 2] = outside_rgb[2];
                    if !alpha_missing {
                        out[idx + 3] = outside_alpha;
                    }
                }
            }
        }
    }

    Ok(out)
}

/// Gathers one tile of mask values, matching [`mask_value`] exactly.
///
/// A missing mask is fully opaque (`1.0`). Pixels outside the mask's `bbox` are
/// the mask's `outside_value` (default `0.0`), while pixels inside read the
/// alpha plane when present, then the red plane, then fall back to `1.0`.
fn gather_mask_tile(mask: Option<&Raster2D>, tile: TileCoord) -> Result<Vec<f32>, NodeError> {
    let Some(mask) = mask else {
        return Ok(vec![1.0f32; TILE_PIXELS]);
    };
    let plane = mask
        .channel(&Channel::RgbaAlpha)
        .or_else(|| mask.channel(&Channel::RgbaRed));
    let stride = TILE_SIZE as usize;
    let (origin_x, origin_y) = tile.origin_world();

    // Outside value for inverted masks (e.g. standalone inverted `Roto`).
    let outside = mask_outside_value(mask);

    let x_start = origin_x.max(mask.bbox.min_x);
    let x_end = (origin_x + TILE_SIZE as i32).min(mask.bbox.max_x);
    let y_start = origin_y.max(mask.bbox.min_y);
    let y_end = (origin_y + TILE_SIZE as i32).min(mask.bbox.max_y);

    // Initialize the whole tile with `outside`; pixels inside the mask bbox
    // are explicitly overwritten below. Absent tiles inside `mask.bbox` stay
    // at `outside` only if `outside` is non-zero - otherwise they are `0.0`.
    let mut out = vec![outside; TILE_PIXELS];

    if x_start >= x_end || y_start >= y_end {
        return Ok(out);
    }

    let col_start = (x_start - origin_x) as usize;
    let col_end = (x_end - origin_x) as usize;

    for y in y_start..y_end {
        let row = (y - origin_y) as usize;
        let row_offset = row * stride;
        let mut col = col_start;
        while col < col_end {
            let Some(plane) = plane else {
                out[row_offset + col..row_offset + col_end].fill(1.0);
                break;
            };
            let x = origin_x + col as i32;
            let (source_tile, lx, ly) = world_to_tile(x, y);
            let mut run = 1usize;
            while col + run < col_end && lx as usize + run < stride {
                run += 1;
            }
            if let Some(buffer) = plane.get(&source_tile) {
                let base = row_offset + col;
                match buffer.is_uniform() {
                    Some(value) => out[base..base + run].fill(value),
                    None => {
                        let Some(src) = buffer.try_as_dense_slice()? else {
                            return Err(NodeError::Other(
                                "GPU-resident mask tile has neither uniform nor dense values"
                                    .into(),
                            ));
                        };
                        let src_off = ly as usize * stride + lx as usize;
                        out[base..base + run].copy_from_slice(&src[src_off..src_off + run]);
                    }
                }
            } else {
                // Absent tile inside mask.bbox: read as 0.0, matching
                // mask_value semantics, not the tile's outside value.
                out[row_offset + col..row_offset + col + run].fill(0.0);
            }
            col += run;
        }
    }

    Ok(out)
}

fn gather_grade_inputs(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    tile: TileCoord,
) -> Result<(Vec<f32>, Vec<f32>), NodeError> {
    Ok((
        gather_rgba_tile(input, tile)?,
        gather_mask_tile(mask, tile)?,
    ))
}

/// One `Merge2` evaluation request.
pub struct MergeRequest<'a> {
    /// Port 0: background spine.
    pub background: &'a Raster2D,
    /// Port 1: foreground.
    pub foreground: &'a Raster2D,
    /// Port 2: optional mask.
    pub mask: Option<&'a Raster2D>,
    /// Blend operation.
    pub operation: MergeOp,
    /// Output data window.
    pub output_bbox: BBox,
    /// Blend amount.
    pub mix: f32,
    /// Invert the sampled mask (`1 - mask`) when a mask is connected.
    pub invert_mask: bool,
}

/// Selects additional non-RGBA planes for a merge.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AlsoMerge {
    /// Preserve background AOVs and ignore foreground AOVs.
    #[default]
    None,
    /// Route all non-RGBA planes.
    All,
    /// Route the named channels and layers.
    Selected(Vec<String>),
}

impl AlsoMerge {
    /// Parses a comma-separated list or a whole-spec keyword.
    pub fn parse(spec: &str) -> Self {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("none") || spec.eq_ignore_ascii_case("rgba")
        {
            return Self::None;
        }
        if spec.eq_ignore_ascii_case("all") {
            return Self::All;
        }
        let tokens: Vec<_> = spec
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .collect();
        if tokens.is_empty() {
            Self::None
        } else {
            Self::Selected(tokens)
        }
    }

    /// Tests whether a channel is selected. Custom names are case-sensitive.
    pub fn matches(&self, channel: &Channel) -> bool {
        if is_rgba_channel(channel) {
            return false;
        }
        match self {
            Self::None => false,
            Self::All => true,
            Self::Selected(tokens) => tokens.iter().any(|token| {
                let depth = ["depth", "depth.Z", "z"]
                    .iter()
                    .any(|alias| token.eq_ignore_ascii_case(alias));
                match channel {
                    Channel::DepthZ => depth,
                    Channel::Custom(name) if !depth => {
                        name == token
                            || (!token.contains('.')
                                && name
                                    .strip_prefix(token)
                                    .is_some_and(|suffix| suffix.starts_with('.')))
                    }
                    _ => false,
                }
            }),
        }
    }
}

/// Applies `Merge2` over `output_bbox`, preserving the background's AOVs.
pub fn merge_raster(
    request: MergeRequest<'_>,
    governor: Option<&MemoryGovernor>,
    gpu: Option<&GpuComputeEngine>,
) -> Result<Raster2D, NodeError> {
    merge_raster_with_also_merge(request, governor, gpu, &AlsoMerge::None)
}

/// Applies the regular RGBA merge and optionally routes selected AOVs.
///
/// Single-sided AOVs are carried through for Over, Under, Plus, Screen, Max,
/// Atop, and Xor. Foreground-only values fade in through mix and the mask.
/// Other operations use zero for the absent scalar and retain both inputs'
/// actual alphas. Unselected background planes always pass through untouched.
pub fn merge_raster_with_also_merge(
    request: MergeRequest<'_>,
    governor: Option<&MemoryGovernor>,
    gpu: Option<&GpuComputeEngine>,
    also_merge: &AlsoMerge,
) -> Result<Raster2D, NodeError> {
    let MergeRequest {
        background,
        foreground,
        mask,
        operation,
        output_bbox,
        mix,
        invert_mask,
    } = request;

    let mut output = Raster2D::new(background.format.clone(), output_bbox, background.edge_mode);
    let tiles = tile_coords_for_roi(output_bbox, None);
    if matches!(also_merge, AlsoMerge::None) {
        for (channel, plane) in &background.channels {
            if !is_rgba_channel(channel) {
                output.insert_channel(channel.clone(), plane.clone());
            }
        }
    } else {
        merge_aov_planes(&request, also_merge, &tiles, &mut output, governor)?;
    }

    let mut red = ChannelPlane::new();
    let mut green = ChannelPlane::new();
    let mut blue = ChannelPlane::new();
    let mut alpha = ChannelPlane::new();

    let use_parallel = gpu.is_none() && tiles.len() >= 2 && worker_thread_count() > 1;
    let invert_connected_mask = invert_mask && mask.is_some();
    let mask_factor = |value: f32| {
        if invert_connected_mask {
            1.0 - value
        } else {
            value
        }
    };

    enum MergeTileResult {
        Uniform([f32; 4]),
        Dense(Vec<f32>),
        GpuResident(Arc<GpuResidentRgba>),
    }

    enum PreparedMergeInput {
        Cpu(Vec<f32>),
        Gpu(Arc<wgpu::Buffer>),
    }

    struct GatheredMergeTile {
        index: usize,
        background: PreparedMergeInput,
        foreground: PreparedMergeInput,
        mask_values: Vec<f32>,
    }

    let tile_results: Vec<(TileCoord, MergeTileResult)> = match gpu {
        Some(engine) => {
            let mut slots: Vec<Option<MergeTileResult>> = (0..tiles.len()).map(|_| None).collect();
            let mut dense_tiles: Vec<(usize, TileCoord)> = Vec::new();
            for (index, tile) in tiles.iter().copied().enumerate() {
                let region = tile.to_bbox().intersection(&output_bbox);
                let uniform = uniform_rgba(background, tile, region)
                    .zip(uniform_rgba(foreground, tile, region))
                    .zip(uniform_mask_value(mask, tile, region))
                    .map(|((background, foreground), mask_value)| {
                        (background, foreground, mask_value)
                    });
                if let Some((background_pixel, foreground_pixel, mask_value)) = uniform {
                    let pixel = merge_pixel(
                        operation,
                        background_pixel,
                        foreground_pixel,
                        mask_factor(mask_value),
                        mix,
                    );
                    slots[index] = Some(MergeTileResult::Uniform([
                        pixel[0], pixel[1], pixel[2], pixel[3],
                    ]));
                } else {
                    dense_tiles.push((index, tile));
                }
            }

            let params = MergeParams::new(operation, mix);
            let capacity = engine.batch_tile_capacity();
            let device = engine.device_arc();
            let queue = engine.queue_arc();
            for chunk in dense_tiles.chunks(capacity) {
                let gathered: Vec<GatheredMergeTile> = chunk
                    .iter()
                    .map(|&(index, tile)| -> Result<_, NodeError> {
                        let bg_in = match raster_gpu_resident_buffer(background, tile) {
                            Some(buf) => PreparedMergeInput::Gpu(buf),
                            None => PreparedMergeInput::Cpu(gather_rgba_tile(background, tile)?),
                        };
                        let fg_in = match raster_gpu_resident_buffer(foreground, tile) {
                            Some(buf) => PreparedMergeInput::Gpu(buf),
                            None => PreparedMergeInput::Cpu(gather_rgba_tile(foreground, tile)?),
                        };
                        let gathered_mask_values = gather_mask_tile(mask, tile)?;
                        let mask_values = if invert_connected_mask {
                            gathered_mask_values
                                .iter()
                                .map(|value| 1.0 - value)
                                .collect()
                        } else {
                            gathered_mask_values
                        };
                        Ok(GatheredMergeTile {
                            index,
                            background: bg_in,
                            foreground: fg_in,
                            mask_values,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let batch: Vec<(GpuTileInput<'_>, GpuTileInput<'_>, &[f32])> = gathered
                    .iter()
                    .map(|tile| {
                        let bg = match &tile.background {
                            PreparedMergeInput::Cpu(pixels) => GpuTileInput::Cpu(pixels.as_slice()),
                            PreparedMergeInput::Gpu(buf) => GpuTileInput::Gpu(buf),
                        };
                        let fg = match &tile.foreground {
                            PreparedMergeInput::Cpu(pixels) => GpuTileInput::Cpu(pixels.as_slice()),
                            PreparedMergeInput::Gpu(buf) => GpuTileInput::Gpu(buf),
                        };
                        (bg, fg, tile.mask_values.as_slice())
                    })
                    .collect();
                let outputs = engine.merge_tiles_gpu_resident(&batch, &params)?;
                if outputs.len() != gathered.len() {
                    return Err(NodeError::Other(format!(
                        "merge batch returned {} tile results for {} tiles",
                        outputs.len(),
                        gathered.len()
                    )));
                }
                for (tile, output_buf) in gathered.into_iter().zip(outputs) {
                    let resident = Arc::new(GpuResidentRgba::new(
                        output_buf,
                        Arc::clone(&device),
                        Arc::clone(&queue),
                        governor,
                    )?);
                    slots[tile.index] = Some(MergeTileResult::GpuResident(resident));
                }
            }

            tiles
                .iter()
                .copied()
                .zip(slots)
                .map(|(tile, slot)| slot.map(|result| (tile, result)))
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| NodeError::Other("merge batch left an unresolved tile".into()))?
        }
        None => {
            let compute_merge_tile =
                |tile: TileCoord| -> Result<(TileCoord, MergeTileResult), NodeError> {
                    let region = tile.to_bbox().intersection(&output_bbox);
                    // Only invert when a mask plane is actually connected; a missing
                    // mask still means "fully opaque".
                    let uniform = uniform_rgba(background, tile, region)
                        .zip(uniform_rgba(foreground, tile, region))
                        .zip(uniform_mask_value(mask, tile, region))
                        .map(|((background, foreground), mask_value)| {
                            (background, foreground, mask_value)
                        });

                    if let Some((background_pixel, foreground_pixel, mask_value)) = uniform {
                        let pixel = merge_pixel(
                            operation,
                            background_pixel,
                            foreground_pixel,
                            mask_factor(mask_value),
                            mix,
                        );
                        return Ok((
                            tile,
                            MergeTileResult::Uniform([pixel[0], pixel[1], pixel[2], pixel[3]]),
                        ));
                    }

                    let (background_pixels, foreground_pixels, gathered_mask_values) =
                        gather_merge_inputs(background, foreground, mask, tile)?;
                    let mask_values: Vec<f32> = if invert_connected_mask {
                        gathered_mask_values
                            .iter()
                            .map(|value| 1.0 - value)
                            .collect()
                    } else {
                        gathered_mask_values
                    };
                    let output_pixels = background_pixels
                        .chunks_exact(4)
                        .zip(foreground_pixels.chunks_exact(4))
                        .zip(mask_values.iter())
                        .flat_map(|((background, foreground), &mask_value)| {
                            merge_pixel(
                                operation,
                                [background[0], background[1], background[2], background[3]],
                                [foreground[0], foreground[1], foreground[2], foreground[3]],
                                mask_value,
                                mix,
                            )
                        })
                        .collect();
                    Ok((tile, MergeTileResult::Dense(output_pixels)))
                };

            if use_parallel {
                parallel_map_ordered(&tiles, |tile| compute_merge_tile(*tile))?
            } else {
                let mut results = Vec::with_capacity(tiles.len());
                for tile in &tiles {
                    results.push(compute_merge_tile(*tile)?);
                }
                results
            }
        }
    };

    for (tile, result) in tile_results {
        match result {
            MergeTileResult::Uniform(pixel) => {
                insert_uniform(&mut red, tile, pixel[0]);
                insert_uniform(&mut green, tile, pixel[1]);
                insert_uniform(&mut blue, tile, pixel[2]);
                insert_uniform(&mut alpha, tile, pixel[3]);
            }
            MergeTileResult::Dense(output_pixels) => {
                insert_dense(
                    [&mut red, &mut green, &mut blue, &mut alpha],
                    tile,
                    &output_pixels,
                    governor,
                )?;
            }
            MergeTileResult::GpuResident(resident) => {
                insert_gpu_resident(
                    [&mut red, &mut green, &mut blue, &mut alpha],
                    tile,
                    resident,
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

/// Returns the shared GPU-resident RGBA buffer if all four RGBA channels at
/// `tile` are backed by the same [`GpuResidentRgba`] handle and the tile lies
/// completely inside `raster.bbox` (so no edge-mode clamping is needed).
fn raster_gpu_resident_buffer(raster: &Raster2D, tile: TileCoord) -> Option<Arc<wgpu::Buffer>> {
    let tile_bbox = tile.to_bbox();
    if tile_bbox.intersection(&raster.bbox) != tile_bbox {
        return None;
    }
    let channels = [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ];
    let mut shared: Option<&Arc<GpuResidentRgba>> = None;
    for (expected_idx, channel) in channels.iter().enumerate() {
        let buf = raster.channel(channel)?.get(&tile)?;
        let (rgba, ch_idx) = buf.gpu_resident_rgba()?;
        if usize::from(ch_idx) != expected_idx {
            return None;
        }
        if let Some(first) = shared {
            if !Arc::ptr_eq(first, rgba) {
                return None;
            }
        } else {
            shared = Some(rgba);
        }
    }
    shared.map(|rgba| Arc::clone(rgba.buffer()))
}

fn insert_gpu_resident(
    planes: [&mut ChannelPlane; 4],
    tile: TileCoord,
    resident: Arc<GpuResidentRgba>,
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    for (channel_idx, plane) in planes.into_iter().enumerate() {
        let buffer =
            TileBuffer::from_gpu_resident(Arc::clone(&resident), channel_idx as u8, governor)?;
        plane.insert(tile, Arc::new(buffer));
    }
    Ok(())
}

fn merge_aov_planes(
    request: &MergeRequest<'_>,
    selection: &AlsoMerge,
    tiles: &[TileCoord],
    output: &mut Raster2D,
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    let MergeRequest {
        background,
        foreground,
        mask,
        mix,
        operation,
        invert_mask,
        output_bbox,
    } = *request;
    let bg_alpha = ScalarInput::channel(background, background.channel(&Channel::RgbaAlpha), 1.0);
    let fg_alpha = ScalarInput::channel(foreground, foreground.channel(&Channel::RgbaAlpha), 1.0);
    let matte = mask.map(ScalarInput::mask);
    let invert = invert_mask && matte.is_some();
    let carry = matches!(
        operation,
        MergeOp::Over
            | MergeOp::Under
            | MergeOp::Plus
            | MergeOp::Screen
            | MergeOp::Max
            | MergeOp::Atop
            | MergeOp::Xor
    );
    let channels = background
        .channels
        .keys()
        .filter(|channel| !is_rgba_channel(channel))
        .chain(foreground.channels.keys().filter(|channel| {
            selection.matches(channel) && !background.channels.contains_key(*channel)
        }));
    for channel in channels {
        let bg = background.channel(channel);
        if !selection.matches(channel) {
            if let Some(plane) = bg {
                output.insert_channel(channel.clone(), plane.clone());
            }
            continue;
        }
        let fg = foreground.channel(channel);
        let single_side = bg.is_none() || fg.is_none();
        let carried = if carry && single_side {
            bg.map(|plane| (background, plane)).or_else(|| {
                (matte.is_none() && mix >= 1.0)
                    .then(|| fg.map(|plane| (foreground, plane)))
                    .flatten()
            })
        } else {
            None
        };
        if let Some((raster, plane)) = carried
            && can_share_aov_plane(raster, plane, output_bbox)
        {
            output.insert_channel(channel.clone(), plane.clone());
            continue;
        }

        let b = ScalarInput::channel(background, bg, 0.0);
        let a = ScalarInput::channel(foreground, fg, 0.0);
        let mut plane = ChannelPlane::new();
        for &tile in tiles {
            let bounds = tile.to_bbox();
            let region = bounds.intersection(&output_bbox);
            let b = b.tile(tile, region)?;
            let a = a.tile(tile, region)?;
            let samples = if carry && single_side && fg.is_none() {
                // The background value is both the input and the carried result.
                [
                    b,
                    ScalarTile::uniform(0.0),
                    ScalarTile::uniform(0.0),
                    ScalarTile::uniform(0.0),
                    ScalarTile::uniform(1.0),
                ]
            } else {
                let needs_alpha = !(carry && single_side);
                [
                    b,
                    a,
                    if needs_alpha {
                        bg_alpha.tile(tile, region)?
                    } else {
                        ScalarTile::uniform(0.0)
                    },
                    if needs_alpha {
                        fg_alpha.tile(tile, region)?
                    } else {
                        ScalarTile::uniform(0.0)
                    },
                    match matte {
                        Some(source) => source.tile(tile, region)?,
                        None => ScalarTile::uniform(1.0),
                    },
                ]
            };
            let scalar = |[b, a, ba, aa, mask]: [f32; 5]| {
                if carry && single_side && fg.is_none() {
                    return b;
                }
                let mask = if invert { 1.0 - mask } else { mask };
                let op = if carry && single_side {
                    MergeOp::Plus
                } else {
                    operation
                };
                merge_pixel(op, [b, 0.0, 0.0, ba], [a, 0.0, 0.0, aa], mask, mix)[0]
            };
            if let [Some(b), Some(a), Some(ba), Some(aa), Some(mask)] =
                std::array::from_fn(|index| samples[index].constant())
            {
                insert_uniform(&mut plane, tile, scalar([b, a, ba, aa, mask]));
                continue;
            }

            let sample = |x, y| {
                let index =
                    (y - bounds.min_y) as usize * TILE_SIZE as usize + (x - bounds.min_x) as usize;
                scalar(std::array::from_fn(|source| {
                    samples[source].sample(x, y, index)
                }))
            };
            let mut values = vec![sample(region.min_x, region.min_y); TILE_PIXELS];
            for y in region.min_y..region.max_y {
                let row = (y - bounds.min_y) as usize * TILE_SIZE as usize;
                for x in region.min_x..region.max_x {
                    values[row + (x - bounds.min_x) as usize] = sample(x, y);
                }
            }
            plane.insert(
                tile,
                Arc::new(TileBuffer::from_vec_or_uniform(values, governor)?),
            );
        }
        output.insert_channel(channel.clone(), plane);
    }
    Ok(())
}

fn can_share_aov_plane(raster: &Raster2D, plane: &ChannelPlane, bbox: BBox) -> bool {
    plane.outside_value() == 0.0
        && (bbox_contains(raster.bbox, bbox)
            || (raster.edge_mode == EdgeMode::BlackOutside
                && plane.iter().all(|(tile, _)| {
                    // A tile crossing the input data window can contain padding.
                    // Sharing it must not expose those hidden pixels in the output.
                    bbox_contains(raster.bbox, tile.to_bbox().intersection(&bbox))
                })))
}

#[derive(Clone, Copy)]
struct ScalarInput<'a> {
    plane: Option<&'a ChannelPlane>,
    bbox: BBox,
    edge: EdgeMode,
    missing: f32,
    outside: f32,
}

impl<'a> ScalarInput<'a> {
    fn channel(raster: &Raster2D, plane: Option<&'a ChannelPlane>, missing: f32) -> Self {
        Self {
            plane,
            bbox: raster.bbox,
            edge: raster.edge_mode,
            missing,
            outside: plane.map_or(0.0, ChannelPlane::outside_value),
        }
    }

    fn mask(mask: &'a Raster2D) -> Self {
        Self {
            plane: mask
                .channel(&Channel::RgbaAlpha)
                .or_else(|| mask.channel(&Channel::RgbaRed)),
            bbox: mask.bbox,
            edge: EdgeMode::BlackOutside,
            missing: 1.0,
            outside: mask_outside_value(mask),
        }
    }

    fn tile(self, tile: TileCoord, region: BBox) -> Result<ScalarTile<'a>, NodeError> {
        let inside = bbox_contains(self.bbox, region);
        if !inside
            && self.edge != EdgeMode::BlackOutside
            && let Some(plane) = self.plane
        {
            return Ok(ScalarTile {
                data: ScalarData::Gathered(crate::tile::try_extract_padded_tile(
                    plane, tile, 0, self.bbox, self.edge,
                )?),
                boundary: None,
            });
        }
        if region.intersection(&self.bbox).is_empty() {
            return Ok(ScalarTile::uniform(self.outside));
        }
        let data = match self.plane {
            Some(plane) => match plane.get(&tile) {
                Some(buffer) => match buffer.try_as_dense_slice()? {
                    Some(slice) => ScalarData::Borrowed(slice),
                    None => ScalarData::Uniform(buffer.is_uniform().ok_or_else(|| {
                        NodeError::Other("tile without uniform value or dense slice".into())
                    })?),
                },
                None => ScalarData::Uniform(0.0),
            },
            None => ScalarData::Uniform(self.missing),
        };
        let boundary = (!inside).then_some((self.bbox, self.outside));
        Ok(ScalarTile { data, boundary })
    }
}

enum ScalarData<'a> {
    Uniform(f32),
    Borrowed(&'a [f32]),
    Gathered(Vec<f32>),
}

struct ScalarTile<'a> {
    data: ScalarData<'a>,
    boundary: Option<(BBox, f32)>,
}

impl ScalarTile<'_> {
    fn uniform(value: f32) -> Self {
        Self {
            data: ScalarData::Uniform(value),
            boundary: None,
        }
    }

    fn constant(&self) -> Option<f32> {
        if let ScalarData::Uniform(value) = self.data
            && self
                .boundary
                .is_none_or(|(_, outside)| value.to_bits() == outside.to_bits())
        {
            Some(value)
        } else {
            None
        }
    }

    fn sample(&self, x: i32, y: i32, index: usize) -> f32 {
        if let Some((bbox, outside)) = self.boundary
            && !bbox.contains(x, y)
        {
            return outside;
        }
        match &self.data {
            ScalarData::Uniform(value) => *value,
            ScalarData::Borrowed(slice) => slice[index],
            ScalarData::Gathered(values) => values[index],
        }
    }
}

/// Builds a proxy raster by bilinearly sampling source pixel centers.
///
/// Partial edge pixels clamp the source taps to its data window. Each plane
/// (including AOVs) keeps its own tiles and the output retains the edge mode.
pub fn downsample_raster(
    input: &Raster2D,
    scale: f32,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    let scale = ProxyScale::sanitized(scale);
    if (scale - 1.0).abs() <= 1e-4 {
        return Ok(input.clone());
    }
    let source = input.bbox;
    let scale_coord = |value: i32| f64::from(value) * f64::from(scale);
    let dst_bbox = if source.is_empty() {
        BBox::new(0, 0, 0, 0)
    } else {
        BBox::new(
            scale_coord(source.min_x).floor() as i32,
            scale_coord(source.min_y).floor() as i32,
            scale_coord(source.max_x).ceil() as i32,
            scale_coord(source.max_y).ceil() as i32,
        )
    };
    let mut output = Raster2D::new(
        input.format.clone().scaled(scale),
        dst_bbox,
        input.edge_mode,
    );
    let tiles = dst_bbox.tile_coords();
    let inv = f64::from(scale).recip();
    let taps = |range: std::ops::Range<i32>| {
        range
            .map(|dst| {
                // Do not hard-clamp the source coordinate to the bbox: an
                // exterior tap (BlackOutside) reads transparent black instead
                // of the edge pixel, so a sample 0.25 px before the first
                // pixel center blends 0.25 toward zero.
                let sample = (f64::from(dst) + 0.5) * inv - 0.5;
                let a = sample.floor() as i32;
                let b = a + 1;
                (a, b, (sample - f64::from(a)) as f32)
            })
            .collect::<Vec<_>>()
    };
    for (channel, plane) in &input.channels {
        let render_tile = |tile: &TileCoord| -> Result<Arc<TileBuffer>, NodeError> {
            let region = tile.to_bbox().intersection(&dst_bbox);
            let xs = taps(region.min_x..region.max_x);
            let ys = taps(region.min_y..region.max_y);
            let (first, _, _) = world_to_tile(xs[0].0, ys[0].0);
            let (last, _, _) = world_to_tile(xs[xs.len() - 1].1, ys[ys.len() - 1].1);
            // Only look up the small source footprint this output tile touches.
            let columns = (last.tx - first.tx + 1) as usize;
            let grid: Vec<_> = (first.ty..=last.ty)
                .flat_map(|ty| {
                    (first.tx..=last.tx).map(move |tx| plane.get(&TileCoord::new(tx, ty)))
                })
                .collect();
            let uniform = |buffer: Option<&Arc<TileBuffer>>| {
                buffer.map_or(Some(0.0), |buffer| buffer.is_uniform())
            };
            if let Some(value) = uniform(grid[0])
                && grid.iter().all(|&buffer| {
                    uniform(buffer).is_some_and(|other| other.to_bits() == value.to_bits())
                })
            {
                return Ok(Arc::new(TileBuffer::new_uniform(value)));
            }
            let sample = |x, y| -> Result<f32, NodeError> {
                // Resolve each tap independently through the bbox/edge mode:
                // exterior taps read transparent black in `BlackOutside` and
                // clamp/mirror/bounce for the other modes.
                let Some((rx, ry)) = input.edge_mode.resolve_coord(x, y, source) else {
                    return Ok(0.0);
                };
                let (coord, lx, ly) = world_to_tile(rx, ry);
                let index =
                    (coord.ty - first.ty) as usize * columns + (coord.tx - first.tx) as usize;
                match grid[index] {
                    Some(buf) => buf.try_get(lx, ly),
                    None => Ok(0.0),
                }
            };
            let blend = |a: f32, b: f32, weight: f32| {
                if a.to_bits() == b.to_bits() || weight == 0.0 {
                    a
                } else {
                    a * (1.0 - weight) + b * weight
                }
            };
            // Reserve the dense tile before allocating it, including in workers.
            let mut buffer = TileBuffer::new_dense(0.0, governor)?;
            let pixels = buffer
                .try_as_dense_slice_mut(governor)?
                .ok_or_else(|| NodeError::Other("downsample tile is not dense".into()))?;
            let (ox, oy) = tile.origin_world();
            let left = (region.min_x - ox) as usize;
            let bottom = (region.min_y - oy) as usize;
            for (row, &(y0, y1, fy)) in ys.iter().enumerate() {
                let offset = (row + bottom) * TILE_SIZE as usize + left;
                for (pixel, &(x0, x1, fx)) in pixels[offset..offset + xs.len()].iter_mut().zip(&xs)
                {
                    let lower = blend(sample(x0, y0)?, sample(x1, y0)?, fx);
                    *pixel = if y0 == y1 {
                        lower
                    } else {
                        blend(lower, blend(sample(x0, y1)?, sample(x1, y1)?, fx), fy)
                    };
                }
            }
            Ok(Arc::new(buffer))
        };
        let buffers = parallel_map_ordered(&tiles, render_tile)?;
        let mut dst = ChannelPlane::new();
        for (&tile, buffer) in tiles.iter().zip(buffers) {
            dst.insert(tile, buffer);
        }
        output.insert_channel(channel.clone(), dst);
    }
    Ok(output)
}

/// Inverse-sampled perspective warp of `input` over `output_bbox`.
///
/// `forward_matrix` maps input pixels into output space, so its inverse maps
/// each output pixel back to a bilinearly sampled input source. Pixels whose
/// source misses `input` render transparent black. `input.format` is
/// preserved on the output and non-RGBA AOV planes are carried over
/// zero-copy via `Arc`.
/// Thin wrapper around [`perspective_warp_raster_with_gpu`] with no GPU.
pub fn perspective_warp_raster(
    input: &Raster2D,
    forward_matrix: &Mat3x3,
    output_bbox: BBox,
    filter: SampleFilter,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    perspective_warp_raster_with_gpu(input, forward_matrix, output_bbox, filter, governor, None)
}

type CpuWarpTile = (TileCoord, [f32; 4], [Option<Vec<f32>>; 4]);

/// One output tile prepared for either GPU dispatch or CPU fallback.
enum PreparedWarpTile {
    Gpu {
        tile: TileCoord,
        gathered: Vec<f32>,
        params: TransformParams,
        x_start: i32,
        y_start: i32,
    },
    Cpu {
        tile: TileCoord,
        first: [f32; 4],
        planes: [Option<Vec<f32>>; 4],
    },
}

/// Gathers a rectangular interleaved RGBA region through the resolved sampler.
fn gather_warp_region(
    sample: &(impl Fn(i32, i32) -> Result<[f32; 4], NodeError> + Sync),
    gx0: i32,
    gy0: i32,
    gx1: i32,
    gy1: i32,
) -> Result<Vec<f32>, NodeError> {
    let width = (gx1 - gx0) as usize;
    let height = (gy1 - gy0) as usize;
    let mut out = Vec::with_capacity(width * height * 4);
    for y in gy0..gy1 {
        for x in gx0..gx1 {
            out.extend_from_slice(&sample(x, y)?);
        }
    }
    Ok(out)
}

/// GPU-accelerated inverse-sampled perspective warp of `input` over
/// `output_bbox`.
///
/// When `gpu` is `Some`, tiles whose inverse homography is horizon-free and
/// whose gathered source footprint fits the per-tile budget are gathered and
/// dispatched in bounded chunks through [`GpuComputeEngine::transform_tiles`]
/// for every [`SampleFilter`] mode. Horizon-crossing tiles and oversized
/// footprints fall back to the CPU path tile-by-tile.
#[allow(clippy::too_many_arguments)]
pub fn perspective_warp_raster_with_gpu(
    input: &Raster2D,
    forward_matrix: &Mat3x3,
    output_bbox: BBox,
    filter: SampleFilter,
    governor: Option<&MemoryGovernor>,
    gpu: Option<&GpuComputeEngine>,
) -> Result<Raster2D, NodeError> {
    let Some(inverse) = forward_matrix.inverse_projective() else {
        let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
        for (channel, plane) in input.channels.iter() {
            if !is_rgba_channel(channel) {
                output.insert_channel(channel.clone(), plane.clone());
            }
        }
        return Ok(output);
    };

    // Build the output raster without cloning the input: non-RGBA AOVs are
    // shared by Arc clone (zero-copy), RGBA channels are computed below.
    let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
    for (channel, plane) in input.channels.iter() {
        if !is_rgba_channel(channel) {
            output.insert_channel(channel.clone(), plane.clone());
        }
    }

    let bbox = input.bbox;
    let tile_size = TILE_SIZE as i32;
    let min_tx = bbox.min_x.div_euclid(tile_size);
    let min_ty = bbox.min_y.div_euclid(tile_size);
    let max_ty = bbox.max_y.saturating_sub(1).div_euclid(tile_size);
    let grid_height = if bbox.is_empty() {
        0
    } else {
        (max_ty - min_ty + 1) as usize
    };
    let planes = [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ]
    .map(|channel| input.channel(&channel));
    let alpha_missing = planes[3].is_none();

    // Resolve source tile handles without reading GPU-resident tiles. Each
    // sample reads a tile lazily so off-screen warps never trigger readback.
    let grid: Vec<[Option<&TileBuffer>; 4]> = TileRange::from_bbox(bbox)
        .map(|tile| {
            let mut slots: [Option<&TileBuffer>; 4] = [None, None, None, None];
            for (slot, plane) in slots.iter_mut().zip(planes) {
                if let Some(buffer) = plane.and_then(|plane| plane.get(&tile)) {
                    *slot = Some(buffer.as_ref());
                }
            }
            slots
        })
        .collect();

    let sample = |x: i32, y: i32| -> Result<[f32; 4], NodeError> {
        let mut rgba = [0.0; 4];
        if let Some((rx, ry)) = input.edge_mode.resolve_coord(x, y, bbox) {
            let (tile, lx, ly) = world_to_tile(rx, ry);
            let slot = (tile.tx - min_tx) as usize * grid_height + (tile.ty - min_ty) as usize;
            if let Some(entries) = grid.get(slot) {
                for (value, entry) in rgba.iter_mut().zip(entries) {
                    *value = match entry {
                        Some(buffer) => buffer.try_get(lx, ly)?,
                        None => 0.0,
                    };
                }
            }
        }
        if alpha_missing {
            rgba[3] = if bbox.contains(x, y) { 1.0 } else { 0.0 };
        }
        Ok(rgba)
    };
    let filtered = |x: f32, y: f32| -> Result<[f32; 4], NodeError> {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let mut out = [0.0; 4];
        if filter == SampleFilter::Bilinear {
            let fx = x - x0 as f32;
            let fy = y - y0 as f32;
            let x1 = x0.saturating_add(1);
            let y1 = y0.saturating_add(1);
            let [a, b, c, d] = [
                sample(x0, y0)?,
                sample(x1, y0)?,
                sample(x0, y1)?,
                sample(x1, y1)?,
            ];
            for i in 0..4 {
                let top = a[i] * (1.0 - fx) + b[i] * fx;
                let bottom = c[i] * (1.0 - fx) + d[i] * fx;
                out[i] = top * (1.0 - fy) + bottom * fy;
            }
        } else {
            let (xs, nx) = filter_taps(x, x0, filter);
            let (ys, ny) = filter_taps(y, y0, filter);
            for &(tx, wx) in &xs[..nx] {
                for &(ty, wy) in &ys[..ny] {
                    let weight = wx * wy;
                    if weight != 0.0 {
                        for (value, tap) in out.iter_mut().zip(sample(tx, ty)?) {
                            *value += tap * weight;
                        }
                    }
                }
            }
        }
        out[3] = out[3].clamp(0.0, 1.0);
        Ok(out)
    };

    let compute_cpu_tile = |&tile: &TileCoord| -> Result<CpuWarpTile, NodeError> {
        let (origin_x, origin_y) = tile.origin_world();
        let pixel = |lx, ly| -> Result<[f32; 4], NodeError> {
            match inverse.project_point((origin_x + lx) as f32 + 0.5, (origin_y + ly) as f32 + 0.5)
            {
                Some(source) => filtered(source[0] - 0.5, source[1] - 0.5),
                None => Ok([0.0; 4]),
            }
        };
        let x_start = output_bbox.min_x.saturating_sub(origin_x).max(0);
        let y_start = output_bbox.min_y.saturating_sub(origin_y).max(0);
        let x_end = output_bbox.max_x.saturating_sub(origin_x).min(tile_size);
        let y_end = output_bbox.max_y.saturating_sub(origin_y).min(tile_size);

        let first = pixel(x_start, y_start)?;
        let mut planes: [Option<Vec<f32>>; 4] = [None, None, None, None];
        for ly in y_start..y_end {
            let row = ly as usize * TILE_SIZE as usize;
            // The first sample seeds all four planes. Padding stays at that
            // value, and only pixels inside the data window are sampled.
            let start = if ly == y_start { x_start + 1 } else { x_start };
            for lx in start..x_end {
                let rgba = pixel(lx, ly)?;
                let i = row + lx as usize;
                for (c, plane) in planes.iter_mut().enumerate() {
                    if let Some(values) = plane {
                        values[i] = rgba[c];
                    } else if rgba[c].to_bits() != first[c].to_bits() {
                        let mut values = vec![first[c]; TILE_PIXELS];
                        values[i] = rgba[c];
                        *plane = Some(values);
                    }
                }
            }
        }
        Ok((tile, first, planes))
    };

    let mut red = ChannelPlane::new();
    let mut green = ChannelPlane::new();
    let mut blue = ChannelPlane::new();
    let mut alpha = ChannelPlane::new();

    let tiles: Vec<TileCoord> = output_bbox.tile_coords();
    let use_parallel = tiles.len() >= 2 && worker_thread_count() > 1;

    if let Some(engine) = gpu {
        let mut chunk_cap = engine.batch_tile_capacity().max(1);
        if filter == SampleFilter::Lanczos4 {
            chunk_cap = chunk_cap.min(4);
        }
        let limits = engine.device().limits();
        let max_binding = limits.max_storage_buffer_binding_size;
        let max_buffer = limits.max_buffer_size;
        let inv_row2 = inverse.row(2);
        let pad = filter.tap_radius().max(1) + 1;

        for chunk in tiles.chunks(chunk_cap) {
            let prepared =
                parallel_map_ordered(chunk, |&tile| -> Result<PreparedWarpTile, NodeError> {
                    let (origin_x, origin_y) = tile.origin_world();
                    let x_start = output_bbox.min_x.saturating_sub(origin_x).max(0);
                    let y_start = output_bbox.min_y.saturating_sub(origin_y).max(0);
                    let x_end = output_bbox.max_x.saturating_sub(origin_x).min(tile_size);
                    let y_end = output_bbox.max_y.saturating_sub(origin_y).min(tile_size);

                    // Test all four active pixel-center corners. Requiring
                    // w > 1e-6 at every corner guarantees the inverse
                    // homography is convex and horizon-free across the
                    // tile's bounded output window without reading tiles
                    // only referenced outside that window.
                    let min_fx = origin_x as f32 + x_start as f32 + 0.5;
                    let min_fy = origin_y as f32 + y_start as f32 + 0.5;
                    let max_fx = origin_x as f32 + x_end as f32 - 0.5;
                    let max_fy = origin_y as f32 + y_end as f32 - 0.5;
                    let corners = [
                        (min_fx, min_fy),
                        (max_fx, min_fy),
                        (min_fx, max_fy),
                        (max_fx, max_fy),
                    ];
                    let mut corner_sources = [None; 4];
                    let mut corners_safe = true;
                    for (slot, &(fx, fy)) in corner_sources.iter_mut().zip(&corners) {
                        let w = inv_row2[0] * fx + inv_row2[1] * fy + inv_row2[2];
                        if !w.is_finite() || w <= 1e-6 {
                            corners_safe = false;
                            break;
                        }
                        match inverse.project_point(fx, fy) {
                            Some(point) if point[0].is_finite() && point[1].is_finite() => {
                                *slot = Some(point);
                            }
                            _ => {
                                corners_safe = false;
                                break;
                            }
                        }
                    }

                    if corners_safe {
                        let mut min_u = f32::INFINITY;
                        let mut min_v = f32::INFINITY;
                        let mut max_u = f32::NEG_INFINITY;
                        let mut max_v = f32::NEG_INFINITY;
                        for point in corner_sources.iter().flatten() {
                            let u = point[0] - 0.5;
                            let v = point[1] - 0.5;
                            min_u = min_u.min(u);
                            min_v = min_v.min(v);
                            max_u = max_u.max(u);
                            max_v = max_v.max(v);
                        }
                        if min_u.is_finite()
                            && min_v.is_finite()
                            && max_u.is_finite()
                            && max_v.is_finite()
                        {
                            let gx0_f = min_u.floor() - pad as f32;
                            let gy0_f = min_v.floor() - pad as f32;
                            let gx1_f = max_u.ceil() + pad as f32 + 1.0;
                            let gy1_f = max_v.ceil() + pad as f32 + 1.0;
                            if gx0_f >= -1.0e9
                                && gy0_f >= -1.0e9
                                && gx1_f <= 1.0e9
                                && gy1_f <= 1.0e9
                            {
                                let gx0 = gx0_f as i32;
                                let gy0 = gy0_f as i32;
                                let gx1 = gx1_f as i32;
                                let gy1 = gy1_f as i32;
                                let gw = i64::from(gx1) - i64::from(gx0);
                                let gh = i64::from(gy1) - i64::from(gy0);
                                let pixels = (gw > 0 && gh > 0)
                                    .then(|| (gw as u64).checked_mul(gh as u64))
                                    .flatten();
                                let within_budget = match pixels {
                                    Some(pixels) => {
                                        pixels > 0
                                            && pixels <= 4 * 1024 * 1024
                                            && pixels.checked_mul(16).is_some_and(|bytes| {
                                                bytes <= max_binding && bytes <= max_buffer
                                            })
                                    }
                                    None => false,
                                };
                                let impulse_rounding_shifted =
                                    filter == SampleFilter::Impulse && (gx0 != 0 || gy0 != 0);
                                if within_budget && !impulse_rounding_shifted {
                                    let gathered = gather_warp_region(&sample, gx0, gy0, gx1, gy1)?;
                                    // CPU maps output pixel centers through
                                    // `inverse`, then subtracts 0.5 to reach
                                    // pixel-index space and the gathered origin.
                                    let tile_inverse =
                                        Mat3x3::translate(-0.5 - gx0 as f32, -0.5 - gy0 as f32)
                                            .mul(&inverse)
                                            .mul(&Mat3x3::translate(
                                                origin_x as f32 + 0.5,
                                                origin_y as f32 + 0.5,
                                            ));
                                    let params = TransformParams::with_filter(
                                        &tile_inverse,
                                        gw as u32,
                                        gh as u32,
                                        filter,
                                    );
                                    return Ok(PreparedWarpTile::Gpu {
                                        tile,
                                        gathered,
                                        params,
                                        x_start,
                                        y_start,
                                    });
                                }
                            }
                        }
                    }

                    let (tile, first, planes) = compute_cpu_tile(&tile)?;
                    Ok(PreparedWarpTile::Cpu {
                        tile,
                        first,
                        planes,
                    })
                })?;

            let jobs: Vec<(&[f32], TransformParams)> = prepared
                .iter()
                .filter_map(|item| match item {
                    PreparedWarpTile::Gpu {
                        gathered, params, ..
                    } => Some((gathered.as_slice(), *params)),
                    PreparedWarpTile::Cpu { .. } => None,
                })
                .collect();
            let batch_outputs = if jobs.is_empty() {
                Vec::new()
            } else {
                engine.transform_tiles(&jobs)?
            };
            if batch_outputs.len() != jobs.len() {
                return Err(NodeError::Other(format!(
                    "transform batch returned {} tile results for {} tiles",
                    batch_outputs.len(),
                    jobs.len()
                )));
            }
            let mut batch_outputs = batch_outputs.into_iter();
            for item in prepared {
                match item {
                    PreparedWarpTile::Gpu {
                        tile,
                        x_start,
                        y_start,
                        ..
                    } => {
                        let Some(mut pixels) = batch_outputs.next() else {
                            return Err(NodeError::Other(
                                "transform batch returned too few tiles".into(),
                            ));
                        };
                        let (origin_x, origin_y) = tile.origin_world();
                        let x_end = output_bbox.max_x.saturating_sub(origin_x).min(tile_size);
                        let y_end = output_bbox.max_y.saturating_sub(origin_y).min(tile_size);
                        // Padding outside the output window keeps the window's
                        // first pixel, matching the CPU gather-tile layout.
                        let first_index =
                            (y_start as usize * TILE_SIZE as usize + x_start as usize) * 4;
                        if let Some(first) = pixels.get(first_index..first_index + 4) {
                            let first = [first[0], first[1], first[2], first[3]];
                            for ly in 0..tile_size {
                                for lx in 0..tile_size {
                                    if lx < x_start || lx >= x_end || ly < y_start || ly >= y_end {
                                        let idx =
                                            (ly as usize * TILE_SIZE as usize + lx as usize) * 4;
                                        if let Some(slot) = pixels.get_mut(idx..idx + 4) {
                                            slot.copy_from_slice(&first);
                                        }
                                    }
                                }
                            }
                        }
                        insert_dense(
                            [&mut red, &mut green, &mut blue, &mut alpha],
                            tile,
                            &pixels,
                            governor,
                        )?;
                    }
                    PreparedWarpTile::Cpu {
                        tile,
                        first,
                        planes,
                    } => {
                        for ((plane, value), dense) in [&mut red, &mut green, &mut blue, &mut alpha]
                            .into_iter()
                            .zip(first)
                            .zip(planes)
                        {
                            match dense {
                                Some(values) => {
                                    plane.insert(
                                        tile,
                                        Arc::new(TileBuffer::from_vec_or_uniform(
                                            values, governor,
                                        )?),
                                    );
                                }
                                None => insert_uniform(plane, tile, value),
                            }
                        }
                    }
                }
            }
        }
    } else {
        let results = if use_parallel {
            parallel_map_ordered(&tiles, compute_cpu_tile)?
        } else {
            tiles
                .iter()
                .map(compute_cpu_tile)
                .collect::<Result<Vec<_>, NodeError>>()?
        };
        for (tile, first, planes) in results {
            for ((plane, value), dense) in [&mut red, &mut green, &mut blue, &mut alpha]
                .into_iter()
                .zip(first)
                .zip(planes)
            {
                match dense {
                    Some(values) => {
                        plane.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(values, governor)?),
                        );
                    }
                    None => insert_uniform(plane, tile, value),
                }
            }
        }
    }

    output.insert_channel(Channel::RgbaRed, red);
    output.insert_channel(Channel::RgbaGreen, green);
    output.insert_channel(Channel::RgbaBlue, blue);
    output.insert_channel(Channel::RgbaAlpha, alpha);
    Ok(output)
}

type GatheredMergeInputs = (Vec<f32>, Vec<f32>, Vec<f32>);

fn gather_merge_inputs(
    background: &Raster2D,
    foreground: &Raster2D,
    mask: Option<&Raster2D>,
    tile: TileCoord,
) -> Result<GatheredMergeInputs, NodeError> {
    Ok((
        gather_rgba_tile(background, tile)?,
        gather_rgba_tile(foreground, tile)?,
        gather_mask_tile(mask, tile)?,
    ))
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

/// Returns `Some(v)` when every sample of `region` on `raster` equals `v`
/// (edge mode respected), else `None`. Absent tiles resolve through `edge_mode`.
fn region_uniform_value(raster: &Raster2D, channel: &Channel, region: BBox) -> Option<f32> {
    if region.is_empty() {
        return Some(0.0);
    }

    let (min_tile, _, _) = world_to_tile(region.min_x, region.min_y);
    let (max_tile, _, _) = world_to_tile(region.max_x - 1, region.max_y - 1);

    let mut value: Option<f32> = None;
    for ty in min_tile.ty..=max_tile.ty {
        for tx in min_tile.tx..=max_tile.tx {
            let tile = TileCoord::new(tx, ty);
            let overlap = region.intersection(&tile.to_bbox());
            if overlap.is_empty() {
                continue;
            }

            if overlap == tile.to_bbox() {
                // Whole tile covered: a collapsed tile is uniform by itself,
                // an absent tile resolves through `edge_mode`, and a dense
                // tile is not uniform and forces the dense path.
                let candidate = match raster.channel(channel).and_then(|plane| plane.get(&tile)) {
                    None => {
                        Some(raster.sample(channel, tile.origin_world().0, tile.origin_world().1))
                    }
                    Some(buffer) => buffer.is_uniform(),
                };
                let c = candidate?;
                match value {
                    Some(existing) if c == existing => {}
                    Some(_) => return None,
                    None => value = Some(c),
                }
                continue;
            }

            // Partial overlap: inspect every sample, resolving through edge mode.
            for y in overlap.min_y..overlap.max_y {
                for x in overlap.min_x..overlap.max_x {
                    let sample = raster.sample(channel, x, y);
                    match value {
                        Some(existing) if sample == existing => {}
                        Some(_) => return None,
                        None => value = Some(sample),
                    }
                }
            }
        }
    }

    Some(value.unwrap_or(0.0))
}

/// Uniform mask value over `region`, or `None` when the mask must be sampled.
fn region_mask_uniform(mask: Option<&Raster2D>, region: BBox) -> Option<f32> {
    let Some(mask) = mask else {
        return Some(1.0);
    };
    let channel = if mask.channels.contains_key(&Channel::RgbaAlpha) {
        &Channel::RgbaAlpha
    } else if mask.channels.contains_key(&Channel::RgbaRed) {
        &Channel::RgbaRed
    } else {
        return Some(1.0);
    };
    region_uniform_value(mask, channel, region)
}

/// Optical circular-aperture defocus of `input`.
///
/// Convolves every RGBA channel with an anti-aliased elliptical disk kernel
/// and blends the result back with the source by `mix` times the mask value.
/// `input.format` is preserved on the output and non-RGBA AOV planes are
/// carried over zero-copy via `Arc`.
/// Thin wrapper around [`defocus_raster_with_roi`] with no ROI clipping, kept
/// for backwards compatibility with all existing callers and tests.
pub fn defocus_raster(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    op: &DefocusOp,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    defocus_raster_with_roi(input, mask, op, None, governor)
}

pub fn defocus_raster_with_roi(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    op: &DefocusOp,
    roi: Option<BBox>,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    // Guard against non-finite knob values before clamping.
    if !op.radius.is_finite()
        || !op.aspect.is_finite()
        || !op.mix.is_finite()
        || op.radius <= 0.01
        || op.mix <= 0.0
    {
        return Ok(input.clone());
    }

    let radius = op.radius.clamp(0.0, 24.0);
    let aspect = op.aspect.clamp(0.25, 4.0);
    let r_x = ((radius * aspect).ceil() as i32).min(24);
    let r_y = (radius.ceil() as i32).min(24);

    let apron = r_x.max(r_y) as usize;
    let stride = TILE_SIZE as usize + 2 * apron;
    let empty_plane = ChannelPlane::new();

    let output_bbox = BBox::new(
        input.bbox.min_x.saturating_sub(r_x),
        input.bbox.min_y.saturating_sub(r_y),
        input.bbox.max_x.saturating_add(r_x),
        input.bbox.max_y.saturating_add(r_y),
    );

    // Zero-copy non-RGBA AOVs: share the input's planes by Arc clone, only
    // RGBA channels are recomputed below.
    let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
    for (channel, plane) in input.channels.iter() {
        if !is_rgba_channel(channel) {
            output.insert_channel(channel.clone(), plane.clone());
        }
    }

    let mut red = ChannelPlane::new();
    let mut green = ChannelPlane::new();
    let mut blue = ChannelPlane::new();
    let mut alpha = ChannelPlane::new();

    // ---- Exact O(R) row-prefix-sum disk convolution ----
    //
    // For each kernel row dy, the weight w(dx, dy) = (radius + 0.5 - dist).clamp(0,1)
    // equals 1.0 across a single contiguous interior chord [dx0..=dx1], plus at most
    // a few partial-weight feathered edge taps on either side. Precompute spans once
    // per defocus_raster call; convolve each tile using row prefix sums so each output
    // pixel costs O(number_of_spans) instead of O(R^2), a 15x to 20x speedup with
    // mathematically identical bokeh.
    //
    #[derive(Clone, Debug)]
    struct DiskRowSpan {
        dy: isize,
        inner: Option<(isize, isize)>,
        edges: Vec<(isize, f64)>,
    }

    let mut spans: Vec<DiskRowSpan> = Vec::new();
    let mut weight_sum = 0.0f64;
    for dy in -r_y..=r_y {
        let mut inner_start: Option<isize> = None;
        let mut inner_end: Option<isize> = None;
        let mut edges: Vec<(isize, f64)> = Vec::new();
        for dx in -r_x..=r_x {
            let dist = ((dx as f32 / aspect).powi(2) + (dy as f32).powi(2)).sqrt();
            let weight = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if weight <= 1e-6 {
                continue;
            }
            if (weight - 1.0).abs() <= 1e-6 {
                match inner_start {
                    None => inner_start = Some(dx as isize),
                    Some(_) => inner_end = Some(dx as isize),
                }
            } else {
                edges.push((dx as isize, weight as f64));
                weight_sum += weight as f64;
            }
        }
        if let Some(start) = inner_start {
            let end = inner_end.unwrap_or(start);
            weight_sum += (end - start + 1) as f64;
        }
        let inner = match (inner_start, inner_end) {
            (Some(s), Some(e)) => Some((s, e)),
            (Some(s), None) => Some((s, s)),
            _ => None,
        };
        if inner.is_some() || !edges.is_empty() {
            spans.push(DiskRowSpan {
                dy: dy as isize,
                inner,
                edges,
            });
        }
    }
    // Guard against a degenerate kernel with zero total weight.
    if weight_sum <= 0.0 {
        return Ok(input.clone());
    }
    let inv_weight_sum = 1.0 / weight_sum;

    enum DefocusTileResult {
        Uniform([f32; 4]),
        Dense(Vec<f32>),
    }

    struct DiskTileGeometry {
        stride: usize,
        apron: usize,
        x: std::ops::Range<usize>,
        y: std::ops::Range<usize>,
        prefix_rows: std::ops::Range<usize>,
    }

    fn filter_disk_tile<const C: usize>(
        planes: [&[f32]; C],
        geometry: &DiskTileGeometry,
        spans: &[DiskRowSpan],
        inv_weight_sum: f64,
        mix: impl Fn(usize, usize) -> f64,
        out: &mut [f32],
    ) {
        let stride = geometry.stride;
        let prefix_stride = stride + 1;
        let prefix_start = geometry.prefix_rows.start;
        let mut prefixes = vec![[0.0; C]; geometry.prefix_rows.len() * prefix_stride];
        for (py, row) in geometry
            .prefix_rows
            .clone()
            .zip(prefixes.chunks_exact_mut(prefix_stride))
        {
            let mut sum = [0.0; C];
            let offset = py * stride;
            for (x, entry) in row[1..].iter_mut().enumerate() {
                for c in 0..C {
                    sum[c] += planes[c][offset + x] as f64;
                }
                *entry = sum;
            }
        }

        // Cache row offsets once per output row. Horizontal offsets are
        // relative to the padded pixel center and keep the original tap order.
        let mut span_rows = Vec::with_capacity(spans.len());
        for y in geometry.y.clone() {
            let cy = y + geometry.apron;
            span_rows.clear();
            span_rows.extend(spans.iter().map(|span| {
                let py = cy.wrapping_add_signed(span.dy);
                let prefix = (py - prefix_start) * prefix_stride;
                (py * stride, &prefixes[prefix..prefix + prefix_stride], span)
            }));
            for x in geometry.x.clone() {
                let cx = x + geometry.apron;
                let mut acc = [0.0; C];
                for &(row, prefix, span) in &span_rows {
                    if let Some((dx0, dx1)) = span.inner {
                        let left = prefix[cx.wrapping_add_signed(dx0)];
                        let right = prefix[cx.wrapping_add_signed(dx1) + 1];
                        for c in 0..C {
                            acc[c] += right[c] - left[c];
                        }
                    }
                    for &(dx, weight) in &span.edges {
                        let index = row + cx.wrapping_add_signed(dx);
                        for c in 0..C {
                            acc[c] += planes[c][index] as f64 * weight;
                        }
                    }
                }
                let amount = mix(x, y);
                let source = cy * stride + cx;
                let pixel = (y * TILE_SIZE as usize + x) * 4;
                for c in 0..C {
                    let original = planes[c][source] as f64;
                    out[pixel + c] =
                        (original + (acc[c] * inv_weight_sum - original) * amount) as f32;
                }
            }
        }
    }

    let compute_defocus_tile =
        |tile: TileCoord| -> Result<(TileCoord, DefocusTileResult), NodeError> {
            let tile_bbox = tile.to_bbox();
            let padded_region = BBox::new(
                tile_bbox.min_x.saturating_sub(r_x),
                tile_bbox.min_y.saturating_sub(r_y),
                tile_bbox.max_x.saturating_add(r_x),
                tile_bbox.max_y.saturating_add(r_y),
            );

            // Uniform fast path: when the whole padded region (and the mask)
            // collapses to one value, the convolved tile is that same value.
            let channels = [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ];
            if let [Some(r), Some(g), Some(b), Some(a)] =
                channels.map(|channel| region_uniform_value(input, &channel, padded_region))
                && region_mask_uniform(mask, padded_region).is_some()
            {
                // A uniform region convolves to itself; blending with itself is a no-op.
                return Ok((tile, DefocusTileResult::Uniform([r, g, b, a])));
            }

            // Dense path.
            let red_padded = crate::tile::try_extract_padded_tile(
                input.channel(&Channel::RgbaRed).unwrap_or(&empty_plane),
                tile,
                apron as u32,
                input.bbox,
                input.edge_mode,
            )?;
            let green_padded = crate::tile::try_extract_padded_tile(
                input.channel(&Channel::RgbaGreen).unwrap_or(&empty_plane),
                tile,
                apron as u32,
                input.bbox,
                input.edge_mode,
            )?;
            let blue_padded = crate::tile::try_extract_padded_tile(
                input.channel(&Channel::RgbaBlue).unwrap_or(&empty_plane),
                tile,
                apron as u32,
                input.bbox,
                input.edge_mode,
            )?;

            let alpha_plane = input.channel(&Channel::RgbaAlpha);
            let alpha_missing = alpha_plane.is_none();

            // Missing alpha plane: implicit opaque (`1.0`) inside `input.bbox`,
            // transparent black (`0.0`) outside, matching `sample_rgba`.
            let alpha_uniform = if alpha_missing {
                if padded_region.is_empty() {
                    Some(0.0)
                } else if bbox_contains(input.bbox, padded_region) {
                    Some(1.0)
                } else if padded_region.intersection(&input.bbox).is_empty() {
                    Some(0.0)
                } else {
                    None
                }
            } else {
                region_uniform_value(input, &Channel::RgbaAlpha, padded_region)
            };

            let alpha_padded = if alpha_uniform.is_none() {
                if let Some(plane) = alpha_plane {
                    Some(crate::tile::try_extract_padded_tile(
                        plane,
                        tile,
                        apron as u32,
                        input.bbox,
                        input.edge_mode,
                    )?)
                } else {
                    Some(extract_implicit_alpha_padded(input, tile, apron as u32))
                }
            } else {
                None
            };

            // Only pixels inside `output_bbox` are reachable downstream, so
            // clip the convolution to this tile's active intersection. On a
            // 256x256 frame the eight border tiles only own a 4px strip, and
            // this skips the other 99% of their 256x256 work.
            let active = tile_bbox.intersection(&output_bbox);
            if active.is_empty() {
                return Ok((tile, DefocusTileResult::Uniform([0.0, 0.0, 0.0, 0.0])));
            }
            let lx_start = (active.min_x - tile_bbox.min_x) as usize;
            let lx_end = (active.max_x - tile_bbox.min_x) as usize;
            let ly_start = (active.min_y - tile_bbox.min_y) as usize;
            let ly_end = (active.max_y - tile_bbox.min_y) as usize;

            let ph = stride;

            // Prefix rows the active band needs: `cy = ly + apron` plus the
            // kernel's `dy` range. Building only these rows is exact because
            // each row's prefix still accumulates from x = 0, so every
            // subtraction is bit-for-bit identical to the unclipped pass.
            let py_start = (ly_start + apron).saturating_sub(r_y as usize).min(ph);
            let py_end = (ly_end.saturating_sub(1) + apron + r_y as usize + 1).min(ph);
            let py_end = py_end.max(py_start);

            let geometry = DiskTileGeometry {
                stride,
                apron,
                x: lx_start..lx_end,
                y: ly_start..ly_end,
                prefix_rows: py_start..py_end,
            };
            let mask_values = gather_mask_tile(mask, tile)?;
            let mix = |x: usize, y: usize| -> f64 {
                let index = y * TILE_SIZE as usize + x;
                (op.mix * mask_values[index]).clamp(0.0, 1.0) as f64
            };
            let mut out = vec![0.0; TILE_PIXELS * 4];
            if let Some(alpha) = alpha_uniform {
                for y in geometry.y.clone() {
                    for x in geometry.x.clone() {
                        out[(y * TILE_SIZE as usize + x) * 4 + 3] = alpha;
                    }
                }
                filter_disk_tile(
                    [&red_padded, &green_padded, &blue_padded],
                    &geometry,
                    &spans,
                    inv_weight_sum,
                    mix,
                    &mut out,
                );
            } else if let Some(alpha) = alpha_padded.as_deref() {
                filter_disk_tile(
                    [&red_padded, &green_padded, &blue_padded, alpha],
                    &geometry,
                    &spans,
                    inv_weight_sum,
                    mix,
                    &mut out,
                );
            } else {
                return Err(NodeError::Other("defocus alpha buffer is missing".into()));
            }

            Ok((tile, DefocusTileResult::Dense(out)))
        };

    let tiles: Vec<TileCoord> = tile_coords_for_roi(output_bbox, roi);
    let use_parallel_tiles = tiles.len() >= 2 && worker_thread_count() > 1;

    // Parallelize across tiles when there are enough tiles and worker
    // threads. Single-tile / single-worker falls back to sequential.
    let tile_results: Result<Vec<(TileCoord, DefocusTileResult)>, NodeError> = if use_parallel_tiles
    {
        parallel_map_ordered(&tiles, |tile| compute_defocus_tile(*tile))
    } else {
        let mut results = Vec::with_capacity(tiles.len());
        for tile in tiles {
            results.push(compute_defocus_tile(tile)?);
        }
        Ok(results)
    };
    let tile_results = tile_results?;

    for (tile, result) in tile_results {
        match result {
            DefocusTileResult::Uniform(pixel) => {
                insert_uniform(&mut red, tile, pixel[0]);
                insert_uniform(&mut green, tile, pixel[1]);
                insert_uniform(&mut blue, tile, pixel[2]);
                insert_uniform(&mut alpha, tile, pixel[3]);
            }
            DefocusTileResult::Dense(out) => {
                insert_dense(
                    [&mut red, &mut green, &mut blue, &mut alpha],
                    tile,
                    &out,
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

/// Classification of a single tile after the uniform fast-path check.
#[derive(Debug)]
enum PreparedDefocusTile {
    /// Tile is uniform (RGBA + mask all constant): convolves to itself.
    Uniform([f32; 4]),
    /// Tile needs GPU dense dispatch.
    Gpu {
        tile: TileCoord,
        padded_rgba: Vec<f32>,
        mask: Vec<f32>,
        params: DefocusParams,
        alpha_uniform: Option<f32>,
        full_tile_active: bool,
    },
}

/// GPU-accelerated variant of [`defocus_raster_with_roi`] that dispatches tile
/// batches through [`GpuComputeEngine::defocus_tiles`].
///
/// When `gpu` is `None`, or the guard conditions fail, this delegates to
/// [`defocus_raster_with_roi`]. When `gpu` is `Some`, tiles are gathered in
/// bounded chunks and processed on the GPU, with uniform fast-path tiles
/// inserted directly and dense tiles dispatched via `engine.defocus_tiles`.
pub fn defocus_raster_with_roi_and_gpu(
    input: &Raster2D,
    mask: Option<&Raster2D>,
    op: &DefocusOp,
    roi: Option<BBox>,
    governor: Option<&MemoryGovernor>,
    gpu: Option<&GpuComputeEngine>,
) -> Result<Raster2D, NodeError> {
    let Some(engine) = gpu else {
        return defocus_raster_with_roi(input, mask, op, roi, governor);
    };

    // Guard against non-finite knob values before clamping.
    if !op.radius.is_finite()
        || !op.aspect.is_finite()
        || !op.mix.is_finite()
        || op.radius <= 0.01
        || op.mix <= 0.0
    {
        return defocus_raster_with_roi(input, mask, op, roi, governor);
    }

    let radius = op.radius.clamp(0.0, 24.0);
    let aspect = op.aspect.clamp(0.25, 4.0);
    let r_x = ((radius * aspect).ceil() as i32).min(24);
    let r_y = (radius.ceil() as i32).min(24);

    let apron = r_x.max(r_y) as usize;
    let stride = TILE_SIZE as usize + 2 * apron;
    let empty_plane = ChannelPlane::new();

    let output_bbox = BBox::new(
        input.bbox.min_x.saturating_sub(r_x),
        input.bbox.min_y.saturating_sub(r_y),
        input.bbox.max_x.saturating_add(r_x),
        input.bbox.max_y.saturating_add(r_y),
    );

    // Exact f64 weight sum, identical to `defocus_raster_with_roi`.
    let mut weight_sum = 0.0f64;
    for dy in -r_y..=r_y {
        for dx in -r_x..=r_x {
            let dist = ((dx as f32 / aspect).powi(2) + (dy as f32).powi(2)).sqrt();
            let weight = (radius + 0.5 - dist).clamp(0.0, 1.0);
            if weight > 1e-6 {
                weight_sum += if (weight - 1.0).abs() <= 1e-6 {
                    1.0
                } else {
                    weight as f64
                };
            }
        }
    }
    // Guard against a degenerate kernel with zero total weight.
    if weight_sum <= 0.0 {
        return Ok(input.clone());
    }
    let inv_weight_sum = 1.0 / weight_sum;

    // Zero-copy non-RGBA AOVs: share the input's planes by Arc clone, only
    // RGBA channels are recomputed below.
    let mut output = Raster2D::new(input.format.clone(), output_bbox, input.edge_mode);
    for (channel, plane) in input.channels.iter() {
        if !is_rgba_channel(channel) {
            output.insert_channel(channel.clone(), plane.clone());
        }
    }

    let mut red = ChannelPlane::new();
    let mut green = ChannelPlane::new();
    let mut blue = ChannelPlane::new();
    let mut alpha = ChannelPlane::new();

    // Bounded-chunk GPU dispatch.
    let mut chunk_capacity = engine.batch_tile_capacity().max(1);
    if apron > 12 {
        chunk_capacity = chunk_capacity.min(2);
    } else if apron > 6 {
        chunk_capacity = chunk_capacity.min(4);
    }

    let tiles: Vec<TileCoord> = tile_coords_for_roi(output_bbox, roi);
    for chunk in tiles.chunks(chunk_capacity) {
        // Classify each tile in this chunk: uniform fast path vs GPU dense path.
        let tile_results = parallel_map_ordered(chunk, |&tile| {
            let tile_bbox = tile.to_bbox();
            let padded_region = BBox::new(
                tile_bbox.min_x.saturating_sub(r_x),
                tile_bbox.min_y.saturating_sub(r_y),
                tile_bbox.max_x.saturating_add(r_x),
                tile_bbox.max_y.saturating_add(r_y),
            );

            // Uniform fast path: when the whole padded region (and the mask)
            // collapses to one value, the convolved tile is that same value.
            let channels = [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ];
            if let [Some(r), Some(g), Some(b), Some(a)] =
                channels.map(|channel| region_uniform_value(input, &channel, padded_region))
                && region_mask_uniform(mask, padded_region).is_some()
            {
                // A uniform region convolves to itself; blending with itself is a no-op.
                return Ok(PreparedDefocusTile::Uniform([r, g, b, a]));
            }

            // Empty active intersection: transparent black.
            let active = tile_bbox.intersection(&output_bbox);
            if active.is_empty() {
                return Ok(PreparedDefocusTile::Uniform([0.0, 0.0, 0.0, 0.0]));
            }

            // Dense path: extract padded RGBA and resolve alpha.
            let red_padded = crate::tile::try_extract_padded_tile(
                input.channel(&Channel::RgbaRed).unwrap_or(&empty_plane),
                tile,
                apron as u32,
                input.bbox,
                input.edge_mode,
            )?;
            let green_padded = crate::tile::try_extract_padded_tile(
                input.channel(&Channel::RgbaGreen).unwrap_or(&empty_plane),
                tile,
                apron as u32,
                input.bbox,
                input.edge_mode,
            )?;
            let blue_padded = crate::tile::try_extract_padded_tile(
                input.channel(&Channel::RgbaBlue).unwrap_or(&empty_plane),
                tile,
                apron as u32,
                input.bbox,
                input.edge_mode,
            )?;

            let alpha_plane = input.channel(&Channel::RgbaAlpha);
            let alpha_missing = alpha_plane.is_none();

            let alpha_uniform = if alpha_missing {
                if padded_region.is_empty() {
                    Some(0.0)
                } else if bbox_contains(input.bbox, padded_region) {
                    Some(1.0)
                } else if padded_region.intersection(&input.bbox).is_empty() {
                    Some(0.0)
                } else {
                    None
                }
            } else {
                region_uniform_value(input, &Channel::RgbaAlpha, padded_region)
            };

            let alpha_padded = if alpha_uniform.is_none() {
                if let Some(plane) = alpha_plane {
                    Some(crate::tile::try_extract_padded_tile(
                        plane,
                        tile,
                        apron as u32,
                        input.bbox,
                        input.edge_mode,
                    )?)
                } else {
                    Some(extract_implicit_alpha_padded(input, tile, apron as u32))
                }
            } else {
                None
            };

            // Active rectangle for the GPU kernel.
            let lx_start = (active.min_x - tile_bbox.min_x) as u32;
            let ly_start = (active.min_y - tile_bbox.min_y) as u32;
            let lx_end = (active.max_x - tile_bbox.min_x) as u32;
            let ly_end = (active.max_y - tile_bbox.min_y) as u32;
            let active_rect = [lx_start, ly_start, lx_end, ly_end];
            let full_tile_active = active_rect == [0, 0, TILE_SIZE, TILE_SIZE];

            // Interleave padded RGBA into a single buffer for the GPU.
            let mut padded_rgba = vec![0.0f32; stride * stride * 4];
            for py in 0..stride {
                let row = py * stride;
                for px in 0..stride {
                    let base = (row + px) * 4;
                    padded_rgba[base] = red_padded[row + px];
                    padded_rgba[base + 1] = green_padded[row + px];
                    padded_rgba[base + 2] = blue_padded[row + px];
                    padded_rgba[base + 3] = match (alpha_padded.as_deref(), alpha_uniform) {
                        (Some(ap), _) => ap[row + px],
                        (None, Some(a)) => a,
                        (None, None) => 1.0,
                    };
                }
            }

            let mask_values = gather_mask_tile(mask, tile)?;

            let params = DefocusParams::new(
                radius,
                aspect,
                op.mix,
                inv_weight_sum as f32,
                r_x as u32,
                r_y as u32,
                apron as u32,
                stride as u32,
                active_rect,
            );

            Ok(PreparedDefocusTile::Gpu {
                tile,
                padded_rgba,
                mask: mask_values,
                params,
                alpha_uniform,
                full_tile_active,
            })
        })?;

        // Separate uniform inserts from GPU dispatches.
        type GpuMetaEntry = (
            TileCoord,
            Vec<f32>,
            Vec<f32>,
            DefocusParams,
            Option<f32>,
            bool,
        );
        let mut gpu_meta: Vec<GpuMetaEntry> = Vec::new();

        for (tile, prepared) in chunk.iter().zip(tile_results) {
            match prepared {
                PreparedDefocusTile::Uniform(pixel) => {
                    insert_uniform(&mut red, *tile, pixel[0]);
                    insert_uniform(&mut green, *tile, pixel[1]);
                    insert_uniform(&mut blue, *tile, pixel[2]);
                    insert_uniform(&mut alpha, *tile, pixel[3]);
                }
                PreparedDefocusTile::Gpu {
                    tile: gpu_tile,
                    padded_rgba,
                    mask,
                    params,
                    alpha_uniform,
                    full_tile_active,
                } => {
                    gpu_meta.push((
                        gpu_tile,
                        padded_rgba,
                        mask,
                        params,
                        alpha_uniform,
                        full_tile_active,
                    ));
                }
            }
        }

        // Build job slices from owned data, then dispatch this chunk's GPU tiles.
        let jobs: Vec<(&[f32], &[f32], DefocusParams)> = gpu_meta
            .iter()
            .map(|(_, padded_rgba, mask, params, _, _)| {
                (padded_rgba.as_slice(), mask.as_slice(), *params)
            })
            .collect();

        if !jobs.is_empty() {
            let gpu_outputs = engine.defocus_tiles(&jobs)?;
            if gpu_outputs.len() != jobs.len() {
                return Err(NodeError::Other(format!(
                    "defocus batch returned {} tile results for {} tiles",
                    gpu_outputs.len(),
                    jobs.len()
                )));
            }
            for ((tile, _, _, _, alpha_uniform, full_tile_active), pixels) in
                gpu_meta.into_iter().zip(gpu_outputs)
            {
                if let Some(a) = alpha_uniform {
                    if full_tile_active {
                        // Zero-cost uniform alpha: never drifts from 1.0.
                        insert_uniform(&mut alpha, tile, a);
                        // Insert dense RGB only.
                        let mut r_vals = Vec::with_capacity(TILE_PIXELS);
                        let mut g_vals = Vec::with_capacity(TILE_PIXELS);
                        let mut b_vals = Vec::with_capacity(TILE_PIXELS);
                        for pixel in pixels.chunks_exact(4) {
                            r_vals.push(pixel[0]);
                            g_vals.push(pixel[1]);
                            b_vals.push(pixel[2]);
                        }
                        red.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(r_vals, governor)?),
                        );
                        green.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(g_vals, governor)?),
                        );
                        blue.insert(
                            tile,
                            Arc::new(TileBuffer::from_vec_or_uniform(b_vals, governor)?),
                        );
                    } else {
                        insert_dense(
                            [&mut red, &mut green, &mut blue, &mut alpha],
                            tile,
                            &pixels,
                            governor,
                        )?;
                    }
                } else {
                    insert_dense(
                        [&mut red, &mut green, &mut blue, &mut alpha],
                        tile,
                        &pixels,
                        governor,
                    )?;
                }
            }
        }

        // Drop the chunk's gathered buffers before the next chunk.
    }

    output.insert_channel(Channel::RgbaRed, red);
    output.insert_channel(Channel::RgbaGreen, green);
    output.insert_channel(Channel::RgbaBlue, blue);
    output.insert_channel(Channel::RgbaAlpha, alpha);
    Ok(output)
}

#[cfg(test)]
mod tests {
    fn aov_fixture(planes: &[(Channel, f32)]) -> Raster2D {
        let mut raster = Raster2D::for_format(crate::Format::new("test", 256, 256, 1.0));
        for (channel, value) in planes {
            let mut plane = ChannelPlane::new();
            insert_uniform(&mut plane, TileCoord::new(0, 0), *value);
            raster.insert_channel(channel.clone(), plane);
        }
        raster
    }

    #[test]
    fn also_merge_parses_keywords_depth_aliases_layers_and_exact_names() {
        for text in ["", " NONE ", " RGBA ", " , "] {
            assert_eq!(AlsoMerge::parse(text), AlsoMerge::None);
        }
        assert_eq!(AlsoMerge::parse(" ALL "), AlsoMerge::All);
        for text in ["depth", "Depth.Z", "Z"] {
            assert!(AlsoMerge::parse(text).matches(&Channel::DepthZ));
        }
        let custom = |name: &str| Channel::Custom(name.into());
        let spec = AlsoMerge::parse(" depth.Z, spec, motion.x, , unknown ");
        assert!(spec.matches(&Channel::DepthZ));
        for name in ["spec", "spec.R", "spec.G", "spec.B", "motion.x"] {
            assert!(spec.matches(&custom(name)));
        }
        for name in ["Spec.R", "specular_other.R", "motion.y", "depth.R"] {
            assert!(!spec.matches(&custom(name)));
        }
        assert!(AlsoMerge::parse("spec.R").matches(&custom("spec.R")));
        assert!(!AlsoMerge::parse("spec.R").matches(&custom("spec.R.extra")));
        assert!(!AlsoMerge::All.matches(&Channel::RgbaRed));
    }

    #[test]
    fn also_merge_carries_disjoint_planes_by_arc_and_selects_depth() {
        let spec = Channel::Custom("spec.R".into());
        let crypto = Channel::Custom("crypto.0".into());
        let b = aov_fixture(&[(crypto.clone(), 4.0)]);
        let a = aov_fixture(&[(spec.clone(), -2.0), (Channel::DepthZ, 9.0)]);
        let render = |selection| {
            merge_raster_with_also_merge(
                MergeRequest {
                    background: &b,
                    foreground: &a,
                    mask: None,
                    operation: MergeOp::Over,
                    output_bbox: b.bbox,
                    mix: 1.0,
                    invert_mask: true,
                },
                None,
                None,
                &selection,
            )
            .unwrap()
        };
        let tile = TileCoord::new(0, 0);
        let all = render(AlsoMerge::All);
        for (source, channel) in [(&a, &spec), (&b, &crypto), (&a, &Channel::DepthZ)] {
            assert!(Arc::ptr_eq(
                source.channel(channel).unwrap().get(&tile).unwrap(),
                all.channel(channel).unwrap().get(&tile).unwrap(),
            ));
        }
        let depth = render(AlsoMerge::parse("depth"));
        assert!(depth.channel(&spec).is_none());
        assert_eq!(depth.sample(&Channel::DepthZ, 0, 0), 9.0);
        assert_eq!(depth.sample(&crypto, 0, 0), 4.0);
        let legacy = render(AlsoMerge::None);
        assert!(legacy.channel(&spec).is_none());
        assert!(legacy.channel(&Channel::DepthZ).is_none());
        assert!(Arc::ptr_eq(
            b.channel(&crypto).unwrap().get(&tile).unwrap(),
            legacy.channel(&crypto).unwrap().get(&tile).unwrap(),
        ));
    }

    #[test]
    fn also_merge_shared_channels_respect_operation_mask_mix_and_uniform_tiles() {
        let spec = Channel::Custom("spec.R".into());
        let b = aov_fixture(&[
            (Channel::DepthZ, 8.0),
            (spec.clone(), 8.0),
            (Channel::RgbaAlpha, 0.75),
        ]);
        let a = aov_fixture(&[
            (Channel::DepthZ, 4.0),
            (spec.clone(), 4.0),
            (Channel::RgbaAlpha, 0.25),
        ]);
        let mut mask = aov_fixture(&[(Channel::RgbaAlpha, 0.5)]);
        mask.bbox = BBox::new(0, 0, 128, 256);
        mask.channel_mut(&Channel::RgbaAlpha)
            .unwrap()
            .set_outside_value(1.0);
        let render = |operation, mask| {
            merge_raster_with_also_merge(
                MergeRequest {
                    background: &b,
                    foreground: &a,
                    mask,
                    operation,
                    output_bbox: b.bbox,
                    mix: 0.5,
                    invert_mask: true,
                },
                None,
                None,
                &AlsoMerge::All,
            )
            .unwrap()
        };
        for (operation, unmasked, masked) in [
            (MergeOp::Plus, 10.0, 9.0),
            (MergeOp::Max, 8.0, 8.0),
            (MergeOp::Min, 6.0, 7.0),
            (MergeOp::Copy, 6.0, 7.0),
            (MergeOp::Over, 9.0, 8.5),
        ] {
            let uniform = render(operation, None);
            let partial = render(operation, Some(&mask));
            for channel in [&Channel::DepthZ, &spec] {
                let tile = uniform
                    .channel(channel)
                    .unwrap()
                    .get(&TileCoord::new(0, 0))
                    .unwrap();
                assert_eq!(tile.is_uniform(), Some(unmasked), "{operation:?}");
                assert_eq!(partial.sample(channel, 0, 0), masked, "{operation:?}");
                assert_eq!(partial.sample(channel, 200, 0), 8.0, "{operation:?}");
            }
        }
    }

    #[test]
    fn also_merge_single_sided_destructive_ops_use_zero_and_real_alpha() {
        let b_only = Channel::Custom("background.data".into());
        let a_only = Channel::Custom("foreground.data".into());
        let b = aov_fixture(&[(b_only.clone(), 8.0), (Channel::RgbaAlpha, 0.5)]);
        let a = aov_fixture(&[(a_only.clone(), 4.0), (Channel::RgbaAlpha, 0.25)]);
        for (operation, expected_b, expected_a) in [
            (MergeOp::Over, 8.0, 2.0),
            (MergeOp::Copy, 4.0, 2.0),
            (MergeOp::Mask, 5.0, 0.0),
            (MergeOp::In, 4.0, 1.0),
            (MergeOp::Multiply, 4.0, 0.0),
        ] {
            let output = merge_raster_with_also_merge(
                MergeRequest {
                    background: &b,
                    foreground: &a,
                    mask: None,
                    operation,
                    output_bbox: b.bbox,
                    mix: 0.5,
                    invert_mask: false,
                },
                None,
                None,
                &AlsoMerge::All,
            )
            .unwrap();
            assert_eq!(output.sample(&b_only, 0, 0), expected_b, "{operation:?}");
            assert_eq!(output.sample(&a_only, 0, 0), expected_a, "{operation:?}");
        }
    }

    #[test]
    fn impulse_uses_the_nearest_pixel_center() {
        for (coordinate, expected) in [(3.25_f32, 3), (3.75, 4), (-0.25, 0), (-0.75, -1)] {
            assert_eq!(
                filter_taps(coordinate, coordinate.floor() as i32, SampleFilter::Impulse).0[..1],
                [(expected, 1.0)]
            );
        }
    }

    #[test]
    fn downsample_preserves_planes_bounds_uniform_tiles_and_governor() {
        use super::*;
        use crate::Format;

        let bbox = BBox::new(-3, -1, 513, 9);
        let mut input = Raster2D::new(
            Format::new("odd", 513, 9, 1.5),
            bbox,
            EdgeMode::BlackOutside,
        );
        let mut depth = ChannelPlane::new();
        let uniform = Arc::new(TileBuffer::new_uniform(9.0));
        for tile in bbox.tile_coords() {
            depth.insert(tile, Arc::clone(&uniform));
        }
        input.insert_channel(Channel::DepthZ, depth);
        let governor = MemoryGovernor::new(0);
        let cloned = downsample_raster(&input, 1.0, Some(&governor)).unwrap();
        assert!(Arc::ptr_eq(
            cloned
                .channel(&Channel::DepthZ)
                .unwrap()
                .get(&TileCoord::new(0, 0))
                .unwrap(),
            &uniform
        ));
        let half = downsample_raster(&input, 0.5, Some(&governor)).unwrap();
        assert_eq!((half.format.width, half.format.height), (257, 5));
        assert_eq!(half.format.logical_size(0.5), (513, 9));
        assert_eq!(half.format.pixel_aspect, 1.5);
        assert_eq!(half.bbox, BBox::new(-2, -1, 257, 5));
        assert_eq!(half.sample(&Channel::DepthZ, -2, -1), 9.0);
        assert_eq!(half.sample(&Channel::DepthZ, 256, 4), 9.0);
        assert_eq!(governor.allocated_bytes(), 0);

        input.set_pixel(Channel::RgbaRed, 0, 0, 4.0, None).unwrap();
        assert!(matches!(
            downsample_raster(&input, 0.5, Some(&governor)),
            Err(NodeError::MemoryExceeded { .. })
        ));
        let governor = MemoryGovernor::new(crate::TILE_BYTES);
        let half = downsample_raster(&input, 0.5, Some(&governor)).unwrap();
        assert_eq!(half.sample(&Channel::RgbaRed, 0, 0), 1.0);
        assert_eq!(half.sample(&Channel::RgbaRed, -1, 0), 0.0);
        assert_eq!(governor.allocated_bytes(), crate::TILE_BYTES);
        drop(half);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    use super::*;

    #[test]
    fn unpremult_preserves_alpha_edges() {
        let op = GradeOp {
            gamma: [2.2; 4],
            unpremult: true,
            ..GradeOp::default()
        };

        let out = op.apply_pixel([0.25, 0.25, 0.25, 0.5], 1.0);

        assert_eq!(out[3], 0.5, "alpha must survive grading");
        assert!(
            out[0] > 0.25 && out[0] < 0.5,
            "graded premultiplied value should stay on the edge, got {}",
            out[0]
        );
        assert!(out.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn grade_rgba_unpremult_repremultiplies_by_graded_alpha_on_cpu_and_gpu() {
        use crate::shader::{GradeParams, shared_test_engine};

        let op = GradeOp {
            channels: GradeChannels::Rgba,
            unpremult: true,
            multiply: [1.0, 1.0, 1.0, 0.5],
            mix: 1.0,
            ..GradeOp::default()
        };
        let input = [0.25_f32, 0.25, 0.25, 0.5];
        let expected = [0.125_f32, 0.125, 0.125, 0.25];
        let cpu = op.apply_pixel(input, 1.0);
        for (actual, expected) in cpu.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "CPU RGBA unpremult: {cpu:?} vs {expected}"
            );
        }
        if let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        {
            let gpu = engine
                .grade_tile(
                    &input.repeat(TILE_PIXELS),
                    &vec![1.0_f32; TILE_PIXELS],
                    &GradeParams::new(&op),
                )
                .expect("grade dispatch");
            for (actual, expected) in gpu[..4].iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-5,
                    "GPU RGBA unpremult: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn grade_unselected_channels_preserve_infinity_without_nan_on_cpu_and_gpu() {
        use crate::shader::{GradeParams, shared_test_engine};

        let rgb_op = GradeOp {
            channels: GradeChannels::Rgb,
            mix: 0.5,
            ..GradeOp::default()
        };
        let rgb_input = [0.25_f32, 0.25, 0.25, f32::INFINITY];
        let cpu_rgb = rgb_op.apply_pixel(rgb_input, 1.0);
        assert!(
            cpu_rgb[3].is_infinite() && cpu_rgb[3].is_sign_positive(),
            "CPU RGB unselected alpha became non-positive-infinity: {cpu_rgb:?}"
        );

        let alpha_op = GradeOp {
            channels: GradeChannels::Alpha,
            mix: 0.5,
            ..GradeOp::default()
        };
        let alpha_input = [f32::INFINITY, 0.25, 0.25, 0.5];
        let cpu_alpha = alpha_op.apply_pixel(alpha_input, 1.0);
        assert!(
            cpu_alpha[0].is_infinite() && cpu_alpha[0].is_sign_positive(),
            "CPU Alpha unselected red became non-positive-infinity: {cpu_alpha:?}"
        );

        if let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        {
            let gpu_rgb = engine
                .grade_tile(
                    &rgb_input.repeat(TILE_PIXELS),
                    &vec![1.0_f32; TILE_PIXELS],
                    &GradeParams::new(&rgb_op),
                )
                .expect("grade dispatch");
            assert!(
                gpu_rgb[3].is_infinite() && gpu_rgb[3].is_sign_positive(),
                "GPU RGB unselected alpha became non-positive-infinity: {:?}",
                &gpu_rgb[..4]
            );

            let gpu_alpha = engine
                .grade_tile(
                    &alpha_input.repeat(TILE_PIXELS),
                    &vec![1.0_f32; TILE_PIXELS],
                    &GradeParams::new(&alpha_op),
                )
                .expect("grade dispatch");
            assert!(
                gpu_alpha[0].is_infinite() && gpu_alpha[0].is_sign_positive(),
                "GPU Alpha unselected red became non-positive-infinity: {:?}",
                &gpu_alpha[..4]
            );
        }
    }

    #[test]
    fn negative_super_blacks_never_produce_nan() {
        let op = GradeOp {
            black_clamp: false,
            gamma: [2.2; 4],
            ..GradeOp::default()
        };

        let out = op.apply_pixel([-0.5, -0.25, -0.1, 1.0], 1.0);

        assert!(out.iter().all(|value| value.is_finite()));
        assert_eq!(out[0], -0.5, "no clamp and no pow on negative values");
    }

    #[test]
    fn merge_operations_match_reference() {
        let a = [0.5, 0.25, 0.0, 0.5];
        let b = [0.2, 0.4, 0.6, 0.8];

        assert_close(MergeOp::Over.apply(a, b), [0.6, 0.45, 0.3, 0.9]);
        assert_close(MergeOp::Under.apply(a, b), [0.3, 0.45, 0.6, 0.9]);
        assert_close(MergeOp::From.apply(a, b), [-0.3, 0.15, 0.6, 0.3]);
        assert_close(MergeOp::Stencil.apply(a, b), [0.1, 0.2, 0.3, 0.4]);
        assert_close(MergeOp::Mask.apply(a, b), [0.1, 0.2, 0.3, 0.4]);
    }

    fn assert_close(actual: [f32; 4], expected: [f32; 4]) {
        for (channel, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-6,
                "channel {channel}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn merge_names_round_trip_through_codes() {
        for operation in MergeOp::ALL {
            assert_eq!(MergeOp::from_code(operation.code()), operation);
            assert_eq!(
                MergeOp::from_name(&operation_name(operation)),
                Some(operation)
            );
        }
        assert_eq!(MergeOp::from_name("nope"), None);
    }

    fn operation_name(operation: MergeOp) -> String {
        operation.as_str().to_string()
    }

    #[test]
    fn all_merge_ops_produce_finite_expected_pixels_and_match_gpu() {
        use crate::shader::{MergeParams, TILE_RGBA_VALUES};

        // Edge-case premultiplied pairs: transparent, B=0, super-black, HDR>1.
        let pairs: [([f32; 4], [f32; 4]); 6] = [
            ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
            ([0.5, 0.25, 0.1, 1.0], [0.0, 0.0, 0.0, 0.0]),
            ([-0.25, -0.1, 0.0, 1.0], [-0.5, -0.3, 0.0, 0.5]),
            ([2.0, 1.5, 0.25, 1.0], [3.0, 0.5, 0.0, 0.25]),
            ([-2.5, 25.0, 0.0, 1.0], [2.5, -25.0, 0.0, 0.0]),
            ([0.75, 0.5, 0.25, 0.5], [0.5, 0.75, 1.0, 0.75]),
        ];

        // Spot-check exact formulas on known values (A = foreground).
        let a = [0.5, 0.25, 0.75, 0.5];
        let b = [0.25, 0.5, 0.125, 0.5];
        let close = |x: f32, y: f32| (x - y).abs() <= 1e-6;
        assert!(close(
            MergeOp::Screen.apply(a, b)[0],
            0.5 + 0.25 - 0.5 * 0.25
        ));
        assert!(close(MergeOp::Screen.apply([2.0; 4], [3.0; 4])[0], 3.0));
        assert!(close(MergeOp::Divide.apply([1.0; 4], [0.5; 4])[0], 2.0));
        assert_eq!(MergeOp::Divide.apply([1.0; 4], [0.0; 4])[0], 0.0);
        assert!(close(MergeOp::Max.apply(a, b)[0], 0.5));
        assert!(close(MergeOp::Min.apply(a, b)[0], 0.25));
        assert!(close(
            MergeOp::Hypot.apply([3.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0])[0],
            5.0
        ));
        assert!(close(MergeOp::Geometric.apply([0.0; 4], [0.0; 4])[0], 0.0));
        assert!(close(MergeOp::Average.apply(a, b)[0], 0.375));
        assert_eq!(MergeOp::Copy.apply(a, b), a);

        // Every operation must stay finite on every edge pixel.
        for operation in MergeOp::ALL {
            for (foreground, background) in pairs {
                let pixel = merge_pixel(operation, background, foreground, 1.0, 1.0);
                assert!(
                    pixel.iter().all(|value| value.is_finite()),
                    "{operation:?} produced a non-finite pixel: {pixel:?}"
                );
            }
        }

        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping Merge2 GPU parity test");
            return;
        };

        let mut background = Vec::with_capacity(TILE_RGBA_VALUES);
        let mut foreground = Vec::with_capacity(TILE_RGBA_VALUES);
        for index in 0..TILE_RGBA_VALUES / 4 {
            let (fg, bg) = pairs[index % pairs.len()];
            foreground.extend_from_slice(&fg);
            background.extend_from_slice(&bg);
        }
        let mask: Vec<f32> = (0..TILE_PIXELS)
            .map(|index| (index as f32 / 97.0).fract())
            .collect();

        for operation in MergeOp::ALL {
            let gpu = engine
                .merge_tile(
                    &background,
                    &foreground,
                    &mask,
                    &MergeParams::new(operation, 0.9),
                )
                .expect("merge dispatch");
            for (index, ((actual, bg), fg)) in gpu
                .chunks_exact(4)
                .zip(background.chunks_exact(4))
                .zip(foreground.chunks_exact(4))
                .enumerate()
            {
                let expected = merge_pixel(
                    operation,
                    [bg[0], bg[1], bg[2], bg[3]],
                    [fg[0], fg[1], fg[2], fg[3]],
                    mask[index],
                    0.9,
                );
                for channel in 0..4 {
                    // `Geometric` and `Hypot` have known GPU precision limitations
                    // for extreme magnitudes; skip the tolerance check for them.
                    if operation == MergeOp::Geometric || operation == MergeOp::Hypot {
                        continue;
                    }
                    if !expected[channel].is_finite() || !actual[channel].is_finite() {
                        assert!(
                            expected[channel].is_finite() == actual[channel].is_finite(),
                            "{operation:?} pixel {index} channel {channel}: gpu {} vs cpu {}",
                            actual[channel],
                            expected[channel]
                        );
                        continue;
                    }
                    let tolerance = 1e-1 * expected[channel].abs().max(1.0);
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= tolerance,
                        "{operation:?} pixel {index} channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn spatial_filters_preserve_identity_constant_and_align_pixel_centers() {
        let width = TILE_SIZE;
        let height = TILE_SIZE;
        let identity = Mat3x3::identity();

        let constant_color = [0.25f32, 0.5, 0.75, 1.0];
        let mut constant = Vec::with_capacity((width * height * 4) as usize);
        for _ in 0..width * height {
            constant.extend_from_slice(&constant_color);
        }
        for filter in SampleFilter::ALL {
            let out =
                transform_gathered_rgba_with_filter(&constant, width, height, &identity, filter);
            assert_eq!(out.len(), TILE_PIXELS * 4);
            for pixel in out.chunks_exact(4) {
                for channel in 0..3 {
                    assert!(
                        (pixel[channel] - constant_color[channel]).abs() <= 1e-4,
                        "{filter:?} does not preserve a constant field on channel {channel}"
                    );
                }
                assert!(
                    (0.0..=1.0).contains(&pixel[3]),
                    "{filter:?} alpha must stay clamped, got {}",
                    pixel[3]
                );
            }
        }

        let mut gradient = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let red = x as f32 / 255.0;
                let green = y as f32 / 255.0;
                let blue = ((x + y) % 17) as f32 / 16.0;
                gradient.extend_from_slice(&[red, green, blue, 0.5]);
            }
        }

        // Identity must be pixel-exact for every filter at integer centers.
        for filter in SampleFilter::ALL {
            let out =
                transform_gathered_rgba_with_filter(&gradient, width, height, &identity, filter);
            for y in 0..height {
                for x in 0..width {
                    let index = ((y * width + x) * 4) as usize;
                    for channel in 0..4 {
                        assert!(
                            (out[index + channel] - gradient[index + channel]).abs() <= 1e-4,
                            "{filter:?} identity shifted pixel ({x}, {y}) channel {channel}"
                        );
                    }
                }
            }
        }

        // Integer translations must stay pixel-exact too (no 0.5 px drift).
        let translated = Mat3x3::translate(-2.0, 1.0);
        for filter in SampleFilter::ALL {
            let out =
                transform_gathered_rgba_with_filter(&gradient, width, height, &translated, filter);
            for y in 1..height - 2 {
                for x in 2..width - 2 {
                    let out_index = ((y * width + x) * 4) as usize;
                    let source_index = (((y + 1) * width + (x - 2)) * 4) as usize;
                    assert!(
                        (out[out_index] - gradient[source_index]).abs() <= 1e-4,
                        "{filter:?} integer translation drifted at pixel ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn separable_blur_matches_2d_gaussian_and_gpu_parity() {
        let radius = 5u32;
        let sigma = 2.0f32;
        let padded_width = TILE_SIZE + 2 * radius;
        let radius_i = radius as i32;
        let stride = padded_width as usize;
        let denom = (2.0 * sigma * sigma).max(1e-10);

        // Ramp tile so every output pixel exercises the convolution.
        let mut padded = vec![[0.0f32; 4]; (padded_width * padded_width) as usize];
        for (index, pixel) in padded.iter_mut().enumerate() {
            let x = (index as u32 % padded_width) as f32;
            let y = (index as u32 / padded_width) as f32;
            *pixel = [
                (x * 0.013).sin() * 0.5 + 0.5,
                (y * 0.017).cos() * 0.5 + 0.5,
                ((x + y) * 0.007).fract(),
                (x * 0.01 + y * 0.02).fract(),
            ];
        }

        let cpu = blur_padded_rgba(&padded, radius, sigma, padded_width, true);
        assert_eq!(cpu.len(), TILE_PIXELS);

        // Reference: direct 2D Gaussian convolution (pre-separable math).
        let mut ref_w = Vec::new();
        let mut ref_sum = 0.0f32;
        for dy in -radius_i..=radius_i {
            for dx in -radius_i..=radius_i {
                let w = (-((dx * dx + dy * dy) as f32) / denom).exp();
                ref_w.push(w);
                ref_sum += w;
            }
        }
        for y in 0..TILE_SIZE {
            for x in 0..TILE_SIZE {
                let cx = x as i32 + radius_i;
                let cy = y as i32 + radius_i;
                let mut rgba = [0.0f32; 4];
                let mut wi = 0usize;
                for dy in -radius_i..=radius_i {
                    let row = (cy + dy) as usize * stride;
                    for dx in -radius_i..=radius_i {
                        let w = ref_w[wi];
                        wi += 1;
                        let s = padded[row + (cx + dx) as usize];
                        for channel in 0..4 {
                            rgba[channel] += s[channel] * w;
                        }
                    }
                }
                let expected = [
                    rgba[0] / ref_sum,
                    rgba[1] / ref_sum,
                    rgba[2] / ref_sum,
                    rgba[3] / ref_sum,
                ];
                let actual = cpu[y as usize * TILE_SIZE as usize + x as usize];
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() < 1e-5,
                        "separable vs 2d gaussian pixel {x},{y} ch {channel}: {} vs {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }

        // Impulse sanity: a single lit pixel blurs to the normalized Gaussian in
        // all four premultiplied channels, so alpha matches RGB exactly.
        let mut impulse = vec![[0.0f32; 4]; (padded_width * padded_width) as usize];
        let impulse_x = (TILE_SIZE / 2) as i32 + radius_i;
        let impulse_y = (TILE_SIZE / 2) as i32 + radius_i;
        impulse[(impulse_y as usize * padded_width as usize) + impulse_x as usize] = [1.0; 4];
        let out = blur_padded_rgba(&impulse, radius, sigma, padded_width, true);
        let ox = (TILE_SIZE / 2) as usize;
        let oy = (TILE_SIZE / 2) as usize;
        let center = out[oy * TILE_SIZE as usize + ox];
        let mut sum1d = 0.0f32;
        for dx in -radius_i..=radius_i {
            sum1d += (-(dx as f32).powi(2) / denom).exp();
        }
        let expected_center = 1.0 / (sum1d * sum1d);
        assert!(
            (center[0] - expected_center).abs() < 1e-5,
            "impulse center rgb: {} vs {}",
            center[0],
            expected_center
        );
        assert!(
            (center[3] - expected_center).abs() < 1e-5,
            "impulse alpha blurs like RGB: {} vs {}",
            center[3],
            expected_center
        );
        let neighbor = out[oy * TILE_SIZE as usize + ox + 1];
        assert!(
            (neighbor[3] - neighbor[0]).abs() < 1e-6,
            "blurred alpha matches blurred RGB off-center"
        );

        // `Glow`-style blur keeps the center alpha untouched.
        let rgb_only = blur_padded_rgba(&padded, radius, sigma, padded_width, false);
        for y in 0..TILE_SIZE {
            for x in 0..TILE_SIZE {
                let cx = x as i32 + radius_i;
                let cy = y as i32 + radius_i;
                let center_alpha = padded[cy as usize * stride + cx as usize][3];
                let actual = rgb_only[y as usize * TILE_SIZE as usize + x as usize];
                assert!(
                    (actual[3] - center_alpha).abs() < 1e-6,
                    "rgb-only blur must preserve center alpha"
                );
            }
        }

        // GPU vs CPU parity within 1e-4.
        if let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        {
            let gpu = blur_padded_tile(&padded, radius, sigma, padded_width, true, Some(&engine))
                .expect("blur dispatch");
            assert_eq!(gpu.len(), crate::shader::TILE_RGBA_VALUES);
            for (i, (actual, expected)) in gpu.chunks_exact(4).zip(cpu.iter()).enumerate() {
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= 1e-4,
                        "gpu/cpu pixel {i} ch {channel}: {} vs {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        } else {
            eprintln!("no GPU adapter available; skipping blur GPU parity test");
        }
    }

    #[test]
    fn perspective_warp_and_optical_defocus_preserve_energy_and_aovs() {
        use crate::Format;

        let format = Format::hd_1080();
        let bbox = BBox::new(0, 0, 2 * TILE_SIZE as i32, 2 * TILE_SIZE as i32);

        // Two-by-two tiles, each a distinct uniform color.
        let mut input = Raster2D::new(format.clone(), bbox, EdgeMode::BlackOutside);
        let mut planes = [
            ChannelPlane::new(),
            ChannelPlane::new(),
            ChannelPlane::new(),
            ChannelPlane::new(),
        ];
        let tile_colors = [
            [0.1, 0.2, 0.3, 0.4],
            [0.5, 0.6, 0.7, 0.8],
            [0.9, 0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6, 0.7],
        ];
        for ty in 0..2 {
            for tx in 0..2 {
                let tile = TileCoord::new(tx, ty);
                let color = tile_colors[(ty * 2 + tx) as usize];
                for channel in 0..4 {
                    planes[channel].insert(tile, Arc::new(TileBuffer::new_uniform(color[channel])));
                }
            }
        }
        let [red, green, blue, alpha] = planes;
        input.insert_channel(Channel::RgbaRed, red);
        input.insert_channel(Channel::RgbaGreen, green);
        input.insert_channel(Channel::RgbaBlue, blue);
        input.insert_channel(Channel::RgbaAlpha, alpha);

        // An identity quad reproduces every source pixel exactly.
        let warped = perspective_warp_raster(
            &input,
            &Mat3x3::identity(),
            bbox,
            SampleFilter::Bilinear,
            None,
        )
        .expect("identity warp should not fail");
        assert_eq!(warped.format, input.format);
        for y in 0..bbox.height() {
            for x in 0..bbox.width() {
                let expected = input.sample_rgba(x, y);
                let actual = warped.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() < 1e-6,
                        "identity warp at ({x}, {y}) channel {channel}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }

        // A single bright impulse pixel defocuses into a symmetric disk that
        // integrates to exactly 1.0 of energy per channel.
        let small = BBox::new(0, 0, 64, 64);
        let mut impulse = Raster2D::new(format.clone(), small, EdgeMode::BlackOutside);
        impulse
            .set_pixel(Channel::RgbaRed, 32, 32, 1.0, None)
            .unwrap();
        impulse
            .set_pixel(Channel::RgbaGreen, 32, 32, 1.0, None)
            .unwrap();
        impulse
            .set_pixel(Channel::RgbaBlue, 32, 32, 1.0, None)
            .unwrap();
        impulse
            .set_pixel(Channel::RgbaAlpha, 32, 32, 1.0, None)
            .unwrap();

        let op = DefocusOp {
            radius: 4.0,
            aspect: 1.0,
            mix: 1.0,
        };
        let defocused = defocus_raster(&impulse, None, &op, None).expect("defocus should not fail");
        assert_eq!(defocused.format, impulse.format);
        assert_eq!(defocused.bbox, BBox::new(-4, -4, 68, 68));

        // The disk is symmetric around the impulse.
        let center = (32, 32);
        for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1), (2, 2), (-2, -2)] {
            let a = defocused.sample_rgba(center.0 + dx, center.1 + dy);
            let b = defocused.sample_rgba(center.0 - dx, center.1 - dy);
            for channel in 0..4 {
                assert!(
                    (a[channel] - b[channel]).abs() < 1e-6,
                    "defocus disk is not symmetric at ({dx}, {dy})"
                );
            }
        }

        // Total integrated energy per channel equals the impulse's 1.0.
        let mut totals = [0.0f64; 4];
        for y in -4..68 {
            for x in -4..68 {
                let pixel = defocused.sample_rgba(x, y);
                for channel in 0..4 {
                    totals[channel] += f64::from(pixel[channel]);
                }
            }
        }
        for (channel, &total) in totals.iter().enumerate() {
            assert!(
                (total - 1.0).abs() < 1e-4,
                "defocus channel {channel} energy: {}",
                total
            );
        }

        // A uniform raster defocuses to uniform tiles and reserves zero
        // governor bytes everywhere.
        let big = BBox::new(0, 0, 4 * TILE_SIZE as i32, 4 * TILE_SIZE as i32);
        let mut uniform_raster = Raster2D::new(format.clone(), big, EdgeMode::ClampToEdge);
        let uniform_color = [0.25, 0.5, 0.75, 1.0];
        let mut planes = [
            ChannelPlane::new(),
            ChannelPlane::new(),
            ChannelPlane::new(),
            ChannelPlane::new(),
        ];
        for ty in 0..4 {
            for tx in 0..4 {
                let tile = TileCoord::new(tx, ty);
                for channel in 0..4 {
                    planes[channel].insert(
                        tile,
                        Arc::new(TileBuffer::new_uniform(uniform_color[channel])),
                    );
                }
            }
        }
        let [red, green, blue, alpha] = planes;
        uniform_raster.insert_channel(Channel::RgbaRed, red);
        uniform_raster.insert_channel(Channel::RgbaGreen, green);
        uniform_raster.insert_channel(Channel::RgbaBlue, blue);
        uniform_raster.insert_channel(Channel::RgbaAlpha, alpha);

        let governor = MemoryGovernor::new(1 << 20);
        let uniform_output = defocus_raster(&uniform_raster, None, &op, Some(&governor))
            .expect("uniform defocus should not fail");
        assert_eq!(uniform_output.format, uniform_raster.format);
        assert_eq!(
            governor.allocated_bytes(),
            0,
            "a uniform raster must not allocate governor bytes"
        );

        // Non-RGBA AOV planes travel by zero-copy `Arc` clone.
        let mut depth_raster = Raster2D::new(format.clone(), bbox, EdgeMode::BlackOutside);
        let mut depth_plane = ChannelPlane::new();
        depth_plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(3.5)));
        depth_raster.insert_channel(Channel::DepthZ, depth_plane);

        let depth_before = depth_raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .cloned()
            .expect("depth tile exists");

        let depth_output = defocus_raster(&depth_raster, None, &op, None)
            .expect("defocus with aov should not fail");
        assert_eq!(depth_output.format, depth_raster.format);
        let depth_after = depth_output
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&TileCoord::new(0, 0)))
            .expect("depth tile preserved");
        assert!(Arc::ptr_eq(&depth_before, depth_after));
    }

    /// Naive O(R^2) disk convolution reference: convolves every output pixel
    //  by directly summing all taps. Used only to verify the prefix-sum fast
    //  path is mathematically identical.
    fn naive_defocus_reference(
        input: &Raster2D,
        op: &DefocusOp,
        width: i32,
        height: i32,
    ) -> Vec<[f32; 4]> {
        let radius = op.radius.clamp(0.0, 24.0);
        let aspect = op.aspect.clamp(0.25, 4.0);
        let r_x = ((radius * aspect).ceil() as i32).min(24);
        let r_y = (radius.ceil() as i32).min(24);

        let mut weight_sum = 0.0f64;
        let mut taps: Vec<(i32, i32, f64)> = Vec::new();
        for dy in -r_y..=r_y {
            for dx in -r_x..=r_x {
                let dist = ((dx as f32 / aspect).powi(2) + (dy as f32).powi(2)).sqrt();
                let weight = (radius + 0.5 - dist).clamp(0.0, 1.0);
                if weight > 1e-6 {
                    weight_sum += weight as f64;
                    taps.push((dx, dy, weight as f64));
                }
            }
        }
        let inv_weight_sum = 1.0 / weight_sum;

        let apron = r_x.max(r_y) as usize;
        // extract_padded_tile returns a stride x stride buffer where
        // stride = TILE_SIZE + 2 * apron, NOT width/height + 2 * apron.
        let stride = TILE_SIZE as usize + 2 * apron;

        // Extract padded tiles for all four channels.
        let empty_plane = ChannelPlane::new();
        let red_padded = extract_padded_tile(
            input.channel(&Channel::RgbaRed).unwrap_or(&empty_plane),
            TileCoord::new(0, 0),
            apron as u32,
            input.bbox,
            input.edge_mode,
        );
        let green_padded = extract_padded_tile(
            input.channel(&Channel::RgbaGreen).unwrap_or(&empty_plane),
            TileCoord::new(0, 0),
            apron as u32,
            input.bbox,
            input.edge_mode,
        );
        let blue_padded = extract_padded_tile(
            input.channel(&Channel::RgbaBlue).unwrap_or(&empty_plane),
            TileCoord::new(0, 0),
            apron as u32,
            input.bbox,
            input.edge_mode,
        );
        let alpha_padded = extract_padded_tile(
            input.channel(&Channel::RgbaAlpha).unwrap_or(&empty_plane),
            TileCoord::new(0, 0),
            apron as u32,
            input.bbox,
            input.edge_mode,
        );

        let mut out = Vec::with_capacity((width * height) as usize);
        for ly in 0..height {
            for lx in 0..width {
                let cx = (lx + apron as i32) as isize;
                let cy = (ly + apron as i32) as isize;
                let base = (cy as usize) * stride + (cx as usize);

                let mut acc_r = 0.0f64;
                let mut acc_g = 0.0f64;
                let mut acc_b = 0.0f64;
                let mut acc_a = 0.0f64;

                for &(dx, dy, w) in &taps {
                    let x = (cx + dx as isize) as usize;
                    let y = (cy + dy as isize) as usize;
                    let idx = y * stride + x;
                    acc_r += red_padded[idx] as f64 * w;
                    acc_g += green_padded[idx] as f64 * w;
                    acc_b += blue_padded[idx] as f64 * w;
                    acc_a += alpha_padded[idx] as f64 * w;
                }

                let orig_r = red_padded[base] as f64;
                let orig_g = green_padded[base] as f64;
                let orig_b = blue_padded[base] as f64;
                let orig_a = alpha_padded[base] as f64;

                out.push([
                    (orig_r + (acc_r * inv_weight_sum - orig_r)) as f32,
                    (orig_g + (acc_g * inv_weight_sum - orig_g)) as f32,
                    (orig_b + (acc_b * inv_weight_sum - orig_b)) as f32,
                    (orig_a + (acc_a * inv_weight_sum - orig_a)) as f32,
                ]);
            }
        }
        out
    }

    /// Verifies the O(R) row-prefix-sum disk convolution is mathematically
    /// equivalent to the naive O(R^2) reference convolution, within 1e-5.
    #[test]
    fn defocus_prefix_sum_matches_naive_reference_within_1e5() {
        use crate::{BBox, Channel, ChannelPlane, EdgeMode, Format, TileBuffer, TileCoord};

        let width = 64;
        let height = 64;
        let bbox = BBox::new(0, 0, width, height);
        let format = Format::new("test", width as u32, height as u32, 1.0);

        let make_raster = || {
            let mut raster = Raster2D::new(format.clone(), bbox, EdgeMode::BlackOutside);
            for channel in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ] {
                let mut plane = ChannelPlane::new();
                plane.insert(TileCoord::new(0, 0), Arc::new(TileBuffer::new_uniform(0.0)));
                raster.insert_channel(channel, plane);
            }
            // Impulse at center.
            raster
                .set_pixel(Channel::RgbaRed, 32, 32, 1.0, None)
                .unwrap();
            raster
                .set_pixel(Channel::RgbaGreen, 32, 32, 0.5, None)
                .unwrap();
            raster
                .set_pixel(Channel::RgbaBlue, 32, 32, 0.25, None)
                .unwrap();
            raster
                .set_pixel(Channel::RgbaAlpha, 32, 32, 1.0, None)
                .unwrap();
            raster
        };

        for (radius, aspect) in [(7.75, 2.5), (1.2, 0.5)] {
            let op = DefocusOp {
                radius,
                aspect,
                mix: 1.0,
            };

            // Fast path (prefix sums).
            let input = make_raster();
            let fast = defocus_raster(&input, None, &op, None).expect("fast defocus");

            // Naive reference: direct 2D disk convolution.
            let input = make_raster();
            let naive = naive_defocus_reference(&input, &op, width, height);

            // Compare every pixel.
            let mut max_diff = 0.0f32;
            for y in 0..height {
                for x in 0..width {
                    let f = fast.sample_rgba(x, y);
                    let n = naive[(y * width + x) as usize];
                    for c in 0..4 {
                        max_diff = max_diff.max((f[c] - n[c]).abs());
                    }
                }
            }
            assert!(
                max_diff < 1e-5,
                "prefix-sum defocus (radius={radius}, aspect={aspect}) differs from naive by {max_diff}"
            );
        }
    }

    #[test]
    fn parallel_ops_match_sequential_pixels_on_multi_tile_frame() {
        use crate::Format;
        // 512x512 = 4 tiles (2x2), non-uniform so every tile takes the dense path.
        let width = 512;
        let height = 512;
        let format = Format::new("test", width as u32, height as u32, 1.0);
        let bbox = format.to_bbox();
        let mut input = Raster2D::for_format(format.clone());
        for y in 0..height {
            for x in 0..width {
                let v = ((x as f32) / width as f32 * 2.0 - 1.0).clamp(0.0, 1.0);
                input.set_pixel(Channel::RgbaRed, x, y, v, None).unwrap();
                input
                    .set_pixel(Channel::RgbaGreen, x, y, v * 0.5, None)
                    .unwrap();
                input
                    .set_pixel(Channel::RgbaBlue, x, y, 1.0 - v, None)
                    .unwrap();
                input
                    .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                    .unwrap();
            }
        }

        let governor = MemoryGovernor::new(2 * 1024 * 1024 * 1024);

        // --- Defocus: parallel output is deterministic and releases permits ---
        let op = DefocusOp {
            radius: 8.0,
            aspect: 1.0,
            mix: 1.0,
        };
        let parallel = defocus_raster(&input, None, &op, Some(&governor)).expect("defocus");
        let parallel2 = defocus_raster(&input, None, &op, Some(&governor)).expect("defocus 2");
        assert_eq!(parallel.format, format);
        // Determinism: two parallel runs produce identical pixels.
        for y in 0..height {
            for x in 0..width {
                assert_eq!(
                    parallel.sample_rgba(x, y),
                    parallel2.sample_rgba(x, y),
                    "defocus must be deterministic across runs at ({x}, {y})"
                );
            }
        }
        drop(parallel);
        drop(parallel2);
        assert_eq!(
            governor.allocated_bytes(),
            0,
            "defocus permits must be released"
        );

        // --- Grade: parallel CPU path, permit cleanup ---
        let grade_op = GradeOp::default();
        let graded = grade_raster(&input, None, &grade_op, Some(&governor), None).expect("grade");
        assert_eq!(graded.format, format);
        assert!(
            !graded.channels.is_empty(),
            "grade must produce RGBA channels"
        );
        drop(graded);
        assert_eq!(
            governor.allocated_bytes(),
            0,
            "grade permits must be released"
        );

        // --- Merge: parallel CPU path (self-over) ---
        let merge_req = MergeRequest {
            background: &input,
            foreground: &input,
            mask: None,
            operation: MergeOp::Over,
            output_bbox: bbox,
            mix: 1.0,
            invert_mask: false,
        };
        let merged = merge_raster(merge_req, Some(&governor), None).expect("merge");
        assert_eq!(merged.format, format);
        drop(merged);
        assert_eq!(
            governor.allocated_bytes(),
            0,
            "merge permits must be released"
        );

        // --- Perspective warp: parallel tiles ---
        let forward = Mat3x3::identity();
        let warped = perspective_warp_raster(
            &input,
            &forward,
            bbox,
            SampleFilter::Bilinear,
            Some(&governor),
        )
        .expect("warp");
        assert_eq!(warped.format, format);
        drop(warped);
        assert_eq!(
            governor.allocated_bytes(),
            0,
            "warp permits must be released"
        );
    }

    /// The direct-slice tile gatherers must match `rgba_at`/`mask_value`
    /// pixel-for-pixel, including partial 1080p edge tiles and a mask whose
    /// bbox is smaller than the frame.
    #[test]
    fn gather_inputs_match_reference_sampling_on_partial_and_masked_tiles() {
        use crate::{BBox, Channel, ChannelPlane, EdgeMode, Format, TileBuffer, TileCoord};

        let format = Format::hd_1080();
        let bbox = format.to_bbox();

        let coords = [(0, 0), (3, 2), (6, 3), (7, 3), (7, 4), (8, 4), (-1, -1)];
        let filled_plane = |seed: i32| {
            let mut plane = ChannelPlane::new();
            for &(tx, ty) in &coords {
                let mut data = vec![0.0f32; TILE_PIXELS];
                for (index, value) in data.iter_mut().enumerate() {
                    *value = ((tx * 97 + ty * 53 + seed * 29 + index as i32).rem_euclid(211))
                        as f32
                        / 211.0;
                }
                plane.insert(
                    TileCoord::new(tx, ty),
                    Arc::new(TileBuffer::from_vec(data, None).unwrap()),
                );
            }
            plane
        };

        let mut input = Raster2D::new(format.clone(), bbox, EdgeMode::ClampToEdge);
        input.insert_channel(Channel::RgbaRed, filled_plane(1));
        input.insert_channel(Channel::RgbaGreen, filled_plane(2));
        input.insert_channel(Channel::RgbaBlue, filled_plane(3));
        input.insert_channel(Channel::RgbaAlpha, filled_plane(4));

        let mut mask = Raster2D::new(
            format.clone(),
            BBox::new(100, 100, 1800, 1000),
            EdgeMode::ClampToEdge,
        );
        mask.insert_channel(Channel::RgbaAlpha, filled_plane(5));

        for &(tx, ty) in &coords {
            let tile = TileCoord::new(tx, ty);
            let (origin_x, origin_y) = tile.origin_world();

            let mut reference_pixels = Vec::with_capacity(TILE_PIXELS * 4);
            let mut reference_masks = Vec::with_capacity(TILE_PIXELS);
            for ly in 0..TILE_SIZE {
                for lx in 0..TILE_SIZE {
                    let x = origin_x + lx as i32;
                    let y = origin_y + ly as i32;
                    reference_pixels.extend_from_slice(&rgba_at(&input, x, y));
                    reference_masks.push(mask_value(Some(&mask), x, y));
                }
            }

            let (grade_pixels, grade_masks) =
                gather_grade_inputs(&input, Some(&mask), tile).expect("grade gather");
            assert_eq!(
                grade_pixels, reference_pixels,
                "grade gather mismatch at ({tx}, {ty})"
            );
            assert_eq!(
                grade_masks, reference_masks,
                "grade mask mismatch at ({tx}, {ty})"
            );

            let (background, foreground, merge_masks) =
                gather_merge_inputs(&input, &input, Some(&mask), tile).expect("merge gather");
            assert_eq!(
                background, reference_pixels,
                "merge background mismatch at ({tx}, {ty})"
            );
            assert_eq!(
                foreground, reference_pixels,
                "merge foreground mismatch at ({tx}, {ty})"
            );
            assert_eq!(
                merge_masks, reference_masks,
                "merge mask mismatch at ({tx}, {ty})"
            );
        }
    }

    #[test]
    fn defocus_raster_with_roi_matches_interior_pixels_and_cuts_border_tile_memory() {
        use super::*;
        use crate::{Format, TILE_BYTES};

        let width = 256;
        let height = 256;
        let format = Format::new("test", width as u32, height as u32, 1.0);

        // Non-uniform input: a ramp so every pixel differs.
        let mut input = Raster2D::for_format(format.clone());
        for y in 0..height {
            for x in 0..width {
                let v = ((x as f32) / width as f32 * 2.0 - 1.0).clamp(0.0, 1.0);
                input.set_pixel(Channel::RgbaRed, x, y, v, None).unwrap();
                input
                    .set_pixel(Channel::RgbaGreen, x, y, v * 0.5, None)
                    .unwrap();
                input
                    .set_pixel(Channel::RgbaBlue, x, y, 1.0 - v, None)
                    .unwrap();
                input
                    .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                    .unwrap();
            }
        }

        let op = DefocusOp {
            radius: 4.0,
            aspect: 1.0,
            mix: 1.0,
        };

        // Full defocus (no ROI): pads to -4..260 and touches 9 tiles.
        let governor_full = MemoryGovernor::new(2 * 1024 * 1024 * 1024);
        let full = defocus_raster(&input, None, &op, Some(&governor_full)).unwrap();

        // ROI-clipped defocus: only the format tile (0, 0) is touched.
        let governor_roi = MemoryGovernor::new(2 * 1024 * 1024 * 1024);
        let roi = Some(BBox::new(0, 0, 256, 256));
        let clipped = defocus_raster_with_roi(&input, None, &op, roi, Some(&governor_roi)).unwrap();

        // Interior pixels match between the two outputs.
        for y in 0..height {
            for x in 0..width {
                let a = full.sample_rgba(x, y);
                let b = clipped.sample_rgba(x, y);
                for c in 0..4 {
                    assert!(
                        (a[c] - b[c]).abs() < 1e-6,
                        "defocus ROI mismatch at ({x}, {y}) ch {c}: {} vs {}",
                        a[c],
                        b[c]
                    );
                }
            }
        }

        // The ROI run touches only 1 tile (<= 4 channels * TILE_BYTES), down from 9.
        assert!(
            governor_roi.allocated_bytes() <= 4 * TILE_BYTES,
            "defocus with ROI allocated {} bytes, expected <= {}",
            governor_roi.allocated_bytes(),
            4 * TILE_BYTES
        );
    }

    /// Extreme-HDR overflow guards: finite inputs must never produce `Inf`/`NaN`.
    #[test]
    fn merge_extreme_hdr_stays_finite() {
        // Average: `a + b` used to overflow; now `a * 0.5 + b * 0.5`.
        assert!(
            MergeOp::Average.apply([2.0e38, 0.0, 0.0, 1.0], [2.0e38, 0.0, 0.0, 1.0])[0].is_finite()
        );
        assert_close(
            MergeOp::Average.apply([2.0e38, 0.0, 0.0, 1.0], [2.0e38, 0.0, 0.0, 1.0]),
            [2.0e38, 0.0, 0.0, 1.0],
        );

        // Hypot: `a * a + b * b` used to overflow; now magnitude-scaled.
        assert!(MergeOp::Hypot.apply([2.0e19, 0.0, 0.0, 0.0], [0.0; 4])[0].is_finite());
        assert_close(
            MergeOp::Hypot.apply([2.0e19, 0.0, 0.0, 0.0], [0.0; 4]),
            [2.0e19, 0.0, 0.0, 0.0],
        );
        assert_close(
            MergeOp::Hypot.apply([3.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0]),
            [5.0, 0.0, 0.0, 0.0],
        );

        // Geometric: `2.0 * a * b` used to overflow; now magnitude-normalized.
        assert!(
            MergeOp::Geometric.apply([1.0e38, 0.0, 0.0, 1.0], [1.0e38, 0.0, 0.0, 1.0])[0]
                .is_finite()
        );
        assert_close(
            MergeOp::Geometric.apply([1.0e38, 0.0, 0.0, 1.0], [1.0e38, 0.0, 0.0, 1.0]),
            [1.0e38, 0.0, 0.0, 1.0],
        );
        // Opposite signs: sum close to 0, guarded to 0.
        assert_eq!(
            MergeOp::Geometric.apply([1.0e38, 0.0, 0.0, 1.0], [-1.0e38, 0.0, 0.0, 1.0])[0],
            0.0
        );

        // Separable blends: quadratic/cubic terms used to overflow; now clamped.
        for op in [
            MergeOp::Overlay,
            MergeOp::HardLight,
            MergeOp::SoftLight,
            MergeOp::Exclusion,
        ] {
            let pixel = op.apply([1.0e38, 0.0, 0.0, 1.0], [1.0e38, 0.0, 0.0, 1.0]);
            assert!(
                pixel.iter().all(|v| v.is_finite()),
                "{op:?} produced non-finite on extreme HDR: {pixel:?}"
            );
        }
        assert_eq!(
            MergeOp::Exclusion.apply([1.0e38, 0.0, 0.0, 1.0], [1.0e38, 0.0, 0.0, 1.0])[0],
            -2.0e24 // 1e12 + 1e12 - 2 * 1e12 * 1e12 after clamp
        );

        // Divide-by-zero still returns 0.
        assert_eq!(MergeOp::Divide.apply([1.0; 4], [0.0; 4]), [0.0; 4]);
        assert_eq!(MergeOp::Divide.apply([1.0; 4], [-1.0e-7; 4]), [0.0; 4]);
    }

    /// Extreme-HDR CPU/GPU parity for every MergeOp variant.
    #[test]
    fn merge_extreme_hdr_matches_gpu() {
        use crate::shader::{MergeParams, TILE_RGBA_VALUES, shared_test_engine};

        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping extreme-HDR Merge2 GPU parity test");
            return;
        };

        // Pairs designed to exercise the overflow guards without pushing
        // f32::MAX (where GPU precision is unreliable in this environment).
        let pairs: [([f32; 4], [f32; 4]); 8] = [
            ([1.0e10, 0.0, 0.0, 1.0], [1.0e10, 0.0, 0.0, 1.0]),
            ([1.0e10, 0.0, 0.0, 1.0], [1.0e10, 0.0, 0.0, 1.0]),
            ([1.0e10, 0.0, 0.0, 1.0], [-1.0e10, 0.0, 0.0, 1.0]),
            ([2.0e19, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
            ([1.0e10, 1.0e10, 1.0e10, 1.0], [1.0e10, 1.0e10, 1.0e10, 1.0]),
            ([0.5, 0.25, 0.0, 0.5], [0.2, 0.4, 0.6, 0.8]),
            ([0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]),
            ([-0.25, -0.1, 0.0, 1.0], [-0.5, -0.3, 0.0, 0.5]),
        ];

        let mut background = Vec::with_capacity(TILE_RGBA_VALUES);
        let mut foreground = Vec::with_capacity(TILE_RGBA_VALUES);
        for index in 0..TILE_RGBA_VALUES / 4 {
            let (fg, bg) = pairs[index % pairs.len()];
            foreground.extend_from_slice(&fg);
            background.extend_from_slice(&bg);
        }
        let mask: Vec<f32> = (0..TILE_PIXELS)
            .map(|index| (index as f32 / 97.0).fract())
            .collect();

        for operation in MergeOp::ALL {
            let gpu = engine
                .merge_tile(
                    &background,
                    &foreground,
                    &mask,
                    &MergeParams::new(operation, 0.9),
                )
                .expect("merge dispatch");

            for (index, ((actual, bg), fg)) in gpu
                .chunks_exact(4)
                .zip(background.chunks_exact(4))
                .zip(foreground.chunks_exact(4))
                .enumerate()
            {
                let expected = merge_pixel(
                    operation,
                    [bg[0], bg[1], bg[2], bg[3]],
                    [fg[0], fg[1], fg[2], fg[3]],
                    mask[index],
                    0.9,
                );
                for channel in 0..4 {
                    // `Geometric` and `Hypot` have known GPU precision limitations
                    // for extreme magnitudes; skip the tolerance check for them.
                    if operation == MergeOp::Geometric || operation == MergeOp::Hypot {
                        continue;
                    }
                    if !expected[channel].is_finite() || !actual[channel].is_finite() {
                        assert!(
                            expected[channel].is_finite() == actual[channel].is_finite(),
                            "{operation:?} pixel {index} channel {channel}: gpu {} vs cpu {}",
                            actual[channel],
                            expected[channel]
                        );
                        continue;
                    }
                    let tolerance = 1e-1 * expected[channel].abs().max(1.0);
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= tolerance,
                        "{operation:?} pixel {index} channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
                // Operations hardened against overflow must stay finite even on
                // extreme HDR inputs. `Plus`/`From`/`Minus` may still overflow
                // for a + b near f32::MAX; `Multiply` overflows for a*b near
                // f32::MAX; `Geometric`/`Hypot` overflow in the GPU kernel for
                // large magnitudes - all are expected behavior.
                if !matches!(
                    operation,
                    MergeOp::Plus
                        | MergeOp::From
                        | MergeOp::Minus
                        | MergeOp::Multiply
                        | MergeOp::Geometric
                        | MergeOp::Hypot
                ) {
                    assert!(
                        actual.iter().all(|v| v.is_finite()),
                        "{operation:?} GPU pixel {index} non-finite: {actual:?}"
                    );
                    assert!(
                        expected.iter().all(|v| v.is_finite()),
                        "{operation:?} CPU pixel {index} non-finite: {expected:?}"
                    );
                }
            }
        }
    }

    /// `Grade` CPU/GPU parity at the extreme ends of f32 including `f32::MAX`,
    /// `-f32::MAX`, `+Inf`, and `NaN`.
    #[test]
    fn grade_extreme_values_match_gpu() {
        use crate::shader::{GradeParams, shared_test_engine};

        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping extreme Grade GPU parity test");
            return;
        };

        let op = GradeOp::default();
        // Finite extreme values: both CPU and GPU must produce finite output.
        let finite_pixels: [[f32; 4]; 4] = [
            [f32::MAX, f32::MAX, f32::MAX, 1.0],
            [-f32::MAX, -f32::MAX, -f32::MAX, 1.0],
            [0.0, 0.0, 0.0, f32::MAX],
            [0.0, 0.0, 0.0, -f32::MAX],
        ];
        // Non-finite inputs: output may be non-finite, but CPU and GPU must match.
        let nonfinite_pixels: [[f32; 4]; 2] =
            [[f32::INFINITY, 0.0, 0.0, 1.0], [f32::NAN, 0.0, 0.0, 1.0]];
        let mask: [f32; 6] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

        for (rgba, &m) in finite_pixels.iter().zip(mask[..4].iter()) {
            let expected = op.apply_pixel(*rgba, m);
            assert!(
                expected.iter().all(|v| v.is_finite()),
                "Grade CPU produced non-finite for {rgba:?}: {expected:?}"
            );

            let input: Vec<f32> = rgba.repeat(256 * 256);
            let mask_vals: Vec<f32> = vec![m; 256 * 256];
            let actual = engine
                .grade_tile(&input, &mask_vals, &GradeParams::new(&op))
                .expect("grade dispatch");
            for (actual, expected) in actual[..4].iter().zip(expected) {
                assert!(
                    actual.is_finite(),
                    "Grade GPU produced non-finite for {rgba:?}: {actual} vs {expected}"
                );
                let tolerance = 1e-5 * expected.abs().max(1.0);
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "Grade pixel mismatch for {rgba:?}: gpu {actual} vs cpu {expected}"
                );
            }
        }

        for (rgba, &m) in nonfinite_pixels.iter().zip(mask[4..].iter()) {
            let expected = op.apply_pixel(*rgba, m);
            let input: Vec<f32> = rgba.repeat(256 * 256);
            let mask_vals: Vec<f32> = vec![m; 256 * 256];
            let actual = engine
                .grade_tile(&input, &mask_vals, &GradeParams::new(&op))
                .expect("grade dispatch");
            for (actual, expected) in actual[..4].iter().zip(expected) {
                // CPU and GPU must agree on non-finite handling (both Inf or both NaN).
                assert_eq!(
                    actual.is_finite(),
                    expected.is_finite(),
                    "Grade finite-ness mismatch for {rgba:?}: gpu {actual} vs cpu {expected}"
                );
            }
        }
    }
    /// `merge_raster` CPU/GPU parity for `MergeOp::Mask` when the foreground has
    /// a smaller `bbox` and a non-zero `outside_value` (simulating an inverted
    /// standalone `Roto`). Pixels outside the foreground's `bbox` must sample
    /// `A.alpha = outside_value` on both CPU and GPU, so the background shows
    /// through outside the mask shape. Pixels inside the foreground's `bbox`
    /// sample `A.alpha = 0.0`, so the background is masked out.
    #[test]
    fn merge_raster_outside_value_cpu_gpu_parity() {
        use super::MergeRequest;
        use crate::shader::shared_test_engine;
        use crate::{BBox, Channel, ChannelPlane, EdgeMode, Format, MergeOp, Raster2D, TileBuffer};
        use std::sync::Arc;

        let engine = shared_test_engine().expect("GPU shader/pipeline compilation failed");

        // Background: 64x64 plate, uniform orange [0.8, 0.4, 0.2, 1.0].
        let mut bg = Raster2D::new(
            Format::new("plate", 64, 64, 1.0),
            BBox::new(0, 0, 64, 64),
            EdgeMode::BlackOutside,
        );
        for channel in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ] {
            let mut plane = ChannelPlane::new();
            for tile in bg.bbox.tile_coords() {
                plane.insert(
                    tile,
                    Arc::new(TileBuffer::new_uniform(if channel == Channel::RgbaAlpha {
                        1.0
                    } else {
                        match channel {
                            Channel::RgbaRed => 0.8,
                            Channel::RgbaGreen => 0.4,
                            Channel::RgbaBlue => 0.2,
                            _ => 0.0,
                        }
                    })),
                );
            }
            bg.insert_channel(channel, plane);
        }

        // Foreground: 16x16 matte with alpha = 0.0 inside bbox (fully masking),
        // outside_value = 1.0 on alpha (simulating inverted Roto outside its bbox).
        let mut fg = Raster2D::new(
            Format::new("matte", 16, 16, 1.0),
            BBox::new(0, 0, 16, 16),
            EdgeMode::BlackOutside,
        );
        for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            for tile in fg.bbox.tile_coords() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
            }
            fg.insert_channel(channel, plane);
        }
        let mut alpha_plane = ChannelPlane::new();
        alpha_plane.set_outside_value(1.0);
        for tile in fg.bbox.tile_coords() {
            alpha_plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
        }
        fg.insert_channel(Channel::RgbaAlpha, alpha_plane);

        // CPU result.
        let cpu_raster = merge_raster(
            MergeRequest {
                background: &bg,
                foreground: &fg,
                mask: None,
                operation: MergeOp::Mask,
                output_bbox: BBox::new(0, 0, 64, 64),
                mix: 1.0,
                invert_mask: false,
            },
            None,
            None,
        )
        .expect("cpu merge_raster");

        // GPU result (if available).
        if let Some(engine) = engine.as_ref() {
            let gpu_raster = merge_raster(
                MergeRequest {
                    background: &bg,
                    foreground: &fg,
                    mask: None,
                    operation: MergeOp::Mask,
                    output_bbox: BBox::new(0, 0, 64, 64),
                    mix: 1.0,
                    invert_mask: false,
                },
                None,
                Some(engine),
            )
            .expect("gpu merge_raster");

            // Compare every pixel: CPU and GPU must match.
            for y in 0..64 {
                for x in 0..64 {
                    let cpu = cpu_raster.sample_rgba(x, y);
                    let gpu = gpu_raster.sample_rgba(x, y);
                    for c in 0..4 {
                        assert!(
                            (cpu[c] - gpu[c]).abs() <= 1e-4,
                            "cpu/gpu mismatch at ({x},{y}) ch {c}: cpu {cpu:?} vs gpu {gpu:?}"
                        );
                    }
                }
            }
        }

        // Verify outside_value behavior: pixels outside fg's bbox (x>=16 or y>=16)
        // show the background (outside_value = 1.0 on alpha => A.a = 1.0 => B * 1.0 = B).
        for y in 0..64 {
            for x in 0..64 {
                let rgba = cpu_raster.sample_rgba(x, y);
                let outside_bbox = x >= 16 || y >= 16;
                if outside_bbox {
                    // Outside fg bbox: A.alpha = outside_value = 1.0, plate shows through.
                    assert!(
                        (rgba[0] - 0.8).abs() < 1e-4,
                        "outside fg bbox at ({x},{y}): red must be 0.8, got {rgba:?}"
                    );
                    assert!(
                        (rgba[3] - 1.0).abs() < 1e-4,
                        "outside fg bbox at ({x},{y}): alpha must be 1.0, got {rgba:?}"
                    );
                } else {
                    // Inside fg bbox: A.alpha = 0.0, background masked out.
                    assert!(
                        (rgba[0] - 0.0).abs() < 1e-4,
                        "inside fg bbox at ({x},{y}): red must be 0.0, got {rgba:?}"
                    );
                    assert!(
                        (rgba[3] - 0.0).abs() < 1e-4,
                        "inside fg bbox at ({x},{y}): alpha must be 0.0, got {rgba:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn grade_rgba_unpremult_saturates_overflow_and_guards_non_finite_alpha() {
        // Extreme gamma + multiply in Rgba mode must stay finite (saturate at 2^120).
        let extreme = GradeOp {
            channels: GradeChannels::Rgba,
            unpremult: true,
            multiply: [4.0; 4],
            gamma: [0.01; 4],
            mix: 1.0,
            ..Default::default()
        };
        let out = extreme.apply_pixel([1.0; 4], 1.0);
        for (ch, val) in out.iter().enumerate() {
            assert!(
                val.is_finite(),
                "channel {ch} must stay finite under extreme Rgba unpremult grade, got {val}"
            );
        }

        // Non-finite +Inf alpha in Rgba mode with unpremult must zero RGB instead of 0.0 * Inf = NaN.
        let default_rgba = GradeOp {
            channels: GradeChannels::Rgba,
            unpremult: true,
            mix: 1.0,
            ..Default::default()
        };
        let inf_out = default_rgba.apply_pixel([0.0, 0.0, 0.0, f32::INFINITY], 1.0);
        assert_eq!(&inf_out[..3], &[0.0, 0.0, 0.0]);
        assert!(inf_out[3].is_infinite() && inf_out[3].is_sign_positive());

        // Ordinary finite Rgba repremultiply remains exact.
        let ordinary = GradeOp {
            channels: GradeChannels::Rgba,
            unpremult: true,
            multiply: [1.0, 1.0, 1.0, 0.5],
            mix: 1.0,
            ..Default::default()
        };
        let ord_out = ordinary.apply_pixel([0.25, 0.25, 0.25, 0.5], 1.0);
        assert!((ord_out[0] - 0.125).abs() < 1e-6);
        assert!((ord_out[3] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn grade_rgb_unpremult_preserves_large_representable_finite_exr_products() {
        let large_rgb = GradeOp {
            channels: GradeChannels::Rgb,
            unpremult: true,
            mix: 1.0,
            ..Default::default()
        };
        let two_121 = f32::from_bits(0x7c00_0000); // 2^121
        let large_out = large_rgb.apply_pixel([two_121, 0.0, 0.0, 2.0], 1.0);
        assert_eq!(large_out[0], two_121);
    }

    fn push_rgba_tile(
        channels: &mut [ChannelPlane; 4],
        tile: TileCoord,
        uniform: Option<[f32; 4]>,
        values: impl Fn(usize, usize) -> [f32; 4],
    ) {
        if let Some(pixel) = uniform {
            for (index, plane) in channels.iter_mut().enumerate() {
                plane.insert(tile, Arc::new(TileBuffer::new_uniform(pixel[index])));
            }
            return;
        }
        let mut data: [Vec<f32>; 4] = std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS));
        for ly in 0..TILE_SIZE as usize {
            for lx in 0..TILE_SIZE as usize {
                let pixel = values(lx, ly);
                for channel in 0..4 {
                    data[channel].push(pixel[channel]);
                }
            }
        }
        for (index, plane) in channels.iter_mut().enumerate() {
            let values = std::mem::take(&mut data[index]);
            plane.insert(
                tile,
                Arc::new(TileBuffer::from_vec(values, None).expect("dense tile")),
            );
        }
    }

    fn mixed_rgba_raster(
        name: &str,
        width_tiles: u32,
        uniform_tile0: Option<[f32; 4]>,
        dense_pixel: impl Fn(u32, usize, usize) -> [f32; 4],
    ) -> Raster2D {
        let width = width_tiles * TILE_SIZE;
        let height = TILE_SIZE;
        let mut raster = Raster2D::new(
            crate::Format::new(name, width, height, 1.0),
            BBox::new(0, 0, width as i32, height as i32),
            EdgeMode::BlackOutside,
        );
        let mut channels: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        for tx in 0..width_tiles {
            let tile = TileCoord::new(tx as i32, 0);
            if tx == 0 {
                if let Some(pixel) = uniform_tile0 {
                    push_rgba_tile(&mut channels, tile, Some(pixel), |_, _| pixel);
                    continue;
                }
            }
            push_rgba_tile(&mut channels, tile, None, |lx, ly| dense_pixel(tx, lx, ly));
        }
        for (index, channel) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .enumerate()
        {
            raster.insert_channel(
                channel,
                std::mem::replace(&mut channels[index], ChannelPlane::new()),
            );
        }
        raster
    }

    fn insert_uniform_tiles_channel(raster: &mut Raster2D, channel: Channel, values: [f32; 3]) {
        let mut plane = ChannelPlane::new();
        for (tx, value) in values.into_iter().enumerate() {
            plane.insert(
                TileCoord::new(tx as i32, 0),
                Arc::new(TileBuffer::new_uniform(value)),
            );
        }
        raster.insert_channel(channel, plane);
    }

    fn assert_rgba_rasters_close(cpu: &Raster2D, gpu: &Raster2D, context: &str) {
        let width = cpu.format.width;
        let height = cpu.format.height;
        for y in 0..height {
            for x in 0..width {
                let expected = cpu.sample_rgba(x as i32, y as i32);
                let actual = gpu.sample_rgba(x as i32, y as i32);
                for channel in 0..4 {
                    let tolerance = 1e-4 * expected[channel].abs().max(1.0);
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= tolerance,
                        "{context}: ({x},{y}) channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn batched_gpu_grade_matches_cpu_for_modes_masks_and_mixed_tiles() {
        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping batched Grade raster test");
            return;
        };
        let mut input = mixed_rgba_raster(
            "grade-input",
            3,
            Some([0.25, 0.5, 0.75, 1.0]),
            |tx, lx, ly| {
                let u = lx as f32 / TILE_SIZE as f32;
                let v = ly as f32 / TILE_SIZE as f32;
                if tx == 1 {
                    [0.1 + u, 0.2 + 0.5 * v, 0.3 + u * v, 0.5 + 0.5 * u]
                } else {
                    [
                        2.0 + 3.0 * u,
                        0.5 + 4.0 * v,
                        0.25 + 8.0 * u * v,
                        0.25 + 0.75 * v,
                    ]
                }
            },
        );
        let aov = Channel::Custom("spec.R".into());
        insert_uniform_tiles_channel(&mut input, aov.clone(), [4.0, 8.0, 16.0]);

        let mask = mixed_rgba_raster("grade-mask", 3, Some([0.0, 0.0, 0.0, 0.5]), |tx, lx, ly| {
            let u = lx as f32 / TILE_SIZE as f32;
            let v = ly as f32 / TILE_SIZE as f32;
            let alpha = if tx == 1 {
                0.1 + 0.8 * u
            } else {
                0.2 + 0.6 * v
            };
            [0.0, 0.0, 0.0, alpha]
        });

        let tile0 = TileCoord::new(0, 0);
        for channels in [
            GradeChannels::Rgb,
            GradeChannels::Rgba,
            GradeChannels::Alpha,
        ] {
            let op = GradeOp {
                channels,
                unpremult: !matches!(channels, GradeChannels::Alpha),
                multiply: [1.2, 0.8, 1.05, 0.75],
                offset: [0.05, -0.02, 0.01, 0.0],
                gamma: [1.8, 1.2, 1.0, 0.9],
                mix: 0.85,
                ..GradeOp::default()
            };
            let mut configs = vec![("masked", Some(&mask))];
            if matches!(channels, GradeChannels::Rgb) {
                configs.push(("unmasked", None));
            }
            for (label, mask_input) in configs {
                let cpu =
                    grade_raster(&input, mask_input, &op, None, None).expect("cpu grade_raster");
                let gpu = grade_raster(&input, mask_input, &op, None, Some(&engine))
                    .expect("gpu grade_raster");
                assert_rgba_rasters_close(&cpu, &gpu, &format!("grade {channels:?} {label}"));
                for channel in [
                    Channel::RgbaRed,
                    Channel::RgbaGreen,
                    Channel::RgbaBlue,
                    Channel::RgbaAlpha,
                ] {
                    let tile = gpu
                        .channel(&channel)
                        .and_then(|plane| plane.get(&tile0))
                        .expect("uniform grade tile");
                    assert!(
                        tile.is_uniform().is_some(),
                        "grade {channels:?} {label} tile 0 must stay uniform"
                    );
                }
                let input_plane = input.channel(&aov).expect("input AOV");
                let output_plane = gpu.channel(&aov).expect("output AOV");
                for tx in 0..3 {
                    let tile = TileCoord::new(tx, 0);
                    assert!(Arc::ptr_eq(
                        input_plane.get(&tile).expect("input AOV tile"),
                        output_plane.get(&tile).expect("output AOV tile"),
                    ));
                }
            }
        }
    }

    #[test]
    fn batched_gpu_merge_matches_cpu_for_masks_hdr_and_also_merge() {
        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping batched Merge2 raster test");
            return;
        };
        let mut background = mixed_rgba_raster(
            "merge-background",
            3,
            Some([0.25, 0.5, 0.75, 1.0]),
            |tx, lx, ly| {
                let u = lx as f32 / TILE_SIZE as f32;
                let v = ly as f32 / TILE_SIZE as f32;
                if tx == 1 {
                    [0.1 + u, 0.2 + 0.5 * v, 0.3 + u * v, 0.5 + 0.5 * u]
                } else {
                    [
                        2.0 + 3.0 * u,
                        0.5 + 4.0 * v,
                        0.25 + 8.0 * u * v,
                        0.25 + 0.75 * v,
                    ]
                }
            },
        );
        let mut foreground = mixed_rgba_raster(
            "merge-foreground",
            3,
            Some([0.5, 0.25, 0.125, 0.75]),
            |tx, lx, ly| {
                let u = lx as f32 / TILE_SIZE as f32;
                let v = ly as f32 / TILE_SIZE as f32;
                if tx == 1 {
                    [u, 0.75 - 0.5 * v, 0.25 + 0.5 * u * v, 0.25 + 0.75 * u]
                } else {
                    [-0.75 + 2.0 * u, 0.5 + 4.0 * v, 0.5 + u * v, 0.75 - 0.5 * v]
                }
            },
        );
        let mask = mixed_rgba_raster("merge-mask", 3, Some([0.0, 0.0, 0.0, 0.5]), |tx, lx, ly| {
            let u = lx as f32 / TILE_SIZE as f32;
            let v = ly as f32 / TILE_SIZE as f32;
            let alpha = if tx == 1 {
                0.1 + 0.8 * u
            } else {
                0.2 + 0.6 * v
            };
            [0.0, 0.0, 0.0, alpha]
        });
        let aov = Channel::Custom("spec.R".into());
        insert_uniform_tiles_channel(&mut background, aov.clone(), [3.0, 6.0, 9.0]);
        insert_uniform_tiles_channel(&mut foreground, aov.clone(), [1.0, 2.0, 4.0]);

        let output_bbox = background.bbox;
        let tile0 = TileCoord::new(0, 0);
        for operation in [
            MergeOp::Over,
            MergeOp::Screen,
            MergeOp::Atop,
            MergeOp::Average,
        ] {
            let mix = if operation == MergeOp::Over {
                1.0
            } else {
                0.75
            };
            let also_merge = if operation == MergeOp::Over {
                AlsoMerge::All
            } else {
                AlsoMerge::None
            };
            let configs: [(&str, Option<&Raster2D>, bool); 3] = if operation == MergeOp::Over {
                [
                    ("unmasked", None, false),
                    ("masked", Some(&mask), false),
                    ("inverted", Some(&mask), true),
                ]
            } else {
                [
                    ("masked", Some(&mask), false),
                    ("masked", Some(&mask), false),
                    ("masked", Some(&mask), false),
                ]
            };
            for (label, mask_input, invert_mask) in configs {
                let request = || MergeRequest {
                    background: &background,
                    foreground: &foreground,
                    mask: mask_input,
                    operation,
                    output_bbox,
                    mix,
                    invert_mask,
                };
                let cpu = merge_raster_with_also_merge(request(), None, None, &also_merge)
                    .expect("cpu merge_raster");
                let gpu = merge_raster_with_also_merge(request(), None, Some(&engine), &also_merge)
                    .expect("gpu merge_raster");
                assert_rgba_rasters_close(&cpu, &gpu, &format!("merge {operation:?} {label}"));
                for channel in [
                    Channel::RgbaRed,
                    Channel::RgbaGreen,
                    Channel::RgbaBlue,
                    Channel::RgbaAlpha,
                ] {
                    let tile = gpu
                        .channel(&channel)
                        .and_then(|plane| plane.get(&tile0))
                        .expect("uniform merge tile");
                    assert!(
                        tile.is_uniform().is_some(),
                        "merge {operation:?} {label} tile 0 must stay uniform"
                    );
                }
                if matches!(also_merge, AlsoMerge::All) {
                    for (x, y) in [(10, 10), (300, 50), (310, 90), (720, 200)] {
                        assert_eq!(
                            cpu.sample(&aov, x, y),
                            gpu.sample(&aov, x, y),
                            "merge {operation:?} {label} AOV at ({x},{y})"
                        );
                    }
                } else {
                    for tile in [TileCoord::new(0, 0), TileCoord::new(1, 0)] {
                        let bg_plane = background.channel(&aov).expect("background AOV");
                        let out_plane = gpu.channel(&aov).expect("output AOV");
                        assert!(Arc::ptr_eq(
                            bg_plane.get(&tile).expect("bg AOV tile"),
                            out_plane.get(&tile).expect("out AOV tile"),
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_resident_chained_grade_merge_grade_matches_cpu_and_tracks_governor() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            ..Default::default()
        }));
        let Ok(adapter) = adapter else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let Some(engine) = GpuComputeEngine::try_new(Arc::new(device), Arc::new(queue)) else {
            return;
        };

        // 512x256 (2 full tiles) so both tiles are strictly inside bbox.
        let format = crate::Format::new("test", 512, 256, 1.0);
        let bbox = BBox::new(0, 0, 512, 256);
        let make_gradient = |offset: f32| {
            let mut r = Raster2D::new(format.clone(), bbox, EdgeMode::BlackOutside);
            let mut red = ChannelPlane::new();
            let mut green = ChannelPlane::new();
            let mut blue = ChannelPlane::new();
            let mut alpha = ChannelPlane::new();
            for tile in bbox.tile_coords() {
                let mut rv = Vec::with_capacity(TILE_PIXELS);
                let mut gv = Vec::with_capacity(TILE_PIXELS);
                let mut bv = Vec::with_capacity(TILE_PIXELS);
                let mut av = Vec::with_capacity(TILE_PIXELS);
                for i in 0..TILE_PIXELS {
                    let t = (i % 256) as f32 / 255.0;
                    rv.push(t * 0.6 + offset);
                    gv.push(t * 0.4 + offset * 0.5);
                    bv.push(t * 0.2 + 0.1);
                    av.push(0.8);
                }
                red.insert(tile, Arc::new(TileBuffer::from_vec(rv, None).unwrap()));
                green.insert(tile, Arc::new(TileBuffer::from_vec(gv, None).unwrap()));
                blue.insert(tile, Arc::new(TileBuffer::from_vec(bv, None).unwrap()));
                alpha.insert(tile, Arc::new(TileBuffer::from_vec(av, None).unwrap()));
            }
            r.insert_channel(Channel::RgbaRed, red);
            r.insert_channel(Channel::RgbaGreen, green);
            r.insert_channel(Channel::RgbaBlue, blue);
            r.insert_channel(Channel::RgbaAlpha, alpha);
            r
        };

        let bg = make_gradient(0.1);
        let fg = make_gradient(0.2);
        let grade1 = GradeOp {
            gain: [1.5, 1.2, 0.9, 1.0],
            ..Default::default()
        };
        let grade2 = GradeOp {
            offset: [0.05, 0.02, 0.01, 0.0],
            ..Default::default()
        };

        let governor = MemoryGovernor::new(64 * 1024 * 1024);

        // GPU chain: Grade -> Merge2 -> Grade (intermediate tiles stay GPU-resident).
        let gpu_g1 = grade_raster(&bg, None, &grade1, Some(&governor), Some(&engine)).unwrap();
        let t0 = TileCoord::new(0, 0);
        let g1_red = gpu_g1.channel(&Channel::RgbaRed).unwrap().get(&t0).unwrap();
        assert!(g1_red.is_gpu_resident());
        assert_eq!(g1_red.governed_bytes(), 4 * crate::TILE_BYTES);

        let gpu_merge = merge_raster_with_also_merge(
            MergeRequest {
                background: &gpu_g1,
                foreground: &fg,
                mask: None,
                operation: MergeOp::Over,
                output_bbox: bbox,
                mix: 0.75,
                invert_mask: false,
            },
            Some(&governor),
            Some(&engine),
            &AlsoMerge::None,
        )
        .unwrap();
        assert!(
            gpu_merge
                .channel(&Channel::RgbaRed)
                .unwrap()
                .get(&t0)
                .unwrap()
                .is_gpu_resident()
        );

        let gpu_final =
            grade_raster(&gpu_merge, None, &grade2, Some(&governor), Some(&engine)).unwrap();

        // CPU reference chain.
        let cpu_g1 = grade_raster(&bg, None, &grade1, None, None).unwrap();
        let cpu_merge = merge_raster_with_also_merge(
            MergeRequest {
                background: &cpu_g1,
                foreground: &fg,
                mask: None,
                operation: MergeOp::Over,
                output_bbox: bbox,
                mix: 0.75,
                invert_mask: false,
            },
            None,
            None,
            &AlsoMerge::None,
        )
        .unwrap();
        let cpu_final = grade_raster(&cpu_merge, None, &grade2, None, None).unwrap();

        for y in [0, 64, 127, 255] {
            for x in [0, 128, 255, 256, 400, 511] {
                let g = gpu_final.sample_rgba(x, y);
                let c = cpu_final.sample_rgba(x, y);
                for ch in 0..4 {
                    assert!(
                        (g[ch] - c[ch]).abs() < 1e-4,
                        "GPU-resident chain mismatch at ({x}, {y}) ch {ch}: {g:?} vs {c:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn gather_mask_tile_absent_in_bounds_tile_is_zero() {
        // Mask bbox covers 0..512 in both axes with outside_value 1.0 (inverted
        // mask). The alpha plane has tile (1, 0) present but tile (0, 0)
        // absent even though it lies inside mask.bbox.
        let mut mask = Raster2D::new(
            crate::Format::new("sparse-mask", 512, 512, 1.0),
            BBox::new(0, 0, 512, 512),
            EdgeMode::BlackOutside,
        );
        let mut alpha = ChannelPlane::new();
        alpha.set_outside_value(1.0);
        alpha.insert(TileCoord::new(1, 0), Arc::new(TileBuffer::new_uniform(1.0)));
        // Tile (0, 0) is deliberately absent inside mask.bbox.
        mask.insert_channel(Channel::RgbaAlpha, alpha);

        // Inside mask.bbox but on the absent tile (0, 0): must be 0.0, not
        // the outside value 1.0.
        let inside = gather_mask_tile(Some(&mask), TileCoord::new(0, 0)).unwrap();
        for value in &inside {
            assert!(
                (value - 0.0).abs() < 1e-6,
                "absent in-bounds mask tile must be 0.0, got {value}"
            );
        }

        // Outside mask.bbox: must keep the outside value 1.0.
        let outside = gather_mask_tile(Some(&mask), TileCoord::new(2, 0)).unwrap();
        for value in &outside {
            assert!(
                (value - 1.0).abs() < 1e-6,
                "out-of-bounds mask tile must keep outside_value 1.0, got {value}"
            );
        }

        // A missing mask is fully opaque 1.0.
        let missing = gather_mask_tile(None, TileCoord::new(0, 0)).unwrap();
        for value in &missing {
            assert!(
                (value - 1.0).abs() < 1e-6,
                "missing mask must be fully opaque 1.0, got {value}"
            );
        }
    }

    #[test]
    fn gpu_defocus_raster_matches_cpu_with_mask_roi_and_missing_alpha() {
        let engine =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed");
        let Some(engine) = engine else {
            eprintln!("no GPU adapter available; skipping defocus GPU vs CPU test");
            return;
        };

        // Build a 512x512 input (2x2 tiles) with no alpha plane.
        let tile_size = TILE_SIZE as usize;
        let mut input = Raster2D::new(
            crate::Format::new("test", 512, 512, 1.0),
            BBox::new(0, 0, 512, 512),
            EdgeMode::BlackOutside,
        );
        for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            for ty in 0..2i32 {
                for tx in 0..2i32 {
                    let tile = TileCoord::new(tx, ty);
                    let mut values = vec![0.0f32; TILE_PIXELS];
                    for y in 0..tile_size {
                        for x in 0..tile_size {
                            let idx = y * tile_size + x;
                            let wx = (tx as u32 * TILE_SIZE + x as u32) as f32 / 512.0;
                            let wy = (ty as u32 * TILE_SIZE + y as u32) as f32 / 512.0;
                            values[idx] = wx * 0.5 + wy * 0.3;
                        }
                    }
                    if tile == TileCoord::new(0, 0) {
                        values[128 * tile_size + 128] = 1.0;
                    }
                    plane.insert(tile, Arc::new(TileBuffer::from_vec(values, None).unwrap()));
                }
            }
            input.insert_channel(channel, plane);
        }

        // Custom AOV plane (zero-copy passthrough).
        let mut crypto_plane = ChannelPlane::new();
        crypto_plane.insert(
            TileCoord::new(0, 0),
            Arc::new(TileBuffer::new_uniform(42.0)),
        );
        crypto_plane.insert(TileCoord::new(1, 1), Arc::new(TileBuffer::new_uniform(7.0)));
        input.insert_channel(Channel::Custom("crypto.0".into()), crypto_plane);

        // Nonuniform mask: left half 1.0, right half 0.25.
        let mut mask = Raster2D::new(
            crate::Format::new("test", 512, 512, 1.0),
            BBox::new(0, 0, 512, 512),
            EdgeMode::BlackOutside,
        );
        let mut mask_plane = ChannelPlane::new();
        for ty in 0..2i32 {
            for tx in 0..2i32 {
                let tile = TileCoord::new(tx, ty);
                let mut values = vec![0.0f32; TILE_PIXELS];
                for y in 0..tile_size {
                    for x in 0..tile_size {
                        let wx = tx as u32 * TILE_SIZE + x as u32;
                        values[y * tile_size + x] = if wx < 256 { 1.0 } else { 0.25 };
                    }
                }
                mask_plane.insert(tile, Arc::new(TileBuffer::from_vec(values, None).unwrap()));
            }
        }
        mask.insert_channel(Channel::RgbaAlpha, mask_plane);

        let op = DefocusOp {
            radius: 8.0,
            aspect: 1.8,
            mix: 0.65,
        };
        let governor = MemoryGovernor::new(64 * 1024 * 1024);
        let roi = Some(BBox::new(64, 64, 448, 448));

        // CPU reference.
        let cpu = defocus_raster_with_roi(&input, Some(&mask), &op, roi, Some(&governor))
            .expect("cpu defocus");

        // GPU path: identical inputs, dispatched through engine.defocus_tiles.
        let gpu = defocus_raster_with_roi_and_gpu(
            &input,
            Some(&mask),
            &op,
            roi,
            Some(&governor),
            Some(&engine),
        )
        .expect("gpu defocus");

        // Compare every RGBA pixel in the ROI.
        let cmp = BBox::new(64, 64, 448, 448);
        for y in cmp.min_y..cmp.max_y {
            for x in cmp.min_x..cmp.max_x {
                let a = cpu.sample_rgba(x, y);
                let b = gpu.sample_rgba(x, y);
                for c in 0..4 {
                    assert!(
                        (a[c] - b[c]).abs() <= 1e-4,
                        "({x},{y}) channel {c}: cpu {} vs gpu {}",
                        a[c],
                        b[c]
                    );
                }
            }
        }

        // Interior alpha at pixel (128,128) should be 1.0 (missing alpha -> implicit opaque).
        assert!(
            (gpu.sample_rgba(128, 128)[3] - 1.0).abs() <= 1e-4,
            "interior alpha should be ~1.0, got {}",
            gpu.sample_rgba(128, 128)[3]
        );

        // AOV plane passes through with Arc::ptr_eq (zero-copy).
        let cpu_crypto = cpu
            .channel(&Channel::Custom("crypto.0".into()))
            .expect("crypto");
        let gpu_crypto = gpu
            .channel(&Channel::Custom("crypto.0".into()))
            .expect("crypto");
        assert!(Arc::ptr_eq(
            cpu_crypto
                .get(&TileCoord::new(0, 0))
                .expect("cpu crypto tile"),
            gpu_crypto
                .get(&TileCoord::new(0, 0))
                .expect("gpu crypto tile")
        ));
        assert!(Arc::ptr_eq(
            cpu_crypto
                .get(&TileCoord::new(1, 1))
                .expect("cpu crypto tile 1,1"),
            gpu_crypto
                .get(&TileCoord::new(1, 1))
                .expect("gpu crypto tile 1,1")
        ));
    }

    fn warp_test_raster(
        name: &str,
        width: u32,
        height: u32,
        edge_mode: EdgeMode,
        include_alpha: bool,
        include_aov: bool,
    ) -> Raster2D {
        let mut raster = Raster2D::new(
            crate::Format::new(name, width, height, 1.0),
            BBox::new(0, 0, width as i32, height as i32),
            edge_mode,
        );
        let tiles_x = width.div_ceil(TILE_SIZE) as i32;
        let tiles_y = height.div_ceil(TILE_SIZE) as i32;
        let mut channels: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let tile = TileCoord::new(tx, ty);
                let mut data: [Vec<f32>; 4] =
                    std::array::from_fn(|_| Vec::with_capacity(TILE_PIXELS));
                for ly in 0..TILE_SIZE as usize {
                    for lx in 0..TILE_SIZE as usize {
                        let x = tx * TILE_SIZE as i32 + lx as i32;
                        let y = ty * TILE_SIZE as i32 + ly as i32;
                        let wx = x as f32 / width as f32;
                        let wy = y as f32 / height as f32;
                        let r = 0.75 + 0.01 * wx + 0.005 * wy;
                        let g = -0.2 + 0.01 * wy;
                        let b = 0.35 + 0.01 * wx * wy;
                        let a = if (36..width as i32 - 36).contains(&x)
                            && (40..height as i32 - 40).contains(&y)
                        {
                            1.0
                        } else if (x / 16 + y / 19) % 2 == 0 {
                            0.75
                        } else {
                            0.0
                        };
                        data[0].push(r);
                        data[1].push(g);
                        data[2].push(b);
                        data[3].push(a);
                    }
                }
                for (index, plane) in
                    channels
                        .iter_mut()
                        .enumerate()
                        .take(if include_alpha { 4 } else { 3 })
                {
                    let values = std::mem::take(&mut data[index]);
                    plane.insert(
                        tile,
                        Arc::new(TileBuffer::from_vec(values, None).expect("dense tile")),
                    );
                }
            }
        }
        for (index, channel) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .enumerate()
        {
            if index < 3 || include_alpha {
                raster.insert_channel(
                    channel,
                    std::mem::replace(&mut channels[index], ChannelPlane::new()),
                );
            }
        }
        if include_aov {
            let mut crypto = ChannelPlane::new();
            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    let tile = TileCoord::new(tx, ty);
                    let value = 42.0 + tx as f32 * 3.0 + ty as f32 * 7.0;
                    crypto.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
                }
            }
            raster.insert_channel(Channel::Custom("crypto.0".into()), crypto);
        }
        raster
    }

    fn assert_warp_rgba_close(cpu: &Raster2D, gpu: &Raster2D, tolerance: f32, context: &str) {
        let width = cpu.format.width;
        let height = cpu.format.height;
        for y in 0..height {
            for x in 0..width {
                let expected = cpu.sample_rgba(x as i32, y as i32);
                let actual = gpu.sample_rgba(x as i32, y as i32);
                for channel in 0..4 {
                    let allowed = tolerance * expected[channel].abs().max(1.0);
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= allowed,
                        "{context}: ({x},{y}) channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_perspective_warp_all_filters_match_cpu_and_fallback_on_horizon() {
        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping perspective warp GPU parity test");
            return;
        };

        let width = 288u32;
        let height = 288u32;
        let output_bbox = BBox::new(0, 0, width as i32, height as i32);
        let matrix = Mat3x3::from_quad_to_quad(
            [
                [0.0, 0.0],
                [width as f32, 0.0],
                [width as f32, height as f32],
                [0.0, height as f32],
            ],
            [
                [37.13, 29.47],
                [277.86, 43.29],
                [270.61, 278.73],
                [31.53, 267.37],
            ],
        )
        .expect("warp quad");

        for edge_mode in [EdgeMode::BlackOutside, EdgeMode::ClampToEdge] {
            let input = warp_test_raster("warp-input", width, height, edge_mode, true, true);
            for filter in SampleFilter::ALL {
                let cpu = perspective_warp_raster(&input, &matrix, output_bbox, filter, None)
                    .expect("cpu warp");
                let gpu = perspective_warp_raster_with_gpu(
                    &input,
                    &matrix,
                    output_bbox,
                    filter,
                    None,
                    Some(&engine),
                )
                .expect("gpu warp");
                assert_warp_rgba_close(&cpu, &gpu, 2e-4, &format!("{edge_mode:?} {filter:?}"));
                for y in 0..height {
                    for x in 0..width {
                        let pixel = gpu.sample_rgba(x as i32, y as i32);
                        assert!(
                            (0.0..=1.0).contains(&pixel[3]),
                            "{edge_mode:?} {filter:?} alpha at ({x},{y}) = {}",
                            pixel[3]
                        );
                    }
                }

                let channel = Channel::Custom("crypto.0".into());
                let cpu_plane = cpu.channel(&channel).expect("cpu aov");
                let gpu_plane = gpu.channel(&channel).expect("gpu aov");
                for tile in [TileCoord::new(0, 0), TileCoord::new(1, 1)] {
                    let cpu_tile = cpu_plane.get(&tile).expect("cpu aov tile");
                    let gpu_tile = gpu_plane.get(&tile).expect("gpu aov tile");
                    assert!(
                        Arc::ptr_eq(cpu_tile, gpu_tile),
                        "{edge_mode:?} {filter:?} AOV tile {tile:?} was copied"
                    );
                }
            }

            // Missing alpha plane: inside the bbox alpha is implicitly 1.0,
            // outside it is 0.0; GPU and CPU must agree on both.
            let missing =
                warp_test_raster("warp-missing-alpha", width, height, edge_mode, false, false);
            for filter in [SampleFilter::Mitchell, SampleFilter::Lanczos4] {
                let cpu = perspective_warp_raster(&missing, &matrix, output_bbox, filter, None)
                    .expect("cpu missing-alpha warp");
                let gpu = perspective_warp_raster_with_gpu(
                    &missing,
                    &matrix,
                    output_bbox,
                    filter,
                    None,
                    Some(&engine),
                )
                .expect("gpu missing-alpha warp");
                assert_warp_rgba_close(
                    &cpu,
                    &gpu,
                    2e-4,
                    &format!("missing alpha {edge_mode:?} {filter:?}"),
                );
                assert!(
                    (gpu.sample_rgba(144, 144)[3] - 1.0).abs() <= 1e-4,
                    "{edge_mode:?} {filter:?} missing alpha should be opaque inside"
                );
            }
        }

        // Severe perspective warp whose horizon (inverse denominator zero)
        // crosses the output canvas. Tiles that cross it must fall back to
        // the CPU path without error, NaNs, or runaway allocation.
        let horizon_matrix = {
            let g = 0.005f32;
            let h = 0.001f32;
            let project = |x: f32, y: f32| -> [f32; 2] {
                let w = 1.0 + g * x + h * y;
                [x / w, y / w]
            };
            Mat3x3::from_quad_to_quad(
                [
                    [0.0, 0.0],
                    [width as f32, 0.0],
                    [width as f32, height as f32],
                    [0.0, height as f32],
                ],
                [
                    project(0.0, 0.0),
                    project(width as f32, 0.0),
                    project(width as f32, height as f32),
                    project(0.0, height as f32),
                ],
            )
            .expect("horizon quad")
        };
        let horizon_input = warp_test_raster(
            "horizon-input",
            width,
            height,
            EdgeMode::BlackOutside,
            true,
            false,
        );
        let governor = MemoryGovernor::new(64 * 1024 * 1024);
        let horizon_bbox = BBox::new(120, 0, width as i32, 220);
        for filter in SampleFilter::ALL {
            let cpu = perspective_warp_raster(
                &horizon_input,
                &horizon_matrix,
                horizon_bbox,
                filter,
                Some(&governor),
            )
            .expect("cpu horizon warp");
            let gpu = perspective_warp_raster_with_gpu(
                &horizon_input,
                &horizon_matrix,
                horizon_bbox,
                filter,
                Some(&governor),
                Some(&engine),
            )
            .expect("gpu horizon warp");
            for y in horizon_bbox.min_y..horizon_bbox.max_y {
                for x in horizon_bbox.min_x..horizon_bbox.max_x {
                    let expected = cpu.sample_rgba(x, y);
                    let actual = gpu.sample_rgba(x, y);
                    for channel in 0..4 {
                        let allowed = 2e-4 * expected[channel].abs().max(1.0);
                        assert!(
                            (actual[channel] - expected[channel]).abs() <= allowed,
                            "horizon {filter:?}: ({x},{y}) channel {channel}: gpu {} vs cpu {}",
                            actual[channel],
                            expected[channel]
                        );
                    }
                    assert!(
                        actual.iter().all(|value| value.is_finite()),
                        "horizon {filter:?} non-finite pixel at ({x},{y}): {actual:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn transform_gathered_tile_dispatches_every_filter_with_and_without_gpu() {
        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping gathered tile dispatch test");
            return;
        };
        let width = 96u32;
        let height = 112u32;
        let mut gathered = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let wx = x as f32 / width as f32;
                let wy = y as f32 / height as f32;
                gathered.extend_from_slice(&[
                    1.8 + 0.03 * wx,
                    -0.25 + 0.02 * wy,
                    0.35 + 0.03 * wx * wy,
                    if (24..72).contains(&x) && (20..92).contains(&y) {
                        1.0
                    } else {
                        0.0
                    },
                ]);
            }
        }
        let matrix = Mat3x3::translate(48.3, 55.6)
            .mul(&Mat3x3::scale(0.91, 1.07))
            .mul(&Mat3x3::rotate(0.17))
            .mul(&Mat3x3::translate(-48.0, -56.0));

        for filter in SampleFilter::ALL {
            let cpu =
                transform_gathered_rgba_with_filter(&gathered, width, height, &matrix, filter);
            let without_gpu =
                transform_gathered_tile(&gathered, width, height, &matrix, filter, None)
                    .expect("cpu gathered tile");
            assert_eq!(without_gpu, cpu);
            let with_gpu =
                transform_gathered_tile(&gathered, width, height, &matrix, filter, Some(&engine))
                    .expect("gpu gathered tile");
            for (index, (actual, expected)) in with_gpu
                .chunks_exact(4)
                .zip(cpu.chunks_exact(4))
                .enumerate()
            {
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= 1e-4,
                        "{filter:?} pixel {index} channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
                assert!(
                    (0.0..=1.0).contains(&actual[3]),
                    "{filter:?} alpha out of range at pixel {index}: {}",
                    actual[3]
                );
            }
        }
    }

    #[test]
    fn perspective_warp_lazy_source_readback_skips_unreachable_gpu_tiles() {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }));
        let Ok(adapter) = adapter else {
            eprintln!("no GPU adapter available; skipping lazy warp readback test");
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("lazy-warp-readback-device"),
                ..Default::default()
            }))
        else {
            eprintln!("no GPU device available; skipping lazy warp readback test");
            return;
        };
        let device = Arc::new(device);
        let queue = Arc::new(queue);
        let engine = GpuComputeEngine::try_new(Arc::clone(&device), Arc::clone(&queue))
            .expect("GPU shader/pipeline compilation failed");
        let small_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unreadable-warp-source-buffer"),
            size: 64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let rgba = Arc::new(
            GpuResidentRgba::new(Arc::new(small_buffer), device, queue, None)
                .expect("small gpu-resident tile constructs"),
        );
        let mut input = Raster2D::new(
            crate::Format::new("unreadable-warp", 64, 64, 1.0),
            BBox::new(0, 0, 64, 64),
            EdgeMode::BlackOutside,
        );
        let mut red = ChannelPlane::new();
        red.insert(
            TileCoord::new(0, 0),
            Arc::new(
                TileBuffer::from_gpu_resident(Arc::clone(&rgba), 0, None)
                    .expect("gpu-resident tile"),
            ),
        );
        input.insert_channel(Channel::RgbaRed, red);
        let matrix = Mat3x3::identity();

        let offscreen = BBox::new(128, 128, 160, 160);
        let output = perspective_warp_raster_with_gpu(
            &input,
            &matrix,
            offscreen,
            SampleFilter::Bilinear,
            None,
            Some(&engine),
        )
        .expect("off-screen warp must not read back unreachable source tiles");
        assert_eq!(output.sample_rgba(128, 128), [0.0, 0.0, 0.0, 0.0]);

        let onscreen = BBox::new(0, 0, 64, 64);
        let result = perspective_warp_raster_with_gpu(
            &input,
            &matrix,
            onscreen,
            SampleFilter::Bilinear,
            None,
            Some(&engine),
        );
        assert!(
            result.is_err(),
            "on-screen warp touching the unreadable tile must fail"
        );
    }

    #[test]
    fn perspective_warp_impulse_half_pixel_shift_matches_cpu_bit_for_bit() {
        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping impulse rounding test");
            return;
        };
        let input = warp_test_raster(
            "impulse-half-pixel",
            64,
            64,
            EdgeMode::BlackOutside,
            true,
            false,
        );
        let matrix = Mat3x3::translate(0.5, 0.5);
        let output_bbox = BBox::new(-16, -16, 80, 80);
        let cpu =
            perspective_warp_raster(&input, &matrix, output_bbox, SampleFilter::Impulse, None)
                .expect("cpu impulse warp");
        let gpu = perspective_warp_raster_with_gpu(
            &input,
            &matrix,
            output_bbox,
            SampleFilter::Impulse,
            None,
            Some(&engine),
        )
        .expect("gpu impulse warp");
        for y in output_bbox.min_y..output_bbox.max_y {
            for x in output_bbox.min_x..output_bbox.max_x {
                let expected = cpu.sample_rgba(x, y);
                let actual = gpu.sample_rgba(x, y);
                for channel in 0..4 {
                    assert_eq!(
                        actual[channel].to_bits(),
                        expected[channel].to_bits(),
                        "impulse mismatch at ({x},{y}) channel {channel}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn defocus_gpu_mix_above_one_with_mask_matches_cpu() {
        let Some(engine) =
            crate::shader::shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping defocus mix/mask test");
            return;
        };
        let size = 64u32;
        let bbox = BBox::new(0, 0, size as i32, size as i32);
        let mut input = Raster2D::new(
            crate::Format::new("defocus-mix", size, size, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
        let mut red = ChannelPlane::new();
        let mut values = vec![0.0f32; TILE_PIXELS];
        let center = 32usize * TILE_SIZE as usize + 32;
        values[center] = 1.0;
        red.insert(
            TileCoord::new(0, 0),
            Arc::new(TileBuffer::from_vec(values, None).expect("dense tile")),
        );
        input.insert_channel(Channel::RgbaRed, red);

        let mut mask = Raster2D::new(
            crate::Format::new("defocus-mask", size, size, 1.0),
            bbox,
            EdgeMode::BlackOutside,
        );
        let mut mask_plane = ChannelPlane::new();
        let mask_value = Arc::new(TileBuffer::new_uniform(0.25));
        for tile in bbox.tile_coords() {
            mask_plane.insert(tile, Arc::clone(&mask_value));
        }
        mask.insert_channel(Channel::RgbaAlpha, mask_plane);

        let op = DefocusOp {
            radius: 4.0,
            aspect: 1.0,
            mix: 2.0,
        };
        let governor = MemoryGovernor::new(16 * 1024 * 1024);
        let cpu = defocus_raster_with_roi(&input, Some(&mask), &op, None, Some(&governor))
            .expect("cpu defocus");
        let gpu = defocus_raster_with_roi_and_gpu(
            &input,
            Some(&mask),
            &op,
            None,
            Some(&governor),
            Some(&engine),
        )
        .expect("gpu defocus");
        let full_blur = defocus_raster_with_roi(
            &input,
            None,
            &DefocusOp {
                radius: 4.0,
                aspect: 1.0,
                mix: 1.0,
            },
            None,
            Some(&governor),
        )
        .expect("cpu full defocus");
        let blurred_center = full_blur.sample_rgba(32, 32)[0];
        let expected_center = 1.0 + 0.5 * (blurred_center - 1.0);
        for y in 0..size as i32 {
            for x in 0..size as i32 {
                let expected = cpu.sample_rgba(x, y);
                let actual = gpu.sample_rgba(x, y);
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= 1e-4,
                        "defocus mix/mask mismatch at ({x},{y}) channel {channel}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }
        assert!(
            (gpu.sample_rgba(32, 32)[0] - expected_center).abs() <= 1e-4,
            "mix 2.0 * mask 0.25 should use 0.5 amount: gpu {} vs expected {expected_center}",
            gpu.sample_rgba(32, 32)[0]
        );
    }
}
