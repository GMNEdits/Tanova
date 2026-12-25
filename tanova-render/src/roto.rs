//! Extensible Bezier shape data model and a fast antialiased scanline rasterizer
//! for the `Roto` cartridge (Milestone 29).
//!
//! The data model is forward-compatible: shapes and keyframes can be extended
//! later without changing the on-disk format. The serialized form is pure ASCII
//! with zero whitespace, braces, quotes or newlines so it round-trips through
//! `KnobValue::Text` and `.nk` TCL export losslessly.

use std::sync::Arc;

use tanova_kernel::{MemoryGovernor, NodeError};

use crate::coords::{BBox, EdgeMode, Format, TILE_PIXELS, TILE_SIZE, TileCoord};
use crate::pool::parallel_map_ordered;
use crate::tile::{ChannelPlane, TileBuffer, extract_padded_tile};

/// One control point of a Bezier shape, with incoming/outgoing tangent offsets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotoPoint {
    pub x: f32,
    pub y: f32,
    /// Incoming cubic Bezier tangent offset relative to `(x, y)`.
    pub in_dx: f32,
    pub in_dy: f32,
    /// Outgoing cubic Bezier tangent offset relative to `(x, y)`.
    pub out_dx: f32,
    pub out_dy: f32,
}

/// One animated keyframe of a shape.
#[derive(Debug, Clone, PartialEq)]
pub struct RotoKeyframe {
    pub frame: f64,
    pub points: Vec<RotoPoint>,
}

/// How a shape contributes to the accumulated matte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RotoShapeOp {
    #[default]
    Add,
    Subtract,
}

/// One closed or open Bezier shape with animated keyframes.
///
/// `animated` is `false` for freshly drawn shapes that have not been explicitly
/// keyed — such shapes keep a single static keyframe and never appear on the
/// timeline. Setting `animated = true` opts the shape into keyframe animation
/// (gold ticks, `[Del Shape Key]` button, etc.).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RotoShape {
    pub op: RotoShapeOp,
    pub closed: bool,
    pub animated: bool,
    /// Always sorted ascending by `frame` (at least 1 keyframe when non-empty).
    pub keyframes: Vec<RotoKeyframe>,
}

/// Forward-compatible document of shapes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RotoDocument {
    /// Ordered shapes in the matte.
    pub shapes: Vec<RotoShape>,
}

impl RotoShape {
    /// Evaluates the shape at `frame`.
    ///
    /// Empty keyframes -> `Vec::new()`. Single keyframe, or `frame` outside the
    /// keyframe range, clamps to the nearest keyframe. Between two keyframes
    /// with equal point counts, interpolates every point field with smoothstep;
    /// differing point counts safely hold the earlier keyframe (never panics).
    pub fn evaluate_at(&self, frame: f64) -> Vec<RotoPoint> {
        if self.keyframes.is_empty() {
            return Vec::new();
        }
        if frame <= self.keyframes[0].frame {
            return self.keyframes[0].points.clone();
        }
        let last_idx = self.keyframes.len() - 1;
        if frame >= self.keyframes[last_idx].frame {
            return self.keyframes[last_idx].points.clone();
        }
        // Find the first keyframe whose frame is strictly greater than `frame`.
        let idx = self
            .keyframes
            .iter()
            .position(|k| k.frame > frame)
            .unwrap_or(last_idx);
        let k0 = &self.keyframes[idx - 1];
        let k1 = &self.keyframes[idx];
        if k0.points.len() != k1.points.len() || (k1.frame - k0.frame).abs() <= 1e-9 {
            return k0.points.clone();
        }
        let t = ((frame - k0.frame) / (k1.frame - k0.frame)).clamp(0.0, 1.0);
        let s = t * t * (3.0 - 2.0 * t); // smoothstep
        k0.points
            .iter()
            .zip(k1.points.iter())
            .map(|(p0, p1)| RotoPoint {
                x: p0.x + (p1.x - p0.x) * s as f32,
                y: p0.y + (p1.y - p0.y) * s as f32,
                in_dx: p0.in_dx + (p1.in_dx - p0.in_dx) * s as f32,
                in_dy: p0.in_dy + (p1.in_dy - p0.in_dy) * s as f32,
                out_dx: p0.out_dx + (p1.out_dx - p0.out_dx) * s as f32,
                out_dy: p0.out_dy + (p1.out_dy - p0.out_dy) * s as f32,
            })
            .collect()
    }

    /// Replaces the key within `1e-4` of `frame`, otherwise inserts sorted
    /// ascending. Keeps at least one keyframe when non-empty. Marks the shape
    /// as `animated`.
    pub fn set_key(&mut self, frame: f64, points: Vec<RotoPoint>) {
        self.animated = true;
        let idx = self
            .keyframes
            .iter()
            .position(|k| (k.frame - frame).abs() <= 1e-4);
        match idx {
            Some(i) => self.keyframes[i] = RotoKeyframe { frame, points },
            None => {
                self.keyframes.push(RotoKeyframe { frame, points });
                self.keyframes.sort_by(|a, b| {
                    a.frame
                        .partial_cmp(&b.frame)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }
    }

    /// Edits points at `frame`. If `!animated`, modifies `keyframes[0]` in place
    /// without setting `animated` (static shapes stay static). If `animated`,
    /// delegates to `set_key` (auto-keying at `frame`).
    pub fn edit_points(&mut self, frame: f64, points: Vec<RotoPoint>) {
        if self.animated {
            self.set_key(frame, points);
        } else if let Some(kf) = self.keyframes.first_mut() {
            kf.points = points;
        } else if !points.is_empty() {
            self.keyframes.push(RotoKeyframe { frame, points });
        }
    }

    /// Removes the key at `frame`. Returns `true` if a key was removed.
    ///
    /// If no key exists at `frame`: returns `false`.
    /// If removing empties the keyframes list: sets `self.animated = false`.
    /// If removing leaves exactly 1 keyframe: sets `self.animated = false`
    /// (static shapes stay static — they never appear on the timeline).
    /// Otherwise keeps `self.animated = true`.
    pub fn remove_key(&mut self, frame: f64) -> bool {
        let idx = self
            .keyframes
            .iter()
            .position(|k| (k.frame - frame).abs() <= 1e-4);
        match idx {
            Some(i) => {
                self.keyframes.remove(i);
                if self.keyframes.len() <= 1 {
                    self.animated = false;
                }
                true
            }
            None => false,
        }
    }

    /// `true` when a key exists within `1e-4` of `frame`.
    /// Returns `false` when `!self.animated` (static shapes have no keys).
    pub fn has_key_at(&self, frame: f64) -> bool {
        if !self.animated {
            return false;
        }
        self.keyframes
            .iter()
            .any(|k| (k.frame - frame).abs() <= 1e-4)
    }

    /// Sorted, deduplicated rounded frame numbers across this shape.
    /// Returns `Vec::new()` when `!self.animated` (static shapes never appear
    /// on the timeline).
    pub fn keyframe_times(&self) -> Vec<i64> {
        if !self.animated {
            return Vec::new();
        }
        let mut times: Vec<i64> = self
            .keyframes
            .iter()
            .map(|k| k.frame.round() as i64)
            .collect();
        times.sort_unstable();
        times.dedup();
        times
    }

    /// Shifts every keyframe matching `selected_frames` by `delta_frames`,
    /// rounding each moved frame to a whole frame.
    ///
    /// Returns `false` when the shape is not animated, `selected_frames` is
    /// empty, `delta_frames` is non-finite or near zero, or no key matched.
    /// Moved keys take precedence over stationary keys at the destination
    /// frame, and duplicates are removed.
    pub fn move_keys_by_frame(&mut self, selected_frames: &[f64], delta_frames: f64) -> bool {
        if !self.animated
            || selected_frames.is_empty()
            || !delta_frames.is_finite()
            || delta_frames.abs() < 1e-6
        {
            return false;
        }
        let keyframes = std::mem::take(&mut self.keyframes);
        let (retimed, changed) = retime_roto_keys(keyframes, selected_frames, |frame| {
            (frame + delta_frames).round()
        });
        self.keyframes = retimed;
        changed
    }

    /// Scales every keyframe matching `selected_frames` around `pivot_frame`
    /// by `scale`, rounding each retimed frame to a whole frame.
    ///
    /// Returns `false` when the shape is not animated, `selected_frames` is
    /// empty, `pivot_frame` or `scale` is non-finite, `scale <= 0.0`, or no
    /// key matched. Scaled keys take precedence over stationary keys at the
    /// destination frame, and duplicates are removed.
    pub fn scale_keys_around(
        &mut self,
        selected_frames: &[f64],
        pivot_frame: f64,
        scale: f64,
    ) -> bool {
        if !self.animated
            || selected_frames.is_empty()
            || !pivot_frame.is_finite()
            || !scale.is_finite()
            || scale <= 0.0
            || (scale - 1.0).abs() < 1e-6
        {
            return false;
        }
        let keyframes = std::mem::take(&mut self.keyframes);
        let (retimed, changed) = retime_roto_keys(keyframes, selected_frames, |frame| {
            (pivot_frame + (frame - pivot_frame) * scale).round()
        });
        self.keyframes = retimed;
        changed
    }

    /// Moves keyframes at the exact given indices by `delta_frames` frames,
    /// returning the exact actual destination frames stored in `self.keyframes`.
    /// Unlike `move_keys_by_frame`, this matches by index rather than frame
    /// tolerance, so unselected stationary keys are never affected.
    ///
    /// Returns `false` when the shape is not animated, `indices` is empty,
    /// `delta_frames` is non-finite or near zero, or no key matched.
    fn retime_key_indices(&mut self, indices: &[usize], remap: impl Fn(f64) -> f64) -> Vec<f64> {
        let selected_set: std::collections::BTreeSet<usize> = indices.iter().copied().collect();
        let mut moved: Vec<RotoKeyframe> = Vec::new();
        let mut stationary: Vec<RotoKeyframe> = Vec::new();
        for (idx, mut key) in self.keyframes.drain(..).enumerate() {
            if selected_set.contains(&idx) && key.frame.is_finite() {
                key.frame = remap(key.frame).round();
                moved.push(key);
            } else {
                stationary.push(key);
            }
        }
        if moved.is_empty() {
            self.keyframes = stationary;
            return Vec::new();
        }
        // Sort and deduplicate only among moved keys collapsing onto the same destination.
        moved.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        moved.dedup_by(|a, b| (a.frame - b.frame).abs() <= 1e-6);

        // Selected keys win collisions regardless of direction; unrelated close
        // stationary keys outside the touched destination frames stay untouched.
        stationary.retain(|key| {
            !moved
                .iter()
                .any(|moved_key| (key.frame - moved_key.frame).abs() <= 1e-6)
        });

        let destinations: Vec<f64> = moved.iter().map(|key| key.frame).collect();
        let mut merged = stationary;
        merged.extend(moved);
        merged.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        self.keyframes = merged;
        destinations
    }

    pub fn move_key_indices_by_frame(&mut self, indices: &[usize], delta_frames: f64) -> Vec<f64> {
        if !self.animated
            || indices.is_empty()
            || !delta_frames.is_finite()
            || delta_frames.abs() < 1e-6
        {
            return Vec::new();
        }
        self.retime_key_indices(indices, |frame| frame + delta_frames)
    }

    /// Scales keyframes at the exact given indices around `pivot_frame` by `scale`,
    /// returning the exact actual destination frames stored in `self.keyframes`.
    /// Unlike `scale_keys_around`, this matches by index rather than frame
    /// tolerance, so unselected stationary keys are never affected.
    ///
    /// Returns an empty vector when the shape is not animated, `indices` is empty,
    /// `pivot_frame` or `scale` is non-finite, `scale <= 0.0`,
    /// `(scale - 1.0).abs() < 1e-6`, or no key matched.
    pub fn scale_key_indices_around(
        &mut self,
        indices: &[usize],
        pivot_frame: f64,
        scale: f64,
    ) -> Vec<f64> {
        if !self.animated
            || indices.is_empty()
            || !pivot_frame.is_finite()
            || !scale.is_finite()
            || scale <= 0.0
            || (scale - 1.0).abs() < 1e-6
        {
            return Vec::new();
        }
        self.retime_key_indices(indices, |frame| pivot_frame + (frame - pivot_frame) * scale)
    }

    /// Removes every keyframe matching `selected_frames`, keeping at least one
    /// keyframe so the shape geometry is never deleted.
    ///
    /// Returns `true` when at least one selected keyframe matched. When any
    /// keyframe survives, the shape stays `animated = true` so the remaining
    /// key stays visible in the timeline and Dope Sheet. When every remaining
    /// keyframe was selected, one keyframe is preserved for geometry and
    /// `animated` is cleared back to a static shape.
    /// Removes keyframes strictly by source index (no frame-tolerance
    /// coalescing), keeping at least one keyframe so shape geometry is never
    /// deleted.
    pub fn remove_key_indices(&mut self, selected_indices: &[usize]) -> bool {
        if selected_indices.is_empty() || self.keyframes.is_empty() {
            return false;
        }
        let valid_selected: std::collections::BTreeSet<usize> = selected_indices
            .iter()
            .copied()
            .filter(|&index| index < self.keyframes.len())
            .collect();
        if valid_selected.is_empty() {
            return false;
        }
        if valid_selected.len() >= self.keyframes.len() {
            if self.keyframes.len() > 1 {
                self.keyframes.truncate(1);
            }
            self.animated = false;
        } else {
            let mut idx = 0usize;
            self.keyframes.retain(|_| {
                let keep = !valid_selected.contains(&idx);
                idx += 1;
                keep
            });
            self.animated = true;
        }
        true
    }

    pub fn remove_keys_by_frame(&mut self, selected_frames: &[f64]) -> bool {
        if selected_frames.is_empty() || self.keyframes.is_empty() {
            return false;
        }
        let indices: Vec<usize> = self
            .keyframes
            .iter()
            .enumerate()
            .filter_map(|(idx, key)| frame_is_selected(key.frame, selected_frames).then_some(idx))
            .collect();
        self.remove_key_indices(&indices)
    }
}

/// `true` when `frame` sits within `1e-4` of any finite selected frame.
fn frame_is_selected(frame: f64, selected_frames: &[f64]) -> bool {
    selected_frames
        .iter()
        .any(|selected| selected.is_finite() && (frame - selected).abs() <= 1e-4)
}

/// Applies `retime` to selected keyframes, giving moved keys precedence over
/// stationary keys that collide at the destination frame.
fn retime_roto_keys(
    keyframes: Vec<RotoKeyframe>,
    selected_frames: &[f64],
    retime: impl Fn(f64) -> f64,
) -> (Vec<RotoKeyframe>, bool) {
    if !keyframes
        .iter()
        .any(|key| frame_is_selected(key.frame, selected_frames))
    {
        return (keyframes, false);
    }
    let mut moved: Vec<RotoKeyframe> = Vec::new();
    let mut stationary: Vec<RotoKeyframe> = Vec::new();
    for mut key in keyframes {
        if frame_is_selected(key.frame, selected_frames) {
            key.frame = retime(key.frame);
            if !moved
                .iter()
                .any(|existing| (existing.frame - key.frame).abs() <= 1e-4)
            {
                moved.push(key);
            }
        } else {
            stationary.push(key);
        }
    }
    stationary.retain(|key| {
        !moved
            .iter()
            .any(|moved_key| (moved_key.frame - key.frame).abs() <= 1e-4)
    });
    moved.extend(stationary);
    moved.sort_by(|a, b| {
        a.frame
            .partial_cmp(&b.frame)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    (moved, true)
}

impl RotoDocument {
    /// Sorted, deduplicated rounded frame numbers across all shapes for timeline
    /// tick display.
    pub fn keyframe_times(&self) -> Vec<i64> {
        let mut times: Vec<i64> = self
            .shapes
            .iter()
            .flat_map(|shape| shape.keyframe_times())
            .collect();
        times.sort_unstable();
        times.dedup();
        times
    }

    /// `true` when at least one shape is animated and holds keyframes.
    pub fn has_animated_shapes(&self) -> bool {
        self.shapes
            .iter()
            .any(|shape| shape.animated && !shape.keyframes.is_empty())
    }
}

/// Formats an `f32` for the zero-whitespace TCL encoding. Non-finite values are
/// sanitized to `0.0`. The output never contains whitespace, braces, or quotes.
fn format_float(value: f32) -> String {
    if !value.is_finite() {
        "0.0".to_string()
    } else {
        // `to_string` on f32 produces the shortest round-trippable repr with no
        // whitespace (e.g. `10`, `-5`, `1e-05`), safe inside TCL knob text.
        value.to_string()
    }
}

/// Parses a float from the encoding, defaulting to `0.0` on any failure.
fn parse_float(s: &str) -> f32 {
    s.parse::<f32>().unwrap_or(0.0).clamp(-1e6, 1e6)
}

impl RotoDocument {
    /// Encodes the document to a pure-ASCII string with zero whitespace, zero
    /// `{`/`}`/`"` and zero newlines, safe inside `KnobValue::Text`.
    ///
    /// Format:
    ///   empty -> `""`
    ///   non-empty -> `v1|<shape>|<shape>|...`
    ///   documents with subtraction use `v2` and shape prefixes `s+` / `s-`.
    ///   `<shape>` -> `s:<closed 0|1>a:<keyframe>/<keyframe>/...` (animated shapes)
    ///   `<shape>` -> `s:<closed 0|1>:<keyframe>` (static shapes with 1 keyframe)
    ///   `<keyframe>` -> `<frame>@<point>;<point>;...`
    ///   `<point>` -> `x,y,in_dx,in_dy,out_dx,out_dy`
    pub fn encode(&self) -> String {
        if self.shapes.is_empty() {
            return String::new();
        }
        let explicit_ops = self
            .shapes
            .iter()
            .any(|shape| shape.op == RotoShapeOp::Subtract);
        let mut out = String::from(if explicit_ops { "v2" } else { "v1" });
        for shape in &self.shapes {
            out.push('|');
            out.push('s');
            if explicit_ops {
                out.push(match shape.op {
                    RotoShapeOp::Add => '+',
                    RotoShapeOp::Subtract => '-',
                });
            }
            out.push(':');
            out.push(if shape.closed { '1' } else { '0' });
            // Emit the `a` flag when the shape is animated or has >= 2 keyframes.
            // Always emit the keyframes section when there is at least 1 keyframe
            // so static shapes with a single keyframe round-trip their geometry.
            if shape.animated || shape.keyframes.len() >= 2 {
                out.push('a');
            }
            out.push(':');
            if !shape.keyframes.is_empty() {
                for (ki, keyframe) in shape.keyframes.iter().enumerate() {
                    if ki > 0 {
                        out.push('/');
                    }
                    out.push_str(&keyframe.frame.to_string());
                    out.push('@');
                    for (pi, point) in keyframe.points.iter().enumerate() {
                        if pi > 0 {
                            out.push(';');
                        }
                        out.push_str(&format_float(point.x));
                        out.push(',');
                        out.push_str(&format_float(point.y));
                        out.push(',');
                        out.push_str(&format_float(point.in_dx));
                        out.push(',');
                        out.push_str(&format_float(point.in_dy));
                        out.push(',');
                        out.push_str(&format_float(point.out_dx));
                        out.push(',');
                        out.push_str(&format_float(point.out_dy));
                    }
                }
            }
        }
        out
    }

    /// Decodes a document from the encoding. Returns `RotoDocument::default()`
    /// on empty or malformed input without panicking; non-finite floats are
    /// sanitized to `0.0`.
    pub fn decode(input: &str) -> Self {
        let input = input.trim();
        let (body, explicit_ops) = if let Some(body) = input.strip_prefix("v1") {
            (body, false)
        } else if let Some(body) = input.strip_prefix("v2|") {
            (body, true)
        } else {
            return Self::default();
        };
        let mut shapes = Vec::new();
        for shape_part in body.split('|') {
            if shape_part.is_empty() {
                continue;
            }
            let mut chars = shape_part.chars();
            let closed_marker = chars.next();
            let op = if explicit_ops {
                match chars.next() {
                    Some('+') => RotoShapeOp::Add,
                    Some('-') => RotoShapeOp::Subtract,
                    _ => continue,
                }
            } else {
                RotoShapeOp::Add
            };
            let colon1 = chars.next();
            let closed_flag = chars.next();
            let animated_flag = chars.next();
            if closed_marker != Some('s') || colon1 != Some(':') {
                continue;
            }
            let (closed, animated, rest) = match animated_flag {
                Some('a') => {
                    // Animated shape: `a:` followed by keyframes section.
                    let colon2 = chars.next();
                    if colon2 != Some(':') {
                        continue;
                    }
                    (closed_flag == Some('1'), true, chars.collect::<String>())
                }
                Some(':') => {
                    // Static shape: still parse keyframes section for the
                    // single static keyframe's geometry, but animated = false
                    // so it never appears on the timeline.
                    (closed_flag == Some('1'), false, chars.collect::<String>())
                }
                _ => continue,
            };
            let mut keyframes = Vec::new();
            for kf_part in rest.split('/') {
                if kf_part.is_empty() {
                    continue;
                }
                let at_pos = match kf_part.find('@') {
                    Some(p) => p,
                    None => continue,
                };
                let frame_str = &kf_part[..at_pos];
                let points_str = &kf_part[at_pos + 1..];
                let frame = frame_str.parse::<f64>().unwrap_or(0.0);
                let mut points = Vec::new();
                for point_str in points_str.split(';') {
                    if point_str.is_empty() {
                        continue;
                    }
                    let nums: Vec<&str> = point_str.split(',').collect();
                    if nums.len() != 6 {
                        continue;
                    }
                    points.push(RotoPoint {
                        x: parse_float(nums[0]),
                        y: parse_float(nums[1]),
                        in_dx: parse_float(nums[2]),
                        in_dy: parse_float(nums[3]),
                        out_dx: parse_float(nums[4]),
                        out_dy: parse_float(nums[5]),
                    });
                }
                if !points.is_empty() {
                    keyframes.push(RotoKeyframe { frame, points });
                }
            }
            if !keyframes.is_empty() || rest.is_empty() {
                keyframes.sort_by(|a, b| {
                    a.frame
                        .partial_cmp(&b.frame)
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                shapes.push(RotoShape {
                    op,
                    closed,
                    animated,
                    keyframes,
                });
            }
        }
        Self { shapes }
    }
}

/// Cubic Bezier evaluation at `t` in `[0, 1]`.
fn cubic_bezier(
    p0: (f32, f32),
    c0: (f32, f32),
    c1: (f32, f32),
    p1: (f32, f32),
    t: f32,
) -> (f32, f32) {
    let omt = 1.0 - t;
    let omt2 = omt * omt;
    let omt3 = omt2 * omt;
    let t2 = t * t;
    let t3 = t2 * t;
    let x = omt3 * p0.0 + 3.0 * omt2 * t * c0.0 + 3.0 * omt * t2 * c1.0 + t3 * p1.0;
    let y = omt3 * p0.1 + 3.0 * omt2 * t * c0.1 + 3.0 * omt * t2 * c1.1 + t3 * p1.1;
    (x, y)
}

/// Flatten a shape's cubic Bezier edges into line segments.
///
/// Emits strictly `points.len() - 1` spans when `!closed`, and `points.len()`
/// spans (including `last -> 0`) when `closed`. Each span is either a single
/// straight line segment (when both tangents are near zero) or 32 uniform
/// cubic Bezier subdivisions.
pub fn flatten_roto_shape(points: &[RotoPoint], closed: bool) -> Vec<[[f32; 2]; 2]> {
    let mut segments = Vec::new();
    let n = points.len();
    if n == 0 {
        return segments;
    }
    let span_count = if closed { n } else { n - 1 };
    if span_count == 0 {
        return segments;
    }
    for i in 0..span_count {
        let p0 = points[i];
        let p1 = if closed && i == n - 1 {
            points[0]
        } else {
            points[i + 1]
        };
        let c0 = (p0.x + p0.out_dx, p0.y + p0.out_dy);
        let c1 = (p1.x + p1.in_dx, p1.y + p1.in_dy);
        let tangents_near_zero = p0.out_dx.abs() < 1e-4
            && p0.out_dy.abs() < 1e-4
            && p1.in_dx.abs() < 1e-4
            && p1.in_dy.abs() < 1e-4;
        if tangents_near_zero {
            segments.push([[p0.x, p0.y], [p1.x, p1.y]]);
        } else {
            let mut prev = [p0.x, p0.y];
            for step in 1..=32 {
                let t = step as f32 / 32.0;
                let pt = cubic_bezier((p0.x, p0.y), c0, c1, (p1.x, p1.y), t);
                segments.push([[prev[0], prev[1]], [pt.0, pt.1]]);
                prev = [pt.0, pt.1];
            }
        }
    }
    segments
}

/// Fast scanline edge record for analytical coverage.
#[derive(Clone, Copy, Debug)]
struct ScanEdge {
    y_min: f32,
    y_max: f32,
    x0: f32,
    y0: f32,
    inv_slope: f32,
}

/// Render parameters for the roto matte rasterizer.
pub struct RotoRenderParams {
    pub format: Format,
    pub bbox: BBox,
    pub frame: f64,
    pub proxy_scale: f32,
    pub feather: f32,
    pub opacity: f32,
    pub invert: bool,
}

/// Hard world-space limit for standalone `Roto` bounds.
///
/// Protects the rasterizer from corrupt or extreme control points: without a
/// cap a shape authored at a huge coordinate would make the data window (and
/// the downstream merge) unbounded.
pub const ROTO_WORLD_LIMIT: i32 = 16384;

/// Clamps a data window to [`ROTO_WORLD_LIMIT`] on every side.
pub fn clamp_roto_bounds(bbox: BBox) -> BBox {
    BBox::new(
        bbox.min_x.max(-ROTO_WORLD_LIMIT),
        bbox.min_y.max(-ROTO_WORLD_LIMIT),
        bbox.max_x.min(ROTO_WORLD_LIMIT),
        bbox.max_y.min(ROTO_WORLD_LIMIT),
    )
}

/// World-space pixel bounds covered by every fillable closed shape.
///
/// Only closed shapes with at least three points contribute a matte, so only
/// those are measured (`rasterize_roto_frames` ignores everything else). The
/// bounds include tangent extents (the Bezier curve stays inside the hull of
/// its control points), feather padding and antialiasing padding, and are
/// scaled by `proxy_scale`.
///
/// Returns `None` when no closed shape can contribute.
pub fn roto_shapes_bounds(
    doc: &RotoDocument,
    frames: &[f64],
    proxy_scale: f32,
    feather: f32,
) -> Option<BBox> {
    let scale = proxy_scale.max(1e-6);
    let pad = (feather.clamp(0.0, 64.0) * scale).ceil() + 2.0;
    let limit = ROTO_WORLD_LIMIT as f32;
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for shape in doc.shapes.iter().filter(|shape| shape.closed) {
        for &frame in frames {
            let points = shape.evaluate_at(frame);
            if points.len() < 3 {
                continue;
            }
            for point in &points {
                if !point.x.is_finite() || !point.y.is_finite() {
                    continue;
                }
                let tangent = (point.in_dx.abs().max(point.in_dy.abs()))
                    .max(point.out_dx.abs().max(point.out_dy.abs()));
                let tangent = if tangent.is_finite() {
                    (tangent * scale).min(limit)
                } else {
                    0.0
                };
                let x = (point.x * scale).clamp(-limit, limit);
                let y = (point.y * scale).clamp(-limit, limit);
                min_x = min_x.min(x - tangent);
                min_y = min_y.min(y - tangent);
                max_x = max_x.max(x + tangent);
                max_y = max_y.max(y + tangent);
            }
        }
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    Some(clamp_roto_bounds(BBox::new(
        (min_x - pad).floor() as i32,
        (min_y - pad).floor() as i32,
        (max_x + pad).ceil() as i32,
        (max_y + pad).ceil() as i32,
    )))
}

/// Rasterizes the `RotoDocument` into an antialiased alpha matte `ChannelPlane`.
///
/// 3-step pipeline:
///   1. Raw unfeathered analytical matte `[0.0..=1.0]` via 8× sub-scanline
///      even-odd coverage.
///   2. Optional 2-pass separable 1D Gaussian feather (when `scaled_feather >
///      0.1`) using `extract_padded_tile` for seam-free tile-border
///      feathering, parallelized across tiles via `parallel_map_ordered`.
///   3. Invert & opacity applied strictly AFTER feathering.
///
/// Exterior tiles (outside `active_bbox`) emit uniform tiles at zero governor
/// bytes. Uniform interior tiles are collapsed to `TileBuffer::new_uniform`.
pub fn rasterize_roto_matte(
    doc: &RotoDocument,
    params: &RotoRenderParams,
    governor: Option<&MemoryGovernor>,
) -> Result<ChannelPlane, NodeError> {
    rasterize_roto_frames(doc, params, &[params.frame], governor)
}

/// Averages raw matte coverage over the shutter, then applies the node's finish settings.
pub fn rasterize_roto_matte_motion_blur(
    doc: &RotoDocument,
    params: &RotoRenderParams,
    motion_blur: bool,
    shutter: f32,
    shutter_samples: u32,
    governor: Option<&MemoryGovernor>,
) -> Result<ChannelPlane, NodeError> {
    if !motion_blur
        || !shutter.is_finite()
        || shutter <= 1e-4
        || shutter_samples <= 1
        || !doc
            .shapes
            .iter()
            .any(|shape| shape.closed && shape.keyframes.len() >= 2)
    {
        return rasterize_roto_matte(doc, params, governor);
    }
    let n = shutter_samples.clamp(2, 16) as usize;
    let mut frames = [params.frame; 16];
    for (i, frame) in frames[..n].iter_mut().enumerate() {
        *frame += f64::from(shutter) * (i as f64 / (n - 1) as f64 - 0.5);
    }
    rasterize_roto_frames(doc, params, &frames[..n], governor)
}

fn rasterize_roto_frames(
    doc: &RotoDocument,
    params: &RotoRenderParams,
    frames: &[f64],
    governor: Option<&MemoryGovernor>,
) -> Result<ChannelPlane, NodeError> {
    let scale = params.proxy_scale.max(1e-6);
    let opacity = params.opacity.clamp(0.0, 1.0);
    let scaled_feather = params.feather.clamp(0.0, 64.0) * scale;
    let explicit_ops = doc
        .shapes
        .iter()
        .any(|shape| shape.op == RotoShapeOp::Subtract);
    let mut segments = Vec::with_capacity(frames.len());
    for &frame in frames {
        let mut groups = Vec::new();
        let mut parity = Vec::new();
        for shape in doc.shapes.iter().filter(|shape| shape.closed) {
            let mut points = shape.evaluate_at(frame);
            if points.len() < 3 {
                continue;
            }
            for point in &mut points {
                point.x *= scale;
                point.y *= scale;
                point.in_dx *= scale;
                point.in_dy *= scale;
                point.out_dx *= scale;
                point.out_dy *= scale;
            }
            let flattened = flatten_roto_shape(&points, true);
            if explicit_ops {
                groups.push((shape.op, flattened));
            } else {
                parity.extend(flattened);
            }
        }
        if !explicit_ops {
            groups.push((RotoShapeOp::Add, parity));
        }
        segments.push(groups);
    }

    if segments
        .iter()
        .flatten()
        .all(|(_, segments)| segments.is_empty())
    {
        let value = if params.invert { opacity } else { 0.0 };
        let mut plane = ChannelPlane::new();
        for tile in params.bbox.tile_coords() {
            plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
        }
        return Ok(plane);
    }

    // Compute raw_bbox from flattened polyline points (padded by 2).
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for [a, b] in segments.iter().flatten().flat_map(|(_, segments)| segments) {
        min_x = min_x.min(a[0]).min(b[0]);
        min_y = min_y.min(a[1]).min(b[1]);
        max_x = max_x.max(a[0]).max(b[0]);
        max_y = max_y.max(a[1]).max(b[1]);
    }
    let raw_bbox = BBox::new(
        min_x.floor() as i32 - 2,
        min_y.floor() as i32 - 2,
        max_x.ceil() as i32 + 2,
        max_y.ceil() as i32 + 2,
    );

    // Compute feather sigma and radius when scaled_feather > 0.1.
    // Matches Blur's exact formula: sigma = size/3.0, radius = size.ceil().
    let feather_on = scaled_feather > 0.1;
    let (sigma, feather_radius) = if feather_on {
        let sigma = (scaled_feather / 3.0).max(1e-5);
        let radius = scaled_feather.ceil() as usize;
        (sigma, radius)
    } else {
        (0.0, 0)
    };

    // active_bbox expanded by feather_radius + 2 on all 4 sides.
    let feather_pad = feather_radius as i32 + 2;
    let active_bbox = BBox::new(
        min_x.floor() as i32 - feather_pad,
        min_y.floor() as i32 - feather_pad,
        max_x.ceil() as i32 + feather_pad,
        max_y.ceil() as i32 + feather_pad,
    );

    let frame_edges: Vec<Vec<_>> = segments
        .into_iter()
        .map(|groups| {
            groups
                .into_iter()
                .map(|(op, segments)| {
                    let edges: Vec<_> = segments
                        .into_iter()
                        .filter_map(|[a, b]| {
                            let y0 = a[1];
                            let y1 = b[1];
                            if (y1 - y0).abs() <= 1e-7 {
                                return None;
                            }
                            Some(ScanEdge {
                                y_min: y0.min(y1),
                                y_max: y0.max(y1),
                                x0: a[0],
                                y0,
                                inv_slope: (a[0] - b[0]) / (y0 - y1),
                            })
                        })
                        .collect();
                    (op, edges)
                })
                .collect()
        })
        .collect();

    const SUBSAMPLES: usize = 8;

    // Rasterize one tile of raw analytical coverage [0..=1] into tile_cov.
    fn rasterize_tile_cov(tile_bbox: BBox, edges: &[ScanEdge], tile_cov: &mut [f32]) {
        let mut row_cov = vec![0.0f32; TILE_SIZE as usize];
        let mut row_edges: Vec<&ScanEdge> = Vec::new();
        let mut xs = Vec::new();
        for ly in 0..TILE_SIZE as i32 {
            let wy = tile_bbox.min_y + ly;
            let wy_f = wy as f32;
            row_edges.clear();
            row_edges.extend(
                edges
                    .iter()
                    .filter(|e| e.y_max >= wy_f && e.y_min < wy_f + 1.0),
            );
            for v in row_cov.iter_mut() {
                *v = 0.0;
            }
            for s in 0..SUBSAMPLES {
                let sy = wy_f + (s as f32 + 0.5) / SUBSAMPLES as f32;
                let weight = 1.0 / SUBSAMPLES as f32;
                xs.clear();
                for edge in &row_edges {
                    if edge.y_min <= sy && sy < edge.y_max {
                        xs.push(edge.x0 + (sy - edge.y0) * edge.inv_slope);
                    }
                }
                xs.sort_by(|a, b| a.total_cmp(b));
                for pair in xs.chunks(2) {
                    if pair.len() < 2 {
                        break;
                    }
                    let xl = pair[0].max(tile_bbox.min_x as f32);
                    let xr = pair[1].min(tile_bbox.max_x as f32);
                    if xl >= xr {
                        continue;
                    }
                    let pl = (xl.floor() as i32) - tile_bbox.min_x;
                    let pr = (xr.floor() as i32) - tile_bbox.min_x;
                    if pl == pr {
                        if pl >= 0 && (pl as usize) < TILE_SIZE as usize {
                            row_cov[pl as usize] += (xr - xl) * weight;
                        }
                    } else {
                        if pl >= 0 && (pl as usize) < TILE_SIZE as usize {
                            row_cov[pl as usize] +=
                                ((tile_bbox.min_x + pl + 1) as f32 - xl) * weight;
                        }
                        for px in (pl + 1).max(0)..pr.min(TILE_SIZE as i32) {
                            row_cov[px as usize] += weight;
                        }
                        if pr >= 0
                            && (pr as usize) < TILE_SIZE as usize
                            && xr > (tile_bbox.min_x + pr) as f32
                        {
                            row_cov[pr as usize] += (xr - (tile_bbox.min_x + pr) as f32) * weight;
                        }
                    }
                }
            }
            for v in row_cov.iter_mut() {
                *v = v.clamp(0.0, 1.0);
            }
            let row_start = (ly as usize) * TILE_SIZE as usize;
            tile_cov[row_start..row_start + TILE_SIZE as usize].copy_from_slice(&row_cov);
        }
    }

    // ---- Step 1: Raw unfeathered analytical matte [0..=1] ----
    let mut raw_plane = ChannelPlane::new();
    for tile in params.bbox.tile_coords() {
        let tile_bbox = tile.to_bbox();
        let overlap = tile_bbox.intersection(&raw_bbox);
        if overlap.is_empty() {
            raw_plane.insert(tile, Arc::new(TileBuffer::new_uniform(0.0)));
            continue;
        }
        let mut coverage = vec![0.0; TILE_PIXELS];
        if let [groups] = frame_edges.as_slice()
            && let [(RotoShapeOp::Add, edges)] = groups.as_slice()
        {
            rasterize_tile_cov(tile_bbox, edges, &mut coverage);
        } else {
            let mut sample = vec![0.0_f32; TILE_PIXELS];
            let mut shape_cov = vec![0.0; TILE_PIXELS];
            for groups in &frame_edges {
                sample.fill(0.0);
                for (op, edges) in groups {
                    if edges.is_empty() {
                        continue;
                    }
                    rasterize_tile_cov(tile_bbox, edges, &mut shape_cov);
                    for (value, &shape_value) in sample.iter_mut().zip(&shape_cov) {
                        match op {
                            RotoShapeOp::Add => *value = value.max(shape_value),
                            RotoShapeOp::Subtract => *value *= 1.0 - shape_value,
                        }
                    }
                }
                for (sum, &value) in coverage.iter_mut().zip(&sample) {
                    *sum += value;
                }
            }
            let inv_samples = (frame_edges.len() as f32).recip();
            for value in &mut coverage {
                *value *= inv_samples;
            }
        }
        let first = coverage[0];
        let buffer = if coverage.iter().all(|value| (*value - first).abs() <= 1e-6) {
            TileBuffer::new_uniform(first)
        } else {
            TileBuffer::from_vec(coverage, governor)?
        };
        raw_plane.insert(tile, Arc::new(buffer));
    }

    // ---- Step 2 & 3: Feather (when on) then invert + opacity ----
    if feather_on {
        // Precompute normalized 1D Gaussian weights of length 2*radius + 1.
        let mut weights = vec![0.0f32; 2 * feather_radius + 1];
        let mut wsum = 0.0;
        for (i, w) in weights.iter_mut().enumerate() {
            let d = i as i32 - feather_radius as i32;
            *w = (-(d as f32).powi(2) / (2.0 * sigma * sigma)).exp();
            wsum += *w;
        }
        for w in weights.iter_mut() {
            *w /= wsum;
        }

        let tiles: Vec<TileCoord> = params.bbox.tile_coords().into_iter().collect();
        let results = parallel_map_ordered(&tiles, |tile| -> Result<Arc<TileBuffer>, NodeError> {
            let tile_bbox = tile.to_bbox();
            if tile_bbox.intersection(&active_bbox).is_empty() {
                return Ok(Arc::new(TileBuffer::new_uniform(if params.invert {
                    opacity
                } else {
                    0.0
                })));
            }
            // Extract padded single-channel tile from raw_plane (seam-free across tile borders).
            let padded = extract_padded_tile(
                &raw_plane,
                *tile,
                feather_radius as u32,
                params.bbox,
                EdgeMode::BlackOutside,
            );
            let padded_width = TILE_SIZE + 2 * feather_radius as u32;
            let padded_width_usize = padded_width as usize;
            let center_off = feather_radius as i32; // padded offset for image (0,0)
            // Pass 1: horizontal 1D convolution across padded_width × padded_width.
            let mut intermediate = vec![0.0f32; padded_width_usize * padded_width_usize];
            for pr in 0..padded_width {
                for pc in 0..padded_width {
                    let mut acc = 0.0;
                    for (wi, &w) in weights.iter().enumerate() {
                        let x = pc as i32 + wi as i32 - feather_radius as i32;
                        if x >= 0 && x < padded_width as i32 {
                            acc += padded[pr as usize * padded_width_usize + x as usize] * w;
                        }
                    }
                    intermediate[pr as usize * padded_width_usize + pc as usize] = acc;
                }
            }
            // Pass 2: vertical 1D convolution → TILE_SIZE × TILE_SIZE output.
            // Output (ty, tx) = image (tx, ty); padded row/col = image + center_off.
            let mut blurred = vec![0.0f32; TILE_PIXELS];
            for ty in 0..TILE_SIZE {
                let pr_center = ty as i32 + center_off;
                for tx in 0..TILE_SIZE {
                    let pc_center = tx as i32 + center_off;
                    let mut acc = 0.0;
                    for (wi, &w) in weights.iter().enumerate() {
                        let pr = pr_center + wi as i32 - feather_radius as i32;
                        if pr >= 0 && pr < padded_width as i32 {
                            acc += intermediate
                                [pr as usize * padded_width_usize + pc_center as usize]
                                * w;
                        }
                    }
                    blurred[ty as usize * TILE_SIZE as usize + tx as usize] = acc;
                }
            }
            // Step 3: invert & opacity strictly after feathering, applied to
            // every pixel before storage / uniformity check.
            for v in blurred.iter_mut() {
                let fv = if params.invert { 1.0 - *v } else { *v };
                *v = (fv * opacity).clamp(0.0, 1.0);
            }
            let mut first_val: Option<f32> = None;
            let mut all_match = true;
            for &v in &blurred {
                match first_val {
                    None => first_val = Some(v),
                    Some(f) if (v - f).abs() > 0.0 => {
                        all_match = false;
                        break;
                    }
                    _ => {}
                }
            }
            if all_match {
                Ok(Arc::new(TileBuffer::new_uniform(first_val.unwrap_or(0.0))))
            } else {
                Ok(Arc::new(TileBuffer::from_vec(blurred, governor)?))
            }
        })?;
        let mut out_plane = ChannelPlane::new();
        for (tile, buf) in tiles.into_iter().zip(results) {
            out_plane.insert(tile, buf);
        }
        Ok(out_plane)
    } else {
        // No feather: apply invert & opacity directly to raw analytical matte.
        let out_value = |cov: f32| {
            let mut v = if params.invert { 1.0 - cov } else { cov };
            v *= opacity;
            v.clamp(0.0, 1.0)
        };
        let mut out_plane = ChannelPlane::new();
        for tile in params.bbox.tile_coords() {
            let tile_bbox = tile.to_bbox();
            let overlap = tile_bbox.intersection(&active_bbox);
            if overlap.is_empty() {
                out_plane.insert(
                    tile,
                    Arc::new(TileBuffer::new_uniform(if params.invert {
                        opacity
                    } else {
                        0.0
                    })),
                );
                continue;
            }
            let raw_tile = raw_plane.get(&tile);
            if let Some(uv) = raw_tile.and_then(|buffer| buffer.is_uniform()) {
                let v = out_value(uv);
                out_plane.insert(tile, Arc::new(TileBuffer::new_uniform(v)));
                continue;
            }
            let slice = raw_tile
                .and_then(|buffer| buffer.as_dense_slice())
                .unwrap_or_default();
            let values: Vec<f32> = slice.iter().map(|&c| out_value(c)).collect();
            // Check uniform after transform.
            let mut first: Option<f32> = None;
            let mut uniform = true;
            for &v in &values {
                match first {
                    None => first = Some(v),
                    Some(f) if (v - f).abs() > 1e-6 => {
                        uniform = false;
                        break;
                    }
                    _ => {}
                }
            }
            match first {
                None => {
                    out_plane.insert(tile, Arc::new(TileBuffer::new_uniform(out_value(0.0))));
                }
                Some(v) if uniform => {
                    out_plane.insert(tile, Arc::new(TileBuffer::new_uniform(v)));
                }
                Some(_) => {
                    out_plane.insert(tile, Arc::new(TileBuffer::from_vec(values, governor)?));
                }
            }
        }
        Ok(out_plane)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coords::TileCoord;
    use tanova_kernel::MemoryGovernor;

    fn rect_shape(closed: bool, points: &[RotoPoint], frame: f64) -> RotoShape {
        RotoShape {
            op: Default::default(),
            closed,
            animated: false,
            keyframes: vec![RotoKeyframe {
                frame,
                points: points.to_vec(),
            }],
        }
    }

    fn square(left: f32, bottom: f32, size: f32, frame: f64) -> RotoShape {
        let points = [
            (left, bottom),
            (left + size, bottom),
            (left + size, bottom + size),
            (left, bottom + size),
        ]
        .map(|(x, y)| RotoPoint {
            x,
            y,
            in_dx: 0.0,
            in_dy: 0.0,
            out_dx: 0.0,
            out_dy: 0.0,
        });
        rect_shape(true, &points, frame)
    }

    fn small_matte_params(frame: f64) -> RotoRenderParams {
        let format = Format::new("Roto test", 64, 64, 1.0);
        let bbox = format.to_bbox();
        RotoRenderParams {
            format,
            bbox,
            frame,
            proxy_scale: 1.0,
            feather: 0.0,
            opacity: 1.0,
            invert: false,
        }
    }

    #[test]
    fn roto_subtract_hole_cuts_clean_interior_and_round_trips_v2_encoding() {
        let outer = square(8.0, 8.0, 40.0, 1.0);
        let mut inner = square(20.0, 20.0, 12.0, 1.0);
        assert!(
            RotoDocument {
                shapes: vec![outer.clone()]
            }
            .encode()
            .starts_with("v1|s:1:")
        );
        let legacy = RotoDocument {
            shapes: vec![outer.clone(), inner.clone()],
        };
        inner.op = RotoShapeOp::Subtract;
        let doc = RotoDocument {
            shapes: vec![outer, inner, RotoShape::default()],
        };
        let encoded = doc.encode();
        assert!(encoded.starts_with("v2|s+:1:"));
        assert!(encoded.contains("|s-:1:"));
        assert!(encoded.bytes().all(|byte| byte.is_ascii_graphic()));
        assert_eq!(RotoDocument::decode(&encoded), doc);
        let params = small_matte_params(1.0);
        let plane = rasterize_roto_matte(&doc, &params, None).expect("hole matte");
        let tile = plane.get(&TileCoord::new(0, 0)).expect("tile");
        assert_eq!(tile.get(12, 12), 1.0);
        assert_eq!(tile.get(24, 24), 0.0);
        assert_eq!(tile.get(3, 3), 0.0);
        let parity = rasterize_roto_matte(&legacy, &params, None).expect("legacy parity");
        assert_eq!(
            parity.get(&TileCoord::new(0, 0)).expect("tile").get(24, 24),
            0.0
        );
    }

    #[test]
    fn roto_motion_blur_averages_subframe_positions_and_preserves_zero_overhead_when_off() {
        let mut shape = square(8.0, 16.0, 16.0, 1.0);
        shape.animated = true;
        shape
            .keyframes
            .extend(square(20.0, 16.0, 16.0, 2.0).keyframes);
        let doc = RotoDocument {
            shapes: vec![shape],
        };
        let params = small_matte_params(1.5);
        let sharp = rasterize_roto_matte(&doc, &params, None).expect("sharp matte");
        let disabled =
            rasterize_roto_matte_motion_blur(&doc, &params, false, 1.0, 5, None).expect("disabled");
        let blurred =
            rasterize_roto_matte_motion_blur(&doc, &params, true, 1.0, 5, None).expect("blurred");
        let coord = TileCoord::new(0, 0);
        let sharp = sharp.get(&coord).expect("sharp tile");
        assert_eq!(
            sharp.as_dense_slice(),
            disabled
                .get(&coord)
                .expect("disabled tile")
                .as_dense_slice()
        );
        let blurred = blurred.get(&coord).expect("blurred tile");
        for x in [10, 32] {
            assert_eq!(sharp.get(x, 20), 0.0);
            let coverage = blurred.get(x, 20);
            assert!(coverage > 0.0 && coverage < 1.0, "{coverage}");
        }
        assert_eq!(blurred.get(22, 20), 1.0);
    }

    #[test]
    fn encode_decode_round_trip_is_lossless_and_tcl_safe() {
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: true,
                keyframes: vec![
                    RotoKeyframe {
                        frame: 10.0,
                        points: vec![
                            RotoPoint {
                                x: 100.0,
                                y: 100.0,
                                in_dx: 0.0,
                                in_dy: 0.0,
                                out_dx: 50.0,
                                out_dy: 0.0,
                            },
                            RotoPoint {
                                x: 200.0,
                                y: 100.0,
                                in_dx: -50.0,
                                in_dy: 0.0,
                                out_dx: 0.0,
                                out_dy: 50.0,
                            },
                            RotoPoint {
                                x: 200.0,
                                y: 200.0,
                                in_dx: 0.0,
                                in_dy: -50.0,
                                out_dx: -50.0,
                                out_dy: 0.0,
                            },
                            RotoPoint {
                                x: 100.0,
                                y: 200.0,
                                in_dx: 50.0,
                                in_dy: 0.0,
                                out_dx: 0.0,
                                out_dy: -50.0,
                            },
                        ],
                    },
                    RotoKeyframe {
                        frame: 20.0,
                        points: vec![
                            RotoPoint {
                                x: 110.0,
                                y: 110.0,
                                in_dx: 0.0,
                                in_dy: 0.0,
                                out_dx: 0.0,
                                out_dy: 0.0,
                            },
                            RotoPoint {
                                x: 210.0,
                                y: 110.0,
                                in_dx: 0.0,
                                in_dy: 0.0,
                                out_dx: 0.0,
                                out_dy: 0.0,
                            },
                            RotoPoint {
                                x: 210.0,
                                y: 210.0,
                                in_dx: 0.0,
                                in_dy: 0.0,
                                out_dx: 0.0,
                                out_dy: 0.0,
                            },
                            RotoPoint {
                                x: 110.0,
                                y: 210.0,
                                in_dx: 0.0,
                                in_dy: 0.0,
                                out_dx: 0.0,
                                out_dy: 0.0,
                            },
                        ],
                    },
                ],
            }],
        };
        let encoded = doc.encode();
        // TCL safety: zero whitespace, braces, quotes, newlines.
        assert!(!encoded.contains(char::is_whitespace));
        assert!(!encoded.contains('{'));
        assert!(!encoded.contains('}'));
        assert!(!encoded.contains('"'));
        assert!(!encoded.contains('\n'));

        let decoded = RotoDocument::decode(&encoded);
        assert_eq!(decoded, doc);
        assert_eq!(decoded.encode(), encoded);

        // Empty document round-trips.
        let empty = RotoDocument::default();
        assert_eq!(empty.encode(), "");
        assert_eq!(RotoDocument::decode(""), empty);
        assert_eq!(RotoDocument::decode("garbage"), empty);
    }

    #[test]
    fn keyframe_evaluation_clamps_and_smoothsteps() {
        let shape = rect_shape(
            true,
            &[
                RotoPoint {
                    x: 0.0,
                    y: 0.0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: 10.0,
                    y: 0.0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: 10.0,
                    y: 10.0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
            ],
            1.0,
        );
        // Before first keyframe: clamp to first.
        assert_eq!(shape.evaluate_at(0.0).len(), 3);
        assert_eq!(shape.evaluate_at(0.0)[0].x, 0.0);
        // After last keyframe: clamp to last.
        let shape2 = rect_shape(
            true,
            &[
                RotoPoint {
                    x: 5.0,
                    y: 5.0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: 15.0,
                    y: 5.0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
                RotoPoint {
                    x: 15.0,
                    y: 15.0,
                    in_dx: 0.0,
                    in_dy: 0.0,
                    out_dx: 0.0,
                    out_dy: 0.0,
                },
            ],
            5.0,
        );
        assert_eq!(shape2.evaluate_at(100.0)[0].x, 5.0);
        // Empty keyframes.
        let empty = RotoShape {
            op: Default::default(),
            closed: true,
            animated: false,
            keyframes: Vec::new(),
        };
        assert!(empty.evaluate_at(1.0).is_empty());
    }

    #[test]
    fn differing_point_counts_hold_earlier_keyframe_without_panic() {
        let mut shape = RotoShape {
            op: Default::default(),
            closed: false,
            animated: true,
            keyframes: vec![
                RotoKeyframe {
                    frame: 1.0,
                    points: vec![RotoPoint {
                        x: 0.0,
                        y: 0.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    }],
                },
                RotoKeyframe {
                    frame: 2.0,
                    points: vec![
                        RotoPoint {
                            x: 1.0,
                            y: 1.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 2.0,
                            y: 2.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                },
            ],
        };
        let interp = shape.evaluate_at(1.5);
        assert_eq!(interp.len(), 1);
        assert_eq!(interp[0].x, 0.0);
        // set_key / remove_key / has_key_at.
        shape.set_key(
            3.0,
            vec![RotoPoint {
                x: 9.0,
                y: 9.0,
                in_dx: 0.0,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 0.0,
            }],
        );
        assert!(shape.has_key_at(3.0));
        assert!(shape.remove_key(3.0));
        assert!(!shape.has_key_at(3.0));
        // Removing the last key empties.
        assert!(shape.remove_key(1.0));
        assert!(shape.remove_key(2.0));
        assert!(shape.keyframes.is_empty());
    }

    #[test]
    fn rasterizer_exterior_tiles_are_uniform_zero_governor() {
        let doc = RotoDocument {
            shapes: vec![rect_shape(
                true,
                &[
                    RotoPoint {
                        x: 100.0,
                        y: 100.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                    RotoPoint {
                        x: 110.0,
                        y: 100.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                    RotoPoint {
                        x: 110.0,
                        y: 110.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                    RotoPoint {
                        x: 100.0,
                        y: 110.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                ],
                1.0,
            )],
        };
        let params = RotoRenderParams {
            format: Format::new("test", 512, 512, 1.0),
            bbox: BBox::new(0, 0, 512, 512),
            frame: 1.0,
            proxy_scale: 1.0,
            feather: 0.0,
            opacity: 1.0,
            invert: false,
        };
        let governor = MemoryGovernor::new(1024 * 1024);
        let plane = rasterize_roto_matte(&doc, &params, Some(&governor)).unwrap();
        // Tile (1, 0) at [256..512] is fully outside active_bbox → uniform 0.
        let exterior = plane.get(&TileCoord::new(1, 0)).unwrap();
        assert!(
            exterior
                .is_uniform()
                .is_some_and(|v| (v - 0.0).abs() < 1e-6)
        );
        // Tile (0, 0) overlaps the shape → dense, allocates governor bytes.
        assert!(governor.allocated_bytes() > 0);
    }

    #[test]
    fn rasterizer_invert_and_opacity() {
        let doc = RotoDocument {
            shapes: vec![rect_shape(
                true,
                &[
                    RotoPoint {
                        x: 100.0,
                        y: 100.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                    RotoPoint {
                        x: 110.0,
                        y: 100.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                    RotoPoint {
                        x: 110.0,
                        y: 110.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                    RotoPoint {
                        x: 100.0,
                        y: 110.0,
                        in_dx: 0.0,
                        in_dy: 0.0,
                        out_dx: 0.0,
                        out_dy: 0.0,
                    },
                ],
                1.0,
            )],
        };
        let params = RotoRenderParams {
            format: Format::new("test", 256, 256, 1.0),
            bbox: BBox::new(0, 0, 256, 256),
            frame: 1.0,
            proxy_scale: 1.0,
            feather: 0.0,
            opacity: 0.5,
            invert: true,
        };
        let plane = rasterize_roto_matte(&doc, &params, None).unwrap();
        let get = |x: i32, y: i32| -> f32 {
            plane
                .get(&TileCoord::new(0, 0))
                .and_then(|b| b.as_dense_slice())
                .map(|s| s[y as usize * 256 + x as usize])
                .unwrap_or(-1.0)
        };
        // Interior of the shape: coverage 1.0 → invert → 0 → *0.5 = 0.
        assert!((get(105, 105) - 0.0).abs() < 1e-6, "interior invert -> 0");
        // Exterior: coverage 0 → invert → 1 → *0.5 = 0.5.
        assert!((get(50, 50) - 0.5).abs() < 1e-6, "exterior invert -> 0.5");
    }

    #[test]
    fn no_shapes_returns_uniform_plane_zero_governor() {
        let doc = RotoDocument::default();
        let params = RotoRenderParams {
            format: Format::new("test", 256, 256, 1.0),
            bbox: BBox::new(0, 0, 256, 256),
            frame: 1.0,
            proxy_scale: 1.0,
            feather: 8.0,
            opacity: 1.0,
            invert: false,
        };
        let governor = MemoryGovernor::new(0);
        let plane = rasterize_roto_matte(&doc, &params, Some(&governor)).unwrap();
        for tile in params.bbox.tile_coords() {
            let buffer = plane.get(&tile).unwrap();
            assert!(buffer.is_uniform().is_some_and(|v| v == 0.0));
        }
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn roto_rasterizer_matches_exact_edge_coordinates_without_shift_clip_or_proxy_drift() {
        // Off-center closed rectangle [40..120, 60..160] on a 256x256 format.
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        RotoPoint {
                            x: 40.0,
                            y: 60.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 60.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 120.0,
                            y: 160.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 40.0,
                            y: 160.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };

        // --- Unfeathered, 1:1 scale: exact edges, zero X/Y shift, no clip. ---
        let params = RotoRenderParams {
            format: Format::new("test", 256, 256, 1.0),
            bbox: BBox::new(0, 0, 256, 256),
            frame: 1.0,
            proxy_scale: 1.0,
            feather: 0.0,
            opacity: 1.0,
            invert: false,
        };
        let plane = rasterize_roto_matte(&doc, &params, None).unwrap();
        let sample = |x: i32, y: i32| -> f32 {
            plane
                .get(&TileCoord::new(0, 0))
                .and_then(|b| b.as_dense_slice())
                .map(|s| s[y as usize * 256 + x as usize])
                .unwrap_or(-1.0)
        };
        assert!(
            (sample(38, 110) - 0.0).abs() < 1e-6,
            "left exterior must be 0"
        );
        assert!(
            (sample(42, 110) - 1.0).abs() < 1e-6,
            "left interior must be 1"
        );
        assert!(
            (sample(118, 110) - 1.0).abs() < 1e-6,
            "right interior must be 1"
        );
        assert!(
            (sample(122, 110) - 0.0).abs() < 1e-6,
            "right exterior must be 0"
        );
        assert!(
            (sample(80, 58) - 0.0).abs() < 1e-6,
            "bottom exterior must be 0"
        );
        assert!(
            (sample(80, 62) - 1.0).abs() < 1e-6,
            "bottom interior must be 1"
        );
        assert!(
            (sample(80, 158) - 1.0).abs() < 1e-6,
            "top interior must be 1"
        );
        assert!(
            (sample(80, 162) - 0.0).abs() < 1e-6,
            "top exterior must be 0"
        );

        // --- Feathered, 1:1 scale: symmetric unclipped falloff both edges. ---
        let params = RotoRenderParams {
            feather: 12.0,
            ..params
        };
        let plane = rasterize_roto_matte(&doc, &params, None).unwrap();
        let sample = |x: i32, y: i32| -> f32 {
            plane
                .get(&TileCoord::new(0, 0))
                .and_then(|b| b.as_dense_slice())
                .map(|s| s[y as usize * 256 + x as usize])
                .unwrap_or(-1.0)
        };
        assert!(
            (sample(124, 110) > 0.1) && (sample(124, 110) < 0.9),
            "right feather falloff, got {}",
            sample(124, 110)
        );
        assert!(
            sample(36, 110) > 0.1,
            "left feather falloff, got {}",
            sample(36, 110)
        );

        // --- Half Proxy (scale=0.5): exact half of [40..120, 60..160], zero drift. ---
        let params = RotoRenderParams {
            format: Format::new("test", 128, 128, 1.0),
            bbox: BBox::new(0, 0, 128, 128),
            frame: 1.0,
            proxy_scale: 0.5,
            feather: 0.0,
            opacity: 1.0,
            invert: false,
        };
        let plane = rasterize_roto_matte(&doc, &params, None).unwrap();
        let sample = |x: i32, y: i32| -> f32 {
            plane
                .get(&TileCoord::new(0, 0))
                .and_then(|b| b.as_dense_slice())
                .map(|s| s[y as usize * 256 + x as usize])
                .unwrap_or(-1.0)
        };
        assert!(
            (sample(18, 55) - 0.0).abs() < 1e-6,
            "proxy left exterior must be 0"
        );
        assert!(
            (sample(22, 55) - 1.0).abs() < 1e-6,
            "proxy left interior must be 1"
        );
        assert!(
            (sample(58, 55) - 1.0).abs() < 1e-6,
            "proxy right interior must be 1"
        );
        assert!(
            (sample(62, 55) - 0.0).abs() < 1e-6,
            "proxy right exterior must be 0"
        );

        // --- Invert + feather: far-exterior pixels must be exact 1.0. ---
        let params = RotoRenderParams {
            format: Format::new("test", 256, 256, 1.0),
            bbox: BBox::new(0, 0, 256, 256),
            frame: 1.0,
            proxy_scale: 1.0,
            feather: 12.0,
            opacity: 1.0,
            invert: true,
        };
        let plane = rasterize_roto_matte(&doc, &params, None).unwrap();
        let tile = plane.get(&TileCoord::new(0, 0)).unwrap();
        let sample = |x: i32, y: i32| -> f32 {
            tile.as_dense_slice()
                .map(|s| s[y as usize * 256 + x as usize])
                .or_else(|| tile.is_uniform())
                .unwrap_or(-1.0)
        };
        // Far exterior (well outside active_bbox + feather_radius): invert(0) = 1.0.
        assert!(
            (sample(5, 110) - 1.0).abs() < 1e-6,
            "far exterior invert+feather must be exactly 1.0, got {}",
            sample(5, 110)
        );
        assert!(
            (sample(250, 110) - 1.0).abs() < 1e-6,
            "far exterior invert+feather must be exactly 1.0, got {}",
            sample(250, 110)
        );
        assert!(
            (sample(110, 5) - 1.0).abs() < 1e-6,
            "far exterior invert+feather must be exactly 1.0, got {}",
            sample(110, 5)
        );
        assert!(
            (sample(110, 250) - 1.0).abs() < 1e-6,
            "far exterior invert+feather must be exactly 1.0, got {}",
            sample(110, 250)
        );
    }

    #[test]
    fn roto_analytical_coverage_antialiases_edges_with_zero_outside_spill() {
        // Closed triangle covering [20..60, 20..60] on a 128x128 format.
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe {
                    frame: 1.0,
                    points: vec![
                        RotoPoint {
                            x: 20.0,
                            y: 20.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 60.0,
                            y: 20.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                        RotoPoint {
                            x: 40.0,
                            y: 60.0,
                            in_dx: 0.0,
                            in_dy: 0.0,
                            out_dx: 0.0,
                            out_dy: 0.0,
                        },
                    ],
                }],
            }],
        };

        let params = RotoRenderParams {
            format: Format::new("test", 128, 128, 1.0),
            bbox: BBox::new(0, 0, 128, 128),
            frame: 1.0,
            proxy_scale: 1.0,
            feather: 0.0,
            opacity: 1.0,
            invert: false,
        };
        let plane = rasterize_roto_matte(&doc, &params, None).unwrap();
        let tile = plane.get(&TileCoord::new(0, 0)).unwrap();
        let sample = |x: i32, y: i32| -> f32 {
            tile.as_dense_slice()
                .map(|s| s[y as usize * TILE_SIZE as usize + x as usize])
                .or_else(|| tile.is_uniform())
                .unwrap_or(-1.0)
        };

        // Far outside the shape: exact 0.0, no spill.
        assert!(
            (sample(5, 40) - 0.0).abs() < 1e-6,
            "far left outside must be exactly 0"
        );
        assert!(
            (sample(75, 40) - 0.0).abs() < 1e-6,
            "far right outside must be exactly 0"
        );
        assert!(
            (sample(40, 5) - 0.0).abs() < 1e-6,
            "far bottom outside must be exactly 0"
        );
        assert!(
            (sample(40, 75) - 0.0).abs() < 1e-6,
            "far top outside must be exactly 0"
        );

        // Inside the shape: coverage near 1.0.
        assert!(sample(40, 30) > 0.9, "interior must be near 1.0");
        assert!(sample(40, 40) > 0.9, "interior must be near 1.0");

        // Edge pixels: antialiased coverage between 0 and 1.
        // Pixel (20, 21) is cut by the left edge (at y=21, left edge is at x=20.5).
        let edge = sample(20, 21);
        assert!(
            edge > 0.0 && edge < 1.0,
            "edge pixel must be antialiased (0 < cov < 1), got {}",
            edge
        );
    }

    #[test]
    fn roto_shape_move_scale_and_remove_keys_preserve_geometry_and_dedupe_collisions() {
        let point_at = |x: f32| RotoPoint {
            x,
            y: 7.0,
            in_dx: 0.0,
            in_dy: 0.0,
            out_dx: 0.0,
            out_dy: 0.0,
        };
        let key_at = |frame: f64| RotoKeyframe {
            frame,
            points: vec![point_at(frame as f32)],
        };
        let mut shape = RotoShape {
            op: RotoShapeOp::Add,
            closed: true,
            animated: true,
            keyframes: vec![key_at(1.0), key_at(5.0), key_at(9.0)],
        };

        // Moving key 1 onto stationary key 5 lets the moved key win and leaves
        // no duplicate frame behind.
        assert!(shape.move_keys_by_frame(&[1.0], 4.0));
        let frames: Vec<f64> = shape.keyframes.iter().map(|key| key.frame).collect();
        assert_eq!(frames, vec![5.0, 9.0]);
        assert_eq!(shape.keyframes[0].points[0].x, 1.0);
        assert!(!shape.move_keys_by_frame(&[], 1.0));
        assert!(!shape.move_keys_by_frame(&[5.0], f64::NAN));

        // Moving key 9 onto key 5 again prefers the moved key.
        assert!(shape.move_keys_by_frame(&[9.0], -4.0));
        assert_eq!(shape.keyframes.len(), 1);
        assert_eq!(shape.keyframes[0].frame, 5.0);
        assert_eq!(shape.keyframes[0].points[0].x, 9.0);

        // Scale a selected key around a pivot; a scaled collision overwrites
        // the stationary key at the destination.
        let mut scaled = RotoShape {
            op: RotoShapeOp::Add,
            closed: true,
            animated: true,
            keyframes: vec![key_at(2.0), key_at(4.0), key_at(8.0)],
        };
        assert!(scaled.scale_keys_around(&[4.0], 2.0, 3.0));
        let frames: Vec<f64> = scaled.keyframes.iter().map(|key| key.frame).collect();
        assert_eq!(frames, vec![2.0, 8.0]);
        assert_eq!(scaled.keyframes[1].points[0].x, 4.0);
        assert!(!scaled.scale_keys_around(&[2.0], 2.0, 0.0));
        assert!(!scaled.scale_keys_around(&[2.0], f64::INFINITY, 2.0));

        // Plain scaling across all keys stays sorted and animated.
        let mut all_scaled = RotoShape {
            op: RotoShapeOp::Add,
            closed: true,
            animated: true,
            keyframes: vec![key_at(2.0), key_at(4.0), key_at(6.0)],
        };
        assert!(all_scaled.scale_keys_around(&[4.0, 6.0], 2.0, 2.0));
        let frames: Vec<f64> = all_scaled.keyframes.iter().map(|key| key.frame).collect();
        assert_eq!(frames, vec![2.0, 6.0, 10.0]);

        // Removing one of two keys keeps the survivor visible and animated.
        let mut two_keys = RotoShape {
            op: RotoShapeOp::Add,
            closed: true,
            animated: true,
            keyframes: vec![key_at(1.0), key_at(40.0)],
        };
        assert!(two_keys.remove_keys_by_frame(&[40.0]));
        assert_eq!(two_keys.keyframes.len(), 1);
        assert_eq!(two_keys.keyframes[0].frame, 1.0);
        assert!(two_keys.animated);
        assert_eq!(two_keys.keyframes[0].points[0].x, 1.0);

        // Deleting the last remaining key keeps the keyframe geometry and
        // clears animation back to a static shape.
        assert!(two_keys.remove_keys_by_frame(&[1.0]));
        assert_eq!(two_keys.keyframes.len(), 1);
        assert_eq!(two_keys.keyframes[0].frame, 1.0);
        assert!(!two_keys.animated);
        assert_eq!(two_keys.keyframes[0].points.len(), 1);

        // Removing all selected keys from a larger shape preserves geometry.
        let mut document = RotoDocument {
            shapes: vec![scaled.clone()],
        };
        assert!(document.has_animated_shapes());
        assert!(scaled.remove_keys_by_frame(&[8.0]));
        assert_eq!(scaled.keyframes.len(), 1);
        assert!(scaled.animated);
        assert!(scaled.remove_keys_by_frame(&[2.0]));
        assert_eq!(scaled.keyframes.len(), 1);
        assert!(!scaled.animated);
        assert_eq!(scaled.keyframes[0].points.len(), 1);

        let mut all_selected = RotoShape {
            op: RotoShapeOp::Add,
            closed: true,
            animated: true,
            keyframes: vec![key_at(1.0), key_at(3.0), key_at(5.0)],
        };
        assert!(all_selected.remove_keys_by_frame(&[1.0, 3.0, 5.0]));
        assert_eq!(all_selected.keyframes.len(), 1);
        assert!(!all_selected.animated);
        assert_eq!(all_selected.keyframes[0].points[0].x, 1.0);
        document.shapes = vec![all_selected];
        assert!(!document.has_animated_shapes());
        assert!(
            !document
                .shapes
                .first()
                .map(|s| s.keyframes.is_empty())
                .unwrap_or(true)
        );

        // Exact-index deletion never deletes an unselected neighbor within 1e-4 frames.
        let mut nearby = RotoShape {
            op: RotoShapeOp::Add,
            closed: true,
            animated: true,
            keyframes: vec![key_at(1.49996), key_at(1.50004), key_at(8.0)],
        };
        assert!(nearby.remove_key_indices(&[1]));
        let surviving: Vec<f64> = nearby.keyframes.iter().map(|k| k.frame).collect();
        assert_eq!(surviving, vec![1.49996, 8.0]);
        assert!(nearby.animated);
    }
}
