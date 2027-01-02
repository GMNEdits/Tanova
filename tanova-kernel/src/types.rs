//! Blackboard types shared by the kernel and every cartridge.
//!
//! Data flows through the DAG in two directions:
//!
//! * [`Packet`] flows **bottom-up** (node output to downstream inputs).
//! * [`EvalContext`] flows **top-down** (viewer request to upstream nodes).
//!
//! Both are type maps: any `Send + Sync` value can be stored under its own
//! type, which keeps the kernel blind to VFX-specific data.

use std::any::{Any, TypeId};
use std::collections::HashMap;

use crate::PortId;
use crate::governor::MemoryGovernor;
use crate::knobs::KnobTable;

/// Object-safe extension of `std::any::Any` that can clone itself, used as the
/// value trait for [`TypeMap`].
///
/// This is the pure-`std` replacement for `anymap::any::CloneAny`: values are
/// stored as `Box<dyn CloneAny>` and downcast on demand, so no `unsafe` code is
/// required.
trait CloneAny: Any + Send + Sync {
    fn clone_box(&self) -> Box<dyn CloneAny>;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn into_any(self: Box<Self>) -> Box<dyn Any>;
}

impl<T: Any + Send + Sync + Clone> CloneAny for T {
    fn clone_box(&self) -> Box<dyn CloneAny> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn into_any(self: Box<Self>) -> Box<dyn Any> {
        self
    }
}

/// Clones a stored value through its concrete `CloneAny` implementation.
///
/// The receiver is taken as `&dyn CloneAny` on purpose: `Box<dyn CloneAny>`
/// itself satisfies the blanket `CloneAny` impl, so calling `clone_box` on the
/// box would recurse into this blanket impl forever.
fn clone_boxed(value: &dyn CloneAny) -> Box<dyn CloneAny> {
    value.clone_box()
}

/// Unboxes a stored value back to its concrete type.
fn take_boxed<T: Any + Send + Sync + Clone>(value: Box<dyn CloneAny>) -> Option<T> {
    CloneAny::into_any(value)
        .downcast::<T>()
        .ok()
        .map(|boxed| *boxed)
}

impl Clone for TypeMap {
    fn clone(&self) -> Self {
        Self {
            values: self
                .values
                .iter()
                .map(|(&type_id, value)| (type_id, clone_boxed(&**value)))
                .collect(),
        }
    }
}

/// The backing type map: one value per concrete type, safe to move between
/// the UI and the kernel thread.
///
/// Values must be `Clone` so packets stay cheaply copyable for the RAM cache;
/// heavy payloads should be stored behind an `Arc` so a clone does not copy
/// pixels.
#[derive(Default)]
pub struct TypeMap {
    values: HashMap<TypeId, Box<dyn CloneAny>>,
}

impl std::fmt::Debug for TypeMap {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("TypeMap")
            .field("len", &self.values.len())
            .finish()
    }
}

impl TypeMap {
    /// Creates an empty map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an empty map with room for `capacity` values.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            values: HashMap::with_capacity(capacity),
        }
    }

    /// Inserts a value, returning the previous value of the same type, if any.
    pub fn insert<T: Any + Send + Sync + Clone>(&mut self, value: T) -> Option<T> {
        let previous = self.values.insert(TypeId::of::<T>(), Box::new(value))?;
        take_boxed::<T>(previous)
    }

    /// Borrows the value of type `T`.
    pub fn get<T: Any + Send + Sync + Clone>(&self) -> Option<&T> {
        let value: &dyn CloneAny = &**self.values.get(&TypeId::of::<T>())?;
        value.as_any().downcast_ref::<T>()
    }

    /// Mutably borrows the value of type `T`.
    pub fn get_mut<T: Any + Send + Sync + Clone>(&mut self) -> Option<&mut T> {
        let value: &mut dyn CloneAny = &mut **self.values.get_mut(&TypeId::of::<T>())?;
        value.as_any_mut().downcast_mut::<T>()
    }

    /// Removes and returns the value of type `T`.
    pub fn remove<T: Any + Send + Sync + Clone>(&mut self) -> Option<T> {
        let value = self.values.remove(&TypeId::of::<T>())?;
        take_boxed::<T>(value)
    }

    /// Returns `true` if the map holds a value of type `T`.
    pub fn contains<T: Any + Send + Sync + Clone>(&self) -> bool {
        self.values.contains_key(&TypeId::of::<T>())
    }

    /// Number of values in the map.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if the map holds no values.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Drops every value from the map.
    pub fn clear(&mut self) {
        self.values.clear();
    }
}

/// Render state carried top-down: the current timeline frame.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Time(pub f64);

/// Render state carried top-down: the viewer whose output was requested.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct View(pub String);

/// Marks a sequence export, where sources must return final data rather than
/// an interactive loading placeholder.
#[derive(Debug, Clone, Copy)]
pub struct RenderForExport;

/// Cooperative cancellation flag shared with an active Write job's exporter.
#[derive(Debug, Clone)]
pub struct WriteCancelFlag(pub std::sync::Arc<std::sync::atomic::AtomicBool>);

/// Directory containing the active `.tnv`/`.nk` project file (used to resolve relative media paths).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProjectDir(pub std::path::PathBuf);

/// Lets interactive Viewer evaluation cull output outside the display format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClipOutputToFormat;

/// Top-down raster-space region of interest with exclusive maximum bounds.
///
/// `format_height` is the height of the viewer/raster format the top-down
/// bounds were computed against. Consumers map these bounds into their own
/// bottom-up raster coordinates with this reference height so mismatched-height
/// inputs stay coordinate-safe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ViewportRoi {
    pub min_x: i32,
    pub min_y: i32,
    pub max_x: i32,
    pub max_y: i32,
    pub format_height: u32,
}

/// The active project format, carried top-down so every source cartridge
/// (e.g. `Constant`) produces rasters at the project resolution instead of
/// its own default format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProjectFormat {
    pub width: u32,
    pub height: u32,
}

impl ProjectFormat {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

/// Logical-to-proxy resolution multiplier (`1.0` = full 1:1, `0.5` = 1:2,
/// `0.25` = 1:4). Stored in [`EvalContext`] so every cartridge reads the same
/// requested scale and hashes it into its `OpHash`, keeping full-res and
/// proxy-res cache entries distinct.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProxyScale(pub f32);

impl ProxyScale {
    /// Clamps finite scales to `0.1..=1.0`; non-finite scales fall back to
    /// `1.0`. Callers always pass user input through here before storing.
    pub fn sanitized(scale: f32) -> f32 {
        if scale.is_finite() {
            scale.clamp(0.1, 1.0)
        } else {
            1.0
        }
    }

    /// Rounds `dim * scale` to a whole pixel, floored to at least `1`.
    pub fn scale_dim(dim: u32, scale: f32) -> u32 {
        ((dim as f32 * scale).round() as u32).max(1)
    }
}

impl Default for ProxyScale {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Interpolation mode for a keyframe segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterpMode {
    /// Nuke's default smooth/cubic segment (`'s'`, `'S'`, `'c'`, `'C'`).
    #[default]
    Smooth,
    /// Straight linear interpolation (`'l'`, `'L'`).
    Linear,
    /// Step/hold the value until the next keyframe (`'k'`, `'K'`).
    Constant,
}

/// A single keyframe sample on an [`AnimationCurve`].
#[derive(Debug, Clone, PartialEq)]
pub struct Keyframe {
    /// Frame at which this key sits.
    pub frame: f64,
    /// Value at this frame.
    pub value: f64,
    /// Interpolation used from this key to the next one.
    pub interp: InterpMode,
    /// Optional incoming (left) tangent slope in value units per frame.
    /// `None` uses the automatic tangent slope.
    pub in_slope: Option<f64>,
    /// Optional outgoing (right) tangent slope in value units per frame.
    /// `None` uses the automatic tangent slope.
    pub out_slope: Option<f64>,
    /// Optional incoming (left) horizontal Bezier handle weight, as a
    /// fraction of the segment frame span. `None` uses the standard
    /// unweighted Hermite weight [`DEFAULT_BEZIER_WEIGHT`].
    pub in_weight: Option<f64>,
    /// Optional outgoing (right) horizontal Bezier handle weight, as a
    /// fraction of the segment frame span. `None` uses the standard
    /// unweighted Hermite weight [`DEFAULT_BEZIER_WEIGHT`].
    pub out_weight: Option<f64>,
    /// When `true`, incoming and outgoing handles move independently; when
    /// `false`, editing one side mirrors the slope to both sides.
    pub broken: bool,
}

/// Standard unweighted cubic Hermite horizontal handle weight (`1/3`).
pub const DEFAULT_BEZIER_WEIGHT: f64 = 1.0 / 3.0;
/// Smallest accepted custom Bezier horizontal handle weight.
pub const MIN_BEZIER_WEIGHT: f64 = 0.01;
/// Largest accepted custom Bezier horizontal handle weight.
pub const MAX_BEZIER_WEIGHT: f64 = 0.98;

impl Keyframe {
    /// Creates a keyframe with automatic tangents and unbroken handles.
    pub fn new(frame: f64, value: f64, interp: InterpMode) -> Self {
        Self {
            frame,
            value,
            interp,
            in_slope: None,
            out_slope: None,
            in_weight: None,
            out_weight: None,
            broken: false,
        }
    }
}

/// A frame-sorted 1D animation curve for a knob channel.
///
/// The kernel stores one curve per animated knob channel and evaluates them at
/// pull time, so a cartridge always receives concrete knob values in its
/// [`EvalContext`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AnimationCurve {
    /// Keyframes, always sorted ascending by `frame`.
    pub keys: Vec<Keyframe>,
}

const KEYFRAME_EPSILON: f64 = 1e-6;
const SPAN_EPSILON: f64 = 1e-9;

impl AnimationCurve {
    /// Creates an empty curve.
    pub fn new() -> Self {
        Self { keys: Vec::new() }
    }

    /// Creates a 1-key constant curve at frame `1.0`, used when a multi-channel
    /// knob mixes animated `{curve ...}` channels with static numeric channels.
    pub fn from_constant(value: f64) -> Self {
        let mut curve = Self::new();
        curve
            .keys
            .push(Keyframe::new(1.0, value, InterpMode::Constant));
        curve
    }

    /// Returns `true` if the curve holds no keyframes.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Returns the number of keyframes.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Inserts or overwrites a keyframe, keeping `keys` sorted ascending by
    /// frame. Non-finite frames or values are ignored.
    ///
    /// When overwriting an existing key at the same frame, `frame`, `value`,
    /// and `interp` are updated. When the new `interp` is `Smooth`, existing
    /// `in_slope`/`out_slope`/`broken` are preserved so editing a knob value
    /// does not wipe hand-sculpted tangents; otherwise tangents are cleared.
    pub fn set_key(&mut self, frame: f64, value: f64, interp: InterpMode) {
        if !frame.is_finite() || !value.is_finite() {
            return;
        }
        if let Some(existing) = self
            .keys
            .iter_mut()
            .find(|key| (key.frame - frame).abs() <= KEYFRAME_EPSILON)
        {
            existing.value = value;
            existing.interp = interp;
            if interp != InterpMode::Smooth {
                existing.in_slope = None;
                existing.out_slope = None;
                existing.in_weight = None;
                existing.out_weight = None;
                existing.broken = false;
            }
            return;
        }
        self.keys.push(Keyframe::new(frame, value, interp));
        self.keys.sort_by(|a, b| a.frame.total_cmp(&b.frame));
    }

    /// Removes the keyframe nearest to `frame`, if one sits within epsilon.
    /// Returns `true` when a keyframe was removed.
    pub fn remove_key(&mut self, frame: f64) -> bool {
        let before = self.keys.len();
        self.keys
            .retain(|key| (key.frame - frame).abs() > KEYFRAME_EPSILON);
        self.keys.len() != before
    }

    /// Returns `true` if a keyframe sits within epsilon of `frame`.
    pub fn has_key_at(&self, frame: f64) -> bool {
        self.keys
            .iter()
            .any(|key| (key.frame - frame).abs() <= KEYFRAME_EPSILON)
    }

    /// Returns deduplicated, rounded keyframe times in ascending order, used
    /// for timeline keyframe tick rendering.
    pub fn keyframe_times(&self) -> Vec<i64> {
        let mut times: Vec<i64> = self
            .keys
            .iter()
            .map(|key| key.frame.round() as i64)
            .collect();
        times.sort_unstable();
        times.dedup();
        times
    }

    /// Returns the automatic tangent slope for the interior key at `idx`.
    ///
    /// Returns `0.0` if `idx` is out of range, at an endpoint, or at a local
    /// peak/valley/plateau (prevents overshoot). Otherwise returns the secant
    /// slope between the neighboring keyframes.
    pub fn auto_slope(&self, idx: usize) -> f64 {
        if idx >= self.keys.len() || idx == 0 || idx + 1 >= self.keys.len() {
            return 0.0;
        }
        let prev = &self.keys[idx - 1];
        let curr = &self.keys[idx];
        let next = &self.keys[idx + 1];
        if (prev.value <= curr.value && next.value <= curr.value)
            || (prev.value >= curr.value && next.value >= curr.value)
        {
            return 0.0;
        }
        let span = next.frame - prev.frame;
        if span > 1e-9 {
            (next.value - prev.value) / span
        } else {
            0.0
        }
    }

    /// Returns the effective incoming tangent for the key at `idx`.
    ///
    /// Uses the key's `in_slope` when finite, otherwise falls back to
    /// [`auto_slope`]. Returns `0.0` when `idx` is out of range.
    pub fn effective_in_slope(&self, idx: usize) -> f64 {
        if idx >= self.keys.len() {
            return 0.0;
        }
        self.keys[idx]
            .in_slope
            .filter(|s| s.is_finite())
            .unwrap_or_else(|| self.auto_slope(idx))
    }

    /// Returns the effective outgoing tangent for the key at `idx`.
    ///
    /// Uses the key's `out_slope` when finite, otherwise falls back to
    /// [`auto_slope`]. Returns `0.0` when `idx` is out of range.
    pub fn effective_out_slope(&self, idx: usize) -> f64 {
        if idx >= self.keys.len() {
            return 0.0;
        }
        self.keys[idx]
            .out_slope
            .filter(|s| s.is_finite())
            .unwrap_or_else(|| self.auto_slope(idx))
    }

    /// Returns the effective incoming Bezier handle weight for the key at `idx`.
    ///
    /// Falls back to [`DEFAULT_BEZIER_WEIGHT`] when `idx` is out of range,
    /// when `in_weight` is `None`, or when it is non-finite. Finite weights
    /// are clamped to [`MIN_BEZIER_WEIGHT`]`..=`[`MAX_BEZIER_WEIGHT`].
    pub fn effective_in_weight(&self, idx: usize) -> f64 {
        if idx >= self.keys.len() {
            return DEFAULT_BEZIER_WEIGHT;
        }
        self.keys[idx]
            .in_weight
            .filter(|weight| weight.is_finite())
            .map(|weight| weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT))
            .unwrap_or(DEFAULT_BEZIER_WEIGHT)
    }

    /// Returns the effective outgoing Bezier handle weight for the key at
    /// `idx`, mirroring [`Self::effective_in_weight`].
    pub fn effective_out_weight(&self, idx: usize) -> f64 {
        if idx >= self.keys.len() {
            return DEFAULT_BEZIER_WEIGHT;
        }
        self.keys[idx]
            .out_weight
            .filter(|weight| weight.is_finite())
            .map(|weight| weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT))
            .unwrap_or(DEFAULT_BEZIER_WEIGHT)
    }

    /// Sets the incoming and outgoing Bezier handle weights for the key at
    /// `idx`.
    ///
    /// Returns `false` if `idx` is out of range. Non-finite inputs are
    /// sanitized to `None`; finite weights are clamped to
    /// [`MIN_BEZIER_WEIGHT`]`..=`[`MAX_BEZIER_WEIGHT`].
    pub fn set_key_weights(
        &mut self,
        idx: usize,
        in_weight: Option<f64>,
        out_weight: Option<f64>,
    ) -> bool {
        let key = match self.keys.get_mut(idx) {
            Some(key) => key,
            None => return false,
        };
        key.in_weight = in_weight
            .filter(|weight| weight.is_finite())
            .map(|weight| weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT));
        key.out_weight = out_weight
            .filter(|weight| weight.is_finite())
            .map(|weight| weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT));
        true
    }

    /// Sets the tangent slopes and broken-handle flag for the key at `idx`.
    ///
    /// Returns `false` if `idx` is out of range. Non-finite inputs are
    /// sanitized to `None`. When `broken` is `false`, both sides are unified
    /// (preferring `out_slope` when only one side is `Some`).
    pub fn set_key_slopes(
        &mut self,
        idx: usize,
        in_slope: Option<f64>,
        out_slope: Option<f64>,
        broken: bool,
    ) -> bool {
        let key = match self.keys.get_mut(idx) {
            Some(key) => key,
            None => return false,
        };
        let in_slope = in_slope.filter(|s| s.is_finite());
        let out_slope = out_slope.filter(|s| s.is_finite());
        if !broken {
            let unified = out_slope.or(in_slope);
            key.in_slope = unified;
            key.out_slope = unified;
        } else {
            key.in_slope = in_slope;
            key.out_slope = out_slope;
        }
        key.broken = broken;
        true
    }

    /// Flattens the tangents at `idx`: smooth interpolation with zero incoming
    /// and outgoing slopes, unbroken handles. Returns `false` if `idx` is out
    /// of range.
    pub fn flatten_key_tangents(&mut self, idx: usize) -> bool {
        let key = match self.keys.get_mut(idx) {
            Some(key) => key,
            None => return false,
        };
        key.interp = InterpMode::Smooth;
        key.in_slope = Some(0.0);
        key.out_slope = Some(0.0);
        key.broken = false;
        true
    }

    /// Resets the tangents at `idx` to automatic: smooth interpolation with no
    /// custom slopes, unbroken handles. Returns `false` if `idx` is out of
    /// range.
    pub fn reset_key_tangents(&mut self, idx: usize) -> bool {
        let key = match self.keys.get_mut(idx) {
            Some(key) => key,
            None => return false,
        };
        key.interp = InterpMode::Smooth;
        key.in_slope = None;
        key.out_slope = None;
        key.in_weight = None;
        key.out_weight = None;
        key.broken = false;
        true
    }

    /// Evaluates the curve at `frame`, clamping to the end keyframes outside
    /// the curve's time range.
    pub fn evaluate(&self, frame: f64) -> f64 {
        let Some(last) = self.keys.last() else {
            return 0.0;
        };
        if self.keys.len() == 1 || frame <= self.keys[0].frame {
            return self.keys[0].value;
        }
        if frame >= last.frame {
            return last.value;
        }
        let Some((idx_of_pair, (k0, k1))) =
            self.keys.windows(2).enumerate().find_map(|(idx, window)| {
                let (k0, k1) = (&window[0], &window[1]);
                if k0.frame <= frame && frame <= k1.frame {
                    Some((idx, (k0, k1)))
                } else {
                    None
                }
            })
        else {
            return 0.0;
        };
        let span = k1.frame - k0.frame;
        if span.abs() <= SPAN_EPSILON {
            return k0.value;
        }
        let t = ((frame - k0.frame) / span).clamp(0.0, 1.0);
        match k0.interp {
            InterpMode::Constant => k0.value,
            InterpMode::Linear => k0.value + (k1.value - k0.value) * t,
            InterpMode::Smooth => {
                let m0 = self.effective_out_slope(idx_of_pair);
                let m1 = self.effective_in_slope(idx_of_pair + 1);
                if k0.out_weight.is_none() && k1.in_weight.is_none() {
                    // Fast path: unweighted cubic Hermite basis, bit-identical
                    // to the historical evaluation.
                    let h00 = 2.0 * t.powi(3) - 3.0 * t.powi(2) + 1.0;
                    let h10 = t.powi(3) - 2.0 * t.powi(2) + t;
                    let h01 = -2.0 * t.powi(3) + 3.0 * t.powi(2);
                    let h11 = t.powi(3) - t.powi(2);
                    h00 * k0.value + h10 * (span * m0) + h01 * k1.value + h11 * (span * m1)
                } else {
                    // Weighted cubic Bezier: solve X(s) = t for the curve
                    // parameter, then evaluate Y(s) with the same handle
                    // weights. w0/w1 are clamped so X'(s) stays strictly
                    // positive and the root is unique on [0, 1].
                    let w0 = self.effective_out_weight(idx_of_pair);
                    let w1 = self.effective_in_weight(idx_of_pair + 1);
                    let x1 = w0;
                    let x2 = 1.0 - w1;
                    let mut lo = 0.0;
                    let mut hi = 1.0;
                    let mut s = t;
                    for _ in 0..16 {
                        let om = 1.0 - s;
                        let x = 3.0 * om * om * s * x1 + 3.0 * om * s * s * x2 + s * s * s;
                        let error = x - t;
                        if error.abs() <= 1e-12 {
                            break;
                        }
                        if error < 0.0 {
                            lo = s;
                        } else {
                            hi = s;
                        }
                        let dx = 3.0 * om * om * x1 + 6.0 * om * s * (x2 - x1) + 3.0 * s * s * w1;
                        s = if dx > 1e-12 {
                            let candidate = s - error / dx;
                            if candidate.is_finite() && candidate > lo && candidate < hi {
                                candidate
                            } else {
                                (lo + hi) * 0.5
                            }
                        } else {
                            (lo + hi) * 0.5
                        };
                    }
                    let om = 1.0 - s;
                    let y0 = k0.value;
                    let y1 = k0.value + (w0 * span) * m0;
                    let y2 = k1.value - (w1 * span) * m1;
                    let y3 = k1.value;
                    om * om * om * y0
                        + 3.0 * om * om * s * y1
                        + 3.0 * om * s * s * y2
                        + s * s * s * y3
                }
            }
        }
    }

    /// Serializes the curve into Nuke TCL syntax, e.g. `"{curve x1 0 x10 100}"`.
    /// Emits `l`/`k` mode tokens for non-smooth interpolation and formats
    /// integer-valued floats without trailing decimal noise.
    ///
    /// Output is byte-identical to the previous format when every key uses
    /// automatic tangents (`in_slope.is_none() && out_slope.is_none() &&
    /// !broken`). Custom tangents on `Smooth` keys emit `s<val>` (unified) or
    /// `s<in> t<out>` (broken) tokens after the key's value.
    pub fn to_nuke_tcl(&self) -> String {
        if self.keys.is_empty() {
            return String::new();
        }
        let mut out = String::from("{curve");
        for (i, key) in self.keys.iter().enumerate() {
            let incoming_slope = key.in_slope.filter(|slope| slope.is_finite());
            let incoming_weight = key.in_weight.filter(|weight| weight.is_finite());
            let custom_non_smooth_incoming = key.interp != InterpMode::Smooth
                && (incoming_slope.is_some() || incoming_weight.is_some());
            // Legacy keys keep their prefix interpolation token untouched.
            if !custom_non_smooth_incoming {
                match key.interp {
                    InterpMode::Linear => out.push_str(" l"),
                    InterpMode::Constant => out.push_str(" k"),
                    InterpMode::Smooth => {}
                }
            }
            out.push_str(&format!(
                " x{} {}",
                format_curve_scalar(key.frame),
                format_curve_scalar(key.value)
            ));
            // Non-smooth keys also emit their outgoing Bezier weight so it
            // round-trips through the parser unchanged (interp stays Linear/
            // Constant).
            if key.interp != InterpMode::Smooth {
                if let Some(weight) = key.out_weight.filter(|weight| weight.is_finite()) {
                    out.push_str(&format!(
                        " v{}",
                        format_curve_scalar(weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT))
                    ));
                }
            }
            if key.interp == InterpMode::Smooth {
                if key.in_slope.is_some() || key.out_slope.is_some() || key.broken {
                    if !key.broken && key.in_slope == key.out_slope {
                        if let Some(s) = key.out_slope {
                            out.push_str(&format!(" s{}", format_curve_scalar(s)));
                        }
                    } else if key.broken
                        && key.in_slope.is_none()
                        && let Some(out_slope) = key.out_slope
                    {
                        // A lone outgoing token keeps the incoming tangent automatic.
                        out.push_str(&format!(" t{}", format_curve_scalar(out_slope)));
                    } else {
                        let in_s = self.effective_in_slope(i);
                        let out_s = self.effective_out_slope(i);
                        out.push_str(&format!(
                            " s{} t{}",
                            format_curve_scalar(in_s),
                            format_curve_scalar(out_s)
                        ));
                    }
                }
                if let Some(weight) = key.in_weight.filter(|weight| weight.is_finite()) {
                    out.push_str(&format!(
                        " u{}",
                        format_curve_scalar(weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT))
                    ));
                }
                if let Some(weight) = key.out_weight.filter(|weight| weight.is_finite()) {
                    out.push_str(&format!(
                        " v{}",
                        format_curve_scalar(weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT))
                    ));
                }
            } else if custom_non_smooth_incoming {
                // The incoming tangent of a non-smooth key still shapes the
                // preceding smooth segment. Emit the mode as a postfix token
                // so a preceding smooth key is not reclassified by the parser,
                // then emit the incoming slope/weight and reset the parser's
                // pending interpolation mode for the next key.
                match key.interp {
                    InterpMode::Linear => out.push_str(" l"),
                    InterpMode::Constant => out.push_str(" k"),
                    InterpMode::Smooth => {}
                }
                if let Some(slope) = incoming_slope {
                    out.push_str(&format!(" s{}", format_curve_scalar(slope)));
                }
                if let Some(weight) = incoming_weight {
                    out.push_str(&format!(
                        " u{}",
                        format_curve_scalar(weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT))
                    ));
                }
                out.push_str(" s");
            }
        }
        out.push('}');
        out
    }
}

/// Formats a scalar curve value cleanly: integer-valued floats lose their
/// trailing `.0`, other values keep a bounded fractional part.
fn format_curve_scalar(value: f64) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    if value.fract() == 0.0 && value.abs() < 1e12 {
        return format!("{:.0}", value);
    }
    let text = format!("{:.6}", value);
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// Generic data travelling bottom-up from a node to its consumers.
#[derive(Debug, Clone)]
pub struct Packet {
    data: TypeMap,
    /// Caller-supplied estimate of the heavy payload bytes this packet pins.
    ///
    /// The kernel cannot inspect cartridge types, so cartridges stamp this
    /// (e.g. a raster's dense tile bytes) and the RAM cache uses it to bound
    /// memory. Cloning preserves the estimate; `clear` resets it.
    estimated_bytes: usize,
}

impl Default for Packet {
    fn default() -> Self {
        Self::new()
    }
}

impl Packet {
    /// Creates an empty packet.
    pub fn new() -> Self {
        Self {
            data: TypeMap::new(),
            estimated_bytes: 0,
        }
    }

    /// Creates an empty packet with room for `capacity` values.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            data: TypeMap::with_capacity(capacity),
            estimated_bytes: 0,
        }
    }

    /// Inserts a value, returning the previous value of the same type, if any.
    pub fn insert<T: Any + Send + Sync + Clone>(&mut self, value: T) -> Option<T> {
        self.data.insert(value)
    }

    /// Borrows the value of type `T`.
    pub fn get<T: Any + Send + Sync + Clone>(&self) -> Option<&T> {
        self.data.get()
    }

    /// Mutably borrows the value of type `T`.
    pub fn get_mut<T: Any + Send + Sync + Clone>(&mut self) -> Option<&mut T> {
        self.data.get_mut()
    }

    /// Removes and returns the value of type `T`.
    pub fn remove<T: Any + Send + Sync + Clone>(&mut self) -> Option<T> {
        self.data.remove()
    }

    /// Returns `true` if the packet holds a value of type `T`.
    pub fn contains<T: Any + Send + Sync + Clone>(&self) -> bool {
        self.data.contains::<T>()
    }

    /// Number of values in the packet.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the packet holds no values.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Drops every value from the packet.
    pub fn clear(&mut self) {
        self.data.clear();
        self.estimated_bytes = 0;
    }

    /// Estimated heavy-payload bytes carried by this packet.
    pub fn estimated_bytes(&self) -> usize {
        self.estimated_bytes
    }

    /// Records the estimated heavy-payload bytes carried by this packet.
    pub fn set_estimated_bytes(&mut self, bytes: usize) {
        self.estimated_bytes = bytes;
    }

    /// Builder-style [`Self::set_estimated_bytes`].
    pub fn with_estimated_bytes(mut self, bytes: usize) -> Self {
        self.set_estimated_bytes(bytes);
        self
    }
}

/// Render context travelling top-down from the viewer into the DAG.
#[derive(Debug, Clone)]
pub struct EvalContext {
    data: TypeMap,
}

impl Default for EvalContext {
    fn default() -> Self {
        Self::new()
    }
}

impl EvalContext {
    /// Creates an empty context.
    pub fn new() -> Self {
        Self {
            data: TypeMap::new(),
        }
    }

    /// Inserts a value, returning the previous value of the same type, if any.
    pub fn insert<T: Any + Send + Sync + Clone>(&mut self, value: T) -> Option<T> {
        self.data.insert(value)
    }

    /// Borrows the value of type `T`.
    pub fn get<T: Any + Send + Sync + Clone>(&self) -> Option<&T> {
        self.data.get()
    }

    /// Mutably borrows the value of type `T`.
    pub fn get_mut<T: Any + Send + Sync + Clone>(&mut self) -> Option<&mut T> {
        self.data.get_mut()
    }

    /// Removes and returns the value of type `T`.
    pub fn remove<T: Any + Send + Sync + Clone>(&mut self) -> Option<T> {
        self.data.remove()
    }

    /// Returns `true` if the context holds a value of type `T`.
    pub fn contains<T: Any + Send + Sync + Clone>(&self) -> bool {
        self.data.contains::<T>()
    }

    /// The requested frame time, if one was provided.
    pub fn time(&self) -> Option<f64> {
        self.get::<Time>().map(|time| time.0)
    }

    /// The requested viewer, if one was provided.
    pub fn view(&self) -> Option<&str> {
        self.get::<View>().map(|view| view.0.as_str())
    }

    /// The live knobs of the node currently being evaluated, if injected.
    pub fn knobs(&self) -> Option<&KnobTable> {
        self.get::<KnobTable>()
    }

    /// The kernel's memory governor, if injected.
    ///
    /// Cartridges allocating tile buffers reserve from this governor so the
    /// kernel can enforce its cap before the allocator runs.
    pub fn governor(&self) -> Option<&MemoryGovernor> {
        self.get::<MemoryGovernor>()
    }

    /// The requested Viewer crop, if one was provided.
    pub fn viewport_roi(&self) -> Option<ViewportRoi> {
        self.get::<ViewportRoi>().copied()
    }

    /// Whether the Viewer permits culling tiles outside the output format.
    pub fn clip_output_to_format(&self) -> bool {
        self.get::<ClipOutputToFormat>().is_some()
    }

    /// Directory of the active project.
    pub fn project_dir(&self) -> Option<&std::path::Path> {
        self.get::<ProjectDir>().map(|dir| dir.0.as_path())
    }

    /// The active project format, if one was provided.
    pub fn project_format(&self) -> Option<ProjectFormat> {
        self.get::<ProjectFormat>().copied()
    }

    /// The requested proxy scale, defaulting to `1.0` (full resolution) when
    /// absent so every existing pull defaults to `1:1`.
    pub fn proxy_scale(&self) -> f32 {
        let scale = ProxyScale::sanitized(self.get::<ProxyScale>().map_or(1.0, |s| s.0));
        // Treat values in the legacy hash's full-resolution tolerance as 1:1
        // in evaluation too, so different pixels cannot share that hash.
        if (scale - 1.0).abs() <= 1e-6 {
            1.0
        } else {
            scale
        }
    }
}

/// Errors a cartridge can report without tearing down the kernel.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum NodeError {
    /// An input the node cannot operate without was not supplied.
    #[error("missing required input `{0}`")]
    MissingInput(&'static str),

    /// A knob value was rejected (wrong range, unparsable expression, ...).
    #[error("invalid knob `{knob}`: {reason}")]
    InvalidKnob {
        /// Name of the offending knob.
        knob: String,
        /// Why the value was rejected.
        reason: String,
    },

    /// A memory reservation would push the kernel past its cap.
    #[error("memory limit exceeded: requested {requested} bytes, {available} available")]
    MemoryExceeded {
        /// Bytes the caller asked for.
        requested: usize,
        /// Bytes still available when the request was made.
        available: usize,
    },

    /// The requested node is not in the graph.
    #[error("unknown node {0}")]
    UnknownNode(u64),

    /// A node with this id is already in the graph.
    #[error("node {0} already exists")]
    NodeAlreadyExists(u64),

    /// Connecting the two nodes would close a loop in the DAG.
    #[error("connecting node {from} to node {to} would create a cycle")]
    CycleDetected {
        /// Upstream node of the rejected edge.
        from: u64,
        /// Downstream node of the rejected edge.
        to: u64,
    },

    /// The node has no cartridge attached, so it cannot be evaluated.
    #[error("node {0} has no cartridge implementation")]
    NoImplementation(u64),

    /// A newer render was requested; this evaluation is stale.
    #[error("render preempted by a newer request")]
    Preempted,

    /// The node's own code panicked; captured by the airbag in the kernel.
    #[error("node panicked during evaluation: {0}")]
    Panic(String),

    /// The node's state could not be written back to `.nk` syntax.
    #[error("serialization failed: {0}")]
    Serialization(String),

    /// Any other cartridge-specific failure.
    #[error("{0}")]
    Other(String),

    /// A non-graph operation (e.g. disk write) failed.
    #[error("execution failed: {0}")]
    ExecutionFailed(String),

    /// A cooperative cancellation flag stopped an in-flight operation.
    #[error("operation cancelled")]
    Cancelled,
}

/// The cartridge contract implemented by every node.
///
/// The kernel never inspects a node's internals; it only calls these two
/// methods. Implementations are registered at compile time via `inventory`.
pub trait NodeTrait: Send + Sync {
    /// Pulls data from `inputs`, using `ctx` for render state, and returns the
    /// resulting packet. Must not mutate the node.
    fn evaluate(&self, ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError>;

    /// Contributes a fingerprint of external input state to this render's cache key.
    fn cache_salt(&self, _knobs: &KnobTable, _project_dir: Option<&std::path::Path>) -> u64 {
        0
    }

    /// Declares which connected input ports to pull and the `EvalContext` for
    /// each port.
    ///
    /// Defaults to pulling all connected ports with `ctx` unchanged. Cartridges
    /// that only read some inputs (a `Switch`) override this to skip the
    /// inactive branch, and time-warping cartridges (a `TimeOffset`) rewrite the
    /// context for the port they request.
    fn upstream_inputs(
        &self,
        ctx: &EvalContext,
        connected_ports: &[PortId],
    ) -> Vec<(PortId, EvalContext)> {
        connected_ports
            .iter()
            .map(|&port| (port, ctx.clone()))
            .collect()
    }

    /// Writes the node's state back into `.nk` / TCL syntax.
    fn serialize_to_tcl(&self) -> String;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_round_trips_values_by_type() {
        let mut packet = Packet::new();
        assert!(packet.is_empty());

        packet.insert(42u32);
        packet.insert("pixels".to_string());

        assert_eq!(packet.get::<u32>(), Some(&42));
        assert_eq!(packet.get::<String>().map(String::as_str), Some("pixels"));
        assert_eq!(packet.get::<f32>(), None);
        assert_eq!(packet.len(), 2);

        assert_eq!(packet.remove::<u32>(), Some(42));
        assert!(!packet.contains::<u32>());
    }

    #[test]
    fn eval_context_exposes_render_state() {
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.5));
        ctx.insert(View("main".to_string()));

        assert_eq!(ctx.time(), Some(1.5));
        assert_eq!(ctx.view(), Some("main"));
    }

    #[test]
    fn proxy_scale_defaults_to_full_and_sanitizes_context_values() {
        let mut ctx = EvalContext::new();
        assert_eq!(ctx.proxy_scale(), 1.0);
        for (value, expected) in [
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
            (1.5, 1.0),
            (0.0, 0.1),
            (0.25, 0.25),
        ] {
            ctx.insert(ProxyScale(value));
            assert_eq!(ctx.proxy_scale(), expected);
        }
        assert_eq!(ProxyScale::scale_dim(65, 0.5), 33);
        assert_eq!(ProxyScale::scale_dim(1, 0.25), 1);
    }

    #[test]
    fn type_map_blackboards_are_thread_safe_cloneable_and_removable() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Packet>();
        assert_send_sync::<EvalContext>();
        assert_send_sync::<TypeMap>();

        let mut packet = Packet::new();
        packet.insert(7u32);
        packet.insert("shared".to_string());

        let cloned = packet.clone();
        assert_eq!(cloned.get::<u32>(), Some(&7));
        assert_eq!(cloned.get::<String>().map(String::as_str), Some("shared"));

        // Mutating the clone leaves the original untouched.
        let mut cloned = cloned;
        cloned.insert(9u32);
        assert_eq!(cloned.get::<u32>(), Some(&9));
        assert_eq!(packet.get::<u32>(), Some(&7));

        // Removal still works after a clone, on both copies independently.
        assert_eq!(cloned.remove::<u32>(), Some(9));
        assert!(!cloned.contains::<u32>());
        assert_eq!(packet.remove::<u32>(), Some(7));
        assert!(!packet.contains::<u32>());
        assert_eq!(packet.get::<String>().map(String::as_str), Some("shared"));

        let mut ctx = EvalContext::new();
        ctx.insert(Time(3.0));
        let mut ctx_clone = ctx.clone();
        ctx_clone.insert(Time(4.0));
        assert_eq!(ctx.time(), Some(3.0));
        assert_eq!(ctx_clone.time(), Some(4.0));
        assert_eq!(ctx_clone.remove::<Time>().map(|time| time.0), Some(4.0));
        assert!(ctx_clone.time().is_none());
        assert_eq!(ctx.time(), Some(3.0));
    }

    #[test]
    fn hermite_two_key_auto_matches_smoothstep_and_custom_slopes_bend_curve() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(11.0, 100.0, InterpMode::Smooth);

        // Auto Smooth on two keys matches classic smoothstep exactly.
        for f in [1.0, 3.0, 6.0, 11.0] {
            let t = (f - 1.0) / 10.0;
            let smoothstep = t * t * (3.0 - 2.0 * t);
            assert!(
                (curve.evaluate(f) - 100.0 * smoothstep).abs() < 1e-12,
                "auto smooth at {f}: {} vs {}",
                curve.evaluate(f),
                100.0 * smoothstep
            );
        }

        // A positive out_slope on the first key bends the midpoint above linear.
        curve.set_key_slopes(0, None, Some(50.0), false);
        assert!(curve.evaluate(6.0) > 50.0, "positive out_slope bends up");

        // A negative out_slope on the first key bends the midpoint below linear.
        curve.set_key_slopes(0, None, Some(-50.0), false);
        assert!(curve.evaluate(6.0) < 50.0, "negative out_slope bends down");
    }

    #[test]
    fn broken_tangents_create_sharp_corner_at_shared_keyframe() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 50.0, InterpMode::Smooth);
        curve.set_key(11.0, 0.0, InterpMode::Smooth);

        // Break the middle key: steep positive in, steep negative out.
        assert!(curve.set_key_slopes(1, Some(2.0), Some(-2.0), true));
        assert!(curve.keys[1].broken);

        // Left segment departs from middle key with slope 2.0 (evaluating just
        // after the key on the left segment uses out_slope of key 0, but the
        // right segment evaluates just before the key using in_slope of key 1).
        // The key itself is a sharp corner: incoming 2.0, outgoing -2.0.
        let epsilon = 1e-6;
        let left_val = curve.evaluate(5.0 - epsilon);
        let right_val = curve.evaluate(5.0 + epsilon);
        assert!(
            (left_val - 50.0).abs() < 1e-3 && (right_val - 50.0).abs() < 1e-3,
            "both sides meet at the key: {left_val} {right_val}"
        );
    }

    #[test]
    fn auto_slope_prevents_overshoot_at_local_extrema_and_flows_through_monotonic_middle() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(5.0, 100.0, InterpMode::Smooth); // local peak
        curve.set_key(11.0, 0.0, InterpMode::Smooth);

        // Local peak/valley: auto slope is 0.0 to prevent overshoot.
        assert_eq!(curve.auto_slope(1), 0.0);

        // Monotonic middle key: auto slope is the secant between neighbors.
        let mut mono = AnimationCurve::new();
        mono.set_key(1.0, 0.0, InterpMode::Smooth);
        mono.set_key(5.0, 50.0, InterpMode::Smooth);
        mono.set_key(11.0, 100.0, InterpMode::Smooth);
        assert!((mono.auto_slope(1) - 10.0).abs() < 1e-9);

        // Endpoints always return 0.0.
        assert_eq!(mono.auto_slope(0), 0.0);
        assert_eq!(mono.auto_slope(2), 0.0);
        assert_eq!(mono.auto_slope(99), 0.0);
    }

    #[test]
    fn to_nuke_tcl_preserves_legacy_format_and_emits_unified_and_broken_slopes() {
        // Legacy auto-tangent curve: byte-identical to old format.
        let mut legacy = AnimationCurve::new();
        legacy.set_key(1.0, 0.0, InterpMode::Smooth);
        legacy.set_key(11.0, 100.0, InterpMode::Smooth);
        assert_eq!(legacy.to_nuke_tcl(), "{curve x1 0 x11 100}");

        // Linear key still emits bare `l` token, no slope tokens.
        let mut linear = AnimationCurve::new();
        linear.set_key(1.0, 10.0, InterpMode::Linear);
        linear.set_key(11.0, 20.0, InterpMode::Linear);
        assert_eq!(linear.to_nuke_tcl(), "{curve l x1 10 l x11 20}");

        // Unified custom slope: `s<val>` after the value.
        let mut unified = AnimationCurve::new();
        unified.set_key(1.0, 0.0, InterpMode::Smooth);
        unified.set_key_slopes(0, None, Some(5.0), false);
        unified.set_key(11.0, 100.0, InterpMode::Smooth);
        let tcl = unified.to_nuke_tcl();
        assert!(tcl.contains(" s5"), "unified slope emits s5, got: {tcl}");

        // Broken tangents: `s<in> t<out>`.
        let mut broken = AnimationCurve::new();
        broken.set_key(1.0, 0.0, InterpMode::Smooth);
        assert!(broken.set_key_slopes(0, Some(2.0), Some(-3.0), true));
        broken.set_key(11.0, 100.0, InterpMode::Smooth);
        let tcl = broken.to_nuke_tcl();
        assert!(
            tcl.contains(" s2 t-3"),
            "broken tangents emit s2 t-3, got: {tcl}"
        );
    }

    #[test]
    fn weighted_bezier_one_third_matches_hermite_and_heavy_weights_hold_endpoints() {
        let mut unweighted = AnimationCurve::new();
        unweighted.set_key(1.0, 0.0, InterpMode::Smooth);
        unweighted.set_key(11.0, 100.0, InterpMode::Smooth);

        let mut one_third = unweighted.clone();
        assert!(one_third.set_key_weights(0, None, Some(DEFAULT_BEZIER_WEIGHT)));
        assert!(one_third.set_key_weights(1, Some(DEFAULT_BEZIER_WEIGHT), None));
        for step in 0..=20 {
            let frame = 1.0 + step as f64 * 0.5;
            let expected = unweighted.evaluate(frame);
            let actual = one_third.evaluate(frame);
            assert!(
                (expected - actual).abs() < 1e-12,
                "one-third weights must match Hermite at frame {frame}: {actual} vs {expected}"
            );
        }

        let mut flat = AnimationCurve::new();
        flat.set_key(1.0, 0.0, InterpMode::Smooth);
        flat.set_key(11.0, 1.0, InterpMode::Smooth);
        assert!(flat.set_key_slopes(0, Some(0.0), Some(0.0), false));
        assert!(flat.set_key_slopes(1, Some(0.0), Some(0.0), false));

        let mut heavy = flat.clone();
        assert!(heavy.set_key_weights(0, None, Some(0.85)));
        assert!(heavy.set_key_weights(1, Some(0.85), None));

        let unweighted_low = flat.evaluate(3.0);
        let heavy_low = heavy.evaluate(3.0);
        assert!(
            heavy_low < unweighted_low - 0.02,
            "heavy weights should hug 0 earlier: {heavy_low} vs {unweighted_low}"
        );
        let unweighted_high = flat.evaluate(9.0);
        let heavy_high = heavy.evaluate(9.0);
        assert!(
            heavy_high > unweighted_high + 0.02,
            "heavy weights should hug 1 earlier: {heavy_high} vs {unweighted_high}"
        );

        let mut previous = heavy.evaluate(1.0);
        for step in 1..=20 {
            let frame = 1.0 + step as f64 * 0.5;
            let value = heavy.evaluate(frame);
            assert!(value.is_finite(), "weighted Bezier must stay finite");
            assert!(
                value > previous,
                "weighted Bezier must be strictly monotonic at frame {frame}: {value} vs {previous}"
            );
            previous = value;
        }
    }

    #[test]
    fn to_nuke_tcl_omits_default_weights_and_emits_u_v_tokens() {
        let mut unweighted = AnimationCurve::new();
        unweighted.set_key(1.0, 0.0, InterpMode::Smooth);
        unweighted.set_key(11.0, 100.0, InterpMode::Smooth);
        let legacy = unweighted.to_nuke_tcl();
        assert_eq!(legacy, "{curve x1 0 x11 100}");
        assert!(!legacy.contains(" u"));
        assert!(!legacy.contains(" v"));

        let mut weighted = AnimationCurve::new();
        weighted.set_key(1.0, 0.0, InterpMode::Smooth);
        weighted.set_key(11.0, 100.0, InterpMode::Smooth);
        assert!(weighted.set_key_weights(0, Some(f64::NAN), Some(0.7)));
        assert!(weighted.set_key_weights(1, Some(0.6), None));
        let tcl = weighted.to_nuke_tcl();
        assert!(tcl.contains(" v0.7"), "out weight emits v0.7, got: {tcl}");
        assert!(tcl.contains(" u0.6"), "in weight emits u0.6, got: {tcl}");
        assert_eq!(
            weighted.effective_in_weight(0),
            DEFAULT_BEZIER_WEIGHT,
            "non-finite weights sanitize to the default"
        );
    }

    #[test]
    fn non_smooth_key_preserves_incoming_weight_through_tcl_round_trip() {
        let mut legacy = AnimationCurve::new();
        legacy.set_key(1.0, 0.0, InterpMode::Smooth);
        legacy.set_key(11.0, 100.0, InterpMode::Linear);
        assert_eq!(legacy.to_nuke_tcl(), "{curve x1 0 l x11 100}");

        let mut weighted = legacy.clone();
        assert!(weighted.set_key_weights(1, Some(0.75), None));
        assert!(weighted.set_key_slopes(1, Some(4.0), None, false));
        let tcl = weighted.to_nuke_tcl();
        assert!(
            tcl.contains(" u0.75"),
            "expected in-weight token, got: {tcl}"
        );
        assert!(tcl.contains(" s4"), "expected in-slope token, got: {tcl}");
        assert!(tcl.contains(" x11 100"), "expected key coordinates: {tcl}");

        let mut non_finite = legacy;
        assert!(non_finite.set_key_weights(1, Some(f64::NAN), None));
        assert!(non_finite.set_key_slopes(1, Some(f64::INFINITY), None, false));
        assert_eq!(
            non_finite.to_nuke_tcl(),
            "{curve x1 0 l x11 100}",
            "non-finite incoming weights/slopes keep legacy output"
        );
    }
}
