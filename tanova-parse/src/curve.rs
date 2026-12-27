//! Nuke-compatible `{curve ...}` animation curves.
//!
//! Parses, evaluates, and serializes Nuke's per-knob keyframe curve syntax.
//! A curve is a frame-sorted list of keyframe samples; each segment
//! interpolates between its two keyframes as smooth (Hermite smoothstep,
//! Nuke's default), linear, or constant (hold).

use tanova_kernel::types::{MAX_BEZIER_WEIGHT, MIN_BEZIER_WEIGHT};
pub use tanova_kernel::{AnimationCurve, InterpMode, Keyframe};

/// Parses Nuke's `{curve ...}` knob syntax into an [`AnimationCurve`].
///
/// Accepts a bare `curve ...` token stream or one wrapped in a single outer
/// pair of braces. Prefix (`{curve l x1 0 x10 1}`) and postfix
/// (`{curve x1 0 l x10 1}`) interpolation flag styles both work. Nuke slope
/// tangent tokens (`s0`, `t1.5`) are skipped gracefully. Returns `None` when
/// the text is not a curve or declares no keyframes.
pub fn parse_nuke_curve(raw: &str) -> Option<AnimationCurve> {
    let mut text = raw.trim();
    if text.starts_with('{') && text.ends_with('}') && text.len() >= 2 {
        text = &text[1..text.len() - 1];
        text = text.trim();
    }
    let rest = text;
    if rest != "curve" && !rest.starts_with("curve ") && !rest.starts_with("curve\t") {
        return None;
    }
    let mut current_interp = InterpMode::Smooth;
    let mut next_frame = 1.0_f64;
    let mut curve = AnimationCurve::new();
    for token in rest.split_whitespace().skip(1) {
        let bytes = token.as_bytes();
        match token {
            "l" | "L" => {
                current_interp = InterpMode::Linear;
                if let Some(last) = curve.keys.last_mut() {
                    last.interp = InterpMode::Linear;
                }
            }
            "k" | "K" => {
                current_interp = InterpMode::Constant;
                if let Some(last) = curve.keys.last_mut() {
                    last.interp = InterpMode::Constant;
                }
            }
            "s" | "S" | "c" | "C" => current_interp = InterpMode::Smooth,
            _ => {
                if matches!(bytes.first(), Some(b'x') | Some(b'X')) {
                    if let Ok(frame) = token[1..].parse::<f64>() {
                        next_frame = frame;
                    }
                }
                // Nuke custom slope tangent tokens: `s<val>` sets both incoming
                // and outgoing slopes (unified), `t<val>` sets only the outgoing
                // slope and marks the handles as broken.
                if token.len() > 1 && matches!(bytes[0], b's' | b'S' | b't' | b'T') {
                    if let Ok(slope) = token[1..].parse::<f64>() {
                        if slope.is_finite() {
                            if let Some(last) = curve.keys.last_mut() {
                                match bytes[0] {
                                    b's' | b'S' => {
                                        last.in_slope = Some(slope);
                                        last.out_slope = Some(slope);
                                        last.broken = false;
                                    }
                                    b't' | b'T' => {
                                        last.out_slope = Some(slope);
                                        last.broken = true;
                                    }
                                    _ => {}
                                }
                            }
                            continue;
                        }
                    }
                }
                // Custom cubic Bezier horizontal handle weights:
                // `u<val>` sets the incoming weight, `v<val>` the outgoing.
                if token.len() > 1 && matches!(bytes[0], b'u' | b'U' | b'v' | b'V') {
                    if let Ok(weight) = token[1..].parse::<f64>() {
                        if weight.is_finite() {
                            if let Some(last) = curve.keys.last_mut() {
                                let clamped = weight.clamp(MIN_BEZIER_WEIGHT, MAX_BEZIER_WEIGHT);
                                match bytes[0] {
                                    b'u' | b'U' => last.in_weight = Some(clamped),
                                    b'v' | b'V' => last.out_weight = Some(clamped),
                                    _ => {}
                                }
                            }
                            continue;
                        }
                    }
                }
                if let Ok(value) = token.parse::<f64>() {
                    curve.set_key(next_frame, value, current_interp);
                    next_frame += 1.0;
                    // An interpolation flag applies to the keyframe it precedes;
                    // after consuming the key's value, reset to Smooth so the
                    // next key defaults to Nuke's smooth interpolation.
                    current_interp = InterpMode::Smooth;
                }
            }
        }
    }
    if curve.is_empty() { None } else { Some(curve) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_parse_evaluate_and_tcl_round_trip() {
        let curve = parse_nuke_curve("{curve x1 0 x11 100}").expect("curve parses");
        assert_eq!(curve.len(), 2);
        assert_eq!(curve.evaluate(1.0), 0.0);
        assert_eq!(curve.evaluate(11.0), 100.0);
        assert_eq!(curve.evaluate(6.0), 50.0);
        assert_eq!(curve.evaluate(-5.0), 0.0);
        assert_eq!(curve.evaluate(50.0), 100.0);

        let linear = parse_nuke_curve("{curve l x1 10 x11 20}").expect("linear parses");
        assert_eq!(linear.keys[0].interp, InterpMode::Linear);
        assert_eq!(linear.evaluate(3.5), 12.5);

        let smooth = parse_nuke_curve("{curve x1 10 x11 20}").expect("smooth parses");
        assert_eq!(smooth.evaluate(3.5), 11.5625);

        let constant = parse_nuke_curve("{curve k x1 5 x10 25}").expect("constant parses");
        assert_eq!(constant.evaluate(9.9), 5.0);
        assert_eq!(constant.evaluate(10.0), 25.0);

        let slope = parse_nuke_curve("{curve x1 0 s0 x20 100 t0}").expect("slope tokens parse");
        assert_eq!(slope.len(), 2);

        // Postfix interpolation flag updates the key just pushed.
        let postfix = parse_nuke_curve("{curve x1 0 l x10 1}").expect("postfix flag parses");
        assert_eq!(postfix.keys[0].interp, InterpMode::Linear);
        assert_eq!(postfix.keys[1].interp, InterpMode::Linear);

        // set_key / remove_key / has_key_at / keyframe_times.
        let mut c = AnimationCurve::new();
        c.set_key(1.0, 0.0, InterpMode::Smooth);
        c.set_key(11.0, 100.0, InterpMode::Smooth);
        assert!(c.has_key_at(1.0));
        assert!(!c.has_key_at(5.0));
        c.set_key(1.0, 99.0, InterpMode::Linear); // overwrite in place
        assert_eq!(c.len(), 2);
        assert_eq!(c.keys[0].value, 99.0);
        assert_eq!(c.keys[0].interp, InterpMode::Linear);
        assert!(c.remove_key(11.0));
        assert!(!c.remove_key(999.0));
        assert_eq!(c.len(), 1);
        assert_eq!(c.keyframe_times(), vec![1]);

        // Non-finite frames or values are ignored.
        let mut bad = AnimationCurve::new();
        bad.set_key(f64::NAN, 1.0, InterpMode::Smooth);
        bad.set_key(1.0, f64::INFINITY, InterpMode::Smooth);
        assert!(bad.is_empty());

        // TCL round trip.
        let tcl = curve.to_nuke_tcl();
        let round_tripped = parse_nuke_curve(&tcl).expect("round trip parses");
        assert_eq!(round_tripped, curve);

        // from_constant is a single key at frame 1.0.
        let constant_curve = AnimationCurve::from_constant(42.0);
        assert_eq!(constant_curve.len(), 1);
        assert_eq!(constant_curve.evaluate(1.0), 42.0);
        assert_eq!(constant_curve.keyframe_times(), vec![1]);
    }

    #[test]
    fn parse_nuke_curve_rejects_non_curves() {
        assert_eq!(parse_nuke_curve(""), None);
        assert_eq!(parse_nuke_curve("x1 0 x10 100"), None);
        assert_eq!(parse_nuke_curve("{0.2 0.4 0.6 1}"), None);
        assert_eq!(parse_nuke_curve("{curve}"), None);
        assert_eq!(parse_nuke_curve("not a curve at all"), None);
    }

    #[test]
    fn round_trip_unified_flat_and_broken_tangents_through_nuke_tcl() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Linear);
        curve.set_key(5.0, 50.0, InterpMode::Smooth); // auto smooth, no slope tokens
        curve.set_key_slopes(1, Some(0.0), Some(0.0), false); // flat s0
        curve.set_key(11.0, 100.0, InterpMode::Smooth);
        assert!(curve.set_key_slopes(2, None, Some(1.5), false)); // unified custom s1.5
        curve.set_key(21.0, 0.0, InterpMode::Smooth);
        assert!(curve.set_key_slopes(3, Some(2.0), Some(-1.5), true)); // broken s2 t-1.5

        let tcl = curve.to_nuke_tcl();
        let round_tripped = parse_nuke_curve(&tcl).expect("round trip parses");

        assert_eq!(round_tripped.len(), curve.len());
        for (i, (a, b)) in curve.keys.iter().zip(round_tripped.keys.iter()).enumerate() {
            assert_eq!(a.frame, b.frame, "key {i} frame mismatch");
            assert_eq!(a.value, b.value, "key {i} value mismatch");
            assert_eq!(a.interp, b.interp, "key {i} interp mismatch");
            assert_eq!(a.in_slope, b.in_slope, "key {i} in_slope mismatch");
            assert_eq!(a.out_slope, b.out_slope, "key {i} out_slope mismatch");
            assert_eq!(a.broken, b.broken, "key {i} broken mismatch");
        }

        // Sampled values match within 1e-6 across the full frame range.
        for f in [1.0, 5.0, 11.0, 21.0, 3.0, 7.0, 16.0] {
            assert!(
                (curve.evaluate(f) - round_tripped.evaluate(f)).abs() < 1e-6,
                "evaluate mismatch at {f}: {} vs {}",
                curve.evaluate(f),
                round_tripped.evaluate(f)
            );
        }
    }

    #[test]
    fn round_trip_weighted_bezier_tangents_through_nuke_tcl() {
        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(11.0, 100.0, InterpMode::Smooth);
        curve.set_key(21.0, 20.0, InterpMode::Smooth);
        assert!(curve.set_key_slopes(1, Some(5.0), Some(-4.0), true));
        assert!(curve.set_key_weights(0, None, Some(0.75)));
        assert!(curve.set_key_weights(1, Some(0.8), Some(0.2)));
        assert!(curve.set_key_weights(2, Some(0.35), None));

        let tcl = curve.to_nuke_tcl();
        let round_tripped = parse_nuke_curve(&tcl).expect("weighted round trip parses");
        assert_eq!(round_tripped.len(), curve.len());
        for (i, (a, b)) in curve.keys.iter().zip(round_tripped.keys.iter()).enumerate() {
            assert_eq!(a.frame, b.frame, "key {i} frame mismatch");
            assert_eq!(a.value, b.value, "key {i} value mismatch");
            assert_eq!(a.interp, b.interp, "key {i} interp mismatch");
            assert_eq!(a.in_slope, b.in_slope, "key {i} in_slope mismatch");
            assert_eq!(a.out_slope, b.out_slope, "key {i} out_slope mismatch");
            assert_eq!(a.in_weight, b.in_weight, "key {i} in_weight mismatch");
            assert_eq!(a.out_weight, b.out_weight, "key {i} out_weight mismatch");
            assert_eq!(a.broken, b.broken, "key {i} broken mismatch");
        }

        for f in [1.0, 3.0, 6.0, 11.0, 14.0, 19.0, 21.0] {
            assert!(
                (curve.evaluate(f) - round_tripped.evaluate(f)).abs() < 1e-6,
                "evaluate mismatch at {f}: {} vs {}",
                curve.evaluate(f),
                round_tripped.evaluate(f)
            );
        }
    }

    #[test]
    fn non_smooth_key_preserves_incoming_weight_through_tcl_round_trip() {
        let explicit = parse_nuke_curve("{curve x1 0 l x11 100 u0.75}")
            .expect("explicit linear incoming weight parses");
        assert_eq!(explicit.keys[1].interp, InterpMode::Linear);
        assert_eq!(explicit.keys[1].in_weight, Some(0.75));

        let mut curve = AnimationCurve::new();
        curve.set_key(1.0, 0.0, InterpMode::Smooth);
        curve.set_key(11.0, 100.0, InterpMode::Linear);
        assert!(curve.set_key_slopes(1, Some(4.0), Some(4.0), false));
        assert!(curve.set_key_weights(1, Some(0.75), None));

        let tcl = curve.to_nuke_tcl();
        assert!(tcl.contains(" u0.75"), "expected u0.75 token, got: {tcl}");
        assert!(tcl.contains(" s4"), "expected s4 token, got: {tcl}");
        let round_tripped = parse_nuke_curve(&tcl).expect("non-smooth weighted curve parses");
        assert_eq!(round_tripped.keys[0].interp, InterpMode::Smooth);
        assert_eq!(round_tripped.keys[1].interp, InterpMode::Linear);
        assert_eq!(round_tripped.keys[1].in_weight, Some(0.75));
        assert_eq!(round_tripped.keys[1].in_slope, Some(4.0));

        for frame in [1.0, 2.5, 5.0, 8.0, 10.5, 11.0] {
            assert!(
                (curve.evaluate(frame) - round_tripped.evaluate(frame)).abs() < 1e-6,
                "evaluate mismatch at {frame}: {} vs {}",
                curve.evaluate(frame),
                round_tripped.evaluate(frame)
            );
        }
    }

    #[test]
    fn non_smooth_key_preserves_outgoing_weight_through_tcl_round_trip() {
        // A single non-smooth key with a custom outgoing weight must keep its
        // interpolation mode and out_weight through a TCL round trip. Single
        // keys avoid the parser quirk where a later `l`/`k` token reclassifies
        // an earlier key.
        for (interp, frame, value) in [
            (InterpMode::Linear, 5.0, 50.0),
            (InterpMode::Constant, 15.0, 150.0),
        ] {
            let mut curve = AnimationCurve::new();
            curve.set_key(frame, value, interp);
            assert!(curve.set_key_weights(0, None, Some(0.7)));

            let tcl = curve.to_nuke_tcl();
            assert!(
                tcl.contains(" v0.7"),
                "expected v0.7 token for {interp:?}, got: {tcl}"
            );
            let round_tripped =
                parse_nuke_curve(&tcl).expect("non-smooth outgoing weight curve parses");
            assert_eq!(
                round_tripped.keys[0].interp, interp,
                "{interp:?} must survive round trip"
            );
            assert_eq!(
                round_tripped.keys[0].out_weight,
                Some(0.7),
                "out_weight must survive round trip for {interp:?}"
            );
            assert!(
                (curve.evaluate(frame) - round_tripped.evaluate(frame)).abs() < 1e-6,
                "evaluate mismatch at {frame} for {interp:?}"
            );
        }
    }
}
