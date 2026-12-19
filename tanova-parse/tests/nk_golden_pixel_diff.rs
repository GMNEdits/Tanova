//! Golden `.nk` reference-script pixel-diff regressions.
//!
//! Each case parses a complete Nuke-style script through
//! [`load_nk_into_dag`], evaluates it with [`Dag::evaluate_pull`], asserts
//! recorded golden RGBA values, then exports the graph, reloads it, and
//! re-evaluates it to prove the script round-trips pixel-identically.

use tanova_kernel::{Dag, EvalContext, MemoryGovernor, NodeId, RenderEpoch, Time};
use tanova_parse::{InterpMode, ParsedScript, load_nk_into_dag};
use tanova_render::Raster2D;

const GOVERNOR_BYTES: usize = 64 * 1024 * 1024;

fn load(script: &str) -> (Dag, ParsedScript) {
    tanova_nodes::ensure_linked();
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("golden .nk script should load");
    (dag, parsed)
}

fn evaluate(dag: &mut Dag, target: NodeId, frame: f64) -> Raster2D {
    let mut ctx = EvalContext::new();
    ctx.insert(Time(frame));
    let packet = dag
        .evaluate_pull(
            target,
            &ctx,
            &MemoryGovernor::new(GOVERNOR_BYTES),
            &RenderEpoch::new(),
            0,
        )
        .expect("golden target should evaluate");
    packet
        .get::<Raster2D>()
        .cloned()
        .expect("golden target should produce a Raster2D")
}

fn reload(dag: &Dag) -> (Dag, NodeId) {
    let exported = dag.export_to_tcl();
    let mut reloaded = Dag::new();
    let parsed =
        load_nk_into_dag(&exported, &mut reloaded).expect("exported golden script should reload");
    let target = parsed
        .viewer_target
        .expect("exported golden script should contain a Viewer");
    (reloaded, target)
}

fn assert_close(label: &str, actual: [f32; 4], expected: [f32; 4], tolerance: f32) {
    for channel in 0..4 {
        assert!(
            (actual[channel] - expected[channel]).abs() <= tolerance,
            "{label} channel {channel}: {} vs {} (tol {tolerance})",
            actual[channel],
            expected[channel]
        );
    }
}

fn assert_reload_parity(
    dag: &mut Dag,
    original: &Raster2D,
    frame: f64,
    coords: &[(i32, i32)],
    label: &str,
) {
    let (mut reloaded, target) = reload(dag);
    let rerendered = evaluate(&mut reloaded, target, frame);
    for &(x, y) in coords {
        let before = original.sample_rgba(x, y);
        let after = rerendered.sample_rgba(x, y);
        for channel in 0..4 {
            assert!(
                (before[channel] - after[channel]).abs() <= 1e-5,
                "{label} export-reload drift at ({x}, {y}) channel {channel}: {} vs {}",
                before[channel],
                after[channel]
            );
        }
    }
}

fn assert_finite(label: &str, raster: &Raster2D, coords: &[(i32, i32)]) {
    for &(x, y) in coords {
        let pixel = raster.sample_rgba(x, y);
        assert!(
            pixel.iter().all(|value| value.is_finite()),
            "{label} produced a non-finite pixel at ({x}, {y}): {pixel:?}"
        );
    }
}

#[test]
fn golden_nk_premult_grade_and_merge2_blend_pipeline() {
    let script = r#"
Constant {
 inputs 0
 name PlateA
 color {0.6 0.3 0.2 0.5}
 format_width 8
 format_height 8
}
set N1 [stack 0]
Constant {
 inputs 0
 name PlateB
 color {0.2 0.4 0.8 0.6}
 format_width 8
 format_height 8
}
set N2 [stack 0]
Constant {
 inputs 0
 name PlateC
 color {0.1 0.9 0.3 0.4}
 format_width 8
 format_height 8
}
set N3 [stack 0]
Constant {
 inputs 0
 name PlateD
 color {0.9 0.1 0.5 0.7}
 format_width 8
 format_height 8
}
set N4 [stack 0]
Constant {
 inputs 0
 name PlateE
 color {0.3 0.3 0.3 0.8}
 format_width 8
 format_height 8
}
set N5 [stack 0]
Constant {
 inputs 0
 name MaskPlate
 color {0 0 0 0.4}
 format_width 8
 format_height 8
}
set N6 [stack 0]
push $N1
Grade {
 inputs 1
 name GradeA
 gain {1.2 0.9 1.1 1}
 offset {0.05 0.02 0 0}
 unpremult true
}
set N7 [stack 0]
push $N7
Premult {
 inputs 1
 name PremultA
}
set N8 [stack 0]
push $N8
Unpremult {
 inputs 1
 name UnpremultA
}
set N9 [stack 0]
push $N2
push $N9
Merge2 {
 inputs 2
 name MergeOver
 operation "over"
 bbox "union"
 mix 1
}
set N10 [stack 0]
push $N3
push $N10
Merge2 {
 inputs 2
 name MergeHard
 operation "hard-light"
 bbox "B"
 mix 0.8
}
set N11 [stack 0]
push $N4
push $N11
Merge2 {
 inputs 2
 name MergeSoft
 operation "soft-light"
 bbox "A"
 mix 0.6
}
set N12 [stack 0]
push $N6
push $N5
push $N12
Merge2 {
 inputs 2+1
 name MergeDiff
 operation "difference"
 bbox "intersection"
 mix 1
 invert_mask true
}
set N13 [stack 0]
push $N13
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let raster = evaluate(&mut dag, target, 1.0);
    let coords = [(0, 0), (3, 4), (7, 7)];
    // The whole 8x8 canvas is uniform, so every probe shares one golden.
    let golden = [0.445_410_6, 0.845_644_9, 0.777_422_7, 0.441_120_03];
    assert_finite("premult/merge pipeline", &raster, &coords);
    for &(x, y) in &coords {
        assert_close(
            &format!("premult/merge ({x}, {y})"),
            raster.sample_rgba(x, y),
            golden,
            1e-3,
        );
    }
    assert_reload_parity(&mut dag, &raster, 1.0, &coords, "premult/merge pipeline");
}

#[test]
fn golden_nk_spatial_blur_glow_transform_and_corner_pin_filters() {
    let script = r#"
CheckerBoard2 {
 inputs 0
 name Checker1
 boxsize 16
 color0 {0.05 0.1 0.8 1}
 color1 {0.9 0.6 0.1 1}
 format_width 64
 format_height 64
}
set N1 [stack 0]
push $N1
Transform {
 inputs 1
 name Xform1
 translate {2 1 0 1}
 scale 0.85
 rotate 0
 center {32 32 0 1}
 filter "lanczos4"
}
set N2 [stack 0]
push $N2
Blur {
 inputs 1
 name Blur1
 size 3
}
set N3 [stack 0]
push $N3
Glow {
 inputs 1
 name Glow1
 tolerance 0.6
 brightness 1.1
 size 4
 mix 1
}
set N4 [stack 0]
push $N4
CornerPin2D {
 inputs 1
 name Pin1
 to1 {0 0 0 0}
 to2 {64 0 0 0}
 to3 {60 64 0 0}
 to4 {4 64 0 0}
 filter "cubic"
}
set N5 [stack 0]
push $N5
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let raster = evaluate(&mut dag, target, 1.0);
    let coords = [(8, 8), (32, 32), (56, 56), (63, 0)];
    let goldens = [
        [0.042_792_384, 0.085_584_77, 0.747_308_97, 0.809_243_56],
        [0.110_017, 0.129_918_93, 0.868_365_3, 0.999_999_76],
        [0.048_142_742, 0.096_285_485, 0.907_092_8, 0.930_631_34],
        [
            -0.000_000_316,
            -0.000_000_211,
            -0.000_000_035,
            0.000_000_283,
        ],
    ];
    assert_finite("spatial filter pipeline", &raster, &coords);
    for (&(x, y), golden) in coords.iter().zip(goldens) {
        assert_close(
            &format!("spatial ({x}, {y})"),
            raster.sample_rgba(x, y),
            golden,
            1e-3,
        );
    }
    assert_reload_parity(&mut dag, &raster, 1.0, &coords, "spatial filter pipeline");
}

#[test]
fn golden_nk_colorspace_logc3_and_acescg_round_trip_pipeline() {
    let script = r#"
Constant {
 inputs 0
 name LinearPlate
 color {0.18 0.4 0.8 1}
 format_width 4
 format_height 4
}
set N1 [stack 0]
push $N1
Colorspace {
 inputs 1
 name ToLogC3
 in_space "Linear"
 out_space "LogC3"
 mix 1
}
set N2 [stack 0]
push $N2
Colorspace {
 inputs 1
 name LogC3ToAces
 in_space "LogC3"
 out_space "ACEScg"
 mix 1
}
set N3 [stack 0]
push $N3
Colorspace {
 inputs 1
 name BackToLinear
 in_space "ACEScg"
 out_space "Linear"
 mix 1
}
set N4 [stack 0]
push $N4
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let raster = evaluate(&mut dag, target, 1.0);
    let coords = [(0, 0), (2, 2)];
    let linear = [0.18, 0.4, 0.8, 1.0];
    assert_finite("colorspace pipeline", &raster, &coords);
    for &(x, y) in &coords {
        assert_close(
            &format!("colorspace round-trip ({x}, {y})"),
            raster.sample_rgba(x, y),
            linear,
            1e-3,
        );
    }
    assert_reload_parity(&mut dag, &raster, 1.0, &coords, "colorspace pipeline");
}

#[test]
fn golden_nk_chromakey_and_roto_garbage_matte_comp() {
    let script = r#"
CheckerBoard2 {
 inputs 0
 name ChromaPlate
 boxsize 32
 color0 {0.05 0.70 0.15 1}
 color1 {0.9 0.1 0.1 1}
 format_width 64
 format_height 64
}
set N1 [stack 0]
Roto {
 inputs 0
 name GarbageMask
 roto_data "v1|s:1:1@2,34,0,0,0,0;30,34,0,0,0,0;30,62,0,0,0,0;2,62,0,0,0,0"
 output "alpha"
 feather 0
 opacity 1
 invert false
 format_width 64
 format_height 64
}
set N2 [stack 0]
push $N2
push $N1
ChromaKey {
 inputs 1+1
 name Key1
 screen_color {0.05 0.70 0.15 1}
 screen_gain 1
 screen_balance 0.5
 clip_black 0
 clip_white 1
 dilate 0
 softness 0
 despill 1
 despill_bias 0.5
 premultiply true
 view "final"
 mask_mode "cut_inside"
}
set N3 [stack 0]
Constant {
 inputs 0
 name BlueBackdrop
 color {0.1 0.2 0.9 1}
 format_width 64
 format_height 64
}
set N4 [stack 0]
push $N3
push $N4
Merge2 {
 inputs 2
 name Comp1
 operation "over"
 bbox "union"
 mix 1
}
set N5 [stack 0]
push $N5
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let raster = evaluate(&mut dag, target, 1.0);
    let coords = [(16, 16), (48, 16), (16, 48), (48, 48)];
    // Inside the roto garbage matte the green screen keys out and the blue
    // backdrop shows; outside the matte the red checker square is kept.
    let goldens = [
        [0.1, 0.2, 0.9, 1.0],
        [0.9, 0.1, 0.1, 1.0],
        [0.1, 0.2, 0.9, 1.0],
        [0.1, 0.2, 0.9, 1.0],
    ];
    assert_finite("chroma/roto comp", &raster, &coords);
    for (&(x, y), golden) in coords.iter().zip(goldens) {
        assert_close(
            &format!("chroma/roto ({x}, {y})"),
            raster.sample_rgba(x, y),
            golden,
            1e-3,
        );
    }
    assert_reload_parity(&mut dag, &raster, 1.0, &coords, "chroma/roto comp");
}

#[test]
fn golden_nk_temporal_switch_timeoffset_framehold_and_bezier_curves() {
    let script = r#"
Constant {
 inputs 0
 name TimePlate
 color {{curve x1 0 l x40 1} {curve x1 0.25 x40 0.25} {curve x1 0.5 x40 0.5} 1}
 format_width 4
 format_height 4
}
set N1 [stack 0]
push $N1
Grade {
 inputs 1
 name TimeGrade
 multiply {curve k x1 1 k x10 2 k x25 3 k x40 4}
}
set N2 [stack 0]
push $N2
Grade {
 inputs 1
 name TimeGain
 gain {{curve x1 1 s0.02 x40 2} {curve x1 1 s0.03 t-0.01 x40 2} 1 1}
}
set N3 [stack 0]
push $N3
TimeOffset {
 inputs 1
 name TimeShift
 time_offset 9
}
set N4 [stack 0]
push $N4
FrameHold {
 inputs 1
 name TimeHold
 first_frame 1
}
set N5 [stack 0]
push $N5
push $N3
Switch {
 inputs 2
 name TimeSwitch
 which 0
}
set N6 [stack 0]
push $N6
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let coords = [(0, 0), (2, 2)];

    // The linear color ramp exercises Linear keys.
    let constant = parsed
        .nodes
        .iter()
        .find(|node| node.curves.contains_key("color"))
        .expect("TimePlate color animation");
    let color_curves = constant.curves.get("color").expect("color curves");
    assert_eq!(color_curves.len(), 4, "four color channels");
    assert!(
        color_curves[0]
            .keys
            .iter()
            .all(|key| key.interp == InterpMode::Linear),
        "red ramp must be linear"
    );

    // The multiply curve exercises Constant keys.
    let grade = parsed
        .nodes
        .iter()
        .find(|node| node.curves.contains_key("multiply"))
        .expect("TimeGrade multiply animation");
    let multiply = grade.curves.get("multiply").expect("multiply curves");
    assert_eq!(multiply.len(), 1, "single float curve");
    assert!(
        multiply[0]
            .keys
            .iter()
            .all(|key| key.interp == InterpMode::Constant),
        "multiply must hold each key constantly"
    );
    assert_eq!(multiply[0].keys.len(), 4, "four constant keys");

    // The gain curve exercises unified `s<val>` and broken `s<in> t<out>`.
    let gains = parsed
        .nodes
        .iter()
        .find(|node| node.curves.contains_key("gain"))
        .expect("TimeGain animation");
    let gain_curves = gains.curves.get("gain").expect("gain curves");
    assert_eq!(gain_curves.len(), 4, "four gain channels");
    let unified = &gain_curves[0].keys[0];
    assert_eq!(unified.in_slope, Some(0.02), "unified s<val> in");
    assert_eq!(unified.out_slope, Some(0.02), "unified s<val> out");
    assert!(!unified.broken, "unified slope must not be broken");
    let broken = &gain_curves[1].keys[0];
    assert_eq!(broken.in_slope, Some(0.03), "broken s<in> slope");
    assert_eq!(broken.out_slope, Some(-0.01), "broken t<out> slope");
    assert!(broken.broken, "t<out> must mark the tangent broken");

    let (mut reloaded, reloaded_target) = reload(&dag);
    // Constant multiply holds each key, while the animated colour/gain remap
    // and the TimeOffset/FrameHold/Switch chain shape frames 1-40.
    let goldens = [
        (1.0_f64, [0.0, 0.25, 0.5, 1.0]),
        (10.0, [0.286_544_6, 0.270_482_48, 0.5, 1.0]),
        (25.0, [2.142_782_2, 0.817_250_8, 1.0, 1.0]),
        (40.0, [8.0, 2.0, 2.0, 1.0]),
    ];
    for (frame, golden) in goldens {
        let raster = evaluate(&mut dag, target, frame);
        assert_finite("temporal pipeline", &raster, &coords);
        for &(x, y) in &coords {
            assert_close(
                &format!("temporal f={frame} ({x}, {y})"),
                raster.sample_rgba(x, y),
                golden,
                1e-3,
            );
        }
        let rerendered = evaluate(&mut reloaded, reloaded_target, frame);
        for &(x, y) in &coords {
            let before = raster.sample_rgba(x, y);
            let after = rerendered.sample_rgba(x, y);
            for channel in 0..4 {
                assert!(
                    (before[channel] - after[channel]).abs() <= 1e-5,
                    "temporal reload drift at frame {frame} ({x}, {y}) channel {channel}: {} vs {}",
                    before[channel],
                    after[channel]
                );
            }
        }
    }
}

#[test]
fn golden_nk_noise_hue_grain_and_stmap_pipeline() {
    let script = r#"
Noise {
 inputs 0
 name NoisePlate
 type "turbulence"
 size 8
 zoffset 2.5
 octaves 2
 lacunarity 2
 gain 0.5
 gamma 1
 color {0.9 0.2 0.1 1}
 bg_color {0.1 0.3 0.6 1}
 output "rgba"
 replace true
 format_width 16
 format_height 16
 invert_mask false
 mix 1
}
set N1 [stack 0]
push $N1
HueShift {
 inputs 1
 name NoiseGrade
 range_mode "all"
 hue_rotation 90
 saturation 0.9
 brightness 1.05
 target_hue 120
 hue_width 60
 hue_softness 30
 min_saturation 0
 unpremult false
 invert_mask false
 mix 1
}
set N2 [stack 0]
push $N2
Grain {
 inputs 1
 name GrainPass
 preset "custom"
 seed 23
 animate false
 size 1.5
 intensity 0.08
 red_intensity 1
 green_intensity 1
 blue_intensity 1
 saturation 1
 shadows 1
 midtones 1
 highlights 0.5
 black_level 0
 apply_only_through_alpha false
 invert_mask false
 mix 1
}
set N3 [stack 0]
Ramp {
 inputs 0
 name WarpMap
 p0 {0 0 0 0}
 p1 {16 16 0 0}
 color0 {0.25 0.75 0 1}
 color1 {0.75 0.25 0 1}
 ramp_type "linear"
 format_width 16
 format_height 16
}
set N4 [stack 0]
push $N3
STMap {
 inputs 2
 name WarpPass
 uv_channels "rg"
 flip_v false
 unpremult_uv false
 filter "bilinear"
 edge_mode "black"
 invert_mask false
 mix 1
}
set N5 [stack 0]
push $N5
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let raster = evaluate(&mut dag, target, 1.0);
    let coords = [(0, 0), (3, 5), (8, 8), (12, 2), (15, 15)];
    let goldens = [
        [0.630_651_8, 0.253_292_02, 0.528_555_6, 1.0],
        [0.494_631_14, 0.411_913_45, 0.281_939_03, 1.0],
        [0.590_427_6, 0.639_432_2, 0.321_685_82, 1.0],
        [0.516_931_06, 0.568_865_66, 0.295_840_92, 1.0],
        [0.482_713_6, 0.371_228_28, 0.373_067_62, 1.0],
    ];
    assert_finite("noise/hue/grain/stmap pipeline", &raster, &coords);
    for (&(x, y), golden) in coords.iter().zip(goldens) {
        assert_close(
            &format!("noise pipeline ({x}, {y})"),
            raster.sample_rgba(x, y),
            golden,
            1e-3,
        );
    }
    assert_reload_parity(&mut dag, &raster, 1.0, &coords, "noise pipeline");
}

#[test]
fn roto_v2_hole_and_shutter_round_trip_exactly() {
    let script = r#"
Roto {
 inputs 0
 name ShutterMatte
 roto_data {v2|s+:1a:1@8,8,0,0,0,0;40,8,0,0,0,0;40,40,0,0,0,0;8,40,0,0,0,0/2@20,8,0,0,0,0;52,8,0,0,0,0;52,40,0,0,0,0;20,40,0,0,0,0|s-:1:1@25,20,0,0,0,0;33,20,0,0,0,0;33,28,0,0,0,0;25,28,0,0,0,0}
 motion_blur true
 shutter 1.0
 shutter_samples 7
 format_width 64
 format_height 64
}
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.viewer_target.expect("source Viewer target");
    let source = evaluate(&mut dag, target, 1.5);

    let (mut restored, reloaded_target) = reload(&dag);
    let before = dag.node(target).expect("source Roto");
    let after = restored.node(reloaded_target).expect("reloaded Roto");
    for knob in ["roto_data", "motion_blur", "shutter", "shutter_samples"] {
        assert_eq!(before.knobs.get(knob), after.knobs.get(knob), "{knob}");
    }

    assert_eq!(source.sample_rgba(23, 24)[3], 1.0);
    assert_eq!(source.sample_rgba(28, 24)[3], 0.0);
    let trail = source.sample_rgba(10, 24)[3];
    assert!(trail > 0.0 && trail < 1.0, "shutter trail: {trail}");

    let result = evaluate(&mut restored, reloaded_target, 1.5);
    assert_eq!(source.bbox, result.bbox);
    for y in source.bbox.min_y..source.bbox.max_y {
        for x in source.bbox.min_x..source.bbox.max_x {
            assert_eq!(
                source.sample_rgba(x, y),
                result.sample_rgba(x, y),
                "({x}, {y})"
            );
        }
    }
}

#[test]
fn golden_nk_text_expression_renders_distinct_frames_and_reloads() {
    let script = r#"
Text {
 inputs 0
 name Slate
 text {{=F[frame]}}
 font "bitmap"
 size 16
 color {1 0.9 0.2 1}
 box_enabled false
 shadow false
 pos_x 0.05
 pos_y 0.25
 anchor "bottom_left"
 align "left"
 opacity 1
 line_spacing 1.3
 letter_spacing 1
 output "rgba"
 format_width 240
 format_height 96
 invert_mask false
 mix 1
}
set N1 [stack 0]
push $N1
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    assert_eq!(
        parsed
            .nodes
            .iter()
            .find(|node| node.name.as_deref() == Some("Slate"))
            .and_then(|node| node.expressions.get("text")),
        Some(&"F[frame]".to_string()),
        "Text.text expression must parse as a live string expression"
    );
    let (mut reloaded, reloaded_target) = reload(&dag);

    let mut frame_pixels = Vec::new();
    for frame in [1.0_f64, 5.0] {
        let raster = evaluate(&mut dag, target, frame);
        let rerendered = evaluate(&mut reloaded, reloaded_target, frame);
        let mut ink = 0usize;
        let mut checksum = 0.0f64;
        for y in raster.bbox.min_y..raster.bbox.max_y {
            for x in raster.bbox.min_x..raster.bbox.max_x {
                let before = raster.sample_rgba(x, y);
                let after = rerendered.sample_rgba(x, y);
                assert!(
                    before.iter().all(|value| value.is_finite()),
                    "non-finite Text pixel at frame {frame} ({x}, {y}): {before:?}"
                );
                for channel in 0..4 {
                    assert!(
                        (before[channel] - after[channel]).abs() <= 1e-5,
                        "Text reload drift at frame {frame} ({x}, {y}) channel {channel}: {} vs {}",
                        before[channel],
                        after[channel]
                    );
                }
                if before[3] > 0.0 {
                    ink += 1;
                    let weight = f64::from(x * 131 + y * 17);
                    checksum += f64::from(before[0]) * weight + f64::from(before[3]);
                }
            }
        }
        assert!(ink > 0, "Text frame {frame} must produce visible ink");
        frame_pixels.push(checksum);
    }
    assert!(
        (frame_pixels[0] - frame_pixels[1]).abs() > 1e-3,
        "frame-dependent text must render distinct frames: {frame_pixels:?}"
    );

    // Fixed pixel checks catch font/layout drift: at size 16 the top-left
    // cell of the second glyph is empty for `1` but inked for `5` at frame 5.
    let frame_one = evaluate(&mut dag, target, 1.0);
    let frame_five = evaluate(&mut dag, target, 5.0);
    assert_close(
        "text frame 1 F glyph",
        frame_one.sample_rgba(13, 30),
        [1.0, 0.9, 0.2, 1.0],
        1e-6,
    );
    assert_close(
        "text frame 1 glyph 1 top row",
        frame_one.sample_rgba(26, 38),
        [0.0, 0.0, 0.0, 0.0],
        1e-6,
    );
    assert_close(
        "text frame 5 glyph 5 top row",
        frame_five.sample_rgba(26, 38),
        [1.0, 0.9, 0.2, 1.0],
        1e-6,
    );
}

#[test]
fn golden_nk_merge2_also_merge_routes_custom_aov_to_shuffle() {
    let script = r#"
Constant {
 inputs 0
 name Background
 color {0.1 0.2 0.3 1}
 format_width 16
 format_height 16
}
set N1 [stack 0]
Constant {
 inputs 0
 name Foreground
 color {0.25 0.1 0.1 1}
 format_width 16
 format_height 16
}
set N2 [stack 0]
push $N2
push $N2
Copy {
 inputs 2
 name TagAov
 from0 "red"
 to0 "spec.R"
 bbox "B"
 mix 1
}
set N3 [stack 0]
push $N3
push $N1
Merge2 {
 inputs 2
 name MergeAov
 operation "over"
 bbox "union"
 also_merge "all"
 mix 1
}
set N4 [stack 0]
push $N4
Shuffle {
 inputs 1
 name ShowAov
 red "spec.R"
 green "spec.R"
 blue "spec.R"
 alpha "white"
}
set N5 [stack 0]
push $N5
Viewer {
 inputs 1
 name Viewer1
}
"#;
    let (mut dag, parsed) = load(script);
    let target = parsed.resolve("Viewer1").expect("Viewer1");
    let raster = evaluate(&mut dag, target, 1.0);
    let coords = [(0, 0), (8, 8), (15, 15)];
    let golden = [0.25, 0.25, 0.25, 1.0];
    assert_finite("merge2 also_merge pipeline", &raster, &coords);
    for &(x, y) in &coords {
        assert_close(
            &format!("also_merge ({x}, {y})"),
            raster.sample_rgba(x, y),
            golden,
            1e-6,
        );
    }
    // The custom AOV survives Merge2 with also_merge and reloads verbatim.
    let merge_node = parsed.resolve("MergeAov").expect("MergeAov");
    let merged = evaluate(&mut dag, merge_node, 1.0);
    assert_eq!(
        merged.sample(&tanova_render::Channel::Custom("spec.R".into()), 4, 4),
        0.25,
        "also_merge all must carry A's custom AOV plane"
    );
    assert_reload_parity(&mut dag, &raster, 1.0, &coords, "also_merge pipeline");
}
