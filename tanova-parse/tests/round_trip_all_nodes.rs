//! Full 32-node `.nk`/`.tnv` round-trip suite.
//!
//! Every cartridge in `CONTEXT_MENU_KINDS` must parse with non-default knobs,
//! survive graph export/re-import, and preserve animation curves (including
//! multi-channel knobs and broken tangents).

use tanova_kernel::{Dag, KnobValue};
use tanova_parse::load_nk_into_dag;

/// Every kind in `CONTEXT_MENU_KINDS`, in menu order.
const ALL_KINDS: &[&str] = &[
    "Read",
    "Constant",
    "CheckerBoard2",
    "Grade",
    "Colorspace",
    "CubeLUT",
    "ColorCorrect",
    "Clamp",
    "Saturation",
    "Invert",
    "Premult",
    "Unpremult",
    "Shuffle",
    "Transform",
    "Reformat",
    "Crop",
    "Blur",
    "Merge2",
    "Switch",
    "TimeOffset",
    "FrameHold",
    "Write",
    "Viewer",
    "Dot",
    "BackdropNode",
    "Mirror",
    "Ramp",
    "Roto",
    "CornerPin2D",
    "Defocus",
    "Glow",
    "ChromaKey",
];

/// Classes that produce pixels without consuming an input.
const GENERATORS: &[&str] = &[
    "Root",
    "Constant",
    "Read",
    "BackdropNode",
    "StickyNote",
    "CheckerBoard2",
    "ColorBars",
    "ColorWheel",
    "Ramp",
];

/// Non-default knob line for each kind (kind -> knob line).
fn non_default_knob(kind: &str) -> &'static str {
    match kind {
        "Read" => r#"file "/tmp/plate.%04d.exr""#,
        "Constant" => "color {1 0 0 1}",
        "CheckerBoard2" => "boxsize 32",
        "Grade" => "multiply 0.5",
        "Colorspace" => r#"in_space "Linear" out_space "sRGB""#,
        "CubeLUT" => r#"file "/tmp/lut.cube""#,
        "ColorCorrect" => "r 0.5",
        "Clamp" => "black 0.1",
        "Saturation" => "amount 0.5",
        "Invert" => r#"channels "rgb""#,
        "Premult" => r#"alpha "rgba.alpha""#,
        "Unpremult" => r#"alpha "rgba.alpha""#,
        "Shuffle" => "out \"rgba\"",
        "Transform" => "translate {10 5}",
        "Reformat" => r#"resize "width""#,
        "Crop" => "reformat true",
        "Blur" => "size 8",
        "Merge2" => "mix 0.75",
        "Switch" => "which 1",
        "TimeOffset" => "time_offset 5",
        "FrameHold" => "first_frame 10",
        "Write" => r#"file "/tmp/out.exr""#,
        "Viewer" => "",
        "Dot" => r#"label "dot""#,
        "BackdropNode" => r#"label "group""#,
        "Mirror" => "flip true",
        "Ramp" => r#"ramp_type "radial""#,
        "Roto" => r#"output "rgba""#,
        "CornerPin2D" => "invert true",
        "Defocus" => "defocus 8",
        "Glow" => "tolerance 0.25",
        "ChromaKey" => "screen_gain 1.5",
        _ => "",
    }
}

fn input_count(kind: &str) -> usize {
    if kind == "Merge2" {
        3
    } else if GENERATORS.contains(&kind) {
        0
    } else {
        1
    }
}

/// Builds a `.nk` script with all 32 kinds wired in sequence, each carrying a
/// non-default knob. Generators get `inputs 0`; everything else pulls the
/// shared Constant as its input.
fn build_all_kinds_script() -> String {
    let mut out = String::new();
    // Seed a Constant to use as the shared input for every non-generator.
    out.push_str("Constant {\n inputs 0\n name Constant1\n color {1 0 0 1}\n}\n");
    out.push_str("set N1 [stack 0]\n");

    for kind in ALL_KINDS.iter().filter(|k| **k != "Constant") {
        // `skip(1)` because Constant is already the seed.
        let inputs = input_count(kind);
        for _ in 0..inputs {
            out.push_str("push $N1\n");
        }
        let knob = non_default_knob(kind);
        if knob.is_empty() {
            out.push_str(&format!("{kind} {{\n inputs {inputs}\n name {kind}1\n}}\n"));
        } else {
            out.push_str(&format!(
                "{kind} {{\n inputs {inputs}\n name {kind}1\n {knob}\n}}\n"
            ));
        }
        out.push_str(&format!("set N{id} [stack 0]\n", id = kind_hash(kind)));
    }
    out
}

/// Stable per-kind id so `set` variable names don't collide.
fn kind_hash(kind: &str) -> usize {
    let mut h: usize = 0;
    for b in kind.bytes() {
        h = h.wrapping_mul(31).wrapping_add(b as usize);
    }
    h % 10000
}

#[test]
fn all_32_context_menu_kinds_parse_with_non_default_knobs() {
    tanova_nodes::ensure_linked();
    let script = build_all_kinds_script();
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(&script, &mut dag).expect("all 32 kinds must load");

    // Every kind appears exactly once.
    let mut seen: Vec<&str> = Vec::new();
    for node in &parsed.nodes {
        if seen.iter().any(|s| **s == node.class) {
            panic!("duplicate kind {kind:?}", kind = node.class);
        }
        seen.push(node.class.as_str());
    }
    assert_eq!(seen.len(), ALL_KINDS.len(), "all 32 kinds must be present");

    // Every node carries its non-default knob.
    for kind in ALL_KINDS.iter() {
        let knob = non_default_knob(kind);
        if knob.is_empty() {
            continue;
        }
        let (knob_name, _) = knob.split_once(char::is_whitespace).unwrap_or((knob, ""));
        let knob_name = knob_name.trim();
        let name = format!("{kind}1");
        let node = parsed
            .nodes
            .iter()
            .find(|n| n.name.as_deref() == Some(name.as_str()))
            .expect("{kind} node should exist");
        assert!(
            node.knobs.contains_key(knob_name),
            "{kind} missing non-default knob {knob_name}"
        );
    }

    // Graph round-trips through export/re-import without losing nodes.
    let exported = dag.export_to_tcl();
    for kind in ALL_KINDS {
        assert!(
            exported.contains(kind),
            "exported script must contain {kind}"
        );
    }

    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    assert_eq!(
        reparsed.nodes.len(),
        ALL_KINDS.len(),
        "all nodes survive round-trip"
    );
}

#[test]
fn wired_topology_viewer_dot_backdrop_disabled_round_trip() {
    tanova_nodes::ensure_linked();
    let script = r#"
Constant {
 inputs 0
 name Constant1
 color {1 0 0 1}
}
set N1 [stack 0]
Dot {
 inputs 1
 name Dot1
 label "dot"
}
set N2 [stack 0]
push $N2
Grade {
 inputs 1
 name Grade1
 multiply 0.5
}
set N3 [stack 0]
push $N3
Viewer {
 inputs 1
 name Viewer1
}
set N4 [stack 0]
BackdropNode {
 inputs 0
 name Backdrop1
 label "group"
 disable true
}
set N5 [stack 0]
"#;

    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("script should load");

    let constant = parsed.names["Constant1"];
    let dot = parsed.names["Dot1"];
    let grade = parsed.names["Grade1"];
    let viewer = parsed.names["Viewer1"];
    let backdrop = parsed.names["Backdrop1"];

    // Topology: Constant -> Dot -> Grade -> Viewer.
    let _dot_node = dag.node(dot).expect("dot node");
    let dot_parsed = parsed
        .nodes
        .iter()
        .find(|n| n.id == dot)
        .expect("dot parsed");
    assert_eq!(dot_parsed.inputs, 1, "Dot has one input port");
    let dot_edges: Vec<_> = dag.edges().filter(|e| e.to_node == dot).collect();
    assert_eq!(dot_edges.len(), 1);
    assert_eq!(dot_edges[0].from_node, constant);

    let _grade_node = dag.node(grade).expect("grade node");
    let grade_edges: Vec<_> = dag.edges().filter(|e| e.to_node == grade).collect();
    assert_eq!(grade_edges.len(), 1);
    assert_eq!(grade_edges[0].from_node, dot);

    let _viewer_node = dag.node(viewer).expect("viewer node");
    let viewer_edges: Vec<_> = dag.edges().filter(|e| e.to_node == viewer).collect();
    assert_eq!(viewer_edges.len(), 1);
    assert_eq!(viewer_edges[0].from_node, grade);
    assert_eq!(
        parsed.stack_top,
        Some(viewer),
        "Viewer is on top of the stack"
    );

    // BackdropNode is disabled and never pushes to the stack.
    let bd_node = dag.node(backdrop).expect("backdrop node");
    assert!(bd_node.disabled, "BackdropNode is disabled");

    // Export/re-import preserves topology and disabled state.
    let exported = dag.export_to_tcl();
    assert!(exported.contains("Dot {"));
    assert!(exported.contains("Viewer {"));
    assert!(exported.contains("disable true"));
    assert!(exported.contains("push $N"));

    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    let round_viewer = reparsed.names["Viewer1"];
    assert_eq!(reparsed.viewer_target, Some(round_viewer));
    let round_backdrop = reparsed.names["Backdrop1"];
    let round_bd = round.node(round_backdrop).expect("round-tripped backdrop");
    assert!(round_bd.disabled, "disabled state survives round-trip");

    // Viewer resolves by name and by `#id`.
    assert_eq!(parsed.resolve("Viewer1"), Some(viewer));
    assert_eq!(parsed.resolve(&format!("#{}", viewer.0)), Some(viewer));
}

#[test]
fn multi_channel_animation_and_broken_tangents_round_trip() {
    tanova_nodes::ensure_linked();

    // A Color knob with four animated channels, one of them static, and a
    // Float knob with broken tangents.
    let script = r#"
Constant {
 inputs 0
 name Constant1
 color {{curve x1 0 x10 1} {curve x1 0 x10 0.5} {curve x1 0 x10 0.25} {curve x1 1 x10 1}}
 format_width 640
 format_height 480
}
set N1 [stack 0]
Grade {
 inputs 1
 name Grade1
 multiply {curve x1 0 s0 x10 1 t0}
}
push $N1
set N2 [stack 0]
"#;

    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("script should load");

    let constant = parsed.names["Constant1"];
    let grade = parsed.names["Grade1"];

    // Constant.color is a multi-channel animated knob: 4 curves.
    let const_node = parsed
        .nodes
        .iter()
        .find(|n| n.id == constant)
        .expect("constant parsed");
    let color_curves = const_node.curves.get("color").expect("color has curves");
    assert_eq!(color_curves.len(), 4, "four channels of color curves");
    for (i, curve) in color_curves.iter().enumerate() {
        assert_eq!(curve.len(), 2, "channel {i} has two keys");
        assert_eq!(curve.keys[0].frame, 1.0, "channel {i} first key at frame 1");
        assert_eq!(
            curve.keys[1].frame, 10.0,
            "channel {i} second key at frame 10"
        );
    }
    // Evaluated at frame 1.0: [0, 0, 0, 1].
    let evaluated = dag
        .node(constant)
        .expect("constant in dag")
        .evaluated_knobs_at(1.0);
    assert_eq!(
        evaluated.get("color"),
        Some(&KnobValue::Color([0.0, 0.0, 0.0, 1.0])),
        "color evaluates to [0, 0, 0, 1] at frame 1"
    );

    // Grade.multiply has broken tangents: s0 at key 1, t0 at key 2.
    let grade_node = parsed
        .nodes
        .iter()
        .find(|n| n.id == grade)
        .expect("grade parsed");
    let multiply_curves = grade_node
        .curves
        .get("multiply")
        .expect("multiply has curves");
    assert_eq!(multiply_curves.len(), 1, "single float curve");
    let curve = &multiply_curves[0];
    assert_eq!(curve.len(), 2, "two keys");
    assert!(
        curve.keys[0].broken || curve.keys[0].out_slope.is_some(),
        "first key has outgoing tangent"
    );
    assert!(
        curve.keys[1].broken || curve.keys[1].in_slope.is_some(),
        "second key has incoming tangent"
    );

    // Export/re-import preserves curves (including broken tangents).
    let exported = dag.export_to_tcl();
    assert!(
        exported.contains("curve"),
        "exported script contains curve data"
    );
    assert!(
        exported.contains("s0") || exported.contains("t0"),
        "exported script preserves tangent tokens"
    );

    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    let round_constant = reparsed
        .nodes
        .iter()
        .find(|n| n.class == "Constant")
        .expect("round-tripped constant");
    let round_color = round_constant
        .curves
        .get("color")
        .expect("color curves survive round-trip");
    assert_eq!(round_color.len(), 4, "four channels survive round-trip");
    for (i, curve) in round_color.iter().enumerate() {
        assert_eq!(curve.len(), 2, "channel {i} keeps two keys");
    }
    let round_evaluated = round
        .node(round_constant.id)
        .expect("round-tripped constant in dag")
        .evaluated_knobs_at(1.0);
    assert_eq!(
        round_evaluated.get("color"),
        Some(&KnobValue::Color([0.0, 0.0, 0.0, 1.0])),
        "color evaluates identically after round-trip"
    );

    let round_grade = reparsed
        .nodes
        .iter()
        .find(|n| n.class == "Grade")
        .expect("round-tripped grade");
    let round_multiply = round_grade
        .curves
        .get("multiply")
        .expect("multiply curve survives round-trip");
    assert_eq!(round_multiply.len(), 1);
    assert_eq!(round_multiply[0].len(), 2, "two keys survive round-trip");
}
