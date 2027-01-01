//! Full 45-node `.nk`/`.tnv` round-trip suite.
//!
//! Every cartridge in `CONTEXT_MENU_KINDS` must parse with non-default knobs,
//! survive graph export/re-import, and preserve animation curves (including
//! multi-channel knobs and broken tangents).

use tanova_kernel::{Dag, KnobValue, NodeId};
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
    "StickyNote",
    "NoOp",
    "Mirror",
    "Ramp",
    "Roto",
    "RotoPaint",
    "CornerPin2D",
    "Tracker",
    "Defocus",
    "Glow",
    "ChromaKey",
    "Copy",
    "Erode",
    "Keyer",
    "EdgeBlur",
    "Noise",
    "Grain",
    "HueShift",
    "STMap",
    "Text",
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
    "Noise",
    "Text",
];

/// Non-default knob line for each kind (kind -> knob line).
fn non_default_knob(kind: &str) -> &'static str {
    match kind {
        "Read" => r#"file "/tmp/plate.%04d.exr""#,
        "Constant" => "color {1 0 0 1}",
        "CheckerBoard2" => "boxsize 32",
        "Grade" => "multiply 0.5",
        "Colorspace" => r#"out_space "sRGB""#,
        "CubeLUT" => r#"file "/tmp/lut.cube""#,
        "ColorCorrect" => "saturation 0.5",
        "Clamp" => "minimum 0.1",
        "Saturation" => "saturation 0.5",
        "Invert" => r#"channels "rgba""#,
        "Premult" => r#"alpha "depth.Z""#,
        "Unpremult" => r#"alpha "depth.Z""#,
        "Shuffle" => r#"red "blue""#,
        "Transform" => "translate {10 5}",
        "Reformat" => r#"resize "fit""#,
        "Crop" => "reformat true",
        "Blur" => "size 8",
        "Merge2" => "mix 0.75",
        "Switch" => "which 1",
        "TimeOffset" => "time_offset 5",
        "FrameHold" => "first_frame 10",
        "Write" => "file \"/tmp/out.exr\"\n datatype f16\n compression piz",
        "Viewer" => "",
        "Dot" => r#"label "dot""#,
        "BackdropNode" => r#"label "group""#,
        "StickyNote" => "label \"Shot note\\nSecond line\"\n color \"teal\"\n note_font_size 18.0",
        "NoOp" => r#"label "Plate_In""#,
        "Mirror" => "flip true",
        "Ramp" => r#"ramp_type "radial""#,
        "Roto" => "feather 4",
        "RotoPaint" => {
            "paint_data \"p1|1:b:1:s5:0.25,0.5,0.75,1:24:0.5:1:0.25:0,0:4,4;2:c:1:r3,7:0,0,0,0:16:1:0.8:0.5:-8,2:12,12\"\n mix 0.75"
        }
        "CornerPin2D" => "invert true",
        "Tracker" => {
            "transform \"match_move\"\n track1_enable true\n track2_enable true\n track2_ref {200 180 0 0}\n track2 {212.5 176.25 0 0}\n track2_r true\n track2_s true\n track2_confidence 0.875"
        }
        "Defocus" => "defocus 8",
        "Glow" => "tolerance 0.25",
        "ChromaKey" => "screen_gain 1.5",
        "Copy" => "from0 \"red\"\n to0 \"alpha\"\n invert_mask true",
        "Erode" => "mode gaussian\n channels rgba\n size -1.5\n mix 0.75",
        "EdgeBlur" => "channels rgb\n size 4.5\n edge_width 1.5\n edge_mult 0.5\n mix 0.75",
        "Keyer" => {
            "operation \"saturation\"\n range_a 0.2\n range_b 0.6\n range_c 0.8\n range_d 0.95\n invert true"
        }
        "Noise" => "type \"turbulence\"\n zoffset 12.5\n octaves 6",
        "Grain" => "preset \"fine_100\"\n seed 77\n animate false",
        "HueShift" => "range_mode \"selective\"\n hue_rotation 45",
        "STMap" => "uv_channels \"ba\"\n filter \"lanczos4\"\n edge_mode \"mirror\"",
        "Text" => {
            "text \"Slate\"\n font \"serif\"\n font_file \"/tmp/slate.otf\"\n size 36\n color {1 0.5 0 1}\n box_enabled true\n box_color {0 0 0 0.5}\n box_padding 12\n shadow false\n pos_x 0.25\n pos_y 0.75\n anchor \"top_right\"\n align \"center\"\n opacity 0.8\n line_spacing 1.5\n letter_spacing 2\n output \"alpha\"\n format_width 320\n format_height 180\n invert_mask true\n mix 0.5"
        }
        _ => "",
    }
}

fn input_count(kind: &str) -> usize {
    if matches!(kind, "Merge2" | "Copy" | "STMap") {
        3
    } else if matches!(kind, "Erode" | "Keyer" | "EdgeBlur" | "RotoPaint") {
        2
    } else if GENERATORS.contains(&kind) {
        0
    } else {
        1
    }
}

/// Builds a `.nk` script with all 45 kinds wired in sequence, each carrying a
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
fn all_43_context_menu_kinds_parse_with_non_default_knobs() {
    tanova_nodes::ensure_linked();
    let script = build_all_kinds_script();
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(&script, &mut dag).expect("all 45 kinds must load");

    let exported = dag.export_to_tcl();
    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    assert_eq!(parsed.nodes.len(), ALL_KINDS.len());
    assert_eq!(reparsed.nodes.len(), ALL_KINDS.len());

    for kind in ALL_KINDS {
        let name = format!("{kind}1");
        let before = parsed.names[&name];
        let after = reparsed.names[&name];
        let original = dag.node(before).expect("original node");
        let restored = round.node(after).expect("restored node");
        assert_eq!(original.kind, *kind);
        assert_eq!(restored.kind, *kind);
        let knob = non_default_knob(kind);
        if let Some((key, _)) = knob.split_once(char::is_whitespace) {
            let descriptor = tanova_kernel::find_cartridge(kind).expect("registered node");
            let defaults = (descriptor.default_knobs)();
            let default = defaults
                .get(key)
                .expect("fixture uses a real cartridge knob");
            let value = original.knobs.get(key).expect("fixture knob");
            assert_ne!(value, default, "{kind}.{key} must differ from its default");
            assert_eq!(restored.knobs.get(key), Some(value), "{kind}.{key}");
        }
        if *kind == "Write" {
            for (key, value) in [("datatype", "f16"), ("compression", "piz")] {
                let expected = KnobValue::Text(value.into());
                assert_eq!(original.knobs.get(key), Some(&expected));
                assert_eq!(restored.knobs.get(key), Some(&expected));
            }
        }
        if matches!(
            *kind,
            "Copy"
                | "Erode"
                | "Keyer"
                | "EdgeBlur"
                | "StickyNote"
                | "NoOp"
                | "Noise"
                | "Grain"
                | "HueShift"
                | "STMap"
                | "Text"
                | "Tracker"
                | "RotoPaint"
        ) {
            assert_eq!(restored.knobs, original.knobs, "{kind} knob table");
        }
        let original_edges: Vec<_> = dag.edges().filter(|edge| edge.to_node == before).collect();
        let restored_edges: Vec<_> = round.edges().filter(|edge| edge.to_node == after).collect();
        assert_eq!(
            restored_edges.len(),
            original_edges.len(),
            "{kind} input count"
        );
        for edge in original_edges {
            assert_eq!(edge.from_node, parsed.names["Constant1"]);
            assert!(
                restored_edges.iter().any(|candidate| {
                    candidate.from_node == reparsed.names["Constant1"]
                        && candidate.from_port == edge.from_port
                        && candidate.to_port == edge.to_port
                }),
                "{kind} input {:?}",
                edge.to_port
            );
        }
    }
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
    for (source, destination) in [
        ("Constant1", "Dot1"),
        ("Dot1", "Grade1"),
        ("Grade1", "Viewer1"),
    ] {
        let edge = round
            .edges()
            .find(|edge| {
                edge.to_node == reparsed.names[destination]
                    && edge.to_port == tanova_kernel::PortId(0)
            })
            .expect("round-tripped input");
        assert_eq!(edge.from_node, reparsed.names[source]);
    }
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
 multiply {curve x1 0 s2 t-1 x10 1 t0}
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
    assert_eq!(
        round_color, color_curves,
        "channel curves round-trip exactly"
    );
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
    assert_eq!(
        round_multiply, multiply_curves,
        "keys, slopes and break flags round-trip exactly"
    );
}

#[test]
fn tracker_animated_track_curve_round_trips() {
    tanova_nodes::ensure_linked();
    let script = r#"
Constant {
 inputs 0
 name Constant1
 color {1 0 0 1}
}
set N1 [stack 0]
push $N1
Tracker {
 inputs 1
 name Tracker1
 transform "match_move"
 reference_frame {curve x1 1 x10 10}
 track1_enable true
 track1 {{curve x1 128 x10 160} {curve x1 128 x10 116} {curve x1 0 x10 0} {curve x1 0 x10 0}}
 track1_ref {128 128 0 0}
 track1_r true
 track1_s true
 track1_confidence 0.9
}
set N2 [stack 0]
"#;
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("Tracker animation script must load");
    let tracker = parsed.names["Tracker1"];
    let node = dag.node(tracker).expect("Tracker node");
    let track_curves = node.curves.get("track1").expect("track1 curves");
    assert_eq!(track_curves.len(), 4, "four track1 channels");
    assert_eq!(track_curves[0].len(), 2, "x track channel has two keys");
    assert_eq!(track_curves[1].len(), 2, "y track channel has two keys");
    let reference_curves = node
        .curves
        .get("reference_frame")
        .expect("reference_frame curve");
    assert_eq!(reference_curves.len(), 1);
    assert_eq!(reference_curves[0].len(), 2);

    let evaluated = node.evaluated_knobs_at(10.0);
    assert_eq!(
        evaluated.get("track1"),
        Some(&KnobValue::Color([160.0, 116.0, 0.0, 0.0]))
    );
    assert_eq!(
        evaluated.get("reference_frame"),
        Some(&KnobValue::Float(10.0))
    );

    let exported = dag.export_to_tcl();
    assert!(exported.contains("Tracker {"), "exported:\n{exported}");
    assert!(
        exported.contains("track1 { {curve x1 128 x10 160}"),
        "exported:\n{exported}"
    );
    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    let restored = round
        .node(reparsed.names["Tracker1"])
        .expect("restored Tracker");
    assert_eq!(
        restored.curves.get("track1"),
        node.curves.get("track1"),
        "track curve round-trips exactly"
    );
    assert_eq!(
        restored.curves.get("reference_frame"),
        node.curves.get("reference_frame"),
        "reference frame curve round-trips exactly"
    );
    assert_eq!(
        restored.knobs, node.knobs,
        "tracker knobs round-trip exactly"
    );
}

#[test]
fn merge2_also_merge_round_trips_non_default_text() {
    tanova_nodes::ensure_linked();
    let script = r#"
Constant {
 inputs 0
 name Background
 color {0.2 0.4 0.6 1}
 format_width 8
 format_height 8
}
set N1 [stack 0]
Constant {
 inputs 0
 name Foreground
 color {0.8 0.1 0.1 1}
 format_width 8
 format_height 8
}
set N2 [stack 0]
push $N1
push $N2
Merge2 {
 inputs 2
 name MergeAov
 operation "over"
 bbox "union"
 also_merge "all"
 mix 1
}
"#;
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("Merge2 script must load");
    let node = dag.node(parsed.names["MergeAov"]).expect("MergeAov node");
    assert_eq!(
        node.knobs.get("also_merge"),
        Some(&KnobValue::Text("all".into())),
        "also_merge must survive parsing"
    );
    let exported = dag.export_to_tcl();
    assert!(
        exported.contains("also_merge \"all\""),
        "export must serialize non-default also_merge"
    );
    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    let restored = round
        .node(reparsed.names["MergeAov"])
        .expect("restored MergeAov");
    assert_eq!(
        restored.knobs.get("also_merge"),
        Some(&KnobValue::Text("all".into()))
    );
}

/// `RotoPaint` must round-trip with its optional single upstream input and
/// with both `bg`/`bg2` inputs wired, preserving knob values and port indices.
#[test]
fn roto_paint_one_and_two_input_scripts_round_trip() {
    use tanova_kernel::{Edge, PortId};

    tanova_nodes::ensure_linked();
    let paint_data =
        "p1|1:b:1:s5:0.25,0.5,0.75,1:24:0.5:1:0.25:0,0:4,4;2:c:1:a:0,0,0,0:16:1:0.8:0.5:-8,2:12,12";

    for input_count in [1usize, 2] {
        let mut dag = Dag::new();
        dag.add_node(NodeId(1), "Constant").expect("first Constant");
        dag.add_node(NodeId(2), "Constant")
            .expect("second Constant");
        dag.add_node(NodeId(3), "RotoPaint").expect("RotoPaint");
        dag.set_knob(NodeId(3), "paint_data", KnobValue::Text(paint_data.into()))
            .expect("paint_data");
        dag.set_knob(NodeId(3), "tool", KnobValue::Text("clone".into()))
            .expect("tool");
        dag.set_knob(
            NodeId(3),
            "clone_offset",
            KnobValue::Color([-8.0, 2.0, 0.0, 0.0]),
        )
        .expect("clone_offset");
        dag.set_knob(NodeId(3), "lifetime", KnobValue::Text("range".into()))
            .expect("lifetime");
        dag.set_knob(NodeId(3), "lifetime_start", KnobValue::Int(3))
            .expect("lifetime_start");
        dag.set_knob(NodeId(3), "lifetime_end", KnobValue::Int(7))
            .expect("lifetime_end");
        dag.set_knob(NodeId(3), "brush_size", KnobValue::Float(48.0))
            .expect("brush_size");
        dag.set_knob(NodeId(3), "format_width", KnobValue::Int(1280))
            .expect("format_width");
        dag.set_knob(NodeId(3), "format_height", KnobValue::Int(720))
            .expect("format_height");
        dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(3), PortId(0)))
            .expect("bg edge");
        if input_count == 2 {
            dag.connect_edge(Edge::new(NodeId(2), PortId(0), NodeId(3), PortId(1)))
                .expect("bg2 edge");
        }

        let exported = dag.export_to_tcl();
        assert!(
            exported.contains("RotoPaint {"),
            "export must keep the RotoPaint node: {exported}"
        );
        let mut round = Dag::new();
        let parsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
        assert_eq!(parsed.nodes.len(), 3, "two inputs={input_count}");

        let restored_id = parsed
            .nodes
            .iter()
            .find(|node| node.class == "RotoPaint")
            .expect("restored RotoPaint")
            .id;
        let original = dag.node(NodeId(3)).expect("original RotoPaint");
        let restored = round.node(restored_id).expect("restored RotoPaint");
        assert_eq!(restored.kind, "RotoPaint");
        assert_eq!(restored.knobs, original.knobs);

        let restored_edges: Vec<_> = round
            .edges()
            .filter(|edge| edge.to_node == restored_id)
            .collect();
        assert_eq!(
            restored_edges.len(),
            input_count,
            "input_count={input_count} edges={restored_edges:?}"
        );
        let constant_ids: Vec<NodeId> = parsed
            .nodes
            .iter()
            .filter(|node| node.class == "Constant")
            .map(|node| node.id)
            .collect();
        assert_eq!(constant_ids.len(), 2, "both upstream Constants restore");
        let bg = restored_edges
            .iter()
            .find(|edge| edge.to_port == PortId(0))
            .expect("bg input");
        assert_eq!(bg.from_node, constant_ids[0]);
        if input_count == 2 {
            let bg2 = restored_edges
                .iter()
                .find(|edge| edge.to_port == PortId(1))
                .expect("bg2 input");
            assert_eq!(bg2.from_node, constant_ids[1]);
        }
    }
}
