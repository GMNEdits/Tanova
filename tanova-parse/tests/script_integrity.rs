//! Script-integrity regression suite: malformed scripts, warnings, CRLF/UTF-8,
//! nested braces, duplicate names, empty scripts, and parse-error isolation.

use tanova_kernel::{Dag, EvalContext, KnobValue, MemoryGovernor, NodeId, RenderEpoch, Time};
use tanova_parse::{load_nk_into_dag, parse_nk_script};
use tanova_render::Raster2D;

fn render(dag: &mut Dag, target: NodeId) -> Raster2D {
    let mut ctx = EvalContext::new();
    ctx.insert(Time(1.0));
    let packet = dag
        .evaluate_pull(
            target,
            &ctx,
            &MemoryGovernor::new(64 * 1024 * 1024),
            &RenderEpoch::new(),
            0,
        )
        .expect("target should evaluate");
    packet
        .get::<Raster2D>()
        .cloned()
        .expect("target should produce a Raster2D")
}

#[test]
fn crlf_utf8_spaces_escapes_nested_braces_and_comments_load_cleanly() {
    tanova_nodes::ensure_linked();
    let script = "version 15.0 v5\n\
Constant {\n\
 inputs 0\n\
 name Constant1\n\
 color {1 0 0 1}\n\
 format_width 2\n\
 format_height 2\n\
}\n\
set N1 [stack 0]\n\
Read {\n\
 inputs 0\n\
 name Read1\n\
 file \"C:\\\\plates with spaces\\\\撮影 %04d.exr\"\n\
 # a comment inside the block, with braces { } ignored\n\
 note \"say \\\"hello\\\" and C:\\\\show\\\\plate.exr\"\n\
}\n\
push $N1\n\
NoOp {\n\
 inputs 1\n\
 name NoOp1\n\
 label {outer {inner} braces}\n\
}\n\
Viewer {\n\
 inputs 1\n\
 name Viewer1\n\
}\n"
    .replace('\n', "\r\n");

    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(&script, &mut dag).expect("CRLF script should load");
    assert!(
        parsed.warnings.is_empty(),
        "clean script should have no warnings: {:?}",
        parsed.warnings
    );

    let read_id = parsed.names["Read1"];
    let read = dag.node(read_id).expect("Read node");
    assert_eq!(
        read.knobs.get("file"),
        Some(&KnobValue::Text(
            "C:\\plates with spaces\\撮影 %04d.exr".to_string()
        ))
    );
    assert_eq!(
        read.knobs.get("note"),
        Some(&KnobValue::Text(
            "say \"hello\" and C:\\show\\plate.exr".to_string()
        ))
    );

    let noop_id = parsed.names["NoOp1"];
    let noop = dag.node(noop_id).expect("NoOp node");
    assert_eq!(
        noop.knobs.get("label"),
        Some(&KnobValue::Text("outer {inner} braces".to_string()))
    );

    let viewer = parsed.names["Viewer1"];
    let pixel = render(&mut dag, viewer).sample_rgba(0, 0);
    assert!((pixel[0] - 1.0).abs() < 1e-4);
    assert!((pixel[1] - 0.0).abs() < 1e-4);
}

#[test]
fn diagnostics_capture_warnings_without_failing_load_or_render() {
    tanova_nodes::ensure_linked();
    let script = "\
version 15.0 v5
Constant {
 inputs 0
 name Constant1
 color {1 0 0 1}
 format_width 2
 format_height 2
}
set N1 [stack 0]
push $MISSING
push $N1
Grade {
 inputs 1
 name Grade1
 multiply 0.5
 addUserKnob {20 my_knob l \"My Knob\"}
}
mystery_cmd foo bar
Viewer {
 inputs 1
 name Viewer1
}
";
    let line_of = |needle: &str| {
        script
            .lines()
            .position(|line| line.contains(needle))
            .map(|index| index + 1)
            .expect("needle must exist in script")
    };

    let parsed = parse_nk_script(script).expect("tolerated script should parse");
    assert_eq!(
        parsed.warnings.len(),
        3,
        "expected exactly three warnings: {:?}",
        parsed.warnings
    );
    assert_eq!(
        parsed.warnings[0],
        format!(
            "line {}: undefined stack variable '$MISSING'; pushed empty input",
            line_of("push $MISSING")
        )
    );
    assert_eq!(
        parsed.warnings[1],
        format!(
            "line {}: node 'Grade1' addUserKnob 'my_knob' downgraded to static float knob",
            line_of("addUserKnob")
        )
    );
    assert_eq!(
        parsed.warnings[2],
        format!(
            "line {}: ignored unknown top-level command 'mystery_cmd'",
            line_of("mystery_cmd")
        )
    );

    let mut dag = Dag::new();
    let loaded = load_nk_into_dag(script, &mut dag).expect("tolerated script should load");
    let viewer = loaded.names["Viewer1"];
    let pixel = render(&mut dag, viewer).sample_rgba(0, 0);
    assert!((pixel[0] - 0.5).abs() < 1e-4, "pixel: {pixel:?}");
    assert!((pixel[3] - 1.0).abs() < 1e-4, "pixel: {pixel:?}");
}

fn assert_clean_rejection(script: &str, needle: &str) {
    let parse_error = parse_nk_script(script).expect_err("plain parse should reject script");
    assert!(
        parse_error.to_string().contains(needle),
        "expected `{needle}` in parse error, got: {parse_error}"
    );

    let mut dag = Dag::new();
    let load_error = load_nk_into_dag(script, &mut dag).expect_err("load into Dag should fail");
    assert!(
        load_error.to_string().contains(needle),
        "expected `{needle}` in load error, got: {load_error}"
    );
    assert_eq!(dag.node_count(), 0, "malformed script must not add nodes");
    assert_eq!(dag.edge_count(), 0, "malformed script must not add edges");
}

#[test]
fn malformed_scripts_are_rejected_and_fresh_dags_stay_uncorrupted() {
    tanova_nodes::ensure_linked();

    assert_clean_rejection(
        "NoOp {\n inputs 0\n label {unterminated\n}\n}\n",
        "unterminated braced value",
    );
    assert_clean_rejection(
        "Constant {\n inputs 0\n name Keep\n color {1 0 0 1\n}\n",
        "unterminated `Constant` block",
    );
    assert_clean_rejection(
        "Constant {\n inputs 0\n name Keep\n color {1 0 0 1}\n format_width 2\n format_height 2\n}\nBlur {\n inputs 1\n name Broken\n",
        "unterminated `Blur` block",
    );
    assert_clean_rejection(
        "Group {\n inputs 1\n}\nNoOp {\n inputs 0\n}\n",
        "missing `end_group`",
    );

    let mut many_groups = String::new();
    for _ in 0..66 {
        many_groups.push_str("Group {\n inputs 0\n}\n");
    }
    assert_clean_rejection(&many_groups, "Group nesting depth exceeds maximum of 64");

    let deep_braces = format!(
        "NoOp {{\n inputs 0\n label {}{}{}\n}}\n",
        "{".repeat(130),
        "x",
        "}".repeat(130)
    );
    assert_clean_rejection(&deep_braces, "brace nesting depth exceeds maximum of 128");

    assert_clean_rejection("set N1 not_a_stack_ref\n", "unsupported `set` value");
    assert_clean_rejection("Blur {\n inputs 65536+1\n}\n", "supported port range");
    assert_clean_rejection(
        "version 15.0 v5\n# tanova_schema 0\n",
        "Unsupported Tanova schema version 0",
    );
    assert_clean_rejection(
        "version 15.0 v5\n# tanova_schema 3\n",
        "Unsupported Tanova schema version 3",
    );
}

#[test]
fn duplicate_names_empty_scripts_and_comment_only_scripts_are_stable() {
    tanova_nodes::ensure_linked();

    let script = "\
Constant {
 inputs 0
 name Dup
 color {1 0 0 1}
}
Constant {
 inputs 0
 name Dup
 color {0 1 0 1}
}
";
    let parsed = parse_nk_script(script).expect("duplicate names should parse");
    assert_eq!(
        parsed.nodes.len(),
        2,
        "both duplicate-named nodes stay in order"
    );
    assert_eq!(parsed.names.len(), 1, "name map has one entry");
    let dup_id = parsed.names["Dup"];
    assert_eq!(
        dup_id, parsed.nodes[1].id,
        "the last duplicate name wins deterministically"
    );
    assert_eq!(
        parsed.node_names.len(),
        2,
        "both node ids retain their parsed display name"
    );

    for empty in ["", "\n\n", "version 15.0 v5\n# only a comment\n"] {
        let parsed = parse_nk_script(empty).expect("empty script should parse");
        assert!(parsed.nodes.is_empty(), "no nodes for {empty:?}");
        assert!(parsed.warnings.is_empty(), "no warnings for {empty:?}");
        assert_eq!(parsed.stack_top, None);
        assert_eq!(parsed.schema_version, None);

        let mut dag = Dag::new();
        let loaded = load_nk_into_dag(empty, &mut dag).expect("empty script should load");
        assert!(loaded.nodes.is_empty());
        assert_eq!(dag.node_count(), 0);
        assert_eq!(dag.edge_count(), 0);
    }
}
