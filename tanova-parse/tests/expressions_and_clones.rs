//! Live per-frame TCL expressions (`{{expr}}` / `{{=text}}`) and
//! `tanova_clone` links in `.nk` parsing.

use tanova_kernel::{Dag, EvalContext, KnobValue, MemoryGovernor, NodeId, RenderEpoch, Time};
use tanova_parse::{ParsedScript, load_nk_into_dag, parse_nk_script};
use tanova_render::Raster2D;

fn find_by_name(parsed: &ParsedScript, name: &str) -> NodeId {
    parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some(name))
        .map(|node| node.id)
        .expect("node `{name}` to be parsed")
}

fn sample_raster(
    dag: &mut Dag,
    target: NodeId,
    frame: f64,
    governor: &MemoryGovernor,
    epoch: &RenderEpoch,
    target_epoch: u64,
) -> [f32; 4] {
    let mut ctx = EvalContext::new();
    ctx.insert(Time(frame));
    let packet = dag
        .evaluate_pull(target, &ctx, governor, epoch, target_epoch)
        .expect("node pulls");
    let raster = packet.get::<Raster2D>().expect("node emits a Raster2D");
    raster.sample_rgba(10, 10)
}

#[test]
fn live_numeric_expression_changes_per_frame_and_round_trips() {
    tanova_nodes::ensure_linked();
    let script = "\
version 15.0 v5
Constant {
 inputs 0
 name Source1
 color {0.5 0.5 0.5 1}
 format_width 64
 format_height 64
}
set N1 [stack 0]
Grade {
 inputs 1
 name Grade1
 gain {{frame / 10.0}}
}
";
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("parse should succeed");

    // Parse level: the expression source is captured and a typed base kept.
    let grade_node = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Grade1"))
        .expect("Grade1");
    assert_eq!(
        grade_node.expressions.get("gain"),
        Some(&"frame / 10.0".to_string())
    );
    assert_eq!(
        grade_node.knobs.get("gain"),
        Some(&KnobValue::Color([1.0, 1.0, 1.0, 1.0])),
        "a typed base value is retained for the expression knob"
    );

    let target = find_by_name(&parsed, "Grade1");
    let governor = MemoryGovernor::new(usize::MAX);
    let epoch = RenderEpoch::new();
    let target_epoch = epoch.bump();

    // gain = frame / 10: frame 1 -> 0.1, frame 10 -> 1.0 (passthrough).
    let at_one = sample_raster(&mut dag, target, 1.0, &governor, &epoch, target_epoch);
    let at_ten = sample_raster(&mut dag, target, 10.0, &governor, &epoch, target_epoch);
    assert!((at_one[0] - 0.05).abs() < 1e-5, "frame 1: {at_one:?}");
    assert!((at_ten[0] - 0.5).abs() < 1e-5, "frame 10: {at_ten:?}");
    assert_ne!(
        at_one, at_ten,
        "the expression must be re-evaluated per frame"
    );

    // Round-trip: export grammar, reload, export again.
    let exported = dag.export_to_tcl();
    assert!(
        exported.contains(" gain {{frame / 10.0}}\n"),
        "numeric expression grammar missing: {exported}"
    );
    let mut reloaded = Dag::new();
    load_nk_into_dag(&exported, &mut reloaded).expect("exported script reloads");
    let re_exported = reloaded.export_to_tcl();
    assert_eq!(
        exported, re_exported,
        "expression round-trip is byte-stable"
    );
}

#[test]
fn multi_channel_curve_is_not_mistaken_for_a_live_expression() {
    tanova_nodes::ensure_linked();
    let script = "\
version 15.0 v5
Grade {
 name Grade1
 multiply {{curve l x1 0.5 x11 1.5} {curve l x1 1.0 x11 2.0} 1 1}
 mix {curve k x1 0.25 x10 1.0}
}
";
    let parsed = parse_nk_script(script).expect("parse should succeed");
    let grade = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Grade1"))
        .expect("Grade1");

    // Multi-channel curve stays a curve; no live expression is fabricated.
    assert!(grade.expressions.is_empty(), "{:?}", grade.expressions);
    assert_eq!(grade.curves.get("multiply").map(|c| c.len()), Some(4));
    assert_eq!(grade.curves.get("mix").map(|c| c.len()), Some(1));
    assert_eq!(
        grade.knobs.get("multiply"),
        Some(&KnobValue::Color([0.5, 1.0, 1.0, 1.0]))
    );
    assert_eq!(grade.knobs.get("mix"), Some(&KnobValue::Float(0.25)));
}

#[test]
fn cross_node_live_expression_supports_forward_reference() {
    tanova_nodes::ensure_linked();
    // Grade2 is declared before Grade1 but references Grade1.gain; parsing must
    // not fail (expressions are evaluated lazily at render time).
    let script = "\
version 15.0 v5
Constant {
 inputs 0
 name Src
 color {0.5 0.5 0.5 1}
 format_width 64
 format_height 64
}
set N1 [stack 0]
Grade {
 inputs 1
 name Grade2
 gain {{[value Grade1.gain] * 2}}
}
set N2 [stack 0]
Grade {
 inputs 1
 name Grade1
 gain {0.5}
}
";
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("forward reference parses");

    let grade2 = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Grade2"))
        .expect("Grade2");
    assert_eq!(
        grade2.expressions.get("gain"),
        Some(&"[value Grade1.gain] * 2".to_string())
    );

    let target = find_by_name(&parsed, "Grade2");
    let governor = MemoryGovernor::new(usize::MAX);
    let epoch = RenderEpoch::new();
    let target_epoch = epoch.bump();

    // Grade1.gain = 0.5, so Grade2.gain = 0.5 * 2 = 1.0 (passthrough of Src).
    let pixel = sample_raster(&mut dag, target, 1.0, &governor, &epoch, target_epoch);
    assert!((pixel[0] - 0.5).abs() < 1e-5, "cross-node pixel: {pixel:?}");
}

#[test]
fn color_and_text_expressions_round_trip_without_touching_literal_text() {
    tanova_nodes::ensure_linked();
    let script = "\
version 15.0 v5
Constant {
 inputs 0
 name Source1
 color {0.2 0.4 0.6 1}
 format_width 64
 format_height 64
}
set N1 [stack 0]
Grade {
 inputs 1
 name Grade1
 gain {{frame / 10.0}}
}
Backdrop {
 name BD1
 label {{=frame_[frame]}}
}
";
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("parse should succeed");

    // Color expression on a Color knob.
    let grade = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Grade1"))
        .expect("Grade1");
    assert_eq!(
        grade.expressions.get("gain"),
        Some(&"frame / 10.0".to_string())
    );

    // Text expression requires the leading `=`.
    let backdrop = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("BD1"))
        .expect("BD1");
    assert_eq!(
        backdrop.expressions.get("label"),
        Some(&"frame_[frame]".to_string())
    );
    assert_eq!(
        backdrop.knobs.get("label"),
        Some(&KnobValue::Text("Backdrop".to_string())),
        "the default text is kept as the base for a text expression"
    );

    // Round-trip preserves both grammar forms verbatim.
    let exported = dag.export_to_tcl();
    assert!(
        exported.contains(" gain {{frame / 10.0}}\n"),
        "color expression grammar missing: {exported}"
    );
    assert!(
        exported.contains(" label {{=frame_[frame]}}\n"),
        "text expression grammar missing: {exported}"
    );
    let mut reloaded = Dag::new();
    load_nk_into_dag(&exported, &mut reloaded).expect("exported script reloads");
    assert_eq!(
        exported,
        reloaded.export_to_tcl(),
        "expression round-trip is byte-stable"
    );
}

#[test]
fn linked_clone_inherits_root_state_and_preserves_privates() {
    tanova_nodes::ensure_linked();
    let script = "\
version 15.0 v5
Constant {
 inputs 0
 name Source1
 color {0.5 0.5 0.5 1}
 format_width 64
 format_height 64
}
set N1 [stack 0]
Constant {
 name Clone1
 tanova_clone $N1
}
";
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("clone parses");

    let source = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Source1"))
        .expect("Source1");
    let clone = parsed
        .nodes
        .iter()
        .find(|node| node.name.as_deref() == Some("Clone1"))
        .expect("Clone1");

    // The clone records its source; no expressions on either node.
    assert_eq!(clone.clone_source, Some(source.id));
    assert!(source.expressions.is_empty());
    assert!(clone.expressions.is_empty());

    // The source knobs are not clobbered by the clone block.
    assert_eq!(
        source.knobs.get("color"),
        Some(&KnobValue::Color([0.5, 0.5, 0.5, 1.0]))
    );

    // The clone keeps its own private name.
    assert_eq!(
        clone.knobs.get("name"),
        Some(&KnobValue::Text("Clone1".to_string()))
    );
    assert_eq!(
        source.knobs.get("name"),
        Some(&KnobValue::Text("Source1".to_string()))
    );

    // Eval: the clone inherits the source's color.
    let source_id = source.id;
    let clone_id = clone.id;
    let governor = MemoryGovernor::new(usize::MAX);
    let epoch = RenderEpoch::new();
    let target_epoch = epoch.bump();
    let source_pixel = sample_raster(&mut dag, source_id, 1.0, &governor, &epoch, target_epoch);
    let clone_pixel = sample_raster(&mut dag, clone_id, 1.0, &governor, &epoch, target_epoch);
    assert_eq!(source_pixel, clone_pixel, "clone inherits source color");

    // Round-trip preserves the clone link.
    let exported = dag.export_to_tcl();
    assert!(
        exported.contains(" tanova_clone $N1\n"),
        "clone link grammar missing: {exported}"
    );
    let mut reloaded = Dag::new();
    load_nk_into_dag(&exported, &mut reloaded).expect("exported script reloads");
    assert_eq!(
        exported,
        reloaded.export_to_tcl(),
        "clone round-trip is byte-stable"
    );
}

#[test]
fn undefined_clone_target_is_rejected_without_corrupting_the_dag() {
    tanova_nodes::ensure_linked();
    let script = "\
version 15.0 v5
Constant {
 inputs 0
 name Source1
 color {0.5 0.5 0.5 1}
}
set N1 [stack 0]
Constant {
 name Bad
 tanova_clone $MISSING
}
";
    let mut dag = Dag::new();
    let result = load_nk_into_dag(script, &mut dag);
    assert!(
        result.is_err(),
        "undefined `tanova_clone` target must be a parse error"
    );
    // The dry run validates before `dag` is touched: the caller's graph stays
    // empty.
    assert!(
        dag.nodes().next().is_none(),
        "a failed clone load must not corrupt the caller's Dag"
    );
}
