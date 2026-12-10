//! `Root { ... }` project-settings persistence and node `name` hardening.
//!
//! `Root` is project metadata, never a canvas node, so these tests assert it
//! survives a save/load cycle without spawning a grey `Root` card, while
//! ordinary node names round-trip through `export_to_tcl` cleanly.

use tanova_kernel::dag::ProjectSettings;
use tanova_kernel::{
    Dag, Edge, EvalContext, KnobValue, MemoryGovernor, NodeId, PortId, ProjectFormat, RenderEpoch,
    Time,
};
use tanova_parse::{load_nk_into_dag, parse_nk_script};
use tanova_render::Raster2D;

const ROOT_SCRIPT: &str = r#"
version 15.0 v5
Root {
 inputs 0
 name Root
 first_frame 1001
 last_frame 1150
 fps 23.976
 format "3840 2160 0 0 3840 2160 1 UHD_4K"
}
Constant {
 inputs 0
 name Constant1
 color {0.2 0.4 0.6 1}
 format_width 3840
 format_height 2160
}
Grade {
 inputs 1
 name Grade1
 multiply 2
}
Viewer {
 inputs 1
 name Viewer1
}
"#;

fn render(dag: &mut Dag, target: NodeId) -> Raster2D {
    let mut ctx = EvalContext::new();
    ctx.insert(Time(1001.0));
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
fn root_project_settings_round_trip_format_range_and_fps_without_spawning_root_node() {
    tanova_nodes::ensure_linked();

    let expected = ProjectSettings::new(3840, 2160, 1001, 1150, 23.976);
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(ROOT_SCRIPT, &mut dag).expect("root script should load");

    assert_eq!(parsed.project_settings, Some(expected));
    assert_eq!(dag.project_settings(), Some(expected));
    assert_eq!(dag.project_format(), Some(ProjectFormat::new(3840, 2160)));
    assert!(
        !dag.nodes().any(|node| node.kind == "Root"),
        "Root must not become a canvas node"
    );
    assert!(
        !parsed.nodes.iter().any(|node| node.class == "Root"),
        "ParsedScript must not list a Root node"
    );

    let exported = dag.export_to_tcl();
    assert!(
        exported.contains("Root {"),
        "missing Root block: {exported}"
    );
    assert!(
        exported.contains("format \"3840 2160 0 0 3840 2160 1 Tanova_3840x2160\""),
        "missing canonical format line: {exported}"
    );
    assert!(
        exported.contains("fps 23.976"),
        "fps must keep its fractional digits: {exported}"
    );

    // The Root block is closed directly before the first real node; no
    // `set N... [stack 0]` line may follow because Root never pushes.
    let root_close = exported
        .find("Tanova_3840x2160\"\n}\n")
        .expect("Root block must close before the next node");
    let after_root = &exported[root_close + "Tanova_3840x2160\"\n}\n".len()..];
    assert!(
        after_root.starts_with("Constant {"),
        "Root must not emit a stack capture: {exported}"
    );
    assert!(
        !exported.contains("set N1 [stack 0]\nRoot"),
        "Root must not be captured as a stack variable: {exported}"
    );

    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    assert_eq!(reparsed.project_settings, Some(expected));
    assert_eq!(round.project_settings(), Some(expected));
    assert_eq!(round.project_format(), Some(ProjectFormat::new(3840, 2160)));
    assert!(!round.nodes().any(|node| node.kind == "Root"));

    let before_target = parsed.resolve("Viewer1").expect("Viewer1 resolves");
    let after_target = reparsed
        .resolve("Viewer1")
        .expect("Viewer1 resolves after reload");
    let before = render(&mut dag, before_target).sample_rgba(0, 0);
    let after = render(&mut round, after_target).sample_rgba(0, 0);
    assert_eq!(before, after, "pixels must survive the Root round trip");
}

#[test]
fn root_round_trip_preserves_precise_metadata_and_uses_fallback_for_invalid_dimensions() {
    let source = "Root {\n format \"0 1080 0 0 1920 1080 1 Invalid\"\n first_frame -9223372036854775807\n last_frame 9223372036854775806\n fps 24.0000001\n}\n";
    let mut dag = Dag::new();
    dag.set_project_format(Some(ProjectFormat::new(256, 256)));
    let parsed = load_nk_into_dag(source, &mut dag).expect("Root");
    let expected = ProjectSettings::new(256, 256, i64::MIN + 1, i64::MAX - 1, 24.0000001);
    assert_eq!(parsed.project_settings, Some(expected));
    let mut reopened = Dag::new();
    let parsed = load_nk_into_dag(&dag.export_to_tcl(), &mut reopened).expect("exported Root");
    assert_eq!(parsed.project_settings, Some(expected));
}

#[test]
fn dag_without_project_settings_omits_root_block_for_backwards_compatibility() {
    tanova_nodes::ensure_linked();

    let mut dag = Dag::new();
    dag.add_node(NodeId(1), "Constant").expect("constant");
    dag.add_node(NodeId(2), "Grade").expect("grade");
    dag.connect_edge(Edge::new(NodeId(1), PortId(0), NodeId(2), PortId(0)))
        .expect("edge");
    dag.set_knob(
        NodeId(1),
        "color",
        KnobValue::Color([0.5, 0.25, 0.125, 1.0]),
    )
    .expect("color");

    let tcl = dag.export_to_tcl();
    assert!(
        !tcl.contains("Root {"),
        "a bare Dag must stay Root-free: {tcl}"
    );
    assert!(
        dak_without_root_reparses(&tcl),
        "the legacy export must still load"
    );
}

fn dak_without_root_reparses(tcl: &str) -> bool {
    let mut dag = Dag::new();
    load_nk_into_dag(tcl, &mut dag).is_ok()
        && dag.node_count() == 2
        && dag.project_settings().is_none()
        && dag.project_format().is_none()
}

#[test]
fn custom_node_names_edge_cases_and_round_trip() {
    tanova_nodes::ensure_linked();

    let script = r#"
version 15.0 v5
push 0
Grade {
 inputs 1
 name Grade_Hero
 multiply 1
}
push 0
Grade {
 inputs 1
 name Roto_Arm
}
push 0
Grade {
 inputs 1
 name "  Blur_Edge  "
}
push 0
Grade {
 inputs 1
 name ""
}
push 0
push 0
Keyer {
 inputs 2
 name "Keyer Sky"
}
push 0
Grade {
 inputs 1
 name "Quote \"Hero\""
}
"#;

    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag).expect("named script should load");

    assert_eq!(parsed.nodes.len(), 6);
    assert!(parsed.names.contains_key("Grade_Hero"));
    assert!(parsed.names.contains_key("Roto_Arm"));
    assert!(parsed.names.contains_key("Blur_Edge"));
    assert!(parsed.names.contains_key("Keyer Sky"));
    assert!(parsed.names.contains_key("Quote \"Hero\""));
    assert!(
        !parsed.names.contains_key(""),
        "an empty name must not enter the name map"
    );
    assert!(
        parsed.node_names.values().all(|name| !name.is_empty()),
        "no node may keep an empty name"
    );
    assert_eq!(parsed.resolve("Blur_Edge"), parsed.resolve("  Blur_Edge  "));
    assert!(parsed.resolve("").is_none());

    // The empty name must not survive as a knob either.
    let unnamed = parsed
        .nodes
        .iter()
        .find(|node| node.class == "Grade" && node.name.is_none())
        .expect("one Grade is unnamed");
    assert!(!unnamed.knobs.contains_key("name"));

    let exported = dag.export_to_tcl();
    assert!(exported.contains("name \"Blur_Edge\""), "{exported}");
    assert!(
        !exported.contains("name \"\""),
        "empty names must not be re-emitted: {exported}"
    );

    let mut round = Dag::new();
    let reparsed = load_nk_into_dag(&exported, &mut round).expect("export must reparse");
    for name in [
        "Grade_Hero",
        "Roto_Arm",
        "Blur_Edge",
        "Keyer Sky",
        "Quote \"Hero\"",
    ] {
        assert_eq!(
            parsed.resolve(name),
            reparsed.resolve(name),
            "name `{name}` must resolve identically after reload"
        );
    }
    assert!(!reparsed.names.contains_key(""));
    assert!(reparsed.resolve("").is_none());
    assert_eq!(reparsed.nodes.len(), 6);
}

#[test]
fn project_settings_sanitize_and_short_format_forms() {
    tanova_nodes::ensure_linked();

    let script = r#"
version 15.0 v5
Root {
 inputs 0
 first_frame 10
 last_frame 5
 fps 1000
 format_width 640
 format_height 480
}
Constant {
 inputs 0
 name Constant1
 color {1 0 0 1}
}
"#;

    let parsed = parse_nk_script(script).expect("root script should parse");
    let settings = parsed.project_settings.expect("settings present");
    assert_eq!(settings.width, 640);
    assert_eq!(settings.height, 480);
    assert_eq!(settings.first_frame, 10);
    assert_eq!(settings.last_frame, 10, "last_frame must clamp up to first");
    assert!((settings.fps - 240.0).abs() < 1e-9, "fps must clamp to 240");

    let short = r#"
version 15.0 v5
Root {
 inputs 0
 format "1920 1080"
}
"#;
    let parsed = parse_nk_script(short).expect("short format should parse");
    let settings = parsed.project_settings.expect("settings present");
    assert_eq!((settings.width, settings.height), (1920, 1080));
}

#[test]
fn root_with_only_frame_range_keeps_existing_format() {
    tanova_nodes::ensure_linked();

    let mut dag = Dag::new();
    dag.set_project_format(Some(ProjectFormat::new(2048, 1152)));

    let script = r#"
version 15.0 v5
Root {
 inputs 0
 first_frame 1
 last_frame 48
 fps 24
}
"#;
    let parsed = load_nk_into_dag(script, &mut dag).expect("root should load");
    let settings = parsed.project_settings.expect("settings present");
    assert_eq!((settings.width, settings.height), (2048, 1152));
    assert_eq!(dag.project_format(), Some(ProjectFormat::new(2048, 1152)));
}
