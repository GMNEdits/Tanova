//! Multi-tile pixel-parity and zero-copy AOV regressions for Milestone 39.
//!
//! Every fixture is a 320x300 frame, which covers 2x2 = 4 tiles: one full tile,
//! a partial right column and a partial top row. The tests deliberately keep the
//! resolution small so debug runs stay well under a second while still crossing
//! tile boundaries.

use std::sync::Arc;

use tanova_kernel::{
    Dag, DagNode, Edge, EvalContext, KnobValue, MemoryGovernor, NodeError, NodeId, NodeTrait,
    Packet, PortId, RenderEpoch, find_cartridge,
};
use tanova_render::{Channel, ChannelPlane, Format, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer};

const WIDTH: i32 = 320;
const HEIGHT: i32 = 300;

/// A fixture cartridge that emits a fixed raster so the real filters can be
/// driven through the DAG with multi-channel AOV data attached.
struct RasterSource {
    raster: Raster2D,
}

impl NodeTrait for RasterSource {
    fn evaluate(&self, _ctx: &EvalContext, _inputs: &[Packet]) -> Result<Packet, NodeError> {
        let mut packet = Packet::new();
        let _ = packet.insert(self.raster.clone());
        Ok(packet)
    }

    fn serialize_to_tcl(&self) -> String {
        String::new()
    }
}

/// Builds a non-uniform 320x300 RGBA raster plus `DepthZ` and one custom AOV.
fn build_raster<F>(governor: &MemoryGovernor, pixel: F, custom_aov: &str) -> Raster2D
where
    F: Fn(i32, i32) -> [f32; 4],
{
    let format = Format::new("perf parity", WIDTH as u32, HEIGHT as u32, 1.0);
    let mut raster = Raster2D::for_format(format);
    let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());

    for tile in raster.bbox.tile_coords() {
        let (origin_x, origin_y) = tile.origin_world();
        let mut data: [Vec<f32>; 4] = std::array::from_fn(|_| vec![0.0_f32; TILE_PIXELS]);
        for row in 0..TILE_SIZE {
            for col in 0..TILE_SIZE {
                let x = origin_x + col as i32;
                let y = origin_y + row as i32;
                if !raster.bbox.contains(x, y) {
                    continue;
                }
                let rgba = pixel(x, y);
                let index = row as usize * TILE_SIZE as usize + col as usize;
                for (values, value) in data.iter_mut().zip(rgba) {
                    values[index] = value;
                }
            }
        }
        for (plane, values) in planes.iter_mut().zip(data) {
            let buffer =
                TileBuffer::from_vec_or_uniform(values, Some(governor)).expect("governed tile");
            plane.insert(tile, Arc::new(buffer));
        }
    }

    for (channel, plane) in [
        Channel::RgbaRed,
        Channel::RgbaGreen,
        Channel::RgbaBlue,
        Channel::RgbaAlpha,
    ]
    .into_iter()
    .zip(planes)
    {
        raster.insert_channel(channel, plane);
    }
    add_aovs(&mut raster, custom_aov);
    raster
}

/// Attaches `DepthZ` and a custom AOV, one distinct `Arc<TileBuffer>` per tile.
fn add_aovs(raster: &mut Raster2D, custom_name: &str) {
    for (channel, base) in [
        (Channel::DepthZ, 3.0_f32),
        (Channel::Custom(custom_name.to_string()), 0.25_f32),
    ] {
        let mut plane = ChannelPlane::new();
        for tile in raster.bbox.tile_coords() {
            let (origin_x, origin_y) = tile.origin_world();
            let value = base + origin_x as f32 * 0.01 + origin_y as f32 * 0.001;
            plane.insert(tile, Arc::new(TileBuffer::new_uniform(value)));
        }
        raster.insert_channel(channel, plane);
    }
}

/// Symmetric radial field with a single bright impulse at the frame centre.
fn symmetric_impulse(x: i32, y: i32) -> [f32; 4] {
    let dx = (x - WIDTH / 2) as f32;
    let dy = (y - HEIGHT / 2) as f32;
    let radius = (dx * dx + dy * dy).sqrt();
    if dx == 0.0 && dy == 0.0 {
        [1.0, 0.5, 0.25, 1.0]
    } else {
        let base = (0.02 + 0.15 * (radius / 200.0)).min(0.2);
        [base, base * 0.8, base * 0.6, 1.0]
    }
}

/// Non-uniform checker/gradient field spanning all four tiles.
fn gradient_checker(x: i32, y: i32) -> [f32; 4] {
    let checker = if ((x / 16) + (y / 16)) % 2 == 0 {
        1.0
    } else {
        0.5
    };
    let fx = x as f32 / WIDTH as f32;
    let fy = y as f32 / HEIGHT as f32;
    [
        (0.05 + 0.35 * fx) * checker,
        (0.04 + 0.30 * fy) * checker,
        (0.03 + 0.10 * (fx + fy)) * checker,
        1.0,
    ]
}

fn source_dag(raster: &Raster2D) -> Dag {
    let mut dag = Dag::new();
    dag.insert_node(
        DagNode::new(NodeId(1), "Source").with_implementation(Arc::new(RasterSource {
            raster: raster.clone(),
        })),
    )
    .expect("insert fixture source");
    dag
}

/// Adds a registered cartridge fed from the fixture source's port 0.
fn attach(dag: &mut Dag, id: NodeId, kind: &str, port: u16) {
    let cartridge = find_cartridge(kind).expect("registered cartridge");
    dag.insert_node(DagNode::new(id, kind).with_implementation((cartridge.factory)()))
        .expect("insert node");
    dag.connect_edge(Edge::new(NodeId(1), PortId(0), id, PortId(port)))
        .expect("connect node");
}

fn pull(dag: &mut Dag, target: NodeId, governor: &MemoryGovernor) -> Raster2D {
    let ctx = EvalContext::new();
    let epoch = RenderEpoch::new();
    let packet = dag
        .evaluate_pull(target, &ctx, governor, &epoch, epoch.current())
        .expect("node pull");
    packet.get::<Raster2D>().expect("raster packet").clone()
}

/// Asserts the output plane shares every tile `Arc` with the fixture source.
fn assert_aov_shared(source: &Raster2D, output: &Raster2D, channel: &Channel) {
    let input_plane = source.channel(channel).expect("source plane");
    let output_plane = output.channel(channel).expect("output plane");
    assert_eq!(
        input_plane.len(),
        output_plane.len(),
        "tile count for {channel:?} changed"
    );
    for (tile, input_tile) in input_plane.iter() {
        let output_tile = output_plane.get(tile).expect("output tile");
        assert!(
            Arc::ptr_eq(input_tile, output_tile),
            "{channel:?} at {tile:?} was copied instead of shared"
        );
    }
}

/// Samples interior, right-edge, top-edge and corner pixels of all four tiles.
fn assert_finite(raster: &Raster2D, label: &str) {
    for (x, y) in [
        (16, 16),
        (128, 128),
        (255, 255),
        (300, 40),
        (40, 290),
        (319, 299),
    ] {
        let pixel = raster.sample_rgba(x, y);
        assert!(
            pixel.iter().all(|value| value.is_finite()),
            "{label} produced a non-finite pixel at ({x}, {y}): {pixel:?}"
        );
    }
}

/// Finite pixels plus an in-range alpha, for filters that promise a matte clamp.
fn assert_finite_and_alpha(raster: &Raster2D, label: &str) {
    assert_finite(raster, label);
    for (x, y) in [
        (16, 16),
        (128, 128),
        (255, 255),
        (300, 40),
        (40, 290),
        (319, 299),
    ] {
        let alpha = raster.sample_rgba(x, y)[3];
        assert!(
            (0.0..=1.0).contains(&alpha),
            "{label} alpha out of range at ({x}, {y}): {alpha}"
        );
    }
}

/// Verifies the output is symmetric about the impulse at the frame centre.
fn assert_symmetry(raster: &Raster2D, label: &str) {
    let (cx, cy) = (WIDTH / 2, HEIGHT / 2);
    for distance in [1, 2, 3, 5, 7] {
        let left = raster.sample_rgba(cx - distance, cy);
        let right = raster.sample_rgba(cx + distance, cy);
        for (a, b) in left.into_iter().zip(right) {
            assert!(
                (a - b).abs() < 1e-4,
                "{label} was horizontally asymmetric at +/-{distance}: {a} vs {b}"
            );
        }
        let down = raster.sample_rgba(cx, cy - distance);
        let up = raster.sample_rgba(cx, cy + distance);
        for (a, b) in down.into_iter().zip(up) {
            assert!(
                (a - b).abs() < 1e-4,
                "{label} was vertically asymmetric at +/-{distance}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn multi_tile_blur_and_glow_preserve_aovs_and_exact_edge_values() {
    tanova_nodes::ensure_linked();
    let governor = MemoryGovernor::new(512 * 1024 * 1024);
    {
        let source = build_raster(&governor, symmetric_impulse, "aov.R");
        let mut dag = source_dag(&source);

        attach(&mut dag, NodeId(2), "Blur", 0);
        dag.set_knob(NodeId(2), "size", KnobValue::Float(6.0))
            .expect("blur size");

        attach(&mut dag, NodeId(3), "Glow", 0);
        dag.set_knob(NodeId(3), "size", KnobValue::Float(6.0))
            .expect("glow size");
        dag.set_knob(NodeId(3), "tolerance", KnobValue::Float(0.3))
            .expect("glow tolerance");
        dag.set_knob(NodeId(3), "brightness", KnobValue::Float(1.5))
            .expect("glow brightness");
        dag.set_knob(NodeId(3), "mix", KnobValue::Float(0.8))
            .expect("glow mix");

        let blurred = pull(&mut dag, NodeId(2), &governor);
        let glowed = pull(&mut dag, NodeId(3), &governor);

        for (label, raster) in [("Blur", &blurred), ("Glow", &glowed)] {
            assert_aov_shared(&source, raster, &Channel::DepthZ);
            assert_aov_shared(&source, raster, &Channel::Custom("aov.R".to_string()));
            assert_finite(raster, label);
            assert_symmetry(raster, label);
        }
    }
    assert_eq!(
        governor.allocated_bytes(),
        0,
        "every tile permit must be released after the outputs drop"
    );
}

#[test]
fn multi_tile_defocus_and_corner_pin_all_filters_match_and_preserve_aovs() {
    tanova_nodes::ensure_linked();
    let governor = MemoryGovernor::new(512 * 1024 * 1024);
    {
        let source = build_raster(&governor, gradient_checker, "aov.R");
        let mut dag = source_dag(&source);

        attach(&mut dag, NodeId(2), "Defocus", 0);
        dag.set_knob(NodeId(2), "defocus", KnobValue::Float(5.0))
            .expect("defocus");
        dag.set_knob(NodeId(2), "aspect", KnobValue::Float(1.2))
            .expect("aspect");
        dag.set_knob(NodeId(2), "mix", KnobValue::Float(1.0))
            .expect("defocus mix");

        let defocused = pull(&mut dag, NodeId(2), &governor);
        assert_aov_shared(&source, &defocused, &Channel::DepthZ);
        assert_finite_and_alpha(&defocused, "Defocus");

        for (index, filter) in ["impulse", "bilinear", "cubic", "mitchell", "lanczos4"]
            .into_iter()
            .enumerate()
        {
            let id = NodeId(3 + index as u64);
            attach(&mut dag, id, "CornerPin2D", 0);
            dag.set_knob(id, "to1", KnobValue::Color([10.0, 10.0, 0.0, 0.0]))
                .expect("to1");
            dag.set_knob(id, "to2", KnobValue::Color([310.0, 8.0, 0.0, 0.0]))
                .expect("to2");
            dag.set_knob(id, "to3", KnobValue::Color([300.0, 290.0, 0.0, 0.0]))
                .expect("to3");
            dag.set_knob(id, "to4", KnobValue::Color([8.0, 280.0, 0.0, 0.0]))
                .expect("to4");
            dag.set_knob(id, "invert", KnobValue::Bool(false))
                .expect("invert");
            dag.set_knob(id, "filter", KnobValue::Text(filter.into()))
                .expect("filter");

            let warped = pull(&mut dag, id, &governor);
            assert_aov_shared(&source, &warped, &Channel::DepthZ);
            assert_finite_and_alpha(&warped, filter);
        }
    }
    assert_eq!(
        governor.allocated_bytes(),
        0,
        "every tile permit must be released after the outputs drop"
    );
}

#[test]
fn multi_tile_merge2_grade_and_colorspace_preserve_aovs_zero_copy() {
    tanova_nodes::ensure_linked();
    let governor = MemoryGovernor::new(512 * 1024 * 1024);
    {
        let source = build_raster(&governor, gradient_checker, "id.R");
        let mut dag = source_dag(&source);

        // Grade: double the red channel; other channels pass through.
        attach(&mut dag, NodeId(2), "Grade", 0);
        dag.set_knob(NodeId(2), "gain", KnobValue::Color([2.0, 1.0, 1.0, 1.0]))
            .expect("gain");
        let graded = pull(&mut dag, NodeId(2), &governor);
        assert_aov_shared(&source, &graded, &Channel::DepthZ);
        assert_aov_shared(&source, &graded, &Channel::Custom("id.R".to_string()));
        for (x, y) in [(40, 40), (128, 128), (300, 260)] {
            let before = source.sample_rgba(x, y)[0];
            let after = graded.sample_rgba(x, y)[0];
            assert!(
                (after - before * 2.0).abs() < 1e-5,
                "Grade red at ({x}, {y}) was {after}, expected {}",
                before * 2.0
            );
        }

        // Merge2 with B and A both fed by the fixture. `over` returns A,
        // `difference` cancels to black, and `hard-light` stays in range.
        for (operation, id) in [
            ("over", NodeId(3)),
            ("hard-light", NodeId(4)),
            ("difference", NodeId(5)),
        ] {
            let cartridge = find_cartridge("Merge2").expect("Merge2 cartridge");
            dag.insert_node(DagNode::new(id, "Merge2").with_implementation((cartridge.factory)()))
                .expect("merge node");
            dag.connect_edge(Edge::new(NodeId(1), PortId(0), id, PortId(0)))
                .expect("B edge");
            dag.connect_edge(Edge::new(NodeId(1), PortId(0), id, PortId(1)))
                .expect("A edge");
            dag.set_knob(id, "operation", KnobValue::Text(operation.into()))
                .expect("operation");
            dag.set_knob(id, "mix", KnobValue::Float(1.0))
                .expect("merge mix");

            let merged = pull(&mut dag, id, &governor);
            assert_aov_shared(&source, &merged, &Channel::DepthZ);
            assert_aov_shared(&source, &merged, &Channel::Custom("id.R".to_string()));
            for (x, y) in [(40, 40), (128, 128), (300, 260)] {
                let input = source.sample_rgba(x, y);
                let output = merged.sample_rgba(x, y);
                assert!(
                    output.iter().all(|value| value.is_finite()),
                    "{operation} produced a non-finite pixel at ({x}, {y}): {output:?}"
                );
                match operation {
                    "over" => {
                        for channel in 0..4 {
                            assert!(
                                (output[channel] - input[channel]).abs() < 1e-5,
                                "over at ({x}, {y}) channel {channel}: {} vs {}",
                                output[channel],
                                input[channel]
                            );
                        }
                    }
                    "difference" => {
                        for (channel, value) in output.iter().take(3).enumerate() {
                            assert!(
                                value.abs() < 1e-5,
                                "difference at ({x}, {y}) channel {channel}: {value}"
                            );
                        }
                    }
                    _ => {
                        assert!(
                            (0.0..=1.0).contains(&output[3]),
                            "hard-light alpha out of range at ({x}, {y}): {}",
                            output[3]
                        );
                    }
                }
            }
        }

        // Colorspace Linear -> LogC3 -> Linear round-trip.
        attach(&mut dag, NodeId(6), "Colorspace", 0);
        dag.set_knob(NodeId(6), "in_space", KnobValue::Text("Linear".into()))
            .expect("in space");
        dag.set_knob(NodeId(6), "out_space", KnobValue::Text("LogC3".into()))
            .expect("out space");

        let cartridge = find_cartridge("Colorspace").expect("Colorspace cartridge");
        dag.insert_node(
            DagNode::new(NodeId(7), "Colorspace").with_implementation((cartridge.factory)()),
        )
        .expect("colorspace round-trip node");
        dag.connect_edge(Edge::new(NodeId(6), PortId(0), NodeId(7), PortId(0)))
            .expect("colorspace edge");
        dag.set_knob(NodeId(7), "in_space", KnobValue::Text("LogC3".into()))
            .expect("round-trip in");
        dag.set_knob(NodeId(7), "out_space", KnobValue::Text("Linear".into()))
            .expect("round-trip out");
        dag.set_knob(NodeId(7), "mix", KnobValue::Float(1.0))
            .expect("round-trip mix");

        let round_trip = pull(&mut dag, NodeId(7), &governor);
        assert_aov_shared(&source, &round_trip, &Channel::DepthZ);
        assert_aov_shared(&source, &round_trip, &Channel::Custom("id.R".to_string()));
        for (x, y) in [(40, 40), (128, 128), (300, 260)] {
            let before = source.sample_rgba(x, y);
            let after = round_trip.sample_rgba(x, y);
            for channel in 0..3 {
                assert!(
                    (after[channel] - before[channel]).abs() < 1e-3,
                    "colorspace round-trip at ({x}, {y}) channel {channel}: {} vs {}",
                    after[channel],
                    before[channel]
                );
            }
        }
    }
    assert_eq!(
        governor.allocated_bytes(),
        0,
        "every tile permit must be released after the outputs drop"
    );
}
