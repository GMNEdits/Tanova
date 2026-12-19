//! Headless Tanova render farm executable.
//!
//! Loads a Nuke `.nk` script through the TCL stack machine, evaluates the
//! requested node on the CPU/GPU render core, and optionally writes a
//! native stills or a display-transformed PPM. Deliberately independent of `tanova-ui`/`eframe`.

use std::borrow::Cow;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use tanova_io::{
    ExrCompression, ExrDatatype, ExrWriteOptions, MediaFormat, resolve_sequence_path,
    write_exr_with_options, write_image_to_path,
};
use tanova_kernel::{
    Dag, DagNode, Edge, EvalContext, KnobTable, KnobValue, MemoryGovernor, NodeError, NodeId,
    Packet, PortId, ProxyScale, RenderEpoch, Time, View, find_cartridge,
};
use tanova_parse::{ParsedScript, load_nk_into_dag};
use tanova_render::{
    Channel, ChannelPlane, ColorSpace, DisplayTransform, Format, Raster2D, RotoDocument,
    RotoKeyframe, RotoPoint, RotoShape, TILE_SIZE, TileBuffer, ViewerChannel,
};

type CliError = Box<dyn Error + Send + Sync>;

/// Embedded script exercised by `--check-headless`.
///
/// Constant -> Grade -> unknown Foundry node feeds Merge2's `A` input, while
/// the Constant also feeds `B` through a `set N1 [stack 0]` branch. Grade
/// multiplies by 2, so the opaque `over` result is `[0.4, 0.8, 1.2, 1.0]`.
const CHECK_SCRIPT: &str = r#"
version 15.0 v5
Root {
 inputs 0
 name Root
 format "4 4 0 0 4 4 1 square"
}
Constant {
 inputs 0
 name Constant1
 color {0.2 0.4 0.6 1}
 format_width 4
 format_height 4
}
set N1 [stack 0]
Grade {
 inputs 1
 name Grade1
 multiply 2
}
Foundry_CameraShake {
 inputs 1
 name Shake1
 secret_knob 42
}
set N2 [stack 0]
push 0
push $N2
push $N1
Merge2 {
 inputs 2+1
 name Merge1
 operation "over"
 mix 1.0
}
set N3 [stack 0]
Viewer {
 inputs 1
 name Viewer1
}
"#;

fn version_output(arg: &std::ffi::OsStr) -> Option<&'static str> {
    matches!(arg.to_str(), Some("--version" | "-V")).then_some(concat!(
        env!("CARGO_PKG_NAME"),
        " ",
        env!("CARGO_PKG_VERSION")
    ))
}

fn main() {
    if let Some(version) = std::env::args_os()
        .nth(1)
        .as_deref()
        .and_then(version_output)
    {
        println!("{version}");
        return;
    }
    tanova_nodes::ensure_linked();
    if let Err(error) = run() {
        eprintln!("tanova-cli: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), CliError> {
    run_with_args(Args::parse()?)
}

fn run_with_args(args: Args) -> Result<(), CliError> {
    if args.check_headless {
        return run_headless_check();
    }
    if args.bench_1080p {
        return run_bench_1080p();
    }

    let script_path = args
        .script
        .ok_or("missing --script <path.nk> (or use --check-headless)")?;
    let script = std::fs::read_to_string(&script_path)?;
    let (raster, parsed, target) = render_script(
        &script,
        args.frame,
        args.node.as_deref(),
        script_path.parent().filter(|p| !p.as_os_str().is_empty()),
    )?;

    println!(
        "rendered node #{} ({}x{}) at frame {}",
        target.0, raster.format.width, raster.format.height, args.frame
    );

    if let Some(path) = args.out_ppm.as_deref() {
        write_ppm(path, &raster)?;
        println!("wrote {}", path.display());
    }
    if let Some(path) = args.out_exr.as_deref() {
        let resolved =
            resolve_sequence_path(path.to_str().ok_or("invalid --out-exr path")?, args.frame);
        let resolved_path = PathBuf::from(resolved);
        if args.exr_datatype.is_none() && args.exr_compression.is_none() {
            export_exr(&resolved_path, &raster, &parsed, target, args.colorspace)?;
        } else {
            export_exr_with_options(
                &resolved_path,
                &raster,
                &parsed,
                target,
                args.colorspace,
                args.exr_datatype,
                args.exr_compression,
            )?;
        }
        println!("wrote {}", resolved_path.display());
    }
    if let Some(path) = args.out.as_deref() {
        let written = write_format_aware(
            path,
            &raster,
            &parsed,
            target,
            args.frame,
            OutputOptions {
                colorspace: args.colorspace,
                datatype: args.exr_datatype,
                compression: args.exr_compression,
            },
        )?;
        println!("wrote {}", written.display());
    }
    Ok(())
}

/// Command-line flags.
struct Args {
    script: Option<PathBuf>,
    frame: f64,
    node: Option<String>,
    out_ppm: Option<PathBuf>,
    out_exr: Option<PathBuf>,
    out: Option<PathBuf>,
    colorspace: Option<ColorSpace>,
    exr_datatype: Option<ExrDatatype>,
    exr_compression: Option<ExrCompression>,
    check_headless: bool,
    bench_1080p: bool,
}

impl Args {
    fn parse() -> Result<Self, CliError> {
        Self::parse_from(std::env::args().skip(1))
    }

    fn parse_from<I>(arguments: I) -> Result<Self, CliError>
    where
        I: IntoIterator<Item = String>,
    {
        let mut args = Self {
            script: None,
            frame: 1.0,
            node: None,
            out_ppm: None,
            out_exr: None,
            out: None,
            colorspace: None,
            exr_datatype: None,
            exr_compression: None,
            check_headless: false,
            bench_1080p: false,
        };

        let mut iter = arguments.into_iter();
        while let Some(argument) = iter.next() {
            match argument.as_str() {
                "--script" => {
                    args.script = Some(iter.next().ok_or("--script needs a path")?.into());
                }
                "--frame" => {
                    args.frame = iter
                        .next()
                        .ok_or("--frame needs a number")?
                        .parse()
                        .map_err(|_| "--frame must be a number")?;
                }
                "--node" => {
                    args.node = Some(iter.next().ok_or("--node needs a name or id")?);
                }
                "--out-ppm" => {
                    args.out_ppm = Some(iter.next().ok_or("--out-ppm needs a path")?.into());
                }
                "--out-exr" => {
                    args.out_exr = Some(iter.next().ok_or("--out-exr needs a path")?.into());
                }
                "--out" => {
                    args.out = Some(iter.next().ok_or("--out needs a path")?.into());
                }
                "--colorspace" => {
                    let name = iter.next().ok_or("--colorspace needs a name")?;
                    args.colorspace = Some(parse_colorspace(&name)?);
                }
                "--exr-datatype" => {
                    let name = iter.next().ok_or("--exr-datatype needs a value")?;
                    args.exr_datatype = Some(ExrDatatype::from_name(&name).ok_or_else(|| {
                        format!("unknown --exr-datatype `{name}` (expected f32 or f16)")
                    })?);
                }
                "--exr-compression" => {
                    let name = iter.next().ok_or("--exr-compression needs a value")?;
                    args.exr_compression =
                        Some(ExrCompression::from_name(&name).ok_or_else(|| {
                            format!(
                                "unknown --exr-compression `{name}` \
                                 (expected rle, zip, zip1, piz, dwaa, or uncompressed)"
                            )
                        })?);
                }
                "--check-headless" => args.check_headless = true,
                "--bench-1080p" => args.bench_1080p = true,
                "--help" | "-h" => {
                    print_usage();
                    std::process::exit(0);
                }
                other => return Err(format!("unknown argument `{other}`").into()),
            }
        }

        Ok(args)
    }
}

fn print_usage() {
    println!(
        "tanova-cli {}\n\
         \n\
         Usage:\n\
           tanova-cli --script <path.nk> [--frame <f64>] [--node <name|id>]\n\
                       [--out <path>] [--out-ppm <path>] [--out-exr <path>]\n\
                       [--colorspace <name>] [--exr-datatype <f32|f16>]\n\
                       [--exr-compression <rle|zip|zip1|piz|dwaa|uncompressed>]\n\
           tanova-cli --check-headless\n\
           tanova-cli --bench-1080p\n\
           tanova-cli --version | -V\n\
         Image output spaces: Linear, sRGB, Rec.709, Cineon, LogC3, ACEScg.\n\
         --out supports .exr, .png, .jpg/.jpeg, .tif/.tiff, and .ppm/.pnm.\n\
         EXR options default to the target Write node's datatype/compression\n\
         knobs, then to f32 + rle.\n",
        env!("CARGO_PKG_VERSION")
    );
}

/// Loads a script, resolves the target, and evaluates one frame.
fn render_script(
    script: &str,
    frame: f64,
    node: Option<&str>,
    project_dir: Option<&Path>,
) -> Result<(Raster2D, ParsedScript, NodeId), CliError> {
    let mut dag = Dag::new();
    let parsed = load_nk_into_dag(script, &mut dag)?;
    let target = resolve_target(&parsed, node)?;

    let mut ctx = EvalContext::new();
    ctx.insert(Time(frame));
    ctx.insert(View("main".to_string()));
    if let Some(dir) = project_dir {
        ctx.insert(tanova_kernel::ProjectDir(dir.to_path_buf()));
    }

    let governor = MemoryGovernor::new(512 * 1024 * 1024);
    let epoch = RenderEpoch::new();
    let packet = dag.evaluate_pull(target, &ctx, &governor, &epoch, epoch.current())?;
    let raster = packet
        .get::<Raster2D>()
        .cloned()
        .ok_or("target node produced no Raster2D")?;

    Ok((raster, parsed, target))
}

fn resolve_target(parsed: &ParsedScript, node: Option<&str>) -> Result<NodeId, CliError> {
    if let Some(node) = node {
        return parsed
            .resolve(node)
            .ok_or_else(|| format!("unknown node `{node}`").into());
    }

    parsed
        .viewer_target
        .or(parsed.stack_top)
        .or_else(|| parsed.nodes.last().map(|node| node.id))
        .ok_or_else(|| "the script contains no renderable node".into())
}

fn parse_colorspace(name: &str) -> Result<ColorSpace, CliError> {
    ColorSpace::from_name(name).ok_or_else(|| format!("unknown colorspace `{name}`").into())
}

fn export_exr(
    path: &Path,
    raster: &Raster2D,
    parsed: &ParsedScript,
    target: NodeId,
    override_space: Option<ColorSpace>,
) -> Result<(), CliError> {
    export_exr_with_options(path, raster, parsed, target, override_space, None, None)
}

/// EXR export with optional datatype/compression overrides.
///
/// Explicit CLI flags win; otherwise the target `Write` node's `datatype` and
/// `compression` text knobs are honored, falling back to `f32` + `rle`.
fn export_exr_with_options(
    path: &Path,
    raster: &Raster2D,
    parsed: &ParsedScript,
    target: NodeId,
    override_space: Option<ColorSpace>,
    override_datatype: Option<ExrDatatype>,
    override_compression: Option<ExrCompression>,
) -> Result<(), CliError> {
    let write = target_write_knobs(parsed, target);
    let space = output_colorspace(write, override_space)?;
    let channels = write_text_knob(write, "channels").unwrap_or(if write.is_some() {
        tanova_nodes::write::DEFAULT_CHANNELS
    } else {
        "all"
    });
    let datatype = match override_datatype {
        Some(datatype) => datatype,
        None => match write_text_knob(write, "datatype") {
            Some(raw) => ExrDatatype::from_name(raw)
                .ok_or_else(|| format!("unknown Write datatype `{raw}` (expected f32 or f16)"))?,
            None => ExrDatatype::F32,
        },
    };
    let compression = match override_compression {
        Some(compression) => compression,
        None => match write_text_knob(write, "compression") {
            Some(raw) => ExrCompression::from_name(raw).ok_or_else(|| {
                format!(
                    "unknown Write compression `{raw}` \
                     (expected rle, zip, zip1, piz, dwaa, or uncompressed)"
                )
            })?,
            None => ExrCompression::Rle,
        },
    };
    let output = encode_output_colorspace(raster, space)?;
    write_exr_with_options(
        path,
        &output,
        channels,
        ExrWriteOptions {
            datatype,
            compression,
        },
    )?;
    Ok(())
}

fn target_write_knobs(parsed: &ParsedScript, target: NodeId) -> Option<&KnobTable> {
    parsed
        .nodes
        .iter()
        .find(|node| node.id == target && node.class == "Write")
        .map(|node| &node.knobs)
}

fn write_text_knob<'a>(knobs: Option<&'a KnobTable>, key: &str) -> Option<&'a str> {
    match knobs?.get(key) {
        Some(KnobValue::Text(value)) => Some(value.as_str()),
        _ => None,
    }
}

fn output_colorspace(
    knobs: Option<&KnobTable>,
    override_space: Option<ColorSpace>,
) -> Result<ColorSpace, CliError> {
    match override_space {
        Some(space) => Ok(space),
        None => parse_colorspace(write_text_knob(knobs, "colorspace").unwrap_or("Linear")),
    }
}

fn encode_output_colorspace(
    raster: &Raster2D,
    space: ColorSpace,
) -> Result<Cow<'_, Raster2D>, NodeError> {
    if space == ColorSpace::Linear {
        Ok(Cow::Borrowed(raster))
    } else {
        tanova_render::colorspace_raster(raster, None, ColorSpace::Linear, space, 1.0, None)
            .map(Cow::Owned)
    }
}

/// Optional output settings shared by `--out` and `--out-exr`.
#[derive(Debug, Clone, Copy, Default)]
struct OutputOptions {
    colorspace: Option<ColorSpace>,
    datatype: Option<ExrDatatype>,
    compression: Option<ExrCompression>,
}

/// Writes `--out` in the native format selected by the filename suffix.
fn write_format_aware(
    path: &Path,
    raster: &Raster2D,
    parsed: &ParsedScript,
    target: NodeId,
    frame: f64,
    options: OutputOptions,
) -> Result<PathBuf, CliError> {
    if let Some(format) = MediaFormat::from_path(path) {
        let resolved = PathBuf::from(resolve_sequence_path(
            path.to_str().ok_or("invalid --out path")?,
            frame,
        ));
        if format == MediaFormat::Exr {
            export_exr_with_options(
                &resolved,
                raster,
                parsed,
                target,
                options.colorspace,
                options.datatype,
                options.compression,
            )?;
        } else {
            let space = output_colorspace(target_write_knobs(parsed, target), options.colorspace)?;
            let output = encode_output_colorspace(raster, space)?;
            write_image_to_path(&resolved, &output, "rgba")?;
        }
        return Ok(resolved);
    }

    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("ppm") || ext.eq_ignore_ascii_case("pnm"))
    {
        write_ppm(path, raster)?;
        return Ok(path.to_path_buf());
    }
    Err(format!(
        "unsupported --out extension for `{}` (expected .exr, .png, .jpg/.jpeg, .tif/.tiff, or .ppm/.pnm)",
        path.display()
    ).into())
}

/// Writes a binary portable pixmap (P6) from the display-transformed frame.
fn write_ppm(path: &Path, raster: &Raster2D) -> Result<(), CliError> {
    let width = raster.format.width as usize;
    let height = raster.format.height as usize;
    let rgba = raster.to_top_left_rgba8(raster.format.to_bbox());

    let mut out = Vec::with_capacity(width * height * 3 + 32);
    out.extend_from_slice(format!("P6\n{width} {height}\n255\n").as_bytes());
    for pixel in rgba.chunks_exact(4) {
        out.extend_from_slice(&pixel[..3]);
    }

    std::fs::write(path, out)?;
    Ok(())
}

fn run_headless_check() -> Result<(), CliError> {
    println!("check-headless: parsing the embedded multi-node script");
    let (raster, parsed, target) = render_script(CHECK_SCRIPT, 1.0, None, None)?;

    let merge = parsed
        .names
        .get("Merge1")
        .copied()
        .ok_or("Merge1 was not parsed")?;
    let viewer = parsed
        .names
        .get("Viewer1")
        .copied()
        .ok_or("Viewer1 was not parsed")?;
    if parsed.viewer_target != Some(viewer) || target != viewer {
        return Err(format!(
            "expected the Viewer node (#{}) to be the render target, got viewer={:?} target=#{}",
            viewer.0, parsed.viewer_target, target.0
        )
        .into());
    }
    let viewer_node = parsed
        .nodes
        .iter()
        .find(|node| node.id == viewer)
        .ok_or("Viewer1 descriptor missing")?;
    if viewer_node.input_nodes.first().copied().flatten() != Some(merge) {
        return Err(format!("expected Viewer1 to be wired to Merge1 (#{})", merge.0).into());
    }

    let shake = parsed
        .names
        .get("Shake1")
        .copied()
        .ok_or("Shake1 was not parsed")?;
    let shake_node = parsed
        .nodes
        .iter()
        .find(|node| node.id == shake)
        .ok_or("Shake1 descriptor missing")?;
    if shake_node.class != "Foundry_CameraShake" {
        return Err(format!("expected Foundry_CameraShake, got {}", shake_node.class).into());
    }
    if shake_node.knobs.get("secret_knob") != Some(&KnobValue::Int(42)) {
        return Err("the unknown node lost `secret_knob 42`".into());
    }

    if raster.format.width != 4 || raster.format.height != 4 {
        return Err(format!(
            "expected a 4x4 frame, got {}x{}",
            raster.format.width, raster.format.height
        )
        .into());
    }

    let pixel = raster.sample_rgba(1, 1);
    let expected = [0.4f32, 0.8, 1.2, 1.0];
    for (index, (actual, expected)) in pixel.iter().zip(expected.iter()).enumerate() {
        if (actual - expected).abs() > 1e-3 {
            return Err(format!("graded channel {index} was {actual}, expected {expected}").into());
        }
    }

    println!(
        "check-headless: nodes={} unknown={} final RGBA={pixel:?}",
        parsed.nodes.len(),
        shake_node.class
    );
    println!("check-headless: OK");
    Ok(())
}

/// Times a checkerboard pull and its display conversion separately.
fn bench_checker_source(width: u32, height: u32) -> Result<[BenchRow; 2], CliError> {
    let mut dag = Dag::new();
    let ctx = EvalContext::new();
    let governor = MemoryGovernor::new(2 * 1024 * 1024 * 1024); // 2.0 GiB cap
    let epoch = RenderEpoch::new();

    let checker = NodeId(1);
    let viewer = NodeId(2);

    dag.insert_node(
        DagNode::new(checker, "CheckerBoard2").with_implementation((find_cartridge(
            "CheckerBoard2",
        )
        .ok_or("CheckerBoard2 cartridge not registered")?
        .factory)()),
    )?;
    dag.set_knob(checker, "format_width", KnobValue::Int(width as i64))?;
    dag.set_knob(checker, "format_height", KnobValue::Int(height as i64))?;
    dag.set_knob(checker, "boxsize", KnobValue::Int(64))?;

    dag.insert_node(
        tanova_kernel::DagNode::new(viewer, "Viewer").with_implementation((find_cartridge(
            "Viewer",
        )
        .ok_or("Viewer cartridge not registered")?
        .factory)()),
    )?;
    dag.connect_edge(Edge::new(checker, PortId(0), viewer, PortId(0)))?;

    let start = Instant::now();
    let packet = dag.evaluate_pull(viewer, &ctx, &governor, &epoch, epoch.current())?;
    let elapsed_us = start.elapsed().as_micros() as u64;
    let held_bytes = governor.allocated_bytes();
    let raster = packet
        .get::<Raster2D>()
        .ok_or("checkerboard produced no raster")?;
    let start = Instant::now();
    let display = raster.to_top_left_rgba8_with_view(
        raster.format.to_bbox(),
        1.0,
        1.0,
        DisplayTransform::Srgb,
        ViewerChannel::Rgba,
    );
    let display_us = start.elapsed().as_micros() as u64;
    if std::hint::black_box(&display).len() != width as usize * height as usize * 4 {
        return Err("unexpected RGBA8 output size".into());
    }
    Ok([
        ("CheckerBoard2", (elapsed_us, held_bytes)),
        ("Display RGBA8 (1920x1080)", (display_us, held_bytes)),
    ])
}

/// Builds `CheckerBoard2 -> op -> Viewer` at `width x height`, evaluates the
/// source once to warm the DAG cache, then times the downstream pull so the
/// reported `ms` measures the op itself rather than source generation.
fn bench_op(
    op_kind: &str,
    width: u32,
    height: u32,
    scale: f32,
    set_knobs: impl FnOnce(&mut Dag, NodeId) -> Result<(), NodeError>,
) -> Result<(u64, usize), CliError> {
    bench_op_with_clip(op_kind, width, height, scale, false, set_knobs)
}

fn bench_op_with_clip(
    op_kind: &str,
    width: u32,
    height: u32,
    scale: f32,
    clip: bool,
    set_knobs: impl FnOnce(&mut Dag, NodeId) -> Result<(), NodeError>,
) -> Result<(u64, usize), CliError> {
    let mut dag = Dag::new();
    let mut ctx = EvalContext::new();
    ctx.insert(ProxyScale(scale));
    let governor = MemoryGovernor::new(2 * 1024 * 1024 * 1024); // 2.0 GiB cap
    let epoch = RenderEpoch::new();

    let checker = NodeId(1);
    let op = NodeId(2);
    let viewer = NodeId(3);

    dag.insert_node(
        DagNode::new(checker, "CheckerBoard2").with_implementation((find_cartridge(
            "CheckerBoard2",
        )
        .ok_or("CheckerBoard2 cartridge not registered")?
        .factory)()),
    )?;
    dag.set_knob(checker, "format_width", KnobValue::Int(width as i64))?;
    dag.set_knob(checker, "format_height", KnobValue::Int(height as i64))?;
    dag.set_knob(checker, "boxsize", KnobValue::Int(64))?;

    dag.insert_node(
        tanova_kernel::DagNode::new(op, op_kind).with_implementation((find_cartridge(op_kind)
            .ok_or(format!("{op_kind} cartridge not registered"))?
            .factory)()),
    )?;
    set_knobs(&mut dag, op)?;

    dag.insert_node(
        tanova_kernel::DagNode::new(viewer, "Viewer").with_implementation((find_cartridge(
            "Viewer",
        )
        .ok_or("Viewer cartridge not registered")?
        .factory)()),
    )?;
    dag.connect_edge(Edge::new(checker, PortId(0), op, PortId(0)))?;
    dag.connect_edge(Edge::new(op, PortId(0), viewer, PortId(0)))?;

    // Warm the source so the timed pull is the op, not checker generation.
    let _ = dag.evaluate_pull(checker, &ctx, &governor, &epoch, epoch.current())?;
    if clip {
        ctx.insert(tanova_kernel::ClipOutputToFormat);
    }
    let start = Instant::now();
    let packet = dag.evaluate_pull(viewer, &ctx, &governor, &epoch, epoch.current())?;
    let elapsed_us = start.elapsed().as_micros() as u64;
    let raster = packet
        .get::<Raster2D>()
        .ok_or("benchmark produced no raster")?;
    let expected = (
        ProxyScale::scale_dim(width, scale),
        ProxyScale::scale_dim(height, scale),
    );
    if (raster.format.width, raster.format.height) != expected {
        return Err(format!(
            "{op_kind}: expected benchmark output {expected:?}, got {}x{}",
            raster.format.width, raster.format.height
        )
        .into());
    }
    Ok((elapsed_us, governor.allocated_bytes()))
}

type BenchRow = (&'static str, (u64, usize));

/// Measured `v0.7.5` (`b32b206`) full-resolution audit baseline in milliseconds.
const BASELINE_V075_FULL: &[(&str, f64)] = &[
    ("CheckerBoard2", 24.91),
    ("Display RGBA8 (1920x1080)", 37.85),
    ("Grade", 42.08),
    ("Blur (size=12)", 366.26),
    ("Defocus (8.0)", 216.98),
    ("CornerPin2D", 177.33),
    ("Glow (size=12)", 818.36),
    ("Roto (feather=8)", 22.39),
    ("ChromaKey (dilate=-1, softness=2)", 22.74),
    ("Defocus 256 (4.0)", 16.07),
    ("Defocus 256 Viewer clip", 12.73),
];

/// Measured `v0.7.5` (`b32b206`) 1:2 proxy audit baseline in milliseconds.
const BASELINE_V075_PROXY: &[(&str, f64)] = &[
    ("Grade", 9.27),
    ("Blur (size=12)", 83.76),
    ("Defocus (8.0)", 33.87),
    ("CornerPin2D", 62.93),
    ("Glow (size=12)", 197.45),
    ("Roto (feather=8)", 5.33),
    ("ChromaKey (dilate=-1, softness=2)", 10.28),
];

/// Looks up a `v0.7.5` baseline row by its stable label.
fn baseline_ms(table: &[(&str, f64)], name: &str) -> Option<f64> {
    table
        .iter()
        .find(|(label, _)| *label == name)
        .map(|(_, ms)| *ms)
}

/// Formats the signed percentage change against a baseline.
///
/// Speedups come out negative (current `ms` is lower), regressions positive.
/// An absent or unusable baseline renders as a dash.
fn format_delta(base_ms: f64, ms: f64) -> String {
    if !base_ms.is_finite() || base_ms <= 0.0 || !ms.is_finite() {
        return "-".to_string();
    }
    format!("{:+.1}%", ((ms - base_ms) / base_ms) * 100.0)
}

fn bench_hd_ops(scale: f32) -> Result<[BenchRow; 7], CliError> {
    let grade = bench_op("Grade", 1920, 1080, scale, |dag, op| {
        dag.set_knob(op, "multiply", KnobValue::Color([1.2; 4]))
    })?;
    let blur = bench_op("Blur", 1920, 1080, scale, |dag, op| {
        dag.set_knob(op, "size", KnobValue::Float(12.0))
    })?;
    let defocus = bench_op("Defocus", 1920, 1080, scale, |dag, op| {
        dag.set_knob(op, "defocus", KnobValue::Float(8.0))?;
        dag.set_knob(op, "aspect", KnobValue::Float(1.0))?;
        dag.set_knob(op, "mix", KnobValue::Float(1.0))
    })?;
    let corner_pin = bench_op("CornerPin2D", 1920, 1080, scale, |dag, op| {
        dag.set_knob(op, "to1", KnobValue::Color([0.0, 0.0, 0.0, 0.0]))?;
        dag.set_knob(op, "to2", KnobValue::Color([1920.0, 0.0, 0.0, 0.0]))?;
        dag.set_knob(op, "to3", KnobValue::Color([1800.0, 1080.0, 0.0, 0.0]))?;
        dag.set_knob(op, "to4", KnobValue::Color([120.0, 1080.0, 0.0, 0.0]))?;
        dag.set_knob(op, "invert", KnobValue::Bool(false))
    })?;
    let glow = bench_op("Glow", 1920, 1080, scale, |dag, op| {
        dag.set_knob(op, "size", KnobValue::Float(12.0))?;
        dag.set_knob(op, "tolerance", KnobValue::Float(0.2))?;
        dag.set_knob(op, "mix", KnobValue::Float(1.0))
    })?;
    // Closed oval roto with feather=8, wired to the CheckerBoard2 source.
    let roto = bench_op("Roto", 1920, 1080, scale, |dag, op| {
        let points = vec![
            RotoPoint {
                x: 960.0,
                y: 240.0,
                in_dx: 0.0,
                in_dy: -165.7,
                out_dx: 220.9,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 1360.0,
                y: 540.0,
                in_dx: -220.9,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: 165.7,
            },
            RotoPoint {
                x: 960.0,
                y: 840.0,
                in_dx: 0.0,
                in_dy: 165.7,
                out_dx: -220.9,
                out_dy: 0.0,
            },
            RotoPoint {
                x: 560.0,
                y: 540.0,
                in_dx: 220.9,
                in_dy: 0.0,
                out_dx: 0.0,
                out_dy: -165.7,
            },
        ];
        let doc = RotoDocument {
            shapes: vec![RotoShape {
                op: Default::default(),
                closed: true,
                animated: false,
                keyframes: vec![RotoKeyframe { frame: 1.0, points }],
            }],
        };
        dag.set_knob(op, "roto_data", KnobValue::Text(doc.encode()))?;
        dag.set_knob(op, "feather", KnobValue::Float(8.0))?;
        dag.set_knob(op, "output", KnobValue::Text("rgba".into()))
    })?;
    let chroma_key = bench_chroma_key(scale)?;
    Ok([
        ("Grade", grade),
        ("Blur (size=12)", blur),
        ("Defocus (8.0)", defocus),
        ("CornerPin2D", corner_pin),
        ("Glow (size=12)", glow),
        ("Roto (feather=8)", roto),
        ("ChromaKey (dilate=-1, softness=2)", chroma_key),
    ])
}

/// Builds `CheckerBoard2 -> B` plus `CheckerBoard2 -> Grade -> A` and wires the
/// pair into `Merge2 -> Viewer`. Returns `(checker, grade, viewer)` so callers
/// can warm both upstream branches before timing the merge pull.
fn build_merge_graph(
    dag: &mut Dag,
    width: u32,
    height: u32,
) -> Result<(NodeId, NodeId, NodeId), CliError> {
    let checker = NodeId(1);
    let grade = NodeId(2);
    let merge = NodeId(3);
    let viewer = NodeId(4);

    dag.insert_node(
        DagNode::new(checker, "CheckerBoard2").with_implementation((find_cartridge(
            "CheckerBoard2",
        )
        .ok_or("CheckerBoard2 cartridge not registered")?
        .factory)()),
    )?;
    dag.set_knob(checker, "format_width", KnobValue::Int(width as i64))?;
    dag.set_knob(checker, "format_height", KnobValue::Int(height as i64))?;
    dag.set_knob(checker, "boxsize", KnobValue::Int(64))?;

    dag.insert_node(
        DagNode::new(grade, "Grade").with_implementation((find_cartridge("Grade")
            .ok_or("Grade cartridge not registered")?
            .factory)()),
    )?;
    dag.set_knob(grade, "gain", KnobValue::Color([1.2, 0.9, 0.8, 1.0]))?;

    dag.insert_node(
        DagNode::new(merge, "Merge2").with_implementation((find_cartridge("Merge2")
            .ok_or("Merge2 cartridge not registered")?
            .factory)()),
    )?;
    dag.set_knob(merge, "operation", KnobValue::Text("over".into()))?;
    dag.set_knob(merge, "mix", KnobValue::Float(0.75))?;

    dag.insert_node(
        DagNode::new(viewer, "Viewer").with_implementation((find_cartridge("Viewer")
            .ok_or("Viewer cartridge not registered")?
            .factory)()),
    )?;

    dag.connect_edge(Edge::new(checker, PortId(0), merge, PortId(0)))?;
    dag.connect_edge(Edge::new(checker, PortId(0), grade, PortId(0)))?;
    dag.connect_edge(Edge::new(grade, PortId(0), merge, PortId(1)))?;
    dag.connect_edge(Edge::new(merge, PortId(0), viewer, PortId(0)))?;

    Ok((checker, grade, viewer))
}

/// Times `Merge2 (over, mix=0.75)` on a 1920x1080 two-branch graph so the row
/// measures the merge itself rather than the checker or grade warm-up.
fn bench_merge_hd(scale: f32) -> Result<BenchRow, CliError> {
    let mut dag = Dag::new();
    let mut ctx = EvalContext::new();
    ctx.insert(ProxyScale(scale));
    let governor = MemoryGovernor::new(2 * 1024 * 1024 * 1024);
    let epoch = RenderEpoch::new();

    let (checker, grade, viewer) = build_merge_graph(&mut dag, 1920, 1080)?;

    // Warm both upstream branches before the timer starts.
    let _ = dag.evaluate_pull(checker, &ctx, &governor, &epoch, epoch.current())?;
    let _ = dag.evaluate_pull(grade, &ctx, &governor, &epoch, epoch.current())?;

    let start = Instant::now();
    let packet = dag.evaluate_pull(viewer, &ctx, &governor, &epoch, epoch.current())?;
    let elapsed_us = start.elapsed().as_micros() as u64;
    let raster = packet
        .get::<Raster2D>()
        .ok_or("Merge2 benchmark produced no raster")?;
    let expected = (
        ProxyScale::scale_dim(1920, scale),
        ProxyScale::scale_dim(1080, scale),
    );
    if (raster.format.width, raster.format.height) != expected {
        return Err(format!(
            "Merge2: expected benchmark output {expected:?}, got {}x{}",
            raster.format.width, raster.format.height
        )
        .into());
    }
    Ok(("Merge2 (over)", (elapsed_us, governor.allocated_bytes())))
}

/// Measures the keyer on a warm, scene-linear plate with a one-pixel
/// antialiased foreground edge at the delivered resolution.
fn bench_chroma_key(scale: f32) -> Result<(u64, usize), CliError> {
    let governor = MemoryGovernor::new(2 * 1024 * 1024 * 1024);
    let width = ProxyScale::scale_dim(1920, scale);
    let height = ProxyScale::scale_dim(1080, scale);
    let mut plate = Raster2D::for_format(Format::new("green screen", width, height, 1.0));
    let screen = [0.05_f32, 0.70, 0.15];
    let foreground = [0.8_f32, 0.55, 0.3];
    let radius = 350.0 * scale;
    let side = TILE_SIZE as i32;
    let mut planes: [ChannelPlane; 4] = std::array::from_fn(|_| ChannelPlane::new());

    for tile in plate.bbox.tile_coords() {
        let (ox, oy) = tile.origin_world();
        let coverage: Vec<_> = (0..side)
            .flat_map(|y| {
                (0..side).map(move |x| {
                    let dx = (ox + x) as f32 + 0.5 - width as f32 * 0.5;
                    let dy = (oy + y) as f32 + 0.5 - height as f32 * 0.5;
                    (radius + 0.5 - (dx * dx + dy * dy).sqrt()).clamp(0.0, 1.0)
                })
            })
            .collect();
        let first = coverage[0];
        let uniform = coverage.iter().all(|&alpha| alpha == first);
        for (i, plane) in planes[..3].iter_mut().enumerate() {
            let mix = |alpha| screen[i] + (foreground[i] - screen[i]) * alpha;
            let buffer = if uniform {
                TileBuffer::new_uniform(mix(first))
            } else {
                TileBuffer::from_vec(coverage.iter().copied().map(mix).collect(), Some(&governor))?
            };
            plane.insert(tile, Arc::new(buffer));
        }
        planes[3].insert(tile, Arc::new(TileBuffer::new_uniform(1.0)));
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
        plate.insert_channel(channel, plane);
    }

    let cartridge = find_cartridge("ChromaKey").ok_or("ChromaKey cartridge not registered")?;
    let node = (cartridge.factory)();
    let mut knobs = (cartridge.default_knobs)();
    knobs.insert("dilate", KnobValue::Float(-1.0));
    knobs.insert("softness", KnobValue::Float(2.0));
    knobs.insert("despill", KnobValue::Float(1.0));
    let mut ctx = EvalContext::new();
    ctx.insert(knobs);
    ctx.insert(ProxyScale(scale));
    ctx.insert(governor.clone());
    let mut input = Packet::new();
    input.insert(plate);

    let inputs = [input];
    let start = Instant::now();
    let output = node.evaluate(&ctx, &inputs)?;
    let elapsed_us = start.elapsed().as_micros() as u64;
    let raster = output
        .get::<Raster2D>()
        .ok_or("ChromaKey benchmark returned no raster")?;
    if (raster.format.width, raster.format.height) != (width, height)
        || raster.sample_rgba(0, 0)[3] != 0.0
        || raster.sample_rgba(width as i32 / 2, height as i32 / 2)[3] != 1.0
    {
        return Err("ChromaKey benchmark produced an invalid foreground or background".into());
    }
    Ok((elapsed_us, governor.allocated_bytes()))
}

/// Runs full and half-resolution CPU pulls with identical logical knobs.
fn run_bench_1080p() -> Result<(), CliError> {
    let workers = tanova_render::pool::worker_thread_count();
    println!("tanova-cli --bench-1080p ({workers} workers, 2.0 GiB governor cap)");
    println!(
        "Op rows time warm inputs, excluding display. ChromaKey uses an antialiased green-screen plate."
    );
    println!();

    println!("1920x1080 @ 1:1");
    println!(
        "{:<24} {:>8} {:>9} {:>8} {:>10}",
        "OP", "ms", "v0.7.5", "delta %", "held MiB"
    );
    for row in bench_checker_source(1920, 1080)? {
        print_bench_row(row, BASELINE_V075_FULL)?;
    }
    for row in bench_hd_ops(1.0)? {
        print_bench_row(row, BASELINE_V075_FULL)?;
    }
    print_bench_row(bench_merge_hd(1.0)?, BASELINE_V075_FULL)?;

    for (label, clip) in [
        ("Defocus 256 (4.0)", false),
        ("Defocus 256 Viewer clip", true),
    ] {
        let measurement = bench_op_with_clip("Defocus", 256, 256, 1.0, clip, |dag, op| {
            dag.set_knob(op, "defocus", KnobValue::Float(4.0))?;
            dag.set_knob(op, "aspect", KnobValue::Float(1.0))?;
            dag.set_knob(op, "mix", KnobValue::Float(1.0))
        })?;
        print_bench_row((label, measurement), BASELINE_V075_FULL)?;
    }

    println!("\n1920x1080 @ 1:2 Proxy (960x540)");
    println!(
        "{:<24} {:>8} {:>9} {:>8} {:>10}",
        "OP", "ms", "v0.7.5", "delta %", "held MiB"
    );
    for row in bench_hd_ops(0.5)? {
        print_bench_row(row, BASELINE_V075_PROXY)?;
    }
    print_bench_row(bench_merge_hd(0.5)?, BASELINE_V075_PROXY)?;
    println!("\nbench-1080p: all ops within 2.0 GiB governor cap - OK");
    Ok(())
}

fn print_bench_row(row: BenchRow, baseline: &[(&str, f64)]) -> Result<(), CliError> {
    let (name, (us, bytes)) = row;
    let ms = us as f64 / 1000.0;
    let mib = bytes as f64 / (1024.0 * 1024.0);
    match baseline_ms(baseline, name) {
        Some(base_ms) => {
            let delta = format_delta(base_ms, ms);
            println!("{name:<24} {ms:8.2} {base_ms:9.2} {delta:>8} {mib:10.2}");
        }
        None => {
            println!("{name:<24} {ms:8.2} {:>9} {:>8} {mib:10.2}", "-", "-");
        }
    }
    if mib > 2048.0 {
        return Err("bench-1080p: an op exceeded the 2.0 GiB governor cap".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {

    #[test]
    fn version_flags_report_package_version() {
        let expected = concat!("tanova-cli ", env!("CARGO_PKG_VERSION"));
        for flag in ["--version", "-V"] {
            assert_eq!(
                super::version_output(std::ffi::OsStr::new(flag)),
                Some(expected)
            );
        }
    }

    use super::*;
    use tanova_kernel::{KnobTable, NodeTrait};

    #[test]
    fn exr_export_matches_desktop_and_round_trips_all_color_spaces() {
        tanova_nodes::ensure_linked();
        let dir =
            std::env::temp_dir().join(format!("tanova-cli-colorspace-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("fixture directory");
        for space in ColorSpace::ALL {
            let name = space.as_str();
            let script = format!(
                "Constant {{\n inputs 0\n color {{0.18 0.4 1.2 1}}\n format_width 2\n format_height 2\n}}\nWrite {{\n inputs 1\n name Output\n colorspace {name}\n channels rgba\n}}"
            );
            let (raster, parsed, target) =
                render_script(&script, 1.0, Some("Output"), Some(&dir)).expect("render");
            let expected = raster.sample_rgba(0, 0);
            let mut raster = raster;
            raster
                .set_pixel(Channel::DepthZ, 0, 0, 3.0, None)
                .expect("depth");
            let output = dir.join("cli.exr");
            export_exr(&output, &raster, &parsed, target, None).expect("CLI export");
            let mut packet = Packet::new();
            packet.insert(raster);
            let mut knobs = parsed
                .nodes
                .iter()
                .find(|node| node.id == target)
                .expect("Write")
                .knobs
                .clone();
            knobs.insert(
                "file",
                KnobValue::Text(dir.join("desktop.exr").to_string_lossy().into_owned()),
            );
            let desktop = tanova_nodes::export_packet_with_write_knobs(&packet, &knobs, 1.0)
                .expect("desktop export");
            let raw =
                |path: &Path| tanova_io::load_exr(&path.to_string_lossy(), None).expect("load EXR");
            let cli = raw(&output);
            assert!(cli.channel(&Channel::DepthZ).is_none());
            assert_eq!(cli.sample_rgba(0, 0), raw(&desktop).sample_rgba(0, 0));
            let read = format!("Read {{\n inputs 0\n file cli.exr\n colorspace {name}\n}}");
            let (decoded, _, _) =
                render_script(&read, 1.0, None, Some(&dir)).expect("read CLI EXR");
            for (actual, expected) in decoded.sample_rgba(0, 0).into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() < 1e-4,
                    "{name}: {actual} vs {expected}"
                );
            }
            export_exr(
                &output,
                packet.get::<Raster2D>().expect("raster"),
                &parsed,
                target,
                Some(ColorSpace::Linear),
            )
            .expect("override");
            assert_eq!(raw(&output).sample_rgba(0, 0), expected);
        }
        assert!(parse_colorspace("unknown").is_err());
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    /// Reads the on-disk EXR compression id and per-channel pixel types.
    fn read_exr_header_summary(path: &Path) -> (u8, Vec<i32>) {
        let bytes = std::fs::read(path).expect("read EXR header");
        assert_eq!(&bytes[..4], &[0x76, 0x2f, 0x31, 0x01], "EXR magic");
        let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
        assert_eq!(version & 0xff, 2, "EXR version");
        let mut pos = 8usize;
        let mut compression = None;
        let mut sample_types = Vec::new();
        loop {
            let name_start = pos;
            while bytes[pos] != 0 {
                pos += 1;
            }
            let name = std::str::from_utf8(&bytes[name_start..pos]).expect("attribute name");
            pos += 1;
            if name.is_empty() {
                break;
            }
            let type_start = pos;
            while bytes[pos] != 0 {
                pos += 1;
            }
            let attribute_type =
                std::str::from_utf8(&bytes[type_start..pos]).expect("attribute type");
            pos += 1;
            let size =
                u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                    as usize;
            pos += 4;
            let value_start = pos;
            if name == "compression" && attribute_type == "compression" {
                compression = Some(bytes[value_start]);
            }
            if name == "channels" && attribute_type == "chlist" {
                let mut cursor = value_start;
                while bytes[cursor] != 0 {
                    while bytes[cursor] != 0 {
                        cursor += 1;
                    }
                    cursor += 1;
                    let pixel_type = i32::from_le_bytes([
                        bytes[cursor],
                        bytes[cursor + 1],
                        bytes[cursor + 2],
                        bytes[cursor + 3],
                    ]);
                    sample_types.push(pixel_type);
                    // pLinear (1) + reserved (3) + xSampling (4) + ySampling (4).
                    cursor += 4 + 4 + 4 + 4;
                }
            }
            pos = value_start + size;
        }
        (compression.expect("compression attribute"), sample_types)
    }

    #[test]
    fn cli_exr_options_flag_and_write_node_knobs_encode_f16_zip16_exr() {
        tanova_nodes::ensure_linked();

        let parsed_args = Args::parse_from(
            [
                "--script",
                "shot.nk",
                "--exr-datatype",
                "F16",
                "--exr-compression",
                "zip",
            ]
            .into_iter()
            .map(String::from),
        )
        .expect("parse EXR option flags");
        assert_eq!(parsed_args.exr_datatype, Some(ExrDatatype::F16));
        assert_eq!(parsed_args.exr_compression, Some(ExrCompression::Zip16));
        assert!(
            Args::parse_from(["--exr-datatype", "quad"].into_iter().map(String::from)).is_err()
        );
        assert!(
            Args::parse_from(["--exr-compression", "lzw"].into_iter().map(String::from)).is_err()
        );

        let dir = std::env::temp_dir().join(format!("tanova-cli-exr-opts-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("fixture directory");

        // No CLI override: the Write node's datatype/compression knobs win.
        let script = "Constant {\n inputs 0\n color {0.25 0.5 0.75 1}\n format_width 4\n format_height 4\n}\nWrite {\n inputs 1\n name Output\n channels rgba\n datatype f16\n compression zip16\n}";
        let (raster, parsed, target) =
            render_script(script, 1.0, Some("Output"), Some(&dir)).expect("render");

        let knob_path = dir.join("knobs.exr");
        export_exr_with_options(&knob_path, &raster, &parsed, target, None, None, None)
            .expect("export using Write knobs");
        // ZIP16 == 3, FLOAT == 2, HALF == 1 in the EXR header.
        let (compression, sample_types) = read_exr_header_summary(&knob_path);
        assert_eq!(compression, 3, "Write knob must select ZIP16");
        assert_eq!(
            sample_types,
            vec![1, 1, 1, 1],
            "Write knob must select HALF"
        );

        let loaded = tanova_io::load_exr(&knob_path.to_string_lossy(), None).expect("load CLI EXR");
        let pixel = loaded.sample_rgba(0, 0);
        for (actual, expected) in pixel.into_iter().zip([0.25, 0.5, 0.75, 1.0]) {
            assert!(
                (actual - expected).abs() <= 1e-3,
                "pixel {actual} vs {expected}"
            );
        }

        // `--out` routes .exr and .ppm by extension and rejects unknown ones.
        let routed_exr = write_format_aware(
            &dir.join("alias.exr"),
            &raster,
            &parsed,
            target,
            1.0,
            OutputOptions {
                colorspace: None,
                datatype: Some(ExrDatatype::F16),
                compression: Some(ExrCompression::Zip16),
            },
        )
        .expect("route .exr");
        assert!(routed_exr.exists());
        assert_eq!(read_exr_header_summary(&routed_exr), (3, vec![1, 1, 1, 1]));

        let routed_ppm = write_format_aware(
            &dir.join("alias.ppm"),
            &raster,
            &parsed,
            target,
            1.0,
            OutputOptions::default(),
        )
        .expect("route .ppm");
        let ppm_bytes = std::fs::read(&routed_ppm).expect("read PPM");
        assert!(ppm_bytes.starts_with(b"P6\n4 4\n255\n"));

        assert!(
            write_format_aware(
                &dir.join("alias.bmp"),
                &raster,
                &parsed,
                target,
                1.0,
                OutputOptions::default(),
            )
            .is_err(),
            "unknown --out extensions must fail cleanly"
        );

        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    fn cli_out_writes_native_png_jpeg_and_tiff_with_colorspace() {
        tanova_nodes::ensure_linked();
        let dir = std::env::temp_dir().join(format!("tanova-cli-stills-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create fixture directory");
        let path = dir.join("shot.tnv");
        let script = concat!(
            "Constant {\n inputs 0\n color {0.18 0.18 0.18 1}\n",
            " format_width 8\n format_height 8\n}\n",
            "Write {\n inputs 1\n name Output\n colorspace sRGB\n compression invalid\n}\n",
        );
        let expected = ColorSpace::Srgb.from_linear([0.18; 3])[0];
        for (extension, magic, override_space) in [
            ("png", b"\x89PNG".as_slice(), true),
            ("jpeg", b"\xff\xd8".as_slice(), false),
            ("TIFF", b"II\x2a\x00".as_slice(), false),
        ] {
            let source = if override_space {
                script.replace("colorspace sRGB", "colorspace Linear")
            } else {
                script.to_owned()
            };
            std::fs::write(&path, source).expect("write project");
            let template = dir.join(format!("out.%04d.{extension}"));
            let mut arguments = vec![
                "--script".into(),
                path.to_string_lossy().into_owned(),
                "--node".into(),
                "Output".into(),
                "--frame".into(),
                "7".into(),
                "--out".into(),
                template.to_string_lossy().into_owned(),
            ];
            if override_space {
                arguments.extend(["--colorspace".into(), "sRGB".into()]);
            }
            run_with_args(Args::parse_from(arguments).expect("parse still CLI"))
                .expect("CLI export");
            let output = dir.join(format!("out.0007.{extension}"));
            assert!(
                std::fs::read(&output)
                    .expect("native image bytes")
                    .starts_with(magic)
            );
            let loaded =
                tanova_io::load_image(&output.to_string_lossy(), None).expect("decode still");
            let pixel = loaded.sample_rgba(3, 5);
            assert!((pixel[0] - expected).abs() < 0.01, "{extension}: {pixel:?}");
            assert_eq!(pixel[3], 1.0);
        }
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    fn chroma_key_tnv_round_trips_cartridge_and_live_graph_values() {
        tanova_nodes::ensure_linked();
        let values = [
            ("screen_color", KnobValue::Color([0.125, 1.25, 0.25, 0.75])),
            ("view", KnobValue::Text("despilled".into())),
            ("mask_mode", KnobValue::Text("cut_inside".into())),
            ("dilate", KnobValue::Float(-1.5)),
            ("softness", KnobValue::Float(2.25)),
        ];
        let mut knobs = KnobTable::with_capacity(values.len());
        let mut graph = Dag::new();
        let node = NodeId(1);
        graph.add_node(node, "ChromaKey").expect("add ChromaKey");
        for (name, value) in &values {
            knobs.insert(*name, value.clone());
            graph
                .set_knob(node, *name, value.clone())
                .expect("set knob");
        }
        let cartridge = tanova_nodes::ChromaKeyNode::from_knobs(knobs);
        for script in [cartridge.serialize_to_tcl(), graph.export_to_tcl()] {
            let mut restored = Dag::new();
            load_nk_into_dag(&script, &mut restored).expect("parse exported .tnv");
            let node = restored.nodes().next().expect("restored ChromaKey");
            assert_eq!(node.kind, "ChromaKey");
            for (name, value) in &values {
                assert_eq!(node.knobs.get(name), Some(value), "{name}");
            }
        }
    }

    #[test]
    fn noise_hue_shift_grain_tnv_renders_headlessly_and_deterministically() {
        tanova_nodes::ensure_linked();
        let dir = std::env::temp_dir().join(format!("tanova-cli-m50-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("fixture directory");
        let script_path = dir.join("m50.tnv");
        let script = "\
Noise {
 inputs 0
 name NoisePlate
 type \"turbulence\"
 size 8
 zoffset 2.5
 octaves 2
 color {0.9 0.2 0.1 1}
 bg_color {0.1 0.3 0.6 1}
 output \"rgba\"
 format_width 16
 format_height 16
}
set N1 [stack 0]
push $N1
HueShift {
 inputs 1
 name NoiseGrade
 range_mode \"all\"
 hue_rotation 90
 saturation 0.9
 brightness 1.05
}
set N2 [stack 0]
push $N2
Grain {
 inputs 1
 name FilmGrain
 preset \"custom\"
 seed 23
 animate false
 size 1.5
 intensity 0.08
 apply_only_through_alpha false
}
set N3 [stack 0]
push $N3
Viewer {
 inputs 1
 name Viewer1
}
";
        std::fs::write(&script_path, script).expect("write .tnv fixture");
        let out_path = dir.join("m50.ppm");
        let args = Args::parse_from([
            "--script".to_owned(),
            script_path.to_string_lossy().into_owned(),
            "--frame".to_owned(),
            "3".to_owned(),
            "--out".to_owned(),
            out_path.to_string_lossy().into_owned(),
        ])
        .expect("parse headless M50 CLI arguments");
        run_with_args(args).expect("headless M50 .tnv render");

        let bytes = std::fs::read(&out_path).expect("read PPM output");
        assert!(
            bytes.starts_with(b"P6\n16 16\n255\n"),
            "headless render must emit a 16x16 PPM"
        );
        assert!(
            bytes[bytes.len() - 16..].iter().any(|byte| *byte != 0),
            "the M50 pipeline must produce non-zero pixels"
        );

        let first = render_script(script, 3.0, Some("FilmGrain"), None).expect("first render");
        let second = render_script(script, 3.0, Some("FilmGrain"), None).expect("second render");
        for y in 0..16 {
            for x in 0..16 {
                let pixel = first.0.sample_rgba(x, y);
                assert!(pixel.iter().all(|value| value.is_finite()));
                assert_eq!(pixel, second.0.sample_rgba(x, y), "({x}, {y})");
            }
        }
        std::fs::remove_dir_all(dir).expect("cleanup");
    }

    #[test]
    fn text_and_merge2_also_merge_tnv_render_headlessly() {
        tanova_nodes::ensure_linked();
        let text_script = "\
Text {
 inputs 0
 name Slate
 text {{=[frame]}}
 font \"bitmap\"
 size 16
 color {1 0.9 0.2 1}
 shadow false
 pos_x 0.05
 pos_y 0.25
 format_width 240
 format_height 96
}
set N1 [stack 0]
push $N1
Viewer {
 inputs 1
 name Viewer1
}
";
        let one = render_script(text_script, 1.0, None, None).expect("render Text frame 1");
        let ten = render_script(text_script, 10.0, None, None).expect("render Text frame 10");
        assert_eq!(
            one.0.sample_rgba(17, 30),
            [1.0, 0.9, 0.2, 1.0],
            "frame 1 must render the first digit glyph"
        );
        assert_eq!(
            one.0.sample_rgba(28, 38),
            [0.0, 0.0, 0.0, 0.0],
            "frame 1 has a single digit"
        );
        assert_eq!(
            ten.0.sample_rgba(28, 38),
            [1.0, 0.9, 0.2, 1.0],
            "frame 10 must render the trailing zero"
        );

        let aov_script = "\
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
 from0 \"red\"
 to0 \"spec.R\"
 bbox \"B\"
 mix 1
}
set N3 [stack 0]
push $N3
push $N1
Merge2 {
 inputs 2
 name MergeAov
 operation \"over\"
 bbox \"union\"
 also_merge \"all\"
 mix 1
}
set N4 [stack 0]
push $N4
Shuffle {
 inputs 1
 name ShowAov
 red \"spec.R\"
 green \"spec.R\"
 blue \"spec.R\"
 alpha \"white\"
}
set N5 [stack 0]
push $N5
Viewer {
 inputs 1
 name Viewer1
}
";
        let merged = render_script(aov_script, 1.0, None, None).expect("render AOV chain");
        for y in 0..16 {
            for x in 0..16 {
                assert_eq!(
                    merged.0.sample_rgba(x, y),
                    [0.25, 0.25, 0.25, 1.0],
                    "also_merge all must route spec.R to RGB at ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn bench_baseline_lookup_and_delta_formatting() {
        assert_eq!(baseline_ms(BASELINE_V075_FULL, "Grade"), Some(42.08));
        assert_eq!(
            baseline_ms(BASELINE_V075_PROXY, "Blur (size=12)"),
            Some(83.76)
        );
        assert_eq!(baseline_ms(BASELINE_V075_FULL, "Merge2 (over)"), None);

        // A faster run reports a negative delta with an explicit sign.
        assert_eq!(format_delta(40.0, 10.0), "-75.0%");
        // A slower run reports a positive delta.
        assert_eq!(format_delta(10.0, 12.0), "+20.0%");
        // Equal timings are neutral.
        assert_eq!(format_delta(10.0, 10.0), "+0.0%");
        // Missing or unusable baselines collapse to a dash.
        assert_eq!(format_delta(0.0, 12.0), "-");
        assert_eq!(format_delta(f64::NAN, 12.0), "-");

        let header = format!(
            "{:<24} {:>8} {:>9} {:>8} {:>10}",
            "OP", "ms", "v0.7.5", "delta %", "held MiB"
        );
        assert!(header.is_ascii(), "bench header must stay pure ASCII");
        assert!(header.len() <= 80, "bench header must fit 80 columns");
        let delta = format_delta(42.08, 10.0);
        assert!(delta.is_ascii() && delta.starts_with('-'));
        assert!(delta.len() <= 8, "delta column must stay narrow");
    }

    /// CLI render parity: a live per-frame `{{frame / 10.0}}` expression
    /// rendered through `render_script` matches direct `Dag::evaluate_pull`
    /// pixels at both frames.
    #[test]
    fn cli_render_matches_direct_pull_for_live_expression() {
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
        let target_name = "Grade1";

        // CLI path at frames 1 and 10.
        let at_one_cli =
            render_script(script, 1.0, Some(target_name), None).expect("render frame 1");
        let at_ten_cli =
            render_script(script, 10.0, Some(target_name), None).expect("render frame 10");

        // Direct DAG path.
        let mut dag = Dag::new();
        load_nk_into_dag(script, &mut dag).expect("parse should succeed");
        let target = dag
            .nodes()
            .find(|node| {
                node.knobs.get("name").and_then(|value| match value {
                    KnobValue::Text(text) => Some(text.as_str()),
                    _ => None,
                }) == Some(target_name)
            })
            .map(|node| node.id)
            .expect("Grade1 node");
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));
        let at_one_direct = dag
            .evaluate_pull(target, &ctx, &governor, &epoch, target_epoch)
            .expect("pull frame 1");
        ctx.insert(Time(10.0));
        let at_ten_direct = dag
            .evaluate_pull(target, &ctx, &governor, &epoch, target_epoch)
            .expect("pull frame 10");

        assert_eq!(
            at_one_cli.0.sample_rgba(0, 0),
            at_one_direct
                .get::<Raster2D>()
                .expect("raster")
                .sample_rgba(0, 0),
            "CLI and direct pull must agree at frame 1"
        );
        assert_eq!(
            at_ten_cli.0.sample_rgba(0, 0),
            at_ten_direct
                .get::<Raster2D>()
                .expect("raster")
                .sample_rgba(0, 0),
            "CLI and direct pull must agree at frame 10"
        );
        assert_ne!(
            at_one_cli.0.sample_rgba(0, 0),
            at_ten_cli.0.sample_rgba(0, 0),
            "the live expression must change per frame"
        );
    }

    /// CLI render parity: a `tanova_clone` node rendered through `render_script`
    /// matches its source's direct-pull pixels, and the clone link survives
    /// export/reload through the CLI.
    #[test]
    fn cli_render_matches_direct_pull_for_clone() {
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
Write {
 inputs 1
 name Output
}
";
        let target_name = "Output";

        let cli = render_script(script, 1.0, Some(target_name), None).expect("render clone");

        let mut dag = Dag::new();
        load_nk_into_dag(script, &mut dag).expect("parse should succeed");
        let target = dag
            .nodes()
            .find(|node| {
                node.knobs.get("name").and_then(|value| match value {
                    KnobValue::Text(text) => Some(text.as_str()),
                    _ => None,
                }) == Some(target_name)
            })
            .map(|node| node.id)
            .expect("Output node");
        let governor = MemoryGovernor::new(usize::MAX);
        let epoch = RenderEpoch::new();
        let target_epoch = epoch.bump();
        let mut ctx = EvalContext::new();
        ctx.insert(Time(1.0));
        let direct = dag
            .evaluate_pull(target, &ctx, &governor, &epoch, target_epoch)
            .expect("pull clone");

        assert_eq!(
            cli.0.sample_rgba(0, 0),
            direct.get::<Raster2D>().expect("raster").sample_rgba(0, 0),
            "CLI clone render must match direct pull"
        );

        // Round-trip through the CLI's parsed script keeps the clone link.
        let exported = dag.export_to_tcl();
        assert!(
            exported.contains(" tanova_clone $N1\n"),
            "clone link grammar missing: {exported}"
        );
    }

    #[test]
    fn merge_bench_graph_evaluates_cleanly_at_small_resolution() {
        tanova_nodes::ensure_linked();
        let mut dag = Dag::new();
        let governor = MemoryGovernor::new(512 * 1024 * 1024);
        let epoch = RenderEpoch::new();
        let ctx = EvalContext::new();
        let (checker, grade, viewer) = build_merge_graph(&mut dag, 256, 256).expect("merge graph");

        let _ = dag
            .evaluate_pull(checker, &ctx, &governor, &epoch, epoch.current())
            .expect("warm checker");
        let _ = dag
            .evaluate_pull(grade, &ctx, &governor, &epoch, epoch.current())
            .expect("warm grade");
        let packet = dag
            .evaluate_pull(viewer, &ctx, &governor, &epoch, epoch.current())
            .expect("merge pull");
        let raster = packet.get::<Raster2D>().expect("merge raster");
        assert_eq!((raster.format.width, raster.format.height), (256, 256));

        // Interior and edge pixels stay finite with in-range alpha.
        for (x, y) in [
            (0, 0),
            (127, 127),
            (128, 128),
            (255, 127),
            (127, 255),
            (255, 255),
        ] {
            let pixel = raster.sample_rgba(x, y);
            assert!(
                pixel.iter().all(|value| value.is_finite()),
                "non-finite at ({x}, {y}): {pixel:?}"
            );
            assert!(
                (0.0..=1.0).contains(&pixel[3]),
                "alpha out of range at ({x}, {y}): {}",
                pixel[3]
            );
        }
    }
}
