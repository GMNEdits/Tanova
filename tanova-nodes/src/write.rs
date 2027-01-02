//! `Write`: renders a frame sequence to multi-channel OpenEXR on disk.
//!
//! The cartridge is a **pure zero-copy passthrough** of `PortId(0)` during
//! interactive evaluation, so wiring `Grade -> Write -> Viewer` lets the
//! artist view the `Write` node's output without writing files. File output
//! only happens when the kernel processes `KernelMessage::ExecuteWriteNode`.

use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tanova_io::{
    ExrCompression, ExrDatatype, ExrWriteOptions, MediaFormat, resolve_sequence_path,
    write_image_to_path_with_options_and_cancel,
};
use tanova_kernel::{
    EvalContext, KnobTable, KnobValue, NodeCartridgeDescriptor, NodeError, NodeTrait, Packet,
};
use tanova_render::Raster2D;

use crate::util::{int_knob, text_knob};

/// Default `file` knob: a padded sequence pattern.
pub const DEFAULT_FILE: &str = "render.%04d.exr";
/// Default `channels` knob.
pub const DEFAULT_CHANNELS: &str = "rgba";
pub const DEFAULT_DATATYPE: &str = "f32";
pub const DEFAULT_COMPRESSION: &str = "rle";
/// Default first frame.
pub const DEFAULT_FIRST: i64 = 1;
/// Default last frame.
pub const DEFAULT_LAST: i64 = 1;

/// Default knob values for a fresh [`WriteNode`].
pub fn default_knobs() -> KnobTable {
    let mut knobs = KnobTable::with_capacity(7);
    knobs.insert("colorspace", KnobValue::Text("Linear".into()));
    knobs.insert("file", KnobValue::Text(DEFAULT_FILE.to_string()));
    knobs.insert("channels", KnobValue::Text(DEFAULT_CHANNELS.to_string()));
    knobs.insert("datatype", KnobValue::Text(DEFAULT_DATATYPE.into()));
    knobs.insert("compression", KnobValue::Text(DEFAULT_COMPRESSION.into()));
    knobs.insert("first", KnobValue::Int(DEFAULT_FIRST));
    knobs.insert("last", KnobValue::Int(DEFAULT_LAST));
    knobs
}

/// A `Write` node: passes its input through interactively, writes to disk on
/// `ExecuteWriteNode`.
#[derive(Debug, Clone)]
pub struct WriteNode {
    knobs: KnobTable,
}

impl Default for WriteNode {
    fn default() -> Self {
        Self {
            knobs: default_knobs(),
        }
    }
}

impl WriteNode {
    /// Creates a writer with default knobs.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a writer over an existing knob table.
    pub fn from_knobs(knobs: KnobTable) -> Self {
        Self { knobs }
    }

    /// Borrows the node's knobs.
    pub fn knobs(&self) -> &KnobTable {
        &self.knobs
    }
}

impl NodeTrait for WriteNode {
    fn evaluate(&self, _ctx: &EvalContext, inputs: &[Packet]) -> Result<Packet, NodeError> {
        // Interactive evaluation is a pure passthrough: no file I/O happens
        // here, so scratching sliders or viewing the `Write` node never
        // touches disk.
        Ok(inputs.first().cloned().unwrap_or_default())
    }

    fn serialize_to_tcl(&self) -> String {
        let mut options = String::new();
        for (name, default) in [
            ("datatype", DEFAULT_DATATYPE),
            ("compression", DEFAULT_COMPRESSION),
        ] {
            let value = text_knob(&self.knobs, name, default);
            if value != default {
                use std::fmt::Write as _;
                let value = value.replace('\\', "\\\\").replace('"', r#"\""#);
                let _ = write!(options, "\n {name} \"{value}\"");
            }
        }
        format!(
            "Write {{\n file \"{}\"\n channels \"{}\"\n first {}\n last {}{}{options}\n}}",
            text_knob(&self.knobs, "file", DEFAULT_FILE),
            text_knob(&self.knobs, "channels", DEFAULT_CHANNELS),
            int_knob(&self.knobs, "first", DEFAULT_FIRST),
            int_knob(&self.knobs, "last", DEFAULT_LAST),
            crate::colorspace::serialize_media_space(&self.knobs),
        )
    }
}

/// Exports a single evaluated frame to disk using the `Write` node's knobs.
///
/// Resolves the `"file"` pattern via [`resolve_sequence_path`] for `frame`
/// when it contains `%` or `#` tokens. For plain filenames (e.g. `shot.exr`),
/// auto-numbers each frame as `{base_stem}.{:04}.{ext}` so rendering frames
/// `1..=3` produces distinct files (`shot.0001.exr`, `shot.0002.exr`,
/// `shot.0003.exr`) instead of overwriting the same file.
pub fn export_packet_with_write_knobs(
    packet: &Packet,
    knobs: &KnobTable,
    frame: f64,
) -> Result<PathBuf, NodeError> {
    export_packet_to_path(packet, knobs, resolve_write_output_path(knobs, frame), None)
}

/// Exports a single frame with media paths relative to the active project.
///
/// Honors any [`tanova_kernel::types::WriteCancelFlag`] stored in `ctx`.
pub fn export_packet_with_write_knobs_in_context(
    packet: &Packet,
    knobs: &KnobTable,
    ctx: &EvalContext,
    frame: f64,
) -> Result<PathBuf, NodeError> {
    let cancel = ctx
        .get::<tanova_kernel::types::WriteCancelFlag>()
        .map(|flag| flag.0.as_ref());
    export_packet_with_write_knobs_in_context_and_cancel(packet, knobs, ctx, frame, cancel)
}

/// Exports a single frame with media paths relative to the active project and
/// explicit cooperative cancellation.
pub fn export_packet_with_write_knobs_in_context_and_cancel(
    packet: &Packet,
    knobs: &KnobTable,
    ctx: &EvalContext,
    frame: f64,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, NodeError> {
    export_packet_to_path(
        packet,
        knobs,
        resolve_write_output_path_in_context(knobs, ctx, frame),
        cancel,
    )
}

fn export_packet_to_path(
    packet: &Packet,
    knobs: &KnobTable,
    resolved_path: PathBuf,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, NodeError> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err(NodeError::Cancelled);
    }
    let raster = packet
        .get::<Raster2D>()
        .ok_or_else(|| NodeError::ExecutionFailed("Write input has no Raster2D image".into()))?;
    if resolved_path.as_os_str().is_empty() {
        return Err(NodeError::ExecutionFailed(
            "Write `file` knob is empty".into(),
        ));
    }
    let options = if matches!(
        MediaFormat::from_path(&resolved_path),
        Some(MediaFormat::Exr) | None
    ) {
        let datatype = text_knob(knobs, "datatype", DEFAULT_DATATYPE);
        let compression = text_knob(knobs, "compression", DEFAULT_COMPRESSION);
        ExrWriteOptions {
            datatype: ExrDatatype::from_name(&datatype).ok_or_else(|| NodeError::InvalidKnob {
                knob: "datatype".into(),
                reason: format!("unknown EXR datatype {datatype:?} (expected f32 or f16)"),
            })?,
            compression: ExrCompression::from_name(&compression).ok_or_else(|| NodeError::InvalidKnob {
                knob: "compression".into(),
                reason: format!("unknown EXR compression {compression:?} (expected rle, zip, zip1, piz, dwaa, or uncompressed)"),
            })?,
        }
    } else {
        ExrWriteOptions::default()
    };
    let channels = text_knob(knobs, "channels", DEFAULT_CHANNELS);
    let space = crate::colorspace::parse_space(knobs, "colorspace")?;
    let encoded;
    let raster = if space == tanova_render::ColorSpace::Linear {
        raster
    } else {
        encoded = tanova_render::colorspace_raster(
            raster,
            None,
            tanova_render::ColorSpace::Linear,
            space,
            1.0,
            None,
        )?;
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(NodeError::Cancelled);
        }
        &encoded
    };
    write_image_to_path_with_options_and_cancel(
        &resolved_path,
        raster,
        &channels,
        options,
        cancel,
    )?;
    Ok(resolved_path)
}

/// Resolves the same output path used by the encoder, including plain filenames.
pub fn resolve_write_output_path(knobs: &KnobTable, frame: f64) -> PathBuf {
    resolve_write_path_from_str(&text_knob(knobs, "file", DEFAULT_FILE), frame)
}

/// Resolves the encoder's output path relative to the active project.
pub fn resolve_write_output_path_in_context(
    knobs: &KnobTable,
    ctx: &EvalContext,
    frame: f64,
) -> PathBuf {
    let file = text_knob(knobs, "file", DEFAULT_FILE);
    let pattern = tanova_io::resolve_project_path(&file, ctx.project_dir());
    resolve_write_path_from_str(&pattern.to_string_lossy(), frame)
}

fn resolve_write_path_from_str(file: &str, frame: f64) -> PathBuf {
    if file.is_empty() {
        return PathBuf::new();
    }
    let expanded = resolve_sequence_path(file, frame);
    if expanded != file {
        let path = PathBuf::from(expanded);
        let extension = Path::new(file)
            .extension()
            .and_then(|extension| extension.to_str());
        if extension.is_none_or(|extension| resolve_sequence_path(extension, frame) != extension) {
            let mut path = path.into_os_string();
            path.push(".exr");
            return PathBuf::from(path);
        }
        return path;
    }

    let path = Path::new(file);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let ext = path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("exr");
    let base_stem = strip_trailing_frame_suffix(&stem);
    let frame = frame.round() as i64;
    parent.join(format!("{base_stem}.{frame:04}.{ext}"))
}

/// Strips a trailing frame suffix from a stem: either `.<digits>` or
/// `_<digits>` at the end. Returns the stem unchanged if no such suffix
/// exists.
fn strip_trailing_frame_suffix(stem: &str) -> String {
    // Check for `_<digits>` suffix first (e.g. `shot_001` -> `shot`).
    if let Some(underscore_pos) = stem.rfind('_') {
        let after = &stem[underscore_pos + 1..];
        if !after.is_empty() && after.chars().all(|c| c.is_ascii_digit()) {
            return stem[..underscore_pos].to_string();
        }
    }
    // Check for `.<digits>` suffix (e.g. `shot.0001` -> `shot`).
    if let Some(dot_pos) = stem.rfind('.') {
        let after = &stem[dot_pos + 1..];
        if !after.is_empty() && after.chars().all(|c| c.is_ascii_digit()) {
            return stem[..dot_pos].to_string();
        }
    }
    stem.to_string()
}

fn factory() -> Arc<dyn NodeTrait> {
    Arc::new(WriteNode::new())
}

inventory::submit! {
    NodeCartridgeDescriptor {
        kind: "Write",
        default_knobs,
        factory,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_and_read_colorspace_tags_round_trip_encoded_exr_back_to_linear() {
        use tanova_render::{Channel, ColorSpace, Format};
        let root = std::env::temp_dir().join(format!("tanova-logc-test-{}", std::process::id()));
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::ProjectDir(root.clone()));
        let values = [0.18, 0.33, 0.75, 1.0];
        let mut raster = Raster2D::for_format(Format::new("test", 2, 2, 1.0));
        for (channel, value) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .zip(values)
        {
            raster.set_pixel(channel, 0, 0, value, None).expect("pixel");
        }
        let mut packet = Packet::new();
        packet.insert(raster);
        let mut write = default_knobs();
        write.insert("file", KnobValue::Text("test.exr".into()));
        write.insert("colorspace", KnobValue::Text("LogC3".into()));
        assert!(
            WriteNode::from_knobs(write.clone())
                .serialize_to_tcl()
                .contains("colorspace \"LogC3\"")
        );
        let path =
            export_packet_with_write_knobs_in_context(&packet, &write, &ctx, 1.0).expect("export");
        let raw = tanova_io::load_exr(&path.to_string_lossy(), None)
            .expect("load raw EXR")
            .sample_rgba(0, 0);
        assert!((raw[0] - 0.18).abs() > 0.01);
        let expected = ColorSpace::LogC3.from_linear([0.18, 0.33, 0.75]);
        for (actual, expected) in raw.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5);
        }
        let mut read = crate::read::default_knobs();
        read.insert("file", KnobValue::Text("test.0001.exr".into()));
        read.insert("colorspace", KnobValue::Text("LogC3".into()));
        let read = crate::ReadNode::from_knobs(read);
        assert!(read.serialize_to_tcl().contains("colorspace \"LogC3\""));
        let decoded = read.evaluate(&ctx, &[]).expect("decode EXR");
        for (actual, expected) in decoded
            .get::<Raster2D>()
            .expect("raster")
            .sample_rgba(0, 0)
            .into_iter()
            .zip(values)
        {
            assert!((actual - expected).abs() < 1e-4);
        }
        std::fs::remove_dir_all(root).expect("cleanup");
    }

    #[test]
    fn resolved_output_path_matches_export_for_patterns_and_rounding() {
        let root = std::env::temp_dir().join(format!("tanova-write-path-{}", std::process::id()));
        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(tanova_render::Format::new(
            "test", 2, 2, 1.0,
        )));
        for (pattern, expected) in [
            ("shot.%02d.exr", "shot.13.exr"),
            ("shot.%05d", "shot.00013.exr"),
            ("shot.#####.exr", "shot.00013.exr"),
            ("shot.%d.exr", "shot.13.exr"),
            ("shot.0042.exr", "shot.0013.exr"),
            ("shot_0042.exr", "shot.0013.exr"),
            ("shot.%literal.exr", "shot.%literal.0013.exr"),
        ] {
            let mut knobs = default_knobs();
            knobs.insert(
                "file",
                KnobValue::Text(root.join(pattern).to_string_lossy().into_owned()),
            );
            let resolved = resolve_write_output_path(&knobs, 12.8);
            assert_eq!(resolved, root.join(expected));
            let exported = export_packet_with_write_knobs(&packet, &knobs, 12.8).expect("EXR");
            assert_eq!(exported, resolved);
            assert!(exported.is_file());
        }
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn context_resolver_and_exporter_share_project_relative_destination() {
        let root =
            std::env::temp_dir().join(format!("tanova-write-project-{}", std::process::id()));
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::ProjectDir(root.clone()));
        let mut knobs = default_knobs();
        knobs.insert("file", KnobValue::Text("renders/out.exr".into()));
        let mut packet = Packet::new();
        packet.insert(Raster2D::for_format(tanova_render::Format::new(
            "test", 2, 2, 1.0,
        )));

        let expected = root.join("renders/out.0001.exr");
        assert_eq!(
            resolve_write_output_path_in_context(&knobs, &ctx, 1.0),
            expected
        );
        let written = export_packet_with_write_knobs_in_context(&packet, &knobs, &ctx, 1.0)
            .expect("write project EXR");
        assert_eq!(written, expected);
        assert!(written.is_file());
        assert_eq!(
            resolve_write_output_path(&knobs, 1.0),
            Path::new("renders/out.0001.exr")
        );

        knobs.insert("file", KnobValue::Text(String::new()));
        assert!(
            resolve_write_output_path_in_context(&knobs, &ctx, 1.0)
                .as_os_str()
                .is_empty()
        );
        assert!(export_packet_with_write_knobs_in_context(&packet, &knobs, &ctx, 1.0).is_err());
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn write_and_read_stills_use_native_formats_and_colorspace() {
        use tanova_render::{Channel, Format};

        let root = std::env::temp_dir().join(format!("tanova-still-nodes-{}", std::process::id()));
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::ProjectDir(root.clone()));
        let mut raster = Raster2D::for_format(Format::new("test", 8, 8, 1.0));
        for y in 0..8 {
            for x in 0..8 {
                for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
                    raster.set_pixel(channel, x, y, 0.18, None).expect("pixel");
                }
                raster
                    .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                    .expect("alpha");
            }
        }
        let mut packet = Packet::new();
        packet.insert(raster);

        for (extension, magic) in [
            ("png", b"\x89PNG".as_slice()),
            ("jpg", b"\xff\xd8".as_slice()),
            ("tif", b"II\x2a\x00".as_slice()),
        ] {
            let mut write = default_knobs();
            write.insert("file", KnobValue::Text(format!("test.{extension}")));
            write.insert("colorspace", KnobValue::Text("sRGB".into()));
            write.insert(
                "compression",
                KnobValue::Text("unused-invalid-exr-setting".into()),
            );
            let path = export_packet_with_write_knobs_in_context(&packet, &write, &ctx, 1.0)
                .expect("write native still");
            assert!(
                std::fs::read(&path)
                    .expect("still bytes")
                    .starts_with(magic)
            );

            let mut read = crate::read::default_knobs();
            read.insert("file", KnobValue::Text(format!("test.0001.{extension}")));
            read.insert("colorspace", KnobValue::Text("sRGB".into()));
            let decoded = crate::ReadNode::from_knobs(read)
                .evaluate(&ctx, &[])
                .expect("read still");
            let rgba = decoded.get::<Raster2D>().expect("raster").sample_rgba(2, 2);
            assert!((rgba[0] - 0.18).abs() < 0.01, "{extension}: {rgba:?}");
            assert_eq!(rgba[3], 1.0);
        }
        std::fs::remove_dir_all(root).expect("remove fixtures");
    }

    #[test]
    fn write_exr_options_reach_the_header_and_keep_depth() {
        use exr::prelude::{Compression, SampleType};
        use tanova_render::{Channel, Format};

        let dir = std::env::temp_dir().join(format!("tanova-desktop-exr-{}", std::process::id()));
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::ProjectDir(dir.clone()));
        let mut raster = Raster2D::for_format(Format::new("test", 32, 32, 1.0));
        let expected = [0.25, 0.5, 0.75, 1.0];
        for y in 0..32 {
            for x in 0..32 {
                for (channel, value) in [
                    (Channel::RgbaRed, expected[0]),
                    (Channel::RgbaGreen, expected[1]),
                    (Channel::RgbaBlue, expected[2]),
                    (Channel::RgbaAlpha, expected[3]),
                    (Channel::DepthZ, 2.0),
                ] {
                    raster
                        .set_pixel(channel, x, y, value, None)
                        .expect("fixture pixel");
                }
            }
        }
        let mut packet = Packet::new();
        packet.insert(raster);
        let mut knobs = default_knobs();
        knobs.insert("file", KnobValue::Text("frame.exr".into()));
        knobs.insert("datatype", KnobValue::Text("f16".into()));
        knobs.insert("channels", KnobValue::Text("all".into()));
        for (name, expected_compression, tolerance) in [
            ("zip", Compression::ZIP16, 1e-3),
            ("piz", Compression::PIZ, 1e-3),
            ("dwaa", Compression::DWAA(None), 2e-2),
        ] {
            knobs.insert("compression", KnobValue::Text(name.into()));
            let path = export_packet_with_write_knobs_in_context(&packet, &knobs, &ctx, 1.0)
                .expect("export desktop EXR");
            let metadata = exr::meta::MetaData::read_from_file(&path, false).expect("EXR header");
            let header = metadata.headers.first().expect("EXR layer");
            assert_eq!(header.compression, expected_compression);
            assert_eq!(header.channels.list.len(), 5);
            assert!(
                header
                    .channels
                    .list
                    .iter()
                    .any(|channel| channel.name.as_slice() == b"Z")
            );
            assert!(
                header
                    .channels
                    .list
                    .iter()
                    .all(|channel| channel.sample_type == SampleType::F16)
            );
            assert!(tanova_io::is_resumable_image(&path));
            let loaded = tanova_io::load_image(&path.to_string_lossy(), None).expect("load EXR");
            for (actual, expected) in loaded.sample_rgba(12, 24).into_iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "{name}: {actual} vs {expected}"
                );
            }
            assert!((loaded.sample(&Channel::DepthZ, 12, 24) - 2.0).abs() <= tolerance);
        }
        for name in ["compression", "datatype"] {
            knobs.insert("datatype", KnobValue::Text("f16".into()));
            knobs.insert("compression", KnobValue::Text("zip".into()));
            knobs.insert(name, KnobValue::Text("invalid".into()));
            assert!(matches!(
                export_packet_with_write_knobs_in_context(&packet, &knobs, &ctx, 1.0),
                Err(NodeError::InvalidKnob { knob, .. }) if knob == name
            ));
        }
        std::fs::remove_dir_all(dir).expect("remove fixtures");
    }

    #[test]
    fn write_serializes_only_nondefault_exr_options() {
        let default = WriteNode::new().serialize_to_tcl();
        assert!(!default.contains("datatype"));
        assert!(!default.contains("compression"));

        let mut knobs = default_knobs();
        knobs.insert("datatype", KnobValue::Text("f16".into()));
        knobs.insert("compression", KnobValue::Text("piz".into()));
        let options = WriteNode::from_knobs(knobs).serialize_to_tcl();
        assert!(options.contains("datatype \"f16\""));
        assert!(options.contains("compression \"piz\""));
    }

    #[test]
    fn default_write_knobs() {
        let knobs = default_knobs();
        assert_eq!(
            knobs.get("file"),
            Some(&KnobValue::Text(DEFAULT_FILE.to_string()))
        );
        assert_eq!(
            knobs.get("channels"),
            Some(&KnobValue::Text(DEFAULT_CHANNELS.to_string()))
        );
        assert_eq!(knobs.get("first"), Some(&KnobValue::Int(DEFAULT_FIRST)));
        assert_eq!(knobs.get("last"), Some(&KnobValue::Int(DEFAULT_LAST)));
    }

    #[test]
    fn write_is_passthrough() {
        let node = WriteNode::new();
        let packet = tanova_kernel::Packet::new();
        let result = node.evaluate(&EvalContext::new(), &[packet]);
        assert!(result.is_ok());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn serialization_lists_the_nuke_knobs() {
        let node = WriteNode::new();
        assert_eq!(
            node.serialize_to_tcl(),
            "Write {\n file \"render.%04d.exr\"\n channels \"rgba\"\n first 1\n last 1\n}"
        );
    }

    #[test]
    fn export_packet_honors_write_cancel_flag_in_context() {
        let serial = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tanova-write-cancel-{}-{serial}",
            std::process::id()
        ));
        let mut knobs = default_knobs();
        knobs.insert("file", KnobValue::Text("out.%04d.exr".into()));
        let mut ctx = EvalContext::new();
        ctx.insert(tanova_kernel::ProjectDir(dir.clone()));
        ctx.insert(tanova_kernel::types::WriteCancelFlag(Arc::new(
            AtomicBool::new(true),
        )));
        let raster = Raster2D::new(
            tanova_render::Format::new("test", 8, 8, 1.0),
            tanova_render::BBox::new(0, 0, 8, 8),
            tanova_render::EdgeMode::BlackOutside,
        );
        let mut packet = tanova_kernel::Packet::new();
        packet.insert(raster);
        let err = export_packet_with_write_knobs_in_context(&packet, &knobs, &ctx, 1.0)
            .expect_err("cancelled write must abort");
        assert_eq!(err, NodeError::Cancelled);
        assert!(!dir.exists());
    }
}
