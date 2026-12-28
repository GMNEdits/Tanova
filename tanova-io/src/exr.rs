//! Safe OpenEXR ingestion.
//!
//! EXR files are hostile input: they may be missing channels, carry f16 data,
//! use a data window larger than the display window, or be truncated. Nothing
//! in this module indexes a channel or a pixel without a bounds check, and
//! every failure is reported as a [`NodeError`] so the kernel can keep running.
//!
//! Besides the RGBA beauty channels, the loader imports flat depth (`Z` or
//! `depth.Z`) and arbitrary AOV channels (`specular.R`, `diffuse.B`, …) so a
//! file written with `write_exr_to_path(..., "all")` round-trips losslessly.

use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use exr::prelude::{
    AnyChannel, AnyChannels, Blocks, Compression, Encoding, FlatSamples, Image, ImageAttributes,
    IntegerBounds, Layer, LayerAttributes, LineOrder, SmallVec, Vec2, WritableImage, f16,
    read_all_flat_layers_from_file,
};
use tanova_kernel::{MemoryGovernor, NodeError};
use tanova_render::{
    BBox, Channel, ChannelPlane, EdgeMode, Format, Raster2D, TILE_PIXELS, TILE_SIZE, TileBuffer,
    world_to_tile,
};

/// Checks the OpenEXR signature and complete header without decoding pixels.
pub fn is_valid_exr_header(path: &Path) -> bool {
    exr::meta::MetaData::read_from_file(path, false).is_ok()
}

/// Checks the header, chunk offsets, and final stored chunk before skipping a frame.
pub fn is_resumable_exr(path: &Path) -> bool {
    let has_complete_tail = || -> Option<bool> {
        let file = std::fs::File::open(path).ok()?;
        let len = file.metadata().ok()?.len();
        let mut reader = BufReader::new(file);
        let metadata = exr::meta::MetaData::read_from_buffered(&mut reader, false).ok()?;
        let count = metadata.headers.iter().try_fold(0_u64, |count, header| {
            count.checked_add(u64::try_from(header.chunk_count).ok()?)
        })?;
        let table_end = reader
            .stream_position()
            .ok()?
            .checked_add(count.checked_mul(8)?)?;
        if count == 0 || table_end >= len {
            return Some(false);
        }
        let mut last = table_end;
        for _ in 0..count {
            let mut bytes = [0; 8];
            reader.read_exact(&mut bytes).ok()?;
            let offset = u64::from_le_bytes(bytes);
            if !(table_end..len).contains(&offset) {
                return Some(false);
            }
            last = last.max(offset);
        }
        // The greatest file offset also works for decreasing scanlines and
        // unordered tiles. Read only this compressed chunk to detect EOF.
        reader.seek(SeekFrom::Start(last)).ok()?;
        Some(exr::block::chunk::Chunk::read(&mut reader, &metadata).is_ok())
    };
    has_complete_tail().unwrap_or(false)
}

/// Options controlling how an EXR file is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExrLoadOptions {
    /// Keep pixels outside the display window instead of clipping to it.
    ///
    /// When `true`, the raster `bbox` follows the file's `dataWindow`
    /// (which may start at negative coordinates or extend past the display
    /// size) while `format` stays sized to the `displayWindow`.
    pub preserve_overscan: bool,
}

/// Loads an EXR file with the default [`ExrLoadOptions`] (overscan clipped).
pub fn load_exr(path: &str, governor: Option<&MemoryGovernor>) -> Result<Raster2D, NodeError> {
    load_exr_with_options(path, ExrLoadOptions::default(), governor)
}

/// Loads every flat layer of an EXR file into a governed [`Raster2D`].
///
/// Layer 0 (the primary beauty part) maps `R`/`G`/`B`/`A` (with `Y` luma
/// fallback) plus `Z`/`depth.Z` and arbitrary flat AOVs exactly as before.
/// Additional parts/layers are imported as qualified `Channel::Custom`
/// planes (see [`secondary_channel_target`]) so multi-part renders from
/// Maya, Houdini, or Blender keep their AOVs instead of silently dropping
/// Parts 1..N.
///
/// With [`ExrLoadOptions::preserve_overscan`] the file's `dataWindow` is kept
/// in full and mapped relative to the `displayWindow`, so negative and
/// extended plate margins survive a round trip.
pub fn load_exr_with_options(
    path: &str,
    options: ExrLoadOptions,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    if !Path::new(path).exists() {
        return Err(NodeError::Other(format!("EXR file not found: {path}")));
    }

    let image = read_all_flat_layers_from_file(path)
        .map_err(|error| NodeError::Other(format!("failed to read EXR `{path}`: {error}")))?;
    if image.layer_data.is_empty() {
        return Err(NodeError::Other(format!("EXR file has no layers: {path}")));
    }

    let display = image.attributes.display_window;
    let Some(primary_layer) = image.layer_data.first() else {
        return Err(NodeError::Other(format!(
            "EXR file has no flat layers: {path}"
        )));
    };

    let mut raster = raster_from_layer(primary_layer, &image.attributes, options, governor)?;

    for (index, layer) in image.layer_data.iter().enumerate().skip(1) {
        merge_secondary_layer(&mut raster, layer, display, index, options, governor)?;
    }

    Ok(raster)
}

static NEXT_WRITE_TEMP: AtomicU64 = AtomicU64::new(0);

/// Parses POSIX `df -kP` output and returns the available bytes.
///
/// The second line carries `Filesystem 1024-blocks Used Available Capacity
/// Mounted on`; field index 3 is the available kibibyte count.
#[cfg_attr(windows, allow(dead_code))]
fn parse_unix_df_kib_output(stdout: &str) -> Option<u64> {
    stdout
        .lines()
        .nth(1)
        .and_then(|line| {
            let mut fields = line.split_whitespace();
            fields.nth(3)?.parse::<u64>().ok()
        })
        .and_then(|kib| kib.checked_mul(1024))
}

/// Extracts the local drive letter from a Windows path.
///
/// Verbatim prefixes are stripped (`\\?\C:\...`). UNC paths
/// (`\\server\share`, `\\?\UNC\server\share`) return `None` because their free
/// space cannot be queried through a local drive letter.
#[cfg_attr(not(windows), allow(dead_code))]
fn extract_windows_drive_letter(path_str: &str) -> Option<char> {
    let path = path_str.trim_start();
    let path = if let Some(rest) = path.strip_prefix(r"\\?\") {
        if rest
            .get(..4)
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("UNC\\"))
        {
            return None;
        }
        rest
    } else if path.starts_with(r"\\") {
        return None;
    } else {
        path
    };
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        Some((bytes[0] as char).to_ascii_uppercase())
    } else {
        None
    }
}

/// Parses PowerShell's `(Get-PSDrive -Name 'C').Free` output.
///
/// PowerShell may print warnings around the number, so the first non-empty
/// line that parses as a `u64` wins.
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_windows_free_bytes_output(stdout: &str) -> Option<u64> {
    stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .find_map(|line| line.parse::<u64>().ok())
}

/// Fails when the reported free space is below the requested floor.
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
fn verify_available_space(
    target_path: &Path,
    available: u64,
    min_bytes: u64,
) -> Result<Option<u64>, NodeError> {
    if available < min_bytes {
        return Err(NodeError::ExecutionFailed(format!(
            "Insufficient disk space on {}: {available} bytes available, {min_bytes} needed",
            target_path.display()
        )));
    }
    Ok(Some(available))
}

/// Resolves the closest existing directory at or above `target_path`.
#[cfg_attr(not(any(unix, windows)), allow(dead_code))]
fn nearest_existing_directory(target_path: &Path) -> Option<PathBuf> {
    target_path.ancestors().find_map(|path| {
        let path = if path.as_os_str().is_empty() {
            Path::new(".")
        } else {
            path
        };
        path.is_dir().then(|| path.to_path_buf())
    })
}

/// Returns available bytes when the platform's disk-space tool reports them.
///
/// The check is advisory: when the platform tool is missing, exits non-zero,
/// or prints something unexpected, `Ok(None)` lets the write proceed and any
/// real storage error is reported by the I/O call itself.
pub fn check_free_disk_space(target_path: &Path, min_bytes: u64) -> Result<Option<u64>, NodeError> {
    #[cfg(unix)]
    {
        let Some(dir) = nearest_existing_directory(target_path) else {
            return Ok(None);
        };
        let dir = dir.canonicalize().unwrap_or_else(|_| dir.clone());
        let Ok(output) = std::process::Command::new("df")
            .env("LC_ALL", "C")
            .arg("-kP")
            .arg(&dir)
            .output()
        else {
            return Ok(None);
        };
        if !output.status.success() {
            return Ok(None);
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let Some(available) = parse_unix_df_kib_output(&stdout) else {
            return Ok(None);
        };
        verify_available_space(&dir, available, min_bytes)
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;

        let Some(dir) = nearest_existing_directory(target_path) else {
            return Ok(None);
        };
        let dir = dir.canonicalize().unwrap_or_else(|_| dir.clone());
        // Only the validated ASCII drive letter ever reaches the script, so
        // there is no shell-injection surface.
        let Some(drive) = extract_windows_drive_letter(&dir.to_string_lossy()) else {
            return Ok(None);
        };
        let script = format!("(Get-PSDrive -Name '{drive}').Free");
        // CREATE_NO_WINDOW keeps the PowerShell probe from flashing a console
        // window in the GUI build.
        let Ok(output) = std::process::Command::new("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script.as_str()])
            .creation_flags(0x0800_0000)
            .output()
        else {
            return Ok(None);
        };
        if !output.status.success() {
            return Ok(None);
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        let Some(available) = parse_windows_free_bytes_output(&stdout) else {
            return Ok(None);
        };
        verify_available_space(&dir, available, min_bytes)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (target_path, min_bytes);
        Ok(None)
    }
}

fn write_io_error(path: &Path, action: &str, error: io::Error) -> NodeError {
    let detail = if error.kind() == io::ErrorKind::StorageFull
        || (cfg!(unix) && error.raw_os_error() == Some(28))
    {
        "Disk full: "
    } else {
        ""
    };
    NodeError::ExecutionFailed(format!("{action} {}: {detail}{error}", path.display()))
}

/// Sample datatype stored in the EXR file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExrDatatype {
    /// 32-bit floating point (`FLOAT`), lossless for Tanova's f32 raster.
    #[default]
    F32,
    /// 16-bit half float (`HALF`), half the size with reduced precision.
    F16,
}

impl ExrDatatype {
    /// Canonical lowercase name used by the CLI and `Write` knobs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }

    /// Parses a user-facing datatype name, case-insensitively.
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f32" | "float" | "32" | "float32" => Some(Self::F32),
            "f16" | "half" | "16" | "half-float" | "float16" => Some(Self::F16),
            _ => None,
        }
    }
}

/// Compression method stored in the EXR file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExrCompression {
    /// No compression; largest files, fastest encode.
    Uncompressed,
    /// Run-length encoding; the historical default.
    #[default]
    Rle,
    /// ZIP per scanline (`ZIP1`).
    Zip1,
    /// ZIP over 16-line blocks (`ZIP16`), also spelled `zip`.
    Zip16,
    /// PIZ wavelet + Huffman compression.
    Piz,
    /// Lossy DCT compression (`DWAA`).
    Dwaa,
}

impl ExrCompression {
    /// Canonical lowercase name used by the CLI and `Write` knobs.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Uncompressed => "uncompressed",
            Self::Rle => "rle",
            Self::Zip1 => "zip1",
            Self::Zip16 => "zip",
            Self::Piz => "piz",
            Self::Dwaa => "dwaa",
        }
    }

    /// Parses a user-facing compression name, case-insensitively.
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "uncompressed" | "none" => Some(Self::Uncompressed),
            "rle" => Some(Self::Rle),
            "zip1" | "zips" => Some(Self::Zip1),
            "zip" | "zip16" => Some(Self::Zip16),
            "piz" => Some(Self::Piz),
            "dwaa" | "dwa" => Some(Self::Dwaa),
            _ => None,
        }
    }

    /// Maps this choice onto an `exr` [`Encoding`], including block layout.
    pub fn to_encoding(self) -> Encoding {
        match self {
            Self::Uncompressed => Encoding::UNCOMPRESSED,
            // Byte-identical to `Encoding::default()`, which is what every
            // existing caller wrote before write options existed.
            Self::Rle => Encoding::FAST_LOSSLESS,
            Self::Zip1 => Encoding {
                compression: Compression::ZIP1,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
            Self::Zip16 => Encoding::SMALL_LOSSLESS,
            Self::Piz => Encoding::SMALL_FAST_LOSSLESS,
            Self::Dwaa => Encoding {
                compression: Compression::DWAA(None),
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
        }
    }
}

/// Datatype and compression used when encoding an EXR file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ExrWriteOptions {
    /// Sample datatype written for every channel.
    pub datatype: ExrDatatype,
    /// Compression method written for the layer.
    pub compression: ExrCompression,
}

const ROW_CANCEL_STRIDE: usize = 16;
const F16_CANCEL_CHUNK: usize = 65_536;

pub(crate) fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

pub(crate) fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<(), NodeError> {
    if is_cancelled(cancel) {
        Err(NodeError::Cancelled)
    } else {
        Ok(())
    }
}

/// Marker error returned by [`CancellableSeekWriter`] when cancellation is
/// requested mid-write. `std::io::Write::write_all` retries
/// `io::ErrorKind::Interrupted` indefinitely, so we use `io::ErrorKind::Other`
/// wrapping this distinct type instead — the outer kind signals "not an
/// ordinary I/O failure" while `is_write_cancelled_io_error` recovers the
/// cancellation cause regardless of how the error is surfaced downstream.
#[derive(Debug)]
pub(crate) struct WriteCancelledError;

impl std::fmt::Display for WriteCancelledError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("write cancelled")
    }
}

impl std::error::Error for WriteCancelledError {}

/// Returns `true` when `error` wraps a [`WriteCancelledError`] as its source.
pub(crate) fn is_write_cancelled_io_error(error: &io::Error) -> bool {
    error
        .get_ref()
        .is_some_and(|source| source.is::<WriteCancelledError>())
}

pub(crate) struct CancellableSeekWriter<'a, W> {
    inner: W,
    cancel: Option<&'a AtomicBool>,
}

impl<'a, W> CancellableSeekWriter<'a, W> {
    pub(crate) fn new(inner: W, cancel: Option<&'a AtomicBool>) -> Self {
        Self { inner, cancel }
    }

    fn check(&self) -> io::Result<()> {
        if is_cancelled(self.cancel) {
            Err(io::Error::other(WriteCancelledError))
        } else {
            Ok(())
        }
    }
}

impl<W: Write> Write for CancellableSeekWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.check()?;
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.check()?;
        self.inner.flush()
    }
}

impl<W: Seek> Seek for CancellableSeekWriter<'_, W> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.check()?;
        self.inner.seek(pos)
    }
}

pub(crate) struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    pub(crate) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn map_exr_write_error(
    path: &Path,
    error: exr::error::Error,
    cancel: Option<&AtomicBool>,
) -> NodeError {
    match error {
        exr::error::Error::Aborted => NodeError::Cancelled,
        exr::error::Error::Io(io_error) => {
            if is_write_cancelled_io_error(&io_error)
                || (is_cancelled(cancel) && io_error.kind() == io::ErrorKind::Other)
            {
                NodeError::Cancelled
            } else {
                write_io_error(path, "Encode EXR", io_error)
            }
        }
        other => NodeError::ExecutionFailed(format!("Encode EXR {}: {other}", path.display())),
    }
}

/// Converts f32 samples into the selected on-disk datatype.
///
/// Half floats are clamped to the finite `f16` range so bright HDR pixels
/// never turn into `Inf` or `NaN`; non-finite inputs become `0.0`.
fn f32_vec_to_samples(
    values: Vec<f32>,
    datatype: ExrDatatype,
    cancel: Option<&AtomicBool>,
) -> Result<FlatSamples, NodeError> {
    check_cancelled(cancel)?;
    match datatype {
        ExrDatatype::F32 => Ok(FlatSamples::F32(values)),
        ExrDatatype::F16 => {
            let mut half = Vec::with_capacity(values.len());
            for chunk in values.chunks(F16_CANCEL_CHUNK) {
                check_cancelled(cancel)?;
                for &value in chunk {
                    let finite = if value.is_finite() {
                        value.clamp(-65504.0, 65504.0)
                    } else {
                        0.0
                    };
                    half.push(f16::from_f32(finite));
                }
            }
            Ok(FlatSamples::F16(half))
        }
    }
}

fn write_atomically(
    path: &Path,
    cancel: Option<&AtomicBool>,
    encode: impl FnOnce(&mut BufWriter<std::fs::File>) -> Result<(), NodeError>,
) -> Result<(), NodeError> {
    check_cancelled(cancel)?;
    let serial = NEXT_WRITE_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp = path.with_file_name(format!(".tanova_tmp_{}_{serial}.tmp", std::process::id()));
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|error| write_io_error(path, "Create EXR temporary file for", error))?;
    let mut temp_guard = TempFileGuard::new(temp.clone());
    let mut writer = BufWriter::new(file);
    let result = encode(&mut writer).and_then(|()| {
        check_cancelled(cancel)?;
        writer
            .flush()
            .and_then(|()| writer.get_ref().sync_all())
            .map_err(|error| {
                if is_write_cancelled_io_error(&error)
                    || (is_cancelled(cancel) && error.kind() == io::ErrorKind::Other)
                {
                    NodeError::Cancelled
                } else {
                    write_io_error(path, "Flush EXR", error)
                }
            })
    });
    drop(writer);
    let result = result.and_then(|()| {
        check_cancelled(cancel)?;
        // Same-directory rename is atomic on Unix and on Windows NTFS, so the
        // destination is either the old complete file or the new complete
        // file - never a missing file between a delete and a rename.
        std::fs::rename(&temp, path).map_err(|error| write_io_error(path, "Replace EXR", error))
    });
    if result.is_ok() {
        temp_guard.disarm();
    }
    result
}

/// Writes a [`Raster2D`] to an OpenEXR file at `path` with default options
/// (`f32` samples, RLE compression).
///
/// The raster uses Bottom-Left origin (`+Y` up); OpenEXR scanlines run
/// Top-Left (`+Y` down), so pixels are inverted before writing.
///
/// Parent directories are created automatically.
pub fn write_exr_to_path(
    path: &std::path::Path,
    raster: &Raster2D,
    channels_mode: &str,
) -> Result<(), NodeError> {
    write_exr_with_options_and_cancel(
        path,
        raster,
        channels_mode,
        ExrWriteOptions::default(),
        None,
    )
}

/// Writes a [`Raster2D`] to an OpenEXR file with explicit datatype and
/// compression options.
///
/// The raster uses Bottom-Left origin (`+Y` up); OpenEXR scanlines run
/// Top-Left (`+Y` down), so pixels are inverted before writing.
///
/// Parent directories are created automatically.
pub fn write_exr_with_options(
    path: &std::path::Path,
    raster: &Raster2D,
    channels_mode: &str,
    options: ExrWriteOptions,
) -> Result<(), NodeError> {
    write_exr_with_options_and_cancel(path, raster, channels_mode, options, None)
}

/// Writes a [`Raster2D`] to an OpenEXR file with explicit datatype,
/// compression options, and cooperative cancellation.
///
/// When `cancel` becomes `true` before or during encoding, any temporary file
/// is removed and the destination path is left untouched.
///
/// Parent directories are created automatically.
pub fn write_exr_with_options_and_cancel(
    path: &Path,
    raster: &Raster2D,
    channels_mode: &str,
    options: ExrWriteOptions,
    cancel: Option<&AtomicBool>,
) -> Result<(), NodeError> {
    check_cancelled(cancel)?;

    // Create parent directories.
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| write_io_error(parent, "Create output directory", error))?;
        }
    }

    let bounds = raster.format.to_bbox();
    let width = bounds.width().max(1) as usize;
    let height = bounds.height().max(1) as usize;

    // Compression makes the final size uncertain. Use a modest floor before
    // allocating the frame, then report any actual storage errors from I/O.
    check_free_disk_space(path, 1024 * 1024)?;
    check_cancelled(cancel)?;

    // Build f32 pixel data for each channel, inverting Y from Bottom-Left
    // (Tanova) to Top-Left (OpenEXR).
    let mut r_data = Vec::with_capacity(width * height);
    let mut g_data = Vec::with_capacity(width * height);
    let mut b_data = Vec::with_capacity(width * height);
    let mut a_data = Vec::with_capacity(width * height);

    for exr_y in 0..height {
        if exr_y % ROW_CANCEL_STRIDE == 0 {
            check_cancelled(cancel)?;
        }
        let nuke_y = (bounds.max_y - 1) - exr_y as i32;
        for exr_x in 0..width {
            let nuke_x = bounds.min_x + exr_x as i32;
            r_data.push(raster.try_sample(&Channel::RgbaRed, nuke_x, nuke_y)?);
            g_data.push(raster.try_sample(&Channel::RgbaGreen, nuke_x, nuke_y)?);
            b_data.push(raster.try_sample(&Channel::RgbaBlue, nuke_x, nuke_y)?);
            a_data.push(raster.try_sample(&Channel::RgbaAlpha, nuke_x, nuke_y)?);
        }
    }

    // Build sorted channel map as required by the EXR spec.
    let mut channel_list: SmallVec<[AnyChannel<FlatSamples>; 4]> = SmallVec::new();
    channel_list.push(AnyChannel::new(
        "A",
        f32_vec_to_samples(a_data, options.datatype, cancel)?,
    ));
    channel_list.push(AnyChannel::new(
        "B",
        f32_vec_to_samples(b_data, options.datatype, cancel)?,
    ));
    channel_list.push(AnyChannel::new(
        "G",
        f32_vec_to_samples(g_data, options.datatype, cancel)?,
    ));
    channel_list.push(AnyChannel::new(
        "R",
        f32_vec_to_samples(r_data, options.datatype, cancel)?,
    ));

    // Add extra channels when mode is "all".
    if channels_mode.eq_ignore_ascii_case("all") {
        for (channel, plane) in raster.channels.iter() {
            match channel {
                Channel::DepthZ => {
                    check_cancelled(cancel)?;
                    let mut z_data = Vec::with_capacity(width * height);
                    for exr_y in 0..height {
                        if exr_y % ROW_CANCEL_STRIDE == 0 {
                            check_cancelled(cancel)?;
                        }
                        let nuke_y = (bounds.max_y - 1) - exr_y as i32;
                        for exr_x in 0..width {
                            let nuke_x = bounds.min_x + exr_x as i32;
                            z_data.push(plane.try_sample(
                                nuke_x,
                                nuke_y,
                                bounds,
                                raster.edge_mode,
                            )?);
                        }
                    }
                    channel_list.push(AnyChannel::new(
                        "Z",
                        f32_vec_to_samples(z_data, options.datatype, cancel)?,
                    ));
                }
                Channel::Custom(name) => {
                    if name.is_empty() {
                        continue;
                    }
                    if name
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
                    {
                        check_cancelled(cancel)?;
                        let mut custom_data = Vec::with_capacity(width * height);
                        for exr_y in 0..height {
                            if exr_y % ROW_CANCEL_STRIDE == 0 {
                                check_cancelled(cancel)?;
                            }
                            let nuke_y = (bounds.max_y - 1) - exr_y as i32;
                            for exr_x in 0..width {
                                let nuke_x = bounds.min_x + exr_x as i32;
                                custom_data.push(plane.try_sample(
                                    nuke_x,
                                    nuke_y,
                                    bounds,
                                    raster.edge_mode,
                                )?);
                            }
                        }
                        channel_list.push(AnyChannel::new(
                            name.as_str(),
                            f32_vec_to_samples(custom_data, options.datatype, cancel)?,
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    let sorted_channels = AnyChannels::sort(channel_list);

    let display_window = IntegerBounds {
        position: Vec2(0, 0),
        size: Vec2(width, height),
    };
    let image_attributes = ImageAttributes::new(display_window);
    let layer_attributes = LayerAttributes::default();
    let encoding = options.compression.to_encoding();

    let layer = Layer::new(
        Vec2(width, height),
        layer_attributes,
        encoding,
        sorted_channels,
    );

    let image = Image::new(image_attributes, layer);
    write_atomically(path, cancel, |writer| {
        let mut cancellable = CancellableSeekWriter::new(writer, cancel);
        (&image)
            .write()
            .to_buffered(&mut cancellable)
            .map_err(|error| map_exr_write_error(path, error, cancel))
    })
}

#[cfg(test)]
fn raster_from_image(
    image: Image<Layer<AnyChannels<FlatSamples>>>,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    raster_from_layer(
        &image.layer_data,
        &image.attributes,
        ExrLoadOptions::default(),
        governor,
    )
}

fn raster_from_layer(
    layer: &Layer<AnyChannels<FlatSamples>>,
    attributes: &ImageAttributes,
    options: ExrLoadOptions,
    governor: Option<&MemoryGovernor>,
) -> Result<Raster2D, NodeError> {
    let display = attributes.display_window;
    let display_min_x = display.position.x();
    let display_max_y = display
        .position
        .y()
        .saturating_add(i32_from_usize(display.size.height()));

    let geometry = layer_geometry(layer, display, options.preserve_overscan);
    let bbox = geometry.bbox;
    let data_min_x = geometry.data_min_x;
    let data_min_y = geometry.data_min_y;
    let data_width = geometry.data_width;

    let width = if display.size.width() == 0 {
        geometry.data_width
    } else {
        display.size.width()
    };
    let height = if display.size.height() == 0 {
        geometry.data_height
    } else {
        display.size.height()
    };

    let pixel_aspect = if attributes.pixel_aspect.is_finite() && attributes.pixel_aspect > 0.0 {
        attributes.pixel_aspect
    } else {
        1.0
    };

    let format = Format::new(
        "EXR",
        u32::try_from(width).unwrap_or(u32::MAX),
        u32::try_from(height).unwrap_or(u32::MAX),
        pixel_aspect,
    );

    if bbox.is_empty() {
        return Ok(Raster2D::new(
            format,
            BBox::new(0, 0, 0, 0),
            EdgeMode::BlackOutside,
        ));
    }

    let [red, green, blue, alpha] = ["R", "G", "B", "A"].map(|name| find_channel(layer, name));
    let luma = if [red, green, blue].iter().any(Option::is_none) {
        find_channel(layer, "Y")
    } else {
        None
    };
    let base_names = [red, green, blue, alpha, luma]
        .map(|channel| channel.map(|channel| channel.name.as_slice()));
    let [red, green, blue, alpha, luma] =
        [red, green, blue, alpha, luma].map(|channel| channel.map(|channel| &channel.sample_data));

    let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
    let mut red_plane = ChannelPlane::new();
    let mut green_plane = ChannelPlane::new();
    let mut blue_plane = ChannelPlane::new();
    let mut alpha_plane = ChannelPlane::new();

    for tile in bbox.tile_coords() {
        let tile_bbox = tile.to_bbox();
        let x0 = tile_bbox.min_x.max(bbox.min_x);
        let y0 = tile_bbox.min_y.max(bbox.min_y);
        let x1 = tile_bbox.max_x.min(bbox.max_x);
        let y1 = tile_bbox.max_y.min(bbox.max_y);

        let mut red_tile = TileBuffer::new_dense(0.0, governor)?;
        let mut green_tile = TileBuffer::new_dense(0.0, governor)?;
        let mut blue_tile = TileBuffer::new_dense(0.0, governor)?;
        let mut alpha_tile = TileBuffer::new_dense(0.0, governor)?;

        for nuke_y in y0..y1 {
            for nuke_x in x0..x1 {
                let exr_x = nuke_x.saturating_add(display_min_x);
                let exr_y = display_max_y.saturating_sub(1).saturating_sub(nuke_y);

                let index = flat_index(exr_x, exr_y, data_min_x, data_min_y, data_width);

                let red_value = sample_channel(red.or(luma), index).unwrap_or(0.0);
                let green_value = sample_channel(green.or(luma), index).unwrap_or(0.0);
                let blue_value = sample_channel(blue.or(luma), index).unwrap_or(0.0);
                let alpha_value = sample_channel(alpha, index).unwrap_or(1.0);

                let (_, lx, ly) = world_to_tile(nuke_x, nuke_y);
                red_tile.set(lx, ly, red_value, governor)?;
                green_tile.set(lx, ly, green_value, governor)?;
                blue_tile.set(lx, ly, blue_value, governor)?;
                alpha_tile.set(lx, ly, alpha_value, governor)?;
            }
        }

        red_plane.insert(tile, Arc::new(red_tile));
        green_plane.insert(tile, Arc::new(green_tile));
        blue_plane.insert(tile, Arc::new(blue_tile));
        alpha_plane.insert(tile, Arc::new(alpha_tile));
    }

    raster.insert_channel(Channel::RgbaRed, red_plane);
    raster.insert_channel(Channel::RgbaGreen, green_plane);
    raster.insert_channel(Channel::RgbaBlue, blue_plane);
    raster.insert_channel(Channel::RgbaAlpha, alpha_plane);

    // Import every non-beauty flat channel. `Z`/`depth.Z` becomes the depth
    // plane and everything else becomes a `Custom` plane named exactly as it
    // appears in the file, so `"all"` writes round-trip through the loader.
    // Base RGBA/luma channels are skipped even when they were selected through
    // a layered name such as `beauty.R`.
    let mut aov_channels: Vec<(Channel, &FlatSamples)> = Vec::new();
    for channel in &layer.channel_data.list {
        let name = channel.name.as_slice();
        if base_names.contains(&Some(name)) {
            continue;
        }
        let Some(target) = aov_channel(name) else {
            continue;
        };
        // `Z` and `depth.Z` both map to the depth plane; keep the first one.
        if aov_channels.iter().any(|(existing, _)| *existing == target) {
            continue;
        }
        aov_channels.push((target, &channel.sample_data));
    }

    for (target, samples) in aov_channels {
        let mut plane = ChannelPlane::new();
        for tile in bbox.tile_coords() {
            let tile_bbox = tile.to_bbox();
            let x0 = tile_bbox.min_x.max(bbox.min_x);
            let y0 = tile_bbox.min_y.max(bbox.min_y);
            let x1 = tile_bbox.max_x.min(bbox.max_x);
            let y1 = tile_bbox.max_y.min(bbox.max_y);

            let mut data = vec![0.0f32; TILE_PIXELS];
            for nuke_y in y0..y1 {
                for nuke_x in x0..x1 {
                    let exr_x = nuke_x.saturating_add(display_min_x);
                    let exr_y = display_max_y.saturating_sub(1).saturating_sub(nuke_y);
                    let index = flat_index(exr_x, exr_y, data_min_x, data_min_y, data_width);
                    let value = sample_channel(Some(samples), index).unwrap_or(0.0);
                    let (_, lx, ly) = world_to_tile(nuke_x, nuke_y);
                    let local = ly as usize * TILE_SIZE as usize + lx as usize;
                    if let Some(slot) = data.get_mut(local) {
                        *slot = value;
                    }
                }
            }

            // Uniform AOV tiles collapse to a constant buffer and reserve no
            // governor bytes; varying tiles request one permit each.
            plane.insert(
                tile,
                Arc::new(TileBuffer::from_vec_or_uniform(data, governor)?),
            );
        }
        raster.insert_channel(target, plane);
    }

    Ok(raster)
}

/// Resolved geometry for one EXR layer, in Bottom-Left Nuke coordinates.
#[derive(Debug, Clone, Copy)]
struct LayerGeometry {
    /// Valid pixel bounds relative to the display window; may be negative.
    bbox: BBox,
    data_min_x: i32,
    data_min_y: i32,
    data_width: usize,
    data_height: usize,
    display_min_x: i32,
    display_max_y: i32,
}

/// Maps an EXR layer's `dataWindow` into Bottom-Left coordinates.
///
/// With `preserve_overscan == false` the data window is clipped to the
/// display window (the historical behaviour). With `true` the full data
/// window is kept and the resulting `bbox` may start at negative coordinates
/// or extend past the display size.
fn layer_geometry(
    layer: &Layer<AnyChannels<FlatSamples>>,
    display: IntegerBounds,
    preserve_overscan: bool,
) -> LayerGeometry {
    let display_min_x = display.position.x();
    let display_min_y = display.position.y();
    let display_max_x = display_min_x.saturating_add(i32_from_usize(display.size.width()));
    let display_max_y = display_min_y.saturating_add(i32_from_usize(display.size.height()));

    let data = layer.absolute_bounds();
    let data_min_x = data.position.x();
    let data_min_y = data.position.y();
    let data_max_x = data_min_x.saturating_add(i32_from_usize(data.size.width()));
    let data_max_y = data_min_y.saturating_add(i32_from_usize(data.size.height()));

    let (min_x, min_y, max_x, max_y) = if preserve_overscan {
        (data_min_x, data_min_y, data_max_x, data_max_y)
    } else {
        (
            data_min_x.max(display_min_x),
            data_min_y.max(display_min_y),
            data_max_x.min(display_max_x),
            data_max_y.min(display_max_y),
        )
    };

    let bbox = if max_x <= min_x || max_y <= min_y {
        BBox::new(0, 0, 0, 0)
    } else {
        BBox::new(
            min_x.saturating_sub(display_min_x),
            display_max_y.saturating_sub(max_y),
            max_x.saturating_sub(display_min_x),
            display_max_y.saturating_sub(min_y),
        )
    };

    LayerGeometry {
        bbox,
        data_min_x,
        data_min_y,
        data_width: data.size.width(),
        data_height: data.size.height(),
        display_min_x,
        display_max_y,
    }
}

/// Samples one flat channel of a layer into a tiled [`ChannelPlane`].
fn build_layer_plane(
    samples: &FlatSamples,
    geometry: LayerGeometry,
    governor: Option<&MemoryGovernor>,
) -> Result<ChannelPlane, NodeError> {
    let mut plane = ChannelPlane::new();
    for tile in geometry.bbox.tile_coords() {
        let tile_bbox = tile.to_bbox();
        let x0 = tile_bbox.min_x.max(geometry.bbox.min_x);
        let y0 = tile_bbox.min_y.max(geometry.bbox.min_y);
        let x1 = tile_bbox.max_x.min(geometry.bbox.max_x);
        let y1 = tile_bbox.max_y.min(geometry.bbox.max_y);

        let mut data = vec![0.0f32; TILE_PIXELS];
        for nuke_y in y0..y1 {
            for nuke_x in x0..x1 {
                let exr_x = nuke_x.saturating_add(geometry.display_min_x);
                let exr_y = geometry
                    .display_max_y
                    .saturating_sub(1)
                    .saturating_sub(nuke_y);
                let index = flat_index(
                    exr_x,
                    exr_y,
                    geometry.data_min_x,
                    geometry.data_min_y,
                    geometry.data_width,
                );
                let value = sample_channel(Some(samples), index).unwrap_or(0.0);
                let (_, lx, ly) = world_to_tile(nuke_x, nuke_y);
                let local = ly as usize * TILE_SIZE as usize + lx as usize;
                if let Some(slot) = data.get_mut(local) {
                    *slot = value;
                }
            }
        }

        // Uniform AOV tiles collapse to a constant buffer and reserve no
        // governor bytes; varying tiles request one permit each.
        plane.insert(
            tile,
            Arc::new(TileBuffer::from_vec_or_uniform(data, governor)?),
        );
    }
    Ok(plane)
}

/// Imports one additional multi-part layer into an existing raster.
fn merge_secondary_layer(
    raster: &mut Raster2D,
    layer: &Layer<AnyChannels<FlatSamples>>,
    display: IntegerBounds,
    part_index: usize,
    options: ExrLoadOptions,
    governor: Option<&MemoryGovernor>,
) -> Result<(), NodeError> {
    let geometry = layer_geometry(layer, display, options.preserve_overscan);
    if geometry.bbox.is_empty() {
        return Ok(());
    }

    let layer_prefix = layer
        .attributes
        .layer_name
        .as_ref()
        .map(|name| name.as_slice())
        .and_then(|bytes| std::str::from_utf8(bytes).ok())
        .filter(|text| !text.is_empty());

    for channel in &layer.channel_data.list {
        let Ok(channel_name) = std::str::from_utf8(channel.name.as_slice()) else {
            continue;
        };
        if channel_name.is_empty() {
            continue;
        }
        let Some(target) = secondary_channel_target(raster, layer_prefix, channel_name, part_index)
        else {
            continue;
        };
        let plane = build_layer_plane(&channel.sample_data, geometry, governor)?;
        raster.insert_channel(target, plane);
        raster.bbox = raster.bbox.union(&geometry.bbox);
    }

    Ok(())
}

/// Chooses a non-colliding raster channel for a secondary layer channel.
fn secondary_channel_target(
    raster: &Raster2D,
    layer_prefix: Option<&str>,
    channel_name: &str,
    part_index: usize,
) -> Option<Channel> {
    if matches!(channel_name, "Z" | "depth.Z") && !raster.channels.contains_key(&Channel::DepthZ) {
        return Some(Channel::DepthZ);
    }

    let qualified = match layer_prefix {
        Some(prefix) if !channel_name.starts_with(&format!("{prefix}.")) => {
            format!("{prefix}.{channel_name}")
        }
        _ if raster
            .channels
            .contains_key(&Channel::Custom(channel_name.to_string()))
            || matches!(channel_name, "R" | "G" | "B" | "A") =>
        {
            format!("part{part_index}.{channel_name}")
        }
        _ => channel_name.to_string(),
    };

    let mut target = Channel::Custom(qualified);
    let mut suffix = 2usize;
    while raster.channels.contains_key(&target) {
        target = Channel::Custom(format!("part{part_index}.{suffix}.{channel_name}"));
        suffix += 1;
    }
    Some(target)
}

fn find_channel<'a>(
    layer: &'a Layer<AnyChannels<FlatSamples>>,
    name: &str,
) -> Option<&'a AnyChannel<FlatSamples>> {
    let channels = &layer.channel_data.list;
    channels
        .iter()
        .find(|channel| channel.name.as_slice() == name.as_bytes())
        .or_else(|| {
            channels.iter().find(|channel| {
                channel.name.as_slice().strip_prefix(b"rgba.") == Some(name.as_bytes())
            })
        })
        .or_else(|| {
            channels
                .iter()
                .find(|channel| channel_matches(channel.name.as_slice(), name))
        })
}

/// Maps a non-beauty EXR channel name to its raster plane.
///
/// `Z` and `depth.Z` are the depth plane; every other flat channel becomes a
/// `Custom` plane carrying its exact EXR name.
fn aov_channel(name: &[u8]) -> Option<Channel> {
    let beauty_name = name.strip_prefix(b"rgba.").unwrap_or(name);
    if matches!(beauty_name, b"R" | b"G" | b"B" | b"A" | b"Y") {
        return None;
    }
    if name == &b"Z"[..] || name == &b"depth.Z"[..] {
        return Some(Channel::DepthZ);
    }
    let text = std::str::from_utf8(name).ok()?;
    if text.is_empty() {
        return None;
    }
    Some(Channel::Custom(text.to_string()))
}

/// Matches both a bare channel name and a layered one (`beauty.R`).
fn channel_matches(channel: &[u8], name: &str) -> bool {
    let name = name.as_bytes();
    channel == name
        || (channel.len() > name.len()
            && channel.ends_with(name)
            && channel[channel.len() - name.len() - 1] == b'.')
}

fn flat_index(
    exr_x: i32,
    exr_y: i32,
    data_min_x: i32,
    data_min_y: i32,
    data_width: usize,
) -> Option<usize> {
    let x = exr_x.checked_sub(data_min_x)?;
    let y = exr_y.checked_sub(data_min_y)?;
    if x < 0 || y < 0 {
        return None;
    }
    let x = usize::try_from(x).ok()?;
    let y = usize::try_from(y).ok()?;
    if x >= data_width {
        return None;
    }
    y.checked_mul(data_width)?.checked_add(x)
}

fn sample_channel(samples: Option<&FlatSamples>, index: Option<usize>) -> Option<f32> {
    let index = index?;
    match samples? {
        FlatSamples::F16(values) => values.get(index).map(|value| value.to_f32()),
        FlatSamples::F32(values) => values.get(index).copied(),
        FlatSamples::U32(values) => values.get(index).map(|value| *value as f32),
    }
}

fn i32_from_usize(value: usize) -> i32 {
    i32::try_from(value).unwrap_or(i32::MAX)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use exr::prelude::{write_rgb_file, write_rgba_file};

    use super::*;

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    fn temp_exr(tag: &str) -> PathBuf {
        let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("tanova-exr-{}-{tag}-{id}.exr", std::process::id()))
    }

    #[test]
    fn resume_header_accepts_a_real_exr_and_rejects_incomplete_headers() {
        let path = temp_exr("resume-header");
        write_rgb_file(&path, 2, 2, |_, _| (0.25_f32, 0.5_f32, 0.75_f32)).expect("write valid EXR");
        assert!(is_valid_exr_header(&path));
        assert!(is_resumable_exr(&path));
        let bytes = std::fs::read(&path).expect("EXR bytes");
        for invalid in [&[][..], b"nonempty garbage", &bytes[..24]] {
            std::fs::write(&path, invalid).expect("write invalid fixture");
            assert!(!is_valid_exr_header(&path));
            assert!(!is_resumable_exr(&path));
        }
        std::fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate after header");
        assert!(is_valid_exr_header(&path));
        assert!(!is_resumable_exr(&path));
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn atomic_exr_creates_parents_and_preserves_destination_on_failure() {
        let root = temp_exr("atomic");
        let parent = root.join("nested");
        let path = parent.join("plate.exr");
        let raster = Raster2D::new(
            Format::new("test", 2, 2, 1.0),
            BBox::new(0, 0, 2, 2),
            EdgeMode::BlackOutside,
        );
        write_exr_to_path(&path, &raster, "rgba").expect("atomic EXR");
        let original = std::fs::read(&path).expect("written EXR");
        assert!(!original.is_empty());
        let error = write_atomically(&path, None, |writer| {
            writer
                .write_all(b"partial")
                .expect("partial temporary data");
            Err(write_io_error(
                &path,
                "Encode EXR",
                io::Error::from(io::ErrorKind::StorageFull),
            ))
        })
        .expect_err("injected failure");
        assert!(error.to_string().contains("Disk full"));
        assert_eq!(std::fs::read(&path).expect("original EXR"), original);

        let blocked = parent.join("blocked.exr");
        std::fs::create_dir(&blocked).expect("block rename");
        write_exr_to_path(&blocked, &raster, "rgba").expect_err("rename to directory fails");
        assert!(blocked.is_dir());
        let files: Vec<_> = std::fs::read_dir(&parent)
            .expect("output directory")
            .map(|entry| entry.expect("entry").file_name())
            .collect();
        assert_eq!(files.len(), 2, "{files:?}");
        std::fs::remove_dir_all(root).expect("remove fixture");
    }

    #[test]
    fn loads_rgba_and_inverts_y() {
        let path = temp_exr("rgba");
        write_rgba_file(&path, 2, 2, |x, y| match (x, y) {
            (0, 0) => (1.0_f32, 0.0, 0.0, 1.0),
            (1, 0) => (0.0, 1.0, 0.0, 1.0),
            (0, 1) => (0.0, 0.0, 1.0, 0.5),
            _ => (0.25, 0.25, 0.25, 1.0),
        })
        .expect("write test EXR");

        let raster = load_exr(path.to_str().expect("utf-8 path"), None).expect("load EXR");
        let _ = std::fs::remove_file(&path);

        assert_eq!(raster.format.width, 2);
        assert_eq!(raster.format.height, 2);
        assert_eq!(raster.bbox, BBox::new(0, 0, 2, 2));

        // EXR (0, 0) is the top-left pixel; in Bottom-Left space that is y = 1.
        assert_eq!(raster.sample_rgba(0, 1), [1.0, 0.0, 0.0, 1.0]);
        // EXR (0, 1) is the bottom-left pixel; in Bottom-Left space that is y = 0.
        assert_eq!(raster.sample_rgba(0, 0), [0.0, 0.0, 1.0, 0.5]);
        assert_eq!(raster.sample_rgba(1, 1), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn missing_alpha_defaults_to_opaque() {
        let path = temp_exr("rgb");
        write_rgb_file(&path, 2, 2, |x, y| {
            (x as f32 / 2.0, y as f32 / 2.0, 0.5_f32)
        })
        .expect("write test EXR");

        let raster = load_exr(path.to_str().expect("utf-8 path"), None).expect("load EXR");
        let _ = std::fs::remove_file(&path);

        for y in 0..2 {
            for x in 0..2 {
                assert_eq!(raster.sample_rgba(x, y)[3], 1.0);
            }
        }
    }

    #[test]
    fn missing_file_is_an_error_not_a_panic() {
        let path = temp_exr("missing");
        let result = load_exr(path.to_str().expect("utf-8 path"), None);
        assert!(result.is_err());
    }

    #[test]
    fn governor_denial_propagates() {
        let path = temp_exr("governor");
        write_rgba_file(&path, 256, 256, |_, _| (1.0_f32, 1.0, 1.0, 1.0)).expect("write test EXR");

        let governor = MemoryGovernor::new(0);
        let result = load_exr(path.to_str().expect("utf-8 path"), Some(&governor));
        let _ = std::fs::remove_file(&path);

        assert!(matches!(result, Err(NodeError::MemoryExceeded { .. })));
    }

    #[test]
    fn write_read_exr_round_trip_y_inversion_and_aov() {
        use tanova_render::{Channel, Format, Raster2D};

        let width = 64;
        let height = 64;
        let format = Format::new("test", width as u32, height as u32, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, Default::default());

        // Bottom-Left pixel (4, 4) -> RGBA
        raster.set_pixel(Channel::RgbaRed, 4, 4, 0.9, None).unwrap();
        raster
            .set_pixel(Channel::RgbaGreen, 4, 4, 0.2, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaBlue, 4, 4, 0.4, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaAlpha, 4, 4, 1.0, None)
            .unwrap();

        // Top-Right pixel (59, 59)
        raster
            .set_pixel(Channel::RgbaRed, 59, 59, 0.1, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaGreen, 59, 59, 0.8, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaBlue, 59, 59, 0.3, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaAlpha, 59, 59, 0.5, None)
            .unwrap();

        // Non-beauty AOVs: a depth plane and two arbitrary custom channels.
        raster.set_pixel(Channel::DepthZ, 4, 4, 12.5, None).unwrap();
        raster
            .set_pixel(Channel::DepthZ, 59, 59, 3.25, None)
            .unwrap();
        let specular = Channel::Custom("specular.R".to_string());
        let motion = Channel::Custom("motion.Y".to_string());
        raster
            .set_pixel(specular.clone(), 4, 4, 0.75, None)
            .unwrap();
        raster
            .set_pixel(specular.clone(), 59, 59, 0.125, None)
            .unwrap();
        raster
            .set_pixel(motion.clone(), 10, 20, -2.0, None)
            .unwrap();

        let path = temp_exr("roundtrip");
        write_exr_to_path(&path, &raster, "all").expect("write EXR");

        let loaded = load_exr(path.to_str().expect("utf-8 path"), None).expect("load EXR");
        let _ = std::fs::remove_file(&path);

        // Y-inversion must be symmetric: Bottom-Left (4,4) reads back correctly.
        let bl = loaded.sample_rgba(4, 4);
        assert!(
            (bl[0] - 0.9).abs() < 1e-4
                && (bl[1] - 0.2).abs() < 1e-4
                && (bl[2] - 0.4).abs() < 1e-4
                && (bl[3] - 1.0).abs() < 1e-4,
            "bottom-left pixel mismatch: {bl:?}"
        );

        // Top-Right (59,59) reads back correctly.
        let tr = loaded.sample_rgba(59, 59);
        assert!(
            (tr[0] - 0.1).abs() < 1e-4
                && (tr[1] - 0.8).abs() < 1e-4
                && (tr[2] - 0.3).abs() < 1e-4
                && (tr[3] - 0.5).abs() < 1e-4,
            "top-right pixel mismatch: {tr:?}"
        );

        // The depth plane survives the Y-inversion with its exact values.
        assert!(
            (loaded.sample(&Channel::DepthZ, 4, 4) - 12.5).abs() < 1e-4,
            "depth bottom-left mismatch: {}",
            loaded.sample(&Channel::DepthZ, 4, 4)
        );
        assert!(
            (loaded.sample(&Channel::DepthZ, 59, 59) - 3.25).abs() < 1e-4,
            "depth top-right mismatch: {}",
            loaded.sample(&Channel::DepthZ, 59, 59)
        );

        // Custom AOVs keep their exact EXR names and values.
        assert!(
            (loaded.sample(&specular, 4, 4) - 0.75).abs() < 1e-4,
            "specular bottom-left mismatch: {}",
            loaded.sample(&specular, 4, 4)
        );
        assert!(
            (loaded.sample(&specular, 59, 59) - 0.125).abs() < 1e-4,
            "specular top-right mismatch: {}",
            loaded.sample(&specular, 59, 59)
        );
        assert!(
            (loaded.sample(&motion, 10, 20) + 2.0).abs() < 1e-4,
            "motion mismatch: {}",
            loaded.sample(&motion, 10, 20)
        );
        // Every AOV plane is present, not just the ones with a non-zero sample.
        for channel in [Channel::DepthZ, specular, motion] {
            assert!(
                loaded.channel(&channel).is_some(),
                "missing channel {channel:?}"
            );
        }
    }

    #[test]
    fn layered_beauty_and_aovs_share_the_clipped_inverted_data_window() {
        let channels = AnyChannels::sort(
            [
                ("rgba.R", 10.0),
                ("rgba.G", 20.0),
                ("rgba.B", 30.0),
                ("rgba.A", 40.0),
                ("rgba.Y", 50.0),
                ("aux.R", 60.0),
                ("depth.Z", 70.0),
                ("motion.Y", 80.0),
            ]
            .into_iter()
            .map(|(name, start)| {
                AnyChannel::new(
                    name,
                    FlatSamples::F32((0..16).map(|index| start + index as f32).collect()),
                )
            })
            .collect(),
        );
        let layer = Layer::new(
            Vec2(4, 4),
            LayerAttributes::default().with_position(Vec2(9, 21)),
            Encoding::default(),
            channels,
        );
        let display = IntegerBounds {
            position: Vec2(10, 20),
            size: Vec2(4, 4),
        };
        let image = Image::new(ImageAttributes::new(display), layer);
        let raster = raster_from_image(image, None).expect("layered EXR");
        assert_eq!(raster.bbox, BBox::new(0, 0, 3, 3));
        assert_eq!(raster.sample_rgba(0, 2), [11.0, 21.0, 31.0, 41.0]);
        assert_eq!(raster.sample_rgba(2, 0), [21.0, 31.0, 41.0, 51.0]);
        for (channel, start) in [
            (Channel::DepthZ, 70.0),
            (Channel::Custom("aux.R".into()), 60.0),
            (Channel::Custom("motion.Y".into()), 80.0),
        ] {
            assert_eq!(raster.sample(&channel, 0, 2), start + 1.0);
            assert_eq!(raster.sample(&channel, 2, 0), start + 11.0);
            assert_eq!(raster.sample(&channel, 3, 0), 0.0);
            assert_eq!(raster.sample(&channel, 0, 3), 0.0);
        }
        assert_eq!(
            raster.channels.len(),
            7,
            "beauty channels must not become AOVs"
        );
    }

    #[test]
    fn corrupt_empty_and_truncated_exr_files_return_errors_without_panicking() {
        let governor = MemoryGovernor::new(8 * 1024 * 1024);
        let empty = temp_exr("empty");
        std::fs::write(&empty, b"").expect("write empty file");
        let result = load_exr(empty.to_str().expect("utf-8 path"), Some(&governor));
        assert!(result.is_err(), "empty file must not load");
        let _ = std::fs::remove_file(&empty);

        // Header-only garbage, and a truncated valid file.
        let garbage = temp_exr("garbage");
        std::fs::write(&garbage, b"not an exr header at all").expect("write garbage file");
        assert!(load_exr(garbage.to_str().expect("utf-8 path"), Some(&governor)).is_err());
        let _ = std::fs::remove_file(&garbage);

        let full = temp_exr("truncated");
        write_rgba_file(&full, 8, 8, |x, y| {
            (x as f32 / 8.0, y as f32 / 8.0, 0.5_f32, 1.0)
        })
        .expect("write test EXR");
        let bytes = std::fs::read(&full).expect("read test EXR");
        let truncated = temp_exr("truncated-cut");
        std::fs::write(&truncated, &bytes[..bytes.len() / 2]).expect("write truncated EXR");
        assert!(load_exr(truncated.to_str().expect("utf-8 path"), Some(&governor)).is_err());
        let _ = std::fs::remove_file(&full);
        let _ = std::fs::remove_file(&truncated);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn stress_4k_multi_layer_exr_round_trip_and_governor_cap() {
        use tanova_render::{Channel, Format, Raster2D};

        let width = 3840u32;
        let height = 2160u32;
        let format = Format::new("4K", width, height, 1.0);
        let bbox = format.to_bbox();
        let mut raster = Raster2D::new(format, bbox, Default::default());

        // Sparse but spread across all four quadrants so multiple tiles exist.
        let depth = Channel::DepthZ;
        let normal = Channel::Custom("normal.R".to_string());
        let points = [
            (0i32, 0i32, 1.0f32),
            (width as i32 - 1, 0, 2.0),
            (0, height as i32 - 1, 3.0),
            (width as i32 - 1, height as i32 - 1, 4.0),
        ];
        for (x, y, value) in points {
            raster
                .set_pixel(Channel::RgbaRed, x, y, value, None)
                .expect("set red");
            raster
                .set_pixel(Channel::RgbaGreen, x, y, value * 0.5, None)
                .expect("set green");
            raster
                .set_pixel(Channel::RgbaBlue, x, y, value * 0.25, None)
                .expect("set blue");
            raster
                .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                .expect("set alpha");
            raster
                .set_pixel(depth.clone(), x, y, value * 10.0, None)
                .expect("set depth");
            raster
                .set_pixel(normal.clone(), x, y, value * 0.1, None)
                .expect("set normal");
        }

        let path = temp_exr("4k");
        write_exr_to_path(&path, &raster, "all").expect("write 4K EXR");

        // A generous governor can hold the full frame.
        let generous = MemoryGovernor::new(256 * 1024 * 1024);
        let loaded =
            load_exr(path.to_str().expect("utf-8 path"), Some(&generous)).expect("load 4K EXR");
        assert_eq!(loaded.format.width, width);
        assert_eq!(loaded.format.height, height);
        for (x, y, value) in points {
            let rgba = loaded.sample_rgba(x, y);
            assert!((rgba[0] - value).abs() < 1e-4, "red at ({x},{y}): {rgba:?}");
            assert!(
                (loaded.sample(&depth, x, y) - value * 10.0).abs() < 1e-4,
                "depth at ({x},{y})"
            );
            assert!(
                (loaded.sample(&normal, x, y) - value * 0.1).abs() < 1e-4,
                "normal at ({x},{y})"
            );
        }
        // A tiny governor must fail cleanly instead of over-allocating.
        let tiny = MemoryGovernor::new(1024 * 1024);
        let denied = load_exr(path.to_str().expect("utf-8 path"), Some(&tiny));
        assert!(matches!(denied, Err(NodeError::MemoryExceeded { .. })));
        assert_eq!(
            tiny.allocated_bytes(),
            0,
            "failed load releases partial tiles"
        );
        assert!(generous.allocated_bytes() > 0);
        drop(loaded);
        assert_eq!(
            generous.allocated_bytes(),
            0,
            "raster drop releases all permits"
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn loads_multi_part_exr_layers_into_beauty_depth_and_qualified_custom_aovs() {
        let display = IntegerBounds {
            position: Vec2(0, 0),
            size: Vec2(5, 4),
        };

        let beauty = Layer::new(
            Vec2(4, 4),
            LayerAttributes {
                layer_name: exr::prelude::attribute::Text::new_or_none("beauty"),
                ..Default::default()
            },
            Encoding::default(),
            AnyChannels::sort(
                [("R", 1.0f32), ("G", 101.0f32), ("B", 201.0f32)]
                    .into_iter()
                    .map(|(name, start)| {
                        AnyChannel::new(
                            name,
                            FlatSamples::F32((0..16).map(|index| start + index as f32).collect()),
                        )
                    })
                    .chain(std::iter::once(AnyChannel::new(
                        "A",
                        FlatSamples::F32(vec![1.0f32; 16]),
                    )))
                    .collect(),
            ),
        );

        let specular_attributes = LayerAttributes {
            layer_name: exr::prelude::attribute::Text::new_or_none("specular"),
            ..Default::default()
        };
        let specular = Layer::new(
            Vec2(4, 4),
            specular_attributes,
            Encoding::default(),
            AnyChannels::sort(
                [("R", 1000.0f32), ("G", 1100.0f32), ("B", 1200.0f32)]
                    .into_iter()
                    .map(|(name, start)| {
                        AnyChannel::new(
                            name,
                            FlatSamples::F32((0..16).map(|index| start + index as f32).collect()),
                        )
                    })
                    .collect(),
            ),
        );

        let depth_attributes = LayerAttributes {
            layer_name: exr::prelude::attribute::Text::new_or_none("depth"),
            ..Default::default()
        }
        .with_position(Vec2(1, 0));
        let depth = Layer::new(
            Vec2(4, 4),
            depth_attributes,
            Encoding::default(),
            AnyChannels::sort(
                [("Z", 5000.0f32)]
                    .into_iter()
                    .map(|(name, start)| {
                        AnyChannel::new(
                            name,
                            FlatSamples::F32((0..16).map(|index| start + index as f32).collect()),
                        )
                    })
                    .collect(),
            ),
        );

        let image =
            Image::from_layers(ImageAttributes::new(display), vec![beauty, specular, depth]);
        let path = temp_exr("multi-part");
        (&image)
            .write()
            .to_file(&path)
            .expect("write multi-part EXR");

        let tile_bytes = TILE_PIXELS * std::mem::size_of::<f32>();
        for tiles in [4, 6, 7] {
            let tight = MemoryGovernor::new(tiles * tile_bytes);
            assert!(matches!(
                load_exr(path.to_str().expect("utf-8 path"), Some(&tight)),
                Err(NodeError::MemoryExceeded { .. })
            ));
            assert_eq!(
                tight.allocated_bytes(),
                0,
                "part denial must release all permits"
            );
        }

        let governor = MemoryGovernor::new(64 * 1024 * 1024);
        let raster = load_exr(path.to_str().expect("utf-8 path"), Some(&governor))
            .expect("load multi-part EXR");

        assert_eq!(raster.format.width, 5);
        assert_eq!(raster.format.height, 4);
        assert_eq!(raster.bbox, BBox::new(0, 0, 5, 4));

        // EXR row 3 is Bottom-Left row 0, so index 12 is the bottom-left pixel.
        assert_eq!(raster.sample_rgba(0, 0), [13.0, 113.0, 213.0, 1.0]);
        assert_eq!(raster.sample_rgba(3, 3), [4.0, 104.0, 204.0, 1.0]);

        assert_eq!(raster.sample(&Channel::DepthZ, 1, 0), 5012.0);
        assert_eq!(raster.sample(&Channel::DepthZ, 4, 3), 5003.0);
        assert_eq!(raster.sample_rgba(4, 3), [0.0; 4]);
        assert_eq!(raster.estimated_bytes(), 8 * tile_bytes);
        assert_eq!(governor.allocated_bytes(), raster.estimated_bytes());

        let specular_r = Channel::Custom("specular.R".to_string());
        let specular_g = Channel::Custom("specular.G".to_string());
        let specular_b = Channel::Custom("specular.B".to_string());
        assert_eq!(raster.sample(&specular_r, 0, 0), 1012.0);
        assert_eq!(raster.sample(&specular_g, 0, 0), 1112.0);
        assert_eq!(raster.sample(&specular_b, 0, 0), 1212.0);
        assert_eq!(raster.sample(&specular_r, 3, 3), 1003.0);

        drop(raster);
        assert_eq!(governor.allocated_bytes(), 0);
        let (sender, messages) = crossbeam_channel::unbounded();
        let cache = crate::DiskCache::new(sender);
        cache.set_max_bytes(8 * tile_bytes);
        let key = path.to_string_lossy().into_owned();
        cache.get_or_load(key.clone(), Some(governor.clone()));
        messages
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("disk load completes");
        assert!(matches!(cache.status(&key), crate::CacheStatus::Ready(_)));
        assert_eq!(cache.cached_bytes(), 8 * tile_bytes);
        assert_eq!(governor.allocated_bytes(), cache.cached_bytes());
        cache.clear();
        assert_eq!(governor.allocated_bytes(), 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn load_exr_with_overscan_preserves_negative_and_extended_data_window_pixels() {
        const DATA_SIZE: usize = 48;
        const DISPLAY_SIZE: usize = 32;
        const DATA_MIN: i32 = -8;

        let mut red_values = Vec::with_capacity(DATA_SIZE * DATA_SIZE);
        for index in 0..DATA_SIZE * DATA_SIZE {
            let exr_x = (index % DATA_SIZE) as i32 + DATA_MIN;
            let exr_y = (index / DATA_SIZE) as i32 + DATA_MIN;
            red_values.push(exr_x as f32 * 1000.0 + exr_y as f32);
        }

        let channels = AnyChannels::sort(
            [
                AnyChannel::new("R", FlatSamples::F32(red_values)),
                AnyChannel::new("G", FlatSamples::F32(vec![0.0f32; DATA_SIZE * DATA_SIZE])),
                AnyChannel::new("B", FlatSamples::F32(vec![0.0f32; DATA_SIZE * DATA_SIZE])),
                AnyChannel::new("A", FlatSamples::F32(vec![1.0f32; DATA_SIZE * DATA_SIZE])),
            ]
            .into_iter()
            .collect(),
        );
        let layer = Layer::new(
            Vec2(DATA_SIZE, DATA_SIZE),
            LayerAttributes::default().with_position(Vec2(DATA_MIN, DATA_MIN)),
            Encoding::default(),
            channels,
        );
        let display = IntegerBounds {
            position: Vec2(0, 0),
            size: Vec2(DISPLAY_SIZE, DISPLAY_SIZE),
        };
        let image = Image::new(ImageAttributes::new(display), layer);
        let path = temp_exr("overscan");
        (&image).write().to_file(&path).expect("write overscan EXR");

        let clipped =
            load_exr(path.to_str().expect("utf-8 path"), None).expect("clip overscan EXR");
        assert_eq!(clipped.format.width, DISPLAY_SIZE as u32);
        assert_eq!(clipped.format.height, DISPLAY_SIZE as u32);
        assert_eq!(
            clipped.bbox,
            BBox::new(0, 0, DISPLAY_SIZE as i32, DISPLAY_SIZE as i32)
        );
        // Default load clips: Bottom-Left (0,0) is EXR (0, 31).
        assert_eq!(clipped.sample(&Channel::RgbaRed, 0, 0), 31.0);

        let preserved = load_exr_with_options(
            path.to_str().expect("utf-8 path"),
            ExrLoadOptions {
                preserve_overscan: true,
            },
            None,
        )
        .expect("preserve overscan EXR");
        assert_eq!(preserved.format.width, DISPLAY_SIZE as u32);
        assert_eq!(preserved.format.height, DISPLAY_SIZE as u32);
        assert_eq!(preserved.bbox, BBox::new(-8, -8, 40, 40));
        // EXR (-4, 35) -> Nuke (-4, -4); EXR (36, -5) -> Nuke (36, 36).
        assert_eq!(preserved.sample(&Channel::RgbaRed, -4, -4), -3965.0);
        assert_eq!(preserved.sample(&Channel::RgbaRed, 36, 36), 35995.0);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn write_exr_with_options_round_trips_f16_and_all_compressions() {
        use exr::prelude::SampleType;

        const SIZE: i32 = 64;
        let mut raster = Raster2D::new(
            Format::new("options", SIZE as u32, SIZE as u32, 1.0),
            BBox::new(0, 0, SIZE, SIZE),
            EdgeMode::BlackOutside,
        );
        for y in 0..SIZE {
            for x in 0..SIZE {
                let gradient = (x + y) as f32 / 128.0;
                raster
                    .set_pixel(Channel::RgbaRed, x, y, gradient, None)
                    .expect("red");
                raster
                    .set_pixel(Channel::RgbaGreen, x, y, gradient * 0.5, None)
                    .expect("green");
                raster
                    .set_pixel(Channel::RgbaBlue, x, y, gradient * 0.25, None)
                    .expect("blue");
                raster
                    .set_pixel(Channel::RgbaAlpha, x, y, 1.0, None)
                    .expect("alpha");
                raster
                    .set_pixel(
                        Channel::DepthZ,
                        x,
                        y,
                        if x == 0 && y == 0 { 100_000.0 } else { 2.0 },
                        None,
                    )
                    .expect("depth");
            }
        }

        assert_eq!(
            ExrCompression::Rle.to_encoding(),
            Encoding::default(),
            "the default compression must stay byte-identical to the legacy writer"
        );

        for datatype in [ExrDatatype::F32, ExrDatatype::F16] {
            for compression in [
                ExrCompression::Uncompressed,
                ExrCompression::Rle,
                ExrCompression::Zip1,
                ExrCompression::Zip16,
                ExrCompression::Piz,
                ExrCompression::Dwaa,
            ] {
                let tag = format!("wopts-{}-{}", datatype.as_str(), compression.as_str());
                let path = temp_exr(&tag);
                write_exr_with_options(
                    &path,
                    &raster,
                    "all",
                    ExrWriteOptions {
                        datatype,
                        compression,
                    },
                )
                .expect("write EXR with options");

                assert!(
                    is_resumable_exr(&path),
                    "{tag}: written file must be a complete resumable EXR"
                );

                let metadata =
                    exr::meta::MetaData::read_from_file(&path, false).expect("read EXR metadata");
                let header = metadata.headers.first().expect("one EXR header");
                assert_eq!(
                    header.compression,
                    compression.to_encoding().compression,
                    "{tag}: on-disk compression"
                );
                let expected_sample = match datatype {
                    ExrDatatype::F32 => SampleType::F32,
                    ExrDatatype::F16 => SampleType::F16,
                };
                for channel in &header.channels.list {
                    assert_eq!(
                        channel.sample_type, expected_sample,
                        "{tag}: on-disk sample type for {:?}",
                        channel.name
                    );
                }

                let loaded = load_exr(path.to_str().expect("utf-8 path"), None)
                    .expect("load EXR with options");
                // F16 quantization and DWAA are lossy; lossless variants are
                // exact. One tolerance covers every combination.
                let tolerance = if compression == ExrCompression::Dwaa {
                    2e-2
                } else {
                    1e-3
                };
                for (x, y) in [(0, 0), (SIZE - 1, 0), (SIZE - 1, SIZE - 1)] {
                    let expected = raster.sample_rgba(x, y);
                    let actual = loaded.sample_rgba(x, y);
                    for (actual, expected) in actual.into_iter().zip(expected) {
                        assert!(
                            (actual - expected).abs() <= tolerance,
                            "{tag}: rgba mismatch at ({x},{y}): {actual} vs {expected}"
                        );
                    }
                }

                let expected_depth = if datatype == ExrDatatype::F16 {
                    65504.0
                } else {
                    100_000.0
                };
                let depth = loaded.sample(&Channel::DepthZ, 0, 0);
                if compression == ExrCompression::Dwaa {
                    assert!(depth.is_finite(), "{tag}: DWAA depth must stay finite");
                } else {
                    assert!(
                        (depth - expected_depth).abs() <= 1.0,
                        "{tag}: depth {depth} vs {expected_depth}"
                    );
                }
                let near_depth = loaded.sample(&Channel::DepthZ, 1, 1);
                assert!(
                    (near_depth - 2.0).abs() <= tolerance,
                    "{tag}: near depth {near_depth}"
                );
                assert!(depth.is_finite(), "{tag}: f16 clamp must never produce Inf");

                let _ = std::fs::remove_file(&path);
            }
        }
    }

    #[test]
    fn windows_drive_letter_parsing_handles_drives_and_unc_shares() {
        assert_eq!(
            extract_windows_drive_letter(r"C:\renders\out.exr"),
            Some('C')
        );
        assert_eq!(
            extract_windows_drive_letter(r"\\?\D:\renders\out.exr"),
            Some('D')
        );
        assert_eq!(extract_windows_drive_letter("e:/shots/a.png"), Some('E'));
        assert_eq!(
            extract_windows_drive_letter(r"\\server\share\out.exr"),
            None
        );
        assert_eq!(extract_windows_drive_letter(r"\\?\UNC\server\share"), None);
        assert_eq!(extract_windows_drive_letter("out.exr"), None);
    }

    #[test]
    fn windows_free_bytes_parsing_accepts_powershell_output_and_rejects_garbage() {
        assert_eq!(
            parse_windows_free_bytes_output("123456789012\r\n"),
            Some(123_456_789_012)
        );
        assert_eq!(parse_windows_free_bytes_output("  0 \n"), Some(0));
        assert_eq!(
            parse_windows_free_bytes_output("Get-PSDrive : Access is denied.\r\n"),
            None
        );
        assert_eq!(parse_windows_free_bytes_output(""), None);
    }

    #[test]
    fn unix_df_output_parsing_reads_available_kibibytes() {
        let stdout = "Filesystem 1024-blocks Used Available Capacity Mounted on\n\
                      /dev/sda1 1000000 250000 750000 25% /\n";
        assert_eq!(parse_unix_df_kib_output(stdout), Some(768_000_000));
        assert_eq!(parse_unix_df_kib_output(""), None);
        assert_eq!(
            parse_unix_df_kib_output("Filesystem 1024-blocks Used Available Capacity Mounted on\n"),
            None
        );
    }

    #[test]
    fn available_space_check_compares_against_the_requested_floor() {
        let path = Path::new("renders/out.exr");
        assert_eq!(verify_available_space(path, 2048, 1024), Ok(Some(2048)));
        assert_eq!(verify_available_space(path, 1024, 1024), Ok(Some(1024)));
        let error = verify_available_space(path, 512, 1024).expect_err("below floor");
        assert!(matches!(error, NodeError::ExecutionFailed(_)));
        assert!(error.to_string().contains("Insufficient disk space"));
        assert!(error.to_string().contains("renders/out.exr"));
    }

    #[test]
    fn check_free_disk_space_reports_free_bytes_for_the_temp_directory() {
        let dir = std::env::temp_dir();
        let reported = check_free_disk_space(&dir, 1).expect("platform probe");
        #[cfg(unix)]
        {
            assert!(
                matches!(reported, Some(bytes) if bytes >= 1),
                "df must report free bytes: {reported:?}"
            );
            let error = check_free_disk_space(&dir, u64::MAX)
                .expect_err("u64::MAX exceeds any real filesystem");
            assert!(matches!(error, NodeError::ExecutionFailed(_)));
            assert!(error.to_string().contains("Insufficient disk space"));
        }
        #[cfg(not(unix))]
        {
            let _ = reported;
        }
    }

    #[test]
    fn write_exr_cancelled_before_start_creates_no_file() {
        let root = temp_exr("cancel-before");
        let path = root.join("nested").join("frame.exr");
        let raster = Raster2D::new(
            Format::new("test", 16, 16, 1.0),
            BBox::new(0, 0, 16, 16),
            EdgeMode::BlackOutside,
        );
        let cancel = AtomicBool::new(true);

        let err = write_exr_with_options_and_cancel(
            &path,
            &raster,
            "all",
            ExrWriteOptions::default(),
            Some(&cancel),
        )
        .expect_err("pre-cancelled write must abort");
        assert_eq!(err, NodeError::Cancelled);
        assert!(!path.exists());
        assert!(!root.exists());
    }

    #[test]
    fn write_exr_cancelled_mid_encode_aborts_and_cleans_up_temp_file() {
        let root = temp_exr("cancel-mid");
        let path = root.join("plate.exr");
        let raster = Raster2D::new(
            Format::new("test", 32, 32, 1.0),
            BBox::new(0, 0, 32, 32),
            EdgeMode::BlackOutside,
        );

        // Seed a valid pre-existing target file that must remain intact.
        write_exr_to_path(&path, &raster, "rgba").expect("seed EXR");
        let original = std::fs::read(&path).expect("read seeded EXR");

        let cancel = AtomicBool::new(false);
        let err = write_atomically(&path, Some(&cancel), |writer| {
            let mut cancellable = CancellableSeekWriter::new(writer, Some(&cancel));
            cancellable
                .write_all(b"partial-header")
                .expect("first write before cancel");
            cancel.store(true, Ordering::Relaxed);
            cancellable.write_all(b"after-cancel").map_err(|io_err| {
                map_exr_write_error(&path, exr::error::Error::Io(io_err), Some(&cancel))
            })
        })
        .expect_err("mid-encode cancel must abort");
        assert_eq!(err, NodeError::Cancelled);

        // Also verify half-float conversion aborts when cancelled mid-chunk.
        let mut big = vec![0.25_f32; F16_CANCEL_CHUNK + 16];
        big[0] = f32::NAN;
        assert_eq!(
            f32_vec_to_samples(big, ExrDatatype::F16, Some(&cancel)).expect_err("f16 cancel"),
            NodeError::Cancelled
        );

        // Verify CancellableSeekWriter blocks flush and seek as well.
        let mut sink = io::Cursor::new(Vec::new());
        let mut cancellable = CancellableSeekWriter::new(&mut sink, Some(&cancel));
        let flush_err = cancellable.flush().expect_err("flush cancelled");
        assert_eq!(flush_err.kind(), io::ErrorKind::Other);
        assert!(is_write_cancelled_io_error(&flush_err));
        let seek_err = cancellable
            .seek(SeekFrom::Start(0))
            .expect_err("seek cancelled");
        assert_eq!(seek_err.kind(), io::ErrorKind::Other);
        assert!(is_write_cancelled_io_error(&seek_err));

        // Pre-existing target file is unchanged and no `.tmp` files remain.
        assert_eq!(
            std::fs::read(&path).expect("read target after cancel"),
            original
        );
        assert!(std::fs::read_dir(&root).expect("list dir").all(|entry| {
            entry
                .expect("dir entry")
                .path()
                .extension()
                .is_some_and(|ext| ext != "tmp")
        }));
        let _ = std::fs::remove_dir_all(&root);
    }
}
