//! Governed planar tiles, channel planes, and apron stitching.
//!
//! A [`TileBuffer`] is either a collapsed constant (cheap solid/empty tiles) or
//! a dense 256x256 `f32` allocation that holds a live [`MemoryPermit`]. The
//! permit travels with the buffer into the RAM cache and returns its bytes the
//! moment the last `Arc<TileBuffer>` is dropped.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use indexmap::IndexMap;
use tanova_kernel::{MemoryGovernor, MemoryPermit, NodeError};

use crate::coords::{BBox, EdgeMode, Format, TILE_PIXELS, TILE_SIZE, TileCoord, world_to_tile};

/// Bytes one dense tile reserves.
pub const TILE_BYTES: usize = TILE_PIXELS * std::mem::size_of::<f32>();

/// Pixels per tile row, as a `usize` index stride.
const TILE_STRIDE: usize = TILE_SIZE as usize;

/// A named data plane carried by a [`Raster2D`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Channel {
    /// Red.
    RgbaRed,
    /// Green.
    RgbaGreen,
    /// Blue.
    RgbaBlue,
    /// Alpha (premultiplied pipeline).
    RgbaAlpha,
    /// Depth.
    DepthZ,
    /// Any cartridge-defined plane.
    Custom(String),
}

/// Interleaved 256x256 RGBA tile resident in a `wgpu::Buffer`.
///
/// All four RGBA channel planes of a tile share one `Arc<GpuResidentRgba>`.
/// GPU-to-GPU consumers bind [`Self::buffer`] directly without reading back
/// to CPU; CPU consumers lazily read back and de-interleave all four planes
/// at most once via [`OnceLock`].
trait GpuResidentBackend: Send + Sync {
    fn buffer(&self) -> &Arc<wgpu::Buffer>;
    fn readback_planes(&self) -> Option<[Vec<f32>; 4]>;
}

struct WgpuResidentBackend {
    buffer: Arc<wgpu::Buffer>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
}

impl GpuResidentBackend for WgpuResidentBackend {
    fn buffer(&self) -> &Arc<wgpu::Buffer> {
        &self.buffer
    }

    fn readback_planes(&self) -> Option<[Vec<f32>; 4]> {
        let total_bytes = (TILE_BYTES * 4) as u64;
        if self.buffer.size() < total_bytes {
            return None;
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tanova-gpu-resident-readback"),
            size: total_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-gpu-resident-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &staging, 0, total_bytes);
        self.queue.submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        staging
            .slice(..total_bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        let result = (|| {
            self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
            receiver.recv().ok()?.ok()?;
            let view = staging.slice(..total_bytes).get_mapped_range().ok()?;
            let rgba = bytemuck::cast_slice::<u8, f32>(&view[..]);
            if rgba.len() != TILE_PIXELS * 4 {
                return None;
            }
            let mut planes = [
                Vec::with_capacity(TILE_PIXELS),
                Vec::with_capacity(TILE_PIXELS),
                Vec::with_capacity(TILE_PIXELS),
                Vec::with_capacity(TILE_PIXELS),
            ];
            for pixel in rgba.chunks_exact(4) {
                planes[0].push(pixel[0]);
                planes[1].push(pixel[1]);
                planes[2].push(pixel[2]);
                planes[3].push(pixel[3]);
            }
            Some(planes)
        })();
        staging.unmap();
        result
    }
}

struct CachedCpuPlanes {
    planes: [Vec<f32>; 4],
    _permit: Option<MemoryPermit>,
}

pub struct GpuResidentRgba {
    backend: Arc<dyn GpuResidentBackend>,
    governor: Option<MemoryGovernor>,
    gpu_permit: Option<MemoryPermit>,
    readback_lock: Mutex<()>,
    cpu_planes: OnceLock<CachedCpuPlanes>,
}

impl std::fmt::Debug for GpuResidentRgba {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuResidentRgba")
            .field("bytes", &self.backend.buffer().size())
            .field("readback_cached", &self.cpu_planes.get().is_some())
            .finish()
    }
}

impl GpuResidentRgba {
    /// Wraps a GPU buffer containing `TILE_PIXELS * 4` interleaved RGBA `f32`s.
    ///
    /// The shared handle owns the reservation for the complete interleaved
    /// allocation, so the buffer stays governed for as long as any channel
    /// handle keeps it alive.
    pub fn new(
        buffer: Arc<wgpu::Buffer>,
        device: Arc<wgpu::Device>,
        queue: Arc<wgpu::Queue>,
        governor: Option<&MemoryGovernor>,
    ) -> Result<Self, NodeError> {
        let gpu_permit = match governor {
            Some(governor) => Some(governor.request_permit(4 * TILE_BYTES)?),
            None => None,
        };
        Ok(Self {
            backend: Arc::new(WgpuResidentBackend {
                buffer,
                device,
                queue,
            }),
            governor: governor.cloned(),
            gpu_permit,
            readback_lock: Mutex::new(()),
            cpu_planes: OnceLock::new(),
        })
    }

    /// Underlying `wgpu::Buffer` (`STORAGE | COPY_SRC`).
    pub fn buffer(&self) -> &Arc<wgpu::Buffer> {
        self.backend.buffer()
    }

    /// Bytes this shared allocation currently reserves from the governor.
    pub fn governed_bytes(&self) -> usize {
        let gpu = self.gpu_permit.as_ref().map_or(0, MemoryPermit::bytes);
        let cached = self
            .cpu_planes
            .get()
            .and_then(|cached| cached._permit.as_ref())
            .map_or(0, MemoryPermit::bytes);
        gpu.saturating_add(cached)
    }

    /// Bytes held by the shared GPU allocation plus any cached CPU readback.
    pub fn dense_bytes(&self) -> usize {
        let cache = if self.cpu_planes.get().is_some() {
            4 * TILE_BYTES
        } else {
            0
        };
        4 * TILE_BYTES + cache
    }

    fn cached_planes(&self) -> Result<&CachedCpuPlanes, NodeError> {
        if let Some(cached) = self.cpu_planes.get() {
            return Ok(cached);
        }
        let _guard = self
            .readback_lock
            .lock()
            .map_err(|_| NodeError::Other("GPU readback lock poisoned".into()))?;
        if let Some(cached) = self.cpu_planes.get() {
            return Ok(cached);
        }
        let permit = match &self.governor {
            Some(governor) => Some(governor.request_permit(4 * TILE_BYTES)?),
            None => None,
        };
        let planes = self
            .backend
            .readback_planes()
            .ok_or_else(|| NodeError::Other("GPU-resident tile readback failed".to_string()))?;
        let cached = CachedCpuPlanes {
            planes,
            _permit: permit,
        };
        if self.cpu_planes.set(cached).is_err() {
            return Err(NodeError::Other(
                "GPU-resident tile readback cache was initialized concurrently".into(),
            ));
        }
        self.cpu_planes
            .get()
            .ok_or_else(|| NodeError::Other("GPU-resident tile readback cache missing".into()))
    }

    /// Ensures the four CPU planes are read back and cached.
    ///
    /// Readback failures are returned as [`NodeError`] and are never cached;
    /// a later call may retry.
    pub fn try_ensure_cpu_readable(&self) -> Result<(), NodeError> {
        self.cached_planes().map(|_| ())
    }

    /// Lazily reads back and de-interleaves one channel plane, propagating
    /// readback or governor admission failures.
    pub fn try_channel_slice(&self, channel: u8) -> Result<&[f32], NodeError> {
        let index = usize::from(channel);
        if index >= 4 {
            return Err(NodeError::Other(format!(
                "gpu-resident tile channel {channel} out of range (expected 0..4)"
            )));
        }
        let planes = self.cached_planes()?;
        Ok(planes.planes[index].as_slice())
    }

    /// Legacy infallible channel access. Prefer [`Self::try_channel_slice`].
    pub fn channel_slice(&self, channel: u8) -> Option<&[f32]> {
        self.try_channel_slice(channel).ok()
    }
}

/// The backing storage of one tile.
#[derive(Debug)]
enum TileStorage {
    /// One constant value for every pixel; no allocation.
    Uniform(f32),
    /// A dense tile plus the reservation keeping it inside the governor's cap.
    Dense {
        data: Vec<f32>,
        permit: Option<MemoryPermit>,
    },
    /// One channel of a GPU-resident interleaved RGBA tile. The shared
    /// [`GpuResidentRgba`] owns the allocation's governor reservation.
    GpuResident {
        rgba: Arc<GpuResidentRgba>,
        channel: u8,
    },
}

/// One 256x256 tile of a single channel.
#[derive(Debug)]
pub struct TileBuffer {
    storage: TileStorage,
}

impl TileBuffer {
    /// Creates a collapsed constant tile. Reserves no memory.
    pub fn new_uniform(value: f32) -> Self {
        Self {
            storage: TileStorage::Uniform(value),
        }
    }

    /// Creates a dense tile filled with `fill`, reserving [`TILE_BYTES`].
    pub fn new_dense(fill: f32, governor: Option<&MemoryGovernor>) -> Result<Self, NodeError> {
        let permit = request_tile_permit(governor)?;
        Ok(Self {
            storage: TileStorage::Dense {
                data: vec![fill; TILE_PIXELS],
                permit,
            },
        })
    }

    /// Wraps an existing dense tile, reserving [`TILE_BYTES`].
    pub fn from_vec(data: Vec<f32>, governor: Option<&MemoryGovernor>) -> Result<Self, NodeError> {
        if data.len() != TILE_PIXELS {
            return Err(NodeError::Other(format!(
                "tile buffer needs {TILE_PIXELS} pixels, got {}",
                data.len()
            )));
        }
        let permit = request_tile_permit(governor)?;
        Ok(Self {
            storage: TileStorage::Dense { data, permit },
        })
    }

    /// Wraps `data` as a dense tile, but collapses to [`TileStorage::Uniform`]
    /// when every pixel shares the same bit pattern — reserving zero
    /// [`MemoryPermit`] and retaining no dense `Vec<f32>` in that case.
    pub fn from_vec_or_uniform(
        data: Vec<f32>,
        governor: Option<&MemoryGovernor>,
    ) -> Result<Self, NodeError> {
        if data.len() != TILE_PIXELS {
            return Err(NodeError::Other(format!(
                "tile buffer needs {TILE_PIXELS} pixels, got {}",
                data.len()
            )));
        }
        let first = data[0];
        if data.iter().all(|&v| v.to_bits() == first.to_bits()) {
            return Ok(Self::new_uniform(first));
        }
        Self::from_vec(data, governor)
    }

    /// Wraps one channel (`0..4`) of a GPU-resident RGBA tile.
    ///
    /// The shared [`GpuResidentRgba`] owns the reservation for the complete
    /// allocation; the channel handle does not reserve separately.
    pub fn from_gpu_resident(
        rgba: Arc<GpuResidentRgba>,
        channel: u8,
        _governor: Option<&MemoryGovernor>,
    ) -> Result<Self, NodeError> {
        if channel >= 4 {
            return Err(NodeError::Other(format!(
                "gpu-resident tile channel {channel} out of range (expected 0..4)"
            )));
        }
        Ok(Self {
            storage: TileStorage::GpuResident { rgba, channel },
        })
    }

    /// Returns the constant value if the tile is collapsed.
    pub fn is_uniform(&self) -> Option<f32> {
        match &self.storage {
            TileStorage::Uniform(value) => Some(*value),
            TileStorage::Dense { .. } | TileStorage::GpuResident { .. } => None,
        }
    }

    /// Returns `true` if the tile owns a dense allocation (CPU or GPU-resident).
    pub fn is_dense(&self) -> bool {
        matches!(
            self.storage,
            TileStorage::Dense { .. } | TileStorage::GpuResident { .. }
        )
    }

    /// Returns `true` if this tile's backing storage is GPU-resident.
    pub fn is_gpu_resident(&self) -> bool {
        matches!(self.storage, TileStorage::GpuResident { .. })
    }

    /// Returns the shared GPU-resident RGBA handle and channel index if resident on GPU.
    pub fn gpu_resident_rgba(&self) -> Option<(&Arc<GpuResidentRgba>, u8)> {
        match &self.storage {
            TileStorage::GpuResident { rgba, channel, .. } => Some((rgba, *channel)),
            TileStorage::Uniform(_) | TileStorage::Dense { .. } => None,
        }
    }

    /// Bytes this tile currently reserves from the governor.
    ///
    /// Uniform tiles and dense tiles built without a governor reserve nothing.
    pub fn governed_bytes(&self) -> usize {
        match &self.storage {
            TileStorage::Uniform(_) => 0,
            TileStorage::Dense { permit, .. } => permit.as_ref().map_or(0, MemoryPermit::bytes),
            TileStorage::GpuResident { rgba, .. } => rgba.governed_bytes(),
        }
    }

    /// Bytes held by this tile's dense storage, or `0` for a uniform tile.
    ///
    /// Unlike [`Self::governed_bytes`], this stays accurate when the tile was
    /// built without a governor (e.g. a unit test or an ungoverned caller).
    pub fn dense_bytes(&self) -> usize {
        match &self.storage {
            TileStorage::Uniform(_) => 0,
            TileStorage::Dense { data, .. } => data.len() * std::mem::size_of::<f32>(),
            TileStorage::GpuResident { rgba, .. } => rgba.dense_bytes(),
        }
    }

    /// Reads one local pixel (`lx` right, `ly` up), propagating GPU readback
    /// failures instead of substituting a placeholder value.
    ///
    /// Out-of-range reads return `0.0`.
    pub fn try_get(&self, lx: u32, ly: u32) -> Result<f32, NodeError> {
        match &self.storage {
            TileStorage::Uniform(value) => Ok(*value),
            TileStorage::Dense { data, .. } => {
                Ok(data.get(local_index(lx, ly)).copied().unwrap_or(0.0))
            }
            TileStorage::GpuResident { rgba, channel } => {
                let slice = rgba.try_channel_slice(*channel)?;
                Ok(slice.get(local_index(lx, ly)).copied().unwrap_or(0.0))
            }
        }
    }

    /// Reads one local pixel (`lx` right, `ly` up).
    ///
    /// Compatibility wrapper for callers that cannot propagate readback
    /// errors; in-repo render paths use [`Self::try_get`].
    pub fn get(&self, lx: u32, ly: u32) -> f32 {
        self.try_get(lx, ly).unwrap_or(0.0)
    }

    /// Writes one local pixel, promoting a uniform tile to dense when needed.
    pub fn set(
        &mut self,
        lx: u32,
        ly: u32,
        value: f32,
        governor: Option<&MemoryGovernor>,
    ) -> Result<(), NodeError> {
        if lx >= TILE_SIZE || ly >= TILE_SIZE {
            return Err(NodeError::Other(format!(
                "tile local coordinate ({lx}, {ly}) is outside {TILE_SIZE}x{TILE_SIZE}"
            )));
        }

        if let TileStorage::GpuResident { rgba, channel } = &self.storage {
            let mut data = rgba.try_channel_slice(*channel)?.to_vec();
            data[local_index(lx, ly)] = value;
            let permit = request_tile_permit(governor)?;
            self.storage = TileStorage::Dense { data, permit };
            return Ok(());
        }

        let uniform = match &self.storage {
            TileStorage::Uniform(current) => Some(*current),
            TileStorage::Dense { .. } | TileStorage::GpuResident { .. } => None,
        };

        if let Some(current) = uniform {
            if current == value {
                return Ok(());
            }
            let permit = request_tile_permit(governor)?;
            let mut data = vec![current; TILE_PIXELS];
            data[local_index(lx, ly)] = value;
            self.storage = TileStorage::Dense { data, permit };
            return Ok(());
        }

        if let TileStorage::Dense { data, .. } = &mut self.storage {
            data[local_index(lx, ly)] = value;
        }
        Ok(())
    }

    /// Dense pixel data, if the tile is not collapsed, propagating GPU
    /// readback failures.
    pub fn try_as_dense_slice(&self) -> Result<Option<&[f32]>, NodeError> {
        match &self.storage {
            TileStorage::Dense { data, .. } => Ok(Some(data)),
            TileStorage::GpuResident { rgba, channel } => {
                Ok(Some(rgba.try_channel_slice(*channel)?))
            }
            TileStorage::Uniform(_) => Ok(None),
        }
    }

    /// Read-only dense pixel data, if the tile is not collapsed.
    ///
    /// The slice is `TILE_SIZE * TILE_SIZE` values in Bottom-Left row-major
    /// order. Callers that walk a whole tile use this to avoid a `HashMap`
    /// lookup per pixel; uniform tiles keep returning `None` so they can be
    /// filled without allocating.
    pub fn as_dense_slice(&self) -> Option<&[f32]> {
        self.try_as_dense_slice().ok().flatten()
    }

    /// Dense pixel data with GPU readback failures propagated, promoting a
    /// resident tile to dense storage governed by `governor` when needed.
    pub(crate) fn try_as_dense_slice_mut(
        &mut self,
        governor: Option<&MemoryGovernor>,
    ) -> Result<Option<&mut [f32]>, NodeError> {
        if let TileStorage::GpuResident { rgba, channel } = &self.storage {
            let data = rgba.try_channel_slice(*channel)?.to_vec();
            let permit = request_tile_permit(governor)?;
            self.storage = TileStorage::Dense { data, permit };
        }
        match &mut self.storage {
            TileStorage::Dense { data, .. } => Ok(Some(data)),
            TileStorage::Uniform(_) | TileStorage::GpuResident { .. } => Ok(None),
        }
    }

    /// Collapses a dense tile to [`TileStorage::Uniform`] when every pixel
    /// shares the same bit pattern, dropping its [`MemoryPermit`] and dense
    /// `Vec<f32>`. Returns `true` when a collapse happened; `false` when the
    /// tile is already uniform or not uniformly valued.
    pub fn collapse_if_uniform(&mut self) -> bool {
        let value = match &self.storage {
            TileStorage::Uniform(_) | TileStorage::GpuResident { .. } => return false,
            TileStorage::Dense { data, .. } => {
                let first = data[0];
                if !data.iter().all(|&v| v.to_bits() == first.to_bits()) {
                    return false;
                }
                first
            }
        };
        self.storage = TileStorage::Uniform(value);
        true
    }
}

fn local_index(lx: u32, ly: u32) -> usize {
    ly as usize * TILE_STRIDE + lx as usize
}

fn request_tile_permit(
    governor: Option<&MemoryGovernor>,
) -> Result<Option<MemoryPermit>, NodeError> {
    match governor {
        Some(governor) => Ok(Some(governor.request_permit(TILE_BYTES)?)),
        None => Ok(None),
    }
}

/// One channel's tiles, keyed by tile coordinate.
#[derive(Debug, Clone, Default)]
pub struct ChannelPlane {
    tiles: HashMap<TileCoord, Arc<TileBuffer>>,
    /// Value returned for samples outside `bbox` under `EdgeMode::BlackOutside`.
    /// Defaults to `0.0` so existing behavior is unchanged. Only used when
    /// `resolve_coord` returns `None`; absent tiles *inside* `bbox` still read `0.0`.
    outside_value: f32,
}

impl ChannelPlane {
    /// Creates an empty plane; absent tiles sample as `0.0`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the value used for samples outside `bbox` under `EdgeMode::BlackOutside`.
    pub fn outside_value(&self) -> f32 {
        self.outside_value
    }

    /// Sets the value used for samples outside `bbox` under `EdgeMode::BlackOutside`.
    /// Non-finite inputs are clamped to `0.0`.
    pub fn set_outside_value(&mut self, value: f32) {
        self.outside_value = if value.is_finite() { value } else { 0.0 };
    }

    /// Inserts or replaces a tile.
    pub fn insert(&mut self, tile: TileCoord, buffer: Arc<TileBuffer>) -> Option<Arc<TileBuffer>> {
        self.tiles.insert(tile, buffer)
    }

    /// Borrows a tile.
    pub fn get(&self, tile: &TileCoord) -> Option<&Arc<TileBuffer>> {
        self.tiles.get(tile)
    }

    /// Iterates tiles in unspecified order.
    pub fn iter(&self) -> impl Iterator<Item = (&TileCoord, &Arc<TileBuffer>)> {
        self.tiles.iter()
    }

    /// Number of tiles.
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Returns `true` if the plane holds no tiles.
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Samples a world-space pixel, propagating GPU readback failures.
    pub fn try_sample(
        &self,
        x: i32,
        y: i32,
        bbox: BBox,
        edge_mode: EdgeMode,
    ) -> Result<f32, NodeError> {
        let Some((resolved_x, resolved_y)) = edge_mode.resolve_coord(x, y, bbox) else {
            return Ok(self.outside_value);
        };
        let (tile, lx, ly) = world_to_tile(resolved_x, resolved_y);
        match self.tiles.get(&tile) {
            Some(buffer) => buffer.try_get(lx, ly),
            None => Ok(0.0),
        }
    }

    /// Samples a world-space pixel, resolving edge behaviour through `bbox`.
    pub fn sample(&self, x: i32, y: i32, bbox: BBox, edge_mode: EdgeMode) -> f32 {
        self.try_sample(x, y, bbox, edge_mode).unwrap_or(0.0)
    }

    /// Writes a world-space pixel, creating or promoting the owning tile.
    pub fn set(
        &mut self,
        x: i32,
        y: i32,
        value: f32,
        governor: Option<&MemoryGovernor>,
    ) -> Result<(), NodeError> {
        let (tile, lx, ly) = world_to_tile(x, y);

        if let Some(buffer) = self.tiles.get_mut(&tile) {
            if let Some(owned) = Arc::get_mut(buffer) {
                return owned.set(lx, ly, value, governor);
            }
            let mut copy = copy_buffer(buffer, governor)?;
            copy.set(lx, ly, value, governor)?;
            *buffer = Arc::new(copy);
            return Ok(());
        }

        let mut buffer = TileBuffer::new_uniform(0.0);
        buffer.set(lx, ly, value, governor)?;
        self.tiles.insert(tile, Arc::new(buffer));
        Ok(())
    }
}

fn copy_buffer(
    buffer: &TileBuffer,
    governor: Option<&MemoryGovernor>,
) -> Result<TileBuffer, NodeError> {
    match buffer.try_as_dense_slice()? {
        Some(data) => TileBuffer::from_vec(data.to_vec(), governor),
        None => Ok(TileBuffer::new_uniform(buffer.try_get(0, 0)?)),
    }
}

/// A planar image: format, bounds, edge behaviour, and one plane per channel.
///
/// Cloning is cheap: planes clone their `Arc<TileBuffer>` handles, so an
/// untouched channel is shared, never copied.
#[derive(Debug, Clone)]
pub struct Raster2D {
    /// Output format.
    pub format: Format,
    /// Valid pixel bounds in Bottom-Left world space.
    pub bbox: BBox,
    /// How samples outside `bbox` behave.
    pub edge_mode: EdgeMode,
    /// Planes in insertion order.
    pub channels: IndexMap<Channel, ChannelPlane>,
}

/// Viewer display transform applied to linear RGB before byte conversion.
///
/// `Linear` is the default and passes linear RGB through untouched, which
/// keeps `to_top_left_rgba8` and `to_top_left_rgba8_with_display`
/// byte-identical to their historical output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayTransform {
    /// Pass linear RGB through directly.
    #[default]
    Linear,
    /// IEC 61966-2-1 sRGB opto-electronic transfer function.
    Srgb,
    /// ITU-R BT.709 opto-electronic transfer function.
    Rec709,
    /// ACES filmic tone-mapping curve followed by sRGB encoding.
    AcesTonemap,
}

/// Viewer channel soloing applied after the display transform.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewerChannel {
    /// Full `[r, g, b]` with opaque alpha.
    #[default]
    Rgb,
    /// Full `[r, g, b, a]` with raw alpha.
    Rgba,
    /// Display-transformed red channel as luminance, opaque alpha.
    Red,
    /// Display-transformed green channel as luminance, opaque alpha.
    Green,
    /// Display-transformed blue channel as luminance, opaque alpha.
    Blue,
    /// Raw alpha as luminance, opaque alpha (no gamma or curve on mattes).
    Alpha,
}

/// Applies `DisplayTransform` to one linear channel value.
/// Applies the same RGB view transform used when encoding the Viewer texture.
pub fn apply_viewer_display_rgb(
    rgba: [f32; 4],
    gain: f32,
    gamma: f32,
    transform: DisplayTransform,
) -> [f32; 3] {
    let [r, g, b, _] = rgba;
    let inverse_gamma = viewer_inverse_gamma(gamma);
    [r, g, b].map(|value| viewer_display_channel(value, gain, inverse_gamma, transform))
}

/// Computes Rec.709 luma using the supplied RGB values.
pub fn rec709_luma([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn viewer_inverse_gamma(gamma: f32) -> Option<f32> {
    (gamma > 1e-6 && gamma != 1.0).then_some(1.0 / gamma)
}

fn viewer_display_channel(
    value: f32,
    gain: f32,
    inverse_gamma: Option<f32>,
    transform: DisplayTransform,
) -> f32 {
    let mut value = value * gain;
    if let Some(exponent) = inverse_gamma
        && value > 0.0
    {
        value = value.powf(exponent);
    }
    apply_display_transform(value, transform)
}

fn apply_display_transform(value: f32, transform: DisplayTransform) -> f32 {
    match transform {
        DisplayTransform::Linear => value,
        DisplayTransform::Srgb => srgb_oetf(value),
        DisplayTransform::Rec709 => rec709_oetf(value),
        DisplayTransform::AcesTonemap => srgb_oetf(aces_filmic(value)),
    }
}

/// IEC 61966-2-1 sRGB opto-electronic transfer function (linear -> display).
fn srgb_oetf(c: f32) -> f32 {
    if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// ITU-R BT.709 opto-electronic transfer function (linear -> display).
fn rec709_oetf(c: f32) -> f32 {
    if c < 0.018 {
        4.5 * c
    } else {
        1.099 * c.powf(0.45) - 0.099
    }
}

/// ACES filmic tone-mapping curve followed by sRGB encoding.
fn aces_filmic(c: f32) -> f32 {
    (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14)
}

impl Raster2D {
    /// Creates an empty raster.
    pub fn new(format: Format, bbox: BBox, edge_mode: EdgeMode) -> Self {
        Self {
            format,
            bbox,
            edge_mode,
            channels: IndexMap::new(),
        }
    }

    /// Creates an empty raster covering the format's full frame.
    pub fn for_format(format: Format) -> Self {
        let bbox = format.to_bbox();
        Self::new(format, bbox, EdgeMode::BlackOutside)
    }

    /// Borrows a plane.
    pub fn channel(&self, channel: &Channel) -> Option<&ChannelPlane> {
        self.channels.get(channel)
    }

    /// Returns the outside value for a channel (default `0.0`).
    pub fn channel_outside_value(&self, channel: &Channel) -> f32 {
        self.channels
            .get(channel)
            .map_or(0.0, ChannelPlane::outside_value)
    }

    /// Mutably borrows a plane. Mutating one channel never touches the others.
    pub fn channel_mut(&mut self, channel: &Channel) -> Option<&mut ChannelPlane> {
        self.channels.get_mut(channel)
    }

    /// Inserts or replaces a plane.
    pub fn insert_channel(
        &mut self,
        channel: Channel,
        plane: ChannelPlane,
    ) -> Option<ChannelPlane> {
        self.channels.insert(channel, plane)
    }

    /// Estimated bytes of dense tile storage in this raster.
    ///
    /// Shared `Arc<TileBuffer>` handles (e.g. a matte tile fanned out to every
    /// channel) are counted once, and uniform tiles contribute nothing, so the
    /// result tracks what the raster actually holds alive.
    pub fn estimated_bytes(&self) -> usize {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut seen_resident: HashSet<usize> = HashSet::new();
        let mut total = 0usize;
        for plane in self.channels.values() {
            for (_, tile) in plane.iter() {
                if let Some((rgba, _)) = tile.gpu_resident_rgba() {
                    let key = Arc::as_ptr(rgba) as usize;
                    if seen_resident.insert(key) {
                        total = total.saturating_add(rgba.dense_bytes());
                    }
                    continue;
                }
                let key = Arc::as_ptr(tile) as usize;
                if seen.insert(key) {
                    total = total.saturating_add(tile.dense_bytes());
                }
            }
        }
        total
    }

    /// Samples one channel at a world-space pixel, propagating GPU readback
    /// failures.
    pub fn try_sample(&self, channel: &Channel, x: i32, y: i32) -> Result<f32, NodeError> {
        match self.channels.get(channel) {
            Some(plane) => plane.try_sample(x, y, self.bbox, self.edge_mode),
            None => Ok(0.0),
        }
    }

    /// Samples one channel at a world-space pixel.
    pub fn sample(&self, channel: &Channel, x: i32, y: i32) -> f32 {
        self.try_sample(channel, x, y).unwrap_or(0.0)
    }

    /// Samples all four RGBA channels with readback failures propagated.
    pub fn try_sample_rgba(&self, x: i32, y: i32) -> Result<[f32; 4], NodeError> {
        let alpha = if self.channels.contains_key(&Channel::RgbaAlpha) {
            self.try_sample(&Channel::RgbaAlpha, x, y)?
        } else if self.bbox.contains(x, y) {
            1.0
        } else {
            0.0
        };
        Ok([
            self.try_sample(&Channel::RgbaRed, x, y)?,
            self.try_sample(&Channel::RgbaGreen, x, y)?,
            self.try_sample(&Channel::RgbaBlue, x, y)?,
            alpha,
        ])
    }

    /// Samples all four RGBA channels at one Bottom-Left `(x, y)` pixel.
    ///
    /// A missing alpha plane reads as fully opaque (`1.0`) inside `bbox` and
    /// transparent black (`0.0`) outside it for `BlackOutside`, matching the
    /// missing-plane policy used by the uniform and gathered paths.
    pub fn sample_rgba(&self, x: i32, y: i32) -> [f32; 4] {
        self.try_sample_rgba(x, y).unwrap_or([0.0; 4])
    }

    /// Writes one channel pixel, creating the plane on demand.
    pub fn set_pixel(
        &mut self,
        channel: Channel,
        x: i32,
        y: i32,
        value: f32,
        governor: Option<&MemoryGovernor>,
    ) -> Result<(), NodeError> {
        self.channels
            .entry(channel)
            .or_default()
            .set(x, y, value, governor)
    }

    /// Converts linear float `Rgba*` planes into Top-Left `RGBA8` bytes.
    ///
    /// This is the single canonical boundary between Tanova's Bottom-Left
    /// (`+Y` up) linear pipeline and the Top-Left (`+Y` down) byte buffers
    /// consumed by `egui` and `wgpu` uploads. A missing alpha channel is
    /// treated as fully opaque.
    pub fn to_top_left_rgba8(&self, display_bbox: BBox) -> Vec<u8> {
        self.to_top_left_rgba8_with_view(
            display_bbox,
            1.0,
            1.0,
            DisplayTransform::Linear,
            ViewerChannel::Rgba,
        )
    }

    /// Converts to Top-Left `RGBA8` through the viewer's exposure and gamma.
    ///
    /// `gain` multiplies RGB before `gamma` applies the inverse power. Alpha is
    /// left untouched so transparent edges keep their coverage. Non-positive
    /// RGB values skip `pow`, which keeps super-blacks finite.
    pub fn to_top_left_rgba8_with_display(
        &self,
        display_bbox: BBox,
        gain: f32,
        gamma: f32,
    ) -> Vec<u8> {
        self.to_top_left_rgba8_with_view(
            display_bbox,
            gain,
            gamma,
            DisplayTransform::Linear,
            ViewerChannel::Rgba,
        )
    }

    /// Converts to Top-Left `RGBA8` through gain, gamma, a display transform
    /// and channel soloing.
    ///
    /// `gain` and viewer `gamma` (`val.powf(1.0 / gamma)` for `val > 0.0`)
    /// apply to `R`, `G`, `B` before `transform` encodes the display color
    /// space. `channel` solos one channel: `R`/`G`/`B` render the
    /// display-transformed channel as luminance with an opaque alpha byte,
    /// while `Alpha` renders raw alpha as luminance (`[a_u8, a_u8, a_u8,
    /// 255]`) with no curve applied to alpha mattes.
    #[allow(clippy::too_many_arguments)]
    pub fn try_to_top_left_rgba8_with_view(
        &self,
        display_bbox: BBox,
        gain: f32,
        gamma: f32,
        transform: DisplayTransform,
        channel: ViewerChannel,
    ) -> Result<Vec<u8>, NodeError> {
        if display_bbox.is_empty() {
            return Ok(Vec::new());
        }
        let width = display_bbox.width() as usize;
        let height = display_bbox.height() as usize;
        let mut out = vec![0u8; width * height * 4];
        self.try_write_top_left_rgba8_with_view_into(
            display_bbox,
            gain,
            gamma,
            transform,
            channel,
            &mut out,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn to_top_left_rgba8_with_view(
        &self,
        display_bbox: BBox,
        gain: f32,
        gamma: f32,
        transform: DisplayTransform,
        channel: ViewerChannel,
    ) -> Vec<u8> {
        self.try_to_top_left_rgba8_with_view(display_bbox, gain, gamma, transform, channel)
            .unwrap_or_default()
    }

    /// Writes the display pixels into a reusable buffer, propagating GPU
    /// readback failures. A short buffer is left untouched.
    #[allow(clippy::too_many_arguments)]
    pub fn try_write_top_left_rgba8_with_view_into(
        &self,
        display_bbox: BBox,
        gain: f32,
        gamma: f32,
        transform: DisplayTransform,
        channel: ViewerChannel,
        out: &mut [u8],
    ) -> Result<(), NodeError> {
        if display_bbox.is_empty() {
            return Ok(());
        }
        let width = display_bbox.width() as usize;
        let height = display_bbox.height() as usize;
        let Some(out) = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(4))
            .and_then(|bytes| out.get_mut(..bytes))
        else {
            return Ok(());
        };
        let planes = [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .map(|channel| self.channel(&channel));
        let has_alpha_plane = planes[3].is_some();
        let overlap = display_bbox.intersection(&self.bbox);
        let tile_size = TILE_SIZE as i32;
        let min_tx = overlap.min_x.div_euclid(tile_size);
        let min_ty = overlap.min_y.div_euclid(tile_size);
        let mut grid = Vec::new();
        let mut columns = 0;
        if !overlap.is_empty() {
            let max_tx = (overlap.max_x - 1).div_euclid(tile_size);
            let max_ty = (overlap.max_y - 1).div_euclid(tile_size);
            columns = (max_tx - min_tx + 1) as usize;
            grid.reserve(columns * (max_ty - min_ty + 1) as usize);
            for ty in min_ty..=max_ty {
                for tx in min_tx..=max_tx {
                    let tile = TileCoord::new(tx, ty);
                    let mut samples = [DisplaySamples::Uniform(0.0); 4];
                    for (c, slot) in samples.iter_mut().enumerate() {
                        if let Some(buffer) = planes[c].and_then(|plane| plane.get(&tile)) {
                            match buffer.try_as_dense_slice()? {
                                Some(slice) => *slot = DisplaySamples::Dense(slice),
                                None => {
                                    let value = buffer.is_uniform().ok_or_else(|| {
                                        NodeError::Other(
                                            "tile without uniform value or dense slice".into(),
                                        )
                                    })?;
                                    *slot = DisplaySamples::Uniform(value);
                                }
                            }
                        } else {
                            *slot = DisplaySamples::Uniform(if c == 3 && !has_alpha_plane {
                                1.0
                            } else {
                                0.0
                            });
                        }
                    }
                    grid.push(samples);
                }
            }
        }
        let inverse_gamma = viewer_inverse_gamma(gamma);
        let rgb8 = |value| {
            to_unorm8(viewer_display_channel(
                value,
                gain,
                inverse_gamma,
                transform,
            ))
        };
        let solo_pixel = |value| [value, value, value, 255];
        let encode = |[r, g, b, a]: [f32; 4]| match channel {
            ViewerChannel::Rgb => [rgb8(r), rgb8(g), rgb8(b), 255],
            ViewerChannel::Rgba => [rgb8(r), rgb8(g), rgb8(b), to_unorm8(a)],
            ViewerChannel::Red => solo_pixel(rgb8(r)),
            ViewerChannel::Green => solo_pixel(rgb8(g)),
            ViewerChannel::Blue => solo_pixel(rgb8(b)),
            ViewerChannel::Alpha => solo_pixel(to_unorm8(a)),
        };
        // Outside `self.bbox` is transparent black in every case; a missing
        // alpha plane is only implicitly opaque *inside* the bbox.
        let black = encode([0.0, 0.0, 0.0, 0.0]);
        let row_bytes = width * 4;
        let render_rows = |dst: &mut [u8], row_start: usize| -> Result<(), NodeError> {
            for (row, line) in dst.chunks_exact_mut(row_bytes).enumerate() {
                let y = display_bbox.max_y - 1 - (row_start + row) as i32;
                let outside = |pixels: &mut [u8], x_start: i32| -> Result<(), NodeError> {
                    if self.edge_mode == EdgeMode::BlackOutside || self.bbox.is_empty() {
                        fill_display_run(pixels, black);
                        Ok(())
                    } else {
                        for (offset, pixel) in pixels.chunks_exact_mut(4).enumerate() {
                            let rgba = self.try_sample_rgba(x_start + offset as i32, y)?;
                            pixel.copy_from_slice(&encode(rgba));
                        }
                        Ok(())
                    }
                };
                if grid.is_empty() || y < overlap.min_y || y >= overlap.max_y {
                    outside(line, display_bbox.min_x)?;
                    continue;
                }

                let left = (overlap.min_x - display_bbox.min_x) as usize * 4;
                let right = (overlap.max_x - display_bbox.min_x) as usize * 4;
                outside(&mut line[..left], display_bbox.min_x)?;
                outside(&mut line[right..], overlap.max_x)?;
                let tile_row = (y.div_euclid(tile_size) - min_ty) as usize * columns;
                let row_offset = y.rem_euclid(tile_size) as usize * TILE_STRIDE;
                let mut lx = overlap.min_x.rem_euclid(tile_size) as usize;
                let mut remaining = &mut line[left..right];
                for tiles in &grid[tile_row..tile_row + columns] {
                    let run_bytes = remaining.len().min((TILE_STRIDE - lx) * 4);
                    let (run, rest) = remaining.split_at_mut(run_bytes);
                    match *tiles {
                        [
                            DisplaySamples::Uniform(r),
                            DisplaySamples::Uniform(g),
                            DisplaySamples::Uniform(b),
                            DisplaySamples::Uniform(a),
                        ] => {
                            fill_display_run(run, encode([r, g, b, a]));
                        }
                        [r, g, b, a] => {
                            let start = row_offset + lx;
                            let end = start + run_bytes / 4;
                            let [r, g, b, a] =
                                [r, g, b, a].map(|samples| samples.slice(start, end));
                            for (i, pixel) in run.chunks_exact_mut(4).enumerate() {
                                pixel.copy_from_slice(&encode([
                                    r.at(i),
                                    g.at(i),
                                    b.at(i),
                                    a.at(i),
                                ]));
                            }
                        }
                    }
                    remaining = rest;
                    lx = 0;
                }
            }
            Ok(())
        };
        let workers = if width * height >= 512 * 512 {
            crate::pool::worker_thread_count()
        } else {
            1
        };
        if workers > 1 {
            let rows_per_worker = height.div_ceil(workers).max(1);
            let error: Mutex<Option<NodeError>> = Mutex::new(None);
            std::thread::scope(|scope| {
                for (i, chunk) in out.chunks_mut(rows_per_worker * row_bytes).enumerate() {
                    let render = &render_rows;
                    let error = &error;
                    scope.spawn(move || {
                        let outcome =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                render(chunk, i * rows_per_worker)
                            }));
                        match outcome {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => {
                                if let Ok(mut slot) = error.lock()
                                    && slot.is_none()
                                {
                                    *slot = Some(err);
                                }
                            }
                            Err(_) => {
                                if let Ok(mut slot) = error.lock()
                                    && slot.is_none()
                                {
                                    *slot = Some(NodeError::Other(
                                        "viewer display conversion worker panicked".into(),
                                    ));
                                }
                            }
                        }
                    });
                }
            });
            if let Ok(slot) = error.lock()
                && let Some(err) = slot.as_ref()
            {
                return Err(NodeError::Other(err.to_string()));
            }
        } else {
            render_rows(out, 0)?;
        }
        Ok(())
    }

    /// Compatibility wrapper for callers that cannot propagate readback
    /// errors; in-repo viewer paths use
    /// [`Self::try_write_top_left_rgba8_with_view_into`].
    #[allow(clippy::too_many_arguments)]
    pub fn write_top_left_rgba8_with_view_into(
        &self,
        display_bbox: BBox,
        gain: f32,
        gamma: f32,
        transform: DisplayTransform,
        channel: ViewerChannel,
        out: &mut [u8],
    ) {
        let _ = self.try_write_top_left_rgba8_with_view_into(
            display_bbox,
            gain,
            gamma,
            transform,
            channel,
            out,
        );
    }
}

#[derive(Clone, Copy)]
enum DisplaySamples<'a> {
    Uniform(f32),
    Dense(&'a [f32]),
}

impl DisplaySamples<'_> {
    fn slice(self, start: usize, end: usize) -> Self {
        match self {
            Self::Dense(slice) => Self::Dense(&slice[start..end]),
            uniform => uniform,
        }
    }

    fn at(self, index: usize) -> f32 {
        match self {
            Self::Uniform(value) => value,
            Self::Dense(slice) => slice[index],
        }
    }
}

fn fill_display_run(run: &mut [u8], pixel: [u8; 4]) {
    for dst in run.chunks_exact_mut(4) {
        dst.copy_from_slice(&pixel);
    }
}

fn to_unorm8(value: f32) -> u8 {
    if value.is_finite() {
        (value.clamp(0.0, 1.0) * 255.0).round() as u8
    } else {
        0
    }
}

/// Extracts one tile plus an `apron`-pixel halo on every side.
///
/// The result is `(TILE_SIZE + 2 * apron)^2` contiguous `f32` values in
/// Bottom-Left row-major order. Samples crossing into neighbouring tiles (or
/// outside `bbox`) are resolved through `edge_mode`, so shader kernels never
/// see a seam at tile borders.
///
/// When `edge_mode` is `EdgeMode::BlackOutside` and the plane's
/// `outside_value` is non-zero, out-of-`bbox` coordinates are filled with that
/// value while absent tiles *inside* `bbox` remain `0.0`.
pub fn try_extract_padded_tile(
    plane: &ChannelPlane,
    tile: TileCoord,
    apron: u32,
    bbox: BBox,
    edge_mode: EdgeMode,
) -> Result<Vec<f32>, NodeError> {
    let apron = apron as usize;
    let stride = TILE_STRIDE + 2 * apron;
    let (origin_x, origin_y) = tile.origin_world();
    let start_x = origin_x.saturating_sub(apron as i32);
    let start_y = origin_y.saturating_sub(apron as i32);

    let outside = if edge_mode == EdgeMode::BlackOutside {
        plane.outside_value()
    } else {
        0.0
    };
    let has_outside = outside != 0.0;

    // Pre-zeroed output: `BlackOutside` pixels outside `bbox` are simply never
    // written, so they keep the required `0.0` without any extra work.
    let mut out = vec![0.0f32; stride * stride];

    // Resolve every output column/row through `edge_mode` exactly once. Edge
    // resolution is separable per axis, so resolving x with an in-bounds y (and
    // vice versa) reproduces `ChannelPlane::sample` bit-for-bit while avoiding
    // a `HashMap` lookup per pixel.
    let inside_x = bbox.min_x <= start_x && start_x.saturating_add(stride as i32) <= bbox.max_x;
    let inside_y = bbox.min_y <= start_y && start_y.saturating_add(stride as i32) <= bbox.max_y;

    let xs: Vec<Option<i32>> = if inside_x {
        (0..stride)
            .map(|col| Some(start_x.saturating_add(col as i32)))
            .collect()
    } else {
        (0..stride)
            .map(|col| {
                let x = start_x.saturating_add(col as i32);
                edge_mode
                    .resolve_coord(x, bbox.min_y, bbox)
                    .map(|(resolved, _)| resolved)
            })
            .collect()
    };
    let ys: Vec<Option<i32>> = if inside_y {
        (0..stride)
            .map(|row| Some(start_y.saturating_add(row as i32)))
            .collect()
    } else {
        (0..stride)
            .map(|row| {
                let y = start_y.saturating_add(row as i32);
                edge_mode
                    .resolve_coord(bbox.min_x, y, bbox)
                    .map(|(_, resolved)| resolved)
            })
            .collect()
    };

    for (row, resolved_y) in ys.iter().enumerate() {
        let Some(resolved_y) = *resolved_y else {
            if has_outside {
                // Row is entirely outside bbox under BlackOutside: fill with outside_value.
                let out_row = row * stride;
                out[out_row..out_row + stride].fill(outside);
            }
            continue;
        };
        let out_row = row * stride;
        let mut col = 0;
        while col < stride {
            let Some(resolved_x) = xs[col] else {
                if has_outside {
                    out[out_row + col] = outside;
                }
                col += 1;
                continue;
            };

            let (start_tile, lx, ly) = world_to_tile(resolved_x, resolved_y);
            // Extend the run while the next column stays inside the same tile
            // and resolves to the next contiguous world x. This copies one
            // straight span per tile crossing instead of one pixel at a time.
            let mut run = 1usize;
            while col + run < stride && lx as usize + run < TILE_STRIDE {
                match xs[col + run] {
                    Some(next_x) if next_x == resolved_x.saturating_add(run as i32) => run += 1,
                    _ => break,
                }
            }

            if let Some(buffer) = plane.get(&start_tile) {
                let dst = &mut out[out_row + col..out_row + col + run];
                match &buffer.storage {
                    TileStorage::Uniform(value) => dst.fill(*value),
                    TileStorage::Dense { data: src, .. } => {
                        let src_off = ly as usize * TILE_STRIDE + lx as usize;
                        dst.copy_from_slice(&src[src_off..src_off + run]);
                    }
                    TileStorage::GpuResident { rgba, channel, .. } => {
                        let src = rgba.try_channel_slice(*channel)?;
                        let src_off = ly as usize * TILE_STRIDE + lx as usize;
                        dst.copy_from_slice(&src[src_off..src_off + run]);
                    }
                }
            }
            // Absent tile inside bbox: leave the pre-zeroed span untouched.

            col += run;
        }
    }

    Ok(out)
}

/// Compatibility wrapper for callers that cannot propagate readback errors;
/// in-repo render paths use [`try_extract_padded_tile`].
pub fn extract_padded_tile(
    plane: &ChannelPlane,
    tile: TileCoord,
    apron: u32,
    bbox: BBox,
    edge_mode: EdgeMode,
) -> Vec<f32> {
    try_extract_padded_tile(plane, tile, apron, bbox, edge_mode)
        .unwrap_or_else(|_| vec![0.0; (TILE_STRIDE + 2 * apron as usize).pow(2)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tile_at(tx: i32, ty: i32) -> TileCoord {
        TileCoord::new(tx, ty)
    }

    #[test]
    fn dense_tiles_are_governed_by_live_permits() {
        let governor = MemoryGovernor::new(1 << 20);
        assert_eq!(governor.allocated_bytes(), 0);

        let buffer = Arc::new(TileBuffer::new_dense(0.25, Some(&governor)).unwrap());
        assert_eq!(governor.allocated_bytes(), TILE_BYTES);
        assert_eq!(buffer.governed_bytes(), TILE_BYTES);
        assert_eq!(buffer.get(0, 0), 0.25);
        assert_eq!(buffer.get(255, 255), 0.25);

        let shared = Arc::clone(&buffer);
        assert_eq!(
            governor.allocated_bytes(),
            TILE_BYTES,
            "cloning the Arc must not reserve again"
        );
        drop(shared);
        assert_eq!(governor.allocated_bytes(), TILE_BYTES);

        drop(buffer);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn dense_tiles_respect_the_cap() {
        let tight = MemoryGovernor::new(TILE_BYTES - 1);
        assert!(matches!(
            TileBuffer::new_dense(0.0, Some(&tight)),
            Err(NodeError::MemoryExceeded { .. })
        ));
        assert_eq!(tight.allocated_bytes(), 0);

        assert!(matches!(
            TileBuffer::from_vec(vec![0.0; 4], None),
            Err(NodeError::Other(_))
        ));
    }

    #[test]
    fn uniform_tiles_cost_nothing_until_promoted() {
        let governor = MemoryGovernor::new(1 << 20);
        let mut buffer = TileBuffer::new_uniform(0.5);

        assert_eq!(buffer.is_uniform(), Some(0.5));
        assert_eq!(governor.allocated_bytes(), 0);
        assert_eq!(buffer.governed_bytes(), 0);

        // Writing the same value keeps the constant representation.
        buffer.set(1, 1, 0.5, Some(&governor)).unwrap();
        assert_eq!(buffer.is_uniform(), Some(0.5));
        assert_eq!(governor.allocated_bytes(), 0);

        buffer.set(1, 1, 0.25, Some(&governor)).unwrap();
        assert_eq!(buffer.is_uniform(), None);
        assert!(buffer.is_dense());
        assert_eq!(governor.allocated_bytes(), TILE_BYTES);
        assert_eq!(buffer.governed_bytes(), TILE_BYTES);
        assert_eq!(buffer.get(1, 1), 0.25);
        assert_eq!(buffer.get(2, 2), 0.5);

        drop(buffer);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn mutating_one_channel_keeps_other_planes_zero_copy() {
        let mut raster = Raster2D::new(
            Format::hd_1080(),
            BBox::new(0, 0, TILE_SIZE as i32, TILE_SIZE as i32),
            EdgeMode::BlackOutside,
        );

        let mut red = ChannelPlane::new();
        red.insert(tile_at(0, 0), Arc::new(TileBuffer::new_uniform(0.0)));
        let mut depth = ChannelPlane::new();
        depth.insert(tile_at(0, 0), Arc::new(TileBuffer::new_uniform(5.0)));

        raster.insert_channel(Channel::RgbaRed, red);
        raster.insert_channel(Channel::DepthZ, depth);

        let depth_before = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&tile_at(0, 0)))
            .expect("depth tile")
            .clone();

        raster
            .channel_mut(&Channel::RgbaRed)
            .expect("red plane")
            .set(3, 4, 0.75, None)
            .unwrap();

        let depth_after = raster
            .channel(&Channel::DepthZ)
            .and_then(|plane| plane.get(&tile_at(0, 0)))
            .expect("depth tile");

        assert!(
            Arc::ptr_eq(&depth_before, depth_after),
            "touching RgbaRed must not copy the DepthZ plane"
        );
        assert_eq!(depth_after.get(3, 4), 5.0);
        assert_eq!(raster.sample(&Channel::RgbaRed, 3, 4), 0.75);
    }

    #[test]
    fn apron_stitches_across_negative_and_positive_tile_boundaries() {
        let mut plane = ChannelPlane::new();
        plane.insert(tile_at(-1, 0), Arc::new(TileBuffer::new_uniform(3.0)));
        plane.insert(tile_at(0, 0), Arc::new(TileBuffer::new_uniform(7.0)));

        let bbox = BBox::new(-4096, -4096, 4096, 4096);
        let stride = TILE_STRIDE + 2;

        let center = extract_padded_tile(&plane, tile_at(0, 0), 1, bbox, EdgeMode::BlackOutside);
        assert_eq!(center.len(), stride * stride);
        assert_eq!(center[0], 0.0, "row y = -1 is outside both tiles");
        assert_eq!(center[stride], 3.0, "world x = -1 lives in tile -1");
        assert_eq!(center[stride + 1], 7.0, "world x = 0 lives in tile 0");
        assert_eq!(
            center[stride + stride - 2],
            7.0,
            "world x = 255 is the last pixel of tile 0"
        );
        assert_eq!(
            center[stride + stride - 1],
            0.0,
            "world x = 256 belongs to the empty tile 1"
        );

        let left = extract_padded_tile(&plane, tile_at(-1, 0), 1, bbox, EdgeMode::BlackOutside);
        assert_eq!(left[0], 0.0, "world (-257, -1) is empty");
        assert_eq!(left[stride + 256], 3.0, "world x = -1");
        assert_eq!(left[stride + 257], 7.0, "world x = 0 crosses the tile seam");

        let bounds = BBox::new(0, 0, TILE_SIZE as i32, TILE_SIZE as i32);
        let clamped = extract_padded_tile(&plane, tile_at(0, 0), 1, bounds, EdgeMode::ClampToEdge);
        assert_eq!(clamped[0], 7.0, "the apron clamps onto the edge pixel");
        assert_eq!(clamped[stride * stride - 1], 7.0);
    }

    #[test]
    fn fast_to_top_left_rgba8_with_view_matches_reference_across_transforms_and_channels() {
        fn reference(
            raster: &Raster2D,
            display: BBox,
            gain: f32,
            gamma: f32,
            transform: DisplayTransform,
            solo: ViewerChannel,
        ) -> Vec<u8> {
            let mut bytes = Vec::new();
            for y in (display.min_y..display.max_y).rev() {
                for x in display.min_x..display.max_x {
                    let [r, g, b, alpha] = raster.sample_rgba(x, y);
                    let rgb = [r, g, b].map(|sample| {
                        let value = sample * gain;
                        let value = if value > 0.0 && gamma > 1e-6 {
                            value.powf(1.0 / gamma)
                        } else {
                            value
                        };
                        to_unorm8(apply_display_transform(value, transform))
                    });
                    let alpha = to_unorm8(alpha);
                    bytes.extend_from_slice(&match solo {
                        ViewerChannel::Rgb => [rgb[0], rgb[1], rgb[2], 255],
                        ViewerChannel::Rgba => [rgb[0], rgb[1], rgb[2], alpha],
                        ViewerChannel::Red => [rgb[0], rgb[0], rgb[0], 255],
                        ViewerChannel::Green => [rgb[1], rgb[1], rgb[1], 255],
                        ViewerChannel::Blue => [rgb[2], rgb[2], rgb[2], 255],
                        ViewerChannel::Alpha => [alpha, alpha, alpha, 255],
                    });
                }
            }
            bytes
        }

        let display = BBox::new(-225, -140, 287, 160);
        let bbox = BBox::new(-200, -125, 270, 151);
        let format = Format::new("display", 512, 300, 1.0);
        let mut raster = Raster2D::new(format, bbox, EdgeMode::BlackOutside);
        for (c, channel) in [
            Channel::RgbaRed,
            Channel::RgbaGreen,
            Channel::RgbaBlue,
            Channel::RgbaAlpha,
        ]
        .into_iter()
        .enumerate()
        {
            let mut plane = ChannelPlane::new();
            for (i, tile) in bbox.tile_coords().into_iter().enumerate() {
                let buffer = match i {
                    1 if c == 3 => continue, // present alpha plane but missing tile
                    0 | 2 => TileBuffer::new_uniform(0.25 * (c + 1) as f32),
                    _ => TileBuffer::from_vec(
                        (0..TILE_PIXELS)
                            .map(|pixel| {
                                if pixel % 193 == 0 {
                                    f32::NAN
                                } else {
                                    ((pixel * (c + 1) + i) % 997) as f32 / 601.0 - 0.2
                                }
                            })
                            .collect(),
                        None,
                    )
                    .unwrap(),
                };
                plane.insert(tile, Arc::new(buffer));
            }
            raster.insert_channel(channel, plane);
        }
        for has_alpha in [true, false] {
            if !has_alpha {
                raster.channels.shift_remove(&Channel::RgbaAlpha);
            }
            for (transform, gain, gamma) in [
                (DisplayTransform::Linear, 1.0, 1.0),
                (DisplayTransform::Srgb, 1.27, 1.7),
                (DisplayTransform::Rec709, 0.82, 0.0),
                (DisplayTransform::AcesTonemap, 1.8, 2.2),
            ] {
                for channel in [
                    ViewerChannel::Rgb,
                    ViewerChannel::Rgba,
                    ViewerChannel::Red,
                    ViewerChannel::Green,
                    ViewerChannel::Blue,
                    ViewerChannel::Alpha,
                ] {
                    assert_eq!(
                        raster
                            .to_top_left_rgba8_with_view(display, gain, gamma, transform, channel),
                        reference(&raster, display, gain, gamma, transform, channel),
                        "{transform:?}, {channel:?}, alpha plane={has_alpha}",
                    );
                }
            }
        }

        // Cross the parallel threshold with a height that doesn't divide
        // evenly into worker chunks, and exercise the non-black edge fallback.
        let large = BBox::new(-225, -270, 287, 255);
        let (transform, channel) = (DisplayTransform::Srgb, ViewerChannel::Rgba);
        assert_eq!(
            raster.to_top_left_rgba8_with_view(large, 1.0, 1.0, transform, channel),
            reference(&raster, large, 1.0, 1.0, transform, channel),
        );
        let edge = BBox::new(-210, -135, -190, -115);
        for mode in [EdgeMode::ClampToEdge, EdgeMode::Mirror, EdgeMode::Bounce] {
            raster.edge_mode = mode;
            assert_eq!(
                raster.to_top_left_rgba8_with_view(edge, 1.0, 1.0, transform, channel),
                reference(&raster, edge, 1.0, 1.0, transform, channel),
            );
        }
        assert!(raster.to_top_left_rgba8(BBox::new(-1, 0, -1, 1)).is_empty());
    }

    #[test]
    fn display_conversion_flips_bottom_left_to_top_left() {
        let bbox = BBox::new(0, 0, 2, 2);
        let mut raster = Raster2D::new(Format::new("2x2", 2, 2, 1.0), bbox, EdgeMode::BlackOutside);

        // Nuke's bottom row (y = 0) is red.
        raster.set_pixel(Channel::RgbaRed, 0, 0, 1.0, None).unwrap();
        raster.set_pixel(Channel::RgbaRed, 1, 0, 1.0, None).unwrap();

        let bytes = raster.to_top_left_rgba8(bbox);
        assert_eq!(bytes.len(), 2 * 2 * 4);

        // Display row 0 is the top of the frame (Nuke y = 1): black, opaque.
        assert_eq!(&bytes[0..4], &[0, 0, 0, 255]);

        // The last display row is Nuke y = 0: red, opaque.
        let height = 2;
        let last_row = (height - 1) * 2 * 4;
        assert_eq!(&bytes[last_row..last_row + 4], &[255, 0, 0, 255]);
        assert_eq!(&bytes[last_row + 4..last_row + 8], &[255, 0, 0, 255]);
    }

    #[test]
    fn premultiplied_alpha_is_converted_when_present() {
        let bbox = BBox::new(0, 0, 1, 1);
        let mut raster = Raster2D::new(Format::new("1x1", 1, 1, 1.0), bbox, EdgeMode::BlackOutside);
        raster
            .set_pixel(Channel::RgbaAlpha, 0, 0, 0.5, None)
            .unwrap();

        let bytes = raster.to_top_left_rgba8(bbox);
        assert_eq!(&bytes[0..4], &[0, 0, 0, 128]);
    }

    #[test]
    fn display_gain_and_gamma_affect_rgb_but_not_alpha() {
        let bbox = BBox::new(0, 0, 1, 1);
        let mut raster = Raster2D::new(Format::new("1x1", 1, 1, 1.0), bbox, EdgeMode::BlackOutside);
        raster
            .set_pixel(Channel::RgbaRed, 0, 0, 0.25, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaAlpha, 0, 0, 0.5, None)
            .unwrap();

        // 0.25 * 2 = 0.5, then pow(0.5, 1 / 2.0) = 0.7071.
        let bytes = raster.to_top_left_rgba8_with_display(bbox, 2.0, 2.0);
        assert_eq!(bytes[0], 180);
        assert_eq!(bytes[3], 128, "viewer display must not touch alpha");

        // Super-blacks skip pow and clamp to zero instead of going NaN.
        let mut negative =
            Raster2D::new(Format::new("1x1", 1, 1, 1.0), bbox, EdgeMode::BlackOutside);
        negative
            .set_pixel(Channel::RgbaRed, 0, 0, -0.5, None)
            .unwrap();
        let bytes = negative.to_top_left_rgba8_with_display(bbox, 1.0, 2.2);
        assert_eq!(bytes[0], 0);
    }

    #[test]
    fn sample_rgba_reads_bottom_left_pixels() {
        let bbox = BBox::new(0, 0, 2, 2);
        let mut raster = Raster2D::new(Format::new("2x2", 2, 2, 1.0), bbox, EdgeMode::BlackOutside);
        raster.set_pixel(Channel::RgbaRed, 0, 0, 0.1, None).unwrap();
        raster
            .set_pixel(Channel::RgbaGreen, 0, 0, 0.2, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaBlue, 0, 0, 0.3, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaAlpha, 0, 0, 0.4, None)
            .unwrap();

        let pixel = raster.sample_rgba(0, 0);
        assert!((pixel[0] - 0.1).abs() < 1e-6);
        assert!((pixel[1] - 0.2).abs() < 1e-6);
        assert!((pixel[2] - 0.3).abs() < 1e-6);
        assert!((pixel[3] - 0.4).abs() < 1e-6);

        // Missing alpha reads as opaque.
        let mut no_alpha =
            Raster2D::new(Format::new("2x2", 2, 2, 1.0), bbox, EdgeMode::BlackOutside);
        no_alpha
            .set_pixel(Channel::RgbaRed, 1, 1, 0.7, None)
            .unwrap();
        assert_eq!(no_alpha.sample_rgba(1, 1)[3], 1.0);
    }

    #[test]
    fn display_transforms_and_channel_soloing_produce_expected_rgba8() {
        let bbox = BBox::new(0, 0, 1, 1);
        let mut raster = Raster2D::new(Format::new("1x1", 1, 1, 1.0), bbox, EdgeMode::BlackOutside);
        raster
            .set_pixel(Channel::RgbaRed, 0, 0, 0.214, None)
            .unwrap();
        raster
            .set_pixel(Channel::RgbaAlpha, 0, 0, 0.5, None)
            .unwrap();

        // The legacy entry points delegate to the view form with
        // `Linear` / `Rgba`, so output stays byte-identical.
        let legacy = raster.to_top_left_rgba8(bbox);
        let direct = raster.to_top_left_rgba8_with_view(
            bbox,
            1.0,
            1.0,
            DisplayTransform::Linear,
            ViewerChannel::Rgba,
        );
        let exposed = raster.to_top_left_rgba8_with_display(bbox, 1.0, 1.0);
        assert_eq!(legacy, direct);
        assert_eq!(legacy, exposed);
        assert_eq!(&legacy[0..4], &[55, 0, 0, 128]);

        // sRGB OETF maps 0.214 linear to mid-gray (~128).
        let srgb = raster.to_top_left_rgba8_with_view(
            bbox,
            1.0,
            1.0,
            DisplayTransform::Srgb,
            ViewerChannel::Rgba,
        );
        assert!(
            (srgb[0] as i32 - 128).abs() <= 2,
            "srgb(0.214) = {}",
            srgb[0]
        );

        // ACES tonemap compresses HDR 5.0 into display range without clipping.
        let mut hdr = Raster2D::new(Format::new("1x1", 1, 1, 1.0), bbox, EdgeMode::BlackOutside);
        hdr.set_pixel(Channel::RgbaRed, 0, 0, 5.0, None).unwrap();
        let aces = hdr.to_top_left_rgba8_with_view(
            bbox,
            1.0,
            1.0,
            DisplayTransform::AcesTonemap,
            ViewerChannel::Rgba,
        );
        assert!(aces[0] < 255, "ACES must not clip HDR 5.0 to white");
        assert!(aces[0] > 240, "ACES should map HDR 5.0 near display white");

        // Channel soloing: red renders luminance with opaque alpha.
        let red = raster.to_top_left_rgba8_with_view(
            bbox,
            1.0,
            1.0,
            DisplayTransform::Linear,
            ViewerChannel::Red,
        );
        assert_eq!(&red[0..4], &[55, 55, 55, 255]);

        // Alpha solo renders raw alpha as luminance; no curve is applied.
        let alpha = raster.to_top_left_rgba8_with_view(
            bbox,
            1.0,
            1.0,
            DisplayTransform::Srgb,
            ViewerChannel::Alpha,
        );
        assert_eq!(&alpha[0..4], &[128, 128, 128, 255]);
    }

    /// Reference implementation of the original per-pixel sampling loop.
    fn naive_extract_padded_tile(
        plane: &ChannelPlane,
        tile: TileCoord,
        apron: u32,
        bbox: BBox,
        edge_mode: EdgeMode,
    ) -> Vec<f32> {
        let apron = apron as usize;
        let stride = TILE_STRIDE + 2 * apron;
        let (origin_x, origin_y) = tile.origin_world();
        let start_x = origin_x.saturating_sub(apron as i32);
        let start_y = origin_y.saturating_sub(apron as i32);

        let mut out = Vec::with_capacity(stride * stride);
        for row in 0..stride {
            let y = start_y.saturating_add(row as i32);
            for col in 0..stride {
                let x = start_x.saturating_add(col as i32);
                out.push(plane.sample(x, y, bbox, edge_mode));
            }
        }
        out
    }

    /// The direct-slice apron extractor must be bit-identical to the historical
    /// per-pixel `sample` loop on interior, negative, and partial 1080p edges,
    /// for every edge mode.
    #[test]
    fn fast_extract_padded_tile_matches_reference_across_partial_1080p_and_negative_edges() {
        let format = Format::hd_1080();
        let bbox = format.to_bbox();

        // Mixed uniform/dense tiles covering the frame plus a ring outside it.
        let mut plane = ChannelPlane::new();
        for ty in -1..=4i32 {
            for tx in -1..=7i32 {
                if (tx + ty).rem_euclid(3) == 0 {
                    let value = (tx * 3 + ty) as f32 * 0.25;
                    plane.insert(tile_at(tx, ty), Arc::new(TileBuffer::new_uniform(value)));
                } else {
                    let mut data = vec![0.0f32; TILE_PIXELS];
                    for (index, value) in data.iter_mut().enumerate() {
                        *value =
                            ((tx * 131 + ty * 71 + index as i32).rem_euclid(251)) as f32 / 251.0;
                    }
                    plane.insert(
                        tile_at(tx, ty),
                        Arc::new(TileBuffer::from_vec(data, None).unwrap()),
                    );
                }
            }
        }

        // Interior, negative, right edge (partial), top edge (partial), corner.
        let cases = [(3, 2), (-1, 0), (7, 4), (0, 4), (-1, -1), (7, 0), (0, -1)];
        let modes = [
            EdgeMode::BlackOutside,
            EdgeMode::ClampToEdge,
            EdgeMode::Mirror,
            EdgeMode::Bounce,
        ];

        for &(tx, ty) in &cases {
            for apron in [0u32, 4, 12] {
                for edge_mode in modes {
                    let fast = extract_padded_tile(&plane, tile_at(tx, ty), apron, bbox, edge_mode);
                    let naive =
                        naive_extract_padded_tile(&plane, tile_at(tx, ty), apron, bbox, edge_mode);
                    assert_eq!(
                        fast.len(),
                        naive.len(),
                        "length mismatch at ({tx}, {ty}) apron {apron}"
                    );
                    for (index, (fast_value, naive_value)) in
                        fast.iter().zip(naive.iter()).enumerate()
                    {
                        assert_eq!(
                            fast_value, naive_value,
                            "tile ({tx}, {ty}) apron {apron} {edge_mode:?} at index {index}"
                        );
                    }
                }
            }
        }

        // An empty bbox must resolve every sample to 0.0 in both paths.
        let empty = BBox::new(10, 10, 10, 10);
        for edge_mode in modes {
            let fast = extract_padded_tile(&plane, tile_at(3, 2), 4, empty, edge_mode);
            let naive = naive_extract_padded_tile(&plane, tile_at(3, 2), 4, empty, edge_mode);
            assert_eq!(fast, naive, "empty bbox mismatch under {edge_mode:?}");
        }
    }

    #[test]
    fn from_vec_or_uniform_collapses_constant_buffer_with_zero_governor_bytes() {
        let governor = MemoryGovernor::new(1 << 20);
        let data = vec![0.5f32; TILE_PIXELS];

        let buffer = TileBuffer::from_vec_or_uniform(data, Some(&governor)).unwrap();
        assert_eq!(buffer.is_uniform(), Some(0.5));
        assert!(!buffer.is_dense());
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn collapse_if_uniform_releases_memory_permit() {
        let governor = MemoryGovernor::new(1 << 20);

        // A dense tile where every pixel is identical collapses to Uniform,
        // releasing the MemoryPermit.
        let mut buffer = TileBuffer::new_dense(0.75, Some(&governor)).unwrap();
        assert_eq!(governor.allocated_bytes(), TILE_BYTES);
        assert!(buffer.collapse_if_uniform());
        assert_eq!(buffer.is_uniform(), Some(0.75));
        assert!(!buffer.is_dense());
        assert_eq!(governor.allocated_bytes(), 0);

        // A non-uniform dense tile does not collapse.
        let mut buffer2 = TileBuffer::new_dense(0.0, Some(&governor)).unwrap();
        buffer2.set(10, 10, 0.25, Some(&governor)).unwrap();
        assert_eq!(buffer2.is_uniform(), None);
        assert!(!buffer2.collapse_if_uniform());
        assert!(buffer2.is_dense());
        assert_eq!(governor.allocated_bytes(), TILE_BYTES);

        drop(buffer2);
        assert_eq!(governor.allocated_bytes(), 0);
    }

    #[test]
    fn raster_estimated_bytes_counts_dense_tiles_deduplicates_shared_arcs_and_ignores_uniform() {
        let governor = MemoryGovernor::new(16 * TILE_BYTES);

        // A uniform raster holds no dense storage even though every plane has
        // the same tile in every tile slot.
        let mut uniform = Raster2D::for_format(Format::new("Uniform", 512, 512, 1.0));
        let uniform_tile = Arc::new(TileBuffer::new_uniform(0.5));
        for channel in [Channel::RgbaRed, Channel::RgbaGreen, Channel::RgbaBlue] {
            let mut plane = ChannelPlane::new();
            for tile in uniform.bbox.tile_coords() {
                plane.insert(tile, Arc::clone(&uniform_tile));
            }
            uniform.insert_channel(channel, plane);
        }
        assert_eq!(uniform.estimated_bytes(), 0);

        // A 256x256 raster is exactly one tile. Sharing one dense tile across
        // red and green must count once; a second distinct dense tile in blue
        // adds exactly one more TILE_BYTES.
        let mut dense = Raster2D::for_format(Format::new("Dense", 256, 256, 1.0));
        let tile = dense.bbox.tile_coords().into_iter().next().unwrap();
        let shared = Arc::new(TileBuffer::new_dense(0.25, Some(&governor)).unwrap());
        assert_eq!(shared.dense_bytes(), TILE_BYTES);

        let mut red = ChannelPlane::new();
        red.insert(tile, Arc::clone(&shared));
        let mut green = ChannelPlane::new();
        green.insert(tile, Arc::clone(&shared));
        let mut blue = ChannelPlane::new();
        blue.insert(
            tile,
            Arc::new(TileBuffer::new_dense(0.75, Some(&governor)).unwrap()),
        );

        dense.insert_channel(Channel::RgbaRed, red);
        dense.insert_channel(Channel::RgbaGreen, green);
        dense.insert_channel(Channel::RgbaBlue, blue);

        assert_eq!(dense.estimated_bytes(), 2 * TILE_BYTES);
    }
}
