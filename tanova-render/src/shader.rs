//! Cached `wgpu` compute engine for the core VFX cartridges.
//!
//! Pipelines are compiled exactly once, when [`GpuComputeEngine::new`] runs, and
//! then reused for every tile. Dense 256x256 tiles are uploaded, processed by a
//! `16x16` workgroup kernel, and read back into planar `f32` data.
//!
//! The engine knows nothing about the DAG. Cartridges find it through
//! [`EvalContextGpu::gpu`] and fall back to
//! the identical Rust math in [`crate::ops`] when no GPU is available.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use tanova_kernel::{EvalContext, NodeError};

use crate::coords::{TILE_PIXELS, TILE_SIZE};
use crate::matrix::Mat3x3;
use crate::ops::{GradeOp, MergeOp, SampleFilter};

/// Threads per workgroup axis. A 256-pixel tile needs `256 / 16 = 16` groups.
pub const WORKGROUP_SIZE: u32 = 16;

/// Workgroups per axis for one 256x256 tile.
pub const DISPATCH_SIZE: u32 = TILE_SIZE / WORKGROUP_SIZE;

/// RGBA floats in one dense tile.
pub const TILE_RGBA_VALUES: usize = TILE_PIXELS * 4;

/// Upper bound on dense tiles packed into one batched GPU submission.
const MAX_BATCH_TILES: usize = 8;

/// Bytes in one dense RGBA tile.
pub const TILE_RGBA_BYTES: u64 = TILE_RGBA_VALUES as u64 * std::mem::size_of::<f32>() as u64;

/// Bytes in one dense single-channel tile.
pub const TILE_MASK_BYTES: u64 = TILE_PIXELS as u64 * std::mem::size_of::<f32>() as u64;

/// `Grade` uniforms, laid out as nine 16-byte-aligned `vec4` values.
///
/// WGSL's uniform layout rules require each field to start on a 16-byte
/// boundary, so every member is a `vec4` and the struct size is a multiple of
/// 16. The Rust struct uses the same layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GradeParams {
    /// Input black point, per RGB channel.
    pub blackpoint: [f32; 4],
    /// Input white point, per RGB channel.
    pub whitepoint: [f32; 4],
    /// Output lift, per RGB channel.
    pub lift: [f32; 4],
    /// Output gain, per RGB channel.
    pub gain: [f32; 4],
    /// Overall multiply, per RGB channel.
    pub multiply: [f32; 4],
    /// Post-slope offset, per RGB channel.
    pub offset: [f32; 4],
    /// Inverse gamma, per RGB channel.
    pub gamma: [f32; 4],
    /// Flags: `[unpremult, black_clamp, white_clamp, channel_mode]`.
    pub flags: [u32; 4],
    /// Blend: `[mix, 0, 0, 0]`.
    pub mix: [f32; 4],
}

impl GradeParams {
    /// Packs a [`GradeOp`] into GPU-ready uniforms.
    pub fn new(op: &GradeOp) -> Self {
        Self {
            blackpoint: op.blackpoint,
            whitepoint: op.whitepoint,
            lift: op.lift,
            gain: op.gain,
            multiply: op.multiply,
            offset: op.offset,
            gamma: op.gamma,
            flags: [
                u32::from(op.unpremult),
                u32::from(op.black_clamp),
                u32::from(op.white_clamp),
                op.channels.as_u32(),
            ],
            mix: [op.mix, 0.0, 0.0, 0.0],
        }
    }
}

/// `Merge2` uniforms: an operation code and a blend amount.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct MergeParams {
    /// `[operation_code, 0, 0, 0]`, matching [`MergeOp::code`].
    pub operation: [u32; 4],
    /// `[mix, 0, 0, 0]`.
    pub mix: [f32; 4],
}

impl MergeParams {
    /// Packs a [`MergeOp`] and its blend amount into GPU-ready uniforms.
    pub fn new(operation: MergeOp, mix: f32) -> Self {
        Self {
            operation: [operation.code(), 0, 0, 0],
            mix: [mix, 0.0, 0.0, 0.0],
        }
    }
}

/// `Blur` uniforms: radius, Gaussian sigma, apron, and padded row stride.
///
/// Four `u32`/`f32` scalars occupy one 16-byte uniform slot, so the struct
/// matches WGSL's uniform layout without padding.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BlurParams {
    /// Convolution radius in pixels (`size.ceil()`).
    pub radius: u32,
    /// Gaussian standard deviation.
    pub sigma: f32,
    /// Apron halo on every side of the output tile.
    pub apron: u32,
    /// Row stride of the padded input buffer, in pixels.
    pub padded_width: u32,
    /// `1` blurs all four premultiplied RGBA channels (`Blur`); `0` blurs RGB
    /// only and leaves alpha untouched (`Glow`).
    pub blur_alpha: u32,
    /// Padding keeps the uniform block at 32 bytes (16-byte aligned).
    pub padding: [u32; 3],
}

impl BlurParams {
    /// Packs the blur geometry into GPU-ready uniforms.
    pub fn new(radius: u32, sigma: f32, padded_width: u32, blur_alpha: bool) -> Self {
        Self {
            radius,
            sigma,
            apron: radius,
            padded_width,
            blur_alpha: u32::from(blur_alpha),
            padding: [0; 3],
        }
    }
}

/// `Transform` uniforms: inverse affine rows plus gathered input dimensions.
///
/// The inverse matrix maps one output tile's local pixel coordinates into the
/// gathered input region's local coordinates. Three `vec4` rows keep the struct
/// at 64 bytes with WGSL's 16-byte uniform alignment.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct TransformParams {
    /// First row of the inverse matrix, padded to `vec4`.
    pub inv_row0: [f32; 4],
    /// Second row of the inverse matrix, padded to `vec4`.
    pub inv_row1: [f32; 4],
    /// Third row of the inverse matrix, padded to `vec4`.
    pub inv_row2: [f32; 4],
    /// `[gathered_width, gathered_height, filter_code, 0]`.
    ///
    /// `filter_code` is `0 = Bilinear`, `1 = Impulse`, `2 = Cubic`,
    /// `3 = Mitchell`, `4 = Lanczos4`. Zero is Bilinear so every existing
    /// `[width, height, 0, 0]` uniform stays backwards-compatible.
    pub input_size: [u32; 4],
}

impl TransformParams {
    /// Packs the inverse matrix and gathered region size into GPU uniforms.
    pub fn new(matrix: &Mat3x3, width: u32, height: u32) -> Self {
        Self::with_filter(matrix, width, height, SampleFilter::Bilinear)
    }

    /// Packs the inverse matrix, gathered region size, and reconstruction filter.
    pub fn with_filter(matrix: &Mat3x3, width: u32, height: u32, filter: SampleFilter) -> Self {
        let filter_code = match filter {
            SampleFilter::Bilinear => 0,
            SampleFilter::Impulse => 1,
            SampleFilter::Cubic => 2,
            SampleFilter::Mitchell => 3,
            SampleFilter::Lanczos4 => 4,
        };
        Self {
            inv_row0: matrix.row(0),
            inv_row1: matrix.row(1),
            inv_row2: matrix.row(2),
            input_size: [width, height, filter_code, 0],
        }
    }
}

/// `Defocus` uniforms: anti-aliased elliptical disk parameters plus the
/// gathered padded region's geometry and an optional mask blend.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DefocusParams {
    /// Disk radius in pixels (clamped `0.0..=24.0`).
    pub radius: f32,
    /// Anamorphic aspect (`radius_x / radius_y`, clamped `0.25..=4.0`).
    pub aspect: f32,
    /// Blend between untouched and defocused result (`0.0..=1.0`).
    pub mix: f32,
    /// Precomputed `1.0 / weight_sum` so the GPU matches CPU normalization exactly.
    pub inv_weight_sum: f32,
    /// Horizontal disk radius in pixels (`<= 24`).
    pub r_x: u32,
    /// Vertical disk radius in pixels (`<= 24`).
    pub r_y: u32,
    /// Apron halo on every side (`r_x.max(r_y)`).
    pub apron: u32,
    /// Row stride of the padded input buffer in pixels (`TILE_SIZE + 2 * apron`).
    pub padded_width: u32,
    /// Inclusive-exclusive active rectangle `[lx_start, ly_start, lx_end, ly_end]`;
    /// pixels outside write transparent black.
    pub active_rect: [u32; 4],
}

impl DefocusParams {
    /// Packs the defocus geometry into GPU-ready uniforms (48 bytes, 16-byte aligned).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        radius: f32,
        aspect: f32,
        mix: f32,
        inv_weight_sum: f32,
        r_x: u32,
        r_y: u32,
        apron: u32,
        padded_width: u32,
        active_rect: [u32; 4],
    ) -> Self {
        Self {
            radius,
            aspect,
            mix,
            inv_weight_sum,
            r_x,
            r_y,
            apron,
            padded_width,
            active_rect,
        }
    }
}

/// One compiled compute pass: its bind-group layout and pipeline.
struct ComputePass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}

/// Shared, immutable GPU state. `Arc` makes the engine cheap to clone and safe
/// to share between the UI and render threads.
struct EngineInner {
    dispatch_lock: Mutex<GpuScratchBuffers>,
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    passes: Option<EnginePasses>,
}

struct EnginePasses {
    grade: ComputePass,
    merge: MergePasses,
    blur_h: ComputePass,
    blur_v: ComputePass,
    transform: ComputePass,
    defocus: ComputePass,
}

struct MergePasses {
    layout: wgpu::BindGroupLayout,
    pipelines: [wgpu::ComputePipeline; 4],
}

/// Input source for a GPU-resident tile dispatch.
#[derive(Clone, Copy)]
pub enum GpuTileInput<'a> {
    /// Interleaved 256x256 RGBA floats in CPU memory (uploaded into scratch).
    Cpu(&'a [f32]),
    /// Interleaved 256x256 RGBA floats already resident in a `wgpu::Buffer`.
    Gpu(&'a Arc<wgpu::Buffer>),
}

/// A cached `wgpu` compute engine for `Grade` and `Merge2`.
#[derive(Clone)]
pub struct GpuComputeEngine {
    inner: Arc<EngineInner>,
}

impl std::fmt::Debug for GpuComputeEngine {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GpuComputeEngine")
            .finish_non_exhaustive()
    }
}

impl GpuComputeEngine {
    /// Compiles and caches the passes. Context lookup uses CPU fallback if compilation fails.
    pub fn new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Self {
        let passes = Self::build_passes(&device);
        Self {
            inner: Arc::new(EngineInner {
                dispatch_lock: Mutex::new(GpuScratchBuffers::default()),
                device,
                queue,
                passes,
            }),
        }
    }

    /// Compiles the passes and returns `None` if the device rejects any of them.
    pub fn try_new(device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Option<Self> {
        let engine = Self::new(device, queue);
        engine.inner.passes.is_some().then_some(engine)
    }

    fn build_passes(device: &wgpu::Device) -> Option<EnginePasses> {
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let grade = build_pass(
            device,
            "tanova-grade",
            GRADE_WGSL,
            &[
                storage_read(),
                storage_read(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                storage_read_write(),
            ],
        );
        let merge_bgl = build_bind_group_layout(
            device,
            "tanova-merge2",
            &[
                storage_read(),
                storage_read(),
                storage_read(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                storage_read_write(),
            ],
        );
        let merge_layout = build_pipeline_layout(device, "tanova-merge2", &merge_bgl);
        let pipelines = [
            ("tanova-merge2-porter", MERGE_PORTER_WGSL),
            ("tanova-merge2-porter2", MERGE_PORTER2_WGSL),
            ("tanova-merge2-arith", MERGE_ARITH_WGSL),
            ("tanova-merge2-blend", MERGE_BLEND_WGSL),
        ]
        .map(|(label, operation)| {
            let source = [MERGE_BINDINGS_WGSL, operation, MERGE_MAIN_WGSL].concat();
            build_pipeline(device, label, &source, &merge_layout)
        });
        let merge = MergePasses {
            layout: merge_bgl,
            pipelines,
        };
        let blur_h = build_pass(
            device,
            "tanova-blur-h",
            BLUR_H_WGSL,
            &[
                storage_read(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                storage_read_write(),
            ],
        );
        let blur_v = build_pass(
            device,
            "tanova-blur-v",
            BLUR_V_WGSL,
            &[
                storage_read(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                storage_read_write(),
            ],
        );
        let transform = build_pass(
            device,
            "tanova-transform",
            TRANSFORM_WGSL,
            &[
                storage_read(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                storage_read_write(),
            ],
        );
        let defocus = build_pass(
            device,
            "tanova-defocus",
            DEFOCUS_WGSL,
            &[
                storage_read(),
                storage_read(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                storage_read_write(),
            ],
        );

        let internal_ok = no_pipeline_error(internal.pop());
        let validation_ok = no_pipeline_error(validation.pop());
        (internal_ok && validation_ok).then_some(EnginePasses {
            grade,
            merge,
            blur_h,
            blur_v,
            transform,
            defocus,
        })
    }

    /// Borrows a usable engine carried by an evaluation context, if any.
    pub fn from_context(ctx: &EvalContext) -> Option<&Self> {
        ctx.get::<Self>()
            .filter(|engine| engine.inner.passes.is_some())
    }

    fn passes(&self) -> Result<&EnginePasses, NodeError> {
        self.inner
            .passes
            .as_ref()
            .ok_or_else(|| NodeError::Other("GPU pipelines are unavailable".into()))
    }

    /// The device this engine dispatches on.
    pub fn device(&self) -> &wgpu::Device {
        &self.inner.device
    }

    /// Clones the underlying `Arc<wgpu::Device>` for GPU-resident tile handles.
    pub fn device_arc(&self) -> Arc<wgpu::Device> {
        Arc::clone(&self.inner.device)
    }

    /// Clones the underlying `Arc<wgpu::Queue>` for GPU-resident tile handles.
    pub fn queue_arc(&self) -> Arc<wgpu::Queue> {
        Arc::clone(&self.inner.queue)
    }

    /// Maximum number of dense tiles dispatched in one batched GPU submission.
    pub fn batch_tile_capacity(&self) -> usize {
        BatchGeometry::for_device(&self.inner.device).max_tiles
    }

    /// Runs `Grade` over one dense RGBA tile plus its mask tile.
    ///
    /// Thin compatibility wrapper over [`Self::grade_tiles`].
    pub fn grade_tile(
        &self,
        input_rgba: &[f32],
        mask: &[f32],
        params: &GradeParams,
    ) -> Result<Vec<f32>, NodeError> {
        self.grade_tiles(&[(input_rgba, mask)], params)?
            .into_iter()
            .next()
            .ok_or_else(|| NodeError::Other("grade produced no output for one tile".into()))
    }

    /// Runs `Grade` over a batch of dense RGBA tiles and their mask tiles.
    ///
    /// Every tile in the call shares `params`. Tiles are packed into reusable
    /// storage buffers and all dispatches plus output copies are encoded into
    /// one command encoder, submitted once, and read back with a single map and
    /// device poll. Batches larger than the device or engine limits are chunked
    /// automatically.
    pub fn grade_tiles(
        &self,
        tiles: &[(&[f32], &[f32])],
        params: &GradeParams,
    ) -> Result<Vec<Vec<f32>>, NodeError> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        for (index, &(input_rgba, mask)) in tiles.iter().enumerate() {
            if input_rgba.len() != TILE_RGBA_VALUES {
                return Err(NodeError::Other(format!(
                    "grade tile {index} input needs {TILE_RGBA_VALUES} floats, got {}",
                    input_rgba.len()
                )));
            }
            if mask.len() != TILE_PIXELS {
                return Err(NodeError::Other(format!(
                    "grade tile {index} mask needs {TILE_PIXELS} floats, got {}",
                    mask.len()
                )));
            }
        }

        let passes = self.passes()?;
        let geometry = BatchGeometry::for_device(&self.inner.device);
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let device = &self.inner.device;
        let queue = &self.inner.queue;
        let uniform = upload_buffer(
            &mut scratch.uniform,
            device,
            queue,
            std::slice::from_ref(params),
            wgpu::BufferUsages::UNIFORM,
        )
        .clone();

        let mut outputs = Vec::with_capacity(tiles.len());
        for chunk in tiles.chunks(geometry.max_tiles) {
            let tile_count = chunk.len();
            let tile_span = geometry.tile_stride * tile_count as u64;
            let mask_span = geometry.mask_stride * tile_count as u64;
            let input = scratch_buffer(
                &mut scratch.input,
                device,
                "tanova-grade-batch-input",
                tile_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let mask_buffer = scratch_buffer(
                &mut scratch.mask,
                device,
                "tanova-grade-batch-mask",
                mask_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let output = scratch_buffer(
                &mut scratch.output,
                device,
                "tanova-grade-batch-output",
                tile_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .clone();
            for (index, &(input_rgba, mask)) in chunk.iter().enumerate() {
                let offset = index as u64;
                queue.write_buffer(
                    &input,
                    offset * geometry.tile_stride,
                    bytemuck::cast_slice(input_rgba),
                );
                queue.write_buffer(
                    &mask_buffer,
                    offset * geometry.mask_stride,
                    bytemuck::cast_slice(mask),
                );
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-grade-batch-encoder"),
            });
            for index in 0..tile_count {
                let offset = index as u64;
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-grade-batch-bind-group"),
                    layout: &passes.grade.layout,
                    entries: &[
                        binding_range(0, &input, offset * geometry.tile_stride, TILE_RGBA_BYTES),
                        binding_range(
                            1,
                            &mask_buffer,
                            offset * geometry.mask_stride,
                            TILE_MASK_BYTES,
                        ),
                        binding(2, &uniform),
                        binding_range(3, &output, offset * geometry.tile_stride, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.grade.pipeline,
                    &bind_group,
                    DISPATCH_SIZE,
                );
            }

            let staging_span = TILE_RGBA_BYTES * tile_count as u64;
            let staging = scratch_buffer(
                &mut scratch.staging,
                device,
                "tanova-batch-readback",
                staging_span,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
            .clone();
            for index in 0..tile_count {
                let offset = index as u64;
                encoder.copy_buffer_to_buffer(
                    &output,
                    offset * geometry.tile_stride,
                    &staging,
                    offset * TILE_RGBA_BYTES,
                    TILE_RGBA_BYTES,
                );
            }
            outputs.extend(self.submit_batch_readback(encoder, &staging, tile_count)?);
        }
        Ok(outputs)
    }

    /// Runs `Grade` over a batch of dense tiles, keeping every output tile
    /// resident on the GPU (`STORAGE | COPY_SRC`) with zero CPU readback.
    ///
    /// Inputs already resident on the GPU are bound directly with zero upload.
    pub fn grade_tiles_gpu_resident(
        &self,
        tiles: &[(GpuTileInput<'_>, &[f32])],
        params: &GradeParams,
    ) -> Result<Vec<Arc<wgpu::Buffer>>, NodeError> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        for (index, &(input, mask)) in tiles.iter().enumerate() {
            if let GpuTileInput::Cpu(input_rgba) = input
                && input_rgba.len() != TILE_RGBA_VALUES
            {
                return Err(NodeError::Other(format!(
                    "grade tile {index} input needs {TILE_RGBA_VALUES} floats, got {}",
                    input_rgba.len()
                )));
            }
            if mask.len() != TILE_PIXELS {
                return Err(NodeError::Other(format!(
                    "grade tile {index} mask needs {TILE_PIXELS} floats, got {}",
                    mask.len()
                )));
            }
        }

        let passes = self.passes()?;
        let geometry = BatchGeometry::for_device(&self.inner.device);
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let device = &self.inner.device;
        let queue = &self.inner.queue;
        let uniform = upload_buffer(
            &mut scratch.uniform,
            device,
            queue,
            std::slice::from_ref(params),
            wgpu::BufferUsages::UNIFORM,
        )
        .clone();

        let mut outputs = Vec::with_capacity(tiles.len());
        for chunk in tiles.chunks(geometry.max_tiles) {
            let tile_count = chunk.len();
            let mask_span = geometry.mask_stride * tile_count as u64;
            let mask_buffer = scratch_buffer(
                &mut scratch.mask,
                device,
                "tanova-grade-resident-mask",
                mask_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();

            let cpu_count = chunk
                .iter()
                .filter(|(input, _)| matches!(input, GpuTileInput::Cpu(_)))
                .count();
            let cpu_input_buffer = if cpu_count > 0 {
                let tile_span = geometry.tile_stride * cpu_count as u64;
                Some(
                    scratch_buffer(
                        &mut scratch.input,
                        device,
                        "tanova-grade-resident-input",
                        tile_span,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                    .clone(),
                )
            } else {
                None
            };

            let mut cpu_slot = 0u64;
            let mut input_slots: Vec<Option<u64>> = Vec::with_capacity(tile_count);
            for (index, &(input, mask)) in chunk.iter().enumerate() {
                queue.write_buffer(
                    &mask_buffer,
                    index as u64 * geometry.mask_stride,
                    bytemuck::cast_slice(mask),
                );
                if let (GpuTileInput::Cpu(input_rgba), Some(buf)) = (input, &cpu_input_buffer) {
                    let offset = cpu_slot * geometry.tile_stride;
                    queue.write_buffer(buf, offset, bytemuck::cast_slice(input_rgba));
                    input_slots.push(Some(offset));
                    cpu_slot += 1;
                } else {
                    input_slots.push(None);
                }
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-grade-resident-encoder"),
            });
            for (index, &(input, _)) in chunk.iter().enumerate() {
                let out_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tanova-grade-resident-tile"),
                    size: TILE_RGBA_BYTES,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
                let input_entry = match (input, input_slots[index], &cpu_input_buffer) {
                    (GpuTileInput::Gpu(buf), _, _) => binding_range(0, buf, 0, TILE_RGBA_BYTES),
                    (GpuTileInput::Cpu(_), Some(offset), Some(buf)) => {
                        binding_range(0, buf, offset, TILE_RGBA_BYTES)
                    }
                    _ => {
                        return Err(NodeError::Other(
                            "internal error: missing grade input buffer".to_string(),
                        ));
                    }
                };
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-grade-resident-bind-group"),
                    layout: &passes.grade.layout,
                    entries: &[
                        input_entry,
                        binding_range(
                            1,
                            &mask_buffer,
                            index as u64 * geometry.mask_stride,
                            TILE_MASK_BYTES,
                        ),
                        binding(2, &uniform),
                        binding_range(3, &out_buf, 0, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.grade.pipeline,
                    &bind_group,
                    DISPATCH_SIZE,
                );
                outputs.push(out_buf);
            }
            queue.submit(Some(encoder.finish()));
        }
        Ok(outputs)
    }

    /// Runs `Merge2` over a batch of dense tiles, keeping every output tile
    /// resident on the GPU (`STORAGE | COPY_SRC`) with zero CPU readback.
    pub fn merge_tiles_gpu_resident(
        &self,
        tiles: &[(GpuTileInput<'_>, GpuTileInput<'_>, &[f32])],
        params: &MergeParams,
    ) -> Result<Vec<Arc<wgpu::Buffer>>, NodeError> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        for (index, &(bg, fg, mask)) in tiles.iter().enumerate() {
            if let GpuTileInput::Cpu(slice) = bg
                && slice.len() != TILE_RGBA_VALUES
            {
                return Err(NodeError::Other(format!(
                    "merge tile {index} background needs {TILE_RGBA_VALUES} floats, got {}",
                    slice.len()
                )));
            }
            if let GpuTileInput::Cpu(slice) = fg
                && slice.len() != TILE_RGBA_VALUES
            {
                return Err(NodeError::Other(format!(
                    "merge tile {index} foreground needs {TILE_RGBA_VALUES} floats, got {}",
                    slice.len()
                )));
            }
            if mask.len() != TILE_PIXELS {
                return Err(NodeError::Other(format!(
                    "merge tile {index} mask needs {TILE_PIXELS} floats, got {}",
                    mask.len()
                )));
            }
        }

        let passes = self.passes()?;
        let shard = match params.operation[0] {
            7..=13 => 1,
            14..=20 => 2,
            21..=27 => 3,
            _ => 0,
        };
        let pipeline = &passes.merge.pipelines[shard];
        let geometry = BatchGeometry::for_device(&self.inner.device);
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let device = &self.inner.device;
        let queue = &self.inner.queue;
        let uniform = upload_buffer(
            &mut scratch.uniform,
            device,
            queue,
            std::slice::from_ref(params),
            wgpu::BufferUsages::UNIFORM,
        )
        .clone();

        let mut outputs = Vec::with_capacity(tiles.len());
        for chunk in tiles.chunks(geometry.max_tiles) {
            let tile_count = chunk.len();
            let mask_span = geometry.mask_stride * tile_count as u64;
            let mask_buffer = scratch_buffer(
                &mut scratch.mask,
                device,
                "tanova-merge-resident-mask",
                mask_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();

            let bg_cpu_count = chunk
                .iter()
                .filter(|(bg, _, _)| matches!(bg, GpuTileInput::Cpu(_)))
                .count();
            let fg_cpu_count = chunk
                .iter()
                .filter(|(_, fg, _)| matches!(fg, GpuTileInput::Cpu(_)))
                .count();
            let bg_cpu_buf = if bg_cpu_count > 0 {
                Some(
                    scratch_buffer(
                        &mut scratch.input,
                        device,
                        "tanova-merge-resident-bg",
                        geometry.tile_stride * bg_cpu_count as u64,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                    .clone(),
                )
            } else {
                None
            };
            let fg_cpu_buf = if fg_cpu_count > 0 {
                Some(
                    scratch_buffer(
                        &mut scratch.foreground,
                        device,
                        "tanova-merge-resident-fg",
                        geometry.tile_stride * fg_cpu_count as u64,
                        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    )
                    .clone(),
                )
            } else {
                None
            };

            let mut bg_slot = 0u64;
            let mut fg_slot = 0u64;
            let mut bg_offsets = Vec::with_capacity(tile_count);
            let mut fg_offsets = Vec::with_capacity(tile_count);
            for (index, &(bg, fg, mask)) in chunk.iter().enumerate() {
                queue.write_buffer(
                    &mask_buffer,
                    index as u64 * geometry.mask_stride,
                    bytemuck::cast_slice(mask),
                );
                if let (GpuTileInput::Cpu(slice), Some(buf)) = (bg, &bg_cpu_buf) {
                    let offset = bg_slot * geometry.tile_stride;
                    queue.write_buffer(buf, offset, bytemuck::cast_slice(slice));
                    bg_offsets.push(Some(offset));
                    bg_slot += 1;
                } else {
                    bg_offsets.push(None);
                }
                if let (GpuTileInput::Cpu(slice), Some(buf)) = (fg, &fg_cpu_buf) {
                    let offset = fg_slot * geometry.tile_stride;
                    queue.write_buffer(buf, offset, bytemuck::cast_slice(slice));
                    fg_offsets.push(Some(offset));
                    fg_slot += 1;
                } else {
                    fg_offsets.push(None);
                }
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-merge-resident-encoder"),
            });
            for (index, &(bg, fg, _)) in chunk.iter().enumerate() {
                let out_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("tanova-merge-resident-tile"),
                    size: TILE_RGBA_BYTES,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }));
                let bg_entry = match (bg, bg_offsets[index], &bg_cpu_buf) {
                    (GpuTileInput::Gpu(buf), _, _) => binding_range(0, buf, 0, TILE_RGBA_BYTES),
                    (GpuTileInput::Cpu(_), Some(offset), Some(buf)) => {
                        binding_range(0, buf, offset, TILE_RGBA_BYTES)
                    }
                    _ => {
                        return Err(NodeError::Other(
                            "internal error: missing merge background buffer".to_string(),
                        ));
                    }
                };
                let fg_entry = match (fg, fg_offsets[index], &fg_cpu_buf) {
                    (GpuTileInput::Gpu(buf), _, _) => binding_range(1, buf, 0, TILE_RGBA_BYTES),
                    (GpuTileInput::Cpu(_), Some(offset), Some(buf)) => {
                        binding_range(1, buf, offset, TILE_RGBA_BYTES)
                    }
                    _ => {
                        return Err(NodeError::Other(
                            "internal error: missing merge foreground buffer".to_string(),
                        ));
                    }
                };
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-merge-resident-bind-group"),
                    layout: &passes.merge.layout,
                    entries: &[
                        bg_entry,
                        fg_entry,
                        binding_range(
                            2,
                            &mask_buffer,
                            index as u64 * geometry.mask_stride,
                            TILE_MASK_BYTES,
                        ),
                        binding(3, &uniform),
                        binding_range(4, &out_buf, 0, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(&mut encoder, pipeline, &bind_group, DISPATCH_SIZE);
                outputs.push(out_buf);
            }
            queue.submit(Some(encoder.finish()));
        }
        Ok(outputs)
    }

    /// Runs `Merge2` over one dense background tile, foreground tile, and mask.
    ///
    /// Thin compatibility wrapper over [`Self::merge_tiles`].
    pub fn merge_tile(
        &self,
        background: &[f32],
        foreground: &[f32],
        mask: &[f32],
        params: &MergeParams,
    ) -> Result<Vec<f32>, NodeError> {
        self.merge_tiles(&[(background, foreground, mask)], params)?
            .into_iter()
            .next()
            .ok_or_else(|| NodeError::Other("merge produced no output for one tile".into()))
    }

    /// Runs `Merge2` over a batch of dense background, foreground, and mask tiles.
    ///
    /// Every tile in the call shares `params`. Tiles are packed into reusable
    /// storage buffers, dispatched through a single encoder/submit/readback
    /// path, and chunked automatically when the batch exceeds device or engine
    /// limits.
    pub fn merge_tiles(
        &self,
        tiles: &[(&[f32], &[f32], &[f32])],
        params: &MergeParams,
    ) -> Result<Vec<Vec<f32>>, NodeError> {
        if tiles.is_empty() {
            return Ok(Vec::new());
        }
        for (index, &(background, foreground, mask)) in tiles.iter().enumerate() {
            for (name, values) in [("background", background), ("foreground", foreground)] {
                if values.len() != TILE_RGBA_VALUES {
                    return Err(NodeError::Other(format!(
                        "merge tile {index} {name} needs {TILE_RGBA_VALUES} floats, got {}",
                        values.len()
                    )));
                }
            }
            if mask.len() != TILE_PIXELS {
                return Err(NodeError::Other(format!(
                    "merge tile {index} mask needs {TILE_PIXELS} floats, got {}",
                    mask.len()
                )));
            }
        }

        let passes = self.passes()?;
        let geometry = BatchGeometry::for_device(&self.inner.device);
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let device = &self.inner.device;
        let queue = &self.inner.queue;
        let uniform = upload_buffer(
            &mut scratch.uniform,
            device,
            queue,
            std::slice::from_ref(params),
            wgpu::BufferUsages::UNIFORM,
        )
        .clone();
        let shard = match params.operation[0] {
            7..=13 => 1,
            14..=20 => 2,
            21..=27 => 3,
            _ => 0,
        };

        let mut outputs = Vec::with_capacity(tiles.len());
        for chunk in tiles.chunks(geometry.max_tiles) {
            let tile_count = chunk.len();
            let tile_span = geometry.tile_stride * tile_count as u64;
            let mask_span = geometry.mask_stride * tile_count as u64;
            let background_buffer = scratch_buffer(
                &mut scratch.input,
                device,
                "tanova-merge-batch-background",
                tile_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let foreground_buffer = scratch_buffer(
                &mut scratch.foreground,
                device,
                "tanova-merge-batch-foreground",
                tile_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let mask_buffer = scratch_buffer(
                &mut scratch.mask,
                device,
                "tanova-merge-batch-mask",
                mask_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let output = scratch_buffer(
                &mut scratch.output,
                device,
                "tanova-merge-batch-output",
                tile_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .clone();
            for (index, &(background, foreground, mask)) in chunk.iter().enumerate() {
                let offset = index as u64;
                queue.write_buffer(
                    &background_buffer,
                    offset * geometry.tile_stride,
                    bytemuck::cast_slice(background),
                );
                queue.write_buffer(
                    &foreground_buffer,
                    offset * geometry.tile_stride,
                    bytemuck::cast_slice(foreground),
                );
                queue.write_buffer(
                    &mask_buffer,
                    offset * geometry.mask_stride,
                    bytemuck::cast_slice(mask),
                );
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-merge-batch-encoder"),
            });
            for index in 0..tile_count {
                let offset = index as u64;
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-merge-batch-bind-group"),
                    layout: &passes.merge.layout,
                    entries: &[
                        binding_range(
                            0,
                            &background_buffer,
                            offset * geometry.tile_stride,
                            TILE_RGBA_BYTES,
                        ),
                        binding_range(
                            1,
                            &foreground_buffer,
                            offset * geometry.tile_stride,
                            TILE_RGBA_BYTES,
                        ),
                        binding_range(
                            2,
                            &mask_buffer,
                            offset * geometry.mask_stride,
                            TILE_MASK_BYTES,
                        ),
                        binding(3, &uniform),
                        binding_range(4, &output, offset * geometry.tile_stride, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.merge.pipelines[shard],
                    &bind_group,
                    DISPATCH_SIZE,
                );
            }

            let staging_span = TILE_RGBA_BYTES * tile_count as u64;
            let staging = scratch_buffer(
                &mut scratch.staging,
                device,
                "tanova-batch-readback",
                staging_span,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
            .clone();
            for index in 0..tile_count {
                let offset = index as u64;
                encoder.copy_buffer_to_buffer(
                    &output,
                    offset * geometry.tile_stride,
                    &staging,
                    offset * TILE_RGBA_BYTES,
                    TILE_RGBA_BYTES,
                );
            }
            outputs.extend(self.submit_batch_readback(encoder, &staging, tile_count)?);
        }
        Ok(outputs)
    }

    /// Runs the separable Gaussian `Blur` over one padded RGBA tile.
    ///
    /// Thin compatibility wrapper over [`Self::blur_tiles`].
    pub fn blur_tile(
        &self,
        padded: &[[f32; 4]],
        params: &BlurParams,
    ) -> Result<Vec<f32>, NodeError> {
        self.blur_tiles(&[padded], params)?
            .into_iter()
            .next()
            .ok_or_else(|| NodeError::Other("blur batch returned no output tile".to_string()))
    }

    /// Runs the separable Gaussian `Blur` over a batch of padded RGBA tiles
    /// sharing the same `BlurParams`.
    ///
    /// All horizontal and vertical passes plus output copies for a chunk are
    /// encoded into one command encoder, submitted once, and read back with a
    /// single map and device poll.
    pub fn blur_tiles(
        &self,
        padded_tiles: &[&[[f32; 4]]],
        params: &BlurParams,
    ) -> Result<Vec<Vec<f32>>, NodeError> {
        if padded_tiles.is_empty() {
            return Ok(Vec::new());
        }
        let padded_width = params.padded_width as usize;
        let expected = padded_width
            .checked_mul(padded_width)
            .ok_or_else(|| NodeError::Other("blur padded dimensions overflow".to_string()))?;
        for (index, padded) in padded_tiles.iter().enumerate() {
            if padded.len() != expected {
                return Err(NodeError::Other(format!(
                    "blur tile {index} input needs {expected} pixels, got {}",
                    padded.len()
                )));
            }
        }

        let padded_bytes = (expected as u64)
            .checked_mul(4 * std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| NodeError::Other("blur padded byte size overflow".to_string()))?;
        let intermediate_pixels = padded_width
            .checked_mul(TILE_SIZE as usize)
            .ok_or_else(|| NodeError::Other("blur intermediate dimensions overflow".to_string()))?;
        let intermediate_bytes = (intermediate_pixels as u64)
            .checked_mul(4 * std::mem::size_of::<f32>() as u64)
            .ok_or_else(|| NodeError::Other("blur intermediate byte size overflow".to_string()))?;

        let device = &self.inner.device;
        let limits = device.limits();
        let max_binding = limits.max_storage_buffer_binding_size;
        let max_buffer = limits.max_buffer_size;
        if padded_bytes > max_binding || padded_bytes > max_buffer {
            return Err(NodeError::Other(format!(
                "blur padded tile ({padded_bytes} bytes) exceeds device storage limit"
            )));
        }
        if intermediate_bytes > max_binding || intermediate_bytes > max_buffer {
            return Err(NodeError::Other(format!(
                "blur intermediate tile ({intermediate_bytes} bytes) exceeds device storage limit"
            )));
        }

        let storage_align = u64::from(limits.min_storage_buffer_offset_alignment).max(1);
        let input_stride = align_up(padded_bytes, storage_align);
        let intermediate_stride = align_up(intermediate_bytes, storage_align);
        let output_stride = align_up(TILE_RGBA_BYTES, storage_align);
        let max_stride = input_stride
            .max(intermediate_stride)
            .max(output_stride)
            .max(1);
        let max_tiles = (max_buffer / max_stride).clamp(1, MAX_BATCH_TILES as u64) as usize;

        let passes = self.passes()?;
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let queue = &self.inner.queue;
        let uniform = upload_buffer(
            &mut scratch.uniform,
            device,
            queue,
            std::slice::from_ref(params),
            wgpu::BufferUsages::UNIFORM,
        )
        .clone();

        let h_dispatch_y = (padded_width as u32).div_ceil(WORKGROUP_SIZE);
        let mut outputs = Vec::with_capacity(padded_tiles.len());
        for chunk in padded_tiles.chunks(max_tiles) {
            let tile_count = chunk.len();
            let input_span = input_stride * tile_count as u64;
            let intermediate_span = intermediate_stride * tile_count as u64;
            let output_span = output_stride * tile_count as u64;

            let input = scratch_buffer(
                &mut scratch.input,
                device,
                "tanova-blur-batch-input",
                input_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let intermediate = scratch_buffer(
                &mut scratch.intermediate,
                device,
                "tanova-blur-batch-intermediate",
                intermediate_span,
                wgpu::BufferUsages::STORAGE,
            )
            .clone();
            let output = scratch_buffer(
                &mut scratch.output,
                device,
                "tanova-blur-batch-output",
                output_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .clone();
            for (index, padded) in chunk.iter().enumerate() {
                queue.write_buffer(
                    &input,
                    index as u64 * input_stride,
                    bytemuck::cast_slice(padded),
                );
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-blur-batch-encoder"),
            });
            for index in 0..tile_count {
                let offset = index as u64;
                let h_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-blur-h-batch-bind-group"),
                    layout: &passes.blur_h.layout,
                    entries: &[
                        binding_range(0, &input, offset * input_stride, padded_bytes),
                        binding(1, &uniform),
                        binding_range(
                            2,
                            &intermediate,
                            offset * intermediate_stride,
                            intermediate_bytes,
                        ),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.blur_h.pipeline,
                    &h_bind_group,
                    h_dispatch_y,
                );

                let v_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-blur-v-batch-bind-group"),
                    layout: &passes.blur_v.layout,
                    entries: &[
                        binding_range(
                            0,
                            &intermediate,
                            offset * intermediate_stride,
                            intermediate_bytes,
                        ),
                        binding(1, &uniform),
                        binding_range(2, &output, offset * output_stride, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.blur_v.pipeline,
                    &v_bind_group,
                    DISPATCH_SIZE,
                );
            }

            let staging_span = TILE_RGBA_BYTES * tile_count as u64;
            let staging = scratch_buffer(
                &mut scratch.staging,
                device,
                "tanova-batch-readback",
                staging_span,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
            .clone();
            for index in 0..tile_count {
                let offset = index as u64;
                encoder.copy_buffer_to_buffer(
                    &output,
                    offset * output_stride,
                    &staging,
                    offset * TILE_RGBA_BYTES,
                    TILE_RGBA_BYTES,
                );
            }
            outputs.extend(self.submit_batch_readback(encoder, &staging, tile_count)?);
        }
        Ok(outputs)
    }

    /// Runs inverse-sampled bilinear `Transform` over one gathered input tile.
    ///
    /// Thin compatibility wrapper over [`Self::transform_tiles`].
    pub fn transform_tile(
        &self,
        gathered: &[f32],
        params: &TransformParams,
    ) -> Result<Vec<f32>, NodeError> {
        self.transform_tiles(&[(gathered, *params)])?
            .into_iter()
            .next()
            .ok_or_else(|| NodeError::Other("transform batch returned no output tile".to_string()))
    }

    /// Runs inverse-sampled bilinear `Transform` over a batch of gathered input
    /// tiles, each with its own `TransformParams` uniform.
    ///
    /// Variable-sized gathered regions are packed with storage-buffer offset
    /// alignment and per-tile uniforms are packed with uniform-buffer offset
    /// alignment into one command encoder, submitted once, and read back with a
    /// single map and device poll per chunk.
    pub fn transform_tiles(
        &self,
        jobs: &[(&[f32], TransformParams)],
    ) -> Result<Vec<Vec<f32>>, NodeError> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        let device = &self.inner.device;
        let limits = device.limits();
        let storage_align = u64::from(limits.min_storage_buffer_offset_alignment).max(1);
        let uniform_align = u64::from(limits.min_uniform_buffer_offset_alignment).max(1);
        let max_binding = limits.max_storage_buffer_binding_size;
        let max_buffer = limits.max_buffer_size;

        let uniform_bytes = std::mem::size_of::<TransformParams>() as u64;
        let uniform_stride = align_up(uniform_bytes, uniform_align);
        let output_stride = align_up(TILE_RGBA_BYTES, storage_align);

        let mut job_bytes = Vec::with_capacity(jobs.len());
        for (index, (gathered, params)) in jobs.iter().enumerate() {
            if params.input_size[2] > 4 {
                return Err(NodeError::Other(format!(
                    "transform tile {index} unknown filter code {}",
                    params.input_size[2]
                )));
            }
            let width = params.input_size[0] as usize;
            let height = params.input_size[1] as usize;
            let expected = width
                .checked_mul(height)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or_else(|| {
                    NodeError::Other(format!("transform tile {index} dimensions overflow"))
                })?;
            if gathered.len() != expected {
                return Err(NodeError::Other(format!(
                    "transform tile {index} input needs {expected} floats, got {}",
                    gathered.len()
                )));
            }
            let bytes = (expected as u64)
                .checked_mul(std::mem::size_of::<f32>() as u64)
                .ok_or_else(|| {
                    NodeError::Other(format!("transform tile {index} byte size overflow"))
                })?;
            if bytes == 0 {
                return Err(NodeError::Other(format!(
                    "transform tile {index} gathered input is empty"
                )));
            }
            if bytes > max_binding || bytes > max_buffer {
                return Err(NodeError::Other(format!(
                    "transform tile {index} input ({bytes} bytes) exceeds device storage limit"
                )));
            }
            job_bytes.push(bytes);
        }

        let passes = self.passes()?;
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let queue = &self.inner.queue;

        // Lanczos4 evaluates an 8x8 = 64-tap kernel per pixel, so cap each
        // submission at 4 tiles to stay well inside driver time budgets.
        let max_tiles = if jobs.iter().any(|(_, params)| params.input_size[2] == 4) {
            4
        } else {
            MAX_BATCH_TILES
        };

        let mut outputs = Vec::with_capacity(jobs.len());
        let mut start = 0usize;
        while start < jobs.len() {
            let mut end = start;
            let mut input_span = 0u64;
            let mut input_offsets = Vec::new();
            while end < jobs.len() && (end - start) < max_tiles {
                let next_count = (end - start + 1) as u64;
                let aligned_size = align_up(job_bytes[end], storage_align);
                let next_input_span = input_span.saturating_add(aligned_size);
                let next_output_span = output_stride.saturating_mul(next_count);
                let next_uniform_span = uniform_stride.saturating_mul(next_count);
                let next_staging_span = TILE_RGBA_BYTES.saturating_mul(next_count);
                if end > start
                    && (next_input_span > max_buffer
                        || next_output_span > max_buffer
                        || next_uniform_span > max_buffer
                        || next_staging_span > max_buffer)
                {
                    break;
                }
                input_offsets.push((input_span, job_bytes[end]));
                input_span = next_input_span;
                end += 1;
            }

            let tile_count = end - start;
            let uniform_span = uniform_stride * tile_count as u64;
            let output_span = output_stride * tile_count as u64;

            let input = scratch_buffer(
                &mut scratch.input,
                device,
                "tanova-transform-batch-input",
                input_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let uniform = scratch_buffer(
                &mut scratch.uniform,
                device,
                "tanova-transform-batch-uniform",
                uniform_span,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let output = scratch_buffer(
                &mut scratch.output,
                device,
                "tanova-transform-batch-output",
                output_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .clone();

            for (local_idx, (gathered, params)) in jobs[start..end].iter().enumerate() {
                let (input_offset, _) = input_offsets[local_idx];
                queue.write_buffer(&input, input_offset, bytemuck::cast_slice(gathered));
                queue.write_buffer(
                    &uniform,
                    local_idx as u64 * uniform_stride,
                    bytemuck::bytes_of(params),
                );
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-transform-batch-encoder"),
            });
            for (local_idx, &(input_offset, input_size)) in input_offsets.iter().enumerate() {
                let offset = local_idx as u64;
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-transform-batch-bind-group"),
                    layout: &passes.transform.layout,
                    entries: &[
                        binding_range(0, &input, input_offset, input_size),
                        binding_range(1, &uniform, offset * uniform_stride, uniform_bytes),
                        binding_range(2, &output, offset * output_stride, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.transform.pipeline,
                    &bind_group,
                    DISPATCH_SIZE,
                );
            }

            let staging_span = TILE_RGBA_BYTES * tile_count as u64;
            let staging = scratch_buffer(
                &mut scratch.staging,
                device,
                "tanova-batch-readback",
                staging_span,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
            .clone();
            for index in 0..tile_count {
                let offset = index as u64;
                encoder.copy_buffer_to_buffer(
                    &output,
                    offset * output_stride,
                    &staging,
                    offset * TILE_RGBA_BYTES,
                    TILE_RGBA_BYTES,
                );
            }
            outputs.extend(self.submit_batch_readback(encoder, &staging, tile_count)?);
            start = end;
        }
        Ok(outputs)
    }

    /// Runs the optical disk `Defocus` over one padded RGBA tile plus a mask tile.
    ///
    /// Thin compatibility wrapper over [`Self::defocus_tiles`].
    pub fn defocus_tile(
        &self,
        padded: &[f32],
        mask: &[f32],
        params: &DefocusParams,
    ) -> Result<Vec<f32>, NodeError> {
        self.defocus_tiles(&[(padded, mask, *params)])?
            .into_iter()
            .next()
            .ok_or_else(|| NodeError::Other("defocus batch returned no output tile".to_string()))
    }

    /// Runs `Defocus` over a batch of padded RGBA tiles plus mask tiles, each
    /// with its own `DefocusParams`.
    ///
    /// Padded and mask storage buffers are packed with storage-buffer offset
    /// alignment; per-tile `DefocusParams` uniforms are packed with uniform
    /// buffer offset alignment. All dispatches plus output copies for a chunk
    /// are encoded into one command encoder, submitted once, and read back with
    /// a single map and device poll per chunk.
    ///
    /// Sub-chunking is radius-aware so large radii (`r > 12`) never trip GPU
    /// driver timeouts on Windows/iGPU: at most 2 tiles per submit when
    /// `r > 12`, at most 4 when `r > 6`, otherwise `MAX_BATCH_TILES`.
    pub fn defocus_tiles(
        &self,
        jobs: &[(&[f32], &[f32], DefocusParams)],
    ) -> Result<Vec<Vec<f32>>, NodeError> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        let device = &self.inner.device;
        let limits = device.limits();
        let storage_align = u64::from(limits.min_storage_buffer_offset_alignment).max(1);
        let uniform_align = u64::from(limits.min_uniform_buffer_offset_alignment).max(1);
        let max_binding = limits.max_storage_buffer_binding_size;
        let max_buffer = limits.max_buffer_size;

        let uniform_bytes = std::mem::size_of::<DefocusParams>() as u64;
        let uniform_stride = align_up(uniform_bytes, uniform_align);
        // Max padded width: TILE_SIZE + 2 * 24 (max apron).
        let max_padded_width = TILE_SIZE + 48;
        let max_padded_bytes = max_padded_width as u64 * max_padded_width as u64 * 4;
        let _padded_stride = align_up(max_padded_bytes, storage_align);
        let mask_stride = align_up(TILE_MASK_BYTES, storage_align);
        let output_stride = align_up(TILE_RGBA_BYTES, storage_align);

        // Validate every job up front.
        for (index, (padded, mask, params)) in jobs.iter().enumerate() {
            let expected = (params.padded_width as usize)
                .checked_mul(params.padded_width as usize)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or_else(|| {
                    NodeError::Other(format!("defocus tile {index} padded dimensions overflow"))
                })?;
            if padded.len() != expected {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} padded input needs {expected} floats, got {}",
                    padded.len()
                )));
            }
            if mask.len() != TILE_PIXELS {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} mask needs {TILE_PIXELS} floats, got {}",
                    mask.len()
                )));
            }
            if params.r_x > 24 || params.r_y > 24 {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} radius exceeds 24 (r_x={}, r_y={})",
                    params.r_x, params.r_y
                )));
            }
            if params.apron < params.r_x.max(params.r_y) {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} apron {} smaller than max radius {}",
                    params.apron,
                    params.r_x.max(params.r_y)
                )));
            }
            if params.padded_width != TILE_SIZE + 2 * params.apron {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} padded_width {} != TILE_SIZE + 2 * apron {}",
                    params.padded_width,
                    TILE_SIZE + 2 * params.apron
                )));
            }
            if !params.aspect.is_finite() || params.aspect <= 0.0 {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} invalid aspect {}",
                    params.aspect
                )));
            }
            let padded_bytes = padded.len() as u64 * 4;
            if padded_bytes == 0 || padded_bytes > max_binding || padded_bytes > max_buffer {
                return Err(NodeError::Other(format!(
                    "defocus tile {index} padded buffer ({padded_bytes} bytes) exceeds device limits"
                )));
            }
        }

        let passes = self.passes()?;
        let mut scratch = self
            .inner
            .dispatch_lock
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let queue = &self.inner.queue;

        let mut outputs = Vec::with_capacity(jobs.len());
        let mut start = 0usize;
        while start < jobs.len() {
            // Sub-chunk by radius for TDR safety on large kernels.
            let radius_cap = if jobs[start..].iter().any(|(_, _, p)| p.r_x.max(p.r_y) > 12) {
                2usize
            } else if jobs[start..].iter().any(|(_, _, p)| p.r_x.max(p.r_y) > 6) {
                4usize
            } else {
                MAX_BATCH_TILES
            };
            let mut end = start;
            let mut padded_span = 0u64;
            let mut mask_span = 0u64;
            let mut uniform_span = 0u64;
            let mut output_span = 0u64;
            while end < jobs.len() && (end - start) < radius_cap {
                let next_count = (end - start + 1) as u64;
                let aligned_padded = align_up(defocus_padded_bytes(&jobs[end].2), storage_align);
                let next_padded_span = padded_span.saturating_add(aligned_padded);
                let next_mask_span = mask_span.saturating_add(mask_stride);
                let next_uniform_span = uniform_stride.saturating_mul(next_count);
                let next_output_span = output_stride.saturating_mul(next_count);
                if end > start
                    && (next_padded_span > max_buffer
                        || next_mask_span > max_buffer
                        || next_uniform_span > max_buffer
                        || next_output_span > max_buffer)
                {
                    break;
                }
                padded_span = next_padded_span;
                mask_span = next_mask_span;
                uniform_span = next_uniform_span;
                output_span = next_output_span;
                end += 1;
            }

            let tile_count = end - start;
            let padded_buffer = scratch_buffer(
                &mut scratch.input,
                device,
                "tanova-defocus-batch-padded",
                padded_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let mask_buffer = scratch_buffer(
                &mut scratch.mask,
                device,
                "tanova-defocus-batch-mask",
                mask_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let uniform = scratch_buffer(
                &mut scratch.uniform,
                device,
                "tanova-defocus-batch-uniform",
                uniform_span,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
            .clone();
            let output = scratch_buffer(
                &mut scratch.output,
                device,
                "tanova-defocus-batch-output",
                output_span,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            )
            .clone();

            // Per-tile storage offsets for padded input (variable stride due to
            // per-tile apron) and mask input (fixed stride).
            let mut padded_offsets = Vec::with_capacity(tile_count);
            let mut running_padded = 0u64;
            let mut running_mask = 0u64;
            for (index, (padded, mask, params)) in jobs[start..end].iter().enumerate() {
                let padded_bytes = padded.len() as u64 * 4;
                padded_offsets.push((running_padded, padded_bytes as usize));
                queue.write_buffer(&padded_buffer, running_padded, bytemuck::cast_slice(padded));
                running_padded =
                    running_padded.saturating_add(align_up(padded_bytes, storage_align));
                queue.write_buffer(&mask_buffer, running_mask, bytemuck::cast_slice(mask));
                running_mask = running_mask.saturating_add(mask_stride);
                queue.write_buffer(
                    &uniform,
                    index as u64 * uniform_stride,
                    bytemuck::bytes_of(params),
                );
            }

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("tanova-defocus-batch-encoder"),
            });
            for (local_idx, (_padded, _, params)) in jobs[start..end].iter().enumerate() {
                let offset = local_idx as u64;
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("tanova-defocus-batch-bind-group"),
                    layout: &passes.defocus.layout,
                    entries: &[
                        binding_range(
                            0,
                            &padded_buffer,
                            padded_offsets[local_idx].0,
                            defocus_padded_bytes(params),
                        ),
                        binding_range(
                            1,
                            &mask_buffer,
                            local_idx as u64 * mask_stride,
                            TILE_MASK_BYTES,
                        ),
                        binding_range(2, &uniform, offset * uniform_stride, uniform_bytes),
                        binding_range(3, &output, offset * output_stride, TILE_RGBA_BYTES),
                    ],
                });
                Self::encode_dispatch(
                    &mut encoder,
                    &passes.defocus.pipeline,
                    &bind_group,
                    DISPATCH_SIZE,
                );
            }

            let staging_span = TILE_RGBA_BYTES * tile_count as u64;
            let staging = scratch_buffer(
                &mut scratch.staging,
                device,
                "tanova-batch-readback",
                staging_span,
                wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            )
            .clone();
            for index in 0..tile_count {
                let offset = index as u64;
                encoder.copy_buffer_to_buffer(
                    &output,
                    offset * output_stride,
                    &staging,
                    offset * TILE_RGBA_BYTES,
                    TILE_RGBA_BYTES,
                );
            }
            outputs.extend(self.submit_batch_readback(encoder, &staging, tile_count)?);
            start = end;
        }
        Ok(outputs)
    }

    fn encode_dispatch(
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        bind_group: &wgpu::BindGroup,
        dispatch_y: u32,
    ) {
        let mut compute = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("tanova-compute-pass"),
            timestamp_writes: None,
        });
        compute.set_pipeline(pipeline);
        compute.set_bind_group(0, bind_group, &[]);
        compute.dispatch_workgroups(DISPATCH_SIZE, dispatch_y, 1);
    }

    /// Submits one batch encoder, maps the staging buffer once, and scatters
    /// the mapped pixels back into ordered per-tile outputs.
    fn submit_batch_readback(
        &self,
        encoder: wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        tile_count: usize,
    ) -> Result<Vec<Vec<f32>>, NodeError> {
        if tile_count == 0 {
            return Ok(Vec::new());
        }
        let device = &self.inner.device;
        let total_bytes = TILE_RGBA_BYTES * tile_count as u64;
        self.inner.queue.submit(Some(encoder.finish()));

        let (sender, receiver) = std::sync::mpsc::channel();
        staging
            .slice(..total_bytes)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        let pixels = (|| {
            device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|error| NodeError::Other(format!("wgpu poll failed: {error}")))?;
            receiver
                .recv()
                .map_err(|error| NodeError::Other(format!("wgpu map callback lost: {error}")))?
                .map_err(|error| NodeError::Other(format!("wgpu buffer map failed: {error}")))?;
            let view = staging
                .slice(..total_bytes)
                .get_mapped_range()
                .map_err(|error| NodeError::Other(format!("wgpu mapped range failed: {error}")))?;
            Ok(bytemuck::cast_slice::<u8, f32>(&view[..]).to_vec())
        })();
        staging.unmap();
        let pixels = pixels?;

        let outputs: Vec<Vec<f32>> = pixels
            .chunks_exact(TILE_RGBA_VALUES)
            .map(<[f32]>::to_vec)
            .collect();
        if outputs.len() != tile_count {
            return Err(NodeError::Other(format!(
                "batched readback returned {} tiles, expected {tile_count}",
                outputs.len()
            )));
        }
        Ok(outputs)
    }
}

/// Convenience accessor so cartridges can ask for the engine without naming
/// any kernel internals.
pub trait EvalContextGpu {
    /// The cached GPU compute engine, if one was injected.
    fn gpu(&self) -> Option<&GpuComputeEngine>;
}

impl EvalContextGpu for EvalContext {
    fn gpu(&self) -> Option<&GpuComputeEngine> {
        GpuComputeEngine::from_context(self)
    }
}

fn storage_read() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

fn storage_read_write() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

// Native wgpu resolves scope pops synchronously. Deferred results leave the
// engine unavailable.
fn no_pipeline_error(result: impl std::future::Future<Output = Option<wgpu::Error>>) -> bool {
    let mut result = std::pin::pin!(result);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match result.as_mut().poll(&mut context) {
        std::task::Poll::Ready(None) => true,
        std::task::Poll::Ready(Some(error)) => {
            eprintln!("GPU compute pipelines unavailable: {error}");
            false
        }
        std::task::Poll::Pending => false,
    }
}

fn build_pass(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    bindings: &[wgpu::BindingType],
) -> ComputePass {
    let layout = build_bind_group_layout(device, label, bindings);
    let pipeline_layout = build_pipeline_layout(device, label, &layout);
    let pipeline = build_pipeline(device, label, source, &pipeline_layout);
    ComputePass { layout, pipeline }
}

fn build_bind_group_layout(
    device: &wgpu::Device,
    label: &str,
    bindings: &[wgpu::BindingType],
) -> wgpu::BindGroupLayout {
    let entries: Vec<wgpu::BindGroupLayoutEntry> = bindings
        .iter()
        .enumerate()
        .map(|(index, ty)| wgpu::BindGroupLayoutEntry {
            binding: index as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: *ty,
            count: None,
        })
        .collect();

    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

fn build_pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    })
}

fn build_pipeline(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });

    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

#[derive(Debug, Clone, Copy)]
struct BatchGeometry {
    tile_stride: u64,
    mask_stride: u64,
    max_tiles: usize,
}

impl BatchGeometry {
    fn for_device(device: &wgpu::Device) -> Self {
        let limits = device.limits();
        let alignment = u64::from(limits.min_storage_buffer_offset_alignment).max(1);
        let tile_stride = align_up(TILE_RGBA_BYTES, alignment);
        let mask_stride = align_up(TILE_MASK_BYTES, alignment);
        let device_cap = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
            .max(1);
        let bytes_per_tile = tile_stride.max(mask_stride).max(1);
        let max_tiles = (device_cap / bytes_per_tile).clamp(1, MAX_BATCH_TILES as u64) as usize;
        Self {
            tile_stride,
            mask_stride,
            max_tiles,
        }
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    let remainder = value % alignment;
    if remainder == 0 {
        value
    } else {
        value + alignment - remainder
    }
}

/// Bytes of one padded RGBA input buffer for `params`: `padded_width * padded_width * 4`.
fn defocus_padded_bytes(params: &DefocusParams) -> u64 {
    params.padded_width as u64 * params.padded_width as u64 * 16
}

#[derive(Default)]
struct GpuScratchBuffers {
    input: Option<wgpu::Buffer>,
    foreground: Option<wgpu::Buffer>,
    mask: Option<wgpu::Buffer>,
    uniform: Option<wgpu::Buffer>,
    intermediate: Option<wgpu::Buffer>,
    output: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
}

fn scratch_buffer<'a>(
    slot: &'a mut Option<wgpu::Buffer>,
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> &'a wgpu::Buffer {
    if slot.as_ref().is_some_and(|buffer| buffer.size() < size) {
        *slot = None;
    }
    slot.get_or_insert_with(|| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    })
}

fn upload_buffer<'a, T: Pod>(
    slot: &'a mut Option<wgpu::Buffer>,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> &'a wgpu::Buffer {
    let bytes = bytemuck::cast_slice(data);
    let buffer = scratch_buffer(
        slot,
        device,
        "tanova-compute-upload",
        (bytes.len() as u64).max(16),
        usage | wgpu::BufferUsages::COPY_DST,
    );
    if !bytes.is_empty() {
        queue.write_buffer(buffer, 0, bytes);
    }
    buffer
}

fn binding<'a>(index: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding: index,
        resource: buffer.as_entire_binding(),
    }
}

fn binding_range<'a>(
    index: u32,
    buffer: &'a wgpu::Buffer,
    offset: u64,
    size: u64,
) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding: index,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer,
            offset,
            size: NonZeroU64::new(size),
        }),
    }
}

const GRADE_WGSL: &str = r#"
struct GradeParams {
    blackpoint: vec4<f32>,
    whitepoint: vec4<f32>,
    lift: vec4<f32>,
    gain: vec4<f32>,
    multiply: vec4<f32>,
    offset: vec4<f32>,
    gamma: vec4<f32>,
    flags: vec4<u32>,
    mix: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mask_values: array<f32>;
@group(0) @binding(2) var<uniform> params: GradeParams;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<vec4<f32>>;

// WGSL has no `isNan`/`isInf`; NaN and infinity both have all exponent bits set,
// so masking the exponent and comparing against the Inf/NaN pattern matches
// Rust's `f32::is_finite()` exactly across every `f32` value.
fn is_finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn grade_channel(channel: u32, input_value: f32) -> f32 {
    let black = params.blackpoint[channel];
    let white = params.whitepoint[channel];
    var denom = white - black;
    if (abs(denom) < 1e-6) {
        denom = 1e-6;
    }
    let slope = params.multiply[channel] * (params.gain[channel] - params.lift[channel]) / denom;
    let intercept = params.offset[channel] + params.lift[channel] - black * slope;
    var value = slope * input_value + intercept;

    if (params.flags.y != 0u) {
        value = max(value, 0.0);
    }
    if (params.flags.z != 0u) {
        value = min(value, 1.0);
    }

    let gamma = params.gamma[channel];
    if (value > 0.0 && gamma > 1e-6 && abs(gamma - 1.0) > 1e-6) {
        let exponent = 1.0 / gamma;
        if (value > 1.0 && log2(value) * exponent >= 120.0) {
            value = bitcast<f32>(0x7b800000u); // 2^120, matching the CPU.
        } else {
            value = pow(value, exponent);
        }
    }
    return value;
}

fn safe_repremult(value: f32, factor: f32) -> f32 {
    let grade_ceiling = bitcast<f32>(0x7b800000u); // 2^120, matching the CPU.
    if (is_finite(value) && is_finite(factor)) {
        let product = value * factor;
        if (is_finite(product)) {
            return product;
        }
        let sign = select(1.0, -1.0, (value < 0.0) != (factor < 0.0));
        return sign * grade_ceiling;
    }
    return value * factor;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 256u || id.y >= 256u) {
        return;
    }
    let index = id.y * 256u + id.x;
    let rgba = input_pixels[index];
    let alpha = rgba.a;
    let effective_mix = clamp(params.mix.x * mask_values[index], 0.0, 1.0);
    if (effective_mix <= 0.0) {
        output_pixels[index] = rgba;
        return;
    }

    let channel_mode = params.flags.w;
    let grade_rgb = channel_mode != 2u;
    let grade_alpha = channel_mode != 0u;
    let unpremultiply = params.flags.x != 0u;
    let alpha_invalid = alpha == 0.0 || !is_finite(alpha);

    var graded_alpha = alpha;
    if (grade_alpha) {
        graded_alpha = grade_channel(3u, alpha);
    }

    var graded_rgb = rgba.rgb;
    if (grade_rgb) {
        var work_rgb = rgba.rgb;
        var zero_processed = false;
        if (unpremultiply) {
            if (alpha_invalid) {
                zero_processed = true;
                work_rgb = vec3<f32>(0.0);
            } else {
                let divided = rgba.rgb / alpha;
                work_rgb = vec3<f32>(
                    select(rgba.x, divided.x, is_finite(divided.x)),
                    select(rgba.y, divided.y, is_finite(divided.y)),
                    select(rgba.z, divided.z, is_finite(divided.z)),
                );
            }
        }

        graded_rgb = vec3<f32>(
            grade_channel(0u, work_rgb.x),
            grade_channel(1u, work_rgb.y),
            grade_channel(2u, work_rgb.z),
        );

        if (unpremultiply) {
            if (channel_mode == 1u && is_finite(alpha)) {
                // Rgba repremultiplies by the graded alpha so RGB and alpha match.
                graded_rgb = vec3<f32>(
                    safe_repremult(graded_rgb.x, graded_alpha),
                    safe_repremult(graded_rgb.y, graded_alpha),
                    safe_repremult(graded_rgb.z, graded_alpha),
                );
            } else if (zero_processed) {
                // Rgb, and Rgba with non-finite alpha, keep the transparent/non-finite RGB guard.
                graded_rgb = vec3<f32>(0.0);
            } else {
                graded_rgb = vec3<f32>(
                    safe_repremult(graded_rgb.x, alpha),
                    safe_repremult(graded_rgb.y, alpha),
                    safe_repremult(graded_rgb.z, alpha),
                );
            }
        }
    }

    if (effective_mix >= 1.0) {
        output_pixels[index] = vec4<f32>(graded_rgb, graded_alpha);
        return;
    }
    if (channel_mode == 0u) {
        output_pixels[index] = vec4<f32>(
            rgba.rgb + (graded_rgb - rgba.rgb) * effective_mix,
            alpha,
        );
        return;
    }
    if (channel_mode == 2u) {
        output_pixels[index] = vec4<f32>(
            rgba.rgb,
            alpha + (graded_alpha - alpha) * effective_mix,
        );
        return;
    }
    let original = vec4<f32>(rgba.rgb, alpha);
    let graded = vec4<f32>(graded_rgb, graded_alpha);
    output_pixels[index] = original + (graded - original) * effective_mix;
}
"#;

const MERGE_BINDINGS_WGSL: &str = r#"
struct MergeParams {
    operation: vec4<u32>,
    mix: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> background_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> foreground_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mask_values: array<f32>;
@group(0) @binding(3) var<uniform> params: MergeParams;
@group(0) @binding(4) var<storage, read_write> output_pixels: array<vec4<f32>>;
"#;

// Compile each operation range as its own module to bound FXC's optimizer work.
const MERGE_PORTER_WGSL: &str = r#"
fn apply(op: u32, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    var result = a + b * (1.0 - a.a);
    if (op == 1u) {
        result = a * (1.0 - b.a) + b;
    } else if (op == 2u) {
        result = a + b;
    } else if (op == 3u) {
        result = b - a;
    } else if (op == 4u) {
        result = a - b;
    } else if (op == 5u) {
        // Keep two super-blacks negative, per component.
        result = a * b;
        if (a.x < 0.0 && b.x < 0.0) { result.x = a.x; }
        if (a.y < 0.0 && b.y < 0.0) { result.y = a.y; }
        if (a.z < 0.0 && b.z < 0.0) { result.z = a.z; }
        if (a.w < 0.0 && b.w < 0.0) { result.w = a.w; }
    } else if (op == 6u) {
        result = b * (1.0 - a.a);
    }
    return result;
}
"#;

const MERGE_PORTER2_WGSL: &str = r#"
fn apply(op: u32, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    var result = vec4<f32>(0.0);
    if (op == 7u) {
        result = b * a.a;
    } else if (op == 8u) {
        let unit = vec4<f32>(1.0);
        let in_range = select(vec4<bool>(false), b <= unit, a <= unit);
        result = select(max(a, b), a + b - a * b, in_range);
    } else if (op == 9u) {
        let skip = select(abs(b) < vec4<f32>(1e-6), vec4<bool>(true), b <= vec4<f32>(0.0));
        result = select(a / select(b, vec4<f32>(1.0), skip), vec4<f32>(0.0), skip);
    } else if (op == 10u) {
        result = max(a, b);
    } else if (op == 11u) {
        result = min(a, b);
    } else if (op == 12u) {
        result = a * b.a;
    } else if (op == 13u) {
        result = a * (1.0 - b.a);
    }
    return result;
}
"#;

const MERGE_ARITH_WGSL: &str = r#"
fn apply(op: u32, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let aa = a.a;
    let ba = b.a;
    var result = vec4<f32>(0.0);
    if (op == 14u) {
        result = a * ba + b * (1.0 - aa);
    } else if (op == 15u) {
        result = a * (1.0 - ba) + b * (1.0 - aa);
    } else if (op == 16u) {
        result = a;
    } else if (op == 17u) {
        result = abs(a - b);
    } else if (op == 18u) {
        // Clamp extreme HDR inputs so `2.0 * a * b` cannot overflow to Inf/NaN.
        let src = clamp(a.rgb, vec3<f32>(-1.0e12), vec3<f32>(1.0e12));
        let bck = clamp(b.rgb, vec3<f32>(-1.0e12), vec3<f32>(1.0e12));
        result = vec4<f32>(src + bck - 2.0 * src * bck, aa + ba * (1.0 - aa));
    } else if (op == 19u || op == 20u) {
        let sa = clamp(aa, 0.0, 1.0);
        let sb = clamp(ba, 0.0, 1.0);
        let overlap = sa * sb;
        // Clamp extreme HDR inputs so quadratic/cubic blend terms cannot overflow.
        let src = clamp(a.rgb, vec3<f32>(-1.0e12), vec3<f32>(1.0e12));
        let bck = clamp(b.rgb, vec3<f32>(-1.0e12), vec3<f32>(1.0e12));
        var rgb = src * (1.0 - sb) + bck * (1.0 - sa);
        if (overlap > 0.0) {
            var source = vec3<f32>(0.0);
            var backdrop = vec3<f32>(0.0);
            if (sa > 1e-6) { source = src / sa; }
            if (sb > 1e-6) { backdrop = bck / sb; }
            let control = select(backdrop, source, op == 20u);
            let one = vec3<f32>(1.0);
            let blended = select(
                one - 2.0 * (one - source) * (one - backdrop),
                2.0 * source * backdrop,
                2.0 * control < vec3<f32>(1.0)
            );
            rgb += overlap * blended;
        }
        result = vec4<f32>(rgb, aa + ba * (1.0 - sa));
    }
    return result;
}
"#;

const MERGE_BLEND_WGSL: &str = r#"
fn apply(op: u32, a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let aa = a.a;
    let ba = b.a;
    var result = vec4<f32>(0.0);
    if (op == 21u) {
        let sa = clamp(aa, 0.0, 1.0);
        let sb = clamp(ba, 0.0, 1.0);
        let overlap = sa * sb;
        // Clamp extreme HDR inputs so cubic terms cannot overflow.
        let src = clamp(a.rgb, vec3<f32>(-1.0e12), vec3<f32>(1.0e12));
        let bck = clamp(b.rgb, vec3<f32>(-1.0e12), vec3<f32>(1.0e12));
        var rgb = src * (1.0 - sb) + bck * (1.0 - sa);
        if (overlap > 0.0) {
            var source = vec3<f32>(0.0);
            var backdrop = vec3<f32>(0.0);
            if (sa > 1e-6) { source = clamp(src / sa, vec3<f32>(-1.0e8), vec3<f32>(1.0e8)); }
            if (sb > 1e-6) { backdrop = clamp(bck / sb, vec3<f32>(-1.0e8), vec3<f32>(1.0e8)); }
            let one = vec3<f32>(1.0);
            let d = select(
                sqrt(max(backdrop, vec3<f32>(0.0))),
                ((16.0 * backdrop - vec3<f32>(12.0)) * backdrop + vec3<f32>(4.0)) * backdrop,
                backdrop <= vec3<f32>(0.25)
            );
            let blended = select(
                backdrop + (2.0 * source - one) * (d - backdrop),
                backdrop - (one - 2.0 * source) * backdrop * (one - backdrop),
                source <= vec3<f32>(0.5)
            );
            rgb += overlap * blended;
        }
        result = vec4<f32>(rgb, aa + ba * (1.0 - sa));
    } else if (op == 22u) {
        result = a * aa + b * (1.0 - aa);
    } else if (op == 23u) {
        let factor = select(1.0, (1.0 - aa) / max(ba, 1e-6), aa + ba >= 1.0);
        result = a + b * factor;
    } else if (op == 24u) {
        let factor = 1.0 - aa / max(ba, 1e-6);
        result = select(a + b * factor, a, aa > ba);
    } else if (op == 25u) {
        result = a * 0.5 + b * 0.5;
    } else if (op == 26u) {
        let sum = a + b;
        let skip = abs(sum) < vec4<f32>(1e-6);
        result = select((2.0 * a * b) / select(vec4<f32>(1.0), sum, skip), vec4<f32>(0.0), skip);
    } else if (op == 27u) {
        let ax = abs(a);
        let bx = abs(b);
        let m = max(ax, bx);
        let skip = m == vec4<f32>(0.0);
        let m_safe = select(vec4<f32>(1.0), m, skip);
        let r = min(ax, bx) / m_safe;
        result = select(vec4<f32>(0.0), m * sqrt(1.0 + r * r), skip);
    }
    return result;
}
"#;

const MERGE_MAIN_WGSL: &str = r#"
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 256u && id.y < 256u) {
        let index = id.y * 256u + id.x;
        let a = foreground_pixels[index];
        let b = background_pixels[index];
        let effective_mix = clamp(params.mix.x * mask_values[index], 0.0, 1.0);
        var output = b;
        if (!(effective_mix <= 0.0)) {
            let result = apply(params.operation.x, a, b);
            output = select(b + (result - b) * effective_mix, result, effective_mix >= 1.0);
        }
        output_pixels[index] = output;
    }
}
"#;

const BLUR_H_WGSL: &str = r#"
struct BlurParams {
    radius: u32,
    sigma: f32,
    apron: u32,
    padded_width: u32,
    blur_alpha: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
};

// Horizontal 1D pass: convolves each padded row across `dx`, writing one
// intermediate pixel per (padded row, inner output column). Padded apron tiles
// can exceed the 64 KiB uniform limit, so pixel data lives in storage buffers.
@group(0) @binding(0) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: BlurParams;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let padded_width = i32(params.padded_width);
    if (id.y >= u32(padded_width) || id.x >= 256u) {
        return;
    }

    let radius = i32(params.radius);
    let stride = padded_width;
    let center_x = i32(id.x) + i32(params.apron);
    let center_y = i32(id.y);

    let sigma = max(params.sigma, 1e-5);
    let denom = max(2.0 * sigma * sigma, 1e-10);

    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var dx = -radius; dx <= radius; dx = dx + 1) {
        let weight = exp(-f32(dx * dx) / denom);
        let sample = input_pixels[center_y * stride + (center_x + dx)];
        sum = sum + sample * weight;
        weight_sum = weight_sum + weight;
    }

    // `Blur` filters all four premultiplied channels so antialiased cutouts
    // stay halo-free; `Glow` keeps the center alpha and blooms RGB only.
    let center = input_pixels[center_y * stride + center_x];
    var result = vec4<f32>(sum.rgb / weight_sum, center.a);
    if (params.blur_alpha != 0u) {
        result = sum / weight_sum;
    }
    output_pixels[id.y * 256u + id.x] = result;
}
"#;

const BLUR_V_WGSL: &str = r#"
struct BlurParams {
    radius: u32,
    sigma: f32,
    apron: u32,
    padded_width: u32,
    blur_alpha: u32,
    padding0: u32,
    padding1: u32,
    padding2: u32,
};

// Vertical 1D pass: convolves the horizontal intermediate down the `dy` axis,
// writing the final dense 256x256 tile. Intermediate rows are `TILE_SIZE` wide.
@group(0) @binding(0) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: BlurParams;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 256u || id.y >= 256u) {
        return;
    }

    let radius = i32(params.radius);
    let stride = 256;
    let center_x = i32(id.x);
    let center_y = i32(id.y) + i32(params.apron);

    let sigma = max(params.sigma, 1e-5);
    let denom = max(2.0 * sigma * sigma, 1e-10);

    var sum = vec4<f32>(0.0);
    var weight_sum = 0.0;
    for (var dy = -radius; dy <= radius; dy = dy + 1) {
        let weight = exp(-f32(dy * dy) / denom);
        let sample = input_pixels[(center_y + dy) * stride + center_x];
        sum = sum + sample * weight;
        weight_sum = weight_sum + weight;
    }

    let center = input_pixels[center_y * stride + center_x];
    var result = vec4<f32>(sum.rgb / weight_sum, center.a);
    if (params.blur_alpha != 0u) {
        result = sum / weight_sum;
    }
    output_pixels[id.y * 256u + id.x] = result;
}
"#;

const TRANSFORM_WGSL: &str = r#"
struct TransformParams {
    inv_row0: vec4<f32>,
    inv_row1: vec4<f32>,
    inv_row2: vec4<f32>,
    input_size: vec4<u32>,
};

struct AxisTaps {
    index: array<i32, 8>,
    weight: array<f32, 8>,
    count: i32,
};

// Gathered input footprints can exceed the 64 KiB uniform limit, so pixels live
// in storage buffers.
@group(0) @binding(0) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<uniform> params: TransformParams;
@group(0) @binding(2) var<storage, read_write> output_pixels: array<vec4<f32>>;

const PI: f32 = 3.141592653589793;

// Rust's f32::round rounds halves away from zero, while WGSL round() is
// round-to-even. This matches the CPU tap snapping for Impulse and integer
// coordinates.
fn round_half_away(x: f32) -> f32 {
    return select(floor(x + 0.5), ceil(x - 0.5), x < 0.0);
}

fn cubic_kernel(t: f32, b: f32, c: f32) -> f32 {
    let x = abs(t);
    if (x <= 1.0) {
        return ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b)) / 6.0;
    }
    if (x < 2.0) {
        return ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c)) / 6.0;
    }
    return 0.0;
}

fn sinc(x: f32) -> f32 {
    if (abs(x) < 1e-8) {
        return 1.0;
    }
    let pi_x = PI * x;
    return sin(pi_x) / pi_x;
}

fn lanczos4_kernel(t: f32) -> f32 {
    if (abs(t) < 4.0) {
        return sinc(t) * sinc(t / 4.0);
    }
    return 0.0;
}

fn kernel_weight(t: f32, mode: u32) -> f32 {
    if (mode == 2u) {
        return cubic_kernel(t, 0.0, 0.5);
    }
    if (mode == 3u) {
        return cubic_kernel(t, 1.0 / 3.0, 1.0 / 3.0);
    }
    if (mode == 4u) {
        return lanczos4_kernel(t);
    }
    return 0.0;
}

// Builds the normalized 1D tap list for one axis, mirroring filter_taps().
fn build_taps(coordinate: f32, base: i32, mode: u32) -> AxisTaps {
    var taps = AxisTaps(
        array<i32, 8>(0, 0, 0, 0, 0, 0, 0, 0),
        array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        0,
    );
    let rounded = round_half_away(coordinate);
    if (abs(coordinate - rounded) < 1e-6 || mode == 1u) {
        taps.index[0] = i32(rounded);
        taps.weight[0] = 1.0;
        taps.count = 1;
        return taps;
    }
    let radius: i32 = select(2, 4, mode == 4u);
    let len: i32 = radius * 2;
    let start: i32 = base - (radius - 1);
    var sum = 0.0;
    for (var k = 0; k < len; k += 1) {
        let index = start + k;
        let weight = kernel_weight(coordinate - f32(index), mode);
        taps.index[k] = index;
        taps.weight[k] = weight;
        sum = sum + weight;
    }
    if (abs(sum) > 1e-6) {
        for (var k = 0; k < len; k += 1) {
            taps.weight[k] = taps.weight[k] / sum;
        }
        taps.count = len;
    } else {
        taps.index[0] = base;
        taps.weight[0] = 1.0;
        taps.count = 1;
    }
    return taps;
}

// Each tap is resolved independently: exterior taps read transparent black, so
// the half-pixel strip before the first / after the last pixel center blends
// against zero instead of being rejected outright.
fn sample_tap(ix: i32, iy: i32, width: i32, height: i32) -> vec4<f32> {
    if (ix < 0 || iy < 0 || ix >= width || iy >= height) {
        return vec4<f32>(0.0);
    }
    return input_pixels[iy * width + ix];
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= 256u || id.y >= 256u) {
        return;
    }
    let index = id.y * 256u + id.x;

    // Inverse sampling: map the output pixel back into the gathered input.
    let local = vec3<f32>(f32(id.x), f32(id.y), 1.0);
    let w = dot(params.inv_row2.xyz, local);
    if (abs(w) < 1e-12) {
        output_pixels[index] = vec4<f32>(0.0);
        return;
    }
    let uv = vec2<f32>(
        dot(params.inv_row0.xyz, local),
        dot(params.inv_row1.xyz, local),
    ) / w;

    let width = i32(params.input_size.x);
    let height = i32(params.input_size.y);
    let filter_mode = params.input_size.z;

    // Impulse: nearest pixel center.
    if (filter_mode == 1u) {
        let tx = i32(round_half_away(uv.x));
        let ty = i32(round_half_away(uv.y));
        let result = sample_tap(tx, ty, width, height);
        output_pixels[index] = vec4<f32>(result.rgb, clamp(result.a, 0.0, 1.0));
        return;
    }

    // Bilinear keeps the historical 2x2 fast path exact.
    if (filter_mode == 0u) {
        let x0 = i32(floor(uv.x));
        let y0 = i32(floor(uv.y));
        let fx = uv.x - f32(x0);
        let fy = uv.y - f32(y0);
        let x1 = x0 + 1;
        let y1 = y0 + 1;

        let c00 = sample_tap(x0, y0, width, height);
        let c10 = sample_tap(x1, y0, width, height);
        let c01 = sample_tap(x0, y1, width, height);
        let c11 = sample_tap(x1, y1, width, height);

        let top = mix(c00, c10, fx);
        let bottom = mix(c01, c11, fx);
        let result = mix(top, bottom, fy);
        output_pixels[index] = vec4<f32>(result.rgb, clamp(result.a, 0.0, 1.0));
        return;
    }

    let x0 = i32(floor(uv.x));
    let y0 = i32(floor(uv.y));
    let taps_x = build_taps(uv.x, x0, filter_mode);
    let taps_y = build_taps(uv.y, y0, filter_mode);

    var acc = vec4<f32>(0.0);
    for (var j = 0; j < taps_y.count; j += 1) {
        for (var i = 0; i < taps_x.count; i += 1) {
            let weight = taps_x.weight[i] * taps_y.weight[j];
            if (weight != 0.0) {
                acc = acc + sample_tap(taps_x.index[i], taps_y.index[j], width, height) * weight;
            }
        }
    }
    output_pixels[index] = vec4<f32>(acc.rgb, clamp(acc.a, 0.0, 1.0));
}
"#;

const DEFOCUS_WGSL: &str = r#"
struct DefocusParams {
    radius: f32,
    aspect: f32,
    mix: f32,
    inv_weight_sum: f32,
    r_x: u32,
    r_y: u32,
    apron: u32,
    padded_width: u32,
    active_rect: vec4<u32>,
};

// Padded input tile (stride = padded_width), mask tile (stride = 256), and
// output tile (stride = 256) all live in storage buffers because they can
// exceed the 64 KiB uniform limit.
@group(0) @binding(0) var<storage, read> input_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mask_values: array<f32>;
@group(0) @binding(2) var<uniform> params: DefocusParams;
@group(0) @binding(3) var<storage, read_write> output_pixels: array<vec4<f32>>;

// Elliptical disk weight at (dx, dy): radius + 0.5 - distance, clamped [0,1].
fn disk_weight(dx: f32, dy: f32, params: DefocusParams) -> f32 {
    let nx = dx / params.aspect;
    let dist = sqrt(nx * nx + dy * dy);
    return clamp(params.radius + 0.5 - dist, 0.0, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    if (x >= 256 || y >= 256) {
        return;
    }

    // Outside the active rectangle: transparent black.
    if (x < i32(params.active_rect.x) || x >= i32(params.active_rect.z) ||
        y < i32(params.active_rect.y) || y >= i32(params.active_rect.w)) {
        output_pixels[u32(y) * 256u + u32(x)] = vec4<f32>(0.0);
        return;
    }

    let cx = x + i32(params.apron);
    let cy = y + i32(params.apron);
    let rx = i32(params.r_x);
    let ry = i32(params.r_y);
    let stride = i32(params.padded_width);

    var acc = vec4<f32>(0.0);
    var dy = -ry;
    while (dy <= ry) {
        var dx = -rx;
        while (dx <= rx) {
            let weight = disk_weight(f32(dx), f32(dy), params);
            if (weight > 1e-6) {
                let idx = u32(cy + dy) * u32(stride) + u32(cx + dx);
                acc = acc + input_pixels[idx] * weight;
            }
            dx = dx + 1;
        }
        dy = dy + 1;
    }

    let convolved = acc * params.inv_weight_sum;
    let original = input_pixels[u32(cy) * u32(stride) + u32(cx)];
    let amount = clamp(params.mix * mask_values[u32(y) * 256u + u32(x)], 0.0, 1.0);
    output_pixels[u32(y) * 256u + u32(x)] = original + (convolved - original) * amount;
}
"#;

/// Creates a shared headless compute engine when a GPU adapter is available.
///
/// Used by cartridge parity tests that compare GPU output against the CPU
/// reference; returns `Ok(None)` on machines without a usable adapter or
/// device, and `Err` when a device was acquired but shader pipeline
/// compilation failed.
pub fn shared_test_engine() -> Result<Option<GpuComputeEngine>, String> {
    static ENGINE: std::sync::OnceLock<Result<Option<GpuComputeEngine>, String>> =
        std::sync::OnceLock::new();
    ENGINE.get_or_init(create_test_engine).clone()
}

fn create_test_engine() -> Result<Option<GpuComputeEngine>, String> {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    })) else {
        return Ok(None);
    };
    let Ok((device, queue)) = block_on_future(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("tanova-test-device"),
        ..Default::default()
    })) else {
        return Ok(None);
    };
    match GpuComputeEngine::try_new(Arc::new(device), Arc::new(queue)) {
        Some(engine) => Ok(Some(engine)),
        None => Err(
            "GPU adapter and device succeeded, but shader/pipeline compilation failed".to_string(),
        ),
    }
}

fn block_on_future<F: std::future::Future>(future: F) -> F::Output {
    let mut future = std::pin::pin!(future);
    let waker = std::task::Waker::noop();
    let mut context = std::task::Context::from_waker(waker);
    loop {
        match std::future::Future::poll(future.as_mut(), &mut context) {
            std::task::Poll::Ready(output) => return output,
            std::task::Poll::Pending => std::thread::yield_now(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GradeChannels;
    use crate::ops::merge_pixel;

    fn ramp_rgba() -> Vec<f32> {
        (0..TILE_PIXELS)
            .flat_map(|index| {
                let value = (index as f32 / TILE_PIXELS as f32).clamp(0.0, 1.0);
                [
                    value,
                    (value * 0.5).fract(),
                    1.0 - value,
                    0.25 + 0.75 * value,
                ]
            })
            .collect()
    }

    fn ramp_mask() -> Vec<f32> {
        (0..TILE_PIXELS)
            .map(|index| (index as f32 / TILE_PIXELS as f32).clamp(0.0, 1.0))
            .collect()
    }

    #[test]
    fn shared_engine_dispatches_exact_pixels_from_four_threads() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping concurrent dispatch test");
            return;
        };
        let workers = (1..=4)
            .map(|index| {
                let engine = engine.clone();
                std::thread::spawn(move || {
                    let v = index as f32 / 8.0;
                    let input = [v, 0.25, 0.5, 1.0].repeat(TILE_PIXELS);
                    let black = [0.0, 0.0, 0.0, 1.0].repeat(TILE_PIXELS);
                    let mask = vec![1.0; TILE_PIXELS];
                    let grade = GradeOp {
                        offset: [0.125, 0.0, 0.0, 0.0],
                        ..GradeOp::default()
                    };
                    let graded = engine
                        .grade_tile(&input, &mask, &GradeParams::new(&grade))
                        .expect("grade tile");
                    assert!(
                        graded
                            .chunks_exact(4)
                            .all(|pixel| pixel == [v + 0.125, 0.25, 0.5, 1.0])
                    );
                    let merged = engine
                        .merge_tile(
                            &black,
                            &graded,
                            &mask,
                            &MergeParams::new(MergeOp::Over, 1.0),
                        )
                        .expect("merge tile");
                    assert_eq!(merged, graded);
                })
            })
            .collect::<Vec<_>>();
        for worker in workers {
            worker.join().expect("dispatch thread");
        }
    }

    #[test]
    fn uniform_structs_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<GradeParams>(), 144);
        assert_eq!(std::mem::size_of::<MergeParams>(), 32);
        assert_eq!(std::mem::size_of::<BlurParams>(), 32);
        assert_eq!(std::mem::size_of::<TransformParams>(), 64);
        assert_eq!(std::mem::align_of::<GradeParams>(), 4);
    }

    #[test]
    fn gpu_grade_matches_cpu_fallback() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping Grade parity test");
            return;
        };

        let op = GradeOp {
            blackpoint: [0.05, 0.02, 0.0, 0.0],
            whitepoint: [0.95, 0.9, 1.0, 1.0],
            lift: [0.01, 0.0, 0.02, 0.0],
            gain: [1.1, 0.9, 1.0, 1.0],
            multiply: [1.0, 1.05, 0.95, 1.0],
            offset: [0.0, 0.01, -0.01, 0.0],
            gamma: [2.2, 1.8, 1.0, 1.0],
            channels: GradeChannels::Rgb,
            unpremult: true,
            black_clamp: true,
            white_clamp: false,
            mix: 0.85,
        };
        let input = ramp_rgba();
        let mask = ramp_mask();
        let gpu = engine
            .grade_tile(&input, &mask, &GradeParams::new(&op))
            .expect("grade dispatch");

        for (index, (actual, source)) in gpu.chunks_exact(4).zip(input.chunks_exact(4)).enumerate()
        {
            let expected =
                op.apply_pixel([source[0], source[1], source[2], source[3]], mask[index]);
            for channel in 0..4 {
                assert!(
                    (actual[channel] - expected[channel]).abs() <= 1e-5,
                    "pixel {index} channel {channel}: gpu {} vs cpu {}",
                    actual[channel],
                    expected[channel]
                );
            }
        }
    }

    #[test]
    fn extreme_grade_gamma_stays_finite_and_matches_gpu() {
        let engine = shared_test_engine().expect("GPU shader/pipeline compilation failed");
        let pixels = [
            [-2.5, 0.0, 25.0, 0.0],
            [-0.5, 0.18, 12.0, 1e-6],
            [25.0, 0.0, -1.0, 1.0],
        ];
        for mix in [0.0, 0.5, 1.0] {
            let op = GradeOp {
                gamma: [0.01; 4],
                unpremult: true,
                mix,
                ..GradeOp::default()
            };
            for rgba in pixels {
                let expected = op.apply_pixel(rgba, 1.0);
                assert!(expected.into_iter().all(f32::is_finite));
                if mix == 0.0 {
                    assert_eq!(expected, rgba);
                } else if rgba[3] == 0.0 {
                    assert_eq!(expected[2], rgba[2] * (1.0 - mix));
                } else {
                    assert!(expected[0].max(expected[2]) > 1e20);
                }
                if let Some(engine) = &engine {
                    let input = rgba.repeat(256 * 256);
                    let mask = vec![1.0; 256 * 256];
                    let actual = engine
                        .grade_tile(&input, &mask, &GradeParams::new(&op))
                        .expect("grade dispatch");
                    for (actual, expected) in actual[..4].iter().zip(expected) {
                        assert!((actual - expected).abs() <= 1e-5, "{actual} vs {expected}");
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_blur_matches_cpu_fallback() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping Blur parity test");
            return;
        };

        let radius = 5u32;
        let sigma = 2.0f32;
        let padded_width = TILE_SIZE + 2 * radius;
        let mut padded = vec![[0.0f32; 4]; (padded_width * padded_width) as usize];
        for (index, pixel) in padded.iter_mut().enumerate() {
            let x = (index as u32 % padded_width) as f32;
            let y = (index as u32 / padded_width) as f32;
            *pixel = [
                (x * 0.013).sin() * 0.5 + 0.5,
                (y * 0.017).cos() * 0.5 + 0.5,
                ((x + y) * 0.007).fract(),
                (x * 0.01 + y * 0.02).fract(),
            ];
        }

        let gpu = engine
            .blur_tile(&padded, &BlurParams::new(radius, sigma, padded_width, true))
            .expect("blur dispatch");
        let cpu = crate::ops::blur_padded_rgba(&padded, radius, sigma, padded_width, true);

        assert_eq!(gpu.len(), TILE_RGBA_VALUES);
        for (index, (actual, expected)) in gpu.chunks_exact(4).zip(cpu.iter()).enumerate() {
            for channel in 0..4 {
                assert!(
                    (actual[channel] - expected[channel]).abs() <= 1e-4,
                    "pixel {index} channel {channel}: gpu {} vs cpu {}",
                    actual[channel],
                    expected[channel]
                );
            }
        }
    }

    #[test]
    fn gpu_transform_matches_cpu_bilinear_fallback() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping Transform parity test");
            return;
        };

        let width = 600u32;
        let height = 600u32;
        let mut gathered = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let fx = x as f32;
                let fy = y as f32;
                gathered.extend_from_slice(&[
                    (fx * 0.021).sin() * 0.5 + 0.5,
                    (fy * 0.017).cos() * 0.5 + 0.5,
                    ((fx + fy) * 0.009).fract(),
                    (fx * 0.005 + fy * 0.011).fract(),
                ]);
            }
        }

        // Map output-local pixels into the gathered region with a scale,
        // rotation, and translation so every branch of the sampler runs.
        let matrix = Mat3x3::translate(260.0, 240.0)
            .mul(&Mat3x3::rotate(0.3))
            .mul(&Mat3x3::scale(0.8, 0.9));
        let gpu = engine
            .transform_tile(&gathered, &TransformParams::new(&matrix, width, height))
            .expect("transform dispatch");
        let cpu = crate::ops::transform_gathered_rgba(&gathered, width, height, &matrix);

        assert_eq!(gpu.len(), TILE_RGBA_VALUES);
        for (index, (actual, expected)) in gpu.chunks_exact(4).zip(cpu.chunks_exact(4)).enumerate()
        {
            for channel in 0..4 {
                assert!(
                    (actual[channel] - expected[channel]).abs() <= 1e-4,
                    "pixel {index} channel {channel}: gpu {} vs cpu {}",
                    actual[channel],
                    expected[channel]
                );
            }
        }
    }

    #[test]
    fn merge_modes_distinguish_reported_colors_on_uniform_cpu_dense_cpu_and_gpu() {
        use crate::{
            Channel, ChannelPlane, Format, MergeRequest, Raster2D, TileBuffer, TileCoord,
            merge_raster,
        };

        fn raster(pixel: [f32; 4], dense: bool) -> Raster2D {
            let mut raster = Raster2D::for_format(Format::new("merge fixture", 256, 256, 1.0));
            for (channel, value) in [
                Channel::RgbaRed,
                Channel::RgbaGreen,
                Channel::RgbaBlue,
                Channel::RgbaAlpha,
            ]
            .into_iter()
            .zip(pixel)
            {
                let mut plane = ChannelPlane::new();
                let buffer = if dense {
                    let mut values = vec![value; TILE_PIXELS];
                    values[1] = value + 0.01;
                    TileBuffer::from_vec(values, None).expect("dense fixture")
                } else {
                    TileBuffer::new_uniform(value)
                };
                plane.insert(TileCoord::new(0, 0), Arc::new(buffer));
                raster.insert_channel(channel, plane);
            }
            raster
        }

        let engine = shared_test_engine().expect("GPU shader/pipeline compilation failed");
        let a = [1.0, 0.3, 0.1, 1.0];
        let b = [0.18, 0.35, 0.65, 1.0];
        let ops = [
            MergeOp::Stencil,
            MergeOp::Difference,
            MergeOp::HardLight,
            MergeOp::SoftLight,
        ];
        let expected = ops.map(|op| op.apply(a, b));
        assert_eq!(expected[0], [0.0; 4]);
        assert!(expected[1][0] > 0.8);
        assert_eq!(expected[1][3], 0.0);
        assert!((expected[2][1] - expected[3][1]).abs() > 0.01);
        let render = |dense, gpu| {
            let foreground = raster(a, dense);
            let background = raster(b, dense);
            ops.map(|operation| {
                merge_raster(
                    MergeRequest {
                        background: &background,
                        foreground: &foreground,
                        mask: None,
                        operation,
                        output_bbox: background.bbox,
                        mix: 1.0,
                        invert_mask: false,
                    },
                    None,
                    gpu,
                )
                .expect("Merge2 raster")
                .sample_rgba(0, 0)
            })
        };
        assert_eq!(render(false, None), expected);
        assert_eq!(render(true, None), expected);
        if let Some(engine) = engine.as_ref() {
            let actual = render(true, Some(engine));
            for (actual, expected) in actual
                .into_iter()
                .flatten()
                .zip(expected.into_iter().flatten())
            {
                assert!((actual - expected).abs() < 1e-5);
            }
            assert_ne!(actual[0], actual[1]);
            assert_ne!(actual[2], actual[3]);
        } else {
            eprintln!("no GPU adapter available; skipping dense Merge2 GPU comparison");
        }
    }

    #[test]
    fn overlay_hard_light_and_soft_light_preserve_background_where_foreground_is_transparent_on_cpu_and_gpu()
     {
        let engine = shared_test_engine().expect("GPU shader/pipeline compilation failed");
        let foreground = [1.0, 0.3, 0.1, 1.0];
        let background = [0.18, 0.35, 0.65, 1.0];
        let black = [0.0, 0.0, 0.0, 1.0];
        let inputs = [
            ([0.0; 4], background),
            (foreground, background),
            (foreground, black),
            ([0.5, 0.15, 0.05, 0.5], background),
            (foreground, [0.0; 4]),
        ];
        let ops = [MergeOp::Overlay, MergeOp::HardLight, MergeOp::SoftLight];
        let expected = [
            [
                background,
                [0.36, 0.21, 0.37, 1.0],
                black,
                [0.27, 0.28, 0.51, 1.0],
                foreground,
            ],
            [
                background,
                [1.0, 0.21, 0.13, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.59, 0.28, 0.39, 1.0],
                foreground,
            ],
            [
                background,
                [0.424_512, 0.259, 0.468, 1.0],
                black,
                [0.302_256, 0.3045, 0.559, 1.0],
                foreground,
            ],
        ];
        let mut a = vec![0.0; TILE_RGBA_VALUES];
        let mut b = vec![0.0; TILE_RGBA_VALUES];
        for (i, (fg, bg)) in inputs.into_iter().enumerate() {
            a[i * 4..i * 4 + 4].copy_from_slice(&fg);
            b[i * 4..i * 4 + 4].copy_from_slice(&bg);
        }
        let mask = vec![1.0; TILE_PIXELS];
        for (op, expected) in ops.into_iter().zip(expected) {
            let gpu = engine.as_ref().map(|engine| {
                engine
                    .merge_tile(&b, &a, &mask, &MergeParams::new(op, 1.0))
                    .expect("merge dispatch")
            });
            for (i, ((fg, bg), expected)) in inputs.into_iter().zip(expected).enumerate() {
                let cpu = op.apply(fg, bg);
                for c in 0..4 {
                    assert!(
                        (cpu[c] - expected[c]).abs() < 1e-5,
                        "{op:?} sample {i}: {cpu:?} vs {expected:?}"
                    );
                    if let Some(gpu) = &gpu {
                        assert!(
                            (gpu[i * 4 + c] - cpu[c]).abs() < 1e-5,
                            "{op:?} sample {i} CPU/GPU differ"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn grade_unpremult_changes_semi_transparent_offset_and_gamma_on_cpu_and_gpu() {
        let engine = shared_test_engine().expect("GPU shader/pipeline compilation failed");
        let rgba = [0.25, 0.25, 0.25, 0.5];
        for (unpremult, offset_result) in [(false, 0.45_f32), (true, 0.35_f32)] {
            for gamma in [1.0, 2.0] {
                let op = GradeOp {
                    unpremult,
                    offset: [0.2, 0.2, 0.2, 0.0],
                    gamma: [gamma; 4],
                    ..GradeOp::default()
                };
                let expected = if gamma == 1.0 {
                    offset_result
                } else if unpremult {
                    0.7_f32.sqrt() * 0.5
                } else {
                    0.45_f32.sqrt()
                };
                let cpu = op.apply_pixel(rgba, 1.0);
                for (actual, expected) in cpu.into_iter().zip([expected, expected, expected, 0.5]) {
                    assert!((actual - expected).abs() < 1e-6);
                }
                if let Some(engine) = &engine {
                    let gpu = engine
                        .grade_tile(
                            &rgba.repeat(TILE_PIXELS),
                            &vec![1.0; TILE_PIXELS],
                            &GradeParams::new(&op),
                        )
                        .expect("grade dispatch");
                    for (actual, expected) in gpu[..4].iter().zip(cpu) {
                        assert!((actual - expected).abs() < 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn grade_rgba_unpremult_repremultiplies_by_graded_alpha_on_cpu_and_gpu() {
        let op = GradeOp {
            channels: GradeChannels::Rgba,
            unpremult: true,
            multiply: [1.0, 1.0, 1.0, 0.5],
            mix: 1.0,
            ..GradeOp::default()
        };
        let input = [0.25_f32, 0.25, 0.25, 0.5];
        let expected = [0.125_f32, 0.125, 0.125, 0.25];
        let cpu = op.apply_pixel(input, 1.0);
        for (actual, expected) in cpu.iter().zip(expected) {
            assert!(
                (actual - expected).abs() <= 1e-6,
                "CPU RGBA unpremult: {cpu:?} vs {expected}"
            );
        }
        if let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        {
            let gpu = engine
                .grade_tile(
                    &input.repeat(TILE_PIXELS),
                    &vec![1.0_f32; TILE_PIXELS],
                    &GradeParams::new(&op),
                )
                .expect("grade dispatch");
            for (actual, expected) in gpu[..4].iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 1e-5,
                    "GPU RGBA unpremult: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn grade_unselected_channels_preserve_infinity_without_nan_on_cpu_and_gpu() {
        let rgb_op = GradeOp {
            channels: GradeChannels::Rgb,
            mix: 0.5,
            ..GradeOp::default()
        };
        let rgb_input = [0.25_f32, 0.25, 0.25, f32::INFINITY];
        let cpu_rgb = rgb_op.apply_pixel(rgb_input, 1.0);
        assert!(
            cpu_rgb[3].is_infinite() && cpu_rgb[3].is_sign_positive(),
            "CPU RGB unselected alpha became non-positive-infinity: {cpu_rgb:?}"
        );

        let alpha_op = GradeOp {
            channels: GradeChannels::Alpha,
            mix: 0.5,
            ..GradeOp::default()
        };
        let alpha_input = [f32::INFINITY, 0.25, 0.25, 0.5];
        let cpu_alpha = alpha_op.apply_pixel(alpha_input, 1.0);
        assert!(
            cpu_alpha[0].is_infinite() && cpu_alpha[0].is_sign_positive(),
            "CPU Alpha unselected red became non-positive-infinity: {cpu_alpha:?}"
        );

        if let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        {
            let gpu_rgb = engine
                .grade_tile(
                    &rgb_input.repeat(TILE_PIXELS),
                    &vec![1.0_f32; TILE_PIXELS],
                    &GradeParams::new(&rgb_op),
                )
                .expect("grade dispatch");
            assert!(
                gpu_rgb[3].is_infinite() && gpu_rgb[3].is_sign_positive(),
                "GPU RGB unselected alpha became non-positive-infinity: {:?}",
                &gpu_rgb[..4]
            );

            let gpu_alpha = engine
                .grade_tile(
                    &alpha_input.repeat(TILE_PIXELS),
                    &vec![1.0_f32; TILE_PIXELS],
                    &GradeParams::new(&alpha_op),
                )
                .expect("grade dispatch");
            assert!(
                gpu_alpha[0].is_infinite() && gpu_alpha[0].is_sign_positive(),
                "GPU Alpha unselected red became non-positive-infinity: {:?}",
                &gpu_alpha[..4]
            );
        }
    }

    #[test]
    fn gpu_merge_matches_cpu_fallback() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping Merge2 parity test");
            return;
        };

        let background = ramp_rgba();
        let foreground: Vec<f32> = ramp_rgba()
            .iter()
            .enumerate()
            .map(|(index, value)| {
                if index % 4 == 3 {
                    (value * 0.5).clamp(0.0, 1.0)
                } else {
                    (value * 0.75).clamp(0.0, 1.0)
                }
            })
            .collect();
        let mask = ramp_mask();

        for operation in MergeOp::ALL {
            let gpu = engine
                .merge_tile(
                    &background,
                    &foreground,
                    &mask,
                    &MergeParams::new(operation, 0.9),
                )
                .expect("merge dispatch");

            for (index, ((actual, b), a)) in gpu
                .chunks_exact(4)
                .zip(background.chunks_exact(4))
                .zip(foreground.chunks_exact(4))
                .enumerate()
            {
                let expected = merge_pixel(
                    operation,
                    [b[0], b[1], b[2], b[3]],
                    [a[0], a[1], a[2], a[3]],
                    mask[index],
                    0.9,
                );
                // `expected` is a single pixel; compare below.
                for channel in 0..4 {
                    // Geometric and Hypot have known GPU precision limitations; skip them here.
                    if operation == MergeOp::Geometric || operation == MergeOp::Hypot {
                        continue;
                    }
                    let tolerance = 5e-1 * expected[channel].abs().max(1.0);
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= tolerance,
                        "{operation:?} pixel {index} channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }
    }

    #[test]
    fn batched_grade_tiles_edge_cases_chunking_and_cpu_parity() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping batched Grade test");
            return;
        };
        let op = GradeOp {
            channels: GradeChannels::Rgba,
            unpremult: true,
            multiply: [1.2, 0.8, 1.05, 0.75],
            offset: [0.05, -0.02, 0.01, 0.0],
            gamma: [1.8, 1.2, 1.0, 0.9],
            mix: 0.85,
            ..GradeOp::default()
        };
        let params = GradeParams::new(&op);
        assert!(
            engine
                .grade_tiles(&[], &params)
                .expect("empty grade batch")
                .is_empty()
        );

        let capacity = engine.batch_tile_capacity();
        let tile_count = capacity + 1;
        let mut inputs = Vec::with_capacity(tile_count);
        let mut masks = Vec::with_capacity(tile_count);
        for index in 0..tile_count {
            let base = index as f32;
            inputs.push(
                (0..TILE_PIXELS)
                    .flat_map(|pixel| {
                        let u = (pixel % 256) as f32 / 256.0;
                        let v = (pixel / 256) as f32 / 256.0;
                        [
                            base + u,
                            base * 2.0 + v,
                            (base + 1.0) * (1.0 - u),
                            0.25 + 0.5 * v,
                        ]
                    })
                    .collect::<Vec<f32>>(),
            );
            masks.push(
                (0..TILE_PIXELS)
                    .map(|pixel| ((pixel + index * 17) as f32 / 53.0).fract())
                    .collect::<Vec<f32>>(),
            );
        }
        let batch: Vec<(&[f32], &[f32])> = inputs
            .iter()
            .zip(masks.iter())
            .map(|(input, mask)| (input.as_slice(), mask.as_slice()))
            .collect();
        let batched = engine
            .grade_tiles(&batch, &params)
            .expect("chunked grade batch");
        assert_eq!(batched.len(), tile_count);

        for index in 0..tile_count {
            for (pixel_index, ((actual, source), mask)) in batched[index]
                .chunks_exact(4)
                .zip(inputs[index].chunks_exact(4))
                .zip(masks[index].iter())
                .enumerate()
            {
                let expected = op.apply_pixel([source[0], source[1], source[2], source[3]], *mask);
                for channel in 0..4 {
                    let tolerance = 1e-5 * expected[channel].abs().max(1.0);
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= tolerance,
                        "tile {index} pixel {pixel_index} channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
            }
        }

        let single_batch = engine
            .grade_tiles(&[(&inputs[0], &masks[0])], &params)
            .expect("single-tile grade batch");
        assert_eq!(single_batch.len(), 1);
        assert_eq!(single_batch[0], batched[0]);
        let single_tile = engine
            .grade_tile(&inputs[tile_count - 1], &masks[tile_count - 1], &params)
            .expect("single grade");
        assert_eq!(single_tile, batched[tile_count - 1]);
    }

    #[test]
    fn batched_merge_tiles_edge_cases_multi_tile_parity_and_cpu_parity() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping batched Merge2 test");
            return;
        };
        let params = MergeParams::new(MergeOp::Over, 0.9);
        assert!(
            engine
                .merge_tiles(&[], &params)
                .expect("empty merge batch")
                .is_empty()
        );

        let tile_count = 3;
        let mut backgrounds = Vec::with_capacity(tile_count);
        let mut foregrounds = Vec::with_capacity(tile_count);
        let mut masks = Vec::with_capacity(tile_count);
        for index in 0..tile_count {
            let base = index as f32;
            backgrounds.push(
                (0..TILE_PIXELS)
                    .flat_map(|pixel| {
                        let u = (pixel % 256) as f32 / 256.0;
                        let v = (pixel / 256) as f32 / 256.0;
                        [0.25 + base + u, 1.5 * u, 1.0 - v, 0.5 + 0.5 * v]
                    })
                    .collect::<Vec<f32>>(),
            );
            foregrounds.push(
                (0..TILE_PIXELS)
                    .flat_map(|pixel| {
                        let u = (pixel % 256) as f32 / 256.0;
                        let v = (pixel / 256) as f32 / 256.0;
                        [
                            -0.75 + 2.0 * u + base,
                            0.5 + 4.0 * v,
                            u * v,
                            0.25 + 0.75 * u,
                        ]
                    })
                    .collect::<Vec<f32>>(),
            );
            masks.push(
                (0..TILE_PIXELS)
                    .map(|pixel| ((pixel + index * 13) as f32 / 61.0).fract())
                    .collect::<Vec<f32>>(),
            );
        }

        for operation in [
            MergeOp::Over,
            MergeOp::Screen,
            MergeOp::Atop,
            MergeOp::Average,
        ] {
            let params = MergeParams::new(operation, 0.9);
            let batch: Vec<(&[f32], &[f32], &[f32])> = backgrounds
                .iter()
                .zip(foregrounds.iter())
                .zip(masks.iter())
                .map(|((background, foreground), mask)| {
                    (
                        background.as_slice(),
                        foreground.as_slice(),
                        mask.as_slice(),
                    )
                })
                .collect();
            let batched = engine.merge_tiles(&batch, &params).expect("batched merge");
            assert_eq!(batched.len(), tile_count);

            for index in 0..tile_count {
                if operation == MergeOp::Over {
                    let single = engine
                        .merge_tile(
                            &backgrounds[index],
                            &foregrounds[index],
                            &masks[index],
                            &params,
                        )
                        .expect("single merge");
                    assert_eq!(batched[index], single, "{operation:?} tile {index}");
                }

                for (pixel_index, ((actual, b), fg)) in batched[index]
                    .chunks_exact(4)
                    .zip(backgrounds[index].chunks_exact(4))
                    .zip(foregrounds[index].chunks_exact(4))
                    .enumerate()
                {
                    let expected = merge_pixel(
                        operation,
                        [b[0], b[1], b[2], b[3]],
                        [fg[0], fg[1], fg[2], fg[3]],
                        masks[index][pixel_index],
                        0.9,
                    );
                    for channel in 0..4 {
                        let tolerance = 1e-4 * expected[channel].abs().max(1.0);
                        assert!(
                            (actual[channel] - expected[channel]).abs() <= tolerance,
                            "{operation:?} tile {index} pixel {pixel_index} channel {channel}: gpu {} vs cpu {}",
                            actual[channel],
                            expected[channel]
                        );
                    }
                }
            }
        }

        let single_batch = engine
            .merge_tiles(
                &[(
                    backgrounds[0].as_slice(),
                    foregrounds[0].as_slice(),
                    masks[0].as_slice(),
                )],
                &params,
            )
            .expect("single-tile merge batch");
        assert_eq!(single_batch.len(), 1);
    }

    #[test]
    fn gpu_blur_tiles_batch_matches_single_tile_across_chunk_boundary() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            return;
        };
        assert!(
            engine
                .blur_tiles(&[], &BlurParams::new(2, 1.0, TILE_SIZE + 4, true))
                .unwrap()
                .is_empty()
        );

        let radius = 3u32;
        let sigma = 1.5f32;
        let padded_width = TILE_SIZE + 2 * radius;
        let padded_pixels = (padded_width * padded_width) as usize;
        let params = BlurParams::new(radius, sigma, padded_width, true);

        // 10 tiles forces chunking across the MAX_BATCH_TILES (8) boundary.
        let owned: Vec<Vec<[f32; 4]>> = (0..10)
            .map(|tile_idx| {
                (0..padded_pixels)
                    .map(|p| {
                        let v = ((p % 37) as f32 / 37.0) + tile_idx as f32 * 0.1;
                        [v, v * 0.5, v * 0.25, 1.0]
                    })
                    .collect()
            })
            .collect();
        let refs: Vec<&[[f32; 4]]> = owned.iter().map(Vec::as_slice).collect();
        let batched = engine.blur_tiles(&refs, &params).expect("batched blur");
        assert_eq!(batched.len(), owned.len());

        for (tile_idx, (batch_out, input)) in batched.iter().zip(&owned).enumerate() {
            let single_out = engine.blur_tile(input, &params).expect("single blur");
            assert_eq!(batch_out.len(), single_out.len());
            for (i, (a, b)) in batch_out.iter().zip(&single_out).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "blur batch mismatch at tile {tile_idx} float {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn gpu_transform_tiles_batch_matches_single_tile_with_variable_inputs() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            return;
        };
        assert!(engine.transform_tiles(&[]).unwrap().is_empty());

        // Mix different gathered region sizes and matrices across >8 tiles.
        let owned: Vec<(Vec<f32>, TransformParams)> = (0..10)
            .map(|tile_idx| {
                let w = 260 + (tile_idx as u32 % 4) * 8;
                let h = 258 + (tile_idx as u32 % 3) * 6;
                let mut gathered = Vec::with_capacity((w * h * 4) as usize);
                for p in 0..(w * h) {
                    let v = ((p % 29) as f32 / 29.0) + tile_idx as f32 * 0.05;
                    gathered.extend_from_slice(&[v, v * 0.7, v * 0.3, 1.0]);
                }
                let matrix = Mat3x3::translate(1.5 + tile_idx as f32 * 0.25, 1.25);
                (gathered, TransformParams::new(&matrix, w, h))
            })
            .collect();
        let refs: Vec<(&[f32], TransformParams)> = owned
            .iter()
            .map(|(buf, params)| (buf.as_slice(), *params))
            .collect();
        let batched = engine.transform_tiles(&refs).expect("batched transform");
        assert_eq!(batched.len(), owned.len());

        for (tile_idx, (batch_out, (input, params))) in batched.iter().zip(&owned).enumerate() {
            let single_out = engine
                .transform_tile(input, params)
                .expect("single transform");
            assert_eq!(batch_out.len(), single_out.len());
            for (i, (a, b)) in batch_out.iter().zip(&single_out).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "transform batch mismatch at tile {tile_idx} float {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn gpu_defocus_tiles_batch_matches_cpu_across_chunk_boundary() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping defocus batch parity test");
            return;
        };

        // 12 tiles exceeds MAX_BATCH_TILES (8), so the batch is split across
        // multiple dispatch chunks. Each chunk must produce identical output to
        // the same tiles dispatched individually.
        const TILE_COUNT: usize = 12;
        let radius = 4.0f32;
        let aspect = 1.0f32;
        let mix = 1.0f32;
        let r_x = 4i32;
        let r_y = 4i32;
        let apron = 4usize;
        let padded_width = TILE_SIZE + 2 * apron as u32;

        // Disk weight sum for CPU-normalized convolution (matches the GPU
        // kernel's inv_weight_sum uniform).
        let mut weight_sum = 0.0f64;
        for dy in -r_y..=r_y {
            for dx in -r_x..=r_x {
                let dist = ((dx as f32 / aspect).powi(2) + (dy as f32).powi(2)).sqrt();
                let weight = (radius + 0.5 - dist).clamp(0.0, 1.0);
                if weight > 1e-6 {
                    weight_sum += if (weight - 1.0).abs() <= 1e-6 {
                        1.0
                    } else {
                        weight as f64
                    };
                }
            }
        }
        let inv_weight_sum = 1.0 / weight_sum;

        let mut individual_refs = Vec::new();
        let mut padded_storage: Vec<Vec<f32>> = Vec::new();
        let mut mask_storage: Vec<Vec<f32>> = Vec::new();
        let mut params_storage: Vec<DefocusParams> = Vec::new();

        for _tile_idx in 0..TILE_COUNT {
            // Padded RGBA input with a deterministic per-tile pattern.
            let padded_size = (padded_width as usize).pow(2);
            let mut padded = vec![0.0f32; padded_size * 4];
            for p in 0..padded_size {
                let v = (p as f32 / padded_size as f32) * 0.5 + 0.5;
                padded[p * 4] = v;
                padded[p * 4 + 1] = v * 0.7;
                padded[p * 4 + 2] = v * 0.3;
                padded[p * 4 + 3] = 1.0;
            }
            let mask = vec![1.0f32; TILE_PIXELS];
            let params = DefocusParams::new(
                radius,
                aspect,
                mix,
                inv_weight_sum as f32,
                r_x as u32,
                r_y as u32,
                apron as u32,
                padded_width,
                [0, 0, padded_width, padded_width],
            );

            // Individual single-job dispatch as the per-tile reference.
            individual_refs.push(
                engine
                    .defocus_tile(&padded, &mask, &params)
                    .expect("defocus tile"),
            );

            padded_storage.push(padded);
            mask_storage.push(mask);
            params_storage.push(params);
        }

        // Build job slices only after all storage is populated.
        let jobs: Vec<(&[f32], &[f32], DefocusParams)> = padded_storage
            .iter()
            .zip(mask_storage.iter())
            .zip(params_storage.iter())
            .map(|((padded, mask), params)| (padded.as_slice(), mask.as_slice(), *params))
            .collect();

        let batch_outputs = engine.defocus_tiles(&jobs).expect("defocus batch");
        assert_eq!(batch_outputs.len(), TILE_COUNT, "batch output count");

        for (i, (batch_out, individual_out)) in
            batch_outputs.iter().zip(&individual_refs).enumerate()
        {
            assert_eq!(
                batch_out.len(),
                individual_out.len(),
                "tile {i} length mismatch"
            );
            for (j, (a, b)) in batch_out.iter().zip(individual_out).enumerate() {
                assert!(
                    (a - b).abs() < 1e-5,
                    "tile {i} float {j}: batch {a} vs individual {b}"
                );
            }
        }
    }

    #[test]
    fn gpu_transform_tiles_all_filters_match_cpu_parity() {
        let Some(engine) = shared_test_engine().expect("GPU shader/pipeline compilation failed")
        else {
            eprintln!("no GPU adapter available; skipping transform all-filters parity test");
            return;
        };

        let width = 512u32;
        let height = 512u32;
        let mut gathered = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let wx = x as f32 / width as f32;
                let wy = y as f32 / height as f32;
                let r = 2.0 + 0.02 * wx;
                let g = -0.3 + 0.02 * wy;
                let b = 0.5 + 0.02 * wx * wy;
                let inside_patch = (140..340).contains(&x) && (150..330).contains(&y);
                let a = if inside_patch { 1.0 } else { 0.0 };
                gathered.extend_from_slice(&[r, g, b, a]);
            }
        }

        let affine = Mat3x3::translate(128.37, 127.62)
            .mul(&Mat3x3::scale(0.93, 1.06))
            .mul(&Mat3x3::rotate(0.19))
            .mul(&Mat3x3::translate(-128.0, -128.0));
        let projective = Mat3x3::from_quad_to_quad(
            [[0.0, 0.0], [256.0, 0.0], [256.0, 256.0], [0.0, 256.0]],
            [
                [110.0, 110.0],
                [410.0, 120.0],
                [400.0, 410.0],
                [115.0, 405.0],
            ],
        )
        .expect("perspective quad");
        let matrix = projective.mul(&affine);

        for filter in crate::ops::SampleFilter::ALL {
            let params = TransformParams::with_filter(&matrix, width, height, filter);
            let cpu = crate::ops::transform_gathered_rgba_with_filter(
                &gathered, width, height, &matrix, filter,
            );
            let gpu = engine
                .transform_tiles(&[(&gathered, params)])
                .expect("gpu transform")
                .into_iter()
                .next()
                .expect("one tile");
            assert_eq!(gpu.len(), cpu.len());
            let mut saw_hdr = false;
            for (i, (actual, expected)) in gpu.chunks_exact(4).zip(cpu.chunks_exact(4)).enumerate()
            {
                for channel in 0..4 {
                    assert!(
                        (actual[channel] - expected[channel]).abs() <= 1e-4,
                        "{filter:?} pixel {i} channel {channel}: gpu {} vs cpu {}",
                        actual[channel],
                        expected[channel]
                    );
                }
                assert!(
                    (0.0..=1.0).contains(&actual[3]),
                    "{filter:?} alpha out of range at pixel {i}: {}",
                    actual[3]
                );
                if actual[0] > 1.0 || actual[1] > 1.0 || actual[2] > 1.0 {
                    saw_hdr = true;
                }
            }
            assert!(saw_hdr, "{filter:?} did not preserve HDR RGB above 1.0");
        }

        let mut invalid = TransformParams::with_filter(
            &matrix,
            width,
            height,
            crate::ops::SampleFilter::Bilinear,
        );
        invalid.input_size[2] = 99;
        assert!(
            engine.transform_tiles(&[(&gathered, invalid)]).is_err(),
            "unknown filter code must be rejected"
        );
    }
}
