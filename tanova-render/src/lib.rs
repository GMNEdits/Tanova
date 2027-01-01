//! Tanova GPU rendering.
//!
//! Renders to off-screen textures on the kernel thread, using tile aprons to
//! avoid grid seams and GPU-side color transforms (ACES / Rec.709).
//!
//! Spatial data is Bottom-Left `(0, 0)` with `+Y` up, 32-bit linear float, and
//! a premultiplied-alpha pipeline. The only conversion to Top-Left bytes lives
//! in [`Raster2D::to_top_left_rgba8`].

pub mod chroma_key_raster;
pub mod color;
pub mod coords;
pub mod matrix;
pub mod matte_ops;
pub mod ops;
pub mod paint;
pub mod pool;
pub mod roto;
pub mod scopes;
pub mod shader;
pub mod tile;
pub mod tracker;

pub use chroma_key_raster::{ChromaKeyParams, ChromaKeyView, ChromaMaskMode, rasterize_chroma_key};
pub use color::{ColorSpace, CubeLut, CubeLutKind, colorspace_raster, cube_lut_raster};
pub use coords::{
    BBox, EdgeMode, Format, RegionOfInterest, TILE_PIXELS, TILE_SIZE, TileCoord, TileRange,
    tile_coords_for_roi, world_to_tile,
};
pub use matrix::{Mat3x3, TransformChain};
pub use matte_ops::{
    EdgeBlurChannels, EdgeBlurParams, ErodeChannels, ErodeMode, ErodeParams, edge_blur_raster,
    erode_raster,
};
pub use ops::{
    DefocusOp, GradeChannels, GradeOp, MergeOp, MergeRequest, SampleFilter,
    blur_padded_planes_serial, blur_padded_rgba, blur_padded_rgba_serial, blur_padded_tile,
    defocus_raster, defocus_raster_with_roi, defocus_raster_with_roi_and_gpu, downsample_raster,
    grade_raster, is_rgba_channel, mask_value, merge_pixel, merge_raster, perspective_warp_raster,
    perspective_warp_raster_with_gpu, rgba_at, transform_gathered_rgba,
    transform_gathered_rgba_with_filter, transform_gathered_tile,
};
pub use paint::{
    PaintDocument, PaintLifetimeMode, PaintStroke, PaintTool, StrokeLifetime,
    rasterize_paint_document,
};
pub use roto::{
    ROTO_WORLD_LIMIT, RotoDocument, RotoKeyframe, RotoPoint, RotoRenderParams, RotoShape,
    RotoShapeOp, clamp_roto_bounds, flatten_roto_shape, rasterize_roto_matte,
    rasterize_roto_matte_motion_blur, roto_shapes_bounds,
};
pub use scopes::{
    HistogramData, ScopeMode, ScopeOutput, ScopeSettings, ScopeTransfer, TraceImage,
    apply_scope_transfer, compute_scope, compute_scope_for_channels, rec709_cb_cr,
    vectorscope_targets,
};
pub use shader::{
    BlurParams, DISPATCH_SIZE, DefocusParams, EvalContextGpu, GpuComputeEngine, GpuTileInput,
    GradeParams, MergeParams, TransformParams, WORKGROUP_SIZE, shared_test_engine,
};
pub use tile::{
    Channel, ChannelPlane, DisplayTransform, GpuResidentRgba, Raster2D, TILE_BYTES, TileBuffer,
    ViewerChannel, apply_viewer_display_rgb, extract_padded_tile, rec709_luma,
};
pub use tracker::{
    TrackChannel, TrackMatchResult, TrackPatchConfig, TrackPatternMode, TrackPointSample,
    TrackerSimilarityParams, TrackerTransformMode, solve_tracker_matrix, solve_tracker_similarity,
    track_patch_between_rasters,
};

pub use pool::parallel_map_ordered;
